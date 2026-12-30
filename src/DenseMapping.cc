/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza. Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of
 * Zaragoza.
 *
 * Modifications Copyright (C) 2026 Shromm Gaind.
 * Added 2026: keyframe-anchored dense map built from depth images.
 *
 * ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
 * License as published by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
 * the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with ORB-SLAM3.
 * If not, see <http://www.gnu.org/licenses/>.
 */

#include "DenseMapping.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <thread>
#include <vector>

#include "Atlas.h"
#include "KeyFrame.h"
#include "Map.h"
#include "StereoDepth.h"
#include "StillWater.h"
#include "Timing.h"
#include "Verbose.h"

namespace ORB_SLAM3 {

namespace {

// A keyframe/sensor pair is given up on once that sensor's depth stream
// has moved this far past the keyframe without a matching image.
constexpr double kGiveUpAfterS = 1.0;

// Tracked motion between a keyframe and a nearby image is only trusted if
// it is small; anything larger means the two poses straddle a map reset.
constexpr float kMaxCompensationTransM = 1.0f;
constexpr float kMaxCompensationRotRad = 0.5f;

// New depth is integrated for this long per cycle before the thread goes
// back to claim images for the keyframes made meanwhile: the image buffer
// only holds a couple of seconds, and a stereo match can be slow.
constexpr double kIntegrateBudgetMs = 250.0;
constexpr double kLeaveBehindBudgetMs = 50.0;

// DenseMapping.sensorN.depthSource: "image" (default) or "stereo".
// Returns false on anything else.
bool readDepthSource(const cv::FileStorage& fs, const std::string& key, bool& stereo)
{
    cv::FileNode node = fs[key];
    if (node.empty())
        return true;
    const std::string value = node.isString() ? node.string() : std::string();
    if (value == "stereo")
        stereo = true;
    else if (value == "image")
        stereo = false;
    else
    {
        std::cerr << "[Dense] " << key << " must be \"image\" or \"stereo\". Using \"image\"." << std::endl;
        return false;
    }
    return true;
}

// A stereo-source sensor needs its baseline to turn disparity into depth.
void checkStereoSource(DenseMapping::Sensor& s, int number)
{
    if (s.stereo_source && !(s.baseline_m > 0.0f))
    {
        std::cerr << "[Dense] Sensor " << number << " has depthSource \"stereo\" but no baseline (DenseMapping.sensor"
                  << number << ".baseline). Using \"image\"." << std::endl;
        s.stereo_source = false;
    }
}

template <typename T>
void readOptional(const cv::FileStorage& fs, const std::string& key, T& value)
{
    cv::FileNode node = fs[key];
    if (!node.empty() && node.isReal())
        value = static_cast<T>(node.real());
    else if (!node.empty() && node.isInt())
        value = static_cast<T>(node.operator int());
}

bool readFloat(const cv::FileStorage& fs, const std::string& a, const std::string& b, float& value)
{
    for (const std::string& key: {a, b})
    {
        cv::FileNode node = fs[key];
        if (!node.empty() && (node.isReal() || node.isInt()))
        {
            value = static_cast<float>(node.real());
            return true;
        }
    }
    return false;
}

// Read a 4x4 rigid transform. Returns false if the key is absent or is not
// a 4x4 matrix with a proper rotation in its upper-left block.
bool readTransform(const cv::FileStorage& fs, const std::string& key, dense_mapping::Pose& T)
{
    cv::FileNode node = fs[key];
    if (node.empty())
        return false;
    cv::Mat m;
    node >> m;
    if (m.rows != 4 || m.cols != 4)
        return false;
    m.convertTo(m, CV_32F);
    Eigen::Matrix3f R;
    Eigen::Vector3f t;
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 3; ++c)
            R(r, c) = m.at<float>(r, c);
        t(r) = m.at<float>(r, 3);
    }
    if (!((R * R.transpose() - Eigen::Matrix3f::Identity()).norm() < 1e-2f) || !(R.determinant() > 0.0f))
        return false;
    // Re-orthonormalise: YAML values are typically given to 6-7 digits.
    T = dense_mapping::Pose::Identity();
    T.linear() = Eigen::Quaternionf(R).normalized().toRotationMatrix();
    T.translation() = t;
    return true;
}

} // namespace

bool DenseMapping::LoadConfig(const std::string& strSettingsFile, dense_mapping::DenseConfig& cfg,
                              std::vector<Sensor>& sensors)
{
    cfg = dense_mapping::DenseConfig();
    sensors.clear();
    cv::FileStorage fs(strSettingsFile, cv::FileStorage::READ);
    if (!fs.isOpened())
        return false;

    int enabled = 0;
    readOptional(fs, "DenseMapping.enabled", enabled);
    cfg.enabled = enabled != 0;
    if (!cfg.enabled)
        return false;

    readOptional(fs, "DenseMapping.decimation", cfg.decimation);
    readOptional(fs, "DenseMapping.minDepth", cfg.min_depth_m);
    readOptional(fs, "DenseMapping.maxDepth", cfg.max_depth_m);
    readOptional(fs, "DenseMapping.depthEdge", cfg.depth_edge);
    readOptional(fs, "DenseMapping.disparitySd", cfg.disparity_sd_px);
    readOptional(fs, "DenseMapping.voxelSize", cfg.voxel_size_m);
    readOptional(fs, "DenseMapping.minVoxelPoints", cfg.min_voxel_points);
    readOptional(fs, "DenseMapping.reintegrateTrans", cfg.reintegrate_trans_m);
    readOptional(fs, "DenseMapping.reintegrateRotDeg", cfg.reintegrate_rot_deg);
    readOptional(fs, "DenseMapping.depthBufferFrames", cfg.depth_buffer_frames);
    readOptional(fs, "DenseMapping.syncTolerance", cfg.depth_sync_tolerance_s);
    readOptional(fs, "DenseMapping.pollPeriodMs", cfg.poll_period_ms);
    readOptional(fs, "DenseMapping.maxReintegrationsPerCycle", cfg.max_reintegrations_per_cycle);
    readOptional(fs, "DenseMapping.reintegrateBudgetMs", cfg.reintegrate_budget_ms);
    {
        int flag = cfg.range_weighting ? 1 : 0;
        readOptional(fs, "DenseMapping.rangeWeighting", flag);
        cfg.range_weighting = flag != 0;
        flag = cfg.motion_compensation ? 1 : 0;
        readOptional(fs, "DenseMapping.motionCompensation", flag);
        cfg.motion_compensation = flag != 0;
    }
    {
        int occupancy = 0;
        readOptional(fs, "DenseMapping.occupancy", occupancy);
        cfg.occupancy = occupancy != 0;
        readOptional(fs, "DenseMapping.occVoxelSize", cfg.occ_voxel_size_m);
        readOptional(fs, "DenseMapping.occRayStride", cfg.occ_ray_stride);
        readOptional(fs, "DenseMapping.occProbHit", cfg.occ_prob_hit);
        readOptional(fs, "DenseMapping.occProbMiss", cfg.occ_prob_miss);
        readOptional(fs, "DenseMapping.occProbMin", cfg.occ_prob_min);
        readOptional(fs, "DenseMapping.occProbMax", cfg.occ_prob_max);
        readOptional(fs, "DenseMapping.occThreshold", cfg.occ_threshold);
        readOptional(fs, "DenseMapping.occSurfaceMargin", cfg.occ_surface_margin);
        readOptional(fs, "DenseMapping.occTooNearHits", cfg.occ_too_near_hits);
        readOptional(fs, "DenseMapping.occDisparityMargin", cfg.occ_disparity_margin_px);
        cfg.occ_ray_stride = std::max(1, cfg.occ_ray_stride);
        readOptional(fs, "DenseMapping.settle", cfg.settle);
        readOptional(fs, "DenseMapping.settleReach", cfg.settle_reach_m);
        readOptional(fs, "DenseMapping.settleLeast", cfg.settle_least_m);
        readOptional(fs, "DenseMapping.settleLeastPoints", cfg.settle_least_points);
        cv::FileNode node = fs["DenseMapping.occSavePath"];
        if (!node.empty() && node.isString())
            cfg.occ_save_path = node.string();
        if (cfg.occupancy && cfg.occ_voxel_size_m <= 0.0f)
        {
            std::cerr << "[Dense] DenseMapping.occVoxelSize must be > 0. Occupancy grid is OFF." << std::endl;
            cfg.occupancy = false;
        }
    }
    {
        cv::FileNode node = fs["DenseMapping.savePath"];
        if (!node.empty() && node.isString())
            cfg.save_path = node.string();
    }

    cfg.decimation = std::max(1, cfg.decimation);
    cfg.depth_buffer_frames = std::max(1, cfg.depth_buffer_frames);
    cfg.poll_period_ms = std::max(1, cfg.poll_period_ms);
    cfg.max_reintegrations_per_cycle = std::max(1, cfg.max_reintegrations_per_cycle);
    cfg.reintegrate_budget_ms = std::max(1, cfg.reintegrate_budget_ms);
    {
        int paths = cfg.stereo_eight_paths ? 8 : 5;
        readOptional(fs, "DenseMapping.stereo.paths", paths);
        cfg.stereo_eight_paths = paths >= 8;
        readOptional(fs, "DenseMapping.stereo.censusSlack", cfg.stereo_census_slack);
        cfg.stereo_census_slack = std::min(255, std::max(0, cfg.stereo_census_slack));
        int refine = cfg.stereo_refine ? 1 : 0;
        readOptional(fs, "DenseMapping.stereo.refine", refine);
        cfg.stereo_refine = refine != 0;
        int coarseToFine = cfg.stereo_coarse_to_fine ? 1 : 0;
        readOptional(fs, "DenseMapping.stereo.coarseToFine", coarseToFine);
        cfg.stereo_coarse_to_fine = coarseToFine != 0;
        readOptional(fs, "DenseMapping.stereo.pyramid", cfg.stereo_pyramid);
        cfg.stereo_pyramid = std::min(6, std::max(1, cfg.stereo_pyramid));
        readOptional(fs, "DenseMapping.stereo.fovea", cfg.stereo_fovea);
        cfg.stereo_fovea = std::min(1.0f, std::max(0.1f, cfg.stereo_fovea));
        int foveaTopOnly = cfg.stereo_fovea_top_only ? 1 : 0;
        readOptional(fs, "DenseMapping.stereo.foveaTopOnly", foveaTopOnly);
        cfg.stereo_fovea_top_only = foveaTopOnly != 0;
        readOptional(fs, "DenseMapping.stereo.denoise", cfg.stereo_denoise);
        readOptional(fs, "DenseMapping.stereo.backlog", cfg.stereo_backlog);
        int stillWater = cfg.stereo_still_water ? 1 : 0;
        readOptional(fs, "DenseMapping.stereo.stillWater", stillWater);
        cfg.stereo_still_water = stillWater != 0;
        {
            cv::FileNode node = fs["DenseMapping.stereo.backend"];
            if (!node.empty() && node.isString())
                cfg.stereo_backend = node.string();
            if (cfg.stereo_backend != "cpu" && cfg.stereo_backend != "sycl")
            {
                std::cout << "[Dense] DenseMapping.stereo.backend \"" << cfg.stereo_backend
                          << "\" is not \"cpu\" or \"sycl\"; using \"cpu\"" << std::endl;
                cfg.stereo_backend = "cpu";
            }
        }
        int rgb = 0; // the same key tells tracking the channel order of the images it is given
        readOptional(fs, "Camera.RGB", rgb);
        cfg.stereo_rgb_order = rgb != 0;
        cfg.stereo_backlog = std::max(1, cfg.stereo_backlog);
    }

    // ---- Sensor 1: the camera SLAM tracks ----
    // Intrinsics: "Camera1.*" in File.version 1.0 settings, "Camera.*" in
    // the older format.
    Sensor primary;
    const bool ok = readFloat(fs, "Camera1.fx", "Camera.fx", primary.K.fx)
                    && readFloat(fs, "Camera1.fy", "Camera.fy", primary.K.fy)
                    && readFloat(fs, "Camera1.cx", "Camera.cx", primary.K.cx)
                    && readFloat(fs, "Camera1.cy", "Camera.cy", primary.K.cy);
    if (!ok || primary.K.fx <= 0.0f || primary.K.fy <= 0.0f || cfg.voxel_size_m <= 0.0f
        || cfg.max_depth_m <= cfg.min_depth_m)
    {
        std::cerr << "[Dense] DenseMapping.enabled is 1 but the settings are unusable "
                  << "(need Camera1.fx/fy/cx/cy, voxelSize > 0, maxDepth > minDepth). Dense mapping is OFF."
                  << std::endl;
        cfg.enabled = false;
        return false;
    }
    primary.min_depth_m = cfg.min_depth_m;
    primary.max_depth_m = cfg.max_depth_m;
    primary.sync_tolerance_s = cfg.depth_sync_tolerance_s;
    readOptional(fs, "DenseMapping.sensor1.minDepth", primary.min_depth_m);
    readOptional(fs, "DenseMapping.sensor1.maxDepth", primary.max_depth_m);
    {
        // Baseline: explicit key, else the stereo extrinsics, else bf / fx.
        dense_mapping::Pose Tc1c2;
        float bf = 0.0f;
        if (readTransform(fs, "Stereo.T_c1_c2", Tc1c2))
            primary.baseline_m = Tc1c2.translation().norm();
        else if (readFloat(fs, "Camera.bf", "Stereo.bf", bf))
            primary.baseline_m = bf / primary.K.fx;
        readOptional(fs, "DenseMapping.sensor1.baseline", primary.baseline_m);
    }
    readDepthSource(fs, "DenseMapping.sensor1.depthSource", primary.stereo_source);
    checkStereoSource(primary, 1);
    sensors.push_back(primary);

    // ---- Sensors 2..N: further depth cameras rigidly mounted to sensor 1 ----
    int numSensors = 1;
    readOptional(fs, "DenseMapping.numSensors", numSensors);
    numSensors = std::min(kMaxSensors, std::max(1, numSensors));
    for (int i = 2; i <= numSensors; ++i)
    {
        const std::string prefix = "DenseMapping.sensor" + std::to_string(i) + ".";
        Sensor s;
        s.K = primary.K; // same model unless overridden
        readOptional(fs, prefix + "fx", s.K.fx);
        readOptional(fs, prefix + "fy", s.K.fy);
        readOptional(fs, prefix + "cx", s.K.cx);
        readOptional(fs, prefix + "cy", s.K.cy);
        s.min_depth_m = cfg.min_depth_m;
        s.max_depth_m = cfg.max_depth_m;
        readOptional(fs, prefix + "minDepth", s.min_depth_m);
        readOptional(fs, prefix + "maxDepth", s.max_depth_m);
        readOptional(fs, prefix + "baseline", s.baseline_m);
        // A second camera is not usually synchronised with the first:
        // accept the nearest image within half a 15 Hz frame by default.
        s.sync_tolerance_s = 0.035;
        readOptional(fs, prefix + "syncTolerance", s.sync_tolerance_s);
        readDepthSource(fs, prefix + "depthSource", s.stereo_source);
        checkStereoSource(s, i);

        if (!readTransform(fs, prefix + "T_c1_s", s.T_c1_s) || s.K.fx <= 0.0f || s.K.fy <= 0.0f
            || s.max_depth_m <= s.min_depth_m)
        {
            std::cerr << "[Dense] Sensor " << i << " is unusable: " << prefix
                      << "T_c1_s must be a 4x4 rigid transform (pose of that sensor's left optical frame in the "
                      << "SLAM camera frame), with fx, fy > 0 and maxDepth > minDepth. Sensors " << i
                      << " and above are ignored." << std::endl;
            break;
        }
        sensors.push_back(s);
    }
    return true;
}

DenseMapping::DenseMapping(Atlas* pAtlas, const dense_mapping::DenseConfig& cfg, const std::vector<Sensor>& sensors)
    : mpAtlas(pAtlas), mCfg(cfg),
      mvSensors(sensors.begin(), sensors.begin() + std::min<std::size_t>(sensors.size(), kMaxSensors)),
      mvStreams(mvSensors.size()), mMap(cfg), mvMatchers(mvSensors.size())
{
    if (Verbose::on)
    {
        std::cout << "[Dense] ON (decimation " << mCfg.decimation << ", voxel " << mCfg.voxel_size_m
                  << " m, occupancy " << (mCfg.occupancy ? "ON" : "OFF");
        if (mCfg.occupancy)
            std::cout << " voxel " << mCfg.occ_voxel_size_m << " m";
        std::cout << ", " << mvSensors.size() << " sensor" << (mvSensors.size() == 1 ? "" : "s") << ")" << std::endl;
        for (std::size_t i = 0; i < mvSensors.size(); ++i)
        {
            const Sensor& s = mvSensors[i];
            const Eigen::Vector3f t = s.T_c1_s.translation();
            std::cout << "[Dense]   sensor " << (i + 1) << ": depth " << s.min_depth_m << "-" << s.max_depth_m
                      << " m" << (s.stereo_source ? " matched here from stereo pairs" : " from depth images")
                      << ", baseline " << s.baseline_m << " m, sync tolerance " << s.sync_tolerance_s
                      << " s, offset from SLAM camera [" << t.x() << " " << t.y() << " " << t.z() << "] m"
                      << std::endl;
        }
    }
    mThread = std::thread(&DenseMapping::Run, this);
}

DenseMapping::~DenseMapping()
{ RequestFinish(); }


int DenseMapping::GetNumSensors() const
{ return static_cast<int>(mvSensors.size()); }

void DenseMapping::SetWorld(const Sophus::SE3f& world_from_slam)
{
    mWorld = world_from_slam;
    mWorldGiven = true;
}

void DenseMapping::KeepWithin(float metres)
{ mKeepWithinM = metres; }

bool DenseMapping::StowTo(const std::string& path)
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    return mMap.stow_to(path);
}

void DenseMapping::RequestFinish()
{
    mbFinishRequested = true;
    if (mThread.joinable())
        mThread.join();
}

void DenseMapping::PushDepth(const cv::Mat& depth, double timestamp, int sensor)
{
    if (depth.empty() || sensor < 0 || sensor >= GetNumSensors())
        return;
    const Sensor& s = mvSensors[static_cast<std::size_t>(sensor)];

    TimedDepth td;
    td.t = timestamp;
    if (depth.type() == CV_32FC1)
        td.frame = dense_mapping::decimate_depth_f32(depth.ptr<float>(0), depth.cols, depth.rows, depth.step, s.K,
                                                     mCfg.decimation, s.min_depth_m, s.max_depth_m, mCfg.depth_edge);
    else if (depth.type() == CV_16UC1)
        td.frame = dense_mapping::decimate_depth_u16(depth.ptr<std::uint16_t>(0), depth.cols, depth.rows, depth.step,
                                                     s.K, mCfg.decimation, s.min_depth_m, s.max_depth_m, mCfg.depth_edge);
    else
    {
        static bool warned = false;
        if (!warned)
        {
            warned = true;
            std::cerr << "[Dense] Unsupported depth image type " << depth.type()
                      << " (need CV_32FC1 metres or CV_16UC1 millimetres). Depth ignored." << std::endl;
        }
        return;
    }

    std::lock_guard<std::mutex> lock(mMutexDepth);
    DepthStream& stream = mvStreams[static_cast<std::size_t>(sensor)];
    ++stream.received;
    stream.newest = std::max(stream.newest, timestamp);
    stream.buffer.push_back(std::move(td));
    while (stream.buffer.size() > static_cast<std::size_t>(mCfg.depth_buffer_frames))
        stream.buffer.pop_front();
}

bool DenseMapping::UsesStereo(int sensor) const
{ return sensor >= 0 && sensor < GetNumSensors() && mvSensors[static_cast<std::size_t>(sensor)].stereo_source; }

void DenseMapping::PushStereo(const cv::Mat& left, const cv::Mat& right, double timestamp, int sensor)
{
    if (!UsesStereo(sensor) || left.empty() || right.empty())
        return;
    {
        std::lock_guard<std::mutex> lock(mMutexDepth);
        for (const TimedDepth& had : mvStreams[static_cast<std::size_t>(sensor)].buffer)
            if (std::abs(had.t - timestamp) < 1e-6 && had.pair.left.empty())
                return;
    }
    const cv::Mat* images[2] = {&left, &right};
    TimedDepth td;
    td.t = timestamp;
    td.pair.width = left.cols;
    td.pair.height = left.rows;
    std::vector<std::uint8_t>* out[2] = {&td.pair.left, &td.pair.right};
    bool usable = left.size() == right.size() && left.cols >= 16 && left.rows >= 16;
    for (int i = 0; i < 2 && usable; ++i)
    {
        cv::Mat grey;
        if (images[i]->type() == CV_8UC1)
            grey = *images[i];
        else if (images[i]->type() == CV_8UC3)
            cv::cvtColor(*images[i], grey, mCfg.stereo_rgb_order ? cv::COLOR_RGB2GRAY : cv::COLOR_BGR2GRAY);
        else if (images[i]->type() == CV_8UC4)
            cv::cvtColor(*images[i], grey, mCfg.stereo_rgb_order ? cv::COLOR_RGBA2GRAY : cv::COLOR_BGRA2GRAY);
        else
            usable = false;
        if (usable)
        {
            out[i]->resize(static_cast<std::size_t>(grey.cols) * grey.rows);
            for (int r = 0; r < grey.rows; ++r)
                std::copy(grey.ptr<std::uint8_t>(r), grey.ptr<std::uint8_t>(r) + grey.cols,
                          out[i]->data() + static_cast<std::size_t>(r) * grey.cols);
        }
    }
    if (!usable)
    {
        static bool warned = false;
        if (!warned)
        {
            warned = true;
            std::cerr << "[Dense] Unusable stereo pair (need two 8-bit grey, BGR or BGRA images of the same size). "
                      << "Pair ignored." << std::endl;
        }
        return;
    }

    std::lock_guard<std::mutex> lock(mMutexDepth);
    DepthStream& stream = mvStreams[static_cast<std::size_t>(sensor)];
    ++stream.received;
    stream.newest = std::max(stream.newest, timestamp);
    stream.buffer.push_back(std::move(td));
    while (stream.buffer.size() > static_cast<std::size_t>(mCfg.depth_buffer_frames))
        stream.buffer.pop_front();
}

void DenseMapping::MatchStereo(Pending& p, const Eigen::Matrix3f* mapFromCamera)
{
    const Sensor& s = mvSensors[static_cast<std::size_t>(p.sensor)];
    std::unique_ptr<dense_mapping::StereoMatcher>& matcher = mvMatchers[static_cast<std::size_t>(p.sensor)];
    if (!matcher || matcher->width() != p.pair.width || matcher->height() != p.pair.height)
    {
        dense_mapping::StereoConfig cfg;
        cfg.eight_paths = mCfg.stereo_eight_paths;
        cfg.census_slack = mCfg.stereo_census_slack;
        cfg.refine = mCfg.stereo_refine;
        cfg.coarse_to_fine = mCfg.stereo_coarse_to_fine;
        cfg.pyramid = mCfg.stereo_pyramid;
        cfg.fovea = mCfg.stereo_fovea;
        cfg.fovea_at_full_size_only = mCfg.stereo_fovea_top_only;
        cfg.denoise = mCfg.stereo_denoise;
        std::unique_ptr<dense_mapping::StereoBackend> device;
        if (mCfg.stereo_backend == "sycl")
        {
            device = dense_mapping::make_sycl_stereo_backend();
            if (!device)
                std::cout << "[Dense]   sensor " << (p.sensor + 1) << ": DenseMapping.stereo.backend is \"sycl\" but "
                          << "this build has no SYCL backend or no GPU was found; matching on the CPU" << std::endl;
        }
        const std::string where = device ? device->name() : "cpu";
        matcher.reset(new dense_mapping::StereoMatcher(p.pair.width, p.pair.height, s.K.fx * s.baseline_m,
                                                       s.min_depth_m, s.max_depth_m, cfg, std::move(device)));
        std::cout << "[Dense]   sensor " << (p.sensor + 1) << ": stereo matcher on " << where << ", "
                  << p.pair.width << "x" << p.pair.height << ", " << matcher->levels() << " disparity levels, "
                  << (cfg.eight_paths ? 8 : 5) << " paths" << (cfg.refine ? ", TV-L1 refined" : "");
        if (cfg.coarse_to_fine)
            std::cout << ", coarse to fine over up to " << cfg.pyramid << " halvings with a fovea of " << cfg.fovea
                      << " of each side";
        if (mCfg.stereo_still_water)
            std::cout << ", still water given its surface once the map's up is known";
        std::cout << std::endl;
    }
    matcher->look_at(s.K.cx + s.K.fx * mLookRight.load(), s.K.cy + s.K.fy * mLookDown.load());
    const Timing::TimePoint tStart = Timing::Now();
    const std::vector<float>* disparity = &matcher->disparity(p.pair.left.data(), p.pair.right.data());
    dense_mapping::StillWaterFound water;
    if (mCfg.stereo_still_water && mapFromCamera)
    {
        if (!mpStillWater)
            mpStillWater.reset(new dense_mapping::StillWater());
        mvWaterDisparity = *disparity;
        water = mpStillWater->fill(p.pair.left.data(), p.pair.width, p.pair.height, s.K, s.K.fx * s.baseline_m,
                                   *mapFromCamera, mvWaterDisparity.data());
        disparity = &mvWaterDisparity;
    }
    const std::vector<float>& depth = matcher->depth_of(*disparity);
    Timing::Add(Timing::DENSE_STEREO, Timing::MsSince(tStart));
    if (water.regions > 0)
    {
        std::lock_guard<std::mutex> lockMap(mMutexMap);
        ++mStats.still_water;
        mStats.still_water_px += static_cast<std::uint64_t>(water.filled_px);
    }

    dense_mapping::DepthFrame frame = dense_mapping::decimate_depth_f32(
        depth.data(), p.pair.width, p.pair.height, static_cast<std::size_t>(p.pair.width) * sizeof(float), s.K,
        mCfg.decimation, s.min_depth_m, s.max_depth_m, mCfg.depth_edge);
    frame.sensor = p.frame.sensor;
    frame.T_cam_sensor = p.frame.T_cam_sensor;
    frame.fb = p.frame.fb;
    p.frame = std::move(frame);
    p.pair = StereoPair();
}

void DenseMapping::LookAt(float right, float down)
{
    mLookRight = right;
    mLookDown = down;
}

void DenseMapping::PushFramePose(double timestamp, const Sophus::SE3f& Tcw)
{
    if (mvSensors.size() < 2 || !mCfg.motion_compensation)
        return; // only a second sensor ever needs it
    const Sophus::SE3f Twc = mWorld * Tcw.inverse();
    dense_mapping::Pose T = dense_mapping::Pose::Identity();
    T.linear() = Twc.rotationMatrix();
    T.translation() = Twc.translation();
    std::lock_guard<std::mutex> lock(mMutexDepth);
    mPoses.push(timestamp, T);
}

void DenseMapping::Run()
{
    auto lastReport = std::chrono::steady_clock::now();
    std::string lastLine;

    while (!mbFinishRequested)
    {
        Step();

        // Every few seconds, whenever anything changed. Printed regardless of
        // System.Verbose when keyframes exist but nothing has been integrated,
        // because that is the case that otherwise fails silently.
        const auto now = std::chrono::steady_clock::now();
        if (now - lastReport > std::chrono::seconds(5))
        {
            lastReport = now;
            const Stats st = GetStats();
            const bool stuck = st.atlas_keyframes > 5 && st.integrated == 0;
            if (Verbose::on || stuck)
            {
                const std::string line = StatusLine();
                if (line != lastLine)
                {
                    lastLine = line;
                    (stuck ? std::cerr : std::cout) << line << std::endl;
                }
            }
        }

        // With depth still waiting to be integrated, go straight round again.
        if (mPending.empty())
            std::this_thread::sleep_for(std::chrono::milliseconds(mCfg.poll_period_ms));
    }
}

DenseMapping::Pairing DenseMapping::PairDepth(int sensor, double tKeyFrame, Pending& p)
{
    dense_mapping::DepthFrame& frame = p.frame;
    bool& compensated = p.compensated;
    bool& uncompensated = p.uncompensated;
    compensated = uncompensated = false;
    const Sensor& s = mvSensors[static_cast<std::size_t>(sensor)];

    std::lock_guard<std::mutex> lock(mMutexDepth);
    DepthStream& stream = mvStreams[static_cast<std::size_t>(sensor)];
    const bool streamMovedOn = stream.newest > tKeyFrame + kGiveUpAfterS;

    auto best = stream.buffer.end();
    double bestDt = s.sync_tolerance_s;
    for (auto it = stream.buffer.begin(); it != stream.buffer.end(); ++it)
    {
        const double dt = std::fabs(it->t - tKeyFrame);
        if (dt <= bestDt)
        {
            bestDt = dt;
            best = it;
        }
    }
    if (best == stream.buffer.end())
        return streamMovedOn ? Pairing::GiveUp : Pairing::Wait;

    // The image was taken bestDt away from the keyframe. Find where the
    // camera was at that moment, relative to where it was at the keyframe.
    dense_mapping::Pose T_kf_cam = dense_mapping::Pose::Identity();
    if (bestDt > 1e-6)
    {
        bool have = false;
        if (mCfg.motion_compensation)
        {
            dense_mapping::Pose rel;
            if (mPoses.relative(tKeyFrame, best->t, rel))
            {
                const float angle = Eigen::AngleAxisf(rel.linear()).angle();
                if (rel.translation().norm() <= kMaxCompensationTransM && std::fabs(angle) <= kMaxCompensationRotRad)
                {
                    T_kf_cam = rel;
                    have = true;
                }
            }
            else if (mPoses.newest() < std::max(tKeyFrame, best->t) && !streamMovedOn)
                return Pairing::Wait; // the frame pose that brackets it has not been tracked yet
        }
        compensated = have;
        uncompensated = !have;
    }

    frame = std::move(best->frame);
    p.pair = std::move(best->pair); // matched into `frame` later, outside this lock
    stream.buffer.erase(best);
    frame.sensor = sensor;
    frame.T_cam_sensor = T_kf_cam * s.T_c1_s;
    frame.fb = (mCfg.range_weighting && s.baseline_m > 0.0f) ? s.K.fx * s.baseline_m : 0.0f;
    return Pairing::Ready;
}

std::unique_lock<std::mutex> DenseMapping::LockForRead()
{
    ++mReadersWaiting;
    std::unique_lock<std::mutex> lock(mMutexMap);
    --mReadersWaiting;
    return lock;
}

void DenseMapping::LetReadersIn()
{
    // A reader stops counting as waiting once it holds the lock, so when
    // this returns the mapper's next lock() queues behind it.
    while (mReadersWaiting.load() > 0 && !mbFinishRequested)
        std::this_thread::sleep_for(std::chrono::microseconds(50));
}

void DenseMapping::Step()
{
    // ---- 1. Snapshot every good keyframe in the Atlas ----
    struct Seen {
        dense_mapping::Pose Twc;
        double t;
        bool current;
    };
    std::unordered_map<std::uint64_t, Seen> seen;
    bool haveNewest = false;
    std::uint64_t newestId = 0;
    Eigen::Vector3f newestAt = Eigen::Vector3f::Zero();

    Map* pCurrent = mpAtlas->GetCurrentMap();
    const bool levelled = pCurrent && pCurrent->isImuInitialized() && pCurrent->GetIniertialBA2();
    mMap.set_settling(levelled);
    const bool upKnown = levelled || mWorldGiven;
    for (Map* pMap: mpAtlas->GetAllMaps())
    {
        if (!pMap)
            continue;
        const bool isCurrent = (pMap == pCurrent);
        for (KeyFrame* pKF: pMap->GetAllKeyFrames())
        {
            if (!pKF || pKF->isBad())
                continue;
            const Sophus::SE3f Twc = mWorld * pKF->GetPoseInverse();
            Seen s;
            s.Twc = dense_mapping::Pose::Identity();
            s.Twc.linear() = Twc.rotationMatrix();
            s.Twc.translation() = Twc.translation();
            s.t = pKF->mTimeStamp;
            s.current = isCurrent;
            seen[pKF->mnId] = s;
            if (isCurrent && (!haveNewest || pKF->mnId >= newestId))
            {
                haveNewest = true;
                newestId = pKF->mnId;
                newestAt = s.Twc.translation();
            }
        }
    }

    // The map lock is taken per operation, never for the whole cycle, so a
    // reader (GetCloud, QueryOccupancy, ...) waits for one scan at most.

    // ---- 2. Drop keyframes that no longer exist (culled, or map reset) ----
    {
        std::lock_guard<std::mutex> lockMap(mMutexMap);
        mStats.atlas_keyframes = seen.size();
        for (std::uint64_t id: mMap.keyframe_ids())
        {
            if (!seen.count(id) && mMap.remove_keyframe(id))
                ++mStats.removed;
        }
    }
    for (auto it = mResolved.begin(); it != mResolved.end();)
        it = seen.count(it->first) ? std::next(it) : mResolved.erase(it);
    const float keepWithin = mKeepWithinM.load();
    const auto beyondReach = [&](const Seen& s) {
        return keepWithin > 0.0f && haveNewest && (s.Twc.translation() - newestAt).norm() > keepWithin;
    };
    if (keepWithin > 0.0f && haveNewest)
    {
        std::vector<std::uint64_t> held;
        {
            std::lock_guard<std::mutex> lockMap(mMutexMap);
            held = mMap.keyframe_ids();
        }
        const Timing::TimePoint tLeave = Timing::Now();
        for (std::uint64_t id: held)
        {
            const auto it = seen.find(id);
            if (it == seen.end() || !beyondReach(it->second))
                continue;
            {
                std::lock_guard<std::mutex> lockMap(mMutexMap);
                if (!mMap.set_active(id, false))
                    continue;
                ++mStats.left_behind;
            }
            LetReadersIn();
            if (mbFinishRequested || Timing::MsSince(tLeave) > kLeaveBehindBudgetMs)
                break;
        }
    }

    // ---- 3a. Claim a depth image for every (keyframe, sensor) still open ----
    // Cheap (depth images were decimated on arrival, stereo pairs are only
    // moved), and done for all of them before any integration: the buffer
    // only holds a couple of seconds, so an image must not wait in it
    // behind the slow work below.
    std::vector<Pending>& pending = mPending;
    pending.erase(std::remove_if(pending.begin(), pending.end(),
                                 [&seen](const Pending& p) { return !seen.count(p.id); }),
                  pending.end()); // carried over, and the keyframe has since been culled
    std::array<std::uint64_t, kMaxSensors> gaveUp{};
    const int numSensors = GetNumSensors();
    const std::uint8_t allResolved = static_cast<std::uint8_t>((1u << numSensors) - 1u);
    for (const auto& kv: seen)
    {
        std::uint8_t& resolved = mResolved[kv.first];
        if (resolved == allResolved)
            continue;

        for (int sensor = 0; sensor < numSensors; ++sensor)
        {
            const std::uint8_t bit = static_cast<std::uint8_t>(1u << sensor);
            if (resolved & bit)
                continue;

            Pending p;
            p.id = kv.first;
            p.sensor = sensor;
            const Pairing pairing = PairDepth(sensor, kv.second.t, p);
            if (pairing == Pairing::Wait)
                continue;
            resolved |= bit;
            if (pairing == Pairing::GiveUp)
                ++gaveUp[static_cast<std::size_t>(sensor)];
            else
                pending.push_back(std::move(p));
        }
    }
    // Newest keyframe first, the SLAM camera's own image before the others: a
    // mapper that is behind maps where the vehicle is, not where it was.
    std::sort(pending.begin(), pending.end(), [](const Pending& a, const Pending& b) {
        return a.id != b.id ? a.id > b.id : a.sensor < b.sensor;
    });
    // A matcher that cannot keep up: give up on the oldest images waiting.
    if (pending.size() > static_cast<std::size_t>(mCfg.stereo_backlog))
    {
        const std::size_t excess = pending.size() - static_cast<std::size_t>(mCfg.stereo_backlog);
        for (std::size_t i = pending.size() - excess; i < pending.size(); ++i)
            ++gaveUp[static_cast<std::size_t>(pending[i].sensor)];
        pending.resize(pending.size() - excess);
        static bool warned = false;
        if (!warned)
        {
            warned = true;
            std::cerr << "[Dense] WARNING: depth is arriving faster than it can be integrated; the oldest keyframes "
                      << "waiting are being skipped (counted as no_depth). With depthSource \"stereo\" on the CPU "
                      << "this is expected at full resolution." << std::endl;
        }
    }
    {
        std::lock_guard<std::mutex> lockMap(mMutexMap);
        for (int sensor = 0; sensor < numSensors; ++sensor)
        {
            mStats.no_depth += gaveUp[static_cast<std::size_t>(sensor)];
            mStats.sensor_no_depth[static_cast<std::size_t>(sensor)] += gaveUp[static_cast<std::size_t>(sensor)];
        }
    }

    // ---- 3b. Integrate them ----
    // For kIntegrateBudgetMs at most (and at least one); the rest wait in
    // mPending for the next cycle, which first claims images again.
    const Timing::TimePoint tIntegrate = Timing::Now();
    std::size_t done = 0;
    for (; done < pending.size(); ++done)
    {
        if (mbFinishRequested)
            return;
        if (done > 0 && Timing::MsSince(tIntegrate) > kIntegrateBudgetMs)
            break;
        Pending& p = pending[done];
        if (!p.pair.left.empty())
        {
            const Seen& s = seen[p.id];
            const Eigen::Matrix3f mapFromCamera = s.Twc.linear() * p.frame.T_cam_sensor.linear();
            MatchStereo(p, upKnown && s.current ? &mapFromCamera : nullptr); // slow, and outside every lock
        }
        {
            std::lock_guard<std::mutex> lockMap(mMutexMap);
            const Seen& s = seen[p.id];
            const Timing::TimePoint tStart = Timing::Now();
            const bool ok = mMap.has_keyframe(p.id) ? mMap.add_scan(p.id, std::move(p.frame))
                                                    : mMap.insert_keyframe(p.id, s.Twc, std::move(p.frame), s.current);
            if (ok) // otherwise the image held no valid depth in range
            {
                Timing::Add(Timing::DENSE_INTEGRATE, Timing::MsSince(tStart));
                ++mStats.integrated;
                ++mStats.sensor_integrated[static_cast<std::size_t>(p.sensor)];
                mStats.motion_compensated += p.compensated;
                mStats.motion_uncompensated += p.uncompensated;
            }
        }
        LetReadersIn();
    }
    pending.erase(pending.begin(), pending.begin() + static_cast<std::ptrdiff_t>(done));

    // ---- 4. Existing keyframes: follow map membership and pose changes ----
    // Bounded per cycle, by count and by time, so that a loop closure, which
    // moves every keyframe at once, is absorbed over several cycles: new
    // keyframes (step 3) are never kept waiting long behind it.
    // Taking keyframes of a non-current map out of the grid is NOT
    // bounded: the two maps have unrelated world frames, so they must
    // never be shown together.
    std::vector<std::uint64_t> ids;
    {
        std::lock_guard<std::mutex> lockMap(mMutexMap);
        ids = mMap.keyframe_ids();
    }
    int budget = mCfg.max_reintegrations_per_cycle;
    const Timing::TimePoint tBudget = Timing::Now();
    for (std::uint64_t id: ids)
    {
        auto it = seen.find(id);
        if (it == seen.end())
            continue;
        const Seen& s = it->second;

        if (!s.current)
        {
            std::lock_guard<std::mutex> lockMap(mMutexMap);
            mMap.set_active(id, false);
            continue;
        }
        if (budget <= 0 || beyondReach(s))
            continue;
        if (Timing::MsSince(tBudget) > static_cast<double>(mCfg.reintegrate_budget_ms))
        {
            budget = 0;
            continue;
        }
        bool worked = false;
        {
            std::lock_guard<std::mutex> lockMap(mMutexMap);
            // Inactive keyframes take the new pose without touching the grid,
            // so update first and activate second.
            const Timing::TimePoint tStart = Timing::Now();
            if (mMap.update_pose(id, s.Twc))
            {
                Timing::Add(Timing::DENSE_REINTEGRATE, Timing::MsSince(tStart));
                ++mStats.reintegrated;
                --budget;
                worked = true;
            }
            if (mMap.set_active(id, true))
            {
                --budget;
                worked = true;
            }
        }
        if (worked)
            LetReadersIn();
    }
}

std::size_t DenseMapping::GetCloud(std::vector<float>& xyz, std::uint64_t* revision, std::uint32_t keepOneIn)
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    if (revision)
        *revision = mMap.revision();
    return mMap.extract_points(xyz, keepOneIn);
}

std::size_t DenseMapping::GetCloudInBox(const Eigen::Vector3f& lo, const Eigen::Vector3f& hi, std::vector<float>& xyz,
                                        std::vector<float>* precision)
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    return mMap.extract_box(lo, hi, xyz, precision);
}

std::uint64_t DenseMapping::GetRevision()
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    return mMap.revision();
}

DenseMapping::Stats DenseMapping::GetStats()
{
    Stats s;
    {
        const std::unique_lock<std::mutex> lock = LockForRead();
        s = mStats;
        s.keyframes = mMap.num_keyframes();
        s.active_keyframes = mMap.num_active_keyframes();
        s.voxels = mMap.num_voxels();
        s.settled = mMap.num_settled();
        s.most_settled_m = mMap.most_settled_m();
        s.stowed = mMap.num_stowed();
        s.occupancy_blocks = mMap.occupancy() ? mMap.occupancy()->num_blocks() : 0;
    }
    std::lock_guard<std::mutex> lock(mMutexDepth);
    s.depth_frames = 0;
    for (std::size_t i = 0; i < mvStreams.size(); ++i)
    {
        s.sensor_depth_frames[i] = mvStreams[i].received;
        s.depth_frames += mvStreams[i].received;
    }
    return s;
}

std::string DenseMapping::StatusLine()
{
    const Stats s = GetStats();
    const std::size_t n = mvSensors.size();
    std::ostringstream os;
    os << "[Dense] depth images " << s.depth_frames << ", atlas keyframes " << s.atlas_keyframes << ", integrated "
       << s.integrated << " (in map " << s.active_keyframes << "/" << s.keyframes << "), reintegrated "
       << s.reintegrated << ", removed " << s.removed << ", no_depth " << s.no_depth << ", left behind " << s.left_behind
       << ", stowed " << s.stowed << ", voxels " << s.voxels;
    if (mCfg.occupancy)
        os << ", occupancy blocks " << s.occupancy_blocks;
    if (mCfg.settle)
        os << ", settled " << s.settled << " (most " << s.most_settled_m << " m)";
    if (mCfg.stereo_still_water)
        os << ", still water in " << s.still_water << " scans (" << s.still_water_px << " px)";
    if (n > 1)
    {
        for (std::size_t i = 0; i < n; ++i)
            os << "\n[Dense]   sensor " << (i + 1) << ": depth images " << s.sensor_depth_frames[i] << ", integrated "
               << s.sensor_integrated[i] << ", no_depth " << s.sensor_no_depth[i];
        os << "\n[Dense]   motion-compensated " << s.motion_compensated << ", placed without compensation "
           << s.motion_uncompensated;
    }
    if (s.atlas_keyframes > 0 && s.integrated == 0)
    {
        if (s.depth_frames == 0)
            os << "\n[Dense] WARNING: no depth image has been received. PushDepth() was never called: "
               << "check that the node's depth topic (camera/depth) is remapped to the real depth topic.";
        else
            os << "\n[Dense] WARNING: depth images arrive but none matches a keyframe. Check that the depth "
               << "stamp equals the left image stamp (DenseMapping.syncTolerance) and that depths fall inside "
               << "[minDepth, maxDepth].";
    }
    for (std::size_t i = 1; i < n; ++i)
        if (s.atlas_keyframes > 5 && s.sensor_depth_frames[i] == 0)
        {
            if (mvSensors[i].stereo_source)
                os << "\n[Dense] WARNING: sensor " << (i + 1) << " has delivered no stereo pair: check that camera/left"
                   << (i + 1) << " and camera/right" << (i + 1) << " are remapped to its image topics.";
            else
                os << "\n[Dense] WARNING: sensor " << (i + 1)
                   << " has delivered no depth image: check that camera/depth" << (i + 1)
                   << " is remapped to its depth topic.";
        }
    return os.str();
}

std::size_t DenseMapping::GetOccupancy(dense_mapping::Occupancy which, std::vector<float>& xyz,
                                       std::uint64_t* revision, std::uint32_t keepOneIn)
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    if (revision)
        *revision = mMap.revision();
    if (!mMap.occupancy())
    {
        xyz.clear();
        return 0;
    }
    return mMap.occupancy()->extract(which, xyz, keepOneIn);
}

dense_mapping::Occupancy DenseMapping::QueryOccupancy(const Eigen::Vector3f& pWorld)
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    return mMap.occupancy() ? mMap.occupancy()->query(pWorld) : dense_mapping::Occupancy::Unknown;
}

void DenseMapping::GetOccupancyBox(const Eigen::Vector3f& lo, int nx, int ny, int nz, std::vector<std::uint8_t>& states,
                                   int minHits)
{
    GetOccupancyBox(lo, nx, ny, nz, states, minHits, nullptr);
}

void DenseMapping::GetOccupancyBox(const Eigen::Vector3f& lo, int nx, int ny, int nz, std::vector<std::uint8_t>& states,
                                   int minHits, std::vector<std::uint16_t>* counts)
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    if (const dense_mapping::OccupancyGrid* grid = mMap.occupancy())
    {
        grid->box(lo, nx, ny, nz, states, minHits, counts);
        return;
    }
    states.assign(static_cast<std::size_t>(std::max(0, nx)) * std::max(0, ny) * std::max(0, nz), 0);
    if (counts)
        counts->assign(states.size() * 2, 0);
}

void DenseMapping::LogScans(const std::string& path)
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    mScanLog.open(path, std::ios::binary);
    mMap.log_scans(mScanLog.is_open() ? &mScanLog : nullptr);
}

void DenseMapping::MarkScans(std::uint64_t stamp)
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    mMap.mark_scans(stamp);
}

bool DenseMapping::SaveOccupancyPLY(const std::string& path)
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    return mMap.occupancy() && mMap.occupancy()->save_ply(path);
}

bool DenseMapping::SavePLY(const std::string& path)
{
    const std::unique_lock<std::mutex> lock = LockForRead();
    return mMap.save_ply(path);
}

} // namespace ORB_SLAM3
