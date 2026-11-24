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
#include <sstream>
#include <thread>
#include <vector>

#include "Atlas.h"
#include "KeyFrame.h"
#include "Map.h"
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
        cfg.occ_ray_stride = std::max(1, cfg.occ_ray_stride);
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
      mvStreams(mvSensors.size()), mMap(cfg)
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
                      << " m, baseline " << s.baseline_m << " m, sync tolerance " << s.sync_tolerance_s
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
                                                     mCfg.decimation, s.min_depth_m, s.max_depth_m);
    else if (depth.type() == CV_16UC1)
        td.frame = dense_mapping::decimate_depth_u16(depth.ptr<std::uint16_t>(0), depth.cols, depth.rows, depth.step,
                                                     s.K, mCfg.decimation, s.min_depth_m, s.max_depth_m);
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

void DenseMapping::PushFramePose(double timestamp, const Sophus::SE3f& Tcw)
{
    if (mvSensors.size() < 2 || !mCfg.motion_compensation)
        return; // only a second sensor ever needs it
    const Sophus::SE3f Twc = Tcw.inverse();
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

        std::this_thread::sleep_for(std::chrono::milliseconds(mCfg.poll_period_ms));
    }
}

DenseMapping::Pairing DenseMapping::PairDepth(int sensor, double tKeyFrame, dense_mapping::DepthFrame& frame,
                                              bool& compensated, bool& uncompensated)
{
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

    Map* pCurrent = mpAtlas->GetCurrentMap();
    for (Map* pMap: mpAtlas->GetAllMaps())
    {
        if (!pMap)
            continue;
        const bool isCurrent = (pMap == pCurrent);
        for (KeyFrame* pKF: pMap->GetAllKeyFrames())
        {
            if (!pKF || pKF->isBad())
                continue;
            const Sophus::SE3f Twc = pKF->GetPoseInverse();
            Seen s;
            s.Twc = dense_mapping::Pose::Identity();
            s.Twc.linear() = Twc.rotationMatrix();
            s.Twc.translation() = Twc.translation();
            s.t = pKF->mTimeStamp;
            s.current = isCurrent;
            seen[pKF->mnId] = s;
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

    // ---- 3a. Claim a depth image for every (keyframe, sensor) still open ----
    // Cheap (the images were decimated on arrival), and done for all of them
    // before any integration: the depth buffer only holds a couple of
    // seconds, so an image must not wait in it behind the slow work below.
    struct Pending {
        std::uint64_t id;
        int sensor;
        dense_mapping::DepthFrame frame;
        bool compensated;
        bool uncompensated;
    };
    std::vector<Pending> pending;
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
            const Pairing pairing = PairDepth(sensor, kv.second.t, p.frame, p.compensated, p.uncompensated);
            if (pairing == Pairing::Wait)
                continue;
            resolved |= bit;
            if (pairing == Pairing::GiveUp)
                ++gaveUp[static_cast<std::size_t>(sensor)];
            else
                pending.push_back(std::move(p));
        }
    }
    // Oldest keyframe first, the SLAM camera's own image before the others.
    std::sort(pending.begin(), pending.end(), [](const Pending& a, const Pending& b) {
        return a.id != b.id ? a.id < b.id : a.sensor < b.sensor;
    });
    {
        std::lock_guard<std::mutex> lockMap(mMutexMap);
        for (int sensor = 0; sensor < numSensors; ++sensor)
        {
            mStats.no_depth += gaveUp[static_cast<std::size_t>(sensor)];
            mStats.sensor_no_depth[static_cast<std::size_t>(sensor)] += gaveUp[static_cast<std::size_t>(sensor)];
        }
    }

    // ---- 3b. Integrate them ----
    for (Pending& p: pending)
    {
        if (mbFinishRequested)
            return;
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
        if (budget <= 0)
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
       << s.reintegrated << ", removed " << s.removed << ", no_depth " << s.no_depth << ", voxels " << s.voxels;
    if (mCfg.occupancy)
        os << ", occupancy blocks " << s.occupancy_blocks;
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
            os << "\n[Dense] WARNING: sensor " << (i + 1) << " has delivered no depth image: check that camera/depth"
               << (i + 1) << " is remapped to its depth topic.";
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
