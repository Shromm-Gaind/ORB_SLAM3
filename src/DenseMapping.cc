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

#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <unordered_map>

#include "Atlas.h"
#include "KeyFrame.h"
#include "Map.h"
#include "Timing.h"
#include "Verbose.h"

namespace ORB_SLAM3 {

namespace {

// A keyframe is given up on once the depth stream has moved this far
// past its timestamp without a matching image turning up.
constexpr double kGiveUpAfterS = 1.0;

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

} // namespace

bool DenseMapping::LoadConfig(const std::string& strSettingsFile, dense_mapping::DenseConfig& cfg,
                              dense_mapping::Intrinsics& K)
{
    cfg = dense_mapping::DenseConfig();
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

    // Left camera intrinsics: "Camera1.*" in File.version 1.0 settings,
    // "Camera.*" in the older format.
    const bool ok = readFloat(fs, "Camera1.fx", "Camera.fx", K.fx) && readFloat(fs, "Camera1.fy", "Camera.fy", K.fy)
                    && readFloat(fs, "Camera1.cx", "Camera.cx", K.cx)
                    && readFloat(fs, "Camera1.cy", "Camera.cy", K.cy);
    if (!ok || K.fx <= 0.0f || K.fy <= 0.0f || cfg.voxel_size_m <= 0.0f || cfg.max_depth_m <= cfg.min_depth_m)
    {
        std::cerr << "[Dense] DenseMapping.enabled is 1 but the settings are unusable "
                  << "(need Camera1.fx/fy/cx/cy, voxelSize > 0, maxDepth > minDepth). Dense mapping is OFF."
                  << std::endl;
        cfg.enabled = false;
        return false;
    }
    return true;
}

DenseMapping::DenseMapping(Atlas* pAtlas, const dense_mapping::DenseConfig& cfg, const dense_mapping::Intrinsics& K)
    : mpAtlas(pAtlas), mCfg(cfg), mK(K), mMap(cfg)
{
    if (Verbose::on)
        std::cout << "[Dense] ON (decimation " << mCfg.decimation << ", depth " << mCfg.min_depth_m << "-"
                  << mCfg.max_depth_m << " m, voxel " << mCfg.voxel_size_m << " m, occupancy "
                  << (mCfg.occupancy ? "ON" : "OFF") << (mCfg.occupancy ? " voxel " : "")
                  << (mCfg.occupancy ? std::to_string(mCfg.occ_voxel_size_m) : std::string()) << ")" << std::endl;
    mThread = std::thread(&DenseMapping::Run, this);
}

DenseMapping::~DenseMapping()
{ RequestFinish(); }

void DenseMapping::RequestFinish()
{
    mbFinishRequested = true;
    if (mThread.joinable())
        mThread.join();
}

void DenseMapping::PushDepth(const cv::Mat& depth, double timestamp)
{
    if (depth.empty())
        return;

    TimedDepth td;
    td.t = timestamp;
    if (depth.type() == CV_32FC1)
        td.frame = dense_mapping::decimate_depth_f32(depth.ptr<float>(0), depth.cols, depth.rows, depth.step, mK, mCfg);
    else if (depth.type() == CV_16UC1)
        td.frame = dense_mapping::decimate_depth_u16(depth.ptr<std::uint16_t>(0), depth.cols, depth.rows, depth.step,
                                                     mK, mCfg);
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
    ++mnDepthFrames;
    mNewestDepthTime = std::max(mNewestDepthTime, timestamp);
    mDepthBuffer.push_back(std::move(td));
    while (mDepthBuffer.size() > static_cast<std::size_t>(mCfg.depth_buffer_frames))
        mDepthBuffer.pop_front();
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

    std::lock_guard<std::mutex> lockMap(mMutexMap);
    mStats.atlas_keyframes = seen.size();

    // ---- 2. Drop keyframes that no longer exist (culled, or map reset) ----
    for (std::uint64_t id: mMap.keyframe_ids())
    {
        if (!seen.count(id) && mMap.remove_keyframe(id))
            ++mStats.removed;
    }
    for (auto it = msNoDepth.begin(); it != msNoDepth.end();)
        it = seen.count(*it) ? std::next(it) : msNoDepth.erase(it);

    // ---- 3. New keyframes: pair with the depth image of the same time ----
    for (const auto& kv: seen)
    {
        const std::uint64_t id = kv.first;
        const Seen& s = kv.second;
        if (mMap.has_keyframe(id) || msNoDepth.count(id))
            continue;

        dense_mapping::DepthFrame frame;
        bool found = false;
        bool giveUp = false;
        {
            std::lock_guard<std::mutex> lockDepth(mMutexDepth);
            auto best = mDepthBuffer.end();
            double bestDt = mCfg.depth_sync_tolerance_s;
            for (auto it = mDepthBuffer.begin(); it != mDepthBuffer.end(); ++it)
            {
                const double dt = std::fabs(it->t - s.t);
                if (dt <= bestDt)
                {
                    bestDt = dt;
                    best = it;
                }
            }
            if (best != mDepthBuffer.end())
            {
                frame = std::move(best->frame);
                mDepthBuffer.erase(best);
                found = true;
            }
            else if (mNewestDepthTime > s.t + kGiveUpAfterS)
                giveUp = true;
        }

        if (found)
        {
            const Timing::TimePoint tStart = Timing::Now();
            if (mMap.insert_keyframe(id, s.Twc, std::move(frame), s.current))
            {
                Timing::Add(Timing::DENSE_INTEGRATE, Timing::MsSince(tStart));
                ++mStats.integrated;
            }
            else
                msNoDepth.insert(id); // image held no valid depth
        }
        else if (giveUp)
        {
            msNoDepth.insert(id);
            ++mStats.no_depth;
        }
    }

    // ---- 4. Existing keyframes: follow map membership and pose changes ----
    // Bounded per cycle so that a loop closure, which moves every
    // keyframe at once, is absorbed over several cycles instead of
    // holding the map lock for seconds.
    // Taking keyframes of a non-current map out of the grid is NOT
    // bounded: the two maps have unrelated world frames, so they must
    // never be shown together.
    int budget = mCfg.max_reintegrations_per_cycle;
    for (std::uint64_t id: mMap.keyframe_ids())
    {
        auto it = seen.find(id);
        if (it == seen.end())
            continue;
        const Seen& s = it->second;

        if (!s.current)
        {
            mMap.set_active(id, false);
            continue;
        }
        if (budget <= 0)
            continue;
        // Inactive keyframes take the new pose without touching the grid,
        // so update first and activate second.
        const Timing::TimePoint tStart = Timing::Now();
        if (mMap.update_pose(id, s.Twc))
        {
            Timing::Add(Timing::DENSE_REINTEGRATE, Timing::MsSince(tStart));
            ++mStats.reintegrated;
            --budget;
        }
        if (mMap.set_active(id, true))
            --budget;
    }
}

std::size_t DenseMapping::GetCloud(std::vector<float>& xyz, std::uint64_t* revision)
{
    std::lock_guard<std::mutex> lock(mMutexMap);
    if (revision)
        *revision = mMap.revision();
    return mMap.extract_points(xyz);
}

std::uint64_t DenseMapping::GetRevision()
{
    std::lock_guard<std::mutex> lock(mMutexMap);
    return mMap.revision();
}

DenseMapping::Stats DenseMapping::GetStats()
{
    Stats s;
    {
        std::lock_guard<std::mutex> lock(mMutexMap);
        s = mStats;
        s.keyframes = mMap.num_keyframes();
        s.active_keyframes = mMap.num_active_keyframes();
        s.voxels = mMap.num_voxels();
        s.occupancy_blocks = mMap.occupancy() ? mMap.occupancy()->num_blocks() : 0;
    }
    std::lock_guard<std::mutex> lock(mMutexDepth);
    s.depth_frames = mnDepthFrames;
    return s;
}

std::string DenseMapping::StatusLine()
{
    const Stats s = GetStats();
    std::ostringstream os;
    os << "[Dense] depth images " << s.depth_frames << ", atlas keyframes " << s.atlas_keyframes << ", integrated "
       << s.integrated << " (in map " << s.active_keyframes << "/" << s.keyframes << "), reintegrated "
       << s.reintegrated << ", removed " << s.removed << ", no_depth " << s.no_depth << ", voxels " << s.voxels;
    if (mCfg.occupancy)
        os << ", occupancy blocks " << s.occupancy_blocks;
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
    return os.str();
}

std::size_t DenseMapping::GetOccupancy(dense_mapping::Occupancy which, std::vector<float>& xyz,
                                       std::uint64_t* revision)
{
    std::lock_guard<std::mutex> lock(mMutexMap);
    if (revision)
        *revision = mMap.revision();
    if (!mMap.occupancy())
    {
        xyz.clear();
        return 0;
    }
    return mMap.occupancy()->extract(which, xyz);
}

dense_mapping::Occupancy DenseMapping::QueryOccupancy(const Eigen::Vector3f& pWorld)
{
    std::lock_guard<std::mutex> lock(mMutexMap);
    return mMap.occupancy() ? mMap.occupancy()->query(pWorld) : dense_mapping::Occupancy::Unknown;
}

bool DenseMapping::SaveOccupancyPLY(const std::string& path)
{
    std::lock_guard<std::mutex> lock(mMutexMap);
    return mMap.occupancy() && mMap.occupancy()->save_ply(path);
}

bool DenseMapping::SavePLY(const std::string& path)
{
    std::lock_guard<std::mutex> lock(mMutexMap);
    return mMap.save_ply(path);
}

} // namespace ORB_SLAM3
