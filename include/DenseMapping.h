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

// Dense mapping thread: the glue between ORB-SLAM3 and dense_mapping::DenseMap.
//
// It never touches Tracking, LocalMapping or LoopClosing. The caller hands
// it depth images with PushDepth(); the thread polls the Atlas, pairs each
// new keyframe with the depth image of the same timestamp, and keeps the
// dense map in step with the keyframes' current poses:
//
//   new keyframe              -> integrate its depth
//   keyframe pose changed     -> re-integrate (local BA, loop closure, merge)
//   keyframe culled           -> remove
//   keyframe in another map   -> keep its depth, take it out of the grid
//
// It is only constructed when DenseMapping.enabled is 1 in the settings
// file; otherwise System::GetDenseMapper() returns nullptr and the rest of
// the system behaves exactly as it did before this module existed.

#ifndef DENSEMAPPING_H
#define DENSEMAPPING_H

#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <opencv2/core/core.hpp>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "DenseMap.h"
#include "OccupancyGrid.h"

namespace ORB_SLAM3 {

class Atlas;

class DenseMapping {
public:
    struct Stats {
        std::size_t keyframes = 0;        // keyframes holding depth
        std::size_t active_keyframes = 0; // of those, in the current map
        std::size_t voxels = 0;
        std::size_t occupancy_blocks = 0; // 8x8x8 blocks in the occupancy grid (0 when it is off)
        std::uint64_t integrated = 0;     // keyframes integrated so far
        std::uint64_t reintegrated = 0;   // pose-change re-integrations so far
        std::uint64_t removed = 0;        // culled keyframes removed
        std::uint64_t no_depth = 0;       // keyframes given up on: no depth image matched
        std::uint64_t depth_frames = 0;   // depth images received
        std::size_t atlas_keyframes = 0;  // keyframes seen in the Atlas at the last poll
    };

    // Read the DenseMapping.* keys and the left camera intrinsics from an
    // ORB-SLAM3 settings file. Returns false if dense mapping is disabled
    // or the file lacks what it needs (the reason is printed in that case).
    static bool LoadConfig(const std::string& strSettingsFile, dense_mapping::DenseConfig& cfg,
                           dense_mapping::Intrinsics& K);

    // Starts the mapping thread.
    DenseMapping(Atlas* pAtlas, const dense_mapping::DenseConfig& cfg, const dense_mapping::Intrinsics& K);
    ~DenseMapping();

    // Hand over the depth image registered to the left rectified image
    // that was (or is about to be) passed to System::TrackStereo with the
    // same timestamp. CV_32FC1 is metres (NaN = invalid); CV_16UC1 is
    // millimetres (0 = invalid). Cheap: decimates and returns. Safe to
    // call from any thread.
    void PushDepth(const cv::Mat& depth, double timestamp);

    // Copy out the dense cloud of the current map as x,y,z triples in the
    // ORB-SLAM3 world frame. Returns the number of points.
    std::size_t GetCloud(std::vector<float>& xyz, std::uint64_t* revision = nullptr);

    // Changes whenever the cloud does; lets a publisher skip unchanged maps.
    std::uint64_t GetRevision();

    Stats GetStats();
    // One-line summary of the counters, with the likely cause when the map is empty.
    std::string StatusLine();
    bool SavePLY(const std::string& path);

    // ---- Occupancy grid (only when DenseMapping.occupancy is 1) ----
    bool HasOccupancy() const { return mCfg.occupancy; }

    // Centres of the voxels in the given state (Free or Occupied) of the
    // current map, as x,y,z triples in the ORB-SLAM3 world frame. Returns
    // the number of voxels; 0 when the grid is off.
    std::size_t GetOccupancy(dense_mapping::Occupancy which, std::vector<float>& xyz,
                             std::uint64_t* revision = nullptr);

    // State of the voxel containing a point given in the ORB-SLAM3 world
    // frame. Unknown when the grid is off or the voxel was never observed.
    dense_mapping::Occupancy QueryOccupancy(const Eigen::Vector3f& pWorld);

    float GetOccupancyVoxelSize() const { return mCfg.occ_voxel_size_m; }
    bool SaveOccupancyPLY(const std::string& path);
    const dense_mapping::DenseConfig& GetConfig() const { return mCfg; }

    // Stop the thread and wait for it. Called by System::Shutdown.
    void RequestFinish();

private:
    void Run();
    void Step();

    struct TimedDepth {
        double t = 0.0;
        dense_mapping::DepthFrame frame;
    };

    Atlas* mpAtlas;
    const dense_mapping::DenseConfig mCfg;
    const dense_mapping::Intrinsics mK;

    // Recent depth frames awaiting their keyframe.
    std::mutex mMutexDepth;
    std::deque<TimedDepth> mDepthBuffer;
    double mNewestDepthTime = -1.0;
    std::uint64_t mnDepthFrames = 0;

    // The map and its bookkeeping.
    std::mutex mMutexMap;
    dense_mapping::DenseMap mMap;
    std::unordered_set<std::uint64_t> msNoDepth; // keyframes we gave up on
    Stats mStats;

    std::atomic<bool> mbFinishRequested{false};
    std::thread mThread;
};

} // namespace ORB_SLAM3

#endif // DENSEMAPPING_H
