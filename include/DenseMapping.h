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
// it depth images with PushDepth(), or, for a sensor whose depthSource is
// "stereo", rectified image pairs with PushStereo(), which it matches into
// depth itself (StereoDepth.h) for the frames that become keyframes only.
// The thread polls the Atlas, pairs each
// new keyframe with the depth image of the same timestamp, and keeps the
// dense map in step with the keyframes' current poses:
//
//   new keyframe              -> integrate its depth
//   keyframe pose changed     -> re-integrate (local BA, loop closure, merge)
//   keyframe culled           -> remove
//   keyframe in another map   -> keep its depth, take it out of the grid
//
// Several depth sensors can feed one map. Sensor 1 is the camera SLAM
// tracks. Each further sensor has a fixed mounting transform to it, its
// own intrinsics, depth range and baseline, and is paired with a keyframe
// by nearest timestamp. If its image was not taken at the keyframe's
// instant, the camera's tracked motion over that interval (PushFramePose)
// is composed into the transform, so the image is placed where the sensor
// actually was.
//
// It is only constructed when DenseMapping.enabled is 1 in the settings
// file; otherwise System::GetDenseMapper() returns nullptr and the rest of
// the system behaves exactly as it did before this module existed.

#ifndef DENSEMAPPING_H
#define DENSEMAPPING_H

#include <fstream>
#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <opencv2/core/core.hpp>
#include <sophus/se3.hpp>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "DenseMap.h"
#include "OccupancyGrid.h"
#include "PoseBuffer.h"

namespace dense_mapping {
class StereoMatcher;
class StillWater;
}

namespace ORB_SLAM3 {

class Atlas;

class DenseMapping {
public:
    static constexpr int kMaxSensors = 4;

    // One depth sensor. Index 0 is the camera SLAM tracks.
    struct Sensor {
        dense_mapping::Intrinsics K;
        // Pose of this sensor's (left, rectified) optical frame in the SLAM
        // camera's optical frame. Identity for sensor index 0.
        dense_mapping::Pose T_c1_s = dense_mapping::Pose::Identity();
        float min_depth_m = 0.2f;
        float max_depth_m = 8.0f;
        float baseline_m = 0.0f;     // stereo baseline; 0 = unknown (no range weighting)
        double sync_tolerance_s = 0.005; // max |t_depth - t_keyframe|
        // Where this sensor's depth comes from: false = depth images handed
        // in with PushDepth (a depth camera's SDK, another node); true =
        // matched here from the rectified pairs handed in with PushStereo.
        bool stereo_source = false;
    };

    struct Stats {
        std::size_t keyframes = 0;        // keyframes holding depth
        std::size_t active_keyframes = 0; // of those, in the current map
        std::size_t voxels = 0;
        std::size_t occupancy_blocks = 0; // 8x8x8 blocks in the occupancy grid (0 when it is off)
        std::uint64_t integrated = 0;     // depth frames integrated so far, all sensors
        std::uint64_t reintegrated = 0;   // pose-change re-integrations so far
        std::uint64_t removed = 0;        // culled keyframes removed
        std::uint64_t no_depth = 0;       // keyframe/sensor pairs given up on: no depth image matched
        std::uint64_t depth_frames = 0;   // depth images received, all sensors
        std::size_t atlas_keyframes = 0;  // keyframes seen in the Atlas at the last poll
        // Per sensor.
        std::array<std::uint64_t, kMaxSensors> sensor_depth_frames{};
        std::array<std::uint64_t, kMaxSensors> sensor_integrated{};
        std::array<std::uint64_t, kMaxSensors> sensor_no_depth{};
        // Frames whose time differed from the keyframe's and that were
        // placed using tracked motion / without it (motion unavailable).
        std::uint64_t motion_compensated = 0;
        std::uint64_t motion_uncompensated = 0;
        // Scans put in raised or lowered to lie on the map's ground, and the most of it (m).
        std::uint64_t settled = 0;
        float most_settled_m = 0.0f;
        std::uint64_t left_behind = 0;    // times a keyframe was taken out for lying farther than KeepWithin
        std::size_t stowed = 0;           // keyframes whose depth is in the stow file alone
        std::uint64_t still_water = 0;    // matched pairs in which still water was found (stereo.stillWater)
        std::uint64_t still_water_px = 0; // pixels of them given the water's surface in place of what it reflects
    };

    // Read the DenseMapping.* keys and the camera intrinsics from an
    // ORB-SLAM3 settings file. Returns false if dense mapping is disabled
    // or the file lacks what it needs (the reason is printed in that case).
    static bool LoadConfig(const std::string& strSettingsFile, dense_mapping::DenseConfig& cfg,
                           std::vector<Sensor>& sensors);

    // Starts the mapping thread.
    DenseMapping(Atlas* pAtlas, const dense_mapping::DenseConfig& cfg, const std::vector<Sensor>& sensors);
    ~DenseMapping();

    // Defined in the library, not inline: callers built with other compiler
    // flags must not compute anything from this class's containers.
    int GetNumSensors() const;

    // The map's frame in place of SLAM's world: every keyframe's pose is taken through this. For
    // a map without an IMU, whose world is its first camera and not upright; before the first frame.
    // The frame given is taken to have its z up.
    void SetWorld(const Sophus::SE3f& world_from_slam);

    // Keyframes farther than this from the newest are taken out of the grids and keep their depth,
    // so that the map's size and the cost of reading it follow the reach and not the distance
    // driven; one the vehicle comes back within reach of is put in again at the pose it has by
    // then. 0 (the default) keeps every keyframe in.
    void KeepWithin(float metres);

    // The depth of keyframes out of the grids is kept in this file and not in memory.
    bool StowTo(const std::string& path);

    // Hand over a depth image from the given sensor (0 = the SLAM camera),
    // registered to that sensor's left rectified image. For sensor 0 the
    // timestamp must be the one given to System::TrackStereo for the same
    // frame. CV_32FC1 is metres (NaN = invalid); CV_16UC1 is millimetres
    // (0 = invalid). Cheap: decimates and returns. Safe to call from any
    // thread. A sensor whose depthSource is "stereo" takes one too: a
    // pair of the same time is then not matched.
    void PushDepth(const cv::Mat& depth, double timestamp, int sensor = 0);

    // Whether the given sensor's depth is matched here (depthSource "stereo").
    bool UsesStereo(int sensor) const;

    // Hand over a rectified pair from a sensor whose depthSource is
    // "stereo" (ignored for any other). Grey or colour, 8 bits a channel,
    // both the same size, rows aligned. System::TrackStereo does this for
    // sensor 0. Cheap: converts to grey, copies and returns; the matching
    // happens on the dense mapping thread, and only for the pairs that
    // end up belonging to a keyframe. Safe to call from any thread.
    void PushStereo(const cv::Mat& left, const cv::Mat& right, double timestamp, int sensor = 0);

    // Pose of a successfully tracked frame. Called by System after every
    // TrackStereo / TrackRGBD; used only to move a second sensor's image
    // from its own exposure time to the keyframe's.
    void PushFramePose(double timestamp, const Sophus::SE3f& Tcw);

    // Where the stereo matchers' foveas look from now on: the tangents of
    // the angles right of and below the first sensor's axis, taken as each
    // other sensor's own.
    void LookAt(float right, float down);

    // Copy out the dense cloud of the current map as x,y,z triples in the
    // ORB-SLAM3 world frame. Returns the number of points.
    // keepOneIn > 1 returns about one voxel in that many (always the same
    // ones), for display; GetOccupancy takes it too.
    std::size_t GetCloud(std::vector<float>& xyz, std::uint64_t* revision = nullptr, std::uint32_t keepOneIn = 1);

    // The dense cloud's points inside the box lo <= p < hi of the ORB-SLAM3
    // world frame, as x,y,z triples. Returns the number of points.
    std::size_t GetCloudInBox(const Eigen::Vector3f& lo, const Eigen::Vector3f& hi, std::vector<float>& xyz,
                              std::vector<float>* precision = nullptr);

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
                             std::uint64_t* revision = nullptr, std::uint32_t keepOneIn = 1);

    // State of the voxel containing a point given in the ORB-SLAM3 world
    // frame. Unknown when the grid is off or the voxel was never observed.
    dense_mapping::Occupancy QueryOccupancy(const Eigen::Vector3f& pWorld);

    // The states of a box of the grid's voxels, nx by ny by nz from the
    // voxel that contains `lo` (ORB-SLAM3 world frame), as Occupancy
    // values with z innermost: states[(ix * ny + iy) * nz + iz]. With
    // minHits above 1, an occupied voxel fewer scans than that have hit is
    // given as Free.
    void GetOccupancyBox(const Eigen::Vector3f& lo, int nx, int ny, int nz, std::vector<std::uint8_t>& states,
                         int minHits, std::vector<std::uint16_t>* counts);
    void GetOccupancyBox(const Eigen::Vector3f& lo, int nx, int ny, int nz, std::vector<std::uint8_t>& states,
                         int minHits = 1);

    float GetOccupancyVoxelSize() const { return mCfg.occ_voxel_size_m; }
    float GetVoxelSize() const { return mCfg.voxel_size_m; }
    bool SaveOccupancyPLY(const std::string& path);

    // Every scan from here on written to `path` as the map takes it or gives it back
    // (DenseMap::log_scans), and `stamp` written between them.
    void LogScans(const std::string& path);
    void MarkScans(std::uint64_t stamp);
    const dense_mapping::DenseConfig& GetConfig() const { return mCfg; }

    // Stop the thread and wait for it. Called by System::Shutdown.
    void RequestFinish();

private:
    void Run();
    void Step();

    // A rectified pair awaiting the matcher, as 8-bit grey.
    struct StereoPair {
        int width = 0, height = 0;
        std::vector<std::uint8_t> left, right;
    };
    struct TimedDepth {
        double t = 0.0;
        dense_mapping::DepthFrame frame; // depthSource "image"
        StereoPair pair;                 // depthSource "stereo"
    };
    // Recent depth frames of one sensor, awaiting their keyframe.
    struct DepthStream {
        std::deque<TimedDepth> buffer;
        double newest = -1.0;
        std::uint64_t received = 0;
    };

    // What Step() should do about one (keyframe, sensor) pair this cycle.
    enum class Pairing { Wait, GiveUp, Ready };
    // A (keyframe, sensor) pair's claimed depth, waiting to be integrated.
    // Holds either the depth frame or the stereo pair to match it from.
    struct Pending {
        std::uint64_t id = 0;
        int sensor = 0;
        dense_mapping::DepthFrame frame;
        StereoPair pair;
        bool compensated = false;
        bool uncompensated = false;
    };
    Pairing PairDepth(int sensor, double tKeyFrame, Pending& p);
    // Turn p.pair into p.frame. Dense mapping thread only. `up`, where the map's up is known, is that
    // direction in the sensor's optical frame.
    void MatchStereo(Pending& p, const Eigen::Matrix3f* mapFromCamera);

    Atlas* mpAtlas;
    const dense_mapping::DenseConfig mCfg;
    const std::vector<Sensor> mvSensors;
    Sophus::SE3f mWorld;
    bool mWorldGiven = false;
    std::atomic<float> mKeepWithinM{0.0f};

    std::mutex mMutexDepth; // guards mvStreams and mPoses
    std::vector<DepthStream> mvStreams;
    dense_mapping::PoseBuffer mPoses;

    // The map and its bookkeeping.
    std::mutex mMutexMap;
    // std::mutex is not fair: the mapper releases and retakes the map lock
    // back to back for a whole cycle, and a reader blocked on it would
    // otherwise only get in when the cycle ends. Readers announce themselves
    // (LockForRead) and the mapper steps aside between scans (LetReadersIn).
    std::atomic<int> mReadersWaiting{0};
    std::unique_lock<std::mutex> LockForRead();
    void LetReadersIn();
    dense_mapping::DenseMap mMap;
    std::ofstream mScanLog;
    // Per keyframe, one bit per sensor: set once that sensor's depth has
    // been integrated or given up on.
    std::unordered_map<std::uint64_t, std::uint8_t> mResolved;
    // Claimed and not yet integrated, newest keyframe first. Carried from
    // one cycle to the next when a cycle's time runs out. Thread-private.
    std::vector<Pending> mPending;
    // One matcher per stereo-source sensor, made on its first pair.
    // Thread-private.
    std::vector<std::unique_ptr<dense_mapping::StereoMatcher>> mvMatchers;
    std::unique_ptr<dense_mapping::StillWater> mpStillWater;
    std::vector<float> mvWaterDisparity;
    std::atomic<float> mLookRight{0.0f}, mLookDown{0.0f};
    Stats mStats;

    std::atomic<bool> mbFinishRequested{false};
    std::thread mThread;
};

} // namespace ORB_SLAM3

#endif // DENSEMAPPING_H
