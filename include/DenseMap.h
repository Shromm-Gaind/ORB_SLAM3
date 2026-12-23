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

// Keyframe-anchored dense map.
//
// Each keyframe keeps its own decimated depth image. The world map is a
// sparse voxel grid holding the sum of every active keyframe's depth,
// back-projected through that keyframe's CURRENT pose. Because the depth
// stays attached to the keyframe, a pose correction (local BA, loop
// closure, map merge) is handled by taking that keyframe's points out of
// the grid at the old pose and putting them back at the new one. Nothing
// is ever baked into world coordinates permanently.
//
// This module depends only on Eigen and the standard library, so it is
// unit-testable without ORB-SLAM3, OpenCV or Pangolin. It is NOT
// thread-safe; DenseMapping (the ORB-SLAM3 glue) serialises access.

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iosfwd>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "VoxelTable.h"

namespace dense_mapping {

struct DenseConfig {
    // Master switch. When false nothing is constructed and no thread runs.
    bool enabled = false;

    // ---- Depth intake ----
    int decimation = 4;          // keep one depth pixel in every N x N block
    float min_depth_m = 0.2f;    // depths outside [min, max] are dropped
    float max_depth_m = 8.0f;
    // Where one thing ends in the picture and what is behind it begins, a
    // depth lies between the two, on neither. A pixel is dropped when a
    // pixel beside it differs by more than this share of its depth; level
    // ground from half a metre up steps 0.03 at 6 m. 0 = off.
    float depth_edge = 0.0f;
    // What the depth is out by, one standard deviation in pixels of disparity,
    // as measured on the sensor (far looks against the same surface seen from
    // near). With it and a sensor's baseline a hit counts in the occupancy
    // grid by the chance that it lies in the voxel it was put in, where
    // without it every hit counts whole: at 6 m a quarter of one for a pair
    // 12 cm apart, and what far looks strew along their rays no longer
    // outweighs the nearer looks that saw through it. 0 = every hit whole.
    float disparity_sd_px = 0.0f;

    // ---- Voxel grid ----
    float voxel_size_m = 0.05f;
    int min_voxel_points = 1;    // a voxel is output once it holds this many points

    // ---- Pose-change handling ----
    // A keyframe is re-integrated when its pose has moved by more than
    // either threshold since it was last integrated. Zero means "on any
    // change at all".
    float reintegrate_trans_m = 0.02f;
    float reintegrate_rot_deg = 0.25f;

    // ---- Occupancy grid (ray casting) ----
    // Off by default: the dense cloud alone costs a few ms per keyframe,
    // ray casting costs more.
    bool occupancy = false;
    float occ_voxel_size_m = 0.10f;
    // Free-space rays are cast for one in every N x N cells of the
    // (already decimated) depth image. Surface hits always use every cell.
    int occ_ray_stride = 2;
    // Sensor model, as probabilities. Same meaning as OctoMap's.
    float occ_prob_hit = 0.70f;
    float occ_prob_miss = 0.40f;
    float occ_prob_min = 0.12f;  // clamping bounds
    float occ_prob_max = 0.97f;
    float occ_threshold = 0.50f; // a voxel is occupied when p > threshold
    // A free-space ray stops short of the surface it ends on, so that it
    // only frees voxels it passed clear of. Both are 0 = off.
    // Clearance from the surface, in voxels: the ray stops where it comes
    // within this of the plane through its endpoint and the endpoints of
    // the pixels beside it. A ray that skims the ground crosses the
    // ground's own voxels for metres before it lands, between the hits of
    // the rows above and below; without this it votes them free.
    float occ_surface_margin = 1.0f;
    // A stereo matcher gives no depth nearer than its largest disparity is
    // for: of ground nearer than that along a pixel's ray (the vehicle nose
    // down in a gully, a camera a hand above the ground) it gives a wrong,
    // longer one, and the point lands under the ground. A pixel is dropped
    // when its ray meets a voxel this many scans have hit nearer than
    // min_depth_m and a voxel more. 0 = off.
    int occ_too_near_hits = 3;
    // Depth uncertainty, as pixels of disparity: the ray also stops this
    // far short in depth, z^2 / fb each pixel (needs the sensor's baseline).
    float occ_disparity_margin_px = 0.5f;
    std::string occ_save_path;   // PLY of occupied voxels written at shutdown; empty = do not save

    // ---- Settling a scan on the map ----
    // A keyframe whose pose is a hand too low lays its ground under the
    // ground the map holds, and what stands 0.4 m over a ground is an
    // obstacle to whoever plans on it. Before a scan goes in, each of its
    // points below its sensor is paired with the map's nearest point in its
    // own column, no farther than settle_reach_m up or down; with
    // settle_least_points pairs and more, the scan is put in raised by their
    // median, when that is settle_least_m or more. The world's z has to be
    // up: for maps levelled by an IMU, and DenseMapping holds it off until
    // the map has had its second inertial adjustment. Off by default.
    // A pose off level by 2 degrees and more does the same and this does not
    // mend it: the scan's near ground agrees with the map's, and where its
    // far ground is wrong the map holds nothing yet. A plane fitted to the
    // pairs in place of their median was tried; it turned the scans that came
    // after, and were right, onto the ones that were wrong.
    bool settle = false;
    float settle_reach_m = 0.5f;
    float settle_least_m = 0.05f;
    int settle_least_points = 300;

    // ---- Thread layer (used by DenseMapping, ignored by DenseMap) ----
    // Weight each point by the inverse variance of stereo depth at its
    // range (needs the sensor's baseline; without one all weights are 1).
    bool range_weighting = true;
    // When a sensor's image was not taken at the keyframe's instant, move
    // it by the camera's tracked motion over the interval.
    bool motion_compensation = true;
    int depth_buffer_frames = 32;          // recent depth frames kept for keyframe matching
    double depth_sync_tolerance_s = 0.005; // max |t_depth - t_keyframe|
    int poll_period_ms = 50;               // how often the Atlas is polled
    int max_reintegrations_per_cycle = 20; // bounds the work done after a loop closure
    int reintegrate_budget_ms = 100;       // ... and the time: re-integration stops for the cycle after this
    // Stereo matcher, for sensors whose depth is computed here from a
    // rectified pair (see StereoDepth.h for what each means).
    bool stereo_eight_paths = false;
    int stereo_census_slack = 0;
    bool stereo_refine = true;
    bool stereo_coarse_to_fine = false;
    int stereo_pyramid = 1;
    float stereo_fovea = 1.0f;
    bool stereo_fovea_top_only = false;
    float stereo_denoise = 0.0f;
    std::string stereo_backend = "cpu"; // "cpu", or "sycl" for the GPU (falls back to the CPU if absent)
    bool stereo_rgb_order = false; // colour pairs are RGB rather than BGR (Camera.RGB)
    // Keyframe images that may wait for the matcher. Beyond this the
    // oldest are given up on, so a matcher that cannot keep up costs
    // coverage, not memory.
    int stereo_backlog = 64;
    // Still water found in each matched pair and given the depth of its
    // surface in place of what it reflects (StillWater.h). Only for
    // keyframes of a map whose up is known: one levelled by an IMU, or one
    // whose world was given to DenseMapping::SetWorld.
    bool stereo_still_water = false;
    std::string save_path;                 // PLY written at shutdown; empty = do not save
};

struct Intrinsics {
    float fx = 0.0f, fy = 0.0f, cx = 0.0f, cy = 0.0f;
};

// A rigid transform. As a keyframe pose it is T_world_camera.
//
// DontAlign is deliberate. A plain Eigen::Isometry3f is aligned to 16 bytes
// or to 32 depending on whether the translation unit is compiled with AVX
// (-march=native), which changes the size and layout of every struct that
// holds one. libORB_SLAM3 is built with -march=native and the ROS 2 node
// that includes these headers is not, so an aligned member here gives the
// two sides different ideas of the same object.
using Pose = Eigen::Transform<float, 3, Eigen::Isometry, Eigen::DontAlign>;

// A decimated depth image, stored as millimetres (0 = invalid). 16 bits
// per pixel keeps a 960x600 frame at decimation 4 to 72 kB, so thousands
// of keyframes fit in memory. Grid cell (r, c) is source pixel
// (offset + r*stride, offset + c*stride), back-projected with the
// source camera's intrinsics K.
struct DepthFrame {
    int width = 0;
    int height = 0;
    int stride = 1;
    int offset = 0;
    Intrinsics K;
    std::vector<std::uint16_t> depth_mm;
    std::size_t valid = 0; // number of non-zero entries

    // ---- Which sensor took it, and how that sensor sits on the keyframe ----
    // A keyframe can hold one frame per sensor index.
    int sensor = 0;
    // Pose of this sensor's optical frame, at the moment the image was
    // taken, expressed in the keyframe's camera frame. Identity for the
    // SLAM camera's own depth. For a second camera it is the mounting
    // transform, composed with the camera's motion between the keyframe
    // and this image when the two were not taken at the same instant.
    Pose T_cam_sensor = Pose::Identity();
    // Focal length x stereo baseline, in pixel-metres. Stereo depth error
    // grows as z^2 / fb, so a point is weighted by (fb / z^2)^2 in the
    // voxel centroid. 0 gives every point weight 1.
    float fb = 0.0f;

    bool empty() const noexcept { return valid == 0; }
};

// Build a DepthFrame from a 32-bit float image in metres (NaN, inf and
// non-positive values are invalid). row_step_bytes is the distance in
// bytes between the starts of consecutive rows.
DepthFrame decimate_depth_f32(const float* data, int width, int height, std::size_t row_step_bytes,
                              const Intrinsics& K, const DenseConfig& cfg);

// Same, from a 16-bit unsigned image in millimetres (0 is invalid).
DepthFrame decimate_depth_u16(const std::uint16_t* data, int width, int height, std::size_t row_step_bytes,
                              const Intrinsics& K, const DenseConfig& cfg);

// As above, with the decimation, depth range and DenseConfig::depth_edge
// given directly (used when each sensor has its own range).
DepthFrame decimate_depth_f32(const float* data, int width, int height, std::size_t row_step_bytes,
                              const Intrinsics& K, int decimation, float min_depth_m, float max_depth_m,
                              float edge = 0.0f);
DepthFrame decimate_depth_u16(const std::uint16_t* data, int width, int height, std::size_t row_step_bytes,
                              const Intrinsics& K, int decimation, float min_depth_m, float max_depth_m,
                              float edge = 0.0f);

class OccupancyGrid;

class DenseMap {
public:
    explicit DenseMap(const DenseConfig& cfg);
    ~DenseMap();

    // Store a keyframe's depth and, if active, integrate it at pose Twc.
    // Returns false (and changes nothing) if the id is already present
    // or the frame holds no valid depth.
    bool insert_keyframe(std::uint64_t id, const Pose& Twc, DepthFrame frame, bool active = true);

    // Attach another sensor's depth to an existing keyframe and, if the
    // keyframe is active, integrate it. Returns false (and changes
    // nothing) if the keyframe is unknown, the frame holds no valid depth,
    // or the keyframe already has a frame with the same sensor index.
    bool add_scan(std::uint64_t id, DepthFrame frame);

    // Whether the keyframe holds a frame from the given sensor.
    bool has_scan(std::uint64_t id, int sensor) const;

    // Total number of depth frames held, over all keyframes.
    std::size_t num_scans() const noexcept { return num_scans_; }

    // Record a keyframe's latest pose. If it moved beyond the configured
    // thresholds, an active keyframe is taken out of the grid and put
    // back at the new pose. Returns true iff the grid was changed.
    bool update_pose(std::uint64_t id, const Pose& Twc);

    // An inactive keyframe keeps its depth but contributes nothing to the
    // grid (used for keyframes that belong to a map other than the
    // current one). Returns true iff the state changed.
    bool set_active(std::uint64_t id, bool active);

    // Remove a keyframe and its contribution. Returns true iff it existed.
    bool remove_keyframe(std::uint64_t id);

    void clear();

    // From here on the depth of a keyframe that is out of the grid is kept in this file and not
    // in memory, and read back when the keyframe is put in again. The file is made anew, and a
    // scan is written to it once. Returns false, and changes nothing, if it cannot be made.
    bool stow_to(const std::string& path);
    std::size_t num_stowed() const noexcept { return num_stowed_; }

    bool has_keyframe(std::uint64_t id) const { return keyframes_.count(id) != 0; }
    bool is_active(std::uint64_t id) const;
    std::vector<std::uint64_t> keyframe_ids() const;

    std::size_t num_keyframes() const noexcept { return keyframes_.size(); }
    std::size_t num_active_keyframes() const noexcept { return num_active_; }
    std::size_t num_voxels() const noexcept { return voxels_.size(); }

    // Incremented every time the grid contents change.
    std::uint64_t revision() const noexcept { return revision_; }

    // One point per voxel that holds at least min_voxel_points points: the
    // centroid of the points that fell in it. Output is x0,y0,z0,x1,...
    // in world coordinates. Returns the number of points.
    // keep_one_in > 1 thins the output for display: about one voxel in that
    // many is returned, always the same ones, so the picture does not
    // flicker from one call to the next.
    std::size_t extract_points(std::vector<float>& xyz, std::uint32_t keep_one_in = 1) const;

    // As extract_points, but only the voxels whose centre lies in the box
    // lo <= p < hi (world coordinates). Walks the whole table, comparing
    // voxel indices: its cost follows the map's size, not the box's.
    // With `precision`, three numbers a point: the 1/variance (1/m^2) of its
    // height from the depth of the points in the voxel, for a disparity error
    // of one pixel, and from the extent of the pixels they were seen in; and
    // of where it lies over the ground, along the rays it was seen by, from
    // that depth (0 with no baseline). Each is the mean over those points. Looks at one thing share their errors (the
    // matcher's bias at that range, the keyframes' poses), so that many of
    // them fix a height no better than one.
    std::size_t extract_box(const Eigen::Vector3f& lo, const Eigen::Vector3f& hi, std::vector<float>& xyz,
                            std::vector<float>* precision = nullptr) const;

    // Write extract_points() as a binary little-endian PLY.
    bool save_ply(const std::string& path) const;

    const DenseConfig& config() const noexcept { return cfg_; }

    // The ray-cast occupancy grid, kept in step with the keyframes by the
    // same insert / update_pose / set_active / remove calls as the cloud.
    // nullptr when DenseConfig::occupancy is false.
    const OccupancyGrid* occupancy() const noexcept { return occ_.get(); }

    // Every scan from here on written to `out` as it is added or removed, for the grids to be
    // built again from: a byte 1, the sign, the frame's width, height, stride, offset and
    // sensor (i32 each), fx, fy, cx, cy and fb, the sensor's pose as the rows of a 3x4, and the
    // depths. mark_scans() writes a byte 2 and `stamp` between them. nullptr stops it.
    void log_scans(std::ostream* out) noexcept { scan_log_ = out; }
    void mark_scans(std::uint64_t stamp);
    // The pixels of `frame`, seen from the sensor at Tws, that the matcher
    // could not have measured (DenseConfig::occ_too_near_hits), taken out
    // of it. Returns how many. Done to a scan before it first goes in.
    std::size_t drop_too_near(DepthFrame& frame, const Pose& Tws) const;

    // What takes a scan seen from the sensor at Tws onto the ground the map
    // holds (DenseConfig::settle), applied before Tws: a step up or down. The
    // identity where too little of it is over ground the map has, or it lies
    // there already. `moved` is how far, in metres.
    Pose settled(const DepthFrame& frame, const Pose& Tws, float* moved = nullptr) const;

    // Whether scans are settled as they go in, where DenseConfig::settle asks for it: not while
    // the map's own up is still being found.
    void set_settling(bool on) noexcept { settling_ = on; }

    // How many scans went in raised or lowered, and the largest of those, in metres.
    std::size_t num_settled() const noexcept { return num_settled_; }
    float most_settled_m() const noexcept { return most_settled_m_; }

    // One scan of such a log added or removed again, outside any keyframe.
    void replay_scan(const DepthFrame& f, const Pose& Tws, int sign) { apply_scan(f, Tws, sign); }

private:
    struct Entry {
        std::vector<DepthFrame> scans; // at most one per sensor index
        std::vector<Pose> lifts;       // what took each onto the map as it went in (DenseConfig::settle)
        std::vector<std::int64_t> stowed_at; // where each lies in the stow file, -1 until written
        bool stowed = false;           // its depth is in the stow file alone
        Pose Twc = Pose::Identity();
        bool active = false;
    };

    // sign = +1 adds the keyframe's points to the grid, -1 removes them.
    void apply(Entry& e, int sign);
    void apply_lifted(Entry& e, std::size_t scan, int sign);
    void apply_scan(const DepthFrame& f, const Pose& Twc, int sign);
    void stow(Entry& e);
    void fetch(Entry& e);

    DenseConfig cfg_;
    float inv_voxel_;
    float rot_threshold_rad_;
    VoxelTable voxels_;
    std::unordered_map<std::uint64_t, Entry> keyframes_;
    std::size_t num_active_ = 0;
    std::size_t num_scans_ = 0;
    std::uint64_t revision_ = 0;
    bool settling_ = true;
    std::size_t num_settled_ = 0;
    float most_settled_m_ = 0.0f;
    std::unique_ptr<OccupancyGrid> occ_;
    std::ostream* scan_log_ = nullptr;
    std::fstream stow_file_;
    std::int64_t stow_end_ = 0;
    std::size_t num_stowed_ = 0;
};

} // namespace dense_mapping
