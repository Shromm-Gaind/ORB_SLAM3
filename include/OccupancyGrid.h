/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza. Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of
 * Zaragoza.
 *
 * Modifications Copyright (C) 2026 Shromm Gaind.
 * Added 2026: ray-cast occupancy grid for the keyframe-anchored dense map.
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

// Ray-cast 3-D occupancy grid that can take a scan back out again.
//
// Every depth pixel is a ray from the camera centre to the measured
// surface: the voxel at the end was observed OCCUPIED, the voxels the ray
// crossed on the way were observed FREE. A voxel nobody has looked at is
// UNKNOWN (it simply is not stored).
//
// The usual formulation (OctoMap) keeps one clamped log-odds value per
// voxel. Clamping is not reversible, and this grid must be able to remove
// a keyframe's contribution exactly when its pose is corrected. So each
// voxel stores two integer counters instead -- how many scans saw it
// occupied (hits) and how many saw it free (misses) -- and the log-odds
//
//     L = hits * l_hit + misses * l_miss,   clamped to [l_min, l_max]
//
// A hit counts by the chance that it lies in the voxel it was put in
// (DenseConfig::disparity_sd_px), in 256ths, so that it too is an integer;
// min_hits below is asked of the hits so counted, to the nearest whole one.
//
// is evaluated when the grid is read. Integer counts add and subtract
// exactly, so add(scan, pose) followed by remove(scan, pose) leaves the
// grid exactly as it was.
//
// As in OctoMap, one scan votes at most once per voxel, and "occupied"
// wins over "free" within the same scan.
//
// A ray frees only what it passed clear of: it stops a margin short of the
// surface it ends on (DenseConfig::occ_surface_margin) and of its depth's
// uncertainty (occ_disparity_margin_px). A camera half a metre above the
// ground sees ground 6 m away at 5 degrees, where the rows of a decimated
// image land most of a metre apart; each ray runs inside the ground's own
// layer of voxels for the last metre before it lands, and without the
// margin frees the ground that the next keyframe's rays will not hit.
//
// Storage is a hash map of 8x8x8 voxel blocks, so a ray walks mostly
// through contiguous memory and pays one hash lookup per block crossed.
//
// Depends only on Eigen and the standard library. Not thread-safe.

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "DenseMap.h"

namespace dense_mapping {

enum class Occupancy : std::uint8_t { Unknown = 0, Free = 1, Occupied = 2 };

class OccupancyGrid {
public:
    explicit OccupancyGrid(const DenseConfig& cfg);

    // Add (sign > 0) or remove (sign < 0) one keyframe's depth image as
    // seen from pose Twc. A removal must use the same frame and the same
    // pose as the matching addition.
    void apply(const DepthFrame& frame, const Pose& Twc, int sign);

    void clear();

    // State of the voxel containing world point p.
    Occupancy query(const Eigen::Vector3f& p) const;

    // Whether a voxel that `min_hits` scans have hit, and that is held
    // occupied, lies on the ray from `origin` along `direction` (a unit
    // vector) within `reach_m` of it.
    bool matter_within(const Eigen::Vector3f& origin, const Eigen::Vector3f& direction, float reach_m, int min_hits) const;

    // The states of a box of voxels, nx by ny by nz from the voxel that
    // contains `lo`, as bytes (the Occupancy values) with z innermost:
    // states[(ix * ny + iy) * nz + iz]. With min_hits above 1 an occupied
    // voxel that fewer scans than that have hit is given as Free: a stereo
    // depth far off strews single hits along its ray, and what a planner
    // may not drive through is what several looks agree on.
    // With `counts`, each voxel's hits (so counted, to the nearest whole one) and misses as well, two to a voxel
    // in the same order.
    void box(const Eigen::Vector3f& lo, int nx, int ny, int nz, std::vector<std::uint8_t>& states,
             int min_hits = 1, std::vector<std::uint16_t>* counts = nullptr) const;

    // Occupancy probability in [0, 1] of the voxel containing p, or a
    // negative value if the voxel is unknown.
    float probability(const Eigen::Vector3f& p) const;

    // Centres of all voxels in the given state, as x0,y0,z0,x1,...
    // Returns the number of voxels. `which` must be Free or Occupied.
    // keep_one_in > 1 thins the output for display: about one voxel in that
    // many is returned, always the same ones, so the picture does not
    // flicker from one call to the next.
    std::size_t extract(Occupancy which, std::vector<float>& xyz, std::uint32_t keep_one_in = 1) const;

    // Number of stored (observed) voxels in each state.
    void count(std::size_t& free_voxels, std::size_t& occupied_voxels) const;

    std::size_t num_blocks() const noexcept { return blocks_.size(); }
    float voxel_size() const noexcept { return voxel_; }

    // Write the occupied voxel centres as a binary little-endian PLY.
    bool save_ply(const std::string& path) const;

private:
    static constexpr int kBlockBits = 3;
    static constexpr int kBlockSide = 1 << kBlockBits; // 8
    static constexpr int kBlockCells = kBlockSide * kBlockSide * kBlockSide;
    static constexpr std::uint32_t kWhole = 256;

    struct Cell {
        std::uint16_t hits = 0;
        std::uint16_t misses = 0;
        std::uint32_t sure = 0; // the hits, each by the chance it lies in this voxel, in 256ths
        std::uint32_t stamp = 0; // id of the last apply() that voted on this cell
    };
    struct Block {
        std::array<Cell, kBlockCells> cells{};
        std::uint32_t observed = 0; // cells with hits + misses > 0
    };

    void vote(int ix, int iy, int iz, bool hit, int sign, std::uint32_t sure = kWhole);
    const Cell* find_cell(int ix, int iy, int iz) const;
    Occupancy classify(const Cell& c) const;
    float log_odds(const Cell& c) const;

    float voxel_;
    float inv_voxel_;
    int ray_stride_;
    float l_hit_, l_miss_, l_min_, l_max_, l_occ_;
    float surface_margin_;      // voxels
    float disparity_margin_px_;
    float disparity_sd_px_;

    std::unordered_map<std::uint64_t, Block> blocks_;
    std::uint32_t op_id_ = 0;

    // One-entry block cache, valid only inside apply().
    bool cache_valid_ = false;
    std::uint64_t cached_key_ = 0;
    Block* cached_block_ = nullptr;
};

} // namespace dense_mapping
