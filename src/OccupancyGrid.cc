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

#include "OccupancyGrid.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>

namespace dense_mapping {

namespace {

// Block indices are packed 21 bits per axis into one 64-bit key.
constexpr int kKeyBias = 1 << 20;
constexpr int kKeyLimit = 1 << 21;
// Voxel coordinates beyond this are treated as garbage and ignored.
constexpr float kMaxVoxelCoord = 4.0e6f;

inline bool pack_block(int bx, int by, int bz, std::uint64_t& key)
{
    const int x = bx + kKeyBias, y = by + kKeyBias, z = bz + kKeyBias;
    if (x < 0 || y < 0 || z < 0 || x >= kKeyLimit || y >= kKeyLimit || z >= kKeyLimit)
        return false;
    key = (static_cast<std::uint64_t>(x) << 42) | (static_cast<std::uint64_t>(y) << 21)
          | static_cast<std::uint64_t>(z);
    return true;
}

inline void unpack_block(std::uint64_t key, int& bx, int& by, int& bz)
{
    const std::uint64_t mask = (1ull << 21) - 1;
    bx = static_cast<int>((key >> 42) & mask) - kKeyBias;
    by = static_cast<int>((key >> 21) & mask) - kKeyBias;
    bz = static_cast<int>(key & mask) - kKeyBias;
}

inline float prob_to_log_odds(float p)
{
    p = std::min(0.999f, std::max(0.001f, p));
    return std::log(p / (1.0f - p));
}

inline bool finite_voxel(const Eigen::Vector3f& g)
{
    return std::fabs(g.x()) < kMaxVoxelCoord && std::fabs(g.y()) < kMaxVoxelCoord
           && std::fabs(g.z()) < kMaxVoxelCoord; // false for NaN and inf too
}

} // namespace

OccupancyGrid::OccupancyGrid(const DenseConfig& cfg)
    : voxel_(std::max(cfg.occ_voxel_size_m, 1e-3f)), inv_voxel_(1.0f / voxel_),
      ray_stride_(std::max(1, cfg.occ_ray_stride)), l_hit_(prob_to_log_odds(cfg.occ_prob_hit)),
      l_miss_(prob_to_log_odds(cfg.occ_prob_miss)), l_min_(prob_to_log_odds(cfg.occ_prob_min)),
      l_max_(prob_to_log_odds(cfg.occ_prob_max)), l_occ_(prob_to_log_odds(cfg.occ_threshold)),
      surface_margin_(std::max(0.0f, cfg.occ_surface_margin)),
      disparity_margin_px_(std::max(0.0f, cfg.occ_disparity_margin_px)),
      disparity_sd_px_(std::max(0.0f, cfg.disparity_sd_px))
{
    // A hit must raise the odds and a miss must lower them, whatever was configured.
    l_hit_ = std::max(l_hit_, 1e-3f);
    l_miss_ = std::min(l_miss_, -1e-3f);
    if (l_min_ > l_max_)
        std::swap(l_min_, l_max_);
}

void OccupancyGrid::clear()
{
    blocks_.clear();
    cache_valid_ = false;
    cached_block_ = nullptr;
}

void OccupancyGrid::vote(int ix, int iy, int iz, bool hit, int sign, std::uint32_t sure)
{
    std::uint64_t key;
    if (!pack_block(ix >> kBlockBits, iy >> kBlockBits, iz >> kBlockBits, key))
        return;

    if (!cache_valid_ || key != cached_key_)
    {
        cache_valid_ = true;
        cached_key_ = key;
        if (sign > 0)
            cached_block_ = &blocks_[key];
        else
        {
            auto it = blocks_.find(key);
            cached_block_ = (it == blocks_.end()) ? nullptr : &it->second;
        }
    }
    Block* b = cached_block_;
    if (!b)
        return;

    const int mask = kBlockSide - 1;
    const int local = ((ix & mask) << (2 * kBlockBits)) | ((iy & mask) << kBlockBits) | (iz & mask);
    Cell& c = b->cells[static_cast<std::size_t>(local)];

    // One vote per voxel per scan. Hits are cast first, so a voxel that is
    // both an endpoint and on the path of another ray counts as a hit.
    if (c.stamp == op_id_)
        return;
    c.stamp = op_id_;

    const bool was_observed = (c.hits | c.misses) != 0;
    std::uint16_t& n = hit ? c.hits : c.misses;
    if (sign > 0)
    {
        if (n != std::numeric_limits<std::uint16_t>::max())
        {
            ++n;
            if (hit)
                c.sure += sure;
        }
    }
    else if (n != 0)
    {
        --n;
        if (hit)
            c.sure = n == 0 ? 0 : c.sure - std::min(c.sure, sure);
    }
    const bool is_observed = (c.hits | c.misses) != 0;

    if (!was_observed && is_observed)
        ++b->observed;
    else if (was_observed && !is_observed)
    {
        if (--b->observed == 0)
        {
            blocks_.erase(key);
            cached_block_ = nullptr; // the key stays cached as "missing"
        }
    }
}

void OccupancyGrid::apply(const DepthFrame& f, const Pose& Twc, int sign)
{
    if (f.empty() || f.K.fx == 0.0f || f.K.fy == 0.0f)
        return;

    // A fresh id per scan; cells remember the last scan that voted on them.
    if (++op_id_ == 0)
    {
        for (auto& kv: blocks_)
            for (Cell& c: kv.second.cells)
                c.stamp = 0;
        op_id_ = 1;
    }
    cache_valid_ = false;

    const Eigen::Matrix3f R = Twc.linear();
    const Eigen::Vector3f t = Twc.translation();
    const Eigen::Vector3f origin = t * inv_voxel_; // camera centre, in voxel units
    if (!finite_voxel(origin))
        return;

    std::vector<float> xn(static_cast<std::size_t>(f.width));
    for (int c = 0; c < f.width; ++c)
        xn[static_cast<std::size_t>(c)] = (static_cast<float>(f.offset + c * f.stride) - f.K.cx) / f.K.fx;

    // Endpoint of the ray through grid cell (r, c), in voxel units.
    auto endpoint = [&](int r, int c, Eigen::Vector3f& g) -> bool {
        const std::uint16_t mm = f.depth_mm[static_cast<std::size_t>(r) * f.width + c];
        if (mm == 0)
            return false;
        const float z = static_cast<float>(mm) * 0.001f;
        const float yn = (static_cast<float>(f.offset + r * f.stride) - f.K.cy) / f.K.fy;
        g = (R * Eigen::Vector3f(xn[static_cast<std::size_t>(c)] * z, yn * z, z) + t) * inv_voxel_;
        return finite_voxel(g);
    };

    // ---- Pass 1: every valid pixel marks its endpoint voxel occupied ----
    const bool weighing = disparity_sd_px_ > 0.0f && f.fb > 0.0f;
    const float half = voxel_ / (2.0f * std::sqrt(2.0f));
    Eigen::Vector3f g;
    for (int r = 0; r < f.height; ++r)
    {
        const float yn = (static_cast<float>(f.offset + r * f.stride) - f.K.cy) / f.K.fy;
        for (int c = 0; c < f.width; ++c)
        {
            if (!endpoint(r, c, g))
                continue;
            std::uint32_t sure = kWhole;
            if (weighing)
            {
                const float z = static_cast<float>(f.depth_mm[static_cast<std::size_t>(r) * f.width + c]) * 0.001f;
                const float x = xn[static_cast<std::size_t>(c)];
                const float along = disparity_sd_px_ * z * z / f.fb * std::sqrt(x * x + yn * yn + 1.0f);
                sure = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(std::lround(static_cast<float>(kWhole) * std::erf(half / along))));
            }
            vote(static_cast<int>(std::floor(g.x())), static_cast<int>(std::floor(g.y())),
                 static_cast<int>(std::floor(g.z())), /*hit=*/true, sign, sure);
        }
    }

    // How far along the ray through (r, c), as a fraction of it, the ray
    // is still clear of what it ends on: the surface margin from the plane
    // through its endpoint and its neighbours', and the disparity margin
    // in depth.
    auto clear_until = [&](int r, int c, const Eigen::Vector3f& end) -> float {
        float until = 1.0f;
        if (disparity_margin_px_ > 0.0f && f.fb > 0.0f)
        {
            const float z = static_cast<float>(f.depth_mm[static_cast<std::size_t>(r) * f.width + c]) * 0.001f;
            until = 1.0f - disparity_margin_px_ * z / f.fb;
        }
        if (surface_margin_ > 0.0f)
        {
            Eigen::Vector3f a, b, across, down;
            const bool left = c > 0 && endpoint(r, c - 1, a);
            const bool right = c + 1 < f.width && endpoint(r, c + 1, b);
            if (left || right)
            {
                across = (right ? b : end) - (left ? a : end);
                const bool up = r > 0 && endpoint(r - 1, c, a);
                const bool below = r + 1 < f.height && endpoint(r + 1, c, b);
                if (up || below)
                {
                    down = (below ? b : end) - (up ? a : end);
                    const Eigen::Vector3f normal = across.cross(down);
                    const float length = normal.norm();
                    if (length > 1e-6f)
                    {
                        const float approach = std::fabs((end - origin).dot(normal)) / length;
                        until = std::min(until, approach > surface_margin_ ? 1.0f - surface_margin_ / approach : 0.0f);
                    }
                }
            }
        }
        return until;
    };

    // ---- Pass 2: a subset of rays marks the voxels they cross free ----
    // 3-D DDA (Amanatides & Woo) from the camera centre towards the
    // endpoint, stopping before the endpoint's own voxel, and before the
    // first voxel the ray leaves beyond where it is clear of the surface.
    const int start = ray_stride_ / 2;
    for (int r = start; r < f.height; r += ray_stride_)
    {
        for (int c = start; c < f.width; c += ray_stride_)
        {
            if (!endpoint(r, c, g))
                continue;
            const float until = clear_until(r, c, g);

            int idx[3], end[3], step[3];
            float t_max[3], t_delta[3];
            int remaining = 2;
            for (int a = 0; a < 3; ++a)
            {
                idx[a] = static_cast<int>(std::floor(origin[a]));
                end[a] = static_cast<int>(std::floor(g[a]));
                remaining += std::abs(end[a] - idx[a]);
                const float d = g[a] - origin[a];
                if (d > 0.0f)
                {
                    step[a] = 1;
                    t_delta[a] = 1.0f / d;
                    t_max[a] = (static_cast<float>(idx[a] + 1) - origin[a]) * t_delta[a];
                }
                else if (d < 0.0f)
                {
                    step[a] = -1;
                    t_delta[a] = -1.0f / d;
                    t_max[a] = (origin[a] - static_cast<float>(idx[a])) * t_delta[a];
                }
                else
                {
                    step[a] = 0;
                    t_delta[a] = std::numeric_limits<float>::infinity();
                    t_max[a] = std::numeric_limits<float>::infinity();
                }
            }

            while (remaining-- > 0 && !(idx[0] == end[0] && idx[1] == end[1] && idx[2] == end[2]))
            {
                const int a = (t_max[0] < t_max[1]) ? (t_max[0] < t_max[2] ? 0 : 2) : (t_max[1] < t_max[2] ? 1 : 2);
                if (until < 1.0f && t_max[a] > until)
                    break;
                vote(idx[0], idx[1], idx[2], /*hit=*/false, sign);
                if (t_max[a] > 1.0f)
                    break; // the ray has reached its endpoint
                idx[a] += step[a];
                t_max[a] += t_delta[a];
            }
        }
    }
    cache_valid_ = false;
    cached_block_ = nullptr;
}

float OccupancyGrid::log_odds(const Cell& c) const
{
    const float l = static_cast<float>(c.sure) / static_cast<float>(kWhole) * l_hit_ + static_cast<float>(c.misses) * l_miss_;
    return std::min(l_max_, std::max(l_min_, l));
}

Occupancy OccupancyGrid::classify(const Cell& c) const
{
    if ((c.hits | c.misses) == 0)
        return Occupancy::Unknown;
    return log_odds(c) > l_occ_ ? Occupancy::Occupied : Occupancy::Free;
}

const OccupancyGrid::Cell* OccupancyGrid::find_cell(int ix, int iy, int iz) const
{
    std::uint64_t key;
    if (!pack_block(ix >> kBlockBits, iy >> kBlockBits, iz >> kBlockBits, key))
        return nullptr;
    auto it = blocks_.find(key);
    if (it == blocks_.end())
        return nullptr;
    const int mask = kBlockSide - 1;
    const int local = ((ix & mask) << (2 * kBlockBits)) | ((iy & mask) << kBlockBits) | (iz & mask);
    return &it->second.cells[static_cast<std::size_t>(local)];
}

Occupancy OccupancyGrid::query(const Eigen::Vector3f& p) const
{
    const Eigen::Vector3f g = p * inv_voxel_;
    if (!finite_voxel(g))
        return Occupancy::Unknown;
    const Cell* c = find_cell(static_cast<int>(std::floor(g.x())), static_cast<int>(std::floor(g.y())),
                              static_cast<int>(std::floor(g.z())));
    return c ? classify(*c) : Occupancy::Unknown;
}

bool OccupancyGrid::matter_within(const Eigen::Vector3f& origin, const Eigen::Vector3f& direction, float reach_m, int min_hits) const
{
    const int steps = static_cast<int>(std::ceil(reach_m * inv_voxel_ * 2.0f));
    for (int k = 0; k <= steps; ++k)
    {
        const Eigen::Vector3f g = (origin + direction * std::min(reach_m, 0.5f * voxel_ * static_cast<float>(k))) * inv_voxel_;
        if (!finite_voxel(g))
            return false;
        const Cell* c = find_cell(static_cast<int>(std::floor(g.x())), static_cast<int>(std::floor(g.y())),
                                  static_cast<int>(std::floor(g.z())));
        if (c && c->sure + kWhole / 2 >= static_cast<std::uint32_t>(std::max(min_hits, 0)) * kWhole && classify(*c) == Occupancy::Occupied)
            return true;
    }
    return false;
}

void OccupancyGrid::box(const Eigen::Vector3f& lo, int nx, int ny, int nz, std::vector<std::uint8_t>& states,
                        int min_hits, std::vector<std::uint16_t>* counts) const
{
    nx = std::max(0, nx);
    ny = std::max(0, ny);
    nz = std::max(0, nz);
    states.assign(static_cast<std::size_t>(nx) * ny * nz, static_cast<std::uint8_t>(Occupancy::Unknown));
    if (counts)
        counts->assign(states.size() * 2, 0);
    const Eigen::Vector3f g = lo * inv_voxel_;
    if (!finite_voxel(g))
        return;
    const int x0 = static_cast<int>(std::floor(g.x())), y0 = static_cast<int>(std::floor(g.y())),
              z0 = static_cast<int>(std::floor(g.z()));
    const int mask = kBlockSide - 1;
    std::uint64_t held = 0;
    const Block* block = nullptr;
    bool holding = false;
    std::size_t at = 0;
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j)
            for (int k = 0; k < nz; ++k, ++at)
            {
                const int ix = x0 + i, iy = y0 + j, iz = z0 + k;
                std::uint64_t key;
                if (!pack_block(ix >> kBlockBits, iy >> kBlockBits, iz >> kBlockBits, key))
                    continue;
                if (!holding || key != held)
                {
                    holding = true;
                    held = key;
                    const auto it = blocks_.find(key);
                    block = it == blocks_.end() ? nullptr : &it->second;
                }
                if (!block)
                    continue;
                const int local = ((ix & mask) << (2 * kBlockBits)) | ((iy & mask) << kBlockBits) | (iz & mask);
                const Cell& c = block->cells[static_cast<std::size_t>(local)];
                Occupancy state = classify(c);
                if (state == Occupancy::Occupied && c.sure + kWhole / 2 < static_cast<std::uint32_t>(std::max(min_hits, 0)) * kWhole)
                    state = Occupancy::Free;
                states[at] = static_cast<std::uint8_t>(state);
                if (counts)
                {
                    (*counts)[2 * at] = static_cast<std::uint16_t>(std::min<std::uint32_t>((c.sure + kWhole / 2) / kWhole, 65535u));
                    (*counts)[2 * at + 1] = static_cast<std::uint16_t>(std::min<std::uint32_t>(c.misses, 65535u));
                }
            }
}

float OccupancyGrid::probability(const Eigen::Vector3f& p) const
{
    const Eigen::Vector3f g = p * inv_voxel_;
    if (!finite_voxel(g))
        return -1.0f;
    const Cell* c = find_cell(static_cast<int>(std::floor(g.x())), static_cast<int>(std::floor(g.y())),
                              static_cast<int>(std::floor(g.z())));
    if (!c || (c->hits | c->misses) == 0)
        return -1.0f;
    return 1.0f / (1.0f + std::exp(-log_odds(*c)));
}

std::size_t OccupancyGrid::extract(Occupancy which, std::vector<float>& xyz, std::uint32_t keep_one_in) const
{
    const std::uint64_t k = std::max<std::uint32_t>(1, keep_one_in);
    xyz.clear();
    if (which == Occupancy::Unknown)
        return 0;
    for (const auto& kv: blocks_)
    {
        int bx, by, bz;
        unpack_block(kv.first, bx, by, bz);
        const Block& b = kv.second;
        // Chosen by block and cell index alone, so the same voxels every call.
        const std::uint64_t seed = kv.first * 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < kBlockCells; ++i)
        {
            if (classify(b.cells[static_cast<std::size_t>(i)]) != which)
                continue;
            // (32-bit hash * k) >> 32 is uniform in [0, k) without a division.
            if (k > 1 && (((((seed + static_cast<std::uint64_t>(i)) * 0xBF58476D1CE4E5B9ull) >> 32) * k) >> 32) != 0)
                continue;
            const int lx = i >> (2 * kBlockBits);
            const int ly = (i >> kBlockBits) & (kBlockSide - 1);
            const int lz = i & (kBlockSide - 1);
            xyz.push_back((static_cast<float>(bx * kBlockSide + lx) + 0.5f) * voxel_);
            xyz.push_back((static_cast<float>(by * kBlockSide + ly) + 0.5f) * voxel_);
            xyz.push_back((static_cast<float>(bz * kBlockSide + lz) + 0.5f) * voxel_);
        }
    }
    return xyz.size() / 3;
}

void OccupancyGrid::count(std::size_t& free_voxels, std::size_t& occupied_voxels) const
{
    free_voxels = occupied_voxels = 0;
    for (const auto& kv: blocks_)
        for (const Cell& c: kv.second.cells)
        {
            const Occupancy o = classify(c);
            free_voxels += (o == Occupancy::Free);
            occupied_voxels += (o == Occupancy::Occupied);
        }
}

bool OccupancyGrid::save_ply(const std::string& path) const
{
    std::vector<float> xyz;
    const std::size_t n = extract(Occupancy::Occupied, xyz);
    std::ofstream out(path, std::ios::binary);
    if (!out)
        return false;
    out << "ply\nformat binary_little_endian 1.0\n"
        << "element vertex " << n << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "end_header\n";
    out.write(reinterpret_cast<const char*>(xyz.data()),
              static_cast<std::streamsize>(xyz.size() * sizeof(float)));
    return static_cast<bool>(out);
}

} // namespace dense_mapping
