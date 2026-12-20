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

#include "DenseMap.h"

#include "OccupancyGrid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace dense_mapping {

namespace {

// Largest depth a 16-bit millimetre value can hold.
constexpr float kMaxStorableDepthM = 65.535f;

// Voxel indices are packed 21 bits per axis into one 64-bit key, which
// covers +-2^20 voxels per axis (+-52 km at 5 cm). Points outside are
// dropped; that is deterministic, so add and remove stay symmetric.
constexpr int kIndexBias = 1 << 20;
constexpr int kIndexLimit = 1 << 21;

inline bool pack_key(int ix, int iy, int iz, std::uint64_t& key)
{
    const int bx = ix + kIndexBias;
    const int by = iy + kIndexBias;
    const int bz = iz + kIndexBias;
    if (bx < 0 || by < 0 || bz < 0 || bx >= kIndexLimit || by >= kIndexLimit || bz >= kIndexLimit)
        return false;
    key = (static_cast<std::uint64_t>(bx) << 42) | (static_cast<std::uint64_t>(by) << 21)
          | static_cast<std::uint64_t>(bz);
    return true;
}

inline void unpack_key(std::uint64_t key, int& ix, int& iy, int& iz)
{
    const std::uint64_t mask = (1ull << 21) - 1;
    ix = static_cast<int>((key >> 42) & mask) - kIndexBias;
    iy = static_cast<int>((key >> 21) & mask) - kIndexBias;
    iz = static_cast<int>(key & mask) - kIndexBias;
}

// Shared decimation loop. `metres` maps one source sample to metres,
// returning 0 for an invalid one. A sample is kept inside [lo, hi] and,
// with edge > 0, only where no valid pixel beside it in the source image
// differs from it by more than that share of its depth.
template <typename T, typename Metres>
DepthFrame decimate(const T* data, int width, int height, std::size_t row_step_bytes, const Intrinsics& K,
                    int decimation, float lo, float hi, float edge, Metres metres)
{
    DepthFrame f;
    f.K = K;
    f.stride = std::max(1, decimation);
    f.offset = f.stride / 2; // sample the centre of each block
    if (!data || width <= 0 || height <= 0)
        return f;

    f.width = (width - f.offset + f.stride - 1) / f.stride;
    f.height = (height - f.offset + f.stride - 1) / f.stride;
    if (f.width <= 0 || f.height <= 0)
    {
        f.width = f.height = 0;
        return f;
    }
    f.depth_mm.assign(static_cast<std::size_t>(f.width) * f.height, 0);

    const auto* base = reinterpret_cast<const unsigned char*>(data);
    // memcpy-free row access: rows are T-aligned in every image
    // container this is fed from (cv::Mat, std::vector).
    const auto row_at = [base, row_step_bytes](int v) {
        return reinterpret_cast<const T*>(base + static_cast<std::size_t>(v) * row_step_bytes);
    };
    for (int r = 0; r < f.height; ++r)
    {
        const int v = f.offset + r * f.stride;
        const T* row = row_at(v);
        const T* above = v > 0 ? row_at(v - 1) : nullptr;
        const T* below = v + 1 < height ? row_at(v + 1) : nullptr;
        std::uint16_t* out = &f.depth_mm[static_cast<std::size_t>(r) * f.width];
        for (int c = 0; c < f.width; ++c)
        {
            const int u = f.offset + c * f.stride;
            const float d = metres(row[u]);
            // The comparison is written so that NaN fails it.
            if (!(d >= lo && d <= hi))
                continue;
            if (edge > 0.0f)
            {
                const float most = edge * d;
                const auto steps = [&](float other) { return other > 0.0f && std::abs(other - d) > most; };
                if ((u > 0 && steps(metres(row[u - 1]))) || (u + 1 < width && steps(metres(row[u + 1])))
                    || (above && steps(metres(above[u]))) || (below && steps(metres(below[u]))))
                    continue;
            }
            out[c] = static_cast<std::uint16_t>(std::lround(d * 1000.0f));
            f.valid += 1;
        }
    }
    return f;
}

} // namespace

DepthFrame decimate_depth_f32(const float* data, int width, int height, std::size_t row_step_bytes,
                              const Intrinsics& K, int decimation, float min_depth_m, float max_depth_m, float edge)
{
    return decimate(data, width, height, row_step_bytes, K, decimation, std::max(min_depth_m, 0.001f),
                    std::min(max_depth_m, kMaxStorableDepthM), edge,
                    [](float d) { return std::isfinite(d) && d > 0.0f ? d : 0.0f; });
}

DepthFrame decimate_depth_u16(const std::uint16_t* data, int width, int height, std::size_t row_step_bytes,
                              const Intrinsics& K, int decimation, float min_depth_m, float max_depth_m, float edge)
{
    return decimate(data, width, height, row_step_bytes, K, decimation, std::max(min_depth_m, 0.001f),
                    std::min(max_depth_m, kMaxStorableDepthM), edge,
                    [](std::uint16_t mm) { return static_cast<float>(mm) * 0.001f; });
}

DepthFrame decimate_depth_f32(const float* data, int width, int height, std::size_t row_step_bytes,
                              const Intrinsics& K, const DenseConfig& cfg)
{
    return decimate_depth_f32(data, width, height, row_step_bytes, K, cfg.decimation, cfg.min_depth_m,
                              cfg.max_depth_m, cfg.depth_edge);
}

DepthFrame decimate_depth_u16(const std::uint16_t* data, int width, int height, std::size_t row_step_bytes,
                              const Intrinsics& K, const DenseConfig& cfg)
{
    return decimate_depth_u16(data, width, height, row_step_bytes, K, cfg.decimation, cfg.min_depth_m,
                              cfg.max_depth_m, cfg.depth_edge);
}

DenseMap::DenseMap(const DenseConfig& cfg)
    : cfg_(cfg), inv_voxel_(1.0f / std::max(cfg.voxel_size_m, 1e-4f)),
      rot_threshold_rad_(std::max(cfg.reintegrate_rot_deg, 0.0f) * 3.14159265358979f / 180.0f)
{
    cfg_.voxel_size_m = 1.0f / inv_voxel_;
    if (cfg_.occupancy)
        occ_ = std::make_unique<OccupancyGrid>(cfg_);
}

DenseMap::~DenseMap() = default;

bool DenseMap::stow_to(const std::string& path)
{
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary | std::ios::trunc);
    if (!file)
        return false;
    for (auto& kv: keyframes_)
        fetch(kv.second);
    for (auto& kv: keyframes_)
        std::fill(kv.second.stowed_at.begin(), kv.second.stowed_at.end(), -1);
    stow_file_ = std::move(file);
    stow_end_ = 0;
    for (auto& kv: keyframes_)
        if (!kv.second.active)
            stow(kv.second);
    return true;
}

void DenseMap::stow(Entry& e)
{
    if (!stow_file_.is_open())
        return;
    e.stowed_at.resize(e.scans.size(), -1);
    for (std::size_t i = 0; i < e.scans.size(); ++i)
    {
        DepthFrame& f = e.scans[i];
        if (f.depth_mm.empty())
            continue;
        if (e.stowed_at[i] < 0)
        {
            const std::streamsize bytes = static_cast<std::streamsize>(f.depth_mm.size() * sizeof(std::uint16_t));
            stow_file_.clear();
            stow_file_.seekp(stow_end_);
            stow_file_.write(reinterpret_cast<const char*>(f.depth_mm.data()), bytes);
            if (!stow_file_)
                return;
            e.stowed_at[i] = stow_end_;
            stow_end_ += bytes;
        }
        std::vector<std::uint16_t>().swap(f.depth_mm);
    }
    if (!e.stowed)
        ++num_stowed_;
    e.stowed = true;
}

void DenseMap::fetch(Entry& e)
{
    if (!e.stowed)
        return;
    for (std::size_t i = 0; i < e.scans.size(); ++i)
    {
        DepthFrame& f = e.scans[i];
        if (!f.depth_mm.empty() || e.stowed_at[i] < 0)
            continue;
        f.depth_mm.assign(static_cast<std::size_t>(f.width) * static_cast<std::size_t>(f.height), 0);
        stow_file_.clear();
        stow_file_.seekg(e.stowed_at[i]);
        stow_file_.read(reinterpret_cast<char*>(f.depth_mm.data()),
                        static_cast<std::streamsize>(f.depth_mm.size() * sizeof(std::uint16_t)));
        if (!stow_file_)
            std::fill(f.depth_mm.begin(), f.depth_mm.end(), 0);
    }
    e.stowed = false;
    --num_stowed_;
}

void DenseMap::apply(Entry& e, int sign)
{
    for (std::size_t scan = 0; scan < e.scans.size(); ++scan)
        apply_lifted(e, scan, sign);
}

void DenseMap::apply_lifted(Entry& e, std::size_t scan, int sign)
{
    constexpr int kRounds = 1;
    const DepthFrame& f = e.scans[scan];
    const Pose Tws = e.Twc * f.T_cam_sensor;
    e.lifts.resize(e.scans.size(), Pose::Identity());
    if (sign > 0)
    {
        e.lifts[scan] = Pose::Identity();
        float most = 0.0f;
        for (int round = 0; round < kRounds && cfg_.settle && settling_; ++round)
        {
            float moved = 0.0f;
            const Pose more = settled(f, e.lifts[scan] * Tws, &moved);
            if (moved == 0.0f)
                break;
            e.lifts[scan] = more * e.lifts[scan];
            most = std::max(most, moved);
        }
        if (most > 0.0f)
        {
            ++num_settled_;
            most_settled_m_ = std::max(most_settled_m_, most);
        }
    }
    apply_scan(f, e.lifts[scan] * Tws, sign);
}

Pose DenseMap::settled(const DepthFrame& f, const Pose& Tws, float* moved) const
{
    constexpr int kEvery = 2;
    constexpr float kBelowM = 0.15f;
    if (moved)
        *moved = 0.0f;
    if (f.empty() || f.K.fx == 0.0f || f.K.fy == 0.0f || voxels_.empty())
        return Pose::Identity();
    const Eigen::Matrix3f R = Tws.linear();
    const Eigen::Vector3f t = Tws.translation();
    const float voxel = cfg_.voxel_size_m;
    const int reach = std::max(1, static_cast<int>(std::ceil(cfg_.settle_reach_m * inv_voxel_)));
    std::vector<float> apart;
    for (int r = 0; r < f.height; r += kEvery)
    {
        const float yn = (static_cast<float>(f.offset + r * f.stride) - f.K.cy) / f.K.fy;
        const std::uint16_t* row = &f.depth_mm[static_cast<std::size_t>(r) * f.width];
        for (int c = 0; c < f.width; c += kEvery)
        {
            if (row[c] == 0)
                continue;
            const float xn = (static_cast<float>(f.offset + c * f.stride) - f.K.cx) / f.K.fx;
            const Eigen::Vector3f pw = R * Eigen::Vector3f(xn, yn, 1.0f) * (static_cast<float>(row[c]) * 0.001f) + t;
            if (!(pw.z() < t.z() - kBelowM))
                continue;
            const float gx = std::floor(pw.x() * inv_voxel_), gy = std::floor(pw.y() * inv_voxel_), gz = std::floor(pw.z() * inv_voxel_);
            if (!(std::fabs(gx) < 1.0e6f && std::fabs(gy) < 1.0e6f && std::fabs(gz) < 1.0e6f))
                continue;
            for (int step = 0; step <= 2 * reach; ++step)
            {
                const int up = (step + 1) / 2 * (step % 2 ? 1 : -1);
                std::uint64_t key;
                if (!pack_key(static_cast<int>(gx), static_cast<int>(gy), static_cast<int>(gz) + up, key))
                    continue;
                const Voxel* found = voxels_.find(key);
                if (!found || found->sw <= 0.0)
                    continue;
                apart.push_back((gz + static_cast<float>(up) + 0.5f) * voxel + static_cast<float>(found->sz / found->sw) - pw.z());
                break;
            }
        }
    }
    if (static_cast<int>(apart.size()) < cfg_.settle_least_points)
        return Pose::Identity();

    const std::size_t middle = apart.size() / 2;
    std::nth_element(apart.begin(), apart.begin() + static_cast<std::ptrdiff_t>(middle), apart.end());
    if (std::fabs(apart[middle]) < cfg_.settle_least_m)
        return Pose::Identity();
    if (moved)
        *moved = std::fabs(apart[middle]);
    Pose lift = Pose::Identity();
    lift.translation().z() = apart[middle];
    return lift;
}

void DenseMap::apply_scan(const DepthFrame& f, const Pose& Tws, int sign)
{
    if (f.empty() || f.K.fx == 0.0f || f.K.fy == 0.0f)
        return;

    const Eigen::Matrix3f R = Tws.linear();
    const Eigen::Vector3f t = Tws.translation();
    const float voxel = cfg_.voxel_size_m;
    const bool weighted = f.fb > 0.0f;

    // Normalised ray x-coordinates, one per column.
    std::vector<float> xn(static_cast<std::size_t>(f.width));
    for (int c = 0; c < f.width; ++c)
        xn[static_cast<std::size_t>(c)] = (static_cast<float>(f.offset + c * f.stride) - f.K.cx) / f.K.fx;

    for (int r = 0; r < f.height; ++r)
    {
        const float yn = (static_cast<float>(f.offset + r * f.stride) - f.K.cy) / f.K.fy;
        const std::uint16_t* row = &f.depth_mm[static_cast<std::size_t>(r) * f.width];
        for (int c = 0; c < f.width; ++c)
        {
            if (row[c] == 0)
                continue;
            const float z = static_cast<float>(row[c]) * 0.001f;
            const Eigen::Vector3f ray = R * Eigen::Vector3f(xn[static_cast<std::size_t>(c)], yn, 1.0f);
            const Eigen::Vector3f pw = ray * z + t;

            const float gx = std::floor(pw.x() * inv_voxel_);
            const float gy = std::floor(pw.y() * inv_voxel_);
            const float gz = std::floor(pw.z() * inv_voxel_);
            // Reject non-finite and far-out-of-range values before the int cast.
            if (!(std::fabs(gx) < 1.0e6f && std::fabs(gy) < 1.0e6f && std::fabs(gz) < 1.0e6f))
                continue;
            std::uint64_t key;
            if (!pack_key(static_cast<int>(gx), static_cast<int>(gy), static_cast<int>(gz), key))
                continue;

            // Offset from the voxel centre: small numbers, so the running
            // sum stays accurate however far the map is from the origin.
            const double ox = static_cast<double>(pw.x() - (gx + 0.5f) * voxel);
            const double oy = static_cast<double>(pw.y() - (gy + 0.5f) * voxel);
            const double oz = static_cast<double>(pw.z() - (gz + 0.5f) * voxel);

            // Inverse-variance weight for stereo depth: sigma_z ~ z^2 / fb.
            double w = 1.0;
            if (weighted)
            {
                const double q = static_cast<double>(f.fb) / (static_cast<double>(z) * static_cast<double>(z));
                w = q * q;
            }

            // The point's height is wrong by the depth's error times the ray's
            // climb, and by the pixel's own extent at that range.
            float depth_precision = 0.0f, sideways_precision = 0.0f;
            if (weighted)
            {
                const float per_pixel = z * z / f.fb * std::max(std::fabs(ray.z()), 1.0e-3f);
                depth_precision = 1.0f / (per_pixel * per_pixel);
                const float sideways = z * z / f.fb * std::max(std::hypot(ray.x(), ray.y()), 1.0e-3f);
                sideways_precision = 1.0f / (sideways * sideways);
            }
            const float pixel = z * static_cast<float>(f.stride) / f.K.fy;
            const float pixel_precision = 12.0f / (pixel * pixel);

            if (sign > 0)
            {
                Voxel& vx = voxels_[key];
                vx.depth_precision += depth_precision;
                vx.pixel_precision += pixel_precision;
                vx.sideways_precision += sideways_precision;
                vx.sx += w * ox;
                vx.sy += w * oy;
                vx.sz += w * oz;
                vx.sw += w;
                ++vx.n;
            }
            else
            {
                Voxel* found = voxels_.find(key);
                if (!found)
                    continue;
                Voxel& vx = *found;
                if (vx.n <= 1)
                {
                    voxels_.erase(key);
                    continue;
                }
                vx.depth_precision = std::max(0.0f, vx.depth_precision - depth_precision);
                vx.pixel_precision = std::max(0.0f, vx.pixel_precision - pixel_precision);
                vx.sideways_precision = std::max(0.0f, vx.sideways_precision - sideways_precision);
                vx.sx -= w * ox;
                vx.sy -= w * oy;
                vx.sz -= w * oz;
                vx.sw -= w;
                --vx.n;
            }
        }
    }
    if (occ_)
        occ_->apply(f, Tws, sign);
    ++revision_;
    if (scan_log_)
    {
        const std::uint8_t kind = 1;
        const std::int32_t shape[6] = {sign, f.width, f.height, f.stride, f.offset, f.sensor};
        float optics[17] = {f.K.fx, f.K.fy, f.K.cx, f.K.cy, f.fb};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                optics[5 + r * 4 + c] = Tws(r, c);
        scan_log_->write(reinterpret_cast<const char*>(&kind), 1);
        scan_log_->write(reinterpret_cast<const char*>(shape), sizeof(shape));
        scan_log_->write(reinterpret_cast<const char*>(optics), sizeof(optics));
        scan_log_->write(reinterpret_cast<const char*>(f.depth_mm.data()),
                         static_cast<std::streamsize>(f.depth_mm.size() * sizeof(std::uint16_t)));
    }
}

std::size_t DenseMap::drop_too_near(DepthFrame& f, const Pose& Tws) const
{
    if (!occ_ || cfg_.occ_too_near_hits <= 0 || f.empty() || f.K.fx == 0.0f || f.K.fy == 0.0f)
        return 0;
    const Eigen::Matrix3f R = Tws.linear();
    const Eigen::Vector3f t = Tws.translation();
    const float nearest = cfg_.min_depth_m + cfg_.occ_voxel_size_m;
    std::size_t dropped = 0;
    for (int r = 0; r < f.height; ++r)
    {
        const float yn = (static_cast<float>(f.offset + r * f.stride) - f.K.cy) / f.K.fy;
        std::uint16_t* row = &f.depth_mm[static_cast<std::size_t>(r) * f.width];
        for (int c = 0; c < f.width; ++c)
        {
            if (row[c] == 0)
                continue;
            const Eigen::Vector3f ray((static_cast<float>(f.offset + c * f.stride) - f.K.cx) / f.K.fx, yn, 1.0f);
            const float length = ray.norm();
            if (occ_->matter_within(t, R * (ray / length), nearest * length, cfg_.occ_too_near_hits))
            {
                row[c] = 0;
                ++dropped;
            }
        }
    }
    f.valid -= std::min<std::size_t>(dropped, f.valid);
    return dropped;
}

void DenseMap::mark_scans(std::uint64_t stamp)
{
    if (!scan_log_)
        return;
    const std::uint8_t kind = 2;
    scan_log_->write(reinterpret_cast<const char*>(&kind), 1);
    scan_log_->write(reinterpret_cast<const char*>(&stamp), sizeof(stamp));
    scan_log_->flush();
}

bool DenseMap::insert_keyframe(std::uint64_t id, const Pose& Twc, DepthFrame frame, bool active)
{
    if (frame.empty() || keyframes_.count(id))
        return false;
    drop_too_near(frame, Twc * frame.T_cam_sensor);
    Entry& e = keyframes_[id];
    e.scans.push_back(std::move(frame));
    e.Twc = Twc;
    e.active = active;
    ++num_scans_;
    if (active)
    {
        ++num_active_;
        apply(e, +1);
    }
    else
        stow(e);
    return true;
}

bool DenseMap::add_scan(std::uint64_t id, DepthFrame frame)
{
    auto it = keyframes_.find(id);
    if (it == keyframes_.end() || frame.empty())
        return false;
    Entry& e = it->second;
    for (const DepthFrame& f: e.scans)
        if (f.sensor == frame.sensor)
            return false;
    drop_too_near(frame, e.Twc * frame.T_cam_sensor);
    e.scans.push_back(std::move(frame));
    ++num_scans_;
    e.lifts.resize(e.scans.size(), Pose::Identity());
    if (e.active)
        apply_lifted(e, e.scans.size() - 1, +1);
    else
        stow(e);
    return true;
}

bool DenseMap::has_scan(std::uint64_t id, int sensor) const
{
    auto it = keyframes_.find(id);
    if (it == keyframes_.end())
        return false;
    for (const DepthFrame& f: it->second.scans)
        if (f.sensor == sensor)
            return true;
    return false;
}

bool DenseMap::update_pose(std::uint64_t id, const Pose& Twc)
{
    auto it = keyframes_.find(id);
    if (it == keyframes_.end())
        return false;
    Entry& e = it->second;

    const float dt = (Twc.translation() - e.Twc.translation()).norm();
    const Eigen::Matrix3f dR = e.Twc.linear().transpose() * Twc.linear();
    const float c = std::min(1.0f, std::max(-1.0f, 0.5f * (dR.trace() - 1.0f)));
    const float dangle = std::acos(c);

    const bool unchanged = (dt == 0.0f && dangle == 0.0f);
    if (unchanged || (dt <= cfg_.reintegrate_trans_m && dangle <= rot_threshold_rad_))
        return false;

    if (!e.active)
    {
        e.Twc = Twc;
        return false;
    }
    apply(e, -1);
    e.Twc = Twc;
    apply(e, +1);
    return true;
}

bool DenseMap::set_active(std::uint64_t id, bool active)
{
    auto it = keyframes_.find(id);
    if (it == keyframes_.end() || it->second.active == active)
        return false;
    Entry& e = it->second;
    if (active)
    {
        fetch(e);
        e.active = true;
        ++num_active_;
        apply(e, +1);
    }
    else
    {
        apply(e, -1);
        e.active = false;
        --num_active_;
        stow(e);
    }
    return true;
}

bool DenseMap::remove_keyframe(std::uint64_t id)
{
    auto it = keyframes_.find(id);
    if (it == keyframes_.end())
        return false;
    if (it->second.active)
    {
        apply(it->second, -1);
        --num_active_;
    }
    num_scans_ -= it->second.scans.size();
    num_stowed_ -= it->second.stowed;
    keyframes_.erase(it);
    return true;
}

void DenseMap::clear()
{
    if (!voxels_.empty())
        ++revision_;
    voxels_.clear();
    if (occ_)
        occ_->clear();
    keyframes_.clear();
    num_active_ = 0;
    num_scans_ = 0;
    num_stowed_ = 0;
}

bool DenseMap::is_active(std::uint64_t id) const
{
    auto it = keyframes_.find(id);
    return it != keyframes_.end() && it->second.active;
}

std::vector<std::uint64_t> DenseMap::keyframe_ids() const
{
    std::vector<std::uint64_t> ids;
    ids.reserve(keyframes_.size());
    for (const auto& kv: keyframes_)
        ids.push_back(kv.first);
    return ids;
}

std::size_t DenseMap::extract_points(std::vector<float>& xyz, std::uint32_t keep_one_in) const
{
    const std::uint64_t k = std::max<std::uint32_t>(1, keep_one_in);
    xyz.clear();
    xyz.reserve(voxels_.size() / k * 3);
    const std::uint32_t min_n = static_cast<std::uint32_t>(std::max(1, cfg_.min_voxel_points));
    const float voxel = cfg_.voxel_size_m;
    const float half = 0.5f * voxel;
    // Chosen by the voxel's key alone, so the same voxels every call.
    // (32-bit hash * k) >> 32 is uniform in [0, k) without a division.
    const auto keep = [k](std::uint64_t key) {
        return k == 1 || ((((key * 0x9E3779B97F4A7C15ull) >> 32) * k) >> 32) == 0;
    };
    voxels_.for_each(keep, [&](std::uint64_t key, const Voxel& vx) {
        if (vx.n < min_n || !(vx.sw > 0.0))
            return;
        int ix, iy, iz;
        unpack_key(key, ix, iy, iz);
        const double inv_w = 1.0 / vx.sw;
        // Clamp: add/remove rounding can leave the mean offset a hair
        // outside the voxel.
        const float ox = std::min(half, std::max(-half, static_cast<float>(vx.sx * inv_w)));
        const float oy = std::min(half, std::max(-half, static_cast<float>(vx.sy * inv_w)));
        const float oz = std::min(half, std::max(-half, static_cast<float>(vx.sz * inv_w)));
        xyz.push_back((static_cast<float>(ix) + 0.5f) * voxel + ox);
        xyz.push_back((static_cast<float>(iy) + 0.5f) * voxel + oy);
        xyz.push_back((static_cast<float>(iz) + 0.5f) * voxel + oz);
    });
    return xyz.size() / 3;
}

std::size_t DenseMap::extract_box(const Eigen::Vector3f& lo, const Eigen::Vector3f& hi, std::vector<float>& xyz,
                                  std::vector<float>* precision) const
{
    xyz.clear();
    if (precision)
        precision->clear();
    const std::uint32_t min_n = static_cast<std::uint32_t>(std::max(1, cfg_.min_voxel_points));
    const float voxel = cfg_.voxel_size_m;
    const float half = 0.5f * voxel;
    int first[3], last[3];
    for (int a = 0; a < 3; ++a)
    {
        first[a] = static_cast<int>(std::ceil(lo[a] * inv_voxel_ - 0.5f));
        last[a] = static_cast<int>(std::ceil(hi[a] * inv_voxel_ - 0.5f));
    }
    const auto inside = [&](std::uint64_t key) {
        int ix, iy, iz;
        unpack_key(key, ix, iy, iz);
        return ix >= first[0] && ix < last[0] && iy >= first[1] && iy < last[1] && iz >= first[2] && iz < last[2];
    };
    voxels_.for_each(inside, [&](std::uint64_t key, const Voxel& vx) {
        if (vx.n < min_n || !(vx.sw > 0.0))
            return;
        int ix, iy, iz;
        unpack_key(key, ix, iy, iz);
        const double inv_w = 1.0 / vx.sw;
        const float ox = std::min(half, std::max(-half, static_cast<float>(vx.sx * inv_w)));
        const float oy = std::min(half, std::max(-half, static_cast<float>(vx.sy * inv_w)));
        const float oz = std::min(half, std::max(-half, static_cast<float>(vx.sz * inv_w)));
        xyz.push_back((static_cast<float>(ix) + 0.5f) * voxel + ox);
        xyz.push_back((static_cast<float>(iy) + 0.5f) * voxel + oy);
        xyz.push_back((static_cast<float>(iz) + 0.5f) * voxel + oz);
        if (precision)
        {
            precision->push_back(vx.depth_precision / static_cast<float>(vx.n));
            precision->push_back(vx.pixel_precision / static_cast<float>(vx.n));
            precision->push_back(vx.sideways_precision / static_cast<float>(vx.n));
        }
    });
    return xyz.size() / 3;
}

bool DenseMap::save_ply(const std::string& path) const
{
    std::vector<float> xyz;
    const std::size_t n = extract_points(xyz);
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
