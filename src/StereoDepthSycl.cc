/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza. Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of
 * Zaragoza.
 *
 * Modifications Copyright (C) 2026 Shromm Gaind.
 * Added 2026: the stereo matcher's two heavy stages on a GPU, through SYCL.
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

// The StereoBackend of StereoDepth.h on a GPU, written in SYCL and built
// with AdaptiveCpp (whose CUDA backend runs it on an NVIDIA card or a
// Jetson), to the same disparities as the CPU backend. match() keeps a whole
// match on the device, from the two pictures up to the left eye's disparity
// down; sgm(), sgm_windowed() and flow() are its stages one at a time.
//
// In the environment: ORB_SLAM3_STEREO_PROFILE waits for and times each
// stage and prints the sums; ORB_SLAM3_STEREO_STAGED declines match(), for
// the stages with the CPU between them; ORB_SLAM3_STEREO_PATH_TILE=<pixels>
// begins the paths' costs again every that many pixels (more work-groups at
// once, and not the CPU's disparities).
//
// Only this file needs the SYCL compiler; it is built as its own small
// library (see CMakeLists.txt, ORB_SLAM3_STEREO_SYCL) and reached through
// make_sycl_stereo_backend().

#include "StereoDepth.h"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace dense_mapping {
namespace {

constexpr int kReachAcross = 4, kReachDown = 3;
constexpr int kSmallStep = 8, kLargeStep = 80, kWall = 1 << 14;
constexpr int kUniquenessPercent = 10, kAgreementPx = 1, kSearchedAtLeast = 3;
constexpr int kNoMatch = -1;
constexpr float kTau = 0.25f, kLambda = 0.15f, kTheta = 0.3f, kCubic = -0.75f;
constexpr int kWarps = 2, kMedians = 2, kSteps = 10;
constexpr float kDenoiseStep = 0.35355338f;
constexpr int kMedianReach = 2, kMedianWindow = 25;
// The flow's dual, which stays within one either way, is kept in 16 bits: a third fewer bytes a step.
constexpr float kDualSteps = 32767.0f, kDualStep = 1.0f / kDualSteps;
constexpr int kLanes = stereo::kWindowLevels;
constexpr float kLeft = -1.0f;
constexpr int kMostHalvings = 5, kSpeckPixels = 150;
constexpr float kSpeckStepPx = 1.0f, kFlowAgreementPx = 1.0f, kRoomKept = 8.0f;
constexpr int kPathAcross[8] = {1, -1, 0, 1, -1, 0, 1, -1}, kPathDown[8] = {0, 0, 1, 1, 1, -1, -1, -1};

// Where each path's work-groups end among all the paths': a group a line, or with `tile` a stretch
// of that many pixels of a line, the path's costs beginning again at each stretch.
struct Lines {
    int end[8] = {};
    int tile = 0;

    Lines(int first, int paths, int width, int height, int tile_px) : tile(tile_px) {
        for (int i = first; i < paths; ++i) {
            const int lines = kPathDown[i] == 0 ? height : (kPathAcross[i] == 0 ? width : width + height - 1);
            end[i] = (i > first ? end[i - 1] : 0) + lines * stretches(kPathDown[i] == 0 ? width : height);
        }
    }

    int stretches(int steps) const { return tile > 0 ? (steps + tile - 1) / tile : 1; }
};

inline int lesser(int a, int b) { return a < b ? a : b; }
inline int greater(int a, int b) { return a > b ? a : b; }
inline int denoise_steps(float lambda) { return lesser(greater(static_cast<int>(std::lround(18.0f / lambda)), 12), 160); }

// A row's value at `at` by the cubic through its four pixels about it, the
// row's ends standing for what lies past them.
template <typename T> inline float sampled(const T* row, int width, float at) {
    const float base = sycl::floor(at), t = at - base, a = kCubic;
    const float before = ((a * (t + 1.0f) - 5.0f * a) * (t + 1.0f) + 8.0f * a) * (t + 1.0f) - 4.0f * a;
    const float here = ((a + 2.0f) * t - (a + 3.0f)) * t * t + 1.0f;
    const float next = ((a + 2.0f) * (1.0f - t) - (a + 3.0f)) * (1.0f - t) * (1.0f - t) + 1.0f;
    const float weights[4] = {before, here, next, 1.0f - before - here - next};
    const float first = sycl::fmin(sycl::fmax(base - 1.0f, -4.0f), static_cast<float>(width) + 4.0f);
    float sum = 0.0f;
    for (int j = 0; j < 4; ++j)
        sum += static_cast<float>(row[lesser(greater(static_cast<int>(first) + j, 0), width - 1)]) * weights[j];
    return sum;
}

// The median of 25 values, which it reorders: Devillard's 99 exchanges leave it in the thirteenth place.
inline float median_of(float* w) {
    const auto exchange = [](float& a, float& b) {
        const float lesser_one = a < b ? a : b;
        b = a < b ? b : a;
        a = lesser_one;
    };
    exchange(w[0], w[1]); exchange(w[3], w[4]); exchange(w[2], w[4]); exchange(w[2], w[3]); exchange(w[6], w[7]); exchange(w[5], w[7]);
    exchange(w[5], w[6]); exchange(w[9], w[10]); exchange(w[8], w[10]); exchange(w[8], w[9]); exchange(w[12], w[13]); exchange(w[11], w[13]);
    exchange(w[11], w[12]); exchange(w[15], w[16]); exchange(w[14], w[16]); exchange(w[14], w[15]); exchange(w[18], w[19]); exchange(w[17], w[19]);
    exchange(w[17], w[18]); exchange(w[21], w[22]); exchange(w[20], w[22]); exchange(w[20], w[21]); exchange(w[23], w[24]); exchange(w[2], w[5]);
    exchange(w[3], w[6]); exchange(w[0], w[6]); exchange(w[0], w[3]); exchange(w[4], w[7]); exchange(w[1], w[7]); exchange(w[1], w[4]);
    exchange(w[11], w[14]); exchange(w[8], w[14]); exchange(w[8], w[11]); exchange(w[12], w[15]); exchange(w[9], w[15]); exchange(w[9], w[12]);
    exchange(w[13], w[16]); exchange(w[10], w[16]); exchange(w[10], w[13]); exchange(w[20], w[23]); exchange(w[17], w[23]); exchange(w[17], w[20]);
    exchange(w[21], w[24]); exchange(w[18], w[24]); exchange(w[18], w[21]); exchange(w[19], w[22]); exchange(w[8], w[17]); exchange(w[9], w[18]);
    exchange(w[0], w[18]); exchange(w[0], w[9]); exchange(w[10], w[19]); exchange(w[1], w[19]); exchange(w[1], w[10]); exchange(w[11], w[20]);
    exchange(w[2], w[20]); exchange(w[2], w[11]); exchange(w[12], w[21]); exchange(w[3], w[21]); exchange(w[3], w[12]); exchange(w[13], w[22]);
    exchange(w[4], w[22]); exchange(w[4], w[13]); exchange(w[14], w[23]); exchange(w[5], w[23]); exchange(w[5], w[14]); exchange(w[15], w[24]);
    exchange(w[6], w[24]); exchange(w[6], w[15]); exchange(w[7], w[16]); exchange(w[7], w[19]); exchange(w[13], w[21]); exchange(w[15], w[23]);
    exchange(w[7], w[13]); exchange(w[7], w[15]); exchange(w[1], w[9]); exchange(w[3], w[11]); exchange(w[5], w[17]); exchange(w[11], w[17]);
    exchange(w[9], w[17]); exchange(w[4], w[10]); exchange(w[6], w[12]); exchange(w[7], w[14]); exchange(w[4], w[6]); exchange(w[4], w[7]);
    exchange(w[12], w[14]); exchange(w[10], w[14]); exchange(w[6], w[7]); exchange(w[10], w[12]); exchange(w[6], w[10]); exchange(w[6], w[17]);
    exchange(w[12], w[17]); exchange(w[7], w[17]); exchange(w[7], w[10]); exchange(w[12], w[18]); exchange(w[7], w[12]); exchange(w[10], w[18]);
    exchange(w[12], w[20]); exchange(w[10], w[20]); exchange(w[10], w[12]);
    return w[kMedianWindow / 2];
}

// The flow at a pixel after TV-L1's step on the data term and the divergence of its dual.
inline float stepped(const float* rho, const float* slope, const float* flow, const std::int16_t* across,
                     const std::int16_t* down, int width, int at, int x, int y) {
    const float l_t = kLambda * kTheta, along = slope[at], g = along * along;
    const float residual = rho[at] + along * flow[at];
    float step = 0.0f;
    if (residual < -l_t * g) step = l_t * along;
    else if (residual > l_t * g) step = -l_t * along;
    else if (g > 1.1920929e-7f) step = -residual / g * along;
    const int before = x > 0 ? across[at - 1] : 0;
    const int above = y > 0 ? down[at - width] : 0;
    return flow[at] + step + kTheta * kDualStep * static_cast<float>(across[at] - before + down[at] - above);
}

// The root of a pixel's patch, each pixel passed on the way pointed nearer to it.
inline int root_of(int* parent, int p) {
    while (true) {
        const int above = parent[p];
        if (above == p) return p;
        const int beyond = parent[above];
        if (beyond != above) parent[p] = beyond;
        p = above;
    }
}

// Two pixels' patches made one, under the lesser of their roots.
inline void united(int* parent, int a, int b) {
    while (true) {
        a = root_of(parent, a);
        b = root_of(parent, b);
        if (a == b) return;
        const int low = lesser(a, b), high = greater(a, b);
        int expected = high;
        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device> at(parent[high]);
        if (at.compare_exchange_strong(expected, low)) return;
    }
}

// Device memory kept between frames, grown when a frame needs more.
struct Room {
    void* at = nullptr;
    std::size_t bytes = 0;

    template <typename T> T* of(sycl::queue& q, std::size_t count) {
        const std::size_t wanted = count * sizeof(T);
        if (wanted > bytes) {
            if (at) {
                q.wait();
                sycl::free(at, q);
            }
            bytes = 0;
            at = sycl::malloc_device(wanted, q);
            if (at) bytes = wanted;
        }
        return static_cast<T*>(at);
    }
};

class SyclBackend final : public StereoBackend {
public:
    explicit SyclBackend(const sycl::device& device)
        : q_(device, sycl::property::queue::in_order()),
          name_("sycl: " + device.get_info<sycl::info::device::name>()),
          profiled_(std::getenv("ORB_SLAM3_STEREO_PROFILE") != nullptr),
          staged_(std::getenv("ORB_SLAM3_STEREO_STAGED") != nullptr),
          tile_(std::getenv("ORB_SLAM3_STEREO_PATH_TILE") ? std::atoi(std::getenv("ORB_SLAM3_STEREO_PATH_TILE")) : 0) {
        const std::vector<std::size_t> sizes = device.get_info<sycl::info::device::sub_group_sizes>();
        warps_ = sizes.size() == 1 && sizes[0] == static_cast<std::size_t>(kLanes);
    }

    ~SyclBackend() override {
        try {
            q_.wait();
        } catch (...) {
        }
        for (const auto& stage : spent_)
            std::fprintf(stderr, "[Dense] stereo profile %-16s %9.2f ms in %d\n", stage.first.c_str(),
                         stage.second.ms, stage.second.times);
        for (auto& size : pyramid_)
            for (Room& room : size)
                if (room.at) sycl::free(room.at, q_);
        for (auto& size : eyes_)
            for (Room& room : size)
                if (room.at) sycl::free(room.at, q_);
        for (Room& room : smooth_)
            if (room.at) sycl::free(room.at, q_);
        for (Room* room : {&masks_, &whole_, &half_lowest_, &parent_, &count_})
            if (room->at) sycl::free(room->at, q_);
        Room* rooms[] = {&grey_[0], &grey_[1], &census_[0], &census_[1], &total_, &winner_, &right_best_,
                         &agreed_, &disparity_[0], &disparity_[1], &slope_, &warped_slope_, &rho_,
                         &flow_[0], &flow_[1], &median_, &across_[0], &across_[1], &down_[0], &down_[1], &lowest_, &right_pack_};
        for (Room* room : rooms)
            if (room->at) sycl::free(room->at, q_);
    }

    const char* name() const override { return name_.c_str(); }

    bool sgm(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels,
             int census_slack, bool eight_paths, float* left_disparity, float* right_disparity) override {
        if (width <= 0 || height <= 0 || levels < 2 || levels > stereo::kMostLevels) return false;
        try {
            return Sgm(left, right, width, height, levels, census_slack, eight_paths, left_disparity,
                       right_disparity);
        } catch (const std::exception& e) {
            Complain("sgm", e.what());
            return false;
        }
    }

    bool sgm_windowed(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels,
                      int census_slack, bool eight_paths, const StereoWindow& window, const std::int16_t* lowest,
                      float* left_disparity, float* right_disparity) override {
        if (!warps_ || width <= 0 || height <= 0 || levels < kLanes || levels > stereo::kMostLevels ||
            window.width <= 0 || window.height <= 0 || window.x < 0 || window.y < 0 ||
            window.x + window.width > width || window.y + window.height > height)
            return false;
        try {
            return SgmWindowed(left, right, width, height, levels, census_slack, eight_paths, window, lowest,
                               left_disparity, right_disparity);
        } catch (const std::exception& e) {
            Complain("windowed sgm", e.what());
            return false;
        }
    }

    bool match(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels,
               const StereoConfig& cfg, int halvings, float look_x, float look_y, StereoWindow& fovea,
               float* disparity) override {
        if (staged_ || width <= 0 || height <= 0 || levels < 2 || levels > stereo::kMostLevels || halvings < 0 ||
            halvings > kMostHalvings || !warps_)
            return false;
        try {
            return Match(left, right, width, height, levels, cfg, halvings, look_x, look_y, fovea, disparity);
        } catch (const std::exception& e) {
            Complain("match", e.what());
            return false;
        }
    }

    bool denoise(std::uint8_t* picture, int width, int height, float lambda) override {
        if (width <= 0 || height <= 0 || !(lambda > 0.0f)) return false;
        try {
            const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
            std::uint8_t* grey = grey_[0].of<std::uint8_t>(q_, pixels);
            if (!grey) return false;
            Began();
            q_.memcpy(grey, picture, pixels);
            if (!Denoise(grey, width, height, lambda)) return false;
            q_.memcpy(picture, grey, pixels);
            q_.wait_and_throw();
            Lap("denoise");
            return true;
        } catch (const std::exception& e) {
            Complain("denoise", e.what());
            return false;
        }
    }

    bool flow(const std::uint8_t* from, const std::uint8_t* to, int width, int height, float* u) override {
        if (width <= 0 || height <= 0) return false;
        try {
            return Flow(from, to, width, height, u);
        } catch (const std::exception& e) {
            Complain("flow", e.what());
            return false;
        }
    }

private:
    // With ORB_SLAM3_STEREO_PROFILE in the environment each stage is waited for and timed, and the
    // stages' sums are printed as the backend goes: slower, for finding where a device's time goes.
    void Began() {
        if (profiled_) lap_ = std::chrono::steady_clock::now();
    }

    void Lap(const char* stage) {
        if (!profiled_) return;
        q_.wait();
        const auto now = std::chrono::steady_clock::now();
        Spent& spent = spent_[stage];
        spent.ms += std::chrono::duration<double, std::milli>(now - lap_).count();
        ++spent.times;
        lap_ = now;
    }

    void Complain(const char* stage, const char* what) {
        if (complained_) return;
        complained_ = true;
        std::fprintf(stderr, "[Dense] stereo %s on %s failed (%s); using the CPU\n", stage, name_.c_str(), what);
    }

    bool Sgm(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels, int slack,
             bool eight_paths, float* left_out, float* right_out) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        std::uint8_t* grey[2] = {grey_[0].of<std::uint8_t>(q_, pixels), grey_[1].of<std::uint8_t>(q_, pixels)};
        float* dl = disparity_[0].of<float>(q_, pixels);
        float* dr = disparity_[1].of<float>(q_, pixels);
        if (!grey[0] || !grey[1] || !dl || !dr) return false;
        Began();
        q_.memcpy(grey[0], left, pixels);
        q_.memcpy(grey[1], right, pixels);
        if (!SgmOn(grey[0], grey[1], width, height, levels, slack, eight_paths, dl, dr)) return false;
        q_.memcpy(left_out, dl, pixels * sizeof(float));
        q_.memcpy(right_out, dr, pixels * sizeof(float));
        q_.wait_and_throw();
        Lap("taken back");
        return true;
    }

    // The whole range searched between two pictures on the device, to each eye's disparity there.
    bool SgmOn(const std::uint8_t* g0, const std::uint8_t* g1, int width, int height, int levels, int slack,
               bool eight_paths, float* dl, float* dr) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        std::uint64_t* census[2] = {census_[0].of<std::uint64_t>(q_, pixels),
                                    census_[1].of<std::uint64_t>(q_, pixels)};
        std::uint16_t* total = total_.of<std::uint16_t>(q_, pixels * static_cast<std::size_t>(levels) + 2);
        int* winner = winner_.of<int>(q_, pixels);
        int* right_best = right_best_.of<int>(q_, pixels);
        int* agreed = agreed_.of<int>(q_, pixels);
        if (!census[0] || !census[1] || !total || !winner || !right_best || !agreed) return false;

        const sycl::range<2> picture(static_cast<std::size_t>(height), static_cast<std::size_t>(width));
        Census(g0, census[0], width, height, slack);
        Census(g1, census[1], width, height, slack);
        Lap("census");

        // One work-group a path's line, one work-item a disparity: the line walked a pixel at a
        // time, each pixel's path costs from the one before, added to its sums. The first path
        // begins the sums; the others' lines then run together, two disparities' sums to a word.
        const std::size_t items = static_cast<std::size_t>((levels + 31) / 32 * 32);
        const std::uint64_t* cl = census[0];
        const std::uint64_t* cr = census[1];
        std::uint32_t* words = reinterpret_cast<std::uint32_t*>(total);
        const int paths = eight_paths ? 8 : 5;
        for (int pass = 0; pass < 2; ++pass) {
            const bool begins = pass == 0;
            const int first = begins ? 0 : 1;
            const Lines lines(first, begins ? 1 : paths, width, height, tile_);
            const std::size_t all = static_cast<std::size_t>(lines.end[begins ? 0 : paths - 1]);
            q_.submit([&](sycl::handler& h) {
                sycl::local_accessor<std::uint16_t, 1> previous(sycl::range<1>(static_cast<std::size_t>(levels) + 2),
                                                                h);
                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(all * items), sycl::range<1>(items)),
                               [=](sycl::nd_item<1> item) {
                    const sycl::group<1> group = item.get_group();
                    const int k = static_cast<int>(item.get_local_id(0));
                    int path = first, line = static_cast<int>(item.get_group(0));
                    while (line >= lines.end[path]) ++path;
                    if (path > first) line -= lines.end[path - 1];
                    const int dx = kPathAcross[path], dy = kPathDown[path];
                    const int length = dy == 0 ? width : height, stretches = lines.stretches(length);
                    const int from_step = (line % stretches) * lines.tile;
                    const int steps = lines.tile > 0 ? lesser(from_step + lines.tile, length) : length;
                    line /= stretches;
                    const bool searched = k < levels;
                    int x = (dy == 0 ? (dx > 0 ? 0 : width - 1) : (dx > 0 ? line - (height - 1) : line)) + from_step * dx;
                    int y = (dy == 0 ? line : (dy > 0 ? 0 : height - 1)) + from_step * dy;
                    if (k == 0) {
                        previous[0] = static_cast<std::uint16_t>(kWall);
                        previous[static_cast<std::size_t>(levels) + 1] = static_cast<std::uint16_t>(kWall);
                    }
                    bool started = false;
                    int least = 0;
                    for (int step = from_step; step < steps; ++step, x += dx, y += dy) {
                        if (x < 0 || x >= width) continue;
                        int value = 0xFFFF;
                        if (searched) {
                            const int at = y * width + x;
                            const int cost =
                                static_cast<int>(sycl::popcount(cl[at] ^ cr[y * width + greater(x - k, 0)]));
                            if (started) {
                                const int best =
                                    lesser(lesser(static_cast<int>(previous[k + 1]), previous[k] + kSmallStep),
                                           lesser(previous[k + 2] + kSmallStep, least + kLargeStep));
                                value = cost + best - least;
                            } else {
                                value = cost;
                            }
                            const std::size_t sum = static_cast<std::size_t>(at) * static_cast<std::size_t>(levels) +
                                                    static_cast<std::size_t>(k);
                            if (begins) {
                                total[sum] = static_cast<std::uint16_t>(value);
                            } else {
                                sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>
                                    sums(words[sum / 2]);
                                sums.fetch_add(static_cast<std::uint32_t>(value) << (16 * (sum & 1)));
                            }
                        }
                        sycl::group_barrier(group);
                        if (searched) previous[k + 1] = static_cast<std::uint16_t>(value);
                        least = sycl::reduce_over_group(group, value, sycl::minimum<int>());
                        sycl::group_barrier(group);
                        started = true;
                    }
                });
            });
        }

        Lap("paths");
        q_.parallel_for(picture, [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            const std::uint16_t* sums =
                total + static_cast<std::size_t>(y * width + x) * static_cast<std::size_t>(levels);
            int least = 0x10000, k = 0;
            for (int i = 0; i < levels; ++i)
                if (sums[i] < least) {
                    least = sums[i];
                    k = i;
                }
            int kept = kNoMatch;
            if (x >= k + kSearchedAtLeast - 1) {
                const int bar = least * 100 / (100 - kUniquenessPercent);
                int within = 0, near = 0;
                for (int i = 0; i < levels; ++i)
                    if (sums[i] <= bar) {
                        ++within;
                        if (i - k <= 1 && k - i <= 1) ++near;
                    }
                if (within <= near) kept = k;
            }
            winner[y * width + x] = kept;
        });
        q_.parallel_for(picture, [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            int least = 0xFFFF, best = kNoMatch;
            for (int k = 0; k < levels && x + k < width; ++k) {
                const int sum = total[static_cast<std::size_t>(y * width + x + k) * static_cast<std::size_t>(levels) +
                                      static_cast<std::size_t>(k)];
                if (sum < least) {
                    least = sum;
                    best = k;
                }
            }
            right_best[y * width + x] = best;
        });
        q_.parallel_for(picture, [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            const int at = y * width + x, k = winner[at];
            agreed[at] = kNoMatch;
            dl[at] = std::numeric_limits<float>::quiet_NaN();
            if (k == kNoMatch) return;
            const int right = greater(right_best[at - k], 0);
            if (right - k > kAgreementPx || k - right > kAgreementPx) return;
            const std::uint16_t* sums = total + static_cast<std::size_t>(at) * static_cast<std::size_t>(levels);
            float fraction = 0.0f;
            if (k > 0 && k + 1 < levels) {
                const float before = sums[k - 1], after = sums[k + 1];
                const float curve = before + after - 2.0f * static_cast<float>(sums[k]);
                if (curve > 0.0f) fraction = (before - after) / (2.0f * curve);
            }
            agreed[at] = k;
            dl[at] = static_cast<float>(k) + fraction;
        });
        q_.parallel_for(picture, [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            const int at = y * width + x, k = right_best[at];
            bool holds = false;
            if (k != kNoMatch) {
                const int back = agreed[at + k];
                holds = back != kNoMatch && back - k <= kAgreementPx && k - back <= kAgreementPx;
            }
            dr[at] = holds ? static_cast<float>(k) : std::numeric_limits<float>::quiet_NaN();
        });
        Lap("winners");
        return true;
    }

    // Each pixel's census: a bit for each neighbour in the window darker than it by more than the slack.
    void Census(const std::uint8_t* g, std::uint64_t* c, int width, int height, int slack) {
        q_.parallel_for(sycl::range<2>(static_cast<std::size_t>(height), static_cast<std::size_t>(width)),
                        [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            const int centre = g[y * width + x];
            std::uint64_t bits = 0;
            for (int dy = -kReachDown; dy <= kReachDown; ++dy) {
                const int row = lesser(greater(y + dy, 0), height - 1) * width;
                for (int dx = -kReachAcross; dx <= kReachAcross; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const int across = x + dx;
                    bits <<= 1;
                    if (across >= 0 && across < width && g[row + across] + slack < centre) bits |= 1;
                }
            }
            c[y * width + x] = bits;
        });
    }

    bool SgmWindowed(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels,
                     int slack, bool eight_paths, const StereoWindow& window, const std::int16_t* lowest_host,
                     float* left_out, float* right_out) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        const int rw = window.width, rh = window.height, x0 = window.x, y0 = window.y;
        const std::size_t inside = static_cast<std::size_t>(rw) * static_cast<std::size_t>(rh);
        std::uint8_t* grey[2] = {grey_[0].of<std::uint8_t>(q_, pixels), grey_[1].of<std::uint8_t>(q_, pixels)};
        std::int16_t* lowest = lowest_.of<std::int16_t>(q_, inside);
        float* dl = disparity_[0].of<float>(q_, inside);
        float* dr = disparity_[1].of<float>(q_, inside);
        if (!grey[0] || !grey[1] || !lowest || !dl || !dr) return false;
        Began();
        q_.memcpy(grey[0], left, pixels);
        q_.memcpy(grey[1], right, pixels);
        q_.memcpy(lowest, lowest_host, inside * sizeof(std::int16_t));
        if (!WindowedOn(grey[0], grey[1], width, height, levels, slack, eight_paths, window, lowest, dl, dr))
            return false;
        for (auto& eye : found_) eye.resize(inside);
        q_.memcpy(found_[0].data(), dl, inside * sizeof(float));
        q_.memcpy(found_[1].data(), dr, inside * sizeof(float));
        q_.wait_and_throw();
        Lap("window back");
        float* outs[2] = {left_out, right_out};
        for (int eye = 0; eye < 2; ++eye)
            for (int ry = 0; ry < rh; ++ry) {
                const float* from = found_[eye].data() + static_cast<std::size_t>(ry) * rw;
                float* to = outs[eye] + static_cast<std::size_t>(y0 + ry) * width + x0;
                for (int rx = 0; rx < rw; ++rx)
                    if (from[rx] != kLeft) to[rx] = from[rx];
            }
        return true;
    }

    // The windowed search between two pictures on the device, to each eye's disparity over the
    // window there, kLeft where the other eye's pixel lies outside it.
    bool WindowedOn(const std::uint8_t* g0, const std::uint8_t* g1, int width, int height, int levels, int slack,
                    bool eight_paths, const StereoWindow& window, const std::int16_t* lowest, float* dl, float* dr) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        const int rw = window.width, rh = window.height, x0 = window.x, y0 = window.y;
        const std::size_t inside = static_cast<std::size_t>(rw) * static_cast<std::size_t>(rh);
        std::uint64_t* census[2] = {census_[0].of<std::uint64_t>(q_, pixels),
                                    census_[1].of<std::uint64_t>(q_, pixels)};
        std::uint16_t* total = total_.of<std::uint16_t>(q_, inside * kLanes);
        int* winner = winner_.of<int>(q_, inside);
        std::uint32_t* right_pack = right_pack_.of<std::uint32_t>(q_, inside);
        int* agreed = agreed_.of<int>(q_, inside);
        if (!census[0] || !census[1] || !total || !winner || !right_pack || !agreed) return false;

        Census(g0, census[0], width, height, slack);
        Census(g1, census[1], width, height, slack);
        q_.memset(right_pack, 0xFF, inside * sizeof(std::uint32_t));
        Lap("window census");

        // Every path's lines at once, a warp a line: a pixel's sums are added to by the lines of all
        // the paths through it, two lanes' sums to a word, which no eight paths' costs overflow.
        q_.memset(total, 0, inside * kLanes * sizeof(std::uint16_t));
        const std::uint64_t* cl = census[0];
        const std::uint64_t* cr = census[1];
        const int paths = eight_paths ? 8 : 5;
        const Lines lines(0, paths, rw, rh, tile_);
        const std::size_t all = static_cast<std::size_t>(lines.end[paths - 1]);
        std::uint32_t* words = reinterpret_cast<std::uint32_t*>(total);
        q_.parallel_for(sycl::nd_range<1>(sycl::range<1>(all * kLanes), sycl::range<1>(kLanes)),
                        [=](sycl::nd_item<1> item) {
            const sycl::sub_group warp = item.get_sub_group();
            const int lane = static_cast<int>(item.get_local_id(0));
            int path = 0, line = static_cast<int>(item.get_group(0));
            while (line >= lines.end[path]) ++path;
            if (path > 0) line -= lines.end[path - 1];
            const int dx = kPathAcross[path], dy = kPathDown[path];
            const int length = dy == 0 ? rw : rh, stretches = lines.stretches(length);
            const int from_step = (line % stretches) * lines.tile;
            const int steps = lines.tile > 0 ? lesser(from_step + lines.tile, length) : length;
            line /= stretches;
            int rx = (dy == 0 ? (dx > 0 ? 0 : rw - 1) : (dx > 0 ? line - (rh - 1) : line)) + from_step * dx;
            int ry = (dy == 0 ? line : (dy > 0 ? 0 : rh - 1)) + from_step * dy;
            bool started = false;
            int previous = kWall, least = 0, last = 0;
            for (int step = from_step; step < steps; ++step, rx += dx, ry += dy) {
                if (rx < 0 || rx >= rw) continue;
                const int in = ry * rw + rx, x = x0 + rx, at = (y0 + ry) * width + x;
                const int low = lowest[in];
                int value = static_cast<int>(sycl::popcount(cl[at] ^ cr[at - lesser(x, low + lane)]));
                if (started) {
                    const int from = lane + low - last;
                    const unsigned wrap = static_cast<unsigned>(kLanes - 1);
                    const int own = sycl::select_from_group(warp, previous, static_cast<unsigned>(from) & wrap);
                    const int below =
                        sycl::select_from_group(warp, previous, static_cast<unsigned>(from - 1) & wrap);
                    const int above =
                        sycl::select_from_group(warp, previous, static_cast<unsigned>(from + 1) & wrap);
                    const int a = from >= 0 && from < kLanes ? own : kWall;
                    const int b = from >= 1 && from <= kLanes ? below : kWall;
                    const int c = from >= -1 && from < kLanes - 1 ? above : kWall;
                    value += lesser(lesser(a, b + kSmallStep), lesser(c + kSmallStep, least + kLargeStep)) - least;
                }
                sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> sums(
                    words[static_cast<std::size_t>(in) * (kLanes / 2) + static_cast<std::size_t>(lane / 2)]);
                sums.fetch_add(static_cast<std::uint32_t>(value) << (16 * (lane & 1)));
                previous = value;
                least = value;
                for (unsigned fold = 1; fold < static_cast<unsigned>(kLanes); fold <<= 1)
                    least = lesser(least, sycl::permute_group_by_xor(warp, least, fold));
                last = low;
                started = true;
            }
        });

        Lap("window paths");
        const sycl::range<2> part(static_cast<std::size_t>(rh), static_cast<std::size_t>(rw));
        q_.parallel_for(part, [=](sycl::id<2> id) {
            const int ry = static_cast<int>(id[0]), rx = static_cast<int>(id[1]);
            const int in = ry * rw + rx, x = x0 + rx, low = lowest[in];
            const std::uint16_t* sums = total + static_cast<std::size_t>(in) * kLanes;
            int least = 0x10000, j = 0;
            for (int i = 0; i < kLanes; ++i)
                if (sums[i] < least) {
                    least = sums[i];
                    j = i;
                }
            const int k = low + j;
            int kept = kNoMatch;
            const bool off_the_window = (j == 0 && low > 0) || (j == kLanes - 1 && k < levels - 1);
            if (x >= k + kSearchedAtLeast - 1 && !off_the_window) {
                const int bar = least * 100 / (100 - kUniquenessPercent);
                int within = 0, near = 0;
                for (int i = 0; i < kLanes; ++i)
                    if (sums[i] <= bar) {
                        ++within;
                        if (i - j <= 1 && j - i <= 1) ++near;
                    }
                if (within <= near) kept = k;
            }
            winner[in] = kept;
            for (int i = 0; i < kLanes; ++i) {
                const int to = rx - (low + i);
                if (to < 0) continue;
                const std::uint32_t packed =
                    (static_cast<std::uint32_t>(sums[i]) << 16) | static_cast<std::uint32_t>(low + i);
                sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> best(
                    right_pack[ry * rw + to]);
                best.fetch_min(packed);
            }
        });
        q_.parallel_for(part, [=](sycl::id<2> id) {
            const int ry = static_cast<int>(id[0]), rx = static_cast<int>(id[1]);
            const int in = ry * rw + rx, k = winner[in];
            agreed[in] = kNoMatch;
            dl[in] = std::numeric_limits<float>::quiet_NaN();
            if (k == kNoMatch) return;
            if (rx - k < 0) {
                dl[in] = kLeft;
                return;
            }
            const std::uint32_t packed = right_pack[in - k];
            if (packed == 0xFFFFFFFFu) return;
            const int right = static_cast<int>(packed & 0xFFFFu);
            if (right - k > kAgreementPx || k - right > kAgreementPx) return;
            const int j = k - lowest[in];
            const std::uint16_t* sums = total + static_cast<std::size_t>(in) * kLanes;
            float fraction = 0.0f;
            if (j > 0 && j + 1 < kLanes) {
                const float before = sums[j - 1], after = sums[j + 1];
                const float curve = before + after - 2.0f * static_cast<float>(sums[j]);
                if (curve > 0.0f) fraction = (before - after) / (2.0f * curve);
            }
            agreed[in] = k;
            dl[in] = static_cast<float>(k) + fraction;
        });
        q_.parallel_for(part, [=](sycl::id<2> id) {
            const int ry = static_cast<int>(id[0]), rx = static_cast<int>(id[1]);
            const int in = ry * rw + rx;
            const std::uint32_t packed = right_pack[in];
            float out = std::numeric_limits<float>::quiet_NaN();
            if (packed != 0xFFFFFFFFu) {
                const int k = static_cast<int>(packed & 0xFFFFu);
                if (rx + k >= rw) {
                    out = kLeft;
                } else {
                    const int back = agreed[in + k];
                    if (back != kNoMatch && back - k <= kAgreementPx && k - back <= kAgreementPx)
                        out = static_cast<float>(k);
                }
            }
            dr[in] = out;
        });
        Lap("window winners");
        return true;
    }

    bool Flow(const std::uint8_t* from, const std::uint8_t* to, int width, int height, float* u) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        const std::size_t bytes = pixels * sizeof(float);
        std::uint8_t* grey[2] = {grey_[0].of<std::uint8_t>(q_, pixels), grey_[1].of<std::uint8_t>(q_, pixels)};
        float* flow = flow_[0].of<float>(q_, pixels);
        float* spare = median_.of<float>(q_, pixels);
        if (!grey[0] || !grey[1] || !flow || !spare) return false;
        Began();
        q_.memcpy(grey[0], from, pixels);
        q_.memcpy(grey[1], to, pixels);
        q_.memcpy(flow, u, bytes);
        const float* refined = FlowOn(grey[0], grey[1], width, height, flow, spare);
        if (!refined) return false;
        q_.memcpy(u, refined, bytes);
        q_.wait_and_throw();
        Lap("flow back");
        return true;
    }

    // The flow along the row between two pictures on the device, refined from what `flow` holds;
    // where it is left, in `flow`'s room or in `median`'s. Null if it could not be done.
    const float* FlowOn(const std::uint8_t* first, const std::uint8_t* second, int width, int height, float* flow,
                        float* median) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        const std::size_t bytes = pixels * sizeof(float);
        float* slope = slope_.of<float>(q_, pixels);
        float* warped_slope = warped_slope_.of<float>(q_, pixels);
        float* rho = rho_.of<float>(q_, pixels);
        std::int16_t* across = across_[0].of<std::int16_t>(q_, pixels);
        std::int16_t* down = down_[0].of<std::int16_t>(q_, pixels);
        std::int16_t* across_next = across_[1].of<std::int16_t>(q_, pixels);
        std::int16_t* down_next = down_[1].of<std::int16_t>(q_, pixels);
        if (!slope || !warped_slope || !rho || !across || !down || !across_next || !down_next) return nullptr;

        const sycl::range<2> picture(static_cast<std::size_t>(height), static_cast<std::size_t>(width));
        q_.parallel_for(picture, [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            const std::uint8_t* row = second + y * width;
            slope[y * width + x] = 0.5f * (static_cast<float>(row[lesser(x + 1, width - 1)]) -
                                           static_cast<float>(row[greater(x - 1, 0)]));
        });
        q_.memset(across, 0, pixels * sizeof(std::int16_t));
        q_.memset(down, 0, pixels * sizeof(std::int16_t));
        Lap("flow given");

        for (int w = 0; w < kWarps; ++w) {
            {
                const float* fl = flow;
                q_.parallel_for(picture, [=](sycl::id<2> id) {
                    const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
                    const int at = y * width + x;
                    const float v = fl[at], to_x = static_cast<float>(x) + v;
                    const float warped = sampled(second + y * width, width, to_x);
                    const float along = sampled(slope + y * width, width, to_x);
                    warped_slope[at] = along;
                    rho[at] = warped - along * v - static_cast<float>(first[at]);
                });
                Lap("flow warp");
            }
            for (int o = 0; o < kMedians; ++o) {
                {
                    const float* fl = flow;
                    float* out = median;
                    q_.parallel_for(picture, [=](sycl::id<2> id) {
                        const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
                        float window[kMedianWindow];
                        int filled = 0;
                        for (int dy = -kMedianReach; dy <= kMedianReach; ++dy) {
                            const int row = lesser(greater(y + dy, 0), height - 1) * width;
                            for (int dx = -kMedianReach; dx <= kMedianReach; ++dx)
                                window[filled++] = fl[row + lesser(greater(x + dx, 0), width - 1)];
                        }
                        out[y * width + x] = median_of(window);
                    });
                    Lap("flow median");
                }
                std::swap(flow, median);
                // A step of the flow and of its dual in one pass, each read from the last pass's rooms
                // and written to the other's.
                for (int s = 0; s < kSteps; ++s) {
                    const float* fl = flow;
                    const std::int16_t* ac = across;
                    const std::int16_t* dn = down;
                    float* fl_out = median;
                    std::int16_t* ac_out = across_next;
                    std::int16_t* dn_out = down_next;
                    q_.parallel_for(picture, [=](sycl::id<2> id) {
                        const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
                        const int at = y * width + x;
                        const float taut = kTau / kTheta;
                        const float here = stepped(rho, warped_slope, fl, ac, dn, width, at, x, y);
                        const float ahead =
                            x + 1 < width ? stepped(rho, warped_slope, fl, ac, dn, width, at + 1, x + 1, y) - here : 0.0f;
                        const float below =
                            y + 1 < height ? stepped(rho, warped_slope, fl, ac, dn, width, at + width, x, y + 1) - here
                                           : 0.0f;
                        const float scale = kDualSteps / (1.0f + taut * sycl::sqrt(ahead * ahead + below * below));
                        fl_out[at] = here;
                        ac_out[at] = static_cast<std::int16_t>(
                            sycl::rint((kDualStep * static_cast<float>(ac[at]) + taut * ahead) * scale));
                        dn_out[at] = static_cast<std::int16_t>(
                            sycl::rint((kDualStep * static_cast<float>(dn[at]) + taut * below) * scale));
                    });
                    std::swap(flow, median);
                    std::swap(across, across_next);
                    std::swap(down, down_next);
                }
                Lap("flow steps");
            }
        }
        return flow;
    }

    // A match kept on the device from the two pictures to the left eye's disparity: one upload, one download.
    bool Match(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels,
               const StereoConfig& cfg, int halvings, float look_x, float look_y, StereoWindow& fovea, float* out) {
        int widths[kMostHalvings + 1], heights[kMostHalvings + 1], ranges[kMostHalvings + 1];
        std::uint8_t* grey[kMostHalvings + 1][2];
        float* eyes[kMostHalvings + 1][2];
        for (int i = 0; i <= halvings; ++i) {
            widths[i] = i == 0 ? width : widths[i - 1] / 2;
            heights[i] = i == 0 ? height : heights[i - 1] / 2;
            ranges[i] = i == 0 ? levels : ranges[i - 1] / 2 + 1;
            const std::size_t pixels = static_cast<std::size_t>(widths[i]) * static_cast<std::size_t>(heights[i]);
            for (int eye = 0; eye < 2; ++eye) {
                grey[i][eye] = (i == 0 ? grey_[eye] : pyramid_[i - 1][eye]).of<std::uint8_t>(q_, pixels);
                eyes[i][eye] = eyes_[i][eye].of<float>(q_, pixels);
                if (!grey[i][eye] || !eyes[i][eye]) return false;
            }
        }
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        Began();
        q_.memcpy(grey[0][0], left, pixels);
        q_.memcpy(grey[0][1], right, pixels);
        if (cfg.denoise > 0.0f) {
            if (!Denoise(grey[0][0], width, height, cfg.denoise) || !Denoise(grey[0][1], width, height, cfg.denoise)) return false;
            Lap("denoise");
        }
        for (int i = 1; i <= halvings; ++i)
            for (int eye = 0; eye < 2; ++eye) {
                const std::uint8_t* from = grey[i - 1][eye];
                std::uint8_t* half = grey[i][eye];
                const int from_width = widths[i - 1], hw = widths[i];
                q_.parallel_for(sycl::range<2>(static_cast<std::size_t>(heights[i]), static_cast<std::size_t>(hw)),
                                [=](sycl::id<2> id) {
                    const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
                    const std::uint8_t* upper = from + 2 * y * from_width + 2 * x;
                    const std::uint8_t* lower = upper + from_width;
                    half[y * hw + x] = static_cast<std::uint8_t>((upper[0] + upper[1] + lower[0] + lower[1] + 2) >> 2);
                });
            }
        Lap("pyramid");
        if (!SgmOn(grey[halvings][0], grey[halvings][1], widths[halvings], heights[halvings], ranges[halvings],
                   cfg.census_slack, cfg.eight_paths, eyes[halvings][0], eyes[halvings][1]))
            return false;

        const float part = std::min(std::max(cfg.fovea, 0.1f), 1.0f);
        StereoWindow below{0, 0, widths[halvings], heights[halvings]};
        for (int i = halvings - 1; i >= 0; --i) {
            const int w = widths[i], h = heights[i], hw = widths[i + 1], hh = heights[i + 1];
            for (int eye = 0; eye < 2; ++eye) {
                const float* half = eyes[i + 1][eye];
                float* full = eyes[i][eye];
                q_.parallel_for(sycl::range<2>(static_cast<std::size_t>(h), static_cast<std::size_t>(w)),
                                [=](sycl::id<2> id) {
                    const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
                    full[y * w + x] = 2.0f * half[lesser(y / 2, hh - 1) * hw + lesser(x / 2, hw - 1)];
                });
            }
            const StereoWindow window = stereo::fovea_window(
                below, w, h, i > 0 && cfg.fovea_at_full_size_only ? 1.0f : part, look_x, look_y, i);
            const std::size_t inside = static_cast<std::size_t>(window.width) * static_cast<std::size_t>(window.height);
            std::int16_t* lowest = lowest_.of<std::int16_t>(q_, inside);
            float* found[2] = {disparity_[0].of<float>(q_, inside), disparity_[1].of<float>(q_, inside)};
            if (!lowest || !found[0] || !found[1] || !SearchWindows(eyes[i + 1][0], hw, hh, ranges[i], window, lowest))
                return false;
            Lap("windows");
            if (!WindowedOn(grey[i][0], grey[i][1], w, h, ranges[i], cfg.census_slack, cfg.eight_paths, window, lowest,
                            found[0], found[1]))
                return false;
            const int rw = window.width, x0 = window.x, y0 = window.y;
            for (int eye = 0; eye < 2; ++eye) {
                const float* from = found[eye];
                float* to = eyes[i][eye];
                q_.parallel_for(sycl::range<2>(static_cast<std::size_t>(window.height), static_cast<std::size_t>(rw)),
                                [=](sycl::id<2> id) {
                    const int ry = static_cast<int>(id[0]), rx = static_cast<int>(id[1]);
                    const float v = from[ry * rw + rx];
                    if (v != kLeft) to[(y0 + ry) * w + x0 + rx] = v;
                });
            }
            below = window;
        }
        fovea = halvings > 0 ? below : StereoWindow{0, 0, width, height};

        if (!Specks(eyes[0][0], width, height)) return false;
        Lap("specks");
        if (!cfg.refine) {
            q_.memcpy(out, eyes[0][0], pixels * sizeof(float));
            q_.wait_and_throw();
            Lap("taken back");
            return true;
        }
        float* flows[2] = {flow_[0].of<float>(q_, pixels), flow_[1].of<float>(q_, pixels)};
        float* spare = median_.of<float>(q_, pixels);
        float* agreed = disparity_[0].of<float>(q_, pixels);
        if (!flows[0] || !flows[1] || !spare || !agreed || !Filled(eyes[0][0], width, height, -1.0f, flows[0]) ||
            !Filled(eyes[0][1], width, height, 1.0f, flows[1]))
            return false;
        Lap("flow starts");
        for (int from = 0; from < 2; ++from) {
            const float* refined = FlowOn(grey[0][from], grey[0][1 - from], width, height, flows[from], spare);
            if (!refined) return false;
            if (refined != flows[from]) q_.memcpy(flows[from], refined, pixels * sizeof(float));
        }
        const float* to_right = flows[0];
        const float* to_left = flows[1];
        q_.parallel_for(sycl::range<2>(static_cast<std::size_t>(height), static_cast<std::size_t>(width)),
                        [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            const int at = y * width + x;
            const float d = -to_right[at], from = static_cast<float>(x) - d;
            bool holds = d > 0.0f && from > -0.5f;
            if (holds) {
                const float back = to_left[y * width + static_cast<int>(static_cast<double>(from) + 0.5)];
                holds = sycl::fabs(back - d) <= kFlowAgreementPx;
            }
            agreed[at] = holds ? d : std::numeric_limits<float>::quiet_NaN();
        });
        q_.memcpy(out, agreed, pixels * sizeof(float));
        q_.wait_and_throw();
        Lap("agreed");
        return true;
    }

    // A picture on the device smoothed in place, its edges kept: Chambolle and Pock's steps on
    // total variation with an L1 data term, the dual's step and the picture's in one pass.
    bool Denoise(std::uint8_t* grey, int width, int height, float lambda) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        float* rooms[8];
        for (int i = 0; i < 8; ++i)
            if (!(rooms[i] = smooth_[i].of<float>(q_, pixels))) return false;
        float *u = rooms[0], *ahead = rooms[1], *across = rooms[2], *down = rooms[3];
        float *u_next = rooms[4], *ahead_next = rooms[5], *across_next = rooms[6], *down_next = rooms[7];
        const sycl::range<2> picture(static_cast<std::size_t>(height), static_cast<std::size_t>(width));
        {
            float* a = u;
            float* b = ahead;
            q_.parallel_for(sycl::range<1>(pixels), [=](sycl::id<1> i) { a[i[0]] = b[i[0]] = static_cast<float>(grey[i[0]]); });
        }
        q_.memset(across, 0, pixels * sizeof(float));
        q_.memset(down, 0, pixels * sizeof(float));
        const float pull = kDenoiseStep * lambda;
        for (int step = 0, steps = denoise_steps(lambda); step < steps; ++step) {
            const float* uu = u;
            const float* ah = ahead;
            const float* ac = across;
            const float* dn = down;
            float* u_out = u_next;
            float* ah_out = ahead_next;
            float* ac_out = across_next;
            float* dn_out = down_next;
            q_.parallel_for(picture, [=](sycl::id<2> id) {
                const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
                const int at = y * width + x;
                const auto dual = [=](int q, int qx, int qy, float& px, float& py) {
                    const float gx = qx + 1 < width ? ah[q + 1] - ah[q] : 0.0f;
                    const float gy = qy + 1 < height ? ah[q + width] - ah[q] : 0.0f;
                    const float ax = ac[q] + kDenoiseStep * gx, ay = dn[q] + kDenoiseStep * gy;
                    const float norm = sycl::fmax(1.0f, sycl::sqrt(ax * ax + ay * ay));
                    px = ax / norm;
                    py = ay / norm;
                };
                float px, py, left_x = 0.0f, up_y = 0.0f, unused;
                dual(at, x, y, px, py);
                if (x > 0) dual(at - 1, x - 1, y, left_x, unused);
                if (y > 0) dual(at - width, x, y - 1, unused, up_y);
                const float v = uu[at] + kDenoiseStep * (px - left_x + py - up_y), given = static_cast<float>(grey[at]);
                const float next = v - given > pull ? v - pull : (v - given < -pull ? v + pull : given);
                u_out[at] = next;
                ah_out[at] = 2.0f * next - uu[at];
                ac_out[at] = px;
                dn_out[at] = py;
            });
            std::swap(u, u_next);
            std::swap(ahead, ahead_next);
            std::swap(across, across_next);
            std::swap(down, down_next);
        }
        const float* done = u;
        q_.parallel_for(sycl::range<1>(pixels), [=](sycl::id<1> i) {
            grey[i[0]] = static_cast<std::uint8_t>(sycl::fmin(sycl::fmax(sycl::rint(done[i[0]]), 0.0f), 255.0f));
        });
        return true;
    }

    // A disparity with its gaps filled from the farther side, as a flow: each row's pixels in
    // warps of 32, a warp's bits saying which of them hold a disparity, and each gap's ends found
    // from the bits.
    bool Filled(const float* disparity, int width, int height, float sign, float* out) {
        const int segments = (width + kLanes - 1) / kLanes;
        std::uint32_t* masks = masks_.of<std::uint32_t>(q_, static_cast<std::size_t>(segments) * height);
        if (!masks) return false;
        const std::size_t groups = static_cast<std::size_t>(segments) * static_cast<std::size_t>(height);
        q_.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * kLanes), sycl::range<1>(kLanes)),
                        [=](sycl::nd_item<1> item) {
            const sycl::sub_group warp = item.get_sub_group();
            const int lane = static_cast<int>(item.get_local_id(0)), group = static_cast<int>(item.get_group(0));
            const int y = group / segments, x = (group % segments) * kLanes + lane;
            unsigned held = x < width && sycl::isfinite(disparity[y * width + x]) ? 1u << lane : 0u;
            for (unsigned fold = 1; fold < static_cast<unsigned>(kLanes); fold <<= 1)
                held |= sycl::permute_group_by_xor(warp, held, fold);
            if (lane == 0) masks[group] = held;
        });
        q_.parallel_for(sycl::range<2>(static_cast<std::size_t>(height), static_cast<std::size_t>(width)),
                        [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            const float* row = disparity + y * width;
            const float here = row[x];
            if (sycl::isfinite(here)) {
                out[y * width + x] = sign * here;
                return;
            }
            const std::uint32_t* held = masks + y * segments;
            const int segment = x / kLanes, lane = x % kLanes;
            int at = segment;
            std::uint32_t bits = held[at] & ((1u << lane) - 1u);
            while (bits == 0u && at > 0) bits = held[--at];
            float least = bits != 0u ? row[at * kLanes + 31 - static_cast<int>(sycl::clz(bits))]
                                     : std::numeric_limits<float>::infinity();
            at = segment;
            bits = held[at] & ~((2u << lane) - 1u);
            while (bits == 0u && at + 1 < segments) bits = held[++at];
            if (bits != 0u) least = sycl::fmin(least, row[at * kLanes + static_cast<int>(sycl::ctz(bits))]);
            out[y * width + x] = sycl::isfinite(least) ? sign * least : 0.0f;
        });
        return true;
    }

    // Where a windowed search looks at each pixel of `window` (stereo::search_windows, on the device).
    bool SearchWindows(const float* half, int hw, int hh, int levels, const StereoWindow& window, std::int16_t* lowest) {
        const std::size_t cells = static_cast<std::size_t>(hw) * static_cast<std::size_t>(hh);
        float* whole = whole_.of<float>(q_, cells);
        std::int16_t* half_lowest = half_lowest_.of<std::int16_t>(q_, cells);
        if (!whole || !half_lowest || !Filled(half, hw, hh, 1.0f, whole)) return false;
        const int top = greater(0, levels - kLanes);
        q_.parallel_for(sycl::range<2>(static_cast<std::size_t>(hh), static_cast<std::size_t>(hw)),
                        [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            float least = whole[y * hw + x], most = least;
            for (int dy = -1; dy <= 1; ++dy) {
                const float* row = whole + lesser(greater(y + dy, 0), hh - 1) * hw;
                for (int dx = -1; dx <= 1; ++dx) {
                    const float v = row[lesser(greater(x + dx, 0), hw - 1)];
                    least = sycl::fmin(least, v);
                    most = sycl::fmax(most, v);
                }
            }
            const float lo = 2.0f * least, hi = 2.0f * most;
            const float centre = hi - lo <= kLanes - kRoomKept ? 0.5f * (lo + hi) : 2.0f * whole[y * hw + x];
            const int low = static_cast<int>(centre + 0.5f) - kLanes / 2;
            half_lowest[y * hw + x] = static_cast<std::int16_t>(lesser(greater(low, 0), top));
        });
        const int rw = window.width, x0 = window.x, y0 = window.y;
        q_.parallel_for(sycl::range<2>(static_cast<std::size_t>(window.height), static_cast<std::size_t>(rw)),
                        [=](sycl::id<2> id) {
            const int ry = static_cast<int>(id[0]), rx = static_cast<int>(id[1]);
            lowest[ry * rw + rx] = half_lowest[lesser((y0 + ry) / 2, hh - 1) * hw + lesser((x0 + rx) / 2, hw - 1)];
        });
        return true;
    }

    // Patches of fewer than kSpeckPixels pixels standing apart from their surroundings, removed:
    // each pixel joined to the one left of it and the one above where they are within a step,
    // the patches counted, and the small ones dropped.
    bool Specks(float* disparity, int width, int height) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        int* parent = parent_.of<int>(q_, pixels);
        int* count = count_.of<int>(q_, pixels);
        if (!parent || !count) return false;
        const sycl::range<2> picture(static_cast<std::size_t>(height), static_cast<std::size_t>(width));
        q_.parallel_for(sycl::range<1>(pixels), [=](sycl::id<1> i) {
            const int at = static_cast<int>(i[0]);
            parent[at] = sycl::isnan(disparity[at]) ? -1 : at;
            count[at] = 0;
        });
        q_.parallel_for(picture, [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            const int at = y * width + x;
            const float d = disparity[at];
            if (sycl::isnan(d)) return;
            if (x > 0 && sycl::fabs(disparity[at - 1] - d) <= kSpeckStepPx) united(parent, at, at - 1);
            if (y > 0 && sycl::fabs(disparity[at - width] - d) <= kSpeckStepPx) united(parent, at, at - width);
        });
        q_.parallel_for(sycl::range<1>(pixels), [=](sycl::id<1> i) {
            const int at = static_cast<int>(i[0]);
            if (parent[at] < 0) return;
            const int root = root_of(parent, at);
            parent[at] = root;
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device> patch(count[root]);
            patch.fetch_add(1);
        });
        q_.parallel_for(sycl::range<1>(pixels), [=](sycl::id<1> i) {
            const int at = static_cast<int>(i[0]);
            if (parent[at] >= 0 && count[root_of(parent, at)] < kSpeckPixels)
                disparity[at] = std::numeric_limits<float>::quiet_NaN();
        });
        return true;
    }

    sycl::queue q_;
    std::string name_;
    bool complained_ = false, warps_ = false, profiled_ = false, staged_ = false;
    int tile_ = 0;
    Room smooth_[8];
    Room pyramid_[kMostHalvings][2], eyes_[kMostHalvings + 1][2], masks_, whole_, half_lowest_, parent_, count_;
    struct Spent {
        double ms = 0;
        int times = 0;
    };
    std::map<std::string, Spent> spent_;
    std::chrono::steady_clock::time_point lap_;
    Room grey_[2], census_[2], total_, winner_, right_best_, agreed_, disparity_[2];
    Room slope_, warped_slope_, rho_, flow_[2], median_, across_[2], down_[2];
    Room lowest_, right_pack_;
    std::vector<float> found_[2];
};

} // namespace

std::unique_ptr<StereoBackend> make_sycl_stereo_backend() {
    try {
        // A GPU or nothing: on a CPU device the plain CPU backend is the faster one.
        const std::vector<sycl::device> gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (gpus.empty()) return nullptr;
        return std::unique_ptr<StereoBackend>(new SyclBackend(gpus.front()));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[Dense] no SYCL device for stereo matching (%s)\n", e.what());
        return nullptr;
    }
}

} // namespace dense_mapping
