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
// Jetson). A kernel-for-kernel port of the author's stereo_cuda.cu, to the
// same disparities as it and as the CPU backend.
//
// Only this file needs the SYCL compiler; it is built as its own small
// library (see CMakeLists.txt, ORB_SLAM3_STEREO_SYCL) and reached through
// make_sycl_stereo_backend().

#include "StereoDepth.h"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace dense_mapping {
namespace {

constexpr int kReachAcross = 4, kReachDown = 3;
constexpr int kSmallStep = 8, kLargeStep = 80, kWall = 1 << 14;
constexpr int kUniquenessPercent = 10, kAgreementPx = 1, kSearchedAtLeast = 3;
constexpr int kNoMatch = -1;
constexpr float kTau = 0.25f, kLambda = 0.15f, kTheta = 0.3f, kCubic = -0.75f;
constexpr int kWarps = 2, kMedians = 3, kSteps = 10;
constexpr int kMedianReach = 2, kMedianWindow = 25;
constexpr int kLanes = stereo::kWindowLevels;
constexpr float kLeft = -1.0f;

inline int lesser(int a, int b) { return a < b ? a : b; }
inline int greater(int a, int b) { return a > b ? a : b; }

// A row's value at `at` by the cubic through its four pixels about it, the
// row's ends standing for what lies past them.
inline float sampled(const float* row, int width, float at) {
    const float base = sycl::floor(at), t = at - base, a = kCubic;
    const float before = ((a * (t + 1.0f) - 5.0f * a) * (t + 1.0f) + 8.0f * a) * (t + 1.0f) - 4.0f * a;
    const float here = ((a + 2.0f) * t - (a + 3.0f)) * t * t + 1.0f;
    const float next = ((a + 2.0f) * (1.0f - t) - (a + 3.0f)) * (1.0f - t) * (1.0f - t) + 1.0f;
    const float weights[4] = {before, here, next, 1.0f - before - here - next};
    const float first = sycl::fmin(sycl::fmax(base - 1.0f, -4.0f), static_cast<float>(width) + 4.0f);
    float sum = 0.0f;
    for (int j = 0; j < 4; ++j)
        sum += row[lesser(greater(static_cast<int>(first) + j, 0), width - 1)] * weights[j];
    return sum;
}

// Device memory kept between frames, grown when a frame needs more.
struct Room {
    void* at = nullptr;
    std::size_t bytes = 0;

    template <typename T> T* of(sycl::queue& q, std::size_t count) {
        const std::size_t wanted = count * sizeof(T);
        if (wanted > bytes) {
            if (at) sycl::free(at, q);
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
          name_("sycl: " + device.get_info<sycl::info::device::name>()) {
        const std::vector<std::size_t> sizes = device.get_info<sycl::info::device::sub_group_sizes>();
        warps_ = sizes.size() == 1 && sizes[0] == static_cast<std::size_t>(kLanes);
    }

    ~SyclBackend() override {
        try {
            q_.wait();
        } catch (...) {
        }
        Room* rooms[] = {&grey_[0], &grey_[1], &census_[0], &census_[1], &total_, &winner_, &right_best_,
                         &agreed_, &disparity_[0], &disparity_[1], &image_[0], &image_[1], &slope_,
                         &warped_slope_, &grad_, &rho_, &flow_, &median_, &across_, &down_, &lowest_, &right_pack_};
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
    void Complain(const char* stage, const char* what) {
        if (complained_) return;
        complained_ = true;
        std::fprintf(stderr, "[Dense] stereo %s on %s failed (%s); using the CPU\n", stage, name_.c_str(), what);
    }

    bool Sgm(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels, int slack,
             bool eight_paths, float* left_out, float* right_out) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        std::uint8_t* grey[2] = {grey_[0].of<std::uint8_t>(q_, pixels), grey_[1].of<std::uint8_t>(q_, pixels)};
        std::uint64_t* census[2] = {census_[0].of<std::uint64_t>(q_, pixels),
                                    census_[1].of<std::uint64_t>(q_, pixels)};
        std::uint16_t* total = total_.of<std::uint16_t>(q_, pixels * static_cast<std::size_t>(levels));
        int* winner = winner_.of<int>(q_, pixels);
        int* right_best = right_best_.of<int>(q_, pixels);
        int* agreed = agreed_.of<int>(q_, pixels);
        float* disparity[2] = {disparity_[0].of<float>(q_, pixels), disparity_[1].of<float>(q_, pixels)};
        if (!grey[0] || !grey[1] || !census[0] || !census[1] || !total || !winner || !right_best || !agreed ||
            !disparity[0] || !disparity[1])
            return false;

        const sycl::range<2> picture(static_cast<std::size_t>(height), static_cast<std::size_t>(width));
        Census(left, grey[0], census[0], width, height, slack);
        Census(right, grey[1], census[1], width, height, slack);

        // One work-group a path's line, one work-item a disparity: the line
        // walked a pixel at a time, each pixel's path costs from the one
        // before, added to its sums (the first path's begin them).
        static const int directions[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {1, 1}, {-1, 1}, {0, -1}, {1, -1}, {-1, -1}};
        const std::size_t items = static_cast<std::size_t>((levels + 31) / 32 * 32);
        const std::uint64_t* cl = census[0];
        const std::uint64_t* cr = census[1];
        for (int i = 0; i < (eight_paths ? 8 : 5); ++i) {
            const int dx = directions[i][0], dy = directions[i][1];
            const bool begins = i == 0;
            const std::size_t lines =
                static_cast<std::size_t>(dy == 0 ? height : (dx == 0 ? width : width + height - 1));
            q_.submit([&](sycl::handler& h) {
                sycl::local_accessor<std::uint16_t, 1> previous(sycl::range<1>(static_cast<std::size_t>(levels) + 2),
                                                                h);
                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(lines * items), sycl::range<1>(items)),
                               [=](sycl::nd_item<1> item) {
                    const sycl::group<1> group = item.get_group();
                    const int k = static_cast<int>(item.get_local_id(0));
                    const int line = static_cast<int>(item.get_group(0));
                    const bool searched = k < levels;
                    int x = dy == 0 ? (dx > 0 ? 0 : width - 1) : (dx > 0 ? line - (height - 1) : line);
                    int y = dy == 0 ? line : (dy > 0 ? 0 : height - 1);
                    const int steps = dy == 0 ? width : height;
                    if (k == 0) {
                        previous[0] = static_cast<std::uint16_t>(kWall);
                        previous[static_cast<std::size_t>(levels) + 1] = static_cast<std::uint16_t>(kWall);
                    }
                    bool started = false;
                    int least = 0;
                    for (int step = 0; step < steps; ++step, x += dx, y += dy) {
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
                            std::uint16_t& sum =
                                total[static_cast<std::size_t>(at) * static_cast<std::size_t>(levels) +
                                      static_cast<std::size_t>(k)];
                            sum = static_cast<std::uint16_t>(begins ? value : sum + value);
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
        float* dl = disparity[0];
        float* dr = disparity[1];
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
        q_.memcpy(left_out, dl, pixels * sizeof(float));
        q_.memcpy(right_out, dr, pixels * sizeof(float));
        q_.wait_and_throw();
        return true;
    }

    // Each pixel's census: a bit for each neighbour in the window darker than it by more than the slack.
    void Census(const std::uint8_t* picture, std::uint8_t* g, std::uint64_t* c, int width, int height, int slack) {
        q_.memcpy(g, picture, static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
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
        std::uint64_t* census[2] = {census_[0].of<std::uint64_t>(q_, pixels),
                                    census_[1].of<std::uint64_t>(q_, pixels)};
        std::int16_t* lowest = lowest_.of<std::int16_t>(q_, inside);
        std::uint16_t* total = total_.of<std::uint16_t>(q_, inside * kLanes);
        int* winner = winner_.of<int>(q_, inside);
        std::uint32_t* right_pack = right_pack_.of<std::uint32_t>(q_, inside);
        int* agreed = agreed_.of<int>(q_, inside);
        float* dl = disparity_[0].of<float>(q_, inside);
        float* dr = disparity_[1].of<float>(q_, inside);
        if (!grey[0] || !grey[1] || !census[0] || !census[1] || !lowest || !total || !winner || !right_pack ||
            !agreed || !dl || !dr)
            return false;

        Census(left, grey[0], census[0], width, height, slack);
        Census(right, grey[1], census[1], width, height, slack);
        q_.memcpy(lowest, lowest_host, inside * sizeof(std::int16_t));
        q_.memset(right_pack, 0xFF, inside * sizeof(std::uint32_t));

        static const int directions[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {1, 1}, {-1, 1}, {0, -1}, {1, -1}, {-1, -1}};
        const std::uint64_t* cl = census[0];
        const std::uint64_t* cr = census[1];
        for (int i = 0; i < (eight_paths ? 8 : 5); ++i) {
            const int dx = directions[i][0], dy = directions[i][1];
            const bool begins = i == 0;
            const std::size_t lines = static_cast<std::size_t>(dy == 0 ? rh : (dx == 0 ? rw : rw + rh - 1));
            q_.parallel_for(sycl::nd_range<1>(sycl::range<1>(lines * kLanes), sycl::range<1>(kLanes)),
                            [=](sycl::nd_item<1> item) {
                const sycl::sub_group warp = item.get_sub_group();
                const int lane = static_cast<int>(item.get_local_id(0));
                const int line = static_cast<int>(item.get_group(0));
                int rx = dy == 0 ? (dx > 0 ? 0 : rw - 1) : (dx > 0 ? line - (rh - 1) : line);
                int ry = dy == 0 ? line : (dy > 0 ? 0 : rh - 1);
                const int steps = dy == 0 ? rw : rh;
                bool started = false;
                int previous = kWall, least = 0, last = 0;
                for (int step = 0; step < steps; ++step, rx += dx, ry += dy) {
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
                    std::uint16_t& sum = total[static_cast<std::size_t>(in) * kLanes + static_cast<std::size_t>(lane)];
                    sum = static_cast<std::uint16_t>(begins ? value : sum + value);
                    previous = value;
                    least = value;
                    for (unsigned fold = 1; fold < static_cast<unsigned>(kLanes); fold <<= 1)
                        least = lesser(least, sycl::permute_group_by_xor(warp, least, fold));
                    last = low;
                    started = true;
                }
            });
        }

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
        for (auto& eye : found_) eye.resize(inside);
        q_.memcpy(found_[0].data(), dl, inside * sizeof(float));
        q_.memcpy(found_[1].data(), dr, inside * sizeof(float));
        q_.wait_and_throw();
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

    bool Flow(const std::uint8_t* from, const std::uint8_t* to, int width, int height, float* u) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        const std::size_t bytes = pixels * sizeof(float);
        std::uint8_t* grey[2] = {grey_[0].of<std::uint8_t>(q_, pixels), grey_[1].of<std::uint8_t>(q_, pixels)};
        float* image[2] = {image_[0].of<float>(q_, pixels), image_[1].of<float>(q_, pixels)};
        float* slope = slope_.of<float>(q_, pixels);
        float* warped_slope = warped_slope_.of<float>(q_, pixels);
        float* grad = grad_.of<float>(q_, pixels);
        float* rho = rho_.of<float>(q_, pixels);
        float* flow = flow_.of<float>(q_, pixels);
        float* median = median_.of<float>(q_, pixels);
        float* across = across_.of<float>(q_, pixels);
        float* down = down_.of<float>(q_, pixels);
        if (!grey[0] || !grey[1] || !image[0] || !image[1] || !slope || !warped_slope || !grad || !rho || !flow ||
            !median || !across || !down)
            return false;

        const sycl::range<2> picture(static_cast<std::size_t>(height), static_cast<std::size_t>(width));
        const std::uint8_t* pictures[2] = {from, to};
        for (int side = 0; side < 2; ++side) {
            q_.memcpy(grey[side], pictures[side], pixels);
            const std::uint8_t* g = grey[side];
            float* f = image[side];
            q_.parallel_for(sycl::range<1>(pixels), [=](sycl::id<1> i) { f[i[0]] = g[i[0]]; });
        }
        const float* first = image[0];
        const float* second = image[1];
        q_.parallel_for(picture, [=](sycl::id<2> id) {
            const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
            const float* row = second + y * width;
            slope[y * width + x] = 0.5f * (row[lesser(x + 1, width - 1)] - row[greater(x - 1, 0)]);
        });
        q_.memcpy(flow, u, bytes);
        q_.memset(across, 0, bytes);
        q_.memset(down, 0, bytes);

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
                    grad[at] = along * along;
                    rho[at] = warped - along * v - first[at];
                });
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
                        for (int i = 0; i <= kMedianWindow / 2; ++i) {
                            int lowest = i;
                            for (int j = i + 1; j < kMedianWindow; ++j)
                                if (window[j] < window[lowest]) lowest = j;
                            const float swapped = window[i];
                            window[i] = window[lowest];
                            window[lowest] = swapped;
                        }
                        out[y * width + x] = window[kMedianWindow / 2];
                    });
                }
                // The medians become the flow; the old flow's room takes the next medians.
                float* const was = flow;
                flow = median;
                median = was;
                float* const fl = flow;
                for (int s = 0; s < kSteps; ++s) {
                    q_.parallel_for(picture, [=](sycl::id<2> id) {
                        const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
                        const int at = y * width + x;
                        const float l_t = kLambda * kTheta, along = warped_slope[at], g = grad[at];
                        const float residual = rho[at] + along * fl[at];
                        float step = 0.0f;
                        if (residual < -l_t * g) step = l_t * along;
                        else if (residual > l_t * g) step = -l_t * along;
                        else if (g > 1.1920929e-7f) step = -residual / g * along;
                        const float before = x > 0 ? across[at - 1] : 0.0f;
                        const float above = y > 0 ? down[at - width] : 0.0f;
                        fl[at] += step + kTheta * (across[at] - before + down[at] - above);
                    });
                    q_.parallel_for(picture, [=](sycl::id<2> id) {
                        const int y = static_cast<int>(id[0]), x = static_cast<int>(id[1]);
                        const int at = y * width + x;
                        const float taut = kTau / kTheta;
                        const float ahead = x + 1 < width ? fl[at + 1] - fl[at] : 0.0f;
                        const float below = y + 1 < height ? fl[at + width] - fl[at] : 0.0f;
                        const float norm = 1.0f + taut * sycl::sqrt(ahead * ahead + below * below);
                        across[at] = (across[at] + taut * ahead) / norm;
                        down[at] = (down[at] + taut * below) / norm;
                    });
                }
            }
        }
        q_.memcpy(u, flow, bytes);
        q_.wait_and_throw();
        return true;
    }

    sycl::queue q_;
    std::string name_;
    bool complained_ = false, warps_ = false;
    Room grey_[2], census_[2], total_, winner_, right_best_, agreed_, disparity_[2];
    Room image_[2], slope_, warped_slope_, grad_, rho_, flow_, median_, across_, down_;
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
