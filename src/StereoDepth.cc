/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza. Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of
 * Zaragoza.
 *
 * Modifications Copyright (C) 2026 Shromm Gaind.
 * Added 2026: depth from a rectified stereo pair, for the dense map.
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

#include "StereoDepth.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <utility>

namespace dense_mapping {

namespace {

const float kNaN = std::numeric_limits<float>::quiet_NaN();

// ---- Semi-global matching (sgm.rs) ----
constexpr int kReachAcross = 4, kReachDown = 3; // census window, either side of its pixel
constexpr std::uint16_t kSmallStep = 8;         // what a path pays to change disparity by a pixel
constexpr std::uint16_t kLargeStep = 80;        // ... and by more
constexpr std::uint16_t kWall = 1 << 14;        // a path's cost beside its ends, never the least
constexpr unsigned kUniquenessPercent = 10;
constexpr int kAgreementPx = 1;
constexpr int kSearchedAtLeast = 3;
constexpr int kPaths = 4;
constexpr std::uint16_t kNoMatch = 0xFFFF;
constexpr std::size_t kSpeckPixels = 150;
constexpr float kSpeckStepPx = 1.0f;

// ---- TV-L1 along the row (tvl1.rs) ----
constexpr float kTau = 0.25f, kLambda = 0.15f, kTheta = 0.3f;
constexpr int kWarps = 2, kMedians = 2, kSteps = 10;
constexpr float kDenoiseStep = 0.35355338f;

// The steps a smoothing of `lambda` is given: the more it is to take out, the more it needs.
inline int denoise_steps(float lambda) { return std::min(std::max(static_cast<int>(std::lround(18.0f / lambda)), 12), 160); }
constexpr int kMedianReach = 2, kMedianWindow = 25;
constexpr float kCubic = -0.75f;
constexpr float kFlowAgreementPx = 1.0f;

// A path's costs where it starts: the pixel's own, added to the pixel's
// sums. Returns the least of them.
inline std::uint16_t from_nothing(const std::uint8_t* cost, std::uint16_t* out, std::uint16_t* sums, int levels)
{
    std::uint16_t least = 0xFFFF;
    for (int k = 0; k < levels; ++k)
    {
        out[k + 1] = cost[k];
        sums[k] = static_cast<std::uint16_t>(sums[k] + cost[k]);
        least = std::min<std::uint16_t>(least, cost[k]);
    }
    return least;
}

// A path's costs at a pixel from those at the pixel before it (both walled
// at their ends), added to the pixel's sums. Returns the least of them.
inline std::uint16_t along_a_path(const std::uint8_t* __restrict__ cost, const std::uint16_t* __restrict__ previous,
                                  std::uint16_t previous_least, std::uint16_t* __restrict__ out,
                                  std::uint16_t* __restrict__ sums, int levels)
{
    const std::uint16_t jump = static_cast<std::uint16_t>(previous_least + kLargeStep);
    std::uint16_t least = 0xFFFF;
    for (int k = 0; k < levels; ++k)
    {
        const std::uint16_t below = static_cast<std::uint16_t>(previous[k] + kSmallStep);
        const std::uint16_t above = static_cast<std::uint16_t>(previous[k + 2] + kSmallStep);
        const std::uint16_t best = std::min(std::min(previous[k + 1], below), std::min(above, jump));
        const std::uint16_t value = static_cast<std::uint16_t>(cost[k] + best - previous_least);
        out[k + 1] = value;
        sums[k] = static_cast<std::uint16_t>(sums[k] + value);
        least = std::min(least, value);
    }
    return least;
}

inline float sampled(const float* row, int width, float at)
{
    const float base = std::floor(at), t = at - base, a = kCubic;
    const float before = ((a * (t + 1.0f) - 5.0f * a) * (t + 1.0f) + 8.0f * a) * (t + 1.0f) - 4.0f * a;
    const float here = ((a + 2.0f) * t - (a + 3.0f)) * t * t + 1.0f;
    const float next = ((a + 2.0f) * (1.0f - t) - (a + 3.0f)) * (1.0f - t) * (1.0f - t) + 1.0f;
    const float weights[4] = {before, here, next, 1.0f - before - here - next};
    // Clamped before the conversion so a wild flow cannot overflow the int.
    const int first = static_cast<int>(std::min(std::max(base - 1.0f, -4.0f), static_cast<float>(width) + 4.0f));
    float sum = 0.0f;
    for (int j = 0; j < 4; ++j)
        sum += row[std::min(std::max(first + j, 0), width - 1)] * weights[j];
    return sum;
}

class CpuBackend final : public StereoBackend {
public:
    const char* name() const override { return "cpu"; }

    bool sgm(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels,
             int census_slack, bool eight_paths, float* left_disparity, float* right_disparity) override
    {
        if (width < 1 || height < 1 || levels < 2 || levels > stereo::kMostLevels)
            return false;
        width_ = width;
        height_ = height;
        levels_ = levels;
        eight_ = eight_paths;
        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        std::fill(left_disparity, left_disparity + pixels, kNaN);
        std::fill(right_disparity, right_disparity + pixels, kNaN);
        census(left, census_slack, census_[0]);
        census(right, census_slack, census_[1]);

        const std::size_t row = static_cast<std::size_t>(width) * levels;
        sums_.assign((eight_ ? static_cast<std::size_t>(height) : 1) * row, 0);
        cost_.resize(row);
        pass(true, left_disparity, right_disparity);
        if (!eight_)
            return true;
        pass(false, left_disparity, right_disparity);
        for (int y = 0; y < height; ++y)
            least_costs(sums_.data() + y * row, left_disparity + static_cast<std::size_t>(y) * width,
                        right_disparity + static_cast<std::size_t>(y) * width);
        return true;
    }

    bool sgm_windowed(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels,
                      int census_slack, bool eight_paths, const StereoWindow& window, const std::int16_t* lowest,
                      float* left_disparity, float* right_disparity) override
    {
        const int n = stereo::kWindowLevels, rw = window.width, rh = window.height, x0 = window.x, y0 = window.y;
        if (width < 1 || height < 1 || levels < n || levels > stereo::kMostLevels || rw < 1 || rh < 1 || x0 < 0 ||
            y0 < 0 || x0 + rw > width || y0 + rh > height)
            return false;
        width_ = width;
        height_ = height;
        census(left, census_slack, census_[0]);
        census(right, census_slack, census_[1]);
        const std::size_t inside = static_cast<std::size_t>(rw) * rh;
        sums_.assign(inside * n, 0);

        static const int directions[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {1, 1}, {-1, 1}, {0, -1}, {1, -1}, {-1, -1}};
        for (int i = 0; i < (eight_paths ? 8 : 5); ++i)
        {
            const int dx = directions[i][0], dy = directions[i][1];
            const int lines = dy == 0 ? rh : (dx == 0 ? rw : rw + rh - 1);
            for (int line = 0; line < lines; ++line)
            {
                int rx = dy == 0 ? (dx > 0 ? 0 : rw - 1) : (dx > 0 ? line - (rh - 1) : line);
                int ry = dy == 0 ? line : (dy > 0 ? 0 : rh - 1);
                const int steps = dy == 0 ? rw : rh;
                std::uint16_t before[stereo::kWindowLevels], here[stereo::kWindowLevels];
                std::uint16_t *previous = before, *out = here;
                bool started = false;
                int least = 0, last = 0;
                for (int step = 0; step < steps; ++step, rx += dx, ry += dy)
                {
                    if (rx < 0 || rx >= rw)
                        continue;
                    const std::size_t in = static_cast<std::size_t>(ry) * rw + rx;
                    const int x = x0 + rx, low = lowest[in];
                    const std::size_t at = static_cast<std::size_t>(y0 + ry) * width + x;
                    const std::uint64_t bits = census_[0][at];
                    const std::uint64_t* across = census_[1].data() + at;
                    std::uint16_t* sums = sums_.data() + in * n;
                    const int shift = low - last;
                    int least_here = 0xFFFF;
                    for (int j = 0; j < n; ++j)
                    {
                        int value = __builtin_popcountll(bits ^ across[-std::min(x, low + j)]);
                        if (started)
                        {
                            const int from = j + shift;
                            const int own = from >= 0 && from < n ? previous[from] : kWall;
                            const int below = from >= 1 && from <= n ? previous[from - 1] : kWall;
                            const int above = from >= -1 && from < n - 1 ? previous[from + 1] : kWall;
                            value += std::min(std::min(own, below + kSmallStep),
                                              std::min(above + kSmallStep, least + kLargeStep)) - least;
                        }
                        out[j] = static_cast<std::uint16_t>(value);
                        sums[j] = static_cast<std::uint16_t>(sums[j] + value);
                        least_here = std::min(least_here, value);
                    }
                    std::swap(previous, out);
                    least = least_here;
                    last = low;
                    started = true;
                }
            }
        }

        constexpr std::uint32_t kNone = 0xFFFFFFFFu;
        std::vector<std::uint32_t> right_best(inside, kNone);
        std::vector<int> kept(inside, -1), agreed(inside, -1);
        for (int ry = 0; ry < rh; ++ry)
            for (int rx = 0; rx < rw; ++rx)
            {
                const std::size_t in = static_cast<std::size_t>(ry) * rw + rx;
                const int x = x0 + rx, low = lowest[in];
                const std::uint16_t* sums = sums_.data() + in * n;
                const int j = static_cast<int>(std::min_element(sums, sums + n) - sums);
                const int k = low + j, least = sums[j];
                const bool off_the_window = (j == 0 && low > 0) || (j == n - 1 && k < levels - 1);
                if (x >= k + kSearchedAtLeast - 1 && !off_the_window)
                {
                    const int bar = least * 100 / (100 - static_cast<int>(kUniquenessPercent));
                    int within = 0, near = 0;
                    for (int i = 0; i < n; ++i)
                        within += sums[i] <= bar;
                    for (int i = std::max(j - 1, 0); i < std::min(j + 2, n); ++i)
                        near += sums[i] <= bar;
                    if (within <= near)
                        kept[in] = k;
                }
                for (int i = 0; i < n; ++i)
                {
                    const int to = rx - (low + i);
                    if (to < 0)
                        continue;
                    const std::uint32_t packed = (static_cast<std::uint32_t>(sums[i]) << 16) | static_cast<std::uint32_t>(low + i);
                    std::uint32_t& best = right_best[in - static_cast<std::size_t>(low + i)];
                    best = std::min(best, packed);
                }
            }
        for (int ry = 0; ry < rh; ++ry)
            for (int rx = 0; rx < rw; ++rx)
            {
                const std::size_t in = static_cast<std::size_t>(ry) * rw + rx;
                const int k = kept[in];
                float& disparity = left_disparity[static_cast<std::size_t>(y0 + ry) * width + x0 + rx];
                if (k >= 0 && rx - k < 0)
                    continue;
                disparity = kNaN;
                if (k < 0)
                    continue;
                const std::uint32_t packed = right_best[in - static_cast<std::size_t>(k)];
                if (packed == kNone || std::abs(static_cast<int>(packed & 0xFFFFu) - k) > kAgreementPx)
                    continue;
                const int j = k - lowest[in];
                const std::uint16_t* sums = sums_.data() + in * n;
                float fraction = 0.0f;
                if (j > 0 && j + 1 < n)
                {
                    const float before = sums[j - 1], after = sums[j + 1];
                    const float curve = before + after - 2.0f * static_cast<float>(sums[j]);
                    if (curve > 0.0f)
                        fraction = (before - after) / (2.0f * curve);
                }
                agreed[in] = k;
                disparity = static_cast<float>(k) + fraction;
            }
        for (int ry = 0; ry < rh; ++ry)
            for (int rx = 0; rx < rw; ++rx)
            {
                const std::size_t in = static_cast<std::size_t>(ry) * rw + rx;
                float& disparity = right_disparity[static_cast<std::size_t>(y0 + ry) * width + x0 + rx];
                const std::uint32_t packed = right_best[in];
                const int k = static_cast<int>(packed & 0xFFFFu);
                if (packed != kNone && rx + k >= rw)
                    continue;
                disparity = kNaN;
                if (packed == kNone)
                    continue;
                const int back = agreed[in + static_cast<std::size_t>(k)];
                if (back >= 0 && std::abs(back - k) <= kAgreementPx)
                    disparity = static_cast<float>(k);
            }
        return true;
    }

    bool denoise(std::uint8_t* picture, int width, int height, float lambda) override
    {
        if (width < 1 || height < 1 || !(lambda > 0.0f))
            return false;
        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        std::vector<float> u(picture, picture + pixels), ahead(u), across(pixels, 0.0f), down(pixels, 0.0f);
        for (int step = 0, steps = denoise_steps(lambda); step < steps; ++step)
        {
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x)
                {
                    const std::size_t at = static_cast<std::size_t>(y) * width + x;
                    const float gx = x + 1 < width ? ahead[at + 1] - ahead[at] : 0.0f;
                    const float gy = y + 1 < height ? ahead[at + width] - ahead[at] : 0.0f;
                    const float ax = across[at] + kDenoiseStep * gx, ay = down[at] + kDenoiseStep * gy;
                    const float norm = std::max(1.0f, std::sqrt(ax * ax + ay * ay));
                    across[at] = ax / norm;
                    down[at] = ay / norm;
                }
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x)
                {
                    const std::size_t at = static_cast<std::size_t>(y) * width + x;
                    const float divergence = across[at] - (x > 0 ? across[at - 1] : 0.0f) + down[at] - (y > 0 ? down[at - width] : 0.0f);
                    const float v = u[at] + kDenoiseStep * divergence, given = static_cast<float>(picture[at]), pull = kDenoiseStep * lambda;
                    const float next = v - given > pull ? v - pull : (v - given < -pull ? v + pull : given);
                    ahead[at] = 2.0f * next - u[at];
                    u[at] = next;
                }
        }
        for (std::size_t at = 0; at < pixels; ++at)
            picture[at] = static_cast<std::uint8_t>(std::min(std::max(std::lround(u[at]), 0l), 255l));
        return true;
    }

    bool flow(const std::uint8_t* from, const std::uint8_t* to, int width, int height, float* u) override
    {
        if (width < 1 || height < 1)
            return false;
        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        const float l_t = kLambda * kTheta, taut = kTau / kTheta;
        first_.assign(from, from + pixels);
        second_.assign(to, to + pixels);
        slope_.resize(pixels);
        for (int y = 0; y < height; ++y)
        {
            const float* row = second_.data() + static_cast<std::size_t>(y) * width;
            float* out = slope_.data() + static_cast<std::size_t>(y) * width;
            for (int x = 0; x < width; ++x)
                out[x] = 0.5f * (row[std::min(x + 1, width - 1)] - row[std::max(x - 1, 0)]);
        }
        warped_slope_.resize(pixels);
        grad_.resize(pixels);
        rho_.resize(pixels);
        across_.assign(pixels, 0.0f);
        down_.assign(pixels, 0.0f);
        median_.resize(pixels);

        for (int w = 0; w < kWarps; ++w)
        {
            for (int y = 0; y < height; ++y)
            {
                const std::size_t at0 = static_cast<std::size_t>(y) * width;
                for (int x = 0; x < width; ++x)
                {
                    const std::size_t i = at0 + x;
                    const float at = static_cast<float>(x) + u[i];
                    const float warped = sampled(second_.data() + at0, width, at);
                    const float along = sampled(slope_.data() + at0, width, at);
                    warped_slope_[i] = along;
                    grad_[i] = along * along;
                    rho_[i] = warped - along * u[i] - first_[i];
                }
            }
            for (int m = 0; m < kMedians; ++m)
            {
                medians(width, height, u);
                for (int s = 0; s < kSteps; ++s)
                {
                    for (int y = 0; y < height; ++y)
                    {
                        for (int x = 0; x < width; ++x)
                        {
                            const std::size_t i = static_cast<std::size_t>(y) * width + x;
                            const float along = warped_slope_[i], g = grad_[i];
                            const float residual = rho_[i] + along * u[i];
                            float step = 0.0f;
                            if (residual < -l_t * g)
                                step = l_t * along;
                            else if (residual > l_t * g)
                                step = -l_t * along;
                            else if (g > std::numeric_limits<float>::epsilon())
                                step = -residual / g * along;
                            const float before = x > 0 ? across_[i - 1] : 0.0f;
                            const float above = y > 0 ? down_[i - width] : 0.0f;
                            u[i] += step + kTheta * (across_[i] - before + down_[i] - above);
                        }
                    }
                    for (int y = 0; y < height; ++y)
                    {
                        for (int x = 0; x < width; ++x)
                        {
                            const std::size_t i = static_cast<std::size_t>(y) * width + x;
                            const float ahead = x + 1 < width ? u[i + 1] - u[i] : 0.0f;
                            const float below = y + 1 < height ? u[i + width] - u[i] : 0.0f;
                            const float norm = 1.0f + taut * std::sqrt(ahead * ahead + below * below);
                            across_[i] = (across_[i] + taut * ahead) / norm;
                            down_[i] = (down_[i] + taut * below) / norm;
                        }
                    }
                }
            }
        }
        return true;
    }

private:
    // Each pixel's census: a bit for each neighbour in the window darker
    // than it by more than the slack.
    void census(const std::uint8_t* grey, int slack, std::vector<std::uint64_t>& out) const
    {
        const int width = width_, height = height_;
        out.resize(static_cast<std::size_t>(width) * height);
        for (int y = 0; y < height; ++y)
        {
            const std::uint8_t* centre = grey + static_cast<std::size_t>(y) * width;
            std::uint64_t* bits = out.data() + static_cast<std::size_t>(y) * width;
            std::fill(bits, bits + width, 0);
            for (int dy = -kReachDown; dy <= kReachDown; ++dy)
            {
                const std::uint8_t* row = grey + static_cast<std::size_t>(std::min(std::max(y + dy, 0), height - 1)) * width;
                for (int dx = -kReachAcross; dx <= kReachAcross; ++dx)
                {
                    if (dx == 0 && dy == 0)
                        continue;
                    const int low = std::min(std::max(-dx, 0), width), high = std::max(width - std::max(dx, 0), low);
                    for (int x = 0; x < low; ++x)
                        bits[x] <<= 1;
                    for (int x = low; x < high; ++x)
                        bits[x] = (bits[x] << 1) | static_cast<std::uint64_t>(row[x + dx] + slack < centre[x]);
                    for (int x = high; x < width; ++x)
                        bits[x] <<= 1;
                }
            }
        }
    }

    // The cost of each disparity at each pixel of row y: how far the eyes'
    // censuses differ, the right eye's first pixel standing for those past
    // its edge.
    void row_cost(int y)
    {
        const int width = width_, levels = levels_;
        const std::uint64_t* left = census_[0].data() + static_cast<std::size_t>(y) * width;
        const std::uint64_t* right = census_[1].data() + static_cast<std::size_t>(y) * width;
        for (int x = 0; x < width; ++x)
        {
            std::uint8_t* cost = cost_.data() + static_cast<std::size_t>(x) * levels;
            const std::uint64_t bits = left[x];
            const int inside = std::min(x + 1, levels);
            for (int k = 0; k < inside; ++k)
                cost[k] = static_cast<std::uint8_t>(__builtin_popcountll(bits ^ right[x - k]));
            const std::uint8_t edge = static_cast<std::uint8_t>(__builtin_popcountll(bits ^ right[0]));
            std::fill(cost + inside, cost + levels, edge);
        }
    }

    // Through the picture a row at a time. Downward: the paths from the
    // left, from above and from both corners above, then the path from the
    // right, and with five paths the row's disparities. Upward: the paths
    // from below and from both corners below.
    void pass(bool downward, float* left, float* right)
    {
        const int width = width_, height = height_, levels = levels_;
        const std::size_t padded = static_cast<std::size_t>(levels) + 2;
        const std::size_t row = static_cast<std::size_t>(width) * levels;
        for (auto& buffer: paths_)
            buffer.assign(static_cast<std::size_t>(width) * kPaths * padded, kWall);
        for (auto& least: least_)
            least.assign(static_cast<std::size_t>(width) * kPaths, 0);
        for (auto& buffer: back_)
            buffer.assign(padded, kWall);
        std::uint16_t *above = paths_[0].data(), *here = paths_[1].data();
        std::uint16_t *above_least = least_[0].data(), *here_least = least_[1].data();
        std::uint16_t *behind = back_[0].data(), *ahead = back_[1].data();

        for (int step = 0; step < height; ++step)
        {
            const int y = downward ? step : height - 1 - step;
            const bool first = step == 0;
            row_cost(y);
            std::uint16_t* row_sums = sums_.data();
            if (eight_)
                row_sums += static_cast<std::size_t>(y) * row;
            else
                std::fill(row_sums, row_sums + row, 0);

            for (int x = 0; x < width; ++x)
            {
                const std::uint8_t* cost = cost_.data() + static_cast<std::size_t>(x) * levels;
                std::uint16_t* sums = row_sums + static_cast<std::size_t>(x) * levels;
                // Where each path comes from: -1 none, else the pixel on
                // this row (path 0) or on the row before (paths 1-3).
                const int source[kPaths] = {x > 0 ? x - 1 : -1, !first ? x : -1, (!first && x > 0) ? x - 1 : -1,
                                            (!first && x + 1 < width) ? x + 1 : -1};
                for (int path = downward ? 0 : 1; path < kPaths; ++path)
                {
                    std::uint16_t* out = here + (static_cast<std::size_t>(x) * kPaths + path) * padded;
                    std::uint16_t& least = here_least[static_cast<std::size_t>(x) * kPaths + path];
                    if (source[path] < 0)
                    {
                        least = from_nothing(cost, out, sums, levels);
                        continue;
                    }
                    const std::size_t from = static_cast<std::size_t>(source[path]) * kPaths + path;
                    if (path == 0)
                        least = along_a_path(cost, here + from * padded, here_least[from], out, sums, levels);
                    else
                        least = along_a_path(cost, above + from * padded, above_least[from], out, sums, levels);
                }
            }
            if (downward)
            {
                std::uint16_t behind_least = 0;
                for (int x = width - 1; x >= 0; --x)
                {
                    const std::uint8_t* cost = cost_.data() + static_cast<std::size_t>(x) * levels;
                    std::uint16_t* sums = row_sums + static_cast<std::size_t>(x) * levels;
                    behind_least = (x + 1 == width) ? from_nothing(cost, ahead, sums, levels)
                                                    : along_a_path(cost, behind, behind_least, ahead, sums, levels);
                    std::swap(behind, ahead);
                }
            }
            if (!eight_)
                least_costs(row_sums, left + static_cast<std::size_t>(y) * width,
                            right + static_cast<std::size_t>(y) * width);
            std::swap(above, here);
            std::swap(above_least, here_least);
        }
    }

    // A row's disparities from its summed costs. The left eye's: the least
    // at each pixel, below a pixel by the parabola through its neighbours,
    // where it is unique and the right eye's own least agrees. The right
    // eye's: its own least, where the left eye's kept one agrees.
    void least_costs(const std::uint16_t* row_sums, float* disparity, float* right_disparity)
    {
        const int width = width_, levels = levels_;
        right_best_.assign(static_cast<std::size_t>(width), std::make_pair<std::uint16_t, std::uint16_t>(0xFFFF, 0));
        kept_.assign(static_cast<std::size_t>(width), kNoMatch);
        for (int x = 0; x < width; ++x)
        {
            const std::uint16_t* sums = row_sums + static_cast<std::size_t>(x) * levels;
            const int inside = std::min(x + 1, levels);
            for (int k = 0; k < inside; ++k)
            {
                auto& best = right_best_[static_cast<std::size_t>(x - k)];
                if (sums[k] < best.first)
                    best = {sums[k], static_cast<std::uint16_t>(k)};
            }
        }
        for (int x = 0; x < width; ++x)
        {
            const std::uint16_t* sums = row_sums + static_cast<std::size_t>(x) * levels;
            const int k = static_cast<int>(std::min_element(sums, sums + levels) - sums); // the first least
            const std::uint16_t least = sums[k];
            if (x < k + kSearchedAtLeast - 1)
                continue;
            const std::uint16_t bar = static_cast<std::uint16_t>(least * 100u / (100u - kUniquenessPercent));
            int within = 0, near = 0;
            for (int i = 0; i < levels; ++i)
                within += sums[i] <= bar;
            for (int i = std::max(k - 1, 0); i < std::min(k + 2, levels); ++i)
                near += sums[i] <= bar;
            if (within > near)
                continue;
            const int right = right_best_[static_cast<std::size_t>(x - k)].second;
            if (std::abs(right - k) > kAgreementPx)
                continue;
            float fraction = 0.0f;
            if (k > 0 && k + 1 < levels)
            {
                const float before = sums[k - 1], after = sums[k + 1];
                const float curve = before + after - 2.0f * static_cast<float>(least);
                if (curve > 0.0f)
                    fraction = (before - after) / (2.0f * curve);
            }
            disparity[x] = static_cast<float>(k) + fraction;
            kept_[static_cast<std::size_t>(x)] = static_cast<std::uint16_t>(k);
        }
        for (int x = 0; x < width; ++x)
        {
            const auto best = right_best_[static_cast<std::size_t>(x)];
            if (best.first == 0xFFFF)
                continue;
            const std::uint16_t left = kept_[static_cast<std::size_t>(x + best.second)];
            if (left != kNoMatch && std::abs(static_cast<int>(left) - static_cast<int>(best.second)) <= kAgreementPx)
                right_disparity[x] = static_cast<float>(best.second);
        }
    }

    // Each pixel's median of the 5x5 window about it, the picture's edges
    // standing for what lies past them.
    void medians(int width, int height, float* u)
    {
        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                float window[kMedianWindow];
                int filled = 0;
                for (int dy = -kMedianReach; dy <= kMedianReach; ++dy)
                {
                    const float* row = u + static_cast<std::size_t>(std::min(std::max(y + dy, 0), height - 1)) * width;
                    for (int dx = -kMedianReach; dx <= kMedianReach; ++dx)
                        window[filled++] = row[std::min(std::max(x + dx, 0), width - 1)];
                }
                std::nth_element(window, window + kMedianWindow / 2, window + kMedianWindow);
                median_[static_cast<std::size_t>(y) * width + x] = window[kMedianWindow / 2];
            }
        }
        std::copy(median_.begin(), median_.end(), u);
    }

    int width_ = 0, height_ = 0, levels_ = 0;
    bool eight_ = false;
    std::vector<std::uint64_t> census_[2];
    std::vector<std::uint16_t> sums_, kept_, paths_[2], least_[2], back_[2];
    std::vector<std::uint8_t> cost_;
    std::vector<std::pair<std::uint16_t, std::uint16_t>> right_best_;
    std::vector<float> first_, second_, slope_, warped_slope_, grad_, rho_, across_, down_, median_;
};

// One eye's disparity with its gaps filled from the farther side, as a flow.
void filled(int width, const std::vector<float>& disparity, float sign, std::vector<float>& out)
{
    out.resize(disparity.size());
    const std::size_t whole = disparity.size() - disparity.size() % static_cast<std::size_t>(width);
    for (std::size_t at = whole; at < out.size(); ++at)
        out[at] = 0.0f;
    for (std::size_t at = 0; at < whole; at += width)
    {
        const float* row = disparity.data() + at;
        float* o = out.data() + at;
        float last = std::numeric_limits<float>::infinity();
        int x = 0;
        while (x < width)
        {
            if (std::isfinite(row[x]))
            {
                last = row[x];
                o[x++] = sign * last;
                continue;
            }
            int end = x + 1;
            while (end < width && !std::isfinite(row[end]))
                ++end;
            const float least = end < width ? std::min(last, row[end]) : last;
            const float gap = std::isfinite(least) ? sign * least : 0.0f;
            for (; x < end; ++x)
                o[x] = gap;
        }
    }
}

} // namespace

std::unique_ptr<StereoBackend> make_cpu_stereo_backend()
{ return std::unique_ptr<StereoBackend>(new CpuBackend()); }

#ifndef ORB_SLAM3_STEREO_SYCL
// Built without the SYCL backend (src/StereoDepthSycl.cc defines it otherwise).
std::unique_ptr<StereoBackend> make_sycl_stereo_backend()
{ return nullptr; }
#endif

namespace {

class Lap {
public:
    double ms()
    {
        const auto now = std::chrono::steady_clock::now();
        const double taken = std::chrono::duration<double, std::milli>(now - since_).count();
        since_ = now;
        return taken;
    }

private:
    std::chrono::steady_clock::time_point since_ = std::chrono::steady_clock::now();
};

} // namespace

namespace stereo {

void halved(const std::uint8_t* picture, int width, int height, std::vector<std::uint8_t>& half)
{
    const int hw = width / 2, hh = height / 2;
    half.resize(static_cast<std::size_t>(hw) * hh);
    for (int y = 0; y < hh; ++y)
    {
        const std::uint8_t* upper = picture + static_cast<std::size_t>(2 * y) * width;
        const std::uint8_t* lower = upper + width;
        std::uint8_t* out = half.data() + static_cast<std::size_t>(y) * hw;
        for (int x = 0; x < hw; ++x)
            out[x] = static_cast<std::uint8_t>((upper[2 * x] + upper[2 * x + 1] + lower[2 * x] + lower[2 * x + 1] + 2) >> 2);
    }
}

void doubled(const std::vector<float>& half, int half_width, int width, int height, std::vector<float>& full)
{
    const int hw = half_width, hh = static_cast<int>(half.size() / static_cast<std::size_t>(hw));
    full.resize(static_cast<std::size_t>(width) * height);
    const int paired = std::min(width / 2, hw);
    for (int y = 0; y < height; ++y)
    {
        float* out = full.data() + static_cast<std::size_t>(y) * width;
        if (y % 2 == 1 && y / 2 < hh)
        {
            std::copy(out - width, out, out);
            continue;
        }
        const float* from = half.data() + static_cast<std::size_t>(std::min(y / 2, hh - 1)) * hw;
        for (int x = 0; x < paired; ++x)
            out[2 * x] = out[2 * x + 1] = 2.0f * from[x];
        for (int x = 2 * paired; x < width; ++x)
            out[x] = 2.0f * from[std::min(x / 2, hw - 1)];
    }
}

void search_windows(const std::vector<float>& half_disparity, int half_width, int levels, const StereoWindow& window,
                    std::vector<std::int16_t>& lowest)
{
    const int hw = half_width, hh = static_cast<int>(half_disparity.size() / static_cast<std::size_t>(hw));
    thread_local std::vector<float> kept[5];
    thread_local std::vector<std::int16_t> kept_lowest;
    std::vector<float> &whole = kept[0], &least = kept[1], &most = kept[2], &least_across = kept[3], &most_across = kept[4];
    std::vector<std::int16_t>& half_lowest = kept_lowest;
    filled(hw, half_disparity, 1.0f, whole);
    least_across.resize(whole.size());
    most_across.resize(whole.size());
    for (int y = 0; y < hh; ++y)
    {
        const float* row = whole.data() + static_cast<std::size_t>(y) * hw;
        float* lo = least_across.data() + static_cast<std::size_t>(y) * hw;
        float* hi = most_across.data() + static_cast<std::size_t>(y) * hw;
        for (int x = 0; x < hw; ++x)
        {
            const float before = row[std::max(x - 1, 0)], after = row[std::min(x + 1, hw - 1)];
            lo[x] = std::min(row[x], std::min(before, after));
            hi[x] = std::max(row[x], std::max(before, after));
        }
    }
    least.resize(whole.size());
    most.resize(whole.size());
    for (int y = 0; y < hh; ++y)
    {
        const std::size_t at = static_cast<std::size_t>(y) * hw;
        const float* lo_above = least_across.data() + static_cast<std::size_t>(std::max(y - 1, 0)) * hw;
        const float* lo_below = least_across.data() + static_cast<std::size_t>(std::min(y + 1, hh - 1)) * hw;
        const float* hi_above = most_across.data() + static_cast<std::size_t>(std::max(y - 1, 0)) * hw;
        const float* hi_below = most_across.data() + static_cast<std::size_t>(std::min(y + 1, hh - 1)) * hw;
        for (int x = 0; x < hw; ++x)
        {
            least[at + x] = std::min(least_across[at + x], std::min(lo_above[x], lo_below[x]));
            most[at + x] = std::max(most_across[at + x], std::max(hi_above[x], hi_below[x]));
        }
    }
    constexpr float kRoomKept = 8.0f;
    const int top = std::max(0, levels - kWindowLevels);
    half_lowest.resize(whole.size());
    const float* const filled_in = whole.data();
    const float* const lows = least.data();
    const float* const highs = most.data();
    std::int16_t* const half_low = half_lowest.data();
    for (std::size_t at = 0, cells = whole.size(); at < cells; ++at)
    {
        const float lo = 2.0f * lows[at], hi = 2.0f * highs[at];
        const float centre = hi - lo <= kWindowLevels - kRoomKept ? 0.5f * (lo + hi) : 2.0f * filled_in[at];
        const int low = static_cast<int>(centre + 0.5f) - kWindowLevels / 2;
        half_low[at] = static_cast<std::int16_t>(std::min(std::max(low, 0), top));
    }
    lowest.resize(static_cast<std::size_t>(window.width) * window.height);
    for (int ry = 0; ry < window.height; ++ry)
    {
        const std::int16_t* from = half_lowest.data() + static_cast<std::size_t>(std::min((window.y + ry) / 2, hh - 1)) * hw;
        std::int16_t* out = lowest.data() + static_cast<std::size_t>(ry) * window.width;
        for (int rx = 0; rx < window.width; ++rx)
            out[rx] = from[std::min((window.x + rx) / 2, hw - 1)];
    }
}

float grain(const std::uint8_t* left, const std::uint8_t* right, int width, int height, const std::vector<float>& disparity,
            const StereoWindow& window, float* shared)
{
    constexpr int kEvery = 2, kReach = 2, kLeast = 500;
    constexpr float kWeights[5] = {1.0f / 16, 4.0f / 16, 6.0f / 16, 4.0f / 16, 1.0f / 16};
    constexpr float kKept = 0.794f;
    const auto fine = [&](const std::uint8_t* picture, int x, int y) {
        float blurred = 0.0f;
        for (int dy = -kReach; dy <= kReach; ++dy)
        {
            const std::uint8_t* row = picture + static_cast<std::size_t>(std::min(std::max(y + dy, 0), height - 1)) * width;
            float across = 0.0f;
            for (int dx = -kReach; dx <= kReach; ++dx)
                across += kWeights[dx + kReach] * static_cast<float>(row[std::min(std::max(x + dx, 0), width - 1)]);
            blurred += kWeights[dy + kReach] * across;
        }
        return static_cast<float>(picture[static_cast<std::size_t>(y) * width + x]) - blurred;
    };
    double apart = 0.0, together = 0.0;
    int counted = 0;
    for (int y = std::max(window.y, 0); y < std::min(window.y + window.height, height); y += kEvery)
        for (int x = std::max(window.x, 0); x < std::min(window.x + window.width, width); x += kEvery)
        {
            const float d = disparity[static_cast<std::size_t>(y) * width + x];
            const float at = static_cast<float>(x) - d;
            if (!std::isfinite(d) || at < 0.0f || at > static_cast<float>(width - 2))
                continue;
            const int from = static_cast<int>(at);
            const float part = at - static_cast<float>(from);
            const float theirs = (1.0f - part) * fine(right, from, y) + part * fine(right, from + 1, y);
            const float ours = fine(left, x, y), differs = ours - theirs;
            apart += static_cast<double>(differs) * differs;
            together += static_cast<double>(ours) * theirs;
            ++counted;
        }
    if (shared)
        *shared = counted < kLeast ? 0.0f : static_cast<float>(std::sqrt(std::max(together, 0.0) / counted / kKept));
    if (counted < kLeast)
        return 0.0f;
    return static_cast<float>(std::sqrt(0.5 * apart / counted / kKept));
}

float denoise_for(float grain, float shared)
{
    constexpr float kNone = 3.0f, kPer = 9.0f, kGentlest = 2.5f, kGentle = 0.45f, kStrongest = 0.15f;
    if (grain < kNone)
        return 0.0f;
    const float gentle = std::min(std::max(kPer / grain, kGentle), kGentlest);
    const float kept = std::min(shared / grain, 1.0f);
    return std::max(kStrongest, kStrongest + kept * (gentle - kStrongest));
}

void drop_specks(int width, std::vector<float>& disparity)
{
    const std::size_t pixels = disparity.size(), w = static_cast<std::size_t>(width);
    float* const d = disparity.data();
    thread_local std::vector<std::int32_t> kept[3];
    thread_local std::vector<std::uint8_t> kept_speck;
    for (auto& room: kept)
        if (room.size() < pixels)
            room.resize(pixels);
    std::int32_t* const patch_of = kept[0].data();
    std::int32_t* const parent = kept[1].data();
    std::int32_t* const count = kept[2].data();
    std::int32_t patches = 0;
    const auto root = [parent](std::int32_t p) {
        while (parent[p] != p)
        {
            parent[p] = parent[parent[p]];
            p = parent[p];
        }
        return p;
    };
    for (std::size_t at = 0, x = 0; at < pixels; ++at, x = x + 1 == w ? 0 : x + 1)
    {
        if (std::isnan(d[at]))
        {
            patch_of[at] = -1;
            continue;
        }
        std::int32_t patch = x > 0 && std::fabs(d[at - 1] - d[at]) <= kSpeckStepPx ? patch_of[at - 1] : -1;
        if (at >= w && std::fabs(d[at - w] - d[at]) <= kSpeckStepPx)
        {
            const std::int32_t above = patch_of[at - w];
            if (patch < 0)
                patch = above;
            else if (patch != above)
            {
                const std::int32_t a = root(patch), b = root(above);
                parent[a > b ? a : b] = a > b ? b : a;
            }
        }
        if (patch < 0)
        {
            patch = patches++;
            parent[patch] = patch;
            count[patch] = 0;
        }
        patch_of[at] = patch;
        ++count[patch];
    }
    for (std::int32_t p = patches; p-- > 0;)
        if (parent[p] != p)
            count[root(p)] += count[p];
    if (kept_speck.size() < static_cast<std::size_t>(patches))
        kept_speck.resize(static_cast<std::size_t>(patches));
    std::uint8_t* const speck = kept_speck.data();
    for (std::int32_t p = 0; p < patches; ++p)
        speck[p] = static_cast<std::size_t>(count[root(p)]) < kSpeckPixels;
    for (std::size_t at = 0; at < pixels; ++at)
        if (patch_of[at] >= 0 && speck[patch_of[at]])
            d[at] = kNaN;
}

void flow_starts(int width, const std::vector<float>& left_disparity, const std::vector<float>& right_disparity,
                 std::vector<float>& to_right, std::vector<float>& to_left)
{
    filled(width, left_disparity, -1.0f, to_right);
    filled(width, right_disparity, 1.0f, to_left);
}

void flows_agreed(int width, const std::vector<float>& to_right, const std::vector<float>& to_left,
                  std::vector<float>& disparity)
{
    disparity.resize(to_right.size());
    const std::size_t whole = to_right.size() - to_right.size() % static_cast<std::size_t>(width);
    for (std::size_t at = whole; at < disparity.size(); ++at)
        disparity[at] = kNaN;
    for (std::size_t at = 0; at < whole; at += width)
    {
        const float* back = to_left.data() + at;
        for (int x = 0; x < width; ++x)
        {
            const float d = -to_right[at + x];
            const float from = static_cast<float>(x) - d;
            const bool holds = d > 0.0f && from > -0.5f &&
                               std::fabs(back[static_cast<int>(static_cast<double>(from) + 0.5)] - d) <= kFlowAgreementPx;
            disparity[at + x] = holds ? d : kNaN;
        }
    }
}

} // namespace stereo

StereoMatcher::StereoMatcher(int width, int height, float fb, float min_depth_m, float max_depth_m,
                             const StereoConfig& cfg, std::unique_ptr<StereoBackend> device)
    : width_(width), height_(height), fb_(fb), min_depth_m_(min_depth_m), max_depth_m_(max_depth_m), cfg_(cfg),
      device_(std::move(device)), cpu_(make_cpu_stereo_backend()), look_x_(0.5f * static_cast<float>(width)),
      look_y_(0.5f * static_cast<float>(height))
{
    // Disparities 0 .. most, where `most` is what the nearest depth gives.
    const float nearest = min_depth_m > 0.0f ? fb / min_depth_m : static_cast<float>(width);
    int most = static_cast<int>(std::ceil(std::min(nearest, static_cast<float>(stereo::kMostLevels))));
    most = std::max(1, std::min(most, width - 1));
    levels_ = std::min(most + 1, stereo::kMostLevels);
    window_.width = width;
    window_.height = height;
}

StereoMatcher::~StereoMatcher() = default;

void StereoMatcher::look_at(float x, float y)
{
    look_x_ = x;
    look_y_ = y;
}

bool StereoMatcher::match(const std::uint8_t* left, const std::uint8_t* right)
{
    window_ = StereoWindow{0, 0, width_, height_};
    sizes_.clear();
    Lap lap;
    bool matched = device_ && device_->sgm(left, right, width_, height_, levels_, cfg_.census_slack, cfg_.eight_paths,
                                           eyes_[0].data(), eyes_[1].data());
    if (matched)
        last_backend_ = device_->name();
    else
        matched = cpu_->sgm(left, right, width_, height_, levels_, cfg_.census_slack, cfg_.eight_paths, eyes_[0].data(),
                            eyes_[1].data());
    times_.coarse = lap.ms();
    return matched;
}

int StereoMatcher::halvings_wanted() const
{
    int halvings = 0;
    for (int width = width_, height = height_, levels = levels_;
         cfg_.coarse_to_fine && halvings < cfg_.pyramid && levels > stereo::kWindowLevels &&
         width / 2 >= 2 * stereo::kWindowLevels && height / 2 >= stereo::kWindowLevels;
         ++halvings, width /= 2, height /= 2, levels = levels / 2 + 1)
    {
    }
    return halvings;
}

bool StereoMatcher::match_coarse_to_fine(const std::uint8_t* left, const std::uint8_t* right)
{
    const int halvings = halvings_wanted();
    if (halvings == 0)
        return match(left, right);
    Lap lap;
    sizes_.resize(static_cast<std::size_t>(halvings));
    const std::uint8_t* pictures[2] = {left, right};
    for (int i = 0; i < halvings; ++i)
    {
        Size& size = sizes_[static_cast<std::size_t>(i)];
        const int from_width = i == 0 ? width_ : sizes_[static_cast<std::size_t>(i) - 1].width;
        const int from_height = i == 0 ? height_ : sizes_[static_cast<std::size_t>(i) - 1].height;
        const int from_levels = i == 0 ? levels_ : sizes_[static_cast<std::size_t>(i) - 1].levels;
        size.width = from_width / 2;
        size.height = from_height / 2;
        size.levels = from_levels / 2 + 1;
        for (int eye = 0; eye < 2; ++eye)
        {
            const std::uint8_t* from = i == 0 ? pictures[eye] : sizes_[static_cast<std::size_t>(i) - 1].picture[eye].data();
            stereo::halved(from, from_width, from_height, size.picture[eye]);
            size.eyes[eye].resize(static_cast<std::size_t>(size.width) * size.height);
        }
    }

    times_.pyramid = lap.ms();
    Size& smallest = sizes_.back();
    bool on_device = device_ && device_->sgm(smallest.picture[0].data(), smallest.picture[1].data(), smallest.width,
                                             smallest.height, smallest.levels, cfg_.census_slack, cfg_.eight_paths,
                                             smallest.eyes[0].data(), smallest.eyes[1].data());
    if (!on_device && !cpu_->sgm(smallest.picture[0].data(), smallest.picture[1].data(), smallest.width,
                                 smallest.height, smallest.levels, cfg_.census_slack, cfg_.eight_paths,
                                 smallest.eyes[0].data(), smallest.eyes[1].data()))
        return false;
    times_.coarse = lap.ms();

    const float part = std::min(std::max(cfg_.fovea, 0.1f), 1.0f);
    StereoWindow below{0, 0, smallest.width, smallest.height};
    for (int i = halvings - 1; i >= 0; --i)
    {
        const Size& coarser = sizes_[static_cast<std::size_t>(i)];
        const int width = i == 0 ? width_ : sizes_[static_cast<std::size_t>(i) - 1].width;
        const int height = i == 0 ? height_ : sizes_[static_cast<std::size_t>(i) - 1].height;
        const int levels = i == 0 ? levels_ : sizes_[static_cast<std::size_t>(i) - 1].levels;
        std::vector<float>* eyes = i == 0 ? eyes_ : sizes_[static_cast<std::size_t>(i) - 1].eyes;
        const std::uint8_t* lefts = i == 0 ? left : sizes_[static_cast<std::size_t>(i) - 1].picture[0].data();
        const std::uint8_t* rights = i == 0 ? right : sizes_[static_cast<std::size_t>(i) - 1].picture[1].data();
        for (int eye = 0; eye < 2; ++eye)
            stereo::doubled(coarser.eyes[eye], coarser.width, width, height, eyes[eye]);

        const StereoWindow window = stereo::fovea_window(below, width, height,
                                                         i > 0 && cfg_.fovea_at_full_size_only ? 1.0f : part, look_x_, look_y_, i);
        stereo::search_windows(coarser.eyes[0], coarser.width, levels, window, lowest_);
        times_.windows += lap.ms();
        on_device = on_device && device_->sgm_windowed(lefts, rights, width, height, levels, cfg_.census_slack,
                                                       cfg_.eight_paths, window, lowest_.data(), eyes[0].data(),
                                                       eyes[1].data());
        if (!on_device && !cpu_->sgm_windowed(lefts, rights, width, height, levels, cfg_.census_slack, cfg_.eight_paths,
                                              window, lowest_.data(), eyes[0].data(), eyes[1].data()))
            return false;
        times_.windowed += lap.ms();
        below = window;
    }
    window_ = below;
    if (on_device)
        last_backend_ = device_->name();
    return true;
}

const std::vector<float>& StereoMatcher::disparity(const std::uint8_t* left, const std::uint8_t* right)
{
    const std::size_t pixels = static_cast<std::size_t>(width_) * height_;
    for (auto& eye: eyes_)
        eye.resize(pixels);
    disparity_.assign(pixels, kNaN);
    if (width_ < 2 || height_ < 1)
        return disparity_;

    last_backend_ = "cpu";
    times_ = StereoTimes{};
    const std::uint8_t* given[2] = {left, right};
    StereoConfig now = cfg_;
    now.denoise = cfg_.denoise >= 0.0f ? cfg_.denoise
                  : cfg_.denoise == -1.0f ? stereo::denoise_for(grain_, shared_)
                  : stereo::denoise_for(grain_, shared_) > 0.0f ? -cfg_.denoise : 0.0f;
    denoised_ = now.denoise;
    const auto measured = [this, &given] {
        if (cfg_.denoise >= 0.0f)
            return;
        const StereoWindow middle{width_ / 4, height_ / 4, width_ / 2, height_ / 2};
        float fine = 0.0f;
        const float seen = stereo::grain(given[0], given[1], width_, height_, disparity_, window_.width < width_ ? window_ : middle, &fine);
        if (seen > 0.0f)
        {
            shared_ = grain_ > 0.0f ? 0.7f * shared_ + 0.3f * fine : fine;
            grain_ = grain_ > 0.0f ? 0.7f * grain_ + 0.3f * seen : seen;
        }
    };
    {
        Lap whole;
        const int halvings = halvings_wanted();
        if (device_ && device_->match(left, right, width_, height_, levels_, now, halvings, look_x_, look_y_, window_,
                                      disparity_.data()))
        {
            sizes_.resize(static_cast<std::size_t>(halvings));
            last_backend_ = device_->name();
            measured();
            times_.device = whole.ms();
            return disparity_;
        }
    }
    if (now.denoise > 0.0f)
    {
        for (int eye = 0; eye < 2; ++eye)
        {
            smoothed_[eye].assign(given[eye], given[eye] + pixels);
            if (!(device_ && device_->denoise(smoothed_[eye].data(), width_, height_, now.denoise)))
                cpu_->denoise(smoothed_[eye].data(), width_, height_, now.denoise);
        }
        left = smoothed_[0].data();
        right = smoothed_[1].data();
    }
    if (!cfg_.coarse_to_fine)
        sizes_.clear();
    if (!(cfg_.coarse_to_fine ? match_coarse_to_fine(left, right) : match(left, right)))
        return disparity_;
    Lap lap;
    if (!cfg_.refine)
    {
        stereo::drop_specks(width_, eyes_[0]);
        times_.specks = lap.ms();
        disparity_ = eyes_[0];
        measured();
        return disparity_;
    }

    // The right eye's flow is refined while the left eye's specks are dropped and its flow's start laid out.
    const std::uint8_t* greys[2] = {left, right};
    const auto refined = [this, &greys](int from) {
        if (!(device_ && device_->flow(greys[from], greys[1 - from], width_, height_, flows_[from].data())))
            cpu_->flow(greys[from], greys[1 - from], width_, height_, flows_[from].data());
    };
    filled(width_, eyes_[1], 1.0f, flows_[1]);
    std::future<void> right_eye = std::async(std::launch::async, refined, 1);
    times_.flow_starts = lap.ms();
    stereo::drop_specks(width_, eyes_[0]);
    times_.specks = lap.ms();
    filled(width_, eyes_[0], -1.0f, flows_[0]);
    times_.flow_starts += lap.ms();
    right_eye.get();
    refined(0);
    times_.flow = lap.ms();
    stereo::flows_agreed(width_, flows_[0], flows_[1], disparity_);
    times_.agreed = lap.ms();
    measured();
    return disparity_;
}

const std::vector<float>& StereoMatcher::depth(const std::uint8_t* left, const std::uint8_t* right)
{
    return depth_of(disparity(left, right));
}

const std::vector<float>& StereoMatcher::depth_of(const std::vector<float>& d)
{
    depth_.assign(d.size(), kNaN);
    for (std::size_t i = 0; i < d.size(); ++i)
    {
        const float z = fb_ / d[i]; // NaN stays NaN and fails the range test
        if (z >= min_depth_m_ && z <= max_depth_m_)
            depth_[i] = z;
    }
    return depth_;
}

} // namespace dense_mapping
