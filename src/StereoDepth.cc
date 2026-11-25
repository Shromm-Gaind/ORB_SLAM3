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
#include <cmath>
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
constexpr int kWarps = 2, kMedians = 3, kSteps = 10;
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
    const float inf = std::numeric_limits<float>::infinity();
    out.assign(disparity.size(), 0.0f);
    for (std::size_t at = 0; at + static_cast<std::size_t>(width) <= disparity.size(); at += width)
    {
        const float* row = disparity.data() + at;
        float* o = out.data() + at;
        float last = inf;
        for (int x = 0; x < width; ++x)
        {
            if (std::isfinite(row[x]))
                last = row[x];
            o[x] = last;
        }
        float next = inf;
        for (int x = width - 1; x >= 0; --x)
        {
            if (std::isfinite(row[x]))
                next = row[x];
            const float least = std::min(o[x], next);
            o[x] = std::isfinite(least) ? sign * least : 0.0f;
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

namespace stereo {

void drop_specks(int width, std::vector<float>& disparity)
{
    const std::size_t pixels = disparity.size(), w = static_cast<std::size_t>(width);
    std::vector<std::uint8_t> seen(pixels, 0);
    std::vector<std::size_t> stack, patch;
    for (std::size_t start = 0; start < pixels; ++start)
    {
        if (std::isnan(disparity[start]) || seen[start])
            continue;
        patch.clear();
        stack.assign(1, start);
        seen[start] = 1;
        while (!stack.empty())
        {
            const std::size_t i = stack.back();
            stack.pop_back();
            patch.push_back(i);
            const std::size_t x = i % w;
            const std::size_t none = pixels;
            const std::size_t neighbours[4] = {x > 0 ? i - 1 : none, x + 1 < w ? i + 1 : none, i >= w ? i - w : none,
                                               i + w < pixels ? i + w : none};
            for (std::size_t n: neighbours)
            {
                // A NaN neighbour fails the comparison, so it never joins.
                if (n != none && !seen[n] && std::fabs(disparity[n] - disparity[i]) <= kSpeckStepPx)
                {
                    seen[n] = 1;
                    stack.push_back(n);
                }
            }
        }
        if (patch.size() < kSpeckPixels)
            for (std::size_t i: patch)
                disparity[i] = kNaN;
    }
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
    disparity.assign(to_right.size(), kNaN);
    for (std::size_t at = 0; at + static_cast<std::size_t>(width) <= to_right.size(); at += width)
    {
        for (int x = 0; x < width; ++x)
        {
            const float d = -to_right[at + x];
            const float back = std::round(static_cast<float>(x) - d);
            // d > 0 keeps `back` at or left of x, so it is inside the row.
            if (d > 0.0f && back >= 0.0f && std::fabs(to_left[at + static_cast<std::size_t>(back)] - d) <= kFlowAgreementPx)
                disparity[at + x] = d;
        }
    }
}

} // namespace stereo

StereoMatcher::StereoMatcher(int width, int height, float fb, float min_depth_m, float max_depth_m,
                             const StereoConfig& cfg, std::unique_ptr<StereoBackend> device)
    : width_(width), height_(height), fb_(fb), min_depth_m_(min_depth_m), max_depth_m_(max_depth_m), cfg_(cfg),
      device_(std::move(device)), cpu_(make_cpu_stereo_backend())
{
    // Disparities 0 .. most, where `most` is what the nearest depth gives.
    const float nearest = min_depth_m > 0.0f ? fb / min_depth_m : static_cast<float>(width);
    int most = static_cast<int>(std::ceil(std::min(nearest, static_cast<float>(stereo::kMostLevels))));
    most = std::max(1, std::min(most, width - 1));
    levels_ = std::min(most + 1, stereo::kMostLevels);
}

StereoMatcher::~StereoMatcher() = default;

const std::vector<float>& StereoMatcher::disparity(const std::uint8_t* left, const std::uint8_t* right)
{
    const std::size_t pixels = static_cast<std::size_t>(width_) * height_;
    for (auto& eye: eyes_)
        eye.resize(pixels);
    disparity_.assign(pixels, kNaN);
    if (width_ < 2 || height_ < 1)
        return disparity_;

    last_backend_ = "cpu";
    bool matched = device_ && device_->sgm(left, right, width_, height_, levels_, cfg_.census_slack,
                                           cfg_.eight_paths, eyes_[0].data(), eyes_[1].data());
    if (matched)
        last_backend_ = device_->name();
    else
        matched = cpu_->sgm(left, right, width_, height_, levels_, cfg_.census_slack, cfg_.eight_paths,
                            eyes_[0].data(), eyes_[1].data());
    if (!matched)
        return disparity_;
    stereo::drop_specks(width_, eyes_[0]);
    if (!cfg_.refine)
    {
        disparity_ = eyes_[0];
        return disparity_;
    }

    stereo::flow_starts(width_, eyes_[0], eyes_[1], flows_[0], flows_[1]);
    const std::uint8_t* greys[2] = {left, right};
    for (int from = 0; from < 2; ++from)
    {
        if (!(device_ && device_->flow(greys[from], greys[1 - from], width_, height_, flows_[from].data())))
            cpu_->flow(greys[from], greys[1 - from], width_, height_, flows_[from].data());
    }
    stereo::flows_agreed(width_, flows_[0], flows_[1], disparity_);
    return disparity_;
}

const std::vector<float>& StereoMatcher::depth(const std::uint8_t* left, const std::uint8_t* right)
{
    const std::vector<float>& d = disparity(left, right);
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
