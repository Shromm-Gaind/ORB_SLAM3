#include "GroundSurface.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>

#include <Eigen/Dense>

#include "OccupancyGrid.h"

namespace dense_mapping {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr double kLeastRoughness = 1.0e-6;
constexpr double kLeastShare = 1.0e-4, kMostShare = 0.5;

struct Tap {
    int di, dj;
    float x, y, k;
};

// The columns within reach of one and their weights by distance (Wendland's C2 function).
std::vector<Tap> TapsWithin(float reach_m, float cell_m)
{
    const float reach = std::max(reach_m / cell_m, 1.0f);
    const int r = static_cast<int>(std::ceil(reach));
    std::vector<Tap> taps;
    for (int di = -r; di <= r; ++di)
    {
        for (int dj = -r; dj <= r; ++dj)
        {
            const float d = std::hypot(static_cast<float>(di), static_cast<float>(dj)) / reach;
            if (d >= 1.0f)
                continue;
            const float u = 1.0f - d;
            taps.push_back({di, dj, static_cast<float>(di) * cell_m, static_cast<float>(dj) * cell_m, u * u * u * u * (4.0f * d + 1.0f)});
        }
    }
    return taps;
}

template <class F>
void ForRows(int rows, int threads, F each)
{
    const int count = std::max(1, std::min(threads, rows));
    if (count == 1)
    {
        for (int i = 0; i < rows; ++i)
            each(i);
        return;
    }
    std::vector<std::thread> pool;
    for (int t = 0; t < count; ++t)
    {
        pool.emplace_back([=] {
            for (int i = t; i < rows; i += count)
                each(i);
        });
    }
    for (std::thread& thread: pool)
        thread.join();
}

} // namespace

void GroundSurface::fit(const Eigen::Vector3f& origin, float cell_m, int columns, float height_m, const std::vector<float>& xyz,
                        const std::vector<float>& precision, const std::vector<std::uint8_t>& states, int side, int levels, float level_m,
                        const SurfaceOptions& options)
{
    origin_ = origin;
    cell_ = cell_m;
    height_ = height_m;
    n_ = columns;
    const int n = n_;
    const std::size_t cells = static_cast<std::size_t>(n) * n;
    mean_.assign(cells, kNaN);
    slope_x_.assign(cells, 0.0f);
    slope_y_.assign(cells, 0.0f);
    variance_.assign(cells, kInf);
    standing_.assign(cells, kNaN);
    standing_variance_.assign(cells, kInf);
    roughness_ = 0.0f;
    share_ = 0.0f;

    points_.clear();
    if (states.size() != static_cast<std::size_t>(side) * side * levels)
        return;
    const float disparity_variance = options.disparity_sd_px * options.disparity_sd_px;
    const std::size_t count = std::min(xyz.size() / 3, precision.size() / 2);
    std::vector<float> lowest(cells, kInf);
    for (std::size_t p = 0; p < count; ++p)
    {
        const float fx = (xyz[p * 3] - origin.x()) / cell_m, fy = (xyz[p * 3 + 1] - origin.y()) / cell_m;
        const float depth = precision[p * 2], pixel = precision[p * 2 + 1];
        if (!(fx >= 0.0f && fx < static_cast<float>(n) && fy >= 0.0f && fy < static_cast<float>(n)) || !(depth > 0.0f) || !(pixel > 0.0f))
            continue;
        const float z = xyz[p * 3 + 2];
        const int vx = static_cast<int>((xyz[p * 3] - origin.x()) / level_m), vy = static_cast<int>((xyz[p * 3 + 1] - origin.y()) / level_m);
        const int vz = static_cast<int>(std::floor((z - origin.z()) / level_m));
        if (vx < 0 || vx >= side || vy < 0 || vy >= side || vz < 0 || vz >= levels
            || states[(static_cast<std::size_t>(vx) * side + vy) * levels + vz] != static_cast<std::uint8_t>(Occupancy::Occupied))
            continue;
        const int i = static_cast<int>(fx), j = static_cast<int>(fy);
        const std::uint32_t column = static_cast<std::uint32_t>(i * n + j);
        points_.push_back({column, (fx - static_cast<float>(i) - 0.5f) * cell_m, (fy - static_cast<float>(j) - 0.5f) * cell_m, z,
                           disparity_variance / depth + 1.0f / pixel});
        lowest[column] = std::min(lowest[column], z);
    }
    if (points_.empty())
        return;

    const std::vector<Tap> taps = TapsWithin(options.reach_m, cell_m);

    // Where to begin: under most of what is about each column, so that what stands is not
    // taken for the ground it stands on.
    std::vector<float> start(cells, kNaN);
    ForRows(n, options.threads, [&](int i) {
        std::vector<float> about;
        about.reserve(taps.size());
        for (int j = 0; j < n; ++j)
        {
            about.clear();
            for (const Tap& tap: taps)
            {
                const int a = i + tap.di, b = j + tap.dj;
                if (a < 0 || a >= n || b < 0 || b >= n)
                    continue;
                const float z = lowest[static_cast<std::size_t>(a) * n + b];
                if (z < kInf)
                    about.push_back(z);
            }
            if (about.empty())
                continue;
            const auto quartile = about.begin() + static_cast<std::ptrdiff_t>((about.size() - 1) / 4);
            std::nth_element(about.begin(), quartile, about.end());
            start[static_cast<std::size_t>(i) * n + j] = *quartile;
        }
    });
    std::vector<float> off;
    for (std::size_t c = 0; c < cells; ++c)
    {
        if (lowest[c] < kInf)
            off.push_back((lowest[c] - start[c]) * (lowest[c] - start[c]));
    }
    const auto middle = off.begin() + static_cast<std::ptrdiff_t>(off.size() / 2);
    std::nth_element(off.begin(), middle, off.end());
    double roughness = std::max(static_cast<double>(*middle), kLeastRoughness);
    double share = kMostShare;
    mean_ = start;

    std::vector<double> sum_precision(cells), sum_height(cells), sum_ground(cells), sum_looks(cells);
    std::vector<float> weight(cells), height(cells), own(cells);
    const double elsewhere = 1.0 / std::max(static_cast<double>(height_m), 1.0e-3);
    for (int round = 0; round < options.rounds; ++round)
    {
        std::fill(sum_precision.begin(), sum_precision.end(), 0.0);
        std::fill(sum_height.begin(), sum_height.end(), 0.0);
        std::fill(sum_ground.begin(), sum_ground.end(), 0.0);
        std::fill(sum_looks.begin(), sum_looks.end(), 0.0);
        double of_ground = 0.0;
        for (const Point& p: points_)
        {
            const float surface = mean_[p.column];
            if (!std::isfinite(surface))
                continue;
            const double tilt = static_cast<double>(slope_x_[p.column]) * p.dx + static_cast<double>(slope_y_[p.column]) * p.dy;
            const double residual = static_cast<double>(p.z) - surface - tilt;
            const double spread = static_cast<double>(p.variance) + roughness;
            const double ground = (1.0 - share) * std::exp(-0.5 * residual * residual / spread) / std::sqrt(2.0 * M_PI * spread);
            const double r = ground / (ground + share * elsewhere);
            of_ground += r;
            sum_precision[p.column] += r / p.variance;
            sum_ground[p.column] += r * r / p.variance;
            sum_looks[p.column] += r / p.variance;
            sum_height[p.column] += r * (static_cast<double>(p.z) - tilt) / p.variance;
        }
        share = std::min(kMostShare, std::max(kLeastShare, 1.0 - of_ground / static_cast<double>(points_.size())));
        for (std::size_t c = 0; c < cells; ++c)
        {
            const bool any = sum_precision[c] > 0.0;
            weight[c] = any ? static_cast<float>(1.0 / (1.0 / sum_precision[c] + roughness)) : 0.0f;
            height[c] = any ? static_cast<float>(sum_height[c] / sum_precision[c]) : 0.0f;
        }

        const bool last = round + 1 == options.rounds;
        ForRows(n, options.threads, [&](int i) {
            for (int j = 0; j < n; ++j)
            {
                const std::size_t cell = static_cast<std::size_t>(i) * n + j;
                double a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0, b0 = 0, b1 = 0, b2 = 0;
                double s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0;
                const float* weights = weight.data();
                const float* heights = height.data();
                for (const Tap& tap: taps)
                {
                    const int a = i + tap.di, b = j + tap.dj;
                    if (a < 0 || a >= n || b < 0 || b >= n)
                        continue;
                    const std::size_t at = static_cast<std::size_t>(a) * n + b;
                    const double w = static_cast<double>(weights[at]) * tap.k;
                    if (w == 0.0)
                        continue;
                    const double x = tap.x, y = tap.y, z = heights[at];
                    a00 += w;
                    a01 += w * x;
                    a02 += w * y;
                    a11 += w * x * x;
                    a12 += w * x * y;
                    a22 += w * y * y;
                    b0 += w * z;
                    b1 += w * x * z;
                    b2 += w * y * z;
                    if (last)
                    {
                        const double v = w * tap.k;
                        s00 += v;
                        s01 += v * x;
                        s02 += v * y;
                        s11 += v * x * x;
                        s12 += v * x * y;
                        s22 += v * y * y;
                    }
                }
                if (!(a00 > 0.0))
                {
                    mean_[cell] = kNaN;
                    slope_x_[cell] = slope_y_[cell] = 0.0f;
                    variance_[cell] = kInf;
                    continue;
                }
                const double firm = 1.0e-6 * a00 * static_cast<double>(cell_m) * cell_m;
                Eigen::Matrix3d A;
                A << a00, a01, a02, a01, a11 + firm, a12, a02, a12, a22 + firm;
                Eigen::Matrix3d inverse = A.inverse();
                Eigen::Vector3d fitted = inverse * Eigen::Vector3d(b0, b1, b2);
                if (!fitted.allFinite() || !inverse.allFinite())
                {
                    inverse.setZero();
                    inverse(0, 0) = 1.0 / a00;
                    fitted = Eigen::Vector3d(b0 / a00, 0.0, 0.0);
                }
                mean_[cell] = static_cast<float>(fitted[0]);
                slope_x_[cell] = static_cast<float>(fitted[1]);
                slope_y_[cell] = static_cast<float>(fitted[2]);
                own[cell] = static_cast<float>(std::min(1.0, std::max(0.0, weights[cell] * inverse(0, 0))));
                if (last)
                {
                    Eigen::Matrix3d S;
                    S << s00, s01, s02, s01, s11, s12, s02, s12, s22;
                    const Eigen::Vector3d row = inverse.row(0).transpose();
                    variance_[cell] = static_cast<float>(std::max(row.dot(S * row), 0.0));
                }
            }
        });

        // The roughness is what the columns' heights are off the surface by beyond their own
        // error, every column of ground counting alike; a column's height is part of the
        // surface under it, by `own`, and so nearer it.
        double scored = 0.0, scoring = 0.0;
        for (std::size_t c = 0; c < cells; ++c)
        {
            if (!(weight[c] > 0.0f) || !std::isfinite(mean_[c]) || !(sum_looks[c] > 0.0))
                continue;
            const double free = 1.0 - own[c], ground = sum_ground[c] / sum_looks[c];
            const double residual = static_cast<double>(height[c]) - mean_[c];
            scored += ground * free * (residual * residual - free / sum_precision[c]);
            scoring += ground * free * free;
        }
        if (scoring > 0.0)
            roughness = std::max(scored / scoring, kLeastRoughness);
    }
    roughness_ = static_cast<float>(roughness);
    share_ = static_cast<float>(share);
}

void GroundSurface::stand(float overhead_m, float extent_m)
{
    for (const Point& p: points_)
    {
        const float surface = mean_[p.column];
        if (!std::isfinite(surface))
            continue;
        const float above = p.z - surface - slope_x_[p.column] * p.dx - slope_y_[p.column] * p.dy;
        if (above > overhead_m || (std::isfinite(standing_[p.column]) && above <= standing_[p.column]))
            continue;
        standing_[p.column] = above;
        standing_variance_[p.column] = p.variance + variance_[p.column] + extent_m * extent_m / 12.0f;
    }
}

} // namespace dense_mapping
