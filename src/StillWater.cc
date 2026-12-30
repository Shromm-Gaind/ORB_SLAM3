/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza. Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of
 * Zaragoza.
 *
 * Modifications Copyright (C) 2026 Shromm Gaind.
 * Added 2026: still water found in a disparity picture and given the depth of its surface.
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

#include "StillWater.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/imgproc.hpp>

namespace dense_mapping {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr double kDegrees = 180.0 / 3.14159265358979323846;
constexpr double kTextureBlurSigma = 1.5;
constexpr int kTextureWindow = 7, kSteadyWindow = 5;
constexpr int kLeastGroundForTexture = 1000;
constexpr double kFittedWidth = 1000.0;
constexpr int kLeastPlaneWindow = 7, kLeastEdgeBand = 7;
constexpr double kLeastColumnMatched = 0.05;
constexpr double kUpBinDeg = 2.0;
constexpr int kUpStride = 2, kUpRounds = 2;

/// The mean of the two middle values where the count is even.
double median(std::vector<float>& values)
{
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    if (values.size() % 2 == 1)
        return *middle;
    return 0.5 * (static_cast<double>(*middle) + static_cast<double>(*std::max_element(values.begin(), middle)));
}

template <class T>
std::vector<float> values_under(const cv::Mat_<T>& picture, const cv::Mat1b& mask)
{
    std::vector<float> values;
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x)
            if (mask(y, x))
                values.push_back(static_cast<float>(picture(y, x)));
    return values;
}

double degrees_between(const Eigen::Vector3d& a, const Eigen::Vector3d& b)
{
    return std::acos(std::min(1.0, std::max(-1.0, a.dot(b)))) * kDegrees;
}

cv::Mat ellipse(int side)
{
    return cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(side, side));
}

cv::Mat rectangle(int width, int height)
{
    return cv::getStructuringElement(cv::MORPH_RECT, cv::Size(width, height));
}

/// A connected part's bounding box grown by `margin` each way, kept inside the picture.
cv::Rect grown_box(const cv::Mat& stats, int part, int margin, const cv::Size& picture)
{
    const cv::Rect box(stats.at<int>(part, cv::CC_STAT_LEFT) - margin, stats.at<int>(part, cv::CC_STAT_TOP) - margin,
                       stats.at<int>(part, cv::CC_STAT_WIDTH) + 2 * margin, stats.at<int>(part, cv::CC_STAT_HEIGHT) + 2 * margin);
    return box & cv::Rect(cv::Point(0, 0), picture);
}

/// Clears the connected parts of `mask` that hold fewer than `least` pixels.
void drop_small(cv::Mat1b& mask, int least, int connectivity)
{
    cv::Mat1i label;
    cv::Mat stats, centroids;
    cv::connectedComponentsWithStats(mask, label, stats, centroids, connectivity, CV_32S);
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x)
            if (mask(y, x) && stats.at<int>(label(y, x), cv::CC_STAT_AREA) < least)
                mask(y, x) = 0;
}

/// Each pixel's surface, from the plane fitted to the disparity about it: its unit normal, towards the camera, and
/// how far the disparity lies from the plane. NaN where no plane holds.
struct Surfaces {
    cv::Mat3f normal;
    cv::Mat1f residual_px;
};

enum Moment { kN, kU, kV, kD, kUU, kVV, kUV, kUD, kVD, kDD, kMoments };

template <class Rows>
void each_row(int rows, const Rows& work)
{
    cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y)
            work(y);
    });
}

Surfaces surfaces(const cv::Mat1f& d, const Intrinsics& K, int step, int window, std::vector<cv::Mat>& kept)
{
    kept.resize(kMoments);
    cv::Mat1d sum[kMoments];
    for (int m = 0; m < kMoments; ++m)
    {
        kept[static_cast<std::size_t>(m)].create(d.rows, d.cols, CV_64FC1);
        sum[m] = kept[static_cast<std::size_t>(m)];
    }
    each_row(d.rows, [&](int y) {
        const double v = step * y - static_cast<double>(K.cy);
        for (int x = 0; x < d.cols; ++x)
        {
            const bool matched = d(y, x) > 0;
            const double n = matched ? 1.0 : 0.0, w = matched ? d(y, x) : 0.0, u = step * x - static_cast<double>(K.cx);
            sum[kN](y, x) = n;
            sum[kU](y, x) = n * u;
            sum[kV](y, x) = n * v;
            sum[kD](y, x) = w;
            sum[kUU](y, x) = n * u * u;
            sum[kVV](y, x) = n * v * v;
            sum[kUV](y, x) = n * u * v;
            sum[kUD](y, x) = u * w;
            sum[kVD](y, x) = v * w;
            sum[kDD](y, x) = w * w;
        }
    });
    for (cv::Mat1d& s: sum)
        cv::boxFilter(s, s, -1, cv::Size(window, window), cv::Point(-1, -1), false);

    Surfaces out{cv::Mat3f(d.rows, d.cols), cv::Mat1f(d.rows, d.cols)};
    const double least = 0.6 * window * window;
    each_row(d.rows, [&](int y) {
        for (int x = 0; x < d.cols; ++x)
        {
            out.normal(y, x) = cv::Vec3f(kNaN, kNaN, kNaN);
            out.residual_px(y, x) = kNaN;
            const double n = sum[kN](y, x);
            if (!(d(y, x) > 0) || n < least)
                continue;
            const double su = sum[kU](y, x), sv = sum[kV](y, x), sd = sum[kD](y, x);
            const double cuu = sum[kUU](y, x) - su * su / n, cvv = sum[kVV](y, x) - sv * sv / n,
                         cuv = sum[kUV](y, x) - su * sv / n;
            const double cud = sum[kUD](y, x) - su * sd / n, cvd = sum[kVD](y, x) - sv * sd / n,
                         cdd = sum[kDD](y, x) - sd * sd / n;
            const double det = cuu * cvv - cuv * cuv;
            if (!(det > 1e-6))
                continue;
            const double a = (cud * cvv - cvd * cuv) / det, b = (cvd * cuu - cud * cuv) / det;
            const Eigen::Vector3d plane(a * K.fx, b * K.fy, (sd - a * su - b * sv) / n);
            const double size = plane.norm();
            if (!(size > 1e-6))
                continue;
            out.normal(y, x) = cv::Vec3f(static_cast<float>(-plane.x() / size), static_cast<float>(-plane.y() / size),
                                         static_cast<float>(-plane.z() / size));
            out.residual_px(y, x) = static_cast<float>(std::sqrt(std::max(cdd - a * cud - b * cvd, 0.0) / n));
        }
    });
    return out;
}

/// The way the ground faces: the commonest normal among the well-fitted planes within `cfg.up_search_deg` of `up`,
/// each way counting for less the farther from `up` it lies, and the mean of those within `cfg.up_gather_deg` of it.
/// Zero where too little of the picture faces that way.
Eigen::Vector3d ground_normal(const Surfaces& surface, const Eigen::Vector3d& up, const StillWaterConfig& cfg)
{
    const int bins = 2 * static_cast<int>(std::ceil(cfg.up_search_deg / kUpBinDeg)) + 1, middle = bins / 2;
    const Eigen::Vector3d right = up.unitOrthogonal(), forward = up.cross(right);
    const double least_cosine = std::cos(cfg.up_search_deg / kDegrees);
    const auto facing = [&](int y, int x, Eigen::Vector3d& normal) {
        const cv::Vec3f& n = surface.normal(y, x);
        if (!(surface.residual_px(y, x) < cfg.ground_residual_px))
            return false;
        normal = Eigen::Vector3d(n[0], n[1], n[2]);
        return normal.dot(up) > least_cosine;
    };
    cv::Mat1f seen(bins, bins, 0.0f);
    Eigen::Vector3d normal;
    for (int y = 0; y < surface.normal.rows; y += kUpStride)
        for (int x = 0; x < surface.normal.cols; x += kUpStride)
        {
            if (!facing(y, x, normal))
                continue;
            const double along = normal.dot(up);
            const int a = middle + static_cast<int>(std::lround(std::atan2(normal.dot(right), along) * kDegrees / kUpBinDeg));
            const int b = middle + static_cast<int>(std::lround(std::atan2(normal.dot(forward), along) * kDegrees / kUpBinDeg));
            if (a >= 0 && a < bins && b >= 0 && b < bins)
                seen(a, b) += 1.0f;
        }
    cv::Mat1f gathered;
    cv::blur(seen, gathered, cv::Size(3, 3), cv::Point(-1, -1), cv::BORDER_CONSTANT);
    for (int a = 0; a < bins; ++a)
        for (int b = 0; b < bins; ++b)
        {
            const double away = std::hypot(a - middle, b - middle) * kUpBinDeg / cfg.up_half_deg;
            gathered(a, b) *= static_cast<float>(std::exp2(-away * away));
        }
    cv::Point most;
    cv::minMaxLoc(gathered, nullptr, nullptr, nullptr, &most);
    Eigen::Vector3d found = (up + std::tan((most.y - middle) * kUpBinDeg / kDegrees) * right
                             + std::tan((most.x - middle) * kUpBinDeg / kDegrees) * forward).normalized();
    const double gather_cosine = std::cos(cfg.up_gather_deg / kDegrees);
    long facing_it = 0;
    for (int round = 0; round < kUpRounds; ++round)
    {
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        facing_it = 0;
        for (int y = 0; y < surface.normal.rows; y += kUpStride)
            for (int x = 0; x < surface.normal.cols; x += kUpStride)
                if (facing(y, x, normal) && normal.dot(found) > gather_cosine)
                {
                    sum += normal;
                    ++facing_it;
                }
        if (facing_it == 0)
            return Eigen::Vector3d::Zero();
        found = sum.normalized();
    }
    const double pixels = static_cast<double>(surface.normal.rows) * surface.normal.cols / (kUpStride * kUpStride);
    return static_cast<double>(facing_it) >= cfg.up_least_share * pixels ? found : Eigen::Vector3d::Zero();
}

/// Disparity as a plane over the picture: a u + b v + c.
struct DisparityPlane {
    double a = 0, b = 0, c = 0;

    double at(const cv::Point& p) const { return a * p.x + b * p.y + c; }

    Eigen::Vector3d normal(const Intrinsics& K) const
    {
        const Eigen::Vector3d plane(a * K.fx, b * K.fy, a * K.cx + b * K.cy + c);
        return -plane.normalized();
    }
};

/// The plane through the disparity `d` holds at `at`, pixels of a picture one in `step` of the whole each way; the
/// plane is over the whole picture.
DisparityPlane fitted(const std::vector<cv::Point>& at, const cv::Mat1f& d, int step)
{
    Eigen::Vector2d middle = Eigen::Vector2d::Zero();
    for (const cv::Point& p: at)
        middle += Eigen::Vector2d(p.x * step, p.y * step);
    middle /= static_cast<double>(at.size());
    Eigen::Matrix3d normal = Eigen::Matrix3d::Zero();
    Eigen::Vector3d right = Eigen::Vector3d::Zero();
    for (const cv::Point& p: at)
    {
        const Eigen::Vector3d row(p.x * step - middle.x(), p.y * step - middle.y(), 1.0);
        normal += row * row.transpose();
        right += row * static_cast<double>(d(p));
    }
    const Eigen::Vector3d found = normal.ldlt().solve(right);
    return DisparityPlane{found.x(), found.y(), found.z() - found.x() * middle.x() - found.y() * middle.y()};
}

/// The plane facing `normal` through the disparity `d` holds at `at`, at the median of their distances along it;
/// no plane where none of them lies before it.
DisparityPlane levelled(const std::vector<cv::Point>& at, const cv::Mat1f& d, int step, const Eigen::Vector3d& normal,
                        const Intrinsics& K)
{
    std::vector<float> nearness;
    for (const cv::Point& p: at)
    {
        const double facing = -(normal.x() * (p.x * step - static_cast<double>(K.cx)) / K.fx
                                + normal.y() * (p.y * step - static_cast<double>(K.cy)) / K.fy + normal.z());
        if (facing > 1e-6)
            nearness.push_back(static_cast<float>(d(p) / facing));
    }
    if (nearness.empty())
        return DisparityPlane{};
    const Eigen::Vector3d plane = -median(nearness) * normal;
    const double a = plane.x() / K.fx, b = plane.y() / K.fy;
    return DisparityPlane{a, b, plane.z() - a * K.cx - b * K.cy};
}

/// Those of `at` whose disparity lies within `residual_px` of the plane.
std::vector<cv::Point> near_plane(const std::vector<cv::Point>& at, const cv::Mat1f& d, int step, const DisparityPlane& plane,
                                  float residual_px)
{
    std::vector<cv::Point> kept;
    for (const cv::Point& p: at)
        if (std::abs(plane.at(cv::Point(p.x * step, p.y * step)) - d(p)) < residual_px)
            kept.push_back(p);
    return kept;
}

/// The ground within a ring `side` wide about one part of the water.
std::vector<cv::Point> rim(const cv::Mat1i& label, const cv::Mat& stats, int part, int side, const cv::Mat1b& water,
                           const cv::Mat1b& ground)
{
    const cv::Rect box = grown_box(stats, part, side / 2 + 1, label.size());
    cv::Mat1b about;
    cv::dilate(cv::Mat1b(label(box) == part), about, ellipse(side));
    std::vector<cv::Point> points;
    for (int y = 0; y < box.height; ++y)
        for (int x = 0; x < box.width; ++x)
        {
            const cv::Point p(box.x + x, box.y + y);
            if (about(y, x) && !water(p) && ground(p))
                points.push_back(p);
        }
    return points;
}

} // namespace

StillWater::StillWater(const StillWaterConfig& cfg): cfg_(cfg) {}

Eigen::Vector3d StillWater::level_for(const Eigen::Vector3d& own, double weight)
{
    level_idle_ = 0;
    if (level_weight_ > 0.0 && degrees_between(own, level_) > cfg_.level_agree_deg)
    {
        if (level_weight_ >= cfg_.level_settled && ++level_disagreed_ < cfg_.level_reset_after)
            return level_;
        level_weight_ = 0.0;
    }
    level_disagreed_ = 0;
    const double before = std::min(level_weight_, cfg_.level_memory - weight);
    level_ = (before * level_ + weight * own).normalized();
    level_weight_ = before + weight;
    return level_;
}

StillWaterFound StillWater::fill(const std::uint8_t* left, int width, int height, const Intrinsics& K, float fb,
                                 const Eigen::Matrix3f& map_from_camera, float* disparity, std::uint8_t* water)
{
    const StillWaterConfig& cfg = cfg_;
    StillWaterFound found;
    if (++level_idle_ > cfg.level_forget_after)
        level_weight_ = 0.0;
    if (water)
        std::fill(water, water + static_cast<std::size_t>(width) * height, std::uint8_t(0));
    const cv::Mat1b whole_picture(height, width, const_cast<std::uint8_t*>(left));
    cv::Mat1f whole(height, width, disparity);

    const int step = cfg.working_width_px > 0 ? std::max(1, width / cfg.working_width_px) : 1;
    const int w = width / step, h = height / step;
    const double scale = w / kFittedWidth;
    const auto odd = [&](int px) { return std::max(3, 2 * static_cast<int>(std::lround((px * scale - 1.0) / 2.0)) + 1); };
    const auto area = [&](int px) { return std::max(1, static_cast<int>(std::lround(px * scale * scale))); };
    cv::Mat1b picture = whole_picture;
    cv::Mat1f d = whole;
    if (step > 1)
    {
        cv::resize(whole_picture(cv::Rect(0, 0, w * step, h * step)), picture, cv::Size(w, h), 0, 0, cv::INTER_AREA);
        d.create(h, w);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                d(y, x) = whole(y * step, x * step);
    }

    const Surfaces surface = surfaces(d, K, step, std::max(kLeastPlaneWindow, odd(cfg.plane_window)), moments_);
    const Eigen::Matrix3d in_map = map_from_camera.cast<double>();
    const Eigen::Vector3d upward = ground_normal(surface, in_map.row(2).transpose().normalized(), cfg);
    if (upward.isZero())
        return found;
    found.up = upward.cast<float>();

    cv::Mat1b level(h, w), below(h, w);
    cv::Mat1f across(h, w), tilt_deg(h, w);
    each_row(h, [&](int y) {
        for (int x = 0; x < w; ++x)
        {
            const cv::Vec3f& facing = surface.normal(y, x);
            tilt_deg(y, x) = kNaN;
            if (std::isfinite(facing[0]))
                tilt_deg(y, x) = static_cast<float>(degrees_between(Eigen::Vector3d(facing[0], facing[1], facing[2]), upward));
            const Eigen::Vector3d ray((x * step - static_cast<double>(K.cx)) / K.fx,
                                      (y * step - static_cast<double>(K.cy)) / K.fy, 1.0);
            below(y, x) = -ray.dot(upward) > cfg.below_horizon ? 255 : 0;
            level(y, x) = tilt_deg(y, x) < cfg.ground_cone_deg && surface.residual_px(y, x) < cfg.ground_residual_px ? 255 : 0;
            across(y, x) = 0.0f;
            if (!(d(y, x) > 0))
                continue;
            const Eigen::Vector3d point = ray * (static_cast<double>(fb) / d(y, x));
            const double rise = point.dot(upward);
            across(y, x) = static_cast<float>(fb / std::sqrt(std::max(point.squaredNorm() - rise * rise, 1e-6)));
        }
    });

    cv::Mat1b ground;
    cv::erode(level, ground, rectangle(3, 3));
    drop_small(ground, area(cfg.ground_patch_px), 4);
    if (cv::countNonZero(ground) == 0)
        return found;

    cv::Mat1f steady;
    cv::medianBlur(across, steady, std::min(odd(kSteadyWindow), kSteadyWindow));
    cv::Mat1f above(h, w, 0.0f);
    for (int y = 1; y < h; ++y)
        for (int x = 0; x < w; ++x)
            above(y, x) = std::max(above(y - 1, x), ground(y - 1, x) ? steady(y - 1, x) : 0.0f);
    cv::Mat1f wide;
    cv::dilate(above, wide, rectangle(odd(cfg.reach_px), 1));
    cv::erode(wide, wide, rectangle(odd(cfg.reach_trim_px), 1));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            wide(y, x) = std::max(wide(y, x), above(y, x));

    cv::Mat1b marks(h, w, std::uint8_t(0)), behind(h, w, std::uint8_t(0));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            if (!(d(y, x) > 0) || !below(y, x))
                continue;
            const bool ground_by_normal = tilt_deg(y, x) < cfg.ground_cone_deg;
            marks(y, x) = above(y, x) - across(y, x) > cfg.behind_px && !ground_by_normal ? 255 : 0;
            behind(y, x) = wide(y, x) - across(y, x) > cfg.behind_px ? 255 : 0;
        }
    cv::morphologyEx(marks, marks, cv::MORPH_OPEN, rectangle(odd(cfg.mark_opening), odd(cfg.mark_opening)));

    cv::Mat1f grey, blurred, dx, dy, edges, texture;
    picture.convertTo(grey, CV_32F);
    cv::GaussianBlur(grey, blurred, cv::Size(0, 0), std::max(kTextureBlurSigma * scale, 0.5));
    cv::Sobel(blurred, dx, CV_32F, 1, 0);
    cv::Sobel(blurred, dy, CV_32F, 0, 1);
    cv::magnitude(dx, dy, edges);
    cv::blur(edges, texture, cv::Size(odd(kTextureWindow), odd(kTextureWindow)));
    std::vector<float> ground_texture = values_under(texture, ground);
    const double rough = static_cast<int>(ground_texture.size()) > area(kLeastGroundForTexture) ? median(ground_texture)
                                                                                                 : cfg.texture_without_ground;
    const cv::Mat1b smooth = texture < cfg.smooth_share * rough;
    cv::Mat1b beside_smooth;
    cv::dilate(smooth, beside_smooth, ellipse(std::max(kLeastEdgeBand, odd(cfg.edge_band_px))));

    int first_seen_column = 0;
    for (int x = 0; x < w; ++x)
    {
        int matched = 0;
        for (int y = 0; y < h; ++y)
            matched += d(y, x) > 0;
        if (matched > kLeastColumnMatched * h)
        {
            first_seen_column = x;
            break;
        }
    }

    cv::Mat1b blank(h, w, std::uint8_t(0)), candidate(h, w, std::uint8_t(0));
    for (int y = 0; y < h; ++y)
        for (int x = first_seen_column; x < w; ++x)
        {
            if (!below(y, x))
                continue;
            const bool without_depth = !(d(y, x) > 0);
            blank(y, x) = without_depth && smooth(y, x) && above(y, x) > 0 ? 255 : 0;
            candidate(y, x) = (without_depth && beside_smooth(y, x) && wide(y, x) > 0) || behind(y, x) ? 255 : 0;
        }

    cv::Mat1i label;
    cv::Mat stats, centroids;
    int parts = cv::connectedComponents(candidate, label, 8, CV_32S);
    std::vector<int> marked(static_cast<std::size_t>(parts), 0);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (marks(y, x))
                ++marked[static_cast<std::size_t>(label(y, x))];
    cv::Mat1b region(h, w, std::uint8_t(0));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (candidate(y, x) && marked[static_cast<std::size_t>(label(y, x))] >= area(cfg.least_marks_px))
                region(y, x) = 255;

    const int ring_side = odd(cfg.rim_ring);
    const cv::Mat1b unmarked = blank & ~region;
    parts = cv::connectedComponentsWithStats(unmarked, label, stats, centroids, 8, CV_32S);
    for (int part = 1; part < parts; ++part)
    {
        if (stats.at<int>(part, cv::CC_STAT_AREA) < area(cfg.sky_patch_px))
            continue;
        const cv::Rect box = grown_box(stats, part, ring_side / 2 + 5, label.size());
        const cv::Mat1b patch = label(box) == part;
        cv::Mat1b ring;
        cv::dilate(patch, ring, ellipse(ring_side));
        ring &= ~patch;
        const cv::Mat1b ring_ground = ring & ground(box);
        const int ring_px = cv::countNonZero(ring);
        if (ring_px == 0 || cv::countNonZero(ring_ground) < cfg.sky_ring_ground * ring_px)
            continue;
        std::vector<float> inside = values_under(cv::Mat1b(picture(box)), patch);
        std::vector<float> about = values_under(cv::Mat1b(picture(box)), ring_ground);
        if (median(inside) < cfg.sky_brighter * median(about))
            continue;
        region(box) |= patch;
    }

    cv::morphologyEx(region, region, cv::MORPH_CLOSE, ellipse(odd(cfg.closing)));
    const cv::Mat1b outside = ~region;
    parts = cv::connectedComponentsWithStats(outside, label, stats, centroids, 4, CV_32S);
    std::vector<char> island(static_cast<std::size_t>(parts), 0);
    for (int part = 1; part < parts; ++part)
        island[static_cast<std::size_t>(part)] = stats.at<int>(part, cv::CC_STAT_AREA) < area(cfg.island_px);
    for (int x = 0; x < w; ++x)
        island[static_cast<std::size_t>(label(0, x))] = island[static_cast<std::size_t>(label(h - 1, x))] = 0;
    for (int y = 0; y < h; ++y)
        island[static_cast<std::size_t>(label(y, 0))] = island[static_cast<std::size_t>(label(y, w - 1))] = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (outside(y, x) && island[static_cast<std::size_t>(label(y, x))])
                region(y, x) = 255;

    parts = cv::connectedComponentsWithStats(region, label, stats, centroids, 8, CV_32S);
    found.regions = parts - 1;
    const float unmatched_margin = 0.5f * cfg.plane_window;
    for (int part = 1; part < parts; ++part)
    {
        std::vector<cv::Point> edge = rim(label, stats, part, ring_side, region, ground);
        if (static_cast<int>(edge.size()) < area(cfg.rim_least_px))
            edge = rim(label, stats, part, odd(cfg.rim_ring_wide), region, ground);
        bool planed = static_cast<int>(edge.size()) >= area(cfg.rim_least_px);
        DisparityPlane plane;
        if (planed)
        {
            plane = fitted(edge, d, step);
            const std::vector<cv::Point> kept = near_plane(edge, d, step, plane, cfg.rim_residual_px);
            if (static_cast<int>(kept.size()) >= area(cfg.rim_least_kept_px))
                plane = fitted(kept, d, step);
            planed = degrees_between(plane.normal(K), upward) < cfg.ground_cone_deg;
        }
        if (planed)
        {
            const double weight = std::min(1.0, static_cast<double>(edge.size()) / area(cfg.level_full_rim_px));
            const Eigen::Vector3d level = in_map.transpose() * level_for(in_map * plane.normal(K), weight);
            plane = levelled(edge, d, step, level, K);
            const std::vector<cv::Point> kept = near_plane(edge, d, step, plane, cfg.rim_residual_px);
            if (static_cast<int>(kept.size()) >= area(cfg.rim_least_kept_px))
                plane = levelled(kept, d, step, level, K);
            planed = degrees_between(level, upward) < cfg.ground_cone_deg;
        }
        const cv::Rect box = grown_box(stats, part, 0, label.size());
        for (int y = box.y * step; y < (box.y + box.height) * step; ++y)
            for (int x = box.x * step; x < (box.x + box.width) * step; ++x)
            {
                if (label(y / step, x / step) != part)
                    continue;
                const float level_here = planed ? static_cast<float>(plane.at(cv::Point(x, y))) : 0.0f;
                const bool unseen_by_the_right_eye = static_cast<float>(x) < level_here + unmatched_margin;
                float& here = whole(y, x);
                if (!(here > 0) && unseen_by_the_right_eye)
                    continue;
                if (water)
                    water[static_cast<std::size_t>(y) * width + x] = 255;
                if (!(level_here > 0))
                {
                    here = kNaN;
                    ++found.dropped_px;
                }
                else if (!(here - level_here > cfg.rim_residual_px))
                {
                    here = level_here;
                    ++found.filled_px;
                }
            }
    }
    return found;
}

} // namespace dense_mapping
