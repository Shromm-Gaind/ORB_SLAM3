// The stereo matcher held against the truth of a pair the simulator recorded (its `stereo:
// record_dir` with `disparity: modelled`): each frame's two pictures matched, and the disparity
// compared with the true one, by the true depth.
//
//   stereo_truth <the pair's directory> [name=value ...]
//
// every=<n> takes one frame in n (1), frames=<n> at most that many (200), backend=sycl|cpu (sycl,
// the CPU where there is no GPU), min-depth and max-depth the range matched in metres (3, 60),
// census-slack, paths=5|8 and refine=0|1 the matcher's (3, 8, 1), coarse=0|1 coarse to fine (0),
// pyramid and fovea with it (1, 0.5), middle=<part> the part of each side of the picture, about
// its centre, that is compared (1, all of it).
//
// A line of JSON a band of true depth: the pixels the truth has there, the share of them matched,
// the matched ones' disparity error (its median, and the size 68 % and 95 % of them are under, in
// pixels), the share more than a pixel out, the depth error 68 % are under, and the same of the
// height of what is seen: the depth error times how far below or above the eye's axis the pixel
// looks, which is what a ground map takes from it.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "StereoDepth.h"

namespace {

double Number(const std::string& json, const std::string& key, double otherwise)
{
    const std::size_t at = json.find("\"" + key + "\":");
    return at == std::string::npos ? otherwise : std::strtod(json.c_str() + at + key.size() + 3, nullptr);
}

std::vector<std::uint8_t> Grey(const cv::Mat& picture)
{
    cv::Mat bgr = picture;
    if (picture.channels() == 4)
        cv::cvtColor(picture, bgr, cv::COLOR_BGRA2BGR);
    std::vector<std::uint8_t> grey(static_cast<std::size_t>(bgr.rows) * bgr.cols);
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x)
        {
            if (bgr.channels() == 1)
            {
                grey[static_cast<std::size_t>(y) * bgr.cols + x] = bgr.at<std::uint8_t>(y, x);
                continue;
            }
            const cv::Vec3b& p = bgr.at<cv::Vec3b>(y, x);
            grey[static_cast<std::size_t>(y) * bgr.cols + x] = static_cast<std::uint8_t>((77 * p[2] + 150 * p[1] + 29 * p[0]) >> 8);
        }
    return grey;
}

double Under(std::vector<float>& values, double share)
{
    if (values.empty())
        return NAN;
    const std::size_t at = std::min(values.size() - 1, static_cast<std::size_t>(share * static_cast<double>(values.size())));
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(at), values.end());
    return values[at];
}

struct Band {
    float nearest, farthest;
    std::size_t truth = 0, bad = 0;
    std::vector<float> disparity, depth, height;
};

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cerr << "usage: stereo_truth <the pair's directory> [name=value ...]\n";
        return 2;
    }
    const std::string dir = argv[1];
    std::string backend = "sycl";
    int every = 1, frames = 200, slack = 3, paths = 8, pyramid = 1;
    float nearest = 3.0f, farthest = 60.0f, fovea = 0.5f, middle = 1.0f;
    bool refine = true, coarse = false;
    for (int i = 2; i < argc; ++i)
    {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        const std::string name = a.substr(0, eq), value = eq == std::string::npos ? "" : a.substr(eq + 1);
        if (name == "backend") backend = value;
        else if (name == "every") every = std::max(std::atoi(value.c_str()), 1);
        else if (name == "frames") frames = std::max(std::atoi(value.c_str()), 1);
        else if (name == "min-depth") nearest = std::strtof(value.c_str(), nullptr);
        else if (name == "max-depth") farthest = std::strtof(value.c_str(), nullptr);
        else if (name == "census-slack") slack = std::atoi(value.c_str());
        else if (name == "paths") paths = std::atoi(value.c_str());
        else if (name == "refine") refine = std::atoi(value.c_str()) != 0;
        else if (name == "coarse") coarse = std::atoi(value.c_str()) != 0;
        else if (name == "pyramid") pyramid = std::atoi(value.c_str());
        else if (name == "fovea") fovea = std::strtof(value.c_str(), nullptr);
        else if (name == "middle") middle = std::strtof(value.c_str(), nullptr);
        else
        {
            std::cerr << "unknown setting " << name << "\n";
            return 2;
        }
    }
    std::ifstream file(dir + "/calibration.json");
    std::stringstream text;
    text << file.rdbuf();
    const std::string calibration = text.str();
    const int width = static_cast<int>(Number(calibration, "width_px", 0)), height = static_cast<int>(Number(calibration, "height_px", 0));
    const float focal = static_cast<float>(Number(calibration, "fx_px", 0)), baseline = static_cast<float>(Number(calibration, "baseline_m", 0));
    const bool upright = std::abs(std::fmod(Number(calibration, "roll_deg", 0), 180.0)) == 90.0;
    if (width <= 0 || height <= 0 || focal <= 0 || baseline <= 0)
    {
        std::cerr << "no calibration.json with a size, fx_px and baseline_m in " << dir << "\n";
        return 1;
    }
    dense_mapping::StereoConfig cfg;
    cfg.eight_paths = paths == 8;
    cfg.census_slack = slack;
    cfg.refine = refine;
    cfg.coarse_to_fine = coarse;
    cfg.pyramid = pyramid;
    cfg.fovea = fovea;
    std::unique_ptr<dense_mapping::StereoBackend> device;
    if (backend == "sycl")
        device = dense_mapping::make_sycl_stereo_backend();
    dense_mapping::StereoMatcher matcher(width, height, focal * baseline, nearest, farthest, cfg, std::move(device));
    std::vector<Band> bands;
    for (const float edge: {3.0f, 5.0f, 7.5f, 10.0f, 12.5f, 15.0f, 20.0f, 25.0f, 30.0f, 40.0f})
        if (edge >= nearest && edge < farthest)
            bands.push_back(Band{edge, 0});
    for (std::size_t i = 0; i < bands.size(); ++i)
        bands[i].farthest = i + 1 < bands.size() ? bands[i + 1].nearest : farthest;
    const int left_edge = static_cast<int>(0.5f * (1.0f - middle) * static_cast<float>(width)), top_edge = static_cast<int>(0.5f * (1.0f - middle) * static_cast<float>(height));
    int matched_frames = 0;
    for (int frame = 0; matched_frames < frames; frame += every)
    {
        char stem[16];
        std::snprintf(stem, sizeof stem, "%06d", frame);
        const std::string base = dir + "/" + stem;
        const cv::Mat left = cv::imread(base + "_left.tiff", cv::IMREAD_UNCHANGED), right = cv::imread(base + "_right.tiff", cv::IMREAD_UNCHANGED);
        const cv::Mat truth = cv::imread(base + "_disparity.tiff", cv::IMREAD_UNCHANGED);
        if (left.empty() || right.empty() || truth.empty())
            break;
        if (left.cols != width || left.rows != height || truth.type() != CV_32FC1)
        {
            std::cerr << base << ": not the calibration's size, or its disparity is not 32-bit float\n";
            return 1;
        }
        const std::vector<std::uint8_t> l = Grey(left), r = Grey(right);
        const std::vector<float>& found = matcher.disparity(l.data(), r.data());
        ++matched_frames;
        for (int y = top_edge; y < height - top_edge; ++y)
            for (int x = left_edge; x < width - left_edge; ++x)
            {
                const float t = truth.at<float>(y, x);
                if (!(t > 0))
                    continue;
                const float z = focal * baseline / t;
                for (Band& band: bands)
                {
                    if (z < band.nearest || z >= band.farthest)
                        continue;
                    ++band.truth;
                    const float d = found[static_cast<std::size_t>(y) * width + x];
                    if (!(d > 0))
                        break;
                    const float off = std::abs(d - t), depth_off = std::abs(focal * baseline / d - z);
                    const float aside = std::abs(upright ? static_cast<float>(x) + 0.5f - 0.5f * static_cast<float>(width) : static_cast<float>(y) + 0.5f - 0.5f * static_cast<float>(height)) / focal;
                    band.bad += off > 1.0f;
                    band.disparity.push_back(off);
                    band.depth.push_back(depth_off);
                    band.height.push_back(depth_off * aside);
                    break;
                }
            }
    }
    if (matched_frames == 0)
    {
        std::cerr << "no frames (000000_left.tiff, _right.tiff, _disparity.tiff) in " << dir << "\n";
        return 1;
    }
    std::cout << "{\"pair\":\"" << dir << "\",\"frames\":" << matched_frames << ",\"width\":" << width << ",\"height\":" << height << ",\"focal_px\":" << focal
              << ",\"baseline_m\":" << baseline << ",\"levels\":" << matcher.levels() << ",\"backend\":\"" << matcher.backend() << "\"}\n";
    for (Band& band: bands)
    {
        const double matched = static_cast<double>(band.disparity.size());
        std::cout << "{\"from_m\":" << band.nearest << ",\"to_m\":" << band.farthest << ",\"pixels\":" << band.truth << ",\"matched\":"
                  << (band.truth ? matched / static_cast<double>(band.truth) : 0.0) << ",\"disparity_median_px\":" << Under(band.disparity, 0.5)
                  << ",\"disparity_68_px\":" << Under(band.disparity, 0.68) << ",\"disparity_95_px\":" << Under(band.disparity, 0.95)
                  << ",\"over_a_pixel\":" << (matched > 0 ? static_cast<double>(band.bad) / matched : 0.0) << ",\"depth_68_m\":" << Under(band.depth, 0.68)
                  << ",\"height_68_m\":" << Under(band.height, 0.68) << ",\"height_95_m\":" << Under(band.height, 0.95) << "}\n";
    }
    return 0;
}
