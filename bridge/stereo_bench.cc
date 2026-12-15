// The stereo matcher timed on the frames of a recorded stereo stream (StereoStream.h), three ways:
// the whole range searched at full size (full), coarse to fine with one halving and a fovea
// (fovea), coarse to fine with two halvings, a column down the pyramid (column), and the fovea's
// cover from two halvings, the middle size searched whole (fovea2).
//
//   stereo_bench stream.bin [name=value ...]
//
// pair=<name> picks the pair (stereo_far), every=<n> takes one frame in n of it (10), frames=<n>
// at most that many (40), backend=sycl|cpu where it is matched (sycl, the CPU where there is no
// GPU), fovea=<part> the part of each side searched at full size (0.5), min-depth and max-depth
// the range in metres (0.2, 8), census-slack the census's slack (3, a rendered picture's; 0 for a
// camera's), paths=5|8 and refine=0|1 the matcher's (8, 1), denoise=<lambda> the pictures smoothed
// before they are matched (0, not; -1, by the grain measured in them; StereoConfig::denoise).
//
// A line of JSON a way: the milliseconds a match (the first, which builds the kernels, left out),
// the share of the picture with a disparity, and the share of the pixels both it and `full` have
// a disparity at where the two are within a pixel, over the picture and over the fovea alone. And
// each stage's mean milliseconds (StereoTimes). With ORB_SLAM3_STEREO_PROFILE in the environment
// the GPU backend also waits for and times each of its own stages, and prints their sums.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "StereoDepth.h"
#include "StereoStream.h"

namespace {

struct Pair {
    int width = 0, height = 0;
    float fb = 0;
    std::vector<std::uint8_t> left, right;
};

std::vector<Pair> ReadPairs(const std::string& path, const std::string& name, int every, std::size_t most)
{
    std::vector<Pair> pairs;
    std::ifstream in(path, std::ios::binary);
    std::vector<std::uint8_t> header(bridge::kHeaderBytes);
    int seen = 0;
    while (pairs.size() < most && in.read(reinterpret_cast<char*>(header.data()), bridge::kPrefixBytes))
    {
        if (bridge::IsImu(header.data()))
        {
            in.seekg(static_cast<std::streamoff>(bridge::Read<std::uint32_t>(header.data(), 8)) * bridge::kImuSampleBytes, std::ios::cur);
            continue;
        }
        bridge::PairHeader h;
        if (!in.read(reinterpret_cast<char*>(header.data() + bridge::kPrefixBytes), bridge::kHeaderBytes - bridge::kPrefixBytes))
            break;
        if (bridge::IsDepth(header.data()))
        {
            in.seekg(static_cast<std::streamoff>(bridge::Read<std::uint32_t>(header.data(), 116)), std::ios::cur);
            continue;
        }
        if (!bridge::ParseHeader(header.data(), h))
            break;
        if (h.name != name || seen++ % every != 0)
        {
            in.seekg(2 * static_cast<std::streamoff>(h.eye_bytes), std::ios::cur);
            continue;
        }
        Pair p;
        p.width = static_cast<int>(h.width);
        p.height = static_cast<int>(h.height);
        p.fb = h.focal_px * h.baseline_m;
        p.left.resize(h.eye_bytes);
        p.right.resize(h.eye_bytes);
        if (!in.read(reinterpret_cast<char*>(p.left.data()), h.eye_bytes) || !in.read(reinterpret_cast<char*>(p.right.data()), h.eye_bytes))
            break;
        pairs.push_back(std::move(p));
    }
    return pairs;
}

double Quantile(std::vector<double> values, double q)
{
    if (values.empty())
        return 0.0;
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(q * static_cast<double>(values.size() - 1) + 0.5)];
}

struct Way {
    std::string name;
    dense_mapping::StereoConfig cfg;
};

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cerr << "usage: stereo_bench stream.bin [name=value ...]\n";
        return 2;
    }
    std::string pair = "stereo_far", backend = "sycl";
    int every = 10, frames = 40, slack = 3, paths = 8;
    float fovea = 0.5f, nearest = 0.2f, farthest = 8.0f, denoise = 0.0f;
    bool refine = true;
    for (int i = 2; i < argc; ++i)
    {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        const std::string name = a.substr(0, eq), value = eq == std::string::npos ? "" : a.substr(eq + 1);
        if (name == "pair") pair = value;
        else if (name == "backend") backend = value;
        else if (name == "every") every = std::max(std::atoi(value.c_str()), 1);
        else if (name == "frames") frames = std::max(std::atoi(value.c_str()), 2);
        else if (name == "fovea") fovea = std::strtof(value.c_str(), nullptr);
        else if (name == "min-depth") nearest = std::strtof(value.c_str(), nullptr);
        else if (name == "max-depth") farthest = std::strtof(value.c_str(), nullptr);
        else if (name == "census-slack") slack = std::atoi(value.c_str());
        else if (name == "denoise") denoise = std::strtof(value.c_str(), nullptr);
        else if (name == "paths") paths = std::atoi(value.c_str());
        else if (name == "refine") refine = std::atoi(value.c_str()) != 0;
        else
        {
            std::cerr << "unknown setting " << name << "\n";
            return 2;
        }
    }
    const std::vector<Pair> pairs = ReadPairs(argv[1], pair, every, static_cast<std::size_t>(frames));
    if (pairs.size() < 2)
    {
        std::cerr << "fewer than two frames of " << pair << " in " << argv[1] << "\n";
        return 1;
    }
    dense_mapping::StereoConfig base;
    base.eight_paths = paths == 8;
    base.census_slack = slack;
    base.refine = refine;
    base.denoise = denoise;
    std::vector<Way> ways(4, Way{"full", base});
    ways[1].name = "fovea";
    ways[1].cfg.coarse_to_fine = true;
    ways[1].cfg.pyramid = 1;
    ways[1].cfg.fovea = fovea;
    ways[3] = ways[1];
    ways[3].name = "fovea2";
    ways[3].cfg.pyramid = 2;
    ways[3].cfg.fovea_at_full_size_only = true;
    ways[2].name = "column";
    ways[2].cfg.coarse_to_fine = true;
    ways[2].cfg.pyramid = 2;
    ways[2].cfg.fovea = fovea;
    const int width = pairs[0].width, height = pairs[0].height;
    std::vector<std::vector<float>> reference(pairs.size());
    for (const Way& way: ways)
    {
        std::unique_ptr<dense_mapping::StereoBackend> device;
        if (backend == "sycl")
            device = dense_mapping::make_sycl_stereo_backend();
        const std::string where = device ? device->name() : "cpu";
        dense_mapping::StereoMatcher matcher(width, height, pairs[0].fb, nearest, farthest, way.cfg, std::move(device));
        std::vector<double> ms;
        dense_mapping::StereoTimes spent;
        double valid = 0, agreed = 0, both = 0, agreed_fovea = 0, both_fovea = 0;
        dense_mapping::StereoWindow window;
        for (std::size_t i = 0; i < pairs.size(); ++i)
        {
            const auto began = std::chrono::steady_clock::now();
            const std::vector<float>& disparity = matcher.disparity(pairs[i].left.data(), pairs[i].right.data());
            if (i > 0)
            {
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
                const dense_mapping::StereoTimes& t = matcher.times();
                spent.pyramid += t.pyramid;
                spent.coarse += t.coarse;
                spent.windows += t.windows;
                spent.windowed += t.windowed;
                spent.specks += t.specks;
                spent.flow_starts += t.flow_starts;
                spent.flow += t.flow;
                spent.agreed += t.agreed;
                spent.device += t.device;
            }
            if (way.name == "full")
                reference[i] = disparity;
            else
                window = matcher.fovea();
            const std::vector<float>& full = reference[i];
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x)
                {
                    const std::size_t at = static_cast<std::size_t>(y) * width + x;
                    const bool has = std::isfinite(disparity[at]);
                    valid += has;
                    if (!has || !std::isfinite(full[at]))
                        continue;
                    const bool near = std::abs(disparity[at] - full[at]) <= 1.0f;
                    const bool inside = x >= window.x && x < window.x + window.width && y >= window.y && y < window.y + window.height;
                    both += 1;
                    agreed += near;
                    both_fovea += inside;
                    agreed_fovea += inside && near;
                }
        }
        const double pixels = static_cast<double>(pairs.size()) * width * height;
        const double n = static_cast<double>(ms.size());
        double mean = 0;
        for (const double m: ms)
            mean += m / static_cast<double>(ms.size());
        std::cout << "{\"way\": \"" << way.name << "\", \"backend\": \"" << where << "\", \"pair\": \"" << pair << "\", \"width\": " << width
                  << ", \"height\": " << height << ", \"levels\": " << matcher.levels() << ", \"halvings\": " << matcher.halvings()
                  << ", \"frames\": " << pairs.size() << ", \"ms_mean\": " << mean << ", \"ms_median\": " << Quantile(ms, 0.5)
                  << ", \"ms_p95\": " << Quantile(ms, 0.95) << ", \"valid\": " << valid / pixels << ", \"agrees\": "
                  << (both > 0 ? agreed / both : 0.0) << ", \"agrees_in_fovea\": " << (both_fovea > 0 ? agreed_fovea / both_fovea : 0.0)
                  << ", \"grain\": " << matcher.grain() << ", \"denoise\": " << matcher.denoised()
                  << ", \"stages_ms\": {\"pyramid\": " << spent.pyramid / n << ", \"coarse\": " << spent.coarse / n << ", \"windows\": "
                  << spent.windows / n << ", \"windowed\": " << spent.windowed / n << ", \"specks\": " << spent.specks / n
                  << ", \"flow_starts\": " << spent.flow_starts / n << ", \"flow\": " << spent.flow / n << ", \"agreed\": "
                  << spent.agreed / n << ", \"device\": " << spent.device / n << "}}" << std::endl;
    }
    return 0;
}
