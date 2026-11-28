// The occupancy grid built again from a bridge's scans.bin, and its voxels at each window that
// bridge counted (counts.bin), written in counts.bin's layout with each voxel's state before its
// counts: what a change to the grid's evidence makes of a drive already driven.
//
//   occupancy_replay scans.bin counts.bin out.bin [min-hits] [name=value ...]

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "OccupancyGrid.h"

namespace {

struct Window {
    std::uint32_t epoch = 0, side = 0, levels = 0;
    float origin[3] = {0, 0, 0};
    float level = 0;
};

std::map<std::uint64_t, Window> ReadWindows(const std::string& path)
{
    std::map<std::uint64_t, Window> windows;
    std::ifstream in(path, std::ios::binary);
    std::uint64_t stamp;
    while (in.read(reinterpret_cast<char*>(&stamp), sizeof(stamp)))
    {
        Window w;
        std::uint32_t sizes[3];
        float where[4];
        if (!in.read(reinterpret_cast<char*>(sizes), sizeof(sizes)) || !in.read(reinterpret_cast<char*>(where), sizeof(where)))
            break;
        w.epoch = sizes[0];
        w.side = sizes[1];
        w.levels = sizes[2];
        w.origin[0] = where[0];
        w.origin[1] = where[1];
        w.origin[2] = where[2];
        w.level = where[3];
        in.seekg(static_cast<std::streamoff>(w.side) * w.side * w.levels * 2, std::ios::cur);
        windows[stamp] = w;
    }
    return windows;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 4)
    {
        std::cerr << "usage: occupancy_replay scans.bin counts.bin out.bin [min-hits] [name=value ...]\n";
        return 2;
    }
    dense_mapping::DenseConfig cfg;
    cfg.occupancy = true;
    int minHits = 3;
    for (int i = 4; i < argc; ++i)
    {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        if (eq == std::string::npos)
        {
            minHits = std::atoi(a.c_str());
            continue;
        }
        const std::string name = a.substr(0, eq);
        const float value = std::strtof(a.c_str() + eq + 1, nullptr);
        if (name == "hit") cfg.occ_prob_hit = value;
        else if (name == "miss") cfg.occ_prob_miss = value;
        else if (name == "surface-margin") cfg.occ_surface_margin = value;
        else if (name == "disparity-margin") cfg.occ_disparity_margin_px = value;
        else if (name == "ray-stride") cfg.occ_ray_stride = static_cast<int>(value);
        else
        {
            std::cerr << "unknown setting " << name << "\n";
            return 2;
        }
    }
    const std::map<std::uint64_t, Window> windows = ReadWindows(argv[2]);
    dense_mapping::OccupancyGrid grid(cfg);
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[3], std::ios::binary);
    std::vector<std::uint8_t> states, narrow;
    std::vector<std::uint16_t> counts;
    std::size_t scans = 0, written = 0;
    std::uint8_t kind;
    while (in.read(reinterpret_cast<char*>(&kind), 1))
    {
        if (kind == 2)
        {
            std::uint64_t stamp;
            if (!in.read(reinterpret_cast<char*>(&stamp), sizeof(stamp)))
                break;
            const auto found = windows.find(stamp);
            if (found == windows.end())
                continue;
            const Window& w = found->second;
            const Eigen::Vector3f lo = Eigen::Vector3f(w.origin[0], w.origin[1], w.origin[2]) + Eigen::Vector3f::Constant(0.5f * w.level);
            grid.box(lo, static_cast<int>(w.side), static_cast<int>(w.side), static_cast<int>(w.levels), states, minHits, &counts);
            narrow.resize(counts.size());
            for (std::size_t n = 0; n < counts.size(); ++n)
                narrow[n] = static_cast<std::uint8_t>(std::min<std::uint16_t>(counts[n], 255));
            const std::uint32_t sizes[3] = {w.epoch, w.side, w.levels};
            const float where[4] = {w.origin[0], w.origin[1], w.origin[2], w.level};
            out.write(reinterpret_cast<const char*>(&stamp), sizeof(stamp));
            out.write(reinterpret_cast<const char*>(sizes), sizeof(sizes));
            out.write(reinterpret_cast<const char*>(where), sizeof(where));
            out.write(reinterpret_cast<const char*>(states.data()), static_cast<std::streamsize>(states.size()));
            out.write(reinterpret_cast<const char*>(narrow.data()), static_cast<std::streamsize>(narrow.size()));
            ++written;
            continue;
        }
        std::int32_t shape[6];
        float optics[17];
        if (kind != 1 || !in.read(reinterpret_cast<char*>(shape), sizeof(shape)) || !in.read(reinterpret_cast<char*>(optics), sizeof(optics)))
            break;
        dense_mapping::DepthFrame f;
        f.width = shape[1];
        f.height = shape[2];
        f.stride = shape[3];
        f.offset = shape[4];
        f.sensor = shape[5];
        f.K.fx = optics[0];
        f.K.fy = optics[1];
        f.K.cx = optics[2];
        f.K.cy = optics[3];
        f.fb = optics[4];
        f.depth_mm.resize(static_cast<std::size_t>(f.width) * f.height);
        if (!in.read(reinterpret_cast<char*>(f.depth_mm.data()), static_cast<std::streamsize>(f.depth_mm.size() * sizeof(std::uint16_t))))
            break;
        for (const std::uint16_t mm: f.depth_mm)
            f.valid += mm != 0;
        dense_mapping::Pose pose = dense_mapping::Pose::Identity();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                pose(r, c) = optics[5 + r * 4 + c];
        grid.apply(f, pose, shape[0]);
        ++scans;
    }
    std::cerr << scans << " scans, " << written << " windows\n";
    return 0;
}
