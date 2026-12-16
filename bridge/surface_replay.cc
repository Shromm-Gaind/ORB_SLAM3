// The dense map built again from a bridge's scans.bin, and the ground surface fitted at each
// window that bridge counted (counts.bin): what the surface makes of a drive already driven.
//
//   surface_replay scans.bin counts.bin out.bin [name=value ...]
//
// With settle=1 each scan is settled on the map as it goes in (DenseConfig::settle), from
// settle-from seconds on. With sag=<m> the scans first added between sag-from and sag-to seconds
// are put in that much too low, as a pose a hand low would put them, and with tilt=<deg> nose down
// by that about the sensor: what the map makes of that, settled and not.
//
// out.bin holds, a window: the stamp (u64), the epoch and the columns a side (u32 each), the
// origin, the cell, the window's height, the roughness (m^2) and the share (f32 each), then per
// column [ix * columns + iy] the surface's mean, its variance, what stands above it and that
// one's variance (f32 each, an array after another).

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "DenseMap.h"
#include "GroundSurface.h"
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

void WriteFloats(std::ofstream& out, const std::vector<float>& values)
{ out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float))); }

} // namespace

int main(int argc, char** argv)
{
    if (argc < 4)
    {
        std::cerr << "usage: surface_replay scans.bin counts.bin out.bin [name=value ...]\n";
        return 2;
    }
    dense_mapping::DenseConfig cfg;
    cfg.occupancy = true;
    dense_mapping::SurfaceOptions options;
    int minHits = 3;
    float overhead = 1.0f;
    double from_s = 0.0, to_s = 1.0e18;
    bool too_near = true;
    float sag = 0.0f, tilt = 0.0f;
    double sag_from_s = 0.0, sag_to_s = 0.0, settle_from_s = 0.0;
    for (int i = 4; i < argc; ++i)
    {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        const std::string name = a.substr(0, eq);
        const float value = eq == std::string::npos ? 0.0f : std::strtof(a.c_str() + eq + 1, nullptr);
        if (name == "min-hits") minHits = static_cast<int>(value);
        else if (name == "reach") options.reach_m = value;
        else if (name == "disparity-sd") options.disparity_sd_px = value;
        else if (name == "farther") options.farther = value;
        else if (name == "placed") options.placed = value;
        else if (name == "rounds") options.rounds = static_cast<int>(value);
        else if (name == "threads") options.threads = static_cast<int>(value);
        else if (name == "overhead") overhead = value;
        else if (name == "too-near") too_near = value != 0.0f;
        else if (name == "from") from_s = value;
        else if (name == "to") to_s = value;
        else if (name == "settle") cfg.settle = value != 0.0f;
        else if (name == "settle-from") settle_from_s = value;
        else if (name == "sag") sag = value;
        else if (name == "tilt") tilt = value;
        else if (name == "sag-from") sag_from_s = value;
        else if (name == "sag-to") sag_to_s = value;
        else
        {
            std::cerr << "unknown setting " << name << "\n";
            return 2;
        }
    }
    const std::map<std::uint64_t, Window> windows = ReadWindows(argv[2]);
    dense_mapping::DenseMap map(cfg);
    dense_mapping::GroundSurface surface;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[3], std::ios::binary);
    std::vector<std::uint8_t> states;
    std::vector<float> cloud, precision;
    std::size_t scans = 0, written = 0, dropped = 0;
    std::unordered_map<std::uint64_t, std::vector<std::uint16_t>> kept;
    const bool keyed = cfg.settle || sag != 0.0f || tilt != 0.0f;
    struct Held {
        std::uint64_t id;
        bool sagged;
    };
    std::unordered_map<std::uint64_t, Held> held;
    std::uint64_t next = 0;
    std::size_t sagged = 0;
    double now_s = 0.0;
    double fit_ms = 0.0;
    std::uint8_t kind;
    while (in.read(reinterpret_cast<char*>(&kind), 1))
    {
        if (kind == 2)
        {
            std::uint64_t stamp;
            if (!in.read(reinterpret_cast<char*>(&stamp), sizeof(stamp)))
                break;
            const auto found = windows.find(stamp);
            const double t = 1.0e-9 * static_cast<double>(stamp);
            now_s = t;
            map.set_settling(t >= settle_from_s);
            if (found == windows.end() || t < from_s || t > to_s)
                continue;
            const Window& w = found->second;
            const Eigen::Vector3f origin(w.origin[0], w.origin[1], w.origin[2]);
            const float height = static_cast<float>(w.levels) * w.level;
            const int side = static_cast<int>(w.side);
            map.occupancy()->box(origin + Eigen::Vector3f::Constant(0.5f * w.level), side, side, static_cast<int>(w.levels), states, minHits);
            map.extract_box(origin, origin + Eigen::Vector3f(static_cast<float>(side) * w.level, static_cast<float>(side) * w.level, height),
                            cloud, &precision);
            const auto began = std::chrono::steady_clock::now();
            surface.fit(origin, w.level, side, height, cloud, precision, states, side, static_cast<int>(w.levels), w.level, options);
            surface.stand(overhead, cfg.voxel_size_m, options.farther);
            fit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
            const std::uint32_t sizes[2] = {w.epoch, w.side};
            const float where[7] = {w.origin[0], w.origin[1], w.origin[2], w.level, height, surface.roughness(), surface.share()};
            out.write(reinterpret_cast<const char*>(&stamp), sizeof(stamp));
            out.write(reinterpret_cast<const char*>(sizes), sizeof(sizes));
            out.write(reinterpret_cast<const char*>(where), sizeof(where));
            WriteFloats(out, surface.mean());
            WriteFloats(out, surface.variance());
            WriteFloats(out, surface.standing());
            WriteFloats(out, surface.standing_variance());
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
        if (keyed)
        {
            std::uint64_t scan = 1469598103934665603ull;
            for (const std::uint16_t mm: f.depth_mm)
                scan = (scan ^ mm) * 1099511628211ull;
            scan = (scan ^ static_cast<std::uint64_t>(f.sensor)) * 1099511628211ull;
            const auto found = held.find(scan);
            if (shape[0] > 0)
            {
                Held one{next++, found != held.end() ? found->second.sagged : now_s >= sag_from_s && now_s < sag_to_s};
                if (found != held.end())
                    map.remove_keyframe(found->second.id);
                else
                    sagged += one.sagged;
                if (one.sagged)
                {
                    pose.translation().z() -= sag;
                    const Eigen::Vector3f across = pose.linear().col(0);
                    pose.linear() = Eigen::AngleAxisf(tilt * 3.14159265f / 180.0f, across).toRotationMatrix() * pose.linear();
                }
                map.insert_keyframe(one.id, pose, f);
                held[scan] = one;
            }
            else if (found != held.end())
                map.remove_keyframe(found->second.id);
            ++scans;
            continue;
        }
        if (too_near)
        {
            std::uint64_t key = 1469598103934665603ull;
            const auto mix = [&key](const void* data, std::size_t bytes) {
                const auto* b = static_cast<const std::uint8_t*>(data);
                for (std::size_t i = 0; i < bytes; ++i)
                    key = (key ^ b[i]) * 1099511628211ull;
            };
            mix(f.depth_mm.data(), f.depth_mm.size() * sizeof(std::uint16_t));
            mix(optics, sizeof(optics));
            mix(&f.sensor, sizeof(f.sensor));
            if (shape[0] > 0)
            {
                dropped += map.drop_too_near(f, pose);
                kept[key] = f.depth_mm;
            }
            else if (const auto found = kept.find(key); found != kept.end())
            {
                f.depth_mm = found->second;
                kept.erase(found);
            }
        }
        map.replay_scan(f, pose, shape[0]);
        ++scans;
    }
    if (keyed)
        std::cerr << sagged << " scans put in " << sag << " m low and " << tilt << " deg nose down, " << map.num_settled() << " settled (most " << map.most_settled_m() << " m)\n";
    std::cerr << scans << " scans, " << written << " windows, " << dropped << " pixels too near to measure dropped, " << (written ? fit_ms / static_cast<double>(written) : 0.0) << " ms a surface\n";
    return 0;
}
