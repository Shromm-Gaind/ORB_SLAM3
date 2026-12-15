/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2026 Shromm Gaind.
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

// The two wire formats of the bridge (bridge/README.md), both little-endian:
// the simulator's stereo stream coming in (one message a frame over TCP: a
// 128-byte header, then the left and the right rectified picture as 8-bit
// grey; between the frames each pair's IMU samples, a 16-byte header then 32
// bytes a sample), and the pose going out (one 112-byte UDP datagram a
// tracked frame).

#ifndef ORB_SLAM3_BRIDGE_STEREOSTREAM_H
#define ORB_SLAM3_BRIDGE_STEREOSTREAM_H

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace bridge {

constexpr std::size_t kHeaderBytes = 128;
// What every message of the stream begins with: its magic, version and pair.
constexpr std::size_t kPrefixBytes = 16;
constexpr std::size_t kImuSampleBytes = 32;
constexpr std::uint32_t kMostImuSamples = 4096;
constexpr std::size_t kPoseBytes = 112;
constexpr std::uint16_t kVersion = 1;

// What a streamed frame carries before its two pictures.
struct PairHeader {
    std::uint16_t pair_id = 0;
    std::uint64_t tick = 0;
    std::uint64_t sim_time_ns = 0;
    std::uint32_t seq = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    float focal_px = 0, cx_px = 0, cy_px = 0, baseline_m = 0;
    // The left eye's optical frame in base_link: translation, then quaternion x, y, z, w.
    std::array<float, 3> translation{};
    std::array<float, 4> rotation{};
    std::string name;
    std::uint32_t eye_bytes = 0;
};

template <typename T>
inline T Read(const std::uint8_t* bytes, std::size_t at)
{
    T value;
    std::memcpy(&value, bytes + at, sizeof(T));
    return value;
}

template <typename T>
inline void Write(std::uint8_t* bytes, std::size_t at, T value)
{
    std::memcpy(bytes + at, &value, sizeof(T));
}

// False unless the bytes are a header of this version with two grey pictures of its size.
inline bool ParseHeader(const std::uint8_t* b, PairHeader& h)
{
    if (std::memcmp(b, "VSTR", 4) != 0 || Read<std::uint16_t>(b, 4) != kVersion ||
        Read<std::uint16_t>(b, 36) != 0 || Read<std::uint16_t>(b, 38) != 2)
    {
        return false;
    }
    h.pair_id = Read<std::uint16_t>(b, 6);
    h.tick = Read<std::uint64_t>(b, 8);
    h.sim_time_ns = Read<std::uint64_t>(b, 16);
    h.seq = Read<std::uint32_t>(b, 24);
    h.width = Read<std::uint32_t>(b, 28);
    h.height = Read<std::uint32_t>(b, 32);
    h.focal_px = Read<float>(b, 40);
    h.cx_px = Read<float>(b, 44);
    h.cy_px = Read<float>(b, 48);
    h.baseline_m = Read<float>(b, 52);
    for (std::size_t i = 0; i < 3; ++i)
        h.translation[i] = Read<float>(b, 56 + 4 * i);
    for (std::size_t i = 0; i < 4; ++i)
        h.rotation[i] = Read<float>(b, 68 + 4 * i);
    const char* name = reinterpret_cast<const char*>(b + 84);
    h.name.assign(name, strnlen(name, 32));
    h.eye_bytes = Read<std::uint32_t>(b, 116);
    return h.width > 0 && h.height > 0 && std::uint64_t(h.width) * h.height == h.eye_bytes;
}

// A sample of a pair's IMU, which sits at the pair's left eye with x along its
// view, y to its left and z up: angular rate and specific force in those axes.
struct ImuSample {
    double t = 0;
    std::array<float, 3> gyro{};
    std::array<float, 3> accel{};
};

// A pair's depth as its source made it, sent before the pair it is of: the pair's header under
// "VSTD" with one picture of 16-bit millimetres (0 for none), its bytes at 116.
inline bool IsDepth(const std::uint8_t* b)
{
    return std::memcmp(b, "VSTD", 4) == 0 && Read<std::uint16_t>(b, 4) == kVersion;
}

inline bool IsImu(const std::uint8_t* b)
{
    return std::memcmp(b, "VSTI", 4) == 0 && Read<std::uint16_t>(b, 4) == kVersion;
}

inline ImuSample ParseImuSample(const std::uint8_t* b)
{
    ImuSample s;
    s.t = 1e-9 * static_cast<double>(Read<std::uint64_t>(b, 0));
    for (std::size_t i = 0; i < 3; ++i)
    {
        s.gyro[i] = Read<float>(b, 8 + 4 * i);
        s.accel[i] = Read<float>(b, 20 + 4 * i);
    }
    return s;
}

// A tracked frame's result.
struct Pose {
    std::int16_t state = 0;          // ORB_SLAM3::Tracking::eTrackingState
    std::uint64_t tick = 0;
    std::uint64_t sim_time_ns = 0;
    std::uint32_t seq = 0;
    std::uint32_t map_id = 0;        // the current Atlas map
    std::uint32_t flags = 0;         // kPoseValid, kMapChanged, kImuInitialised
    std::uint32_t keyframes = 0;     // in the current map
    // base_link in the map frame: base_link at the current map's first frame, or, once the map's
    // IMU is initialised, ORB-SLAM3's own world (z up along gravity, heading arbitrary).
    std::array<double, 3> position{};
    std::array<double, 4> orientation{0, 0, 0, 1}; // quaternion x, y, z, w
    float track_ms = 0;
    std::uint32_t dropped = 0;       // frames of the tracked pair skipped so far
    std::uint32_t epoch = 0;         // how many times the map frame has begun again since the start
};

constexpr std::uint32_t kPoseValid = 1;
constexpr std::uint32_t kMapChanged = 2; // a loop closure or a global adjustment since the last pose
constexpr std::uint32_t kImuInitialised = 4;

inline std::array<std::uint8_t, kPoseBytes> PackPose(const Pose& p)
{
    std::array<std::uint8_t, kPoseBytes> out{};
    std::uint8_t* b = out.data();
    std::memcpy(b, "VSLP", 4);
    Write<std::uint16_t>(b, 4, kVersion);
    Write<std::int16_t>(b, 6, p.state);
    Write<std::uint64_t>(b, 8, p.tick);
    Write<std::uint64_t>(b, 16, p.sim_time_ns);
    Write<std::uint32_t>(b, 24, p.seq);
    Write<std::uint32_t>(b, 28, p.map_id);
    Write<std::uint32_t>(b, 32, p.flags);
    Write<std::uint32_t>(b, 36, p.keyframes);
    for (std::size_t i = 0; i < 3; ++i)
        Write<double>(b, 40 + 8 * i, p.position[i]);
    for (std::size_t i = 0; i < 4; ++i)
        Write<double>(b, 64 + 8 * i, p.orientation[i]);
    Write<float>(b, 96, p.track_ms);
    Write<std::uint32_t>(b, 100, p.dropped);
    Write<std::uint32_t>(b, 104, p.epoch);
    return out;
}

// The map round the vehicle as a planner wants it (bridge/README.md): columns of the map frame,
// each with the ground's height from the dense cloud and which of its levels the occupancy grid
// knows and holds occupied, and the ground as a surface (GroundSurface.h) with what stands on it.
// One window goes as several datagrams, whole rows of columns each.
constexpr std::size_t kWindowHeaderBytes = 64;
constexpr std::size_t kColumnBytes = 20;
constexpr std::size_t kMostWindowBytes = 60000;
constexpr std::int16_t kNoGround = -32768;
constexpr std::uint16_t kNoDeviation = 65535;
constexpr float kDeviationUnit = 1.0e-4f;

struct WindowHeader {
    std::uint16_t chunk = 0, chunks = 0;
    std::uint16_t levels = 0;
    std::uint32_t seq = 0;
    std::uint32_t epoch = 0;
    std::uint64_t sim_time_ns = 0;
    // The corner of column (0, 0) and the bottom of level 0, in the map frame the poses are in.
    std::array<float, 3> origin{};
    float cell_m = 0, level_m = 0;
    std::uint16_t columns_x = 0, columns_y = 0;
    std::uint16_t first_row = 0, rows = 0; // the rows of columns (along x) in this datagram
    // The surface's: the ground's standard deviation about it, m, and the share of the cloud's
    // points in the window that are not ground.
    float roughness_m = 0, share = 0;
};

struct Column {
    std::int16_t ground_mm = kNoGround; // above the origin's z
    std::uint16_t points = 0;           // of the dense cloud in the column
    std::uint32_t known = 0;            // bit k: the grid has seen level k
    std::uint32_t occupied = 0;         // bit k: and holds it occupied
    std::int16_t surface_mm = kNoGround;          // the surface above the origin's z
    std::uint16_t surface_sd = kNoDeviation;      // its standard deviation, in kDeviationUnit
    std::int16_t standing_mm = kNoGround;         // what stands in the column, above the surface
    std::uint16_t standing_sd = kNoDeviation;     // its standard deviation, the surface's included
};

// A height in mm for a column, kNoGround when it has none or it does not fit.
inline std::int16_t Millimetres(float m)
{
    const float mm = std::round(m * 1000.0f);
    return std::isfinite(mm) && std::fabs(mm) < 32767.0f ? static_cast<std::int16_t>(mm) : kNoGround;
}

// A standard deviation for a column from a variance, kNoDeviation when it is beyond what fits.
inline std::uint16_t Deviation(float variance)
{
    const float units = std::round(std::sqrt(variance) / kDeviationUnit);
    return std::isfinite(units) && units < 65535.0f ? static_cast<std::uint16_t>(units) : kNoDeviation;
}

inline void PackWindowHeader(const WindowHeader& h, std::uint8_t* b)
{
    std::memset(b, 0, kWindowHeaderBytes);
    std::memcpy(b, "VMAP", 4);
    Write<std::uint16_t>(b, 4, kVersion);
    Write<std::uint16_t>(b, 6, h.chunk);
    Write<std::uint16_t>(b, 8, h.chunks);
    Write<std::uint16_t>(b, 10, h.levels);
    Write<std::uint32_t>(b, 12, h.seq);
    Write<std::uint32_t>(b, 16, h.epoch);
    Write<std::uint64_t>(b, 24, h.sim_time_ns);
    for (std::size_t i = 0; i < 3; ++i)
        Write<float>(b, 32 + 4 * i, h.origin[i]);
    Write<float>(b, 44, h.cell_m);
    Write<float>(b, 48, h.level_m);
    Write<std::uint16_t>(b, 52, h.columns_x);
    Write<std::uint16_t>(b, 54, h.columns_y);
    Write<std::uint16_t>(b, 56, h.first_row);
    Write<std::uint16_t>(b, 58, h.rows);
    Write<float>(b, 20, h.roughness_m);
    Write<float>(b, 60, h.share);
}

inline void PackColumn(const Column& c, std::uint8_t* b)
{
    Write<std::int16_t>(b, 0, c.ground_mm);
    Write<std::uint16_t>(b, 2, c.points);
    Write<std::uint32_t>(b, 4, c.known);
    Write<std::uint32_t>(b, 8, c.occupied);
    Write<std::int16_t>(b, 12, c.surface_mm);
    Write<std::uint16_t>(b, 14, c.surface_sd);
    Write<std::int16_t>(b, 16, c.standing_mm);
    Write<std::uint16_t>(b, 18, c.standing_sd);
}

// A depth picture for the watch on what moves (bridge/README.md): the tracked pair's left eye,
// one pixel in `stride` from `offset`, millimetres along the optical axis and 0 where there is
// none, with the picture's time and the eye's optical frame in base_link. One picture goes as
// several datagrams, whole rows each.
constexpr std::size_t kDepthHeaderBytes = 88;

struct DepthHeader {
    std::uint16_t chunk = 0, chunks = 0;
    std::uint16_t width = 0, height = 0, stride = 0, offset = 0;
    std::uint16_t first_row = 0, rows = 0;
    std::uint64_t sim_time_ns = 0;
    std::uint32_t seq = 0;
    float focal_px = 0, cx_px = 0, cy_px = 0, fb = 0;
    std::array<float, 3> translation{};
    std::array<float, 4> rotation{};
    std::uint64_t before_ns = 0;
};

inline void PackDepthHeader(const DepthHeader& h, std::uint8_t* b)
{
    std::memset(b, 0, kDepthHeaderBytes);
    std::memcpy(b, "VDEP", 4);
    Write<std::uint16_t>(b, 4, kVersion);
    Write<std::uint16_t>(b, 6, h.chunk);
    Write<std::uint16_t>(b, 8, h.chunks);
    Write<std::uint16_t>(b, 10, h.width);
    Write<std::uint16_t>(b, 12, h.height);
    Write<std::uint16_t>(b, 14, h.stride);
    Write<std::uint16_t>(b, 16, h.offset);
    Write<std::uint16_t>(b, 18, h.first_row);
    Write<std::uint16_t>(b, 20, h.rows);
    Write<std::uint64_t>(b, 24, h.sim_time_ns);
    Write<std::uint32_t>(b, 32, h.seq);
    Write<float>(b, 36, h.focal_px);
    Write<float>(b, 40, h.cx_px);
    Write<float>(b, 44, h.cy_px);
    Write<float>(b, 48, h.fb);
    for (std::size_t i = 0; i < 3; ++i)
        Write<float>(b, 52 + 4 * i, h.translation[i]);
    for (std::size_t i = 0; i < 4; ++i)
        Write<float>(b, 64 + 4 * i, h.rotation[i]);
    Write<std::uint64_t>(b, 80, h.before_ns);
}

// The ground of a column from the heights of the cloud's points in it, counted in bins from the
// bottom: the lower quartile, so that neither a stray point below the ground nor what stands on
// it or hangs over it is taken for it. kNoGround with no points.
inline std::int16_t GroundOf(const std::uint8_t* bins, std::size_t count, float bin_m)
{
    std::uint32_t points = 0;
    for (std::size_t i = 0; i < count; ++i)
        points += bins[i];
    if (points == 0)
        return kNoGround;
    std::uint32_t before = 0;
    const std::uint32_t quartile = (points - 1) / 4;
    for (std::size_t i = 0; i < count; ++i)
    {
        before += bins[i];
        if (before > quartile)
            return static_cast<std::int16_t>((static_cast<float>(i) + 0.5f) * bin_m * 1000.0f);
    }
    return kNoGround;
}

} // namespace bridge

#endif
