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

// orbslam3_bridge: ORB-SLAM3 on a stereo stream, without ROS (bridge/README.md).
//
// It connects to the simulator's stereo stream, tracks one pair, hands any
// other pair to the dense mapper, and sends base_link's pose in the map as
// one UDP datagram a tracked frame.

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <malloc.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <cmath>
#include <execinfo.h>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "Atlas.h"
#include "DenseMapping.h"
#include "GroundSurface.h"
#include "ImuTypes.h"
#include "MoverOutline.h"
#include "StereoDepth.h"
#include "StereoStream.h"
#include "System.h"
#include "Tracking.h"

namespace {

std::atomic<bool> gStop{false};

void OnSignal(int)
{
    gStop = true;
}

struct Options {
    std::string vocabulary;
    std::string settings;
    std::string stream = "127.0.0.1:47810";
    std::string out = "127.0.0.1:47820";
    std::string track = "stereo_far";
    std::string log_dir;
    bool every_frame = false;
    bool exit_on_end = false;
    bool viewer = false;
    bool inertial = false;
    bool level_start = false;
    double movers_hz = 0.0;
    double preview_hz = 0.0;
    double movers_reach_m = 20.0;
    double movers_fovea = 1.0;
    int movers_decimation = 4;
    bool ahead_log = false;
    bool window_log = false;
    bool counts_log = false;
    bool cloud_log = false;
    bool scan_log = false;
    bool points_log = false;
    bool mask_movers = false;
    double eye_height_m = 0.5;
    bool stereo_odometry = false;
    bool mover_superpixels = false;
    double map_hz = 2.0;
    int map_min_hits = 3;
    double map_reach_m = 0.8;
    double map_overhead_m = 1.0;
    double map_farther = 1.5;
    double map_joined = 0.6;
    double map_placed = 0.5;
    double map_disparity_sd = 0.0;
    double map_coarse_m = 0.2;
    double map_keep_m = 60.0;
    std::string map_stow;
    bool memory_log = false;
    double slam_keep_m = 0.0;
    std::string slam_stow;
    bool keep_culled = false;
    double map_fine_m = 0.1;
    double map_after_m = 2.0;
    double map_settle_s = 3.0;
};

void Usage()
{
    std::cerr << "Usage: orbslam3_bridge <vocabulary> <settings.yaml> [options]\n"
                 "  --stream host:port   the stereo stream to connect to (127.0.0.1:47810)\n"
                 "  --out host:port      where the pose datagrams go (127.0.0.1:47820)\n"
                 "  --track name         the pair that is tracked (stereo_far); the others feed the dense map\n"
                 "  --log-dir dir        write vslam.tum there: base_link in the map, each tracked frame\n"
                 "  --every-frame        track every frame, however late; default: skip to the newest\n"
                 "  --exit-on-end        end when the stream closes; default: connect again\n"
                 "  --viewer             open the Pangolin viewer\n"
                 "  --inertial           stereo-inertial: track with the tracked pair's IMU samples too\n"
                 "  --level-start        without --inertial: take base_link at each map's first frame as upright, and send the map as with an IMU\n"
                 "  --preview-hz rate    how often the tracked eye's picture goes out at half size with its keypoints, for a view of what is tracked (0: never)\n"
                 "  --movers-hz rate     how often the tracked pair's depth goes out for the watch on what moves (0: never)\n"
                 "  --movers-decimation n one pixel in n each way of that depth goes out (4, as the map's). Finer was tried: at 2 the points' errors are alike, and a hundred clumps of trees a drive are taken for movers\n"
                 "  --stereo-odometry    find each frame's step from the one before it by the two frames' stereo points alone, and take it where the local map cannot track the frame or steps otherwise\n"
                 "  --mover-superpixels  with --stereo-odometry: what moves as a rigid body of its own is spread over the superpixels it lies in, and the keypoints there are kept out of the map\n"
                 "  --mask-movers        keep out of tracking and out of the map the keypoints on what the watch on what moves outlines: the bodies standing in its depth that it follows and takes to move (MoverOutline.h). Against the oncoming truck it is outlined from 20 to 30 m, within a second of the planner's own; the drives that fail are those the truck strikes the vehicle in, with it and without\n"
                 "  --eye-height-m m     how far the tracked eye is above the ground (0.5), for telling what stands from the ground in that depth\n"
                 "  --movers-reach-m m   how far that depth reaches (20), beyond the map's own\n"
                 "  --movers-fovea part  the part of each side of that picture matched at full size (1, all of it; 0: as the map's, DenseMapping.stereo.fovea). With less than all of it tracking broke up in 3 drives of 6\n"
                 "  --map-hz rate        how often the map round the vehicle goes out with the poses (2); 0 never\n"
                 "  --map-after-m d      and only once the vehicle is this far from where the current map began (2)\n"
                 "  --map-settle-s s     and not for this long after the IMU's initialisation corrects the map (3)\n"
                 "  --map-keep-m m       keyframes farther than this from the newest leave the dense map's grids until the vehicle is back (60); 0 keeps all in\n"
                 "  --slam-keep-m m      keyframes farther than this from the newest, and sharing no point with it, leave SLAM's working map and stay in its pose graph (0: all kept)\n"
                 "  --slam-stow file     and what a loop closure needs of them is written to this file, and read back when the vehicle is at such a place again\n"
                 "  --memory-log         print the process's memory and SLAM's keyframes and map points, made and in the map, every 130 frames\n"
                 "  --keep-culled        keep the map points and keyframes that have left the map, as stock ORB-SLAM3 does\n"
                 "  --map-stow file      and their depth is kept in this file, not in memory\n"
                 "  --map-coarse-m m     the size of that map's columns, 120 of them a side (0.2: 24 m)\n"
                 "  --map-fine-m m       a second window of columns this size about the vehicle after each, for the planner's search (0.1; 0 for none)\n"
                 "  --map-min-hits n     a voxel is occupied in that map once this many keyframes have hit it (3)\n"
                 "  --map-reach-m m      the ground at a column is a plane through the ground this far about it: what the\n"
                 "                       vehicle's footprint spans (0.8)\n"
                 "  --map-overhead-m m   what stands in a column is looked for no higher than this above the ground: the\n"
                 "                       vehicle's height (1.0)\n"
                 "  --map-farther x      what stands in a column is taken from the points seen from no more than this many\n"
                 "                       times as far as its nearest-seen one; 0 for every point (1.5)\n"
                 "  --map-joined x       the ground begins as what the vehicle has stood on and what joins that with no step\n"
                 "                       steeper than this, rise over run; 0 for under most of what is about each column (0.6)\n"
                 "  --map-disparity-sd px  the depth's disparity error, one standard deviation (the settings' DenseMapping.disparitySd,\n"
                 "                       0.5 without one)\n"
                 "  --map-placed p       a point is taken only when, with that error along its ray, the chance it lies in the\n"
                 "                       column it was put in is this or more; 0 for every point (0.5)\n"
                 "  --window-log         with --log-dir, write windows.bin: each map window sent, its columns' occupied\n"
                 "                       levels as sent and as every hit has them (bridge/README.md)\n"
                 "  --cloud-log          with --log-dir, write cloud.bin: each finer window's points of the dense cloud, and how well\n"
                 "                       each fixes its height and its place along its ray (six floats a point)\n"
                 "  --points-log         with --log-dir, write points.bin: each tracked frame's pose and the map points it tracked\n"
                 "  --scan-log           with --log-dir and --counts-log, write scans.bin: every depth scan as the map takes\n"
                 "                       it or gives it back, with each counted window's time between them\n"
                 "  --counts-log         with --log-dir, write counts.bin: each finer window's voxels, how many keyframes\n"
                 "                       hit each and how many saw through it (bridge/README.md)\n"
                 "  --ahead-log          with --log-dir, write ahead.bin and ahead_cloud.bin: what the occupancy grid\n"
                 "                       and the dense cloud know of each column round the vehicle (bridge/README.md)\n";
}

// The tracked eye's picture at half size with its keypoints, those held in the map green and the
// rest grey, as a JPEG in one datagram (bridge/README.md).
void SendPreview(const cv::Mat& left, const std::vector<cv::KeyPoint>& keys, const std::vector<ORB_SLAM3::MapPoint*>& held,
                 std::uint64_t stamp_ns, int fd, const addrinfo* to)
{
    constexpr std::size_t kHeaderBytes = 24, kMostBytes = 60000;
    cv::Mat small, picture;
    cv::resize(left, small, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
    cv::cvtColor(small, picture, cv::COLOR_GRAY2BGR);
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        const bool in_map = i < held.size() && held[i] != nullptr;
        cv::circle(picture, cv::Point2f(0.5f * keys[i].pt.x, 0.5f * keys[i].pt.y), in_map ? 3 : 2,
                   in_map ? cv::Scalar(90, 230, 60) : cv::Scalar(150, 150, 150), 1, cv::LINE_AA);
    }
    std::vector<std::uint8_t> jpeg;
    for (const int quality: {70, 50, 30})
    {
        cv::imencode(".jpg", picture, jpeg, {cv::IMWRITE_JPEG_QUALITY, quality});
        if (jpeg.size() + kHeaderBytes <= kMostBytes)
            break;
    }
    if (jpeg.size() + kHeaderBytes > kMostBytes)
        return;
    std::vector<std::uint8_t> datagram(kHeaderBytes + jpeg.size());
    std::memcpy(datagram.data(), "VPRV", 4);
    bridge::Write<std::uint16_t>(datagram.data(), 4, bridge::kVersion);
    bridge::Write<std::uint16_t>(datagram.data(), 6, 1);
    bridge::Write<std::uint64_t>(datagram.data(), 8, stamp_ns);
    bridge::Write<std::uint16_t>(datagram.data(), 16, static_cast<std::uint16_t>(picture.cols));
    bridge::Write<std::uint16_t>(datagram.data(), 18, static_cast<std::uint16_t>(picture.rows));
    bridge::Write<std::uint32_t>(datagram.data(), 20, static_cast<std::uint32_t>(jpeg.size()));
    std::memcpy(datagram.data() + kHeaderBytes, jpeg.data(), jpeg.size());
    sendto(fd, datagram.data(), datagram.size(), 0, to->ai_addr, to->ai_addrlen);
}

bool Parse(int argc, char** argv, Options& o)
{
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto value = [&](std::string& into) {
            if (i + 1 >= argc)
                return false;
            into = argv[++i];
            return true;
        };
        if (a == "--stream") { if (!value(o.stream)) return false; }
        else if (a == "--out") { if (!value(o.out)) return false; }
        else if (a == "--track") { if (!value(o.track)) return false; }
        else if (a == "--log-dir") { if (!value(o.log_dir)) return false; }
        else if (a == "--every-frame") o.every_frame = true;
        else if (a == "--exit-on-end") o.exit_on_end = true;
        else if (a == "--viewer") o.viewer = true;
        else if (a == "--inertial") o.inertial = true;
        else if (a == "--level-start") o.level_start = true;
        else if (a == "--ahead-log") o.ahead_log = true;
        else if (a == "--window-log") o.window_log = true;
        else if (a == "--counts-log") o.counts_log = true;
        else if (a == "--cloud-log") o.cloud_log = true;
        else if (a == "--scan-log") o.scan_log = true;
        else if (a == "--points-log") o.points_log = true;
        else if (a == "--mask-movers") o.mask_movers = true;
        else if (a == "--eye-height-m") { std::string v; if (!value(v)) return false; o.eye_height_m = std::max(0.05, std::atof(v.c_str())); }
        else if (a == "--stereo-odometry") o.stereo_odometry = true;
        else if (a == "--mover-superpixels") o.mover_superpixels = true;
        else if (a == "--memory-log") o.memory_log = true;
        else if (a == "--slam-keep-m") { std::string v; if (!value(v)) return false; o.slam_keep_m = std::max(0.0, std::atof(v.c_str())); }
        else if (a == "--slam-stow") { if (!value(o.slam_stow)) return false; }
        else if (a == "--keep-culled") o.keep_culled = true;
        else if (a == "--map-stow") { if (!value(o.map_stow)) return false; }
        else if (a == "--map-keep-m") { std::string v; if (!value(v)) return false; o.map_keep_m = std::max(0.0, std::atof(v.c_str())); }
        else if (a == "--map-coarse-m") { std::string v; if (!value(v)) return false; o.map_coarse_m = std::max(0.05, std::atof(v.c_str())); }
        else if (a == "--map-fine-m") { std::string v; if (!value(v)) return false; o.map_fine_m = std::atof(v.c_str()); }
        else if (a == "--map-min-hits") { std::string v; if (!value(v)) return false; o.map_min_hits = std::atoi(v.c_str()); }
        else if (a == "--map-reach-m") { std::string v; if (!value(v)) return false; o.map_reach_m = std::atof(v.c_str()); }
        else if (a == "--map-overhead-m") { std::string v; if (!value(v)) return false; o.map_overhead_m = std::atof(v.c_str()); }
        else if (a == "--map-farther") { std::string v; if (!value(v)) return false; o.map_farther = std::atof(v.c_str()); }
        else if (a == "--map-joined") { std::string v; if (!value(v)) return false; o.map_joined = std::atof(v.c_str()); }
        else if (a == "--map-placed") { std::string v; if (!value(v)) return false; o.map_placed = std::atof(v.c_str()); }
        else if (a == "--map-disparity-sd") { std::string v; if (!value(v)) return false; o.map_disparity_sd = std::atof(v.c_str()); }
        else if (a == "--map-after-m") { std::string v; if (!value(v)) return false; o.map_after_m = std::atof(v.c_str()); }
        else if (a == "--map-settle-s") { std::string v; if (!value(v)) return false; o.map_settle_s = std::atof(v.c_str()); }
        else if (a == "--preview-hz") { std::string v; if (!value(v)) return false; o.preview_hz = std::atof(v.c_str()); }
        else if (a == "--movers-hz") { std::string v; if (!value(v)) return false; o.movers_hz = std::atof(v.c_str()); }
        else if (a == "--movers-decimation") { std::string v; if (!value(v)) return false; o.movers_decimation = std::max(1, std::atoi(v.c_str())); }
        else if (a == "--movers-fovea") { std::string v; if (!value(v)) return false; o.movers_fovea = std::atof(v.c_str()); }
        else if (a == "--movers-reach-m") { std::string v; if (!value(v)) return false; o.movers_reach_m = std::atof(v.c_str()); }
        else if (a == "--map-hz") { std::string v; if (!value(v)) return false; o.map_hz = std::atof(v.c_str()); }
        else if (a.rfind("--", 0) == 0) return false;
        else positional.push_back(a);
    }
    if (positional.size() != 2)
        return false;
    o.vocabulary = positional[0];
    o.settings = positional[1];
    return true;
}

bool Resolve(const std::string& address, int type, addrinfo** result)
{
    const auto colon = address.rfind(':');
    if (colon == std::string::npos)
        return false;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = type;
    return getaddrinfo(address.substr(0, colon).c_str(), address.substr(colon + 1).c_str(), &hints, result) == 0;
}

// A connected TCP socket to the stream, or -1.
int Connect(const std::string& address)
{
    addrinfo* info = nullptr;
    if (!Resolve(address, SOCK_STREAM, &info))
        return -1;
    int fd = socket(info->ai_family, info->ai_socktype, info->ai_protocol);
    if (fd >= 0 && connect(fd, info->ai_addr, info->ai_addrlen) != 0)
    {
        close(fd);
        fd = -1;
    }
    freeaddrinfo(info);
    if (fd >= 0)
    {
        timeval timeout{0, 200000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    }
    return fd;
}

// Reads exactly n bytes; false when the stream closed or the run is stopping.
bool ReadAll(int fd, std::uint8_t* into, std::size_t n)
{
    std::size_t got = 0;
    while (got < n)
    {
        if (gStop)
            return false;
        const ssize_t r = recv(fd, into + got, n - got, 0);
        if (r > 0)
            got += static_cast<std::size_t>(r);
        else if (r == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
            return false;
    }
    return true;
}

struct Frame {
    bridge::PairHeader header;
    cv::Mat left, right;
    // The left eye's depth where the stream brought one with the pair: 16-bit millimetres, 0 for none.
    cv::Mat depth;
};

// The tracked pair's newest frame, kept for the watch on what moves.
struct Watched {
    std::mutex mutex;
    bool fresh = false;
    Frame frame;

    void Offer(const Frame& from)
    {
        std::lock_guard<std::mutex> lock(mutex);
        frame.header = from.header;
        from.left.copyTo(frame.left);
        from.right.copyTo(frame.right);
        if (from.depth.empty())
            frame.depth.release();
        else
            from.depth.copyTo(frame.depth);
        fresh = true;
    }

    bool Take(Frame& to)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!fresh)
            return false;
        std::swap(to, frame);
        fresh = false;
        return true;
    }
};

// The camera's tracked poses by frame stamp, for the watch to know how the eye moved between its pictures.
struct TrackedPoses {
    std::mutex mutex;
    std::deque<std::pair<std::uint64_t, Sophus::SE3f>> poses;

    void Put(std::uint64_t stamp, const Sophus::SE3f& Tcw)
    {
        std::lock_guard<std::mutex> lock(mutex);
        poses.emplace_back(stamp, Tcw);
        while (poses.size() > 64)
            poses.pop_front();
    }

    bool Find(std::uint64_t stamp, Sophus::SE3f& Tcw)
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto it = poses.rbegin(); it != poses.rend(); ++it)
            if (it->first == stamp)
            {
                Tcw = it->second;
                return true;
            }
        return false;
    }
};

// Where the matchers look at full size, as the tangent of the angle right of the tracked eye's axis:
// at what moves while something does, and otherwise toward where the vehicle is turning.
struct Gaze {
    std::mutex mutex;
    float turning = 0.0f, mover = 0.0f;
    std::atomic<float> movedPart{0.0f};
    std::chrono::steady_clock::time_point moverUntil{};

    void Turning(float right)
    {
        constexpr float kKept = 0.8f;
        std::lock_guard<std::mutex> lock(mutex);
        turning = kKept * turning + (1.0f - kKept) * right;
    }

    void Mover(float right)
    {
        const auto kHeld = std::chrono::milliseconds(1500);
        std::lock_guard<std::mutex> lock(mutex);
        mover = right;
        moverUntil = std::chrono::steady_clock::now() + kHeld;
    }

    float Right()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return std::chrono::steady_clock::now() < moverUntil ? mover : turning;
    }
};

// What the watch last saw moving, for tracking to look past: the cells of the bodies it follows and takes to
// move (MoverOutline.h) and how fast the picture goes by each, so that the outline is carried on to the frame
// being tracked, and a margin about it.
struct MoverMask {
    static constexpr int kShrink = 4;
    std::mutex mutex;
    dense_mapping::MoverTracks tracks;
    int width = 0, height = 0;
    std::vector<std::uint8_t> moving;
    std::vector<float> right, down;
    std::uint64_t seenNs = 0;
    float part = 0.0f;

    static std::vector<std::uint8_t> Carried(const std::vector<std::uint8_t>& cells, const std::vector<float>& right,
                                             const std::vector<float>& down, int w, int h, float age, int margin)
    {
        constexpr float kFarthest = 40.0f;
        std::vector<std::uint8_t> carried(cells.size(), 0);
        for (int v = 0; v < h; ++v)
            for (int u = 0; u < w; ++u)
            {
                const std::size_t at = static_cast<std::size_t>(v) * w + u;
                if (!cells[at])
                    continue;
                const float x = std::min(std::max(right[at] * age, -kFarthest), kFarthest);
                const float y = std::min(std::max(down[at] * age, -kFarthest), kFarthest);
                const int tu = u + static_cast<int>(std::lround(x)), tv = v + static_cast<int>(std::lround(y));
                if (tu >= 0 && tu < w && tv >= 0 && tv < h)
                    carried[static_cast<std::size_t>(tv) * w + tu] = 255;
            }
        return dense_mapping::widened(carried, w, h, margin);
    }

    void Put(int cellsWide, int cellsHigh, std::vector<std::uint8_t> cells, std::vector<float> cellsRight,
             std::vector<float> cellsDown, float covered, std::uint64_t ns)
    {
        std::lock_guard<std::mutex> lock(mutex);
        width = cellsWide;
        height = cellsHigh;
        moving = std::move(cells);
        right = std::move(cellsRight);
        down = std::move(cellsDown);
        part = covered;
        seenNs = ns;
    }

    // The outline as it is at `ns`, a cell to MoverMask::kShrink pixels each way. False when nothing is to be
    // looked past, or so much that the pose behind the outline is more likely wrong than the world moving.
    bool At(std::uint64_t ns, cv::Mat& mask, float& covered)
    {
        constexpr float kMostHidden = 0.5f, kHeldS = 0.6f;
        constexpr int kMargin = 2;
        covered = 0.0f;
        std::vector<std::uint8_t> wide;
        int w = 0, h = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            const float age = 1e-9f * static_cast<float>(static_cast<std::int64_t>(ns) - static_cast<std::int64_t>(seenNs));
            if (moving.empty() || part <= 0.0f || part > kMostHidden || age < -0.1f || age > kHeldS)
                return false;
            w = width;
            h = height;
            wide = Carried(moving, right, down, w, h, age, kMargin);
        }
        cv::Mat(h, w, CV_8UC1, const_cast<std::uint8_t*>(wide.data())).copyTo(mask);
        covered = static_cast<float>(cv::countNonZero(mask)) / static_cast<float>(w * h);
        return true;
    }
};

// Where each pixel of the newer picture was in the older: the older is first drawn as the newer eye would
// see a still world of this depth, so the flow sought is only what that leaves, and the two are added.
// `movedAt` is the column about which what is left is more than a still world's errors, NaN where too little is,
// and `movedPart` the part of the picture where it is. `movers`, when given, is put the outline of what moves
// (MoverOutline.h): the older depth, carried by the flow and the vehicle's own step, is what a still world's would be.
// What the older picture did not show, at its edge, is not asked whether it moved.
void FlowSince(const cv::Mat& now, const cv::Mat& before, const std::vector<float>& depth, const Sophus::SE3f& beforeFromNow,
               float focal, float cx, float cy, cv::Ptr<cv::DISOpticalFlow>& dis, cv::Mat& dx, cv::Mat& dy, float& movedAt,
               float& movedPart, MoverMask* movers, const std::vector<float>& depthBefore, float fb, float eyeHeight, double dt,
               std::uint64_t ns)
{
    constexpr float kMovedPx = 3.0f, kEdgePx = 16.0f;
    constexpr double kMovedPart = 0.005;
    const int width = now.cols, height = now.rows;
    cv::Mat mapX(height, width, CV_32FC1), mapY(height, width, CV_32FC1);
    const Eigen::Matrix3f R = beforeFromNow.rotationMatrix();
    const Eigen::Vector3f t = beforeFromNow.translation();
    for (int v = 0; v < height; ++v)
    {
        float* mx = mapX.ptr<float>(v);
        float* my = mapY.ptr<float>(v);
        for (int u = 0; u < width; ++u)
        {
            float z = depth[static_cast<std::size_t>(v) * width + u];
            if (!(z > 0.0f) || !std::isfinite(z))
                z = 1e5f;
            const Eigen::Vector3f p = R * Eigen::Vector3f((u - cx) / focal * z, (v - cy) / focal * z, z) + t;
            const float pz = std::max(p.z(), 0.1f);
            mx[u] = focal * p.x() / pz + cx;
            my[u] = focal * p.y() / pz + cy;
        }
    }
    cv::Mat drawn, left;
    cv::remap(before, drawn, mapX, mapY, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    if (!dis)
        dis = cv::DISOpticalFlow::create(cv::DISOpticalFlow::PRESET_MEDIUM);
    cv::Mat flow;
    dis->calc(now, drawn, flow);
    dx.create(height, width, CV_32FC1);
    dy.create(height, width, CV_32FC1);
    double moved = 0, columns = 0;
    for (int v = 0; v < height; ++v)
        for (int u = 0; u < width; ++u)
        {
            const cv::Vec2f f = flow.at<cv::Vec2f>(v, u);
            dx.at<float>(v, u) = mapX.at<float>(v, u) + f[0] - u;
            dy.at<float>(v, u) = mapY.at<float>(v, u) + f[1] - v;
            if (f[0] * f[0] + f[1] * f[1] > kMovedPx * kMovedPx && std::isfinite(depth[static_cast<std::size_t>(v) * width + u]))
            {
                ++moved;
                columns += u;
            }
        }
    movedPart = static_cast<float>(moved / (static_cast<double>(width) * height));
    if (movers && depthBefore.size() == depth.size() && dt > 0)
    {
        const int shrink = MoverMask::kShrink, mw = width / shrink, mh = height / shrink;
        const std::size_t cells = static_cast<std::size_t>(mw) * mh;
        const float unknown = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> disparity(cells, 0.0f), leftPx(cells, 0.0f), stillPx(cells, 0.0f), apartPx(cells, unknown);
        std::vector<float> leftRight(cells, unknown), leftDown(cells, unknown);
        std::vector<float> right(cells, 0.0f), down(cells, 0.0f);
        const Sophus::SE3f nowFromBefore = beforeFromNow.inverse();
        for (int v = 0; v < mh; ++v)
            for (int u = 0; u < mw; ++u)
            {
                const int y = v * shrink + shrink / 2, x = u * shrink + shrink / 2;
                const std::size_t at = static_cast<std::size_t>(v) * mw + u;
                const cv::Vec2f f = flow.at<cv::Vec2f>(y, x);
                const float sx = mapX.at<float>(y, x), sy = mapY.at<float>(y, x);
                const bool shown = sx >= kEdgePx && sx <= width - kEdgePx && sy >= kEdgePx && sy <= height - kEdgePx;
                leftPx[at] = shown ? std::hypot(f[0], f[1]) : 0.0f;
                if (shown)
                {
                    leftRight[at] = -f[0];
                    leftDown[at] = -f[1];
                }
                const Eigen::Vector3f turned = R * Eigen::Vector3f((x - cx) / focal, (y - cy) / focal, 1.0f);
                const float tz = std::max(turned.z(), 0.1f);
                stillPx[at] = std::hypot(mapX.at<float>(y, x) - (focal * turned.x() / tz + cx), mapY.at<float>(y, x) - (focal * turned.y() / tz + cy));
                const float bx = dx.at<float>(y, x), by = dy.at<float>(y, x);
                right[at] = -bx / static_cast<float>(shrink * dt);
                down[at] = -by / static_cast<float>(shrink * dt);
                const float z = depth[static_cast<std::size_t>(y) * width + x];
                if (!std::isfinite(z) || z <= 0.0f)
                    continue;
                disparity[at] = fb / z;
                const long ox = std::lround(x + bx), oy = std::lround(y + by);
                if (!shown || ox < 0 || ox >= width || oy < 0 || oy >= height)
                    continue;
                const float zb = depthBefore[static_cast<std::size_t>(oy) * width + ox];
                if (!std::isfinite(zb) || zb <= 0.0f)
                    continue;
                const Eigen::Vector3f p = nowFromBefore * Eigen::Vector3f((ox - cx) / focal * zb, (oy - cy) / focal * zb, zb);
                if (p.z() > 0.1f)
                    apartPx[at] = fb / z - fb / p.z();
            }
        dense_mapping::OutlineCells shown;
        shown.width = mw;
        shown.height = mh;
        shown.disparity = disparity.data();
        shown.left_px = leftPx.data();
        shown.still_px = stillPx.data();
        shown.apart_px = apartPx.data();
        shown.left_right_px = leftRight.data();
        shown.left_down_px = leftDown.data();
        dense_mapping::Outline outline = movers->tracks.update(dense_mapping::find_bodies(shown, shrink * fb / focal / eyeHeight));
        movers->Put(mw, mh, std::move(outline.moving), std::move(right), std::move(down), outline.part, ns);
    }
    movedAt = moved > kMovedPart * width * height ? static_cast<float>(columns / moved) : std::numeric_limits<float>::quiet_NaN();
}

// The tracked pair's frames between the reader and the tracker.
class FrameQueue {
public:
    explicit FrameQueue(bool keepAll) : mKeepAll(keepAll) {}

    void Push(Frame&& frame)
    {
        std::unique_lock<std::mutex> lock(mMutex);
        if (mKeepAll)
        {
            mRoom.wait(lock, [&] { return mFrames.size() < kMostWaiting || gStop; });
        }
        else if (!mFrames.empty())
        {
            mDropped += mFrames.size();
            mFrames.clear();
        }
        mFrames.push_back(std::move(frame));
        mReady.notify_one();
    }

    bool Pop(Frame& frame)
    {
        std::unique_lock<std::mutex> lock(mMutex);
        mReady.wait_for(lock, std::chrono::milliseconds(100), [&] { return !mFrames.empty(); });
        if (mFrames.empty())
            return false;
        frame = std::move(mFrames.front());
        mFrames.pop_front();
        mRoom.notify_one();
        return true;
    }

    std::uint32_t Dropped()
    {
        std::lock_guard<std::mutex> lock(mMutex);
        return mDropped;
    }

private:
    static constexpr std::size_t kMostWaiting = 8;
    const bool mKeepAll;
    std::mutex mMutex;
    std::condition_variable mReady, mRoom;
    std::deque<Frame> mFrames;
    std::uint32_t mDropped = 0;
};

// Each pair's IMU samples between the reader and the tracker, the oldest first.
class ImuBuffer {
public:
    void Push(std::uint16_t pair, const bridge::ImuSample& sample)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        auto& samples = mSamples[pair];
        samples.push_back(sample);
        if (samples.size() > kMostWaiting)
            samples.pop_front();
    }

    // The pair's samples up to t, taken out, as ORB-SLAM3 wants them: accelerometer then gyro.
    std::vector<ORB_SLAM3::IMU::Point> Take(std::uint16_t pair, double t)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        std::vector<ORB_SLAM3::IMU::Point> taken;
        auto& samples = mSamples[pair];
        while (!samples.empty() && samples.front().t <= t + 1e-6)
        {
            const auto& s = samples.front();
            taken.emplace_back(s.accel[0], s.accel[1], s.accel[2], s.gyro[0], s.gyro[1], s.gyro[2], s.t);
            samples.pop_front();
        }
        return taken;
    }

private:
    static constexpr std::size_t kMostWaiting = 8000;
    std::mutex mMutex;
    std::map<std::uint16_t, std::deque<bridge::ImuSample>> mSamples;
};

// The reader thread: frames off the stream, the tracked pair's into the queue,
// every other pair's straight to the dense mapper as its next sensor, and the
// pairs' IMU samples into the buffer.
void ReadStream(const Options& options, ORB_SLAM3::DenseMapping* dense, FrameQueue& queue, ImuBuffer& imu,
                std::atomic<bool>& ended, Watched* watched)
{
    std::map<std::uint16_t, int> sensors;
    struct Brought {
        std::uint64_t stamp_ns = 0;
        cv::Mat depth;
        bool said = false;
    };
    std::map<std::uint16_t, Brought> depths;
    std::vector<std::uint8_t> header(bridge::kHeaderBytes);
    std::vector<std::uint8_t> samples;
    while (!gStop)
    {
        const int fd = Connect(options.stream);
        if (fd < 0)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            continue;
        }
        std::cout << "[Bridge] connected to the stream at " << options.stream << std::endl;
        while (ReadAll(fd, header.data(), bridge::kPrefixBytes))
        {
            if (bridge::IsImu(header.data()))
            {
                const auto pair = bridge::Read<std::uint16_t>(header.data(), 6);
                const auto count = bridge::Read<std::uint32_t>(header.data(), 8);
                if (count > bridge::kMostImuSamples)
                {
                    std::cerr << "[Bridge] not an IMU message; closing" << std::endl;
                    break;
                }
                samples.resize(count * bridge::kImuSampleBytes);
                if (!ReadAll(fd, samples.data(), samples.size()))
                    break;
                if (options.inertial)
                {
                    for (std::uint32_t i = 0; i < count; ++i)
                        imu.Push(pair, bridge::ParseImuSample(samples.data() + i * bridge::kImuSampleBytes));
                }
                continue;
            }
            if (!ReadAll(fd, header.data() + bridge::kPrefixBytes, header.size() - bridge::kPrefixBytes))
                break;
            if (bridge::IsDepth(header.data()))
            {
                const auto pair = bridge::Read<std::uint16_t>(header.data(), 6);
                const auto width = bridge::Read<std::uint32_t>(header.data(), 28), height = bridge::Read<std::uint32_t>(header.data(), 32);
                const auto bytes = bridge::Read<std::uint32_t>(header.data(), 116);
                if (width == 0 || height == 0 || std::uint64_t(width) * height * sizeof(std::uint16_t) != bytes)
                {
                    std::cerr << "[Bridge] not a depth message; closing" << std::endl;
                    break;
                }
                Brought& brought = depths[pair];
                brought.stamp_ns = bridge::Read<std::uint64_t>(header.data(), 16);
                brought.depth.create(static_cast<int>(height), static_cast<int>(width), CV_16UC1);
                if (!ReadAll(fd, brought.depth.data, bytes))
                    break;
                if (!brought.said)
                {
                    brought.said = true;
                    std::cout << "[Bridge] pair " << pair << " comes with its depth, which is used in place of matching it here" << std::endl;
                }
                continue;
            }
            Frame frame;
            if (!bridge::ParseHeader(header.data(), frame.header))
            {
                std::cerr << "[Bridge] not a stereo stream header; closing" << std::endl;
                break;
            }
            const auto& h = frame.header;
            frame.left.create(static_cast<int>(h.height), static_cast<int>(h.width), CV_8UC1);
            frame.right.create(static_cast<int>(h.height), static_cast<int>(h.width), CV_8UC1);
            if (!ReadAll(fd, frame.left.data, h.eye_bytes) || !ReadAll(fd, frame.right.data, h.eye_bytes))
                break;
            const auto brought = depths.find(h.pair_id);
            if (brought != depths.end() && brought->second.stamp_ns == h.sim_time_ns && brought->second.depth.size() == frame.left.size())
                frame.depth = std::move(brought->second.depth);
            if (h.name == options.track)
            {
                if (dense && !frame.depth.empty())
                    dense->PushDepth(frame.depth, 1e-9 * static_cast<double>(h.sim_time_ns), 0);
                if (watched)
                    watched->Offer(frame);
                queue.Push(std::move(frame));
                continue;
            }
            if (!dense)
                continue;
            auto found = sensors.find(h.pair_id);
            if (found == sensors.end())
            {
                const int sensor = static_cast<int>(sensors.size()) + 1;
                const bool used = sensor < dense->GetNumSensors() && dense->UsesStereo(sensor);
                found = sensors.emplace(h.pair_id, used ? sensor : -1).first;
                std::cout << "[Bridge] pair " << h.name << (used ? " feeds dense sensor " + std::to_string(sensor + 1)
                                                                   : std::string(" is not used"))
                          << std::endl;
            }
            if (found->second > 0 && !frame.depth.empty())
                dense->PushDepth(frame.depth, 1e-9 * static_cast<double>(h.sim_time_ns), found->second);
            else if (found->second > 0)
                dense->PushStereo(frame.left, frame.right, 1e-9 * static_cast<double>(h.sim_time_ns), found->second);
        }
        close(fd);
        if (!gStop)
            std::cout << "[Bridge] the stream closed" << std::endl;
        if (options.exit_on_end)
            break;
    }
    ended = true;
}

// The watch on what moves: `hz` times a second the tracked pair's newest frame is matched to
// `reach` metres, whether or not it becomes a keyframe, and its depth goes out decimated to where
// the poses go, with its time and its eye's place on base_link (StereoStream.h). The map takes
// depth at keyframes alone and no farther than a trunk's hits stay together; what moves has to
// be seen while the vehicle stands, and from farther off.
void WatchMovers(double hz, float reach, int decimation, const dense_mapping::DenseConfig& config, Watched& watched,
                 TrackedPoses& poses, Gaze& gaze, MoverMask* movers, float eyeHeight, int fd, const addrinfo* to)
{
    constexpr float kNearest = 0.8f;
    // The map's own matchers are made at its first keyframes; this one is made once they are
    const auto kSettle = std::chrono::seconds(4);
    bool begun = false;
    std::chrono::steady_clock::time_point first;
    std::unique_ptr<dense_mapping::StereoMatcher> matcher;
    const auto period = std::chrono::duration<double>(1.0 / hz);
    auto next = std::chrono::steady_clock::now();
    std::vector<std::uint8_t> datagram;
    std::uint32_t seq = 0;
    double matchMs = 0;
    Frame frame;
    cv::Mat before, flowX, flowY;
    std::vector<float> depthBefore, given;
    bool depthBrought = false;
    Sophus::SE3f beforeTcw;
    std::uint64_t beforeNs = 0;
    cv::Ptr<cv::DISOpticalFlow> dis;
    constexpr float kFlowUnit = 16.0f;
    constexpr std::int16_t kNoFlow = std::numeric_limits<std::int16_t>::min();
    while (!gStop)
    {
        std::this_thread::sleep_until(next);
        next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
        if (!watched.Take(frame))
            continue;
        if (!begun)
        {
            begun = true;
            first = std::chrono::steady_clock::now();
        }
        if (std::chrono::steady_clock::now() - first < kSettle)
            continue;
        const auto& h = frame.header;
        const int width = static_cast<int>(h.width), height = static_cast<int>(h.height);
        const bool brought = !frame.depth.empty();
        if (brought != depthBrought)
        {
            depthBrought = brought;
            std::cout << "[Bridge] the watch on what moves: " << (brought ? "the depth the stream brings" : "matched here") << std::endl;
        }
        if (!brought && (!matcher || matcher->width() != width || matcher->height() != height))
        {
            dense_mapping::StereoConfig cfg;
            cfg.eight_paths = config.stereo_eight_paths;
            cfg.census_slack = config.stereo_census_slack;
            cfg.refine = config.stereo_refine;
            cfg.coarse_to_fine = config.stereo_coarse_to_fine;
            cfg.pyramid = config.stereo_pyramid;
            cfg.fovea = config.stereo_fovea;
            cfg.fovea_at_full_size_only = config.stereo_fovea_top_only;
            cfg.denoise = config.stereo_denoise;
            std::unique_ptr<dense_mapping::StereoBackend> device;
            if (config.stereo_backend == "sycl")
                device = dense_mapping::make_sycl_stereo_backend();
            matcher.reset(new dense_mapping::StereoMatcher(width, height, h.focal_px * h.baseline_m, kNearest, reach, cfg,
                                                           std::move(device)));
            std::cout << "[Bridge] the watch on what moves: " << h.name << " matched " << hz << " times a second to "
                      << reach << " m, " << matcher->levels() << " disparity levels"
                      << (cfg.coarse_to_fine ? ", coarse to fine with a fovea of " + std::to_string(cfg.fovea) : std::string()) << std::endl;
        }
        const auto started = std::chrono::steady_clock::now();
        if (brought)
        {
            given.resize(static_cast<std::size_t>(width) * height);
            for (int y = 0; y < height; ++y)
            {
                const std::uint16_t* row = frame.depth.ptr<std::uint16_t>(y);
                float* out = given.data() + static_cast<std::size_t>(y) * width;
                for (int x = 0; x < width; ++x)
                {
                    const float metres = 1e-3f * static_cast<float>(row[x]);
                    out[x] = metres >= kNearest && metres <= reach ? metres : std::numeric_limits<float>::quiet_NaN();
                }
            }
        }
        else
            matcher->look_at(h.cx_px + h.focal_px * gaze.Right(), h.cy_px);
        const std::vector<float>& depth = brought ? given : matcher->depth(frame.left.data, frame.right.data);
        matchMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        dense_mapping::Intrinsics K;
        K.fx = K.fy = h.focal_px;
        K.cx = h.cx_px;
        K.cy = h.cy_px;
        const dense_mapping::DepthFrame scan = dense_mapping::decimate_depth_f32(
            depth.data(), width, height, static_cast<std::size_t>(width) * sizeof(float), K, decimation, kNearest, reach);
        Sophus::SE3f Tcw;
        bool posed = false;
        for (int tries = 0; tries < 30 && !(posed = poses.Find(h.sim_time_ns, Tcw)) && !gStop; ++tries)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const bool flowed = posed && beforeNs != 0 && before.size() == frame.left.size();
        if (flowed)
        {
            float movedAt = 0.0f, movedPart = 0.0f;
            FlowSince(frame.left, before, depth, beforeTcw * Tcw.inverse(), h.focal_px, h.cx_px, h.cy_px, dis, flowX, flowY, movedAt,
                      movedPart, movers, depthBefore, h.focal_px * h.baseline_m, eyeHeight,
                      1e-9 * static_cast<double>(h.sim_time_ns - beforeNs), h.sim_time_ns);
            gaze.movedPart = movedPart;
            if (std::isfinite(movedAt))
                gaze.Mover((movedAt - h.cx_px) / h.focal_px);
        }
        bridge::DepthHeader out;
        out.before_ns = flowed ? beforeNs : 0;
        out.width = static_cast<std::uint16_t>(scan.width);
        out.height = static_cast<std::uint16_t>(scan.height);
        out.stride = static_cast<std::uint16_t>(scan.stride);
        out.offset = static_cast<std::uint16_t>(scan.offset);
        out.sim_time_ns = h.sim_time_ns;
        out.seq = seq++;
        out.focal_px = h.focal_px;
        out.cx_px = h.cx_px;
        out.cy_px = h.cy_px;
        out.fb = h.focal_px * h.baseline_m;
        out.translation = h.translation;
        out.rotation = h.rotation;
        std::vector<std::int16_t> moved(static_cast<std::size_t>(scan.width) * scan.height * 2, kNoFlow);
        if (flowed)
            for (int r = 0; r < scan.height; ++r)
                for (int c = 0; c < scan.width; ++c)
                {
                    const int v = scan.offset + r * scan.stride, u = scan.offset + c * scan.stride;
                    if (v >= height || u >= width)
                        continue;
                    const float x = flowX.at<float>(v, u), y = flowY.at<float>(v, u);
                    if (u + x < 2 || u + x > width - 3 || v + y < 2 || v + y > height - 3 || std::abs(x) > 2000 || std::abs(y) > 2000)
                        continue;
                    const std::size_t at = (static_cast<std::size_t>(r) * scan.width + c) * 2;
                    moved[at] = static_cast<std::int16_t>(std::lround(x * kFlowUnit));
                    moved[at + 1] = static_cast<std::int16_t>(std::lround(y * kFlowUnit));
                }
        if (posed)
        {
            frame.left.copyTo(before);
            if (movers)
                depthBefore = depth;
            beforeTcw = Tcw;
            beforeNs = h.sim_time_ns;
        }
        else
            beforeNs = 0;
        const std::size_t depthBytes = static_cast<std::size_t>(scan.width) * sizeof(std::uint16_t);
        const std::size_t rowBytes = 3 * depthBytes;
        const int rowsEach = std::max<int>(1, static_cast<int>((bridge::kMostWindowBytes - bridge::kDepthHeaderBytes) / rowBytes));
        out.chunks = static_cast<std::uint16_t>((scan.height + rowsEach - 1) / rowsEach);
        for (int first = 0; first < scan.height; first += rowsEach)
        {
            out.chunk = static_cast<std::uint16_t>(first / rowsEach);
            out.first_row = static_cast<std::uint16_t>(first);
            out.rows = static_cast<std::uint16_t>(std::min(rowsEach, scan.height - first));
            datagram.resize(bridge::kDepthHeaderBytes + out.rows * rowBytes);
            bridge::PackDepthHeader(out, datagram.data());
            std::memcpy(datagram.data() + bridge::kDepthHeaderBytes,
                        scan.depth_mm.data() + static_cast<std::size_t>(first) * scan.width, out.rows * depthBytes);
            std::memcpy(datagram.data() + bridge::kDepthHeaderBytes + out.rows * depthBytes,
                        moved.data() + static_cast<std::size_t>(first) * scan.width * 2, out.rows * 2 * depthBytes);
            sendto(fd, datagram.data(), datagram.size(), 0, to->ai_addr, to->ai_addrlen);
        }
    }
    if (seq > 0)
        std::cout << "[Bridge] the watch on what moves: " << seq << " frames, " << matchMs / seq << " ms a match" << std::endl;
}

// The newest tracked pose of base_link in ORB-SLAM3's world, for the ahead log's thread.
struct LatestPose {
    std::mutex mutex;
    bool valid = false;
    double t = 0;
    Sophus::SE3f base;
    std::uint64_t sim_time_ns = 0;
    std::uint32_t epoch = 0;
    // Whether the poses sent are in ORB-SLAM3's world itself, which they are once it is turned to gravity
    bool upright = false;
    // Whether the vehicle has come far enough in the current map for it to hold more than one
    // view's depth: standing still every keyframe repeats the first one's errors, and ORB-SLAM3
    // begins an inertial map again every few seconds until it has moved
    bool travelled = false;
};

// The map round the vehicle, `hz` times a second, to where the poses go: a window of columns in
// the map frame with the ground from the dense cloud and the levels the occupancy grid knows and
// holds occupied, and the ground as a surface with what stands on it (StereoStream.h). Only once
// the IMU is initialised: the map frame is ORB-SLAM3's world then, upright, and a column of it is
// a column of the grid's voxels.
void SendWindows(double hz, int minHits, float coarse, float fine, dense_mapping::SurfaceOptions surfaceOptions, float overhead,
                 ORB_SLAM3::DenseMapping* dense, LatestPose& latest, int fd, const addrinfo* to,
                 const std::string& logPath, const std::string& countsPath, const std::string& cloudPath)
{
    dense_mapping::GroundSurface surface;
    std::ofstream log, countsLog, cloudLog;
    if (!cloudPath.empty())
        cloudLog.open(cloudPath, std::ios::binary);
    std::vector<float> precision, record;
    if (!logPath.empty())
        log.open(logPath, std::ios::binary);
    if (!countsPath.empty())
        countsLog.open(countsPath, std::ios::binary);
    std::vector<std::uint16_t> counts;
    std::vector<std::uint8_t> narrow;
    std::vector<std::uint8_t> everyHit;
    std::vector<std::uint32_t> logged;
    const float kCoarse = coarse;
    constexpr float kBelow = 1.2f, kBin = 0.05f;
    constexpr int kColumns = 120, kLevels = 30;
    const float level = dense->GetOccupancyVoxelSize();
    const int bins = static_cast<int>(std::lround(kLevels * level / kBin));
    std::vector<std::uint8_t> states, histogram(static_cast<std::size_t>(kColumns) * kColumns * bins);
    std::vector<std::uint16_t> points(static_cast<std::size_t>(kColumns) * kColumns);
    std::vector<float> cloud;
    std::vector<Eigen::Vector3f> driven;
    std::uint32_t drivenEpoch = 0;
    constexpr std::size_t kMostDriven = 4000;
    std::vector<std::uint8_t> datagram;
    std::uint32_t seq = 0;
    std::uint64_t sent = 0;
    auto next = std::chrono::steady_clock::now();
    while (!gStop)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (std::chrono::steady_clock::now() < next)
            continue;
        bridge::WindowHeader h;
        Eigen::Vector3f at;
        {
            std::lock_guard<std::mutex> lock(latest.mutex);
            if (!latest.valid || !latest.upright || !latest.travelled || latest.sim_time_ns == sent)
                continue;
            at = latest.base.translation();
            h.sim_time_ns = latest.sim_time_ns;
            h.epoch = latest.epoch;
        }
        if (h.epoch != drivenEpoch)
            driven.clear();
        drivenEpoch = h.epoch;
        if (driven.empty() || (driven.back() - at).norm() > 0.5f * fine)
            driven.push_back(at);
        if (driven.size() > kMostDriven)
            driven.erase(driven.begin(), driven.begin() + static_cast<std::ptrdiff_t>(driven.size() - kMostDriven));
        sent = h.sim_time_ns;
        next = std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                      std::chrono::duration<double>(1.0 / hz));
        for (const float cell : {kCoarse, fine})
        {
            if (cell < level)
                continue;
            const bool logging = log.is_open() && cell == kCoarse;
            const int sub = std::max(1, static_cast<int>(std::lround(cell / level)));
            const int voxels = kColumns * sub;
            const Eigen::Vector3f origin((std::floor(at.x() / cell) - kColumns / 2) * cell,
                                         (std::floor(at.y() / cell) - kColumns / 2) * cell,
                                         std::floor((at.z() - kBelow) / level) * level);
            const Eigen::Vector3f top = origin + Eigen::Vector3f(kColumns * cell, kColumns * cell, kLevels * level);
            const bool counting = countsLog.is_open() && cell != kCoarse;
            if (counting)
                dense->MarkScans(h.sim_time_ns);
            dense->GetOccupancyBox(origin + Eigen::Vector3f::Constant(0.5f * level), voxels, voxels, kLevels, states, minHits,
                                   counting ? &counts : nullptr);
            if (counting)
            {
                narrow.resize(counts.size());
                for (std::size_t n = 0; n < counts.size(); ++n)
                    narrow[n] = static_cast<std::uint8_t>(std::min<std::uint16_t>(counts[n], 255));
                const std::uint32_t sizes[3] = {h.epoch, static_cast<std::uint32_t>(voxels), static_cast<std::uint32_t>(kLevels)};
                const float where[4] = {origin.x(), origin.y(), origin.z(), level};
                countsLog.write(reinterpret_cast<const char*>(&h.sim_time_ns), sizeof(h.sim_time_ns));
                countsLog.write(reinterpret_cast<const char*>(sizes), sizeof(sizes));
                countsLog.write(reinterpret_cast<const char*>(where), sizeof(where));
                countsLog.write(reinterpret_cast<const char*>(narrow.data()), static_cast<std::streamsize>(narrow.size()));
                countsLog.flush();
            }
            if (logging)
            {
                dense->GetOccupancyBox(origin + Eigen::Vector3f::Constant(0.5f * level), voxels, voxels, kLevels, everyHit, 1);
                logged.assign(static_cast<std::size_t>(kColumns) * kColumns * 2, 0);
            }
            const bool clouding = cloudLog.is_open() && cell != kCoarse;
            dense->GetCloudInBox(origin, top, cloud, &precision);
            surface.fit(origin, cell, kColumns, kLevels * level, cloud, precision, states, voxels, kLevels, level, surfaceOptions, driven);
            surface.stand(overhead, dense->GetVoxelSize(), surfaceOptions.farther);
            if (clouding)
            {
                const std::uint32_t sizes[2] = {h.epoch, static_cast<std::uint32_t>(cloud.size() / 3)};
                const float where[7] = {origin.x(), origin.y(), origin.z(), cell, at.x(), at.y(), at.z()};
                record.resize(static_cast<std::size_t>(sizes[1]) * 6);
                for (std::size_t n = 0; n < sizes[1]; ++n)
                {
                    record[n * 6] = cloud[n * 3];
                    record[n * 6 + 1] = cloud[n * 3 + 1];
                    record[n * 6 + 2] = cloud[n * 3 + 2];
                    record[n * 6 + 3] = precision[n * 3];
                    record[n * 6 + 4] = precision[n * 3 + 1];
                    record[n * 6 + 5] = precision[n * 3 + 2];
                }
                cloudLog.write(reinterpret_cast<const char*>(&h.sim_time_ns), sizeof(h.sim_time_ns));
                cloudLog.write(reinterpret_cast<const char*>(sizes), sizeof(sizes));
                cloudLog.write(reinterpret_cast<const char*>(where), sizeof(where));
                cloudLog.write(reinterpret_cast<const char*>(record.data()), static_cast<std::streamsize>(record.size() * sizeof(float)));
                cloudLog.flush();
            }
            std::fill(histogram.begin(), histogram.end(), 0);
            std::fill(points.begin(), points.end(), 0);
            for (std::size_t n = 0; n + 2 < cloud.size(); n += 3)
            {
                const int i = static_cast<int>((cloud[n] - origin.x()) / cell);
                const int j = static_cast<int>((cloud[n + 1] - origin.y()) / cell);
                const int k = static_cast<int>((cloud[n + 2] - origin.z()) / kBin);
                if (i < 0 || i >= kColumns || j < 0 || j >= kColumns || k < 0 || k >= bins)
                    continue;
                const std::size_t column = static_cast<std::size_t>(i) * kColumns + j;
                std::uint8_t& bin = histogram[column * bins + k];
                if (bin != 255)
                    ++bin;
                if (points[column] != 65535)
                    ++points[column];
            }

            h.seq = seq++;
            h.levels = kLevels;
            h.origin = {origin.x(), origin.y(), origin.z()};
            h.cell_m = cell;
            h.level_m = level;
            h.columns_x = h.columns_y = kColumns;
            h.roughness_m = std::sqrt(surface.roughness());
            h.share = surface.share();
            const int rowsEach = static_cast<int>((bridge::kMostWindowBytes - bridge::kWindowHeaderBytes)
                                                  / (bridge::kColumnBytes * kColumns));
            h.chunks = static_cast<std::uint16_t>((kColumns + rowsEach - 1) / rowsEach);
            for (int first = 0; first < kColumns; first += rowsEach)
            {
                h.chunk = static_cast<std::uint16_t>(first / rowsEach);
                h.first_row = static_cast<std::uint16_t>(first);
                h.rows = static_cast<std::uint16_t>(std::min(rowsEach, kColumns - first));
                datagram.assign(bridge::kWindowHeaderBytes + bridge::kColumnBytes * h.rows * kColumns, 0);
                bridge::PackWindowHeader(h, datagram.data());
                std::uint8_t* out = datagram.data() + bridge::kWindowHeaderBytes;
                for (int i = first; i < first + h.rows; ++i)
                {
                    for (int j = 0; j < kColumns; ++j, out += bridge::kColumnBytes)
                    {
                        bridge::Column c;
                        const std::size_t column = static_cast<std::size_t>(i) * kColumns + j;
                        c.points = points[column];
                        c.ground_mm = bridge::GroundOf(histogram.data() + column * bins, static_cast<std::size_t>(bins), kBin);
                        c.surface_mm = bridge::Millimetres(surface.mean()[column] - origin.z());
                        c.surface_sd = c.surface_mm == bridge::kNoGround ? bridge::kNoDeviation : bridge::Deviation(surface.variance()[column]);
                        c.standing_mm = c.surface_sd == bridge::kNoDeviation ? bridge::kNoGround : bridge::Millimetres(surface.standing()[column]);
                        c.standing_sd = c.standing_mm == bridge::kNoGround ? bridge::kNoDeviation : bridge::Deviation(surface.standing_variance()[column]);
                        for (int a = 0; a < sub; ++a)
                        {
                            for (int b = 0; b < sub; ++b)
                            {
                                const std::uint8_t* voxel =
                                    states.data() + (static_cast<std::size_t>(i * sub + a) * voxels + (j * sub + b)) * kLevels;
                                for (int k = 0; k < kLevels; ++k)
                                {
                                    if (voxel[k] != static_cast<std::uint8_t>(dense_mapping::Occupancy::Unknown))
                                        c.known |= 1u << k;
                                    if (voxel[k] == static_cast<std::uint8_t>(dense_mapping::Occupancy::Occupied))
                                        c.occupied |= 1u << k;
                                }
                            }
                        }
                        if (logging)
                        {
                            std::uint32_t any = 0;
                            for (int a = 0; a < sub; ++a)
                                for (int b = 0; b < sub; ++b)
                                    for (int k = 0; k < kLevels; ++k)
                                        if (everyHit[(static_cast<std::size_t>(i * sub + a) * voxels + (j * sub + b)) * kLevels + k]
                                            == static_cast<std::uint8_t>(dense_mapping::Occupancy::Occupied))
                                            any |= 1u << k;
                            logged[column * 2] = c.occupied;
                            logged[column * 2 + 1] = any;
                        }
                        bridge::PackColumn(c, out);
                    }
                }
                sendto(fd, datagram.data(), datagram.size(), 0, to->ai_addr, to->ai_addrlen);
            }
            if (logging)
            {
                const float where[5] = {origin.x(), origin.y(), origin.z(), cell, level};
                log.write(reinterpret_cast<const char*>(&h.sim_time_ns), sizeof(h.sim_time_ns));
                log.write(reinterpret_cast<const char*>(&h.epoch), sizeof(h.epoch));
                log.write(reinterpret_cast<const char*>(where), sizeof(where));
                log.write(reinterpret_cast<const char*>(logged.data()),
                          static_cast<std::streamsize>(logged.size() * sizeof(std::uint32_t)));
                log.flush();
            }
        }
    }
}

// One tracked frame to points.bin: its time (u64 ns), the camera's pose in the map as 12 floats
// (the rows of [R|t] of T_camera_map), a count (u32), and for each map point the frame tracked 7
// floats: where it is in the map, the pixel it was seen at, how many observations hold it, and
// the pyramid level it was seen at.
void LogPoints(std::ofstream& out, std::vector<float>& record, std::uint64_t stamp_ns, const Sophus::SE3f& Tcw,
               const std::vector<cv::KeyPoint>& keys, const std::vector<ORB_SLAM3::MapPoint*>& points)
{
    record.clear();
    for (std::size_t i = 0; i < keys.size() && i < points.size(); ++i)
    {
        ORB_SLAM3::MapPoint* point = points[i];
        if (!point || point->isBad())
            continue;
        const Eigen::Vector3f at = point->GetWorldPos();
        record.insert(record.end(), {at.x(), at.y(), at.z(), keys[i].pt.x, keys[i].pt.y, static_cast<float>(point->Observations()),
                                     static_cast<float>(keys[i].octave)});
    }
    const Eigen::Matrix<float, 3, 4, Eigen::RowMajor> pose = Tcw.matrix3x4();
    const std::uint32_t count = static_cast<std::uint32_t>(record.size() / 7);
    out.write(reinterpret_cast<const char*>(&stamp_ns), sizeof(stamp_ns));
    out.write(reinterpret_cast<const char*>(pose.data()), 12 * sizeof(float));
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(reinterpret_cast<const char*>(record.data()), static_cast<std::streamsize>(record.size() * sizeof(float)));
}

// Twice a second, the occupancy grid's columns in a window round the vehicle, in base_link's
// axes: for each column whether any voxel of it is known, and its lowest and highest occupied
// level (the layout is in bridge/README.md).
void LogAhead(const std::string& path, ORB_SLAM3::DenseMapping* dense, LatestPose& latest)
{
    constexpr float kCell = 0.2f, kBack = 2.0f, kHalfWidth = 6.0f, kBelow = 1.2f;
    constexpr int kForwardCells = 70, kAcrossCells = 60, kLevels = 30;
    std::ofstream out(path + "/ahead.bin", std::ios::binary);
    std::ofstream cloudOut(path + "/ahead_cloud.bin", std::ios::binary);
    std::vector<float> cloud;
    std::vector<std::uint16_t> counts16(kForwardCells * kAcrossCells);
    std::vector<float> lowestZ(kForwardCells * kAcrossCells);
    int snapshot = 0;
    const float level = dense->GetOccupancyVoxelSize();
    std::vector<std::uint8_t> cells(3 * kForwardCells * kAcrossCells);
    double written = -1;
    while (!gStop)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        double t;
        Sophus::SE3f base;
        {
            std::lock_guard<std::mutex> lock(latest.mutex);
            if (!latest.valid || latest.t - written < 0.5)
                continue;
            t = latest.t;
            base = latest.base;
        }
        written = t;
        for (int i = 0; i < kForwardCells; ++i)
        {
            for (int j = 0; j < kAcrossCells; ++j)
            {
                std::uint8_t known = 0, lowest = 255, highest = 255;
                for (int k = 0; k < kLevels; ++k)
                {
                    const Eigen::Vector3f inBase((i + 0.5f) * kCell - kBack, (j + 0.5f) * kCell - kHalfWidth,
                                                 (k + 0.5f) * level - kBelow);
                    const auto state = dense->QueryOccupancy(base * inBase);
                    if (state == dense_mapping::Occupancy::Unknown)
                        continue;
                    known = 1;
                    if (state == dense_mapping::Occupancy::Occupied)
                    {
                        if (lowest == 255)
                            lowest = static_cast<std::uint8_t>(k);
                        highest = static_cast<std::uint8_t>(k);
                    }
                }
                std::uint8_t* cell = cells.data() + 3 * (i * kAcrossCells + j);
                cell[0] = known;
                cell[1] = lowest;
                cell[2] = highest;
            }
        }
        const Eigen::Vector3f p = base.translation();
        const Eigen::Quaternionf q = base.unit_quaternion();
        const float pose[7] = {p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w()};
        const float shape[5] = {kCell, kBack, kHalfWidth, kBelow, level};
        const std::int32_t counts[3] = {kForwardCells, kAcrossCells, kLevels};
        out.write(reinterpret_cast<const char*>(&t), sizeof(t));
        out.write(reinterpret_cast<const char*>(pose), sizeof(pose));
        out.write(reinterpret_cast<const char*>(shape), sizeof(shape));
        out.write(reinterpret_cast<const char*>(counts), sizeof(counts));
        out.write(reinterpret_cast<const char*>(cells.data()), static_cast<std::streamsize>(cells.size()));
        out.flush();

        if (snapshot++ % 4 != 0)
            continue;
        dense->GetCloud(cloud);
        std::fill(counts16.begin(), counts16.end(), 0);
        std::fill(lowestZ.begin(), lowestZ.end(), std::numeric_limits<float>::quiet_NaN());
        const Sophus::SE3f toBase = base.inverse();
        const float top = kLevels * level - kBelow;
        for (std::size_t n = 0; n + 2 < cloud.size(); n += 3)
        {
            const Eigen::Vector3f b = toBase * Eigen::Vector3f(cloud[n], cloud[n + 1], cloud[n + 2]);
            const int i = static_cast<int>(std::floor((b.x() + kBack) / kCell));
            const int j = static_cast<int>(std::floor((b.y() + kHalfWidth) / kCell));
            if (i < 0 || i >= kForwardCells || j < 0 || j >= kAcrossCells || b.z() < -kBelow || b.z() >= top)
                continue;
            const std::size_t at = static_cast<std::size_t>(i * kAcrossCells + j);
            if (counts16[at] != 65535)
                ++counts16[at];
            if (!(lowestZ[at] <= b.z()))
                lowestZ[at] = b.z();
        }
        cloudOut.write(reinterpret_cast<const char*>(&t), sizeof(t));
        cloudOut.write(reinterpret_cast<const char*>(pose), sizeof(pose));
        cloudOut.write(reinterpret_cast<const char*>(shape), sizeof(shape));
        cloudOut.write(reinterpret_cast<const char*>(counts), sizeof(counts));
        cloudOut.write(reinterpret_cast<const char*>(counts16.data()),
                       static_cast<std::streamsize>(counts16.size() * sizeof(std::uint16_t)));
        cloudOut.write(reinterpret_cast<const char*>(lowestZ.data()),
                       static_cast<std::streamsize>(lowestZ.size() * sizeof(float)));
        cloudOut.flush();
    }
}

Sophus::SE3f EyeInBase(const bridge::PairHeader& h)
{
    const Eigen::Quaternionf q(h.rotation[3], h.rotation[0], h.rotation[1], h.rotation[2]);
    return Sophus::SE3f(q.normalized(), Eigen::Vector3f(h.translation[0], h.translation[1], h.translation[2]));
}

} // namespace

void LogMemory(ORB_SLAM3::System& slam, double t)
{
    long pages = 0, resident = 0;
    if (std::FILE* f = std::fopen("/proc/self/statm", "r"))
    {
        if (std::fscanf(f, "%ld %ld", &pages, &resident) != 2)
            resident = 0;
        std::fclose(f);
    }
    ORB_SLAM3::Atlas* atlas = slam.GetAtlas();
    ORB_SLAM3::Map* map = atlas->GetCurrentMap();
    const struct mallinfo2 heap = mallinfo2();
    std::printf("[Mem] t %.1f rss_mb %.0f heap_used_mb %.0f heap_free_mb %.0f mapped_mb %.0f keyframes made %lu in_map %lu released %lu frozen %lu thawed %lu places %lu place_hits %lu points made %lu in_map %lu deleted %lu refused %lu dropped %lu sizeof kf %zu mp %zu\n",
                t, static_cast<double>(resident) * static_cast<double>(sysconf(_SC_PAGESIZE)) / 1048576.0,
                static_cast<double>(heap.uordblks) / 1048576.0, static_cast<double>(heap.fordblks) / 1048576.0,
                static_cast<double>(heap.hblkhd) / 1048576.0,
                ORB_SLAM3::KeyFrame::nNextId, atlas->KeyFramesInMap(), map ? map->KeyFramesReleased() : 0ul, slam.KeyFramesFrozen(), slam.KeyFramesThawed(), slam.FrozenPlaces(), slam.FrozenPlaceHits(),
                ORB_SLAM3::MapPoint::nNextId, atlas->MapPointsInMap(), map ? map->MapPointsDeleted() : 0ul, ORB_SLAM3::MapPoint::snRefusedObservations.load(), ORB_SLAM3::MapPoint::snDroppedObservers.load(),
                sizeof(ORB_SLAM3::KeyFrame), sizeof(ORB_SLAM3::MapPoint));
    std::fflush(stdout);
}

int main(int argc, char** argv)
{
    std::set_terminate([] { void* frames[48]; backtrace_symbols_fd(frames, backtrace(frames, 48), 2); std::abort(); });
    Options options;
    if (!Parse(argc, argv, options))
    {
        Usage();
        return 1;
    }
    std::signal(SIGINT, OnSignal);
    std::signal(SIGTERM, OnSignal);

    addrinfo* outInfo = nullptr;
    if (!Resolve(options.out, SOCK_DGRAM, &outInfo))
    {
        std::cerr << "[Bridge] cannot resolve " << options.out << std::endl;
        return 1;
    }
    const int outFd = socket(outInfo->ai_family, outInfo->ai_socktype, outInfo->ai_protocol);

    std::ofstream tum, matches, pointsLog;
    if (options.points_log && !options.log_dir.empty())
        pointsLog.open(options.log_dir + "/points.bin", std::ios::binary);
    std::vector<float> pointsRecord;
    if (!options.log_dir.empty())
    {
        tum.open(options.log_dir + "/vslam.tum");
        tum << std::fixed;
        matches.open(options.log_dir + "/tracking.csv");
        matches << "stamp_s,state,keypoints,map_points,inliers,odometry_inliers,odometry_used,moving_points,moved_part,hidden_part,track_ms\n";
    }

    ORB_SLAM3::System slam(options.vocabulary, options.settings,
                           options.inertial ? ORB_SLAM3::System::IMU_STEREO : ORB_SLAM3::System::STEREO,
                           options.viewer);
    slam.SetStereoOdometry(options.stereo_odometry);
    slam.SetMoverMasking(options.stereo_odometry && options.mover_superpixels);
#if !__has_include(<opencv2/ximgproc.hpp>)
    if (options.mover_superpixels)
        std::cerr << "--mover-superpixels does nothing: this OpenCV has no ximgproc (opencv_contrib)\n";
#endif
    ORB_SLAM3::KeyFrame::sbReleaseCulled = !options.keep_culled;
    ORB_SLAM3::MapPoint::sbDeleteCulled = !options.keep_culled;
    if (options.slam_keep_m > 0)
        slam.KeepSparseWithin(static_cast<float>(options.slam_keep_m), options.slam_stow);
    ORB_SLAM3::DenseMapping* dense = slam.GetDenseMapper();
    if (dense)
    {
        dense->KeepWithin(static_cast<float>(options.map_keep_m));
        if (!options.map_stow.empty() && !dense->StowTo(options.map_stow))
            std::fprintf(stderr, "cannot make the stow file %s: depth stays in memory\n", options.map_stow.c_str());
    }

    FrameQueue queue(options.every_frame);
    std::atomic<bool> ended{false};
    ImuBuffer imu;
    Watched watched;
    TrackedPoses trackedPoses;
    Gaze gaze;
    MoverMask moverMask;
    const bool watching = options.movers_hz > 0 && dense && outFd >= 0;
    std::thread reader(ReadStream, std::cref(options), dense, std::ref(queue), std::ref(imu), std::ref(ended),
                       watching ? &watched : nullptr);
    std::thread watch;
    if (watching)
    {
        dense_mapping::DenseConfig watchConfig = dense->GetConfig();
        if (options.movers_fovea > 0)
            watchConfig.stereo_fovea = static_cast<float>(std::min(options.movers_fovea, 1.0));
        watch = std::thread(WatchMovers, options.movers_hz, static_cast<float>(options.movers_reach_m), options.movers_decimation, watchConfig,
                            std::ref(watched), std::ref(trackedPoses), std::ref(gaze), options.mask_movers ? &moverMask : nullptr,
                            static_cast<float>(options.eye_height_m), outFd, outInfo);
    }

    if (options.scan_log && dense && !options.log_dir.empty())
        dense->LogScans(options.log_dir + "/scans.bin");

    LatestPose latest;
    std::thread ahead;
    if (options.ahead_log && dense && dense->HasOccupancy() && !options.log_dir.empty())
        ahead = std::thread(LogAhead, options.log_dir, dense, std::ref(latest));

    std::thread windows;
    if (options.map_hz > 0 && dense && dense->HasOccupancy() && outFd >= 0)
    {
        dense_mapping::SurfaceOptions surfaceOptions;
        surfaceOptions.reach_m = static_cast<float>(options.map_reach_m);
        surfaceOptions.disparity_sd_px = options.map_disparity_sd > 0.0 ? static_cast<float>(options.map_disparity_sd)
                                         : dense->GetConfig().disparity_sd_px > 0.0f ? dense->GetConfig().disparity_sd_px : 0.5f;
        surfaceOptions.farther = static_cast<float>(options.map_farther);
        surfaceOptions.joined = static_cast<float>(options.map_joined);
        surfaceOptions.placed = static_cast<float>(options.map_placed);
        windows = std::thread(SendWindows, options.map_hz, options.map_min_hits, static_cast<float>(options.map_coarse_m),
                              static_cast<float>(options.map_fine_m), surfaceOptions,
                              static_cast<float>(options.map_overhead_m), dense, std::ref(latest), outFd, outInfo,
                              options.window_log && !options.log_dir.empty() ? options.log_dir + "/windows.bin" : std::string(),
                              options.counts_log && !options.log_dir.empty() ? options.log_dir + "/counts.bin" : std::string(),
                              options.cloud_log && !options.log_dir.empty() ? options.log_dir + "/cloud.bin" : std::string());
    }

    std::uint64_t tracked = 0, valid = 0;
    std::uint32_t epoch = 0;
    bool begun = false, imuInitialised = false;
    int imuCorrections = 0;
    double settledAt = 0.0;
    bool mapPlaced = false, mapTravelled = false;
    Eigen::Vector3f mapBegan = Eigen::Vector3f::Zero();
    std::uint64_t imuSamples = 0, framesWithoutImu = 0;
    unsigned long mapId = 0, originKf = 0;
    double trackMsSum = 0;
    bool gazeFrom = false;
    Sophus::SE3f gazeTcw;
    const bool levelStart = options.level_start && !options.inertial;
    bool worldSet = false;
    double gazeT = 0;
    auto lastReport = std::chrono::steady_clock::now();
    std::uint64_t reportedAt = 0;
    std::uint64_t previewed = 0;
    Frame frame;
    while (!gStop && !slam.isShutDown())
    {
        if (!queue.Pop(frame))
        {
            if (ended)
                break;
            continue;
        }
        const auto& h = frame.header;
        const double t = 1e-9 * static_cast<double>(h.sim_time_ns);
        const auto started = std::chrono::steady_clock::now();
        std::vector<ORB_SLAM3::IMU::Point> since;
        if (options.inertial)
        {
            since = imu.Take(h.pair_id, t);
            imuSamples += since.size();
            if (since.empty() && tracked > 0)
                ++framesWithoutImu;
        }
        cv::Mat hidden;
        float hiddenPart = 0.0f;
        const bool hiding = options.mask_movers && moverMask.At(h.sim_time_ns, hidden, hiddenPart);
        slam.SetMovingMask(hiding ? hidden : cv::Mat());
        if (levelStart && dense && !worldSet)
        {
            dense->SetWorld(EyeInBase(h));
            worldSet = true;
        }
        const Sophus::SE3f Tcw = slam.TrackStereo(frame.left, frame.right, t, since);
        const float trackMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - started).count();
        ++tracked;
        if (options.memory_log && tracked % 130 == 1)
            LogMemory(slam, t);
        trackMsSum += trackMs;
        if (options.preview_hz > 0 && outFd >= 0 && (previewed == 0 || static_cast<double>(h.sim_time_ns - previewed) * 1e-9 >= 1.0 / options.preview_hz))
        {
            previewed = h.sim_time_ns;
            SendPreview(frame.left, slam.GetTrackedKeyPointsUn(), slam.GetTrackedMapPoints(), h.sim_time_ns, outFd, outInfo);
        }
        if (matches.is_open())
        {
            std::size_t held = 0;
            for (ORB_SLAM3::MapPoint* point: slam.GetTrackedMapPoints())
                held += point != nullptr;
            matches << t << ',' << slam.GetTrackingState() << ',' << slam.GetTrackedKeyPointsUn().size() << ',' << held << ','
                    << slam.GetMatchesInliers() << ',' << slam.GetOdometryInliers() << ',' << int(slam.GetOdometryUsed()) << ',' << slam.GetMovingPoints() << ',' << gaze.movedPart.load() << ',' << hiddenPart << ',' << trackMs << std::endl;
        }
        if (slam.GetTrackingState() == ORB_SLAM3::Tracking::OK || slam.GetTrackingState() == ORB_SLAM3::Tracking::OK_KLT)
        {
            if (pointsLog.is_open())
                LogPoints(pointsLog, pointsRecord, h.sim_time_ns, Tcw, slam.GetTrackedKeyPointsUn(), slam.GetTrackedMapPoints());
            trackedPoses.Put(h.sim_time_ns, Tcw);
            constexpr double kLongestGap = 0.5;
            constexpr float kLookAhead = 1.0f, kWidestTurn = 0.6f;
            if (gazeFrom && t > gazeT && t - gazeT < kLongestGap)
            {
                const Eigen::Matrix3f turned = (Tcw * gazeTcw.inverse()).rotationMatrix();
                const float rate = std::atan2(-turned(0, 2), turned(2, 2)) / static_cast<float>(t - gazeT);
                gaze.Turning(std::tan(std::min(std::max(rate * kLookAhead, -kWidestTurn), kWidestTurn)));
            }
            gazeFrom = true;
            gazeTcw = Tcw;
            gazeT = t;
            if (dense)
                dense->LookAt(gaze.Right(), 0.0f);
        }
        else
            gazeFrom = false;

        bridge::Pose pose;
        pose.state = static_cast<std::int16_t>(slam.GetTrackingState());
        pose.tick = h.tick;
        pose.sim_time_ns = h.sim_time_ns;
        pose.seq = h.seq;
        pose.track_ms = trackMs;
        pose.dropped = queue.Dropped();
        if (ORB_SLAM3::Map* map = slam.GetAtlas()->GetCurrentMap())
        {
            pose.map_id = static_cast<std::uint32_t>(map->GetId());
            pose.keyframes = static_cast<std::uint32_t>(map->KeyFramesInMap());
            const bool tracking = pose.state == ORB_SLAM3::Tracking::OK || pose.state == ORB_SLAM3::Tracking::OK_KLT;
            const bool initialised = levelStart || (options.inertial && map->isImuInitialized());
            const int corrections = initialised && !levelStart ? int(map->GetIniertialBA1()) + int(map->GetIniertialBA2()) + int(map->GetInertialTurned()) : 0;
            if (tracking && (!begun || map->GetId() != mapId || map->GetInitKFid() != originKf ||
                             initialised != imuInitialised || corrections != imuCorrections))
            {
                if (begun)
                    ++epoch;
                if (corrections > imuCorrections)
                    settledAt = t + options.map_settle_s;
                imuCorrections = corrections;
                if (!begun || map->GetId() != mapId || map->GetInitKFid() != originKf)
                    mapPlaced = mapTravelled = false;
                begun = true;
                mapId = map->GetId();
                originKf = map->GetInitKFid();
                imuInitialised = initialised;
            }
            if (initialised)
                pose.flags |= bridge::kImuInitialised;
        }
        pose.epoch = epoch;
        if (slam.MapChanged())
            pose.flags |= bridge::kMapChanged;
        if (pose.state == ORB_SLAM3::Tracking::OK || pose.state == ORB_SLAM3::Tracking::OK_KLT)
        {
            const Sophus::SE3f eye = EyeInBase(h);
            const Sophus::SE3f base =
                (pose.flags & bridge::kImuInitialised) && !levelStart ? Tcw.inverse() * eye.inverse() : eye * Tcw.inverse() * eye.inverse();
            const Eigen::Vector3f camera = Tcw.inverse().translation();
            if (!mapPlaced)
            {
                mapPlaced = true;
                mapBegan = camera;
            }
            if (pose.flags & bridge::kImuInitialised)
                mapTravelled = mapTravelled || (camera - mapBegan).norm() >= options.map_after_m;
            else
                mapBegan = camera;
            {
                std::lock_guard<std::mutex> lock(latest.mutex);
                latest.travelled = mapTravelled && t >= settledAt;
                latest.valid = true;
                latest.t = t;
                latest.base = base;
                latest.sim_time_ns = h.sim_time_ns;
                latest.epoch = pose.epoch;
                latest.upright = (pose.flags & bridge::kImuInitialised) != 0;
            }
            const Eigen::Vector3f p = base.translation();
            const Eigen::Quaternionf q = base.unit_quaternion();
            pose.flags |= bridge::kPoseValid;
            pose.position = {p.x(), p.y(), p.z()};
            pose.orientation = {q.x(), q.y(), q.z(), q.w()};
            ++valid;
            if (tum.is_open())
            {
                tum << std::setprecision(6) << t << ' ' << std::setprecision(5) << p.x() << ' ' << p.y() << ' ' << p.z()
                    << ' ' << std::setprecision(7) << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << ' '
                    << pose.epoch << '\n';
            }
        }
        const auto packed = bridge::PackPose(pose);
        if (outFd >= 0)
            sendto(outFd, packed.data(), packed.size(), 0, outInfo->ai_addr, outInfo->ai_addrlen);

        const auto now = std::chrono::steady_clock::now();
        if (now - lastReport > std::chrono::seconds(5))
        {
            const double seconds = std::chrono::duration<double>(now - lastReport).count();
            std::cout << "[Bridge] t " << std::fixed << std::setprecision(1) << t << " s, "
                      << static_cast<double>(tracked - reportedAt) / seconds << " frames/s, state " << pose.state
                      << ", map " << pose.map_id << " (frame " << pose.epoch << ") with " << pose.keyframes
                      << " keyframes, tracking "
                      << trackMsSum / static_cast<double>(tracked) << " ms mean, " << pose.dropped << " skipped";
            if (options.inertial)
            {
                std::cout << ", IMU " << (imuInitialised ? "initialised, " : "not initialised, ")
                          << static_cast<double>(imuSamples) / static_cast<double>(tracked) << " samples a frame, "
                          << framesWithoutImu << " frames without";
            }
            std::cout << std::endl;
            lastReport = now;
            reportedAt = tracked;
        }
    }

    gStop = true;
    reader.join();
    if (ahead.joinable())
        ahead.join();
    if (windows.joinable())
        windows.join();
    if (watch.joinable())
        watch.join();
    std::cout << "[Bridge] " << tracked << " frames tracked, " << valid << " with a pose, " << queue.Dropped()
              << " skipped, the map frame begun again " << epoch << " times" << std::endl;
    if (!slam.isShutDown())
        slam.Shutdown();
    if (outFd >= 0)
        close(outFd);
    freeaddrinfo(outInfo);
    return 0;
}
