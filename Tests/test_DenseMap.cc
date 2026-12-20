// Unit tests for dense_mapping::DenseMap (include/DenseMap.h).
//
// The module depends only on Eigen, so these build without ORB-SLAM3,
// OpenCV or Pangolin, like the other tests in this directory.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "DenseMap.h"

using namespace dense_mapping;

namespace {

const Intrinsics kK{366.6667f, 366.6667f, 480.0f, 300.0f};
constexpr int kW = 960;
constexpr int kH = 600;

std::vector<float> flatDepth(float z, int w = kW, int h = kH)
{ return std::vector<float>(static_cast<std::size_t>(w) * h, z); }

DepthFrame frameOf(const std::vector<float>& d, const DenseConfig& cfg, int w = kW, int h = kH)
{ return decimate_depth_f32(d.data(), w, h, static_cast<std::size_t>(w) * sizeof(float), kK, cfg); }

Pose makePose(float tx, float ty, float tz, float yaw_deg = 0.0f)
{
    Pose T = Pose::Identity();
    T.linear() = Eigen::AngleAxisf(yaw_deg * 3.14159265f / 180.0f, Eigen::Vector3f::UnitY()).toRotationMatrix();
    T.translation() = Eigen::Vector3f(tx, ty, tz);
    return T;
}

// Sorted list of points, for order-independent comparison.
std::vector<std::array<float, 3>> sortedPoints(const DenseMap& m)
{
    std::vector<float> xyz;
    m.extract_points(xyz);
    std::vector<std::array<float, 3>> pts(xyz.size() / 3);
    for (std::size_t i = 0; i < pts.size(); ++i)
        pts[i] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    std::sort(pts.begin(), pts.end());
    return pts;
}

// A depth image with structure, so that poses matter in every axis.
std::vector<float> wavyDepth(unsigned seed)
{
    std::vector<float> d(static_cast<std::size_t>(kW) * kH);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> phase(0.0f, 6.28f);
    const float p0 = phase(rng), p1 = phase(rng);
    for (int v = 0; v < kH; ++v)
        for (int u = 0; u < kW; ++u)
            d[static_cast<std::size_t>(v) * kW + u] =
                2.5f + 0.8f * std::sin(0.01f * static_cast<float>(u) + p0)
                + 0.5f * std::cos(0.013f * static_cast<float>(v) + p1);
    return d;
}

} // namespace

// ---------------------------------------------------------------- decimation

TEST(Decimate, GridSizeAndSampling)
{
    DenseConfig cfg;
    cfg.decimation = 4;
    const DepthFrame f = frameOf(flatDepth(2.0f), cfg);
    EXPECT_EQ(f.width, 240);
    EXPECT_EQ(f.height, 150);
    EXPECT_EQ(f.stride, 4);
    EXPECT_EQ(f.offset, 2);
    EXPECT_EQ(f.valid, 240u * 150u);
    for (std::uint16_t mm: f.depth_mm)
        EXPECT_EQ(mm, 2000);
}

TEST(Decimate, NonDivisibleSizeStaysInBounds)
{
    DenseConfig cfg;
    cfg.decimation = 4;
    // 10 x 7: sampled columns 2, 6 and rows 2, 6.
    const DepthFrame f = frameOf(flatDepth(1.0f, 10, 7), cfg, 10, 7);
    EXPECT_EQ(f.width, 2);
    EXPECT_EQ(f.height, 2);
    EXPECT_EQ(f.valid, 4u);
}

TEST(Decimate, PicksTheBlockCentrePixel)
{
    DenseConfig cfg;
    cfg.decimation = 4;
    std::vector<float> d = flatDepth(1.0f, 8, 8);
    d[2 * 8 + 6] = 3.0f; // row 2, col 6 -> grid (0, 1)
    const DepthFrame f = frameOf(d, cfg, 8, 8);
    ASSERT_EQ(f.width, 2);
    EXPECT_EQ(f.depth_mm[0], 1000);
    EXPECT_EQ(f.depth_mm[1], 3000);
}

TEST(Decimate, InvalidAndOutOfRangeBecomeZero)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    cfg.min_depth_m = 0.5f;
    cfg.max_depth_m = 5.0f;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> d = {nan, inf, -1.0f, 0.0f, 0.4f, 0.5f, 5.0f, 5.1f};
    const DepthFrame f = decimate_depth_f32(d.data(), 8, 1, 8 * sizeof(float), kK, cfg);
    const std::vector<std::uint16_t> want = {0, 0, 0, 0, 0, 500, 5000, 0};
    EXPECT_EQ(f.depth_mm, want);
    EXPECT_EQ(f.valid, 2u);
}

TEST(Decimate, MaxDepthIsCappedAtWhatSixteenBitsHold)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    cfg.max_depth_m = 1000.0f;
    const std::vector<float> d = {65.0f, 70.0f};
    const DepthFrame f = decimate_depth_f32(d.data(), 2, 1, 2 * sizeof(float), kK, cfg);
    EXPECT_EQ(f.depth_mm[0], 65000);
    EXPECT_EQ(f.depth_mm[1], 0);
}

TEST(Decimate, SixteenBitMillimetres)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    cfg.min_depth_m = 0.5f;
    cfg.max_depth_m = 5.0f;
    const std::vector<std::uint16_t> d = {0, 499, 500, 2345, 5000, 5001};
    const DepthFrame f = decimate_depth_u16(d.data(), 6, 1, 6 * sizeof(std::uint16_t), kK, cfg);
    const std::vector<std::uint16_t> want = {0, 0, 500, 2345, 5000, 0};
    EXPECT_EQ(f.depth_mm, want);
}

TEST(Decimate, DepthBesideAStepIsDropped)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    cfg.depth_edge = 0.03f;
    const std::vector<float> d = {2.0f, 2.02f, 2.04f, 3.0f, 3.02f, 3.04f};
    const DepthFrame f = decimate_depth_f32(d.data(), 6, 1, 6 * sizeof(float), kK, cfg);
    const std::vector<std::uint16_t> want = {2000, 2020, 0, 0, 3020, 3040};
    EXPECT_EQ(f.depth_mm, want);
    EXPECT_EQ(f.valid, 4u);
}

TEST(Decimate, AStepInTheRowAboveOrBelowDropsADepth)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    cfg.depth_edge = 0.03f;
    const std::vector<std::uint16_t> d = {2000, 2000, 2000, 2010, 2500, 2010, 2020, 2020, 2020};
    const DepthFrame f = decimate_depth_u16(d.data(), 3, 3, 3 * sizeof(std::uint16_t), kK, cfg);
    const std::vector<std::uint16_t> want = {2000, 0, 2000, 0, 0, 0, 2020, 0, 2020};
    EXPECT_EQ(f.depth_mm, want);
}

TEST(Decimate, AStepIsLookedForInTheSourcePictureNotBetweenKeptPixels)
{
    DenseConfig cfg;
    cfg.decimation = 4;
    cfg.depth_edge = 0.03f;
    std::vector<float> d(8 * 4);
    for (int v = 0; v < 4; ++v)
        for (int u = 0; u < 8; ++u)
            d[v * 8 + u] = u < 4 ? 2.0f : 3.0f;
    const DepthFrame f = decimate_depth_f32(d.data(), 8, 4, 8 * sizeof(float), kK, cfg);
    const std::vector<std::uint16_t> want = {2000, 3000};
    EXPECT_EQ(f.depth_mm, want);
}

TEST(Decimate, AHoleBesideADepthIsNoStep)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    cfg.depth_edge = 0.03f;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> d = {nan, 2.0f, 0.0f, 2.01f, 100.0f};
    const DepthFrame f = decimate_depth_f32(d.data(), 5, 1, 5 * sizeof(float), kK, cfg);
    const std::vector<std::uint16_t> want = {0, 2000, 0, 0, 0};
    EXPECT_EQ(f.depth_mm, want);
}

TEST(Decimate, GroundSeenAtAShallowAngleIsKept)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    cfg.depth_edge = 0.03f;
    const float f_px = 363.0f, eye = 0.56f;
    std::vector<float> d;
    for (int v = 50; v < 400; ++v)
        d.push_back(f_px * eye / static_cast<float>(v));
    const DepthFrame f = decimate_depth_f32(d.data(), 1, static_cast<int>(d.size()), sizeof(float), kK, cfg);
    EXPECT_EQ(f.valid, d.size());
}

TEST(Decimate, RespectsRowStepPadding)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    // Two rows of 2 pixels, each padded to 3 floats.
    const std::vector<float> d = {1.0f, 2.0f, 99.0f, 3.0f, 4.0f, 99.0f};
    const DepthFrame f = decimate_depth_f32(d.data(), 2, 2, 3 * sizeof(float), kK, cfg);
    const std::vector<std::uint16_t> want = {1000, 2000, 3000, 4000};
    EXPECT_EQ(f.depth_mm, want);
}

TEST(Decimate, NullOrEmptyInputGivesEmptyFrame)
{
    DenseConfig cfg;
    EXPECT_TRUE(decimate_depth_f32(nullptr, 10, 10, 40, kK, cfg).empty());
    const std::vector<float> d(4, 1.0f);
    EXPECT_TRUE(decimate_depth_f32(d.data(), 0, 2, 0, kK, cfg).empty());
}

// ------------------------------------------------------------------ geometry

TEST(DenseMap, BackProjectsThePrincipalRayAlongZ)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    cfg.voxel_size_m = 0.05f;
    // One valid pixel at the principal point, 2 m away.
    std::vector<float> d = flatDepth(0.0f);
    d[300 * kW + 480] = 2.0f;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(d, cfg)));
    std::vector<float> xyz;
    ASSERT_EQ(m.extract_points(xyz), 1u);
    EXPECT_NEAR(xyz[0], 0.0f, 1e-5f);
    EXPECT_NEAR(xyz[1], 0.0f, 1e-5f);
    EXPECT_NEAR(xyz[2], 2.0f, 1e-5f);
}

TEST(DenseMap, OffAxisPixelUsesIntrinsics)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    std::vector<float> d = flatDepth(0.0f);
    const int u = 700, v = 100;
    d[static_cast<std::size_t>(v) * kW + u] = 3.0f;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(d, cfg)));
    std::vector<float> xyz;
    ASSERT_EQ(m.extract_points(xyz), 1u);
    EXPECT_NEAR(xyz[0], (static_cast<float>(u) - kK.cx) / kK.fx * 3.0f, 1e-4f);
    EXPECT_NEAR(xyz[1], (static_cast<float>(v) - kK.cy) / kK.fy * 3.0f, 1e-4f);
    EXPECT_NEAR(xyz[2], 3.0f, 1e-4f);
}

TEST(DenseMap, PoseIsWorldFromCamera)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    std::vector<float> d = flatDepth(0.0f);
    d[300 * kW + 480] = 2.0f;
    DenseMap m(cfg);
    // Camera at (10, 0, 0), yawed +90 deg about Y: camera +Z maps to world +X.
    ASSERT_TRUE(m.insert_keyframe(1, makePose(10.0f, 0.0f, 0.0f, 90.0f), frameOf(d, cfg)));
    std::vector<float> xyz;
    ASSERT_EQ(m.extract_points(xyz), 1u);
    EXPECT_NEAR(xyz[0], 12.0f, 1e-4f);
    EXPECT_NEAR(xyz[1], 0.0f, 1e-4f);
    EXPECT_NEAR(xyz[2], 0.0f, 1e-4f);
}

TEST(DenseMap, FlatWallStaysFlatAndIsDownsampled)
{
    DenseConfig cfg;
    cfg.decimation = 4;
    cfg.voxel_size_m = 0.05f;
    DenseMap m(cfg);
    const DepthFrame f = frameOf(flatDepth(2.0f), cfg);
    const std::size_t samples = f.valid;
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), f));
    std::vector<float> xyz;
    const std::size_t n = m.extract_points(xyz);
    EXPECT_GT(n, 0u);
    EXPECT_LE(n, samples);
    for (std::size_t i = 0; i < n; ++i)
        EXPECT_NEAR(xyz[3 * i + 2], 2.0f, 1e-3f);
    // The wall spans (960/366.67)*2 m by (600/366.67)*2 m; at 5 cm voxels
    // that is about 105 x 66 cells.
    EXPECT_GT(n, 5000u);
    EXPECT_LT(n, 9000u);
}

TEST(DenseMap, CentroidStaysInsideItsVoxel)
{
    DenseConfig cfg;
    cfg.decimation = 2;
    cfg.voxel_size_m = 0.1f;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, makePose(0.3f, -0.2f, 0.1f, 17.0f), frameOf(wavyDepth(1), cfg)));
    std::vector<float> xyz;
    const std::size_t n = m.extract_points(xyz);
    ASSERT_EQ(n, m.num_voxels());
    // Distinct voxels give distinct cells: no two outputs share a cell.
    std::vector<std::array<long, 3>> cells(n);
    for (std::size_t i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a)
            cells[i][a] = static_cast<long>(std::floor(xyz[3 * i + a] / 0.1f + 1e-3f));
    std::sort(cells.begin(), cells.end());
    const std::size_t dup = static_cast<std::size_t>(cells.end() - std::unique(cells.begin(), cells.end()));
    // A centroid can sit exactly on a face, so allow a tiny number of ties.
    EXPECT_LT(dup, n / 100 + 1);
}

// ----------------------------------------------------------------- lifecycle

TEST(DenseMap, InsertRejectsDuplicatesAndEmptyFrames)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    EXPECT_TRUE(m.insert_keyframe(7, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    const std::size_t voxels = m.num_voxels();
    const std::uint64_t rev = m.revision();
    EXPECT_FALSE(m.insert_keyframe(7, makePose(1, 0, 0), frameOf(flatDepth(3.0f), cfg)));
    EXPECT_FALSE(m.insert_keyframe(8, Pose::Identity(), frameOf(flatDepth(0.0f), cfg)));
    EXPECT_EQ(m.num_keyframes(), 1u);
    EXPECT_EQ(m.num_voxels(), voxels);
    EXPECT_EQ(m.revision(), rev);
    EXPECT_FALSE(m.has_keyframe(8));
}

TEST(DenseMap, RemoveLeavesNothingBehind)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, makePose(0.1f, 0.2f, 0.3f, 25.0f), frameOf(wavyDepth(2), cfg)));
    EXPECT_GT(m.num_voxels(), 0u);
    EXPECT_TRUE(m.remove_keyframe(1));
    EXPECT_EQ(m.num_voxels(), 0u);
    EXPECT_EQ(m.num_keyframes(), 0u);
    EXPECT_EQ(m.num_active_keyframes(), 0u);
    EXPECT_FALSE(m.remove_keyframe(1));
}

TEST(DenseMap, RemovingOneOfTwoLeavesExactlyTheOther)
{
    DenseConfig cfg;
    const Pose Ta = makePose(0.0f, 0.0f, 0.0f, 5.0f);
    const Pose Tb = makePose(0.2f, 0.05f, 0.1f, -8.0f); // heavily overlapping view

    DenseMap both(cfg);
    ASSERT_TRUE(both.insert_keyframe(1, Ta, frameOf(wavyDepth(3), cfg)));
    ASSERT_TRUE(both.insert_keyframe(2, Tb, frameOf(wavyDepth(4), cfg)));
    ASSERT_TRUE(both.remove_keyframe(2));

    DenseMap only(cfg);
    ASSERT_TRUE(only.insert_keyframe(1, Ta, frameOf(wavyDepth(3), cfg)));

    const auto a = sortedPoints(both);
    const auto b = sortedPoints(only);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(a[i][k], b[i][k], 1e-4f);
}

TEST(DenseMap, ClearResetsEverything)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    const std::uint64_t rev = m.revision();
    m.clear();
    EXPECT_EQ(m.num_voxels(), 0u);
    EXPECT_EQ(m.num_keyframes(), 0u);
    EXPECT_EQ(m.num_active_keyframes(), 0u);
    EXPECT_GT(m.revision(), rev);
    // The id is free again.
    EXPECT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
}

TEST(DenseMap, AKeyframeStowedAndPutInAgainGivesTheSameMap)
{
    DenseConfig cfg;
    const Pose Ta = makePose(0.0f, 0.0f, 0.0f, 5.0f);
    const Pose Tb = makePose(0.2f, 0.05f, 0.1f, -8.0f);
    const std::string path = ::testing::TempDir() + "dense_map_stow.bin";

    DenseMap kept(cfg);
    ASSERT_TRUE(kept.insert_keyframe(1, Ta, frameOf(wavyDepth(3), cfg)));
    ASSERT_TRUE(kept.insert_keyframe(2, Tb, frameOf(wavyDepth(4), cfg)));

    DenseMap m(cfg);
    ASSERT_TRUE(m.stow_to(path));
    ASSERT_TRUE(m.insert_keyframe(1, Ta, frameOf(wavyDepth(3), cfg)));
    ASSERT_TRUE(m.insert_keyframe(2, Tb, frameOf(wavyDepth(4), cfg)));
    for (int round = 0; round < 2; ++round)
    {
        ASSERT_TRUE(m.set_active(1, false));
        ASSERT_TRUE(m.set_active(2, false));
        EXPECT_EQ(m.num_stowed(), 2u);
        EXPECT_EQ(m.num_voxels(), 0u);
        ASSERT_TRUE(m.set_active(2, true));
        ASSERT_TRUE(m.set_active(1, true));
        EXPECT_EQ(m.num_stowed(), 0u);
    }

    const auto a = sortedPoints(m);
    const auto b = sortedPoints(kept);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(a[i][k], b[i][k], 1e-4f);
    std::remove(path.c_str());
}

TEST(DenseMap, WithNoStowFileAKeyframeOutOfTheGridKeepsItsDepth)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(wavyDepth(5), cfg)));
    const std::size_t voxels = m.num_voxels();
    ASSERT_TRUE(m.set_active(1, false));
    EXPECT_EQ(m.num_stowed(), 0u);
    ASSERT_TRUE(m.set_active(1, true));
    EXPECT_EQ(m.num_voxels(), voxels);
}

// -------------------------------------------------------------- pose changes

TEST(DenseMap, SmallPoseChangeIsIgnored)
{
    DenseConfig cfg;
    cfg.reintegrate_trans_m = 0.02f;
    cfg.reintegrate_rot_deg = 0.25f;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    const std::uint64_t rev = m.revision();
    EXPECT_FALSE(m.update_pose(1, makePose(0.01f, 0.0f, 0.0f, 0.1f)));
    EXPECT_EQ(m.revision(), rev);
    EXPECT_FALSE(m.update_pose(99, Pose::Identity())); // unknown id
}

TEST(DenseMap, TranslationBeyondThresholdReintegrates)
{
    DenseConfig cfg;
    cfg.reintegrate_trans_m = 0.02f;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    EXPECT_TRUE(m.update_pose(1, makePose(0.0f, 0.0f, 1.0f)));
    std::vector<float> xyz;
    const std::size_t n = m.extract_points(xyz);
    ASSERT_GT(n, 0u);
    for (std::size_t i = 0; i < n; ++i)
        EXPECT_NEAR(xyz[3 * i + 2], 3.0f, 1e-3f);
}

TEST(DenseMap, RotationBeyondThresholdReintegrates)
{
    DenseConfig cfg;
    cfg.reintegrate_trans_m = 10.0f; // translation alone would never trigger
    cfg.reintegrate_rot_deg = 0.25f;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    EXPECT_FALSE(m.update_pose(1, makePose(0, 0, 0, 0.2f)));
    EXPECT_TRUE(m.update_pose(1, makePose(0, 0, 0, 1.0f)));
}

TEST(DenseMap, SubThresholdDriftIsMeasuredFromTheIntegratedPose)
{
    // Many small steps must eventually trigger: the comparison is against
    // the pose the keyframe was last integrated at, not the last one seen.
    DenseConfig cfg;
    cfg.reintegrate_trans_m = 0.02f;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    EXPECT_FALSE(m.update_pose(1, makePose(0.015f, 0, 0)));
    EXPECT_TRUE(m.update_pose(1, makePose(0.030f, 0, 0)));
}

TEST(DenseMap, ZeroThresholdsReintegrateOnAnyChangeButNotOnNone)
{
    DenseConfig cfg;
    cfg.reintegrate_trans_m = 0.0f;
    cfg.reintegrate_rot_deg = 0.0f;
    DenseMap m(cfg);
    const Pose T = makePose(0.1f, 0.2f, 0.3f, 10.0f);
    ASSERT_TRUE(m.insert_keyframe(1, T, frameOf(flatDepth(2.0f), cfg)));
    EXPECT_FALSE(m.update_pose(1, T));
    EXPECT_TRUE(m.update_pose(1, makePose(0.1001f, 0.2f, 0.3f, 10.0f)));
}

TEST(DenseMap, ReintegratedMapEqualsFreshMapAtTheNewPose)
{
    DenseConfig cfg;
    const Pose T1 = makePose(0.0f, 0.0f, 0.0f, 0.0f);
    const Pose T2 = makePose(0.4f, -0.1f, 0.25f, 12.0f);

    DenseMap moved(cfg);
    ASSERT_TRUE(moved.insert_keyframe(1, T1, frameOf(wavyDepth(5), cfg)));
    ASSERT_TRUE(moved.update_pose(1, T2));

    DenseMap fresh(cfg);
    ASSERT_TRUE(fresh.insert_keyframe(1, T2, frameOf(wavyDepth(5), cfg)));

    const auto a = sortedPoints(moved);
    const auto b = sortedPoints(fresh);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(a[i][k], b[i][k], 1e-5f);
}

// A level camera `height` over flat ground at z = 0, looking along x with z up, and what it sees of the ground.
Pose levelPose(float x, float y, float z)
{
    Pose T = Pose::Identity();
    T.linear() << 0.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f;
    T.translation() = Eigen::Vector3f(x, y, z);
    return T;
}

std::vector<float> groundDepth(float height)
{
    std::vector<float> d(static_cast<std::size_t>(kW) * kH, 0.0f);
    for (int v = 0; v < kH; ++v)
    {
        const float yn = (static_cast<float>(v) - kK.cy) / kK.fy;
        if (yn > 0.07f)
            for (int u = 0; u < kW; ++u)
                d[static_cast<std::size_t>(v) * kW + u] = height / yn;
    }
    return d;
}

std::pair<float, float> heights(const DenseMap& m)
{
    std::vector<float> xyz;
    m.extract_points(xyz);
    float low = 1e9f, high = -1e9f;
    for (std::size_t i = 2; i < xyz.size(); i += 3)
    {
        low = std::min(low, xyz[i]);
        high = std::max(high, xyz[i]);
    }
    return {low, high};
}

TEST(DenseMap, AKeyframePlacedLowLaysASecondGroundUnderTheFirst)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, levelPose(0.0f, 0.0f, 0.5f), frameOf(groundDepth(0.5f), cfg)));
    ASSERT_TRUE(m.insert_keyframe(2, levelPose(0.5f, 0.0f, 0.28f), frameOf(groundDepth(0.5f), cfg)));
    EXPECT_LT(heights(m).first, -0.2f);
    EXPECT_EQ(m.num_settled(), 0u);
}

TEST(DenseMap, SettledItLiesOnTheGroundTheMapHolds)
{
    DenseConfig cfg;
    cfg.settle = true;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, levelPose(0.0f, 0.0f, 0.5f), frameOf(groundDepth(0.5f), cfg)));
    ASSERT_TRUE(m.insert_keyframe(2, levelPose(0.5f, 0.0f, 0.28f), frameOf(groundDepth(0.5f), cfg)));
    const auto span = heights(m);
    EXPECT_GT(span.first, -0.03f);
    EXPECT_LT(span.second, 0.03f);
    EXPECT_EQ(m.num_settled(), 1u);
    EXPECT_NEAR(m.most_settled_m(), 0.22f, 0.02f);
}

TEST(DenseMap, AScanThatAgreesIsLeftWhereItIs)
{
    DenseConfig cfg;
    cfg.settle = true;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, levelPose(0.0f, 0.0f, 0.5f), frameOf(groundDepth(0.5f), cfg)));
    ASSERT_TRUE(m.insert_keyframe(2, levelPose(0.5f, 0.0f, 0.52f), frameOf(groundDepth(0.5f), cfg)));
    EXPECT_EQ(m.num_settled(), 0u);
}

TEST(DenseMap, ASettledKeyframeComesOutAsItWentIn)
{
    DenseConfig cfg;
    cfg.settle = true;
    DenseMap both(cfg), one(cfg);
    ASSERT_TRUE(both.insert_keyframe(1, levelPose(0.0f, 0.0f, 0.5f), frameOf(groundDepth(0.5f), cfg)));
    ASSERT_TRUE(both.insert_keyframe(2, levelPose(0.5f, 0.0f, 0.28f), frameOf(groundDepth(0.5f), cfg)));
    ASSERT_TRUE(both.remove_keyframe(2));
    ASSERT_TRUE(one.insert_keyframe(1, levelPose(0.0f, 0.0f, 0.5f), frameOf(groundDepth(0.5f), cfg)));
    const auto a = sortedPoints(both);
    const auto b = sortedPoints(one);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(a[i][k], b[i][k], 1e-4f);
}

TEST(DenseMap, LoopClosureStyleCorrectionOfManyKeyframes)
{
    // Ten keyframes integrated along a drifting trajectory, then all
    // corrected: the result must match integrating at the corrected poses.
    DenseConfig cfg;
    cfg.decimation = 8;
    DenseMap moved(cfg), fresh(cfg);
    for (int i = 0; i < 10; ++i)
    {
        const float f = static_cast<float>(i);
        const Pose drift = makePose(0.3f * f, 0.02f * f, 0.05f * f, 3.0f * f);
        ASSERT_TRUE(moved.insert_keyframe(static_cast<std::uint64_t>(i), drift, frameOf(wavyDepth(10 + i), cfg)));
    }
    for (int i = 0; i < 10; ++i)
    {
        const float f = static_cast<float>(i);
        const Pose corrected = makePose(0.28f * f, 0.0f, 0.0f, 2.5f * f);
        if (i > 0)
        {
            EXPECT_TRUE(moved.update_pose(static_cast<std::uint64_t>(i), corrected));
        }
        ASSERT_TRUE(fresh.insert_keyframe(static_cast<std::uint64_t>(i), corrected, frameOf(wavyDepth(10 + i), cfg)));
    }
    const auto a = sortedPoints(moved);
    const auto b = sortedPoints(fresh);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(a[i][k], b[i][k], 1e-4f);
}

// ------------------------------------------------------------ active / inactive

TEST(DenseMap, InactiveKeyframeKeepsDepthButLeavesTheGrid)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(wavyDepth(6), cfg)));
    const auto before = sortedPoints(m);
    EXPECT_TRUE(m.set_active(1, false));
    EXPECT_FALSE(m.set_active(1, false)); // already inactive
    EXPECT_EQ(m.num_voxels(), 0u);
    EXPECT_EQ(m.num_keyframes(), 1u);
    EXPECT_EQ(m.num_active_keyframes(), 0u);
    EXPECT_FALSE(m.is_active(1));
    EXPECT_TRUE(m.set_active(1, true));
    const auto after = sortedPoints(m);
    ASSERT_EQ(before.size(), after.size());
    for (std::size_t i = 0; i < before.size(); ++i)
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(before[i][k], after[i][k], 1e-5f);
}

TEST(DenseMap, InsertInactiveContributesNothing)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg), /*active=*/false));
    EXPECT_EQ(m.num_voxels(), 0u);
    EXPECT_EQ(m.num_active_keyframes(), 0u);
    EXPECT_TRUE(m.has_keyframe(1));
}

TEST(DenseMap, InactiveKeyframeTakesNewPoseWithoutTouchingGrid)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg), false));
    const std::uint64_t rev = m.revision();
    EXPECT_FALSE(m.update_pose(1, makePose(0, 0, 1.0f)));
    EXPECT_EQ(m.revision(), rev);
    EXPECT_TRUE(m.set_active(1, true));
    std::vector<float> xyz;
    const std::size_t n = m.extract_points(xyz);
    ASSERT_GT(n, 0u);
    for (std::size_t i = 0; i < n; ++i)
        EXPECT_NEAR(xyz[3 * i + 2], 3.0f, 1e-3f); // integrated at the updated pose
}

TEST(DenseMap, RemovingAnInactiveKeyframeDoesNotDisturbOthers)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    ASSERT_TRUE(m.insert_keyframe(2, Pose::Identity(), frameOf(flatDepth(2.0f), cfg), false));
    const std::size_t voxels = m.num_voxels();
    EXPECT_TRUE(m.remove_keyframe(2));
    EXPECT_EQ(m.num_voxels(), voxels);
    EXPECT_EQ(m.num_active_keyframes(), 1u);
}

// ------------------------------------------------------------------- output

TEST(DenseMap, MinVoxelPointsFiltersThinVoxels)
{
    DenseConfig loose;
    loose.min_voxel_points = 1;
    DenseConfig strict = loose;
    strict.min_voxel_points = 3;

    DenseMap a(loose), b(strict);
    ASSERT_TRUE(a.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), loose)));
    ASSERT_TRUE(b.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), strict)));
    std::vector<float> xa, xb;
    const std::size_t na = a.extract_points(xa);
    const std::size_t nb = b.extract_points(xb);
    EXPECT_EQ(a.num_voxels(), b.num_voxels());
    EXPECT_LT(nb, na);

    // A second identical view doubles every count, so more voxels pass.
    ASSERT_TRUE(b.insert_keyframe(2, Pose::Identity(), frameOf(flatDepth(2.0f), strict)));
    std::vector<float> xb2;
    EXPECT_GT(b.extract_points(xb2), nb);
}

TEST(DenseMap, RevisionAdvancesOnlyWhenTheGridChanges)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    const std::uint64_t r0 = m.revision();
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    const std::uint64_t r1 = m.revision();
    EXPECT_GT(r1, r0);
    std::vector<float> xyz;
    m.extract_points(xyz);
    EXPECT_EQ(m.revision(), r1);
    EXPECT_TRUE(m.update_pose(1, makePose(1, 0, 0)));
    const std::uint64_t r2 = m.revision();
    EXPECT_GT(r2, r1);
    EXPECT_TRUE(m.remove_keyframe(1));
    EXPECT_GT(m.revision(), r2);
}

TEST(DenseMap, FarFromOriginKeepsMillimetrePrecision)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    std::vector<float> d = flatDepth(0.0f);
    d[300 * kW + 480] = 2.0f;
    DenseMap m(cfg);
    for (std::uint64_t i = 0; i < 50; ++i) // 50 coincident points
        ASSERT_TRUE(m.insert_keyframe(i, makePose(900.0f, -400.0f, 250.0f), frameOf(d, cfg)));
    std::vector<float> xyz;
    ASSERT_EQ(m.extract_points(xyz), 1u);
    EXPECT_NEAR(xyz[0], 900.0f, 1e-3f);
    EXPECT_NEAR(xyz[1], -400.0f, 1e-3f);
    EXPECT_NEAR(xyz[2], 252.0f, 1e-3f);
}

TEST(DenseMap, ChurnDoesNotLeakVoxels)
{
    DenseConfig cfg;
    cfg.decimation = 8;
    DenseMap m(cfg);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> tr(-2.0f, 2.0f), yaw(-40.0f, 40.0f);
    for (std::uint64_t i = 0; i < 20; ++i)
        ASSERT_TRUE(m.insert_keyframe(i, makePose(tr(rng), tr(rng), tr(rng), yaw(rng)),
                                      frameOf(wavyDepth(static_cast<unsigned>(100 + i)), cfg)));
    for (int round = 0; round < 5; ++round)
        for (std::uint64_t i = 0; i < 20; ++i)
        {
            m.update_pose(i, makePose(tr(rng), tr(rng), tr(rng), yaw(rng)));
            if ((i + round) % 3 == 0)
                m.set_active(i, !m.is_active(i));
        }
    for (std::uint64_t i = 0; i < 20; ++i)
        EXPECT_TRUE(m.remove_keyframe(i));
    EXPECT_EQ(m.num_voxels(), 0u);
    EXPECT_EQ(m.num_active_keyframes(), 0u);
}

TEST(DenseMap, SavePlyWritesHeaderAndPayload)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    std::vector<float> xyz;
    const std::size_t n = m.extract_points(xyz);

    const std::string path = ::testing::TempDir() + "dense_map_test.ply";
    ASSERT_TRUE(m.save_ply(path));
    std::ifstream in(path, std::ios::binary);
    ASSERT_TRUE(in.good());
    std::string line, header;
    std::size_t declared = 0;
    while (std::getline(in, line))
    {
        header += line + "\n";
        if (line.rfind("element vertex ", 0) == 0)
            declared = static_cast<std::size_t>(std::stoul(line.substr(15)));
        if (line == "end_header")
            break;
    }
    EXPECT_EQ(declared, n);
    EXPECT_NE(header.find("format binary_little_endian 1.0"), std::string::npos);
    std::vector<char> payload((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    EXPECT_EQ(payload.size(), n * 3 * sizeof(float));
    in.close();
    std::remove(path.c_str());

    EXPECT_FALSE(m.save_ply("/nonexistent_dir_for_dense_map_test/x.ply"));
}

// The flat voxel table must behave exactly like a std::unordered_map under
// random insert / update / erase, including across growth and with the
// probe runs that erase has to repair.
TEST(VoxelTable, MatchesUnorderedMapUnderRandomChurn)
{
    dense_mapping::VoxelTable table;
    std::unordered_map<std::uint64_t, std::uint32_t> ref;
    std::mt19937_64 rng(1234);
    // A small key range forces collisions, repeats and erases of present keys.
    std::uniform_int_distribution<std::uint64_t> keyDist(0, 20000);
    for (int step = 0; step < 400000; ++step)
    {
        // Spread keys the way packed voxel indices are: mostly high bits equal.
        const std::uint64_t key = (keyDist(rng) * 2097152ull) ^ (keyDist(rng) & 7);
        if (rng() % 3 == 0)
        {
            table.erase(key);
            ref.erase(key);
        }
        else
        {
            ++table[key].n;
            ++ref[key];
        }
        ASSERT_EQ(table.size(), ref.size());
    }
    for (const auto& kv: ref)
    {
        dense_mapping::Voxel* v = table.find(kv.first);
        ASSERT_NE(v, nullptr);
        EXPECT_EQ(v->n, kv.second);
    }
    std::size_t visited = 0;
    table.for_each([](std::uint64_t) { return true; }, [&](std::uint64_t key, const dense_mapping::Voxel& v) {
        ++visited;
        auto it = ref.find(key);
        ASSERT_NE(it, ref.end());
        EXPECT_EQ(v.n, it->second);
    });
    EXPECT_EQ(visited, ref.size());
    EXPECT_EQ(table.find(~0ull - 1), nullptr);
    table.clear();
    EXPECT_TRUE(table.empty());
    EXPECT_EQ(table.find(5), nullptr);
}

TEST(DenseMap, ExtractBoxGivesHowWellEachPointIsPlacedAlongItsRay)
{
    DenseConfig cfg;
    cfg.decimation = 4;
    cfg.min_voxel_points = 1;
    DenseMap m(cfg);
    DepthFrame f = frameOf(flatDepth(4.0f), cfg);
    f.fb = 44.0f;
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), f));
    std::vector<float> xyz, precision;
    const std::size_t n = m.extract_box(Eigen::Vector3f(-10.0f, -10.0f, 0.0f), Eigen::Vector3f(10.0f, 10.0f, 10.0f), xyz, &precision);
    ASSERT_GT(n, 1000u);
    ASSERT_EQ(precision.size(), n * 3);
    std::size_t checked = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        const float across = std::hypot(xyz[3 * i], xyz[3 * i + 1]) / 4.0f;
        if (across < 0.2f)
            continue;
        const float sideways = 4.0f * 4.0f / 44.0f * across;
        EXPECT_NEAR(1.0f / std::sqrt(precision[3 * i + 2]), sideways, 0.1f * sideways);
        ++checked;
    }
    EXPECT_GT(checked, 500u);
}

TEST(DenseMap, ExtractBoxReturnsTheVoxelsWhoseCentreIsInside)
{
    DenseConfig cfg;
    cfg.decimation = 4;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, makePose(0.3f, -0.2f, 0.1f, 20.0f), frameOf(wavyDepth(3), cfg)));
    const Eigen::Vector3f lo(-0.5f, -0.4f, 1.8f), hi(0.7f, 0.3f, 2.9f);
    const float v = cfg.voxel_size_m;
    std::vector<std::array<float, 3>> expected;
    for (const auto& p: sortedPoints(m))
    {
        bool inside = true;
        for (int a = 0; a < 3; ++a)
        {
            const float centre = (std::floor(p[static_cast<std::size_t>(a)] / v) + 0.5f) * v;
            inside = inside && centre >= lo[a] && centre < hi[a];
        }
        if (inside)
            expected.push_back(p);
    }
    std::vector<float> xyz;
    ASSERT_EQ(m.extract_box(lo, hi, xyz), expected.size());
    ASSERT_GT(expected.size(), 100u);
    std::vector<std::array<float, 3>> got(xyz.size() / 3);
    for (std::size_t i = 0; i < got.size(); ++i)
        got[i] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    std::sort(got.begin(), got.end());
    EXPECT_EQ(got, expected);
}
