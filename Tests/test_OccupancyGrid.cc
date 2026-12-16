// Unit tests for dense_mapping::OccupancyGrid (include/OccupancyGrid.h) and
// its integration into DenseMap. Eigen only; no ORB-SLAM3, OpenCV or Pangolin.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <random>
#include <vector>

#include "DenseMap.h"
#include "OccupancyGrid.h"

using namespace dense_mapping;

namespace {

const Intrinsics kK{366.6667f, 366.6667f, 480.0f, 300.0f};
constexpr int kW = 960;
constexpr int kH = 600;

DenseConfig occConfig()
{
    DenseConfig cfg;
    cfg.occupancy = true;
    cfg.occ_voxel_size_m = 0.1f;
    cfg.occ_ray_stride = 1;
    return cfg;
}

std::vector<float> flatDepth(float z)
{ return std::vector<float>(static_cast<std::size_t>(kW) * kH, z); }

DepthFrame frameOf(const std::vector<float>& d, const DenseConfig& cfg)
{ return decimate_depth_f32(d.data(), kW, kH, static_cast<std::size_t>(kW) * sizeof(float), kK, cfg); }

// A frame whose only valid pixel is (u, v).
DepthFrame singlePixel(int u, int v, float z)
{
    DenseConfig cfg;
    cfg.decimation = 1;
    cfg.max_depth_m = 60.0f;
    std::vector<float> d = flatDepth(0.0f);
    d[static_cast<std::size_t>(v) * kW + u] = z;
    return frameOf(d, cfg);
}

Pose makePose(float tx, float ty, float tz, float yaw_deg = 0.0f)
{
    Pose T = Pose::Identity();
    T.linear() = Eigen::AngleAxisf(yaw_deg * 3.14159265f / 180.0f, Eigen::Vector3f::UnitY()).toRotationMatrix();
    T.translation() = Eigen::Vector3f(tx, ty, tz);
    return T;
}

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

using Points = std::vector<std::array<float, 3>>;

Points sorted(const OccupancyGrid& g, Occupancy which)
{
    std::vector<float> xyz;
    g.extract(which, xyz);
    Points pts(xyz.size() / 3);
    for (std::size_t i = 0; i < pts.size(); ++i)
        pts[i] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    std::sort(pts.begin(), pts.end());
    return pts;
}

void expectSameGrid(const OccupancyGrid& a, const OccupancyGrid& b)
{
    EXPECT_EQ(a.num_blocks(), b.num_blocks());
    EXPECT_EQ(sorted(a, Occupancy::Occupied), sorted(b, Occupancy::Occupied));
    EXPECT_EQ(sorted(a, Occupancy::Free), sorted(b, Occupancy::Free));
}

// The principal-point pixel sits half a pixel off the optical axis in
// neither direction here (cx, cy are integers), so its ray is exactly +Z.
constexpr int kCu = 480;
constexpr int kCv = 300;

} // namespace

// ------------------------------------------------------------ single rays

TEST(OccupancyGrid, StartsUnknown)
{
    OccupancyGrid g(occConfig());
    EXPECT_EQ(g.query(Eigen::Vector3f(0, 0, 1)), Occupancy::Unknown);
    EXPECT_LT(g.probability(Eigen::Vector3f(0, 0, 1)), 0.0f);
    EXPECT_EQ(g.num_blocks(), 0u);
}

TEST(OccupancyGrid, RayMarksFreeThenOccupiedThenUnknown)
{
    OccupancyGrid g(occConfig());
    // Camera at the centre of voxel (0,0,0), looking along +Z, surface 2.0 m away.
    g.apply(singlePixel(kCu, kCv, 2.0f), makePose(0.05f, 0.05f, 0.05f), +1);

    for (int k = 0; k < 20; ++k) // z in [0, 2.0): voxels 0..19
        EXPECT_EQ(g.query(Eigen::Vector3f(0.05f, 0.05f, 0.05f + 0.1f * static_cast<float>(k))), Occupancy::Free)
            << "voxel " << k;
    EXPECT_EQ(g.query(Eigen::Vector3f(0.05f, 0.05f, 2.05f)), Occupancy::Occupied); // voxel 20
    EXPECT_EQ(g.query(Eigen::Vector3f(0.05f, 0.05f, 2.15f)), Occupancy::Unknown);  // behind the surface
    EXPECT_EQ(g.query(Eigen::Vector3f(0.15f, 0.05f, 1.0f)), Occupancy::Unknown);   // beside the ray

    std::size_t nFree = 0, nOcc = 0;
    g.count(nFree, nOcc);
    EXPECT_EQ(nFree, 20u);
    EXPECT_EQ(nOcc, 1u);
}

TEST(OccupancyGrid, WorksInNegativeCoordinates)
{
    OccupancyGrid g(occConfig());
    // Yaw 180 deg: the camera looks along -Z from just below the origin.
    g.apply(singlePixel(kCu, kCv, 2.0f), makePose(-0.05f, -0.05f, -0.05f, 180.0f), +1);
    EXPECT_EQ(g.query(Eigen::Vector3f(-0.05f, -0.05f, -1.0f)), Occupancy::Free);
    EXPECT_EQ(g.query(Eigen::Vector3f(-0.05f, -0.05f, -2.05f)), Occupancy::Occupied);
    EXPECT_EQ(g.query(Eigen::Vector3f(-0.05f, -0.05f, -2.25f)), Occupancy::Unknown);
    EXPECT_EQ(g.query(Eigen::Vector3f(-0.05f, -0.05f, 0.5f)), Occupancy::Unknown); // behind the camera
}

TEST(OccupancyGrid, ObliqueRayLeavesNoGaps)
{
    OccupancyGrid g(occConfig());
    const Pose T = makePose(0.31f, -0.27f, 0.13f, 23.0f);
    const int u = 800, v = 120;
    const float z = 4.0f;
    g.apply(singlePixel(u, v, z), T, +1);

    const Eigen::Vector3f pc((static_cast<float>(u) - kK.cx) / kK.fx * z, (static_cast<float>(v) - kK.cy) / kK.fy * z,
                             z);
    const Eigen::Vector3f end = T * pc;
    const Eigen::Vector3f o = T.translation();
    EXPECT_EQ(g.query(end), Occupancy::Occupied);
    // Every sample strictly inside the segment (clear of the end voxel)
    // must lie in an observed voxel.
    const float len = (end - o).norm();
    for (float s = 0.0f; s < len - 0.2f; s += 0.01f)
        EXPECT_NE(g.query(o + (end - o) * (s / len)), Occupancy::Unknown) << "at " << s << " m";
}

TEST(OccupancyGrid, ZeroLengthRayOnlyMarksItsOwnVoxel)
{
    OccupancyGrid g(occConfig());
    DenseConfig cfg;
    cfg.decimation = 1;
    cfg.min_depth_m = 0.001f;
    std::vector<float> d = flatDepth(0.0f);
    d[static_cast<std::size_t>(kCv) * kW + kCu] = 0.02f; // endpoint in the camera's own voxel
    g.apply(frameOf(d, cfg), makePose(0.05f, 0.05f, 0.05f), +1);
    std::size_t nFree = 0, nOcc = 0;
    g.count(nFree, nOcc);
    EXPECT_EQ(nFree, 0u);
    EXPECT_EQ(nOcc, 1u);
}

// -------------------------------------------------------------- evidence

TEST(OccupancyGrid, OccupiedWinsWithinOneScan)
{
    // A fronto-parallel wall: neighbouring rays graze the wall voxels, but
    // within one scan an endpoint voxel is never also counted free.
    DenseConfig cfg = occConfig();
    cfg.decimation = 4;
    OccupancyGrid g(cfg);
    g.apply(frameOf(flatDepth(2.03f), cfg), makePose(0.05f, 0.05f, 0.05f), +1);
    std::vector<float> xyz;
    const std::size_t nOcc = g.extract(Occupancy::Occupied, xyz);
    ASSERT_GT(nOcc, 0u);
    for (std::size_t i = 0; i < nOcc; ++i)
        EXPECT_NEAR(xyz[3 * i + 2], 2.05f, 1e-4f); // wall plane z = 2.08 lies in voxel layer 20
    g.extract(Occupancy::Free, xyz);
    for (std::size_t i = 0; i < xyz.size() / 3; ++i)
        EXPECT_LT(xyz[3 * i + 2], 2.0f);
}

TEST(OccupancyGrid, RepeatedMissesOverturnAHit)
{
    OccupancyGrid g(occConfig());
    const Pose T = makePose(0.05f, 0.05f, 0.05f);
    const Eigen::Vector3f at1m(0.05f, 0.05f, 1.05f);

    g.apply(singlePixel(kCu, kCv, 1.0f), T, +1); // something at 1 m
    EXPECT_EQ(g.query(at1m), Occupancy::Occupied);
    const float pHit = g.probability(at1m);
    EXPECT_NEAR(pHit, 0.7f, 1e-3f);

    // Later scans see straight through to 2 m. With the default model
    // (hit 0.7, miss 0.4) one hit outweighs two misses but not three.
    g.apply(singlePixel(kCu, kCv, 2.0f), T, +1);
    g.apply(singlePixel(kCu, kCv, 2.0f), T, +1);
    EXPECT_EQ(g.query(at1m), Occupancy::Occupied);
    EXPECT_LT(g.probability(at1m), pHit);
    g.apply(singlePixel(kCu, kCv, 2.0f), T, +1);
    EXPECT_EQ(g.query(at1m), Occupancy::Free);

    // Taking one of those scans back out restores the earlier verdict.
    g.apply(singlePixel(kCu, kCv, 2.0f), T, -1);
    EXPECT_EQ(g.query(at1m), Occupancy::Occupied);
}

TEST(OccupancyGrid, ProbabilityIsClamped)
{
    DenseConfig cfg = occConfig();
    OccupancyGrid g(cfg);
    const Pose T = makePose(0.05f, 0.05f, 0.05f);
    for (int i = 0; i < 50; ++i)
        g.apply(singlePixel(kCu, kCv, 2.0f), T, +1);
    EXPECT_NEAR(g.probability(Eigen::Vector3f(0.05f, 0.05f, 2.05f)), cfg.occ_prob_max, 1e-3f);
    EXPECT_NEAR(g.probability(Eigen::Vector3f(0.05f, 0.05f, 1.05f)), cfg.occ_prob_min, 1e-3f);
}

TEST(OccupancyGrid, ThresholdIsConfigurable)
{
    DenseConfig cfg = occConfig();
    cfg.occ_threshold = 0.8f; // one hit (p = 0.7) is no longer enough
    OccupancyGrid g(cfg);
    const Pose T = makePose(0.05f, 0.05f, 0.05f);
    const Eigen::Vector3f end(0.05f, 0.05f, 2.05f);
    g.apply(singlePixel(kCu, kCv, 2.0f), T, +1);
    EXPECT_EQ(g.query(end), Occupancy::Free);
    g.apply(singlePixel(kCu, kCv, 2.0f), T, +1);
    EXPECT_EQ(g.query(end), Occupancy::Occupied);
}

TEST(OccupancyGrid, RayStrideThinsFreeSpaceButNotSurfaces)
{
    DenseConfig dense = occConfig();
    dense.decimation = 4;
    DenseConfig sparse = dense;
    sparse.occ_ray_stride = 6;
    OccupancyGrid a(dense), b(sparse);
    const DepthFrame f = frameOf(wavyDepth(1), dense);
    a.apply(f, Pose::Identity(), +1);
    b.apply(f, Pose::Identity(), +1);
    std::size_t fa, oa, fb, ob;
    a.count(fa, oa);
    b.count(fb, ob);
    EXPECT_EQ(oa, ob);
    EXPECT_LT(fb, fa);
    EXPECT_GT(fb, 0u);
}

// ------------------------------------------------------------ reversibility

// Level ground 0.5 m below a camera that looks along it (y is down), as far as `reach`.
std::vector<float> groundDepth(float height, float reach)
{
    std::vector<float> d = flatDepth(0.0f);
    for (int v = 0; v < kH; ++v)
    {
        const float yn = (static_cast<float>(v) - kK.cy) / kK.fy;
        const float z = yn > 0.0f ? height / yn : 0.0f;
        if (z > 0.0f && z <= reach)
            for (int u = 0; u < kW; ++u)
                d[static_cast<std::size_t>(v) * kW + u] = z;
    }
    return d;
}

// The share of the ground's columns between `from` and `to` ahead of the first of ten
// keyframes, each 0.3 m on from the last, that hold an occupied voxel at the ground.
float groundKept(DenseConfig cfg, float from, float to, float* freeAbove = nullptr)
{
    cfg.decimation = 4;
    cfg.max_depth_m = 16.0f;
    OccupancyGrid g(cfg);
    const DepthFrame frame = frameOf(groundDepth(0.5f, 16.0f), cfg);
    for (int k = 0; k < 10; ++k)
        g.apply(frame, makePose(0.0f, 0.0f, 0.3f * static_cast<float>(k)), +1);
    int columns = 0, kept = 0, clear = 0;
    for (float z = from; z < to; z += 0.1f)
        for (float x = -0.45f; x < 0.5f; x += 0.1f)
        {
            ++columns;
            kept += g.query({x, 0.45f, z}) == Occupancy::Occupied || g.query({x, 0.55f, z}) == Occupancy::Occupied;
            clear += g.query({x, 0.25f, z}) == Occupancy::Free;
        }
    if (freeAbove)
        *freeAbove = static_cast<float>(clear) / static_cast<float>(columns);
    return static_cast<float>(kept) / static_cast<float>(columns);
}

TEST(OccupancyGrid, RaysThatSkimTheGroundDoNotFreeIt)
{
    DenseConfig skimmed = occConfig();
    skimmed.occ_ray_stride = 2;
    skimmed.occ_surface_margin = 0.0f;
    skimmed.occ_disparity_margin_px = 0.0f;
    const float withoutMargin = groundKept(skimmed, 5.0f, 8.0f);
    EXPECT_LT(withoutMargin, 0.7f);

    DenseConfig kept = occConfig();
    kept.occ_ray_stride = 2;
    float freeAbove = 0.0f;
    const float withMargin = groundKept(kept, 5.0f, 8.0f, &freeAbove);
    EXPECT_GT(withMargin, 0.95f);
    EXPECT_GT(freeAbove, 0.95f);
    std::printf("ground kept 5-8 m ahead: %.2f without the margin, %.2f with; free 0.2 m above it: %.2f\n",
                withoutMargin, withMargin, freeAbove);
}

TEST(OccupancyGrid, ARayStopsItsSurfaceMarginShortOfAWallItMeetsSquarely)
{
    DenseConfig cfg = occConfig();
    cfg.decimation = 4;
    OccupancyGrid g(cfg);
    g.apply(frameOf(flatDepth(2.55f), cfg), Pose::Identity(), +1);
    EXPECT_EQ(g.query({0.05f, 0.05f, 2.55f}), Occupancy::Occupied);
    EXPECT_EQ(g.query({0.05f, 0.05f, 2.45f}), Occupancy::Unknown);
    EXPECT_EQ(g.query({0.05f, 0.05f, 2.25f}), Occupancy::Free);
    EXPECT_EQ(g.query({0.05f, 0.05f, 0.55f}), Occupancy::Free);
}

TEST(OccupancyGrid, ARayStopsShortByItsDepthUncertainty)
{
    DenseConfig cfg = occConfig();
    cfg.decimation = 4;
    cfg.max_depth_m = 16.0f;
    cfg.occ_surface_margin = 0.0f;
    cfg.occ_disparity_margin_px = 1.0f;
    OccupancyGrid g(cfg);
    DepthFrame frame = frameOf(flatDepth(8.05f), cfg);
    frame.fb = 16.0f;
    g.apply(frame, Pose::Identity(), +1);
    EXPECT_EQ(g.query({0.05f, 0.05f, 8.05f}), Occupancy::Occupied);
    EXPECT_EQ(g.query({0.05f, 0.05f, 6.05f}), Occupancy::Unknown);
    EXPECT_EQ(g.query({0.05f, 0.05f, 3.85f}), Occupancy::Free);
}

TEST(OccupancyGrid, BoxGivesTheSameStatesAsQueryVoxelByVoxel)
{
    DenseConfig cfg = occConfig();
    cfg.decimation = 4;
    OccupancyGrid g(cfg);
    g.apply(frameOf(wavyDepth(5), cfg), makePose(0.2f, -0.1f, 0.0f, 15.0f), +1);
    const Eigen::Vector3f lo(-1.23f, -0.87f, 1.51f);
    const int nx = 21, ny = 13, nz = 19;
    std::vector<std::uint8_t> states;
    g.box(lo, nx, ny, nz, states);
    ASSERT_EQ(states.size(), static_cast<std::size_t>(nx * ny * nz));
    int occupied = 0, free = 0;
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j)
            for (int k = 0; k < nz; ++k)
            {
                const Eigen::Vector3f p = (lo / 0.1f).array().floor().matrix() * 0.1f
                                          + Eigen::Vector3f(i + 0.5f, j + 0.5f, k + 0.5f) * 0.1f;
                const Occupancy expected = g.query(p);
                ASSERT_EQ(states[static_cast<std::size_t>((i * ny + j) * nz + k)], static_cast<std::uint8_t>(expected));
                occupied += expected == Occupancy::Occupied;
                free += expected == Occupancy::Free;
            }
    EXPECT_GT(occupied, 20);
    EXPECT_GT(free, 200);

    std::vector<std::uint8_t> agreed;
    g.box(lo, nx, ny, nz, agreed, 2);
    EXPECT_EQ(std::count(agreed.begin(), agreed.end(), static_cast<std::uint8_t>(Occupancy::Occupied)), 0);
    EXPECT_EQ(std::count(agreed.begin(), agreed.end(), static_cast<std::uint8_t>(Occupancy::Unknown)),
              std::count(states.begin(), states.end(), static_cast<std::uint8_t>(Occupancy::Unknown)));
    g.apply(frameOf(wavyDepth(5), cfg), makePose(0.2f, -0.1f, 0.0f, 15.0f), +1);
    g.box(lo, nx, ny, nz, agreed, 2);
    EXPECT_EQ(std::count(agreed.begin(), agreed.end(), static_cast<std::uint8_t>(Occupancy::Occupied)), occupied);
}

TEST(OccupancyGrid, AddThenRemoveLeavesNothing)
{
    DenseConfig cfg = occConfig();
    cfg.decimation = 4;
    OccupancyGrid g(cfg);
    const DepthFrame f = frameOf(wavyDepth(2), cfg);
    const Pose T = makePose(0.3f, -0.2f, 0.1f, 17.0f);
    g.apply(f, T, +1);
    EXPECT_GT(g.num_blocks(), 0u);
    g.apply(f, T, -1);
    EXPECT_EQ(g.num_blocks(), 0u);
    std::size_t nFree, nOcc;
    g.count(nFree, nOcc);
    EXPECT_EQ(nFree + nOcc, 0u);
}

TEST(OccupancyGrid, RemovingOneOfTwoScansLeavesExactlyTheOther)
{
    DenseConfig cfg = occConfig();
    cfg.decimation = 4;
    const DepthFrame fa = frameOf(wavyDepth(3), cfg);
    const DepthFrame fb = frameOf(wavyDepth(4), cfg);
    const Pose Ta = makePose(0.0f, 0.0f, 0.0f, 5.0f);
    const Pose Tb = makePose(0.2f, 0.05f, 0.1f, -8.0f); // heavily overlapping

    OccupancyGrid both(cfg), only(cfg);
    both.apply(fa, Ta, +1);
    both.apply(fb, Tb, +1);
    both.apply(fb, Tb, -1);
    only.apply(fa, Ta, +1);
    expectSameGrid(both, only);
}

TEST(OccupancyGrid, RemovalOrderDoesNotMatter)
{
    DenseConfig cfg = occConfig();
    cfg.decimation = 8;
    OccupancyGrid g(cfg);
    std::vector<DepthFrame> frames;
    std::vector<Pose> poses;
    for (int i = 0; i < 6; ++i)
    {
        frames.push_back(frameOf(wavyDepth(static_cast<unsigned>(20 + i)), cfg));
        poses.push_back(makePose(0.2f * static_cast<float>(i), 0.03f * static_cast<float>(i), 0.0f,
                                 4.0f * static_cast<float>(i)));
        g.apply(frames.back(), poses.back(), +1);
    }
    for (int i: {3, 0, 5, 1, 4, 2})
        g.apply(frames[static_cast<std::size_t>(i)], poses[static_cast<std::size_t>(i)], -1);
    EXPECT_EQ(g.num_blocks(), 0u);
}

TEST(OccupancyGrid, ClearEmptiesTheGrid)
{
    DenseConfig cfg = occConfig();
    OccupancyGrid g(cfg);
    g.apply(singlePixel(kCu, kCv, 2.0f), Pose::Identity(), +1);
    g.clear();
    EXPECT_EQ(g.num_blocks(), 0u);
    EXPECT_EQ(g.query(Eigen::Vector3f(0.05f, 0.05f, 1.0f)), Occupancy::Unknown);
    // Usable again afterwards.
    g.apply(singlePixel(kCu, kCv, 2.0f), makePose(0.05f, 0.05f, 0.05f), +1);
    EXPECT_EQ(g.query(Eigen::Vector3f(0.05f, 0.05f, 1.0f)), Occupancy::Free);
}

// ------------------------------------------------------------------ output

TEST(OccupancyGrid, ExtractReturnsVoxelCentres)
{
    OccupancyGrid g(occConfig());
    g.apply(singlePixel(kCu, kCv, 2.0f), makePose(0.05f, 0.05f, 0.05f), +1);
    std::vector<float> xyz;
    ASSERT_EQ(g.extract(Occupancy::Occupied, xyz), 1u);
    EXPECT_NEAR(xyz[0], 0.05f, 1e-5f);
    EXPECT_NEAR(xyz[1], 0.05f, 1e-5f);
    EXPECT_NEAR(xyz[2], 2.05f, 1e-5f);
    EXPECT_EQ(g.extract(Occupancy::Free, xyz), 20u);
    EXPECT_EQ(g.extract(Occupancy::Unknown, xyz), 0u);
    // Every extracted centre queries back as the state it was extracted as.
    g.extract(Occupancy::Free, xyz);
    for (std::size_t i = 0; i < xyz.size() / 3; ++i)
        EXPECT_EQ(g.query(Eigen::Vector3f(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2])), Occupancy::Free);
}

TEST(OccupancyGrid, SavePlyWritesOccupiedVoxels)
{
    DenseConfig cfg = occConfig();
    cfg.decimation = 4;
    OccupancyGrid g(cfg);
    g.apply(frameOf(flatDepth(2.0f), cfg), Pose::Identity(), +1);
    std::size_t nFree, nOcc;
    g.count(nFree, nOcc);

    const std::string path = ::testing::TempDir() + "occupancy_test.ply";
    ASSERT_TRUE(g.save_ply(path));
    std::ifstream in(path, std::ios::binary);
    std::string line;
    std::size_t declared = 0;
    while (std::getline(in, line))
    {
        if (line.rfind("element vertex ", 0) == 0)
            declared = static_cast<std::size_t>(std::stoul(line.substr(15)));
        if (line == "end_header")
            break;
    }
    EXPECT_EQ(declared, nOcc);
    in.close();
    std::remove(path.c_str());
}

// ------------------------------------------------- integration with DenseMap

TEST(DenseMapOccupancy, OffByDefault)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    EXPECT_EQ(m.occupancy(), nullptr);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    EXPECT_EQ(m.occupancy(), nullptr);
}

TEST(DenseMapOccupancy, FollowsInsertAndRemove)
{
    DenseConfig cfg = occConfig();
    DenseMap m(cfg);
    ASSERT_NE(m.occupancy(), nullptr);
    ASSERT_TRUE(m.insert_keyframe(1, makePose(0.05f, 0.05f, 0.05f), frameOf(flatDepth(2.0f), cfg)));
    EXPECT_GT(m.occupancy()->num_blocks(), 0u);
    EXPECT_EQ(m.occupancy()->query(Eigen::Vector3f(0.05f, 0.05f, 1.0f)), Occupancy::Free);
    EXPECT_TRUE(m.remove_keyframe(1));
    EXPECT_EQ(m.occupancy()->num_blocks(), 0u);
}

namespace {

// Whether the voxel a single pixel's depth lands in is given as occupied after `looks` scans of it.
bool HeldAfter(float disparity_sd_px, float z, int looks, int min_hits)
{
    DenseConfig cfg;
    cfg.disparity_sd_px = disparity_sd_px;
    OccupancyGrid g(cfg);
    DepthFrame f = singlePixel(480, 300, z);
    f.fb = 44.0f;
    for (int k = 0; k < looks; ++k)
        g.apply(f, Pose::Identity(), +1);
    std::vector<std::uint8_t> states;
    g.box(Eigen::Vector3f(0.0f, 0.0f, z), 1, 1, 1, states, min_hits);
    return states[0] == static_cast<std::uint8_t>(Occupancy::Occupied);
}

} // namespace

TEST(OccupancyGridSure, AHitFromNearCountsWhole)
{
    EXPECT_TRUE(HeldAfter(0.2f, 2.0f, 3, 3));
}

TEST(OccupancyGridSure, HitsFromAfarCountByTheChanceTheyLieInTheVoxel)
{
    EXPECT_FALSE(HeldAfter(0.2f, 6.0f, 3, 3));
    EXPECT_TRUE(HeldAfter(0.2f, 6.0f, 16, 3));
}

TEST(OccupancyGridSure, WithNoErrorGivenEveryHitCountsWhole)
{
    EXPECT_TRUE(HeldAfter(0.0f, 6.0f, 3, 3));
}

TEST(OccupancyGridSure, ALookThroughOutweighsHitsFromAfar)
{
    DenseConfig cfg;
    cfg.disparity_sd_px = 0.2f;
    cfg.occ_surface_margin = 0.0f;
    cfg.occ_disparity_margin_px = 0.0f;
    cfg.occ_ray_stride = 1;
    for (const float sd: {0.0f, 0.2f})
    {
        cfg.disparity_sd_px = sd;
        OccupancyGrid g(cfg);
        DepthFrame far = singlePixel(480, 300, 6.0f);
        far.fb = 44.0f;
        g.apply(far, Pose::Identity(), +1);
        DepthFrame past = singlePixel(480, 300, 3.0f);
        past.fb = 44.0f;
        g.apply(past, makePose(0.0f, 0.0f, 4.0f), +1);
        EXPECT_EQ(g.query(Eigen::Vector3f(0.0f, 0.0f, 6.0f)) == Occupancy::Occupied, sd == 0.0f);
    }
}

TEST(OccupancyGridSure, RemovingAScanLeavesTheGridAsItWas)
{
    DenseConfig cfg;
    cfg.decimation = 8;
    cfg.disparity_sd_px = 0.2f;
    OccupancyGrid g(cfg);
    DepthFrame a = frameOf(wavyDepth(5), cfg), b = frameOf(wavyDepth(6), cfg);
    a.fb = b.fb = 44.0f;
    g.apply(a, makePose(0.1f, 0.0f, 0.0f), +1);
    std::vector<float> before, after;
    g.extract(Occupancy::Occupied, before);
    g.apply(b, makePose(0.3f, 0.1f, 0.2f, 10.0f), +1);
    g.apply(b, makePose(0.3f, 0.1f, 0.2f, 10.0f), -1);
    g.extract(Occupancy::Occupied, after);
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    EXPECT_EQ(before, after);
    g.apply(a, makePose(0.1f, 0.0f, 0.0f), -1);
    EXPECT_EQ(g.num_blocks(), 0u);
}

TEST(DenseMapOccupancy, PoseCorrectionEqualsFreshIntegration)
{
    DenseConfig cfg = occConfig();
    const Pose T1 = makePose(0.0f, 0.0f, 0.0f, 0.0f);
    const Pose T2 = makePose(0.4f, -0.1f, 0.25f, 12.0f);

    DenseMap moved(cfg), fresh(cfg);
    ASSERT_TRUE(moved.insert_keyframe(1, T1, frameOf(wavyDepth(5), cfg)));
    ASSERT_TRUE(moved.update_pose(1, T2));
    ASSERT_TRUE(fresh.insert_keyframe(1, T2, frameOf(wavyDepth(5), cfg)));
    expectSameGrid(*moved.occupancy(), *fresh.occupancy());
}

TEST(DenseMapOccupancy, LoopClosureStyleCorrectionOfManyKeyframes)
{
    DenseConfig cfg = occConfig();
    cfg.decimation = 8;
    DenseMap moved(cfg), fresh(cfg);
    for (int i = 0; i < 10; ++i)
    {
        const float f = static_cast<float>(i);
        ASSERT_TRUE(moved.insert_keyframe(static_cast<std::uint64_t>(i),
                                          makePose(0.3f * f, 0.02f * f, 0.05f * f, 3.0f * f),
                                          frameOf(wavyDepth(static_cast<unsigned>(10 + i)), cfg)));
    }
    for (int i = 0; i < 10; ++i)
    {
        const float f = static_cast<float>(i);
        const Pose corrected = makePose(0.28f * f, 0.0f, 0.0f, 2.5f * f);
        moved.update_pose(static_cast<std::uint64_t>(i), corrected);
        ASSERT_TRUE(fresh.insert_keyframe(static_cast<std::uint64_t>(i), corrected,
                                          frameOf(wavyDepth(static_cast<unsigned>(10 + i)), cfg)));
    }
    expectSameGrid(*moved.occupancy(), *fresh.occupancy());
}

TEST(DenseMapOccupancy, InactiveKeyframesLeaveTheGrid)
{
    // What happens to the keyframes of an Atlas map that is no longer current,
    // and what brings them back after a map merge.
    DenseConfig cfg = occConfig();
    DenseMap m(cfg), ref(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(wavyDepth(6), cfg)));
    ASSERT_TRUE(m.insert_keyframe(2, makePose(0.5f, 0, 0, 10.0f), frameOf(wavyDepth(7), cfg)));
    ASSERT_TRUE(ref.insert_keyframe(1, Pose::Identity(), frameOf(wavyDepth(6), cfg)));

    EXPECT_TRUE(m.set_active(2, false));
    expectSameGrid(*m.occupancy(), *ref.occupancy());

    // Merge: keyframe 2 comes back at a corrected pose.
    const Pose merged = makePose(0.45f, 0.02f, 0.01f, 9.0f);
    m.update_pose(2, merged);
    EXPECT_TRUE(m.set_active(2, true));
    ASSERT_TRUE(ref.insert_keyframe(2, merged, frameOf(wavyDepth(7), cfg)));
    expectSameGrid(*m.occupancy(), *ref.occupancy());
}

TEST(DenseMapOccupancy, ChurnDoesNotLeakBlocks)
{
    DenseConfig cfg = occConfig();
    cfg.decimation = 8;
    cfg.occ_ray_stride = 2;
    DenseMap m(cfg);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> tr(-2.0f, 2.0f), yaw(-40.0f, 40.0f);
    for (std::uint64_t i = 0; i < 12; ++i)
        ASSERT_TRUE(m.insert_keyframe(i, makePose(tr(rng), tr(rng), tr(rng), yaw(rng)),
                                      frameOf(wavyDepth(static_cast<unsigned>(100 + i)), cfg)));
    for (int round = 0; round < 4; ++round)
        for (std::uint64_t i = 0; i < 12; ++i)
        {
            m.update_pose(i, makePose(tr(rng), tr(rng), tr(rng), yaw(rng)));
            if ((i + static_cast<std::uint64_t>(round)) % 3 == 0)
                m.set_active(i, !m.is_active(i));
        }
    for (std::uint64_t i = 0; i < 12; ++i)
        EXPECT_TRUE(m.remove_keyframe(i));
    EXPECT_EQ(m.occupancy()->num_blocks(), 0u);
    EXPECT_EQ(m.num_voxels(), 0u);
}

TEST(DenseMapOccupancy, ClearEmptiesBoth)
{
    DenseConfig cfg = occConfig();
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(flatDepth(2.0f), cfg)));
    m.clear();
    EXPECT_EQ(m.num_voxels(), 0u);
    EXPECT_EQ(m.occupancy()->num_blocks(), 0u);
}

// Thinned extraction (for display) returns a stable subset of about 1/k.
TEST(DenseMapOccupancy, ThinnedExtractionIsAStableSubset)
{
    DenseConfig cfg = occConfig();
    cfg.decimation = 2;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), frameOf(wavyDepth(7), cfg)));

    auto asSet = [](const std::vector<float>& xyz) {
        Points pts(xyz.size() / 3);
        for (std::size_t i = 0; i < pts.size(); ++i)
            pts[i] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
        std::sort(pts.begin(), pts.end());
        return pts;
    };
    auto check = [&](const std::function<std::size_t(std::vector<float>&, std::uint32_t)>& get) {
        std::vector<float> all, thin, again;
        const std::size_t n = get(all, 1);
        const std::size_t k = get(thin, 4);
        get(again, 4);
        ASSERT_GT(n, 1000u);
        EXPECT_GT(k, n / 6);
        EXPECT_LT(k, n / 3);
        const Points a = asSet(all), t = asSet(thin);
        EXPECT_TRUE(std::includes(a.begin(), a.end(), t.begin(), t.end()));
        EXPECT_EQ(t, asSet(again));
    };
    check([&](std::vector<float>& xyz, std::uint32_t k) { return m.extract_points(xyz, k); });
    check([&](std::vector<float>& xyz, std::uint32_t k) { return m.occupancy()->extract(Occupancy::Free, xyz, k); });
    check([&](std::vector<float>& xyz, std::uint32_t k) { return m.occupancy()->extract(Occupancy::Occupied, xyz, k); });
}
