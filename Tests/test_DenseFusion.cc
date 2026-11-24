// Unit tests for multi-sensor fusion in dense_mapping::DenseMap (several
// depth frames per keyframe, mounting transforms, range weighting) and for
// dense_mapping::PoseBuffer. Eigen only.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "DenseMap.h"
#include "OccupancyGrid.h"
#include "PoseBuffer.h"

using namespace dense_mapping;

namespace {

const Intrinsics kK{366.6667f, 366.6667f, 480.0f, 300.0f};
constexpr int kW = 960;
constexpr int kH = 600;
constexpr int kCu = 480;
constexpr int kCv = 300;

std::vector<float> flatDepth(float z)
{ return std::vector<float>(static_cast<std::size_t>(kW) * kH, z); }

DepthFrame frameOf(const std::vector<float>& d, int decimation = 4, float lo = 0.2f, float hi = 60.0f)
{ return decimate_depth_f32(d.data(), kW, kH, static_cast<std::size_t>(kW) * sizeof(float), kK, decimation, lo, hi); }

// A frame whose only valid pixel is the principal point, at depth z.
DepthFrame centrePixel(float z, int sensor = 0)
{
    std::vector<float> d = flatDepth(0.0f);
    d[static_cast<std::size_t>(kCv) * kW + kCu] = z;
    DepthFrame f = frameOf(d, 1);
    f.sensor = sensor;
    return f;
}

Pose makePose(float tx, float ty, float tz, float yaw_deg = 0.0f, float pitch_deg = 0.0f)
{
    Pose T = Pose::Identity();
    T.linear() = (Eigen::AngleAxisf(yaw_deg * 3.14159265f / 180.0f, Eigen::Vector3f::UnitY())
                  * Eigen::AngleAxisf(pitch_deg * 3.14159265f / 180.0f, Eigen::Vector3f::UnitX()))
                     .toRotationMatrix();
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

Points sortedCloud(const DenseMap& m)
{
    std::vector<float> xyz;
    m.extract_points(xyz);
    Points pts(xyz.size() / 3);
    for (std::size_t i = 0; i < pts.size(); ++i)
        pts[i] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    std::sort(pts.begin(), pts.end());
    return pts;
}

void expectSameCloud(const DenseMap& a, const DenseMap& b, float tol)
{
    const Points pa = sortedCloud(a), pb = sortedCloud(b);
    ASSERT_EQ(pa.size(), pb.size());
    for (std::size_t i = 0; i < pa.size(); ++i)
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(pa[i][k], pb[i][k], tol);
}

Points sortedOcc(const OccupancyGrid& g, Occupancy which)
{
    std::vector<float> xyz;
    g.extract(which, xyz);
    Points pts(xyz.size() / 3);
    for (std::size_t i = 0; i < pts.size(); ++i)
        pts[i] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    std::sort(pts.begin(), pts.end());
    return pts;
}

// The simulator rig: stereo_near expressed in stereo_far's optical frame
// (3.5 cm right, 7 cm down, pitched 20 degrees down).
Pose nearInFar()
{
    Pose T = Pose::Identity();
    T.linear() = Eigen::AngleAxisf(-20.0f * 3.14159265f / 180.0f, Eigen::Vector3f::UnitX()).toRotationMatrix();
    T.translation() = Eigen::Vector3f(0.035f, 0.07f, 0.0f);
    return T;
}

} // namespace

// --------------------------------------------------------- several scans

TEST(Fusion, AddScanNeedsAnExistingKeyframe)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    EXPECT_FALSE(m.add_scan(1, centrePixel(2.0f, 1)));
    EXPECT_EQ(m.num_scans(), 0u);
}

TEST(Fusion, OneScanPerSensorPerKeyframe)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), centrePixel(2.0f, 0)));
    EXPECT_TRUE(m.has_scan(1, 0));
    EXPECT_FALSE(m.has_scan(1, 1));
    EXPECT_FALSE(m.add_scan(1, centrePixel(3.0f, 0))); // sensor 0 already present
    EXPECT_TRUE(m.add_scan(1, centrePixel(3.0f, 1)));
    EXPECT_FALSE(m.add_scan(1, centrePixel(4.0f, 1)));
    EXPECT_TRUE(m.has_scan(1, 1));
    EXPECT_EQ(m.num_scans(), 2u);
    EXPECT_EQ(m.num_keyframes(), 1u);
    EXPECT_FALSE(m.has_scan(2, 0)); // unknown keyframe
}

TEST(Fusion, EmptyScanIsRejected)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), centrePixel(2.0f, 0)));
    DepthFrame empty = frameOf(flatDepth(0.0f));
    empty.sensor = 1;
    EXPECT_FALSE(m.add_scan(1, empty));
    EXPECT_EQ(m.num_scans(), 1u);
}

TEST(Fusion, KeyframeCanStartFromTheSecondSensor)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), centrePixel(2.0f, 1)));
    EXPECT_TRUE(m.has_scan(1, 1));
    EXPECT_TRUE(m.add_scan(1, centrePixel(3.0f, 0)));
    EXPECT_EQ(m.num_voxels(), 2u);
}

TEST(Fusion, SecondSensorIsPlacedThroughItsMountingTransform)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), centrePixel(2.0f, 0)));

    // Sensor 1 sits 1 m to the right and is yawed +90 deg, so its optical
    // axis points along the keyframe's +X.
    DepthFrame f = centrePixel(3.0f, 1);
    f.T_cam_sensor = makePose(1.0f, 0.0f, 0.0f, 90.0f);
    ASSERT_TRUE(m.add_scan(1, f));

    Points p = sortedCloud(m);
    ASSERT_EQ(p.size(), 2u);
    // sensor 0: (0, 0, 2); sensor 1: (1 + 3, 0, 0)
    EXPECT_NEAR(p[0][0], 0.0f, 1e-4f);
    EXPECT_NEAR(p[0][2], 2.0f, 1e-4f);
    EXPECT_NEAR(p[1][0], 4.0f, 1e-4f);
    EXPECT_NEAR(p[1][1], 0.0f, 1e-4f);
    EXPECT_NEAR(p[1][2], 0.0f, 1e-4f);
}

TEST(Fusion, MountingTransformComposesWithTheKeyframePose)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    // Keyframe at (10, 0, 0) yawed +90 deg: its +Z is world +X, its +X is world -Z.
    DepthFrame f0 = centrePixel(2.0f, 0);
    ASSERT_TRUE(m.insert_keyframe(1, makePose(10.0f, 0.0f, 0.0f, 90.0f), f0));
    DepthFrame f1 = centrePixel(3.0f, 1);
    f1.T_cam_sensor = makePose(1.0f, 0.0f, 0.0f); // 1 m to the keyframe's right, same heading
    ASSERT_TRUE(m.add_scan(1, f1));
    Points p = sortedCloud(m);
    ASSERT_EQ(p.size(), 2u);
    EXPECT_NEAR(p[0][0], 12.0f, 1e-4f); // sensor 0: 2 m ahead
    EXPECT_NEAR(p[0][2], 0.0f, 1e-4f);
    EXPECT_NEAR(p[1][0], 13.0f, 1e-4f); // sensor 1: 3 m ahead, 1 m to the right (world -Z)
    EXPECT_NEAR(p[1][2], -1.0f, 1e-4f);
}

TEST(Fusion, TwoSensorsSeeingTheSameSurfaceAgree)
{
    // A ground plane 1 m below the far camera (y = +1 in its frame, y is
    // down). The near camera is mounted lower and pitched down; depth
    // rendered for each camera must land on the same plane after fusion.
    const Pose Tfn = nearInFar();
    auto planeDepth = [](const Pose& T_far_cam) {
        std::vector<float> d(static_cast<std::size_t>(kW) * kH, 0.0f);
        const Eigen::Matrix3f R = T_far_cam.linear();
        const Eigen::Vector3f t = T_far_cam.translation();
        for (int v = 0; v < kH; ++v)
            for (int u = 0; u < kW; ++u)
            {
                // ray in far frame: t + s * R * dir, hits y = 1
                const Eigen::Vector3f dir =
                    R * Eigen::Vector3f((static_cast<float>(u) - kK.cx) / kK.fx, (static_cast<float>(v) - kK.cy) / kK.fy, 1.0f);
                if (dir.y() <= 1e-3f)
                    continue;
                const float s = (1.0f - t.y()) / dir.y(); // depth along the camera's own z, since dir.z_cam = 1
                if (s > 0.2f && s < 8.0f)
                    d[static_cast<std::size_t>(v) * kW + u] = s;
            }
        return d;
    };

    DenseConfig cfg;
    DenseMap m(cfg);
    DepthFrame far = frameOf(planeDepth(Pose::Identity()));
    far.sensor = 0;
    DepthFrame near = frameOf(planeDepth(Tfn));
    near.sensor = 1;
    near.T_cam_sensor = Tfn;
    ASSERT_FALSE(far.empty());
    ASSERT_FALSE(near.empty());
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), far));
    ASSERT_TRUE(m.add_scan(1, near));

    std::vector<float> xyz;
    const std::size_t n = m.extract_points(xyz);
    ASSERT_GT(n, 1000u);
    for (std::size_t i = 0; i < n; ++i)
        EXPECT_NEAR(xyz[3 * i + 1], 1.0f, 2e-3f); // 1 mm depth quantisation, amplified at grazing angles
}

// ------------------------------------------------------------- lifecycle

TEST(Fusion, PoseCorrectionMovesEverySensorsScan)
{
    DenseConfig cfg;
    cfg.occupancy = true;
    const Pose T1 = makePose(0.0f, 0.0f, 0.0f);
    const Pose T2 = makePose(0.4f, -0.1f, 0.25f, 12.0f);
    auto scan = [](unsigned seed, int sensor, const Pose& mount) {
        DepthFrame f = frameOf(wavyDepth(seed));
        f.sensor = sensor;
        f.T_cam_sensor = mount;
        f.fb = 366.6667f * (sensor == 0 ? 0.12f : 0.05f);
        return f;
    };

    DenseMap moved(cfg), fresh(cfg);
    ASSERT_TRUE(moved.insert_keyframe(1, T1, scan(1, 0, Pose::Identity())));
    ASSERT_TRUE(moved.add_scan(1, scan(2, 1, nearInFar())));
    ASSERT_TRUE(moved.update_pose(1, T2));

    ASSERT_TRUE(fresh.insert_keyframe(1, T2, scan(1, 0, Pose::Identity())));
    ASSERT_TRUE(fresh.add_scan(1, scan(2, 1, nearInFar())));

    expectSameCloud(moved, fresh, 1e-4f);
    EXPECT_EQ(sortedOcc(*moved.occupancy(), Occupancy::Occupied), sortedOcc(*fresh.occupancy(), Occupancy::Occupied));
    EXPECT_EQ(sortedOcc(*moved.occupancy(), Occupancy::Free), sortedOcc(*fresh.occupancy(), Occupancy::Free));
}

TEST(Fusion, AddingAScanLaterEqualsAddingItUpFront)
{
    // The second sensor's image usually turns up a poll or two after the
    // keyframe, possibly after the keyframe has already been re-integrated.
    DenseConfig cfg;
    cfg.occupancy = true;
    const Pose T1 = makePose(0.0f, 0.0f, 0.0f);
    const Pose T2 = makePose(0.3f, 0.0f, 0.1f, 6.0f);
    DepthFrame a = frameOf(wavyDepth(3));
    DepthFrame b = frameOf(wavyDepth(4));
    b.sensor = 1;
    b.T_cam_sensor = nearInFar();

    DenseMap late(cfg), early(cfg);
    ASSERT_TRUE(late.insert_keyframe(1, T1, a));
    ASSERT_TRUE(late.update_pose(1, T2));
    ASSERT_TRUE(late.add_scan(1, b));

    ASSERT_TRUE(early.insert_keyframe(1, T2, a));
    ASSERT_TRUE(early.add_scan(1, b));

    expectSameCloud(late, early, 1e-4f);
    EXPECT_EQ(sortedOcc(*late.occupancy(), Occupancy::Free), sortedOcc(*early.occupancy(), Occupancy::Free));
}

TEST(Fusion, ScanAddedToAnInactiveKeyframeWaitsForActivation)
{
    DenseConfig cfg;
    DenseMap m(cfg);
    ASSERT_TRUE(m.insert_keyframe(1, Pose::Identity(), centrePixel(2.0f, 0), /*active=*/false));
    ASSERT_TRUE(m.add_scan(1, centrePixel(3.0f, 1)));
    EXPECT_EQ(m.num_voxels(), 0u);
    EXPECT_TRUE(m.set_active(1, true));
    EXPECT_EQ(m.num_voxels(), 2u);
}

TEST(Fusion, RemoveTakesOutAllScansAndChurnLeavesNothing)
{
    DenseConfig cfg;
    cfg.occupancy = true;
    cfg.occ_ray_stride = 2;
    DenseMap m(cfg);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> tr(-1.5f, 1.5f), yaw(-30.0f, 30.0f);
    for (std::uint64_t i = 0; i < 8; ++i)
    {
        DepthFrame a = frameOf(wavyDepth(static_cast<unsigned>(50 + i)), 8);
        a.fb = 44.0f;
        DepthFrame b = frameOf(wavyDepth(static_cast<unsigned>(70 + i)), 8);
        b.sensor = 1;
        b.T_cam_sensor = nearInFar();
        b.fb = 18.3f;
        ASSERT_TRUE(m.insert_keyframe(i, makePose(tr(rng), tr(rng), tr(rng), yaw(rng)), a));
        ASSERT_TRUE(m.add_scan(i, b));
    }
    EXPECT_EQ(m.num_scans(), 16u);
    for (int round = 0; round < 3; ++round)
        for (std::uint64_t i = 0; i < 8; ++i)
            m.update_pose(i, makePose(tr(rng), tr(rng), tr(rng), yaw(rng)));
    for (std::uint64_t i = 0; i < 8; ++i)
        EXPECT_TRUE(m.remove_keyframe(i));
    EXPECT_EQ(m.num_scans(), 0u);
    EXPECT_EQ(m.num_voxels(), 0u);
    EXPECT_EQ(m.occupancy()->num_blocks(), 0u);
}

// --------------------------------------------------------- range weighting

TEST(Fusion, UnweightedCentroidIsThePlainMean)
{
    DenseConfig cfg;
    cfg.voxel_size_m = 0.1f;
    DenseMap m(cfg);
    // Two points in the same voxel (z in [2.0, 2.1)), seen from the same place.
    ASSERT_TRUE(m.insert_keyframe(1, makePose(0.05f, 0.05f, 0.0f), centrePixel(2.02f)));
    ASSERT_TRUE(m.insert_keyframe(2, makePose(0.05f, 0.05f, 0.0f), centrePixel(2.08f)));
    std::vector<float> xyz;
    ASSERT_EQ(m.extract_points(xyz), 1u);
    EXPECT_NEAR(xyz[2], 2.05f, 1e-4f);
}

TEST(Fusion, CloserObservationDominatesTheCentroid)
{
    // The same voxel is observed once from 1 m and once from 4 m. With
    // stereo-depth weighting (sigma_z ~ z^2) the 1 m observation carries
    // (4/1)^4 = 256 times the weight.
    DenseConfig cfg;
    cfg.voxel_size_m = 0.1f;
    DenseMap m(cfg);
    DepthFrame close = centrePixel(1.0f);
    close.fb = 44.0f;
    DepthFrame far = centrePixel(4.0f);
    far.fb = 44.0f;
    // close sees world z = 2.02, far sees world z = 2.08
    ASSERT_TRUE(m.insert_keyframe(1, makePose(0.05f, 0.05f, 1.02f), close));
    ASSERT_TRUE(m.insert_keyframe(2, makePose(0.05f, 0.05f, -1.92f), far));
    std::vector<float> xyz;
    ASSERT_EQ(m.extract_points(xyz), 1u);
    const float expected = (256.0f * 2.02f + 2.08f) / 257.0f;
    EXPECT_NEAR(xyz[2], expected, 1e-4f);
    EXPECT_LT(xyz[2], 2.025f);
}

TEST(Fusion, LongerBaselineDominatesAtEqualRange)
{
    // Far pair (12 cm) against near pair (5 cm) at the same 3 m range:
    // weight ratio (0.12 / 0.05)^2 = 5.76.
    DenseConfig cfg;
    cfg.voxel_size_m = 0.1f;
    DenseMap m(cfg);
    DepthFrame wide = centrePixel(3.02f, 0);
    wide.fb = 366.6667f * 0.12f;
    DepthFrame narrow = centrePixel(3.08f, 1);
    narrow.fb = 366.6667f * 0.05f;
    ASSERT_TRUE(m.insert_keyframe(1, makePose(0.05f, 0.05f, 0.0f), wide));
    ASSERT_TRUE(m.add_scan(1, narrow));
    std::vector<float> xyz;
    ASSERT_EQ(m.extract_points(xyz), 1u);
    // Weights also carry the 1/z^4 term, which differs slightly between 3.02 and 3.08.
    const double ww = std::pow(0.12 / (3.02 * 3.02), 2), wn = std::pow(0.05 / (3.08 * 3.08), 2);
    EXPECT_NEAR(xyz[2], static_cast<float>((ww * 3.02 + wn * 3.08) / (ww + wn)), 1e-4f);
    EXPECT_LT(xyz[2], 3.035f);
}

TEST(Fusion, RemovingAHeavyObservationRestoresTheLightOne)
{
    // Weights differ by orders of magnitude; subtracting the heavy point
    // must leave the light point's position intact.
    DenseConfig cfg;
    cfg.voxel_size_m = 0.1f;
    DenseMap m(cfg);
    DepthFrame close = centrePixel(0.3f);
    close.fb = 44.0f;
    DepthFrame far = centrePixel(7.5f);
    far.fb = 44.0f;
    ASSERT_TRUE(m.insert_keyframe(1, makePose(0.05f, 0.05f, 1.72f), close)); // z = 2.02
    ASSERT_TRUE(m.insert_keyframe(2, makePose(0.05f, 0.05f, -5.42f), far));  // z = 2.08
    ASSERT_TRUE(m.remove_keyframe(1));
    std::vector<float> xyz;
    ASSERT_EQ(m.extract_points(xyz), 1u);
    EXPECT_NEAR(xyz[2], 2.08f, 1e-4f);
}

// ------------------------------------------------- per-sensor depth ranges

TEST(Fusion, DecimationHonoursAnExplicitRange)
{
    const std::vector<float> d = {0.1f, 0.4f, 2.9f, 3.1f, 7.0f, 9.0f};
    const DepthFrame nearRange = decimate_depth_f32(d.data(), 6, 1, 6 * sizeof(float), kK, 1, 0.3f, 3.0f);
    const DepthFrame farRange = decimate_depth_f32(d.data(), 6, 1, 6 * sizeof(float), kK, 1, 1.0f, 8.0f);
    const std::vector<std::uint16_t> wantNear = {0, 400, 2900, 0, 0, 0};
    const std::vector<std::uint16_t> wantFar = {0, 0, 2900, 3100, 7000, 0};
    EXPECT_EQ(nearRange.depth_mm, wantNear);
    EXPECT_EQ(farRange.depth_mm, wantFar);

    const std::vector<std::uint16_t> mm = {100, 400, 2900, 3100, 7000, 9000};
    const DepthFrame u16 = decimate_depth_u16(mm.data(), 6, 1, 6 * sizeof(std::uint16_t), kK, 1, 0.3f, 3.0f);
    EXPECT_EQ(u16.depth_mm, wantNear);
}

// ------------------------------------------------------------- PoseBuffer

TEST(PoseBuffer, EmptyKnowsNothing)
{
    PoseBuffer b;
    Pose T;
    EXPECT_TRUE(b.empty());
    EXPECT_FALSE(b.at(1.0, T));
    EXPECT_FALSE(b.relative(1.0, 1.0, T));
    EXPECT_LT(b.newest(), 0.0);
}

TEST(PoseBuffer, ReturnsExactSamples)
{
    PoseBuffer b;
    b.push(1.0, makePose(1, 0, 0));
    b.push(1.1, makePose(2, 0, 0));
    Pose T;
    ASSERT_TRUE(b.at(1.1, T));
    EXPECT_NEAR(T.translation().x(), 2.0f, 1e-6f);
    ASSERT_TRUE(b.at(1.0, T));
    EXPECT_NEAR(T.translation().x(), 1.0f, 1e-6f);
}

TEST(PoseBuffer, InterpolatesTranslationAndRotation)
{
    PoseBuffer b;
    b.push(0.0, makePose(0, 0, 0, 0.0f));
    b.push(0.1, makePose(1, 2, 3, 10.0f));
    Pose T;
    ASSERT_TRUE(b.at(0.03, T));
    EXPECT_NEAR(T.translation().x(), 0.3f, 1e-5f);
    EXPECT_NEAR(T.translation().y(), 0.6f, 1e-5f);
    EXPECT_NEAR(T.translation().z(), 0.9f, 1e-5f);
    const Eigen::AngleAxisf aa(T.linear());
    EXPECT_NEAR(aa.angle() * 180.0f / 3.14159265f, 3.0f, 1e-3f);
    EXPECT_NEAR(std::fabs(aa.axis().y()), 1.0f, 1e-4f);
}

TEST(PoseBuffer, RefusesTimesOutsideTheHistory)
{
    PoseBuffer b;
    b.push(1.0, makePose(0, 0, 0));
    b.push(1.1, makePose(1, 0, 0));
    Pose T;
    EXPECT_FALSE(b.at(0.9, T));
    EXPECT_FALSE(b.at(1.2, T));
}

TEST(PoseBuffer, DoesNotInterpolateAcrossATrackingGap)
{
    PoseBuffer b(128, 0.5);
    b.push(1.0, makePose(0, 0, 0));
    b.push(2.0, makePose(5, 0, 0)); // 1 s with no tracked frame
    Pose T;
    EXPECT_FALSE(b.at(1.5, T));
    EXPECT_TRUE(b.at(2.0, T)); // the samples themselves are still valid
}

TEST(PoseBuffer, RelativeMotionIsExpressedInTheReferenceFrame)
{
    // Camera yawed +90 deg (its +Z is world +X) moving 0.2 m along world +X:
    // in its own frame that is 0.2 m forward (+Z).
    PoseBuffer b;
    b.push(0.0, makePose(0.0f, 0, 0, 90.0f));
    b.push(0.1, makePose(0.2f, 0, 0, 90.0f));
    Pose rel;
    ASSERT_TRUE(b.relative(0.0, 0.1, rel));
    EXPECT_NEAR(rel.translation().x(), 0.0f, 1e-5f);
    EXPECT_NEAR(rel.translation().z(), 0.2f, 1e-5f);
    // Halfway, and in the other direction.
    ASSERT_TRUE(b.relative(0.1, 0.05, rel));
    EXPECT_NEAR(rel.translation().z(), -0.1f, 1e-5f);
    ASSERT_TRUE(b.relative(0.05, 0.05, rel));
    EXPECT_NEAR(rel.translation().norm(), 0.0f, 1e-6f);
}

TEST(PoseBuffer, RelativeMotionIsIndependentOfTheWorldFrame)
{
    // The same motion described in two different world frames (as before
    // and after a loop closure) gives the same relative transform.
    const Pose a0 = makePose(1, 2, 3, 20.0f, 5.0f), a1 = makePose(1.1f, 2.05f, 3.2f, 24.0f, 6.0f);
    const Pose W = makePose(-7, 4, 2, 130.0f, -15.0f);
    PoseBuffer b1, b2;
    b1.push(0.0, a0);
    b1.push(0.1, a1);
    b2.push(0.0, W * a0);
    b2.push(0.1, W * a1);
    Pose r1, r2;
    ASSERT_TRUE(b1.relative(0.0, 0.04, r1));
    ASSERT_TRUE(b2.relative(0.0, 0.04, r2));
    EXPECT_LT((r1.matrix() - r2.matrix()).norm(), 1e-4f);
}

TEST(PoseBuffer, KeepsOnlyTheNewestSamples)
{
    PoseBuffer b(4);
    for (int i = 0; i < 10; ++i)
        b.push(0.1 * i, makePose(static_cast<float>(i), 0, 0));
    EXPECT_EQ(b.size(), 4u);
    Pose T;
    EXPECT_FALSE(b.at(0.3, T));
    EXPECT_TRUE(b.at(0.75, T));
    EXPECT_NEAR(T.translation().x(), 7.5f, 1e-4f);
}

TEST(PoseBuffer, RestartsWhenTimeGoesBackwards)
{
    PoseBuffer b;
    b.push(10.0, makePose(1, 0, 0));
    b.push(10.1, makePose(2, 0, 0));
    b.push(0.5, makePose(9, 0, 0)); // bag replayed
    EXPECT_EQ(b.size(), 1u);
    Pose T;
    EXPECT_FALSE(b.at(10.0, T));
    EXPECT_TRUE(b.at(0.5, T));
}

// ---------------------------------------------------- motion compensation

TEST(Fusion, MotionCompensatedScanLandsWhereTheSurfaceIs)
{
    // The vehicle moves forward at 1.5 m/s. The SLAM camera's keyframe is
    // at t = 0.05; the second camera (same mounting, for clarity) exposes
    // at t = 0.03, 3 cm further back, and so measures the wall 3 cm deeper.
    const float wallZ = 3.0f;
    PoseBuffer poses;
    poses.push(-0.0167, makePose(0, 0, -0.025f)); // z(t) = 1.5 * (t - 0.05) + 0.075 ...
    poses.push(0.05, makePose(0, 0, 0.075f));
    const Pose Tkf = makePose(0, 0, 0.075f);
    const double tKf = 0.05, tSecond = 0.03;
    Pose camAtSecond;
    ASSERT_TRUE(poses.at(tSecond, camAtSecond));
    const float zSecond = camAtSecond.translation().z(); // 0.045
    EXPECT_NEAR(zSecond, 0.045f, 1e-4f);

    Pose rel;
    ASSERT_TRUE(poses.relative(tKf, tSecond, rel));

    DenseConfig cfg;
    cfg.voxel_size_m = 0.01f; // fine voxels so a 3 cm error is visible
    DenseMap compensated(cfg), naive(cfg);

    DepthFrame second = centrePixel(wallZ - zSecond, 1);
    DepthFrame withMotion = second, without = second;
    withMotion.T_cam_sensor = rel;
    ASSERT_TRUE(compensated.insert_keyframe(1, Tkf, withMotion));
    ASSERT_TRUE(naive.insert_keyframe(1, Tkf, without));

    std::vector<float> xyz;
    ASSERT_EQ(compensated.extract_points(xyz), 1u);
    EXPECT_NEAR(xyz[2], wallZ, 1.5e-3f);
    ASSERT_EQ(naive.extract_points(xyz), 1u);
    EXPECT_NEAR(xyz[2], wallZ + 0.03f, 1.5e-3f); // the error compensation removes
}
