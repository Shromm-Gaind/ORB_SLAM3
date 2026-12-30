// Unit tests for dense_mapping::StillWater (include/StillWater.h). Eigen and OpenCV's core and imgproc.
//
// The scene is level ground under a camera pitched down, a wall of trees 30 m ahead, and an ellipse of still water
// 4 m ahead. The disparity is what a matcher that makes no mistakes gives: the ground's, the wall's, and in the
// water the wall's as the mirror shows it, under the ground. Water that shows sky is bright, smooth and has none.
// A shore seen on its far side only has no ground nearer than the water's middle, and beyond it a bank that rises
// to one side.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "StillWater.h"

using namespace dense_mapping;

namespace {

constexpr int kWidth = 640, kHeight = 400;
constexpr float kFocal = 350.0f, kBaseline = 0.2f, kFb = kFocal * kBaseline;
constexpr double kEyeHeight = 1.2, kPitchDown = 0.26, kWallAt = 30.0;
constexpr double kWaterAt = 4.0, kWaterAlong = 1.2, kWaterAcross = 1.0;
constexpr int kWaterRow = 215;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr double kPi = 3.14159265358979323846;

constexpr float kBankPxPerPx = 0.006f;

enum class Water { None, ShowsTrees, ShowsTreesAndSky };
enum class Shore { AllRound, FarSideBanked };

struct Scene {
    int width = kWidth, height = kHeight;
    float fb = kFb;
    Intrinsics K;
    Eigen::Vector3f up;
    std::vector<std::uint8_t> left;
    std::vector<float> disparity, surface;
    std::vector<char> water;

    std::size_t at(int x, int y) const { return static_cast<std::size_t>(y) * width + x; }
};

std::uint8_t Grain(int x, int y)
{
    std::uint32_t h = static_cast<std::uint32_t>(x) * 374761393u + static_cast<std::uint32_t>(y) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return static_cast<std::uint8_t>(60 + (h ^ (h >> 16)) % 80);
}

/// The scene through a camera `times` as fine.
Scene Render(Water water, int times = 1, Shore shore = Shore::AllRound)
{
    Scene scene;
    scene.width = kWidth * times;
    scene.height = kHeight * times;
    scene.fb = kFb * times;
    const double focal = kFocal * times;
    scene.K.fx = scene.K.fy = static_cast<float>(focal);
    scene.K.cx = 0.5f * scene.width;
    scene.K.cy = 0.5f * scene.height;
    const Eigen::Vector3d up(0.0, -std::cos(kPitchDown), -std::sin(kPitchDown));
    const Eigen::Vector3d ahead = (Eigen::Vector3d::UnitZ() - Eigen::Vector3d::UnitZ().dot(up) * up).normalized();
    scene.up = up.cast<float>();
    const std::size_t pixels = static_cast<std::size_t>(scene.width) * scene.height;
    scene.left.assign(pixels, 0);
    scene.disparity.assign(pixels, kNaN);
    scene.surface.assign(pixels, kNaN);
    scene.water.assign(pixels, 0);
    for (int y = 0; y < scene.height; ++y)
        for (int x = 0; x < scene.width; ++x)
        {
            const std::size_t i = scene.at(x, y);
            const Eigen::Vector3d ray((x - scene.K.cx) / focal, (y - scene.K.cy) / focal, 1.0);
            const double to_wall = kWallAt / ahead.dot(ray);
            const double to_ground = up.dot(ray) < 0 ? -kEyeHeight / up.dot(ray) : std::numeric_limits<double>::infinity();
            scene.left[i] = Grain(x / times, y / times);
            if (to_wall < to_ground)
            {
                scene.disparity[i] = static_cast<float>(scene.fb / to_wall);
                continue;
            }
            scene.surface[i] = scene.disparity[i] = static_cast<float>(scene.fb / to_ground);
            const Eigen::Vector3d ground = to_ground * ray;
            const double along = (ahead.dot(ground) - kWaterAt) / kWaterAlong, across = ground.x() / kWaterAcross;
            if (water == Water::None || along * along + across * across >= 1.0)
            {
                if (shore == Shore::FarSideBanked)
                    scene.disparity[i] = along > 0 ? scene.disparity[i] + kBankPxPerPx * (x - scene.K.cx) : kNaN;
                continue;
            }
            scene.water[i] = 1;
            if (water == Water::ShowsTreesAndSky && along < 0)
            {
                scene.disparity[i] = kNaN;
                scene.left[i] = 230;
                continue;
            }
            const Eigen::Vector3d mirrored = ray - 2.0 * ray.dot(up) * up;
            const Eigen::Vector3d seen = ground + (kWallAt - ahead.dot(ground)) / ahead.dot(mirrored) * mirrored;
            const Eigen::Vector3d under = seen - 2.0 * (up.dot(seen) + kEyeHeight) * up;
            scene.disparity[i] = static_cast<float>(scene.fb / under.z());
        }
    return scene;
}

/// `up` turned about the camera's line of sight.
Eigen::Vector3f Rolled(const Eigen::Vector3f& up, double degrees)
{
    const double turn = degrees * kPi / 180.0;
    return Eigen::Vector3f(static_cast<float>(std::cos(turn) * up.x() - std::sin(turn) * up.y()),
                           static_cast<float>(std::sin(turn) * up.x() + std::cos(turn) * up.y()), up.z());
}

/// A map the camera sits in with `up` its z.
Eigen::Matrix3f Facing(const Eigen::Vector3f& up)
{
    const Eigen::Vector3f right = up.unitOrthogonal();
    Eigen::Matrix3f map_from_camera;
    map_from_camera << right.transpose(), up.cross(right).transpose(), up.transpose();
    return map_from_camera;
}

struct Counted {
    int water = 0, water_on_surface = 0, elsewhere_changed = 0;
};

Counted Compare(const Scene& scene, const std::vector<float>& before, const std::vector<float>& after)
{
    Counted counted;
    for (std::size_t i = 0; i < after.size(); ++i)
    {
        if (scene.water[i])
        {
            ++counted.water;
            counted.water_on_surface += std::abs(after[i] - scene.surface[i]) < 0.3f * scene.width / kWidth;
        }
        else if (!(after[i] == before[i]))
            ++counted.elsewhere_changed;
    }
    return counted;
}

TEST(StillWater, WaterThatShowsTreesIsGivenItsSurface)
{
    const Scene scene = Render(Water::ShowsTrees);
    std::vector<float> disparity = scene.disparity;
    const float under_before = disparity[scene.at(kWidth / 2, kWaterRow)];
    StillWater water;
    const StillWaterFound found = water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(scene.up), disparity.data());
    const Counted counted = Compare(scene, scene.disparity, disparity);
    ASSERT_GT(counted.water, 5000);
    EXPECT_LT(under_before, 0.5f * scene.surface[scene.at(kWidth / 2, kWaterRow)]);
    EXPECT_EQ(found.regions, 1);
    EXPECT_GT(counted.water_on_surface, 0.98 * counted.water);
    EXPECT_LT(counted.elsewhere_changed, 0.03 * counted.water);
}

TEST(StillWater, TheHalfThatShowsOnlySkyIsGivenItsSurfaceToo)
{
    const Scene scene = Render(Water::ShowsTreesAndSky);
    std::vector<float> disparity = scene.disparity;
    StillWater water;
    const StillWaterFound found = water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(scene.up), disparity.data());
    const Counted counted = Compare(scene, scene.disparity, disparity);
    EXPECT_EQ(found.regions, 1);
    EXPECT_GT(counted.water_on_surface, 0.98 * counted.water);
    EXPECT_LT(counted.elsewhere_changed, 0.03 * counted.water);
}

TEST(StillWater, InAPictureTwiceAsFineEveryPixelOfTheWaterIsGivenItsSurface)
{
    const Scene scene = Render(Water::ShowsTreesAndSky, 2);
    std::vector<float> disparity = scene.disparity;
    StillWater water;
    const StillWaterFound found =
        water.fill(scene.left.data(), scene.width, scene.height, scene.K, scene.fb, Facing(scene.up), disparity.data());
    const Counted counted = Compare(scene, scene.disparity, disparity);
    ASSERT_GT(counted.water, 20000);
    EXPECT_EQ(found.regions, 1);
    EXPECT_GT(counted.water_on_surface, 0.98 * counted.water);
    EXPECT_LT(counted.elsewhere_changed, 0.03 * counted.water);
}

TEST(StillWater, DryGroundIsLeftAlone)
{
    const Scene scene = Render(Water::None);
    std::vector<float> disparity = scene.disparity;
    StillWater water;
    const StillWaterFound found = water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(scene.up), disparity.data());
    EXPECT_EQ(found.regions, 0);
    EXPECT_EQ(Compare(scene, scene.disparity, disparity).elsewhere_changed, 0);
}

TEST(StillWater, WhatStandsInTheWaterKeepsItsDepth)
{
    Scene scene = Render(Water::ShowsTrees);
    const float standing = scene.surface[scene.at(kWidth / 2, kWaterRow)] + 6.0f;
    for (int y = kWaterRow - 10; y < kWaterRow + 10; ++y)
        for (int x = kWidth / 2 - 10; x < kWidth / 2 + 10; ++x)
        {
            ASSERT_TRUE(scene.water[scene.at(x, y)]);
            scene.disparity[scene.at(x, y)] = standing;
        }
    std::vector<float> disparity = scene.disparity;
    StillWater water;
    water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(scene.up), disparity.data());
    EXPECT_FLOAT_EQ(disparity[scene.at(kWidth / 2, kWaterRow)], standing);
    EXPECT_NEAR(disparity[scene.at(kWidth / 2 + 40, kWaterRow)], scene.surface[scene.at(kWidth / 2 + 40, kWaterRow)], 0.3f);
}

TEST(StillWater, TheGroundsOwnNormalIsFound)
{
    const Scene scene = Render(Water::ShowsTrees);
    std::vector<float> disparity = scene.disparity;
    StillWater water;
    const StillWaterFound found = water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(Rolled(scene.up, 20.0)), disparity.data());
    EXPECT_GT(found.up.dot(scene.up), std::cos(1.0 * kPi / 180.0));
}

TEST(StillWater, WithUpTwentyDegreesOutTheWaterIsFoundAsWell)
{
    const Scene scene = Render(Water::ShowsTreesAndSky);
    std::vector<float> disparity = scene.disparity, turned = scene.disparity;
    StillWater water;
    water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(scene.up), disparity.data());
    const StillWaterFound found = water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(Rolled(scene.up, 20.0)), turned.data());
    const Counted counted = Compare(scene, scene.disparity, turned);
    EXPECT_EQ(found.regions, 1);
    EXPECT_GT(counted.water_on_surface, 0.98 * counted.water);
    EXPECT_LT(counted.elsewhere_changed, 0.03 * counted.water);
    EXPECT_LT(Compare(scene, disparity, turned).elsewhere_changed, 0.01 * counted.water);
}

TEST(StillWater, WithNoGroundNearTheUpGivenNothingIsDone)
{
    const Scene scene = Render(Water::ShowsTrees);
    std::vector<float> disparity = scene.disparity;
    StillWater water;
    const StillWaterFound found = water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(Rolled(scene.up, 60.0)), disparity.data());
    EXPECT_EQ(found.regions, 0);
    EXPECT_TRUE(found.up.isZero());
    EXPECT_EQ(Compare(scene, scene.disparity, disparity).elsewhere_changed, 0);
    EXPECT_EQ(Compare(scene, scene.disparity, disparity).water_on_surface, 0);
}

TEST(StillWater, FromAShoreBankedOnItsFarSideAloneTheWaterIsLaidAslant)
{
    const Scene scene = Render(Water::ShowsTrees, 1, Shore::FarSideBanked);
    std::vector<float> disparity = scene.disparity;
    StillWater water;
    const StillWaterFound found = water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(scene.up), disparity.data());
    const Counted counted = Compare(scene, scene.disparity, disparity);
    EXPECT_EQ(found.regions, 1);
    EXPECT_LT(counted.water_on_surface, 0.8 * counted.water);
}

TEST(StillWater, WaterSeenLevelBeforeIsLaidLevelFromThatShoreToo)
{
    const Scene first = Render(Water::ShowsTrees), scene = Render(Water::ShowsTrees, 1, Shore::FarSideBanked);
    std::vector<float> before = first.disparity, disparity = scene.disparity;
    StillWater water;
    water.fill(first.left.data(), kWidth, kHeight, first.K, kFb, Facing(first.up), before.data());
    const StillWaterFound found = water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(scene.up), disparity.data());
    const Counted counted = Compare(scene, scene.disparity, disparity);
    EXPECT_EQ(found.regions, 1);
    EXPECT_GT(counted.water_on_surface, 0.98 * counted.water);
}

TEST(StillWater, TheTiltIsForgottenOnceNoWaterHasBeenSeenForAWhile)
{
    const Scene first = Render(Water::ShowsTrees), dry = Render(Water::None), scene = Render(Water::ShowsTrees, 1, Shore::FarSideBanked);
    std::vector<float> before = first.disparity, disparity = scene.disparity;
    StillWater water;
    water.fill(first.left.data(), kWidth, kHeight, first.K, kFb, Facing(first.up), before.data());
    for (int picture = 0; picture < StillWaterConfig().level_forget_after; ++picture)
    {
        std::vector<float> ground = dry.disparity;
        water.fill(dry.left.data(), kWidth, kHeight, dry.K, kFb, Facing(dry.up), ground.data());
    }
    water.fill(scene.left.data(), kWidth, kHeight, scene.K, kFb, Facing(scene.up), disparity.data());
    const Counted counted = Compare(scene, scene.disparity, disparity);
    EXPECT_LT(counted.water_on_surface, 0.8 * counted.water);
}

} // namespace
