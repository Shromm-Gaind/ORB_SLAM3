// Unit tests for dense_mapping::GroundSurface (include/GroundSurface.h). Eigen only.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "GroundSurface.h"
#include "OccupancyGrid.h"

using namespace dense_mapping;

namespace {

constexpr int kSide = 9, kLevels = 10;
constexpr float kCell = 0.2f;

struct Cloud {
    std::vector<float> xyz, precision;

    void add(int ix, int iy, float z, float seen_from_m)
    {
        xyz.insert(xyz.end(), {(static_cast<float>(ix) + 0.5f) * kCell, (static_cast<float>(iy) + 0.5f) * kCell, z});
        const float pixel = seen_from_m / 360.0f;
        precision.insert(precision.end(), {1.0e4f, 12.0f / (pixel * pixel), 0.0f});
    }
};

Cloud FlatGroundSeenFrom(float metres)
{
    Cloud cloud;
    for (int ix = 0; ix < kSide; ++ix)
        for (int iy = 0; iy < kSide; ++iy)
            cloud.add(ix, iy, 0.05f, metres);
    return cloud;
}

float StandingAtMiddle(const Cloud& cloud, float farther)
{
    const std::vector<std::uint8_t> states(static_cast<std::size_t>(kSide) * kSide * kLevels, static_cast<std::uint8_t>(Occupancy::Occupied));
    GroundSurface surface;
    surface.fit(Eigen::Vector3f::Zero(), kCell, kSide, kLevels * kCell, cloud.xyz, cloud.precision, states, kSide, kLevels, kCell, SurfaceOptions());
    surface.stand(1.0f, 0.05f, farther);
    return surface.standing()[4 * kSide + 4];
}

TEST(GroundSurfaceStand, APointSeenOnlyFromAfarDoesNotStandOverGroundSeenNear)
{
    Cloud cloud = FlatGroundSeenFrom(2.0f);
    cloud.add(4, 4, 0.45f, 5.0f);
    EXPECT_LT(StandingAtMiddle(cloud, 1.5f), 0.1f);
    EXPECT_NEAR(StandingAtMiddle(cloud, 0.0f), 0.4f, 0.05f);
}

TEST(GroundSurfaceStand, APointSeenFromAsNearStands)
{
    Cloud cloud = FlatGroundSeenFrom(2.0f);
    cloud.add(4, 4, 0.45f, 2.5f);
    EXPECT_NEAR(StandingAtMiddle(cloud, 1.5f), 0.4f, 0.05f);
}

TEST(GroundSurfaceStand, WhatWasOnlyEverSeenFromAfarStands)
{
    Cloud cloud = FlatGroundSeenFrom(6.0f);
    cloud.add(4, 4, 0.45f, 6.0f);
    EXPECT_NEAR(StandingAtMiddle(cloud, 1.5f), 0.4f, 0.05f);
}

struct Placing {
    std::vector<float> xyz, precision;

    void add(int ix, int iy, float z, float sideways_m_a_pixel)
    {
        xyz.insert(xyz.end(), {(static_cast<float>(ix) + 0.5f) * kCell, (static_cast<float>(iy) + 0.5f) * kCell, z});
        precision.insert(precision.end(), {1.0e4f, 1.0e4f, 1.0f / (sideways_m_a_pixel * sideways_m_a_pixel)});
    }

    Placing(float thing_sideways_m_a_pixel)
    {
        for (int ix = 0; ix < kSide; ++ix)
            for (int iy = 0; iy < kSide; ++iy)
                add(ix, iy, 0.05f, 0.05f);
        add(4, 4, 0.45f, thing_sideways_m_a_pixel);
    }

    GroundSurface fitted(float placed, float disparity_sd_px) const
    {
        const std::vector<std::uint8_t> states(static_cast<std::size_t>(kSide) * kSide * kLevels, static_cast<std::uint8_t>(Occupancy::Occupied));
        SurfaceOptions options;
        options.placed = placed;
        options.disparity_sd_px = disparity_sd_px;
        GroundSurface surface;
        surface.fit(Eigen::Vector3f::Zero(), kCell, kSide, kLevels * kCell, xyz, precision, states, kSide, kLevels, kCell, options);
        surface.stand(1.0f, 0.05f);
        return surface;
    }
};

TEST(GroundSurfacePlaced, APointThatMayLieColumnsAwayIsNotTaken)
{
    const GroundSurface surface = Placing(2.0f).fitted(0.5f, 0.2f);
    EXPECT_FALSE(std::isfinite(surface.standing()[4 * kSide + 4]) && surface.standing()[4 * kSide + 4] > 0.1f);
    EXPECT_EQ(surface.unplaced(), 1u);
    EXPECT_NEAR(surface.mean()[4 * kSide + 4], 0.05f, 0.02f);
}

TEST(GroundSurfacePlaced, APointSureOfItsColumnIsTaken)
{
    const GroundSurface surface = Placing(0.3f).fitted(0.5f, 0.2f);
    EXPECT_NEAR(surface.standing()[4 * kSide + 4], 0.4f, 0.05f);
    EXPECT_EQ(surface.unplaced(), 0u);
}

TEST(GroundSurfacePlaced, ALargerDisparityErrorPlacesFewer)
{
    EXPECT_EQ(Placing(0.5f).fitted(0.5f, 0.2f).unplaced(), 0u);
    EXPECT_EQ(Placing(0.5f).fitted(0.5f, 0.5f).unplaced(), 1u);
}

TEST(GroundSurfacePlaced, OffEveryPointIsTaken)
{
    const GroundSurface surface = Placing(2.0f).fitted(0.0f, 0.2f);
    EXPECT_NEAR(surface.standing()[4 * kSide + 4], 0.4f, 0.05f);
    EXPECT_EQ(surface.unplaced(), 0u);
}

constexpr int kWide = 21;

struct Fitted {
    GroundSurface surface;
    float mean(int ix, int iy) const { return surface.mean()[ix * kWide + iy]; }
    float standing(int ix, int iy) const { return surface.standing()[ix * kWide + iy]; }
};

void Fit(Fitted& fitted, const Cloud& cloud, const std::vector<Eigen::Vector3f>& driven, float joined)
{
    const std::vector<std::uint8_t> states(static_cast<std::size_t>(kWide) * kWide * kLevels, static_cast<std::uint8_t>(Occupancy::Occupied));
    SurfaceOptions options;
    options.joined = joined;
    fitted.surface.fit(Eigen::Vector3f::Zero(), kCell, kWide, kLevels * kCell, cloud.xyz, cloud.precision, states, kWide, kLevels, kCell, options, driven);
    fitted.surface.stand(1.0f, 0.05f, options.farther);
}

std::vector<Eigen::Vector3f> DrivenAlong(float x, float z)
{
    std::vector<Eigen::Vector3f> driven;
    for (int iy = 2; iy < kWide - 2; ++iy)
        driven.emplace_back(x, (static_cast<float>(iy) + 0.5f) * kCell, z);
    return driven;
}

// A deck 1.2 m wide and half a metre over a ditch on both sides, a rail 0.13 m high on its edge.
Cloud DeckOverADitch()
{
    Cloud cloud;
    for (int ix = 0; ix < kWide; ++ix)
    {
        for (int iy = 0; iy < kWide; ++iy)
        {
            const bool deck = ix >= 8 && ix <= 13;
            cloud.add(ix, iy, deck ? 1.0f : 0.5f, 2.0f);
            cloud.add(ix, iy, deck ? 1.04f : 0.54f, 2.0f);
            if (ix == 8)
                cloud.add(ix, iy, 1.13f, 2.0f);
        }
    }
    return cloud;
}

TEST(GroundSurfaceJoined, ADeckDrivenOnIsGroundToItsEdgeAndTheDitchAnotherBesideIt)
{
    Fitted fitted;
    Fit(fitted, DeckOverADitch(), DrivenAlong(2.2f, 1.18f), 0.6f);
    for (int ix = 8; ix <= 13; ++ix)
        EXPECT_NEAR(fitted.mean(ix, 10), 1.02f, 0.06f) << "deck column " << ix;
    EXPECT_LT(fitted.standing(8, 10), 0.2f);
    EXPECT_NEAR(fitted.mean(3, 10), 0.52f, 0.06f);
    EXPECT_NEAR(fitted.mean(17, 10), 0.52f, 0.06f);
}

TEST(GroundSurfaceJoined, WithNowhereDrivenTheDecksEdgeStandsOverTheDitch)
{
    Fitted fitted;
    Fit(fitted, DeckOverADitch(), {}, 0.6f);
    EXPECT_GT(fitted.standing(8, 10), 0.3f);
}

TEST(GroundSurfaceJoined, AThingWithNoGroundSeenUnderItStillStands)
{
    Cloud cloud;
    for (int ix = 0; ix < kWide; ++ix)
    {
        for (int iy = 0; iy < kWide; ++iy)
        {
            const bool bush = ix >= 12 && ix <= 14 && iy >= 9 && iy <= 11;
            for (const float z: bush ? std::vector<float>{1.3f, 1.45f, 1.6f} : std::vector<float>{1.0f, 1.04f})
                cloud.add(ix, iy, z, 2.0f);
        }
    }
    Fitted fitted;
    Fit(fitted, cloud, DrivenAlong(1.1f, 1.18f), 0.6f);
    EXPECT_NEAR(fitted.mean(13, 10), 1.02f, 0.08f);
    EXPECT_GT(fitted.standing(13, 10), 0.45f);
    EXPECT_GT(fitted.standing(12, 9), 0.45f);
}

TEST(GroundSurfaceJoined, ABankIsOneGround)
{
    Cloud cloud;
    for (int ix = 0; ix < kWide; ++ix)
        for (int iy = 0; iy < kWide; ++iy)
            cloud.add(ix, iy, 0.5f + 0.08f * static_cast<float>(ix), 2.0f);
    Fitted fitted;
    Fit(fitted, cloud, DrivenAlong(0.5f, 0.5f + 0.08f * 2.0f + 0.18f), 0.6f);
    for (int ix = 2; ix < kWide - 2; ix += 4)
    {
        EXPECT_NEAR(fitted.mean(ix, 10), 0.5f + 0.08f * static_cast<float>(ix), 0.04f);
        EXPECT_LT(fitted.standing(ix, 10), 0.1f);
    }
}

} // namespace
