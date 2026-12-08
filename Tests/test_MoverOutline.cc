// Tests for the outline of what moves (MoverOutline.h). Standard library only.

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "MoverOutline.h"

using namespace dense_mapping;

namespace {

const int kWide = 60, kHigh = 40;
const float kGround = 1.0f;

// A road falling away from the bottom row, and a box standing on it at one disparity. The row of road at
// the box's foot is within the ground's step of it, and goes with it.
struct Scene {
    std::vector<float> disparity, left, still, apart, right, down;
    int x0 = 20, x1 = 36, y0 = 12, y1 = 28;

    Scene()
        : disparity(kWide * kHigh), left(kWide * kHigh, 0.0f), still(kWide * kHigh, 1.0f),
          apart(kWide * kHigh, std::numeric_limits<float>::quiet_NaN()), right(kWide * kHigh, 0.0f), down(kWide * kHigh, 0.0f)
    {
        for (int v = 0; v < kHigh; ++v)
            for (int u = 0; u < kWide; ++u)
                disparity[v * kWide + u] = inside(u, v) ? box() : 2.0f + kGround * v;
    }

    // The box grown about its middle by `px` at its edge, each cell's flow off by up to `noise`.
    void grow(float px, float noise)
    {
        const float mu = 0.5f * (x0 + x1 - 1), mv = 0.5f * (y0 + y1 - 1), half = 0.5f * (x1 - x0);
        for (int v = y0; v < y1; ++v)
            for (int u = x0; u < x1; ++u)
            {
                const float wobble = noise * (((u * 7 + v * 13) % 5) - 2) / 2.0f;
                right[v * kWide + u] = px * (u - mu) / half + wobble;
                down[v * kWide + u] = px * (v - mv) / half - wobble;
            }
    }

    float box() const { return 2.0f + kGround * (y1 - 1); }
    bool inside(int u, int v) const { return u >= x0 && u < x1 && v >= y0 && v < y1; }

    OutlineCells cells() const
    {
        OutlineCells shown;
        shown.width = kWide;
        shown.height = kHigh;
        shown.disparity = disparity.data();
        shown.left_px = left.data();
        shown.still_px = still.data();
        shown.apart_px = apart.data();
        shown.left_right_px = right.data();
        shown.left_down_px = down.data();
        return shown;
    }

    int outside(const Outline& outline) const
    {
        int count = 0;
        for (int v = 0; v < kHigh; ++v)
            for (int u = 0; u < kWide; ++u)
                count += !inside(u, v) && outline.moving[v * kWide + u];
        return count;
    }

    int within(const Outline& outline) const
    {
        int count = 0;
        for (int v = y0; v < y1; ++v)
            for (int u = x0; u < x1; ++u)
                count += outline.moving[v * kWide + u] != 0;
        return count;
    }

    int area() const { return (x1 - x0) * (y1 - y0); }
};

TEST(MoverOutline, StillWorldHasNoOutline)
{
    Scene scene;
    const Outline outline = outline_movers(scene.cells(), kGround);
    EXPECT_EQ(outline.bodies, 0);
    EXPECT_EQ(outline.part, 0.0f);
}

TEST(MoverOutline, WhatMovesAcrossIsOutlinedWhole)
{
    Scene scene;
    for (int v = scene.y0; v < scene.y1; ++v)
        for (int u = scene.x0; u < scene.x1; ++u)
            scene.left[v * kWide + u] = 8.0f;
    const Outline outline = outline_movers(scene.cells(), kGround);
    EXPECT_EQ(outline.bodies, 1);
    EXPECT_EQ(scene.within(outline), scene.area());
    EXPECT_LE(scene.outside(outline), scene.x1 - scene.x0);
}

TEST(MoverOutline, RimThatMovesTakesTheBodyWithIt)
{
    Scene scene;
    for (int v = scene.y0; v < scene.y1; ++v)
        for (int u = scene.x0; u < scene.x1; ++u)
            if (u < scene.x0 + 3 || u >= scene.x1 - 3)
                scene.left[v * kWide + u] = 8.0f;
    const Outline outline = outline_movers(scene.cells(), kGround);
    EXPECT_EQ(scene.within(outline), scene.area());
    EXPECT_LE(scene.outside(outline), scene.x1 - scene.x0);
}

TEST(MoverOutline, WhatComesHeadOnIsOutlinedByItsDepth)
{
    Scene scene;
    for (int v = scene.y0; v < scene.y1; ++v)
        for (int u = scene.x0; u < scene.x1; ++u)
            scene.apart[v * kWide + u] = 0.2f * scene.box();
    const Outline outline = outline_movers(scene.cells(), kGround);
    EXPECT_EQ(scene.within(outline), scene.area());
    EXPECT_LE(scene.outside(outline), scene.x1 - scene.x0);
}

TEST(MoverOutline, WhatComesSlowlyShowsOverItsBody)
{
    Scene scene;
    for (int v = scene.y0; v < scene.y1; ++v)
        for (int u = scene.x0; u < scene.x1; ++u)
            scene.apart[v * kWide + u] = 0.04f * scene.box() + ((u + v) % 2 ? 0.1f : -0.1f);
    const Outline outline = outline_movers(scene.cells(), kGround);
    EXPECT_EQ(scene.within(outline), scene.area());
    EXPECT_LE(scene.outside(outline), scene.x1 - scene.x0);
}

TEST(MoverOutline, WhatGrowsMovesBeforeAnyCellOfItDoes)
{
    Scene scene;
    scene.grow(2.0f, 0.3f);
    const Outline outline = outline_movers(scene.cells(), kGround);
    EXPECT_EQ(outline.bodies, 1);
    EXPECT_EQ(scene.within(outline), scene.area());
}

TEST(MoverOutline, NoisyFlowDoesNotGrowABody)
{
    Scene scene;
    scene.grow(0.0f, 1.0f);
    EXPECT_EQ(outline_movers(scene.cells(), kGround).bodies, 0);
}

TEST(MoverOutline, HintsAddUpOverLooks)
{
    Scene scene;
    scene.grow(0.8f, 0.3f);
    const Bodies found = find_bodies(scene.cells(), kGround);
    bool hinted = false;
    for (const Body& body : found.bodies)
        hinted = hinted || (body.hints && !body.moves);
    ASSERT_TRUE(hinted);
    MoverTracks tracks;
    int looks = 0;
    while (looks < 10 && tracks.update(found).bodies == 0)
        ++looks;
    EXPECT_GE(looks, 2);
    EXPECT_LT(looks, 8);
}

TEST(MoverOutline, OneLookAloneIsNotOutlinedAndTwoAre)
{
    Scene still, moved;
    for (int v = moved.y0; v < moved.y1; ++v)
        for (int u = moved.x0; u < moved.x1; ++u)
            moved.left[v * kWide + u] = 8.0f;
    MoverTracks tracks;
    EXPECT_EQ(tracks.update(find_bodies(moved.cells(), kGround)).bodies, 0);
    EXPECT_EQ(tracks.update(find_bodies(still.cells(), kGround)).bodies, 0);
    MoverTracks again;
    again.update(find_bodies(moved.cells(), kGround));
    const Outline outline = again.update(find_bodies(moved.cells(), kGround));
    EXPECT_EQ(outline.bodies, 1);
    EXPECT_EQ(moved.within(outline), moved.area());
    int looks = 0;
    while (looks < 20 && again.update(find_bodies(still.cells(), kGround)).bodies > 0)
        ++looks;
    EXPECT_GT(looks, 1);
    EXPECT_LT(looks, 12);
}

TEST(MoverOutline, FewMovingCellsDoNotMoveABody)
{
    Scene scene;
    for (int u = scene.x0; u < scene.x0 + 6; ++u)
        scene.left[scene.y0 * kWide + u] = 8.0f;
    EXPECT_EQ(outline_movers(scene.cells(), kGround).bodies, 0);
}

TEST(MoverOutline, MovingGroundIsNotABody)
{
    Scene scene;
    for (int v = 30; v < kHigh; ++v)
        for (int u = 0; u < kWide; ++u)
            scene.left[v * kWide + u] = 8.0f;
    EXPECT_EQ(outline_movers(scene.cells(), kGround).bodies, 0);
}

TEST(MoverOutline, WidenedSetsTheMargin)
{
    std::vector<std::uint8_t> cells(kWide * kHigh, 0);
    cells[10 * kWide + 10] = 255;
    const std::vector<std::uint8_t> wide = widened(cells, kWide, kHigh, 2);
    int count = 0;
    for (std::uint8_t cell : wide)
        count += cell != 0;
    EXPECT_EQ(count, 25);
    EXPECT_TRUE(wide[8 * kWide + 12]);
    EXPECT_FALSE(wide[7 * kWide + 10]);
}

} // namespace
