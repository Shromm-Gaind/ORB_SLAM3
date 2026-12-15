// Tests for the stereo matcher (StereoDepth.h). Standard library only.
// The scenes and thresholds follow the tests of the Rust matcher this was
// ported from (sgm.rs, tvl1.rs).

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "StereoDepth.h"

using namespace dense_mapping;

namespace {

const float kNaN = std::numeric_limits<float>::quiet_NaN();

std::uint8_t speckle(std::int64_t x, std::int64_t y)
{
    std::uint64_t h = static_cast<std::uint64_t>((x * 0x9E3779B9ll) ^ (y * 0x85EBCA6Bll));
    h ^= h >> 15;
    h *= 0x2C1B3C6Dull;
    h ^= h >> 12;
    return static_cast<std::uint8_t>(h & 0xff);
}

// A textured picture and its pair: a far wall with a nearer square before it.
struct Scene {
    int width, height;
    std::vector<std::uint8_t> left, right;
    std::vector<float> truth;
};

Scene scene(int width, int height, int far, int near)
{
    Scene s{width, height, {}, {}, {}};
    const auto inside = [&](int x, int y) {
        return x >= width / 3 && x < 2 * width / 3 && y >= height / 4 && y < 3 * height / 4;
    };
    s.left.resize(static_cast<std::size_t>(width) * height);
    s.right = s.left;
    s.truth.resize(s.left.size());
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            const std::size_t i = static_cast<std::size_t>(y) * width + x;
            s.left[i] = speckle(x + (inside(x, y) ? 1000 : 0), y);
            s.truth[i] = static_cast<float>(inside(x, y) ? near : far);
            const int near_source = x + near;
            s.right[i] = (near_source < width && inside(near_source, y)) ? speckle(near_source + 1000, y)
                                                                        : speckle(x + far, y);
        }
    }
    return s;
}

// fb = 40 and a nearest depth of 1 m search disparities 0 .. 40.
StereoMatcher matcher(const Scene& s, bool eight_paths, bool refine, std::unique_ptr<StereoBackend> device = nullptr)
{
    StereoConfig cfg;
    cfg.eight_paths = eight_paths;
    cfg.census_slack = eight_paths ? 3 : 0;
    cfg.refine = refine;
    return StereoMatcher(s.width, s.height, 40.0f, 1.0f, 100.0f, cfg, std::move(device));
}

void expectSquareMatched(const Scene& s, const std::vector<float>& disparity, float tolerance)
{
    std::size_t matched = 0, good = 0;
    for (std::size_t i = 0; i < disparity.size(); ++i)
    {
        if (!std::isfinite(disparity[i]))
            continue;
        ++matched;
        good += std::fabs(disparity[i] - s.truth[i]) <= tolerance;
    }
    EXPECT_GT(matched, disparity.size() * 7 / 10);
    EXPECT_GT(good, matched * 97 / 100);
}

std::uint8_t textured(float x, int y)
{
    return static_cast<std::uint8_t>(128.0f + 60.0f * std::sin(x * 0.7f)
                                     + 40.0f * std::cos(x * 0.23f + static_cast<float>(y) * 0.5f));
}

// A device that declines everything, or does the work by borrowing the CPU's.
class FakeDevice final : public StereoBackend {
public:
    explicit FakeDevice(bool works, int* calls) : works_(works), calls_(calls), cpu_(make_cpu_stereo_backend()) {}
    const char* name() const override { return "fake"; }
    bool sgm(const std::uint8_t* l, const std::uint8_t* r, int w, int h, int levels, int slack, bool eight, float* dl,
             float* dr) override
    {
        ++*calls_;
        return works_ && cpu_->sgm(l, r, w, h, levels, slack, eight, dl, dr);
    }
    bool flow(const std::uint8_t* from, const std::uint8_t* to, int w, int h, float* u) override
    {
        ++*calls_;
        return works_ && cpu_->flow(from, to, w, h, u);
    }

private:
    bool works_;
    int* calls_;
    std::unique_ptr<StereoBackend> cpu_;
};

} // namespace

TEST(StereoDepth, LevelsCoverTheNearestDepthAndStayInsideThePicture)
{
    const StereoConfig cfg;
    EXPECT_EQ(StereoMatcher(960, 600, 55.2f, 0.3f, 16.0f, cfg).levels(), 185); // 0 .. 184 px
    EXPECT_EQ(StereoMatcher(64, 32, 55.2f, 0.3f, 16.0f, cfg).levels(), 64);    // no wider than the picture
    EXPECT_EQ(StereoMatcher(4000, 32, 5000.0f, 0.1f, 16.0f, cfg).levels(), stereo::kMostLevels);
}

TEST(StereoDepth, ASquareBeforeAWallIsMatchedToWithinAPixel)
{
    const Scene s = scene(240, 120, 6, 20);
    StereoMatcher m = matcher(s, false, false);
    EXPECT_EQ(m.levels(), 41);
    expectSquareMatched(s, m.disparity(s.left.data(), s.right.data()), 1.0f);
    EXPECT_STREQ(m.backend(), "cpu");
}

TEST(StereoDepth, EightPathsMatchTheSquareToo)
{
    const Scene s = scene(240, 120, 6, 20);
    StereoMatcher m = matcher(s, true, false);
    expectSquareMatched(s, m.disparity(s.left.data(), s.right.data()), 1.0f);
}

TEST(StereoDepth, TheRefinedDisparityStillMatchesTheSquare)
{
    const Scene s = scene(240, 120, 6, 20);
    StereoMatcher m = matcher(s, false, true);
    expectSquareMatched(s, m.disparity(s.left.data(), s.right.data()), 1.0f);
}

TEST(StereoDepth, AFlatPictureHasNoMatch)
{
    Scene s{160, 80, {}, {}, {}};
    s.left.assign(160 * 80, 128);
    s.right = s.left;
    for (bool refine: {false, true})
    {
        StereoMatcher m = matcher(s, false, refine);
        for (float d: m.disparity(s.left.data(), s.right.data()))
            ASSERT_TRUE(std::isnan(d));
    }
}

TEST(StereoDepth, DepthIsFocalTimesBaselineOverDisparityInsideTheRange)
{
    const Scene s = scene(240, 120, 6, 20);
    StereoConfig cfg;
    cfg.refine = false;
    // fb = 40: the wall (6 px) is at 6.67 m, the square (20 px) at 2 m.
    // A range of 1 .. 4 m keeps the square and drops the wall.
    StereoMatcher m(s.width, s.height, 40.0f, 1.0f, 4.0f, cfg);
    const std::vector<float> depth = m.depth(s.left.data(), s.right.data());
    std::size_t kept = 0, of_the_square = 0;
    for (std::size_t i = 0; i < depth.size(); ++i)
    {
        if (!std::isfinite(depth[i]))
            continue;
        ++kept;
        ASSERT_GE(depth[i], 1.0f);
        ASSERT_LE(depth[i], 4.0f);
        ASSERT_NEAR(depth[i], 2.0f, 0.25f) << i;
        of_the_square += s.truth[i] == 20.0f;
    }
    EXPECT_GT(kept, static_cast<std::size_t>(80 * 60) * 7 / 10); // most of the square
    // All but the pixels along its edge, where a matcher's window straddles both surfaces.
    EXPECT_GT(of_the_square, kept * 97 / 100);
}

TEST(StereoDepth, ADeviceThatDeclinesFallsBackToTheCpuWithTheSameResult)
{
    const Scene s = scene(240, 120, 6, 20);
    StereoMatcher reference = matcher(s, false, true);
    const std::vector<float> expected = reference.disparity(s.left.data(), s.right.data());

    for (bool works: {false, true})
    {
        int calls = 0;
        StereoMatcher m = matcher(s, false, true, std::unique_ptr<StereoBackend>(new FakeDevice(works, &calls)));
        const std::vector<float>& got = m.disparity(s.left.data(), s.right.data());
        EXPECT_EQ(calls, 3); // one match, two flows
        EXPECT_STREQ(m.backend(), works ? "fake" : "cpu");
        ASSERT_EQ(got.size(), expected.size());
        for (std::size_t i = 0; i < got.size(); ++i)
            ASSERT_TRUE((std::isnan(got[i]) && std::isnan(expected[i])) || got[i] == expected[i]) << i;
    }
}

TEST(StereoDepth, SpecksAreDroppedAndLargePatchesKept)
{
    const int width = 64, height = 64;
    std::vector<float> d(width * height, kNaN);
    for (int y = 0; y < 20; ++y) // 400 pixels: kept
        for (int x = 0; x < 20; ++x)
            d[y * width + x] = 10.0f;
    for (int y = 40; y < 50; ++y) // 100 pixels on their own: a speck
        for (int x = 40; x < 50; ++x)
            d[y * width + x] = 10.0f;
    for (int y = 5; y < 10; ++y) // 25 pixels inside the big patch, 5 px apart from it: a speck
        for (int x = 5; x < 10; ++x)
            d[y * width + x] = 15.0f;
    stereo::drop_specks(width, d);
    EXPECT_EQ(d[0], 10.0f);
    EXPECT_EQ(d[19 * width + 19], 10.0f);
    EXPECT_TRUE(std::isnan(d[45 * width + 45]));
    EXPECT_TRUE(std::isnan(d[7 * width + 7]));
}

TEST(StereoDepth, AGapIsFilledFromTheFartherSideAndARowWithNoMatchStartsFromNothing)
{
    const std::vector<float> left = {kNaN, 4.0f, kNaN, 9.0f, kNaN, kNaN, kNaN, kNaN};
    const std::vector<float> right(8, kNaN);
    std::vector<float> to_right, to_left;
    stereo::flow_starts(4, left, right, to_right, to_left);
    EXPECT_EQ(to_right, (std::vector<float>{-4.0f, -4.0f, -4.0f, -9.0f, 0.0f, 0.0f, 0.0f, 0.0f}));
    EXPECT_EQ(to_left, std::vector<float>(8, 0.0f));
}

TEST(StereoDepth, ADisparityIsKeptOnlyWhereTheFlowBackAgrees)
{
    const std::vector<float> to_right = {-2.0f, -2.0f, -2.0f, -2.0f}, to_left = {2.0f, 5.0f, 2.0f, 2.0f};
    std::vector<float> d;
    stereo::flows_agreed(4, to_right, to_left, d);
    EXPECT_TRUE(std::isnan(d[0]) && std::isnan(d[1]));
    EXPECT_EQ(d[2], 2.0f);
    EXPECT_TRUE(std::isnan(d[3]));
}

TEST(StereoDepth, AFlowAPixelOutSettlesOnTheShiftBetweenThePictures)
{
    const int width = 96, height = 24;
    const float shift = 6.4f;
    const auto picture = [&](float offset) {
        std::vector<std::uint8_t> p(static_cast<std::size_t>(width) * height);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                p[y * width + x] = textured(static_cast<float>(x) + offset, y);
        return p;
    };
    const std::vector<std::uint8_t> left = picture(0.0f), right = picture(shift);
    std::vector<float> u(left.size(), -shift + 0.8f);
    ASSERT_TRUE(make_cpu_stereo_backend()->flow(left.data(), right.data(), width, height, u.data()));
    std::size_t inner = 0, close = 0;
    for (int y = 0; y < height; ++y)
    {
        for (int x = 12; x < width - 12; ++x)
        {
            ++inner;
            close += std::fabs(u[y * width + x] + shift) < 0.15f;
        }
    }
    EXPECT_GT(close, inner * 9 / 10);
}

TEST(StereoDepth, CoarseToFineMatchesTheSquareToo)
{
    const Scene s = scene(240, 120, 6, 20);
    StereoConfig cfg;
    cfg.eight_paths = true;
    cfg.census_slack = 3;
    cfg.refine = false;
    cfg.coarse_to_fine = true;
    StereoMatcher m(s.width, s.height, 40.0f, 1.0f, 100.0f, cfg);
    ASSERT_GT(m.levels(), stereo::kWindowLevels);
    expectSquareMatched(s, m.disparity(s.left.data(), s.right.data()), 1.0f);
    EXPECT_EQ(m.fovea().width, s.width);
    EXPECT_EQ(m.fovea().height, s.height);
}

TEST(StereoDepth, TheFoveaFollowsWhereItIsToldToLookAndStaysInsideThePicture)
{
    const Scene s = scene(240, 120, 6, 20);
    StereoConfig cfg;
    cfg.eight_paths = true;
    cfg.census_slack = 3;
    cfg.refine = false;
    cfg.coarse_to_fine = true;
    cfg.fovea = 0.5f;
    StereoMatcher m(s.width, s.height, 40.0f, 1.0f, 100.0f, cfg);
    expectSquareMatched(s, m.disparity(s.left.data(), s.right.data()), 1.0f);
    EXPECT_EQ(m.fovea().width, 120);
    EXPECT_EQ(m.fovea().height, 60);
    EXPECT_EQ(m.fovea().x, 60);
    EXPECT_EQ(m.fovea().y, 30);
    m.look_at(150.0f, 60.0f);
    expectSquareMatched(s, m.disparity(s.left.data(), s.right.data()), 1.0f);
    EXPECT_EQ(m.fovea().x, 90);
    m.look_at(1000.0f, -50.0f);
    expectSquareMatched(s, m.disparity(s.left.data(), s.right.data()), 1.0f);
    EXPECT_EQ(m.fovea().x, 120);
    EXPECT_EQ(m.fovea().y, 0);
}

TEST(StereoDepth, ASearchWindowSitsAboutTwiceTheHalfSizeDisparityAndInsideTheLevels)
{
    const int hw = 40, hh = 20, levels = 100;
    std::vector<float> half(static_cast<std::size_t>(hw) * hh, 20.0f);
    half[5 * hw + 7] = std::numeric_limits<float>::quiet_NaN();
    for (int y = 0; y < hh; ++y)
        for (int x = 30; x < hw; ++x)
            half[static_cast<std::size_t>(y) * hw + x] = 48.0f;
    std::vector<std::int16_t> lowest;
    const StereoWindow window{10, 4, 60, 30};
    stereo::search_windows(half, hw, levels, window, lowest);
    ASSERT_EQ(lowest.size(), 60u * 30u);
    EXPECT_EQ(lowest[0], 40 - stereo::kWindowLevels / 2);
    EXPECT_EQ(lowest[(10 - 4) * 60 + (14 - 10)], 40 - stereo::kWindowLevels / 2);
    EXPECT_EQ(lowest[59], levels - stereo::kWindowLevels);
}

TEST(StereoDepth, AColumnDownThePyramidSearchesAsManyPixelsAtEachSizeAndStillMatchesTheSquare)
{
    const Scene s = scene(480, 240, 12, 40);
    StereoConfig cfg;
    cfg.eight_paths = true;
    cfg.census_slack = 3;
    cfg.refine = false;
    cfg.coarse_to_fine = true;
    cfg.pyramid = 2;
    cfg.fovea = 0.5f;
    StereoMatcher m(s.width, s.height, 80.0f, 1.0f, 100.0f, cfg);
    ASSERT_EQ(m.levels(), 81);
    expectSquareMatched(s, m.disparity(s.left.data(), s.right.data()), 2.0f);
    EXPECT_EQ(m.halvings(), 2);
    EXPECT_EQ(m.fovea().width, 120);
    EXPECT_EQ(m.fovea().height, 60);
    EXPECT_EQ(m.fovea().x, 180);
    EXPECT_EQ(m.fovea().y, 90);
    m.look_at(0.0f, 0.0f);
    expectSquareMatched(s, m.disparity(s.left.data(), s.right.data()), 2.0f);
    EXPECT_EQ(m.fovea().x, 0);
    EXPECT_EQ(m.fovea().y, 0);
}

TEST(StereoDepth, APyramidIsNoDeeperThanTheRangeIsLong)
{
    const Scene s = scene(240, 120, 6, 20);
    StereoConfig cfg;
    cfg.eight_paths = true;
    cfg.census_slack = 3;
    cfg.refine = false;
    cfg.coarse_to_fine = true;
    cfg.pyramid = 4;
    StereoMatcher m(s.width, s.height, 40.0f, 1.0f, 100.0f, cfg);
    ASSERT_EQ(m.levels(), 41);
    expectSquareMatched(s, m.disparity(s.left.data(), s.right.data()), 1.0f);
    EXPECT_EQ(m.halvings(), 1);
}

namespace {

std::vector<std::uint8_t> Speckled(int width, int height, int shift, float grain, unsigned seed)
{
    std::vector<std::uint8_t> picture(static_cast<std::size_t>(width) * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
        {
            const int at = x + shift;
            float value = 60.0f + 50.0f * static_cast<float>(((at / 9) + (y / 7)) % 3) + 12.0f * static_cast<float>((at * 7 + y * 13) % 5);
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k)
            {
                seed = seed * 1664525u + 1013904223u;
                sum += static_cast<float>(seed >> 8) * (1.0f / 16777216.0f);
            }
            value += grain * (sum - 2.0f) * 1.7320508f;
            picture[static_cast<std::size_t>(y) * width + x] = static_cast<std::uint8_t>(std::min(std::max(value + 0.5f, 0.0f), 255.0f));
        }
    return picture;
}

} // namespace

TEST(StereoDepth, GrainIsWhatTheTwoEyesDoNotShareOfTheirFineDetail)
{
    const int width = 160, height = 96, shift = 6;
    const std::vector<float> disparity(static_cast<std::size_t>(width) * height, static_cast<float>(shift));
    const dense_mapping::StereoWindow window{40, 24, 80, 48};
    const auto measured = [&](float grain) {
        const std::vector<std::uint8_t> left = Speckled(width, height, 0, grain, 1u), right = Speckled(width, height, shift, grain, 99u);
        return dense_mapping::stereo::grain(left.data(), right.data(), width, height, disparity, window);
    };
    EXPECT_LT(measured(0.0f), 1.0f);
    EXPECT_NEAR(measured(10.0f), 10.0f, 2.0f);
    EXPECT_NEAR(measured(20.0f), 20.0f, 4.0f);
    EXPECT_EQ(dense_mapping::stereo::denoise_for(1.0f, 5.0f), 0.0f);
    EXPECT_GT(dense_mapping::stereo::denoise_for(8.0f, 8.0f), dense_mapping::stereo::denoise_for(16.0f, 16.0f));
    EXPECT_GT(dense_mapping::stereo::denoise_for(12.0f, 12.0f), dense_mapping::stereo::denoise_for(12.0f, 2.0f));
}

TEST(StereoDepth, SmoothingTakesTheGrainAndLeavesAnEdgeWhereItWas)
{
    const int width = 96, height = 64;
    std::vector<std::uint8_t> clean(static_cast<std::size_t>(width) * height), grainy(clean.size());
    unsigned seed = 7u;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
        {
            const std::size_t at = static_cast<std::size_t>(y) * width + x;
            clean[at] = x < width / 2 ? 60 : 180;
            seed = seed * 1664525u + 1013904223u;
            grainy[at] = static_cast<std::uint8_t>(clean[at] + static_cast<int>((seed >> 16) % 41) - 20);
        }
    const auto backend = dense_mapping::make_cpu_stereo_backend();
    ASSERT_TRUE(backend->denoise(grainy.data(), width, height, 0.8f));
    double apart = 0.0;
    for (std::size_t at = 0; at < clean.size(); ++at)
        apart += std::abs(static_cast<int>(grainy[at]) - static_cast<int>(clean[at]));
    EXPECT_LT(apart / static_cast<double>(clean.size()), 4.0);
    EXPECT_LT(grainy[static_cast<std::size_t>(32) * width + width / 2 - 3], 90);
    EXPECT_GT(grainy[static_cast<std::size_t>(32) * width + width / 2 + 2], 150);
}
