// The stereo matcher's SYCL (GPU) backend against the CPU one it must
// agree with. Built only with -DORB_SLAM3_STEREO_SYCL=ON; every test skips
// itself on a machine with no GPU.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "StereoDepth.h"

using namespace dense_mapping;

namespace {

// A textured wall with a nearer band across the middle third of the rows.
struct Pair {
    int width, height;
    std::vector<std::uint8_t> left, right;
};

std::uint8_t tone(float x, int y)
{
    float f = std::sin(x * 12.9898f + static_cast<float>(y) * 78.233f) * 43758.547f;
    f = std::fabs(f - std::trunc(f)) * 60.0f;
    return static_cast<std::uint8_t>(100.0f + 50.0f * std::sin(x * 0.31f) + 30.0f * std::cos(static_cast<float>(y) * 0.4f)
                                     + f);
}

Pair banded(int width, int height, float near, float far)
{
    Pair p{width, height, {}, {}};
    p.left.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    p.right.resize(p.left.size());
    for (int y = 0; y < height; ++y)
    {
        const float d = (y >= height / 3 && y < 2 * height / 3) ? near : far;
        for (int x = 0; x < width; ++x)
        {
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(width)
                                  + static_cast<std::size_t>(x);
            p.left[i] = tone(static_cast<float>(x), y);
            p.right[i] = tone(static_cast<float>(x) + d, y);
        }
    }
    return p;
}

// Pixels whose bits differ (so NaN equals NaN).
std::size_t differing(const std::vector<float>& a, const std::vector<float>& b)
{
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        n += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    return n;
}

struct Case {
    int width, height, levels;
    float near, far;
};
// The second is not a multiple of anything convenient, and has more
// levels than a group of 32.
const Case kCases[] = {{320, 96, 49, 21.0f, 6.0f}, {203, 77, 40, 15.0f, 4.0f}, {96, 40, 9, 5.0f, 2.0f}};

} // namespace

TEST(StereoDepthSycl, MatchingGivesTheCpusDisparitiesBitForBit)
{
    std::unique_ptr<StereoBackend> gpu = make_sycl_stereo_backend();
    if (!gpu)
        GTEST_SKIP() << "no GPU";
    std::unique_ptr<StereoBackend> cpu = make_cpu_stereo_backend();
    for (const Case& c : kCases)
    {
        const Pair p = banded(c.width, c.height, c.near, c.far);
        for (int wide = 0; wide < 2; ++wide)
        {
            std::vector<float> cl(p.left.size()), cr(cl.size()), gl(cl.size()), gr(cl.size());
            ASSERT_TRUE(cpu->sgm(p.left.data(), p.right.data(), c.width, c.height, c.levels, wide ? 3 : 0, wide != 0,
                                 cl.data(), cr.data()));
            ASSERT_TRUE(gpu->sgm(p.left.data(), p.right.data(), c.width, c.height, c.levels, wide ? 3 : 0, wide != 0,
                                 gl.data(), gr.data()));
            std::size_t matched = 0;
            for (float d : cl)
                matched += std::isfinite(d);
            EXPECT_GT(matched, cl.size() / 2) << c.width << "x" << c.height;
            EXPECT_EQ(differing(cl, gl), 0u) << c.width << "x" << c.height << (wide ? " 8 paths" : " 5 paths");
            EXPECT_EQ(differing(cr, gr), 0u) << c.width << "x" << c.height << (wide ? " 8 paths" : " 5 paths");
        }
    }
}

TEST(StereoDepthSycl, FlowAgreesWithTheCpusToAHundredthOfAPixel)
{
    std::unique_ptr<StereoBackend> gpu = make_sycl_stereo_backend();
    if (!gpu)
        GTEST_SKIP() << "no GPU";
    std::unique_ptr<StereoBackend> cpu = make_cpu_stereo_backend();
    for (const Case& c : kCases)
    {
        const Pair p = banded(c.width, c.height, c.near, c.far);
        std::vector<float> start(p.left.size());
        for (int y = 0; y < c.height; ++y)
            for (int x = 0; x < c.width; ++x)
                start[static_cast<std::size_t>(y) * static_cast<std::size_t>(c.width) + static_cast<std::size_t>(x)] =
                    -((y >= c.height / 3 && y < 2 * c.height / 3) ? c.near : c.far) + 0.6f;
        std::vector<float> a = start, b = start;
        ASSERT_TRUE(cpu->flow(p.left.data(), p.right.data(), c.width, c.height, a.data()));
        ASSERT_TRUE(gpu->flow(p.left.data(), p.right.data(), c.width, c.height, b.data()));
        float worst = 0.0f, moved = 0.0f;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            worst = std::max(worst, std::fabs(a[i] - b[i]));
            moved = std::max(moved, std::fabs(b[i] - start[i]));
        }
        EXPECT_LT(worst, 0.01f) << c.width << "x" << c.height;
        EXPECT_GT(moved, 0.1f) << "the flow was not refined";
    }
}

TEST(StereoDepthSycl, TheWholeMatcherGivesTheSameDepthOnEitherBackend)
{
    std::unique_ptr<StereoBackend> gpu = make_sycl_stereo_backend();
    if (!gpu)
        GTEST_SKIP() << "no GPU";
    const Pair p = banded(320, 96, 21.0f, 6.0f);
    StereoConfig cfg;
    cfg.eight_paths = true;
    cfg.census_slack = 3;
    cfg.refine = true;
    StereoMatcher on_cpu(p.width, p.height, 48.0f, 1.0f, 100.0f, cfg);
    StereoMatcher on_gpu(p.width, p.height, 48.0f, 1.0f, 100.0f, cfg, std::move(gpu));
    const std::vector<float> a = on_cpu.depth(p.left.data(), p.right.data());
    const std::vector<float> b = on_gpu.depth(p.left.data(), p.right.data());
    EXPECT_STRNE(on_gpu.backend(), "cpu");
    std::size_t kept = 0, both = 0, close = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        kept += std::isfinite(a[i]);
        if (std::isfinite(a[i]) != std::isfinite(b[i]))
            continue;
        ++both;
        close += !std::isfinite(a[i]) || std::fabs(a[i] - b[i]) <= 1e-3f * a[i];
    }
    EXPECT_GT(kept, a.size() / 2);
    // A flow a hair either side of the one-pixel agreement bar may fall differently.
    EXPECT_GE(both, a.size() - a.size() / 1000);
    EXPECT_GE(close, both - both / 1000);
}

TEST(StereoDepthSycl, TheSameBackendServesPicturesOfChangingSize)
{
    std::unique_ptr<StereoBackend> gpu = make_sycl_stereo_backend();
    if (!gpu)
        GTEST_SKIP() << "no GPU";
    std::unique_ptr<StereoBackend> cpu = make_cpu_stereo_backend();
    const Case order[] = {kCases[2], kCases[0], kCases[1], kCases[0]};
    for (const Case& c : order)
    {
        const Pair p = banded(c.width, c.height, c.near, c.far);
        std::vector<float> cl(p.left.size()), cr(cl.size()), gl(cl.size()), gr(cl.size());
        ASSERT_TRUE(cpu->sgm(p.left.data(), p.right.data(), c.width, c.height, c.levels, 0, false, cl.data(), cr.data()));
        ASSERT_TRUE(gpu->sgm(p.left.data(), p.right.data(), c.width, c.height, c.levels, 0, false, gl.data(), gr.data()));
        EXPECT_EQ(differing(cl, gl), 0u);
        EXPECT_EQ(differing(cr, gr), 0u);
    }
}

TEST(StereoDepthSycl, LevelsOutOfRangeAreDeclined)
{
    std::unique_ptr<StereoBackend> gpu = make_sycl_stereo_backend();
    if (!gpu)
        GTEST_SKIP() << "no GPU";
    const Pair p = banded(64, 16, 3.0f, 1.0f);
    std::vector<float> l(p.left.size()), r(l.size());
    EXPECT_FALSE(gpu->sgm(p.left.data(), p.right.data(), 64, 16, 1, 0, false, l.data(), r.data()));
    EXPECT_FALSE(gpu->sgm(p.left.data(), p.right.data(), 64, 16, stereo::kMostLevels + 1, 0, false, l.data(), r.data()));
}

TEST(StereoDepthSycl, AWindowedSearchGivesTheCpusDisparitiesBitForBit)
{
    std::unique_ptr<StereoBackend> gpu = make_sycl_stereo_backend();
    if (!gpu)
        GTEST_SKIP() << "no GPU";
    std::unique_ptr<StereoBackend> cpu = make_cpu_stereo_backend();
    const Case c = kCases[0];
    const Pair p = banded(c.width, c.height, c.near, c.far);
    const StereoWindow windows[] = {{0, 0, c.width, c.height}, {101, 13, 150, 61}};
    for (const StereoWindow& window : windows)
    {
        std::vector<std::int16_t> lowest(static_cast<std::size_t>(window.width) * static_cast<std::size_t>(window.height));
        for (int y = 0; y < window.height; ++y)
            for (int x = 0; x < window.width; ++x)
            {
                const bool near = window.y + y >= c.height / 3 && window.y + y < 2 * c.height / 3;
                lowest[static_cast<std::size_t>(y) * static_cast<std::size_t>(window.width) + static_cast<std::size_t>(x)] =
                    static_cast<std::int16_t>(near ? c.levels - stereo::kWindowLevels : (x % 7));
            }
        for (int wide = 0; wide < 2; ++wide)
        {
            std::vector<float> cl(p.left.size(), 7.0f), cr(cl), gl(cl), gr(cl);
            ASSERT_TRUE(cpu->sgm_windowed(p.left.data(), p.right.data(), c.width, c.height, c.levels, wide ? 3 : 0, wide != 0,
                                          window, lowest.data(), cl.data(), cr.data()));
            ASSERT_TRUE(gpu->sgm_windowed(p.left.data(), p.right.data(), c.width, c.height, c.levels, wide ? 3 : 0, wide != 0,
                                          window, lowest.data(), gl.data(), gr.data()));
            std::size_t matched = 0;
            for (float d : cl)
                matched += std::isfinite(d) && d != 7.0f;
            EXPECT_GT(matched, static_cast<std::size_t>(window.width) * static_cast<std::size_t>(window.height) / 2);
            EXPECT_EQ(differing(cl, gl), 0u) << window.width << "x" << window.height << (wide ? " 8 paths" : " 5 paths");
            EXPECT_EQ(differing(cr, gr), 0u) << window.width << "x" << window.height << (wide ? " 8 paths" : " 5 paths");
        }
    }
}

TEST(StereoDepthSycl, AWindowOutsideThePictureIsDeclined)
{
    std::unique_ptr<StereoBackend> gpu = make_sycl_stereo_backend();
    if (!gpu)
        GTEST_SKIP() << "no GPU";
    const Pair p = banded(96, 40, 5.0f, 2.0f);
    std::vector<float> l(p.left.size()), r(l.size());
    std::vector<std::int16_t> lowest(p.left.size(), 0);
    EXPECT_FALSE(gpu->sgm_windowed(p.left.data(), p.right.data(), 96, 40, 40, 0, false, StereoWindow{80, 0, 32, 40},
                                   lowest.data(), l.data(), r.data()));
    EXPECT_FALSE(gpu->sgm_windowed(p.left.data(), p.right.data(), 96, 40, 9, 0, false, StereoWindow{0, 0, 96, 40},
                                   lowest.data(), l.data(), r.data()));
}

TEST(StereoDepthSycl, SmoothingGivesTheCpusPictureToAGreyLevel)
{
    auto gpu = make_sycl_stereo_backend();
    if (!gpu)
        GTEST_SKIP() << "no GPU";
    auto cpu = make_cpu_stereo_backend();
    const int width = 120, height = 72;
    std::vector<std::uint8_t> a(static_cast<std::size_t>(width) * height);
    unsigned seed = 3u;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
        {
            seed = seed * 1664525u + 1013904223u;
            a[static_cast<std::size_t>(y) * width + x] = static_cast<std::uint8_t>(((x / 11 + y / 9) % 2 ? 170 : 70) + static_cast<int>((seed >> 16) % 31) - 15);
        }
    std::vector<std::uint8_t> b = a;
    ASSERT_TRUE(cpu->denoise(a.data(), width, height, 0.7f));
    ASSERT_TRUE(gpu->denoise(b.data(), width, height, 0.7f));
    int most = 0;
    for (std::size_t at = 0; at < a.size(); ++at)
        most = std::max(most, std::abs(static_cast<int>(a[at]) - static_cast<int>(b[at])));
    EXPECT_LE(most, 1);
}
