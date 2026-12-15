// Tests that the corners and the blur of FastCorners.h are OpenCV's own, byte for byte.

#include <vector>

#include <gtest/gtest.h>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include "FastCorners.h"

using namespace ORB_SLAM3;

namespace {

// Noise blurred a little and stretched: corners of every strength, flat places and edges.
cv::Mat Textured(int rows, int cols, int seed)
{
    cv::Mat noise(rows, cols, CV_8UC1), picture;
    cv::RNG rng(seed);
    rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(noise, picture, cv::Size(5, 5), 1.2);
    cv::normalize(picture, picture, 0, 255, cv::NORM_MINMAX);
    picture(cv::Rect(cols/3, rows/4, cols/4, rows/3)).setTo(90);
    cv::rectangle(picture, cv::Rect(cols/2, rows/2, cols/5, rows/5), cv::Scalar(230), 2);
    return picture;
}

void ExpectSame(const std::vector<cv::KeyPoint>& ours, const std::vector<cv::KeyPoint>& theirs)
{
    ASSERT_EQ(ours.size(), theirs.size());
    for (size_t i = 0; i < ours.size(); ++i) {
        EXPECT_EQ(ours[i].pt, theirs[i].pt) << i;
        EXPECT_EQ(ours[i].response, theirs[i].response) << i;
        EXPECT_EQ(ours[i].size, theirs[i].size);
        EXPECT_EQ(ours[i].angle, theirs[i].angle);
    }
}

TEST(FastCorners, EachCellHasTheCornersOpenCVFindsInIt)
{
    for (int seed = 1; seed <= 3; ++seed) {
        const cv::Mat picture = Textured(140, 190, seed);
        for (int over : {7, 20, 35}) {
            cv::Mat scores(picture.rows, picture.cols, CV_8UC1);
            FastScores(picture, scores, 3, 3, picture.cols - 3, picture.rows - 3, over);
            int found = 0;
            for (int threshold : {over, over + 9})
                for (int y0 = 0; y0 + 41 <= picture.rows; y0 += 33)
                    for (int x0 = 0; x0 + 37 <= picture.cols; x0 += 29) {
                        std::vector<cv::KeyPoint> ours, theirs;
                        FastCorners(scores, x0, y0, x0 + 37, y0 + 41, threshold, ours);
                        cv::FAST(picture(cv::Rect(x0, y0, 37, 41)), theirs, threshold, true);
                        ExpectSame(ours, theirs);
                        found += static_cast<int>(theirs.size());
                    }
            EXPECT_GT(found, 20) << "the picture tests nothing at " << over;
        }
    }
}

TEST(FastCorners, ANarrowPartIsScoredAsAWideOne)
{
    const cv::Mat picture = Textured(60, 80, 5);
    cv::Mat wide(picture.rows, picture.cols, CV_8UC1), narrow(picture.rows, picture.cols, CV_8UC1);
    FastScores(picture, wide, 3, 3, picture.cols - 3, picture.rows - 3, 0);
    FastScores(picture, narrow, 20, 10, 31, 30, 0);
    EXPECT_EQ(cv::norm(wide(cv::Rect(20, 10, 11, 20)), narrow(cv::Rect(20, 10, 11, 20)), cv::NORM_INF), 0);
}

TEST(FastCorners, AFlatPictureHasNone)
{
    const cv::Mat picture(50, 70, CV_8UC1, cv::Scalar(128));
    cv::Mat scores(picture.rows, picture.cols, CV_8UC1);
    FastScores(picture, scores, 3, 3, picture.cols - 3, picture.rows - 3, 7);
    std::vector<cv::KeyPoint> found;
    FastCorners(scores, 0, 0, picture.cols, picture.rows, 7, found);
    EXPECT_TRUE(found.empty());
}

TEST(GaussianBlur7, IsOpenCVsBlur)
{
    for (const cv::Size size : {cv::Size(190, 140), cv::Size(33, 71), cv::Size(8, 8), cv::Size(5, 40)}) {
        const cv::Mat picture = size.width >= 30 && size.height >= 30 ? Textured(size.height, size.width, 9) : cv::Mat(size, CV_8UC1, cv::Scalar(77));
        cv::Mat noise(size, CV_8UC1);
        cv::RNG rng(11);
        rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
        for (const cv::Mat& from : {picture, noise}) {
            cv::Mat ours, theirs;
            GaussianBlur7(from, ours);
            cv::GaussianBlur(from, theirs, cv::Size(7, 7), 2, 2, cv::BORDER_REFLECT_101);
            EXPECT_EQ(cv::norm(ours, theirs, cv::NORM_INF), 0) << size;
        }
    }
}

TEST(GaussianBlur7, BlursInPlace)
{
    cv::Mat picture = Textured(64, 96, 3), theirs;
    cv::GaussianBlur(picture, theirs, cv::Size(7, 7), 2, 2, cv::BORDER_REFLECT_101);
    GaussianBlur7(picture, picture);
    EXPECT_EQ(cv::norm(picture, theirs, cv::NORM_INF), 0);
}

} // namespace
