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

// The two heavy stages of ORB extraction, to the bytes OpenCV gives and in a fraction of its
// time: what cv::FAST finds in each cell of a picture, from one pass over the picture in place
// of a call a cell, and the 7x7 Gaussian blur the descriptors are sampled from.
//
// A pixel is a FAST-9 corner over a threshold t when nine neighbouring pixels of its ring of 16
// are all brighter than it by more than t, or all darker. Its score, the largest of the least
// differences over the ring's sixteen runs of nine, says so for every t at once: the pixel is a
// corner over each t below the score, and cv::FAST's response for it is the score less one.

#ifndef FASTCORNERS_H
#define FASTCORNERS_H

#include <vector>

#include <opencv2/core.hpp>

namespace ORB_SLAM3
{

/// The scores of the pixels of rows [y0,y1) and columns [x0,x1) of an 8-bit picture, into the same place of `scores` (as large as the picture, made before): the score where it is above `over`, and no more than `over` elsewhere. The picture has 3 pixels beyond the part on every side.
void FastScores(const cv::Mat& image, cv::Mat& scores, int x0, int y0, int x1, int y1, int over);

/// What cv::FAST(threshold, with non-maximum suppression) finds in the part [x0,x1) by [y0,y1) of the picture `scores` are of, in its order and with its coordinates, added to `found`. The threshold is at least the `over` the scores were made with.
void FastCorners(const cv::Mat& scores, int x0, int y0, int x1, int y1, int threshold, std::vector<cv::KeyPoint>& found);

/// cv::GaussianBlur(src, dst, Size(7,7), 2, 2, BORDER_REFLECT_101) of an 8-bit picture.
void GaussianBlur7(const cv::Mat& src, cv::Mat& dst);

} // namespace ORB_SLAM3

#endif // FASTCORNERS_H
