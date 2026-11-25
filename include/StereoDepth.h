/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza. Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of
 * Zaragoza.
 *
 * Modifications Copyright (C) 2026 Shromm Gaind.
 * Added 2026: depth from a rectified stereo pair, for the dense map.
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

// Depth from a rectified stereo pair.
//
// A C++ port of the author's Rust matcher (sgm.rs, tvl1.rs, matching.rs):
//
//   census transform -> semi-global matching along 5 or 8 paths
//   -> uniqueness + left-right check, sub-pixel by a parabola
//   -> small isolated patches ("specks") removed
//   -> optionally refined below a pixel by TV-L1 flow kept to the row,
//      run both ways and kept where the two agree
//   -> depth = fx * baseline / disparity
//
// The two heavy stages (matching and flow) sit behind StereoBackend, so a
// GPU implementation can replace the CPU one here without touching the
// rest. The CPU implementation gives the same disparities as the Rust
// threads and the CUDA kernels it was ported from.
//
// Depends only on the standard library: unit-testable without ORB-SLAM3,
// OpenCV or Pangolin. Not thread-safe; one StereoMatcher per caller thread.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace dense_mapping {

struct StereoConfig {
    // Smooth the matching cost along 8 paths instead of 5. Better on weak
    // texture, and it keeps the whole cost volume in memory
    // (width x height x levels x 2 bytes).
    bool eight_paths = false;
    // How many grey levels darker than the centre a neighbour must be to
    // count in the census. 0 for a real camera; 3 looks past the dither of
    // a rendered image.
    int census_slack = 0;
    // Refine the matched disparity below a pixel with TV-L1 flow.
    bool refine = true;
};

// The two stages worth running on a GPU. Images are 8-bit grey, row-major,
// width x height, rectified so that a point lies on the same row in both.
class StereoBackend {
public:
    virtual ~StereoBackend() = default;
    virtual const char* name() const = 0;

    // Each eye's disparity over 0 .. levels-1 pixels, NaN where no match
    // holds. The left eye's is sub-pixel and still has its specks; the
    // right eye's is to the whole pixel. Returns false if it could not be
    // done (the caller then uses the CPU).
    virtual bool sgm(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels,
                     int census_slack, bool eight_paths, float* left_disparity, float* right_disparity) = 0;

    // Refine in place the flow along the row from image `from` to image
    // `to` (pixels; negative is leftwards). Returns false if it could not.
    virtual bool flow(const std::uint8_t* from, const std::uint8_t* to, int width, int height, float* u) = 0;
};

std::unique_ptr<StereoBackend> make_cpu_stereo_backend();

// The GPU backend, written in SYCL (src/StereoDepthSycl.cc, built with
// AdaptiveCpp). Null when the library was built without it
// (ORB_SLAM3_STEREO_SYCL) or no GPU is found.
std::unique_ptr<StereoBackend> make_sycl_stereo_backend();

namespace stereo {

// The most disparity levels a matcher searches.
constexpr int kMostLevels = 1024;

// Remove patches of fewer than 150 pixels whose disparity stands apart
// from their surroundings by more than a pixel.
void drop_specks(int width, std::vector<float>& disparity);

// The flows TV-L1 starts from, left-to-right then right-to-left: each
// eye's disparity, every gap filled with the lesser (farther) of the
// disparities either side of it on its row.
void flow_starts(int width, const std::vector<float>& left_disparity, const std::vector<float>& right_disparity,
                 std::vector<float>& to_right, std::vector<float>& to_left);

// The left eye's disparity from the two flows, NaN where the flow back
// from the right eye differs by more than a pixel.
void flows_agreed(int width, const std::vector<float>& to_right, const std::vector<float>& to_left,
                  std::vector<float>& disparity);

} // namespace stereo

class StereoMatcher {
public:
    // fb is focal length (pixels) x baseline (metres). Disparities are
    // searched from 0 up to the one min_depth_m gives. `device` may be
    // null; whatever it declines falls back to the CPU.
    StereoMatcher(int width, int height, float fb, float min_depth_m, float max_depth_m, const StereoConfig& cfg,
                  std::unique_ptr<StereoBackend> device = nullptr);
    ~StereoMatcher();

    // The left eye's disparity in pixels, NaN where the pair has none.
    const std::vector<float>& disparity(const std::uint8_t* left, const std::uint8_t* right);

    // The left eye's depth in metres along the optical axis, NaN where the
    // pair has none or the depth falls outside [min_depth_m, max_depth_m].
    const std::vector<float>& depth(const std::uint8_t* left, const std::uint8_t* right);

    int width() const noexcept { return width_; }
    int height() const noexcept { return height_; }
    int levels() const noexcept { return levels_; }
    // The backend that did the matching of the last call.
    const char* backend() const noexcept { return last_backend_; }

private:
    int width_, height_, levels_;
    float fb_, min_depth_m_, max_depth_m_;
    StereoConfig cfg_;
    std::unique_ptr<StereoBackend> device_;
    std::unique_ptr<StereoBackend> cpu_;
    const char* last_backend_ = "cpu";
    std::vector<float> eyes_[2], flows_[2], disparity_, depth_;
};

} // namespace dense_mapping
