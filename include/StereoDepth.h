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
//      (optionally coarse to fine: the whole range searched on the picture
//      halved once or more, then a few disparities about that answer at
//      each larger size, over the whole picture or only a fovea of it)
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
    // Search the whole range at half size, then at full size only
    // stereo::kWindowLevels disparities about twice what that found. The
    // cost volume is several times smaller for much the same disparities.
    bool coarse_to_fine = false;
    // With coarse_to_fine, how many times the picture is halved before the
    // whole range is searched; each size above that searches a window. Fewer
    // are used where the range is too short for them.
    int pyramid = 1;
    // With coarse_to_fine, the part of each side of what the size below it
    // searched that each size searches, about where the matcher is told to
    // look; the rest keeps the coarser answer. 1 is the whole picture; at
    // 0.5 every size searches as many pixels, a column down the pyramid.
    float fovea = 1.0f;
};

// A rectangle of a picture, in pixels.
struct StereoWindow {
    int x = 0, y = 0, width = 0, height = 0;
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

    // The same inside `window`, searching at each of its pixels only the
    // stereo::kWindowLevels disparities from lowest[] (row-major over the
    // window) upward. Both disparities are width x height and are written
    // over inside the window alone, and not where the other eye's pixel
    // lies outside it. Returns false if it could not be done.
    virtual bool sgm_windowed(const std::uint8_t* left, const std::uint8_t* right, int width, int height, int levels,
                              int census_slack, bool eight_paths, const StereoWindow& window,
                              const std::int16_t* lowest, float* left_disparity, float* right_disparity)
    {
        return false;
    }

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

// The disparities a windowed search covers at each pixel.
constexpr int kWindowLevels = 32;

// A picture at half its size each way, each pixel the mean of four.
void halved(const std::uint8_t* picture, int width, int height, std::vector<std::uint8_t>& half);

// A half-size disparity at full size: each pixel twice its half-size one's.
void doubled(const std::vector<float>& half, int half_width, int width, int height, std::vector<float>& full);

// Where a windowed search looks at each pixel of `window`: the lowest of
// kWindowLevels disparities about twice the half-size disparity there, its
// gaps filled from the farther side, and midway between the least and the
// most of its neighbours where they differ by less than the window holds.
void search_windows(const std::vector<float>& half_disparity, int half_width, int levels, const StereoWindow& window,
                    std::vector<std::int16_t>& lowest);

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

    // Where the fovea is centred from now on, in pixels of the picture; it
    // is kept inside the picture. The picture's centre until told.
    void look_at(float x, float y);
    // The part of the picture the last match searched at full size.
    const StereoWindow& fovea() const noexcept { return window_; }
    // How many times the last match halved the picture.
    int halvings() const noexcept { return static_cast<int>(sizes_.size()); }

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
    bool match(const std::uint8_t* left, const std::uint8_t* right);
    bool match_coarse_to_fine(const std::uint8_t* left, const std::uint8_t* right);

    // The picture at one size of the pyramid, and what is found there.
    struct Size {
        int width = 0, height = 0, levels = 0;
        std::vector<std::uint8_t> picture[2];
        std::vector<float> eyes[2];
    };

    float look_x_, look_y_;
    StereoWindow window_;
    std::vector<Size> sizes_;
    std::vector<std::int16_t> lowest_;
    std::vector<float> eyes_[2], flows_[2], disparity_, depth_;
};

} // namespace dense_mapping
