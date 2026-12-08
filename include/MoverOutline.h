/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza. Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of
 * Zaragoza.
 *
 * Modifications Copyright (C) 2026 Shromm Gaind.
 * Added 2026: the outline of what moves, from dense stereo depth.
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

// The outline of what moves, from dense stereo depth.
//
// A mover is often too dark for corners, and only its rim moves across the picture when it comes head on;
// dense depth shows all of it. The picture is taken as cells, each with its disparity. A cell stands where
// the one above or below it has its disparity, as the ground's rows do not; cells that stand and are beside
// one another with like disparity are one body. A body moves where enough of its cells do: the picture went
// by them as a still world's would not, or their disparity changed as a still world's would not. Or where it
// moves as one: what a still world leaves of the flow over it is fitted as a shift and a growing about its
// middle, and a body that comes grows before any cell of it has moved far. Bodies are followed from one look
// to the next, and one is outlined once what it showed over a few looks adds up.

#pragma once

#include <cstdint>
#include <vector>

namespace dense_mapping {

// `moved_px` and `moved_share`: a cell moved across the picture where what a still world leaves of its flow
// is more than the one and more than that share of what the vehicle's step, not its turn, gives a still world:
// an error in depth is that share of it. `apart_px` and `apart_share`: it moved along its ray where its
// disparity is that far, and that share of itself, from a still world's.
// `upright_px` and `upright_share`: a cell stands where the cell as far above or below as the ground's disparity
// steps the one, whole disparities being all that much of the ground has, is within that share of the step.
// `joined_px` and `joined_share`: cells are one body within the one and that share of their disparity.
// `least_part`: a body is at least that part of the picture. `least_moving`: and that share of it moves,
// or the middle one of its cells is `body_apart_px` and `body_apart_share` of its disparity from a still world's:
// over a body the errors of its cells go, and what comes head on shows before any one cell does. A still body
// has cells that seem to move: those the older picture did not show, and those at its rim, whose older depth
// is the next body's. They were a sixth of a still body and more; less than a third in all but one of eleven.
// `grows_px` and `grows_sure`: or it grows or shrinks about its middle by that much at its mean radius, that
// many times what the fit leaves would give by chance, and by `moved_share` of the vehicle's step: a near body
// grows with an error in the step. `hint_px` and `hint_sure`: less than that, and half that share, is a hint,
// for a track. A shift of the body as one was tried too, and outlined still bodies and no mover sooner.
// The share a cell must be within to stand was 0.4: a bank beside the road stood then, and took a truck before
// it into its body every other look.
struct OutlineConfig {
    float moved_px = 3.0f;
    float moved_share = 0.3f;
    float apart_px = 0.6f;
    float apart_share = 0.08f;
    float upright_px = 3.0f;
    float upright_share = 0.2f;
    float joined_px = 0.5f;
    float joined_share = 0.05f;
    float least_part = 0.001f;
    float least_moving = 0.3f;
    float body_apart_px = 0.15f;
    float body_apart_share = 0.02f;
    float grows_px = 1.0f;
    float grows_sure = 5.0f;
    float hint_px = 0.5f;
    float hint_sure = 3.0f;
};

// What a cell shows: its disparity in pixels (none: not above zero, or not finite), the flow a still world
// leaves and what the vehicle's step gives a still world, in pixels, how far its disparity is from a still
// world's (unknown: NaN), and what a still world leaves of the flow each way (not given: no fit is made).
struct OutlineCells {
    int width = 0, height = 0;
    const float* disparity = nullptr;
    const float* left_px = nullptr;
    const float* still_px = nullptr;
    const float* apart_px = nullptr;
    const float* left_right_px = nullptr;
    const float* left_down_px = nullptr;
};

struct Outline {
    std::vector<std::uint8_t> moving;
    int bodies = 0;
    float part = 0.0f;
};

// A body: its middle and mean radius in cells, its disparity, how it grows in pixels at that radius since
// the older picture and how sure that is, and whether what it shows is of a body moving, or hints so.
struct Body {
    int cells = 0;
    float u = 0.0f, v = 0.0f, radius = 0.0f, disparity = 0.0f;
    float grows_px = 0.0f, sure = 0.0f;
    bool moves = false, hints = false;
};

// The bodies of a picture and, cell by cell, which each is of (none: -1).
struct Bodies {
    int width = 0, height = 0;
    std::vector<int> of;
    std::vector<Body> bodies;
};

// `ground_px`: what the ground's disparity steps from one row of cells to the next, the cell's height in
// pixels times the baseline over the eye's height.
Bodies find_bodies(const OutlineCells& cells, float ground_px, const OutlineConfig& config = OutlineConfig());

// The bodies that one look alone shows moving.
Outline outline_movers(const OutlineCells& cells, float ground_px, const OutlineConfig& config = OutlineConfig());

// Bodies followed from look to look. One is taken for the last look's where their middles are within their
// radii and their disparities and sizes alike. Each look adds to what a body has shown, 1 for moving and a
// half for a hint, and what it had shown fades by a fifth; it is outlined from 1.5 until that falls to a half.
class MoverTracks {
public:
    Outline update(const Bodies& bodies);
    int followed() const { return static_cast<int>(tracks_.size()); }

private:
    struct Track {
        float u, v, radius, disparity, du, dv, shown;
        int cells, missed;
        bool outlined;
    };
    std::vector<Track> tracks_;
};

// The cells set within `margin` of a set one.
std::vector<std::uint8_t> widened(const std::vector<std::uint8_t>& cells, int width, int height, int margin);

} // namespace dense_mapping
