/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza. Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of
 * Zaragoza.
 *
 * Modifications Copyright (C) 2026 Shromm Gaind.
 * Added 2026: still water found in a disparity picture and given the depth of its surface.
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

// Still water in a disparity picture.
//
// Still water is a level mirror. A stereo pair matches what the mirror
// shows, so the water's pixels carry the depth of the trees reflected in
// them, far under the ground, and none where they reflect a sky without
// texture. A map built from that depth has a pit where the puddle lies.
//
// Ground seen from above gets farther going up a column of the picture. A
// pixel that is not ground by its own surface normal, and lies farther than
// ground higher in its column, shows something behind that ground: a
// reflection. Such pixels mark the water. The marks are grown through the
// pixels beside them that lie behind the ground too, or are smooth and have
// no depth; smooth, bright, depthless patches ringed by ground are taken as
// water that reflects only sky; and a plane is laid across each region, at
// the height of the ground about its rim. What stands nearer than that
// plane, a rock in the water, keeps its own depth, and a pixel without depth
// stays without where the right eye could not have seen ground at that plane.
//
// Water is level, and the plane is laid level. A plane fitted to the rim
// alone swings about the stretch of shore in sight: a degree or two of tilt,
// a fifth of a metre at the far side of a large puddle, and a map given the
// same water at two heights has one standing on the other. So the tilt is
// kept, in the map, as the mean of what the last sightings' own planes had,
// and a region takes its tilt from there and only its height from its rim.
// One whose own plane lies far from that tilt takes it all the same, a rim
// misread, until a few in a row have: then the map has turned, and the tilt
// is taken anew. A map drifts, by degrees between one puddle and the next,
// so the tilt is forgotten once no water has been seen for a while.
//
// The surface normals come from the disparity itself: a plane fitted to the
// disparity about a pixel is a plane in space.
//
// Up is the way the ground faces, found in the picture: the commonest of the
// surface normals, looked for about the up given from outside. A map's up is
// only as good as its first pose and what has drifted since, and 15 degrees
// out of true it puts the horizon a quarter of the picture from where it is.
// With too little ground in sight to say, nothing is done.
//
// The water is looked for in a picture StillWaterConfig::working_width_px
// wide or somewhat more, one pixel in every few of the whole, and its surface
// is written to every pixel of the whole. The lengths and areas in pixels
// below were fitted to pictures 1,000 pixels wide and are scaled to the width
// worked on.

#pragma once

#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "DenseMap.h"

namespace dense_mapping {

struct StillWaterConfig {
    /// The width worked on: the picture is taken one pixel in every N each way, N the largest that leaves it this
    /// wide. 0 works on the whole picture.
    int working_width_px = 480;
    /// The side of the square of pixels a pixel's plane is fitted to; never fewer than 7 of the pixels worked on,
    /// where a plane's slope is lost in the disparity's noise.
    int plane_window = 11;
    /// The ground faces the commonest way among the planes within this many degrees of the up given,
    float up_search_deg = 35.0f;
    /// a way this many degrees from it counting for half: a bank beside the road is not the ground for being larger,
    float up_half_deg = 20.0f;
    /// as the mean of those within this many degrees of that,
    float up_gather_deg = 6.0f;
    /// where at least this share of the picture faces it.
    float up_least_share = 0.02f;
    /// Ground is a surface within this many degrees of that,
    float ground_cone_deg = 25.0f;
    /// whose plane fits its pixels' disparity this closely,
    float ground_residual_px = 0.4f;
    /// in a connected patch of at least this many pixels.
    int ground_patch_px = 800;
    /// A pixel lies behind ground whose horizontal distance, as a disparity, is this much more than its own.
    float behind_px = 2.0f;
    /// Rays this far below the horizon and lower are looked at (the tangent of the angle).
    float below_horizon = 0.02f;
    /// Marks smaller than a square of this side are dropped.
    int mark_opening = 5;
    /// A region is water once it holds this many marked pixels.
    int least_marks_px = 40;
    /// How far along a row the ground above one column vouches for its neighbours, when a region is grown.
    int reach_px = 41;
    /// What is taken back off each end of that reach, which leaves out ground narrower than it.
    int reach_trim_px = 5;
    /// A pixel is smooth when its texture is under this share of the ground's median.
    float smooth_share = 0.6f;
    /// A pixel without depth this near a smooth one is grown through with it: the edge of a reflection, whose
    /// texture is the edge's own. Never fewer than 7 of the pixels worked on, the width of what measures texture.
    int edge_band_px = 13;
    /// The ground's texture where too little ground is seen to measure it.
    float texture_without_ground = 12.0f;
    /// A patch with no marks is water when it is at least this large,
    int sky_patch_px = 300;
    /// this share of the ring about it is ground,
    float sky_ring_ground = 0.6f;
    /// and it is this many times brighter than that ground.
    float sky_brighter = 1.15f;
    /// Gaps in a region narrower than this are closed,
    int closing = 11;
    /// and islands inside it smaller than this are taken in.
    int island_px = 3000;
    /// The rim is the ground within a ring this wide about the region, or the wider one where that holds too little.
    int rim_ring = 15, rim_ring_wide = 61;
    /// A rim of fewer pixels than this gives no plane.
    int rim_least_px = 80;
    /// The plane is fitted a second time when at least this many rim pixels lie near the first.
    int rim_least_kept_px = 50;
    /// Rim pixels farther than this from the plane are left out of its second fit; a pixel this much nearer than
    /// the plane keeps its own depth.
    float rim_residual_px = 1.0f;
    /// The tilt of water is the mean of the last this many sightings' own planes, in the map,
    int level_memory = 30;
    /// one counting in full with this many rim pixels on its plane.
    int level_full_rim_px = 400;
    /// A sighting whose own plane lies more than this many degrees from that tilt is left out of it,
    float level_agree_deg = 6.0f;
    /// once the tilt holds this many sightings; before, such a sighting is the tilt.
    float level_settled = 3.0f;
    /// After this many in a row left out, the tilt is the last one's,
    int level_reset_after = 3;
    /// and after this many pictures in a row without water it is forgotten.
    int level_forget_after = 15;
};

struct StillWaterFound {
    int regions = 0;
    /// Pixels given the depth of the plane about their region's rim.
    int filled_px = 0;
    /// Pixels of regions with no level rim to take a plane from, left without depth.
    int dropped_px = 0;
    /// The way the ground faces in the camera's optical frame; zero where too little of it is in sight.
    Eigen::Vector3f up = Eigen::Vector3f::Zero();
};

/// Not thread-safe; one per caller thread.
class StillWater {
public:
    explicit StillWater(const StillWaterConfig& cfg = StillWaterConfig());

    /// Finds still water in the left eye's `disparity` (pixels, NaN or 0 where there is none) and writes over it
    /// there. `map_from_camera` turns the camera's optical frame into the map's, whose z points up to within
    /// StillWaterConfig::up_search_deg less the ground's own slope; the tilt of water is kept in that frame from one
    /// call to the next. `water`, when given, is set to 255 on the regions found and 0 elsewhere.
    StillWaterFound fill(const std::uint8_t* left, int width, int height, const Intrinsics& K, float fb,
                         const Eigen::Matrix3f& map_from_camera, float* disparity, std::uint8_t* water = nullptr);

private:
    /// A region's own normal, in the map, with `weight` of a sighting: the normal to lay its plane to.
    Eigen::Vector3d level_for(const Eigen::Vector3d& own, double weight);

    StillWaterConfig cfg_;
    std::vector<cv::Mat> moments_;
    Eigen::Vector3d level_ = Eigen::Vector3d::Zero();
    double level_weight_ = 0.0;
    int level_disagreed_ = 0, level_idle_ = 0;
};

} // namespace dense_mapping
