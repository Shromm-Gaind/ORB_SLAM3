// The ground under a window of the dense cloud as a continuous surface with a mean and a variance
// at every column, and what stands on it.
//
// Each of the cloud's points is taken to be either of the ground, off the surface by its own
// height error and the ground's roughness, or of something else, anywhere in the window's height.
// The surface at a column is a plane through the ground about it, weighted by how well each
// column's points fix their height and by distance; the roughness and the share of points that
// are not ground are learnt from the window. A column with no points of its own has the surface
// its neighbours give it, with their variance; one with none in reach has no surface. The ground
// is continuous but not one sheet: where it steps, as at a deck's edge, each side keeps its own.

#ifndef GROUND_SURFACE_H
#define GROUND_SURFACE_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

namespace dense_mapping {

struct SurfaceOptions {
    // The reach of the plane about a column: the ground the vehicle rests on is what its
    // footprint spans.
    float reach_m = 0.8f;
    // The stereo matcher's disparity error, one standard deviation in pixels.
    float disparity_sd_px = 0.5f;
    int rounds = 6;
    int threads = 4;
    // What stands in a column is taken from the points seen from no more than this many times
    // as far as its nearest-seen one: a look from afar that put the ground high is not kept
    // standing over what a nearer look then showed. 0 takes every point.
    float farther = 1.5f;
    // With the places the vehicle has been (`driven`), the ground begins as what it stood on and
    // what joins that without a step steeper than this, rise over run: a deck beside a ditch is
    // then ground to its edge, and the ditch another ground beside it, where beginning under
    // most of what is about each column took the ditch for both. A column's neighbours count
    // for its plane by how near they lie to it, so a step stays one. 0 leaves both off.
    float joined = 0.6f;
    // A point's depth error lays it along its ray, over the ground: at 6 m one pixel of disparity
    // is most of a metre for a pair 12 cm apart, and what stands in one column is strewn over the
    // columns before and behind it. A point is taken only when, with that error, the chance it
    // lies in the column it was put in is this or more: how far the map reaches then follows from
    // the columns' size, the pair and disparity_sd_px, and a thing seen from near is in it however
    // far it was also seen from. 0 takes every point.
    float placed = 0.5f;
};

class GroundSurface {
public:
    // Fits the surface to a window of `columns` x `columns` columns of `cell_m` from `origin`,
    // `height_m` high. `xyz` and `precision` are DenseMap::extract_box's, three numbers a point. Only the points in a
    // voxel the occupancy grid holds occupied are taken: one scan placed wrongly lays a sheet of
    // points through the map, under the ground as often as over it, and what several looks agree
    // on is not that. `states` is OccupancyGrid::box's for the window, `side` voxels of `level_m`
    // each way and `levels` up from the window's origin. `driven` is where the vehicle's body
    // origin has been, over the ground it stood on (SurfaceOptions::joined).
    void fit(const Eigen::Vector3f& origin, float cell_m, int columns, float height_m, const std::vector<float>& xyz,
             const std::vector<float>& precision, const std::vector<std::uint8_t>& states, int side, int levels, float level_m,
             const SurfaceOptions& options, const std::vector<Eigen::Vector3f>& driven = {});

    // In each column the highest of those points no more than `overhead_m` above the surface. A
    // point is the mean of what the cloud has in a voxel of `extent_m`, and the thing's top may
    // be anywhere in it. `farther` is SurfaceOptions'.
    void stand(float overhead_m, float extent_m, float farther = 0.0f);

    // Per column, [ix * columns + iy]. The mean is NaN and the variance infinite with no surface.
    const std::vector<float>& mean() const { return mean_; }
    const std::vector<float>& variance() const { return variance_; }
    // Above the surface, NaN where nothing stands; and its variance, the surface's included.
    const std::vector<float>& standing() const { return standing_; }
    const std::vector<float>& standing_variance() const { return standing_variance_; }

    // The ground's variance about the surface (m^2) and the share of points that are not ground.
    float roughness() const { return roughness_; }
    float share() const { return share_; }
    // Of the points in the window's occupied voxels, how many SurfaceOptions::placed left out.
    std::size_t unplaced() const { return unplaced_; }

private:
    struct Point {
        std::uint32_t column;
        float dx, dy, z, variance, pixel_variance;
    };

    // Per column the ground that joins what the vehicle stood on, NaN where none does.
    std::vector<float> Joined(const std::vector<Eigen::Vector3f>& driven, float climb) const;

    Eigen::Vector3f origin_ = Eigen::Vector3f::Zero();
    float cell_ = 0.0f, height_ = 0.0f;
    int n_ = 0;
    std::vector<Point> points_;
    std::vector<float> mean_, slope_x_, slope_y_, variance_, standing_, standing_variance_;
    float roughness_ = 0.0f, share_ = 0.0f;
    std::size_t unplaced_ = 0;
};

} // namespace dense_mapping

#endif
