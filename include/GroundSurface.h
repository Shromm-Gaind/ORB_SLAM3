// The ground under a window of the dense cloud as a continuous surface with a mean and a variance
// at every column, and what stands on it.
//
// Each of the cloud's points is taken to be either of the ground, off the surface by its own
// height error and the ground's roughness, or of something else, anywhere in the window's height.
// The surface at a column is a plane through the ground about it, weighted by how well each
// column's points fix their height and by distance; the roughness and the share of points that
// are not ground are learnt from the window. A column with no points of its own has the surface
// its neighbours give it, with their variance; one with none in reach has no surface.

#ifndef GROUND_SURFACE_H
#define GROUND_SURFACE_H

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
};

class GroundSurface {
public:
    // Fits the surface to a window of `columns` x `columns` columns of `cell_m` from `origin`,
    // `height_m` high. `xyz` and `precision` are DenseMap::extract_box's. Only the points in a
    // voxel the occupancy grid holds occupied are taken: one scan placed wrongly lays a sheet of
    // points through the map, under the ground as often as over it, and what several looks agree
    // on is not that. `states` is OccupancyGrid::box's for the window, `side` voxels of `level_m`
    // each way and `levels` up from the window's origin.
    void fit(const Eigen::Vector3f& origin, float cell_m, int columns, float height_m, const std::vector<float>& xyz,
             const std::vector<float>& precision, const std::vector<std::uint8_t>& states, int side, int levels, float level_m,
             const SurfaceOptions& options);

    // In each column the highest of those points no more than `overhead_m` above the surface. A
    // point is the mean of what the cloud has in a voxel of `extent_m`, and the thing's top may
    // be anywhere in it.
    void stand(float overhead_m, float extent_m);

    // Per column, [ix * columns + iy]. The mean is NaN and the variance infinite with no surface.
    const std::vector<float>& mean() const { return mean_; }
    const std::vector<float>& variance() const { return variance_; }
    // Above the surface, NaN where nothing stands; and its variance, the surface's included.
    const std::vector<float>& standing() const { return standing_; }
    const std::vector<float>& standing_variance() const { return standing_variance_; }

    // The ground's variance about the surface (m^2) and the share of points that are not ground.
    float roughness() const { return roughness_; }
    float share() const { return share_; }

private:
    struct Point {
        std::uint32_t column;
        float dx, dy, z, variance;
    };

    Eigen::Vector3f origin_ = Eigen::Vector3f::Zero();
    float cell_ = 0.0f, height_ = 0.0f;
    int n_ = 0;
    std::vector<Point> points_;
    std::vector<float> mean_, slope_x_, slope_y_, variance_, standing_, standing_variance_;
    float roughness_ = 0.0f, share_ = 0.0f;
};

} // namespace dense_mapping

#endif
