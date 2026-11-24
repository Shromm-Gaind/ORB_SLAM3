/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
 * University of Zaragoza. Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of
 * Zaragoza.
 *
 * Modifications Copyright (C) 2026 Shromm Gaind.
 * Added 2026: short history of tracked camera poses for the dense mapper.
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

// A short, time-ordered history of tracked camera poses.
//
// A second depth camera is rarely exposed at the same instant as the SLAM
// camera. To attach its image to a keyframe taken a few tens of
// milliseconds earlier or later, the dense mapper needs to know how far the
// vehicle moved in between. That is read from here: the pose of every
// tracked frame goes in, and relative() returns the camera's motion
// between two timestamps, interpolating between the two frames that
// bracket a time that falls between them.
//
// Only RELATIVE motion over a short interval is ever used, so it does not
// matter that these are tracking-time poses that bundle adjustment later
// refines.
//
// Header-only, Eigen only, not thread-safe.

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <cstddef>
#include <deque>

namespace dense_mapping {

class PoseBuffer {
public:
    // T_world_camera. Unaligned so that the layout does not depend on the
    // compiler's vector flags (see the note on dense_mapping::Pose).
    using Pose = Eigen::Transform<float, 3, Eigen::Isometry, Eigen::DontAlign>;

    // max_gap_s: two neighbouring samples further apart than this are not
    // interpolated across (tracking was lost in between).
    explicit PoseBuffer(std::size_t capacity = 128, double max_gap_s = 0.5)
        : capacity_(capacity < 2 ? 2 : capacity), max_gap_s_(max_gap_s)
    {}

    // Add the pose of the frame taken at time t. Times must increase; a
    // time at or before the newest sample means the clock restarted (a bag
    // was replayed), so the history is dropped and started again.
    void push(double t, const Pose& Twc)
    {
        if (!samples_.empty() && t <= samples_.back().t)
            samples_.clear();
        samples_.push_back({t, Twc});
        while (samples_.size() > capacity_)
            samples_.pop_front();
    }

    void clear() { samples_.clear(); }
    bool empty() const { return samples_.empty(); }
    std::size_t size() const { return samples_.size(); }
    double newest() const { return samples_.empty() ? -1.0 : samples_.back().t; }
    double oldest() const { return samples_.empty() ? -1.0 : samples_.front().t; }

    // Pose at time t: the sample itself if one exists at t, otherwise
    // interpolated between the two samples around t. False if t is outside
    // the history or falls in a gap longer than max_gap_s.
    bool at(double t, Pose& Twc) const
    {
        if (samples_.empty() || t < samples_.front().t - kEps || t > samples_.back().t + kEps)
            return false;
        // First sample with time >= t (the buffer is short; a linear scan is fine).
        std::size_t hi = 0;
        while (hi < samples_.size() && samples_[hi].t < t - kEps)
            ++hi;
        if (hi == samples_.size())
            return false;
        if (std::fabs(samples_[hi].t - t) <= kEps)
        {
            Twc = samples_[hi].Twc;
            return true;
        }
        if (hi == 0)
            return false;
        const Sample& a = samples_[hi - 1];
        const Sample& b = samples_[hi];
        const double span = b.t - a.t;
        if (span <= 0.0 || span > max_gap_s_)
            return false;
        const float u = static_cast<float>((t - a.t) / span);
        const Eigen::Quaternionf qa(a.Twc.linear()), qb(b.Twc.linear());
        Twc = Pose::Identity();
        Twc.linear() = qa.slerp(u, qb).normalized().toRotationMatrix();
        Twc.translation() = (1.0f - u) * a.Twc.translation() + u * b.Twc.translation();
        return true;
    }

    // Pose of the camera at time t expressed in the camera frame at time
    // t_ref:  T_ref_t = Twc(t_ref)^-1 * Twc(t).
    bool relative(double t_ref, double t, Pose& T_ref_t) const
    {
        Pose Tref, Tt;
        if (!at(t_ref, Tref) || !at(t, Tt))
            return false;
        T_ref_t = Tref.inverse() * Tt;
        return true;
    }

private:
    struct Sample {
        double t;
        Pose Twc;
    };
    static constexpr double kEps = 1e-6;

    std::size_t capacity_;
    double max_gap_s_;
    std::deque<Sample> samples_;
};

} // namespace dense_mapping
