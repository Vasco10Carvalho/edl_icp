// MIT License
//
// Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
// Stachniss.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <Eigen/Core>
#include <sophus/se3.hpp>
#include <vector>

#include "VoxelHashMap.hpp"

namespace kiss_icp {

/// EDL extension (Phase 1): per-iteration record of the data association, only filled by
/// Registration::AlignPointsToMapDump. The baseline AlignPointsToMap is NOT modified.
struct IterationDump {
    Eigen::Matrix4d T_start;                 // pose estimate used to transform the source points
    std::vector<Eigen::Vector3d> target;     // closest map point per source point (index-ordered)
    std::vector<double> distance;            // distance to it (inf if none)
    double dx_norm = 0.0;                    // norm of the update computed in this iteration
};

struct Registration {
    explicit Registration(int max_num_iteration, double convergence_criterion, int max_num_threads);

    Sophus::SE3d AlignPointsToMap(const std::vector<Eigen::Vector3d> &frame,
                                  const VoxelHashMap &voxel_map,
                                  const Sophus::SE3d &initial_guess,
                                  const double max_correspondence_distance,
                                  const double kernel_scale);

    /// Same algorithm as AlignPointsToMap, but additionally records, for every ICP iteration, the
    /// index-ordered closest-neighbour association. The returned pose is computed by the very same
    /// DataAssociation/BuildLinearSystem code path as the baseline.
    Sophus::SE3d AlignPointsToMapDump(const std::vector<Eigen::Vector3d> &frame,
                                      const VoxelHashMap &voxel_map,
                                      const Sophus::SE3d &initial_guess,
                                      const double max_correspondence_distance,
                                      const double kernel_scale,
                                      std::vector<IterationDump> &dump);

    /// EDL extension (Phase 2): baseline ICP with an additional per-source-point multiplier m_i on the
    /// Geman-McClure weight, w_i = m_i * GM(||r_i||^2). m is constant over the ICP iterations of a scan
    /// (weights constant within each linearisation). With m == 1 it equals AlignPointsToMap up to
    /// floating-point summation order. `point_weights` must have one entry per source point.
    Sophus::SE3d AlignPointsToMapWeighted(const std::vector<Eigen::Vector3d> &frame,
                                          const VoxelHashMap &voxel_map,
                                          const Sophus::SE3d &initial_guess,
                                          const double max_correspondence_distance,
                                          const double kernel_scale,
                                          const std::vector<double> &point_weights);

    int max_num_iterations_;
    double convergence_criterion_;
    int max_num_threads_;
};
}  // namespace kiss_icp
