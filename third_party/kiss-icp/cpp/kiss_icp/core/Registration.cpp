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
#include "Registration.hpp"

#include <tbb/blocked_range.h>
#include <tbb/concurrent_vector.h>
#include <tbb/global_control.h>
#include <tbb/info.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/task_arena.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <sophus/se3.hpp>
#include <sophus/so3.hpp>
#include <tuple>

#include "VoxelHashMap.hpp"
#include "VoxelUtils.hpp"

namespace Eigen {
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Matrix3_6d = Eigen::Matrix<double, 3, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
}  // namespace Eigen

using Correspondences = tbb::concurrent_vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>;
using LinearSystem = std::pair<Eigen::Matrix6d, Eigen::Vector6d>;

namespace {
inline double square(double x) { return x * x; }

void TransformPoints(const Sophus::SE3d &T, std::vector<Eigen::Vector3d> &points) {
    std::transform(points.cbegin(), points.cend(), points.begin(),
                   [&](const auto &point) { return T * point; });
}

Correspondences DataAssociation(const std::vector<Eigen::Vector3d> &points,
                                const kiss_icp::VoxelHashMap &voxel_map,
                                const double max_correspondance_distance) {
    using points_iterator = std::vector<Eigen::Vector3d>::const_iterator;
    Correspondences correspondences;
    correspondences.reserve(points.size());
    tbb::parallel_for(
        // Range
        tbb::blocked_range<points_iterator>{points.cbegin(), points.cend()},
        [&](const tbb::blocked_range<points_iterator> &r) {
            std::for_each(r.begin(), r.end(), [&](const auto &point) {
                const auto &[closest_neighbor, distance] = voxel_map.GetClosestNeighbor(point);
                if (distance < max_correspondance_distance) {
                    correspondences.emplace_back(point, closest_neighbor);
                }
            });
        });
    return correspondences;
}

LinearSystem BuildLinearSystem(const Correspondences &correspondences, const double kernel_scale) {
    auto compute_jacobian_and_residual = [](const auto &correspondence) {
        const auto &[source, target] = correspondence;
        const Eigen::Vector3d residual = source - target;
        Eigen::Matrix3_6d J_r;
        J_r.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
        J_r.block<3, 3>(0, 3) = -1.0 * Sophus::SO3d::hat(source);
        return std::make_tuple(J_r, residual);
    };

    auto sum_linear_systems = [](LinearSystem a, const LinearSystem &b) {
        a.first += b.first;
        a.second += b.second;
        return a;
    };

    auto GM_weight = [&](const double &residual2) {
        return square(kernel_scale) / square(kernel_scale + residual2);
    };

    using correspondence_iterator = Correspondences::const_iterator;
    const auto &[JTJ, JTr] = tbb::parallel_reduce(
        // Range
        tbb::blocked_range<correspondence_iterator>{correspondences.cbegin(),
                                                    correspondences.cend()},
        // Identity
        LinearSystem(Eigen::Matrix6d::Zero(), Eigen::Vector6d::Zero()),
        // 1st Lambda: Parallel computation
        [&](const tbb::blocked_range<correspondence_iterator> &r, LinearSystem J) -> LinearSystem {
            return std::transform_reduce(
                r.begin(), r.end(), J, sum_linear_systems, [&](const auto &correspondence) {
                    const auto &[J_r, residual] = compute_jacobian_and_residual(correspondence);
                    const double w = GM_weight(residual.squaredNorm());
                    return LinearSystem(J_r.transpose() * w * J_r,        // JTJ
                                        J_r.transpose() * w * residual);  // JTr
                });
        },
        // 2nd Lambda: Parallel reduction of the private Jacboians
        sum_linear_systems);

    return {JTJ, JTr};
}
}  // namespace

namespace kiss_icp {

Registration::Registration(int max_num_iteration, double convergence_criterion, int max_num_threads)
    : max_num_iterations_(max_num_iteration),
      convergence_criterion_(convergence_criterion),
      // Only manipulate the number of threads if the user specifies something greater than 0
      max_num_threads_(max_num_threads > 0 ? max_num_threads
                                           : tbb::this_task_arena::max_concurrency()) {
    // This global variable requires static duration storage to be able to manipulate the max
    // concurrency from TBB across the entire class
    static const auto tbb_control_settings = tbb::global_control(
        tbb::global_control::max_allowed_parallelism, static_cast<size_t>(max_num_threads_));
}

Sophus::SE3d Registration::AlignPointsToMap(const std::vector<Eigen::Vector3d> &frame,
                                            const VoxelHashMap &voxel_map,
                                            const Sophus::SE3d &initial_guess,
                                            const double max_distance,
                                            const double kernel_scale) {
    if (voxel_map.Empty()) return initial_guess;

    // Equation (9)
    std::vector<Eigen::Vector3d> source = frame;
    TransformPoints(initial_guess, source);

    // ICP-loop
    Sophus::SE3d T_icp = Sophus::SE3d();
    for (int j = 0; j < max_num_iterations_; ++j) {
        // Equation (10)
        const auto correspondences = DataAssociation(source, voxel_map, max_distance);
        // Equation (11)
        const auto &[JTJ, JTr] = BuildLinearSystem(correspondences, kernel_scale);
        const Eigen::Vector6d dx = JTJ.ldlt().solve(-JTr);
        const Sophus::SE3d estimation = Sophus::SE3d::exp(dx);
        // Equation (12)
        TransformPoints(estimation, source);
        // Update iterations
        T_icp = estimation * T_icp;
        // Termination criteria
        if (dx.norm() < convergence_criterion_) break;
    }
    // Spit the final transformation
    return T_icp * initial_guess;
}

Sophus::SE3d Registration::AlignPointsToMapWeighted(const std::vector<Eigen::Vector3d> &frame,
                                                    const VoxelHashMap &voxel_map,
                                                    const Sophus::SE3d &initial_guess,
                                                    const double max_distance,
                                                    const double kernel_scale,
                                                    const std::vector<double> &point_weights) {
    if (voxel_map.Empty()) return initial_guess;
    if (point_weights.size() != frame.size())
        throw std::invalid_argument("point_weights must have one entry per source point");

    std::vector<Eigen::Vector3d> source = frame;
    TransformPoints(initial_guess, source);
    std::vector<Eigen::Vector3d> target(source.size());
    std::vector<char> valid(source.size());

    Sophus::SE3d T_icp = Sophus::SE3d();
    for (int j = 0; j < max_num_iterations_; ++j) {
        tbb::parallel_for(tbb::blocked_range<size_t>{0, source.size()},
                          [&](const tbb::blocked_range<size_t> &r) {
                              for (size_t i = r.begin(); i < r.end(); ++i) {
                                  const auto &[nn, d] = voxel_map.GetClosestNeighbor(source[i]);
                                  valid[i] = d < max_distance;
                                  if (valid[i]) target[i] = nn;
                              }
                          });
        auto sum_linear_systems = [](LinearSystem a, const LinearSystem &b) {
            a.first += b.first;
            a.second += b.second;
            return a;
        };
        const auto &[JTJ, JTr] = tbb::parallel_reduce(
            tbb::blocked_range<size_t>{0, source.size()},
            LinearSystem(Eigen::Matrix6d::Zero(), Eigen::Vector6d::Zero()),
            [&](const tbb::blocked_range<size_t> &r, LinearSystem J) -> LinearSystem {
                for (size_t i = r.begin(); i < r.end(); ++i) {
                    if (!valid[i]) continue;
                    const Eigen::Vector3d residual = source[i] - target[i];
                    Eigen::Matrix3_6d J_r;
                    J_r.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
                    J_r.block<3, 3>(0, 3) = -1.0 * Sophus::SO3d::hat(source[i]);
                    const double w = point_weights[i] * square(kernel_scale) /
                                     square(kernel_scale + residual.squaredNorm());
                    J.first += J_r.transpose() * w * J_r;
                    J.second += J_r.transpose() * w * residual;
                }
                return J;
            },
            sum_linear_systems);
        const Eigen::Vector6d dx = JTJ.ldlt().solve(-JTr);
        const Sophus::SE3d estimation = Sophus::SE3d::exp(dx);
        TransformPoints(estimation, source);
        T_icp = estimation * T_icp;
        if (dx.norm() < convergence_criterion_) break;
    }
    return T_icp * initial_guess;
}

Sophus::SE3d Registration::AlignPointsToMapDump(const std::vector<Eigen::Vector3d> &frame,
                                                const VoxelHashMap &voxel_map,
                                                const Sophus::SE3d &initial_guess,
                                                const double max_distance,
                                                const double kernel_scale,
                                                std::vector<IterationDump> &dump) {
    dump.clear();
    if (voxel_map.Empty()) return initial_guess;

    std::vector<Eigen::Vector3d> source = frame;
    TransformPoints(initial_guess, source);

    Sophus::SE3d T_icp = Sophus::SE3d();
    for (int j = 0; j < max_num_iterations_; ++j) {
        // --- record the index-ordered association (read-only, does not influence the estimate)
        IterationDump rec;
        rec.T_start = (T_icp * initial_guess).matrix();
        rec.target.assign(source.size(), Eigen::Vector3d::Constant(std::nan("")));
        rec.distance.assign(source.size(), std::numeric_limits<double>::infinity());
        tbb::parallel_for(tbb::blocked_range<size_t>{0, source.size()},
                          [&](const tbb::blocked_range<size_t> &r) {
                              for (size_t i = r.begin(); i < r.end(); ++i) {
                                  const auto &[nn, d] = voxel_map.GetClosestNeighbor(source[i]);
                                  if (d < max_distance) {
                                      rec.target[i] = nn;
                                      rec.distance[i] = d;
                                  }
                              }
                          });
        // --- baseline iteration, verbatim
        const auto correspondences = DataAssociation(source, voxel_map, max_distance);
        const auto &[JTJ, JTr] = BuildLinearSystem(correspondences, kernel_scale);
        const Eigen::Vector6d dx = JTJ.ldlt().solve(-JTr);
        const Sophus::SE3d estimation = Sophus::SE3d::exp(dx);
        TransformPoints(estimation, source);
        T_icp = estimation * T_icp;
        rec.dx_norm = dx.norm();
        dump.push_back(std::move(rec));
        if (dx.norm() < convergence_criterion_) break;
    }
    return T_icp * initial_guess;
}

}  // namespace kiss_icp
