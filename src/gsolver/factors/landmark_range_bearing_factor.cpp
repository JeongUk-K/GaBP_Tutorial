#include "gsolver/factors/landmark_range_bearing_factor.h"

#include "graph/factor_node.cpp"

#include <cmath>
#include <stdexcept>

namespace gsolver {

template class FactorNode<2, SE3PoseVel>;

LandmarkRangeBearingFactor::LandmarkRangeBearingFactor(const std::string& id, const Eigen::Vector2d& landmark_xy,
                                                       const VectorErrorDim& measurement,
                                                       const MatrixErrorDim& covariance)
    : FactorNode(id, covariance), landmark_xy_(landmark_xy), measurement_(measurement) {
    if (!landmark_xy.allFinite()) {
        throw std::invalid_argument("Landmark coordinates must be finite");
    }
    if (!measurement.allFinite() || measurement(0) < 0.0) {
        throw std::invalid_argument("Range and bearing must be finite, with nonnegative range");
    }
    if (!covariance.allFinite() || !covariance.isApprox(covariance.transpose()) ||
        covariance.llt().info() != Eigen::Success) {
        throw std::invalid_argument("Range-bearing covariance must be finite, symmetric and positive definite");
    }
}

void LandmarkRangeBearingFactor::updateErrorAndJacobian() {
    const auto& observer = edges_.at<0>()->variable_to_factor_message_.mu_.pose;
    const Eigen::Matrix3d rotation = observer.linear();
    const Eigen::Vector2d heading = rotation.col(0).head<2>();
    const Eigen::Vector2d delta = landmark_xy_ - observer.translation().head<2>();
    const double distance = std::hypot(delta.x(), delta.y());
    const double heading_squared = heading.squaredNorm();

    error_.setZero();
    J_.setZero();
    // Azimuth is undefined at coincidence or when the observer's forward axis is vertical.
    if (distance < 1e-9 || heading_squared < 1e-18) {
        return;
    }

    const double yaw = std::atan2(heading.y(), heading.x());
    const double bearing_error = std::atan2(delta.y(), delta.x()) - yaw - measurement_(1);
    error_ << distance - measurement_(0), std::atan2(std::sin(bearing_error), std::cos(bearing_error));

    const double distance_squared = distance * distance;
    Eigen::Matrix2d position_jacobian;
    position_jacobian << -delta.x() / distance, -delta.y() / distance,
                          delta.y() / distance_squared, -delta.x() / distance_squared;

    // Map local translation increments to world XY and differentiate yaw under right rotation increments.
    J_.leftCols<3>() = position_jacobian * rotation.topRows<2>();
    const Eigen::Vector2d yaw_gradient(-heading.y() / heading_squared, heading.x() / heading_squared);
    J_(1, 4) = yaw_gradient.dot(rotation.col(2).head<2>());
    J_(1, 5) = -yaw_gradient.dot(rotation.col(1).head<2>());
}

} // namespace gsolver
