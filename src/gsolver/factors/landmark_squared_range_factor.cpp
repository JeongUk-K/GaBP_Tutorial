#include "gsolver/factors/landmark_squared_range_factor.h"

#include "graph/factor_node.cpp"

#include <cmath>
#include <stdexcept>

namespace gsolver {

template class FactorNode<1, SE3PoseVel>;

LandmarkSquaredRangeFactor::LandmarkSquaredRangeFactor(
    const std::string& id, const Eigen::Vector3d& landmark, double squared_range, double variance)
    : FactorNode(id, MatrixErrorDim::Constant(variance)), landmark_(landmark), squared_range_(squared_range) {
    if (!landmark.allFinite() || !std::isfinite(squared_range) ||
        !std::isfinite(variance) || variance <= 0.0) {
        throw std::invalid_argument("Landmark and measurement must be finite, with positive variance");
    }
}

void LandmarkSquaredRangeFactor::updateErrorAndJacobian() {
    const auto& pose = edges_.at<0>()->variable_to_factor_message_.mu_.pose;
    const Eigen::Vector3d offset = pose.translation() - landmark_;
    error_(0) = offset.squaredNorm() - squared_range_;
    J_.setZero();
    J_.leftCols<3>() = 2.0 * offset.transpose() * pose.linear();
}

} // namespace gsolver
