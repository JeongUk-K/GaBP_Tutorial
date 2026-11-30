#pragma once

#include <gsolver/graph/factor_node.h>
#include <gsolver/graph/types/variables/se3_posevel.h>

namespace gsolver {

class LandmarkRangeBearingFactor final : public FactorNode<2, SE3PoseVel> {
public:
    // Connect the observer pose. The landmark is fixed in world XY, and the measurement is [range (m), azimuth (rad)].
    LandmarkRangeBearingFactor(const std::string& id, const Eigen::Vector2d& landmark_xy,
                               const VectorErrorDim& measurement, const MatrixErrorDim& covariance);

    void updateErrorAndJacobian() override;

private:
    Eigen::Vector2d landmark_xy_;
    VectorErrorDim measurement_;
};

} // namespace gsolver
