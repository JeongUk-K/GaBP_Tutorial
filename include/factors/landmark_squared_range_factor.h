#pragma once

#include <gsolver/graph/factor_node.h>
#include <gsolver/graph/types/variables/se3_posevel.h>

namespace gsolver {

class LandmarkSquaredRangeFactor final : public FactorNode<1, SE3PoseVel> {
public:
    LandmarkSquaredRangeFactor(const std::string& id, const Eigen::Vector3d& landmark,
                               double squared_range, double variance);

    void updateErrorAndJacobian() override;

private:
    Eigen::Vector3d landmark_;
    double squared_range_;
};

} // namespace gsolver
