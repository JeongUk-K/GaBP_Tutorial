#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <array>
#include <cstddef>
#include <vector>

namespace admm_gtsam {

using XY = std::array<double, 2>;
using Information = Eigen::Matrix2d;

class ConsensusADMM {
public:
    explicit ConsensusADMM(double rho);
    std::size_t add_group(XY initial_position, std::size_t participants);
    // One fixed XY information matrix per participant, in registration order.
    std::size_t add_weighted_group(XY initial_position, std::vector<Information> information);
    XY center(std::size_t group, std::size_t participant) const;
    // Positions are grouped by shared pose and ordered as at registration.
    // Returns the primal and dual residual norms for this exchange.
    XY exchange(const std::vector<std::vector<XY>>& positions);

private:
    struct Group {
        Eigen::Vector2d z;
        std::vector<Eigen::Vector2d> dual;
        std::vector<Information> information;
        Eigen::LLT<Information> total_information;
    };
    double rho_;
    std::vector<Group> groups_;
};

}  // namespace admm_gtsam
