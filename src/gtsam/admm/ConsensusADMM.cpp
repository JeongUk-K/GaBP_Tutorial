#include "gtsam/admm/ConsensusADMM.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace admm_gtsam {

ConsensusADMM::ConsensusADMM(double rho) : rho_(rho) {
    if (!std::isfinite(rho) || rho <= 0.0) {
        throw std::invalid_argument("rho must be finite and positive");
    }
}

std::size_t ConsensusADMM::add_group(XY initial_position, std::size_t participants) {
    return add_weighted_group(initial_position, std::vector<Information>(participants, rho_ * Information::Identity()));
}

std::size_t ConsensusADMM::add_weighted_group(XY initial_position, std::vector<Information> information) {
    const Eigen::Map<const Eigen::Vector2d> z(initial_position.data());
    if (information.size() < 2 || !z.allFinite()) {
        throw std::invalid_argument("A shared position needs finite XY and at least two participants");
    }
    Information sum = Information::Zero();
    for (auto& weight : information) {
        if (!weight.allFinite() || !weight.isApprox(weight.transpose())) {
            throw std::invalid_argument("Consensus information must be finite and symmetric");
        }
        weight = (0.5 * weight + 0.5 * weight.transpose()).eval();
        if (weight.llt().info() != Eigen::Success) {
            throw std::invalid_argument("Consensus information must be positive definite");
        }
        sum += weight;
    }
    Eigen::LLT<Information> total_information(sum);
    if (!sum.allFinite() || total_information.info() != Eigen::Success) {
        throw std::invalid_argument("Total consensus information must be finite and positive definite");
    }
    std::vector<Eigen::Vector2d> dual(information.size(), Eigen::Vector2d::Zero());
    groups_.push_back({z, std::move(dual), std::move(information), std::move(total_information)});
    return groups_.size() - 1;
}

XY ConsensusADMM::center(std::size_t group, std::size_t participant) const {
    const auto& state = groups_.at(group);
    const auto& u = state.dual.at(participant);
    return {state.z[0] - u[0], state.z[1] - u[1]};
}

XY ConsensusADMM::exchange(const std::vector<std::vector<XY>>& positions) {
    if (positions.size() != groups_.size()) {
        throw std::invalid_argument("Submit a position snapshot for every shared group");
    }
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        if (positions[i].size() != groups_[i].dual.size()) {
            throw std::invalid_argument("Submit one position from every participant in the group");
        }
        for (const auto& xy : positions[i]) {
            if (!std::isfinite(xy[0]) || !std::isfinite(xy[1])) {
                throw std::invalid_argument("Shared positions must be finite");
            }
        }
    }

    double primal_norm = 0.0;
    double dual_norm = 0.0;
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        auto& group = groups_[i];
        Eigen::Vector2d correction = Eigen::Vector2d::Zero();
        for (std::size_t j = 0; j < group.dual.size(); ++j) {
            const Eigen::Map<const Eigen::Vector2d> position(positions[i][j].data());
            correction += group.information[j] * (position - group.z + group.dual[j]);
        }
        const Eigen::Vector2d shift = group.total_information.solve(correction);
        group.z += shift;
        for (std::size_t j = 0; j < group.dual.size(); ++j) {
            const Eigen::Map<const Eigen::Vector2d> position(positions[i][j].data());
            const Eigen::Vector2d residual = position - group.z;
            const Eigen::Vector2d dual_residual = group.information[j] * shift;
            group.dual[j] += residual;
            primal_norm = std::hypot(primal_norm, residual.stableNorm());
            dual_norm = std::hypot(dual_norm, dual_residual.stableNorm());
        }
    }
    return {primal_norm, dual_norm};
}

}  // namespace admm_gtsam
