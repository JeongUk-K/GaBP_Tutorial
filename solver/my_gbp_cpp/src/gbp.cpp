#include <my_gbp_cpp/gbp.hpp>

#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>

namespace my_gbp {
namespace {

Matrix inverse_covariance(const Matrix& covariance, Eigen::Index size) {
    if (size <= 0 || covariance.rows() != size || covariance.cols() != size
        || !covariance.allFinite() || !covariance.isApprox(covariance.transpose())) {
        throw std::invalid_argument("Covariance must be finite, symmetric, and match the state or residual dimension");
    }
    Eigen::LLT<Matrix> decomposition(covariance);
    if (decomposition.info() != Eigen::Success) {
        throw std::invalid_argument("Covariance must be positive definite");
    }
    const Matrix precision = decomposition.solve(Matrix::Identity(size, size));
    if (!precision.allFinite()) {
        throw std::invalid_argument("Covariance must have finite precision");
    }
    return precision;
}

Matrix solve_system(const Matrix& matrix, const Matrix& rhs) {
    Eigen::PartialPivLU<Matrix> decomposition(matrix);
    if ((decomposition.matrixLU().diagonal().array() == 0.0).any()) {
        throw std::runtime_error("Singular information matrix");
    }
    Matrix solution = decomposition.solve(rhs);
    if (!solution.allFinite()) {
        throw std::runtime_error("Non-finite solution of the information system");
    }
    return solution;
}

std::vector<Eigen::Index> factor_offsets(const std::vector<const Variable*>& variables) {
    std::vector<Eigen::Index> offsets{0};
    for (const auto* variable : variables) {
        offsets.push_back(offsets.back() + variable->manifold.dofs);
    }
    return offsets;
}

void check_update_weight(double weight) {
    if (!(weight > 0.0 && weight <= 1.0)) {
        throw std::invalid_argument("update_weight must be in (0, 1]");
    }
}

template <typename Function>
void parallel_for(std::size_t count, Function&& function) {
    std::exception_ptr error;
    const auto size = static_cast<std::ptrdiff_t>(count);
#pragma omp parallel for schedule(static) if(size > 1)
    for (std::ptrdiff_t i = 0; i < size; ++i) {
        try {
            function(static_cast<std::size_t>(i));
        } catch (...) {
#pragma omp critical(my_gbp_error)
            {
                if (!error) {
                    error = std::current_exception();
                }
            }
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

}  // namespace

Gaussian::Gaussian(const Manifold& manifold, const Matrix& reference)
    : eta(Vector::Zero(manifold.dofs)), lam(Matrix::Zero(manifold.dofs, manifold.dofs)),
      reference(reference) {}

Gaussian Gaussian::rebase(const Manifold& manifold, const Matrix& new_reference) const {
    Gaussian result(manifold, new_reference);
    const Vector offset = manifold.local(reference, new_reference);
    if (manifold.geometry == Geometry::Euclidean) {
        result.eta = eta - lam * offset;
        result.lam = lam;
    } else {
        const Matrix jacobian = manifold.local_jacobian(offset);
        result.eta = jacobian.transpose() * (eta - lam * offset);
        result.lam = jacobian.transpose() * lam * jacobian;
    }
    return result;
}

Variable::Variable(std::size_t id, Manifold manifold, Matrix mean, Matrix covariance,
                   std::optional<Matrix> initial_covariance)
    : id(id), manifold(manifold), mean(std::move(mean)), cov(std::move(covariance)),
      prior(manifold, this->mean), belief(manifold, this->mean),
      seed_new_edges(initial_covariance.has_value()) {
    prior.lam = inverse_covariance(cov, manifold.dofs);
    if (initial_covariance) {
        belief.lam = inverse_covariance(*initial_covariance, manifold.dofs);
        cov = std::move(*initial_covariance);
    }
}

Factor::Factor(std::size_t id, std::vector<const Variable*> variables, Matrix covariance,
               Residual residual, Jacobian jacobian)
    : id(id), variables(std::move(variables)), offsets(factor_offsets(this->variables)),
      covariance(std::move(covariance)),
      precision(inverse_covariance(this->covariance, this->covariance.rows())),
      residual(std::move(residual)), jacobian(std::move(jacobian)), references(states()),
      information({Geometry::Euclidean, offsets.back()}, Matrix::Zero(offsets.back(), 1)) {
    if (!this->residual || !this->jacobian) {
        throw std::invalid_argument("A factor requires an analytic Jacobian and a residual");
    }
    for (std::size_t i = 0; i < this->variables.size(); ++i) {
        const auto& variable = *this->variables[i];
        messages.emplace_back(variable.manifold, references[i]);
        if (variable.seed_new_edges) {
            initial_cavities.resize(this->variables.size());
            auto& seed = initial_cavities[i].emplace(variable.manifold, references[i]);
            seed.lam = variable.belief.lam;
        }
    }
    linearize(references);
}

States Factor::states() const {
    States result;
    result.reserve(variables.size());
    for (const auto* variable : variables) {
        result.push_back(variable->mean);
    }
    return result;
}

Vector Factor::evaluate_residual(const States& states) const {
    Vector value = residual(states);
    if (value.size() != covariance.rows() || !value.allFinite()) {
        throw std::invalid_argument("Residual must be finite and match the measurement dimension");
    }
    return value;
}

void Factor::linearize(States states) {
    const Matrix J = jacobian(states);
    if (J.rows() != covariance.rows() || J.cols() != offsets.back() || !J.allFinite()) {
        throw std::invalid_argument("Analytic Jacobian must have shape (residual dimension, total tangent dimension)");
    }
    const Vector error = evaluate_residual(states);
    const Matrix weighted_transpose = J.transpose() * precision;
    information.eta = -weighted_transpose * error;
    information.lam = weighted_transpose * J;
    references = std::move(states);
}

FactorGraph::FactorGraph(Options options) : options(options) {}

const Variable& FactorGraph::add_variable(Manifold manifold, Matrix mean, Matrix covariance,
                                         std::optional<Matrix> initial_covariance) {
    const bool euclidean = manifold.geometry == Geometry::Euclidean;
    const bool shape_matches = euclidean ? mean.rows() == manifold.dofs && mean.cols() == 1
                                        : manifold.dofs == 3 && mean.rows() == 3 && mean.cols() == 3;
    if (manifold.dofs <= 0 || !shape_matches || !mean.allFinite()) {
        throw std::invalid_argument("Variable mean must be finite and match the manifold");
    }
    return variables_.emplace_back(first_variable_id_ + variables_.size(), manifold,
                                   std::move(mean), std::move(covariance), std::move(initial_covariance));
}

const Factor& FactorGraph::add_factor(std::vector<const Variable*> variables, Matrix covariance,
                                     Factor::Residual residual, Factor::Jacobian jacobian) {
    if (variables.empty()) {
        throw std::invalid_argument("A factor requires at least one variable");
    }
    for (std::size_t i = 0; i < variables.size(); ++i) {
        const auto* variable = variables[i];
        if (!variable || variable->id - first_variable_id_ >= variables_.size()
            || &this->variable(variable->id) != variable) {
            throw std::invalid_argument("Factor variables must belong to the graph");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (variables[j] == variable) {
                throw std::invalid_argument("A factor cannot connect to the same variable twice");
            }
        }
    }
    // Reserve before adding the factor so a failed registration leaves adjacency unchanged.
    for (const auto* variable : variables) {
        auto& edges = variables_[variable->id - first_variable_id_].edges;
        edges.reserve(edges.size() + 1);
    }
    auto factor = std::make_unique<Factor>(next_factor_id_, std::move(variables), std::move(covariance),
                                           std::move(residual), std::move(jacobian));
    factors_.push_back(std::move(factor));
    ++next_factor_id_;
    const auto& added = *factors_.back();
    for (std::size_t i = 0; i < added.variables.size(); ++i) {
        variables_[added.variables[i]->id - first_variable_id_].edges.emplace_back(&added, i);
    }
    return added;
}

std::vector<std::size_t> FactorGraph::prune_before(std::size_t first_variable_id) {
    std::vector<std::size_t> removed_factors;
    if (first_variable_id <= first_variable_id_) {
        return removed_factors;
    }

    removed_factors.reserve(factors_.size());
    const auto expired = [first_variable_id](const Variable* variable) { return variable->id < first_variable_id; };
    const auto kept_end = std::remove_if(factors_.begin(), factors_.end(), [&](const auto& factor) {
        if (std::none_of(factor->variables.begin(), factor->variables.end(), expired)) {
            return false;
        }
        removed_factors.push_back(factor->id);
        for (const auto* variable : factor->variables) {
            if (!expired(variable)) {
                auto& edges = variables_[variable->id - first_variable_id_].edges;
                edges.erase(std::remove_if(edges.begin(), edges.end(), [&](const auto& edge) {
                    return edge.first == factor.get();
                }), edges.end());
            }
        }
        return true;
    });
    factors_.erase(kept_end, factors_.end());
    while (!variables_.empty() && expired(&variables_.front())) {
        variables_.pop_front();
        ++first_variable_id_;
    }
    return removed_factors;
}

const Factor& FactorGraph::factor(std::size_t id) const {
    const auto match = std::lower_bound(factors_.begin(), factors_.end(), id,
                                        [](const auto& factor, std::size_t key) { return factor->id < key; });
    if (match == factors_.end() || (*match)->id != id) {
        throw std::out_of_range("Unknown factor ID");
    }
    return **match;
}

std::vector<std::size_t> FactorGraph::factor_ids() const {
    std::vector<std::size_t> ids;
    ids.reserve(factors_.size());
    for (const auto& factor : factors_) {
        ids.push_back(factor->id);
    }
    return ids;
}

void FactorGraph::compute_all_factors() {
    for (auto& factor : factors_) {
        factor->linearize(factor->states());
    }
}

void FactorGraph::relinearise_factors() {
    if (!options.nonlinear_factors) {
        return;
    }
    for (auto& entry : factors_) {
        auto& factor = *entry;
        auto states = factor.states();
        double squared_change = 0.0;
        for (std::size_t i = 0; i < states.size(); ++i) {
            squared_change += factor.variables[i]->manifold.local(factor.references[i], states[i]).squaredNorm();
        }
        if (std::sqrt(squared_change) > options.beta && factor.iters_since_relin >= options.min_linear_iters) {
            factor.linearize(std::move(states));
            factor.iters_since_relin = 0;
            factor.eta_damping = 0.0;
        } else {
            ++factor.iters_since_relin;
        }
    }
}

Gaussian FactorGraph::cavity(const Variable& variable, const Matrix& reference, const Factor* excluded) const {
    auto result = variable.prior.rebase(variable.manifold, reference);
    for (const auto& [factor, slot] : variable.edges) {
        if (factor == excluded) {
            continue;
        }
        const auto incoming = factor->messages[slot].rebase(variable.manifold, reference);
        result.eta += incoming.eta;
        result.lam += incoming.lam;
    }
    return result;
}

std::vector<Gaussian> FactorGraph::outgoing(const Factor& factor, double damping) const {
    std::vector<Gaussian> messages;
    messages.reserve(factor.variables.size());
    Matrix joint_lam = factor.information.lam;
    Vector joint_eta = factor.information.eta;
    const auto& offsets = factor.offsets;

    for (std::size_t i = 0; i < factor.variables.size(); ++i) {
        const auto& variable = *factor.variables[i];
        const auto incoming = !factor.initial_cavities.empty() && factor.initial_cavities[i]
            ? factor.initial_cavities[i]->rebase(variable.manifold, factor.references[i])
            : cavity(variable, factor.references[i], &factor);
        joint_lam.block(offsets[i], offsets[i], variable.manifold.dofs, variable.manifold.dofs) += incoming.lam;
        joint_eta.segment(offsets[i], variable.manifold.dofs) += incoming.eta;
    }

    for (std::size_t i = 0; i < factor.variables.size(); ++i) {
        const auto& variable = *factor.variables[i];
        messages.emplace_back(variable.manifold, factor.references[i]);
        auto& message = messages.back();
        const auto begin = offsets[i];
        const auto end = offsets[i + 1];
        const auto dim = end - begin;
        // Use the factor alone for the recipient's block, and eliminate all other variables.
        message.lam = factor.information.lam.block(begin, begin, dim, dim);
        message.eta = factor.information.eta.segment(begin, dim);
        if (offsets.back() > dim) {
            std::vector<Eigen::Index> remaining;
            remaining.reserve(offsets.back() - dim);
            for (Eigen::Index j = 0; j < begin; ++j) {
                remaining.push_back(j);
            }
            for (Eigen::Index j = end; j < offsets.back(); ++j) {
                remaining.push_back(j);
            }

            const Matrix cross = joint_lam(Eigen::seqN(begin, dim), remaining);
            const auto other_dim = offsets.back() - dim;
            Matrix rhs(other_dim, dim + 1);
            rhs.leftCols(dim) = cross.transpose();
            rhs.col(dim) = joint_eta(remaining);
            const Matrix eliminated = solve_system(joint_lam(remaining, remaining), rhs);
            message.lam.noalias() -= cross * eliminated.leftCols(dim);
            message.eta.noalias() -= cross * eliminated.col(dim);
        }
        if (damping != 0.0) {
            const auto old = factor.messages[i].rebase(variable.manifold, factor.references[i]);
            message.eta = (1.0 - damping) * message.eta + damping * old.eta;
        }
    }
    return messages;
}

void FactorGraph::compute_all_messages(bool local_relin) {
    std::vector<std::vector<Gaussian>> next(factors_.size());
    std::vector<double> damping(factors_.size(), options.eta_damping);
    if (options.nonlinear_factors && local_relin) {
        for (std::size_t i = 0; i < factors_.size(); ++i) {
            const auto& factor = *factors_[i];
            damping[i] = factor.iters_since_relin == options.num_undamped_iters
                ? options.eta_damping : factor.eta_damping;
        }
    }

    // Every factor reads the previous sweep's messages until this phase finishes.
    parallel_for(factors_.size(), [&](std::size_t i) {
        next[i] = outgoing(*factors_[i], damping[i]);
    });
    for (std::size_t i = 0; i < factors_.size(); ++i) {
        factors_[i]->messages = std::move(next[i]);
        factors_[i]->initial_cavities.clear();
        if (options.nonlinear_factors && local_relin) {
            factors_[i]->eta_damping = damping[i];
        }
    }
}

void FactorGraph::update_all_beliefs(double update_weight) {
    check_update_weight(update_weight);
    parallel_for(variables_.size(), [&](std::size_t i) {
        auto& variable = variables_[i];
        const auto& manifold = variable.manifold;
        const auto belief = cavity(variable, variable.mean, nullptr);
        const Vector delta = solve_system(belief.lam, belief.eta);
        Matrix mean = manifold.retract(belief.reference, update_weight * delta);
        auto rebased = belief.rebase(manifold, mean);
        Matrix cov = solve_system(rebased.lam, Matrix::Identity(manifold.dofs, manifold.dofs));
        variable.mean = std::move(mean);
        variable.belief = std::move(rebased);
        variable.cov = std::move(cov);
    });
}

void FactorGraph::synchronous_iteration(bool local_relin, double update_weight) {
    check_update_weight(update_weight);
    if (local_relin) {
        relinearise_factors();
    }
    compute_all_messages(local_relin);
    update_all_beliefs(update_weight);
}

double FactorGraph::energy() const {
    double value = 0.0;
    for (const auto& factor : factors_) {
        const auto residual = factor->evaluate_residual(factor->states());
        value += 0.5 * residual.dot(factor->precision * residual);
    }
    for (const auto& variable : variables_) {
        const auto& prior = variable.prior;
        const Vector delta = variable.manifold.local(prior.reference, variable.mean);
        value += 0.5 * delta.dot(prior.lam * delta) - prior.eta.dot(delta);
    }
    return value;
}

States FactorGraph::get_states() const {
    States states;
    states.reserve(variables_.size());
    for (const auto& variable : variables_) {
        states.push_back(variable.mean);
    }
    return states;
}

double FactorGraph::mean_change(const States& previous) const {
    if (previous.size() != variables_.size()) {
        throw std::invalid_argument("Expected one previous mean per variable");
    }
    double change = 0.0;
    for (const auto& variable : variables_) {
        const auto& reference = previous[variable.id - first_variable_id_];
        if (reference.rows() != variable.mean.rows() || reference.cols() != variable.mean.cols()) {
            throw std::invalid_argument("Previous mean shape must match the current variable");
        }
        change += variable.manifold.local(reference, variable.mean).squaredNorm();
    }
    return std::sqrt(change);
}

std::size_t FactorGraph::edge_count() const {
    std::size_t count = 0;
    for (const auto& factor : factors_) {
        count += factor->variables.size();
    }
    return count;
}

}  // namespace my_gbp
