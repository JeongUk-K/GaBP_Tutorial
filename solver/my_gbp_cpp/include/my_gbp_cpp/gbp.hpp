#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace my_gbp {

using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using States = std::vector<Matrix>;

enum class Geometry { Euclidean, SE2 };

struct Manifold {
    Geometry geometry;
    Eigen::Index dofs;

    Matrix retract(const Matrix& state, const Vector& delta) const;
    Vector local(const Matrix& reference, const Matrix& state) const;
    Matrix local_jacobian(const Vector& delta) const;
};

struct Gaussian {
    Vector eta;
    Matrix lam;
    Matrix reference;

    Gaussian(const Manifold& manifold, const Matrix& reference);
    Gaussian rebase(const Manifold& manifold, const Matrix& new_reference) const;
};

struct Factor;

struct Variable {
    std::size_t id;
    Manifold manifold;
    Matrix mean;
    Matrix cov;
    Gaussian prior;
    Gaussian belief;
    bool seed_new_edges;
    std::vector<std::pair<const Factor*, std::size_t>> edges;

    Variable(std::size_t id, Manifold manifold, Matrix mean, Matrix covariance,
             std::optional<Matrix> initial_covariance = std::nullopt);
};

struct Factor {
    using Residual = std::function<Vector(const States&)>;
    using Jacobian = std::function<Matrix(const States&)>;

    std::size_t id;
    std::vector<const Variable*> variables;
    std::vector<Eigen::Index> offsets;
    Matrix covariance;
    Matrix precision;
    Residual residual;
    Jacobian jacobian;
    States references;
    Gaussian information;
    std::vector<Gaussian> messages;
    std::vector<std::optional<Gaussian>> initial_cavities;
    int iters_since_relin = 1;
    double eta_damping = 0.0;

    Factor(std::size_t id, std::vector<const Variable*> variables, Matrix covariance,
           Residual residual, Jacobian jacobian);
    States states() const;
    Vector evaluate_residual(const States& states) const;
    void linearize(States states);
};

struct Options {
    bool nonlinear_factors = true;
    double eta_damping = 0.0;
    double beta = 0.0;
    int num_undamped_iters = 0;
    int min_linear_iters = 0;
};

class FactorGraph {
public:
    explicit FactorGraph(Options options = {});
    FactorGraph(const FactorGraph&) = delete;
    FactorGraph& operator=(const FactorGraph&) = delete;

    const Variable& add_variable(Manifold manifold, Matrix mean, Matrix covariance,
                                 std::optional<Matrix> initial_covariance = std::nullopt);
    const Factor& add_factor(std::vector<const Variable*> variables, Matrix covariance,
                             Factor::Residual residual, Factor::Jacobian jacobian);
    // Drop variables with lower IDs and their incident factors. Other IDs and messages are retained.
    std::vector<std::size_t> prune_before(std::size_t first_variable_id);
    void compute_all_factors();
    void relinearise_factors();
    void compute_all_messages(bool local_relin = true);
    void update_all_beliefs(double update_weight = 1.0);
    void synchronous_iteration(bool local_relin = true, double update_weight = 1.0);
    double energy() const;
    States get_states() const;
    double mean_change(const States& previous) const;
    std::size_t variable_count() const { return variables_.size(); }
    std::size_t factor_count() const { return factors_.size(); }
    std::size_t edge_count() const;
    const Variable& variable(std::size_t id) const { return variables_.at(id - first_variable_id_); }
    const Factor& factor(std::size_t id) const;
    std::vector<std::size_t> factor_ids() const;

    Options options;

private:
    Gaussian cavity(const Variable& variable, const Matrix& reference, const Factor* excluded) const;
    std::vector<Gaussian> outgoing(const Factor& factor, double damping) const;

    std::size_t first_variable_id_ = 0;
    std::size_t next_factor_id_ = 0;
    std::deque<Variable> variables_;
    std::vector<std::unique_ptr<Factor>> factors_;
};

}  // namespace my_gbp
