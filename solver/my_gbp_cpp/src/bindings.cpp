#include <my_gbp_cpp/gbp.hpp>

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace my_gbp;

NB_MODULE(_my_gbp_cpp, module) {
    nb::enum_<Geometry>(module, "Geometry")
        .value("Euclidean", Geometry::Euclidean)
        .value("SE2", Geometry::SE2);

    nb::class_<Gaussian>(module, "NdimGaussian")
        .def_prop_ro("eta", [](const Gaussian& value) { return Matrix(value.eta); })
        .def_prop_ro("lam", [](const Gaussian& value) { return value.lam; })
        .def_prop_ro("reference", [](const Gaussian& value) { return value.reference; });

    nb::class_<Variable>(module, "VariableNode")
        .def_ro("variableID", &Variable::id)
        .def_prop_ro("dofs", [](const Variable& value) { return value.manifold.dofs; })
        .def_prop_ro("mean", [](const Variable& value) { return value.mean; })
        .def_prop_ro("cov", [](const Variable& value) { return value.cov; })
        .def_prop_ro("mu", [](const Variable& value) { return value.mean; })
        .def_prop_ro("Sigma", [](const Variable& value) { return value.cov; })
        .def_prop_ro("belief", [](const Variable& value) { return value.belief; })
        .def_prop_ro("prior", [](const Variable& value) { return value.prior; });

    nb::class_<Factor>(module, "Factor")
        .def_ro("factorID", &Factor::id)
        .def_prop_ro("adj_vIDs", [](const Factor& factor) {
            std::vector<std::size_t> ids;
            for (const auto* variable : factor.variables) {
                ids.push_back(variable->id);
            }
            return ids;
        })
        .def_ro("iters_since_relin", &Factor::iters_since_relin)
        .def_ro("eta_damping", &Factor::eta_damping)
        .def_prop_ro("factor", [](const Factor& factor) { return factor.information; })
        .def_prop_ro("_reference_states", [](const Factor& factor) { return factor.references; })
        .def_prop_ro("messages", [](const Factor& factor) { return factor.messages; })
        .def_prop_ro("gauss_noise_var", [](const Factor& factor) { return factor.covariance; })
        .def_prop_ro("adaptive_gauss_noise_var", [](const Factor& factor) { return factor.covariance; })
        .def("compute_residual", [](const Factor& factor) {
            return Matrix(factor.evaluate_residual(factor.states()));
        });

    nb::class_<Options>(module, "Options")
        .def(nb::init<>())
        .def_rw("nonlinear_factors", &Options::nonlinear_factors)
        .def_rw("eta_damping", &Options::eta_damping)
        .def_rw("beta", &Options::beta)
        .def_rw("num_undamped_iters", &Options::num_undamped_iters)
        .def_rw("min_linear_iters", &Options::min_linear_iters);

    nb::class_<FactorGraph>(module, "FactorGraph")
        .def(nb::init<Options>())
        .def_prop_ro("_options", [](FactorGraph& graph) -> Options& {
            return graph.options;
        }, nb::rv_policy::reference_internal)
        .def("_add_variable", [](FactorGraph& graph, Geometry geometry, Eigen::Index dofs,
                                 Matrix mean, Matrix covariance, std::optional<Matrix> initial_covariance) {
            return graph.add_variable({geometry, dofs}, std::move(mean), std::move(covariance),
                                      std::move(initial_covariance)).id;
        }, nb::arg("geometry"), nb::arg("dofs"), nb::arg("mean"), nb::arg("covariance"),
           nb::arg("initial_covariance").none())
        .def("_add_factor", [](FactorGraph& graph, std::vector<const Variable*> variables, Matrix covariance,
                               Factor::Residual residual, Factor::Jacobian jacobian) {
            return graph.add_factor(std::move(variables), std::move(covariance),
                                    std::move(residual), std::move(jacobian)).id;
        })
        .def("_variable", &FactorGraph::variable, nb::rv_policy::reference)
        .def("_factor", &FactorGraph::factor, nb::rv_policy::reference)
        .def("_factor_ids", &FactorGraph::factor_ids)
        .def("_prune_before", &FactorGraph::prune_before)
        .def_prop_ro("n_var_nodes", &FactorGraph::variable_count)
        .def_prop_ro("n_factor_nodes", &FactorGraph::factor_count)
        .def_prop_ro("n_edges", &FactorGraph::edge_count)
        .def("compute_all_factors", &FactorGraph::compute_all_factors)
        .def("relinearise_factors", &FactorGraph::relinearise_factors)
        .def("compute_all_messages", &FactorGraph::compute_all_messages, nb::arg("local_relin") = true)
        .def("update_all_beliefs", &FactorGraph::update_all_beliefs, nb::arg("update_weight") = 1.0)
        .def("synchronous_iteration", &FactorGraph::synchronous_iteration,
             nb::arg("local_relin") = true, nb::arg("update_weight") = 1.0)
        .def("energy", &FactorGraph::energy)
        .def("get_states", &FactorGraph::get_states)
        .def("_mean_change", &FactorGraph::mean_change);
}
