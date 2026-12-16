#include "gtsam/admm/ConsensusADMM.h"

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using admm_gtsam::ConsensusADMM;

NB_MODULE(_admm_gtsam, module) {
    nb::class_<ConsensusADMM>(module, "ConsensusADMM")
        .def(nb::init<double>(), nb::arg("rho"))
        .def("add_group", &ConsensusADMM::add_group)
        .def("add_weighted_group", &ConsensusADMM::add_weighted_group,
             nb::arg("initial_position"), nb::arg("information"))
        .def("center", &ConsensusADMM::center)
        .def("exchange", &ConsensusADMM::exchange);
}
