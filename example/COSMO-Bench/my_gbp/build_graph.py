"""Build a full COSMO-Bench pose graph with native C++ SE(3) factors."""

from dataclasses import dataclass

import numpy as np

from solver.GaBP_solver import FactorGraph
from solver.GaBP_solver.manifold import SE3
from util.experiment import Dataset, Observation


# JRL uses [rotation, translation] and the GBP solver uses [translation, rotation].
GBP_TANGENT_ORDER = (3, 4, 5, 0, 1, 2)
WEAK_PRIOR_STD = 1e3  # Standard deviation of the solver's variable-level regularizer.


@dataclass(frozen=True)
class GraphResult:
    graph: FactorGraph
    dataset: Dataset
    observations: tuple[Observation, ...]
    manifold: SE3

    def read_poses(self):
        return dict(zip(self.dataset.poses, self.graph.get_states(), strict=True))

    def factor_cost(self):
        """Report the JRL factor cost, with the numerical variable priors subtracted."""
        prior_squared_norm = 0.0
        for record, state in zip(self.dataset.poses.values(), self.graph.get_states(), strict=True):
            delta = self.manifold.local(record.initial, state)
            prior_squared_norm += float(np.sum(np.square(delta)))
        return self.graph.energy() - 0.5 * prior_squared_norm / WEAK_PRIOR_STD**2


def build_full_graph(dataset, *, use_outlier=False, eta_damping=0.5):
    graph = FactorGraph(eta_damping=eta_damping)
    manifold = SE3()
    nodes = {
        key: graph.add_variable(6, pose.initial, weak_std=WEAK_PRIOR_STD, manifold=manifold)
        for key, pose in dataset.poses.items()
    }
    observations = tuple(observation for observation in dataset.observations
                         if use_outlier or not observation.outlier)
    covariance_order = np.ix_(GBP_TANGENT_ORDER, GBP_TANGENT_ORDER)
    for observation in observations:
        covariance = observation.covariance[covariance_order]
        if observation.kind == "prior":
            graph.add_se3_prior(nodes[observation.keys[0]], observation.measurement, covariance)
        else:
            first, second = observation.keys
            graph.add_se3_between(nodes[first], nodes[second], observation.measurement, covariance)
    return GraphResult(graph, dataset, observations, manifold)
