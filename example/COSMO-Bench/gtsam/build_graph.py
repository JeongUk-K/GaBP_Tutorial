"""Build a centralized GTSAM Pose3 factor graph from the shared dataset."""

from dataclasses import dataclass

import gtsam

from util.experiment import Observation


@dataclass(frozen=True)
class GraphResult:
    graph: gtsam.NonlinearFactorGraph
    initial: gtsam.Values
    observations: tuple[Observation, ...]


def build_full_graph(dataset, *, use_outlier=False):
    """Build the graph, excluding benchmark-labeled outliers by default."""
    graph = gtsam.NonlinearFactorGraph()
    initial = gtsam.Values()
    for key, pose in dataset.poses.items():
        initial.insert(key, gtsam.Pose3(pose.initial))

    observations = tuple(observation for observation in dataset.observations
                         if use_outlier or not observation.outlier)
    for observation in observations:
        measurement = gtsam.Pose3(observation.measurement)
        noise = gtsam.noiseModel.Gaussian.Covariance(observation.covariance)
        if observation.kind == "prior":
            graph.add(gtsam.PriorFactorPose3(*observation.keys, measurement, noise))
        else:
            graph.add(gtsam.BetweenFactorPose3(*observation.keys, measurement, noise))
    return GraphResult(graph, initial, observations)
