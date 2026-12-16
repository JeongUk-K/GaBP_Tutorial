"""Build one GTSAM batch graph for all robot poses and observations."""

import gtsam

from example.toy_example.util.geometry import planar_poses, range_bearing
from example.toy_example.util.problem import initial_transforms
from solver.gtsam_planar import odometry_factor, prior_factor, range_bearing_factor


def build_graph(problem):
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    initial = planar_poses(initial_transforms(problem))
    robot_count = initial.shape[1]
    keys = [[gtsam.symbol("x", step * robot_count + robot) for robot in range(robot_count)]
            for step in range(len(initial))]
    anchor = problem.anchor_robot
    prior_noise = gtsam.noiseModel.Gaussian.Covariance(problem.prior_covariance)
    odom_noise = gtsam.noiseModel.Gaussian.Covariance(problem.odometry_covariance)
    graph.add(prior_factor(keys[0][anchor], planar_poses(problem.references[anchor, 0]), prior_noise))

    for step, row in enumerate(keys):
        for robot, key in enumerate(row):
            values.insert(key, initial[step, robot])
            if step:
                graph.add(odometry_factor(keys[step - 1][robot], key, problem.motions[step - 1, robot], odom_noise))
        for observer, target in problem.robot_observations:
            measurement = range_bearing(problem.references[observer, step], problem.references[target, step, :2, 3])
            graph.add(range_bearing_factor(row[observer], row[target], measurement, problem.range_bearing_covariance))
        for robot, key in enumerate(row):
            for landmark in problem.landmarks_xy:
                measurement = range_bearing(problem.references[robot, step], landmark)
                graph.add(range_bearing_factor(key, None, measurement, problem.range_bearing_covariance,
                                               landmark_xy=landmark))
    return graph, values, keys
