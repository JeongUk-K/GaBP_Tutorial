"""Build one GBP factor graph containing every robot pose."""

import numpy as np

from example.toy_example.util.geometry import range_bearing, transform
from solver.GaBP_solver import FactorGraph
from example.se2_factors import (
    SE2_MANIFOLD, pose_jacobian, pose_residual, range_bearing_jacobian, range_bearing_residual, to_se2,
)


# 활성 구간의 로봇 자세 변수와 관측 팩터를 연결한다.
def build_graph(problem, poses, *, first=0, eta_damping=0.0, native_factors=True):
    graph = FactorGraph(eta_damping=eta_damping)
    nodes = [[graph.add_variable(3, prior_mean=pose, manifold=SE2_MANIFOLD) for pose in states] for states in poses]
    pose_zero = np.zeros(3)
    observation_zero = np.zeros(2)

    # 로봇 1의 첫 자세에만 기준 자세 prior 팩터를 연결한다.
    if first == 0:
        anchor = problem.anchor_robot
        node = nodes[0][anchor]
        measurement = to_se2(problem.references[anchor, 0])
        if native_factors:
            graph.add_pose_prior(node, measurement, problem.prior_covariance)
        else:
            graph.add_factor([node], pose_residual, pose_zero, problem.prior_covariance,
                             jac_fn=pose_jacobian, args=(measurement,))

    for index, current in enumerate(nodes):
        step = first + index
        # 같은 로봇의 직전 자세와 현재 자세를 odometry 팩터로 연결한다.
        if index > 0:
            for robot, motion in enumerate(problem.motions[step - 1]):
                previous = nodes[index - 1][robot]
                measurement = to_se2(transform(*motion))
                if native_factors:
                    graph.add_odometry(previous, current[robot], measurement, problem.odometry_covariance)
                else:
                    graph.add_factor([previous, current[robot]], pose_residual, pose_zero,
                                     problem.odometry_covariance, jac_fn=pose_jacobian, args=(measurement,))

        # 로봇 간 관측은 관측자와 대상의 두 자세 변수에 연결한다.
        for observer, target in problem.robot_observations:
            origin = problem.references[observer, step]
            target_xy = problem.references[target, step, :2, 3]
            measurement = range_bearing(origin, target_xy)
            if native_factors:
                graph.add_robot_observation(current[observer], current[target], measurement,
                                            problem.range_bearing_covariance)
            else:
                graph.add_factor([current[observer], current[target]], range_bearing_residual,
                                 observation_zero, problem.range_bearing_covariance,
                                 jac_fn=range_bearing_jacobian, args=(measurement,))

        # 고정 랜드마크 관측은 관측자의 자세 변수 하나에 연결한다.
        for robot, reference in enumerate(problem.references[:, step]):
            for landmark in problem.landmarks_xy:
                measurement = range_bearing(reference, landmark)
                if native_factors:
                    graph.add_landmark_observation(current[robot], landmark, measurement,
                                                   problem.range_bearing_covariance)
                else:
                    graph.add_factor([current[robot]], range_bearing_residual, observation_zero,
                                     problem.range_bearing_covariance, jac_fn=range_bearing_jacobian,
                                     args=(measurement, landmark))
    return graph, nodes
