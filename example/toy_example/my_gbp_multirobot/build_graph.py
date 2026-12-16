"""Build one GBP graph per robot and its inter-robot observation factors."""

from example.se2_factors import SE2_MANIFOLD, to_se2
from example.toy_example.util.geometry import range_bearing, transform
from solver.GaBP_solver import MultiRobotGraph_my_gbp


def build_graph(problem, poses, *, eta_damping=0.0):
    graph = MultiRobotGraph_my_gbp(poses.shape[1], eta_damping=eta_damping)
    nodes = [[local.add_variable(3, prior_mean=pose, manifold=SE2_MANIFOLD)
              for local, pose in zip(graph.graphs, states)] for states in poses]
    anchor = problem.anchor_robot
    graph.graphs[anchor].add_pose_prior(
        nodes[0][anchor], to_se2(problem.references[anchor, 0]), problem.prior_covariance,
    )
    for step, current in enumerate(nodes):
        for robot, local in enumerate(graph.graphs):
            if step:
                measurement = to_se2(transform(*problem.motions[step - 1, robot]))
                local.add_odometry(nodes[step - 1][robot], current[robot], measurement, problem.odometry_covariance)
            for landmark in problem.landmarks_xy:
                measurement = range_bearing(problem.references[robot, step], landmark)
                local.add_landmark_observation(current[robot], landmark, measurement, problem.range_bearing_covariance)

        for observer, target in problem.robot_observations:
            measurement = range_bearing(problem.references[observer, step], problem.references[target, step, :2, 3])
            graph.add_robot_observation(current[observer], current[target], measurement,
                                        problem.range_bearing_covariance)
    return graph, nodes
