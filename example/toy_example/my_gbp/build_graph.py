from time import perf_counter

import numpy as np

from example.toy_example.geometry import planar_poses, range_bearing, transform
from example.toy_example.plot_results import Frame
from solver.my_gbp_cpp import FactorGraph
from example.se2_factors import (
    SE2_MANIFOLD, pose_jacobian, pose_residual, range_bearing_jacobian, range_bearing_residual, to_se2,
)


SOLVER_NAME = "my_gbp_cpp"


# 활성 구간의 로봇 자세 변수와 관측 팩터를 연결한다.
def build_graph(problem, poses, *, first=0, eta_damping=0.0):
    graph = FactorGraph(eta_damping=eta_damping)
    nodes = [[graph.add_variable(3, prior_mean=pose, manifold=SE2_MANIFOLD)
              for pose in states] for states in poses]
    pose_zero = np.zeros(3)
    observation_zero = np.zeros(2)

    # 로봇 1의 첫 자세에만 기준 자세 prior 팩터를 연결한다.
    if first == 0:
        anchor = problem.anchor_robot
        graph.add_factor([nodes[0][anchor]], pose_residual, pose_zero, problem.prior_covariance,
                         jac_fn=pose_jacobian, args=(to_se2(problem.references[anchor, 0]),))

    for index, current in enumerate(nodes):
        step = first + index
        # 같은 로봇의 직전 자세와 현재 자세를 odometry 팩터로 연결한다.
        if index > 0:
            for robot, motion in enumerate(problem.motions[step - 1]):
                graph.add_factor([nodes[index - 1][robot], current[robot]], pose_residual, pose_zero,
                                 problem.odometry_covariance, jac_fn=pose_jacobian,
                                 args=(to_se2(transform(*motion)),))

        # 로봇 간 관측은 관측자와 대상의 두 자세 변수에 연결한다.
        for observer, target in problem.robot_observations:
            origin = problem.references[observer, step]
            target_xy = problem.references[target, step, :2, 3]
            measurement = range_bearing(origin, target_xy)
            graph.add_factor([current[observer], current[target]], range_bearing_residual,
                             observation_zero, problem.range_bearing_covariance, jac_fn=range_bearing_jacobian,
                             args=(measurement,))

        # 고정 랜드마크 관측은 관측자의 자세 변수 하나에 연결한다.
        for robot, reference in enumerate(problem.references[:, step]):
            for landmark in problem.landmarks_xy:
                measurement = range_bearing(reference, landmark)
                graph.add_factor([current[robot]], range_bearing_residual, observation_zero,
                                 problem.range_bearing_covariance, jac_fn=range_bearing_jacobian,
                                 args=(measurement, landmark))
    return graph, nodes


# SE(2) 로컬 접공간 공분산의 XY 블록을 세계 좌표계로 옮겨 기록한다.
def capture_frame(nodes, means, first, last, iteration):
    poses = planar_poses(means)
    rotation = means[..., :2, :2]
    covariance = np.array([[node.cov[:2, :2] for node in row] for row in nodes])
    return Frame(first, last, iteration, poses, rotation @ covariance @ rotation.swapaxes(-1, -2))


# 전체 구간 또는 활성 윈도우에서 my_gbp의 동기식 메시지 패싱을 실행한다.
def solve_problem(problem, *, iterations, eta_damping, window_size=None, history=False, timings=None):
    robot_count, step_count = problem.references.shape[:2]
    estimates = np.empty((step_count, robot_count, 3, 3))
    estimates[0] = [to_se2(transform(*pose)) for pose in problem.initial_poses]
    motions = np.array([[to_se2(transform(*motion)) for motion in row] for row in problem.motions])
    frames = []
    solve_seconds = 0.0

    for step in range(step_count):
        if step > 0:
            estimates[step] = estimates[step - 1] @ motions[step - 1]
        if window_size is None and step + 1 < step_count:
            continue

        # 윈도우를 새로 구성하고 직전 계산의 pose 평균을 초기값으로 쓴다.
        first = 0 if window_size is None else max(0, step + 1 - window_size)
        active = estimates[first:step + 1]
        graph, nodes = build_graph(problem, active, first=first, eta_damping=eta_damping)
        if history:
            frames.append(capture_frame(nodes, active, first, step, 0))
        for iteration in range(1, iterations + 1):
            started = perf_counter()
            graph.synchronous_iteration()
            solve_seconds += perf_counter() - started
            active[:] = [[node.mean for node in row] for row in nodes]
            if history:
                frames.append(capture_frame(nodes, active, first, step, iteration))
    if timings is not None:
        timings["solve_seconds"] = solve_seconds
    return estimates, frames


# 최종 전체 궤적에서 기존 toy 예제와 같은 팩터의 비용만 합산한다.
def full_graph_metrics(problem, estimates):
    graph, _ = build_graph(problem, estimates)
    cost = 0.0
    for factor in graph.factors:
        residual = factor.compute_residual().ravel()
        cost += 0.5 * (residual @ np.linalg.solve(factor.gauss_noise_var, residual))
    ground_truth = problem.references[..., :2, 3].swapaxes(0, 1)
    squared_error = np.sum((estimates[..., :2, 2] - ground_truth)**2, axis=-1)
    return len(graph.var_nodes), len(graph.factors), np.sqrt(squared_error.mean()), cost


def print_result(problem, estimates, output):
    poses, factors, rmse, cost = full_graph_metrics(problem, estimates)
    print(f"{SOLVER_NAME} | {poses} poses | {factors} full graph factors | XY RMSE {rmse:.6f} m")
    print(f"Full graph cost {cost:.6g}")
    print(f"Saved {output}")
