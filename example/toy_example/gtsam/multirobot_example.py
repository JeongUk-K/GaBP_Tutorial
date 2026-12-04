import sys
from pathlib import Path
from time import perf_counter

import gtsam
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from example.toy_example.geometry import Problem, odometry_motions, planar_poses, range_bearing, reference_poses
from example.toy_example.plot_results import Frame, save_iteration_gif

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "UTIAS data" / "gtsam"))
from build_sliding_window_graph import compose, odometry_factor, prior_factor, range_bearing_factor
from main_sliding_window import gauss_newton_delta


# 예제 설정
TOTAL_TIME = 20.0
TIME_STEP = 1.0
ITERATIONS = 100
UPDATE_WEIGHT = 1
GIF_PATH = Path(__file__).with_name("multirobot_iterations.gif")
GIF_FPS = 4
ELLIPSE_CONFIDENCE = 0.95

ROBOT_START_POSES = np.array([(0.0, 0.0, 0.10), (0.9, 3.1, 0.05), (5.4, 1.5, 2.45)])
FORWARD_SPEEDS = (0.23, 0.20, 0.14)
TURN_RATES = (0.015, -0.020, 0.027)
INITIAL_OFFSETS = np.array([(0.12, -0.08, 0.06), (-0.14, 0.16, -0.08), (0.10, 0.12, 0.05)])
ODOMETRY_BIAS_PER_SECOND = np.array([0.018, -0.005, np.deg2rad(0.8)])
ROBOT_OBSERVATIONS = ((0, 1), (1, 2), (2, 0))
LANDMARKS_XY = np.array([(-0.35, 4.4), (6.0, 4.5)])
ANCHOR_ROBOT = 0
PRIOR_COVARIANCE = 0.01**2 * np.eye(3)
ODOMETRY_COVARIANCE = 0.05**2 * np.eye(3)
RANGE_BEARING_COVARIANCE = np.diag([0.1**2, np.deg2rad(3.0)**2])


# 기준 궤적과 편향이 있는 odom 생성
def make_problem():
    timestamps = np.arange(0.0, np.nextafter(TOTAL_TIME, np.inf), TIME_STEP)
    references = reference_poses(timestamps, ROBOT_START_POSES, FORWARD_SPEEDS, TURN_RATES)
    motions = planar_poses(odometry_motions(references, TIME_STEP, ODOMETRY_BIAS_PER_SECOND)).swapaxes(0, 1)
    return Problem(timestamps, references, motions, ROBOT_START_POSES + INITIAL_OFFSETS,
                   ROBOT_OBSERVATIONS, LANDMARKS_XY, ANCHOR_ROBOT,
                   PRIOR_COVARIANCE, ODOMETRY_COVARIANCE, RANGE_BEARING_COVARIANCE)


def pose_key(robot, step):
    return gtsam.symbol(chr(ord("a") + robot), step)


# 활성 구간의 graph 생성
def build_graph(problem, first, last):
    graph = gtsam.NonlinearFactorGraph()
    odom_noise = gtsam.noiseModel.Gaussian.Covariance(problem.odometry_covariance)
    if first == 0:
        # anchor factor 연결
        prior_noise = gtsam.noiseModel.Gaussian.Covariance(problem.prior_covariance)
        anchor = problem.anchor_robot
        graph.add(prior_factor(pose_key(anchor, 0), planar_poses(problem.references[anchor, 0]), prior_noise))

    for step in range(first, last + 1):
        # odom factor 연결
        if step > first:
            for robot, motion in enumerate(problem.motions[step - 1]):
                graph.add(odometry_factor(pose_key(robot, step - 1), pose_key(robot, step), motion, odom_noise))

        # measurement factor 연결 (robot-robot)
        for observer, target in problem.robot_observations:
            origin = problem.references[observer, step]
            target_xy = problem.references[target, step, :2, 3]
            graph.add(range_bearing_factor(
                pose_key(observer, step), pose_key(target, step), range_bearing(origin, target_xy),
                problem.range_bearing_covariance,
            ))

        # measurement factor 연결 (robot-landmark)
        for robot, reference in enumerate(problem.references[:, step]):
            for landmark in problem.landmarks_xy:
                graph.add(range_bearing_factor(
                    pose_key(robot, step), None, range_bearing(reference, landmark),
                    problem.range_bearing_covariance, landmark_xy=landmark,
                ))
    return graph


def graph_values(poses, first=0):
    values = gtsam.Values()
    for step, states in enumerate(poses, start=first):
        for robot, pose in enumerate(states):
            values.insert(pose_key(robot, step), pose)
    return values


# 현재 선형화의 변수별 world XY 주변 공분산을 기록한다.
def capture_frame(graph, values, first, last, iteration, robot_count):
    marginals = gtsam.Marginals(graph, values)
    keys = [[pose_key(robot, step) for robot in range(robot_count)] for step in range(first, last + 1)]
    poses = np.array([[values.atVector(key) for key in row] for row in keys])
    covariances = np.array([[marginals.marginalCovariance(key)[:2, :2] for key in row] for row in keys])
    return Frame(first, last, iteration, poses, covariances)


# 고정 가중치 Gauss–Newton solver
def solve_problem(problem, *, iterations, weight, window_size=None, history=False, timings=None):
    robot_count, step_count = problem.references.shape[:2]
    estimates = np.empty((step_count, robot_count, 3))
    estimates[0] = problem.initial_poses
    last = step_count - 1
    full_graph = build_graph(problem, 0, last)
    frames = []
    solve_seconds = 0.0

    for step in range(step_count):
        if step > 0:
            estimates[step] = [compose(pose, motion)
                               for pose, motion in zip(estimates[step - 1], problem.motions[step - 1])]
        if window_size is None and step < last:
            continue

        first = 0 if window_size is None else max(0, step + 1 - window_size)
        graph = full_graph if window_size is None else build_graph(problem, first, step)
        values = graph_values(estimates[first:step + 1], first)
        if history:
            frames.append(capture_frame(graph, values, first, step, 0, robot_count))
        for iteration in range(1, iterations + 1):
            started = perf_counter()
            delta = gauss_newton_delta(graph, values)
            values = values.retract(delta.scale(weight))
            solve_seconds += perf_counter() - started
            if history:
                frames.append(capture_frame(graph, values, first, step, iteration, robot_count))
        for index in range(first, step + 1):
            for robot in range(robot_count):
                estimates[index, robot] = values.atVector(pose_key(robot, index))
    if timings is not None:
        timings["solve_seconds"] = solve_seconds
    return estimates, full_graph, frames


def solve(problem, *, history=False):
    return solve_problem(problem, iterations=ITERATIONS, weight=UPDATE_WEIGHT, history=history)


def print_result(problem, estimates, graph, output):
    gt = problem.references[..., :2, 3].swapaxes(0, 1)
    squared_error = np.sum((estimates[..., :2] - gt)**2, axis=-1)
    print(f"GTSAM | {graph.size()} full graph factors | XY RMSE {np.sqrt(squared_error.mean()):.6f} m")
    print(f"Full graph cost {graph.error(graph_values(estimates)):.6g}")
    print(f"Saved {output}")


if __name__ == "__main__":
    problem = make_problem()
    estimates, graph, frames = solve(problem, history=True)
    save_iteration_gif(problem, frames, GIF_PATH, fps=GIF_FPS, confidence=ELLIPSE_CONFIDENCE, mode="Full graph")
    print_result(problem, estimates, graph, GIF_PATH)
