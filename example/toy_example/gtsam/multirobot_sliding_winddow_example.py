import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from example.toy_example.geometry import odometry_motions, planar_poses, reference_poses
from example.toy_example.gtsam.multirobot_example import Problem, print_result, save_iteration_gif, solve_problem


# 예제 설정
TOTAL_TIME = 20.0
TIME_STEP = 1.0
WINDOW_SIZE = 5
ITERATIONS_PER_WINDOW = 5
UPDATE_WEIGHT = 1
GIF_PATH = Path(__file__).with_name("multirobot_sliding_window.gif")
GIF_FPS = 10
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


# sliding window solver
def solve(problem, *, history=False):
    return solve_problem(problem, iterations=ITERATIONS_PER_WINDOW, weight=UPDATE_WEIGHT,
                         window_size=WINDOW_SIZE, history=history)


if __name__ == "__main__":
    problem = make_problem()
    estimates, graph, frames = solve(problem, history=True)
    save_iteration_gif(problem, frames, GIF_PATH, fps=GIF_FPS, confidence=ELLIPSE_CONFIDENCE, mode="Sliding window")
    print_result(problem, estimates, graph, GIF_PATH)
