"""Common three-robot problem for the toy solvers."""

import numpy as np

from example.toy_example.util.geometry import Problem, planar_poses, transform


TIME_STEP = 1.0  # seconds

# (x, y, yaw) at step 0, in metres and radians.
ROBOT_START_POSES = np.array([(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
ANCHOR_ROBOT = 0
FORWARD_SPEEDS = (0.23, 0.20, 0.14)  # m/s, one speed per robot
WHEELBASE = 0.25  # m
# One row per robot, one steering angle per movement step; positive turns left.
STEERING_DEG = np.array([(20.0, 25.0, -15.0), (-25.0, -20.0, 15.0), (15.0, 25.0, 20.0)])
MOVE_STEPS = STEERING_DEG.shape[1]
TIMESTAMPS = TIME_STEP * np.arange(MOVE_STEPS + 1)
ODOMETRY_SPEED_BIAS = 0.015  # m/s
ODOMETRY_STEERING_BIAS_DEG = 2.0

# Each ordered pair is a distinct range-bearing measurement at every pose time.
ROBOT_OBSERVATIONS = tuple((i, j) for i in range(len(ROBOT_START_POSES))
                           for j in range(len(ROBOT_START_POSES)) if i != j)
LANDMARKS_XY = np.empty((0, 2))
PRIOR_STD = 0.01
ODOMETRY_STD = 0.05
RANGE_BEARING_COVARIANCE = np.diag([0.1**2, np.deg2rad(3.0)**2])


def bicycle_increment(speed, steering):
    """Integrate one constant-steer step into a body-frame pose increment."""
    distance = speed * TIME_STEP
    yaw = distance * np.tan(steering) / WHEELBASE
    half_yaw = 0.5 * yaw
    chord = distance * np.sinc(half_yaw / np.pi)
    return transform(chord * np.cos(half_yaw), chord * np.sin(half_yaw), yaw)


def reference_and_odometry():
    robot_count = len(ROBOT_START_POSES)
    if len(FORWARD_SPEEDS) != robot_count or len(STEERING_DEG) != robot_count:
        raise ValueError("Set one forward speed and one steering row per robot")
    references = np.empty((robot_count, MOVE_STEPS + 1, 4, 4))
    motions = np.empty((robot_count, MOVE_STEPS, 4, 4))
    for robot, (start, speed, steering_steps) in enumerate(zip(ROBOT_START_POSES, FORWARD_SPEEDS, STEERING_DEG)):
        references[robot, 0] = transform(*start)
        for step, steer_deg in enumerate(steering_steps):
            motion = bicycle_increment(speed, np.deg2rad(steer_deg))
            references[robot, step + 1] = references[robot, step] @ motion
            motions[robot, step] = bicycle_increment(
                speed + ODOMETRY_SPEED_BIAS, np.deg2rad(steer_deg + ODOMETRY_STEERING_BIAS_DEG),
            )
    return references, motions


def make_problem():
    references, motions = reference_and_odometry()
    return Problem(TIMESTAMPS, references, planar_poses(motions).swapaxes(0, 1), ROBOT_START_POSES.copy(),
                   ROBOT_OBSERVATIONS, LANDMARKS_XY, ANCHOR_ROBOT, PRIOR_STD**2 * np.eye(3),
                   ODOMETRY_STD**2 * np.eye(3), RANGE_BEARING_COVARIANCE)


def initial_transforms(problem):
    """Use the same odometry-only initialization in both solvers."""
    poses = [np.array([transform(*pose) for pose in problem.initial_poses])]
    for motions in problem.motions:
        poses.append(poses[-1] @ np.array([transform(*motion) for motion in motions]))
    return np.asarray(poses)
