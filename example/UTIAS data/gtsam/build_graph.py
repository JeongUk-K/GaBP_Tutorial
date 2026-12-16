"""Build the UTIAS batch graph with all robot poses and observations."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import gtsam
import numpy as np

SCRIPT = Path(__file__).resolve()
sys.path[:0] = [str(SCRIPT.parents[1]), str(SCRIPT.parents[3])]
from solver.gtsam_planar import compose, odometry_factor, prior_factor, range_bearing_factor
from util.utias_data import (
    ROBOT_IDS, UTIASData, checked_covariance, initial_pose, integrate_odometry,
    load_dataset, planar_pose,
)


def pose_key(robot_id, step):
    return gtsam.symbol("x", step * len(ROBOT_IDS) + robot_id - 1)


@dataclass
class GraphResult:
    graph: gtsam.NonlinearFactorGraph
    values: gtsam.Values
    timestamps: np.ndarray
    robot_states: dict[int, list[np.ndarray]]
    landmarks: dict[int, np.ndarray]
    observation_counts: dict[int, tuple[int, int]]


@dataclass
class GraphBuilder:
    result: GraphResult
    data: UTIASData
    robot_prior_noise: gtsam.noiseModel.Gaussian
    odometry_noise: gtsam.noiseModel.Gaussian

    def add_step(self, step):
        result = self.result
        odometry = gtsam.NonlinearFactorGraph()
        timestamp = result.timestamps[step]
        for robot_id, robot in self.data.robots.items():
            key = pose_key(robot_id, step)
            states = result.robot_states[robot_id]
            if step == 0:
                pose = planar_pose(initial_pose(robot, timestamp))
                result.graph.add(prior_factor(key, pose, self.robot_prior_noise))
            else:
                motion = planar_pose(integrate_odometry(robot.odometry, result.timestamps[step - 1], timestamp))
                pose = compose(states[-1], motion)
                odometry.add(odometry_factor(pose_key(robot_id, step - 1), key, motion, self.odometry_noise))
            states.append(pose)
            result.values.insert(key, pose)

        for observation in self.data.observations[step]:
            subject = observation.subject
            target_key = pose_key(subject, step) if subject in result.robot_states else None
            landmark_xy = result.landmarks[subject] if target_key is None else None
            result.graph.add(range_bearing_factor(
                pose_key(observation.robot_id, step), target_key, observation.measurement, observation.covariance,
                landmark_xy=landmark_xy,
            ))
        result.graph.push_back(odometry)

    def store_estimate(self, values):
        self.result.values = gtsam.Values(values)
        for robot_id, states in self.result.robot_states.items():
            for step in range(len(states)):
                states[step] = values.atVector(pose_key(robot_id, step))


def build_full_graph(dataset_dir, *, start_time, duration, odom_dt, landmark_dt,
                  robot_prior_covariance, odometry_covariance,
                  robot_measurement_covariance, landmark_measurement_covariance):
    """Prepare the MRCLAM measurements and a fixed landmark map."""
    robot_prior_noise = gtsam.noiseModel.Gaussian.Covariance(
        checked_covariance(robot_prior_covariance, 3, "robot_prior_covariance")
    )
    odometry_noise = gtsam.noiseModel.Gaussian.Covariance(
        checked_covariance(odometry_covariance, 3, "odometry_covariance")
    )
    data = load_dataset(
        dataset_dir, start_time=start_time, duration=duration, odom_dt=odom_dt, landmark_dt=landmark_dt,
        robot_measurement_covariance=robot_measurement_covariance,
        landmark_measurement_covariance=landmark_measurement_covariance,
    )
    result = GraphResult(
        gtsam.NonlinearFactorGraph(), gtsam.Values(), data.timestamps,
        {robot_id: [] for robot_id in data.robots}, data.landmarks, data.observation_counts,
    )
    builder = GraphBuilder(result, data, robot_prior_noise, odometry_noise)
    for step in range(len(result.timestamps)):
        builder.add_step(step)
    return builder
