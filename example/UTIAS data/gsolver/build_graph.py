"""UTIAS 데이터로 GBP 팩터 그래프를 시각별로 구성한다.

변수 노드 하나는 한 시각에서 한 로봇의 자세와 속도를 나타낸다.
초기 자세 사전 제약과 고정 랜드마크 관측은 자세 노드 하나에 연결된다.
오도메트리는 같은 로봇의 연속 자세 두 개를 연결하고,
로봇 간 관측은 같은 시각의 서로 다른 로봇 자세 두 개를 연결한다.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import gabp
import gsolver

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utias_data import (
    ROBOT_IDS, Observation, RobotData, checked_covariance, initial_pose,
    integrate_odometry, load_dataset,
)



@dataclass
class GraphResult:
    graph: gabp.MultiRobotGraph
    timestamps: np.ndarray
    robot_states: dict[int, list[gsolver.SE3PoseVel]]
    landmarks: dict[int, np.ndarray]
    observation_counts: dict[int, tuple[int, int]]


@dataclass
class GraphBuilder:
    result: GraphResult
    robots: dict[int, RobotData]
    observations: list[list[Observation]]
    state_covariance: np.ndarray
    robot_prior_covariance: np.ndarray
    odometry_covariance: np.ndarray

    def add_step(self, step, *, connect_odometry=True):
        """현재 시각의 변수 노드를 등록한 뒤 팩터를 연결한다."""
        motions = self._add_pose_variables(step)
        self._add_pose_factors(step, motions, connect_odometry=connect_odometry)
        self._add_observation_factors(step)

    def add_all_steps(self):
        """전체 구간의 변수와 팩터를 순서대로 등록한다."""
        for step in range(len(self.result.timestamps)):
            self.add_step(step)

    def _add_pose_variables(self, step):
        """로봇마다 자세·속도 노드를 추가하고 적분한 오도메트리를 반환한다."""
        result = self.result
        timestamp = result.timestamps[step]
        motions = {}
        for robot_id, data in self.robots.items():
            states = result.robot_states[robot_id]
            # 첫 자세는 보간한 GT로 시작하고, 이후에는 직전 추정값에 오도메트리를 합성한다.
            if step == 0:
                pose = initial_pose(data, timestamp)
            else:
                motion = integrate_odometry(data.odometry, result.timestamps[step - 1], timestamp)
                motions[robot_id] = motion
                pose = states[-1].mu.pose @ motion

            sample = np.searchsorted(data.odometry[:, 0], timestamp, side="right") - 1
            speed, turn_rate = data.odometry[sample, 1:]
            velocity = np.array([speed, 0.0, 0.0, 0.0, 0.0, turn_rate])
            node = make_state(f"r{robot_id}_{step}", timestamp, pose, velocity, self.state_covariance)
            result.graph.add_pose(ROBOT_IDS.index(robot_id), timestamp, node)
            states.append(node)
        return motions

    def _add_pose_factors(self, step, motions, *, connect_odometry):
        """첫 자세에 사전 제약을 걸고, 윈도 안의 연속 자세를 오도메트리로 연결한다."""
        result = self.result
        for robot_id, states in result.robot_states.items():
            owner = ROBOT_IDS.index(robot_id)
            current = states[step]
            if step == 0:
                prior = gsolver.SE3PoseVelPrior(
                    f"prior_r{robot_id}", current.mu.pose, self.robot_prior_covariance,
                )
                result.graph.add_factor(owner, prior, current)
            elif connect_odometry:
                odometry = gsolver.SE3PoseVelPoseVel(
                    f"odom_r{robot_id}_{step}", motions[robot_id], self.odometry_covariance,
                )
                result.graph.add_factor(owner, odometry, states[step - 1], current)

    def _add_observation_factors(self, step):
        """관측 대상이 로봇인지 랜드마크인지에 따라 팩터의 연결점을 정한다."""
        result = self.result
        for observation in self.observations[step]:
            robot_id, subject = observation.robot_id, observation.subject
            owner = ROBOT_IDS.index(robot_id)
            observer = result.robot_states[robot_id][step]
            factor_id = f"rb_r{robot_id}_{observation.row}"
            if subject in result.robot_states:
                target = result.robot_states[subject][step]
                factor = gabp.RangeBearingFactor(factor_id, observation.measurement, observation.covariance)
                result.graph.add_factor(owner, factor, observer, target)
            else:
                # 알려진 랜드마크 좌표는 팩터의 상수로 넘긴다.
                factor = gabp.LandmarkRangeBearingFactor(
                    factor_id, result.landmarks[subject], observation.measurement, observation.covariance,
                )
                result.graph.add_factor(owner, factor, observer)


def make_state(node_id, timestamp, pose, velocity, covariance):
    state = gsolver.SE3PoseVelValue()
    state.pose = pose
    state.vel = velocity
    return gsolver.SE3PoseVel(node_id, state, covariance, timestamp)


def se3_pose_covariances(pose_covariances, out_of_plane_pose_std):
    # 평면 (x, y, yaw) 공분산을 접공간 순서 [tx, ty, tz, rx, ry, rz]에 배치한다.
    planar = np.ix_([0, 1, 5], [0, 1, 5])
    graph_covariances = {}
    for name, covariance in pose_covariances.items():
        full_covariance = out_of_plane_pose_std**2 * np.eye(6)
        full_covariance[planar] = covariance
        graph_covariances[name] = full_covariance
    return graph_covariances


def prepare_graph(dataset_dir, *, start_time, duration, odom_dt, landmark_dt,
                  state_covariance, robot_prior_covariance, odometry_covariance,
                  robot_measurement_covariance, landmark_measurement_covariance):
    """MRCLAM 데이터를 읽고 시각별로 그래프를 구성할 빌더를 준비한다."""
    state_covariance = checked_covariance(state_covariance, 12, "state_covariance")
    robot_prior_covariance = checked_covariance(robot_prior_covariance, 6, "robot_prior_covariance")
    odometry_covariance = checked_covariance(odometry_covariance, 6, "odometry_covariance")

    data = load_dataset(
        dataset_dir, start_time=start_time, duration=duration, odom_dt=odom_dt, landmark_dt=landmark_dt,
        robot_measurement_covariance=robot_measurement_covariance,
        landmark_measurement_covariance=landmark_measurement_covariance,
    )
    graph = gabp.MultiRobotGraph(len(ROBOT_IDS))
    result = GraphResult(
        graph, data.timestamps, {robot_id: [] for robot_id in data.robots}, data.landmarks, data.observation_counts,
    )
    return GraphBuilder(
        result, data.robots, data.observations, state_covariance, robot_prior_covariance, odometry_covariance,
    )


def build_graph(dataset_dir, **parameters):
    """배치 실행에 사용할 전체 로봇 변수 노드와 팩터를 구성한다."""
    builder = prepare_graph(dataset_dir, **parameters)
    builder.add_all_steps()
    return builder.result
