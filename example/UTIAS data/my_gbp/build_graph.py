"""MRCLAM 데이터로 my_gbp_cpp의 SE(2) 팩터 그래프를 구성한다."""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR.parent), str(SCRIPT_DIR.parents[2])]

from example.se2_factors import (
    SE2_MANIFOLD, pose_jacobian, pose_residual, range_bearing_jacobian, range_bearing_residual, to_se2,
)
from solver.my_gbp_cpp import FactorGraph, VariableNode
from utias_data import UTIASData, checked_covariance, initial_pose, integrate_odometry, load_dataset, planar_pose


@dataclass
class GraphResult:
    graph: FactorGraph
    timestamps: np.ndarray
    robot_states: dict[int, list[VariableNode | np.ndarray]]
    landmarks: dict[int, np.ndarray]
    observation_counts: dict[int, tuple[int, int]]


@dataclass
class GraphBuilder:
    result: GraphResult
    data: UTIASData
    robot_prior_covariance: np.ndarray
    odometry_covariance: np.ndarray
    weak_prior_std: float
    initial_state_covariance: np.ndarray | None = None
    first_step: int = 0

    def add_step(self, step, *, first_step=0):
        """윈도우를 이동한 뒤 현재 시각의 자세 변수와 팩터를 등록한다."""
        self._prune(first_step)
        motions = self._add_pose_variables(step)
        self._add_pose_factors(step, motions)
        self._add_observation_factors(step)

    def add_all_steps(self):
        """전체 구간의 자세 변수와 팩터를 등록한다."""
        for step in range(len(self.result.timestamps)):
            self.add_step(step)

    def _prune(self, first_step):
        """제거할 자세의 최종 추정치는 전체 궤적 평가를 위해 보관한다."""
        if first_step <= self.first_step:
            return
        for states in self.result.robot_states.values():
            for step in range(self.first_step, first_step):
                states[step] = states[step].mean
        self.result.graph.prune_before(first_step * len(self.data.robots))
        self.first_step = first_step

    def _pose(self, robot_id, step):
        state = self.result.robot_states[robot_id][step]
        return state if step < self.first_step else state.mean

    def read_pose(self, robot_id, step):
        """활성 변수와 보관한 자세를 공통 출력 형식인 (x, y, yaw)로 반환한다."""
        return planar_pose(self._pose(robot_id, step))

    def _add_pose_variables(self, step):
        """첫 자세는 보간한 GT, 이후 자세는 직전 추정과 오도메트리로 초기화한다."""
        result = self.result
        timestamp = result.timestamps[step]
        motions = {}
        for robot_id, robot in self.data.robots.items():
            if step == 0:
                pose = to_se2(initial_pose(robot, timestamp))
            else:
                motion = to_se2(integrate_odometry(robot.odometry, result.timestamps[step - 1], timestamp))
                motions[robot_id] = motion
                pose = self._pose(robot_id, step - 1) @ motion
            node = result.graph.add_variable(
                3, prior_mean=pose, weak_std=self.weak_prior_std, manifold=SE2_MANIFOLD,
                initial_cov=self.initial_state_covariance,
            )
            result.robot_states[robot_id].append(node)
        return motions

    def _add_pose_factors(self, step, motions):
        """로봇별 첫 자세 prior와 윈도우 안의 오도메트리 팩터를 연결한다."""
        graph = self.result.graph
        zero = np.zeros(3)
        for robot_id, states in self.result.robot_states.items():
            if step == 0:
                graph.add_factor([states[0]], pose_residual, zero, self.robot_prior_covariance,
                                 jac_fn=pose_jacobian, args=(states[0].mean,))
            elif step > self.first_step:
                graph.add_factor([states[step - 1], states[step]], pose_residual, zero, self.odometry_covariance,
                                 jac_fn=pose_jacobian, args=(motions[robot_id],))

    def _add_observation_factors(self, step):
        """로봇 간 관측은 두 자세에, 고정 랜드마크 관측은 관측자 자세에 연결한다."""
        result = self.result
        zero = np.zeros(2)
        for observation in self.data.observations[step]:
            subject = observation.subject
            variables = [result.robot_states[observation.robot_id][step]]
            landmark_xy = None
            if subject in result.robot_states:
                variables.append(result.robot_states[subject][step])
            else:
                landmark_xy = result.landmarks[subject]
            result.graph.add_factor(variables, range_bearing_residual, zero, observation.covariance,
                                    jac_fn=range_bearing_jacobian, args=(observation.measurement, landmark_xy))


def prepare_graph(dataset_dir, *, start_time, duration, odom_dt, landmark_dt,
                  robot_prior_covariance, odometry_covariance, robot_measurement_covariance,
                  landmark_measurement_covariance, eta_damping, weak_prior_std,
                  initial_state_covariance=None):
    """공통 데이터와 공분산으로 빈 팩터 그래프를 초기화한다."""
    robot_prior_covariance = checked_covariance(robot_prior_covariance, 3, "robot_prior_covariance")
    odometry_covariance = checked_covariance(odometry_covariance, 3, "odometry_covariance")
    if not np.isfinite(weak_prior_std) or weak_prior_std <= 0:
        raise ValueError("weak_prior_std must be finite and positive")
    if not 0 <= eta_damping < 1:
        raise ValueError("eta_damping must be in [0, 1)")
    data = load_dataset(
        dataset_dir, start_time=start_time, duration=duration, odom_dt=odom_dt, landmark_dt=landmark_dt,
        robot_measurement_covariance=robot_measurement_covariance,
        landmark_measurement_covariance=landmark_measurement_covariance,
    )
    graph = FactorGraph(eta_damping=eta_damping)
    result = GraphResult(graph, data.timestamps, {robot_id: [] for robot_id in data.robots},
                         data.landmarks, data.observation_counts)
    return GraphBuilder(result, data, robot_prior_covariance, odometry_covariance,
                        weak_prior_std, initial_state_covariance)
