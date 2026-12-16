"""Build the UTIAS SE(2) factors in a single graph or one graph per robot."""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR.parent), str(SCRIPT_DIR.parents[2])]

from example.se2_factors import SE2_MANIFOLD, to_se2
from solver.GaBP_solver import FactorGraph, MultiRobotGraph_my_gbp, VariableNode
from util.utias_data import UTIASData, checked_covariance, initial_pose, integrate_odometry, load_dataset, planar_pose


@dataclass
class GraphResult:
    graph: FactorGraph | MultiRobotGraph_my_gbp
    robot_graphs: dict[int, FactorGraph]
    timestamps: np.ndarray
    robot_states: dict[int, list[VariableNode]]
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
    measurement_loss: str | None = None
    mahalanobis_threshold: float = 2.0

    def add_step(self, step):
        motions = self._add_pose_variables(step)
        self._add_pose_factors(step, motions)
        self._add_observation_factors(step)

    def add_all_steps(self):
        """전체 구간의 자세 변수와 팩터를 등록한다."""
        for step in range(len(self.result.timestamps)):
            self.add_step(step)

    def read_pose(self, robot_id, step):
        return planar_pose(self.result.robot_states[robot_id][step].mean)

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
                pose = result.robot_states[robot_id][-1].mean @ motion
            node = result.robot_graphs[robot_id].add_variable(
                3, prior_mean=pose, weak_std=self.weak_prior_std, manifold=SE2_MANIFOLD,
                initial_cov=self.initial_state_covariance,
            )
            result.robot_states[robot_id].append(node)
        return motions

    def _add_pose_factors(self, step, motions):
        """로봇별 첫 자세 prior와 연속 자세 사이의 오도메트리를 연결한다."""
        for robot_id, states in self.result.robot_states.items():
            graph = self.result.robot_graphs[robot_id]
            if step == 0:
                graph.add_pose_prior(states[0], states[0].mean, self.robot_prior_covariance)
            else:
                graph.add_odometry(states[step - 1], states[step], motions[robot_id], self.odometry_covariance)

    def _add_observation_factors(self, step):
        """로봇 간 관측은 두 자세에, 고정 랜드마크 관측은 관측자 자세에 연결한다."""
        result = self.result
        for observation in self.data.observations[step]:
            subject = observation.subject
            observer = result.robot_states[observation.robot_id][step]
            if subject in result.robot_states:
                target = result.robot_states[subject][step]
                result.graph.add_robot_observation(
                    observer, target, observation.measurement, observation.covariance,
                    loss=self.measurement_loss, mahalanobis_threshold=self.mahalanobis_threshold,
                )
            else:
                result.robot_graphs[observation.robot_id].add_landmark_observation(
                    observer, result.landmarks[subject], observation.measurement, observation.covariance,
                    loss=self.measurement_loss, mahalanobis_threshold=self.mahalanobis_threshold,
                )


def prepare_graph(dataset_dir, *, start_time, duration, odom_dt, landmark_dt,
                  robot_prior_covariance, odometry_covariance, robot_measurement_covariance,
                  landmark_measurement_covariance, eta_damping, weak_prior_std,
                  initial_state_covariance=None, separate_robots=True,
                  measurement_loss=None, mahalanobis_threshold=2.0):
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
    if separate_robots:
        graph = MultiRobotGraph_my_gbp(len(data.robots), eta_damping=eta_damping)
        robot_graphs = dict(zip(data.robots, graph.graphs))
    else:
        graph = FactorGraph(eta_damping=eta_damping)
        robot_graphs = dict.fromkeys(data.robots, graph)
    result = GraphResult(graph, robot_graphs, data.timestamps, {robot_id: [] for robot_id in data.robots},
                         data.landmarks, data.observation_counts)
    return GraphBuilder(result, data, robot_prior_covariance, odometry_covariance,
                        weak_prior_std, initial_state_covariance, measurement_loss, mahalanobis_threshold)
