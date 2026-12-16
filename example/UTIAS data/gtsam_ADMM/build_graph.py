"""Build the full UTIAS graph as one local GTSAM graph per robot."""

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import sys

import gtsam
import numpy as np

SCRIPT = Path(__file__).resolve()
sys.path[:0] = [str(SCRIPT.parents[1]), str(SCRIPT.parents[3])]
from solver.gtsam_planar import (
    compose, gauss_newton_delta, odometry_factor, prior_factor, range_bearing_factor,
)
from util.utias_data import (
    ROBOT_IDS, Observation, checked_covariance, initial_pose, integrate_odometry, load_dataset, planar_pose,
)


def pose_key(robot_id, step):
    return gtsam.symbol("x", step * len(ROBOT_IDS) + robot_id - 1)


@dataclass
class RobotGraph:
    factors: gtsam.NonlinearFactorGraph = field(default_factory=gtsam.NonlinearFactorGraph)
    measurement_factors: gtsam.NonlinearFactorGraph = field(default_factory=gtsam.NonlinearFactorGraph)
    values: gtsam.Values = field(default_factory=gtsam.Values)
    consensus_factors: list[gtsam.CustomFactor] = field(default_factory=list)
    centers: dict[int, np.ndarray] = field(default_factory=dict)

    def add_pose_factor(self, factory, keys, measurement, covariance):
        noise = gtsam.noiseModel.Gaussian.Covariance(covariance)
        factor = factory(*keys, measurement, noise)
        self.factors.add(factor)
        self.measurement_factors.add(factor)

    def add_observation(self, observer, target, measurement, covariance, *, landmark_xy):
        factor = range_bearing_factor(observer, target, measurement, covariance, landmark_xy=landmark_xy)
        self.factors.add(factor)
        self.measurement_factors.add(factor)

    def add_consensus_penalty(self, key, noise):
        value = self.values.atVector(key)
        center = value[:2].copy()
        jacobian = np.eye(2, value.size)

        def residual(_, values, jacobians):
            if jacobians is not None:
                jacobians[0] = jacobian
            return values.atVector(key)[:2] - center

        factor = gtsam.CustomFactor(noise, [key], residual)
        self.factors.add(factor)
        self.consensus_factors.append(factor)
        self.centers[key] = center
        return center

    def cost(self):
        return self.factors.error(self.values), sum(factor.error(self.values) for factor in self.consensus_factors)

    def iterate(self):
        self.values = self.values.retract(gauss_newton_delta(self.factors, self.values))


class MultiRobotADMM:
    def __init__(self, robot_ids, rho):
        from _admm_gtsam import ConsensusADMM

        self.consensus = ConsensusADMM(rho)
        self.rho = rho
        self.robots = {robot_id: RobotGraph() for robot_id in robot_ids}
        self.groups = []

    def add_shared_position(self, key, owner, observers, *, marginals=None):
        local = self.robots[owner]
        robot_ids = (owner, *sorted(observers))
        initial_position = local.values.atVector(key)[:2].tolist()
        if marginals is None:
            self.consensus.add_group(initial_position, len(robot_ids))
            noise = gtsam.noiseModel.Isotropic.Sigma(2, 1.0 / np.sqrt(self.rho))
            noises = [noise] * len(robot_ids)
        else:
            weights = []
            for robot_id in robot_ids:
                covariance = marginals[robot_id].marginalCovariance(key)[:2, :2]
                weight = self.rho * np.linalg.solve(covariance, np.eye(2))
                weights.append(0.5 * (weight + weight.T))
            noises = [gtsam.noiseModel.Gaussian.Information(weight) for weight in weights]
            self.consensus.add_weighted_group(initial_position, weights)
        participants = [(self.robots[robot_id], self.robots[robot_id].add_consensus_penalty(key, noise))
                        for robot_id, noise in zip(robot_ids, noises)]
        self.groups.append((key, participants))

    def iterate_internal(self):
        for local in self.robots.values():
            local.iterate()

    def iterate_external(self):
        positions = [[robot.values.atVector(key)[:2].tolist() for robot, _ in participants]
                     for key, participants in self.groups]
        residuals = self.consensus.exchange(positions)
        for group, (_, participants) in enumerate(self.groups):
            for participant, (_, center) in enumerate(participants):
                center[:] = self.consensus.center(group, participant)
        return residuals


class GraphBuilder(MultiRobotADMM):
    def __init__(self, data, rho, robot_prior_covariance, odometry_covariance, covariance_weights=False):
        super().__init__(data.robots, rho)
        self.data = data
        self.robot_prior_covariance = robot_prior_covariance
        self.odometry_covariance = odometry_covariance
        self.covariance_weights = covariance_weights
        self.last_step = -1
        self._pending_robot_observations: list[tuple[int, Observation]] = []

    def read_pose(self, robot_id, step):
        return self.robots[robot_id].values.atVector(pose_key(robot_id, step))

    def add_step(self):
        step = self.last_step + 1
        timestamps = self.data.timestamps
        timestamp = timestamps[step]
        for robot_id, measurements in self.data.robots.items():
            local = self.robots[robot_id]
            key = pose_key(robot_id, step)
            if step == 0:
                pose = planar_pose(initial_pose(measurements, timestamp))
                local.add_pose_factor(prior_factor, (key,), pose, self.robot_prior_covariance)
            else:
                motion = planar_pose(integrate_odometry(measurements.odometry, timestamps[step - 1], timestamp))
                pose = compose(self.read_pose(robot_id, step - 1), motion)
                local.add_pose_factor(odometry_factor, (pose_key(robot_id, step - 1), key),
                                      motion, self.odometry_covariance)
            local.values.insert(key, pose)

        for observation in self.data.observations[step]:
            if observation.subject in self.robots:
                self._pending_robot_observations.append((step, observation))
                continue
            local = self.robots[observation.robot_id]
            observer_key = pose_key(observation.robot_id, step)
            local.add_observation(observer_key, None, observation.measurement, observation.covariance,
                                  landmark_xy=self.data.landmarks[observation.subject])
        self.last_step = step

    def iterate_external(self):
        copies = defaultdict(set)
        for step, observation in self._pending_robot_observations:
            observer, owner = observation.robot_id, observation.subject
            local = self.robots[observer]
            target_key = pose_key(owner, step)
            if not local.values.exists(target_key):
                local.values.insert(target_key, self.read_pose(owner, step)[:2].copy())
                copies[owner, step].add(observer)
            local.add_observation(pose_key(observer, step), target_key, observation.measurement,
                                  observation.covariance, landmark_xy=None)
        marginals = None
        if self.covariance_weights and copies:
            participants = {robot_id for (owner, _), observers in copies.items() for robot_id in (owner, *observers)}
            # Compute weights at registration from local evidence only, before adding consensus penalties.
            marginals = {
                robot_id: gtsam.Marginals(robot.measurement_factors, robot.values)
                for robot_id, robot in self.robots.items() if robot_id in participants
            }
        for (owner, step), observers in copies.items():
            self.add_shared_position(pose_key(owner, step), owner, observers, marginals=marginals)
        self._pending_robot_observations.clear()
        return super().iterate_external()


def build_full_graph(*, rho, robot_prior_covariance, odometry_covariance, covariance_weights=False, **dataset_parameters):
    robot_prior_covariance = checked_covariance(robot_prior_covariance, 3, "robot_prior_covariance")
    odometry_covariance = checked_covariance(odometry_covariance, 3, "odometry_covariance")
    builder = GraphBuilder(
        load_dataset(**dataset_parameters), rho, robot_prior_covariance, odometry_covariance, covariance_weights,
    )
    for _ in builder.data.timestamps:
        builder.add_step()
    return builder
