"""Build local GTSAM graphs with XY copies for robot observations."""

from collections import defaultdict
from dataclasses import dataclass, field

import gtsam
import numpy as np

from example.toy_example.util.geometry import planar_poses, range_bearing, wrap
from example.toy_example.util.problem import initial_transforms
from solver.gtsam_planar import gauss_newton_delta


@dataclass
class RobotGraph:
    pose_keys: set[int]
    consensus_noise: gtsam.noiseModel.Base
    factors: gtsam.NonlinearFactorGraph = field(default_factory=gtsam.NonlinearFactorGraph)
    values: gtsam.Values = field(default_factory=gtsam.Values)
    penalty_indices: dict[int, int] = field(default_factory=dict)
    pending_observations: list[gtsam.NonlinearFactor] = field(default_factory=list)

    def position(self, key):
        if key in self.pose_keys:
            return self.values.atPose2(key).translation()
        return self.values.atPoint2(key)

    def set_consensus_center(self, key, center):
        factor_type = gtsam.PoseTranslationPrior2D if key in self.pose_keys else gtsam.PriorFactorPoint2
        factor = factor_type(key, np.asarray(center), self.consensus_noise)
        if key in self.penalty_indices:
            self.factors.replace(self.penalty_indices[key], factor)
        else:
            self.penalty_indices[key] = self.factors.size()
            self.factors.add(factor)

    def iterate(self):
        self.values = self.values.retract(gauss_newton_delta(self.factors, self.values))


class MultiRobotADMM:
    def __init__(self, robots, rho):
        from _admm_gtsam import ConsensusADMM

        self.robots = robots
        self.consensus = ConsensusADMM(rho)
        self.groups = []

    def add_shared_position(self, key, owner, observers):
        participants = [self.robots[robot] for robot in (owner, *sorted(observers))]
        initial = self.robots[owner].position(key)
        self.consensus.add_group(initial.tolist(), len(participants))
        for robot in participants:
            robot.set_consensus_center(key, initial)
        self.groups.append((key, participants))

    def iterate_internal(self):
        for robot in self.robots.values():
            robot.iterate()

    def iterate_external(self):
        positions = [[robot.position(key).tolist() for robot in participants]
                     for key, participants in self.groups]
        residuals = self.consensus.exchange(positions)
        for group, (key, participants) in enumerate(self.groups):
            for participant, robot in enumerate(participants):
                robot.set_consensus_center(key, self.consensus.center(group, participant))
        # The next local solve can use robot observations after the first exchange.
        for robot in self.robots.values():
            for factor in robot.pending_observations:
                robot.factors.add(factor)
            robot.pending_observations.clear()
        return residuals


def pose_factor(keys, measurement, noise):
    # Keep the shared [dx, dy, dtheta] residual with GTSAM's Pose2 values.
    def residual(_, values, jacobians):
        prediction = values.atPose2(keys[0])
        if len(keys) == 2:
            prediction = prediction.between(values.atPose2(keys[1]))
        error = measurement.between(prediction)
        if jacobians is not None:
            chart = np.eye(3)
            chart[:2, :2] = error.rotation().matrix()
            if len(keys) == 2:
                jacobians[0] = -chart @ prediction.inverse().AdjointMap()
            jacobians[len(keys) - 1] = chart
        return np.array([error.x(), error.y(), error.theta()])

    return gtsam.CustomFactor(noise, keys, residual)


def fixed_landmark_factor(key, landmark, measurement, noise):
    measured_range, measured_bearing = measurement

    def residual(_, values, jacobians):
        dx, dy = values.atPose2(key).transformTo(landmark)
        distance = np.hypot(dx, dy)
        if distance < 1e-9:
            if jacobians is not None:
                jacobians[0] = np.zeros((2, 3))
            return np.zeros(2)
        if jacobians is not None:
            jacobians[0] = np.array([[dy / distance**2, -dx / distance**2, -1],
                                     [-dx / distance, -dy / distance, 0]])
        return np.array([wrap(np.arctan2(dy, dx) - measured_bearing), distance - measured_range])

    return gtsam.CustomFactor(noise, [key], residual)


def build_robot_graph(problem, robot, initial, keys, rho):
    consensus_noise = gtsam.noiseModel.Isotropic.Sigma(2, 1.0 / np.sqrt(rho))
    local = RobotGraph({row[robot] for row in keys}, consensus_noise)
    targets = [target for observer, target in problem.robot_observations if observer == robot and target != robot]
    odom_noise = gtsam.noiseModel.Gaussian.Covariance(problem.odometry_covariance)
    # GTSAM's native bearing-range residual is ordered [bearing, range].
    observation_noise = gtsam.noiseModel.Gaussian.Covariance(problem.range_bearing_covariance[::-1, ::-1].copy())
    if robot == problem.anchor_robot:
        prior_noise = gtsam.noiseModel.Gaussian.Covariance(problem.prior_covariance)
        prior_pose = gtsam.Pose2(*planar_poses(problem.references[robot, 0]))
        local.factors.add(pose_factor([keys[0][robot]], prior_pose, prior_noise))

    for step, row in enumerate(keys):
        local.values.insert(row[robot], gtsam.Pose2(*initial[step, robot]))
        if step:
            motion = gtsam.Pose2(*problem.motions[step - 1, robot])
            local.factors.add(pose_factor([keys[step - 1][robot], row[robot]], motion, odom_noise))

        reference = problem.references[robot, step]
        for target in targets:
            if not local.values.exists(row[target]):
                local.values.insert(row[target], initial[step, target, :2].copy())
            distance, bearing = range_bearing(reference, problem.references[target, step, :2, 3])
            local.pending_observations.append(gtsam.BearingRangeFactor2D(
                row[robot], row[target], gtsam.Rot2(bearing), distance, observation_noise,
            ))

        for landmark in problem.landmarks_xy:
            measurement = range_bearing(reference, landmark)
            local.factors.add(fixed_landmark_factor(row[robot], landmark, measurement, observation_noise))
    return local


def build_graph(problem, *, rho):
    initial = planar_poses(initial_transforms(problem))
    steps, robot_count = initial.shape[:2]
    keys = [[gtsam.symbol("x", step * robot_count + robot) for robot in range(robot_count)]
            for step in range(steps)]
    robots = {robot: build_robot_graph(problem, robot, initial, keys, rho) for robot in range(robot_count)}
    graph = MultiRobotADMM(robots, rho)
    observers = defaultdict(set)
    for observer, target in problem.robot_observations:
        if observer != target:
            observers[target].add(observer)
    for row in keys:
        for target, participants in observers.items():
            graph.add_shared_position(row[target], target, participants)
    return graph, keys
