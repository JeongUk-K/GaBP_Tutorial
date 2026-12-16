"""Planar GTSAM factors and a Gauss–Newton step shared by the examples."""

import gtsam
import numpy as np


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def inverse_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s], [-s, c]])


def compose(pose, motion):
    xy = pose[:2] + inverse_rotation(pose[2]).T @ motion[:2]
    return np.array([*xy, wrap(pose[2] + motion[2])])


def prior_factor(key, measurement, noise):
    measured_rotation = inverse_rotation(measurement[2])
    jacobian = np.eye(3)
    jacobian[:2, :2] = measured_rotation

    def residual(_, values, jacobians):
        difference = values.atVector(key) - measurement
        if jacobians is not None:
            jacobians[0] = jacobian
        return np.array([*(measured_rotation @ difference[:2]), wrap(difference[2])])

    return gtsam.CustomFactor(noise, [key], residual)


def odometry_factor(first_key, second_key, measurement, noise):
    measured_rotation = inverse_rotation(measurement[2])

    def residual(_, values, jacobians):
        first, second = values.atVector(first_key), values.atVector(second_key)
        first_rotation = inverse_rotation(first[2])
        translation = first_rotation @ (second[:2] - first[:2])
        error_xy = measured_rotation @ (translation - measurement[:2])
        error_yaw = wrap(second[2] - first[2] - measurement[2])

        if jacobians is not None:
            first_jacobian, second_jacobian = np.eye(3), np.eye(3)
            second_jacobian[:2, :2] = measured_rotation @ first_rotation
            first_jacobian[:2, :2] = -second_jacobian[:2, :2]
            first_jacobian[:2, 2] = measured_rotation @ np.array([translation[1], -translation[0]])
            first_jacobian[2, 2] = -1.0
            jacobians[0], jacobians[1] = first_jacobian, second_jacobian
        return np.array([*error_xy, error_yaw])

    return gtsam.CustomFactor(noise, [first_key, second_key], residual)


def range_bearing_factor(observer_key, target_key, measurement, covariance, *, landmark_xy=None):
    measured_range, measured_bearing = measurement
    noise = gtsam.noiseModel.Gaussian.Covariance(covariance)
    keys = [observer_key] if target_key is None else [observer_key, target_key]

    def residual(_, values, jacobians):
        observer = values.atVector(observer_key)
        target = landmark_xy if target_key is None else values.atVector(target_key)
        target_xy = target[:2]
        dx, dy = target_xy - observer[:2]
        distance = np.hypot(dx, dy)
        if distance < 1e-9:
            if jacobians is not None:
                jacobians[0] = np.zeros((2, 3))
                if target_key is not None:
                    jacobians[1] = np.zeros((2, target.size))
            return np.zeros(2)

        if jacobians is not None:
            distance_squared = distance**2
            target_jacobian = np.array([
                [dx / distance, dy / distance, 0.0],
                [-dy / distance_squared, dx / distance_squared, 0.0],
            ])
            observer_jacobian = -target_jacobian
            observer_jacobian[1, 2] = -1.0
            jacobians[0] = observer_jacobian
            if target_key is not None:
                jacobians[1] = target_jacobian[:, :target.size]
        bearing_error = wrap(np.arctan2(dy, dx) - observer[2] - measured_bearing)
        return np.array([distance - measured_range, bearing_error])

    return gtsam.CustomFactor(noise, keys, residual)


def gauss_newton_delta(graph, values):
    linear_graph = graph.linearize(values)
    try:
        delta = linear_graph.optimize()
    except RuntimeError as error:
        if "Indeterminate linear system" not in str(error):
            raise
    else:
        if np.isfinite(delta.norm()):
            return delta

    # A window without enough reference observations may have unconstrained directions.
    keys = linear_graph.keyVector()
    jacobian, rhs = linear_graph.jacobian(gtsam.Ordering(keys))
    step = np.linalg.lstsq(jacobian, rhs, rcond=None)[0]
    delta = gtsam.VectorValues()
    dimensions = values.dims()
    offset = 0
    for key in keys:
        end = offset + dimensions[key]
        delta.insert(key, step[offset:end])
        offset = end
    return delta
