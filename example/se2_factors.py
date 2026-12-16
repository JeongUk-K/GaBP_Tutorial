"""Analytic SE(2) factors shared by the my_gbp_cpp examples."""

import numpy as np

from solver.GaBP_solver.manifold import SE2


SE2_MANIFOLD = SE2()
PLANAR_INDICES = [0, 1, 3]


# 기존 4×4 평면 변환에서 SE(2) 행렬을 꺼낸다.
def to_se2(pose):
    return pose[np.ix_(PLANAR_INDICES, PLANAR_INDICES)]


def quarter_turn(xy):
    return np.array([-xy[1], xy[0]])


# 측정 좌표계에서 위치 차이와 주각 범위의 yaw 차이를 구한다.
def pose_residual(states, measurement):
    prediction = states[0]
    if len(states) == 2:
        prediction = SE2_MANIFOLD.inverse(prediction) @ states[1]
    error = SE2_MANIFOLD.inverse(measurement) @ prediction
    return np.array([*error[:2, 2], np.arctan2(error[1, 0], error[0, 0])])


# prior와 odometry 잔차를 각 자세의 오른쪽 접공간 증분으로 미분한다.
def pose_jacobian(states, measurement):
    measured_inverse_rotation = measurement[:2, :2].T
    if len(states) == 1:
        jacobian = np.eye(3)
        jacobian[:2, :2] = measured_inverse_rotation @ states[0][:2, :2]
        return jacobian

    first, second = states
    inverse_rotation = first[:2, :2].T
    translation = inverse_rotation @ (second[:2, 2] - first[:2, 2])
    jacobian = np.zeros((3, 6))
    jacobian[:2, :2] = -measured_inverse_rotation
    jacobian[:2, 2] = -measured_inverse_rotation @ quarter_turn(translation)
    jacobian[:2, 3:5] = measured_inverse_rotation @ inverse_rotation @ second[:2, :2]
    jacobian[2, [2, 5]] = [-1.0, 1.0]
    return jacobian


def observation_geometry(states, landmark_xy):
    observer = states[0]
    inverse_rotation = observer[:2, :2].T
    target_xy = states[1][:2, 2] if landmark_xy is None else landmark_xy
    return inverse_rotation @ (target_xy - observer[:2, 2]), inverse_rotation


# 다른 로봇의 위치 또는 고정 랜드마크 좌표에서 거리·방위각 잔차를 구한다.
def range_bearing_residual(states, measurement, landmark_xy=None):
    local, _ = observation_geometry(states, landmark_xy)
    distance = np.linalg.norm(local)
    if distance < 1e-9:
        return np.zeros(2)
    angle_error = np.arctan2(local[1], local[0]) - measurement[1]
    return np.array([distance - measurement[0],
                     np.arctan2(np.sin(angle_error), np.cos(angle_error))])


# 관측자 자세를 미분하고, 대상이 로봇일 때 대상 자세의 위치 항도 미분한다.
def range_bearing_jacobian(states, _measurement, landmark_xy=None):
    local, inverse_rotation = observation_geometry(states, landmark_xy)
    distance = np.linalg.norm(local)
    if distance < 1e-9:
        return np.zeros((2, 3 * len(states)))
    measurement_jacobian = np.array([local / distance, quarter_turn(local) / distance**2])
    jacobian = np.zeros((2, 3 * len(states)))
    jacobian[:, :2] = -measurement_jacobian
    jacobian[:, 2] = -measurement_jacobian @ quarter_turn(local)
    if landmark_xy is None:
        jacobian[:, 3:5] = measurement_jacobian @ inverse_rotation @ states[1][:2, :2]
    return jacobian
