from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Problem:
    timestamps: np.ndarray
    references: np.ndarray
    motions: np.ndarray
    initial_poses: np.ndarray
    robot_observations: tuple
    landmarks_xy: np.ndarray
    anchor_robot: int
    prior_covariance: np.ndarray
    odometry_covariance: np.ndarray
    range_bearing_covariance: np.ndarray


# 평면 자세를 4×4 변환 행렬로 만든다.
def transform(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([
        [c, -s, 0.0, x],
        [s, c, 0.0, y],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


# 세계 XY 좌표로 관측자 기준의 거리와 방위각을 계산한다.
def range_bearing(observer, target_xy):
    local = observer[:2, :2].T @ (target_xy - observer[:2, 3])
    return np.array([np.linalg.norm(local), np.arctan2(local[1], local[0])])


# 기준 궤적 생성
def reference_poses(timestamps, start_poses, forward_speeds, turn_rates):
    references = []
    for (x, y, yaw), speed, turn_rate in zip(start_poses, forward_speeds, turn_rates):
        half_turn = 0.5 * turn_rate * timestamps
        distance = speed * timestamps * np.sinc(half_turn / np.pi)
        references.append([
            transform(px, py, heading)
            for px, py, heading in zip(
                x + distance * np.cos(yaw + half_turn),
                y + distance * np.sin(yaw + half_turn),
                yaw + 2.0 * half_turn,
            )
        ])
    return np.array(references)


# 기준 궤적의 연속 자세에서 편향이 있는 odom 생성
def odometry_motions(references, time_step, bias_per_second):
    bias = transform(*(time_step * bias_per_second))
    return np.linalg.inv(references[:, :-1]) @ references[:, 1:] @ bias


def planar_poses(transforms):
    yaw = np.arctan2(transforms[..., 1, 0], transforms[..., 0, 0])
    return np.concatenate((transforms[..., :2, -1], yaw[..., None]), axis=-1)
