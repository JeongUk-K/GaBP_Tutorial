from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import gabp
import gsolver

if __package__:
    from .multirobot_example import make_state, odometry_motions, range_bearing, reference_poses, transform
else:
    from multirobot_example import make_state, odometry_motions, range_bearing, reference_poses, transform


# 예제 설정
TOTAL_TIME = 20.0
TIME_STEP = 1.0
WINDOW_SIZE = 5  # 로봇마다 윈도우에 유지할 자세의 시각 개수.
MESSAGE_PASSES_PER_WINDOW = 5

GIF_PATH = Path(__file__).with_name("multirobot_sliding_window.gif")
GIF_FPS = 10
ELLIPSE_CONFIDENCE = 0.95

ROBOT_START_POSES = np.array([
    (0.0, 0.0, 0.10),
    (0.9, 3.1, 0.05),
    (5.4, 1.5, 2.45),
])
FORWARD_SPEEDS = (0.23, 0.20, 0.14)
TURN_RATES = (0.015, -0.020, 0.027)
INITIAL_OFFSETS = np.array([
    (0.12, -0.08, 0.06),
    (-0.14, 0.16, -0.08),
    (0.10, 0.12, 0.05),
])
ODOMETRY_BIAS_PER_SECOND = np.array([0.018, -0.005, np.deg2rad(0.8)])

ROBOT_OBSERVATIONS = ((0, 1), (1, 2), (2, 0))
LANDMARKS_XY = np.array([(-0.35, 4.4), (6.0, 4.5)])
ANCHOR_ROBOT = 0

STATE_COVARIANCE = 0.1 * np.eye(12)
PRIOR_COVARIANCE = 0.01**2 * np.eye(6)
ODOMETRY_COVARIANCE = 0.05**2 * np.eye(6)
RANGE_BEARING_COVARIANCE = np.diag([0.1**2, np.deg2rad(3.0)**2])


# ---------------------------- 문제 ----------------------


# measurement factor 연결
def add_observations(graph, step, states, references):
    # robot-robot
    for observer, target in ROBOT_OBSERVATIONS:
        factor = gabp.RangeBearingFactor(
            f"r{observer}_sees_r{target}_{step}",
            range_bearing(references[observer], references[target, :2, 3]),
            RANGE_BEARING_COVARIANCE,
        )
        graph.add_factor(observer, factor, states[observer], states[target])

    # robot-landmark (고정 XY 좌표 사용)
    for robot, state in enumerate(states):
        for index, landmark_xy in enumerate(LANDMARKS_XY):
            factor = gabp.LandmarkRangeBearingFactor(
                f"r{robot}_sees_landmark{index}_{step}",
                landmark_xy,
                range_bearing(references[robot], landmark_xy),
                RANGE_BEARING_COVARIANCE,
            )
            graph.add_factor(robot, factor, state)


# history 프레임
@dataclass(frozen=True)
class Frame:
    timestamps: tuple
    message_pass: int
    poses: np.ndarray
    xy_covariances: np.ndarray
    ground_truth: np.ndarray


# 윈도우의 자세와 XY 공분산을 history 프레임에 저장
def capture_frame(window, message_pass, ground_truth):
    poses = np.array([[state.mu.pose for state in states] for _, states in window])
    local_covariances = np.array([[state.sigma[:3, :3] for state in states] for _, states in window])
    # 위치 공분산을 local frame에서 world XY로 변환
    rotation_xy = poses[..., :2, :3]
    xy_covariances = rotation_xy @ local_covariances @ rotation_xy.swapaxes(-1, -2)
    return Frame(
        tuple(timestamp for timestamp, _ in window),
        message_pass,
        poses,
        xy_covariances,
        ground_truth,
    )


# sliding window solver
def simulate():
    timestamps = np.arange(0.0, np.nextafter(TOTAL_TIME, np.inf), TIME_STEP)
    references = reference_poses(timestamps, ROBOT_START_POSES, FORWARD_SPEEDS, TURN_RATES)
    motions = odometry_motions(references, TIME_STEP, ODOMETRY_BIAS_PER_SECOND)
    ground_truth = references[:, :, :2, 3].swapaxes(0, 1)
    # graph 생성
    graph = gabp.MultiRobotGraph(len(ROBOT_START_POSES))
    window = deque()
    history = []

    for step, time in enumerate(timestamps):
        timestamp = float(time)
        if window:
            # 편향이 있는 odom으로 다음 자세 초기화
            previous_states = window[-1][1]
            initial_poses = [state.mu.pose @ motion for state, motion in zip(previous_states, motions[:, step - 1])]
        else:
            initial_poses = [
                transform(*(pose + offset))
                for pose, offset in zip(ROBOT_START_POSES, INITIAL_OFFSETS)
            ]

        # 윈도우 밖의 변수 노드와 연결 팩터 제거
        if len(window) == WINDOW_SIZE:
            window.popleft()
            cutoff = window[0][0] if window else timestamp
            graph.prune_before(cutoff)

        # 현재 시각의 변수 노드 생성
        states = []
        for robot, initial_pose in enumerate(initial_poses):
            node = make_state(f"r{robot}_{step}", timestamp, initial_pose, STATE_COVARIANCE)
            graph.add_pose(robot, timestamp, node)
            states.append(node)
            if window:
                # odom factor 연결
                odometry = gsolver.SE3PoseVelPoseVel(
                    f"odom_r{robot}_{step}", motions[robot, step - 1], ODOMETRY_COVARIANCE
                )
                graph.add_factor(robot, odometry, window[-1][1][robot], node)

        # anchor factor 연결 (첫 step)
        if step == 0:
            prior = gsolver.SE3PoseVelPrior("initial_pose_prior", references[ANCHOR_ROBOT, 0], PRIOR_COVARIANCE)
            graph.add_factor(ANCHOR_ROBOT, prior, states[ANCHOR_ROBOT])

        # measurement factor 연결
        add_observations(graph, step, states, references[:, step])
        window.append((timestamp, states))
        # history 저장 (갱신 전과 각 메시지 패스 직후)
        history.append(capture_frame(window, 0, ground_truth))
        for message_pass in range(1, MESSAGE_PASSES_PER_WINDOW + 1):
            graph.iterate()
            history.append(capture_frame(window, message_pass, ground_truth))

    return history


# plotter
def save_iteration_gif(history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse

    chi_squared = -2.0 * np.log1p(-ELLIPSE_CONFIDENCE)
    ground_truth = history[0].ground_truth
    positions = np.concatenate([frame.poses[..., :2, 3].reshape(-1, 2) for frame in history])
    variances = np.concatenate([
        np.diagonal(frame.xy_covariances, axis1=-2, axis2=-1).reshape(-1, 2) for frame in history
    ])
    radii = np.sqrt(chi_squared * np.maximum(variances, 0.0))
    # 모든 프레임의 plot 축 범위 고정
    reference_points = np.concatenate([ground_truth.reshape(-1, 2), LANDMARKS_XY])
    lower = np.minimum((positions - radii).min(axis=0), reference_points.min(axis=0)) - 0.3
    upper = np.maximum((positions + radii).max(axis=0), reference_points.max(axis=0)) + 0.3

    colors = ("#0072B2", "#D55E00", "#009E73")
    robot_edge_color = "#72529B"
    landmark_edge_color = "#566676"
    anchor_color = "#293644"
    legend = [
        Line2D([], [], color=color, marker="o", label=f"Robot {robot + 1}")
        for robot, color in enumerate(colors)
    ]
    legend.extend([
        Line2D([], [], color=anchor_color, marker="*", linestyle="none", label="Fixed landmark"),
        Line2D([], [], color=anchor_color, label="Odometry"),
        Line2D([], [], color=robot_edge_color, linestyle="--", label="Robot observation"),
        Line2D([], [], color=landmark_edge_color, linestyle=":", label="Landmark observation"),
        Line2D([], [], color=anchor_color, linestyle="--", marker="D", markerfacecolor="none",
               markersize=5, label="Full ground truth"),
    ])

    fig, ax = plt.subplots(figsize=(8.1, 6.5), constrained_layout=True)
    writer = PillowWriter(fps=GIF_FPS)
    with writer.saving(fig, str(GIF_PATH), dpi=100):
        for frame in history:
            points = frame.poses[..., :2, 3]
            symmetric_covariances = 0.5 * (
                frame.xy_covariances + frame.xy_covariances.swapaxes(-1, -2)
            )
            eigenvalues, eigenvectors = np.linalg.eigh(symmetric_covariances)
            diameters = 2.0 * np.sqrt(chi_squared * np.maximum(eigenvalues, 0.0))
            major_axes = eigenvectors[..., :, 1]
            angles = np.rad2deg(np.arctan2(major_axes[..., 1], major_axes[..., 0]))

            ax.clear()
            ax.set(
                xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal",
                xlabel="x [m]", ylabel="y [m]",
                title=f"Active window {frame.timestamps[0]:g} to {frame.timestamps[-1]:g} s"
                      f"  |  GBP pass {frame.message_pass}/{MESSAGE_PASSES_PER_WINDOW}\n"
                      f"{len(frame.timestamps)} pose times per robot"
                      f"  |  {ELLIPSE_CONFIDENCE:.0%} XY covariance ellipses",
            )
            ax.set_axisbelow(True)
            ax.grid(color="#DCE3EA", linewidth=0.7)
            ax.add_collection(LineCollection(
                [(stamp[observer], stamp[target]) for stamp in points for observer, target in ROBOT_OBSERVATIONS],
                colors=robot_edge_color, linestyles="--", linewidths=0.9, alpha=0.5, zorder=2,
            ))
            ax.add_collection(LineCollection(
                [(point, landmark) for point in points.reshape(-1, 2) for landmark in LANDMARKS_XY],
                colors=landmark_edge_color, linestyles=":", linewidths=0.9, alpha=0.27, zorder=2,
            ))
            ax.scatter(*LANDMARKS_XY.T, marker="*", s=122, color=anchor_color, zorder=6)
            if frame.timestamps[0] == 0.0:
                ax.scatter(*points[0, ANCHOR_ROBOT], marker="s", s=108, facecolors="none",
                           edgecolors=anchor_color, linewidths=1.1, zorder=5)

            for robot, color in enumerate(colors):
                track = points[:, robot]
                ax.plot(*track.T, "o-", color=color, linewidth=1.5, markersize=4, zorder=3)
                ax.scatter(*track[-1], s=46, color=color, edgecolors="white", linewidths=0.8, zorder=5)
                ax.plot(*ground_truth[:, robot].T, "D--", color=color, linewidth=1.7,
                        markersize=5.5, markerfacecolor="none", markeredgewidth=1.1, zorder=5.5)
                heading = frame.poses[-1, robot, :2, 0]
                ax.quiver(*track[-1], *heading, color=color, angles="xy", scale_units="xy",
                          scale=4.0, width=0.004, zorder=4)
                for index, point in enumerate(track):
                    height, width = diameters[index, robot]
                    ax.add_patch(Ellipse(
                        point, width, height, angle=angles[index, robot],
                        facecolor=color, edgecolor=color, alpha=0.16, linewidth=1.0,
                    ))

            ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.14),
                      ncol=4, frameon=False)
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    save_iteration_gif(simulate())
    print(f"Saved {GIF_PATH}")
