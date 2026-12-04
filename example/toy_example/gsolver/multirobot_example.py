import sys
from pathlib import Path
from time import perf_counter

import numpy as np

import gabp
import gsolver

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from example.toy_example.geometry import odometry_motions, range_bearing, reference_poses, transform


# 예제 설정
TOTAL_TIME = 20.0
TIME_STEP = 1.0
TIMESTAMPS = np.arange(0.0, np.nextafter(TOTAL_TIME, np.inf), TIME_STEP)
ITERATIONS = 100
GIF_PATH = Path(__file__).with_name("multirobot_iterations.gif")
GIF_FPS = 4
ELLIPSE_CONFIDENCE = 0.95

# 시작 자세는 (x, y, yaw) 순서이고 yaw의 단위는 라디안이다.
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


# 변수 노드 생성
def make_state(node_id, timestamp, pose, covariance):
    state = gsolver.SE3PoseVelValue()
    state.pose = pose
    state.vel = np.zeros(6)
    return gsolver.SE3PoseVel(node_id, state, covariance, timestamp)


# ---------------------------- 문제 ----------------------


# graph 생성
def build_graph():
    graph = gabp.MultiRobotGraph(len(ROBOT_START_POSES))
    references = reference_poses(TIMESTAMPS, ROBOT_START_POSES, FORWARD_SPEEDS, TURN_RATES)
    motions = odometry_motions(references, TIME_STEP, ODOMETRY_BIAS_PER_SECOND)
    states = [[] for _ in ROBOT_START_POSES]

    # 시작 자세에 오프셋을 적용하고 odom으로 전체 초기 궤적 생성
    for robot, start_pose in enumerate(ROBOT_START_POSES):
        initial_pose = transform(*(start_pose + INITIAL_OFFSETS[robot]))
        for step, timestamp in enumerate(TIMESTAMPS):
            if step > 0:
                initial_pose = initial_pose @ motions[robot, step - 1]
            node = make_state(f"r{robot + 1}_t{step}", timestamp, initial_pose, STATE_COVARIANCE)
            graph.add_pose(robot, timestamp, node)
            states[robot].append(node)

    # anchor factor 연결
    graph.add_factor(
        ANCHOR_ROBOT,
        gsolver.SE3PoseVelPrior("initial_pose_prior", references[ANCHOR_ROBOT][0], PRIOR_COVARIANCE),
        states[ANCHOR_ROBOT][0],
    )

    # odom factor 연결
    for robot, robot_motions in enumerate(motions):
        for step, motion in enumerate(robot_motions):
            factor = gsolver.SE3PoseVelPoseVel(f"odom_r{robot + 1}_t{step}", motion, ODOMETRY_COVARIANCE)
            graph.add_factor(robot, factor, states[robot][step], states[robot][step + 1])

    # measurement factor 연결
    for step in range(len(TIMESTAMPS)):
        # robot-robot
        for observer, target in ROBOT_OBSERVATIONS:
            measurement = range_bearing(references[observer, step], references[target, step, :2, 3])
            factor = gabp.RangeBearingFactor(
                f"r{observer + 1}_sees_r{target + 1}_t{step}", measurement, RANGE_BEARING_COVARIANCE
            )
            graph.add_factor(observer, factor, states[observer][step], states[target][step])
        # robot-landmark (고정 XY 좌표 사용)
        for robot, trajectory in enumerate(references):
            for index, landmark_xy in enumerate(LANDMARKS_XY):
                measurement = range_bearing(trajectory[step], landmark_xy)
                factor = gabp.LandmarkRangeBearingFactor(
                    f"r{robot + 1}_sees_landmark{index}_t{step}",
                    landmark_xy, measurement, RANGE_BEARING_COVARIANCE,
                )
                graph.add_factor(robot, factor, states[robot][step])

    return graph, states


# 자세와 world XY 공분산을 history에 저장
def capture_states(robot_states):
    poses = np.array([[state.mu.pose for state in states] for states in robot_states])
    local_covariances = np.array([[state.sigma[:3, :3] for state in states] for states in robot_states])

    # 로봇의 국소 좌표계에 저장된 위치 공분산을 세계 좌표계의 XY 평면에 투영한다.
    rotation_xy = poses[..., :2, :3]
    xy_covariances = rotation_xy @ local_covariances @ rotation_xy.swapaxes(-1, -2)
    return poses, xy_covariances


# solver
def solve(graph, robot_states, *, timings=None):
    history = [capture_states(robot_states)]
    solve_seconds = 0.0
    for _ in range(ITERATIONS):
        started = perf_counter()
        graph.iterate()
        solve_seconds += perf_counter() - started
        history.append(capture_states(robot_states))
    if timings is not None:
        timings["solve_seconds"] = solve_seconds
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

    poses, covariances = (np.stack(values) for values in zip(*history))
    positions = poses[..., :2, 3]
    headings = poses[..., :2, 0]

    # XY 공분산의 고유값과 고유벡터로 타원의 지름과 회전각을 정한다.
    symmetric_covariances = 0.5 * (covariances + covariances.swapaxes(-1, -2))
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric_covariances)
    chi_squared = -2.0 * np.log1p(-ELLIPSE_CONFIDENCE)
    diameters = 2.0 * np.sqrt(chi_squared * np.maximum(eigenvalues, 0.0))
    major_axes = eigenvectors[..., :, 1]
    angles = np.rad2deg(np.arctan2(major_axes[..., 1], major_axes[..., 0]))

    radius = 0.5 * diameters[..., 1, None]
    lower = np.minimum((positions - radius).min(axis=(0, 1, 2)), LANDMARKS_XY.min(axis=0)) - 0.3
    upper = np.maximum((positions + radius).max(axis=(0, 1, 2)), LANDMARKS_XY.max(axis=0)) + 0.3

    fig, ax = plt.subplots(figsize=(8.1, 7.0), constrained_layout=True)
    colors = ("#0072B2", "#D55E00", "#009E73")
    writer = PillowWriter(fps=GIF_FPS)
    with writer.saving(fig, str(GIF_PATH), dpi=100):
        for iteration, robot_positions in enumerate(positions):
            ax.clear()
            ax.set(
                xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
                xlabel="x [m]", ylabel="y [m]", aspect="equal",
                title=f"GBP iteration {iteration:02d} / {len(history) - 1:02d}"
                      f"  |  {ELLIPSE_CONFIDENCE:.0%} XY covariance ellipses",
            )
            ax.set_axisbelow(True)
            ax.grid(color="#DCE3EA", linewidth=0.7)

            robot_edges = LineCollection(
                [segment for observer, target in ROBOT_OBSERVATIONS
                 for segment in zip(robot_positions[observer], robot_positions[target])],
                colors="#72529B", linestyles="--", linewidths=1.1, alpha=0.7,
                label="Robot observation", zorder=2,
            )
            landmark_edges = LineCollection(
                [(point, landmark) for point in robot_positions.reshape(-1, 2) for landmark in LANDMARKS_XY],
                colors="#566676", linestyles=":", linewidths=1.2, alpha=0.55,
                label="Landmark observation", zorder=2,
            )
            ax.add_collection(robot_edges)
            ax.add_collection(landmark_edges)

            prior = ax.scatter(*robot_positions[ANCHOR_ROBOT, 0], marker="s", s=172, facecolors="none",
                               edgecolors="#293644", linewidths=1.25, label="Pose prior", zorder=5)
            landmark_marker = ax.scatter(*LANDMARKS_XY.T, marker="*", s=100, color="#293644",
                                         label="Fixed landmarks", zorder=6)

            robot_markers = []
            for robot, (points, color) in enumerate(zip(robot_positions, colors)):
                x, y = points.T
                trajectory, = ax.plot(x, y, "o-", color=color, linewidth=1.4, markersize=5,
                                      label=f"Robot {robot + 1}", zorder=3)
                robot_markers.append(trajectory)
                heading = headings[iteration, robot]
                ax.quiver(x, y, heading[:, 0], heading[:, 1], color=color,
                          angles="xy", scale_units="xy", scale=4.0, width=0.004, zorder=4)

                for step, (point, timestamp) in enumerate(zip(points, TIMESTAMPS)):
                    height, width = diameters[iteration, robot, step]
                    ax.add_patch(Ellipse(point, width, height, angle=angles[iteration, robot, step],
                                         facecolor=color, edgecolor=color, alpha=0.28, linewidth=1.2))
                    ax.annotate(f"{timestamp:g} s", point, xytext=(7, 8), textcoords="offset points",
                                color=color, fontsize=8, zorder=5)

            odometry = Line2D([], [], color="#293644", linewidth=1.4, label="Odometry")
            legend_columns = zip([*robot_markers, landmark_marker], [odometry, robot_edges, landmark_edges, prior])
            handles = [handle for column in legend_columns for handle in column]
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    graph, robot_states = build_graph()
    history = solve(graph, robot_states)
    save_iteration_gif(history)

    print(f"{'Robot':>5} {'Time [s]':>9} {'x [m]':>9} {'y [m]':>9} {'yaw [deg]':>10}")
    for robot, states in enumerate(robot_states, start=1):
        for timestamp, state in zip(TIMESTAMPS, states):
            pose = state.mu.pose
            x, y = pose[:2, 3]
            yaw = np.rad2deg(np.arctan2(pose[1, 0], pose[0, 0]))
            print(f"{robot:>5} {timestamp:>9.1f} {x:>9.3f} {y:>9.3f} {yaw:>10.2f}")
