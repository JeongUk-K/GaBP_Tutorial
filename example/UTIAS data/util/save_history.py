import csv
import json
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from util.utias_data import WindowCost, wrap


ROBOT_COST_CSV = "robot_iteration_cost.csv"


@dataclass
class Frame:
    first: int
    last: int
    iteration: int
    poses: np.ndarray
    landmarks: np.ndarray
    cost: float
    factor_count: int


class RunHistory:
    def __init__(self, timestamps, robots, landmarks, observations, *, record_costs=False, **covariances):
        self.timestamps = timestamps
        self.elapsed = timestamps - timestamps[0]
        self.robot_ids = tuple(robots)
        self.landmark_ids = tuple(landmarks)
        landmark_xy = np.asarray(list(landmarks.values()), dtype=float).reshape(-1, 2)
        # Keep the yaw column in the shared CSV format for landmark rows.
        self.landmarks = np.column_stack((landmark_xy, np.zeros(len(landmark_xy))))
        ground_truth = []
        for robot in robots.values():
            time, x, y, yaw = robot.ground_truth.T
            ground_truth.append(np.column_stack((
                np.interp(timestamps, time, x),
                np.interp(timestamps, time, y),
                wrap(np.interp(timestamps, time, np.unwrap(yaw))),
            )))
        self.ground_truth = np.stack(ground_truth, axis=1)
        self.final_poses = np.full_like(self.ground_truth, np.nan)
        self.objective = WindowCost(timestamps, robots, landmarks, observations, **covariances)
        self.frames = []
        self.iteration_costs = [] if record_costs else None

    def _read_poses(self, first, last, read_pose):
        poses = np.array([
            [read_pose(robot_id, step) for robot_id in self.robot_ids]
            for step in range(first, last + 1)
        ])
        poses[..., 2] = wrap(poses[..., 2])
        return poses

    def record(self, first, last, iteration, read_pose, *, keep_frame=True):
        poses = self._read_poses(first, last, read_pose)
        cost, factor_count = self.objective.evaluate(first, last, poses)
        if self.iteration_costs is not None:
            self.iteration_costs.append((iteration, float(cost)))
        if keep_frame:
            self.frames.append(Frame(first, last, iteration, poses, self.landmarks, cost, factor_count))
            self.final_poses[first:last + 1] = poses
        return float(cost), int(factor_count)

    def record_final(self, first, last, iteration, read_pose):
        if first > 0:
            self.final_poses[:first] = self._read_poses(0, first - 1, read_pose)
        self.record(first, last, iteration, read_pose)


class RobotCostHistory:
    """Collect comparable factor costs and each solver's local graph cost."""

    def __init__(self, run, solver, read_pose, read_local_cost):
        self.run = run
        self.solver = solver
        self.read_pose = read_pose
        self.read_local_cost = read_local_cost
        self.last = len(run.timestamps) - 1
        self.rows = []
        self.evaluation_seconds = 0.0

    def record(self, phase, external_iter, internal_iter, *, poses=None, local_costs=None):
        started = perf_counter()
        if poses is None:
            poses = self.run._read_poses(0, self.last, self.read_pose)
        if local_costs is None:
            local_costs = [self.read_local_cost(robot_id) for robot_id in self.run.robot_ids]
        costs, _ = self.run.objective.evaluate_by_robot(0, self.last, poses)
        for robot_id, components, (local_cost, penalty_cost) in zip(self.run.robot_ids, costs, local_costs):
            self.rows.append((self.solver, phase, external_iter, internal_iter, robot_id,
                              *components, components.sum(), local_cost, penalty_cost))
        self.evaluation_seconds += perf_counter() - started

    def save(self, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / ROBOT_COST_CSV).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("solver", "phase", "external_iter", "internal_iter", "robot_id",
                             "prior_cost", "odom_cost", "landmark_cost", "inter_robot_cost", "total_cost",
                             "local_graph_cost", "consensus_penalty_cost"))
            writer.writerows(self.rows)


def print_run_summary(history, observation_counts, *, solver, window, solve_iter,
                      odometry_count, solve_seconds, output_seconds, metrics_path=None):
    final = history.frames[-1]
    poses_added = final.last + 1
    active_count = poses_added - final.first
    final_poses = history.final_poses[:poses_added]
    error_xy = final_poses[..., :2] - history.ground_truth[:poses_added, :, :2]
    squared_error = np.sum(error_xy**2, axis=-1)
    rmse_by_robot = np.sqrt(np.mean(squared_error, axis=0))
    full_graph_cost, _ = history.objective.evaluate(0, final.last, final_poses)
    window_count = poses_added if window is not None else 1
    solve_ms_per_window = 1000 * solve_seconds / window_count
    graph_scope = f"{window:g} s window" if window is not None else "full graph"
    iteration_scope = "iterations per window" if window is not None else "iterations"

    print(f"MRCLAM  |  {solver}  |  {history.elapsed[final.last]:g} s"
          f"  |  {graph_scope}  |  {solve_iter} {iteration_scope}"
          f"  |  {len(history.landmark_ids)} fixed landmarks")
    print(f"{'Robot':>5} {'Poses added':>12} {'Active':>7} {'Odometry':>10}"
          f" {'Robot obs.':>12} {'Landmark obs.':>15} {'XY RMSE (m)':>12}")
    for robot_id, rmse in zip(history.robot_ids, rmse_by_robot):
        robot_observations, landmark_observations = observation_counts[robot_id]
        print(f"{robot_id:>5} {poses_added:>12} {active_count:>7} {odometry_count:>10}"
              f" {robot_observations:>12} {landmark_observations:>15} {rmse:>12.3f}")
    print(f"\n{'Full graph cost':<34} {full_graph_cost:>14.6g}")
    print(f"{'Optimizer time (s)':<34} {solve_seconds:>14.3f}")
    if window is not None:
        print(f"{'Optimizer time per window (ms)':<34} {solve_ms_per_window:>14.3f}")

    metrics = {
        "window_count": window_count,
        "iterations_per_window": int(solve_iter),
        "solve_seconds": solve_seconds,
        "solve_ms_per_window": solve_ms_per_window,
        "output_seconds": output_seconds,
        "rmse_by_robot": dict(zip(history.robot_ids, rmse_by_robot.tolist())),
        "rmse": float(np.sqrt(np.mean(squared_error))),
        "full_graph_cost": float(full_graph_cost),
    }
    if history.iteration_costs is not None:
        metrics["iteration_costs"] = history.iteration_costs
    if metrics_path is not None:
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    return metrics


def save_results_csv(history, output_dir):
    if not history.frames:
        return False

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "states.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((
            "kind", "id", "pose_step", "timestamp_s", "elapsed_s",
            "x_m", "y_m", "yaw_rad", "gt_x_m", "gt_y_m", "gt_yaw_rad",
        ))
        # Keep the full reference trajectory available when a run ends early.
        for step, (timestamp, elapsed) in enumerate(zip(history.timestamps, history.elapsed)):
            for index, robot_id in enumerate(history.robot_ids):
                writer.writerow((
                    "robot", robot_id, step, timestamp, elapsed,
                    *history.final_poses[step, index], *history.ground_truth[step, index],
                ))
        for landmark_id, landmark in zip(history.landmark_ids, history.landmarks):
            writer.writerow(("landmark", landmark_id, "", "", "", *landmark, *landmark))

    with (output_dir / "cost.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((
            "window_step", "start_step", "window_start_s", "window_end_s", "iteration", "factor_count", "cost",
        ))
        for frame in history.frames:
            writer.writerow((
                frame.last, frame.first, history.elapsed[frame.first], history.elapsed[frame.last],
                frame.iteration, frame.factor_count, frame.cost,
            ))

    with (output_dir / "iteration_states.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("window_step", "iteration", "kind", "id", "pose_step", "x_m", "y_m", "yaw_rad"))
        for frame in history.frames:
            for step, poses in enumerate(frame.poses, start=frame.first):
                writer.writerows(
                    (frame.last, frame.iteration, "robot", robot_id, step, *pose)
                    for robot_id, pose in zip(history.robot_ids, poses)
                )
            writer.writerows(
                (frame.last, frame.iteration, "landmark", landmark_id, "", *pose)
                for landmark_id, pose in zip(history.landmark_ids, frame.landmarks)
            )
    return True


@dataclass
class PlotHistory:
    elapsed: np.ndarray
    robot_ids: tuple[int, ...]
    ground_truth: np.ndarray
    final_poses: np.ndarray
    landmark_priors: np.ndarray
    frames: list[Frame]


def load_states(output_dir):
    robot_rows, landmark_priors = [], []
    with (output_dir / "states.csv").open(newline="") as file:
        reader = csv.reader(file)
        next(reader)
        for kind, subject_id, step, _, elapsed, x, y, yaw, gt_x, gt_y, gt_yaw in reader:
            if kind == "robot":
                robot_rows.append((int(subject_id), int(step), float(elapsed), x, y, yaw, gt_x, gt_y, gt_yaw))
            else:
                landmark_priors.append((gt_x, gt_y, gt_yaw))

    robot_ids = tuple(row[0] for row in robot_rows if row[1] == 0)
    robot_count = len(robot_ids)
    elapsed = np.array([row[2] for row in robot_rows[::robot_count]])
    poses = np.array([row[3:] for row in robot_rows], dtype=float).reshape(len(elapsed), robot_count, 6)
    landmarks = np.array(landmark_priors, dtype=float).reshape(-1, 3)
    return PlotHistory(elapsed, robot_ids, poses[..., 3:], poses[..., :3], landmarks, [])


def load_results(output_dir):
    history = load_states(output_dir)
    robot_count = len(history.robot_ids)
    landmark_count = len(history.landmark_priors)

    # Each cost row has one snapshot, with poses in step/robot order and landmarks last.
    snapshots = np.loadtxt(output_dir / "iteration_states.csv", delimiter=",", skiprows=1, usecols=(5, 6, 7), ndmin=2)
    offset = 0
    with (output_dir / "cost.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            first, last = int(row["start_step"]), int(row["window_step"])
            pose_end = offset + (last - first + 1) * robot_count
            frame_end = pose_end + landmark_count
            if frame_end > len(snapshots):
                raise ValueError("iteration_states.csv has fewer rows than expected from cost.csv")
            history.frames.append(Frame(
                first, last, int(row["iteration"]),
                snapshots[offset:pose_end].reshape(-1, robot_count, 3), snapshots[pose_end:frame_end],
                float(row["cost"]), int(row["factor_count"]),
            ))
            offset = frame_end
    if offset != len(snapshots):
        raise ValueError("iteration_states.csv has more rows than expected from cost.csv")
    return history
