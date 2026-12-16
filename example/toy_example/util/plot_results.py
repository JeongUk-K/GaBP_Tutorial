import csv
from dataclasses import dataclass
from itertools import cycle

import numpy as np

from example.toy_example.util.geometry import observation_links


ROBOT_COLORS = ("#0072B2", "#D55E00", "#009E73", "#A35284", "#9D7600")


# history 프레임
@dataclass(frozen=True)
class Frame:
    first: int
    last: int
    iteration: int
    poses: np.ndarray
    xy_covariances: np.ndarray | None = None
    cost: float = np.nan


def write_run_outputs(problem, ground_truth, frames, factor_count, output_dir, *, solver, history):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output_dir.mkdir(parents=True, exist_ok=True)
    if history:
        save_results_csv(problem, ground_truth, frames, factor_count, output_dir)

    figure = Figure(figsize=(8, 6), dpi=160, layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    tracks = _draw_trajectories(axis, ground_truth, problem.landmarks_xy)
    for line, poses in zip(tracks, frames[-1].poses.swapaxes(0, 1)):
        line.set_data(*poses[:, :2].T)
    axis.relim()
    axis.autoscale_view()
    axis.set_title(f"{solver} · Final XY trajectories")
    figure.savefig(output_dir / "trajectory.png")
    if history:
        _plot_iterations(problem, ground_truth, frames, output_dir / "iterations.gif", solver)


def save_results_csv(problem, ground_truth, frames, factor_count, output_dir):
    elapsed = problem.timestamps - problem.timestamps[0]
    landmarks = np.column_stack((problem.landmarks_xy, np.zeros(len(problem.landmarks_xy))))
    final = frames[-1].poses
    with (output_dir / "states.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("kind", "id", "pose_step", "timestamp_s", "elapsed_s",
                         "x_m", "y_m", "yaw_rad", "gt_x_m", "gt_y_m", "gt_yaw_rad"))
        for step, (timestamp, time_elapsed) in enumerate(zip(problem.timestamps, elapsed)):
            writer.writerows(("robot", robot + 1, step, timestamp, time_elapsed, *pose, *ground_truth[step, robot])
                             for robot, pose in enumerate(final[step]))
        writer.writerows(("landmark", index, "", "", "", *pose, *pose)
                         for index, pose in enumerate(landmarks, start=1))

    with (output_dir / "cost.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("window_step", "start_step", "window_start_s", "window_end_s",
                         "iteration", "factor_count", "cost"))
        writer.writerows((frame.last, frame.first, elapsed[frame.first], elapsed[frame.last],
                          frame.iteration, factor_count, frame.cost) for frame in frames)

    with (output_dir / "iteration_states.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("window_step", "iteration", "kind", "id", "pose_step", "x_m", "y_m", "yaw_rad"))
        for frame in frames:
            for step, poses in enumerate(frame.poses, start=frame.first):
                writer.writerows((frame.last, frame.iteration, "robot", robot, step, *pose)
                                 for robot, pose in enumerate(poses, start=1))
            writer.writerows((frame.last, frame.iteration, "landmark", index, "", *pose)
                             for index, pose in enumerate(landmarks, start=1))


def _draw_trajectories(axis, ground_truth, landmarks):
    if len(landmarks):
        axis.plot(*landmarks.T, "k*", label="Fixed landmarks")
    tracks = []
    for robot, route in enumerate(ground_truth.swapaxes(0, 1)):
        color = ROBOT_COLORS[robot % len(ROBOT_COLORS)]
        axis.plot(*route[:, :2].T, "--", color=color, alpha=0.55, label="Ground truth" if robot == 0 else None)
        line, = axis.plot([], [], "o-", color=color, ms=3, label=f"R{robot + 1}")
        tracks.append(line)
    axis.set(xlabel="x [m]", ylabel="y [m]", aspect="equal")
    axis.grid(color="#E5E7EB")
    axis.legend(frameon=False, fontsize=8)
    return tracks


def _plot_iterations(problem, ground_truth, frames, output, solver):
    from matplotlib.animation import PillowWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8.4, 4.9), dpi=84, layout="constrained")
    FigureCanvasAgg(figure)
    map_axis, cost_axis = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.7, 1]})
    tracks = _draw_trajectories(map_axis, ground_truth, problem.landmarks_xy)
    points = np.concatenate((ground_truth[..., :2].reshape(-1, 2), problem.landmarks_xy))
    lower, upper = points.min(axis=0) - 0.2, points.max(axis=0) + 0.2
    map_axis.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    off_map = map_axis.text(0.02, 0.98, "", transform=map_axis.transAxes, va="top", fontsize=8)
    iterations = np.array([frame.iteration for frame in frames])
    costs = np.array([frame.cost for frame in frames])
    finite = costs[np.isfinite(costs)]
    maximum = float(finite.max(initial=0.0))
    cost_axis.set(xlabel="Internal sweeps per robot", ylabel="Full graph cost", xlim=(0, max(1, iterations[-1])),
                  ylim=(0, max(1e-6, maximum * 1.1)), yscale="symlog" if maximum >= 100 else "linear")
    cost_axis.grid(color="#E5E7EB")
    cost_line, = cost_axis.plot([], [], "o-", ms=3, color=ROBOT_COLORS[0])
    title = figure.suptitle("")
    writer = PillowWriter(fps=8)
    with writer.saving(figure, str(output), dpi=figure.dpi):
        for index, frame in enumerate(frames):
            xy = frame.poses[..., :2]
            for line, poses in zip(tracks, xy.swapaxes(0, 1)):
                line.set_data(*poses.T)
            outside = np.count_nonzero(((xy < lower) | (xy > upper)).any(axis=-1))
            off_map.set_text(f"{outside} poses outside map" if outside else "")
            cost_line.set_data(iterations[:index + 1], costs[:index + 1])
            cost_axis.set_title(f"Cost {frame.cost:.4g}", fontsize=10)
            title.set_text(f"{solver} · Full graph · Iteration {frame.iteration}/{iterations[-1]}")
            writer.grab_frame()


def plot_full_graph_costs(metrics, output, *, solver_names, xlabel="External rounds"):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(8.4, 4.8), dpi=160, layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set_yscale("symlog", linthresh=1.0)
    styles = cycle(("-", "--", "-.", ":"))
    for result, name, color, style in zip(metrics, solver_names, cycle(ROBOT_COLORS), styles):
        iterations, costs = np.asarray(result["iteration_costs"], dtype=float).T
        axis.plot(iterations, np.where(np.isfinite(costs), costs, np.nan), color=color, linestyle=style, label=name)
    axis.set(xlabel=xlabel, ylabel="Full graph cost", xlim=(0, None))
    axis.set_ylim(bottom=max(0.0, axis.get_ylim()[0]))
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(color="#E5E7EB", linewidth=0.7)
    axis.legend(frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)


# 반복마다 궤적과 공분산 타원을 그린다.
def save_iteration_gif(problem, history, output, *, fps, confidence, mode,
                       solver="GTSAM", fit_uncertainty=True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Ellipse

    truth = problem.references[..., :2, 3]
    chi_squared = -2.0 * np.log1p(-confidence)
    xy = np.concatenate([frame.poses[..., :2].reshape(-1, 2) for frame in history])
    variances = np.concatenate([
        np.diagonal(frame.xy_covariances, axis1=-2, axis2=-1).reshape(-1, 2) for frame in history
    ])
    radii = np.sqrt(chi_squared * np.maximum(variances, 0))
    reference_points = np.concatenate((truth.reshape(-1, 2), problem.landmarks_xy))
    if not fit_uncertainty:
        radii = np.zeros_like(radii)
    lower = np.minimum((xy - radii).min(axis=0), reference_points.min(axis=0)) - 0.3
    upper = np.maximum((xy + radii).max(axis=0), reference_points.max(axis=0)) + 0.3
    links = observation_links(problem.robot_observations)

    fig, ax = plt.subplots(figsize=(8.1, 6.5), constrained_layout=True)
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, str(output), dpi=100):
        for frame in history:
            ax.clear()
            ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), xlabel="x [m]", ylabel="y [m]",
                   aspect="equal", title=f"{solver} · {mode} · iteration {frame.iteration}"
                                         f" | {problem.timestamps[frame.first]:g}–{problem.timestamps[frame.last]:g} s"
                                         f"\n{confidence:.0%} XY covariance ellipses")
            ax.grid(color="#DCE3EA", linewidth=0.7)
            points = frame.poses[..., :2]
            ax.add_collection(LineCollection(
                [(step[a], step[b]) for step in points for a, b in links],
                colors="#72529B", linestyles="--", alpha=0.45, label="Robot observation",
            ))
            if len(problem.landmarks_xy):
                ax.add_collection(LineCollection(
                    [(point, landmark) for point in points.reshape(-1, 2) for landmark in problem.landmarks_xy],
                    colors="#566676", linestyles=":", alpha=0.25, label="Landmark observation",
                ))
                ax.scatter(*problem.landmarks_xy.T, marker="*", color="#293644", s=100, label="Fixed landmarks")
            if frame.first == 0:
                ax.scatter(*points[0, problem.anchor_robot], marker="s", s=100, facecolors="none",
                           edgecolors="#293644", zorder=5, label="Pose prior")

            covariances = frame.xy_covariances
            eigenvalues, axes = np.linalg.eigh(0.5 * (covariances + covariances.swapaxes(-1, -2)))
            widths = 2.0 * np.sqrt(chi_squared * np.maximum(eigenvalues, 0))
            angles = np.rad2deg(np.arctan2(axes[..., 1, 1], axes[..., 0, 1]))
            for robot, track in enumerate(points.transpose(1, 0, 2)):
                line, = ax.plot(*track.T, "o-", ms=3, label=f"Robot {robot + 1}")
                color = line.get_color()
                ax.plot(*truth[robot].T, "--", color=color, alpha=0.5, label="Ground truth" if robot == 0 else None)
                for point, (minor, major), angle in zip(track, widths[:, robot], angles[:, robot]):
                    ax.add_patch(Ellipse(point, major, minor, angle=angle, color=color,
                                         fill=fit_uncertainty, alpha=0.2))
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=8)
            writer.grab_frame()
    plt.close(fig)
