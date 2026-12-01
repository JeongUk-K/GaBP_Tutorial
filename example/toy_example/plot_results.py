from dataclasses import dataclass

import numpy as np


# history 프레임
@dataclass(frozen=True)
class Frame:
    first: int
    last: int
    iteration: int
    poses: np.ndarray
    xy_covariances: np.ndarray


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
                [(step[a], step[b]) for step in points for a, b in problem.robot_observations],
                colors="#72529B", linestyles="--", alpha=0.45, label="Robot observation",
            ))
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
