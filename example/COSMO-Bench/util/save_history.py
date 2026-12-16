"""Save trajectories and iteration costs in a format shared by the solvers."""

import csv

import numpy as np
from scipy.spatial.transform import Rotation


STATE_FIELDS = ("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz")
STATE_LABELS = ("initial", "estimate", "gt")


def pose_fields(transform):
    x, y, z, w = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return (*transform[:3, 3], w, x, y, z)


def save_results_csv(dataset, estimates, costs, output_dir):
    """Save estimates given as key-to-4x4 transforms and costs as (iteration, cost)."""
    if estimates.keys() != dataset.poses.keys():
        raise ValueError("Estimated trajectory must contain exactly the dataset pose keys")
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "states.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "robot", "pose_index", "key", "stamp_ns",
            *(f"{label}_{field}" for label in STATE_LABELS for field in STATE_FIELDS),
        ))
        for key, pose in dataset.poses.items():
            writer.writerow((
                pose.robot, pose.index, key, pose.stamp_ns,
                *pose_fields(pose.initial), *pose_fields(estimates[key]), *pose_fields(pose.ground_truth),
            ))
    with (output_dir / "cost.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("iteration", "cost"))
        writer.writerows(costs)


def position_rmse(dataset, poses):
    """Position RMSE in the dataset's global frame, with no trajectory alignment."""
    errors = [poses[key][:3, 3] - record.ground_truth[:3, 3] for key, record in dataset.poses.items()]
    return float(np.sqrt(np.mean(np.sum(np.square(errors), axis=1))))
