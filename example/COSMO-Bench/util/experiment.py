"""Read COSMO-Bench JRL files into a solver-independent SE(3) problem."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


EXAMPLE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = EXAMPLE_DIR.parents[1] / "dataset" / "cosmobench" / "cosmobench"
RESULTS_DIR = EXAMPLE_DIR / "results"


@dataclass(frozen=True)
class PoseRecord:
    key: int
    robot: str
    index: int
    stamp_ns: int | None
    initial: np.ndarray
    ground_truth: np.ndarray


@dataclass(frozen=True)
class Observation:
    kind: str
    keys: tuple[int, ...]
    measurement: np.ndarray
    # JRL/GTSAM tangent order is rotation followed by translation.
    covariance: np.ndarray
    robot: str
    stamp_ns: int
    factor_id: tuple[int, int]
    potential_outlier: bool
    outlier: bool


@dataclass(frozen=True)
class Dataset:
    name: str
    robots: tuple[str, ...]
    poses: dict[int, PoseRecord]
    observations: tuple[Observation, ...]


def decode_key(key):
    """Read the robot character and index from a GTSAM symbol."""
    index_mask = (1 << 56) - 1
    return chr(key >> 56), key & index_mask


def pose_matrix(record):
    """Convert a JRL Pose3 with a scalar-first quaternion to a 4x4 transform."""
    if record["type"] != "Pose3":
        raise ValueError(f"Expected a Pose3, got {record['type']}")
    w, x, y, z = record["rotation"]
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat((x, y, z, w)).as_matrix()
    transform[:3, 3] = record["translation"]
    return transform


def owned_poses(values, robots):
    # The same pose can be stored under several robots. Use the owner's estimate.
    return {
        value["key"]: pose_matrix(value)
        for robot in robots
        for value in values[robot]
        if decode_key(value["key"])[0] == robot
    }


def load_dataset(path):
    with Path(path).open(encoding="utf-8") as stream:
        content = json.load(stream)

    robots = tuple(chr(robot) for robot in content["robots"])
    initial = owned_poses(content["initialization"], robots)
    reference = owned_poses(content["groundtruth"], robots)
    if initial.keys() != reference.keys():
        raise ValueError("Initial and reference trajectories have different pose keys")

    observations = []
    pose_stamps = {}
    for robot in robots:
        candidates = set(map(tuple, content["potential_outlier_factors"][robot]))
        outliers = set(map(tuple, content["outlier_factors"][robot]))
        for entry_index, entry in enumerate(content["measurements"][robot]):
            stamp = entry["stamp"]
            for measurement_index, factor in enumerate(entry["measurements"]):
                factor_id = (entry_index, measurement_index)
                candidate = factor_id in candidates
                factor_type = factor["type"]
                if factor_type == "PriorFactorPose3":
                    keys = (factor["key"],)
                    kind, measured_pose = "prior", factor["prior"]
                    pose_stamps[keys[0]] = stamp
                elif factor_type == "BetweenFactorPose3":
                    keys = (factor["key1"], factor["key2"])
                    measured_pose = factor["measurement"]
                    if decode_key(keys[0])[0] != decode_key(keys[1])[0]:
                        kind = "inter_loop"
                    elif candidate:
                        kind = "intra_loop"
                    else:
                        kind = "odometry"
                        pose_stamps[keys[1]] = stamp
                else:
                    raise ValueError(f"Unsupported factor type {factor_type} at {robot} {factor_id}")
                if any(key not in initial for key in keys):
                    raise ValueError(f"Missing initial pose for factor {robot} {factor_id}")
                observations.append(Observation(
                    kind=kind, keys=keys, measurement=pose_matrix(measured_pose),
                    covariance=np.array(factor["covariance"], dtype=float).reshape(6, 6),
                    robot=robot, stamp_ns=stamp, factor_id=factor_id,
                    potential_outlier=candidate, outlier=factor_id in outliers,
                ))

    poses = {}
    for key in sorted(initial):
        robot, index = decode_key(key)
        poses[key] = PoseRecord(key, robot, index, pose_stamps.get(key), initial[key], reference[key])
    return Dataset(content["name"], robots, poses, tuple(observations))
