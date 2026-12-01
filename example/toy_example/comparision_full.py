import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from example.toy_example.geometry import odometry_motions, planar_poses, reference_poses
from example.toy_example.gsolver import multirobot_example as batch
from example.toy_example.gsolver import multirobot_sliding_winddow_example as sliding
from example.toy_example.gtsam import multirobot_example as gtsam_batch
from example.toy_example.gtsam import multirobot_sliding_winddow_example as gtsam_sliding
from example.toy_example.my_gbp import multirobot_example as my_gbp_batch
from example.toy_example.my_gbp import multirobot_sliding_winddow_example as my_gbp_sliding
from example.toy_example.my_gbp.build_graph import SOLVER_NAME, solve_problem as solve_my_gbp


def solve_gbp(timestamps, *, sliding_window):
    if not sliding_window:
        graph, states = batch.build_graph()
        poses, _ = batch.solve(graph, states)[-1]
        return planar_poses(poses.swapaxes(0, 1))

    poses = np.empty((len(timestamps), len(sliding.ROBOT_START_POSES), 3))
    for frame in sliding.simulate():
        if frame.message_pass == sliding.MESSAGE_PASSES_PER_WINDOW:
            first = np.searchsorted(timestamps, frame.timestamps[0])
            poses[first:first + len(frame.timestamps)] = planar_poses(frame.poses)
    return poses


def compare(*, sliding_window):
    toy = sliding if sliding_window else batch
    timestamps = np.arange(0.0, np.nextafter(toy.TOTAL_TIME, np.inf), toy.TIME_STEP)
    references = reference_poses(timestamps, toy.ROBOT_START_POSES, toy.FORWARD_SPEEDS, toy.TURN_RATES)
    odometry = odometry_motions(references, toy.TIME_STEP, toy.ODOMETRY_BIAS_PER_SECOND)
    planar = np.ix_([0, 1, 5], [0, 1, 5])
    problem = gtsam_batch.Problem(
        timestamps, references, planar_poses(odometry).swapaxes(0, 1), toy.ROBOT_START_POSES + toy.INITIAL_OFFSETS,
        toy.ROBOT_OBSERVATIONS, toy.LANDMARKS_XY, toy.ANCHOR_ROBOT,
        toy.PRIOR_COVARIANCE[planar], toy.ODOMETRY_COVARIANCE[planar], toy.RANGE_BEARING_COVARIANCE,
    )
    window_size = sliding.WINDOW_SIZE if sliding_window else None
    iterations = sliding.MESSAGE_PASSES_PER_WINDOW if sliding_window else batch.ITERATIONS
    gtsam_example = gtsam_sliding if sliding_window else gtsam_batch
    my_gbp_example = my_gbp_sliding if sliding_window else my_gbp_batch

    gbp = solve_gbp(timestamps, sliding_window=sliding_window)
    gtsam_poses, full_graph, _ = gtsam_batch.solve_problem(
        problem, iterations=iterations, weight=gtsam_example.UPDATE_WEIGHT, window_size=window_size,
    )
    my_gbp_states, _ = solve_my_gbp(
        problem, iterations=iterations, eta_damping=my_gbp_example.ETA_DAMPING, window_size=window_size,
    )
    estimates = np.stack((gbp, gtsam_poses, planar_poses(my_gbp_states)))
    ground_truth = references[:, :, :2, 3].swapaxes(0, 1)
    squared_errors = np.sum((estimates[..., :2] - ground_truth)**2, axis=-1)

    mode = f"Sliding window ({window_size} timestamps, {iterations} iterations per window)" if sliding_window else (
        f"Full graph ({iterations} iterations)"
    )
    print(f"\n{mode} | {gbp.shape[0] * gbp.shape[1]} poses | {full_graph.size()} factors")
    print(f"{'Metric':<27} {'gsolver · GBP':>14} {'GTSAM':>14} {SOLVER_NAME:>14}")

    def print_metric(label, values, *, precision=".6f"):
        columns = " ".join(f"{value:>14{precision}}" for value in values)
        print(f"{label:<27} {columns}")

    print_metric("Overall XY RMSE (m)", np.sqrt(squared_errors.mean(axis=(1, 2))))
    for robot, errors in enumerate(squared_errors.mean(axis=1).T, start=1):
        print_metric(f"Robot {robot} XY RMSE (m)", np.sqrt(errors))

    def print_cost(label, graph, first=0):
        costs = [graph.error(gtsam_batch.graph_values(poses[first:], first)) for poses in estimates]
        print_metric(label, costs, precision=".12f")

    print_cost("Full graph cost", full_graph)
    if window_size is not None:
        first = max(0, len(timestamps) - window_size)
        final_graph = gtsam_batch.build_graph(problem, first, len(timestamps) - 1)
        print_cost("Final window cost", final_graph, first)


if __name__ == "__main__":
    compare(sliding_window=False)
