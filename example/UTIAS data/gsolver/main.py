from pathlib import Path
from time import perf_counter

import numpy as np

from build_graph import prepare_graph
from plot_results import plot_iterations, plot_trajectory
from save_history import RunHistory, print_run_summary, run_solver_cli, save_results_csv
from utias_data import load_problem_parameters, planar_pose


# Solver and output settings
solver_name = "gsolver · GBP"
solve_iter = 10  # 각 window에서의 반복 최적화 횟수
message_weight = 0.25  # 새 pose-to-factor 메시지의 가중치.
state_covariance = 0.1 * np.eye(12)  # Initial GBP covariance for pose and velocity.
out_of_plane_pose_std = 0.0001  # Standard deviation for z [m], roll and pitch [rad].
output_dir = Path(__file__).resolve().parent / "results"
gif_fps = 15


def main(*, metrics_path=None):
    if not isinstance(solve_iter, (int, np.integer)) or solve_iter < 1:
        raise ValueError("solve_iter must be a positive integer")

    window, dataset_parameters, pose_covariances = load_problem_parameters()
    # GBP uses tangent order [tx, ty, tz, rx, ry, rz].
    planar = np.ix_([0, 1, 5], [0, 1, 5])
    graph_covariances = {}
    for name, covariance in pose_covariances.items():
        full_covariance = out_of_plane_pose_std**2 * np.eye(6)
        full_covariance[planar] = covariance
        graph_covariances[name] = full_covariance

    builder = prepare_graph(
        state_covariance=state_covariance,
        **dataset_parameters,
        **graph_covariances,
    )
    result = builder.result

    def read_pose(robot_id, step):
        return planar_pose(result.robot_states[robot_id][step].mu.pose)

    history = RunHistory(
        result.timestamps, builder.robots, result.landmarks, builder.observations,
        **pose_covariances,
    )
    solve_seconds = 0.0
    try:
        for step, timestamp in enumerate(result.timestamps):
            cutoff = timestamp - window
            first_step = np.searchsorted(result.timestamps, cutoff)
            result.graph.prune_before(cutoff)
            builder.add_step(step, connect_odometry=step > first_step)
            history.record(first_step, step, 0, read_pose)
            for iteration in range(1, solve_iter + 1):
                started = perf_counter()
                result.graph.iterate(message_weight)
                solve_seconds += perf_counter() - started
                history.record(first_step, step, iteration, read_pose)
    finally:
        started = perf_counter()
        if save_results_csv(history, output_dir):
            plot_trajectory(output_dir, solver=solver_name)
            plot_iterations(output_dir, solver=solver_name, solve_iter=solve_iter, fps=gif_fps)
        output_seconds = perf_counter() - started

    print_run_summary(
        history, result.observation_counts, solver=solver_name, window=window, solve_iter=solve_iter,
        solve_seconds=solve_seconds, output_seconds=output_seconds, metrics_path=metrics_path,
    )
    return result


if __name__ == "__main__":
    run_solver_cli(main)
