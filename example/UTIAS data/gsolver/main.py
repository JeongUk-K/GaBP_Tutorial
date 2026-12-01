from pathlib import Path
from time import perf_counter

import numpy as np

from build_graph import prepare_graph, se3_pose_covariances
from plot_results import write_run_outputs
from save_history import RunHistory, print_run_summary, run_solver_cli
from utias_data import load_problem_parameters, planar_pose


# Solver and output settings
solver_name = "gsolver · GBP"
solve_iter = 10  # 각 window에서의 반복 최적화 횟수
message_weight = 1  # 새 pose-to-factor 메시지의 가중치.
state_covariance = 0.1 * np.eye(12)  # Initial GBP covariance for pose and velocity.
out_of_plane_pose_std = 0.0001  # Standard deviation for z [m], roll and pitch [rad].
output_dir = Path(__file__).resolve().parent / "results"
gif_fps = 15
save_iteration_history = False


def main(*, history=save_iteration_history, metrics_path=None):
    if not isinstance(solve_iter, (int, np.integer)) or solve_iter < 1:
        raise ValueError("solve_iter must be a positive integer")

    window, dataset_parameters, pose_covariances = load_problem_parameters()
    graph_covariances = se3_pose_covariances(pose_covariances, out_of_plane_pose_std)

    builder = prepare_graph(
        state_covariance=state_covariance,
        **dataset_parameters,
        **graph_covariances,
    )
    result = builder.result

    def read_pose(robot_id, step):
        return planar_pose(result.robot_states[robot_id][step].mu.pose)

    run_history = RunHistory(
        result.timestamps, builder.robots, result.landmarks, builder.observations,
        **pose_covariances,
    )
    solve_seconds = 0.0
    odometry_count = 0
    try:
        for step, timestamp in enumerate(result.timestamps):
            cutoff = timestamp - window
            first_step = np.searchsorted(result.timestamps, cutoff)
            result.graph.prune_before(cutoff)
            connect_odometry = step > first_step
            builder.add_step(step, connect_odometry=connect_odometry)
            odometry_count += int(connect_odometry)
            if history:
                run_history.record(first_step, step, 0, read_pose)
            for iteration in range(1, solve_iter + 1):
                started = perf_counter()
                result.graph.iterate(message_weight)
                solve_seconds += perf_counter() - started
                if history:
                    run_history.record(first_step, step, iteration, read_pose)
        if not history:
            run_history.record_final(first_step, step, solve_iter, read_pose)
    finally:
        started = perf_counter()
        write_run_outputs(run_history, output_dir, solver=solver_name, solve_iter=solve_iter,
                          fps=gif_fps, save_history=history)
        output_seconds = perf_counter() - started

    print_run_summary(
        run_history, result.observation_counts, solver=solver_name, window=window, solve_iter=solve_iter,
        odometry_count=odometry_count, solve_seconds=solve_seconds, output_seconds=output_seconds,
        metrics_path=metrics_path,
    )
    return result


if __name__ == "__main__":
    run_solver_cli(main, default_history=save_iteration_history)
