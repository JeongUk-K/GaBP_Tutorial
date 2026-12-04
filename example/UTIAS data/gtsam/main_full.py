from pathlib import Path
from time import perf_counter

import numpy as np

from build_sliding_window_graph import pose_key
from buid_full_graph import build_full_graph
from main_sliding_window import gauss_newton_delta
from plot_results import write_run_outputs
from save_history import RunHistory, print_run_summary, run_solver_cli
from utias_data import load_problem_parameters


# Solver and output settings
solver_name = "GTSAM · Weighted Gauss-Newton"
solve_iter = 200  # Gauss-Newton iterations on the full graph.
update_weight = 1  # Fraction of each Gauss-Newton step to apply.
output_dir = Path(__file__).resolve().parent / "results" / "full"
gif_fps = 15
save_iteration_history = True


def main(*, history=save_iteration_history, metrics_path=None):
    if not isinstance(solve_iter, (int, np.integer)) or solve_iter < 1:
        raise ValueError("solve_iter must be a positive integer")
    if not 0 < update_weight <= 1:
        raise ValueError("update_weight must be in (0, 1]")

    _, dataset_parameters, pose_covariances = load_problem_parameters()
    builder = build_full_graph(**dataset_parameters, **pose_covariances)
    result = builder.result
    last_step = len(result.timestamps) - 1
    values = result.values
    run_history = RunHistory(
        result.timestamps, builder.data.robots, result.landmarks, builder.data.observations,
        record_costs=metrics_path is not None,
        **pose_covariances,
    )

    def record(iteration, *, keep_frame):
        run_history.record(
            0, last_step, iteration,
            lambda robot_id, pose_step: values.atVector(pose_key(robot_id, pose_step)),
            keep_frame=keep_frame,
        )

    record_iterations = history or metrics_path is not None
    solve_seconds = 0.0
    try:
        if record_iterations:
            record(0, keep_frame=history)
        for iteration in range(1, solve_iter + 1):
            started = perf_counter()
            delta = gauss_newton_delta(result.graph, values)
            values = values.retract(delta.scale(update_weight))
            solve_seconds += perf_counter() - started
            if record_iterations or iteration == solve_iter:
                record(iteration, keep_frame=history or iteration == solve_iter)
        builder.store_estimate(values)
    finally:
        started = perf_counter()
        write_run_outputs(run_history, output_dir, solver=solver_name, solve_iter=solve_iter,
                          fps=gif_fps, save_history=history, full_graph=True)
        output_seconds = perf_counter() - started

    print_run_summary(
        run_history, result.observation_counts, solver=solver_name, window=None, solve_iter=solve_iter,
        odometry_count=last_step, solve_seconds=solve_seconds, output_seconds=output_seconds,
        metrics_path=metrics_path,
    )
    return result


if __name__ == "__main__":
    run_solver_cli(main, default_history=save_iteration_history)
