from pathlib import Path
from time import perf_counter

import gtsam
import numpy as np

from build_sliding_window_graph import pose_key, prepare_graph
from plot_results import write_run_outputs
from save_history import RunHistory, print_run_summary, run_solver_cli
from utias_data import load_problem_parameters


# Solver and output settings
solver_name = "GTSAM · Weighted Gauss-Newton"
solve_iter = 10  # Gauss-Newton iterations per window.
update_weight = 1  # Fraction of each Gauss-Newton step to apply.
output_dir = Path(__file__).resolve().parent / "results"
gif_fps = 15
save_iteration_history = False


def gauss_newton_delta(graph, values):
    linear_graph = graph.linearize(values)
    try:
        delta = linear_graph.optimize()
    except RuntimeError as error:
        if "Indeterminate linear system" not in str(error):
            raise
    else:
        if np.isfinite(delta.norm()):
            return delta

    # A window without enough reference observations may have unconstrained directions.
    keys = linear_graph.keyVector()
    jacobian, rhs = linear_graph.jacobian(gtsam.Ordering(keys))
    step = np.linalg.lstsq(jacobian, rhs, rcond=None)[0]
    delta = gtsam.VectorValues()
    dimensions = values.dims()
    offset = 0
    for key in keys:
        end = offset + dimensions[key]
        delta.insert(key, step[offset:end])
        offset = end
    return delta


def main(*, history=save_iteration_history, metrics_path=None):
    if not isinstance(solve_iter, (int, np.integer)) or solve_iter < 1:
        raise ValueError("solve_iter must be a positive integer")
    if not 0 < update_weight <= 1:
        raise ValueError("update_weight must be in (0, 1]")

    window, dataset_parameters, pose_covariances = load_problem_parameters()
    builder = prepare_graph(**dataset_parameters, **pose_covariances)
    result = builder.result
    run_history = RunHistory(
        result.timestamps, builder.data.robots, result.landmarks, builder.data.observations,
        **pose_covariances,
    )

    def record(first_step, step, iteration, values):
        run_history.record(
            first_step, step, iteration,
            lambda robot_id, pose_step: values.atVector(pose_key(robot_id, pose_step)),
        )

    solve_seconds = 0.0
    odometry_count = 0
    try:
        for step, timestamp in enumerate(result.timestamps):
            first_step = np.searchsorted(result.timestamps, timestamp - window)
            builder.add_step(step, first_step=first_step)
            odometry_count += int(step > first_step)
            values = result.values
            if history:
                record(first_step, step, 0, values)
            for iteration in range(1, solve_iter + 1):
                started = perf_counter()
                delta = gauss_newton_delta(result.graph, values)
                values = values.retract(delta.scale(update_weight))
                solve_seconds += perf_counter() - started
                if history:
                    record(first_step, step, iteration, values)
            builder.store_estimate(values)
        if not history:
            run_history.record_final(
                first_step, step, solve_iter,
                lambda robot_id, pose_step: result.robot_states[robot_id][pose_step],
            )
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
