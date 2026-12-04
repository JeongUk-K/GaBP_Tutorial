from pathlib import Path
from time import perf_counter

import numpy as np

from build_full_graph import build_full_graph
from plot_results import write_run_outputs
from save_history import RunHistory, print_run_summary, run_solver_cli
from utias_data import load_problem_parameters


# Solver and output settings
solver_name = "my_gbp_cpp · GBP"
solve_iter = 200  # 전체 그래프에서의 GBP 반복 횟수.
eta_damping = 0.0  # 팩터 메시지의 정보벡터에 섞는 이전 값의 비율.
update_weight = 1  # 전체 그래프에서 접공간 자세 증분의 반영 비율.
initial_state_covariance = 0.1 * np.eye(3)  # 새 자세가 보내는 초기 메시지 공분산.
weak_prior_std = 1e3  # 정칙화용 변수 prior의 표준편차.
output_dir = Path(__file__).resolve().parent / "results" / "full"
gif_fps = 15
save_iteration_history = False


def main(*, history=save_iteration_history, metrics_path=None):
    if not isinstance(solve_iter, (int, np.integer)) or solve_iter < 1:
        raise ValueError("solve_iter must be a positive integer")

    _, dataset_parameters, pose_covariances = load_problem_parameters()
    builder = build_full_graph(
        eta_damping=eta_damping, weak_prior_std=weak_prior_std,
        initial_state_covariance=initial_state_covariance,
        **dataset_parameters,
        **pose_covariances,
    )
    result = builder.result
    last_step = len(result.timestamps) - 1

    run_history = RunHistory(
        result.timestamps, builder.data.robots, result.landmarks, builder.data.observations,
        record_costs=metrics_path is not None,
        **pose_covariances,
    )
    record_iterations = history or metrics_path is not None
    solve_seconds = 0.0
    try:
        if record_iterations:
            run_history.record(0, last_step, 0, builder.read_pose, keep_frame=history)
        for iteration in range(1, solve_iter + 1):
            started = perf_counter()
            result.graph.synchronous_iteration(update_weight=update_weight)
            solve_seconds += perf_counter() - started
            if record_iterations or iteration == solve_iter:
                run_history.record(0, last_step, iteration, builder.read_pose,
                                   keep_frame=history or iteration == solve_iter)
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
