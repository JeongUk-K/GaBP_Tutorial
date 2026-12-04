import json
import sys
from argparse import ArgumentParser, BooleanOptionalAction
from importlib import import_module
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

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

# UTIAS와 같은 CSV 형식과 출력 함수를 사용한다. 경로에 공백이 있어 import_module로 읽는다.
utias_history = import_module("example.UTIAS data.save_history")
utias_plots = import_module("example.UTIAS data.plot_results")
utias_comparison = import_module("example.UTIAS data.comparision_window")

# 실행 옵션: False이면 반복 CSV/GIF를 생략하고 최종 궤적과 cost 비교 그래프를 저장한다.
History_param = True


def solve_gbp(timestamps):
    poses = np.empty((len(timestamps), len(sliding.ROBOT_START_POSES), 3))
    for frame in sliding.simulate():
        if frame.message_pass == sliding.MESSAGE_PASSES_PER_WINDOW:
            first = np.searchsorted(timestamps, frame.timestamps[0])
            poses[first:first + len(frame.timestamps)] = planar_poses(frame.poses)
    return poses


def compare_full(problem, *, history):
    robot_count, step_count = problem.references.shape[:2]
    last = step_count - 1
    full_graph = gtsam_batch.build_graph(problem, 0, last)
    ground_truth = planar_poses(problem.references).swapaxes(0, 1)
    landmarks = np.column_stack((problem.landmarks_xy, np.zeros(len(problem.landmarks_xy))))
    robot_ids = tuple(range(1, robot_count + 1))
    metrics = []

    for solver, example in (("gsolver", batch), ("gtsam", gtsam_batch), ("my_gbp", my_gbp_batch)):
        print(f"\nRunning {solver}...", flush=True)
        started = perf_counter()
        timings = {}
        iterations = example.ITERATIONS
        if solver == "gsolver":
            graph, states = batch.build_graph()
            poses = [planar_poses(values.swapaxes(0, 1))
                     for values, _ in batch.solve(graph, states, timings=timings)]
        elif solver == "gtsam":
            _, _, frames = gtsam_batch.solve_problem(
                problem, iterations=iterations, weight=example.UPDATE_WEIGHT, history=True, timings=timings,
            )
            poses = [frame.poses for frame in frames]
        else:
            _, frames = solve_my_gbp(
                problem, iterations=iterations, eta_damping=example.ETA_DAMPING, history=True, timings=timings,
            )
            poses = [frame.poses for frame in frames]

        # 세 solver의 상태를 같은 비선형 그래프에서 평가한다.
        costs = [full_graph.error(gtsam_batch.graph_values(values)) for values in poses]
        squared_error = np.sum((poses[-1][..., :2] - ground_truth[..., :2])**2, axis=-1)
        rmse_by_robot = np.sqrt(squared_error.mean(axis=0))
        output_started = perf_counter()
        recorded = enumerate(poses) if history else [(iterations, poses[-1])]
        run_history = SimpleNamespace(
            timestamps=problem.timestamps, elapsed=problem.timestamps - problem.timestamps[0],
            robot_ids=robot_ids, landmark_ids=tuple(range(1, len(landmarks) + 1)), landmarks=landmarks,
            ground_truth=ground_truth, final_poses=poses[-1],
            frames=[utias_history.Frame(0, last, iteration, values, landmarks,
                                        costs[iteration], full_graph.size())
                    for iteration, values in recorded],
        )
        output_dir = Path(example.__file__).resolve().parent / "results" / "full"
        utias_plots.write_run_outputs(
            run_history, output_dir, solver=solver, solve_iter=iterations,
            fps=example.GIF_FPS, save_history=history, full_graph=True,
        )
        output_seconds = perf_counter() - output_started
        result = {
            "window_count": 1,
            "iterations_per_window": int(iterations),
            "solve_seconds": timings["solve_seconds"],
            "solve_ms_per_window": 1000 * timings["solve_seconds"],
            "output_seconds": output_seconds,
            "total_seconds": perf_counter() - started,
            "rmse_by_robot": dict(zip(map(str, robot_ids), rmse_by_robot.tolist())),
            "rmse": float(np.sqrt(squared_error.mean())),
            "full_graph_cost": float(costs[-1]),
            "iteration_costs": list(enumerate(costs)),
        }
        (output_dir / "metrics.json").write_text(json.dumps(result), encoding="utf-8")
        metrics.append(result)

        print(f"Toy example | {solver} | full graph | {iterations} iterations | {len(landmarks)} fixed landmarks")
        print(f"{'Robot':>5} {'Poses added':>12} {'Active':>7} {'Odometry':>10}"
              f" {'Robot obs.':>12} {'Landmark obs.':>15} {'XY RMSE (m)':>12}")
        for robot, rmse in enumerate(rmse_by_robot):
            robot_observations = step_count * sum(observer == robot for observer, _ in problem.robot_observations)
            print(f"{robot + 1:>5} {step_count:>12} {step_count:>7} {last:>10}"
                  f" {robot_observations:>12} {step_count * len(landmarks):>15} {rmse:>12.3f}")
        print(f"Saved {output_dir}")

    utias_comparison.print_comparison(*metrics, full_graph=True)
    print(f"\n{'Iteration':<34} {'gsolver':>14} {'GTSAM':>14} {SOLVER_NAME:>14}")
    for iteration in range(max(len(result["iteration_costs"]) for result in metrics)):
        columns = " ".join(
            f"{result['iteration_costs'][iteration][1]:>14.12f}"
            if iteration < len(result["iteration_costs"]) else f"{'-':>14}"
            for result in metrics
        )
        print(f"{iteration:<34} {columns}")
    output = Path(__file__).with_name("results") / "full_graph_cost.png"
    utias_plots.plot_full_graph_costs(metrics, output)
    print(f"Saved {output}")
    return metrics


def compare(*, sliding_window, history=History_param):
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
    if not sliding_window:
        return compare_full(problem, history=history)
    window_size = sliding.WINDOW_SIZE if sliding_window else None
    iterations = sliding.MESSAGE_PASSES_PER_WINDOW if sliding_window else batch.ITERATIONS
    gtsam_example = gtsam_sliding if sliding_window else gtsam_batch
    my_gbp_example = my_gbp_sliding if sliding_window else my_gbp_batch

    gbp = solve_gbp(timestamps)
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
    parser = ArgumentParser()
    parser.add_argument("--history", action=BooleanOptionalAction, default=History_param,
                        help="Save iteration CSVs and GIF in addition to the final trajectory PNG.")
    compare(sliding_window=False, history=parser.parse_args().history)
