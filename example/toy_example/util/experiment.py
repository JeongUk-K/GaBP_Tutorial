"""Evaluate every toy solver with the same full-graph objective."""

from argparse import ArgumentParser, BooleanOptionalAction
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from example.toy_example.util.geometry import planar_poses, pose_error, quadratic_cost, range_bearing, rotate_to_local, wrap
from example.toy_example.util.plot_results import Frame, write_run_outputs

RESULTS = Path(__file__).resolve().parents[1] / "results"


def make_objective(problem):
    anchor = problem.anchor_robot
    prior = planar_poses(problem.references[anchor, 0])
    prior_precision, odom_precision, observation_precision = (
        np.linalg.inv(covariance) for covariance in (
            problem.prior_covariance, problem.odometry_covariance, problem.range_bearing_covariance,
        )
    )
    observations = [
        (step, observer, target, target_xy, range_bearing(reference[observer], target_xy))
        for step, reference in enumerate(problem.references.swapaxes(0, 1))
        for observer, target, target_xy in (
            [(i, j, reference[j, :2, 3]) for i, j in problem.robot_observations]
            + [(i, None, landmark) for i in range(len(reference)) for landmark in problem.landmarks_xy]
        )
    ]
    factor_count = 1 + len(problem.motions) * len(problem.initial_poses) + len(observations)

    def cost(poses):
        if not np.isfinite(poses).all():
            return float("nan")
        total = quadratic_cost(pose_error(poses[0, anchor], prior), prior_precision)
        delta = np.diff(poses, axis=0)
        translation = rotate_to_local(delta[..., :2], poses[:-1, :, 2])
        odometry = np.concatenate((translation, delta[..., 2:3]), axis=-1)
        total += quadratic_cost(pose_error(odometry, problem.motions), odom_precision)
        for step, observer, target, target_xy, measurement in observations:
            pose = poses[step, observer]
            xy = poses[step, target, :2] if target is not None else target_xy
            dx, dy = xy - pose[:2]
            distance = np.hypot(dx, dy)
            if distance >= 1e-9:
                residual = np.array([distance - measurement[0],
                                     wrap(np.arctan2(dy, dx) - pose[2] - measurement[1])])
                total += quadratic_cost(residual, observation_precision)
        return float(total)

    return cost, factor_count


def run_full(problem, iterate_internal, read_poses, *, solver, output_dir, internal_iters=None,
             iterate_external=None, internal_iters_per_exchange=None, external_iters=None, history=False):
    """Exchange once after each complete block of local sweeps."""
    split = iterate_external is not None
    if split and (internal_iters_per_exchange is None or internal_iters_per_exchange < 1):
        raise ValueError("Internal sweeps per exchange must be positive")
    if internal_iters is not None and external_iters is not None:
        raise ValueError("Specify either an internal sweep budget or an external round budget")
    if internal_iters is None:
        if not split or external_iters is None or external_iters < 1:
            raise ValueError("An external round budget must be positive and requires a split graph")
        internal_budget = external_iters * internal_iters_per_exchange
        external_budget = external_iters
    else:
        if internal_iters < 1:
            raise ValueError("The internal sweep budget must be positive")
        internal_budget = internal_iters
        external_budget = internal_budget // internal_iters_per_exchange if split else 0

    started = perf_counter()
    ground_truth = planar_poses(problem.references.swapaxes(0, 1))
    robot_ids = tuple(range(1, ground_truth.shape[1] + 1))
    cost, factor_count = make_objective(problem)
    trace = []
    frames = {}
    sweep_costs, exchange_costs = {}, {}
    local_step = external_step = 0
    solve_seconds = 0.0
    consensus = None

    def record(phase):
        poses = read_poses()
        value = cost(poses)
        trace.append((phase, local_step, external_step, value))
        sweep_costs[local_step] = value
        if phase != "internal":
            exchange_costs[external_step] = value
        if history or (local_step == internal_budget and external_step == external_budget):
            frames[local_step] = Frame(0, len(poses) - 1, local_step, poses, cost=value)

    print(f"{solver} | {len(robot_ids) if split else 1} graph(s) | "
          f"{ground_truth.shape[0]} poses per robot | {factor_count} factors")
    print(f"{internal_budget} internal sweeps per robot | {external_budget} external rounds")
    record("initial")
    for local_step in range(1, internal_budget + 1):
        solve_start = perf_counter()
        iterate_internal()
        solve_seconds += perf_counter() - solve_start
        record("internal")
        if split and local_step % internal_iters_per_exchange == 0:
            solve_start = perf_counter()
            consensus = iterate_external()
            solve_seconds += perf_counter() - solve_start
            external_step += 1
            record("external")

    output_started = perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "iteration_costs.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("phase", "internal_sweeps_per_robot", "external_rounds", "full_graph_cost"))
        writer.writerows(trace)
    final = frames[local_step]
    squared_error = np.sum((final.poses[..., :2] - ground_truth[..., :2])**2, axis=-1)
    write_run_outputs(problem, ground_truth, list(frames.values()), factor_count, output_dir, solver=solver,
                      history=history)
    metrics = dict(window_count=1, graph_count=len(robot_ids) if split else 1, factor_count=factor_count,
                   iterations_per_window=external_step if split else local_step, local_steps_per_robot=local_step,
                   external_iterations=external_step, parallel_robot_updates=False,
                   internal_iters_per_exchange=internal_iters_per_exchange, solve_seconds=solve_seconds,
                   solve_ms_per_window=1000 * solve_seconds, output_seconds=perf_counter() - output_started,
                   total_seconds=perf_counter() - started, rmse=float(np.sqrt(squared_error.mean())),
                   rmse_by_robot=dict(zip(map(str, robot_ids), np.sqrt(squared_error.mean(axis=0)).tolist())),
                   full_graph_cost=final.cost, iteration_costs=list(sweep_costs.items()),
                   external_iteration_costs=list(exchange_costs.items()))
    if consensus is not None:
        metrics["primal_residual"], metrics["dual_residual"] = consensus
        print(f"ADMM residuals | primal={consensus[0]:.6g} | dual={consensus[1]:.6g}")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Full graph cost {trace[0][-1]:.9g} -> {final.cost:.9g} | XY RMSE {metrics['rmse']:.6f} m "
          f"| solve time {solve_seconds:.3f} s")
    print(f"Saved {output_dir}")
    return metrics


def run_cli(main, *, internal_iters=None, internal_iters_per_exchange=None, external_iters=None, **parameters):
    parser = ArgumentParser()
    if internal_iters_per_exchange is None:
        parser.add_argument("--internal-iters", type=int, default=internal_iters, help="Total internal sweeps.")
    else:
        parser.add_argument("--internal-iters-per-exchange", type=int, default=internal_iters_per_exchange,
                            help="Internal sweeps per robot before each exchange.")
        budget = parser.add_mutually_exclusive_group()
        budget.add_argument("--internal-iters", type=int, help="Total internal sweeps per robot.")
        budget.add_argument("--external-iters", type=int, help=f"Total external exchanges (default: {external_iters}).")
    for name, default in parameters.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    parser.add_argument("--history", action=BooleanOptionalAction, default=False, help="Save pose history and GIF.")
    parser.add_argument("--output-dir", type=Path)
    main(**{key: value for key, value in vars(parser.parse_args()).items() if value is not None})


def save_comparison(results, output_dir, *, by_external=False):
    from example.toy_example.util.plot_results import plot_full_graph_costs

    fields = ("graph_count", "internal_iters_per_exchange", "local_steps_per_robot", "external_iterations",
              "full_graph_cost", "rmse", "solve_seconds")
    with (output_dir / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("solver", *fields))
        writer.writerows((name, *(result[field] for field in fields)) for name, result in results.items())
    cost_key = "external_iteration_costs" if by_external else "iteration_costs"
    counter = "external_rounds" if by_external else "internal_sweeps_per_robot"
    with (output_dir / "full_graph_costs.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("solver", counter, "full_graph_cost"))
        for name, result in results.items():
            writer.writerows((name, step, value) for step, value in result[cost_key])
    output = output_dir / "full_graph_cost.png"
    plot_full_graph_costs(
        [{"iteration_costs": result[cost_key]} for result in results.values()], output,
        solver_names=results, xlabel="External rounds" if by_external else "Internal sweeps per robot",
    )
    print(f"Saved comparison to {output_dir}")
    return results
