"""Run UTIAS full-graph variants on comparable iteration budgets."""

from argparse import ArgumentParser, BooleanOptionalAction
import csv
import json
from operator import index
from pathlib import Path
from time import perf_counter

from util.plot_results import write_run_outputs
from util.save_history import RobotCostHistory, RunHistory, print_run_summary
from util.utias_data import PROBLEM_FILE


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def positive_count(value, name):
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def split_budget(internal_iters, external_iters, interval, default_external_iters):
    interval = positive_count(interval, "Internal iterations per exchange")
    if internal_iters is not None:
        if external_iters is not None:
            raise ValueError("Specify one iteration budget")
        return positive_count(internal_iters, "Internal iterations"), interval
    rounds = default_external_iters if external_iters is None else external_iters
    return positive_count(rounds, "External iterations") * interval, interval


def run_full(data, covariances, read_pose, advance, *, solver, output_dir, internal_iters, sample_every,
             history, metrics_path, build_seconds, exchange=None, exchange_every=None, history_every=None,
             read_local_cost=None):
    internal_iters = positive_count(internal_iters, "Internal iterations")
    sample_every = positive_count(sample_every, "Cost sampling interval")
    if exchange is not None:
        exchange_every = positive_count(exchange_every, "Internal iterations per exchange")
    if history_every is not None:
        history_every = positive_count(history_every, "Pose history interval")
    run = RunHistory(data.timestamps, data.robots, data.landmarks, data.observations, **covariances)
    robot_costs = None
    if read_local_cost is not None:
        robot_costs = RobotCostHistory(run, solver, read_pose, read_local_cost)
        sample_every = 1
    last = len(data.timestamps) - 1
    trace = []
    local_seconds = exchange_seconds = 0.0
    sweeps = rounds = last_exchange = 0
    residuals = None

    def record(phase, keep_frame):
        cost, factor_count = run.record(0, last, sweeps, read_pose, keep_frame=keep_frame)
        primal, dual = residuals if phase == "external" and residuals is not None else (None, None)
        trace.append((phase, sweeps, rounds, cost, factor_count, local_seconds, exchange_seconds, primal, dual))
        if robot_costs is not None:
            robot_costs.record(phase, rounds + (phase == "internal"), sweeps - last_exchange)

    record("initial", history)
    while sweeps < internal_iters:
        block = min(sample_every - sweeps % sample_every, internal_iters - sweeps)
        if exchange is not None:
            block = min(block, exchange_every - sweeps % exchange_every)
        if history and history_every is not None:
            block = min(block, history_every - sweeps % history_every)
        started = perf_counter()
        advance(block)
        local_seconds += perf_counter() - started
        sweeps += block
        exchange_due = exchange is not None and sweeps % exchange_every == 0
        keep_frame = sweeps == internal_iters or (history and (history_every is None or sweeps % history_every == 0))
        record("internal", keep_frame and not exchange_due)
        if exchange_due:
            started = perf_counter()
            residuals = exchange()
            exchange_seconds += perf_counter() - started
            rounds += 1
            record("external", keep_frame)
            last_exchange = sweeps

    output_dir = Path(output_dir)
    output_started = perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "iteration_costs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("phase", "internal_sweeps_per_robot", "external_rounds", "full_graph_cost", "factor_count",
                         "local_seconds", "exchange_seconds", "primal_residual", "dual_residual"))
        writer.writerows(trace)
    if robot_costs is not None:
        robot_costs.save(output_dir)
        print(f"Robot cost evaluation: {robot_costs.evaluation_seconds:.3f} s")
    write_run_outputs(run, output_dir, solver=solver, solve_iter=sweeps, fps=15, save_history=history, full_graph=True)
    metrics = print_run_summary(
        run, data.observation_counts, solver=solver, window=None, solve_iter=sweeps, odometry_count=last,
        solve_seconds=local_seconds + exchange_seconds, output_seconds=perf_counter() - output_started,
    )
    costs_by_sweep = {row[1]: row[3] for row in trace}
    metrics.update(
        iteration_costs=list(costs_by_sweep.items()),
        external_iteration_costs=[(row[2], row[3]) for row in trace if row[0] in ("initial", "external")],
        graph_count=len(run.robot_ids) if exchange is not None else 1,
        pose_count=len(run.robot_ids) * len(data.timestamps), factor_count=trace[0][4],
        local_steps_per_robot=sweeps, external_iterations=rounds,
        local_seconds=local_seconds, exchange_seconds=exchange_seconds,
        build_seconds=build_seconds,
    )
    if residuals is not None:
        metrics["primal_residual"], metrics["dual_residual"] = residuals

    path = Path(metrics_path) if metrics_path is not None else output_dir / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Local sweeps per robot: {sweeps} | external rounds: {rounds} | saved {output_dir}")
    return metrics


def run_cli(main, *, internal_iters=None, sample_every=None, internal_iters_per_exchange=None,
            external_iters=None, rho=None, covariance_weights=None, default_history=False,
            eta_damping=None, update_weight=None):
    parser = ArgumentParser()
    parser.add_argument("--sample-every", type=int, default=sample_every,
                        help="Record cost every N internal iterations.")
    parser.add_argument("--history-every", type=int, help="Save a pose frame every N internal iterations with --history.")
    if internal_iters_per_exchange is None:
        parser.add_argument("--internal-iters", type=int, default=internal_iters)
    else:
        budget = parser.add_mutually_exclusive_group()
        budget.add_argument("--internal-iters", type=int, help="Total internal sweeps per robot.")
        budget.add_argument("--external-iters", type=int, help=f"External exchanges (default: {external_iters}).")
        parser.add_argument("--internal-iters-per-exchange", type=int, default=internal_iters_per_exchange)
        parser.add_argument("--robot-costs", action="store_true", help="Save per-robot costs at each update.")
    if rho is not None:
        parser.add_argument("--rho", type=float, default=rho)
    if covariance_weights is not None:
        parser.add_argument("--covariance-weights", action=BooleanOptionalAction, default=covariance_weights,
                            help="Use fixed consensus weights from local XY marginal covariances.")
    if eta_damping is not None:
        parser.add_argument("--eta-damping", type=float, default=eta_damping,
                            help="Weight of the previous factor message for eta and Lambda.")
    if update_weight is not None:
        parser.add_argument("--update-weight", type=float, default=update_weight,
                            help="Fraction of the tangent-space pose increment to apply.")
    parser.add_argument("--problem", type=Path, default=PROBLEM_FILE)
    parser.add_argument("--history", action=BooleanOptionalAction, default=default_history)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--metrics-json", type=Path, dest="metrics_path")
    main(**{key: value for key, value in vars(parser.parse_args()).items() if value is not None})
