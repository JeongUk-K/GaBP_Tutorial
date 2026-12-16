"""Run the two partitioned UTIAS full-graph solvers concurrently."""

from argparse import ArgumentParser, BooleanOptionalAction
import csv
import json
from math import isclose
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from util.plot_results import plot_full_graph_costs
from util.save_history import ROBOT_COST_CSV


HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "results" / "parallel_comparison"
SOLVERS = ("gtsam_ADMM", "my_gbp_multirobot")
LABELS = ("GTSAM + ADMM", "GBP multirobot")
EXTERNAL_ITERS = 30
INTERNAL_ITERS = 100


def run_solvers(commands, output_dir):
    processes = {}
    started = perf_counter()
    try:
        for solver, command in zip(SOLVERS, commands):
            solver_dir = output_dir / solver
            solver_dir.mkdir(parents=True, exist_ok=True)
            log_path = solver_dir / "run.log"
            with log_path.open("w", encoding="utf-8") as log:
                processes[solver] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            print(f"Started {solver}. Log: {log_path}", flush=True)
        for solver, process in processes.items():
            if process.wait():
                raise RuntimeError(f"{solver} exited with status {process.returncode}. "
                                   f"See {output_dir / solver / 'run.log'}")
        return perf_counter() - started
    finally:
        pending = [process for process in processes.values() if process.poll() is None]
        for process in pending:
            process.terminate()
        for process in pending:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def save_comparison(metrics, output_dir, external_iters, internal_iters):
    expected = list(range(external_iters + 1))
    histories = [result["external_iteration_costs"] for result in metrics]
    for name, result, history in zip(LABELS, metrics, histories):
        if (result["external_iterations"] != external_iters
                or result["local_steps_per_robot"] != external_iters * internal_iters
                or [i for i, _ in history] != expected):
            raise ValueError(f"{name} did not report the requested external iteration history")
    if not isclose(histories[0][0][1], histories[1][0][1], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("The solvers did not start with the same full-graph cost")

    rows = [
        ("External iterations", [external_iters] * len(metrics), "d"),
        ("Local sweeps per robot", [external_iters * internal_iters] * len(metrics), "d"),
        ("Overall XY RMSE (m)", [result["rmse"] for result in metrics], ".6f"),
    ]
    for robot in metrics[0]["rmse_by_robot"]:
        rows.append((f"Robot {robot} XY RMSE (m)", [result["rmse_by_robot"][robot] for result in metrics], ".6f"))
    for label, key, precision in (
        ("Full graph cost", "full_graph_cost", ".8g"),
        ("Optimizer time (s)", "solve_seconds", ".3f"),
        ("Output time (s)", "output_seconds", ".3f"),
    ):
        rows.append((label, [result[key] for result in metrics], precision))

    print(f"\n{'Metric':<27}" + "".join(f"{name:>17}" for name in LABELS))
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("metric", *LABELS))
        for label, values, precision in rows:
            print(f"{label:<27}" + "".join(f"{value:>17{precision}}" for value in values))
            writer.writerow((label, *values))

    with (output_dir / "external_iteration_cost.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("external_iteration", "gtsam_admm_cost", "my_gbp_cpp_cost"))
        for (iteration, admm_cost), (_, gbp_cost) in zip(*histories):
            writer.writerow((iteration, admm_cost, gbp_cost))
    with (output_dir / ROBOT_COST_CSV).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        for index, solver in enumerate(SOLVERS):
            with (output_dir / solver / ROBOT_COST_CSV).open(newline="", encoding="utf-8") as source:
                reader = csv.reader(source)
                header = next(reader)
                if index == 0:
                    writer.writerow(header)
                writer.writerows(reader)
    plot_full_graph_costs([{"iteration_costs": history} for history in histories],
                          output_dir / "full_graph_cost.png", solver_names=LABELS,
                          xlabel="External iteration", linestyles=("-", "--"))


def main(*, external_iters=EXTERNAL_ITERS, internal_iters=INTERNAL_ITERS,
         history=False, output_dir=OUTPUT_DIR):
    if external_iters < 1 or internal_iters < 1:
        raise ValueError("Both iteration counts must be positive")
    output_dir = Path(output_dir).resolve()
    print(f"Parallel full graph: {external_iters} external rounds, {internal_iters} local sweeps per round.")
    with TemporaryDirectory(prefix="utias-parallel-") as temporary:
        metrics_paths = [Path(temporary) / f"{solver}.json" for solver in SOLVERS]
        commands = [
            [sys.executable, "-u", str(HERE / solver / "main.py"),
             "--metrics-json", str(metrics_path), "--output-dir", str(output_dir / solver),
             "--history" if history else "--no-history", "--external-iters", str(external_iters),
             "--internal-iters-per-exchange", str(internal_iters), "--history-every", str(internal_iters),
             "--robot-costs"]
            for solver, metrics_path in zip(SOLVERS, metrics_paths)
        ]
        wall_seconds = run_solvers(commands, output_dir)
        metrics = [json.loads(path.read_text(encoding="utf-8")) for path in metrics_paths]
    save_comparison(metrics, output_dir, external_iters, internal_iters)
    print(f"\nConcurrent runtime (s): {wall_seconds:.3f}")
    print(f"Saved {output_dir}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--external-iters", type=int, default=EXTERNAL_ITERS)
    parser.add_argument("--internal-iters", type=int, default=INTERNAL_ITERS,
                        help="Local sweeps per robot per external round.")
    parser.add_argument("--history", action=BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.external_iters < 1 or args.internal_iters < 1:
        parser.error("Both iteration counts must be positive")
    main(**vars(args))
