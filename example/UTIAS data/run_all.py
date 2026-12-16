"""Compare UTIAS full-graph solvers and their CPU parallel execution modes."""

from argparse import ArgumentParser
import csv
import json
from math import isclose
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

from util.plot_results import plot_full_graph_costs, plot_full_graph_timing
from util.utias_data import PROBLEM_FILE


HERE = Path(__file__).resolve().parent
AVAILABLE_CPUS = tuple(sorted(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else ()

INTERNAL_ITERS = 2000  # 모든 구성에 동일하게 적용하는 로봇당 누적 내부 반복 횟수.
INTERNAL_ITERS_PER_EXCHANGE = 200  # 분할 그래프의 외부 교환 전 내부 반복 횟수.

THREAD_COUNTS = (1, min(8, len(AVAILABLE_CPUS) or os.cpu_count() or 1))  # 실행별 CPU 예산.
REPEATS = 3  # 각 구성의 실행 횟수.
OUTPUT_DIR = HERE / "results" / "run_all"
SOLVERS = {
    "gtsam": ("GTSAM batch", False),
    "gtsam_ADMM": ("GTSAM + ADMM", True),
    "my_gbp": ("GBP single graph", False),
    "my_gbp_multirobot": ("GBP multirobot", True),
}

MODE_FIELDS = ("solver", "threads")
GRAPH_FIELDS = ("graph_count", "pose_count", "factor_count", "local_steps_per_robot", "external_iterations")
MEASUREMENTS = (
    "full_graph_cost", "rmse", "build_seconds", "local_seconds",
    "exchange_seconds", "solve_seconds", "output_seconds", "wall_seconds",
)
TRIAL_FIELDS = (*MODE_FIELDS, "repeat", "cpu_ids", *GRAPH_FIELDS, *MEASUREMENTS)


def run_solver(solver, output, problem, *, threads, internal_iters, interval, history, solver_args=()):
    _, split = SOLVERS[solver]
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", str(HERE / solver / "main.py"), "--problem", str(problem),
        "--internal-iters", str(internal_iters), "--sample-every", "1", "--output-dir", str(output),
        "--history" if history else "--no-history",
        *solver_args,
    ]
    if history:
        command += ["--history-every", str(interval)]
    if split:
        command += ["--internal-iters-per-exchange", str(interval)]

    environment = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    environment.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    cpus = AVAILABLE_CPUS[:threads]
    log_path = output / "run.log"
    with log_path.open("w", encoding="utf-8") as log:
        if cpus:
            os.sched_setaffinity(0, cpus)
        try:
            started = perf_counter()
            process = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
            wall_seconds = perf_counter() - started
        finally:
            if cpus:
                os.sched_setaffinity(0, AVAILABLE_CPUS)
    if process.returncode:
        raise RuntimeError(f"{solver} exited with status {process.returncode}. See {log_path}")
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    metrics.update(solver=solver, threads=threads, cpu_ids=" ".join(map(str, cpus)), wall_seconds=wall_seconds)
    expected_rounds = internal_iters // interval if split else 0
    if (metrics["local_steps_per_robot"], metrics["external_iterations"]) != (internal_iters, expected_rounds):
        raise ValueError(f"{solver} reported an unexpected execution schedule. See {log_path}")
    return metrics


def save_comparison(trials, output, reference_threads):
    with (output / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trials)

    groups = {}
    for trial in trials:
        key = tuple(trial[field] for field in MODE_FIELDS)
        groups.setdefault(key, []).append(trial)
    summaries = []
    for key, group in groups.items():
        summary = dict(zip(MODE_FIELDS, key))
        summary["repeats"] = len(group)
        summary.update({field: group[0][field] for field in GRAPH_FIELDS})
        summary.update({field: median(trial[field] for trial in group) for field in MEASUREMENTS})
        summaries.append(summary)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=(*MODE_FIELDS, "repeats", *GRAPH_FIELDS, *MEASUREMENTS))
        writer.writeheader()
        writer.writerows(summaries)

    with (output / "full_graph_costs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((*MODE_FIELDS, "repeat", "internal_sweeps_per_robot", "full_graph_cost"))
        for trial in trials:
            key = tuple(trial[field] for field in (*MODE_FIELDS, "repeat"))
            writer.writerows((*key, step, cost) for step, cost in trial["iteration_costs"])

    references = [trial for trial in trials if trial["threads"] == reference_threads
                  and trial["repeat"] == 1]
    plot_full_graph_costs(
        references, output / "full_graph_cost.png", solver_names=[SOLVERS[trial["solver"]][0] for trial in references],
        linestyles=("-", "--", "-.", ":"), xlabel="Internal sweeps per robot",
        early_iters=20 if references[0]["local_steps_per_robot"] > 20 else None,
    )
    plot_full_graph_timing(summaries, output / "parallel_timing.png", solver_names=SOLVERS)
    print(f"Saved comparison to {output}")
    return summaries


def main(*, problem=PROBLEM_FILE, internal_iters=INTERNAL_ITERS,
         internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE, threads=THREAD_COUNTS,
         repeats=REPEATS, solvers=tuple(SOLVERS), history=False, output_dir=OUTPUT_DIR):
    if min(internal_iters, internal_iters_per_exchange, repeats) < 1:
        raise ValueError("Iteration and repeat counts must be positive")
    threads = sorted(set(threads))
    max_cpus = len(AVAILABLE_CPUS) or os.cpu_count() or 1
    if not threads or threads[0] < 1 or threads[-1] > max_cpus:
        raise ValueError(f"Thread counts must be between 1 and {max_cpus}")

    output_dir = Path(output_dir).resolve()
    problem = Path(problem).resolve()
    trials = []
    for thread_count in threads:
        for solver in dict.fromkeys(solvers):
            _, split = SOLVERS[solver]
            mode = "serial_robots" if split else "single_graph"
            for repeat in range(1, repeats + 1):
                output = output_dir / f"threads_{thread_count:02d}" / solver / mode / f"trial_{repeat:02d}"
                print(f"Running {solver} | {thread_count} threads | {mode} | trial {repeat}/{repeats}", flush=True)
                trial = run_solver(
                    solver, output, problem, threads=thread_count, internal_iters=internal_iters,
                    interval=internal_iters_per_exchange, history=history and repeat == 1,
                )
                trial["repeat"] = repeat
                if trials:
                    reference = trials[0]
                    comparable = ("pose_count", "factor_count")
                    if any(trial[field] != reference[field] for field in comparable) or not isclose(
                        trial["iteration_costs"][0][1], reference["iteration_costs"][0][1],
                        rel_tol=1e-9, abs_tol=1e-9,
                    ):
                        raise ValueError(f"Different initial problem for {solver}. See {output}")
                trials.append(trial)
    return save_comparison(trials, output_dir, reference_threads=threads[0])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=Path, default=PROBLEM_FILE)
    parser.add_argument("--internal-iters", type=int, default=INTERNAL_ITERS)
    parser.add_argument("--internal-iters-per-exchange", type=int, default=INTERNAL_ITERS_PER_EXCHANGE)
    parser.add_argument("--threads", type=int, nargs="+", default=THREAD_COUNTS)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--solvers", choices=tuple(SOLVERS), nargs="+", default=tuple(SOLVERS))
    parser.add_argument("--history", action="store_true", help="Save pose and GIF history for the first trial per mode.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    main(**vars(parser.parse_args()))
