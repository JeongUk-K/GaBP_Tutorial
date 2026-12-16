"""Benchmark UTIAS batch GBP once at each OpenMP thread count."""

from argparse import ArgumentParser
import csv
from math import isclose
import os
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from run_all import AVAILABLE_CPUS, GRAPH_FIELDS, run_solver
from util.utias_data import PROBLEM_FILE


THREAD_COUNTS = (1, 2, 4, 8)  # 실행마다 지정할 OpenMP 스레드 수.
INTERNAL_ITERS = 200  # 각 실행의 GBP 반복 횟수. batch GBP 기본값과 동일.
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "thread"
TIMING_FIELDS = (
    "threads", "cpu_ids", *GRAPH_FIELDS, "solve_seconds", "speedup_vs_1_thread",
    "build_seconds", "wall_seconds", "full_graph_cost", "rmse",
)


def plot_timing(rows, output, internal_iters):
    figure = Figure(figsize=(7.4, 4.5), dpi=160, layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    seconds = [row["solve_seconds"] for row in rows]
    bars = axis.bar([str(row["threads"]) for row in rows], seconds, color="#0072B2", width=0.55)
    axis.bar_label(bars, labels=[f"{value:.3f} s" for value in seconds], padding=4)
    axis.set(title=f"UTIAS batch GBP · {internal_iters} sweeps", xlabel="OpenMP threads",
             ylabel="Optimizer time [s]", ylim=(0, 1.17 * max(seconds)))
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    figure.savefig(output)


def main(*, problem=PROBLEM_FILE, internal_iters=INTERNAL_ITERS, output_dir=OUTPUT_DIR):
    if internal_iters < 1:
        raise ValueError("Internal iterations must be positive")
    available_cpus = len(AVAILABLE_CPUS) or os.cpu_count() or 1
    if max(THREAD_COUNTS) > available_cpus:
        raise ValueError(f"This comparison needs {max(THREAD_COUNTS)} CPUs, but only {available_cpus} are available")

    problem = Path(problem).resolve()
    output_dir = Path(output_dir).resolve()
    rows = []
    for threads in THREAD_COUNTS:
        print(f"Running batch GBP with {threads} OpenMP thread(s) for {internal_iters} sweeps", flush=True)
        output = output_dir / f"threads_{threads:02d}"
        row = run_solver("my_gbp", output, problem, threads=threads,
                         internal_iters=internal_iters, interval=internal_iters, history=False)
        reference = rows[0] if rows else row
        if any(row[field] != reference[field] for field in GRAPH_FIELDS) or not isclose(
            row["iteration_costs"][0][1], reference["iteration_costs"][0][1], rel_tol=1e-9, abs_tol=1e-9,
        ):
            raise RuntimeError(f"Inconsistent graph for {threads} threads. See {output / 'run.log'}")
        row["speedup_vs_1_thread"] = reference["solve_seconds"] / row["solve_seconds"]
        rows.append(row)
        print(f"  Optimizer {row['solve_seconds']:.3f} s | speedup {row['speedup_vs_1_thread']:.2f}x", flush=True)

    with (output_dir / "thread_timing.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TIMING_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    timing_plot = output_dir / "thread_timing.png"
    plot_timing(rows, timing_plot, internal_iters)
    print(f"Saved {timing_plot}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=Path, default=PROBLEM_FILE)
    parser.add_argument("--internal-iters", type=int, default=INTERNAL_ITERS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    main(**vars(parser.parse_args()))
