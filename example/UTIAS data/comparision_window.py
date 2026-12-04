import json
import subprocess
import sys
from argparse import ArgumentParser, BooleanOptionalAction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

History_param = True


def run_solver(solver, metrics_path, *, history=None, full_graph=False):
    if full_graph:
        main_name = "main_full.py"
    else:
        main_name = "main.py" if solver == "gsolver" else "main_sliding_window.py"
    main_path = Path(__file__).resolve().parent / solver / main_name
    command = [sys.executable, str(main_path), "--metrics-json", str(metrics_path)]
    if history is not None:
        command.append("--history" if history else "--no-history")
    print(f"\nRunning {solver}...", flush=True)
    started = perf_counter()
    subprocess.run(command, check=True)
    total_seconds = perf_counter() - started
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["total_seconds"] = total_seconds
    return metrics


def print_comparison(gsolver, gtsam, my_gbp, *, full_graph=False):
    solvers = (gsolver, gtsam, my_gbp)

    def row(label, key, spec=".3f", robot_id=None):
        values = [solver[key] if robot_id is None else solver[key][robot_id] for solver in solvers]
        columns = " ".join(f"{format(value, spec):>14}" for value in values)
        print(f"{label:<34} {columns}")

    print(f"\n{'Metric':<34} {'gsolver':>14} {'GTSAM':>14} {'my_gbp_cpp':>14}")
    row("Overall XY RMSE (m)", "rmse", ".6f")
    for robot_id in gsolver["rmse_by_robot"]:
        row(f"Robot {robot_id} XY RMSE (m)", "rmse_by_robot", ".6f", robot_id=robot_id)
    row("Full graph cost", "full_graph_cost", ".6g")
    if not full_graph:
        row("Windows", "window_count", "d")
    iteration_label = "Iterations" if full_graph else "Iterations per window"
    row(iteration_label, "iterations_per_window", "d")
    row("Optimizer time (s)", "solve_seconds")
    if not full_graph:
        row("Optimizer time per window (ms)", "solve_ms_per_window")
    row("Output time (s)", "output_seconds")
    row("Total runtime (s)", "total_seconds")


def main(*, history=History_param, full_graph=False):
    with TemporaryDirectory(prefix="utias-comparison-") as directory:
        metrics_dir = Path(directory)
        metrics = [run_solver(solver, metrics_dir / f"{solver}.json", history=history, full_graph=full_graph)
                   for solver in ("gsolver", "gtsam", "my_gbp")]
    print_comparison(*metrics, full_graph=full_graph)
    return metrics


def run_cli(*, full_graph=False):
    parser = ArgumentParser()
    parser.add_argument("--history", action=BooleanOptionalAction, default=History_param,
                        help="Override iteration history output for all solvers.")
    return main(history=parser.parse_args().history, full_graph=full_graph)


if __name__ == "__main__":
    run_cli()
