import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def run_solver(solver, metrics_path):
    main_path = Path(__file__).resolve().parent / solver / "main.py"
    print(f"\nRunning {solver}...", flush=True)
    started = perf_counter()
    subprocess.run([sys.executable, str(main_path), "--metrics-json", str(metrics_path)], check=True)
    total_seconds = perf_counter() - started
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["total_seconds"] = total_seconds
    return metrics


def print_comparison(gsolver, gtsam):
    def row(label, left, right, spec=".3f"):
        print(f"{label:<34} {format(left, spec):>14} {format(right, spec):>14}")

    print(f"\n{'Metric':<34} {'gsolver':>14} {'GTSAM':>14}")
    row("Overall XY RMSE (m)", gsolver["rmse"], gtsam["rmse"], ".6f")
    for robot_id, rmse in gsolver["rmse_by_robot"].items():
        row(f"Robot {robot_id} XY RMSE (m)", rmse, gtsam["rmse_by_robot"][robot_id], ".6f")
    row("Final window cost", gsolver["final_window_cost"], gtsam["final_window_cost"], ".6g")
    row("Windows", gsolver["window_count"], gtsam["window_count"], "d")
    row("Iterations per window", gsolver["iterations_per_window"], gtsam["iterations_per_window"], "d")
    row("Optimizer time (s)", gsolver["solve_seconds"], gtsam["solve_seconds"])
    row("Optimizer time per window (ms)",
        gsolver["solve_ms_per_window"], gtsam["solve_ms_per_window"])
    row("CSV and plot time (s)", gsolver["output_seconds"], gtsam["output_seconds"])
    row("Total runtime (s)", gsolver["total_seconds"], gtsam["total_seconds"])


def main():
    with TemporaryDirectory(prefix="utias-comparison-") as directory:
        metrics_dir = Path(directory)
        gsolver = run_solver("gsolver", metrics_dir / "gsolver.json")
        gtsam = run_solver("gtsam", metrics_dir / "gtsam.json")
    print_comparison(gsolver, gtsam)


if __name__ == "__main__":
    main()
