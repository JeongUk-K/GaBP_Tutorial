"""Compare gsolver, GTSAM batch, and single-graph GBP on UTIAS."""

from argparse import ArgumentParser, BooleanOptionalAction
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from util.plot_results import plot_full_graph_costs

HERE = Path(__file__).resolve().parent
SOLVERS = ("gsolver", "gtsam", "my_gbp")
LABELS = ("gsolver", "GTSAM batch", "GBP single graph")
SAVE_HISTORY = True


def main(*, history=SAVE_HISTORY):
    with TemporaryDirectory(prefix="utias-full-comparison-") as temporary:
        runs = []
        for solver in SOLVERS:
            metrics_path = Path(temporary) / f"{solver}.json"
            print(f"Running {solver}...", flush=True)
            started = perf_counter()
            subprocess.run(
                [sys.executable, str(HERE / solver / "main.py"), "--metrics-json", str(metrics_path),
                 "--sample-every", "1", "--output-dir", str(HERE / solver / "results" / "full"),
                 "--history" if history else "--no-history"],
                check=True,
            )
            total_seconds = perf_counter() - started
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            metrics["total_seconds"] = total_seconds
            runs.append(metrics)

    print(f"\n{'Metric':<29}" + "".join(f"{label:>19}" for label in LABELS))
    for label, key in (("Overall XY RMSE (m)", "rmse"), ("Full graph cost", "full_graph_cost"),
                       ("Iterations", "iterations_per_window"), ("Optimizer time (s)", "solve_seconds"),
                       ("Output time (s)", "output_seconds"), ("Total runtime (s)", "total_seconds")):
        print(f"{label:<29}" + "".join(f"{run[key]:>19.6g}" for run in runs))
    for robot in runs[0]["rmse_by_robot"]:
        print(f"{f'Robot {robot} XY RMSE (m)':<29}" + "".join(f"{run['rmse_by_robot'][robot]:>19.6g}" for run in runs))

    output = HERE / "results" / "full_graph_cost.png"
    plot_full_graph_costs(runs, output, solver_names=LABELS)
    print(f"Saved {output}")
    return runs


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--history", action=BooleanOptionalAction, default=SAVE_HISTORY)
    main(**vars(parser.parse_args()))
