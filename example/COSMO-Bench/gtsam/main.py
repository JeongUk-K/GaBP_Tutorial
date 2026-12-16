"""Run centralized batch Levenberg–Marquardt on a COSMO-Bench JRL file."""

from argparse import ArgumentParser, BooleanOptionalAction
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import gtsam

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE_DIR))

from build_graph import build_full_graph
from util.experiment import DATASET_DIR, RESULTS_DIR, load_dataset
from util.plot_result import plot_results
from util.save_history import position_rmse, save_results_csv


DATASET_FILE = DATASET_DIR / "wifi" / "ntu_r3_02_d02_n04_n13_wifi.jrl"
MAX_ITERS = 100  # Maximum number of LM iterations; GTSAM can terminate earlier.
RELATIVE_ERROR_TOL = 1e-8  # Relative cost reduction between optimizer iterations.
USE_OUTLIER = False  # True includes all factors, including benchmark-labeled outliers.
SOLVER = "GTSAM batch LM"


def main(*, dataset_path=DATASET_FILE, max_iters=MAX_ITERS, use_outlier=USE_OUTLIER, output_dir=None):
    if max_iters < 1:
        raise ValueError("Maximum iterations must be positive")
    dataset = load_dataset(dataset_path)
    result_folder = "gtsam_with_outliers" if use_outlier else "gtsam"
    output_dir = RESULTS_DIR / dataset.name / result_folder if output_dir is None else Path(output_dir)

    started = perf_counter()
    result = build_full_graph(dataset, use_outlier=use_outlier)
    build_seconds = perf_counter() - started
    graph, initial = result.graph, result.initial
    costs = {0: graph.error(initial)}

    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(max_iters)
    params.setRelativeErrorTol(RELATIVE_ERROR_TOL)

    def record_cost(iteration, _previous, current):
        costs[iteration] = current

    params.iterationHook = record_cost
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial, params)
    started = perf_counter()
    solution = optimizer.optimize()
    solve_seconds = perf_counter() - started
    iterations = optimizer.iterations()
    costs[iterations] = graph.error(solution)
    estimates = {key: solution.atPose3(key).matrix() for key in dataset.poses}

    save_results_csv(dataset, estimates, sorted(costs.items()), output_dir)
    mode = "all factors" if use_outlier else "labeled outliers excluded"
    plots = plot_results(output_dir, dataset_name=dataset.name, solver=f"{SOLVER} ({mode})")

    counts = Counter(observation.kind for observation in result.observations)
    excluded = len(dataset.observations) - len(result.observations)
    included_outliers = sum(observation.outlier for observation in result.observations)
    initial_rmse = position_rmse(dataset, {key: pose.initial for key, pose in dataset.poses.items()})
    final_rmse = position_rmse(dataset, estimates)
    print(f"{dataset.name} | {SOLVER}")
    print(f"{len(dataset.robots)} robots, {initial.size():,} poses, {graph.size():,} factors")
    print(", ".join(f"{kind} {count:,}" for kind, count in sorted(counts.items())))
    print(f"Labeled outliers: {included_outliers:,} included, {excluded:,} excluded")
    print(f"Cost {costs[0]:,.6f} → {costs[iterations]:,.6f} in {iterations} iterations")
    print(f"3D position RMSE (dataset frame) {initial_rmse:.4f} → {final_rmse:.4f} m")
    print(f"Graph build {build_seconds:.3f} s | Optimization {solve_seconds:.3f} s")
    print(f"CSV output {output_dir}")
    for path in plots:
        print(f"Saved {path}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_FILE, help="Input COSMO-Bench JRL file.")
    parser.add_argument("--max-iters", type=int, default=MAX_ITERS, help="Maximum number of LM iterations.")
    parser.add_argument("--use-outlier", action=BooleanOptionalAction, default=USE_OUTLIER,
                        help="Include factors labeled as outliers by the benchmark.")
    parser.add_argument("--output-dir", type=Path, help="Directory for CSVs and plots.")
    args = parser.parse_args()
    if args.max_iters < 1:
        parser.error("--max-iters must be positive")
    main(dataset_path=args.dataset, max_iters=args.max_iters, use_outlier=args.use_outlier,
         output_dir=args.output_dir)
