"""Run centralized batch GBP on a COSMO-Bench JRL file."""

from argparse import ArgumentParser, BooleanOptionalAction
from collections import Counter
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXAMPLE_DIR), str(EXAMPLE_DIR.parents[1])]

from build_graph import build_full_graph
from util.experiment import DATASET_DIR, RESULTS_DIR, load_dataset
from util.plot_result import plot_results
from util.save_history import position_rmse, save_results_csv


DATASET_FILE = DATASET_DIR / "wifi" / "ntu_r3_02_d02_n04_n13_wifi.jrl"
MAX_ITERS = 10000  # Number of synchronous GBP sweeps.
ETA_DAMPING = 0.3  # Fraction of the previous factor message retained in the new message.   0: all new message, 1: all previous message.
UPDATE_WEIGHT = 0.7  # Fraction of the tangent pose increment applied per sweep.
USE_OUTLIER = False  # True includes all factors, including benchmark-labeled outliers.
SOLVER = "my_gbp batch"


def main(*, dataset_path=DATASET_FILE, max_iters=MAX_ITERS, use_outlier=USE_OUTLIER,
         eta_damping=ETA_DAMPING, update_weight=UPDATE_WEIGHT, output_dir=None):
    if max_iters < 1:
        raise ValueError("Maximum iterations must be positive")
    if not 0 <= eta_damping < 1:
        raise ValueError("Message damping must be in [0, 1)")
    if not 0 < update_weight <= 1:
        raise ValueError("Update weight must be in (0, 1]")

    dataset = load_dataset(dataset_path)
    result_folder = "my_gbp_with_outliers" if use_outlier else "my_gbp"
    output_dir = RESULTS_DIR / dataset.name / result_folder if output_dir is None else Path(output_dir)

    started = perf_counter()
    result = build_full_graph(dataset, use_outlier=use_outlier, eta_damping=eta_damping)
    build_seconds = perf_counter() - started

    costs = [(0, result.factor_cost())]
    solve_seconds = 0.0
    for iteration in range(1, max_iters + 1):
        started = perf_counter()
        result.graph.synchronous_iteration(update_weight=update_weight)
        solve_seconds += perf_counter() - started
        costs.append((iteration, result.factor_cost()))
    estimates = result.read_poses()

    save_results_csv(dataset, estimates, costs, output_dir)
    mode = "all factors" if use_outlier else "labeled outliers excluded"
    plots = plot_results(output_dir, dataset_name=dataset.name, solver=f"{SOLVER} ({mode})")

    counts = Counter(observation.kind for observation in result.observations)
    excluded = len(dataset.observations) - len(result.observations)
    included_outliers = sum(observation.outlier for observation in result.observations)
    initial_rmse = position_rmse(dataset, {key: pose.initial for key, pose in dataset.poses.items()})
    final_rmse = position_rmse(dataset, estimates)
    print(f"{dataset.name} | {SOLVER}")
    print(f"{len(dataset.robots)} robots, {len(estimates):,} poses, {len(result.observations):,} factors")
    print(", ".join(f"{kind} {count:,}" for kind, count in sorted(counts.items())))
    print(f"Labeled outliers: {included_outliers:,} included, {excluded:,} excluded")
    print(f"Message damping {eta_damping:g} | Update weight {update_weight:g}")
    print(f"Cost {costs[0][1]:,.6f} → {costs[-1][1]:,.6f} in {max_iters} sweeps")
    print(f"3D position RMSE (dataset frame) {initial_rmse:.4f} → {final_rmse:.4f} m")
    print(f"Graph build {build_seconds:.3f} s | Optimization {solve_seconds:.3f} s")
    print(f"CSV output {output_dir}")
    for path in plots:
        print(f"Saved {path}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_FILE, help="Input COSMO-Bench JRL file.")
    parser.add_argument("--max-iters", type=int, default=MAX_ITERS, help="Number of synchronous GBP sweeps.")
    parser.add_argument("--eta-damping", type=float, default=ETA_DAMPING, help="Message damping in [0, 1).")
    parser.add_argument("--update-weight", type=float, default=UPDATE_WEIGHT, help="Pose update weight in (0, 1].")
    parser.add_argument("--use-outlier", action=BooleanOptionalAction, default=USE_OUTLIER,
                        help="Include factors labeled as outliers by the benchmark.")
    parser.add_argument("--output-dir", type=Path, help="Directory for CSVs and plots.")
    args = parser.parse_args()
    if args.max_iters < 1:
        parser.error("--max-iters must be positive")
    if not 0 <= args.eta_damping < 1:
        parser.error("--eta-damping must be in [0, 1)")
    if not 0 < args.update_weight <= 1:
        parser.error("--update-weight must be in (0, 1]")
    main(dataset_path=args.dataset, max_iters=args.max_iters, use_outlier=args.use_outlier,
         eta_damping=args.eta_damping, update_weight=args.update_weight, output_dir=args.output_dir)
