"""Compare message damping and pose update weight on the UTIAS batch GBP graph."""

from argparse import ArgumentParser
import csv
from math import isclose
import os
from pathlib import Path

from run_all import AVAILABLE_CPUS, GRAPH_FIELDS, run_solver
from util.plot_results import plot_full_graph_costs
from util.utias_data import PROBLEM_FILE


DAMPING = 0.5  # 첫 실행의 이전 팩터 메시지 반영 비율. 자세 증분은 전부 적용한다.
UPDATE_WEIGHT = 0.5  # 두 번째 실행의 자세 증분 반영 비율. 메시지 damping은 0으로 둔다.
INTERNAL_ITERS = 240  # 두 실행의 GBP 반복 횟수. 전체 그래프 cost를 반복마다 저장한다.
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "compare_damping"


def main(*, damping=DAMPING, weight=UPDATE_WEIGHT, internal_iters=INTERNAL_ITERS,
         problem=PROBLEM_FILE, output_dir=OUTPUT_DIR):
    if not 0 <= damping < 1:
        raise ValueError("--damping must be in [0, 1)")
    if not 0 < weight <= 1:
        raise ValueError("--weight must be in (0, 1]")
    if internal_iters < 1:
        raise ValueError("--iters must be positive")

    threads = len(AVAILABLE_CPUS) or os.cpu_count() or 1
    problem = Path(problem).resolve()
    output_dir = Path(output_dir).resolve()
    configurations = (("message_damping", damping, 1.0), ("update_weight", 0.0, weight))
    results = []
    for mode, eta_damping, update_weight in configurations:
        print(f"Running {mode} | d={eta_damping:g}, weight={update_weight:g} | "
              f"{internal_iters} sweeps | {threads} OpenMP threads", flush=True)
        metrics = run_solver(
            "my_gbp", output_dir / mode, problem, threads=threads, internal_iters=internal_iters,
            interval=internal_iters, history=False,
            solver_args=("--eta-damping", str(eta_damping), "--update-weight", str(update_weight)),
        )
        trace = metrics["iteration_costs"]
        if [sweep for sweep, _ in trace] != list(range(internal_iters + 1)):
            raise RuntimeError(f"Missing per-sweep costs for {mode}. See {output_dir / mode / 'run.log'}")
        results.append(metrics)
        print(f"  Final cost {metrics['full_graph_cost']:.9g} | XY RMSE {metrics['rmse']:.5g} m", flush=True)

    first, second = results
    if any(first[field] != second[field] for field in GRAPH_FIELDS) or not isclose(
        first["iteration_costs"][0][1], second["iteration_costs"][0][1], rel_tol=1e-9, abs_tol=1e-9,
    ):
        raise RuntimeError("The two runs started from different graphs")

    with (output_dir / "full_graph_costs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("mode", "eta_damping", "update_weight", "threads", "sweep", "full_graph_cost"))
        for (mode, eta_damping, update_weight), metrics in zip(configurations, results):
            writer.writerows((mode, eta_damping, update_weight, threads, sweep, cost)
                             for sweep, cost in metrics["iteration_costs"])

    plot_path = output_dir / "full_graph_cost.png"
    plot_full_graph_costs(
        results, plot_path, solver_names=(f"Message damping d={damping:g}", f"Update weight α={weight:g}"),
        xlabel="GBP sweep", linestyles=("-", "--"), early_iters=20 if internal_iters > 20 else None,
    )
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--damping", type=float, default=DAMPING)
    parser.add_argument("--weight", type=float, default=UPDATE_WEIGHT)
    parser.add_argument("--iters", "--internal-iters", type=int, dest="internal_iters", default=INTERNAL_ITERS)
    parser.add_argument("--problem", type=Path, default=PROBLEM_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    try:
        main(**vars(parser.parse_args()))
    except ValueError as error:
        parser.error(str(error))
