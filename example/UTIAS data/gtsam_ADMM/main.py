"""Optimize UTIAS robot graphs with GTSAM and perform XY consensus."""

from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[3])]

from build_graph import build_full_graph
from util.utias_data import load_problem_parameters
from util.experiment import PROBLEM_FILE, RESULTS, run_cli, run_full, split_budget


INTERNAL_ITERS_PER_EXCHANGE = 10  # 합의 1회 전 각 로봇의 Gauss–Newton 반복 횟수.
EXTERNAL_ITERS = 20  # 총 XY 합의 횟수.
RHO = 10.0  # 합의 정보행렬의 배율. 공분산 모드에서는 rho * inverse(Sigma_xy).
COVARIANCE_WEIGHTS = True  # 첫 공유 시 로컬 XY 공분산으로 참가자별 합의 가중치를 정해 고정한다.


def main(*, problem=PROBLEM_FILE, internal_iters=None, external_iters=None,
         internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE, sample_every=None, rho=RHO,
         output_dir=RESULTS / "gtsam_ADMM", history=False, history_every=None, metrics_path=None,
         robot_costs=False, covariance_weights=COVARIANCE_WEIGHTS):
    internal_iters, interval = split_budget(internal_iters, external_iters, internal_iters_per_exchange, EXTERNAL_ITERS)
    dataset, covariances = load_problem_parameters(problem)
    started = perf_counter()
    builder = build_full_graph(**dataset, **covariances, rho=rho, covariance_weights=covariance_weights)
    build_seconds = perf_counter() - started

    def advance(steps):
        for _ in range(steps):
            builder.iterate_internal()

    def read_local_cost(robot_id):
        return builder.robots[robot_id].cost()

    solver = "GTSAM + ADMM (fixed covariance weights)" if covariance_weights else "GTSAM + ADMM"
    return run_full(builder.data, covariances, builder.read_pose, advance, solver=solver,
                    output_dir=output_dir, internal_iters=internal_iters, history=history,
                    sample_every=interval if sample_every is None else sample_every, metrics_path=metrics_path,
                    build_seconds=build_seconds, exchange=builder.iterate_external, exchange_every=interval,
                    history_every=history_every, read_local_cost=read_local_cost if robot_costs else None)


if __name__ == "__main__":
    run_cli(main, internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE,
            external_iters=EXTERNAL_ITERS, rho=RHO, covariance_weights=COVARIANCE_WEIGHTS)
