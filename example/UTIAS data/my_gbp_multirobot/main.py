"""Optimize one GBP graph per UTIAS robot and exchange cross messages."""

import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[3])]

from build_graph import build_full_graph
from util.utias_data import load_problem_parameters
from util.experiment import PROBLEM_FILE, RESULTS, run_cli, run_full, split_budget


INTERNAL_ITERS_PER_EXCHANGE = 100  # 교환 1회 전 각 로봇의 내부 반복 횟수.
EXTERNAL_ITERS = 20  # 총 외부 메시지 교환 횟수.
ETA_DAMPING = 0.0  # 메시지 정보벡터에 남기는 이전 정보의 비율.
UPDATE_WEIGHT = 1.0  # 접공간 자세 증분의 반영 비율.
INITIAL_STATE_COVARIANCE = 0.1 * np.eye(3)
WEAK_PRIOR_STD = 1e3


def main(*, problem=PROBLEM_FILE, internal_iters=None, external_iters=None,
         internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE, sample_every=None,
         output_dir=RESULTS / "my_gbp_multirobot", history=False, history_every=None, metrics_path=None,
         robot_costs=False):
    internal_iters, interval = split_budget(internal_iters, external_iters, internal_iters_per_exchange, EXTERNAL_ITERS)
    dataset, covariances = load_problem_parameters(problem)
    started = perf_counter()
    builder = build_full_graph(**dataset, **covariances, eta_damping=ETA_DAMPING, weak_prior_std=WEAK_PRIOR_STD,
                               initial_state_covariance=INITIAL_STATE_COVARIANCE)
    build_seconds = perf_counter() - started
    graph = builder.result.graph

    def advance(steps):
        for _ in range(steps):
            graph.iterate_internal(update_weight=UPDATE_WEIGHT)

    def exchange():
        graph.iterate_external(update_weight=UPDATE_WEIGHT)

    def read_local_cost(robot_id):
        return builder.result.robot_graphs[robot_id].energy(), None

    return run_full(builder.data, covariances, builder.read_pose, advance, solver="GBP multirobot",
                    output_dir=output_dir, internal_iters=internal_iters, history=history,
                    sample_every=interval if sample_every is None else sample_every, metrics_path=metrics_path,
                    build_seconds=build_seconds, exchange=exchange, exchange_every=interval,
                    history_every=history_every, read_local_cost=read_local_cost if robot_costs else None)


if __name__ == "__main__":
    run_cli(main, internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE,
            external_iters=EXTERNAL_ITERS)
