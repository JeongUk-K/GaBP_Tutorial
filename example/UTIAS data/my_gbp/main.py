"""Run GBP on a full UTIAS graph containing every robot."""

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
from util.experiment import PROBLEM_FILE, RESULTS, run_cli, run_full


INTERNAL_ITERS = 200  # 전체 그래프의 메시지 패싱 반복 횟수.
SAMPLE_EVERY = 10  # 비용 저장 간격. 단위는 GBP 반복 횟수.
ETA_DAMPING = 0.5  # 정보 벡터와 정보 행렬에 남기는 이전 메시지의 비율.
UPDATE_WEIGHT = 1.0  # 매 반복에서 접공간 자세 증분을 반영하는 비율.
MEASUREMENT_LOSS = None  # 랜드마크 및 로봇 간 관측에 제곱 오차를 사용한다.
HUBER_THRESHOLD = 0.30  # MEASUREMENT_LOSS를 "huber"로 설정하면 적용하는 임계값.
INITIAL_STATE_COVARIANCE = 0.1 * np.eye(3)
WEAK_PRIOR_STD = 1e3


def main(*, problem=PROBLEM_FILE, internal_iters=INTERNAL_ITERS, sample_every=SAMPLE_EVERY,
         output_dir=RESULTS / "my_gbp", history=False, history_every=None, metrics_path=None,
         measurement_loss=MEASUREMENT_LOSS, huber_threshold=HUBER_THRESHOLD,
         eta_damping=ETA_DAMPING, update_weight=UPDATE_WEIGHT):
    dataset, covariances = load_problem_parameters(problem)
    started = perf_counter()
    builder = build_full_graph(**dataset, **covariances, eta_damping=eta_damping, weak_prior_std=WEAK_PRIOR_STD,
                               initial_state_covariance=INITIAL_STATE_COVARIANCE,
                               measurement_loss=measurement_loss, mahalanobis_threshold=huber_threshold)
    build_seconds = perf_counter() - started
    graph = builder.result.graph

    def advance(steps):
        for _ in range(steps):
            graph.synchronous_iteration(update_weight=update_weight)

    return run_full(builder.data, covariances, builder.read_pose, advance, solver="GBP single graph",
                    output_dir=output_dir, internal_iters=internal_iters, sample_every=sample_every, history=history,
                    metrics_path=metrics_path, build_seconds=build_seconds, history_every=history_every)


if __name__ == "__main__":
    run_cli(main, internal_iters=INTERNAL_ITERS, sample_every=SAMPLE_EVERY,
            eta_damping=ETA_DAMPING, update_weight=UPDATE_WEIGHT)
