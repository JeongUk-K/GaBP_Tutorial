"""Run the full-graph UTIAS gsolver example."""

from pathlib import Path
from time import perf_counter

import numpy as np

from build_graph import build_full_graph, se3_pose_covariances
from util.experiment import PROBLEM_FILE, run_cli, run_full
from util.utias_data import load_problem_parameters, planar_pose


INTERNAL_ITERS = 200  # 전체 그래프의 GBP 반복 횟수.
SAMPLE_EVERY = 1  # 비용 저장 간격. 단위는 GBP 반복 횟수.
MESSAGE_WEIGHT = 1.0  # 새 pose-to-factor 메시지의 가중치.
STATE_COVARIANCE = 0.1 * np.eye(12)  # 자세와 속도의 초기 GBP 공분산.
OUT_OF_PLANE_POSE_STD = 0.0001  # z [m], roll, pitch [rad]의 표준편차.
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "full"
SAVE_HISTORY = True


def main(*, problem=PROBLEM_FILE, internal_iters=INTERNAL_ITERS, sample_every=SAMPLE_EVERY,
         output_dir=OUTPUT_DIR, history=SAVE_HISTORY, history_every=None, metrics_path=None):
    parameters, pose_covariances = load_problem_parameters(problem)
    graph_covariances = se3_pose_covariances(pose_covariances, OUT_OF_PLANE_POSE_STD)
    started = perf_counter()
    builder = build_full_graph(state_covariance=STATE_COVARIANCE, **parameters, **graph_covariances)
    build_seconds = perf_counter() - started
    result = builder.result

    def advance(steps):
        for _ in range(steps):
            result.graph.iterate(MESSAGE_WEIGHT)

    def read_pose(robot_id, step):
        return planar_pose(result.robot_states[robot_id][step].mu.pose)

    run_full(builder.data, pose_covariances, read_pose, advance, solver="gsolver · GBP",
             output_dir=output_dir, internal_iters=internal_iters, sample_every=sample_every, history=history,
             metrics_path=metrics_path, build_seconds=build_seconds, history_every=history_every)
    return result


if __name__ == "__main__":
    run_cli(main, internal_iters=INTERNAL_ITERS, sample_every=SAMPLE_EVERY, default_history=SAVE_HISTORY)
