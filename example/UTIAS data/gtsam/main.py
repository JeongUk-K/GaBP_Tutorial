"""Optimize a full UTIAS batch graph with GTSAM."""

from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[3])]

from build_graph import build_full_graph, pose_key
from solver.gtsam_planar import gauss_newton_delta
from util.utias_data import load_problem_parameters
from util.experiment import PROBLEM_FILE, RESULTS, run_cli, run_full


INTERNAL_ITERS = 200  # 전체 그래프의 Gauss–Newton 반복 횟수.
SAMPLE_EVERY = 10  # 비용 저장 간격. 단위는 Gauss–Newton 반복 횟수.
UPDATE_WEIGHT = 1.0  # Gauss–Newton 증분의 반영 비율.


def main(*, problem=PROBLEM_FILE, internal_iters=INTERNAL_ITERS, sample_every=SAMPLE_EVERY,
         output_dir=RESULTS / "gtsam", history=False, history_every=None, metrics_path=None):
    dataset, covariances = load_problem_parameters(problem)
    started = perf_counter()
    builder = build_full_graph(**dataset, **covariances)
    result = builder.result
    build_seconds = perf_counter() - started
    values = result.values

    def advance(steps):
        nonlocal values
        for _ in range(steps):
            delta = gauss_newton_delta(result.graph, values)
            values = values.retract(delta.scale(UPDATE_WEIGHT))

    def read_pose(robot_id, step):
        return values.atVector(pose_key(robot_id, step))

    return run_full(builder.data, covariances, read_pose, advance, solver="GTSAM batch", output_dir=output_dir,
                    internal_iters=internal_iters, sample_every=sample_every, history=history,
                    metrics_path=metrics_path, build_seconds=build_seconds, history_every=history_every)


if __name__ == "__main__":
    run_cli(main, internal_iters=INTERNAL_ITERS, sample_every=SAMPLE_EVERY)
