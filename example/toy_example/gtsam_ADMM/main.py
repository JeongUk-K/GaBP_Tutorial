"""Optimize local GTSAM graphs in sequence and exchange ADMM positions."""

from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from example.toy_example.gtsam_ADMM.build_graph import build_graph
from example.toy_example.util.problem import make_problem
from example.toy_example.util.experiment import RESULTS, run_cli, run_full

INTERNAL_ITERS_PER_EXCHANGE = 20  # ADMM 합의 1회 전 각 로봇의 Gauss–Newton 반복 횟수.
EXTERNAL_ITERS = 10  # 전체 ADMM 합의 예산. 내부 반복 예산을 지정하면 그 값을 사용한다.
RHO = 100.0  # 공유 XY 차이에 적용하는 ADMM 패널티의 가중치.
SOLVER_NAME = "GTSAM + ADMM"


def main(problem=None, *, internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE,
         internal_iters=None, external_iters=None, rho=RHO, output_dir=RESULTS / "gtsam_ADMM", history=False):
    problem = make_problem() if problem is None else problem
    if internal_iters is None and external_iters is None:
        external_iters = EXTERNAL_ITERS
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be finite and positive")
    graph, keys = build_graph(problem, rho=rho)

    def read_poses():
        poses = [[graph.robots[robot].values.atPose2(key) for robot, key in enumerate(row)] for row in keys]
        return np.array([[(pose.x(), pose.y(), pose.theta()) for pose in row] for row in poses])

    return run_full(problem, graph.iterate_internal, read_poses, solver=SOLVER_NAME, output_dir=output_dir,
                    internal_iters=internal_iters, iterate_external=graph.iterate_external,
                    internal_iters_per_exchange=internal_iters_per_exchange, external_iters=external_iters,
                    history=history)


if __name__ == "__main__":
    run_cli(main, internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE, external_iters=EXTERNAL_ITERS, rho=RHO)
