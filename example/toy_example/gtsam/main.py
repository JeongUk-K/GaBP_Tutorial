"""Optimize all poses together in a single GTSAM batch graph."""

from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from example.toy_example.gtsam.build_graph import build_graph
from example.toy_example.util.problem import make_problem
from example.toy_example.util.experiment import RESULTS, run_cli, run_full
from solver.gtsam_planar import gauss_newton_delta

INTERNAL_ITERS = 200  # 전체 그래프 Gauss–Newton 갱신 예산.
SOLVER_NAME = "GTSAM batch"


def main(problem=None, *, internal_iters=INTERNAL_ITERS, output_dir=RESULTS / "gtsam", history=False):
    problem = make_problem() if problem is None else problem
    graph, values, keys = build_graph(problem)

    def iterate():
        nonlocal values
        values = values.retract(gauss_newton_delta(graph, values))

    def read_poses():
        return np.array([[values.atVector(key) for key in row] for row in keys])

    return run_full(problem, iterate, read_poses, solver=SOLVER_NAME, output_dir=output_dir,
                    internal_iters=internal_iters, history=history)


if __name__ == "__main__":
    run_cli(main, internal_iters=INTERNAL_ITERS)
