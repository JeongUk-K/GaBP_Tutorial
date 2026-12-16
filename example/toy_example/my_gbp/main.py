"""Run GBP on a single graph spanning all robots."""

import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from example.se2_factors import PLANAR_INDICES
from example.toy_example.util.geometry import planar_poses
from example.toy_example.my_gbp.build_graph import build_graph
from example.toy_example.util.problem import initial_transforms, make_problem
from example.toy_example.util.experiment import RESULTS, run_cli, run_full

INTERNAL_ITERS = 200  # 전체 그래프 GBP 갱신 예산.
ETA_DAMPING = 0.0  # 이전 메시지의 정보 벡터를 남기는 비율.
SOLVER_NAME = "GBP single graph"


def main(problem=None, *, internal_iters=INTERNAL_ITERS, eta_damping=ETA_DAMPING,
         output_dir=RESULTS / "my_gbp", history=False):
    problem = make_problem() if problem is None else problem
    initial = initial_transforms(problem)[..., PLANAR_INDICES, :][..., PLANAR_INDICES]
    graph, nodes = build_graph(problem, initial, eta_damping=eta_damping)

    def read_poses():
        return planar_poses(np.array([[node.mean for node in row] for row in nodes]))

    return run_full(problem, graph.synchronous_iteration, read_poses, solver=SOLVER_NAME, output_dir=output_dir,
                    internal_iters=internal_iters, history=history)


if __name__ == "__main__":
    run_cli(main, internal_iters=INTERNAL_ITERS, eta_damping=ETA_DAMPING)
