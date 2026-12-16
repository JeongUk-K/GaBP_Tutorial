"""Run robot GBP graphs in sequence and exchange inter-robot messages."""

import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from example.se2_factors import PLANAR_INDICES
from example.toy_example.util.geometry import planar_poses
from example.toy_example.my_gbp_multirobot.build_graph import build_graph
from example.toy_example.util.problem import initial_transforms, make_problem
from example.toy_example.util.experiment import RESULTS, run_cli, run_full

INTERNAL_ITERS_PER_EXCHANGE = 20  # 메시지 교환 1회 전 각 로봇의 GBP 반복 횟수.
EXTERNAL_ITERS = 10  # 전체 교환 예산. 내부 반복 예산을 지정하면 그 값을 사용한다.
ETA_DAMPING = 0.0  # 이전 메시지의 정보 벡터를 남기는 비율.
SOLVER_NAME = "GBP multirobot"


def main(problem=None, *, internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE,
         internal_iters=None, external_iters=None, eta_damping=ETA_DAMPING,
         output_dir=RESULTS / "my_gbp_multirobot", history=False):
    problem = make_problem() if problem is None else problem
    if internal_iters is None and external_iters is None:
        external_iters = EXTERNAL_ITERS
    initial = initial_transforms(problem)[..., PLANAR_INDICES, :][..., PLANAR_INDICES]
    graph, nodes = build_graph(problem, initial, eta_damping=eta_damping)

    def read_poses():
        return planar_poses(np.array([[node.mean for node in row] for row in nodes]))

    return run_full(problem, graph.iterate_internal, read_poses, solver=SOLVER_NAME, output_dir=output_dir,
                    internal_iters=internal_iters, iterate_external=graph.iterate_external,
                    internal_iters_per_exchange=internal_iters_per_exchange, external_iters=external_iters,
                    history=history)


if __name__ == "__main__":
    run_cli(main, internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE, external_iters=EXTERNAL_ITERS,
            eta_damping=ETA_DAMPING)
