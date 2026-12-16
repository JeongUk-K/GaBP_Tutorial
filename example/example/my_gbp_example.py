import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from solver.GaBP_solver import FactorGraph


INITIAL_MEAN = 0.75
INITIAL_VARIANCE = 1.0

PRIOR_MEAN = 0.75
PRIOR_VARIANCE = 1.0

SQUARED_RANGE = 1.0

MEASUREMENT_VARIANCE = 3.0 / 8.0

ITERATIONS = 10


def main():
    graph = FactorGraph()
    node = graph.add_variable(
        1, prior_mean=[INITIAL_MEAN], initial_cov=[[INITIAL_VARIANCE]],
        weak_std=1e6,  # 명시적 prior 팩터와 별개로 정보량 1e-12의 수치 정칙화를 둔다.
    )
    graph.add_factor([node], lambda x: x, [PRIOR_MEAN], [[PRIOR_VARIANCE]],
                     jac_fn=lambda _: [[1.0]])
    graph.add_factor([node], lambda x: [x[0]**2], [SQUARED_RANGE], [[MEASUREMENT_VARIANCE]],
                     jac_fn=lambda x: [[2.0 * x[0]]])

    print("my_gbp_cpp")
    print(f"{'iter':>4} {'mean':>14} {'cov':>14}")
    print(f"{0:4d} {node.mean[0, 0]:14.9f} {node.cov[0, 0]:14.9f}")
    for iteration in range(1, ITERATIONS + 1):
        graph.synchronous_iteration()
        print(f"{iteration:4d} {node.mean[0, 0]:14.9f} {node.cov[0, 0]:14.9f}")


if __name__ == "__main__":
    main()
