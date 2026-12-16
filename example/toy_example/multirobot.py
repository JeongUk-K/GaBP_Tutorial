"""Compare the two robot-partitioned solvers after each external exchange."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from example.toy_example.my_gbp_multirobot import main as my_gbp_multirobot
from example.toy_example.gtsam_ADMM import main as gtsam_admm
from example.toy_example.util.problem import make_problem
from example.toy_example.util.experiment import RESULTS, run_cli, save_comparison

INTERNAL_ITERS_PER_EXCHANGE = 10  # 합의 또는 메시지 교환 1회 전 로봇별 내부 반복 횟수.
EXTERNAL_ITERS = 50  # 외부 교환 예산. 내부 반복 예산을 지정하면 그 값을 사용한다.


def main(problem=None, *, internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE,
         internal_iters=None, external_iters=None, output_dir=RESULTS / "multirobot", history=False):
    problem = make_problem() if problem is None else problem
    if internal_iters is None and external_iters is None:
        external_iters = EXTERNAL_ITERS
    results = {}
    for solver, folder in ((gtsam_admm, "gtsam_ADMM"), (my_gbp_multirobot, "my_gbp_multirobot")):
        results[solver.SOLVER_NAME] = solver.main(
            problem, internal_iters=internal_iters, internal_iters_per_exchange=internal_iters_per_exchange,
            external_iters=external_iters, output_dir=output_dir / folder, history=history,
        )
    return save_comparison(results, output_dir, by_external=True)


def cli():
    run_cli(main, internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE, external_iters=EXTERNAL_ITERS)


if __name__ == "__main__":
    cli()
