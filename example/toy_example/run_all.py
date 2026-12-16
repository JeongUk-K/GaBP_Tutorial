"""Run and compare all four toy solvers with the same internal sweep budget."""

from argparse import ArgumentParser
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from example.toy_example.my_gbp import main as my_gbp
from example.toy_example.my_gbp_multirobot import main as my_gbp_multirobot
from example.toy_example.gtsam import main as gtsam
from example.toy_example.gtsam_ADMM import main as gtsam_admm
from example.toy_example.util.problem import make_problem
from example.toy_example.util.experiment import RESULTS, save_comparison

INTERNAL_ITERS = 200  # 솔버마다 하나의 그래프 또는 각 로봇 그래프에 적용하는 반복 예산.
INTERNAL_ITERS_PER_EXCHANGE = 20  # 분할 솔버에서 외부 교환 1회 전 로봇별 내부 반복 횟수.
# outer_iters = INTERNAL_ITERS // INTERNAL_ITERS_PER_EXCHANGE
OUTPUT_DIR = RESULTS / "run_all"


def main(*, internal_iters=INTERNAL_ITERS, internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE,
         output_dir=OUTPUT_DIR, history=False):
    problem = make_problem()
    results = {}
    for solver, folder, split in ((gtsam, "gtsam", False), (gtsam_admm, "gtsam_ADMM", True),
                                  (my_gbp, "my_gbp", False), (my_gbp_multirobot, "my_gbp_multirobot", True)):
        options = {"internal_iters_per_exchange": internal_iters_per_exchange} if split else {}
        results[solver.SOLVER_NAME] = solver.main(
            problem, internal_iters=internal_iters, output_dir=output_dir / folder,
            history=history, **options,
        )
    return save_comparison(results, output_dir)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--internal-iters", type=int, default=INTERNAL_ITERS)
    parser.add_argument("--internal-iters-per-exchange", type=int, default=INTERNAL_ITERS_PER_EXCHANGE)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    main(**vars(parser.parse_args()))
