"""Compare single-graph and split GBP at an equal internal sweep count."""

from argparse import ArgumentParser
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from example.toy_example.my_gbp import main as my_gbp
from example.toy_example.my_gbp_multirobot import main as my_gbp_multirobot
from example.toy_example.util.problem import make_problem
from example.toy_example.util.experiment import RESULTS, save_comparison

INTERNAL_ITERS = 500  # 모든 설정에서 각 로봇의 누적 내부 반복 수.
INTERNAL_ITERS_PER_EXCHANGE_VALUES = (1, 10, 100)  # 비교할 외부 교환 간격. 단위는 로봇별 내부 반복 횟수.
ETA_DAMPING = 0.0  # 두 GBP 방식에 공통 적용하는 메시지 감쇠.
OUTPUT_DIR = RESULTS / "gbp"


def main(*, internal_iters=INTERNAL_ITERS, internal_iters_per_exchange=INTERNAL_ITERS_PER_EXCHANGE_VALUES,
         eta_damping=ETA_DAMPING, output_dir=OUTPUT_DIR, history=False):
    problem = make_problem()
    intervals = tuple(dict.fromkeys(internal_iters_per_exchange))
    if not intervals or min(intervals) < 1:
        raise ValueError("Specify at least one positive internal sweep count per exchange")
    options = dict(internal_iters=internal_iters, eta_damping=eta_damping, history=history)
    results = {
        my_gbp.SOLVER_NAME: my_gbp.main(problem, output_dir=output_dir / "my_gbp", **options)
    }
    for interval in intervals:
        name = f"GBP multirobot (exchange every {interval} sweeps)"
        results[name] = my_gbp_multirobot.main(
            problem, internal_iters_per_exchange=interval,
            output_dir=output_dir / f"my_gbp_multirobot_every_{interval}_iters", **options,
        )
    return save_comparison(results, output_dir)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--internal-iters", type=int, default=INTERNAL_ITERS)
    parser.add_argument("--internal-iters-per-exchange", type=int, nargs="+", default=INTERNAL_ITERS_PER_EXCHANGE_VALUES)
    parser.add_argument("--eta-damping", type=float, default=ETA_DAMPING)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    main(**vars(parser.parse_args()))
