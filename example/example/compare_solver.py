import subprocess
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def plot_comparison(histories, output):
    figure = Figure(figsize=(8, 6), dpi=150, layout="constrained")
    FigureCanvasAgg(figure)
    mean_axis, cov_axis = figure.subplots(2, 1, sharex=True)
    styles = (
        {"color": "#0072B2", "linewidth": 2},
        {"color": "#D55E00", "linewidth": 2.5},
        {"color": "#009E73", "linewidth": 1.8, "linestyle": "--"},
    )
    for (name, values), style in zip(histories.items(), styles):
        iterations, means, covariances = values.T
        mean_axis.plot(iterations, means, label=name, **style)
        cov_axis.plot(iterations, covariances, **style)

    mean_axis.set_ylabel("Mean [m]")
    mean_axis.legend(frameon=False)
    cov_axis.set(xlabel="Iteration", ylabel="Covariance [m²]")
    cov_axis.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
    for axis in (mean_axis, cov_axis):
        axis.grid(color="#E5E7EB", linewidth=0.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)


def main():
    directory = Path(__file__).resolve().parent
    examples = (
        ("gsolver", "gsolver_example.py"),
        ("GTSAM", "gtsam_example.py"),
        ("my_gbp_cpp", "my_gbp_example.py"),
    )

    histories = {}
    for name, script in examples:
        print(f"\n---------- {name} ----------", flush=True)
        output = subprocess.check_output([sys.executable, str(directory / script)], text=True)
        print(output, end="")
        lines = output.splitlines()
        header = next((i for i, line in enumerate(lines) if line.split() == ["iter", "mean", "cov"]), None)
        if header is None or header + 1 == len(lines):
            raise ValueError(f"{script} did not print iteration data")
        histories[name] = np.loadtxt(lines[header + 1:], ndmin=2)

    plot_path = directory / "results" / "solver_comparison.png"
    plot_comparison(histories, plot_path)
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
