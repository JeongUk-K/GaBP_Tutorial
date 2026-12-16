"""Plot saved COSMO-Bench results without loading any solver."""

from collections import defaultdict
import csv

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


ROBOT_COLORS = ("#0072B2", "#D55E00", "#009E73", "#A35284", "#725925")
TRAJECTORIES = (
    ("initial", "Initial", ":"),
    ("estimate", "Optimized", "-"),
    ("gt", "Reference", "--"),
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def plot_trajectory(output_dir, *, dataset_name, solver):
    by_robot = defaultdict(list)
    for row in read_csv(output_dir / "states.csv"):
        by_robot[row["robot"]].append(row)

    figure = Figure(figsize=(9, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    robot_handles = []
    for index, (robot, rows) in enumerate(by_robot.items()):
        rows.sort(key=lambda row: int(row["pose_index"]))
        color = ROBOT_COLORS[index % len(ROBOT_COLORS)]
        robot_handles.append(Line2D([], [], color=color, label=f"Robot {robot}"))
        for prefix, _, linestyle in TRAJECTORIES:
            xy = np.array([[float(row[f"{prefix}_x_m"]), float(row[f"{prefix}_y_m"])] for row in rows])
            axis.plot(*xy.T, color=color, linestyle=linestyle,
                      linewidth=1.8 if prefix == "estimate" else 1.2)
    trajectory_handles = [Line2D([], [], color="#42474F", linestyle=style, label=label)
                          for _, label, style in TRAJECTORIES]
    axis.legend(handles=robot_handles + trajectory_handles, loc="best", ncol=2)
    axis.set(title=f"{dataset_name} · {solver}", xlabel="x [m]", ylabel="y [m]", aspect="equal")
    axis.grid(alpha=0.25)
    path = output_dir / "trajectory.png"
    figure.savefig(path, dpi=150)
    return path


def plot_cost(output_dir, *, dataset_name, solver):
    rows = read_csv(output_dir / "cost.csv")
    iterations = [int(row["iteration"]) for row in rows]
    costs = [float(row["cost"]) for row in rows]

    figure = Figure(figsize=(8, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot(iterations, costs, marker="o", markersize=3, color="#0072B2")
    if min(costs) > 0 and max(costs) / min(costs) >= 10:
        axis.set_yscale("log")
    axis.set(title=f"{dataset_name} · {solver}", xlabel="Optimizer iteration", ylabel="Full graph cost")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.25)
    path = output_dir / "full_graph_cost.png"
    figure.savefig(path, dpi=150)
    return path


def plot_results(output_dir, *, dataset_name, solver):
    return (plot_trajectory(output_dir, dataset_name=dataset_name, solver=solver),
            plot_cost(output_dir, dataset_name=dataset_name, solver=solver))
