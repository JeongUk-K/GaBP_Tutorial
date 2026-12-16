import numpy as np

from util.save_history import load_results, load_states, save_results_csv


ROBOT_COLORS = ("#0072B2", "#D55E00", "#009E73", "#A35284", "#9D7600")


def plot_full_graph_costs(metrics, output, *, solver_names=("gsolver", "GTSAM", "my_gbp_cpp"),
                          xlabel="Iteration", linestyles=("-", "-", "--"), early_iters=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    columns = 1 if early_iters is None else 2
    figure = Figure(figsize=(8.4 if columns == 1 else 12.2, 4.8), dpi=160, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, columns, sharey=True, squeeze=False)[0]
    for result, name, color, style in zip(
        metrics, solver_names, ROBOT_COLORS, linestyles,
    ):
        iterations, costs = np.asarray(result["iteration_costs"], dtype=float).T
        costs = np.where(np.isfinite(costs), costs, np.nan)
        for axis in axes:
            axis.plot(iterations, costs, color=color, linestyle=style, linewidth=1.8, label=name)
    for axis in axes:
        axis.set_yscale("symlog", linthresh=1.0)
        axis.set(xlabel=xlabel, xlim=(0, None))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_axisbelow(True)
        axis.grid(color="#E5E7EB", linewidth=0.7)
    axes[0].set_ylabel("Full graph cost")
    if axes[0].get_ylim()[0] < 0:
        axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    if early_iters is not None:
        axes[0].set_title("Full run")
        axes[1].set_title(f"First {early_iters} sweeps")
        axes[1].set_xlim(0, early_iters)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)


def plot_full_graph_timing(summaries, output, *, solver_names):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(9.6, 4.8), dpi=160, layout="constrained")
    FigureCanvasAgg(figure)
    solve_axis, wall_axis = figure.subplots(1, 2, sharex=True)
    for (solver, (label, split)), color in zip(solver_names.items(), ROBOT_COLORS):
        rows = [row for row in summaries if row["solver"] == solver]
        if not rows:
            continue
        name = label + (" · serial robots" if split else "")
        threads = [row["threads"] for row in rows]
        for axis, field in ((solve_axis, "solve_seconds"), (wall_axis, "wall_seconds")):
            axis.plot(threads, [row[field] for row in rows], marker="o", color=color, label=name)
    for axis, ylabel in ((solve_axis, "Optimizer time [s]"), (wall_axis, "Process wall time [s]")):
        axis.set(xlabel="CPU budget", ylabel=ylabel, ylim=(0, None))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(color="#E5E7EB", linewidth=0.7)
    handles, labels = solve_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    figure.savefig(output)


def write_run_outputs(run_history, output_dir, *, solver, solve_iter, fps, save_history, full_graph=False):
    if not run_history.frames:
        return
    if save_history:
        save_results_csv(run_history, output_dir)
    plot_trajectory(output_dir, solver=solver, history=None if save_history else run_history)
    if save_history:
        plot_iterations(output_dir, solver=solver, solve_iter=solve_iter, fps=fps, full_graph=full_graph)


def plot_trajectory(output_dir, *, solver, history=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    if history is None:
        history = load_states(output_dir)
    figure = Figure(figsize=(8, 6), dpi=160, facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    figure.subplots_adjust(left=0.11, right=0.97, top=0.9, bottom=0.18)
    figure.suptitle(f"{solver} · Final XY trajectories", fontsize=14, fontweight="bold")
    axis.set(xlabel="x [m]", ylabel="y [m]", aspect="equal")
    axis.set_axisbelow(True)
    axis.grid(color="#E5E7EB", linewidth=0.7)
    axis.margins(0.07)

    robot_lines = []
    for index, (robot_id, color) in enumerate(zip(history.robot_ids, ROBOT_COLORS)):
        axis.plot(*history.ground_truth[:, index, :2].T, "--", lw=2.1, color=color, alpha=0.55)
        line, = axis.plot(*history.final_poses[:, index, :2].T, "-", lw=1.5, color=color,
                          marker="o", markersize=3, markevery=[0, -1], label=f"R{robot_id}")
        robot_lines.append(line)

    figure.legend(
        handles=robot_lines + [
            Line2D([], [], color="#374151", label="Estimate"),
            Line2D([], [], color="#374151", ls="--", label="Ground truth"),
        ],
        loc="lower center", ncol=4, frameon=False, fontsize=9,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / "trajectory.png")


def plot_iterations(output_dir, *, solver, solve_iter, fps, full_graph=False):
    from matplotlib.animation import PillowWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    history = load_results(output_dir)
    figure = Figure(figsize=(8.4, 4.9), dpi=84, facecolor="white")
    FigureCanvasAgg(figure)
    map_ax, cost_ax = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.7, 1]})
    figure.subplots_adjust(left=0.09, bottom=0.19, right=0.97, top=0.83, wspace=0.38)
    title = figure.suptitle("", fontsize=12, y=0.96, fontweight="bold")
    map_ax.grid(color="#E5E7EB", linewidth=0.6)
    map_ax.set(xlabel="x [m]", ylabel="y [m]", aspect="equal")
    map_ax.set_axisbelow(True)

    reference = np.concatenate((history.ground_truth[..., :2].reshape(-1, 2), history.landmark_priors[:, :2]))
    margin = max(0.12 * np.ptp(reference, axis=0).max(), 0.2)
    lower, upper = reference.min(axis=0) - margin, reference.max(axis=0) + margin
    map_ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    map_ax.scatter(*history.landmark_priors[:, :2].T, marker="x", s=19, color="#6B7280", zorder=2)
    landmarks = map_ax.scatter([], [], marker="*", s=35, color="#374151", zorder=4)
    off_map = map_ax.text(0.02, 0.97, "", transform=map_ax.transAxes, va="top", color="#9A3412", fontsize=8)

    active, archived = [], []
    for index, (robot_id, color) in enumerate(zip(history.robot_ids, ROBOT_COLORS)):
        map_ax.plot(*history.ground_truth[:, index, :2].T, "--", lw=1.0, color=color, alpha=0.55)
        archived.append(map_ax.plot([], [], color=color, lw=1.0, alpha=0.28)[0])
        active.append(map_ax.plot([], [], ".-", lw=1.6, ms=4, color=color, label=f"R{robot_id}")[0])
    figure.legend(
        handles=active + [
            Line2D([], [], color="#6B7280", ls="--", label="GT"),
            Line2D([], [], color="#9CA3AF", label="Archived"),
            Line2D([], [], color="#374151", marker="*", ls="none", label="Landmark"),
        ],
        loc="lower center", ncol=8, frameon=False, fontsize=8, columnspacing=1.2,
    )

    cost_ax.set(xlabel="Iteration", ylabel="Full graph cost" if full_graph else "Window cost",
                xlim=(-0.2, solve_iter + 0.2))
    cost_ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    cost_ax.grid(color="#E5E7EB", linewidth=0.6)
    cost_line, = cost_ax.plot([], [], "o-", color="#2563EB", linewidth=1.4, markersize=3)
    cost_label = cost_ax.set_title("", fontsize=10)
    window_maxima = {}
    for frame in history.frames:
        if np.isfinite(frame.cost):
            window_maxima[frame.last] = max(window_maxima.get(frame.last, 0.0), frame.cost)

    writer = PillowWriter(fps=fps)
    last_step = None
    with writer.saving(figure, str(output_dir / "iterations.gif"), dpi=figure.dpi):
        for frame in history.frames:
            if last_step != frame.last:
                last_step = frame.last
                iterations, costs = [], []
                maximum = window_maxima.get(frame.last, 0.0)
                if maximum >= 100.0:
                    cost_ax.set_yscale("symlog", linthresh=1.0)
                else:
                    cost_ax.set_yscale("linear")
                    cost_ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                cost_ax.set_ylim(0.0, max(maximum * 1.1, 1e-6))
            iterations.append(frame.iteration)
            costs.append(frame.cost if np.isfinite(frame.cost) else np.nan)

            for index, (active_line, archived_line) in enumerate(zip(active, archived)):
                active_line.set_data(*frame.poses[:, index, :2].T)
                archived_line.set_data(*history.final_poses[:frame.first, index, :2].T)
            landmarks.set_offsets(frame.landmarks[:, :2])
            xy = frame.poses[..., :2]
            outside = np.count_nonzero(((xy < lower) | (xy > upper)).any(axis=-1))
            off_map.set_text(f"{outside} active poses outside map" if outside else "")
            cost_line.set_data(iterations, costs)
            cost = f"{frame.cost:.4g}" if np.isfinite(frame.cost) else "non-finite"
            cost_label.set_text(f"Cost {cost}")
            scope = "Full graph" if full_graph else f"Window {frame.last + 1}/{len(history.elapsed)}"
            title.set_text(
                f"{solver}   |   {scope}"
                f"   |   Iteration {frame.iteration}/{solve_iter}\n"
                f"Active pose times {history.elapsed[frame.first]:g}–{history.elapsed[frame.last]:g} s"
            )
            writer.grab_frame()
