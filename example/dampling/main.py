"""Compare message damping and pose update weight on SE(3) graphs."""

from argparse import ArgumentParser
import csv
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from example.dampling.build_graph import (
    ANCHOR_COV, HAND_TARGETS, LOOPY_LABELS, MEASUREMENT, MODEL, RELATIVE_COV, TARGETS,
    adjoint, build_graph, build_loopy_graph, loopy_x_reference,
)


HAND_SWEEPS = 10  # x축 이동만 있는 손계산 예제의 반복 횟수.
SWEEPS = 80  # 회전과 이동이 모두 있는 SE(3) 예제의 반복 횟수.
LOOPY_SWEEPS = 120  # A–B–C–A 루프에서 메시지 패싱 반복 횟수.
MESSAGE_DAMPING = 0.5  # 이전 팩터 메시지의 정보 벡터와 정보 행렬에 남기는 비율.
UPDATE_WEIGHT = 0.5  # 계산한 접공간 자세 증분을 한 sweep에서 반영하는 비율.
POSE_TOLERANCE = 1e-5  # 수렴 비교에 쓰는 위치[m] 및 회전[rad] 오차 기준.
SIGMA_TOLERANCE = 1e-5  # 공분산에서 구한 위치 불확실성[m]의 허용 오차.
OUTPUT_DIR = HERE / "results"


def information_x(gaussian, reference):
    """Express the x information terms of a Gaussian in a fixed tangent frame."""
    offset = MODEL.local(gaussian.reference, reference)
    jac = MODEL.local_jacobian(gaussian.reference, reference)
    lam = jac.T @ gaussian.lam @ jac
    eta = jac.T @ (gaussian.eta.ravel() - gaussian.lam @ offset)
    return lam[0, 0], eta[0]


def advance(graph, update_weight):
    # Relinearize, then apply the configured damping every sweep.
    graph.relinearise_factors()
    graph.synchronous_iteration(local_relin=False, update_weight=update_weight)


def hand_reference(k, damping, weight):
    # 미소한 초기 정보량을 무시하면 A에는 prior 메시지만 남는다.
    # 원점 기준 (Λ, η) = (1 - d^k, 2(1 - d^k)),  x <- x + α(2 - x).
    lam = 1.0 - damping**k
    target = HAND_TARGETS[0][0, 3]
    return {
        "hand_A_x_m": target * (1 - (1 - weight)**k),
        "hand_A_var_x_m2": 1.0 / lam if k else None,
        "hand_prior_lam_xx": lam,
        "hand_prior_eta_x": target * lam,
    }


def run(sweeps, eta_damping, update_weight, *, hand=False):
    graph, nodes = build_graph(eta_damping, hand=hand)
    targets = HAND_TARGETS if hand else TARGETS
    initial_a, initial_b = graph.get_states()
    prior, relative = graph.factors
    rows = []
    for sweep in range(sweeps + 1):
        if sweep:
            advance(graph, update_weight)
        row = {"sweep": sweep, "graph_cost": graph.energy()}
        for label, target, node in zip(("A", "B"), targets, nodes):
            position = node.mean[:3, 3]
            for axis, coordinate in zip("xyz", position):
                row[f"{label}_{axis}_m"] = coordinate
            row[f"{label}_position_error_m"] = np.linalg.norm(position - target[:3, 3])
            row[f"{label}_rotation_error_rad"] = np.linalg.norm(MODEL.local(target, node.mean)[3:])
            row[f"{label}_position_sigma_m"] = np.sqrt(np.trace(node.cov[:3, :3]))
            row[f"{label}_var_x_m2"] = node.cov[0, 0]
        # 같은 초기 자세의 접공간에서 비교해야 기준점 이동에 따른 η 변화를 분리할 수 있다.
        row["prior_lam_xx"], row["prior_eta_x"] = information_x(prior.messages[0], initial_a)
        row["relative_B_lam_xx"], row["relative_B_eta_x"] = information_x(relative.messages[1], initial_b)
        if hand:
            for label, node, reference in zip(("A", "B"), nodes, (initial_a, initial_b)):
                lam, eta = information_x(node.belief, reference)
                row[f"{label}_belief_lam_xx"] = lam
                row[f"{label}_belief_eta_x"] = eta
            row.update(hand_reference(sweep, eta_damping, update_weight))
        rows.append(row)
    return rows, nodes


def plot(results, output, *, hand):
    nrows, ncols = (5, 2) if hand else (2, 3)
    figure = Figure(figsize=(12, 13.5) if hand else (13, 7.5), dpi=150)
    FigureCanvasAgg(figure)
    axes = figure.subplots(nrows, ncols).ravel()
    figure.subplots_adjust(left=.072, right=.975, top=.85 if hand else .78,
                           bottom=.095 if hand else .10, hspace=.60 if hand else .51, wspace=.28)
    if hand:
        title = "Translation along x   /   Two SE(3) poses"
        subtitle = "A and B start at 0 m.   Prior on A = 2 m.   B − A = 2 m.   Both measurement variances = 1 m²."
        panels = (
            ("A_x_m", "A position  [m]"),
            ("B_x_m", "B position  [m]"),
            ("A_var_x_m2", "A variance  [m²]"),
            ("graph_cost", "Full graph cost"),
            ("prior_lam_xx", r"Prior → A     $\Lambda_{xx}$  [1/m²]"),
            ("prior_eta_x", r"Prior → A     $\eta_x$  [1/m]"),
            ("A_belief_lam_xx", r"Belief of A     $\Lambda_{xx}$  [1/m²]"),
            ("A_belief_eta_x", r"Belief of A     $\eta_x$  [1/m]"),
            ("B_belief_lam_xx", r"Belief of B     $\Lambda_{xx}$  [1/m²]"),
            ("B_belief_eta_x", r"Belief of B     $\eta_x$  [1/m]"),
        )
        log_fields = {"graph_cost"}
    else:
        title = "Translation and rotation   /   Two SE(3) poses"
        subtitle = r"Pose B errors relative to the known solution.   Position uncertainty $\sigma = \sqrt{\mathrm{tr}(\Sigma_{pp})}$."
        panels = (
            ("B_position_error_m", "B position error  [m]"),
            ("B_rotation_error_rad", "B rotation error  [rad]"),
            ("B_position_sigma_error_m", "B uncertainty error  [m]"),
            ("relative_B_lam_xx", r"Relative → B     $\Lambda_{xx}$  [1/m²]"),
            ("relative_B_eta_x", r"Relative → B     $\eta_x$  [1/m]"),
            ("graph_cost", "Full graph cost"),
        )
        log_fields = {key for key, _ in panels if key.startswith("B_")} | {"graph_cost"}

    colors = ("#006899", "#CA4C10")
    handles = [Line2D([], [], color=color, lw=2.5, label=label)
               for label, color in zip(results, colors)]
    if hand:
        handles.append(Line2D([], [], marker="o", color="#354A5C", markerfacecolor="white",
                              linestyle="none", label="Hand calculation"))
    figure.text(.055, .95 if hand else .93, title, fontsize=19, weight="bold", color="#142C42")
    figure.text(.055, .922 if hand else .885, subtitle, fontsize=11, color="#41566A")
    figure.legend(handles=handles, loc="center left", bbox_to_anchor=(.046, .895 if hand else .842),
                  ncol=len(handles), frameon=False, fontsize=10.5)
    for index, (axis, (key, label)) in enumerate(zip(axes, panels)):
        for rows, color in zip(results.values(), colors):
            # At k=0 the ideal model has no information and no finite variance.
            trace = rows[1:] if key == "A_var_x_m2" else rows
            x = [row["sweep"] for row in trace]
            y = [row[key] for row in trace]
            if key in log_fields:
                axis.set_yscale("log")
                y = np.maximum(y, 1e-18)
            axis.plot(x, y, color=color, lw=2, marker="." if hand else None, markersize=5)
            ref = "hand_" + key
            if ref in trace[0]:
                axis.plot(x, [row[ref] for row in trace], "o", markeredgecolor=color,
                          markerfacecolor="white", markersize=5, markeredgewidth=1.4)
        axis.set_title(label, loc="left", fontsize=11, color="#193750", weight="bold", pad=9)
        if hand and x[-1] <= 12:
            axis.set_xticks(x)
            axis.set_xlim(-.4, x[-1] + .4)
        else:
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axis.tick_params(length=0, pad=5, labelsize=9, colors="#455A6B")
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(color="#DFE7EC", linewidth=.8)
        if index >= (nrows - 1) * ncols:
            axis.set_xlabel("GBP sweep", fontsize=10, color="#41566A")
    note = "Messages use the initial tangent frame of the receiving pose."
    if hand:
        note = ("Beliefs and messages are expressed in the initial tangent frame of A or B.\n"
                r"For the prior → A message,   $\Lambda_k=1-d^k$,    $\eta_k=2\Lambda_k$.    "
                r"$x_{A,k}=2[1-(1-\alpha)^k]$,    $\mathrm{Var}(x_{A,k})=1/\Lambda_k$ for $k\geq 1$."
                "\nHand calculations omit the weak initial priors.")
    figure.text(.055, .015, note,
                fontsize=9, color="#41566A")
    figure.savefig(output)


def first_stable_sweep(accepted):
    """Return the first sweep after which the recorded errors stay within tolerance."""
    rejected = np.flatnonzero(~np.asarray(accepted))
    first = int(rejected[-1]) + 1 if rejected.size else 0
    return first if first < len(accepted) else None


def run_loopy(sweeps, damping, update_weight):
    graph, nodes = build_loopy_graph(damping)
    references = graph.get_states()
    exact_x, exact_variances = loopy_x_reference(nodes)
    rows = []
    for sweep in range(sweeps + 1):
        if sweep:
            advance(graph, update_weight)
        row = {"sweep": sweep, "graph_cost": graph.energy()}
        for label, node, reference, target, variance in zip(
            LOOPY_LABELS, nodes, references, exact_x, exact_variances,
        ):
            lam, eta = information_x(node.belief, reference)
            row[f"{label}_x_m"] = node.mean[0, 3]
            row[f"{label}_position_error_m"] = abs(node.mean[0, 3] - target)
            row[f"{label}_belief_lam_xx"] = lam
            row[f"{label}_belief_eta_x"] = eta
            row[f"{label}_var_x_m2"] = node.cov[0, 0]
            row[f"{label}_exact_x_m"] = target
            row[f"{label}_exact_var_x_m2"] = variance
        rows.append(row)
    return rows


def plot_loopy(results, output):
    figure = Figure(figsize=(13, 11), dpi=150)
    FigureCanvasAgg(figure)
    layout = [[f"{label}_{field}" for label in LOOPY_LABELS]
              for field in ("x_m", "belief_lam_xx", "belief_eta_x", "position_error_m")]
    layout.append(["graph_cost"] * len(LOOPY_LABELS))
    axes = figure.subplot_mosaic(layout)
    figure.subplots_adjust(left=.08, right=.972, top=.85, bottom=.068, hspace=.63, wspace=.33)
    figure.text(.055, .95, "Loopy GBP on three SE(3) poses", fontsize=19, weight="bold", color="#142C42")
    figure.text(.055, .914, "x-axis measurements, unit variances   |   Prior A = 2 m   |   "
                "B − A = 2 m   |   C − B = 2 m   |   A − C = −3 m", fontsize=11, color="#41566A")
    colors = ("#006899", "#CA4C10")
    handles = [Line2D([], [], color=color, lw=2.5, label=label)
               for label, color in zip(results, colors)]
    handles.append(Line2D([], [], color="#697987", linestyle="--", label="Exact x-axis solution"))
    figure.legend(handles=handles, loc="center left", bbox_to_anchor=(.046, .885),
                  ncol=len(handles), frameon=False, fontsize=10)
    final_row = next(iter(results.values()))[-1]
    for label in LOOPY_LABELS:
        axes[f"{label}_x_m"].set_title(f"{label} position [m]", loc="left")
        axes[f"{label}_x_m"].axhline(final_row[f"{label}_exact_x_m"], color="#697987", ls="--", lw=1)
        axes[f"{label}_belief_lam_xx"].set_title(rf"{label} belief $\Lambda_{{xx}}$ [1/m²]", loc="left")
        axes[f"{label}_belief_eta_x"].set_title(rf"{label} belief $\eta_x$ [1/m]", loc="left")
        axes[f"{label}_position_error_m"].set_title(f"{label} position error [m]", loc="left")
    axes["graph_cost"].set_title("Full graph cost", loc="left")
    axes["graph_cost"].set_xlabel("GBP sweep")
    # The initial sweeps show the propagation delay. The error and cost panels show the entire run.
    early_end = min(25, final_row["sweep"])
    for key, axis in axes.items():
        show_early = key.endswith(("x_m", "lam_xx", "eta_x"))
        log_scale = key.endswith("position_error_m") or key == "graph_cost"
        for rows, color in zip(results.values(), colors):
            trace = rows[:early_end + 1] if show_early else rows
            values = [row[key] for row in trace]
            if log_scale:
                axis.set_yscale("log")
                values = np.maximum(values, 1e-15)
            axis.plot([row["sweep"] for row in trace], values, lw=1.8, color=color)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.tick_params(length=0, pad=4, labelsize=9, colors="#455A6B")
        axis.spines[:].set_visible(False)
        axis.grid(color="#DFE7EC", linewidth=.8)
        axis.set_axisbelow(True)
    figure.text(.055, .017, f"Position and belief panels show sweeps 0–{early_end}. "
                "Belief information uses each pose's initial tangent frame.", fontsize=9, color="#41566A")
    figure.savefig(output)


def save_csv(results, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        first_row = next(iter(results.values()))[0]
        writer = csv.DictWriter(file, fieldnames=("method", *first_row))
        writer.writeheader()
        for label, trace in results.items():
            writer.writerows(dict(method=label, **row) for row in trace)


def report_hand(label, rows):
    print(f"\n{label}  |  prior → A at x = 0")
    print(" k      Lambda       eta     x_A (hand)     Var_A (hand)       x_B        cost")
    for r in rows[1:6]:
        print(f"{r['sweep']:2}  {r['prior_lam_xx']:10.5f} {r['prior_eta_x']:9.5f}"
              f"  {r['A_x_m']:6.4f} ({r['hand_A_x_m']:.4f})"
              f"  {r['A_var_x_m2']:6.4f} ({r['hand_A_var_x_m2']:.4f})"
              f"  {r['B_x_m']:8.4f}  {r['graph_cost']:10.4g}")


def report_se3(results, estimates):
    transform = adjoint(np.linalg.inv(MEASUREMENT))
    expected_cov_b = transform @ ANCHOR_COV @ transform.T + RELATIVE_COV
    expected_sigma = np.sqrt(np.trace(expected_cov_b[:3, :3]))
    pose_fields = [f"{pose}_{metric}" for pose in ("A", "B")
                   for metric in ("position_error_m", "rotation_error_rad")]
    for label, rows in results.items():
        for row in rows:
            row["B_position_sigma_error_m"] = abs(row["B_position_sigma_m"] - expected_sigma)
        pose_sweep = first_stable_sweep([max(row[field] for field in pose_fields) < POSE_TOLERANCE for row in rows])
        sigma_sweep = first_stable_sweep([row["B_position_sigma_error_m"] < SIGMA_TOLERANCE for row in rows])
        print(f"{label} | stable pose sweep: {pose_sweep} | stable uncertainty sweep: {sigma_sweep} | "
              f"final cost: {rows[-1]['graph_cost']:.3e}")

    differences = []
    damped_nodes, weighted_nodes = estimates
    for damped, weighted, target in zip(damped_nodes, weighted_nodes, TARGETS):
        # Re-express both tangent covariances at the same pose before comparing them.
        left = MODEL.local_jacobian(target, damped.mean)
        right = MODEL.local_jacobian(target, weighted.mean)
        covariance_error = left @ damped.cov @ left.T - right @ weighted.cov @ right.T
        pose_error = MODEL.local(damped.mean, weighted.mean)
        differences.append((np.linalg.norm(damped.mean[:3, 3] - weighted.mean[:3, 3]),
                            np.linalg.norm(pose_error[3:]), np.max(np.abs(covariance_error))))
    position, rotation, covariance = np.max(differences, axis=0)
    print(f"Max final difference | position: {position:.3e} m | rotation: {rotation:.3e} rad | "
          f"covariance max abs: {covariance:.3e}")


def main(sweeps, output_dir, hand_sweeps=HAND_SWEEPS, loopy_sweeps=LOOPY_SWEEPS):
    if not 0 <= MESSAGE_DAMPING < 1 or not 0 < UPDATE_WEIGHT <= 1:
        raise ValueError("Expected 0 ≤ MESSAGE_DAMPING < 1 and 0 < UPDATE_WEIGHT ≤ 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = ((f"Message damping d={MESSAGE_DAMPING:g}", MESSAGE_DAMPING, 1.0),
               (f"Update weight α={UPDATE_WEIGHT:g}", 0.0, UPDATE_WEIGHT))
    for hand, count, name in ((True, hand_sweeps, "hand_comparison"), (False, sweeps, "se3_comparison")):
        print(f"\n{name} | {count} sweeps")
        results = {}
        estimates = []
        for label, damping, weight in methods:
            rows, nodes = run(count, damping, weight, hand=hand)
            results[label] = rows
            estimates.append(nodes)
            if hand:
                report_hand(label, rows)
        if not hand:
            report_se3(results, estimates)

        path = output_dir / name
        save_csv(results, path.with_suffix(".csv"))
        plot(results, path.with_suffix(".png"), hand=hand)
        print(f"Saved {path}.csv and {path}.png")

    print(f"\nloopy_comparison | {loopy_sweeps} sweeps")
    results = {label: run_loopy(loopy_sweeps, damping, weight)
               for label, damping, weight in methods}
    for label, rows in results.items():
        stable = first_stable_sweep([
            max(row[f"{pose}_position_error_m"] for pose in LOOPY_LABELS) < POSE_TOLERANCE
            for row in rows
        ])
        print(f"{label} | stable position sweep: {stable} | final cost: {rows[-1]['graph_cost']:.6g}")
    path = output_dir / "loopy_comparison"
    save_csv(results, path.with_suffix(".csv"))
    plot_loopy(results, path.with_suffix(".png"))
    print(f"Saved {path}.csv and {path}.png")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--hand-sweeps", type=int, default=HAND_SWEEPS)
    parser.add_argument("--sweeps", type=int, default=SWEEPS)
    parser.add_argument("--loopy-sweeps", type=int, default=LOOPY_SWEEPS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if min(args.hand_sweeps, args.sweeps, args.loopy_sweeps) < 1:
        parser.error("Sweep counts must be positive")
    main(args.sweeps, args.output_dir, args.hand_sweeps, args.loopy_sweeps)
