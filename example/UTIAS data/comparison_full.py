from pathlib import Path

from comparision_window import run_cli
from plot_results import plot_full_graph_costs


if __name__ == "__main__":
    metrics = run_cli(full_graph=True)
    output = Path(__file__).resolve().parent / "results" / "full_graph_cost.png"
    plot_full_graph_costs(metrics, output)
    print(f"Saved {output}")
