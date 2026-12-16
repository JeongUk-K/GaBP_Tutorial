"""Build the single-graph UTIAS GBP example."""

from util.gbp_graph import prepare_graph


def build_full_graph(**parameters):
    builder = prepare_graph(separate_robots=False, **parameters)
    builder.add_all_steps()
    return builder
