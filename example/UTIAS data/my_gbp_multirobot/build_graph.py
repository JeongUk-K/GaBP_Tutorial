"""Build one full GBP graph per UTIAS robot."""

from util.gbp_graph import prepare_graph


def build_full_graph(**parameters):
    builder = prepare_graph(**parameters)
    builder.add_all_steps()
    return builder
