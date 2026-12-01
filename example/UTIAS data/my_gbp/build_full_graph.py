from build_graph import prepare_graph


def build_full_graph(**parameters):
    """윈도우 제한 없이 전체 팩터 그래프를 구성한다."""
    builder = prepare_graph(**parameters)
    builder.add_all_steps()
    return builder
