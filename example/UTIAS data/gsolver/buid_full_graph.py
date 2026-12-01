from build_graph import prepare_graph


# 윈도우를 적용하기 전에 전체 구간의 GBP 그래프를 구성한다.
def build_full_graph(**parameters):
    builder = prepare_graph(**parameters)
    builder.add_all_steps()
    return builder
