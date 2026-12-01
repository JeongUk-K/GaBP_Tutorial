from build_sliding_window_graph import prepare_graph


# 모든 시각의 팩터와 초기 자세를 모아 전체 그래프를 한 번만 구성한다.
def build_full_graph(**parameters):
    builder = prepare_graph(**parameters)
    for step in range(len(builder.result.timestamps)):
        builder.active_steps.append(builder.build_step_factors(step))
    builder.assemble_graph()
    return builder
