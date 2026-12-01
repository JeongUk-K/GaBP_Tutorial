import numpy as np

import gabp
import gsolver


INITIAL_MEAN = 0.75
INITIAL_VARIANCE = 1.0

PRIOR_MEAN = 0.75
PRIOR_VARIANCE = 1.0

SQUARED_RANGE = 1.0

MEASUREMENT_VARIANCE = 3.0 / 8.0

ITERATIONS = 10


def main():
    # gsolver의 자세 노드에서 원점 기준 x축 평행이동을 스칼라 상태로 사용한다.
    initial_pose = np.eye(4)
    initial_pose[0, 3] = INITIAL_MEAN
    state = gsolver.SE3PoseVelValue()
    state.pose = initial_pose
    state.vel = np.zeros(6)
    node = gsolver.SE3PoseVel("x", state, INITIAL_VARIANCE * np.eye(12), 0.0)

    prior_pose = np.eye(4)
    prior_pose[0, 3] = PRIOR_MEAN
    prior = gsolver.SE3PoseVelPrior("prior", prior_pose, PRIOR_VARIANCE * np.eye(6))
    measurement = gabp.LandmarkSquaredRangeFactor(
        "squared_range", np.zeros(3), SQUARED_RANGE, MEASUREMENT_VARIANCE,
    )
    graph = gabp.MultiRobotGraph(1)
    graph.add_pose(0, 0.0, node)
    graph.add_factor(0, prior, node)
    graph.add_factor(0, measurement, node)

    print("gsolver")
    print(f"{'iter':>4} {'mean':>14} {'cov':>14}")
    print(f"{0:4d} {node.mu.pose[0, 3]:14.9f} {node.sigma[0, 0]:14.9f}")
    for iteration in range(1, ITERATIONS + 1):
        graph.iterate(message_weight=1.0)
        print(f"{iteration:4d} {node.mu.pose[0, 3]:14.9f} {node.sigma[0, 0]:14.9f}")


if __name__ == "__main__":
    main()
