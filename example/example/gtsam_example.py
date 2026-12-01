import gtsam
import numpy as np


INITIAL_MEAN = 0.75
INITIAL_VARIANCE = 1.0

PRIOR_MEAN = 0.75
PRIOR_VARIANCE = 1.0

SQUARED_RANGE = 1.0

MEASUREMENT_VARIANCE = 3.0 / 8.0

ITERATIONS = 10

KEY = gtsam.symbol("x", 0)


def squared_range_error(_, values, jacobians):
    x = values.atDouble(KEY)
    if jacobians is not None:
        jacobians[0] = np.array([[2.0 * x]])
    return np.array([x**2 - SQUARED_RANGE])


def main():
    graph = gtsam.NonlinearFactorGraph()
    prior_noise = gtsam.noiseModel.Isotropic.Variance(1, PRIOR_VARIANCE)
    range_noise = gtsam.noiseModel.Isotropic.Variance(1, MEASUREMENT_VARIANCE)
    graph.add(gtsam.PriorFactorDouble(KEY, PRIOR_MEAN, prior_noise))
    graph.add(gtsam.CustomFactor(range_noise, [KEY], squared_range_error))
    initial = gtsam.Values()
    initial.insert(KEY, INITIAL_MEAN)
    optimizer = gtsam.GaussNewtonOptimizer(graph, initial)

    print("GTSAM · Gauss-Newton")
    print(f"{'iter':>4} {'mean':>14} {'cov':>14}")
    print(f"{0:4d} {INITIAL_MEAN:14.9f} {INITIAL_VARIANCE:14.9f}")
    for iteration in range(1, ITERATIONS + 1):
        # 이번 증분을 계산한 것과 같은 선형 그래프에서 주변 분산을 구한다.
        linear_graph = optimizer.iterate()
        values = optimizer.values()
        covariance = gtsam.Marginals(linear_graph, values).marginalCovariance(KEY)[0, 0]
        print(f"{iteration:4d} {values.atDouble(KEY):14.9f} {covariance:14.9f}")


if __name__ == "__main__":
    main()
