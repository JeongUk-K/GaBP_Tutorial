import unittest

import numpy as np

from example.se2_factors import PLANAR_INDICES, SE2_MANIFOLD, range_bearing_jacobian, range_bearing_residual, to_se2
from example.toy_example.util.geometry import transform
from example.toy_example.my_gbp_multirobot.build_graph import build_graph
from example.toy_example.util.problem import initial_transforms, make_problem
from solver.my_gbp_cpp import MultiRobotGraph_my_gbp


class MultiRobotTests(unittest.TestCase):
    def test_native_robot_observation_matches_callback_across_exchanges(self):
        measurement = np.array([1.3, -0.4])
        covariance = np.diag([0.04, 0.02])

        def build(native):
            robots = MultiRobotGraph_my_gbp(2)
            nodes = [local.add_variable(3, prior_mean=to_se2(transform(*pose)), prior_cov=np.eye(3),
                                        manifold=SE2_MANIFOLD)
                     for local, pose in zip(robots.graphs, [(0.0, 0.0, 0.6), (1.0, 0.4, -1.0)])]
            if native:
                factor_id = robots.add_robot_observation(*nodes, measurement, covariance)
            else:
                factor_id = robots.add_cross_factor(nodes, range_bearing_residual, np.zeros(2), covariance,
                                                   jac_fn=range_bearing_jacobian, args=(measurement,))
            return robots, nodes, factor_id

        native, actual, factor_id = build(True)
        reference, expected, _ = build(False)
        for _ in range(5):
            native.iterate_internal()
            reference.iterate_internal()
            native.iterate_external()
            reference.iterate_external()
            for node, oracle in zip(actual, expected):
                np.testing.assert_allclose(node.mean, oracle.mean, atol=1e-10)
                np.testing.assert_allclose(node.cov, oracle.cov, atol=1e-10)

        with self.assertRaisesRegex(ValueError, "cross-robot factors"):
            native.graphs[0].prune_before(1)
        native.remove_cross_factor(factor_id)
        native.graphs[0].prune_before(1)

    def test_native_parallel_robot_batches_match_serial_sweeps(self):
        problem = make_problem()
        initial = initial_transforms(problem)[..., PLANAR_INDICES, :][..., PLANAR_INDICES]
        serial, serial_nodes = build_graph(problem, initial)
        parallel, parallel_nodes = build_graph(problem, initial)

        def check_beliefs():
            for actual_row, expected_row in zip(parallel_nodes, serial_nodes):
                for actual, expected in zip(actual_row, expected_row):
                    np.testing.assert_array_equal(actual.mean, expected.mean)
                    np.testing.assert_array_equal(actual.cov, expected.cov)

        for sweeps in (0, 1, 5, 3):
            for _ in range(sweeps):
                serial.iterate_internal(update_weight=0.75)
            parallel.iterate_internal_parallel(sweeps, update_weight=0.75)
            check_beliefs()
            serial.iterate_external()
            parallel.iterate_external()
            check_beliefs()

    def test_local_sweeps_use_cached_cross_messages_until_the_next_exchange(self):
        robots = MultiRobotGraph_my_gbp(2)
        left, right = robots.graphs
        a = left.add_variable(1, prior_mean=[0.0], prior_cov=[[1.0]])
        b = right.add_variable(1, prior_mean=[4.0], prior_cov=[[1.0]])
        edge = robots.add_cross_factor([a, b], lambda x: [x[0] - x[1]], [0.0], [[1.0]],
                                       jac_fn=lambda _: [[1.0, -1.0]])

        def means():
            return [a.mean.item(), b.mean.item()]

        for _ in range(10):
            robots.iterate_internal()
        np.testing.assert_allclose(means(), [0.0, 4.0])

        robots.iterate_external()
        np.testing.assert_allclose(means(), [4 / 3, 8 / 3])

        left.add_factor([a], lambda x: x, [3.0], [[1.0]], jac_fn=lambda _: [[1.0]])
        robots.iterate_internal_parallel(10)
        np.testing.assert_allclose(means(), [2.0, 8 / 3])

        robots.iterate_external()
        # The updated cavity at A includes its local factor, but excludes the message from B.
        np.testing.assert_allclose(means(), [2.0, 3.0])

        with self.assertRaisesRegex(ValueError, "cross-robot factors"):
            right.prune_before(1)
        robots.remove_cross_factor(edge)
        right.prune_before(1)
        left.synchronous_iteration()
        self.assertAlmostEqual(a.mean.item(), 1.5)
