import csv
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from weakref import ref

import numpy as np

from example.se2_factors import (
    SE2_MANIFOLD, pose_jacobian, pose_residual, range_bearing_jacobian, range_bearing_residual, to_se2,
)
from example.toy_example.util.geometry import Problem, odometry_motions, planar_poses, reference_poses, transform
from example.toy_example.my_gbp import build_graph as toy
from solver.my_gbp_cpp import FactorGraph as CppGraph
from solver.my_gbp_python import FactorGraph as PythonGraph
from solver.my_gbp_python.manifold import SE2 as PythonSE2


def make_parity_problem():
    # Keep the landmark-constrained regression fixture independent of the editable demo.
    timestamps = np.arange(21, dtype=float)
    start = np.array([(0.0, 0.0, 0.10), (0.9, 3.1, 0.05), (5.4, 1.5, 2.45)])
    offsets = np.array([(0.12, -0.08, 0.06), (-0.14, 0.16, -0.08), (0.10, 0.12, 0.05)])
    references = reference_poses(timestamps, start, (0.23, 0.20, 0.14), (0.015, -0.020, 0.027))
    bias = np.array([0.018, -0.005, np.deg2rad(0.8)])
    motions = planar_poses(odometry_motions(references, 1.0, bias)).swapaxes(0, 1)
    return Problem(timestamps, references, motions, start + offsets, ((0, 1), (1, 2), (2, 0)),
                   np.array([(-0.35, 4.4), (6.0, 4.5)]), 0, 0.01**2 * np.eye(3),
                   0.05**2 * np.eye(3), np.diag([0.1**2, np.deg2rad(3.0)**2]))


def solve_parity_problem(problem, iterations, window_size):
    robot_count, step_count = problem.references.shape[:2]
    estimates = np.empty((step_count, robot_count, 3, 3))
    estimates[0] = [to_se2(transform(*pose)) for pose in problem.initial_poses]
    motions = np.array([[to_se2(transform(*motion)) for motion in row] for row in problem.motions])
    frames = []

    for step in range(step_count):
        if step > 0:
            estimates[step] = estimates[step - 1] @ motions[step - 1]
        if window_size is None and step + 1 < step_count:
            continue
        first = 0 if window_size is None else max(0, step + 1 - window_size)
        active = estimates[first:step + 1]
        graph, nodes = toy.build_graph(problem, active, first=first, native_factors=False)
        for iteration in range(iterations + 1):
            if iteration > 0:
                graph.synchronous_iteration()
                active[:] = [[node.mean for node in row] for row in nodes]
            rotation = active[..., :2, :2]
            covariance = np.array([[node.cov[:2, :2] for node in row] for row in nodes])
            frames.append((planar_poses(active), rotation @ covariance @ rotation.swapaxes(-1, -2)))
    return estimates, frames


class ParityTest(unittest.TestCase):
    def test_huber_loss_reweights_factor_on_relinearization(self):
        graph = CppGraph()
        node = graph.add_variable(1, prior_mean=[0.0], prior_cov=[[1.0]])
        factor = graph.add_factor(
            [node], lambda x: x, [10.0], [[4.0]], jac_fn=lambda _: [[1.0]],
            loss="huber", mahalanobis_threshold=2.0,
        )
        self.assertEqual(factor.huber_threshold, 2.0)
        np.testing.assert_allclose(factor.factor.lam, [[0.1]])
        np.testing.assert_allclose(factor.factor.eta, [[1.0]])
        self.assertAlmostEqual(graph.energy(), 8.0)

        graph.synchronous_iteration()
        estimate = node.mean.item()
        self.assertAlmostEqual(estimate, 1.0 / 1.1)
        graph.relinearise_factors()
        np.testing.assert_allclose(factor.factor.lam, [[1.0 / (10.0 - estimate)]])
        np.testing.assert_allclose(factor.factor.eta, [[1.0]])

        near = graph.add_factor([node], lambda x: x, [1.0], [[4.0]], jac_fn=lambda _: [[1.0]],
                                loss="huber")
        plain = graph.add_factor([node], lambda x: x, [1.0], [[4.0]], jac_fn=lambda _: [[1.0]])
        np.testing.assert_allclose(near.factor.lam, plain.factor.lam)
        np.testing.assert_allclose(near.factor.eta, plain.factor.eta)
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            graph.add_factor([node], lambda x: x, [1.0], [[4.0]], jac_fn=lambda _: [[1.0]],
                             loss="huber", mahalanobis_threshold=0.0)

    def test_native_se2_relinearization_matches_python_factors(self):
        covariance = np.diag([0.03, 0.06, 0.02])
        observation_covariance = np.diag([0.08, 0.04])
        prior = to_se2(transform(0.2, -0.3, 2.8))
        odometry = to_se2(transform(0.5, 0.03, 0.5))
        landmark = np.array([1.6, -1.2])
        measurement = np.array([1.4, 2.9])

        def build(native):
            graph = CppGraph()
            first, second = [graph.add_variable(3, prior_mean=to_se2(transform(*pose)), manifold=SE2_MANIFOLD)
                             for pose in ((0.3, -0.4, 2.9), (-0.1, -0.1, -2.9))]
            if native:
                graph.add_pose_prior(first, prior, covariance)
                graph.add_odometry(first, second, odometry, covariance)
            else:
                graph.add_factor([first], pose_residual, np.zeros(3), covariance,
                                 jac_fn=pose_jacobian, args=(prior,))
                graph.add_factor([first, second], pose_residual, np.zeros(3), covariance,
                                 jac_fn=pose_jacobian, args=(odometry,))
            # Keep a Python factor between native factors to exercise the mixed execution path.
            graph.add_factor([second], pose_residual, np.zeros(3), covariance,
                             jac_fn=pose_jacobian, args=(prior @ odometry,))
            if native:
                graph.add_robot_observation(first, second, measurement, observation_covariance)
            else:
                graph.add_factor([first, second], range_bearing_residual, np.zeros(2), observation_covariance,
                                 jac_fn=range_bearing_jacobian, args=(measurement,))
            for variable in (first, second):
                if native:
                    graph.add_landmark_observation(variable, landmark, measurement, observation_covariance)
                else:
                    graph.add_factor([variable], range_bearing_residual, np.zeros(2), observation_covariance,
                                     jac_fn=range_bearing_jacobian, args=(measurement, landmark))
            return graph

        native, reference = build(True), build(False)
        for iteration in range(8):
            if iteration == 5:
                native.prune_before(1)
                reference.prune_before(1)
            if iteration:
                native.synchronous_iteration()
                reference.synchronous_iteration()
            self.assertEqual(native.n_factor_nodes, reference.n_factor_nodes)
            for actual, expected in zip(native.factors, reference.factors):
                np.testing.assert_allclose(actual.compute_residual(), expected.compute_residual(), atol=1e-10)
                np.testing.assert_allclose(actual.factor.lam, expected.factor.lam, atol=1e-10)
                np.testing.assert_allclose(actual.factor.eta, expected.factor.eta, atol=1e-10)
            for actual, expected in zip(native.var_nodes, reference.var_nodes):
                np.testing.assert_allclose(actual.mean, expected.mean, atol=1e-10)
                np.testing.assert_allclose(actual.cov, expected.cov, atol=1e-10)

    def test_native_landmark_wraps_bearing_and_handles_coincident_position(self):
        graph = CppGraph()
        pose = graph.add_variable(3, prior_mean=np.eye(3), manifold=SE2_MANIFOLD)
        measurement = np.array([1.0, np.pi - 0.01])
        behind = graph.add_landmark_observation(pose, [-np.cos(0.01), -np.sin(0.01)], measurement, np.eye(2))
        coincident = graph.add_landmark_observation(pose, [0.0, 0.0], measurement, np.eye(2))
        np.testing.assert_allclose(behind.compute_residual().ravel(), [0.0, 0.02], atol=1e-12)
        np.testing.assert_array_equal(coincident.compute_residual(), np.zeros((2, 1)))
        np.testing.assert_array_equal(coincident.factor.lam, np.zeros((3, 3)))

    def test_native_robot_observation_wrap_and_right_tangent_jacobian(self):
        observer = to_se2(transform(0.2, -0.3, 0.46))
        target_position = observer @ np.array([-1.4 * np.cos(0.01), -1.4 * np.sin(0.01), 1.0])
        target = to_se2(transform(*target_position[:2], -1.2))
        measurement = np.array([1.3, np.pi - 0.01])
        covariance = np.array([[0.04, 0.006], [0.006, 0.02]])

        def build_factor(poses):
            graph = CppGraph()
            nodes = [graph.add_variable(3, prior_mean=pose, manifold=SE2_MANIFOLD) for pose in poses]
            return graph.add_robot_observation(*nodes, measurement, covariance)

        states = [observer, target]
        factor = build_factor(states)
        residual = factor.compute_residual().ravel()
        np.testing.assert_allclose(residual, [0.1, 0.02], atol=1e-12)
        epsilon = 1e-6
        columns = []
        for endpoint in range(2):
            for delta in epsilon * np.eye(3):
                plus, minus = states.copy(), states.copy()
                plus[endpoint] = SE2_MANIFOLD.retract(states[endpoint], delta)
                minus[endpoint] = SE2_MANIFOLD.retract(states[endpoint], -delta)
                difference = build_factor(plus).compute_residual() - build_factor(minus).compute_residual()
                columns.append(difference.ravel() / (2 * epsilon))
        jacobian = np.column_stack(columns)
        weighted = jacobian.T @ np.linalg.inv(covariance)
        np.testing.assert_allclose(factor.factor.lam, weighted @ jacobian, atol=1e-7)
        np.testing.assert_allclose(factor.factor.eta.ravel(), -(weighted @ residual), atol=1e-8)
        np.testing.assert_array_equal(factor.factor.lam[:, -1], np.zeros(6))

        coincident = build_factor([observer, observer])
        np.testing.assert_array_equal(coincident.compute_residual(), np.zeros((2, 1)))
        np.testing.assert_array_equal(coincident.factor.lam, np.zeros((6, 6)))

    def test_initial_cavity_covariance_is_separate_from_prior(self):
        graph = CppGraph()
        left = graph.add_variable(1, initial_cov=[[0.1]])
        right = graph.add_variable(1, initial_cov=[[0.2]])
        np.testing.assert_allclose(left.cov, [[0.1]])
        np.testing.assert_allclose(left.prior.lam, [[1e-6]])

        def connect(first, second):
            return graph.add_factor([first, second], lambda x: x[1] - x[0],
                                    [0.0], [[1.0]], jac_fn=lambda _: [[-1.0, 1.0]])

        factor = connect(left, right)
        graph.synchronous_iteration()
        np.testing.assert_allclose(factor.messages[0].lam, [[5.0 / 6.0]])
        np.testing.assert_allclose(factor.messages[1].lam, [[10.0 / 11.0]])
        current_precision = left.belief.lam[0, 0]

        added = graph.add_variable(1)
        new_factor = connect(left, added)
        graph.compute_all_messages()
        np.testing.assert_allclose(factor.messages[0].lam, [[1e-6 / (1.0 + 1e-6)]])
        np.testing.assert_allclose(new_factor.messages[1].lam, [[current_precision / (1.0 + current_precision)]])
        np.testing.assert_allclose(left.prior.lam, [[1e-6]])

    def test_weighted_belief_step(self):
        graph = CppGraph()
        variable = graph.add_variable(1, [0.0], [[2.0]])
        graph.add_factor([variable], lambda x: x, [1.0], [[1.0]], jac_fn=lambda _: [[1.0]])
        graph.synchronous_iteration(update_weight=0.25)
        np.testing.assert_allclose(variable.mean, [[1.0 / 6.0]])
        np.testing.assert_allclose(variable.cov, [[2.0 / 3.0]])

    def test_pruning_preserves_active_messages_and_ids(self):
        graph = CppGraph()
        old, left, right = [graph.add_variable(1, [value]) for value in (0.0, 0.5, 1.0)]
        anchor = graph.add_factor([right], lambda x: x, [2.0], [[1.0]], jac_fn=lambda _: [[1.0]])
        expired = graph.add_factor([old, left], lambda x: x[1] - x[0], [0.5], [[1.0]],
                                   jac_fn=lambda _: [[-1.0, 1.0]])
        active = graph.add_factor([left, right], lambda x: x[1] - x[0], [0.5], [[1.0]],
                                  jac_fn=lambda _: [[-1.0, 1.0]])
        graph.synchronous_iteration()
        previous_mean = left.mean
        previous_messages = active.messages

        graph.prune_before(left.variableID)
        self.assertEqual([node.variableID for node in graph.var_nodes], [left.variableID, right.variableID])
        self.assertEqual([factor.factorID for factor in graph.factors], [anchor.factorID, active.factorID])
        self.assertEqual(graph.n_edges, 3)
        np.testing.assert_array_equal(left.mean, previous_mean)
        for current, previous in zip(active.messages, previous_messages):
            np.testing.assert_array_equal(current.eta, previous.eta)
            np.testing.assert_array_equal(current.lam, previous.lam)
        with self.assertRaises(IndexError):
            _ = old.mean
        with self.assertRaises(IndexError):
            _ = expired.messages

        added = graph.add_variable(1, [2.0])
        graph.add_factor([right, added], lambda x: x[1] - x[0], [0.5], [[1.0]],
                         jac_fn=lambda _: [[-1.0, 1.0]])
        converged, _, _ = graph.solve(max_iters=20)
        self.assertTrue(converged)
        self.assertGreater(added.variableID, right.variableID)
        np.testing.assert_allclose(graph.get_means(), [1.5, 2.0, 2.5], atol=1e-5)

    def test_callbacks_can_capture_graph(self):
        def create_graph():
            graph = CppGraph()
            variable = graph.add_variable(1)

            def predict(x):
                return x * variable.dofs

            graph.add_factor([variable], predict, [1.0], [[1.0]], jac_fn=lambda x: [[1.0]])
            graph.synchronous_iteration()
            return ref(graph)

        graph_ref = create_graph()
        gc.collect()
        self.assertIsNone(graph_ref())

    def test_damps_both_message_parameters_in_the_current_tangent_space(self):
        graph = CppGraph()
        node = graph.add_variable(1, [1.0], [[1.0]])
        factor = graph.add_factor([node], lambda x: x * x, [4.0], [[1.0]],
                                  jac_fn=lambda x: [[2.0 * x[0]]])
        graph.synchronous_iteration()
        np.testing.assert_allclose(node.mean, [[2.2]])

        graph.relinearise_factors()
        graph.eta_damping = 0.5
        graph.synchronous_iteration(local_relin=False)

        # At x=2.2, the rebased old message is (eta=1.2, lam=4), and the new
        # message from the squared-state measurement is (eta=-3.696, lam=19.36).
        np.testing.assert_allclose(factor.messages[0].eta, [[-1.248]])
        np.testing.assert_allclose(factor.messages[0].lam, [[11.68]])
        np.testing.assert_allclose(node.mean, [[2.2 + (-1.248 - 1.2) / 12.68]])
        np.testing.assert_allclose(node.cov, [[1.0 / 12.68]])

    def test_euclidean_messages_and_relinearization(self):
        def make_graph(graph_type):
            graph = graph_type(beta=1e-7, min_linear_iters=2, num_undamped_iters=1)
            variables = [graph.add_variable(1, [mean], [[variance]])
                         for mean, variance in [(1.0, 1.5), (-0.6, 2.0), (0.4, 0.5)]]
            graph.add_factor(variables, lambda x: x[0] * x[1] + x[2], [1.2], [[0.3]],
                             jacobian="analytic", jac_fn=lambda x: [[x[1], x[0], 1.0]])
            graph.add_factor(variables[1:], lambda x: x[0] - x[1], [0.2], [[0.4]],
                             jacobian="analytic", jac_fn=lambda x: [[1.0, -1.0]])
            graph.add_factor(variables[:1], lambda x: x[0], [0.3], [[0.5]],
                             jacobian="analytic", jac_fn=lambda x: [[1.0]])
            return graph

        reference, actual = make_graph(PythonGraph), make_graph(CppGraph)
        for local_relin in (True,) * 8 + (False,) * 4:
            reference.synchronous_iteration(local_relin=local_relin)
            actual.synchronous_iteration(local_relin=local_relin)
            np.testing.assert_allclose(actual.get_means(), reference.get_means(), atol=1e-10)
            np.testing.assert_allclose([v.cov for v in actual.var_nodes], [v.cov for v in reference.var_nodes],
                                       atol=1e-10)
            self.assertAlmostEqual(actual.energy(), reference.energy(), places=10)
            for left, right in zip(actual.factors, reference.factors):
                self.assertEqual(left.iters_since_relin, right.iters_since_relin)
                self.assertEqual(left.eta_damping, right.eta_damping)
                for lhs, rhs in zip(left.messages, right.messages):
                    np.testing.assert_allclose(lhs.eta, rhs.eta, atol=1e-10)
                    np.testing.assert_allclose(lhs.lam, rhs.lam, atol=1e-10)

    def test_analytic_required_and_history(self):
        graph = CppGraph()
        variable = graph.add_variable(1, [0.0], [[2.0]])
        with self.assertRaisesRegex(ValueError, "analytic Jacobian"):
            graph.add_factor([variable], lambda x: x, [1.0], [[1.0]])
        with self.assertRaisesRegex(ValueError, "analytic Jacobian"):
            graph.add_factor([variable], lambda x: x, [1.0], [[1.0]], jacobian="jax")
        with self.assertRaisesRegex(ValueError, "Analytic Jacobian"):
            graph.add_factor([variable], lambda x: [x[0], x[0]], [1.0, 1.0], np.eye(2),
                             jac_fn=lambda x: [[1.0, 1.0]])
        self.assertEqual(graph.n_factor_nodes, 0)
        self.assertEqual(graph.n_edges, 0)
        graph.add_factor([variable], lambda x: x, [1.0], [[1.0]], jac_fn=lambda x: [[1.0]])

        with TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            converged, count, frames = graph.solve(max_iters=10, history=True, history_path=path)
            self.assertTrue(converged)
            self.assertEqual(len(frames), count)
            self.assertEqual(frames[-1]["means"][0].shape, (1, 1))
            with path.open(encoding="utf-8-sig") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ["iteration", "variable_id", "mean", "cov"])
            self.assertEqual(len(rows), count + 1)
        np.testing.assert_allclose(variable.mean, [[2.0 / 3.0]])
        np.testing.assert_allclose(variable.cov, [[2.0 / 3.0]])

    def test_se2_toy_full_and_sliding(self):
        problem = make_parity_problem()
        for iterations, window_size in ((50, None), (5, 5)):
            with self.subTest(window_size=window_size):
                with patch.multiple(toy, FactorGraph=PythonGraph, SE2_MANIFOLD=PythonSE2()):
                    reference, reference_frames = solve_parity_problem(problem, iterations, window_size)
                actual, frames = solve_parity_problem(problem, iterations, window_size)
                np.testing.assert_allclose(actual, reference, atol=1e-8, rtol=1e-8)
                self.assertEqual(len(frames), len(reference_frames))
                for (poses, covariance), (expected_poses, expected_covariance) in zip(frames, reference_frames):
                    # Early Schur complements combine nearly uninformative priors with large factor weights.
                    np.testing.assert_allclose(poses, expected_poses, atol=1e-7, rtol=1e-8)
                    np.testing.assert_allclose(covariance, expected_covariance, atol=1e-7, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()
