import csv
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from weakref import ref

import numpy as np

from example.toy_example.my_gbp import build_graph as toy
from example.toy_example.my_gbp.multirobot_example import make_problem
from solver.my_gbp_cpp import FactorGraph as CppGraph
from solver.my_gbp_python import FactorGraph as PythonGraph
from solver.my_gbp_python.manifold import SE2 as PythonSE2


class ParityTest(unittest.TestCase):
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

    def test_euclidean_messages_and_damping(self):
        def make_graph(graph_type):
            graph = graph_type(eta_damping=0.35, beta=1e-7, min_linear_iters=2, num_undamped_iters=1)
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
        problem = make_problem()
        for iterations, window_size in ((50, None), (5, 5)):
            with self.subTest(window_size=window_size):
                options = dict(iterations=iterations, eta_damping=0.0, window_size=window_size, history=True)
                with patch.multiple(toy, FactorGraph=PythonGraph, SE2_MANIFOLD=PythonSE2()):
                    reference, reference_frames = toy.solve_problem(problem, **options)
                actual, frames = toy.solve_problem(problem, **options)
                np.testing.assert_allclose(actual, reference, atol=1e-8, rtol=1e-8)
                self.assertEqual(len(frames), len(reference_frames))
                for frame, expected in zip(frames, reference_frames):
                    # Early Schur complements combine nearly uninformative priors with large factor weights.
                    np.testing.assert_allclose(frame.poses, expected.poses, atol=1e-7, rtol=1e-8)
                    np.testing.assert_allclose(frame.xy_covariances, expected.xy_covariances, atol=1e-7, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()
