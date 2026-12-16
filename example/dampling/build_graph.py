"""Tree and cyclic SE(3) graphs for comparing damping and update weight."""

import numpy as np

from solver.GaBP_solver import FactorGraph
from solver.GaBP_solver.manifold import SE3


MODEL = SE3()
ANCHOR_COV = np.diag(np.square([0.06, 0.09, 0.08, 0.12, 0.10, 0.09]))
RELATIVE_COV = np.diag(np.square([0.14, 0.09, 0.12, 0.13, 0.11, 0.15]))
ANCHOR = MODEL.retract(np.eye(4), np.array([0.2, -0.4, 0.5, 0.2, -0.3, 0.12]))
MEASUREMENT = MODEL.retract(np.eye(4), np.array([1.0, 0.4, 0.6, -0.25, 0.35, 0.45]))
TARGETS = (ANCHOR, ANCHOR @ MEASUREMENT)
INITIAL_OFFSETS = ((0.18, -0.22, 0.28, 0.25, -0.30, 0.15),
                   (-0.35, 0.25, -0.45, -0.30, 0.35, 0.55))

# 손계산용 그래프도 SE(3)를 사용한다. x축 이동만 있고 두 관측의 분산은 1이다.
HAND_ANCHOR = MODEL.retract(np.eye(4), np.array([2., 0., 0., 0., 0., 0.]))
HAND_MEASUREMENT = MODEL.retract(np.eye(4), np.array([2., 0., 0., 0., 0., 0.]))
HAND_TARGETS = (HAND_ANCHOR, HAND_ANCHOR @ HAND_MEASUREMENT)

LOOPY_LABELS = ("A", "B", "C")
# The closing measurement C → A disagrees with the path A → B → C by 1 m.
LOOPY_EDGES = ((0, 1, 2.0), (1, 2, 2.0), (2, 0, -3.0))


def adjoint(pose):
    rotation = pose[:3, :3]
    x, y, z = pose[:3, 3]
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.block([[rotation, skew @ rotation], [np.zeros((3, 3)), rotation]])


def relative_residual(states, measurement=MEASUREMENT):
    first, second = states
    return MODEL.local(first @ measurement, second)


def relative_jacobian(states, measurement=MEASUREMENT):
    first, second = states
    second_jacobian = MODEL.local_jacobian(first @ measurement, second)
    # The first pose's right perturbation appears as -Ad(B^-1 A) delta in the relative pose.
    first_jacobian = -second_jacobian @ adjoint(np.linalg.solve(second, first))
    return np.hstack((first_jacobian, second_jacobian))


def build_graph(eta_damping, *, hand=False):
    graph = FactorGraph(eta_damping=eta_damping)
    if hand:
        anchor, measurement = HAND_ANCHOR, HAND_MEASUREMENT
        anchor_cov, relative_cov = np.eye(6), np.eye(6)
        initial = (np.eye(4), np.eye(4))
    else:
        anchor, measurement = ANCHOR, MEASUREMENT
        anchor_cov, relative_cov = ANCHOR_COV, RELATIVE_COV
        initial = tuple(MODEL.retract(target, np.asarray(offset))
                        for target, offset in zip(TARGETS, INITIAL_OFFSETS))
    nodes = tuple(graph.add_variable(6, pose, manifold=MODEL) for pose in initial)
    graph.add_factor(
        nodes[:1], lambda states: MODEL.local(anchor, states[0]), np.zeros(6), anchor_cov,
        jac_fn=lambda states: MODEL.local_jacobian(anchor, states[0]),
    )
    graph.add_factor(nodes, relative_residual, np.zeros(6), relative_cov,
                     jac_fn=relative_jacobian, args=(measurement,))
    return graph, nodes


def build_loopy_graph(eta_damping):
    graph = FactorGraph(eta_damping=eta_damping)
    nodes = tuple(graph.add_variable(6, np.eye(4), manifold=MODEL) for _ in LOOPY_LABELS)
    graph.add_factor(
        nodes[:1], lambda states: MODEL.local(HAND_ANCHOR, states[0]), np.zeros(6), np.eye(6),
        jac_fn=lambda states: MODEL.local_jacobian(HAND_ANCHOR, states[0]),
    )
    for first, second, dx in LOOPY_EDGES:
        measurement = np.eye(4)
        measurement[0, 3] = dx
        graph.add_factor((nodes[first], nodes[second]), relative_residual, np.zeros(6), np.eye(6),
                         jac_fn=relative_jacobian, args=(measurement,))
    return graph, nodes


def loopy_x_reference(nodes):
    """Solve the x-axis normal equations, including the solver's weak priors."""
    design = np.zeros((1 + len(LOOPY_EDGES), len(nodes)))
    design[0, 0] = 1.0
    for row, (first, second, _) in enumerate(LOOPY_EDGES, start=1):
        design[row, first] = -1.0
        design[row, second] = 1.0
    observations = [HAND_ANCHOR[0, 3], *(dx for _, _, dx in LOOPY_EDGES)]
    priors = [node.prior for node in nodes]
    precision = design.T @ design + np.diag([prior.lam[0, 0] for prior in priors])
    information = design.T @ observations + np.array([prior.eta[0, 0] for prior in priors])
    return np.linalg.solve(precision, information), np.diag(np.linalg.inv(precision))
