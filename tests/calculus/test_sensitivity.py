"""Adjoint derivatives and condition numbers of the exponential and the logarithm."""

import math

import numpy as np
import pytest

from nuga.calculus import spaces as qc
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace


def dense():
    q = np.linalg.qr(np.random.default_rng(5).normal(size=(5, 5)))[0]
    m = q * np.array([0.6, 0.9, 1.1, 1.4, -1.7]) @ q.T
    return SylvesterQuadraticSpace.sylvester(0.5 * (m + m.T))


SPACES = {"euclidean": lambda: EuclideanQuadraticSpace.euclidean(5), "minkowski": lambda: CanonicalQuadraticSpace.minkowski(5),
          "pga": lambda: CanonicalQuadraticSpace.galilean(5), "dense": dense, "witt": lambda: WittQuadraticSpace.witt(4, 1)}


@pytest.fixture(params=SPACES)
def space(request):
    return SPACES[request.param]()


def skew(rng, size=0.4):
    a = rng.normal(size=(5, 5)) * size
    return a - a.T


def units():
    for i in range(5):
        for j in range(i + 1, 5):
            e = np.zeros((5, 5))
            e[i, j], e[j, i] = math.sqrt(0.5), -math.sqrt(0.5)
            yield e


def test_adjoints(space):
    rng = np.random.default_rng(2)
    b, c, y = space.bivector(skew(rng)), space.bivector(skew(rng)), rng.normal(size=(5, 5))
    rate = qc.differential(lambda x: x.exp(), b, c)
    forward = float(np.sum(y * rate.similarity_matrix_rate()))
    back = qc.exponential_adjoint(b, y)
    assert abs(forward - np.sum(back * c.coefficients_matrix)) < 1e-12 * np.linalg.norm(back) * 5
    s = b.exp()
    w = qc.QuadraticSimilitudeRate(s, 0.0, skew(rng))
    forward = float(np.sum((y - y.T) * qc.differential(lambda x: x.get_logarithm_bivector(), s, w).coefficients_matrix))
    back = qc.logarithm_adjoint(s, y - y.T)
    assert abs(forward - np.sum(back * w.bivector_rate)) < 1e-12 * np.linalg.norm(back) * 5


@pytest.mark.parametrize("size", [0.1, 0.4])
def test_condition_numbers(space, size):
    rng = np.random.default_rng(4)
    for _ in range(5):
        b = space.bivector(skew(rng, size))
        s = b.exp()
        r = s.get_isometry_matrix()
        # The matrix of the derivative for all directions.
        columns = [qc.differential(lambda x: x.exp(), b, space.bivector(e)).similarity_matrix_rate().ravel() for e in units()]
        singular = np.linalg.svd(np.stack(columns, axis=1), compute_uv=False)
        exact = singular[0] * np.linalg.norm(b.coefficients_matrix) / np.linalg.norm(r)
        assert 0.97 * exact <= qc.exponential_condition(b) <= exact * (1.0 + 1e-10)
        if not getattr(space, "is_degenerate", False):
            exact = np.linalg.norm(r) / (singular[-1] * np.linalg.norm(b.coefficients_matrix))
            assert 0.97 * exact <= qc.logarithm_condition(s) <= exact * (1.0 + 1e-8)


def test_limits():
    space = EuclideanQuadraticSpace.euclidean(4)
    zero = space.bivector(np.zeros((4, 4)))
    assert qc.exponential_condition(zero) == 0.0
    assert qc.logarithm_condition(zero.exp()) == math.inf
    # Close to a half turn in two planes the logarithm loses more and more digits.
    conditions = []
    for gap in (1e-1, 1e-3, 1e-5):
        c = np.zeros((4, 4))
        c[0, 1] = c[2, 3] = math.pi - gap
        conditions.append(qc.logarithm_condition(space.bivector(c - c.T).exp()))
    assert conditions[1] > 50.0 * conditions[0] and conditions[2] > 50.0 * conditions[1]
