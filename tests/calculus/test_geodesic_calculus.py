"""Geodesics between subspaces and their derivatives."""

import math

import numpy as np
import pytest

from nuga.calculus import spaces as qc
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.grassmann import GrassmannSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace


def dense(n):
    q = np.linalg.qr(np.random.default_rng(5).normal(size=(n, n)))[0]
    m = q * np.linspace(0.6, 1.7, n) @ q.T
    return SylvesterQuadraticSpace.sylvester(0.5 * (m + m.T))


SPACES = {"grassmann": GrassmannSpace.grassmann, "euclidean": EuclideanQuadraticSpace.euclidean, "dense": dense}


@pytest.fixture(params=SPACES)
def make(request):
    return SPACES[request.param]


@pytest.fixture
def rng():
    return np.random.default_rng(3)


def pair(space, rng, k, equal=False):
    """Two blades with moderate principal angles."""
    n = space.dimensions
    a = space.subspace(rng.normal(size=(n, k)), 1.3)
    w = qc.tangent_bivector(a, space.bivector(0.3 * (lambda x: x - x.T)(rng.normal(size=(n, n)))))
    if equal:  # all principal angles are 0.7
        q = np.linalg.qr(rng.normal(size=(n, n)))[0]
        a = space.subspace(q[:, :k], 1.3)
        return a, space.subspace(math.cos(0.7) * q[:, :k] + math.sin(0.7) * q[:, k:2 * k], 0.8)
    return a, qc.geodesic_exponential(a, w).with_weight(0.8)


def rate(x, rng):
    return qc.QuadraticSubspaceRate(x, rng.normal(), rng.normal(size=x.basis_matrix.shape))


def numbers(d):
    return qc.rate_coordinates(d)


def check(f, x, rates, tolerance=1e-8):
    exact = numbers(qc.differential(f, x, rates))
    reference = qc.finite_difference(f, x, rates)
    np.testing.assert_allclose(exact, numbers(reference.value), atol=tolerance * (1.0 + np.max(np.abs(exact))))


@pytest.mark.parametrize("n,k", [(3, 1), (3, 2), (4, 2), (5, 2), (5, 3), (6, 3)])
def test_logarithm_and_exponential(make, rng, n, k):
    space = make(n)
    a, b = pair(space, rng, k)
    w = qc.geodesic_logarithm(a, b)
    end = qc.geodesic_exponential(a, w)
    assert end.get_gap_distance(b) < 1e-13
    # The length of the bivector is the root of the sum of the squared angles.
    angles = np.array(a.get_principal_angles(b))
    assert abs(math.sqrt(abs(w.norm_squared())) - np.linalg.norm(angles)) < 1e-12
    np.testing.assert_allclose(qc.tangent_bivector(a, w).coefficients_matrix, w.coefficients_matrix, atol=1e-13)
    rates = (rate(a, rng), rate(b, rng))
    check(qc.geodesic_logarithm, (a, b), rates)
    v = space.bivector(rng.normal() * (lambda x: x - x.T)(rng.normal(size=(n, n))))
    check(qc.geodesic_exponential, (a, w), (rates[0], v))
    check(qc.tangent_bivector, (a, v), (rates[0], w))
    # The exponential undoes the logarithm, also for the rates.
    d = qc.differential(lambda x, y: qc.geodesic_exponential(x, qc.geodesic_logarithm(x, y)), (a, b), rates)
    q, q2 = d.subspace.basis_matrix, b.basis_matrix
    np.testing.assert_allclose(d.basis_rate @ (q.T @ q2), rates[1].basis_rate, atol=1e-11)


def test_equal_angles_and_same_subspace(make, rng):
    space = make(6)
    a, b = pair(space, rng, 3, equal=True)
    rates = (rate(a, rng), rate(b, rng))
    check(qc.geodesic_logarithm, (a, b), rates)
    check(lambda x, y: x.get_geodesic_distance(y), (a, b), rates)
    # At the same subspace the logarithm is zero, and its rate is the difference of the velocities.
    d = qc.differential(qc.geodesic_logarithm, (a, a), rates[:1] * 2)
    assert np.max(np.abs(d.coefficients_matrix)) < 1e-14
    other = rate(a, rng)
    d = qc.differential(qc.geodesic_logarithm, (a, a), (rates[0], other))
    np.testing.assert_allclose(d.coefficients_matrix, qc.tangent_bivector(a, other - rates[0]).coefficients_matrix, atol=1e-13)


@pytest.mark.parametrize("n,k", [(3, 1), (4, 2), (5, 3)])
def test_library_methods(make, rng, n, k):
    space = make(n)
    a, b = pair(space, rng, k)
    rates = (rate(a, rng), rate(b, rng))
    check(lambda x, y: x.get_geodesic_distance(y), (a, b), rates)
    for t in (0.0, 0.3, 1.0):
        d = qc.differential(lambda x, y: x.slerp(y, t), (a, b), rates)
        if t == 0.3:
            check(lambda x, y: x.slerp(y, t), (a, b), rates)
        else:
            end, expected = (a, rates[0]) if t == 0.0 else (b, rates[1])
            np.testing.assert_allclose(d.basis_rate, expected.basis_rate, atol=1e-13)
            assert abs(d.relative_weight_rate - expected.relative_weight_rate) < 1e-13
    c = pair(space, rng, k)[0]
    c = qc.geodesic_exponential(a, qc.tangent_bivector(a, space.bivector(0.2 * (lambda x: x - x.T)(rng.normal(size=(n, n))))))
    rates += (rate(c, rng),)
    check(lambda x, y, z: x.get_karcher_mean([x, y, z], 100), (a, b, c), rates)


def test_moving_parameter(rng):
    from nuga.calculus.scalar_jet import ScalarJet

    space = EuclideanQuadraticSpace.euclidean(4)
    a, b = pair(space, rng, 2)
    x = qc.tangent(a, [qc.QuadraticSubspaceRate(a)])
    d = x.slerp(b, ScalarJet.from_rates(0.4, np.array([1.0]))).derivative()
    h = 1e-5
    reference = qc.finite_difference(lambda s: a.slerp(b, float(s[0])), np.array([0.4]), np.array([1.0]), step=1e-2).value
    np.testing.assert_allclose(numbers(d), numbers(reference), atol=1e-9)


def test_distance_of_different_dimensions(make, rng):
    space = make(5)
    a, b = space.subspace(rng.normal(size=(5, 1)), 1.0), space.subspace(rng.normal(size=(5, 3)), 1.0)
    check(lambda x, y: x.get_geodesic_distance(y), (a, b), (rate(a, rng), rate(b, rng)))


def test_transport_and_curvature(make, rng):
    space = make(5)
    a, b = pair(space, rng, 2)
    w = qc.geodesic_logarithm(a, b)
    skew = [space.bivector((lambda x: x - x.T)(rng.normal(size=(5, 5)))) for _ in range(3)]
    moved = qc.parallel_transport(a, w, skew[0])
    # The transport keeps lengths, and the result is tangent at the end. The direction transports to itself.
    np.testing.assert_allclose(qc.tangent_bivector(b, moved).coefficients_matrix, moved.coefficients_matrix, atol=1e-12)
    assert abs(moved.norm_squared() / qc.tangent_bivector(a, skew[0]).norm_squared() - 1.0) < 1e-12
    np.testing.assert_allclose(qc.parallel_transport(a, w, w).coefficients_matrix, w.coefficients_matrix, atol=1e-12)
    check(qc.parallel_transport, (a, skew[1] * 0.2, skew[0]), (rate(a, rng), skew[2], skew[1]))
    check(qc.sectional_curvature, (a, skew[0], skew[1]), (rate(a, rng), skew[2], skew[0]))
    assert 0.0 <= qc.sectional_curvature(a, skew[0], skew[1]) <= 2.0 + 1e-12


def test_curvature_of_known_manifolds(rng):
    space = EuclideanQuadraticSpace.euclidean(4)
    e = np.eye(4)
    line = space.subspace(e[:, :1], 1.0)
    bivectors = [space.bivector((lambda x: x - x.T)(rng.normal(size=(4, 4)))) for _ in range(2)]
    assert abs(qc.sectional_curvature(line, *bivectors) - 1.0) < 1e-13
    plane = space.subspace(e[:, :2], 1.0)

    def turn(*pairs):
        return space.bivector(sum(s * (np.outer(e[j], e[i]) - np.outer(e[i], e[j])) for i, j, s in pairs))

    assert abs(qc.sectional_curvature(plane, turn((0, 2, 1), (1, 3, 1)), turn((0, 3, 1), (1, 2, -1))) - 2.0) < 1e-14
    assert abs(qc.sectional_curvature(plane, turn((0, 2, 1)), turn((1, 3, 1)))) < 1e-14


def test_errors(rng):
    space = EuclideanQuadraticSpace.euclidean(4)
    e = np.eye(4)
    a, b = space.subspace(e[:, :2], 1.0), space.subspace(e[:, [0, 2]], 1.0)
    with pytest.raises(ValueError, match="right angle"):
        qc.geodesic_logarithm(a, b)
    with pytest.raises(ValueError, match="orientation"):
        qc.geodesic_logarithm(a, -a)
    with pytest.raises(ValueError, match="zero"):
        qc.differential(lambda x: x.get_geodesic_distance(a), a, rate(a, rng))
    minkowski = CanonicalQuadraticSpace.minkowski(4)
    c = minkowski.subspace(e[:, :2], 1.0)
    with pytest.raises(ValueError, match="positive definite"):
        qc.geodesic_logarithm(c, c)
