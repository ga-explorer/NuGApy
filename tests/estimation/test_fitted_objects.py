"""Fitted flats, rounds and subspaces, and their derivatives by the data points."""

import numpy as np
import pytest

from nuga.calculus import spaces as qc
from nuga.estimation import fit_flat, fit_round, principal_subspace
from nuga.geometry import CanonicalCGaGeometricSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace


def cloud(rng, n, k, count=15, noise=0.05, far=0.0):
    """Points near a flat of dimension k."""
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    return far + rng.normal(size=(count, k)) @ (q[:, :k] * np.linspace(1.0, 2.0, k)).T + noise * rng.normal(size=(count, n))


def ring(rng, n, k, count=15, noise=0.03):
    """Points near a round in a flat of dimension k."""
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    a = rng.normal(size=(count, k))
    return 1.0 + 2.0 * (a / np.linalg.norm(a, axis=1)[:, None]) @ q[:, :k].T + noise * rng.normal(size=(count, n)), q[:, :k]


def check(f, points, rng, names, tolerance=1e-8):
    n = points.shape[1]
    space = EuclideanQuadraticSpace.euclidean(n)
    x, rates = tuple(points), tuple(rng.normal(size=points.shape))
    for name in names:
        exact = qc.rate_coordinates(qc.differential(lambda *p: getattr(f(p), name), x, rates, space=space))
        reference = qc.finite_difference(lambda *p: getattr(f(p), name), x, rates)
        np.testing.assert_allclose(exact, qc.rate_coordinates(reference.value), atol=tolerance * (1.0 + np.max(np.abs(exact))) + 3.0 * reference.error)


@pytest.mark.parametrize("n,k", [(2, 1), (3, 1), (3, 2), (5, 2), (3, 0), (3, 3)])
def test_flat(n, k):
    rng = np.random.default_rng(n + k)
    x = cloud(rng, n, k)
    w = rng.uniform(0.5, 2.0, len(x))
    r = fit_flat(x, k, w)
    q = r.attitude.basis_matrix
    rest = (x - r.center) - (x - r.center) @ q @ q.T
    np.testing.assert_allclose(r.squared_error, w @ np.sum(rest**2, axis=1), atol=1e-13)
    check(lambda p: fit_flat(p, k, w), x, rng, ["center", "attitude", "squared_error"])


def test_equal_values_in_the_kept_part():
    # The points have the same spread in both directions of the plane.
    x = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 0.1], [0, 0, -0.1]])
    rng = np.random.default_rng(1)
    check(lambda p: fit_flat(p, 2), x, rng, ["center", "attitude", "squared_error"])
    with pytest.raises(ValueError, match="not separated"):
        fit_flat(x, 1)


@pytest.mark.parametrize("m,n,k", [(8, 4, 2), (3, 6, 2), (3, 6, 3)])
def test_principal_subspace(m, n, k):
    rng = np.random.default_rng(m)
    a = rng.normal(size=(m, n))
    r = principal_subspace(a, k)
    s = np.linalg.svd(a, compute_uv=False)
    np.testing.assert_allclose(r.squared_error, np.sum(s[k:] ** 2), atol=1e-13)
    check(lambda p: principal_subspace(p, k), a, rng, ["subspace", "squared_error"])


@pytest.mark.parametrize("n,k", [(2, 2), (3, 3), (3, 2), (4, 2), (4, 3), (3, 1)])
@pytest.mark.parametrize("noise", [0.0, 0.03])
def test_round(n, k, noise):
    rng = np.random.default_rng(10 * n + k)
    x, q = ring(rng, n, k, noise=noise)
    w = rng.uniform(0.5, 2.0, len(x))
    r = fit_round(x, k, w)
    assert r.is_converged
    if noise == 0.0:
        np.testing.assert_allclose(r.center, np.ones(n), atol=1e-13)
        assert abs(r.radius - 2.0) < 1e-13 and r.squared_error < 1e-26
        assert np.linalg.norm(r.attitude.basis_matrix - q @ (q.T @ r.attitude.basis_matrix)) < 1e-13
    check(lambda p: fit_round(p, k, w), x, rng, ["center", "attitude", "radius", "squared_error"])


def test_result_goes_to_the_encoders():
    rng = np.random.default_rng(6)
    x, _ = ring(rng, 3, 2)
    space = EuclideanQuadraticSpace.euclidean(3)
    g = CanonicalCGaGeometricSpace.create(3)

    def circle(*p):
        r = fit_round(p, 2)
        return g.opns_round(r.center, r.attitude, r.radius * r.radius)

    rates = tuple(rng.normal(size=x.shape))
    exact = qc.rate_coordinates(qc.differential(circle, tuple(x), rates, space=space))
    reference = qc.finite_difference(circle, tuple(x), rates)
    np.testing.assert_allclose(exact, qc.rate_coordinates(reference.value), atol=1e-7)


def test_errors():
    line = np.outer(np.arange(5.0), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="not separated"):
        fit_flat(line, 2)
    with pytest.raises(ValueError):
        fit_round(line, 2)
    with pytest.raises(ValueError, match="do not decide"):
        fit_round(np.array([[0.0, 0], [1, 0], [2, 0]]), 2)
    with pytest.raises(ValueError, match="weight"):
        fit_flat(line, 1, [1.0])
