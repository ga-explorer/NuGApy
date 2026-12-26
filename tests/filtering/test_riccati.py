"""Covariances as blades, the steady state of a filter, and the tests for observability and reachability."""

import math

import numpy as np
import pytest
import scipy.linalg as sla

from nuga import EuclideanQuadraticSpace
from nuga.filtering import (Covariance, FilterStep, LinearKalmanFilter, covariance_blade, covariance_distance,
                            covariance_of_blade, observability, reachability)


def make_system(rng, n=4, m=2, k=2, radius=1.1):
    f = rng.normal(size=(n, n))
    return f * radius / np.max(np.abs(np.linalg.eigvals(f))), rng.normal(size=(n, k)), rng.normal(size=(m, n)), 0.5 * rng.normal(size=(m, m))


def test_blades_of_covariances():
    rng = np.random.default_rng(1)
    root = rng.normal(size=(4, 4))
    p = root @ root.T
    blade = covariance_blade(p)
    np.testing.assert_allclose(covariance_of_blade(blade).matrix, p, atol=1e-12)
    # The principal angles to the blade of an exact state have the eigenvalues as tangents.
    exact = covariance_blade(Covariance.zero(4))
    angles = np.asarray(blade.get_principal_angles(exact))
    np.testing.assert_allclose(np.sort(np.tan(angles)), np.linalg.eigvalsh(p), rtol=1e-9)
    # Exact and unknown directions together.
    d = rng.normal(size=(4, 1))
    mixed = Covariance(root[:, :2], d)
    back = covariance_of_blade(covariance_blade(mixed))
    assert np.linalg.matrix_rank(np.hstack([back.unknown, d]), 1e-10) == 1
    across = sla.null_space(d.T).T
    np.testing.assert_allclose(back.map(across).matrix, mixed.map(across).matrix, atol=1e-12)


@pytest.mark.parametrize("kind", ["plain", "exact measurement", "singular matrix", "unknown start"])
def test_step_of_a_blade_is_the_step_of_the_filter(kind):
    rng = np.random.default_rng(2)
    f, g, h, r = make_system(rng)
    if kind == "exact measurement":
        r[:, :] = 0.0
    if kind == "singular matrix":
        f = f @ np.diag([1.0, 1.0, 0.0, 0.0])
    start = Covariance.unknown_in(4) if kind == "unknown start" else Covariance(rng.normal(size=(4, 4)))
    step = FilterStep(f, g @ g.T, h, r @ r.T)
    kalman, blade = LinearKalmanFilter(np.zeros(4), start), covariance_blade(start)
    first = blade
    for k in range(1, 7):
        kalman.update(np.zeros(2), h, Covariance(r))
        kalman.predict(f, Covariance(g))
        blade = step.apply(blade)
        distance = step.apply(first, k).get_geodesic_distance(covariance_blade(kalman.covariance))
        np.testing.assert_allclose(float(distance), 0.0, atol=1e-7)
        assert covariance_of_blade(blade).is_finite == kalman.covariance.is_finite
        if kalman.covariance.is_finite:
            np.testing.assert_allclose(covariance_of_blade(blade).matrix, kalman.covariance.matrix, atol=1e-10)


def test_steady_state_solves_the_riccati_equation():
    for seed in range(10):
        rng = np.random.default_rng(seed)
        f, g, h, r = make_system(rng, radius=[0.5, 0.95, 1.1, 2.0][seed % 4])
        units = 10.0 ** rng.uniform(-4, 4, 4)
        s = FilterStep(units[:, None] * f / units, Covariance(units[:, None] * g), h / units, Covariance(r)).steady_state()
        p = sla.solve_discrete_are(f.T, h.T, g @ g.T, r @ r.T)
        np.testing.assert_allclose(s.prediction.matrix / units / units[:, None], p, atol=1e-10 * np.max(p))
        assert s.is_stable
        # The gain keeps the state of a filter that started there.
        k = LinearKalmanFilter(np.zeros(4), s.prediction)
        k.update(np.ones(2), h / units, Covariance(r))
        np.testing.assert_allclose(k.mean, s.gain @ np.ones(2), rtol=1e-9)
        np.testing.assert_allclose(k.covariance.matrix, s.estimate.matrix, atol=1e-10 * np.max(s.estimate.matrix))


def test_steady_states_that_the_usual_solver_does_not_give():
    # An exact measurement of a position, and a singular matrix F.
    s = FilterStep([[1.0, 1.0], [0.0, 0.0]], np.diag([0.0, 2.0]), [[1.0, 0.0]], 0.0).steady_state()
    np.testing.assert_allclose(s.estimate.matrix, np.diag([0.0, 2.0]), atol=1e-14)
    assert s.is_stable
    # Nothing shows the second coordinate, which does not decay.
    s = FilterStep(np.eye(2), np.eye(2), [[1.0, 0.0]], 1.0).steady_state()
    np.testing.assert_array_equal(np.isinf(s.prediction.deviations), [False, True])
    assert not s.is_stable
    # The same for a position with a velocity that nothing shows, in turned coordinates.
    t = np.linalg.qr(np.random.default_rng(1).normal(size=(4, 4)))[0]
    f = np.zeros((4, 4))
    f[:3, :3], f[3, 3] = [[0.9, 0.0, 0.0], [0.2, 1.0, 1.0], [0.0, 0.0, 1.0]], 0.5
    s = FilterStep(t @ f @ t.T, np.eye(4), np.eye(4)[:1] @ t.T, 1.0).steady_state()
    assert s.prediction.unknown.shape[1] == 2
    np.testing.assert_allclose((t.T @ s.prediction.unknown)[[0, 3]], 0.0, atol=1e-12)
    np.testing.assert_allclose(s.prediction.map((t.T)[3:]).matrix, 4.0 / 3.0, rtol=1e-10)
    # It decays, so its covariance has a limit.
    s = FilterStep(np.diag([1.0, 0.5]), np.eye(2), [[1.0, 0.0]], 1.0).steady_state()
    np.testing.assert_allclose(s.prediction.matrix[1, 1], 4.0 / 3.0, rtol=1e-12)
    assert s.is_stable


def test_steady_state_without_measurements():
    s = FilterStep([[0.5]], [[1.0]]).steady_state()
    np.testing.assert_allclose(s.prediction.matrix, 4.0 / 3.0, rtol=1e-13)
    assert not FilterStep([[1.0]], [[1.0]]).steady_state().prediction.is_finite


def test_distance_of_covariances():
    rng = np.random.default_rng(3)
    a, b = (rng.normal(size=(4, 4)) for _ in range(2))
    d = covariance_distance(a @ a.T, b @ b.T)
    np.testing.assert_allclose(d, np.linalg.norm(np.log(sla.eigvalsh(a @ a.T, b @ b.T))), rtol=1e-9)
    t = rng.normal(size=(4, 4))
    np.testing.assert_allclose(covariance_distance(Covariance(t @ a), Covariance(t @ b)), d, rtol=1e-9)
    assert covariance_distance(np.eye(4), Covariance.unknown_in(4)) == math.inf
    # No step of a filter makes the distance larger.
    f, g, h, r = make_system(rng)
    step, x, y = FilterStep(f, g @ g.T, h, r @ r.T), covariance_blade(a @ a.T), covariance_blade(b @ b.T)
    for _ in range(6):
        x, y = step.apply(x), step.apply(y)
        new = covariance_distance(covariance_of_blade(x), covariance_of_blade(y))
        assert new <= d * (1.0 + 1e-9)
        d = new


def test_observability_and_reachability():
    f = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    result = observability(f, [[1.0, 0.0, 0.0]])
    assert not result.is_complete and result.angles[0] == 0.0 and result.angles[1] > 0.1
    third = EuclideanQuadraticSpace.euclidean(3).subspace(np.eye(3)[:, 2:])
    np.testing.assert_allclose(float(result.missing.get_geodesic_distance(third)), 0.0, atol=1e-7)
    assert observability(f, [[1.0, 0.0, 1.0]]).is_complete is False
    assert observability(f, np.eye(3)).is_complete
    result = reachability(f, [[0.0], [1.0], [0.0]])
    np.testing.assert_allclose(float(result.missing.get_geodesic_distance(third)), 0.0, atol=1e-7)
    # The angles are those between the blade of the covariance after n steps and the blade of an exact state.
    k, g = LinearKalmanFilter(np.zeros(3), 0.0), np.array([[0.0], [1.0], [0.0]])
    for _ in range(3):
        k.predict(f, 1.0, noise_matrix=g)
    angles = covariance_blade(k.covariance).get_principal_angles(covariance_blade(Covariance.zero(3)))
    np.testing.assert_allclose(np.sort(np.asarray(angles)), result.angles, atol=1e-7)
