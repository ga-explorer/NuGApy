"""The linear filter, the covariances and the state spaces."""

import mpmath as mp
import numpy as np
import pytest

from nuga.filtering import (Covariance, Gaussian, KalmanFilter, LinearKalmanFilter, MotorStates, ProductStates, StateMeasurement,
                            SubspaceMotionStates, SubspaceStates, VectorStates, VersorStates)
from nuga.geometry import CanonicalCGaGeometricSpace, PGaGeometricSpace, WittCGaGeometricSpace
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace

PGA, CGA, WITT = (g.create(3) for g in (PGaGeometricSpace, CanonicalCGaGeometricSpace, WittCGaGeometricSpace))


# ------------------------------------------------------------------------------- against a solution with 100 digits


def exact_solution(start_root, unknown, steps):
    """The means and covariances of all states, from the joint distribution of all states and measurements."""
    def to_mp(a):
        return mp.matrix(np.asarray(a).tolist())

    n = start_root.shape[0]
    total = start_root.shape[1] + sum(s["G"].shape[1] + s["R"].shape[1] for s in steps)
    a, c, b = mp.zeros(n, total), mp.zeros(n, 1), to_mp(unknown) if unknown.shape[1] else mp.zeros(n, 1)
    column = start_root.shape[1]
    if column:
        a[:, :column] = to_mp(start_root)
    states, rows = [], []
    for s in steps:
        h, k = to_mp(s["H"]), s["R"].shape[1]
        r = h * a
        r[:, column:column + k] = to_mp(s["R"])
        column += k
        rows.append((r, h * b, to_mp(s["z"][:, None]) - h * c))
        states.append((c, a, b))
        f, k = to_mp(s["F"]), s["G"].shape[1]
        a, b, c = f * a, f * b, f * c + to_mp(s["c"][:, None])
        a[:, column:column + k] = to_mp(s["G"])
        column += k
    stacked = []
    for part in zip(*rows):
        x = mp.zeros(sum(p.rows for p in part), part[0].cols)
        at = 0
        for p in part:
            x[at:at + p.rows, :] = p
            at += p.rows
        stacked.append(x)
    noise, blind, e = stacked
    large = mp.mpf(10) ** 30 if unknown.shape[1] else mp.mpf(0)
    inverse = (noise * noise.T + large * blind * blind.T) ** -1
    result = []
    for c, a, b in states:
        k = a * noise.T + large * b * blind.T
        p = a * a.T + large * b * b.T - k * inverse * k.T
        result.append((np.array((c + k * inverse * e).tolist(), dtype=float)[:, 0], np.array(p.tolist(), dtype=float)))
    return result


@pytest.mark.parametrize("is_unknown", [False, True])
@pytest.mark.parametrize("case, tolerance", [("plain", 1e-13), ("precise and nearly equal", 1e-10), ("exact", 1e-13),
                                             ("almost no process noise", 1e-13)])
def test_filter_and_smoother_match_the_exact_solution(case, tolerance, is_unknown):
    rng = np.random.default_rng(1)
    n = 3
    f, h = np.eye(n) + 0.1 * rng.normal(size=(n, n)), rng.normal(size=(2, n))
    q, r = 0.3, 0.3 * np.eye(2)
    if case.startswith("precise"):
        h[1], r = h[0] + np.array([0.0, 0.0, 1e-3]), 1e-7 * np.eye(2)
    elif case == "exact":
        r = np.array([[0.0], [0.3]])
    elif case.startswith("almost"):
        q = 1e-6
    start, unknown = (np.zeros((n, 0)), np.eye(n)) if is_unknown else (np.eye(n), np.zeros((n, 0)))
    x = rng.normal(size=n)
    g = q * rng.normal(size=(n, 1))  # singular noise
    filter_ = LinearKalmanFilter(np.zeros(n), Covariance(start, unknown))
    steps = []
    for k in range(5):
        z, c = h @ x + r @ rng.normal(size=r.shape[1]), 0.1 * rng.normal(size=n)
        steps.append({"H": h, "R": r, "z": z, "F": f, "G": g, "c": c})
        filter_.update(z, h, Covariance(r))
        if k < 4:
            filter_.predict(f, Covariance(g), c)
            x = f @ x + c + g @ rng.normal(size=1)
    with mp.workdps(100):
        expected = exact_solution(start, unknown, steps)
    for estimate, (mean, p) in zip(filter_.smooth(), expected):
        assert np.linalg.norm(estimate.mean - mean) <= tolerance * np.linalg.norm(mean)
        assert np.linalg.norm(estimate.covariance.matrix - p) <= tolerance * np.linalg.norm(p)
    np.testing.assert_allclose(filter_.mean, expected[-1][0], rtol=tolerance * 10)


def test_general_filter_is_the_linear_filter_for_linear_functions():
    rng = np.random.default_rng(2)
    f, h = np.eye(3) + 0.1 * rng.normal(size=(3, 3)), rng.normal(size=(2, 3))
    a = LinearKalmanFilter(np.zeros(3), Covariance.unknown_in(3))
    b = KalmanFilter(Gaussian.vector(np.zeros(3), Covariance.unknown_in(3)))
    for _ in range(5):
        z = rng.normal(size=2)
        a.update(z, h, 0.1)
        b.update(StateMeasurement.vector(lambda x: h @ x, z, 0.1))
        a.predict(f, 0.2)
        b.predict(lambda x: f @ x, 0.2)
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-12)
    for x, y, z in zip(a.smooth(), b.smooth(), b.smooth(0)):
        for other in (y, z):
            np.testing.assert_allclose(x.mean, other.mean, atol=1e-13)
            np.testing.assert_allclose(x.covariance.matrix, other.covariance.matrix, atol=1e-13)


def test_update_is_a_projection_on_the_measurement_blade():
    rng = np.random.default_rng(3)
    a, h, z = rng.normal(size=(4, 4)), rng.normal(size=(2, 4)), rng.normal(size=2)
    f = LinearKalmanFilter(np.ones(4), a @ a.T)
    blade = f.as_blade(z, h, [0.1, 0.2])
    s = h @ a @ a.T @ h.T + np.diag([0.1, 0.2])
    assert abs(blade.measurement_blade.weight) == pytest.approx(np.sqrt(np.linalg.det(s)), rel=1e-13)
    result = f.update(z, h, [0.1, 0.2])
    np.testing.assert_allclose(blade.estimate, f.mean, atol=1e-13)
    np.testing.assert_allclose(blade.covariance.matrix, f.covariance.matrix, atol=1e-13)
    assert blade.log_likelihood == pytest.approx(result.log_likelihood, abs=1e-13)
    assert blade.data_vector @ blade.data_vector == pytest.approx(result.normalized_innovation_squared, abs=1e-13)


def test_exact_missing_and_contradictory_measurements():
    f = LinearKalmanFilter(np.zeros(2), 1.0)
    f.update([np.nan, 3.0], np.eye(2), Covariance.from_deviations(1.0, 0.0))
    np.testing.assert_allclose(f.mean, [0.0, 3.0])
    np.testing.assert_allclose(f.covariance.matrix, np.diag([1.0, 0.0]), atol=1e-15)
    assert f.update([3.0], [[0.0, 1.0]], None).degrees_of_freedom == 0
    with pytest.raises(ValueError):
        f.update([3.1], [[0.0, 1.0]], None)
    assert not f.update([100.0, 3.0], np.eye(2), 0.01, gate=0.999).is_accepted
    np.testing.assert_allclose(f.mean, [0.0, 3.0])


def test_covariances():
    for bad in ([[1.0, 2.0], [2.0, 1.0]], [[1.0, 0.5], [0.0, 1.0]]):
        with pytest.raises(ValueError):
            Covariance.from_matrix(bad)
    p = np.array([[4e-12, 1e-3], [1e-3, 1e6]])
    np.testing.assert_allclose(Covariance.from_matrix(p).matrix, p, rtol=1e-12)
    assert Covariance.from_deviations(1.0, 0.0).normalized_square([1.0, 1.0]) == np.inf
    assert Covariance.from_deviations(1.0, 0.0).normalized_square([2.0, 0.0]) == pytest.approx(4.0)
    f = LinearKalmanFilter(np.zeros(3), Covariance.unknown_in(3))
    f.update([2.0], [[1.0, 1.0, 0.0]], 0.04)
    assert np.all(np.isinf(f.covariance.deviations))
    f.update([0.0], [[1.0, -1.0, 0.0]], 0.04)
    np.testing.assert_allclose(f.mean[:2], [1.0, 1.0])
    np.testing.assert_allclose(f.covariance.deviations, [0.1 * np.sqrt(2.0), 0.1 * np.sqrt(2.0), np.inf])


# ----------------------------------------------------------------------------------------------------- state spaces


def check_states(s, x, rng, has_fixed_bases=True):
    n, h = s.dimension, 1e-6
    x, d, one = s.check(x), 0.3 * rng.normal(size=s.dimension), np.eye(s.dimension)
    y = s.move(x, d)
    np.testing.assert_allclose(s.difference(x, y), d, atol=1e-12)
    j = np.stack([(s.difference(y, s.move(x, d + h * e)) - s.difference(y, s.move(x, d - h * e))) / (2 * h) for e in one], axis=1)
    np.testing.assert_allclose(s.move_derivative(x, d), j, atol=1e-7)
    ends = [(s.difference(s.move(x, h * e), y), s.difference(s.move(x, -h * e), y)) for e in one]
    if has_fixed_bases:
        np.testing.assert_allclose(s.start_derivative(x, d), np.stack([(a - b) / (2 * h) for a, b in ends], axis=1), atol=1e-7)
    elif not isinstance(s, SubspaceMotionStates):
        # The bases are not parallel along a geodesic. The derivative of the squared length does not depend on them.
        np.testing.assert_allclose(2.0 * d @ s.start_derivative(x, d), [(a @ a - b @ b) / (2 * h) for a, b in ends], atol=1e-7)
    rates = rng.normal(size=(n, 4))
    np.testing.assert_allclose(s.read_rates(s.with_rates(x, rates))[1], rates, atol=1e-12)


@pytest.mark.parametrize("side", ["body", "world"])
def test_changes_of_versors(side):
    rng = np.random.default_rng(4)
    for geometry, groups in ((PGA, ("translation", "rotation", "rigid")), (CGA, ("rigid", "similarity")), (WITT, ("similarity",))):
        for group in groups:
            s = MotorStates(geometry, group, side)
            check_states(s, s.exp(0.7 * rng.normal(size=s.dimension)), rng)
    s = VersorStates(CanonicalQuadraticSpace.from_signature(2, 1, 1), side=side)
    check_states(s, s.exp(0.3 * rng.normal(size=6)), rng)


def test_changes_of_subspaces():
    rng = np.random.default_rng(5)
    m = rng.normal(size=(5, 5))
    for space in (EuclideanQuadraticSpace.euclidean(5), SylvesterQuadraticSpace.sylvester(m @ m.T + np.eye(5))):
        x, c = space.subspace(rng.normal(size=(5, 2))), 0.1 * rng.normal(size=(5, 5))
        check_states(SubspaceStates(space, 2), x, rng, False)
        check_states(SubspaceMotionStates(space, 2), (x, space.bivector(c - c.T)), rng, False)
    s = ProductStates(VectorStates(2), MotorStates(PGA))
    check_states(s, ([1.0, 2.0], PGA.translation([1.0, 2.0, 3.0])), rng)


def test_products_and_inverses_of_uncertain_versors():
    rng = np.random.default_rng(6)
    s = MotorStates(CGA, "similarity")
    a = Gaussian(s, s.exp(0.6 * rng.normal(size=7)), 1e-4)
    b = a.moved(0.5 * rng.normal(size=7))
    body = a.compose(b)
    world = a.with_side("world").compose(b.with_side("world")).with_side("body")
    np.testing.assert_allclose(body.covariance.matrix, world.covariance.matrix, atol=1e-15)
    inverse = a.inverse().covariance.matrix
    np.testing.assert_allclose(a.map(lambda x: x.get_inverse(), s).covariance.matrix, inverse, atol=1e-15)
    np.testing.assert_allclose(a.map_unscented(lambda x: x.get_inverse(), s).covariance.matrix, inverse, atol=1e-14)
    y = a.sample(rng)
    assert a.distance(y) == pytest.approx(a.with_side("world").distance(y), rel=1e-10)
    np.testing.assert_allclose(a.fuse(a).covariance.matrix, 0.5 * a.covariance.matrix, atol=1e-16)


def test_part_of_an_unknown_start_that_no_sensor_sees_yet():
    """Two pairs of equal sensors see the first two coordinates. The exact results come from a calculation with 60 digits."""
    f = np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.1], [0.0, 0.0, 0.9]])
    filter = LinearKalmanFilter(np.zeros(3), Covariance.unknown_in(3))
    for expected in ([0.025, 0.025, np.inf], [0.020840266223, 0.025, 12.2466306156]):
        filter.predict(f, 0.1)
        filter.update(np.zeros(4), np.vstack([np.eye(3)[:2]] * 2), 0.05)
        np.testing.assert_allclose(filter.covariance.deviations ** 2, expected, rtol=1e-10)
