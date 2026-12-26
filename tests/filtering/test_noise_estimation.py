"""Estimation of the noise while a filter runs, and from recorded data."""

import numpy as np
import pytest

from nuga.filtering import (Covariance, Gaussian, HuberLoss, InertialFilter, KalmanFilter, LinearKalmanFilter, MotorFilter,
                            MotorStates, NoiseEstimate, PolyphaseTracker, RotatingFrameFilter, StateMeasurement, StudentTLoss,
                            SymmetricKalmanFilter, UpdateMode, fit_noise)
from nuga.geometry import PGaGeometricSpace
from nuga.symmetry.groups import FiniteMatrixGroup, cyclic_shift_matrix

RING = FiniteMatrixGroup("ring", [cyclic_shift_matrix(3)])
F = np.array([[1, 0.1, 0], [0, 1, 0.1], [0, 0, 0.9]])
G = np.array([[0, 0], [1, 0.2], [0, 1.0]])
H = np.array([[1.0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]])
H2 = np.array([[0, 0, 1.0]])


def _data(count):
    rng = np.random.default_rng(1)
    x, first, second = np.zeros(3), [], []
    for _ in range(count):
        x = F @ x + G @ (rng.normal(size=2) * [0.3, 0.5])
        first.append(H @ x + 0.2 * rng.normal(size=4))
        second.append(H2 @ x + 0.8 * rng.normal(size=1))
    first = np.array(first)
    first[3, 1] = first[7, 2] = np.nan
    first[9] = np.nan
    return first, second


def _run(data, q, r, r2, start=None):
    f = LinearKalmanFilter(np.zeros(3), Covariance.unknown_in(3) if start is None else start)
    for k, (z, z2) in enumerate(zip(*data)):
        f.predict(F, q.through(G))
        f.update(z, H, r)
        if k % 3 == 0:
            f.update(z2, H2, r2)
    return f


def _slopes(run, estimates, h=1e-5):
    """The derivative of the likelihood by finite differences."""
    result = []
    for e in estimates:
        root = e._root.copy()
        for a in range(e.parameter_count):
            values = []
            for s in (h, -h):
                step = np.zeros(e.parameter_count)
                step[a], e._root = s, root
                e._move(step)
                values.append(run().log_likelihood)
            result.append((values[0] - values[1]) / (2 * h))
        e._root = root
    return np.array(result)


def _fixed(*args, **options):
    e = NoiseEstimate(*args, **options)
    e.is_fixed = True
    return e


@pytest.mark.parametrize("start", [None, np.eye(3)], ids=["unknown", "known"])
def test_derivative_of_the_likelihood(start):
    """The derivative is exact for a linear filter, with an unknown start, missing values, repeated sensors and several updates."""
    data = _data(25)
    e = [_fixed([[0.1, 0.02], [0.02, 0.2]]), _fixed([[0.05, 0.01], [0.01, 0.03]]), _fixed(0.1)]
    f = _run(data, *e, start)
    score = np.concatenate([f.noise_learner.score[f.noise_learner.slice_of(x)] for x in e])
    np.testing.assert_allclose(score, _slopes(lambda: _run(data, *e, start), e), atol=1e-7 * np.max(np.abs(score)))


def test_fit_finds_the_largest_likelihood():
    data = _data(150)
    e = [NoiseEstimate([[1.0, 0.0], [0.0, 1.0]]), NoiseEstimate(np.eye(2)), NoiseEstimate(1.0)]
    fit = fit_noise(lambda: _run(data, *e), e)
    assert fit.is_converged and not e[0].is_fixed
    np.testing.assert_allclose(_slopes(lambda: _run(data, *map(_same, e)), e), 0.0, atol=1e-3)
    for x, truth in zip(e, ([0.09, 0.25], [0.04, 0.04], [0.64])):
        assert np.all(np.abs(np.diag(x.matrix) - truth) < 4.0 * x.variance_deviations)


def _same(e):
    copy = _fixed(e.matrix)
    copy._root = e._root
    return copy


def test_fit_at_a_limit():
    """The data have no process noise, and the fit stops when the likelihood does not grow."""
    rng = np.random.default_rng(0)
    z = 1.0 + 0.1 * (-1.0) ** np.arange(60) + 0.02 * rng.normal(size=60)
    q, r = NoiseEstimate(0.1), NoiseEstimate(1.0)

    def run():
        f = LinearKalmanFilter([0.0], Covariance.unknown_in(1))
        for v in z:
            f.predict([[1.0]], q)
            f.update([v], [[1.0]], r)
        return f

    fit = fit_noise(run, [q, r])
    assert fit.is_converged and q.matrix[0, 0] < 1e-6 and r.matrix[0, 0] == pytest.approx(np.var(z, ddof=1), rel=1e-3)


@pytest.mark.parametrize("structure", ["full", "diagonal", "scale", RING], ids=["full", "diagonal", "scale", "group"])
def test_running_estimate(structure):
    rng = np.random.default_rng(4)
    truth = {"full": np.array([[1.0, 0.3, 0.0], [0.3, 0.5, 0.1], [0.0, 0.1, 0.7]]), "diagonal": np.diag([1.0, 0.2, 0.5]),
             "scale": 0.4 * np.eye(3)}.get(structure if isinstance(structure, str) else None, 0.6 * np.eye(3) + 0.2)
    root = np.linalg.cholesky(truth)
    r = NoiseEstimate(3.0 * np.eye(3), structure)
    assert r.parameter_count == {"full": 6, "diagonal": 3, "scale": 1}.get(structure if isinstance(structure, str) else None, 2)
    f = LinearKalmanFilter(np.zeros(3), 1.0, False)
    x = np.zeros(3)
    for _ in range(800):
        x = 0.9 * x + 0.1 * rng.normal(size=3)
        f.predict(0.9 * np.eye(3), 0.01)
        f.update(x + root @ rng.normal(size=3), np.eye(3), r)
    np.testing.assert_allclose(r.matrix, truth, atol=0.2 * np.max(truth))
    assert np.all(np.abs(np.diag(r.matrix - truth)) < 4.0 * r.variance_deviations)
    if structure == "diagonal":
        assert np.all(r.matrix == np.diag(np.diag(r.matrix)))
    if not isinstance(structure, str):
        np.testing.assert_allclose(structure.average(r.matrix), r.matrix, atol=1e-12)


def test_memory_follows_a_change():
    rng = np.random.default_rng(5)
    short, long = NoiseEstimate(1.0, memory=60), NoiseEstimate(1.0)
    filters = [LinearKalmanFilter([0.0], 1.0, False) for _ in range(2)]
    for k in range(900):
        z = (1.0 if k < 600 else 4.0) * rng.normal()
        for f, r in zip(filters, (short, long)):
            f.predict([[1.0]], 1e-6)
            f.update([z], [[1.0]], r)
    assert abs(short.matrix[0, 0] - 16.0) < 7.0 and long.matrix[0, 0] < 0.8 * 16.0


def test_robust_noise():
    """With a loss for wrong values, the estimate is the one of the correct sensors."""
    rng = np.random.default_rng(6)
    found = []
    for loss in (None, HuberLoss(), StudentTLoss()):
        rng = np.random.default_rng(6)
        r = NoiseEstimate(1.0)
        f = LinearKalmanFilter([0.0], 1.0, False)
        for _ in range(500):
            v = 0.3 * rng.normal(size=4)
            v[rng.random(4) < 0.03] += 6.0
            f.predict([[1.0]], 1e-4)
            f.update(v, np.ones((4, 1)), r, loss=loss, group_size=1 if loss else None)
        found.append(r.matrix[0, 0] / 0.09)
    assert found[0] > 8.0 and found[1] < 0.5 * found[0] and 0.6 < found[2] < 1.3


@pytest.mark.parametrize("mode", ["iterated", "single step", "invariant", "unscented"])
def test_curved_states(mode):
    """The derivative for a pose. It leaves out the change of the linearisation, so it is only nearly exact."""
    s = MotorStates(PGaGeometricSpace.create(3))
    rng = np.random.default_rng(7)
    marks = np.array([[3.0, 1, 2], [-4, 2, 1], [1, -5, 3]])
    velocity, x, seen = np.array([0.05, 0.02, 0.12, 0.3, 0.0, 0.05]), s.encode(np.eye(3), [1.0, 2.0, 0.0]), []
    start = Gaussian(s, x, 1e-4 * np.eye(6))
    for _ in range(8):
        x = s.move(s.move(x, velocity), 0.01 * rng.normal(size=6))
        r, t, _ = s.decode(x)
        seen.append((marks - t) @ r + 0.01 * rng.normal(size=(3, 3)))
    q, r = _fixed(np.full(6, 2e-4), "scale"), _fixed(np.full(3, 2e-4), "diagonal")

    def run():
        f = MotorFilter(start, mode)
        for z in seen:
            f.predict_velocity(velocity, 1.0, q)
            f.update(f.measurements.points(marks, z, r))
        return f

    slopes = _slopes(run, (q, r))
    np.testing.assert_allclose(run().noise_learner.score, slopes, atol=(0.05 if mode == "unscented" else 0.01) * np.max(np.abs(slopes)))


def test_other_filters():
    rng = np.random.default_rng(8)
    accelerations, positions = NoiseEstimate(1e-2 * np.ones(6), "scale"), NoiseEstimate(1.0, "scale")
    f = InertialFilter.create(np.eye(3), np.zeros(3), np.zeros(3), 1e-4)
    for k in range(40):
        f.predict_inertial(np.zeros(3), [0.0, 0.0, 9.80665], 0.05, accelerations)
        if k % 2:
            f.update(f.measurements.position(0.1 * rng.normal(size=3), positions))
    assert positions.matrix[0, 0] < 0.2 and f.noise_learner.count == 20
    f.add_landmark([1.0, 2.0, 3.0], 0.01)
    f.predict_inertial(np.zeros(3), [0.0, 0.0, 9.80665], 0.05, accelerations)
    f.update(f.measurements.landmarks(0, [1.0, 2.0, 3.0], positions))
    # A nonlinear filter for numbers, with the noise of a function.
    g = KalmanFilter(Gaussian.vector([1.0], 1.0))
    q = NoiseEstimate(1.0)
    for v in (1.1, 0.9, 1.2):
        g.predict(lambda x: x, lambda x: q)
        g.update(StateMeasurement.vector(lambda x: x, [v], 0.01))
    assert q.matrix[0, 0] < 1.0 and len(g.smooth()) == 4


def test_tracker():
    rng = np.random.default_rng(9)
    t = np.arange(100) / 1000.0
    z = np.cos(2 * np.pi * 50.2 * t[:, None] - 2 * np.pi * np.arange(3) / 3) + 0.05 * rng.normal(size=(100, 3))
    r = NoiseEstimate(0.1)

    def run():
        f = PolyphaseTracker(1000.0, 50.0, noise=r, amplitude_noise=1e-6, frequency_deviation=1.0)
        f.track(z)
        return f

    with pytest.raises(ValueError, match="fit_noise"):
        run()
    fit = fit_noise(run, [r])
    assert fit.is_converged and abs(r.matrix[0, 0] - 0.0025) < 3.0 * r.variance_deviations[0]
    with pytest.raises(ValueError, match="known noises"):
        SymmetricKalmanFilter(RING, np.zeros(3), np.eye(3)).predict(np.eye(3), r)
    with pytest.raises(ValueError, match="known noises"):
        RotatingFrameFilter([0.0], 1.0, [[1.0]], r, [[1.0]], 1.0, [[1.0]], [[1.0]])


def test_wrong_use():
    for bad in (dict(start=0.0), dict(start=[[1.0, 1.0], [1.0, 1.0]]), dict(start=1.0, confidence=0.0), dict(start=1.0, memory=1.0),
                dict(start=1.0, structure="other"), dict(start=[[1.0, 0.5], [0.5, 1.0]], structure="diagonal"),
                dict(start=[1.0, 2.0, 3.0], structure=RING)):
        with pytest.raises(ValueError):
            NoiseEstimate(**bad)
    e = NoiseEstimate(np.eye(2))
    with pytest.raises(ValueError, match="expected a covariance"):
        LinearKalmanFilter(np.zeros(3), 1.0).predict(np.eye(3), e)
    with pytest.raises(ValueError, match="does not use"):
        fit_noise(lambda: LinearKalmanFilter([0.0], 1.0), [e])
