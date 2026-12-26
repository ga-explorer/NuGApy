"""Updates with a robust loss, for linear and curved states."""

import math

import numpy as np
import pytest
from scipy import integrate, optimize

from nuga.filtering import (Covariance, Gaussian, HuberLoss, KalmanFilter, LinearKalmanFilter, MotorFilter, MotorStates,
                            PolyphaseTracker, RotatingFrameFilter, StateMeasurement, StudentTLoss, UpdateMode)
from nuga.geometry import PGaGeometricSpace

LOSSES = [HuberLoss(), HuberLoss(2.0), StudentTLoss(), StudentTLoss(1.5)]


@pytest.mark.parametrize("loss", LOSSES, ids=repr)
@pytest.mark.parametrize("size", [1, 2, 3, 6])
def test_density(loss, size):
    """The density has the integral 1, and the weight is the derivative of the loss."""
    area = 2.0 * math.pi ** (size / 2) / math.gamma(size / 2)
    edge = loss.threshold_for(size) if isinstance(loss, HuberLoss) else 3.0

    def integral(f):
        return integrate.quad(f, 0, edge)[0] + integrate.quad(f, edge, np.inf)[0]

    assert integral(lambda r: area * r ** (size - 1) * math.exp(loss.log_density(r * r, size))) == pytest.approx(1.0, abs=1e-8)
    for s in (0.3, 5.0, 60.0):
        slope = (loss.cost(s + 1e-5, size) - loss.cost(s - 1e-5, size)) / 2e-5
        assert loss.weight(s, size) == pytest.approx(slope, abs=1e-6)
    if isinstance(loss, HuberLoss):
        normal = lambda r: area * r ** (size + 1) * math.exp(-r * r / 2) / (2 * math.pi) ** (size / 2) / size
        assert integral(lambda r: normal(r) * loss.weight(r * r, size)) == pytest.approx(loss.mean_share(size), abs=1e-8)


def _linear_problem():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(3, 3))
    h = rng.normal(size=(6, 3))
    r = np.kron(np.eye(3), [[0.04, 0.01], [0.01, 0.02]])
    z = h @ [0.2, -0.4, 0.7] + rng.normal(size=6) * 0.1
    z[2] += 4.0
    return a @ a.T, h, r, z


@pytest.mark.parametrize("loss", LOSSES, ids=repr)
@pytest.mark.parametrize("is_known", [True, False])
def test_linear_update_is_the_most_probable_state(loss, is_known):
    p, h, r, z = _linear_problem()
    prior = p if is_known else Covariance.unknown_in(3)
    f = LinearKalmanFilter(np.zeros(3), prior)
    result = f.update(z, h, r, loss=loss, group_size=2)
    assert result.is_converged and result.weights.argmin() == 1

    def cost(x):
        e = (z - h @ x).reshape(3, 2)
        return (x @ np.linalg.solve(p, x) if is_known else 0.0) + sum(
            loss.cost(float(v @ np.linalg.solve(r[:2, :2], v)), 2) for v in e)

    best = optimize.minimize(cost, f.mean, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13, maxiter=4000))
    assert cost(f.mean) <= best.fun + 1e-10
    np.testing.assert_allclose(f.mean, best.x, atol=1e-6)
    # The iterated filter and the one with sample points give the same.
    for mode in UpdateMode.ITERATED, UpdateMode.SINGLE_STEP, UpdateMode.UNSCENTED:
        if mode is UpdateMode.UNSCENTED and not is_known:
            continue
        g = KalmanFilter(Gaussian.vector(np.zeros(3), prior), mode, loss=loss)
        other = g.update(StateMeasurement.vector(lambda x: h @ x if isinstance(x, np.ndarray) else _apply(h, x), z, r,
                                                 group_size=2))
        np.testing.assert_allclose(g.mean, f.mean, atol=1e-8)
        np.testing.assert_allclose(g.covariance.matrix, f.covariance.matrix, atol=1e-8)
        assert other.log_likelihood == pytest.approx(result.log_likelihood, abs=1e-7)


def _apply(h, x):
    from nuga.filtering.states import NumbersWithRates, read_numbers

    value, rates = read_numbers(x)
    return NumbersWithRates(h @ value, h @ rates)


def test_normal_measurements_are_a_limit():
    p, h, r, z = _linear_problem()
    a, b = LinearKalmanFilter(np.zeros(3), p), LinearKalmanFilter(np.zeros(3), p)
    first, second = a.update(z, h, r), b.update(z, h, r, loss=HuberLoss(1e4), group_size=2)
    np.testing.assert_allclose(a.mean, b.mean, atol=1e-12)
    assert first.log_likelihood == pytest.approx(second.log_likelihood, abs=1e-9)
    np.testing.assert_array_equal(second.weights, 1.0)


def test_wrong_use():
    f = LinearKalmanFilter(np.zeros(2), np.eye(2))
    with pytest.raises(ValueError, match="gate or a robust loss"):
        f.update([1.0, 2.0], np.eye(2), 1.0, gate=0.99, loss=HuberLoss())
    with pytest.raises(ValueError, match="independent"):
        f.update([1.0, 2.0], np.eye(2), [[1.0, 0.5], [0.5, 1.0]], loss=HuberLoss(), group_size=1)
    with pytest.raises(ValueError, match="exact"):
        f.update([1.0, 2.0], np.eye(2), 0.0, loss=HuberLoss())
    with pytest.raises(ValueError, match="size of the groups"):
        f.update([1.0, 2.0], np.eye(2), 1.0, loss=HuberLoss(), group_size=3)
    np.testing.assert_array_equal(f.mean, 0.0)


@pytest.fixture(scope="module")
def flight():
    s = MotorStates(PGaGeometricSpace.create(3))
    marks = np.array([[3.0, 1, 2], [-4, 2, 1], [1, -5, 3], [0, 4, -2]])
    rng = np.random.default_rng(0)
    velocity = np.array([0.05, 0.02, 0.12, 0.3, 0.0, 0.05])
    path, seen = [s.encode(np.eye(3), [1.0, 2.0, 0.0])], []
    for k in range(12):
        path.append(s.move(s.move(path[-1], velocity), 0.02 * rng.normal(size=6)))
        r, t, _ = s.decode(path[-1])
        z = (marks - t) @ r + 0.05 * rng.normal(size=(4, 3))
        if k % 3 == 0:
            z[k % 4] += 5.0 * rng.normal(size=3)
        seen.append(z)
    return s, marks, velocity, path, seen


@pytest.mark.parametrize("loss", [HuberLoss(), StudentTLoss()], ids=repr)
def test_pose_with_a_wrong_marker(flight, loss):
    s, marks, velocity, path, seen = flight
    start = Gaussian(s, path[0], 1e-2 * np.eye(6))
    robust, normal = MotorFilter(start, loss=loss), MotorFilter(start)
    errors = np.zeros(2)
    for k, z in enumerate(seen):
        for f in (robust, normal):
            f.predict_velocity(velocity, 1.0, 4e-4)
            result = f.update(f.measurements.points(marks, z, 0.0025))
            assert result.is_converged
            if f is robust and k % 3 == 0:
                assert result.weights.argmin() == k % 4 and result.weights.min() < 0.3
        errors += [np.sum(s.difference(f.mean, path[k + 1]) ** 2) for f in (robust, normal)]
    assert errors[0] < 0.1 * errors[1]
    # The smoothed path is a point where the total cost has no slope.
    smooth = [g.mean for g in robust.smooth()]
    from nuga.filtering.filters import _Problem

    problem = _Problem(s, robust._start, robust._steps, robust._measurements)
    best = problem.weigh(smooth)
    rng = np.random.default_rng(1)
    for _ in range(5):
        d = 1e-3 * rng.normal(size=(len(smooth), 6))
        up, down = (problem.cost([s.move(x, f * v) for x, v in zip(smooth, d)]) for f in (1, -1))
        assert min(up, down) > best and abs(up - down) < 0.05 * (up + down - 2 * best)


def test_tracker_and_rotating_frame():
    rng = np.random.default_rng(2)
    t = np.arange(150) / 1000.0
    phases = 2 * np.pi * np.arange(3) / 3
    clean = np.cos(2 * np.pi * 50.3 * t[:, None] - phases)
    z = clean + 0.02 * rng.normal(size=clean.shape)
    wrong = rng.random(z.shape) < 0.05
    z[wrong] += 2.0 * rng.normal(size=int(wrong.sum()))
    errors = []
    for loss in (None, StudentTLoss()):
        f = PolyphaseTracker(1000.0, 50.0, noise=4e-4, amplitude_noise=1e-4, frequency_deviation=1.0, loss=loss, group_size=1)
        f.track(z)
        errors.append(abs(f.estimate.frequencies[0] - 50.3))
    assert errors[1] < 0.02 < errors[0]
    one = np.eye(2)
    f = RotatingFrameFilter(np.zeros(2), one, one, 0.01 * one, one, one, one, one, uses_steady_gain=True)
    with pytest.raises(ValueError, match="steady gain"):
        f.update([1.0, 0.0], loss=HuberLoss())
