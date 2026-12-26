"""The filter for poses: its measurements, update modes, predictions and smoother."""

import numpy as np
import pytest
from scipy import optimize

from nuga.estimation import TransformationFit
from nuga.filtering import Covariance, Gaussian, MotorFilter, MotorMeasurements, MotorStates, check_consistency, simulate
from nuga.geometry import CanonicalCGaGeometricSpace, PGaGeometricSpace, WittCGaGeometricSpace

PGA, CGA, WITT = (g.create(3) for g in (PGaGeometricSpace, CanonicalCGaGeometricSpace, WittCGaGeometricSpace))
NOISE = 0.05


def make_measurements(s, x, rng):
    """All ready measurements of random objects with random errors."""
    m, n = MotorMeasurements(s), 4
    for frame in ("body", "world"):
        r, t, scale = s.decode(x if frame == "world" else x.get_inverse())
        p, d, a = rng.normal(size=(n, 3)), rng.normal(size=(n, 3)), rng.normal(size=n)
        d /= np.linalg.norm(d, axis=1)[:, None]
        y, u = scale * p @ r.T + t, d @ r.T

        def error(k):
            return NOISE * rng.normal(size=(n, k))

        yield "points", m.points(p, y + error(3), NOISE ** 2, frame)
        yield "directions", m.directions(d, u + error(3), NOISE ** 2, frame)
        yield "planes", m.planes(d, a, u + error(3), scale * a + u @ t + error(1)[:, 0], NOISE ** 2, frame)
        yield "lines", m.lines(p, d, y + a[:, None] * u + error(3), u + error(3), NOISE ** 2, frame)
        yield "spheres", m.spheres(p, np.abs(a), y + error(3), scale * np.abs(a) + error(1)[:, 0], NOISE ** 2, frame)
        yield "scan", m.points_on_planes(p, u, np.sum(y * u, axis=1) + error(1)[:, 0], NOISE ** 2,
                                         "body" if frame == "world" else "world")
    yield "motor", m.motor(Gaussian(s, s.move(x, NOISE * rng.normal(size=s.dimension)), NOISE ** 2))


@pytest.mark.parametrize("group, scale", [("rigid", 1.0), ("similarity", 1.3)])
def test_iterated_update_finds_the_most_probable_pose_in_every_model(group, scale):
    results = []
    for geometry in (PGA, CGA, WITT)[0 if group == "rigid" else 1:]:
        for side in ("body", "world"):
            rng = np.random.default_rng(7)
            s = MotorStates(geometry, group, side)
            body = s.with_side("body")
            r = MotorStates(geometry, "rotation").exp([0.5, -0.8, 0.4])
            x = s.encode(s.decode(r)[0], [1.0, -2.0, 0.5], scale)
            prior = Gaussian(body, body.move(x, 0.35 * rng.normal(size=s.dimension)), 0.35 ** 2).with_side(side)
            result = []
            for name, m in make_measurements(body, x, rng):
                f = MotorFilter(prior)
                update = f.update(m)
                assert update.is_converged, name
                if geometry is CGA and side == "world" or geometry is PGA and side == "body":
                    h, one = 1e-6, np.eye(s.dimension)
                    j = np.stack([(m.residual(s.move(prior.mean, -h * e)) - m.residual(s.move(prior.mean, h * e))) / (2 * h)
                                  for e in one], axis=1)
                    np.testing.assert_allclose(m.linearize(s, prior.mean)[1], j, atol=1e-7, err_msg=name)
                    w = np.linalg.inv(prior.covariance.root)
                    minimum = optimize.least_squares(
                        lambda d: np.append(w @ d, m.residual(s.move(prior.mean, d)) / NOISE), np.zeros(s.dimension),
                        xtol=1e-15, ftol=1e-15, gtol=1e-13)
                    np.testing.assert_allclose(s.difference(prior.mean, f.mean), minimum.x, atol=2e-6, err_msg=name)
                result.append(np.concatenate([*(np.ravel(v) for v in s.decode(f.mean)), [update.log_likelihood],
                                              np.ravel(f.estimate.with_side("body").covariance.matrix)]))
            results.append(result)
    for other in results[1:]:
        for a, b in zip(results[0], other):
            np.testing.assert_allclose(b, a, atol=1e-8)


def test_exact_points_and_unknown_start():
    rng = np.random.default_rng(8)
    s = MotorStates(PGA)
    x, start = s.exp([1.0, 2.0, 3.0, 0.5, 0.6, -0.7]), s.exp([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
    r, t, _ = s.decode(x)
    p = rng.normal(size=(5, 3))
    y = p @ r.T + t

    f = MotorFilter(Gaussian(s, start, 0.3))
    assert f.update(f.measurements.points(p[:1], y[:1], None, "world")).is_converged
    r1, t1, _ = s.decode(f.mean)
    np.testing.assert_allclose(r1 @ p[0] + t1, y[0], atol=1e-13)

    f = MotorFilter(Gaussian(s, start, Covariance.unknown_in(6)))
    assert f.update(f.measurements.points(p, y, None, "world")).is_converged
    np.testing.assert_allclose(s.difference(x, f.mean), 0.0, atol=1e-12)
    assert np.max(f.covariance.deviations) < 1e-12

    wrong = y + 0.01 * rng.normal(size=y.shape)
    f = MotorFilter(Gaussian(s, start, Covariance.unknown_in(6)))
    with pytest.raises(ValueError):
        f.update(f.measurements.points(p, wrong, None, "world"))
    # Without knowledge of the start, the update is the fit of the points.
    f.update(f.measurements.points(p, wrong, 1e-4, "world"))
    np.testing.assert_allclose(s.difference(TransformationFit(PGA).points(p, wrong).transformation, f.mean), 0.0, atol=1e-8)


def test_missing_numbers():
    s = MotorStates(PGA)
    f, g = (MotorFilter(Gaussian(s, s.exp(np.zeros(6)), 0.1)) for _ in range(2))
    p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    f.update(f.measurements.points(p, [[1.1, 0.0, 0.1], [np.nan] * 3], 0.01))
    g.update(g.measurements.points(p[:1], [[1.1, 0.0, 0.1]], 0.01))
    np.testing.assert_allclose(s.difference(f.mean, g.mean), 0.0, atol=1e-12)


def test_predictions_agree_in_all_frames_and_sides():
    body, results = MotorStates(PGA), []
    change = body.change_of([1.0, 0.0, 0.5], [0.3, 0.4, -0.2])
    q = body.covariance_of(0.1, 0.02)
    for side in ("body", "world"):
        s = MotorStates(PGA, side=side)
        start = Gaussian(body, body.exp([1.0, 2.0, 3.0, 0.2, 0.5, 0.1]), 0.01).with_side(side)
        step = s.exp(0.7 * change)
        closed, composed, general, other = (MotorFilter(start) for _ in range(4))
        closed.predict_velocity(change, 0.7, q)
        composed.predict_motion(Gaussian(body, step, q.map(body.move_derivative(step, 0.7 * change))))
        np.testing.assert_allclose(closed.covariance.matrix, composed.covariance.matrix, atol=1e-15)
        # The same motion without noise as a function, and as a velocity of the world.
        general.predict(lambda x: x.compose(step))
        world = body.adjoint(start.mean) @ change
        other.predict_velocity(world, 0.7, None, "world")
        np.testing.assert_allclose(s.difference(general.mean, other.mean), 0.0, atol=1e-14)
        results.append(closed.estimate.with_side("body").covariance.matrix)
        # From the noise and the start, by one function of both.
        expected = general.estimate.with_side("body").covariance.matrix + (
            q.map(body.move_derivative(step, 0.7 * change))).matrix
        np.testing.assert_allclose(results[-1], expected, atol=1e-15)
    np.testing.assert_allclose(results[0], results[1], atol=1e-15)


LANDMARKS = np.array([[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 3.0], [-3.0, 2.0, 1.0]])


def make_run(mode, angle, steps=3, smooths=False):
    """A body that moves with a known velocity and sees landmarks, with random errors."""
    s = MotorStates(PGA)
    p, q, velocity = s.covariance_of(1.0, angle), s.covariance_of(0.02, 0.02), s.change_of([0.5, 0.0, 0.0], [0.2, -0.1, 0.0])
    one = s.exp(np.zeros(6))

    def run(rng):
        x = s.move(one, p.root @ rng.normal(size=6))
        f, pairs = MotorFilter(Gaussian(s, one, p), mode), []
        for k in range(steps):
            if k:
                x = s.move(x.compose(s.exp(velocity)), q.root @ rng.normal(size=6))
                f.predict_velocity(velocity, 1.0, q)
            r, t, _ = s.decode(x)
            f.update(f.measurements.points(LANDMARKS, (LANDMARKS - t) @ r + 0.1 * rng.normal(size=(4, 3)), 0.01))
            pairs.append((f.estimate, x))
        return [(g, x) for g, (_, x) in zip(f.smooth(), pairs)] if smooths else pairs

    return run


def test_errors_have_the_estimated_covariance():
    # NuGA.NET runs the same test with 1000 runs.
    for smooths in (False, True):
        result = simulate(make_run("iterated", 0.7, smooths=smooths), 40)
        assert all(result.at(k, 0.999).is_consistent for k in range(3))
    for mode in ("single step", "invariant", "unscented"):
        assert simulate(make_run(mode, 0.7), 10).means[0] > 2.0
        assert 0.6 < simulate(make_run(mode, 0.02, 2), 20).means[1] < 1.5


def test_consistency_limits():
    x = np.random.default_rng(9).chisquare(3, 2000)
    result = check_consistency(x, 3)
    assert result.is_consistent and result.p_value > 0.05
    assert not check_consistency(1.2 * x, 3).is_consistent
    assert check_consistency([1.0], 1, 0.95).upper == pytest.approx(5.0239, abs=1e-4)


def test_smoother_finds_the_most_probable_path():
    rng = np.random.default_rng(10)
    s = MotorStates(PGA)
    f = MotorFilter(Gaussian(s, s.exp(np.zeros(6)), s.covariance_of(1.0, 0.5)))
    x = s.exp([0.5, 0.2, -0.4, 0.4, 0.3, -0.5])
    velocity, q = s.change_of([0.5, 0.0, 0.0], [0.2, -0.1, 0.3]), s.covariance_of(0.1, 0.1)
    measurements = []
    for k in range(3):
        if k:
            x = s.move(x.compose(s.exp(velocity)), q.root @ rng.normal(size=6))
            f.predict_velocity(velocity, 1.0, q)
        r, t, _ = s.decode(x)
        measurements.append(f.measurements.points(LANDMARKS[:2], (LANDMARKS[:2] - t) @ r + 0.1 * rng.normal(size=(2, 3)), 0.01))
        f.update(measurements[-1])
    path = f.smooth()
    j = s.move_derivative(None, velocity)

    def residuals(d):
        y = [s.move(g.mean, e) for g, e in zip(path, d.reshape(3, 6))]
        parts = [s.difference(s.exp(np.zeros(6)), y[0]) / np.diag(s.covariance_of(1.0, 0.5).root)]
        parts += [np.linalg.solve(j @ q.root, s.difference(a.compose(s.exp(velocity)), b)) for a, b in zip(y, y[1:])]
        return np.concatenate(parts + [m.residual(z) / 0.1 for m, z in zip(measurements, y)])

    minimum = optimize.least_squares(residuals, np.zeros(18), xtol=1e-15, ftol=1e-15, gtol=1e-13)
    np.testing.assert_allclose(minimum.x, 0.0, atol=1e-6)
    h = 1e-6
    jacobian = np.stack([(residuals(h * e) - residuals(-h * e)) / (2 * h) for e in np.eye(18)], axis=1)
    p = np.linalg.inv(jacobian.T @ jacobian)
    for k in range(3):
        block = slice(6 * k, 6 * k + 6)
        np.testing.assert_allclose(path[k].covariance.matrix, p[block, block], atol=1e-7)


def test_long_runs_keep_a_few_reflections():
    s = MotorStates(PGaGeometricSpace.create(3))
    f = MotorFilter(Gaussian(s, s.exp(np.zeros(6)), 0.01), keep_history=False)
    velocity = s.change_of([0.1, 0.0, 0.0], [0.01, 0.0, 0.02])
    for _ in range(300):
        f.predict_velocity(velocity, 1.0, 1e-4)
        assert f.mean.count <= 24
    # Without measurements, the mean is the product of all steps.
    assert np.max(np.abs(s.difference(s.exp(300 * velocity), f.mean))) < 1e-9


@pytest.mark.parametrize("side", ["body", "world"])
def test_smoother_with_state_dependent_noise(side):
    # A motion that is known in the other frame has a noise that depends on the pose. The smoother still ends where no change is left.
    from nuga.filtering.filters import _Problem

    rng = np.random.default_rng(4)
    g = PGaGeometricSpace.create(2)
    s, other = MotorStates(g, "rigid", side), MotorStates(g, "rigid", "world" if side == "body" else "body")
    f = MotorFilter(Gaussian(s, s.exp(rng.normal(size=3)), np.diag([0.1, 0.3, 0.2])))
    marks = rng.normal(size=(3, 2))
    for _ in range(3):
        f.predict_motion(Gaussian(other, s.exp(0.3 * rng.normal(size=3)), np.diag([0.02, 0.01, 0.03])), other.side.value)
        f.update(f.measurements.points(marks, marks + 0.5 * rng.normal(size=marks.shape), 0.04))
    path = [e.mean for e in f.smooth()]
    changes = _Problem(s, f._start, f._steps, f._measurements).solve(path)
    assert max(np.abs(d).max() for d, _ in changes) < 1e-9
