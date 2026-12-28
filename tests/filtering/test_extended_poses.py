"""Extended poses, the filter for inertial sensors, and its landmarks."""

import numpy as np
import pytest
import scipy.linalg as sla

from nuga.filtering import (Covariance, ExtendedPoseMeasurements, ExtendedPoseStates, Gaussian, InertialFilter, KalmanFilter,
                            VersorStates, simulate)

G = np.array([0.0, 0.0, -9.81])


def hat(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def differences(function, n, h=1e-6):
    return np.stack([(function(h * e) - function(-h * e)) / (2 * h) for e in np.eye(n)], axis=1)


@pytest.mark.parametrize("count", [1, 2, 5])
def test_versors_are_the_matrices_of_extended_poses(count):
    rng = np.random.default_rng(count)

    def matrix(s, x):
        r, t = s.decode(x)
        return np.block([[r, t], [np.zeros((count, 3)), np.eye(count)]])

    for side in ("body", "world"):
        s = ExtendedPoseStates(count, side)
        d = 0.7 * rng.normal(size=s.dimension)
        m = np.zeros((3 + count, 3 + count))
        m[:3, :3], m[:3, 3:] = hat(d[:3]), d[3:].reshape(-1, 3).T
        x, y = s.exp(d), s.exp(0.5 * rng.normal(size=s.dimension))
        np.testing.assert_allclose(matrix(s, x), sla.expm(m), atol=1e-13)
        np.testing.assert_allclose(matrix(s, x.compose(y)), matrix(s, x) @ matrix(s, y), atol=1e-13)
        np.testing.assert_allclose(s.log(x), d, atol=1e-13)
        r, t = s.decode(x)
        np.testing.assert_allclose(s.difference(x, s.encode(r, *t.T)), 0.0, atol=1e-13)
        np.testing.assert_allclose(s.difference(x, s.move(x, 0.5 * d)), 0.5 * d, atol=1e-13)
        # The matrices in closed form agree with those of general versors.
        generators = [s.bivector(e) for e in np.eye(s.dimension)]
        v = VersorStates(s.space, generators, side)
        for name, arguments in (("adjoint", (x,)), ("commutator_matrix", (d,)), ("move_derivative", (x, d)),
                                ("start_derivative", (x, d))):
            np.testing.assert_allclose(getattr(s, name)(*arguments), getattr(v, name)(*arguments), atol=1e-12, err_msg=name)


def test_inertial_step():
    rng = np.random.default_rng(1)
    w, a, dt = rng.normal(size=3), 5.0 * rng.normal(size=3), 0.4
    for side in ("body", "world"):
        s = ExtendedPoseStates(3, side)
        x = s.encode(sla.expm(hat(rng.normal(size=3))), *rng.normal(size=(3, 3)))
        y, f, g = s.inertial_step(x, w, a, dt, G)
        # The solution of the equations of motion by many small steps with the midpoint rule.
        (r, t), n = s.decode(x), 2000
        v, p, h = t[:, 0], t[:, 1], dt / n
        for k in range(n):
            middle = r @ sla.expm(hat(w) * (k + 0.5) * h) @ a + G
            p, v = p + h * v + 0.5 * h * h * middle, v + h * middle
        r2, t2 = s.decode(y)
        np.testing.assert_allclose(r2, r @ sla.expm(hat(w) * dt), atol=1e-13)
        np.testing.assert_allclose(t2, np.column_stack([v, p, t[:, 2]]), atol=1e-6)
        np.testing.assert_allclose(f, differences(
            lambda d: s.difference(y, s.inertial_step(s.move(x, d), w, a, dt, G)[0]), s.dimension), atol=1e-8)
        np.testing.assert_allclose(g, differences(
            lambda d: s.difference(y, s.inertial_step(x, w + d[:3], a + d[3:], dt, G)[0]), 6), atol=1e-8)


def test_error_of_an_inertial_path_follows_a_linear_law():
    rng = np.random.default_rng(2)
    s = ExtendedPoseStates(2)
    x = s.exp(rng.normal(size=9))
    d = np.array([0.9, -0.5, 0.7, 1.0, 2.0, -1.0, 3.0, 0.5, 2.0])
    y, law = s.move(x, d), np.eye(9)
    for _ in range(100):
        w, a = rng.normal(size=3), 3.0 * rng.normal(size=3)
        x, f, _ = s.inertial_step(x, w, a, 0.01, G)
        y, law = s.inertial_step(y, w, a, 0.01, G)[0], f @ law
    np.testing.assert_allclose(s.difference(x, y), law @ d, atol=1e-11)


def test_derivatives_of_the_measurements():
    rng = np.random.default_rng(3)
    for side in ("body", "world"):
        s = ExtendedPoseStates(4, side)
        m = ExtendedPoseMeasurements(s)
        x = s.exp(rng.normal(size=s.dimension))
        points = rng.normal(size=(2, 3))
        for z in (m.position(np.ones(3), 0.1, [0.5, 0.2, 0.1]), m.velocity(np.ones(3), 0.1),
                  m.velocity(np.ones(3), 0.1, "body"), m.points(points, points + 0.1, 0.1),
                  m.directions(points, points + 0.1, 0.1), m.landmarks([1, 0], points, 0.1), m.landmarks(0, points[0], 0.1)):
            j = differences(lambda d: -z.residual(s.move(x, d)), s.dimension)
            np.testing.assert_allclose(z.linearize(s, x)[1], j, atol=1e-8)


def test_landmarks_enter_and_leave():
    rng = np.random.default_rng(4)
    s = ExtendedPoseStates(2)
    p = Covariance(0.1 * rng.normal(size=(9, 9)))
    f = InertialFilter.create(sla.expm(hat([0.3, 0.2, 0.1])), [1.0, 0.0, 0.0], [2.0, 3.0, 4.0], p, bias_covariance=1e-4)
    seen, exact = np.array([1.0, 2.0, 0.5]), f.estimate
    assert f.add_landmark(seen, 0.01) == 0
    # The covariance of the landmark comes from the pose and the measurement.
    def place(d):
        r, t = s.decode(s.move(exact.mean[0], d))
        return t[:, 1] + r @ seen

    h, r = differences(place, 9), f.rotation
    np.testing.assert_allclose(f.landmarks[0], place(np.zeros(9)), atol=1e-14)
    np.testing.assert_allclose(f.vector(2).covariance.matrix, h @ p.matrix @ h.T + 0.01 * r @ r.T, atol=1e-9)
    # The place where it was seen says nothing new.
    result = f.update(f.measurements.landmarks(0, seen, 0.01))
    np.testing.assert_allclose(result.innovation, 0.0, atol=1e-13)
    assert f.add_known_landmark([5.0, 6.0, 7.0], 0.04) == 1
    np.testing.assert_allclose(f.vector(3).covariance.matrix, 0.04 * np.eye(3), atol=1e-14)
    np.testing.assert_allclose(f.landmarks[1], [5.0, 6.0, 7.0])
    f.predict_inertial([0.1, 0.2, 0.3], [0.0, 0.0, 9.8], 0.1, 1e-4, 1e-6)
    np.testing.assert_allclose(f.landmarks[1], [5.0, 6.0, 7.0], atol=1e-13)
    f.remove_landmark(0)
    np.testing.assert_allclose(f.landmarks, [[5.0, 6.0, 7.0]], atol=1e-13)
    f.remove_landmark(0)
    np.testing.assert_allclose(f.vector(1).covariance.matrix, f.pose.covariance.block(slice(6, 9)).map(f.rotation).matrix)
    assert f.states.dimension == 15 and len(f.smooth()) == 1


def test_unscented_step_and_update():
    s = ExtendedPoseStates(2)
    x = s.exp(np.linspace(-0.5, 0.5, 9))
    start = Gaussian(s, x, s.covariance_of(0.01, 0.02, 0.03))
    m = ExtendedPoseMeasurements(s)
    results = []
    for unscented in (False, True):
        f = KalmanFilter(start)
        if unscented:
            f.predict(lambda y: s.inertial_step(y, [0.1, 0.3, 0.2], [1.0, 2.0, 9.0], 0.1, G)[0], 1e-6, unscented=True)
        else:
            step = s.inertial_prediction([0.1, 0.3, 0.2], [1.0, 2.0, 9.0], 0.1, G)
            f.predict_with(lambda y: (*step(y)[:2], Covariance.of(1e-6, 9)))
        f.update(m.points(np.eye(3), (np.eye(3) - s.decode(x)[1][:, 1]) @ s.decode(x)[0], 1e-3),
                 "unscented" if unscented else "iterated")
        results.append(f.estimate)
    np.testing.assert_allclose(s.difference(results[0].mean, results[1].mean), 0.0, atol=2e-3)
    np.testing.assert_allclose(results[1].covariance.matrix, results[0].covariance.matrix, atol=2e-5)


def make_navigation(steps=4, smooths=False):
    """A body that turns and accelerates, with unknown biases, and measures its position and known points."""
    p = Covariance.from_deviations(np.repeat([0.4, 0.5, 1.0], 3))
    b = Covariance.from_deviations(np.repeat([0.02, 0.1], 3))
    points, noise = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 1.0], [-4.0, 0.0, 2.0]]), np.repeat([1e-4, 1e-2], 3)

    def run(rng):
        f = InertialFilter.create(np.eye(3), [1.0, 0.0, 0.0], np.zeros(3), p, bias_covariance=b, gravity=G)
        s = f.states
        x, pairs = s.move(f.mean, np.append(p.root @ rng.normal(size=9), b.root @ rng.normal(size=6))), []
        for _ in range(steps):
            for _ in range(5):
                w, a = np.array([0.1, 0.2, 0.5]), np.array([0.5, 0.0, 9.5])
                f.predict_inertial(w, a, 0.1, noise)
                error = np.sqrt(noise) * rng.normal(size=6)
                x = (s.parts[0].inertial_step(x[0], w - x[1][:3] - error[:3], a - x[1][3:] - error[3:], 0.1, G)[0], x[1])
                pairs.append((f.estimate, x))
            r, t = s.parts[0].decode(x[0])
            f.update(f.measurements.points(points, (points - t[:, 1]) @ r + 0.1 * rng.normal(size=(3, 3)), 0.01))
            f.update(f.measurements.position(t[:, 1] + 0.1 * rng.normal(size=3), 0.01))
            pairs[-1] = (f.estimate, x)
        return [(g, x) for g, (_, x) in zip(f.smooth()[1:], pairs)][::5] if smooths else pairs[4::5]

    return run


def test_navigation_errors_have_the_estimated_covariance():
    result = simulate(make_navigation(), 40)
    assert all(result.at(k, 0.999).is_consistent for k in range(4)), result.means


def test_derivatives_of_a_step_with_slopes():
    rng = np.random.default_rng(8)
    for side in ("body", "world"):
        s = ExtendedPoseStates(3, side)
        x, w, a = s.exp(rng.normal(size=s.dimension)), rng.normal(size=3), 5.0 * rng.normal(size=3)
        slopes, dt = (8.0 * rng.normal(size=3), 20.0 * rng.normal(size=3)), 0.2
        y, f, g = s.inertial_step(x, w, a, dt, G, slopes)
        np.testing.assert_allclose(f, differences(
            lambda d: s.difference(y, s.inertial_step(s.move(x, d), w, a, dt, G, slopes)[0]), s.dimension), atol=1e-8)
        np.testing.assert_allclose(g, differences(
            lambda d: s.difference(y, s.inertial_step(x, w + d[:3], a + d[3:], dt, G, slopes)[0]), 6), atol=1e-8)


def test_a_step_with_slopes_has_an_error_of_fifth_order():
    w, a, dw, da = np.array([1.0, -2.0, 0.5]), np.array([2.0, 1.0, 9.0]), np.array([5.0, 3.0, -4.0]), np.array([-9.0, 6.0, 8.0])
    s = ExtendedPoseStates(2)
    x = s.exp(np.arange(9) / 9.0)

    def error(h):
        z = x
        for k in range(400):
            t = (k + 0.5) * h / 400 - 0.5 * h
            z = s.inertial_step(z, w + t * dw, a + t * da, h / 400, G, (dw, da))[0]
        return np.linalg.norm(s.difference(z, s.inertial_step(x, w, a, h, G, (dw, da))[0]))

    assert error(0.4) / error(0.2) > 25.0


def test_the_coning_correction():
    """A body whose axis of rotation moves on a cone: the mean angular velocity of each step alone gives a drift."""
    amplitude, rate, time = 0.1, 2.0 * np.pi * 5.0, 4.0

    def attitude(t):
        return sla.expm(hat(amplitude * np.array([np.cos(rate * t), np.sin(rate * t), 0.0])))

    drift = {}
    for steps in (400, 800):
        h = time / steps
        nodes, weights = np.polynomial.legendre.leggauss(6)

        def mean_rate(t):
            total = np.zeros(3)
            for n, weight in zip(nodes, weights):
                u = t + 0.5 * h * (1.0 + n)
                w = attitude(u - 1e-5).T @ attitude(u + 1e-5) / 2e-5
                total += 0.25 * weight * np.array([w[2, 1] - w[1, 2], w[0, 2] - w[2, 0], w[1, 0] - w[0, 1]])
            return total

        rates = [mean_rate(k * h) for k in range(steps)]
        for correction in (False, True):
            f = InertialFilter.create(attitude(0.0), np.zeros(3), np.zeros(3), 1e-6, coning_correction=correction)
            for k, w in enumerate(rates):
                f.predict_inertial(w, attitude(k * h + 0.5 * h).T @ [0.0, 0.0, 9.80665], h)
            drift[steps, correction] = np.linalg.norm(f.rotation - attitude(time))
    assert drift[400, True] < 0.05 * drift[400, False]
    assert drift[400, True] / drift[800, True] > 6.0
