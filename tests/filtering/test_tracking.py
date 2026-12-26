"""Filters for subspaces with a velocity, and for circles and spheres."""

import math

import numpy as np
import pytest

from nuga import EuclideanQuadraticSpace
from nuga.filtering import (Covariance, Gaussian, KalmanFilter, MotorStates, Round, RoundFilter, RoundMeasurements, RoundStates,
                            SubspaceMeasurements, SubspaceMotionFilter, SubspaceMotionStates, SubspaceStates, simulate)
from nuga.geometry import CanonicalCGaGeometricSpace, WittCGaGeometricSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace

CGA, WITT = CanonicalCGaGeometricSpace.create(3), WittCGaGeometricSpace.create(3)


def differences(function, n, h=1e-6):
    return np.stack([(function(h * e) - function(-h * e)) / (2 * h) for e in np.eye(n)], axis=1)


def test_measured_vectors_of_a_subspace():
    rng = np.random.default_rng(1)
    basis = rng.normal(size=(4, 2))
    for space in (EuclideanQuadraticSpace.euclidean(4), SylvesterQuadraticSpace.sylvester(np.eye(4) + 0.4)):
        x = space.subspace(basis)
        for s, start in ((SubspaceStates(space, 2), x), (SubspaceMotionStates(space, 2), (x, space.bivector(np.zeros((4, 4)))))):
            m = SubspaceMeasurements(s)
            # A measured subspace, whose blade has another basis than the state.
            other = m.subspace(space.subspace((basis + 0.2 * rng.normal(size=(4, 2))) @ rng.normal(size=(2, 2))), 0.01)
            np.testing.assert_allclose(other.linearize(s, start)[1], differences(
                lambda d: -other.residual(s.move(start, d)), s.dimension), atol=1e-7)
            if s.dimension == 4:
                f = KalmanFilter(Gaussian(s, start, 0.04))
                opposite = other.measured.mean.negative()
                f.update(m.subspace(opposite, 1e-14))
                np.testing.assert_allclose(float(f.mean.get_geodesic_distance(other.measured.mean)), 0.0, atol=1e-6)
            v = 3.0 * rng.normal(size=(5, 2)) @ basis.T
            on = m.vectors(v, 0.01)
            r, h = on.linearize(s, start)
            np.testing.assert_allclose(r, 0.0, atol=1e-13)
            np.testing.assert_allclose(h, differences(lambda d: -on.residual(s.move(start, d)), s.dimension), atol=1e-7)
            # A length does not depend on the basis of the complement.
            near = m.vectors(v + 0.3 * rng.normal(size=v.shape), 0.01)
            r, h = near.linearize(s, start)
            np.testing.assert_allclose(2.0 * r @ -h, differences(
                lambda d: np.atleast_1d(np.sum(near.residual(s.move(start, d)) ** 2)), s.dimension)[0], atol=1e-6)
    f = KalmanFilter(Gaussian(SubspaceStates(space, 2), x, 1.0))
    with pytest.raises(ValueError):
        f.update(on, "unscented")
    f.update(m.vectors(v, 1e-6))
    np.testing.assert_allclose(float(f.mean.get_geodesic_distance(x)), 0.0, atol=1e-7)


def test_velocity_filter_follows_a_geodesic():
    space = EuclideanQuadraticSpace.euclidean(4)
    s, rng = SubspaceMotionStates(space, 2), np.random.default_rng(2)
    x = space.subspace(np.eye(4)[:, :2])
    x = s.check((x, s.subspaces.bivector(x, np.array([0.1, 0.2, -0.1, 0.05]))))
    f = SubspaceMotionFilter(Gaussian(s, (x[0], x[1] * 0.0), Covariance.from_deviations(np.repeat([0.1, 0.5], 4))))
    f.predict_motion(0.5, 0.3)
    np.testing.assert_allclose(f.covariance.block([0, 4]).matrix, [
        [0.01 + 0.25 * 0.25 + 0.3 * 0.5 ** 3 / 3, 0.5 * 0.25 + 0.3 * 0.125], [0.5 * 0.25 + 0.3 * 0.125, 0.25 + 0.15]], atol=1e-14)
    f = SubspaceMotionFilter(Gaussian(s, (x[0], x[1] * 0.0), Covariance.from_deviations(np.repeat([0.1, 0.5], 4))))
    for _ in range(4):
        x = s.subspaces.move(x[0], s.subspaces.coordinates(x[0], x[1])), transported(s, x)
        f.predict_motion(1.0)
        f.update(f.measurements.subspace(x[0], 1e-10))
    np.testing.assert_allclose(s.difference(f.mean, x), 0.0, atol=1e-6)


def transported(s, x):
    from nuga.calculus.spaces import parallel_transport

    return parallel_transport(x[0], x[1], x[1])


def test_subspace_errors_have_the_estimated_covariance():
    space = EuclideanQuadraticSpace.euclidean(4)
    s = SubspaceMotionStates(space, 2)
    p = Covariance.from_deviations(np.repeat([0.3, 0.1], 4))
    start = s.check((space.subspace(np.eye(4)[:, :2]), space.bivector(np.zeros((4, 4)))))

    def run(rng):
        x, f, pairs = s.move(start, p.root @ rng.normal(size=8)), SubspaceMotionFilter(Gaussian(s, start, p)), []
        for k in range(3):
            if k:
                step = SubspaceMotionFilter(Gaussian(s, x))
                step.predict_motion(1.0, 1e-3)
                x = step.estimate.sample(rng)
                f.predict_motion(1.0, 1e-3)
            if k == 1:
                # Vectors of the subspace with errors.
                v = rng.normal(size=(6, 2)) @ x[0].basis_matrix.T + 0.1 * rng.normal(size=(6, 4))
                f.update(f.measurements.vectors(v, 0.01))
            else:
                f.update(f.measurements.subspace(s.subspaces.move(x[0], 0.1 * rng.normal(size=4)), 0.01))
            pairs.append((f.estimate, x))
        return pairs

    result = simulate(run, 40)
    assert all(result.at(k, 0.999).is_consistent for k in range(3)), result.means


@pytest.mark.parametrize("k", [1, 2, 3])
def test_round_states_and_their_measurements(k):
    rng = np.random.default_rng(k)
    s = RoundStates(CGA, k)
    direction = s.space.subspace(rng.normal(size=(3, k))) if k < 3 else None
    x = s.check(Round(np.array([1.0, 2.0, 3.0]), direction, 0.7))
    back = s.decode(s.encode(x))
    np.testing.assert_allclose(s.difference(x, back), 0.0, atol=1e-13)
    d = 0.3 * rng.normal(size=s.dimension)
    y = s.move(x, d)
    np.testing.assert_allclose(s.difference(x, y), d, atol=1e-13)
    np.testing.assert_allclose(s.read_rates(s.with_rates(x, np.eye(s.dimension)))[1], np.eye(s.dimension), atol=1e-14)
    q, _ = s.frame(y)
    points = y.center + y.radius * np.array([u / np.linalg.norm(u) for u in rng.normal(size=(8, k))]) @ q.T
    m = RoundMeasurements(s)
    on = m.points(points, 0.01)
    r, h = on.linearize(s, y)
    np.testing.assert_allclose(r, 0.0, atol=1e-13)
    np.testing.assert_allclose(h, differences(lambda e: -on.residual(s.move(y, e)), s.dimension), atol=1e-7)
    near = m.points(points + 0.1 * rng.normal(size=points.shape), 0.01)
    r, h = near.linearize(s, x)
    np.testing.assert_allclose(-2.0 * r @ h, differences(
        lambda e: np.atleast_1d(np.sum(near.residual(s.move(x, e)) ** 2)), s.dimension)[0], atol=1e-6)
    if k > 1:
        f = RoundFilter(Gaussian(s, x, 1.0))
        prior = f.estimate
        assert f.update(m.points(points, 1e-8)).is_converged
        np.testing.assert_allclose(s.difference(y, f.mean), 0.0, atol=1e-6)
        f = RoundFilter(prior)
        f.update(m.round(Gaussian(s, s.decode(s.encode(y).negative()), 1e-14)))
        np.testing.assert_allclose(s.difference(y, f.mean), 0.0, atol=1e-6)


def test_round_object_moves_with_a_versor():
    rng = np.random.default_rng(4)
    for geometry in (CGA, WITT):
        for k in (2, 3):
            s, m = RoundStates(geometry, k), MotorStates(geometry, "similarity")
            x = s.check(Round([1.0, 2.0, 3.0], s.space.subspace(rng.normal(size=(3, 2))) if k == 2 else None, 0.7))
            versor = m.exp(0.5 * rng.normal(size=7))
            p, q = Covariance(0.1 * rng.normal(size=(s.dimension,) * 2)), Covariance(0.1 * rng.normal(size=(7, 7)))
            f = RoundFilter(Gaussian(s, x, p))
            f.predict_motion(Gaussian(m, versor, q))
            # The versor acts on the blade of the conformal space.
            np.testing.assert_allclose(s.difference(f.mean, s.decode(versor.map_subspace(s.encode(x)))), 0.0, atol=1e-12)

            def moved(a, b):
                g = RoundFilter(Gaussian(s, s.move(x, a)))
                g.predict_motion(Gaussian(m, m.move(versor, b)))
                return s.difference(f.mean, g.mean)

            a = differences(lambda d: moved(d, np.zeros(7)), s.dimension)
            b = differences(lambda d: moved(np.zeros(s.dimension), d), 7)
            np.testing.assert_allclose(f.covariance.matrix, a @ p.matrix @ a.T + b @ q.matrix @ b.T, atol=1e-8)


def test_circle_errors_have_the_estimated_covariance():
    s, m = RoundStates(CGA, 2), MotorStates(CGA)
    start = s.check(Round([1.0, 0.0, 0.0], s.space.subspace(np.eye(3)[:, :2]), 2.0))
    p, q = s.covariance_of(0.3, 0.2, 0.1), m.covariance_of(0.05, 0.05)
    step = m.exp(m.change_of([0.3, 0.0, 0.1], [0.1, 0.2, 0.0]))

    def run(rng):
        x, f, pairs = s.move(start, p.root @ rng.normal(size=6)), RoundFilter(Gaussian(s, start, p)), []
        for i in range(3):
            if i:
                g = RoundFilter(Gaussian(s, x))
                g.predict_motion(Gaussian(m, m.move(step, q.root @ rng.normal(size=6))))
                x = g.mean
                f.predict_motion(Gaussian(m, step, q))
            angles = 2.0 * math.pi * rng.random(8)
            points = x.center + x.radius * np.column_stack([np.cos(angles), np.sin(angles)]) @ s.frame(x)[0].T
            f.update(f.measurements.points(points + 0.05 * rng.normal(size=(8, 3)), 0.0025))
            pairs.append((f.estimate, x))
        return pairs

    result = simulate(run, 40)
    assert all(result.at(k, 0.999).is_consistent for k in range(3)), result.means


def test_unscented_steps_and_updates():
    space = EuclideanQuadraticSpace.euclidean(4)
    s = SubspaceMotionStates(space, 2)
    x = space.subspace(np.eye(4)[:, :2])
    start = Gaussian(s, (x, s.subspaces.bivector(x, np.array([0.1, 0.2, -0.1, 0.05]))),
                     Covariance.from_deviations(np.repeat([0.03, 0.01], 4)))
    y = s.subspaces.move(x, np.array([0.12, 0.18, -0.1, 0.1]))
    f, g = SubspaceMotionFilter(start), SubspaceMotionFilter(start)
    f.predict_motion(1.0)
    g.predict(lambda v: (s.subspaces.move(v[0], s.subspaces.coordinates(v[0], v[1])), transported(s, v)), unscented=True)
    for k, mode in ((f, "iterated"), (g, "unscented")):
        k.update(k.measurements.subspace(y, 1e-3), mode)
    np.testing.assert_allclose(s.difference(f.mean, g.mean), 0.0, atol=1e-4)
    np.testing.assert_allclose(g.covariance.deviations, f.covariance.deviations, rtol=2e-2)

    s = RoundStates(CGA, 2)
    x = s.check(Round([1.0, 2.0, 3.0], s.space.subspace(np.eye(3)[:, :2]), 2.0))
    prior, m = Gaussian(s, x, s.covariance_of(0.02, 0.01, 0.01)), RoundMeasurements(s)
    measured = m.round(Gaussian(s, s.move(x, np.array([0.02, 0.01, 0.0, 0.01, -0.01, 0.01])), 1e-4))
    f, g = KalmanFilter(prior), KalmanFilter(prior)
    f.update(measured)
    g.update(measured, "unscented")
    np.testing.assert_allclose(s.difference(f.mean, g.mean), 0.0, atol=1e-6)
    np.testing.assert_allclose(g.covariance.deviations, f.covariance.deviations, rtol=1e-3)
