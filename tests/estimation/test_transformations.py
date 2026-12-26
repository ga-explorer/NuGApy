"""Fits of motors, similarities and conformal maps against closed forms and known transformations."""

import numpy as np
import pytest

from nuga.estimation import TransformationFit, least_squares
from nuga.geometry import CanonicalCGaGeometricSpace, PGaGeometricSpace, WittCGaGeometricSpace

CASES = [(PGaGeometricSpace, "translation"), (PGaGeometricSpace, "rotation"), (PGaGeometricSpace, "rigid"),
         (CanonicalCGaGeometricSpace, "rigid"), (CanonicalCGaGeometricSpace, "similarity"),
         (WittCGaGeometricSpace, "similarity"), (WittCGaGeometricSpace, "conformal")]


class Data:
    def __init__(self, kind, group, n=3, seed=1, far=0.0, noise=0.0, count=12) -> None:
        rng = self.rng = np.random.default_rng(seed)
        self.space = kind.create(n)
        self.fit = TransformationFit(self.space, group)
        q = np.linalg.qr(rng.normal(size=(n, n)))[0]
        q[:, 0] *= np.sign(np.linalg.det(q))
        self.rotation = np.eye(n) if group == "translation" else q
        self.scale = 1.7 if group in ("similarity", "conformal") else 1.0
        self.translation = rng.normal(size=n) if group != "rotation" else np.zeros(n)
        self.x = far + rng.normal(size=(count, n))
        self.y = self.scale * self.x @ self.rotation.T + self.translation + noise * rng.normal(size=(count, n))

    def directions(self):
        d = self.rng.normal(size=self.x.shape)
        return d, d @ self.rotation.T * 2.0

    def image(self, versor):
        g = self.space
        if self.fit.group.value != "conformal":
            rotation, translation, scale = g.decode_motion(versor)
            return scale * self.x @ rotation.T + translation
        return np.array([g.decode_ipns_hyper_sphere_center(versor.map_subspace(g.point(p))) for p in self.x])


@pytest.mark.parametrize("kind,group", CASES)
@pytest.mark.parametrize("n", [2, 3, 4])
def test_points(kind, group, n):
    for seed in range(5):
        d = Data(kind, group, n, seed, noise=0.02, count=20)
        closed = d.fit.points(d.x, d.y)
        assert closed.is_converged
        np.testing.assert_allclose(np.linalg.norm(d.image(closed.transformation) - d.y), closed.error, rtol=1e-10)
        # The method reaches the closed-form optimum from a start near it.
        start = d.space.translation(d.translation + 0.1)
        if group not in ("translation", "conformal"):
            start = start.compose(d.space.euclidean_rotation(d.rotation)) if group != "rotation" \
                else d.space.euclidean_rotation(d.rotation)
        iterated = d.fit.points(d.x, d.y, start=start)
        if group != "conformal":
            assert iterated.is_converged and iterated.iterations > 0
            np.testing.assert_allclose(iterated.error, closed.error, rtol=1e-10)


@pytest.mark.parametrize("kind,group", CASES[:-1])
@pytest.mark.parametrize("far", [0.0, 1000.0])
def test_lines_planes_and_spheres(kind, group, far):
    if far and group == "rotation":
        pytest.skip("a rotation about the origin has no better coordinates")
    d = Data(kind, group, far=far)
    a, b = d.directions()
    unit = b / np.linalg.norm(b, axis=1)[:, None]
    offset = d.rng.normal(size=d.x.shape)
    offset -= np.sum(offset * unit, axis=1)[:, None] * unit
    radii = d.rng.uniform(0.5, 1.0, len(d.x))
    weights = d.rng.uniform(1.0, 2.0, len(d.x))
    for r in (d.fit.lines(d.x, a, d.y + 0.7 * b, b, weights), d.fit.planes(d.x, a, d.y + offset, b, weights),
              d.fit.points_to_planes(d.x, d.y + offset, b, weights), d.fit.spheres(d.x, radii, d.y, d.scale * radii, weights)):
        assert r.is_converged
        assert r.error <= 1e-14 * (100.0 + 10.0 * far)
        assert np.max(np.abs(d.image(r.transformation) - d.y)) <= 1e-13 * (10.0 + 10.0 * far)


def test_noisy_objects_reach_a_stationary_point():
    d = Data(CanonicalCGaGeometricSpace, "similarity", noise=0.05)
    a, b = d.directions()
    b = b + 0.05 * d.rng.normal(size=b.shape)
    radii = d.rng.uniform(0.5, 1.0, len(d.x))
    target = d.scale * radii + 0.05
    g = d.space
    for f in (lambda s: d.fit.lines(d.x, a, d.y, b, start=s), lambda s: d.fit.planes(d.x, a, d.y, b, start=s),
              lambda s: d.fit.points_to_planes(d.x, d.y, b, start=s), lambda s: d.fit.spheres(d.x, radii, d.y, target, start=s)):
        best = f(None)
        assert best.is_converged
        near = f(best.transformation.compose(g.scaling(1.01)).compose(g.translation([0.01, 0.02, -0.01])))
        assert near.is_converged
        np.testing.assert_allclose(near.error, best.error, rtol=1e-10)


@pytest.mark.parametrize("size", [0.2, 1.0])
def test_conformal_map(size):
    for seed in range(5):
        d = Data(WittCGaGeometricSpace, "conformal", seed=seed)
        g = d.space
        versor = g.transversion(size * d.rng.normal(size=3)).compose(g.scaling(1.3)).compose(g.translation(d.rng.normal(size=3)))
        y = d.image(versor)
        r = d.fit.points(d.x, y)
        assert r.is_converged and r.error <= 1e-11 * np.linalg.norm(y)
        noisy = d.fit.points(d.x, y + 1e-3 * d.rng.normal(size=y.shape))
        assert noisy.is_converged and noisy.error <= 1e-2


def test_own_function():
    for kind, group in ((PGaGeometricSpace, "rigid"), (WittCGaGeometricSpace, "similarity")):
        d = Data(kind, group, noise=0.01, count=4)
        g = d.space
        decode = g.decode_point if kind is PGaGeometricSpace else g.decode_ipns_hyper_sphere_center
        images = [g.point(p) for p in d.x]
        r = d.fit.function(lambda m: [decode(m.map_subspace(p)) - q for p, q in zip(images, d.y)])
        assert r.is_converged
        np.testing.assert_allclose(r.error, d.fit.points(d.x, d.y).error, rtol=1e-10)


def test_failed_fit_returns_its_best_result():
    d = Data(PGaGeometricSpace, "rigid", noise=0.1)
    fit = TransformationFit(d.space, "rigid", max_iterations=1)
    start = d.space.translation(np.ones(3))
    r = fit.points(d.x, d.y, start=start)
    assert not r.is_converged
    assert r.error < np.linalg.norm(d.x + 1.0 - d.y)


def test_arguments():
    pga = PGaGeometricSpace.create(3)
    with pytest.raises(ValueError, match="conformal"):
        TransformationFit(pga, "similarity")
    x = np.ones((4, 3))
    cga = TransformationFit(CanonicalCGaGeometricSpace.create(3), "conformal")
    with pytest.raises(ValueError, match="lines and planes"):
        cga.lines(x, x, x, x)
    with pytest.raises(ValueError, match="same number"):
        cga.points(x, x[:3])
    with pytest.raises(ValueError, match="weight"):
        cga.points(x, x, weights=[0.0] * 4)


def test_least_squares_with_own_state():
    # The Rosenbrock function as a sum of squares.
    def evaluate(x, with_rates):
        r = np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])
        return r, np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]]) if with_rates else None

    result = least_squares(evaluate, lambda x, d: x + d, np.array([-1.2, 1.0]))
    assert result.is_converged
    np.testing.assert_allclose(result.state, [1.0, 1.0], atol=1e-12)
