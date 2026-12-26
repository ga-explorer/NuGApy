"""Fits of transformations that start from an uncertain estimate."""

import numpy as np
import pytest

from nuga.estimation import TransformationFit
from nuga.filtering import Covariance, Gaussian, MotorFilter, MotorStates
from nuga.geometry import CanonicalCGaGeometricSpace, PGaGeometricSpace


@pytest.mark.parametrize("group, side", [("rigid", "body"), ("rigid", "world"), ("similarity", "body"), ("rotation", "world"),
                                         ("translation", "body")])
def test_fit_with_a_prior_is_the_update_of_a_filter(group, side):
    rng = np.random.default_rng(1)
    space = (CanonicalCGaGeometricSpace if group == "similarity" else PGaGeometricSpace).create(3)
    s = MotorStates(space, group, side)
    prior = Gaussian(s, s.exp(0.5 * rng.normal(size=s.dimension)), Covariance(0.3 * rng.normal(size=(s.dimension,) * 2)))
    r, t, scale = s.decode(s.move(prior.mean, 0.2 * rng.normal(size=s.dimension)))
    x = rng.normal(size=(3, 3)) + (0.0 if group == "rotation" else 5.0)
    y = scale * x @ r.T + t + 0.1 * rng.normal(size=x.shape)
    for count in (1, 3):
        fit = TransformationFit(space, group, prior=prior)
        f = MotorFilter(prior)
        f.update(f.measurements.points(x[:count], y[:count], 0.01, "world"))
        result = fit.points(x[:count], y[:count], weights=np.full(count, 100.0))
        assert result.is_converged
        np.testing.assert_allclose(s.difference(f.mean, result.transformation), 0.0, atol=1e-6)
        assert result.residuals.size == 3 * count + s.dimension
        np.testing.assert_allclose(np.sum(result.residuals[-s.dimension:] ** 2),
                                   prior.normalized_error_squared(result.transformation), rtol=1e-6)

        points = [space.point(p) if group != "similarity" else space.opns_round_seed(p, 0.0) for p in x]

        def residuals(v):
            image = [v.map_subspace(p) for p in points]
            decode = space.decode_center if group != "similarity" else space.decode_ipns_hyper_sphere_center
            return [(decode(p) - q) * 10.0 for p, q in zip(image, y)]

        if count == 3:
            own = fit.function(residuals, start=prior.mean)
            np.testing.assert_allclose(s.difference(result.transformation, own.transformation), 0.0, atol=1e-6)


def test_unknown_and_exact_directions():
    space = PGaGeometricSpace.create(3)
    s = MotorStates(space)
    x = np.random.default_rng(2).normal(size=(5, 3))
    one = s.exp(np.zeros(6))
    # Without knowledge the prior changes nothing.
    free = TransformationFit(space, prior=Gaussian(s, one, Covariance.unknown_in(6))).points(x, x[:, [1, 2, 0]] + 0.1 * x ** 2)
    plain = TransformationFit(space).points(x, x[:, [1, 2, 0]] + 0.1 * x ** 2)
    np.testing.assert_allclose(s.difference(free.transformation, plain.transformation), 0.0, atol=1e-8)
    p = Covariance(np.diag([0.1, 0.2, 0.3, 0.4, 0.5])[[0, 1, 2, 3, 4, 0]], np.eye(6)[:, 5:])
    w = p.whitening
    e = np.array([0.1, 0.2, -0.3, 0.4, 0.5, 7.0])
    np.testing.assert_allclose(np.sum((w @ e) ** 2), p.normalized_square(e), rtol=1e-12)
    for bad in (Gaussian(s, one, 0.0), Gaussian(MotorStates(space, "rotation"), one, 1.0)):
        with pytest.raises(ValueError):
            TransformationFit(space, prior=bad)
