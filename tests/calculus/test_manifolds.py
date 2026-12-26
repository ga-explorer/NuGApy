"""Curved surfaces: tangent spaces, derivatives of fields and curvature, against known values and identities."""

import math

import numpy as np
import pytest

from nuga import calculus as gc
from nuga.algebra.algebra import GeometricAlgebra
from nuga.calculus import VectorManifold, cos, cosh, sin, sinh

E3 = GeometricAlgebra.euclidean(3)
E = list(E3.vectors(np.eye(3)))
R, r = 2.0, 0.7

TORUS = VectorManifold.from_parametrization(
    lambda u, v: (R + r * cos(v)) * (cos(u) * E[0] + sin(u) * E[1]) + r * sin(v) * E[2], 2)
TORUS_EQUATION = VectorManifold.from_equations(lambda x: ((x[0] ** 2 + x[1] ** 2).sqrt() - R) ** 2 + x[2] ** 2)


def near(a, b, tolerance=1e-12):
    assert (a - b).enorm() <= tolerance * (1.0 + b.enorm()), (a - b).enorm()


def points():
    rng = np.random.default_rng(3)
    for u, v in rng.uniform(0.0, 2 * math.pi, (4, 2)):
        p = TORUS.at(u, v)
        yield u, v, p, TORUS_EQUATION.at(p.position)


def test_torus():
    for u, v, p, q in points():
        gaussian = math.cos(v) / (r * (R + r * math.cos(v)))
        mean = 0.5 * (1.0 / r + math.cos(v) / (R + r * math.cos(v)))
        for g in (p, q):
            assert g.dimension == 2
            assert abs(g.sectional_curvature(*g.tangent_vectors) - gaussian) < 1e-12
            assert abs(g.scalar_curvature() - 2.0 * gaussian) < 1e-12
            assert abs(abs(g.mean_curvature()) - mean) < 1e-12
            k = g.principal_curvatures()
            np.testing.assert_allclose(sorted(abs(k.values)), sorted([1.0 / r, abs(math.cos(v)) / (R + r * math.cos(v))]), atol=1e-12)
            for value, a in zip(*k):
                near(g.shape_operator(a), value * a)
                assert abs(a.sp(a) - 1.0) < 1e-13
        # Both descriptions give the same geometry.
        near(p.tangent_blade, q.tangent_blade)
        near(p.normal, q.normal)
        a, b = p.project(E[0]), p.project(E[1] + E[2])
        near(p.second_fundamental_form(a, b), q.second_fundamental_form(a, b))
        near(p.shape_bivector(a), q.shape_bivector(a))
        near(p.curvature_bivector(a, b), q.curvature_bivector(a, b))
        near(p.curvature_bivector(a, b), gaussian * (a ^ b))


def field(x):
    """A tangent vector field on the torus."""
    c = (x - x[2] * E[2]) * (R / gc.sqrt(x[0] ** 2 + x[1] ** 2))
    normal = (x - c) / r
    y = x[1] * E[0] + x[0] * x[2] * E[1] + (x[0] * x[1]) * E[2]
    return y - normal * (y * normal).scalar_part


def test_fields_do_not_depend_on_the_description():
    def scalar(x):
        return x[0] * x[1] + x[2] ** 3

    for u, v, p, q in points():
        near(p.gradient(scalar), q.gradient(scalar))
        assert abs(p.laplacian(scalar) - q.laplacian(scalar)) < 1e-11
        for name in ("divergence", "curl", "laplacian", "vector_derivative"):
            near(getattr(p, name)(field), getattr(q, name)(field), 1e-11)
        a = p.project(E[1])
        near(p.directional_derivative(field, a, covariant=True), q.directional_derivative(field, a, covariant=True))
        # The normal part of the derivative of a tangent field is the second fundamental form.
        d = p.directional_derivative(field, a)
        near(d - p.project(d), p.second_fundamental_form(a, field(p.position)))


def test_coordinates():
    for u, v, p, _ in points():
        # The Laplace-Beltrami operator of the torus in its coordinates.
        w = R + r * math.cos(v)
        expected = -math.sin(u) * math.cos(v) / w**2 - math.sin(u) * math.cos(v) / r**2 + math.sin(v) / (r * w) * math.sin(u) * math.sin(v)
        assert abs(p.laplacian(lambda a, b: sin(a) * cos(b), of_coordinates=True) - expected) < 1e-12
        # The field of the rotation about the axis has no divergence.
        turn = lambda a, b: (R + r * cos(b)) * (cos(a) * E[1] - sin(a) * E[0])  # noqa: E731
        near(p.divergence(turn, of_coordinates=True), E3.scalar(0.0))
        near(p.curl(turn, of_coordinates=True), p.curl(lambda x: x[0] * E[1] - x[1] * E[0]))


@pytest.mark.parametrize("n", [3, 4, 5])
def test_spheres(n):
    ga = GeometricAlgebra.euclidean(n)
    rng = np.random.default_rng(n)
    x, a, b, c = (ga.vector(v) for v in rng.normal(size=(4, n)))
    x = x * (1.5 / x.enorm())
    p = VectorManifold.from_equations(lambda y: (y * y).scalar_part).at(x)
    k = 1.0 / 1.5**2
    a, b = p.project(a), p.project(b)
    assert p.dimension == n - 1
    assert abs(p.sectional_curvature(a, b) - k) < 1e-13
    assert abs(p.ricci_curvature(a, b) - (n - 2) * k * a.sp(b)) < 1e-12
    assert abs(p.scalar_curvature() - (n - 1) * (n - 2) * k) < 1e-12
    near(p.curvature_bivector(a, b), k * (a ^ b))
    near(p.normal, x / 1.5)
    near(p.mean_curvature_vector, -x * k)
    # The second fundamental form from the shape bivector.
    near(b | p.shape_bivector(a), p.second_fundamental_form(a, b))
    near(p.shape_operator(a), -a / 1.5)
    # A linear function is an eigenfunction. Its gradient V has ∇·∇V = grad(Δφ) + Ric V.
    assert abs(p.laplacian(lambda y: (y * c).scalar_part) + (n - 1) * k * x.sp(c)) < 1e-12

    def gradient(y):
        return c - y * ((y * c).scalar_part / (y * y).scalar_part)

    near(p.gradient(lambda y: (y * c).scalar_part), p.project(c))
    near(p.laplacian(gradient), (-(n - 1) * k + (n - 2) * k) * p.project(c))
    # The unit tangent blade is constant for the covariant derivative.
    pseudoscalar = x * p.tangent_blade
    near(p.laplacian(lambda y: (y | pseudoscalar) / (y * y).scalar_part), ga.scalar(0.0))
    # A rotation is a Killing field: ∇·∇V = -Ric V, and no divergence.
    plane = ga.vector(rng.normal(size=n)) ^ ga.vector(rng.normal(size=n))
    velocity = x | plane
    near(p.laplacian(lambda y: y | plane), -(n - 2) * k * velocity)
    near(p.divergence(lambda y: y | plane), ga.scalar(0.0))


def test_hyperbolic_plane():
    ga = GeometricAlgebra.from_diagonal([1.0, 1.0, -1.0])
    e = list(ga.vectors(np.eye(3)))
    h = VectorManifold.from_parametrization(lambda u, v: sinh(u) * (cos(v) * e[0] + sin(v) * e[1]) + cosh(u) * e[2], 2)
    p = h.at(0.8, 0.4)
    q = VectorManifold.from_equations(lambda x: (x * x).scalar_part).at(p.position)
    for g in (p, q):
        assert abs(g.sectional_curvature(*g.tangent_vectors) + 1.0) < 1e-13
        assert abs(g.scalar_curvature() + 2.0) < 1e-12
        near(b_form(g), g.second_fundamental_form(e[0], e[1]))
    assert abs(p.laplacian(lambda x: x[2]) - 2.0 * math.cosh(0.8)) < 1e-12
    cone = VectorManifold.from_equations(lambda x: (x * x).scalar_part)
    with pytest.raises(ValueError, match="null vector"):
        cone.at(e[0] + e[2])


def b_form(g):
    a, b = g.project(g.algebra.vector(1.0, 0.0, 0.0)), g.project(g.algebra.vector(0.0, 1.0, 0.0))
    return b | g.shape_bivector(a)


def test_two_equations_and_minimal_surfaces():
    ga = GeometricAlgebra.euclidean(4)
    flat = VectorManifold.from_equations(lambda x: [x[0] ** 2 + x[1] ** 2, x[2] ** 2 + x[3] ** 2])
    x = ga.vector(0.6, 0.8, 1.2, 1.6)
    p = flat.at(x)
    assert p.dimension == 2 and abs(p.scalar_curvature()) < 1e-13
    near(p.mean_curvature_vector, -0.5 * ga.vector(0.6, 0.8, 0.3, 0.4))
    helicoid = VectorManifold.from_parametrization(lambda u, v: u * cos(v) * E[0] + u * sin(v) * E[1] + 0.8 * v * E[2], 2)
    p = helicoid.at(1.3, 0.4)
    assert p.mean_curvature_vector.enorm() < 1e-15
    assert abs(p.scalar_curvature() + 2.0 * 0.64 / (1.3**2 + 0.64) ** 2) < 1e-14


def test_curves_and_whole_spaces():
    helix = VectorManifold.from_parametrization(lambda t: 2.0 * cos(t) * E[0] + 2.0 * sin(t) * E[1] + t * E[2], 1)
    p = helix.at(0.3)
    assert abs(p.mean_curvature_vector.enorm() - 2.0 / 5.0) < 1e-14
    plane = GeometricAlgebra.euclidean(2)
    f = list(plane.vectors(np.eye(2)))
    p = VectorManifold.from_parametrization(lambda a, b: a * cos(b) * f[0] + a * sin(b) * f[1], 2).at(1.2, 0.5)
    assert abs(p.scalar_curvature()) < 1e-13
    assert abs(p.laplacian(lambda a, b: a**3, of_coordinates=True) - 9.0 * 1.2) < 1e-12


def test_errors():
    with pytest.raises(ValueError, match="dependent"):
        VectorManifold.from_equations(lambda x: (x * x).scalar_part).at(0.0 * E[0])
    with pytest.raises(ValueError, match="dependent"):
        VectorManifold.from_parametrization(lambda u, v: u * E[0] + (u + 0.0 * v) * E[1], 2).at(1.0, 1.0)
    p = VectorManifold.from_equations(lambda x: (x * x).scalar_part).at(E[2])
    with pytest.raises(ValueError, match="coordinates"):
        p.laplacian(lambda u: u, of_coordinates=True)
    with pytest.raises(ValueError, match="plane"):
        p.sectional_curvature(E[0], 2.0 * E[0])
