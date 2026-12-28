"""Integrals over curves, surfaces, solids and meshes."""

import math
from itertools import product

import numpy as np
import pytest

from nuga import calculus as gc
from nuga.algebra import GeometricAlgebra
from nuga.calculus import VectorManifold, cos, exp, sin
from nuga.calculus.integration import IntegrationDomain, QuadratureRule
from nuga.spaces.euclidean import EuclideanQuadraticSpace

GA = GeometricAlgebra.euclidean(3)
E1, E2, E3 = GA.vectors(np.eye(3))
PI = math.pi


def sphere(radius=1.0, center=GA.zero()):
    return IntegrationDomain.from_parametrization(
        lambda t, p: radius * (sin(t) * (cos(p) * E1 + sin(p) * E2) + cos(t) * E3) + center, [(0, PI), (0, 2 * PI)], periodic=[False, True])


def cube():
    """The surface of the unit cube as a closed mesh with outward orientation."""
    points = np.array(list(product([0.0, 1.0], repeat=3)))
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return IntegrationDomain.mesh(GA, points, [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def test_rules():
    for n in (1, 2, 5, 16, 101):
        r = QuadratureRule.gauss_legendre(n)
        x, w = np.polynomial.legendre.leggauss(n)
        np.testing.assert_allclose(r.nodes[:, 0], 0.5 * (x + 1.0), atol=1e-15)
        np.testing.assert_allclose(r.weights, 0.5 * w, atol=1e-14)
    for m, n in ((1, 3), (2, 4), (3, 4)):
        r = QuadratureRule.simplex(m, n)
        assert len(r) == n**m and np.all(r.weights > 0)
        for p in product(range(2 * n), repeat=m):
            if sum(p) <= 2 * n - m:
                exact = math.prod(map(math.factorial, p)) / math.factorial(sum(p) + m)
                assert r.weights @ np.prod(r.nodes ** np.array(p), axis=1) == pytest.approx(exact, rel=1e-13)
    r = QuadratureRule.periodic(9)
    for k in range(1, 9):
        assert abs(r.weights @ np.exp(2j * PI * k * r.nodes[:, 0])) < 1e-14
    for bad in (lambda: QuadratureRule.gauss_legendre(0), lambda: QuadratureRule.periodic(0), lambda: QuadratureRule.simplex(0, 3)):
        with pytest.raises(ValueError):
            bad()


def test_known_sizes():
    s = sphere(2.0, E1)
    assert s.measure(order=12) == pytest.approx(16 * PI, rel=1e-12)
    assert s.directed_measure().enorm() < 1e-12
    ring = IntegrationDomain.curve(lambda t: 3 * (cos(t) * E1 + sin(t) * E2), 0, 2 * PI, periodic=True)
    assert ring.measure() == pytest.approx(6 * PI) and ring.boundary() is None
    disk = ring.cone(GA.zero())
    assert (disk.directed_measure() - 9 * PI * (E1 ^ E2)).enorm() < 1e-12
    ball = s.cone(5 * E3)
    m = ball.moments(signed=True, order=12)
    assert m.mass == pytest.approx(4 / 3 * PI * 8, rel=1e-12) and (m.centroid - E1).enorm() < 1e-12
    np.testing.assert_allclose(m.second_moment, 4 * PI / 15 * 32 * np.eye(3), atol=1e-11)
    torus = IntegrationDomain.from_parametrization(
        lambda u, v: (2 + 0.5 * cos(v)) * (cos(u) * E1 + sin(u) * E2) + 0.5 * sin(v) * E3, [(0, 2 * PI)] * 2, periodic=True)
    assert torus.measure() == pytest.approx(4 * PI**2, rel=1e-13) and torus.boundary() is None
    brick = IntegrationDomain.box(E1, [2 * E1, 3 * E2, E1 + 4 * E3])
    assert brick.measure() == pytest.approx(24.0) and len(brick.boundary()) == 6
    triangle = IntegrationDomain.from_parametrization(lambda u, v: u * E1 + v * E2, [(0, 2), (1, 4)], simplex=True)
    assert triangle.measure() == pytest.approx(3.0) and triangle.boundary().measure() == pytest.approx(5 + math.sqrt(13))
    # The length of a world line in the metric of spacetime is the proper time.
    st = GeometricAlgebra.from_diagonal([-1.0, 1.0])
    t, x = st.vectors(np.eye(2))
    assert IntegrationDomain.curve(lambda s: s * (t + 0.6 * x), 0, 5).measure() == pytest.approx(4.0)


def test_gauss_bonnet():
    surface = VectorManifold.from_parametrization(
        lambda t, p: (1 + 0.2 * cos(t)) * sin(t) * (cos(p) * E1 + 1.5 * sin(p) * E2) + cos(t) * E3, 2)
    domain = IntegrationDomain.from_parametrization(lambda t, p: t * E1 + p * E2, [(0, PI), (0, 2 * PI)], periodic=[False, True])

    def curvature(u):
        p = surface.at(u[0], u[1])
        return p.sectional_curvature(*p.tangent_vectors) * math.sqrt(np.linalg.det(p.gram_matrix))

    assert domain.integrate(curvature, order=[32, 8]) == pytest.approx(4 * PI, rel=1e-7)


def test_meshes():
    c = cube()
    assert c.measure() == pytest.approx(6.0) and c.boundary() is None
    assert c.directed_measure().enorm() < 1e-14
    for apex in (GA.zero(), GA.vector(3, -1, 0.4)):
        m = c.cone(apex).moments(signed=True)
        assert m.mass == pytest.approx(1.0)
        near = GA.vector(0.5, 0.5, 0.5)
        assert (m.centroid - near).enorm() < 1e-13
        np.testing.assert_allclose(m.second_moment, np.eye(3) / 12, atol=1e-13)
        np.testing.assert_allclose(m.second_moment_about(GA.zero()), np.full((3, 3), 0.25) + np.eye(3) / 12, atol=1e-13)
        j = m.inertia(EuclideanQuadraticSpace.euclidean(3), GA.zero())
        np.testing.assert_allclose(j.matrix, np.full((3, 3), -0.25) + np.eye(3) * (2 / 3 + 0.25), atol=1e-13)
    # The closed formula and the quadrature give the same moments, also for the outside of a surface in a general metric.
    ga = GeometricAlgebra.from_metric([[1, 0.3, 0], [0.3, 2, 0.2], [0, 0.2, 3]])
    rng = np.random.default_rng(4)
    mesh = IntegrationDomain.mesh(ga, rng.normal(size=(5, 3)), [(0, 1, 2), (1, 3, 2), (2, 3, 4)])
    a, b = mesh.moments(), mesh.moments(lambda x: 1.0)
    assert a.mass == pytest.approx(b.mass) == pytest.approx(mesh.measure()) and (a.centroid - b.centroid).enorm() < 1e-13
    np.testing.assert_allclose(a.second_moment, b.second_moment, atol=1e-13)
    # Shared edges are not in the boundary, and the outer edges are.
    assert len(mesh.boundary()) == 5 and mesh.boundary().boundary() is None
    # The boundary of a cone is the base minus the cone of the boundary.
    base = IntegrationDomain.simplex([E1, E2, E3])
    rest = base - base.boundary().cone(GA.zero()) - base.cone(GA.zero()).boundary()
    assert rest.directed_measure().enorm() < 1e-14 and rest.integrate_directed(lambda x, s: x[0] * s).enorm() < 1e-14
    path = IntegrationDomain.polyline([GA.zero(), E1, E1 + E2])
    assert path.measure() == 2.0 and len(IntegrationDomain.polyline([GA.zero(), E1, E2], closed=True)) == 3
    ends = path.boundary()
    assert ends.integrate_directed(lambda x, s: x * s.scalar_part) == E1 + E2 and ends.measure() == 2.0


def test_the_fundamental_theorem():
    # ∮ f(x, dS) = ∫ Σ_i ∂_i f(x, e^i ⌋ dX) for f(x, dS) = F(x) dS G(x), whose derivative has two terms.
    ga = GeometricAlgebra.from_metric([[1, 0.3, 0], [0.3, -1, 0.2], [0, 0.2, 2]])
    rng = np.random.default_rng(5)
    a, b = ga.random_multivector(rng), ga.random_multivector(rng)
    c = [ga.random_vector(rng) for _ in range(4)]

    def patch(*u):
        return sum((c[i] * (t + 0.3 * sin(t * u[(i + 1) % len(u)])) for i, t in enumerate(u)), c[3])

    units, dual = ga.vectors(np.eye(3)), ga.vectors(np.linalg.inv(ga.metric_matrix()))
    for m in (1, 2, 3):
        d = IntegrationDomain.from_parametrization(patch, [(0, 1)] * m)

        def f(x, blade):
            return x * a * blade * (x * b)

        def rate(x, blade):
            return sum((gc.differential(lambda y: f(y, up | blade), x, e) for e, up in zip(units, dual)), ga.zero())

        left, right = d.boundary().integrate_directed(f, order=9), d.integrate_directed(rate, order=9)
        assert (left - right).enorm() < 1e-9 * left.enorm()


def test_adaptive():
    line = IntegrationDomain.curve(lambda t: t * E1, -1.0, 2.0)
    r = line.integrate_adaptive(lambda x: 1.0 / (1e-4 + x[0] ** 2))
    exact = 100 * (math.atan(200) + math.atan(100))
    assert r.converged and abs(r.value - exact) <= r.error <= 1e-10 * exact + 1e-14
    r = line.integrate_adaptive(lambda x: math.sqrt(abs(x[0])), relative_tolerance=1e-8)
    assert r.converged and r.value == pytest.approx(2 / 3 * (1 + 2**1.5), rel=1e-8)
    r = line.integrate_adaptive(lambda x: math.sqrt(abs(x[0])), relative_tolerance=1e-15, max_evaluations=500)
    assert not r.converged and r.error > 0.0
    square = IntegrationDomain.box(GA.zero(), [E1, E2])
    r = square.integrate_adaptive(lambda x: abs(x[0] - x[1]) * E3, relative_tolerance=1e-5, order=4)
    assert (r.value - E3 / 3).enorm() < 1e-5
    triangle = IntegrationDomain.simplex([GA.zero(), E1, E2])
    curved = IntegrationDomain.from_parametrization(lambda u, v: u * E1 + v * E2, [(0, 1)] * 2, simplex=True)
    for d in (triangle, curved):
        r = d.integrate_directed_adaptive(lambda x, s: exp(-10 * x[0]) * s[0, 1])
        assert r.converged and r.value == pytest.approx((9 + math.exp(-10)) / 100, rel=1e-10)
    r = sphere().integrate_adaptive(lambda x: x[2] ** 2)
    assert r.converged and r.value == pytest.approx(4 * PI / 3, rel=1e-10)
    with pytest.raises(ValueError):
        line.integrate_adaptive(lambda x: float("nan"))


def test_errors():
    with pytest.raises(ValueError):
        IntegrationDomain([])
    with pytest.raises(ValueError):
        IntegrationDomain.simplex([E1, E2]) + IntegrationDomain.simplex([E1, E2, E3])
    with pytest.raises(ValueError):
        IntegrationDomain.from_parametrization(lambda u: u * E1, [(0, math.inf)])
    with pytest.raises(ValueError):
        IntegrationDomain.from_parametrization(lambda u: u * (E1 * E2), [(0, 1)]).measure()
    with pytest.raises(ValueError):
        IntegrationDomain.mesh(GA, np.eye(3), [(0, 1, 1)])
    with pytest.raises(ValueError):
        IntegrationDomain.simplex([E1, E2]).moments(signed=True)
    with pytest.raises(ValueError):
        sphere().measure(order=[3, 4, 5])
