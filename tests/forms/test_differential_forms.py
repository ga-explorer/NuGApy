"""Alternating and differential forms."""

import math

import numpy as np
import pytest

from nuga import calculus as gc
from nuga.algebra import GeometricAlgebra
from nuga.calculus import cos, sin
from nuga.calculus.integration import IntegrationDomain
from nuga.forms import AlternatingForm, BilinearForm, DifferentialForm
from nuga.outermorphisms import Outermorphism
from nuga.spaces.euclidean import EuclideanQuadraticSpace

ALGEBRAS = {"euclidean": GeometricAlgebra.euclidean(3), "general": GeometricAlgebra.from_metric([[1, 0.3, 0], [0.3, -1, 0.2], [0, 0.2, 2]]),
            "degenerate": GeometricAlgebra.from_signature(2, 0, 1), "spacetime": GeometricAlgebra.from_diagonal([-1.0, 1, 1, 1])}
REGULAR = [k for k in ALGEBRAS if k != "degenerate"]


def near(a, b, tolerance=1e-11):
    a, b = (getattr(v, "components", v) for v in (a, b))
    assert (a - b).enorm() <= tolerance * (1.0 + b.enorm()), (a - b).enorm()


@pytest.fixture
def rng():
    return np.random.default_rng(3)


def draw(ga, k, rng):
    """A form with polynomials and sines as its components."""
    a, v = [ga.random_k_vector(rng, k) for _ in range(4)], rng.normal(size=(4, ga.dimension))

    def f(x):
        total = a[0]
        for i in range(1, 4):
            s = sum(float(v[i, j]) * x[j] for j in range(ga.dimension))
            total = total + a[i] * (s**i + sin(s))
        return total

    return DifferentialForm(ga, k, f)


def draw_map(ga, rng, m):
    c = [ga.random_vector(rng) for _ in range(m + 1)]
    return lambda *u: sum((c[i] * (t + 0.3 * sin(t * u[(i + 1) % m])) for i, t in enumerate(u)), c[m])


@pytest.mark.parametrize("name", ALGEBRAS)
def test_values(name, rng):
    ga = ALGEBRAS[name]
    n = ga.dimension
    v = rng.normal(size=(4, n))
    for k in range(n + 1):
        w = AlternatingForm(ga.random_k_vector(rng, k), k)
        # The sum over all orders of the indices of a component
        value = 0.0
        for i, c in ((i, c) for i, c in w.components):
            minor = v[:k][:, list(i)]
            value += c * np.linalg.det(minor) if k else c
        assert w(*v[:k]) == pytest.approx(value)
        assert w(ga.outer_product(ga.vectors(v[:k].T))) == pytest.approx(value)
        if k > 1:
            assert w(v[1], v[0], *v[2:k]) == pytest.approx(-value)
        if k > 0:
            assert w.interior(v[0])(*v[1:k]) == pytest.approx(value)
    a, b = (AlternatingForm.linear(ga, rng.normal(size=n)) for _ in range(2))
    assert (a ^ b)(v[0], v[1]) == pytest.approx(a(v[0]) * b(v[1]) - a(v[1]) * b(v[0]))
    dx = AlternatingForm.coordinate(ga, 2, 0)
    assert dx[2, 0] == 1.0 and dx[0, 2] == -1.0 and dx(np.eye(n)[2], np.eye(n)[0]) == 1.0
    near(2.0 * a - b / 4.0 + -a, AlternatingForm.linear(ga, a.components.to_vector(n) - 0.25 * b.components.to_vector(n)))
    near(AlternatingForm.from_components(ga, 2, {(2, 0): 3.0}), 3.0 * dx)


@pytest.mark.parametrize("name", ALGEBRAS)
def test_pullback(name, rng):
    ga, small = ALGEBRAS[name], GeometricAlgebra.euclidean(2)
    a, v = rng.normal(size=(ga.dimension, 2)), rng.normal(size=(2, 2))
    w = AlternatingForm(ga.random_k_vector(rng, 2))
    assert w.pullback(a, small)(*v) == pytest.approx(w(*(v @ a.T)))
    f = Outermorphism.from_matrix(EuclideanQuadraticSpace.euclidean(2), a, EuclideanQuadraticSpace.euclidean(ga.dimension))
    near(w.pullback(f), w.pullback(a, small))
    one = AlternatingForm.linear(ga, rng.normal(size=ga.dimension))
    near(one.wedge(one.pullback(np.eye(ga.dimension), ga) * 2.0), AlternatingForm(ga.zero(), 2))
    with pytest.raises(ValueError):
        w.pullback(a)
    with pytest.raises(ValueError):
        w.pullback(a.T, small)


@pytest.mark.parametrize("name", REGULAR)
def test_metric(name, rng):
    ga = ALGEBRAS[name]
    n, volume = ga.dimension, AlternatingForm.volume(ga)
    assert abs(volume.inner_product(volume)) == pytest.approx(1.0)
    for k in range(n + 1):
        a, b = AlternatingForm(ga.random_k_vector(rng, k), k), AlternatingForm(ga.random_k_vector(rng, k), k)
        near(a ^ b.hodge_dual(), volume * a.inner_product(b))
        assert a.inner_product(b) == pytest.approx(b.inner_product(a))
        near(AlternatingForm.from_multivector(a.to_multivector(), k), a)
        sign = np.sign(np.linalg.det(ga.metric_matrix())) * (-1.0) ** (k * (n - k))
        near(a.hodge_dual().hodge_dual(), a * float(sign))
    x, y, u, v = (ga.random_vector(rng) for _ in range(4))
    assert AlternatingForm.from_multivector(x)(u) == pytest.approx(x.sp(u))
    assert AlternatingForm.from_multivector(x ^ y)(u, v) == pytest.approx(x.sp(u) * y.sp(v) - x.sp(v) * y.sp(u))
    space = EuclideanQuadraticSpace.euclidean(n)
    form = BilinearForm.from_matrix(space, rng.normal(size=(n, n)))
    skew = AlternatingForm.from_bilinear(form)
    np.testing.assert_allclose(skew.to_bilinear(space).matrix, form.skew_part().matrix, atol=1e-15)
    assert skew(np.eye(n)[0], np.eye(n)[1]) == pytest.approx(form.skew_part().matrix[0, 1])


def test_degenerate_metric():
    ga = ALGEBRAS["degenerate"]
    w = AlternatingForm.linear(ga, [1, 2, 3])
    for f in (w.to_multivector, w.hodge_dual, DifferentialForm.constant(w).codifferential):
        with pytest.raises(ValueError):
            f()


@pytest.mark.parametrize("name", ALGEBRAS)
@pytest.mark.parametrize("k", [0, 1, 2])
def test_stokes(name, k, rng):
    ga = ALGEBRAS[name]
    w = draw(ga, k, rng)
    f = draw_map(ga, rng, k + 1)
    corners = [ga.random_vector(rng) for _ in range(k + 2)]
    order = 12 if k < 2 else 7
    for d in (IntegrationDomain.from_parametrization(f, [(0, 1)] * (k + 1)), IntegrationDomain.simplex(corners),
              IntegrationDomain.from_parametrization(f, [(0, 1)] * (k + 1), simplex=True)):
        left, right = w.exterior_derivative().integrate(d, order=order), w.integrate(d.boundary(), order=14)
        assert abs(right) > 1e-3 and left == pytest.approx(right, rel=1e-7)
        assert w.exterior_derivative().integrate(-d, order=order) == pytest.approx(-left, rel=1e-13)


@pytest.mark.parametrize("name", ALGEBRAS)
def test_exterior_derivative(name, rng):
    ga = ALGEBRAS[name]
    n, x = ga.dimension, ga.random_vector(rng)
    for k in range(n + 1):
        w, z = draw(ga, k, rng), draw(ga, 1, rng)
        d = w.exterior_derivative()
        near(d.exterior_derivative()(x), ga.zero())
        if k < n:
            near((w ^ z).exterior_derivative()(x), ((d ^ z) + (w ^ z.exterior_derivative()) * (-1.0) ** k)(x))
            assert d.is_closed([x]) and not w.is_closed([x])
            # ω and the potential of dω differ by a closed form.
            center = ga.random_vector(rng)
            near(d.potential(center).exterior_derivative()(x), d(x))
            assert (w - d.potential(center)).is_closed([x], 1e-9)
        if k > 0:
            # Cartan's formula for the derivative along a constant field
            v = ga.random_vector(rng)
            lie = w.interior(v).exterior_derivative()(x).components + d.interior(v)(x).components if k < n else w.interior(v).exterior_derivative()(x)
            near(lie, gc.differential(w.components, x, v))


@pytest.mark.parametrize("name", ALGEBRAS)
def test_pullback_along_a_map(name, rng):
    ga, plane = ALGEBRAS[name], GeometricAlgebra.euclidean(2)
    f, y = draw_map(ga, rng, 2), plane.random_vector(rng)
    square = IntegrationDomain.box(plane.zero(), plane.vectors(np.eye(2)))
    image = IntegrationDomain.from_parametrization(f, [(0, 1)] * 2)
    for k in (0, 1, 2):
        w = draw(ga, k, rng)
        p = w.pullback(lambda y: f(y[0], y[1]), plane)
        if k < 2:
            near(p.exterior_derivative()(y), w.exterior_derivative().pullback(lambda y: f(y[0], y[1]), plane)(y))
        else:
            assert p.integrate(square) == pytest.approx(w.integrate(image))
    with pytest.raises(ValueError):
        draw(ga, 3, rng).pullback(lambda y: f(y[0], y[1]), plane)


@pytest.mark.parametrize("name", REGULAR)
def test_codifferential_and_laplacian(name, rng):
    ga = ALGEBRAS[name]
    n, x = ga.dimension, ga.random_vector(rng)
    s = float(np.sign(np.linalg.det(ga.metric_matrix())))
    for k in range(n + 1):
        w = draw(ga, k, rng)
        near(w.laplacian()(x), gc.laplacian(w.components, x))
        near(DifferentialForm.from_field(ga, k, w.to_field())(x), w(x))
        if k > 0:
            near(w.codifferential()(x), (w.hodge_dual().exterior_derivative().hodge_dual() * (s * (-1.0) ** (n * (k + 1) + 1)))(x))
    a = ga.random_multivector(rng)
    field = lambda y: (y * a * y).grade(1)  # noqa: E731
    near(DifferentialForm.from_field(ga, 1, field).codifferential()(x), -gc.divergence(field, x))
    near(DifferentialForm.from_field(ga, 1, field).exterior_derivative()(x), AlternatingForm.from_multivector(gc.curl(field, x), 2))
    near(DifferentialForm.flux(ga, field).exterior_derivative()(x), AlternatingForm.volume(ga) * gc.divergence(field, x).scalar_part)


def test_fields_in_space():
    ga = GeometricAlgebra.euclidean(3)
    e1, e2, e3 = ga.vectors(np.eye(3))
    # The flux of x through a sphere is three times the volume, and the normal points out.
    sphere = IntegrationDomain.from_parametrization(
        lambda t, p: 2 * (sin(t) * (cos(p) * e1 + sin(p) * e2) + cos(t) * e3), [(0, math.pi), (0, 2 * math.pi)], periodic=[False, True])
    assert DifferentialForm.flux(ga, lambda x: x).integrate(sphere, order=12) == pytest.approx(32 * math.pi, rel=1e-12)
    # The work in a conservative field is the difference of the potential.
    field = lambda x: -x / (x * x).scalar_part ** 1.5  # noqa: E731
    path = IntegrationDomain.curve(lambda t: (1 + t) * (cos(t) * e1 + sin(t) * e2) + t * t * e3, 0, 3)
    work = DifferentialForm.from_field(ga, 1, field)
    end = 1 / math.sqrt(16 + 81)
    assert work.integrate(path, order=40) == pytest.approx(end - 1, rel=1e-11)
    r = work.integrate_adaptive(path)
    assert r.converged and r.value == pytest.approx(end - 1, rel=1e-10)
    potential = work.potential(e1, order=40)
    assert potential(e2 + e1).components.scalar_part == pytest.approx(1 / math.sqrt(2) - 1, rel=1e-12)
    # The angle form is closed, but it has no potential around the axis.
    angle = DifferentialForm.from_components(ga, 1, {0: lambda x: -x[1] / (x[0] ** 2 + x[1] ** 2), 1: lambda x: x[0] / (x[0] ** 2 + x[1] ** 2)})
    ring = IntegrationDomain.curve(lambda t: cos(t) * e1 + sin(t) * e2, 0, 2 * math.pi, periodic=True)
    assert angle.is_closed([e1 + e2, e2]) and angle.integrate(ring) == pytest.approx(2 * math.pi)
    # A function at the end points of a curve
    height = DifferentialForm.function(ga, lambda x: x[2])
    assert height.integrate(path.boundary()) == pytest.approx(9.0) == pytest.approx(height.exterior_derivative().integrate(path))


def test_electrodynamics():
    # Faraday's law is dF = 0 for the field strength of a plane wave, and the source-free Maxwell equations are δF = 0.
    ga = ALGEBRAS["spacetime"]
    potential = DifferentialForm.from_components(ga, 1, {1: lambda x: sin(2 * (x[3] - x[0])), 2: lambda x: cos(2 * (x[3] - x[0]))})
    f = potential.exterior_derivative()
    x = ga.vector(0.3, 1.0, -2.0, 0.7)
    assert f.is_closed([x]) and f.codifferential()(x).components.enorm() < 1e-14 < f(x).components.enorm()
    # The electromotive force of a moving loop: the flux through the ends of its path in time, and through the tube between them.
    tube = IntegrationDomain.box(x, [ga.vector(1, 0.2, 0, 0.1), ga.vector(0, 1, 0, 1), ga.vector(0, 0, 1, 0.5)])
    assert abs(f.integrate(tube.boundary(), order=10)) < 1e-12


def test_errors():
    ga = GeometricAlgebra.euclidean(3)
    w = AlternatingForm.linear(ga, [1, 2, 3])
    z = DifferentialForm.coordinate(ga, 0, 1)
    disk = IntegrationDomain.box(ga.zero(), ga.vectors(np.eye(3))[:1])
    for f in (lambda: AlternatingForm(ga.scalar(1.0) + ga.vector(1, 2, 3)), lambda: w([1, 0, 0], [0, 1, 0]), lambda: w + (w ^ w),
              lambda: AlternatingForm.from_components(ga, 2, {(1, 1): 1.0}), lambda: DifferentialForm(ga, 4, lambda x: x),
              lambda: DifferentialForm(GeometricAlgebra.euclidean(), 1, lambda x: x), lambda: z.integrate(disk), lambda: z + z.interior(ga.vector(1, 0, 0)),
              lambda: DifferentialForm.function(ga, lambda x: x[0]).potential()):
        with pytest.raises(ValueError):
            f()
    assert "degree=2" in repr(z) and "degree=1" in repr(w)
    assert (z ^ z)(ga.zero()).components.is_zero
