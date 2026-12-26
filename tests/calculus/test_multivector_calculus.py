"""The derivatives of multivector functions against the tables of Hestenes and Sobczyk (chapter 2), the matrix form of
the products, the complex and bicomplex steps, and high-precision scalar derivatives."""

import math
from math import comb

import mpmath
import numpy as np
import pytest
import scipy.linalg as sla

from nuga import calculus as gc
from nuga.algebra import GeometricAlgebra, Outermorphism, Rotor, Versor

TOL = 1e-12


def _sylvester(n):
    a = np.random.default_rng(100 + n).normal(size=(n, n))
    q, _ = np.linalg.qr(a)
    return GeometricAlgebra.from_metric(q @ np.diag([1.5, -0.7, 2.0, 1.1, -0.9][:n]) @ q.T)


ALGEBRAS = {
    "euclidean3": (GeometricAlgebra.euclidean(3), 3),
    "euclidean4": (GeometricAlgebra.euclidean(4), 4),
    "minkowski": (GeometricAlgebra.from_signature(3, 1), 4),
    "sylvester": (_sylvester(4), 4),
}
ALL = dict(ALGEBRAS, pga=(GeometricAlgebra.from_signature(3, 0, 1), 4))


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def close(a, b, tol=TOL):
    a = a if hasattr(a, "enorm") else (b * 0 + a)
    assert (a - b).enorm() <= tol * max(1.0, a.enorm()), (a, b)


# ---------------------------------------------------------------------------------------- the vector derivative


@pytest.mark.parametrize("name", ALGEBRAS)
def test_vector_table(name, rng):
    """Equations (2-1.32) to (2-1.41)."""
    ga, n = ALGEBRAS[name]
    x = ga.random_vector(rng)
    square = (x * x).scalar_part
    size = math.sqrt(abs(square))
    close(gc.gradient(lambda x: x * x, x), 2 * x)
    close(gc.curl(lambda x: x, x), ga.zero())
    close(gc.divergence(lambda x: x, x), ga.scalar(n))
    for k in (1, 3, -2):
        close(gc.gradient(lambda x: x.norm() ** k, x), x * (k * size ** (k - 2) * math.copysign(1, square)), 1e-10)
    close(gc.gradient(lambda x: gc.log(x.norm()), x), x / square, 1e-10)
    for r in range(n + 1):
        a = ga.random_k_vector(rng, r)
        close(gc.vector_derivative(lambda x: x.lcp(a), x) if r else ga.zero(), r * a)
        close(gc.vector_derivative(lambda x: x ^ a, x), (n - r) * a)
        close(gc.vector_derivative(lambda x: a * x, x), (-1) ** r * (n - 2 * r) * a)


@pytest.mark.parametrize("name", ALGEBRAS)
def test_vector_identities(name, rng):
    ga, n = ALGEBRAS[name]
    x = ga.random_vector(rng)
    a, b = ga.random_multivector(rng), ga.random_multivector(rng)
    f = lambda x: x * a * x * x + (x ^ b)  # noqa: E731
    full = gc.vector_derivative(f, x)
    close(full, gc.divergence(f, x) + gc.curl(f, x))
    close(gc.derivative(f, x, 1), full)
    lap = gc.laplacian(f, x)
    basis = gc.basis_and_reciprocals(ga, n, 1)
    direct = ga.zero()
    for low_i, up_i in basis:
        for low_j, up_j in basis:
            direct = direct + up_i * up_j * gc.second_differential(f, x, low_i, low_j)
    close(lap, direct, 1e-11)  # ∂∧∂ = 0, so ∂∂ is the Laplacian


# ------------------------------------------------------------------------------------ the multivector derivative


@pytest.mark.parametrize("name", ALGEBRAS)
def test_multivector_table(name, rng):
    """Equations (2-2.28) to (2-2.41)."""
    ga, n = ALGEBRAS[name]
    x, a = ga.random_multivector(rng), ga.random_multivector(rng)
    close(gc.differential(lambda x: x, x, a), a)
    close(gc.derivative(lambda x: x.sp(a), x), a)
    close(gc.derivative(lambda x: (~x).sp(a), x), ~a)
    close(gc.derivative(lambda x: x, x), ga.scalar(2 ** n))
    close(gc.derivative(lambda x: x.norm_squared(), x), 2 * ~x)
    close(gc.derivative(lambda x: gc.log(x.norm()), x), ~x / x.norm_squared(), 1e-10)
    powers = sum((x ** j * a * x ** (2 - j) for j in range(3)), ga.zero())
    close(gc.differential(lambda x: x ** 3, x, a), powers)
    for r in range(n + 1):
        ar = ga.random_k_vector(rng, r)
        for s in range(n + 1):
            xs = ga.random_k_vector(rng, s)
            close(gc.derivative(lambda x: x, xs, s), ga.scalar(comb(n, s)))
            gamma = sum((-1) ** (r * s - k) * comb(r, k) * comb(n - r, s - k) for k in range(min(r, s) + 1))
            close(gc.derivative(lambda x: ar * x, xs, s), gamma * ar)
            close(gc.derivative(lambda x: x ^ ar, xs, s), comb(n - r, s) * ar)


@pytest.mark.parametrize("name", ALGEBRAS)
def test_rules(name, rng):
    """Product rule, chain rule, adjoint, integrability, sides and subspaces."""
    ga, n = ALGEBRAS[name]
    x, a, b, c = (ga.random_multivector(rng) for _ in range(4))
    f = lambda x: x * c * x  # noqa: E731
    g = lambda x: (x + c).grade(2) * x + 1  # noqa: E731
    close(gc.differential(lambda x: f(x) * g(x), x, a), gc.differential(f, x, a) * g(x) + f(x) * gc.differential(g, x, a), 1e-11)
    close(gc.differential(lambda x: g(f(x)), x, a), gc.differential(g, f(x), gc.differential(f, x, a)), 1e-11)
    assert gc.differential(g, x, a).sp(b) == pytest.approx(gc.adjoint(g, x, b).sp(a), rel=1e-10, abs=1e-10)
    close(gc.second_differential(f, x, a, b), a * c * b + b * c * a)
    close(gc.second_differential(g, x, a, b), gc.second_differential(g, x, b, a))
    close(gc.higher_differential(f, x, a, 2), 2 * a * c * a)
    close(gc.higher_differential(f, x, a, 3), ga.zero())
    # reversing Σ a^J F_J swaps the sides
    close(gc.derivative(f, x, side="right"), ~gc.derivative(lambda y: ~f(~y), ~x), 1e-11)
    blade = ga.random_vector(rng) ^ ga.random_vector(rng)
    y = blade * blade.versor_inverse() * 1.0
    close(gc.derivative(lambda x: x, y, within=blade), ga.scalar(4.0))


def test_simplicial_derivative(rng):
    """Equations (2-3.6c), (2-3.7a) and (2-3.7b)."""
    for ga, n in ALGEBRAS.values():
        for r in (1, 2, 3):
            vs = [ga.random_vector(rng) for _ in range(r)]
            blade = ga.outer_product(vs)
            wedge = lambda *v: v[0] if len(v) == 1 else (v[0] ^ wedge(*v[1:]))  # noqa: E731, B023
            close(gc.simplicial_derivative(wedge, vs), ga.scalar(comb(n, r)))
            close(gc.simplicial_derivative(lambda *v: wedge(*v) * wedge(*v), vs), (r + 1) * blade, 1e-10)
            c = ga.random_multivector(rng)
            close(gc.simplicial_derivative(lambda *v: c * wedge(*v) * c, vs), gc.derivative(lambda x: c * x * c, blade, r), 1e-10)


# -------------------------------------------------------------------------------- functions against matrix functions


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("scale", [1e-3, 1.0, 4.0])
def test_functions_against_matrices(name, scale, rng):
    ga, n = ALL[name]
    x, a = ga.random_multivector(rng) * scale, ga.random_multivector(rng)
    mx, ma = x.left_product_matrix("gp", n), a.left_product_matrix("gp", n)
    expected = sla.expm_frechet(mx, ma, compute_expm=False)[:, 0]
    actual = gc.differential(lambda x: x.exp(), x, a).to_array(n)
    assert np.linalg.norm(actual - expected) <= 1e-12 * np.linalg.norm(expected)
    y = x + 3.0 * scale
    inv = np.linalg.inv(y.left_product_matrix("gp", n))
    actual = gc.differential(lambda x: x.inverse(), y, a).to_array(n)
    expected = -(inv @ ma @ inv)[:, 0]
    assert np.linalg.norm(actual - expected) <= 1e-11 * np.linalg.norm(expected)


@pytest.mark.parametrize("function", ["sin", "cos", "sinh", "cosh"])
def test_series(function, rng):
    ga, n = ALGEBRAS["minkowski"]
    x, a = ga.random_multivector(rng), ga.random_multivector(rng)
    f = {"sin": sla.sinm, "cos": sla.cosm, "sinh": sla.sinhm, "cosh": sla.coshm}[function]
    mx, ma = x.left_product_matrix("gp", n), a.left_product_matrix("gp", n)
    block = np.block([[mx, ma], [np.zeros_like(mx), mx]])
    expected = f(block)[: 1 << n, 1 << n]
    actual = gc.differential(lambda x: getattr(x, function)(), x, a).to_array(n)
    assert np.linalg.norm(actual - expected) <= 1e-12 * np.linalg.norm(expected)


@pytest.mark.parametrize("name", ALL)
def test_products_against_complex_step(name, rng):
    """A bilinear product of complex coefficients, evaluated with the matrices of the real products."""
    ga, n = ALL[name]
    x, y, a, b = (ga.random_multivector(rng) for _ in range(4))
    h = 1e-30
    for kind in ("gp", "op", "lcp", "rcp", "fdp", "hip", "cp", "acp"):
        table = np.stack([ga.multivector({k: 1.0}).left_product_matrix(kind, n) for k in range(1 << n)])
        zx, zy = x.to_array(n) + 1j * h * a.to_array(n), y.to_array(n) + 1j * h * b.to_array(n)
        expected = np.einsum("i,ikj,j->k", zx, table, zy).imag / h
        actual = gc.differential(lambda x, y: getattr(x, kind)(y), (x, y), (a, b)).to_array(n)
        np.testing.assert_allclose(actual, expected, atol=1e-13 * max(1, np.abs(expected).max()))


def test_scalar_functions():
    cases = {"exp": 0.7, "log": 0.7, "sqrt": 0.7, "sin": 0.7, "cos": 0.7, "tan": 0.7, "sinh": 0.7, "cosh": 0.7, "tanh": 0.7,
             "arcsin": 0.6, "arccos": 0.6, "arctan": 0.7, "arcsinh": 0.7, "arccosh": 1.7, "arctanh": 0.6}
    with mpmath.workdps(60):
        for name, x0 in cases.items():
            jet = getattr(gc, name)(gc.ScalarJet.variable(x0, order=6))
            f = getattr(mpmath, name.replace("arc", "a"))
            for k, c in enumerate(mpmath.taylor(f, mpmath.mpf(x0), 6)):
                assert jet.coefficients[k] == pytest.approx(float(c), rel=1e-12), (name, k)
        jet = gc.arctan2(gc.ScalarJet.variable(-0.3, 1.0, 4), gc.ScalarJet.variable(-0.4, 2.0, 4))
        exact = mpmath.taylor(lambda t: mpmath.atan2(mpmath.mpf(-0.3) + t, mpmath.mpf(-0.4) + 2 * t), 0, 4)
        assert jet.coefficients == pytest.approx([float(c) for c in exact], rel=1e-12)
    x = gc.ScalarJet.variable(0.0, order=3)
    assert (x ** 2).coefficients == (0.0, 0.0, 1.0, 0.0)
    assert np.sin is not None and gc.sin(x).coefficients == pytest.approx((0.0, 1.0, 0.0, -1 / 6))


def test_errors(rng):
    ga, _ = ALL["pga"]
    x = ga.random_multivector(rng)
    with pytest.raises(ValueError, match="degenerate"):
        gc.derivative(lambda x: x, x)
    close(gc.derivative(lambda x: x, x, pairing="euclidean").grade(0), ga.scalar(gc.derivative(lambda x: x, x, pairing="euclidean").scalar_part))
    zero = gc.ScalarJet.variable(0.0)
    with pytest.raises(ValueError):
        abs(zero)
    with pytest.raises(ValueError):
        gc.sqrt(zero)
    with pytest.raises(TypeError):
        math.sin(zero)
    with pytest.raises(TypeError):
        math.sin(gc.MultivectorJet.variable(x, x))
    with pytest.raises(ValueError):
        gc.differential(lambda x: x.norm(), ga.vector_term(3), ga.vector_term(0))


# ------------------------------------------------------------------------------------------------- maps


@pytest.mark.parametrize("name", ALL)
def test_maps(name, rng):
    ga, n = ALL[name]
    x, dx = ga.random_multivector(rng), ga.random_multivector(rng)
    m, dm = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    d = gc.differential(lambda x, *v: gc.outermorphism(v, x), (x, *ga.vectors(m)), (dx, *ga.vectors(dm)))
    h = 1e-5
    f = lambda t: Outermorphism(ga, m + t * dm)(x + t * dx)  # noqa: E731
    fd = (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)
    assert (d - fd).enorm() < 1e-8 * d.enorm()
    close(gc.outermorphism(ga.vectors(m), x), Outermorphism(ga, m)(x), 1e-12)
    b, db = ga.random_k_vector(rng, 2), ga.random_k_vector(rng, 2)
    d = gc.differential(lambda b, x: gc.versor_map((b * 0.5).exp(), x), (b, x), (db, dx))
    f = lambda t: Rotor.from_bivector(b + t * db)(x + t * dx)  # noqa: E731
    fd = (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)
    assert (d - fd).enorm() < 1e-8 * d.enorm()
    v = ga.random_vector(rng)
    close(gc.versor_map(v, x), Versor(v)(x))
    j = gc.jacobian(lambda x: x * x, x)
    close(ga.multivector(j_to_array(j, dx, n)), gc.differential(lambda x: x * x, x, dx))


def j_to_array(j, a, n):
    out = np.zeros(1 << n)
    y = j.matrix @ np.array([a[c] for c in j.input_blades])
    for c, v in zip(j.output_blades, y):
        out[sum(1 << i for i in c)] = v
    return out
