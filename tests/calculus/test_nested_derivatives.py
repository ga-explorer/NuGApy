"""Derivatives of functions that contain derivatives."""

import numpy as np
import pytest

from nuga import calculus as gc
from nuga.algebra import GeometricAlgebra
from nuga.calculus import MultivectorJet, ScalarJet, Truncation

ALGEBRAS = [GeometricAlgebra.euclidean(3), GeometricAlgebra.from_metric([[1, 0.3, 0], [0.3, -1, 0.2], [0, 0.2, 2]])]


def near(a, b, tolerance=1e-12):
    assert (a - b).enorm() <= tolerance * (1.0 + b.enorm())


@pytest.fixture(params=ALGEBRAS, ids=["euclidean", "general"])
def case(request):
    ga, rng = request.param, np.random.default_rng(1)
    a, b, x = ga.random_multivector(rng), ga.random_multivector(rng), ga.random_vector(rng)
    return ga, a, b, x, lambda y: a * y * b * y * y + gc.sin((y * y).scalar_part) * b


def test_second_derivatives(case):
    ga, a, b, x, f = case
    near(gc.curl(lambda y: gc.curl(f, y), x), ga.zero())
    near(gc.divergence(lambda y: gc.divergence(f, y), x), ga.zero())
    near(gc.vector_derivative(lambda y: gc.vector_derivative(f, y), x), gc.laplacian(f, x))
    near(gc.differential(lambda y: gc.differential(f, y, a), x, b), gc.second_differential(f, x, a, b))
    near(gc.differential(lambda y: gc.differential(lambda z: gc.differential(f, z, a), y, a), x, a), gc.higher_differential(f, x, a, 3), 1e-11)
    near(gc.divergence(lambda y: gc.gradient(lambda z: (z * z).scalar_part ** 2, y), x), ga.scalar(gc.laplacian(lambda z: (z * z).scalar_part ** 2, x)))
    # The Laplacian of the Laplacian from first and second derivatives
    near(gc.laplacian(lambda y: gc.laplacian(f, y), x),
         gc.vector_derivative(lambda y: gc.vector_derivative(lambda z: gc.laplacian(f, z), y), x), 1e-10)


def test_the_variable_of_the_outer_derivative_in_the_inner_function(case):
    ga, a, b, x, _ = case
    # d/dy of the derivative along b of z ↦ y z y, at the fixed point a. The two derivatives must not mix.
    near(gc.differential(lambda y: gc.differential(lambda z: y * z * y, a, b), x, a), a * b * x + x * b * a)
    near(gc.differential(lambda y: gc.gradient(lambda z: (y * z).scalar_part, ga.vector(1, 2, 3)), x, x), x)
    near(gc.differential(lambda y: gc.differential(lambda z: z * z, x, y), x, a), a * x + x * a)
    near(gc.differential(lambda y: gc.adjoint(lambda z: z * y, a, b), x, b), gc.adjoint(lambda z: z * b, a, b))
    r = gc.differential(lambda y: gc.simplicial_derivative(lambda u, v: (u ^ v) * y, [ga.vector(1, 0, 0), x]), x, b)
    near(r, gc.simplicial_derivative(lambda u, v: (u ^ v) * b, [ga.vector(1, 0, 0), x]))


def test_values_without_outer_derivatives_stay_plain(case):
    ga, a, b, x, f = case
    seen = []

    def g(y):
        seen.append(gc.differential(f, x, a))
        return y

    near(gc.differential(g, x, b), b)
    near(seen[0], gc.differential(f, x, a))
    assert not isinstance(seen[0], MultivectorJet)
    # An exception in the function leaves no trace.
    with pytest.raises(ZeroDivisionError):
        gc.differential(lambda y: 1 // 0, x, a)
    assert not isinstance(gc.differential(f, x, a), MultivectorJet)


def test_series_of_series():
    outer, inner = Truncation.taylor(2), Truncation.directions(3)
    t = Truncation.product(outer, inner)
    assert (t.size, t.order, t.outer, t.inner) == (12, 3, outer, inner)
    assert outer.stride_in(t) == 4 and inner.stride_in(t) == 0 and t.stride_in(t) == 1
    assert Truncation.product(outer, inner) is t
    x = ScalarJet(outer, [0.3, 1.0, 0.0])
    y = ScalarJet(t, [0.5, 1.0, 2.0, 0.0] + [0.0] * 8)
    z = gc.exp(x * y)
    # ∂/∂t_1 of exp(x y) is x exp(x y), and its first derivative by the outer variable at x = 0.3 is (1 + x y) exp(x y).
    d = z.inner_derivative(1)
    np.testing.assert_allclose([d.value, d.derivative(1)], [0.3 * np.exp(0.15), 1.15 * np.exp(0.15)], rtol=1e-14)
    np.testing.assert_allclose((x + y).coefficients, (y + x).coefficients)
    np.testing.assert_allclose((y / x * x).coefficients, y.coefficients, atol=1e-15)
    with pytest.raises(ValueError):
        ScalarJet(inner, [1.0, 0, 0, 0]) * x
    with pytest.raises(TypeError):
        gc.jacobian(lambda y: y, MultivectorJet.variable(ALGEBRAS[0].vector(1, 2, 3), ALGEBRAS[0].vector(1, 0, 0)))
