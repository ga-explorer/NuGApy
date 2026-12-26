"""Derivatives of functions of vectors, bivectors, blades and similitudes of the quadratic spaces.

The functions given to these operators receive tangents (:class:`VectorTangent`, :class:`BivectorTangent`,
:class:`SubspaceTangent`, :class:`SimilitudeTangent`), which have the methods of the library objects. The derivatives
are exact up to rounding. The cost is polynomial in the dimension.

A variable is one of the objects of the library, or a tuple of them. A vector variable is a NumPy array, and it needs
the argument ``space``. The rates of the variables are arrays for vectors, bivectors or coefficient matrices for
bivectors, :class:`QuadraticSubspaceRate` for blades and :class:`QuadraticSimilitudeRate` for similitudes.
"""

from __future__ import annotations

import math
import numbers
from typing import Callable, NamedTuple, Sequence

import numpy as np

from ...kernels import utils as U
from ...similitudes.grassmann import GrassmannSimilitude
from ...subspaces.grassmann import GrassmannSubspace
from ..scalar_jet import ScalarJet
from .rates import QuadraticSimilitudeRate, QuadraticSubspaceRate, skew_from_coordinates
from .tangents import BivectorTangent, SimilitudeTangent, SubspaceTangent, VectorTangent

_TANGENTS = (VectorTangent, BivectorTangent, SubspaceTangent, SimilitudeTangent)


def _is_sequence(x) -> bool:
    return isinstance(x, (tuple, list))


def _is_bivector(x) -> bool:
    return hasattr(x, "coefficients_matrix")


def _coefficients(x) -> np.ndarray:
    return U.as_matrix(getattr(x, "coefficients_matrix", x))


def tangent(x, rates: Sequence, space=None):
    """The tangent of an object with its rates along several directions."""
    if isinstance(x, GrassmannSubspace):
        for r in rates:
            if r.subspace is not x:
                raise ValueError("the rate belongs to a different blade")
        return SubspaceTangent.from_rates(x, rates)
    if isinstance(x, GrassmannSimilitude):
        for r in rates:
            if r.similitude is not x:
                raise ValueError("the rate belongs to a different similitude")
        return SimilitudeTangent.from_rates(x, rates)
    if _is_bivector(x):
        return BivectorTangent(x, np.stack([_coefficients(r) for r in rates]))
    if space is None:
        raise ValueError("a vector variable needs the argument space")
    return VectorTangent(space, x, np.stack([U.as_vector(r, space.dimensions) for r in rates]))


def constant(x, like):
    """A constant object as a tangent, for calling a method on it with a tangent as the argument. ``like`` is any
    tangent of the same calculation."""
    n = like.space.dimensions
    if isinstance(x, GrassmannSubspace):
        return SubspaceTangent(x, np.zeros(like.count), np.zeros((like.count,) + x.basis_matrix.shape))
    if isinstance(x, GrassmannSimilitude):
        return SimilitudeTangent(x, np.zeros(like.count), np.zeros((like.count, n, n)))
    if _is_bivector(x):
        return BivectorTangent(x, np.zeros((like.count, n, n)))
    return VectorTangent(like.space, x, np.zeros((like.count, n)))


def _evaluate(f: Callable, x, rates: Sequence, space):
    """f on the tangents of x, where each element of rates holds the rates for one direction."""
    if _is_sequence(x):
        if any(not _is_sequence(r) or len(r) != len(x) for r in rates):
            raise ValueError("each variable needs a rate")
        if space is None:  # a blade, bivector or similitude among the variables gives the space of the vectors
            space = next((v.base_space for v in x if hasattr(v, "base_space")), None)
        return f(*(tangent(v, [r[i] for r in rates], space) for i, v in enumerate(x)))
    return f(tangent(x, rates, space))


def _derivative_of(result, k: int):
    if isinstance(result, (ScalarJet, *_TANGENTS)):
        return result.derivative(k)
    if _is_sequence(result):
        return type(result)(_derivative_of(r, k) for r in result)
    if isinstance(result, numbers.Real):
        return 0.0
    if isinstance(result, np.ndarray):
        return np.zeros_like(result)
    if isinstance(result, GrassmannSubspace):
        return QuadraticSubspaceRate(result)
    if isinstance(result, GrassmannSimilitude):
        return QuadraticSimilitudeRate(result)
    if _is_bivector(result):
        return result.base_space.bivector(np.zeros_like(result.coefficients_matrix))
    raise TypeError(f"the function returned {type(result).__name__}, which has no derivative")


def _value_of(result):
    if isinstance(result, (ScalarJet, *_TANGENTS)):
        return result.value
    return type(result)(_value_of(r) for r in result) if _is_sequence(result) else result


def value_and_differential(f: Callable, x, rate, *, space=None) -> tuple:
    """The value of f at x, and its derivative along a rate of x."""
    result = _evaluate(f, x, [rate], space)
    return _value_of(result), _derivative_of(result, 1)


def differential(f: Callable, x, rate, *, space=None):
    """The derivative of f at x along a rate of x.

    The result is a number, an array, a bivector, a :class:`QuadraticSubspaceRate` or a
    :class:`QuadraticSimilitudeRate`, according to what f returns.
    """
    return value_and_differential(f, x, rate, space=space)[1]


# ----------------------------------------------------------------------------------------- coordinates of the rates


def rate_coordinates(rate) -> np.ndarray:
    """The independent numbers of a rate: the components of a vector, the coefficients of ``e_i ∧ e_j`` with i < j of a
    bivector, or the coordinates of the rate of a blade or a similitude."""
    if isinstance(rate, (QuadraticSubspaceRate, QuadraticSimilitudeRate)):
        return rate.coordinates()
    if _is_sequence(rate):
        return np.concatenate([rate_coordinates(r) for r in rate])
    if isinstance(rate, numbers.Real):
        return np.array([float(rate)])
    if _is_bivector(rate):
        c = rate.coefficients_matrix
        return np.array(c[np.triu_indices(c.shape[0], 1)])
    return U.as_vector(rate)


def rate_dimension(x) -> int:
    """The number of independent coordinates of the rates of an object."""
    if _is_sequence(x):
        return sum(rate_dimension(v) for v in x)
    if isinstance(x, GrassmannSubspace):
        k = x.subspace_dimensions
        return k * (x.space_dimensions - k) + 1
    if isinstance(x, GrassmannSimilitude):
        return x.space_dimensions * (x.space_dimensions - 1) // 2 + 1
    if _is_bivector(x):
        return x.dimensions * (x.dimensions - 1) // 2
    return U.as_vector(x).shape[0]


def rate_from_coordinates(x, coordinates):
    """The inverse of :func:`rate_coordinates` at the object x."""
    c = np.asarray(coordinates, dtype=np.float64)
    if _is_sequence(x):
        ends = np.cumsum([rate_dimension(v) for v in x])
        return tuple(rate_from_coordinates(v, part) for v, part in zip(x, np.split(c, ends[:-1])))
    if isinstance(x, GrassmannSubspace):
        return QuadraticSubspaceRate.from_coordinates(x, c)
    if isinstance(x, GrassmannSimilitude):
        return QuadraticSimilitudeRate.from_coordinates(x, c)
    if _is_bivector(x):
        return x.base_space.bivector(skew_from_coordinates(c, x.dimensions))
    return c.copy()


def _along_all(f: Callable, x, space):
    p = rate_dimension(x)
    if p == 0:
        raise ValueError("the variable has no directions")
    return _evaluate(f, x, [rate_from_coordinates(x, row) for row in np.eye(p)], space), p


def jacobian(f: Callable, x, *, space=None) -> np.ndarray:
    """The matrix of the differential. Column j has the :func:`rate_coordinates` of the derivative along the rate whose
    coordinate j is 1 and whose other coordinates are 0."""
    result, p = _along_all(f, x, space)
    return np.stack([rate_coordinates(_derivative_of(result, j + 1)) for j in range(p)], axis=1)


# ------------------------------------------------------------------------------------------------ vector operators


def _inverse_metric(space, pairing: str) -> np.ndarray:
    if pairing == "euclidean":
        return np.eye(space.dimensions)
    if pairing != "metric":
        raise ValueError("pairing must be 'metric' or 'euclidean'")
    if getattr(space, "is_degenerate", False):
        raise ValueError("a degenerate metric has no reciprocal vectors. Use differential() or jacobian(), or pass "
                         "pairing='euclidean'.")
    return np.asarray(space.get_metric_matrix_inverse(), dtype=np.float64)


def gradient(f: Callable, x, *, space=None, pairing: str = "metric"):
    """The gradient of a function with real values.

    For a vector it is the vector derivative ``∂φ``, and for a bivector the derivative ``∂φ`` by a bivector as in
    :func:`nuga.calculus.derivative`. Both use the reciprocal vectors of the metric, or those of the Euclidean metric
    with ``pairing='euclidean'``.

    For a blade or a similitude it is the rate G for which the derivative along every rate A is ``G.inner_product(A)``.
    This inner product is Euclidean, so G is the direction of steepest ascent for each metric.
    """
    result, p = _along_all(f, x, space)
    if not isinstance(result, (ScalarJet, numbers.Real)):
        raise TypeError("the gradient needs a function with real values")
    c = np.array(result.coefficients[1:]) if isinstance(result, ScalarJet) else np.zeros(p)

    def one(v, part):
        if isinstance(v, (GrassmannSubspace, GrassmannSimilitude)):
            return rate_from_coordinates(v, part)
        if _is_bivector(v):
            inverse = _inverse_metric(v.base_space, pairing)
            # The reciprocal blade of e_i ∧ e_j is e^j ∧ e^i.
            return v.base_space.bivector(-(inverse @ skew_from_coordinates(part, v.dimensions) @ inverse.T))
        return _inverse_metric(space, pairing) @ part

    if _is_sequence(x):
        ends = np.cumsum([rate_dimension(v) for v in x])
        return tuple(one(v, part) for v, part in zip(x, np.split(c, ends[:-1])))
    return one(x, c)


def _vector_field(f: Callable, x, space) -> np.ndarray:
    v = U.as_vector(x, space.dimensions)
    result, _ = _along_all(f, v, space)
    if isinstance(result, VectorTangent):
        return result.rates.T
    if isinstance(result, np.ndarray):
        return np.zeros((v.size, v.size))
    raise TypeError("the function must return a vector")


def divergence(f: Callable, x, *, space) -> float:
    """``∂·F`` of a vector field."""
    return float(np.trace(_vector_field(f, x, space)))


def curl(f: Callable, x, *, space, pairing: str = "metric"):
    """``∂∧F`` of a vector field, as a bivector."""
    a = _inverse_metric(space, pairing) @ _vector_field(f, x, space).T
    return space.bivector(a - a.T)


# ----------------------------------------------------------------------------------------- differences along curves


class DifferenceResult(NamedTuple):
    """A derivative from differences, with an estimate of its absolute error."""

    value: object
    error: float


def _extrapolate(g: Callable[[float], np.ndarray], step: float, levels: int = 8) -> tuple[np.ndarray, float]:
    """The derivative of g at zero by central differences and Ridders' extrapolation."""
    ratio, square = 1.6, 1.6 * 1.6
    best, best_error = None, math.inf
    previous: list[np.ndarray] = []
    h = step
    for i in range(levels):
        row = [(g(h) - g(-h)) / (2.0 * h)]
        factor = square
        for j in range(i):
            row.append((row[j] * factor - previous[j]) / (factor - 1.0))
            error = max(float(np.max(np.abs(row[j + 1] - row[j]), initial=0.0)),
                        float(np.max(np.abs(row[j + 1] - previous[j]), initial=0.0)))
            factor *= square
            if error <= best_error:
                best, best_error = row[j + 1], error
        if i and float(np.max(np.abs(row[-1] - previous[-1]), initial=0.0)) >= 2.0 * best_error:
            break
        previous = row
        h /= ratio
    return best, best_error


def _move(x, rate, t: float):
    """The point after the time t on the standard curve through x with a given rate."""
    if _is_sequence(x):
        return type(x)(_move(v, r, t) for v, r in zip(x, rate))
    if isinstance(x, (GrassmannSubspace, GrassmannSimilitude)):
        return rate.move(t)
    if _is_bivector(x):
        return x.base_space.bivector(x.coefficients_matrix + t * _coefficients(rate))
    return U.as_vector(x) + t * U.as_vector(rate)


def _velocity(x, rate, y, t: float):
    """The rate of the standard curve at the point y, which it reaches after the time t."""
    if _is_sequence(x):
        return type(x)(_velocity(v, r, w, t) for v, r, w in zip(x, rate, y))
    if isinstance(x, GrassmannSubspace):
        n = rate.basis_rate
        if not n.size:
            return QuadraticSubspaceRate(y, rate.relative_weight_rate)
        u, s, vt = np.linalg.svd(n, full_matrices=False)
        turned = x.basis_matrix @ vt.T * np.cos(s * t) + u * np.sin(s * t)
        speed = -(x.basis_matrix @ vt.T) * (s * np.sin(s * t)) + u * (s * np.cos(s * t))
        q = y.basis_matrix  # the same span as the columns of turned
        return QuadraticSubspaceRate(y, rate.relative_weight_rate, speed @ (turned.T @ q))
    if isinstance(x, GrassmannSimilitude):
        return QuadraticSimilitudeRate(y, rate.relative_scale_rate, rate.bivector_rate)
    return rate


def _step_for(x, rate) -> float:
    """A step along the curve that changes the variable by a moderate part of its size."""
    if _is_sequence(x):
        return min(_step_for(v, r) for v, r in zip(x, rate))
    if isinstance(rate, (QuadraticSubspaceRate, QuadraticSimilitudeRate)):
        size, speed = 1.0, rate.norm()
    elif _is_bivector(x):
        size, speed = max(1.0, float(np.max(np.abs(x.coefficients_matrix)))), float(np.max(np.abs(_coefficients(rate))))
    else:
        size, speed = float(np.max(np.abs(x))) or 1.0, float(np.max(np.abs(rate)))
    return 0.1 * size / speed if speed > 0.0 else math.inf


def second_differential(f: Callable, x, a, b=None, *, space=None, step: float | None = None) -> DifferenceResult:
    """The second derivative of f along the curve through x with the rate a, or for two rates the symmetric second
    derivative in a and b.

    The curve is a straight line for vectors and bivectors, a uniform turn with an exponential weight for blades, and
    ``exp(t(σ + W M)) S`` for similitudes. The function must return a number, a vector or a bivector.

    The first derivatives are exact, and the second one comes from differences of them. ``error`` estimates its
    absolute error. ``step`` is the largest distance along the curve.
    """
    if b is not None:
        plus = tuple(p + q for p, q in zip(a, b)) if _is_sequence(x) else a + b
        minus = tuple(p - q for p, q in zip(a, b)) if _is_sequence(x) else a - b
        p = second_differential(f, x, plus, space=space, step=step)
        q = second_differential(f, x, minus, space=space, step=step)
        return DifferenceResult((p.value - q.value) * 0.25, 0.25 * (p.error + q.error))
    h = _step_for(x, a) if step is None else step
    if h == math.inf:
        zero = differential(f, x, a, space=space)
        return DifferenceResult(zero * 0.0, 0.0)
    shape = {}

    def first(t: float) -> np.ndarray:
        y = _move(x, a, t)
        d = differential(f, y, _velocity(x, a, y, t), space=space)
        if isinstance(d, (QuadraticSubspaceRate, QuadraticSimilitudeRate)) or _is_sequence(d):
            raise TypeError("second_differential needs a function that returns a number, a vector or a bivector")
        if _is_bivector(d):
            shape["space"] = d.base_space
            return d.coefficients_matrix
        return np.asarray(d, dtype=np.float64)

    value, error = _extrapolate(first, h)
    if "space" in shape:
        return DifferenceResult(shape["space"].bivector(value), error)
    return DifferenceResult(float(value) if value.ndim == 0 else value, error)


def _chart(start, value) -> np.ndarray:
    """Coordinates of an object near ``start`` whose derivative at ``start`` gives the rate."""
    if isinstance(start, GrassmannSubspace):
        q0, q = start.basis_matrix, value.basis_matrix
        if q.shape != q0.shape or start.weight == 0.0:
            raise ValueError("the grade of the result changes near the point, so it has no derivative")
        k = q0.T @ q
        ratio = value.weight * (float(np.linalg.det(k)) if k.size else 1.0) / start.weight
        graph = np.linalg.solve(k.T, q.T).T - q0 if k.size else q0
        return np.concatenate([[ratio - 1.0], graph.ravel()])
    if isinstance(start, GrassmannSimilitude):
        r = value.get_isometry_matrix() @ start.get_inverse().get_isometry_matrix()
        return np.concatenate([[value.scaling_factor / start.scaling_factor - 1.0], (r - np.eye(r.shape[0])).ravel()])
    if _is_bivector(start):
        return value.coefficients_matrix
    return np.asarray(value, dtype=np.float64)


def _from_chart(start, d: np.ndarray):
    if isinstance(start, GrassmannSubspace):
        return QuadraticSubspaceRate(start, d[0], d[1:].reshape(start.basis_matrix.shape))
    if isinstance(start, GrassmannSimilitude):
        n = start.space_dimensions
        # Solve W M = H for a skew-symmetric W. In the eigenvectors of M each entry has two equations.
        lam, v = np.linalg.eigh(start.base_space.get_metric_matrix())
        h = v.T @ d[1:].reshape(n, n) @ v
        weight = np.add.outer(lam * lam, lam * lam)
        w = np.where(weight > 0.0, (h * lam - (h * lam).T) / np.where(weight > 0.0, weight, 1.0), 0.0)
        return QuadraticSimilitudeRate(start, d[0], v @ w @ v.T)
    if _is_bivector(start):
        return start.base_space.bivector(0.5 * (d - d.T))
    return float(d) if d.ndim == 0 else d


def finite_difference(f: Callable, x, rate, *, step: float | None = None) -> DifferenceResult:
    """The derivative of an ordinary function by finite differences, with an error estimate.

    Use it for a function that cannot work on tangents. f receives and returns the objects of the library, arrays or
    numbers. The result is less accurate than :func:`differential`, about 9 to 11 digits for a smooth function, and it
    is wrong without a warning if f is not smooth between the points.
    """
    start = f(*x) if _is_sequence(x) else f(x)
    h = _step_for(x, rate) if step is None else step
    if h == math.inf:
        h = 1.0

    def g(t: float) -> np.ndarray:
        y = _move(x, rate, t)
        return _chart(start, f(*y) if _is_sequence(x) else f(y))

    d, error = _extrapolate(g, h)
    return DifferenceResult(_from_chart(start, d), error)


__all__ = ["DifferenceResult", "constant", "curl", "differential", "divergence", "finite_difference", "gradient", "jacobian",
           "rate_coordinates", "rate_dimension", "rate_from_coordinates", "second_differential", "tangent",
           "value_and_differential"]
