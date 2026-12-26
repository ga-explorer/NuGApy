"""Geodesics between the subspaces of a space with a positive definite metric, with derivatives.

The direction of a geodesic is a bivector W: the curve ``exp(tW) A exp(-tW)`` turns the blade A along the shortest path. Such a
bivector is tangent at A, which means that each of its planes has one vector in A and one vector orthogonal to A.

Each function accepts plain objects of the library and tangents. If an argument is a tangent, the result has rates. The
functions use the metric of the space. ``slerp`` and ``get_karcher_mean`` of the library use the Euclidean metric of the
coordinates, and so do their derivatives here.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla

from ..scalar_jet import ScalarJet
from .matrix_functions import exponential_rates, transpose
from .rates import QuadraticSubspaceRate

_RIGHT_ANGLE = 1e-10


# ------------------------------------------------------------------------------- formulas for orthonormal bases


class _Logarithm:
    """The matrix H with ``QᵀH = 0`` for which the rotation by ``W = H Qᵀ - Q Hᵀ`` takes span Q to span Q₂."""

    def __init__(self, q: np.ndarray, q2: np.ndarray) -> None:
        u, cosines, vt = np.linalg.svd(q.T @ q2)
        if cosines.size and cosines[-1] <= _RIGHT_ANGLE:
            raise ValueError("a principal angle is a right angle, so the shortest geodesic is not unique")
        start = q @ u
        across = q2 @ vt.T - start * cosines
        sines = np.linalg.norm(across, axis=0)
        angles = np.arctan2(sines, cosines)
        self.q, self.q2 = q, q2
        self.matrix = across * np.divide(angles, sines, out=np.ones_like(sines), where=sines > 0.0) @ u.T
        self.is_same_orientation = np.linalg.det(u) * np.linalg.det(vt) > 0.0

    @property
    def generator(self) -> np.ndarray:
        half = self.matrix @ self.q.T
        return half - half.T

    def jacobi(self, x: np.ndarray, f) -> np.ndarray:
        """The function f of the root of the curvature operator of the geodesic, for a stack of matrices x with ``Qᵀx = 0``.

        In the singular vectors of H the operator acts on the symmetric and antisymmetric parts of x. Its eigenvalues are the
        differences and the sums of the principal angles.
        """
        if x.size == 0:
            return x
        n, k = self.matrix.shape
        u, s, vt = np.linalg.svd(self.matrix)
        y = u.T @ x @ vt.T
        top = y[:, :k]
        both = 0.5 * (top + transpose(top))
        inner = both * f(s[:, None] - s) + (top - both) * f(s[:, None] + s)
        return u @ np.concatenate([inner, y[:, k:] * f(s)], axis=1) @ vt

    def pull_back(self, n2: np.ndarray) -> np.ndarray:
        """The rates of Q₂, turned back along the geodesic to Q."""
        turned = sla.expm(self.generator) @ self.q
        x = sla.expm(-self.generator) @ n2 @ (self.q2.T @ turned)
        return x - self.q @ (self.q.T @ x)

    def generator_rates(self, n1: np.ndarray, n2: np.ndarray) -> np.ndarray:
        """The rates of W when the bases have the rates n1 and n2."""
        q = self.q
        turn = n1 @ q.T
        turn = turn - transpose(turn)  # moves Q with the rates n1. The logarithm turns with it.
        rest = n2 - turn @ self.q2
        dh = self.jacobi(self.pull_back(rest - self.q2 @ (self.q2.T @ rest)), lambda x: 1.0 / np.sinc(x / math.pi))
        half = dh @ q.T + turn @ self.generator
        return half - transpose(half)


def _x_cot_x(x: np.ndarray) -> np.ndarray:
    return np.cos(x) / np.sinc(x / math.pi)


# ------------------------------------------------------------------------------------ coordinates with metric 1


class _Coordinates:
    """Coordinates ``F x`` with ``FᵀF = M``, where the metric is Euclidean."""

    def __init__(self, space) -> None:
        if not getattr(space, "is_positive_definite", True):
            raise ValueError("the geodesics between subspaces need a positive definite metric")
        self.space = space
        self.factor = None
        if not getattr(space, "is_euclidean", True):
            m = np.asarray(space.get_metric_matrix(), dtype=np.float64)
            if not np.array_equal(m, np.eye(m.shape[0])):
                self.factor = np.linalg.cholesky(m).T
                self.inverse = sla.solve_triangular(self.factor, np.eye(m.shape[0]))

    def basis(self, blade, p: int) -> tuple[np.ndarray, np.ndarray, float]:
        """An orthonormal basis, its rates, and the sign of its orientation."""
        if getattr(blade, "is_tangent", False):
            return self.image(blade.value, blade.basis_rates)
        return self.image(blade, np.zeros((p,) + blade.basis_matrix.shape))

    def image(self, value, n: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        q = value.basis_matrix
        sign = math.copysign(1.0, value.weight)
        if self.factor is None or q.shape[1] == 0:
            return q, n, sign
        q, r = np.linalg.qr(self.factor @ q)
        n = self.factor @ n @ np.linalg.inv(r)
        return q, n - q @ (q.T @ n), sign * math.copysign(1.0, float(np.prod(np.diag(r))))

    def generator(self, bivector, p: int) -> tuple[np.ndarray, np.ndarray]:
        value = getattr(bivector, "value", bivector)
        w = value.coefficients_matrix
        rates = bivector.rates if hasattr(bivector, "rates") else np.zeros((p,) + w.shape)
        return (w, rates) if self.factor is None else tuple(self.factor @ x @ self.factor.T for x in (w, rates))

    def bivector(self, w: np.ndarray, rates: np.ndarray | None):
        """The bivector with a generator, as a tangent if there are rates."""
        from .tangents import BivectorTangent

        if self.factor is not None:
            w = self.inverse @ w @ self.inverse.T
            rates = None if rates is None else self.inverse @ rates @ self.inverse.T
        value = self.space.bivector(0.5 * (w - w.T))
        return value if rates is None else BivectorTangent(value, rates)


def _begin(*items) -> tuple[_Coordinates, int | None]:
    """The coordinates, and the number of directions, which is None if no argument has rates."""
    counts = {x.count for x in items if getattr(x, "is_tangent", False)}
    if len(counts) > 1:
        raise ValueError("the operands have rates for different numbers of directions")
    first = items[0]
    space = first.space if getattr(first, "is_tangent", False) else first.base_space
    for x in items[1:]:
        if not space.is_same_metric(x.space if getattr(x, "is_tangent", False) else x.base_space):
            raise ValueError("the operands belong to spaces with different metrics")
    return _Coordinates(space), counts.pop() if counts else None


def _tangent_part(q, n, w, dw) -> tuple[np.ndarray, np.ndarray]:
    """``P W (1-P) + (1-P) W P`` for the projection P onto span Q, and its rates."""
    half = w @ q
    half = half - q @ (q.T @ half)
    part = half @ q.T
    # P' = N Qᵀ + Q Nᵀ
    p = q @ q.T
    dp = n @ q.T
    dp = dp + transpose(dp)
    rate = dw @ p + w @ dp
    rate = rate - p @ rate - dp @ (w @ p)
    return part - part.T, rate - transpose(rate)


# ----------------------------------------------------------------------------------------------------- functions


def tangent_bivector(start, change):
    """The part of a change that turns the blade ``start``, as a bivector that is tangent at ``start``.

    ``change`` is a bivector, or the :class:`QuadraticSubspaceRate` of ``start``.
    """
    if isinstance(change, QuadraticSubspaceRate):
        c = _Coordinates(change.subspace.base_space)
        q, n, _ = c.image(change.subspace, change.basis_rate[None])
        half = n[0] @ q.T
        return c.bivector(half - half.T, None)
    c, p = _begin(start, change)
    q, n, _ = c.basis(start, p or 0)
    w, dw = _tangent_part(q, n, *c.generator(change, p or 0))
    return c.bivector(w, None if p is None else dw)


def geodesic_logarithm(start, target):
    """The tangent bivector W at ``start`` for which ``exp(W)`` turns the span of ``start`` to the span of ``target``.

    The planes of W are the principal planes of the two subspaces, and their angles are the principal angles. The weights
    have no influence, but both blades need the same orientation. ``ValueError`` is raised at a right angle, where the
    shortest geodesic is not unique.
    """
    c, p = _begin(start, target)
    q, n, sign = c.basis(start, p or 0)
    q2, n2, sign2 = c.basis(target, p or 0)
    if q.shape != q2.shape:
        raise ValueError("a geodesic needs two subspaces with the same dimension")
    log = _Logarithm(q, q2)
    if q.shape[1] and log.is_same_orientation != (sign == sign2):
        raise ValueError("the blades have opposite orientations. Use the negative of one of them.")
    return c.bivector(log.generator, None if p is None else log.generator_rates(n, n2))


def _rotor(direction):
    return direction.exp() if getattr(direction, "is_tangent", False) \
        else direction.base_space.similitude_from_bivector(direction, 1.0)


def geodesic_exponential(start, direction):
    """The blade ``exp(W) A exp(-W)`` at the end of the geodesic from A = ``start``. W is the tangent part of ``direction``."""
    return _rotor(tangent_bivector(start, direction)).map_subspace(start)


def parallel_transport(start, direction, moved):
    """The tangent bivector ``moved`` after its parallel transport along the geodesic ``geodesic_exponential(start, tW)``
    from t = 0 to t = 1."""
    return _rotor(tangent_bivector(start, direction)).map_bivector(tangent_bivector(start, moved))


def sectional_curvature(start, a, b):
    """The curvature of the manifold of subspaces at ``start`` in the plane of the tangent bivectors a and b.

    The length of a tangent bivector is the root of the sum of the squared angles, so the planes in a space of dimension n
    have curvatures from 0 to 2, and the lines have the curvature 1.
    """
    c, p = _begin(start, a, b)
    q, n, _ = c.basis(start, p or 0)
    x, dx = _tangent_part(q, n, *c.generator(a, p or 0))
    y, dy = _tangent_part(q, n, *c.generator(b, p or 0))
    size = 0.5 * float(np.sum(x * x))
    size_b = 0.5 * float(np.sum(y * y))
    # The curvature does not change if a multiple of a is added to b, so the factor counts as a constant.
    factor = 0.5 * float(np.sum(x * y)) / size if size > 0.0 else 0.0
    y, dy = y - factor * x, dy - factor * dx
    size2 = 0.5 * float(np.sum(y * y))
    if size == 0.0 or size2 <= 1e-24 * size_b or size_b == 0.0:
        raise ValueError("the curvature needs two independent tangent bivectors")
    bracket = x @ y - y @ x
    top = 0.5 * float(np.sum(bracket * bracket))
    value = top / (size * size2)
    if p is None:
        return value
    change = dx @ y + x @ dy
    change = change - transpose(change)
    rates = np.sum(bracket * change, axis=(1, 2)) / (size * size2) \
        - value * (np.sum(x * dx, axis=(1, 2)) / size + np.sum(y * dy, axis=(1, 2)) / size2)
    return ScalarJet.from_rates(value, rates)


# ------------------------------------------------------------------------------- derivatives of library methods


def slerp_rates(a, b, t: float, dt: np.ndarray, value):
    """The rates of ``a.slerp(b, t)`` for two blade tangents: the relative rates of the weight and the rates of the basis."""
    zero = a.value.tolerances.zero
    sizes = [max(zero, abs(x.value.weight)) for x in (a, b)]
    rho = (1.0 - t) * a.weight_rates + t * b.weight_rates + dt * math.log(sizes[1] / sizes[0])
    if a.subspace_dimensions == 0:
        return rho, a.basis_rates
    q = a.value.basis_matrix
    log = _Logarithm(q, b.value.basis_matrix)
    w = log.generator
    dw = t * log.generator_rates(a.basis_rates, b.basis_rates) + dt[:, None, None] * w
    end = sla.expm(t * w)
    n = exponential_rates(t * w, dw) @ (end @ q) + end @ a.basis_rates
    v = value.basis_matrix
    n = n @ ((end @ q).T @ v)
    return rho, n - v @ (v.T @ n)


def distance_rates(a, b, value: float) -> np.ndarray:
    """The rates of ``a.get_geodesic_distance(b)``."""
    if value == 0.0:
        raise ValueError("the distance has no derivative where it is zero")
    qa, qb = a.value.basis_matrix, b.value.basis_matrix
    u, cosines, vt = np.linalg.svd(qa.T @ qb, full_matrices=False)
    if cosines[-1] <= _RIGHT_ANGLE:
        raise ValueError("the distance has no derivative where a principal angle is a right angle")
    total = np.zeros(a.count)
    for q, n, own, other in ((qa, a.basis_rates, u, qb @ vt.T), (qb, b.basis_rates, vt.T, qa @ u)):
        across = other - q @ own * cosines
        sines = np.linalg.norm(across, axis=0)
        ratio = np.divide(np.arctan2(sines, cosines), sines, out=np.ones_like(sines), where=sines > 0.0)
        total -= np.sum((n @ own) * (across * ratio), axis=(1, 2))
    return total / (value * max(qa.shape[1], qb.shape[1]))


def karcher_mean_rates(blades, value):
    """The rates of the Karcher mean of several blade tangents. The sum of the logarithms at the mean stays zero."""
    if value.subspace_dimensions == 0:  # the library returns the first of several scalars
        return blades[0].weight_rates, blades[0].basis_rates
    weights = np.array([abs(b.value.weight) for b in blades])
    rho = weights @ np.stack([b.weight_rates for b in blades]) / np.sum(weights)
    q = value.basis_matrix
    n, k = q.shape
    if k == n:
        return rho, np.zeros((rho.size, n, k))
    v = np.linalg.qr(q, mode="complete")[0][:, k:]
    units = np.einsum("na,kb->abnk", v, np.eye(k)).reshape(-1, n, k)
    m = units.shape[0]
    matrix, right, balance = np.zeros((m, m)), np.zeros((m, rho.size)), np.zeros((n, k))
    for b in blades:
        log = _Logarithm(q, b.value.basis_matrix)
        balance += log.matrix
        matrix += (v.T @ log.jacobi(units, _x_cot_x)).reshape(m, m).T
        moved = log.jacobi(log.pull_back(b.basis_rates), lambda x: 1.0 / np.sinc(x / math.pi))
        right += (v.T @ moved).reshape(-1, m).T
    if np.linalg.norm(balance) > 1e-7 * len(blades):
        raise ValueError("the iteration for the mean did not converge, so the mean has no derivative")
    if np.linalg.cond(matrix) > 1e10:
        raise ValueError("the mean is not unique, so it has no derivative")
    x = np.linalg.solve(matrix, right)
    return rho, v @ x.T.reshape(-1, n - k, k)


__all__ = ["geodesic_exponential", "geodesic_logarithm", "parallel_transport", "sectional_curvature", "tangent_bivector"]
