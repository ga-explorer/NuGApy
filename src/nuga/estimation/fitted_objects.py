"""Flats, rounds and subspaces fitted to data points, with derivatives by the points.

The points are the rows of an array, or a sequence of vectors. If some of them are :class:`VectorTangent`, the results have
rates, so the functions show how a fitted object changes when its data points move. ``nuga.calculus.spaces.jacobian`` gives
the derivatives by all points::

    jacobian(lambda *x: fit_flat(x, 2).attitude, tuple(points), space=space)

The results can go to the encoders of the CGA and PGA spaces.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np

from ..calculus.scalar_jet import ScalarJet
from ..calculus.spaces.tangents import SubspaceTangent, VectorTangent
from ..spaces.euclidean import EuclideanQuadraticSpace
from .least_squares import least_squares

# Two parts of the data with a relative difference below this limit are not separated.
_SEPARATION = 1e-10


class FlatFit(NamedTuple):
    """The best flat through data points."""

    center: object
    """The weighted mean of the points, which is a point of the flat."""
    attitude: object
    """The unit blade of the directions of the flat."""
    squared_error: object
    """The weighted sum of the squared distances."""


class RoundFit(NamedTuple):
    """The best point pair, circle or sphere through data points."""

    center: object
    attitude: object
    """The unit blade of the flat that contains the round."""
    radius: object
    squared_error: object
    """The weighted sum of the squared distances."""
    is_converged: bool


class SubspaceFit(NamedTuple):
    """The main subspace of a data matrix."""

    subspace: object
    squared_error: object
    """The sum of the squared distances of the rows from the subspace."""


class _Data:
    """The points as a matrix with one point in each row, and their rates."""

    def __init__(self, points, weights=None) -> None:
        points = list(points)
        if not points:
            raise ValueError("expected at least one point")
        lead = next((x for x in points if isinstance(x, VectorTangent)), None)
        self.x = np.array([x.value if isinstance(x, VectorTangent) else x for x in points], dtype=np.float64)
        if self.x.ndim != 2 or not np.all(np.isfinite(self.x)):
            raise ValueError("expected finite points with the same number of components")
        self.has_rates = lead is not None
        self.space = EuclideanQuadraticSpace.euclidean(self.x.shape[1]) if lead is None else lead.space
        if not getattr(self.space, "is_euclidean", True):
            raise ValueError("the fits need points of a Euclidean space")
        self.dx = np.zeros((lead.count if lead else 0,) + self.x.shape)
        for i, x in enumerate(points):
            if isinstance(x, VectorTangent):
                lead._lift(x)
                self.dx[:, i] = x.rates
        self.w = np.ones(len(points)) if weights is None else np.asarray(weights, dtype=np.float64)
        if self.w.shape != (len(points),) or not np.all(self.w >= 0.0) or not np.any(self.w > 0.0):
            raise ValueError("expected one weight for each point, at least one of them positive")

    def vector(self, x, dx):
        return VectorTangent(self.space, x, dx) if self.has_rates else x

    def number(self, x, dx):
        return ScalarJet.from_rates(float(x), dx) if self.has_rates else float(x)

    def blade(self, q, n):
        value = self.space.subspace(q, 1.0, assume_orthonormal=True)
        return SubspaceTangent(value, np.zeros(n.shape[0]), n @ (q.T @ value.basis_matrix)) if self.has_rates else value


def _main_directions(a: np.ndarray, da: np.ndarray, k: int):
    """The k main right singular vectors of a matrix, the sum of the other squared singular values, and the rates of both.

    The derivative needs only a separation of the kept part from the other part. Equal singular values inside one part cause
    no problem, because the subspace does not depend on the choice of their vectors.
    """
    m, n = a.shape
    if not 0 <= k <= n:
        raise ValueError(f"the dimension must be from 0 to {n}")
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    vt = np.concatenate([vt, _rest(vt)]) if m < n else vt
    s = np.concatenate([s, np.zeros(n - s.size)])
    if 0 < k < n and s[k - 1] - s[k] <= _SEPARATION * s[0]:
        raise ValueError("the kept part and the other part of the data are not separated, so the best subspace is not unique")
    kept, other = _oriented(vt[:k].T), vt[k:].T
    # The rates of AᵀA between the two parts, divided by the differences of its eigenvalues.
    ak, ao = a @ kept, a @ other
    dk, do = da @ kept, da @ other
    cross = np.swapaxes(do, 1, 2) @ ak + ao.T @ dk
    gaps = (s[:k] - s[k:, None]) * (s[:k] + s[k:, None])
    rates = other @ (cross / gaps) if 0 < k < n else np.zeros((da.shape[0], n, k))
    return kept, rates, float(np.sum(s[k:] ** 2)), 2.0 * np.sum(ao * do, axis=(1, 2))


def _oriented(q: np.ndarray) -> np.ndarray:
    """The basis with an orientation that depends only on its span: a large k×k minor of the matrix is positive."""
    k = q.shape[1]
    if k == 0:
        return q
    rows, rest = [], q
    for _ in range(k):  # the row that is farthest from the span of the rows so far
        size = np.sum(rest * rest, axis=1)
        i = int(np.argmax(size > (1.0 - 1e-8) * np.max(size)))
        rows.append(i)
        e = rest[i] / np.sqrt(size[i])
        rest = rest - np.outer(rest @ e, e)
    if np.linalg.det(q[sorted(rows)]) >= 0.0:
        return q
    return np.column_stack([q[:, :-1], -q[:, -1]])


def _rest(vt: np.ndarray) -> np.ndarray:
    return np.linalg.qr(vt.T, mode="complete")[0][:, vt.shape[0]:].T


def principal_subspace(rows, dimension: int) -> SubspaceFit:
    """The subspace through the origin that is closest to the rows of a data matrix.

    ``ValueError`` is raised if the singular values number ``dimension`` and ``dimension + 1`` are equal, where the best
    subspace is not unique.
    """
    d = _Data(rows)
    q, n, error, derror = _main_directions(d.x, d.dx, dimension)
    return SubspaceFit(d.blade(q, n), d.number(error, derror))


def fit_flat(points, dimension: int, weights: Sequence[float] | None = None) -> FlatFit:
    """The flat with the smallest sum of squared distances: a line for the dimension 1, a plane for 2.

    ``ValueError`` is raised if the points do not decide the direction of the flat.
    """
    d = _Data(points, weights)
    share = d.w / np.sum(d.w)
    center, dcenter = share @ d.x, np.einsum("i,pij->pj", share, d.dx)
    root = np.sqrt(d.w)[:, None]
    q, n, error, derror = _main_directions(root * (d.x - center), root * (d.dx - dcenter[:, None]), dimension)
    return FlatFit(d.vector(center, dcenter), d.blade(q, n), d.number(error, derror))


# -------------------------------------------------------------------------------------------------------- rounds


class _Round:
    """The sum of the squared distances ``½ Σ w ((ρ - r)² + h²)`` to a round in the flat ``c + span Q`` as a function of c, Q
    and r. ρ is the distance from c in the flat, and h is the distance from the flat.

    Its rates belong to the steps ``c + dc``, ``Q + V D`` and ``r + dr``, where V is a basis of the complement of Q.
    """

    def __init__(self, x: np.ndarray, w: np.ndarray, c: np.ndarray, q: np.ndarray, r: float) -> None:
        self.x, self.w, self.c, self.q, self.r = x, w, c, q, r
        n, k = q.shape
        self.v = np.linalg.qr(q, mode="complete")[0][:, k:]
        self.y = x - c
        self.a, self.b = self.y @ q, self.y @ self.v
        self.rho = np.linalg.norm(self.a, axis=1)
        if not np.all(self.rho > 0.0):
            raise ValueError("a point is at the centre of the round")
        self.u = self.a / self.rho[:, None]
        # The rates of the coordinates a in the flat: dc, then the matrix D row by row.
        turn = np.einsum("ia,jb->ijab", self.b, np.eye(k)).reshape(len(x), k, (n - k) * k)
        self.da = np.concatenate([np.broadcast_to(-q.T, (len(x), k, n)), turn], axis=2)
        self.drho = np.einsum("ij,ijp->ip", self.u, self.da)

    def residuals(self) -> np.ndarray:
        return (np.sqrt(self.w)[:, None] * np.column_stack([self.rho - self.r, self.b])).ravel()

    def jacobian(self) -> np.ndarray:
        m, (n, k) = len(self.x), self.q.shape
        # b' = -Vᵀdc - D a
        across = np.concatenate([np.broadcast_to(-self.v.T, (m, n - k, n)),
                                 -np.einsum("ab,ij->iabj", np.eye(n - k), self.a).reshape(m, n - k, (n - k) * k)], axis=2)
        rows = np.concatenate([self.drho[:, None, :], across], axis=1)
        last = np.zeros(rows.shape[:2] + (1,))
        last[:, 0] = -1.0
        return (np.sqrt(self.w)[:, None, None] * np.concatenate([rows, last], axis=2)).reshape(m * (n - k + 1), -1)

    def gradient(self) -> np.ndarray:
        return self.jacobian().T @ self.residuals()

    def hessian(self) -> np.ndarray:
        """The second derivatives of ``½ Σ w (|y|² - 2 r ρ + r²)``."""
        n, k = self.q.shape
        p = self.da.shape[2]
        side = self.da - self.u[:, :, None] * self.drho[:, None, :]
        second = np.einsum("i,ijp,ijq->pq", self.w / self.rho, side, side)
        # u·a'' = -2 (V D u)·dc - ρ |D u|²
        mixed = np.einsum("i,ja,ib->jab", self.w, self.v, self.u).reshape(n, -1)
        second[:n, n:] -= mixed
        second[n:, :n] -= mixed.T
        second[n:, n:] -= np.einsum("i,ib,ic,ad->abdc", self.w * self.rho, self.u, self.u, np.eye(n - k)).reshape(p - n, p - n)
        h = np.zeros((p + 1, p + 1))
        h[:p, :p] = -self.r * second
        h[:n, :n] += np.sum(self.w) * np.eye(n)
        h[:p, p] = h[p, :p] = -(self.w @ self.drho)
        h[p, p] = np.sum(self.w)
        return h

    def gradient_rates(self, dx: np.ndarray) -> np.ndarray:
        """The rates of the gradient when the points move and the round stays."""
        n, k = self.q.shape
        shift = dx @ self.q
        radial = np.einsum("pij,ij->pi", shift, self.u)
        side = shift - radial[:, :, None] * self.u
        # The mixed rates of ρ: u·(Dᵀ Vᵀ x') and the parts across u.
        second = np.einsum("i,pij,ijq->pq", self.w / self.rho, side, self.da)
        second[:, n:] += np.einsum("i,pia,ib->pab", self.w, dx @ self.v, self.u).reshape(dx.shape[0], (n - k) * k)
        first = np.zeros((dx.shape[0], second.shape[1]))
        first[:, :n] = np.einsum("i,pij->pj", self.w, dx)
        return np.column_stack([-first - self.r * second, -(radial @ self.w)])

    def moved(self, d: np.ndarray) -> "_Round":
        n, k = self.q.shape
        # QR of Q + V D keeps the orientation, because its diagonal entries can be made positive.
        q, t = np.linalg.qr(self.q + self.v @ d[n:-1].reshape(n - k, k))
        return _Round(self.x, self.w, self.c + d[:n], q * np.where(np.diag(t) < 0.0, -1.0, 1.0), self.r + d[-1])


def fit_round(points, dimension: int | None = None, weights: Sequence[float] | None = None) -> RoundFit:
    """The round with the smallest sum of squared distances to the points.

    ``dimension`` is the dimension of the flat that contains the round: 2 for a circle, 3 for a sphere. The default is the
    dimension of the space. ``ValueError`` is raised if the points do not decide the round.
    """
    d = _Data(points, weights)
    n = d.x.shape[1]
    k = n if dimension is None else dimension
    if not 1 <= k <= n:
        raise ValueError(f"the dimension must be from 1 to {n}")
    total = np.sum(d.w)
    origin = d.w @ d.x / total
    unit = float(np.sqrt(d.w @ np.sum((d.x - origin) ** 2, axis=1) / total))
    if unit == 0.0:
        raise ValueError("the points do not decide the round")
    x = (d.x - origin) / unit
    root = np.sqrt(d.w)[:, None]
    q = _main_directions(root * x, np.zeros((0,) + x.shape), k)[0]
    # The start is linear: 2 c·a + (r² - c²) = a² for the coordinates a in the flat.
    a = x @ q
    s, _, rank, _ = np.linalg.lstsq(root * np.column_stack([2.0 * a, np.ones(len(a))]), root[:, 0] * np.sum(a * a, axis=1), rcond=1e-10)
    if rank < k + 1:
        raise ValueError("the points do not decide the round")
    start = _Round(x, d.w, q @ s[:k], q, float(np.sqrt(max(s[k] + s[:k] @ s[:k], 0.0))))
    result = least_squares(lambda f, rates: (f.residuals(), f.jacobian() if rates else None), _Round.moved, start, size=float(np.sqrt(total)))
    best = result.state
    for _ in range(2):  # Newton steps give the last digits
        h = best.hessian()
        lam = np.linalg.eigvalsh(h)
        if not lam[0] > _SEPARATION * lam[-1]:
            raise ValueError("the points do not decide the round")
        best = best.moved(np.linalg.solve(h, -best.gradient()))
    error = best.residuals()
    rates = -np.linalg.solve(best.hessian(), best.gradient_rates(d.dx / unit).T).T
    n_rates = best.v @ rates[:, n:-1].reshape(len(d.dx), n - k, k)
    # The gradient by the round is zero, so only the points change the error: Σ w ((ρ - r) u·Qᵀx' + b·Vᵀx').
    toward = ((best.rho - best.r)[:, None] * best.u) @ best.q.T + best.b @ best.v.T
    derror = 2.0 * unit * np.einsum("i,ij,pij->p", d.w, toward, d.dx)
    # The rates are for the coordinates with the unit 1/unit, and the origin stays fixed.
    return RoundFit(d.vector(origin + unit * best.c, unit * rates[:, :n]), d.blade(best.q, n_rates),
                    d.number(unit * best.r, unit * rates[:, -1]), d.number(unit * unit * float(error @ error), derror),
                    result.is_converged)


__all__ = ["FlatFit", "RoundFit", "SubspaceFit", "fit_flat", "fit_round", "principal_subspace"]
