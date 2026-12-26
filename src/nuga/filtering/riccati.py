"""Covariances as blades, for the analysis of linear filters.

The covariance P of n coordinates is the subspace of all vectors ``(P y, y)`` of a space with 2n dimensions. An exact state is
the subspace of the vectors ``(0, y)``, and a completely unknown one is the subspace of the vectors ``(x, 0)``. The principal
angles to the first one have the eigenvalues of P as tangents, so nothing special happens at 0 or infinity. One step of the
filter is a linear relation between such subspaces.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import scipy.linalg as sla

from ..spaces.euclidean import EuclideanQuadraticSpace
from .covariance import Conditioning, Covariance


def _span(columns: np.ndarray, rank: int) -> np.ndarray:
    """An orthonormal basis of the ``rank`` strongest directions of the columns."""
    return np.linalg.svd(columns, full_matrices=False)[0][:, :rank]


def _basis(p: Covariance) -> np.ndarray:
    n, q = p.dimension, p.unknown.shape[1]
    u = np.linalg.svd(p.unknown)[0] if q else np.eye(n)
    y = u[:, q:]
    return _span(np.block([[p.root @ (p.root.T @ y), u[:, :q]], [y, np.zeros((n, q))]]), n)


def covariance_blade(covariance):
    """The blade of the vectors ``(P y, y)`` in the Euclidean space with 2n dimensions.

    ``covariance`` is a :class:`Covariance`, also with unknown directions, or a matrix."""
    p = covariance if isinstance(covariance, Covariance) else Covariance.from_matrix(covariance)
    return EuclideanQuadraticSpace.euclidean(2 * p.dimension).subspace(_basis(p))


def covariance_of_blade(blade) -> Covariance:
    """The covariance of a blade, the inverse of :func:`covariance_blade`."""
    return _covariance(np.asarray(blade.basis_matrix))


def _covariance(q: np.ndarray) -> Covariance:
    n = q.shape[1]
    if q.shape[0] != 2 * n:
        raise ValueError("the blade needs the dimension n in a space with 2n dimensions")
    a, b = q[:n], q[n:]
    u, s, vt = np.linalg.svd(b)
    known = s > 1e-13
    unknown = a @ vt[~known].T
    # For x = P y and y = B c, the matrix of P on the known directions is A Bᵀ in the basis of the singular vectors.
    p = u[:, known].T @ a @ vt[known].T / s[known]
    limit = 1e-6 * max(1.0, float(np.max(np.abs(p), initial=0.0)))
    values, vectors = np.linalg.eigh(0.5 * (p + p.T))
    if np.max(np.abs(p - p.T), initial=0.0) > limit or np.min(values, initial=0.0) < -limit:
        raise ValueError("the blade does not belong to a covariance")
    return Covariance(u[:, known] @ vectors * np.sqrt(np.maximum(values, 0.0)), unknown)


def covariance_distance(first, second) -> float:
    """The invariant distance ``√Σ log² λ`` of two covariances, with the eigenvalues λ of ``P₁⁻¹ P₂``.

    It does not depend on the coordinates of the state. No step of a filter makes it larger. It is infinite if one of them is
    singular or has unknown directions.
    """
    a, b = (p if isinstance(p, Covariance) else Covariance.from_matrix(p) for p in (first, second))
    if a.dimension != b.dimension:
        raise ValueError("the covariances need the same dimension")
    try:
        if not a.is_finite or not b.is_finite:
            raise ValueError
        ratios = np.linalg.svd(a.whitening @ b.root, compute_uv=False)
        b.whitening
    except ValueError:
        return math.inf
    return float(2.0 * np.linalg.norm(np.log(ratios)))


class SteadyState(NamedTuple):
    """The covariances of a filter after a long time."""

    prediction: Covariance
    """The covariance before a measurement. It solves the discrete algebraic Riccati equation."""
    estimate: Covariance
    """The covariance after a measurement."""
    gain: np.ndarray
    """The matrix K with ``x̂ + K (z - H x̂)`` as the estimate."""
    closed_loop: np.ndarray
    """The matrix ``F (1 - K H)`` of the prediction error. The filter forgets its start if all eigenvalues are inside the unit
    circle."""
    is_stable: bool
    """True if the filter forgets its start."""


class FilterStep:
    """A measurement and then a step in time as a linear relation between the blades of covariances.

    The system is ``x' = F x + w`` and ``z = H x + v``. ``noise`` and ``measurement_noise`` are the covariances of w and v.
    Singular matrices are allowed. The methods are for analysis. To run a filter, use :class:`LinearKalmanFilter`.
    """

    def __init__(self, matrix, noise, measurement_matrix=None, measurement_noise=None) -> None:
        f = np.array(matrix, dtype=np.float64)
        n = f.shape[0]
        if f.shape != (n, n):
            raise ValueError("the matrix must be square")
        h = np.zeros((0, n)) if measurement_matrix is None else np.array(measurement_matrix, dtype=np.float64).reshape(-1, n)
        self.dimension = n
        self.matrix, self.noise = f, Covariance.of(noise, n).fixed
        self.measurement_matrix, self.measurement_noise = h, Covariance.of(measurement_noise, len(h)).fixed
        if not self.noise.is_finite or not self.measurement_noise.is_finite:
            raise ValueError("the noise must have a finite covariance")
        self._relation = self._create(np.ones(n))

    def _create(self, units: np.ndarray) -> np.ndarray:
        """An orthonormal basis of the pairs of a vector before and a vector after the step."""
        n = self.dimension
        f = self.matrix * units / units[:, None]
        q = self.noise.root / units[:, None]
        h, r = self.measurement_matrix * units, self.measurement_noise.root
        size = np.linalg.norm(np.hstack([h, r]), axis=1)
        size = np.where(size > 0.0, size, 1.0)[:, None]
        h, r = h / size, r / size
        one, zero = np.eye(n), np.zeros((n, n))
        prediction = np.block([[one, zero], [zero, f.T], [f, q @ q.T], [zero, one]])  # (x, Fᵀ y) to (F x + Q y, y)
        if not len(h):
            return _span(prediction, 2 * n)
        # (x, y) to (x, y + Hᵀ μ) with R μ = H x
        free = sla.null_space(np.hstack([h, -r @ r.T]), rcond=1e-14)
        x, mu = free[:n], free[n:]
        rest = np.zeros((n, x.shape[1]))
        update = np.block([[x, zero], [rest, one], [x, zero], [h.T @ mu, one]])
        return _follow(_span(update, 2 * n), _span(prediction, 2 * n))

    def apply(self, blade, count: int = 1):
        """The blade of the covariance after ``count`` steps. The number of operations grows like the logarithm of ``count``."""
        q, relation = np.asarray(blade.basis_matrix), self._relation
        if q.shape != (2 * self.dimension, self.dimension):
            raise ValueError("the blade does not belong to a covariance of this state")
        if count < 0:
            raise ValueError("the number of steps must not be negative")
        while count:
            if count & 1:
                q = self._apply(relation, q)
            count >>= 1
            if count:
                relation = _follow(relation, relation)
        return EuclideanQuadraticSpace.euclidean(2 * self.dimension).subspace(q)

    @staticmethod
    def _apply(relation: np.ndarray, q: np.ndarray) -> np.ndarray:
        n = q.shape[1]
        before, after = relation[:2 * n], relation[2 * n:]
        # The part of the pairs whose first vector is in the subspace.
        across = np.linalg.svd(q)[0][:, n:]
        c = _kernel(across.T @ before)
        return _span(after @ c, n)

    def steady_state(self) -> SteadyState:
        """The covariances after a long time from an unknown start.

        The relation of a step is doubled until the number of steps has no influence any more. No matrix is inverted, so the
        method also works for a singular F and for exact measurements. Directions that no measurement shows stay unknown if
        they do not decay.
        """
        lost = self._lost_directions()
        if lost.shape[1]:
            # These directions stay unknown, and they have no influence on the others.
            rest = np.linalg.svd(lost)[0][:, lost.shape[1]:]
            p = Covariance(np.zeros((self.dimension, 0)), lost)
            if rest.shape[1]:
                h = self.measurement_matrix @ rest
                small = FilterStep(rest.T @ self.matrix @ rest, self.noise.map(rest.T), h, self.measurement_noise)
                p = Covariance(rest @ small.steady_state().prediction.root, lost)
            return self._result(p)
        n, units = self.dimension, np.ones(self.dimension)
        for _ in range(2):
            p = self._double(self._create(units))
            p = Covariance(units[:, None] * p.root, units[:, None] * p.unknown)
            # The angles are most accurate for covariances near 1.
            units = np.where(np.isfinite(p.deviations) & (p.deviations > 0.0), p.deviations, 1.0)
        for _ in range(2):
            # One step with square roots removes most rounding errors of the products.
            p = Conditioning(p, self.measurement_matrix, self.measurement_noise).posterior.map(self.matrix).plus(self.noise)
        for _ in range(4):
            result = self._result(p)
            if not result.is_stable:
                break
            # Newton's method: the covariance of a filter that always uses this gain, as a sum without subtractions.
            step, root = result.closed_loop, np.hstack([self.noise.root, self.matrix @ result.gain @ self.measurement_noise.root])
            for _ in range(60):
                more = step @ root
                if np.all(np.linalg.norm(more, axis=1) <= 1e-17 * np.linalg.norm(root, axis=1)):
                    break
                root, step = np.linalg.qr(np.hstack([root, more]).T, mode="r").T, step @ step
            p = Covariance(root)
        return self._result(p)

    def _result(self, p: Covariance) -> SteadyState:
        c = Conditioning(p, self.measurement_matrix, self.measurement_noise)
        loop = self.matrix @ (np.eye(self.dimension) - c.gain @ self.measurement_matrix)
        radius = float(np.max(np.abs(np.linalg.eigvals(loop)), initial=0.0))
        return SteadyState(p, c.posterior, c.gain, loop, p.is_finite and radius < 1.0 - 1e-9)

    def _double(self, relation: np.ndarray) -> Covariance:
        n = self.dimension
        # Every positive definite start has the same limit as an unknown one, and it also forgets directions that only decay.
        blade, change = self._apply(relation, np.vstack([np.eye(n), np.eye(n)]) / math.sqrt(2.0)), math.inf
        for _ in range(60):
            last, blade = blade, self._apply(relation, blade)
            before, change = change, float(np.linalg.norm(blade - last @ (last.T @ blade)))
            # The changes decrease until only rounding errors are left.
            if change <= 1e-15 or change <= 1e-7 and change >= 0.4 * before:
                break
            relation = _follow(relation, relation)
        return _covariance(blade)

    def _lost_directions(self) -> np.ndarray:
        """The directions that no measurement shows and that do not decay."""
        n = self.dimension
        missing = observability(self.matrix, self.measurement_matrix).missing if len(self.measurement_matrix) else None
        basis = np.eye(n) if not len(self.measurement_matrix) else np.zeros((n, 0)) if missing is None else np.asarray(missing.basis_matrix)
        if not basis.shape[1]:
            return basis
        _, z, count = sla.schur(basis.T @ self.matrix @ basis, output="real",
                                sort=lambda re, im=0.0: math.hypot(re, im) >= 1.0 - 1e-6)
        return basis @ z[:, :count]


def _kernel(a: np.ndarray) -> np.ndarray:
    """An orthonormal basis of the vectors that the matrix, whose size is about 1, maps to zero."""
    s, vt = np.linalg.svd(a)[1:]
    return vt[int(np.sum(s > 1e-13)):].T


def _follow(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The pairs (a, c) for which some b has (a, b) in the first relation and (b, c) in the second one."""
    k = first.shape[1]
    both = _kernel(np.hstack([first[k:], -second[:k]]))
    return _span(np.vstack([first[:k] @ both[:k], second[k:] @ both[k:]]), k)


class ObservabilityResult(NamedTuple):
    """The test of a linear system with principal angles."""

    angles: np.ndarray
    """The principal angles between the blade of the state and the blade of an unknown or an exact state, in growing order. A zero
    angle belongs to a missing direction."""
    missing: object
    """The blade of the directions that are missing, or None."""

    @property
    def is_complete(self) -> bool:
        return self.missing is None


def observability(matrix, measurement_matrix, tolerance: float = 1e-10) -> ObservabilityResult:
    """The directions of a state that no measurement shows.

    n measurements with errors of variance 1 and without process noise turn the blade of an unknown first state by the angles of
    the result. ``missing`` are the first states that make no difference to any measurement. The angles depend on the units.
    """
    f, h = np.array(matrix, dtype=np.float64), np.atleast_2d(np.array(measurement_matrix, dtype=np.float64))
    return _angles(f, h, tolerance)


def reachability(matrix, noise_matrix, tolerance: float = 1e-10) -> ObservabilityResult:
    """The directions of a state that the noise never moves.

    n steps with the noise ``G w`` turn the blade of an exact state by the angles of the result. ``missing`` is orthogonal to all
    states that the noise can reach from zero.
    """
    f, g = np.array(matrix, dtype=np.float64), np.array(noise_matrix, dtype=np.float64)
    return _angles(f.T, g.reshape(f.shape[0], -1).T, tolerance)


def _angles(f: np.ndarray, h: np.ndarray, tolerance: float) -> ObservabilityResult:
    n = f.shape[0]
    rows = [h]
    for _ in range(n - 1):
        rows.append(rows[-1] @ f)
    # A large or small power of F does not change the kernel.
    scaled = [r / max(float(np.linalg.norm(r)), 1e-300) for r in rows]
    s, vt = np.linalg.svd(np.vstack(scaled))[1:]
    s = np.append(s, np.zeros(n - s.size))
    rank = int(np.sum(s > tolerance * max(float(s[0]), 1e-300)))
    missing = None if rank == n else EuclideanQuadraticSpace.euclidean(n).subspace(vt[rank:].T)
    values = np.linalg.svd(np.vstack(rows), compute_uv=False)
    values = np.append(values, np.zeros(n - values.size))
    values[rank:] = 0.0
    return ObservabilityResult(np.sort(np.arctan(values ** 2)), missing)


__all__ = ["FilterStep", "ObservabilityResult", "SteadyState", "covariance_blade", "covariance_distance", "covariance_of_blade",
           "observability", "reachability"]
