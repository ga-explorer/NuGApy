"""Covariances as square roots, and the conditioning that every filter of this package uses.

An uncertain quantity is written as ``x = x̂ + S u + D c``. The numbers u have the mean 0 and the variance 1 and are
independent. The numbers c are completely unknown. ``S Sᵀ`` is the covariance. A measurement is a linear condition on u and
c, and orthogonal transformations of u remove the part that it determines. No covariance is subtracted, so the result cannot
lose its positive sign.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla

_RANK_TOLERANCE = 1e-14
_CONTRADICTION = 1e-8


def compress(root: np.ndarray) -> np.ndarray:
    """A lower triangular matrix with at most n columns and the same product ``S Sᵀ``."""
    n, k = root.shape
    if n == 0 or k == 0:
        return np.zeros((n, 0))
    r = np.linalg.qr(root.conj().T, mode="r")
    return (np.where(np.diag(r).real < 0.0, -1.0, 1.0)[:, None] * r).conj().T


def _without_rounding(unknown: np.ndarray, size: np.ndarray) -> np.ndarray:
    """The unknown directions without the rows that are only rounding errors. ``size`` has the size of the numbers whose sum is a row. A
    later measurement would count such a row as a direction that it sees."""
    unknown[np.linalg.norm(unknown, axis=1) <= 1e-13 * size] = 0.0
    return unknown


class Covariance:
    """A covariance, stored as a square root S with ``P = S Sᵀ``, and directions D about which nothing is known.

    The filters of :mod:`~nuga.filtering.symmetric` also use complex roots, with ``P = S Sᴴ``. The real and the imaginary part of
    the complex vector then have the joint covariance ``[[Re P, −Im P], [Im P, Re P]]``.

    ``sources`` says which parts come from a :class:`~nuga.filtering.noise_estimation.NoiseEstimate`. It has pairs of the estimate and
    the matrix M of the part ``M Σ Mᵀ``. A filter uses them to improve the estimates.
    """

    __slots__ = ("root", "unknown", "sources")

    def __init__(self, root, unknown=None, sources: tuple = ()) -> None:
        self.sources = tuple(sources)
        kind = np.complex128 if np.iscomplexobj(root) or np.iscomplexobj(unknown) else np.float64
        self.root = np.array(root, dtype=kind)
        if self.root.ndim != 2:
            raise ValueError("the root must be a matrix")
        n = self.root.shape[0]
        self.unknown = np.zeros((n, 0), kind) if unknown is None else np.array(unknown, dtype=kind)
        if self.unknown.ndim != 2 or self.unknown.shape[0] != n:
            raise ValueError("the unknown directions need one row for each coordinate")
        if not (np.all(np.isfinite(self.root)) and np.all(np.isfinite(self.unknown))):
            raise ValueError("the root must be finite")

    # ------------------------------------------------------------------------------------------------ construction

    @classmethod
    def from_matrix(cls, matrix) -> "Covariance":
        """The covariance with a symmetric positive semidefinite matrix."""
        p = np.array(matrix, dtype=np.float64)
        if p.ndim != 2 or p.shape[0] != p.shape[1]:
            raise ValueError("a covariance must be a square matrix")
        d = np.sqrt(np.maximum(np.diag(p), 0.0))
        unit = np.where(d > 0.0, d, 1.0)
        scaled = p / unit[:, None] / unit
        if not np.all(np.abs(scaled - scaled.T) <= 1e-8):
            raise ValueError("a covariance must be symmetric")
        values, vectors = np.linalg.eigh(0.5 * (scaled + scaled.T))
        if values.size and not values[0] >= -1e-10 * max(1.0, values[-1]):
            raise ValueError("a covariance must not have negative eigenvalues")
        # An eigenvalue below the rounding error of the matrix is zero.
        values = np.where(values > 1e-15 * p.shape[0], values, 0.0)
        return cls(compress(unit[:, None] * vectors * np.sqrt(values)))

    @classmethod
    def from_deviations(cls, *deviations) -> "Covariance":
        """Independent coordinates with these standard deviations."""
        s = np.asarray(deviations[0] if len(deviations) == 1 and np.ndim(deviations[0]) else deviations, dtype=np.float64)
        if np.any(s < 0.0):
            raise ValueError("a standard deviation must not be negative")
        return cls(np.diag(s))

    @classmethod
    def zero(cls, dimension: int) -> "Covariance":
        """The covariance of an exact quantity."""
        return cls(np.zeros((dimension, 0)))

    @classmethod
    def unknown_in(cls, dimension: int, directions=None) -> "Covariance":
        """Nothing is known about the coordinates, or about the given directions (the columns of a matrix)."""
        return cls(np.zeros((dimension, 0)), np.eye(dimension) if directions is None else directions)

    @classmethod
    def of(cls, value, dimension: int) -> "Covariance":
        """A covariance from a ``Covariance``, a matrix, a list of variances, one variance, or None for zero.

        A :class:`~nuga.filtering.noise_estimation.NoiseEstimate` gives its present value. If it has fewer coordinates, it is repeated
        for each object."""
        if value is None:
            return cls.zero(dimension)
        if hasattr(value, "covariance_for"):
            return value.covariance_for(dimension)
        if not isinstance(value, Covariance):
            value = np.asarray(value, dtype=np.float64)
            if value.ndim < 2:
                if np.any(value < 0.0):
                    raise ValueError("a variance must not be negative")
                value = cls(np.diag(np.sqrt(np.broadcast_to(value, (dimension,)))))
            else:
                value = cls.from_matrix(value)
        if value.dimension != dimension:
            raise ValueError(f"expected a covariance of {dimension} coordinates, not of {value.dimension}")
        return value

    # -------------------------------------------------------------------------------------------------- properties

    @property
    def dimension(self) -> int:
        return self.root.shape[0]

    @property
    def is_finite(self) -> bool:
        """False if nothing is known about some direction."""
        return self.unknown.shape[1] == 0

    @property
    def matrix(self) -> np.ndarray:
        """``S Sᵀ``. Raises ``ValueError`` if a direction is unknown."""
        if not self.is_finite:
            raise ValueError("the covariance has directions about which nothing is known")
        return self.root @ self.root.conj().T

    @property
    def deviations(self) -> np.ndarray:
        """The standard deviation of each coordinate, infinite if an unknown direction moves it."""
        d = np.linalg.norm(self.root, axis=1)
        size = np.linalg.norm(self.unknown, axis=1)
        return np.where(size > 1e-12 * np.max(size, initial=0.0), math.inf, d)

    @property
    def whitening(self) -> np.ndarray:
        """A matrix W with ``|W e|² = eᵀ P⁻¹ e``. It has no rows for unknown directions, which count as zero.

        Raises ``ValueError`` if some direction is exact."""
        n = self.dimension
        size = np.linalg.norm(np.hstack([self.root, self.unknown]), axis=1)
        if n == 0 or np.any(size == 0.0):
            raise ValueError("an exact direction has no weight")
        s, d = self.root / size[:, None], self.unknown / size[:, None]
        rest = np.eye(n)
        if d.shape[1]:
            u, t, _ = np.linalg.svd(d)
            rest = u[:, int(np.sum(t > 1e-13)):].T
        root = compress(rest @ s)
        k = rest.shape[0]
        if root.shape[1] < k or k and np.linalg.svd(root, compute_uv=False)[-1] <= 1e-13:
            raise ValueError("an exact direction has no weight")
        return sla.solve_triangular(root, rest, lower=True) / size if k else np.zeros((0, n))

    @property
    def fixed(self) -> "Covariance":
        """The same covariance without its :attr:`sources`."""
        return Covariance(self.root, self.unknown) if self.sources else self

    # -------------------------------------------------------------------------------------------------- operations

    def map(self, matrix) -> "Covariance":
        """The covariance of ``F x``, for a matrix F or an :class:`~nuga.outermorphisms.Outermorphism`."""
        matrix = getattr(matrix, "matrix", matrix)
        f = np.asarray(matrix, dtype=np.complex128 if np.iscomplexobj(matrix) else np.float64)
        unknown = f @ self.unknown
        if unknown.shape[1]:
            # The directions that F removes, or that become dependent, leave the list.
            size = np.linalg.norm(np.abs(f) @ np.abs(self.unknown))
            u, s, _ = np.linalg.svd(unknown, full_matrices=False)
            rank = int(np.sum(s > 1e-13 * size))
            if rank < unknown.shape[1]:
                unknown = u[:, :rank] * s[:rank]
            unknown = _without_rounding(unknown, np.abs(f) @ np.linalg.norm(self.unknown, axis=1))
        return Covariance(compress(f @ self.root), unknown, [(e, f @ m) for e, m in self.sources])

    def select(self, rows) -> "Covariance":
        """The covariance of some of the coordinates, with the rows of the present root."""
        return Covariance(self.root[rows], self.unknown[rows], [(e, m[rows]) for e, m in self.sources])

    def scale_rows(self, factors: np.ndarray) -> "Covariance":
        """The covariance after a multiplication of each coordinate by a factor, with the rows of the present root."""
        f = np.asarray(factors, dtype=np.float64)[:, None]
        return Covariance(f * self.root, f * self.unknown, [(e, f * m) for e, m in self.sources])

    def plus(self, other: "Covariance") -> "Covariance":
        """The covariance of the sum of two independent quantities."""
        unknown = np.hstack([self.unknown, other.unknown])
        if self.unknown.shape[1] and other.unknown.shape[1]:
            unknown = Covariance(np.zeros((self.dimension, 0)), unknown).map(np.eye(self.dimension)).unknown
        return Covariance(compress(np.hstack([self.root, other.root])), unknown, self.sources + other.sources)

    def block(self, rows) -> "Covariance":
        """The covariance of some of the coordinates."""
        return self.map(np.eye(self.dimension)[rows])

    @staticmethod
    def join(*parts: "Covariance") -> "Covariance":
        """The covariance of independent quantities, one after the other."""
        n = sum(p.dimension for p in parts)
        sources, start = [], 0
        for p in parts:
            for e, m in p.sources:
                whole = np.zeros((n, m.shape[1]))
                whole[start:start + p.dimension] = m
                sources.append((e, whole))
            start += p.dimension
        return Covariance(sla.block_diag(*[p.root for p in parts]), sla.block_diag(*[p.unknown for p in parts]), sources)

    def normalized_square(self, error) -> float:
        """``eᵀ P⁻¹ e``. Unknown directions count as zero. The result is infinite if the error leaves the range of P."""
        e = np.asarray(error, dtype=np.float64)
        n = self.dimension
        c = Conditioning(self, np.eye(n), Covariance.zero(n))
        try:
            return float(np.sum(c.whiten(e, np.abs(e)) ** 2))
        except ValueError:
            return math.inf

    def __repr__(self) -> str:
        return f"Covariance(deviations={self.deviations})"


class Conditioning:
    """The measurement ``z = H x + v`` of ``x = x̂ + S u + D c``.

    ``root`` has the columns of x̂ + S u that the noise v may share with x, if ``shared`` gives the derivative of the
    measurement by them. Then H is used only for the unknown directions and for the size of the numbers.
    """

    def __init__(self, prior: Covariance, h: np.ndarray, noise: Covariance, shared: np.ndarray | None = None) -> None:
        if not noise.is_finite:
            raise ValueError("the noise must have a finite covariance")
        n, m, q = prior.dimension, h.shape[0], prior.unknown.shape[1]
        s, r = prior.root, noise.root
        a = np.hstack([h @ s if shared is None else shared, r])
        s = np.hstack([s, np.zeros((n, r.shape[1]))])
        # Rows of size 1. The size is the one before any cancellation, so a small remainder counts as zero.
        size = np.abs(h) @ np.linalg.norm(s, axis=1) if shared is None else np.linalg.norm(shared, axis=1)
        size = size + np.linalg.norm(r, axis=1)
        size_d = np.abs(h) @ np.linalg.norm(prior.unknown, axis=1)
        b = h @ prior.unknown
        seen = np.linalg.norm(b, axis=1) > 1e-12 * size_d
        b[~seen] = 0.0
        scale = np.where(seen, size_d, size)
        self.scale = scale = np.where(scale > 0.0, scale, 1.0)
        a, b = a / scale[:, None], b / scale[:, None]
        self.first = None
        self.log_volume = 0.0
        unknown = prior.unknown
        if q and np.any(seen):
            u, t, vt = np.linalg.svd(b)
            rank = int(np.sum(t > 1e-12))
            self.first = unknown @ (vt[:rank].conj().T / t[:rank]) @ u[:, :rank].conj().T
            self.rest = u[:, rank:].conj().T
            s = s - self.first @ a
            a = self.rest @ a
            unknown = _without_rounding(unknown @ vt[rank:].conj().T, np.linalg.norm(unknown, axis=1))
            self.log_volume += float(np.sum(np.log(t[:rank])))
            self.unknown_rank = rank
        else:
            self.rest = np.eye(m)
            self.unknown_rank = 0
        k = a.shape[1]
        if a.shape[0] and k:
            qr, rr, self.order = sla.qr(a.conj().T, pivoting=True)
            diagonal = np.abs(np.diag(rr))
            rank = int(np.sum(diagonal > _RANK_TOLERANCE * max(k, m)))
        else:
            qr, rr, self.order, rank = np.eye(k), np.zeros((k, a.shape[0])), np.arange(a.shape[0]), 0
        self.rank = rank
        self.triangle = rr[:rank, :rank]
        self.others = rr[:rank, rank:]
        self.along = s @ qr[:, :rank]
        self.posterior = Covariance(compress(s @ qr[:, rank:]), unknown)
        self.log_volume += float(np.sum(np.log(np.abs(np.diag(self.triangle)))))
        used = scale if self.first is not None or rank == m else scale[self.order[:rank]]
        self.log_volume += float(np.sum(np.log(used)))

    @property
    def degrees_of_freedom(self) -> int:
        """The number of independent measured numbers that can be compared with the prediction."""
        return self.rank

    def whiten(self, innovation: np.ndarray, size: np.ndarray | None = None) -> np.ndarray:
        """The innovation in units of its standard deviations. The columns of a matrix are separate innovations.

        Raises ``ValueError`` if exact parts of the measurement contradict each other or the state. ``size`` has the size of
        the numbers whose difference is the innovation.
        """
        scale = self.scale if innovation.ndim == 1 else self.scale[:, None]
        e = self.rest @ (innovation / scale)
        y = sla.solve_triangular(self.triangle, e[self.order[:self.rank]], trans="C") if self.rank else np.zeros((0, *e.shape[1:]))
        left = e[self.order[self.rank:]] - self.others.conj().T @ y
        if left.size:
            full = np.abs(innovation) if size is None else size + np.abs(innovation)
            if np.any(np.max(np.abs(left), axis=0) > _CONTRADICTION * np.linalg.norm(full / scale, axis=0)):
                raise ValueError("an exact measurement contradicts the state or another exact measurement")
        return y

    def shift(self, innovation: np.ndarray, whitened: np.ndarray) -> np.ndarray:
        """The change of the estimate."""
        d = self.along @ whitened
        return d if self.first is None else d + self.first @ (innovation / (self.scale if innovation.ndim == 1 else self.scale[:, None]))

    @property
    def gain(self) -> np.ndarray:
        """The matrix K with ``shift = K · innovation``."""
        m = self.scale.size
        k = np.zeros((self.along.shape[0], m), self.along.dtype) if self.first is None else self.first.copy()
        if self.rank:
            k = k + self.along @ sla.solve_triangular(self.triangle, self.rest[self.order[:self.rank]], trans="C")
        return k / self.scale

    @property
    def whitening_matrix(self) -> np.ndarray:
        """The matrix W with ``whiten(e) = W e``. ``Wᵀ W`` is the inverse of the covariance S of the innovation, without the directions
        about which nothing was known before."""
        if not self.rank:
            return np.zeros((0, self.scale.size))
        return sla.solve_triangular(self.triangle, self.rest[self.order[:self.rank]], trans="C") / self.scale

    def log_likelihood(self, whitened: np.ndarray) -> float:
        """The logarithm of the density of the measurement.

        A direction about which nothing was known before has no finite density. Its infinite constant is left out.
        """
        dof = self.rank + self.unknown_rank
        return -0.5 * (float(whitened @ whitened) + dof * math.log(2.0 * math.pi)) - self.log_volume


__all__ = ["Covariance"]
