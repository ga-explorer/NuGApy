"""The derivatives of blades and similitudes in factored form."""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla

from ...kernels import utils as U


class QuadraticSubspaceRate:
    """The derivative of a blade ``w · q_1 ∧ … ∧ q_k`` along a curve of blades.

    ``relative_weight_rate`` is ρ = w'/w, and ``basis_rate`` is an n×k matrix N with ``Qᵀ N = 0``. The derivative of
    the blade is ``ρ w q_1 ∧ … ∧ q_k + w Σ_j q_1 ∧ … ∧ n_j ∧ … ∧ q_k``.
    """

    __slots__ = ("_subspace", "_rho", "_n")

    def __init__(self, subspace, relative_weight_rate: float = 0.0, basis_rate=None) -> None:
        q = subspace.basis_matrix
        n = np.zeros(q.shape) if basis_rate is None else U.as_matrix(basis_rate).copy()
        if n.shape != q.shape:
            raise ValueError(f"expected a basis rate of shape {q.shape}, got {n.shape}")
        if n.size:
            # The part inside the span is a change of volume or a change of basis. The change of volume belongs to ρ.
            inside = q.T @ n
            n -= q @ inside
            relative_weight_rate = float(relative_weight_rate) + float(np.trace(inside))
        self._set(subspace, float(relative_weight_rate), n)

    def _set(self, subspace, rho: float, n: np.ndarray) -> None:
        n.setflags(write=False)
        self._subspace, self._rho, self._n = subspace, rho, n

    @classmethod
    def _of(cls, subspace, rho: float, n: np.ndarray) -> "QuadraticSubspaceRate":
        r = object.__new__(cls)
        r._set(subspace, float(rho), np.array(n))
        return r

    @property
    def subspace(self):
        """The blade at which the rate was taken."""
        return self._subspace

    @property
    def relative_weight_rate(self) -> float:
        return self._rho

    @property
    def weight_rate(self) -> float:
        """w', the derivative of the weight."""
        return self._rho * self._subspace.weight

    @property
    def basis_rate(self) -> np.ndarray:
        return self._n

    def _same(self, other: "QuadraticSubspaceRate") -> None:
        if other._subspace is not self._subspace:
            raise ValueError("the rates belong to different blades")

    def __add__(self, other):
        if not isinstance(other, QuadraticSubspaceRate):
            return NotImplemented
        self._same(other)
        return self._of(self._subspace, self._rho + other._rho, self._n + other._n)

    def __sub__(self, other):
        return self + (-other) if isinstance(other, QuadraticSubspaceRate) else NotImplemented

    def __neg__(self):
        return self * -1.0

    def __mul__(self, s):
        return self._of(self._subspace, self._rho * float(s), self._n * float(s))

    __rmul__ = __mul__

    def __truediv__(self, s):
        return self._of(self._subspace, self._rho / float(s), self._n / float(s))

    def inner_product(self, other: "QuadraticSubspaceRate") -> float:
        """``ρ₁ρ₂ + tr(N₁ᵀN₂)``. It does not depend on the orthonormal basis of the blade."""
        self._same(other)
        return self._rho * other._rho + float(np.sum(self._n * other._n))

    def norm(self) -> float:
        return math.hypot(self._rho, float(np.linalg.norm(self._n)))

    def coordinates(self) -> np.ndarray:
        """The k(n-k)+1 independent numbers: ρ, and N in an orthonormal basis of the orthogonal complement."""
        return np.concatenate([[self._rho], (complement_basis(self._subspace).T @ self._n).T.ravel()])

    @classmethod
    def from_coordinates(cls, subspace, coordinates) -> "QuadraticSubspaceRate":
        """The rate with the given :meth:`coordinates`."""
        c = U.as_vector(coordinates)
        v = complement_basis(subspace)
        k = subspace.subspace_dimensions
        if c.shape[0] != 1 + v.shape[1] * k:
            raise ValueError(f"expected {1 + v.shape[1] * k} coordinates")
        return cls._of(subspace, c[0], v @ c[1:].reshape(k, v.shape[1]).T)

    def move(self, t: float):
        """The blade after the time t on the curve that starts with this rate and turns the subspace uniformly."""
        s = self._subspace
        weight = s.weight * math.exp(self._rho * t)
        if not self._n.size:
            return s.with_weight(weight)
        u, angles, vt = np.linalg.svd(self._n, full_matrices=False)
        turned = (s.basis_matrix @ vt.T * np.cos(angles * t) + u * np.sin(angles * t)) @ vt
        return s.base_space.subspace(turned, weight)

    def to_multivector(self):
        """The derivative as a k-vector of ``nuga.algebra``."""
        from ...algebra.algebra import GeometricAlgebra
        from ...algebra.convert import blade_from_columns

        s = self._subspace
        algebra = GeometricAlgebra.from_space(s.base_space)
        q = s.basis_matrix
        total = blade_from_columns(algebra, q, self.weight_rate)
        for j in range(q.shape[1]):
            b = q.copy()
            b[:, j] = self._n[:, j]
            total = total + blade_from_columns(algebra, b, s.weight)
        return total

    def __repr__(self) -> str:
        return f"QuadraticSubspaceRate(relative_weight_rate={self._rho:g}, |basis_rate|={np.linalg.norm(self._n):g})"


class QuadraticSimilitudeRate:
    """The derivative of a similitude ``S = s·R`` along a curve of similitudes: ``S' = (σ + W M) S``.

    ``relative_scale_rate`` is σ = s'/s, and ``bivector_rate`` is the skew-symmetric coefficient matrix W of the
    angular velocity. M is the metric matrix.
    """

    __slots__ = ("_similitude", "_sigma", "_w")

    def __init__(self, similitude, relative_scale_rate: float = 0.0, bivector_rate=None) -> None:
        n = similitude.space_dimensions
        if bivector_rate is None:
            w = np.zeros((n, n))
        else:
            w = U.as_matrix(getattr(bivector_rate, "coefficients_matrix", bivector_rate)).copy()
            if w.shape != (n, n):
                raise ValueError(f"expected a matrix of shape {(n, n)}, got {w.shape}")
            if np.max(np.abs(w + w.T), initial=0.0) > 1e-9 * np.max(np.abs(w), initial=0.0):
                raise ValueError("the bivector rate must be skew-symmetric")
            w = 0.5 * (w - w.T)
        w.setflags(write=False)
        self._similitude, self._sigma, self._w = similitude, float(relative_scale_rate), w

    @property
    def similitude(self):
        """The similitude at which the rate was taken."""
        return self._similitude

    @property
    def relative_scale_rate(self) -> float:
        return self._sigma

    @property
    def scale_rate(self) -> float:
        """s', the derivative of the scaling factor."""
        return self._sigma * self._similitude.scaling_factor

    @property
    def bivector_rate(self) -> np.ndarray:
        return self._w

    def to_bivector(self):
        """The angular velocity as a bivector of the space."""
        return self._similitude.base_space.bivector(self._w)

    def similarity_matrix_rate(self) -> np.ndarray:
        """The derivative of ``get_similarity_matrix()``."""
        s = self._similitude.get_similarity_matrix()
        return self._sigma * s + self._w @ (self._similitude.base_space.get_metric_matrix() @ s)

    def _same(self, other: "QuadraticSimilitudeRate") -> None:
        if other._similitude is not self._similitude:
            raise ValueError("the rates belong to different similitudes")

    def __add__(self, other):
        if not isinstance(other, QuadraticSimilitudeRate):
            return NotImplemented
        self._same(other)
        return QuadraticSimilitudeRate(self._similitude, self._sigma + other._sigma, self._w + other._w)

    def __sub__(self, other):
        return self + (-other) if isinstance(other, QuadraticSimilitudeRate) else NotImplemented

    def __neg__(self):
        return self * -1.0

    def __mul__(self, s):
        return QuadraticSimilitudeRate(self._similitude, self._sigma * float(s), self._w * float(s))

    __rmul__ = __mul__

    def __truediv__(self, s):
        return QuadraticSimilitudeRate(self._similitude, self._sigma / float(s), self._w / float(s))

    def inner_product(self, other: "QuadraticSimilitudeRate") -> float:
        """``σ₁σ₂ + Σ_{i<j} W₁[i,j] W₂[i,j]``."""
        self._same(other)
        return self._sigma * other._sigma + 0.5 * float(np.sum(self._w * other._w))

    def norm(self) -> float:
        return math.hypot(self._sigma, float(np.linalg.norm(self._w)) * U.INV_SQRT2)

    def coordinates(self) -> np.ndarray:
        """The n(n-1)/2+1 independent numbers: σ, then W[i, j] for i < j."""
        return np.concatenate([[self._sigma], self._w[np.triu_indices(self._w.shape[0], 1)]])

    @classmethod
    def from_coordinates(cls, similitude, coordinates) -> "QuadraticSimilitudeRate":
        """The rate with the given :meth:`coordinates`."""
        c = U.as_vector(coordinates)
        return cls(similitude, c[0], skew_from_coordinates(c[1:], similitude.space_dimensions))

    def move(self, t: float):
        """``exp(t(σ + W M)) S``, the similitude after the time t."""
        s = self._similitude
        space = s.base_space
        return space.similitude_from_bivector(space.bivector(self._w * t), math.exp(self._sigma * t)).compose(s)

    def __repr__(self) -> str:
        return f"QuadraticSimilitudeRate(relative_scale_rate={self._sigma:g}, |bivector_rate|={np.linalg.norm(self._w):g})"


def complement_basis(subspace) -> np.ndarray:
    """An orthonormal basis of the Euclidean complement of the span, as columns."""
    q = subspace.basis_matrix
    n, k = q.shape
    if k == 0:
        return np.eye(n)
    full, _ = sla.qr(q)
    return full[:, k:]


def skew_from_coordinates(c: np.ndarray, n: int) -> np.ndarray:
    """The skew-symmetric matrix whose entries above the diagonal are given row by row."""
    if c.shape[0] != n * (n - 1) // 2:
        raise ValueError(f"expected {n * (n - 1) // 2} bivector coordinates, got {c.shape[0]}")
    m = np.zeros((n, n))
    m[np.triu_indices(n, 1)] = c
    return m - m.T


__all__ = ["QuadraticSimilitudeRate", "QuadraticSubspaceRate", "complement_basis", "skew_from_coordinates"]
