"""Symmetric bilinear forms on R^n, the metric of a finite-dimensional :class:`GeometricAlgebra`.

The form is stored as its symmetric metric matrix ``M``, so that ``B(u, v) = u^T M v`` and
``Q(v) = B(v, v)``. Any symmetric matrix is allowed: definite, indefinite, degenerate, not diagonal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Tolerances:
    """Absolute and relative tolerances.

    zero:
        Exact-zero tests, such as an eigenvalue of the metric counting as zero
        or a vector counting as the zero vector.
    equivalence:
        Relative tests, such as the symmetry check of the metric matrix and
        the isotropy (null) test of a non-zero vector.
    """

    zero: float = 1e-12
    equivalence: float = 1e-10

    def __post_init__(self) -> None:
        if not (self.zero > 0 and self.equivalence > 0):
            raise ValueError("tolerances must be positive")

    @classmethod
    def from_dimensions(cls, n: int) -> "Tolerances":
        """Defaults that scale mildly with the dimension ``n``."""
        if n < 0:
            raise ValueError("dimension must be non-negative")
        scale = max(1, n)
        return cls(zero=1e-12 * scale, equivalence=1e-10 * scale)


class Signature(NamedTuple):
    """Inertia of the metric: counts of positive, negative and zero eigenvalues."""

    p: int
    q: int
    r: int

    @property
    def dimension(self) -> int:
        """The dimension n of the space."""
        return self.p + self.q + self.r


class QuadraticForm:
    """A real vector space with a symmetric bilinear form.

    Instances are immutable: the metric matrix is copied on construction and
    returned as a read-only view.
    """

    __slots__ = ("_metric", "_tolerances", "_signature", "_is_diagonal")

    def __init__(self, metric: ArrayLike, tolerances: Tolerances | None = None) -> None:
        m = np.array(metric, dtype=np.float64)
        if m.ndim != 2 or m.shape[0] != m.shape[1]:
            raise ValueError(f"metric must be a square matrix, got shape {m.shape}")
        n = m.shape[0]
        tol = tolerances if tolerances is not None else Tolerances.from_dimensions(n)

        scale = max(1.0, float(np.max(np.abs(m)))) if n else 1.0
        if not np.allclose(m, m.T, rtol=0.0, atol=tol.equivalence * scale):
            raise ValueError("metric matrix must be symmetric")
        m = 0.5 * (m + m.T)  # remove round-off asymmetry
        m.setflags(write=False)

        self._metric: FloatArray = m
        self._tolerances = tol
        self._is_diagonal = bool(np.count_nonzero(m - np.diag(np.diag(m))) == 0)
        self._signature = self._compute_signature()

    # ------------------------------------------------------------------ factories

    @classmethod
    def from_metric(cls, metric: ArrayLike, tolerances: Tolerances | None = None) -> "QuadraticForm":
        """A space from an arbitrary symmetric metric matrix (C# ``SylvesterQuadraticForm``)."""
        return cls(metric, tolerances)

    @classmethod
    def from_diagonal(cls, diagonal: Sequence[float], tolerances: Tolerances | None = None) -> "QuadraticForm":
        """A space with metric ``diag(diagonal)``."""
        return cls(np.diag(np.asarray(diagonal, dtype=np.float64)), tolerances)

    @classmethod
    def from_signature(cls, p: int, q: int = 0, r: int = 0) -> "QuadraticForm":
        """Canonical metric ``diag(+1 * p, -1 * q, 0 * r)``."""
        if min(p, q, r) < 0:
            raise ValueError("signature counts must be non-negative")
        return cls.from_diagonal([1.0] * p + [-1.0] * q + [0.0] * r)

    @classmethod
    def euclidean(cls, n: int) -> "QuadraticForm":
        """``diag(1, ..., 1)``."""
        return cls.from_signature(n)

    @classmethod
    def anti_euclidean(cls, n: int) -> "QuadraticForm":
        """``diag(-1, ..., -1)``."""
        return cls.from_signature(0, n)

    @classmethod
    def semi_euclidean(cls, p: int, q: int) -> "QuadraticForm":
        """``diag(+1 * p, -1 * q)``."""
        return cls.from_signature(p, q)

    @classmethod
    def minkowski(cls, n: int) -> "QuadraticForm":
        """``diag(1, ..., 1, -1)``: the last axis is time-like."""
        _require_positive(n)
        return cls.from_diagonal([1.0] * (n - 1) + [-1.0])

    @classmethod
    def lorentzian(cls, n: int) -> "QuadraticForm":
        """``diag(1, -1, ..., -1)``: the first axis is time-like."""
        _require_positive(n)
        return cls.from_diagonal([1.0] + [-1.0] * (n - 1))

    @classmethod
    def galilean(cls, n: int) -> "QuadraticForm":
        """``diag(1, ..., 1, 0)``: degenerate in the last axis."""
        _require_positive(n)
        return cls.from_diagonal([1.0] * (n - 1) + [0.0])

    # ----------------------------------------------------------------- properties

    @property
    def dimension(self) -> int:
        """The dimension n of the space."""
        return self._metric.shape[0]

    @property
    def tolerances(self) -> Tolerances:
        """The tolerances of the rank and null tests."""
        return self._tolerances

    @property
    def metric(self) -> FloatArray:
        """Read-only metric matrix ``M``."""
        return self._metric

    @property
    def signature(self) -> Signature:
        """The inertia (p, q, r) of the metric."""
        return self._signature

    @property
    def is_diagonal(self) -> bool:
        """True if M is diagonal."""
        return self._is_diagonal

    @property
    def is_degenerate(self) -> bool:
        """True if M is singular."""
        return self._signature.r > 0

    @property
    def is_euclidean(self) -> bool:
        """True if M is the identity."""
        return self._is_diagonal and bool(np.all(np.diag(self._metric) == 1.0))

    @property
    def is_positive_definite(self) -> bool:
        """True if all eigenvalues of M are positive."""
        return self._signature.p == self.dimension

    @property
    def is_minkowski(self) -> bool:
        """True for any metric of inertia ``(n-1, 1, 0)`` with ``n >= 2``."""
        s = self._signature
        return self.dimension >= 2 and s.q == 1 and s.r == 0

    # ------------------------------------------------------------ bilinear form

    def bilinear_form(self, u: ArrayLike, v: ArrayLike) -> float:
        """``B(u, v) = u^T M v``."""
        return float(self._vec(u) @ self._metric @ self._vec(v))

    inner_product = bilinear_form

    def norm_squared(self, v: ArrayLike) -> float:
        """The quadratic form ``Q(v) = B(v, v)``; may be negative or zero."""
        x = self._vec(v)
        return float(x @ self._metric @ x)

    def norm(self, v: ArrayLike) -> float:
        """``sqrt(|Q(v)|)``."""
        return float(np.sqrt(abs(self.norm_squared(v))))

    def distance_squared(self, u: ArrayLike, v: ArrayLike) -> float:
        """``Q(u - v)``."""
        return self.norm_squared(self._vec(u) - self._vec(v))

    def distance(self, u: ArrayLike, v: ArrayLike) -> float:
        """``sqrt(|Q(u - v)|)``."""
        return float(np.sqrt(abs(self.distance_squared(u, v))))

    def is_null_vector(self, v: ArrayLike) -> bool:
        """True when ``Q(v)`` is zero relative to the size of ``v`` and of ``M``.

        The zero vector counts as null, matching the C# ``IsNullVector``.
        """
        x = self._vec(v)
        e2 = float(x @ x)
        if e2 <= self._tolerances.zero**2:
            return True
        return abs(self.norm_squared(x)) <= self._tolerances.equivalence * self._metric_scale() * e2

    def metric_weighted_vector(self, v: ArrayLike) -> FloatArray:
        """``M v`` (lowers the index of ``v``)."""
        return self._metric @ self._vec(v)

    def gram_matrix(self, basis: ArrayLike) -> FloatArray:
        """``B^T M B`` for column vectors ``B``, made exactly symmetric."""
        b = self._columns(basis)
        g = b.T @ self._metric @ b
        return 0.5 * (g + g.T)

    def reciprocal_frame(self, frame: ArrayLike) -> FloatArray:
        """``F (F^T M F)^+``: columns ``f^i`` with ``B(f^i, f_j) = delta_ij`` on a non-degenerate span."""
        f = self._columns(frame)
        return f @ np.linalg.pinv(self.gram_matrix(f), rcond=self._tolerances.zero, hermitian=True)

    def basis_vector(self, i: int) -> FloatArray:
        """The i-th coordinate vector."""
        if not 0 <= i < self.dimension:
            raise IndexError(f"basis index {i} out of range for dimension {self.dimension}")
        e = np.zeros(self.dimension)
        e[i] = 1.0
        return e

    # ------------------------------------------------------------- dunder methods

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QuadraticForm):
            return NotImplemented
        return self._metric.shape == other._metric.shape and bool(np.array_equal(self._metric, other._metric))

    def __hash__(self) -> int:
        return hash((self._metric.shape, self._metric.tobytes()))

    def __repr__(self) -> str:
        if self._is_diagonal:
            return f"QuadraticForm.from_diagonal({np.diag(self._metric).tolist()})"
        return f"QuadraticForm.from_metric({self._metric.tolist()})"

    # ------------------------------------------------------------------- helpers

    def _metric_scale(self) -> float:
        return max(1.0, float(np.max(np.abs(self._metric)))) if self.dimension else 1.0

    def _compute_signature(self) -> Signature:
        if self.dimension == 0:
            return Signature(0, 0, 0)
        eig = np.diag(self._metric) if self._is_diagonal else np.linalg.eigvalsh(self._metric)
        cut = self._tolerances.zero * self._metric_scale()
        return Signature(int(np.sum(eig > cut)), int(np.sum(eig < -cut)), int(np.sum(np.abs(eig) <= cut)))

    def _vec(self, v: ArrayLike) -> FloatArray:
        x = np.asarray(v, dtype=np.float64)
        if x.shape != (self.dimension,):
            raise ValueError(f"expected a vector of length {self.dimension}, got shape {x.shape}")
        return x

    def _columns(self, b: ArrayLike) -> FloatArray:
        x = np.asarray(b, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[0] != self.dimension:
            raise ValueError(f"expected a matrix with {self.dimension} rows, got shape {x.shape}")
        return x


def _require_positive(n: int) -> None:
    if n < 1:
        raise ValueError("dimension must be at least 1")
