"""Port of ``Spaces/WittQuadraticSpace.cs``: a non-degenerate metric of signature ``(p, q)`` in the
Witt basis

    M = diag([[0, 1], [1, 0]] × r, ±1 × t),   r = min(p, q),  t = |p − q|,

i.e. ``r`` hyperbolic null pairs followed by a definite tail of sign ``+1`` (``p ≥ q``) or ``−1``.
``M = M⁻¹``. The Hadamard map ``H`` carries the Witt coordinates to the canonical space
``diag(+1 × r, tail, −1 × r)`` (C# ``CanonicalQuadraticSpace.FromSignature(p, q, 0)``); every metric
algorithm that needs the spectrum (exp, log, factorization, blades) runs there and is mapped back.

The coordinate transforms keep the C# arithmetic exactly: ``(a + b)·(1/√2)`` and ``(a − b)·(1/√2)``.
"""

from __future__ import annotations

import math

import numpy as np

from ..kernels.determinants import DeterminantData
from ..kernels import linalg as la
from ..kernels import utils as U
from ..tolerances import NumericalLinearAlgebraTolerances
from .canonical import CanonicalQuadraticSpace
from .quadratic import QuadraticSpace
from .quadratic_base import QuadraticSpaceMetricMatrixKind

INV_SQRT2 = 0.70710678118654752440


def _tol(dimensions: int, tolerances) -> NumericalLinearAlgebraTolerances:
    if tolerances is None:
        return NumericalLinearAlgebraTolerances.from_dimensions(dimensions)
    if isinstance(tolerances, (int, float)):
        return NumericalLinearAlgebraTolerances.from_dimensions(dimensions, float(tolerances))
    return tolerances.set_dimensions(dimensions)


class WittQuadraticSpace(QuadraticSpace):
    # ------------------------------------------------------------------------------ factories
    @classmethod
    def euclidean(cls, dimensions: int, tolerances=None) -> "WittQuadraticSpace":
        return cls(dimensions, 0, _tol(dimensions, tolerances))

    @classmethod
    def minkowski(cls, dimensions: int, tolerances=None) -> "WittQuadraticSpace":
        return cls(dimensions - 1, 1, _tol(dimensions, tolerances))

    @classmethod
    def witt(cls, positive_dimensions: int, negative_dimensions: int, tolerances=None) -> "WittQuadraticSpace":
        return cls(positive_dimensions, negative_dimensions, _tol(positive_dimensions + negative_dimensions, tolerances))

    # Factories with the names used by the canonical and Sylvester families (same signatures).
    @classmethod
    def anti_euclidean(cls, dimensions: int, tolerances=None) -> "WittQuadraticSpace":
        return cls(0, dimensions, _tol(dimensions, tolerances))

    @classmethod
    def lorentzian(cls, dimensions: int, tolerances=None) -> "WittQuadraticSpace":
        """Signature ``(1, n − 1)``, the metric of ``CanonicalQuadraticSpace.lorentzian(n)``."""
        return cls(1, dimensions - 1, _tol(dimensions, tolerances))

    @classmethod
    def semi_euclidean(cls, p: int, q: int, tolerances=None) -> "WittQuadraticSpace":
        if p < 1 or q < 1:
            raise ValueError("p and q must be at least 1 (use euclidean/anti_euclidean "
                             "for a definite metric).")
        return cls(p, q, _tol(p + q, tolerances))

    @classmethod
    def from_signature(cls, p: int, q: int, r: int = 0, tolerances=None) -> "WittQuadraticSpace":
        """Signature ``(p, q)``; Witt spaces are non-degenerate, so ``r`` must be 0."""
        if r != 0:
            raise ValueError("A Witt space is non-degenerate (r must be 0); use the canonical or "
                             "Sylvester family for a degenerate metric.")
        return cls(p, q, _tol(p + q, tolerances))

    # ------------------------------------------------------------------------------ construction
    def __init__(self, positive_dimensions: int, negative_dimensions: int, tolerances=None) -> None:
        if negative_dimensions < 0:
            raise ValueError("negativeDimensions")
        if positive_dimensions < 0:
            raise ValueError("positiveDimensions")
        if positive_dimensions == 0 and negative_dimensions == 0:
            raise ValueError("At least one dimension must be positive.")
        n = positive_dimensions + negative_dimensions
        super().__init__(n, _tol(n, tolerances))
        self._p = int(positive_dimensions)
        self._q = int(negative_dimensions)
        self._r = min(self._p, self._q)
        self._t = abs(self._p - self._q)
        self._tail_sign = 1.0 if self._p >= self._q else -1.0
        m = np.zeros((n, n))
        for i in range(self._r):
            m[2 * i, 2 * i + 1] = 1.0
            m[2 * i + 1, 2 * i] = 1.0
        for i in range(self._t):
            m[2 * self._r + i, 2 * self._r + i] = self._tail_sign
        m.setflags(write=False)
        self._metric = m
        self._canonical = None
        self._hadamard = None
        self._hadamard_inverse = None

    def __repr__(self) -> str:
        return f"WittQuadraticSpace(p={self._p}, q={self._q})"

    # ------------------------------------------------------------------------------ properties
    positive_dimensions = property(lambda self: self._p)
    negative_dimensions = property(lambda self: self._q)
    null_pair_count = property(lambda self: self._r)
    tail_dimensions = property(lambda self: self._t)
    euclidean_dimensions = property(lambda self: self._t)
    tail_sign = property(lambda self: self._tail_sign)

    @property
    def canonical_space(self) -> CanonicalQuadraticSpace:
        if self._canonical is None:
            self._canonical = self.to_canonical_space()
        return self._canonical

    @property
    def metric_matrix_kind(self):
        return QuadraticSpaceMetricMatrixKind.WITT

    @property
    def metric_matrix(self) -> np.ndarray:
        return self._metric

    @property
    def metric_matrix_inverse(self) -> np.ndarray:
        return self._metric

    @property
    def metric_matrix_determinant(self):
        return DeterminantData(1.0 if self._q % 2 == 0 else -1.0)

    is_positive_definite = property(lambda self: self._q == 0)
    is_negative_definite = property(lambda self: self._p == 0)
    is_definite = property(lambda self: self._q == 0 or self._p == 0)
    is_euclidean = property(lambda self: self._q == 0)
    is_galilean = property(lambda self: False)
    is_minkowski = property(lambda self: self._r == 0 and self._p == 0 and self.dimensions == 1)
    signature = property(lambda self: (self._p, self._q, 0))
    is_diagonal = property(lambda self: self._r == 0)
    is_canonical = property(lambda self: self._r == 0)
    is_pseudo_euclidean = property(lambda self: True)

    # ------------------------------------------------------------------------------ coordinate maps
    def _witt_to_canonical(self, x: np.ndarray) -> np.ndarray:
        """Row transform ``Hᵀ·x`` on the leading axis (vector or column block)."""
        r, t = self._r, self._t
        y = np.empty_like(x, dtype=np.float64)
        a, b = x[0 : 2 * r : 2], x[1 : 2 * r : 2]
        y[:r] = (a + b) * INV_SQRT2
        y[r + t :] = (a - b) * INV_SQRT2
        y[r : r + t] = x[2 * r : 2 * r + t]
        return y

    def _canonical_to_witt(self, x: np.ndarray) -> np.ndarray:
        """Row transform ``H·x`` on the leading axis."""
        r, t = self._r, self._t
        y = np.empty_like(x, dtype=np.float64)
        a, b = x[:r], x[r + t :]
        y[0 : 2 * r : 2] = (a + b) * INV_SQRT2
        y[1 : 2 * r : 2] = (a - b) * INV_SQRT2
        y[2 * r :] = x[r : r + t]
        return y

    def map_matrix_to_canonical(self, matrix) -> np.ndarray:
        """``Hᵀ·A·H``: rows then columns, as C# ``MapMatrixToCanonical``."""
        a = np.asarray(U.as_matrix(matrix), dtype=np.float64)
        rows = self._witt_to_canonical(a)
        return self._witt_to_canonical(rows.T).T.copy()

    def map_matrix_from_canonical(self, matrix) -> np.ndarray:
        """``H·A·Hᵀ``."""
        a = np.asarray(U.as_matrix(matrix), dtype=np.float64)
        rows = self._canonical_to_witt(a)
        return self._canonical_to_witt(rows.T).T.copy()

    def map_column_vectors_to_canonical(self, columns) -> np.ndarray:
        c = U.as_matrix(columns)
        if c.shape[0] != self.dimensions:
            raise ValueError("Row count must match the space dimensions.")
        return self._witt_to_canonical(c)

    def map_column_vectors_from_canonical(self, columns) -> np.ndarray:
        c = U.as_matrix(columns)
        if c.shape[0] != self.dimensions:
            raise ValueError("Row count must match the space dimensions.")
        return self._canonical_to_witt(c)

    # names shared with the Sylvester family (the canonical space is the "base" space of both)
    base_metric_space = property(lambda self: self.canonical_space)

    def map_vector_to_base_space(self, v) -> np.ndarray:
        return self.map_vector_to_canonical(v)

    def map_vector_from_base_space(self, v) -> np.ndarray:
        return self.map_vector_from_canonical(v)

    def map_column_vectors_to_base_space(self, columns) -> np.ndarray:
        return self.map_column_vectors_to_canonical(columns)

    def map_column_vectors_from_base_space(self, columns) -> np.ndarray:
        return self.map_column_vectors_from_canonical(columns)

    def map_vector_to_canonical(self, v) -> np.ndarray:
        return self._witt_to_canonical(U.as_vector(v, self.dimensions))

    def map_vector_from_canonical(self, v) -> np.ndarray:
        return self._canonical_to_witt(U.as_vector(v, self.dimensions))

    # names shared with the Sylvester space (the canonical space is the "base" space here)
    map_to_diagonal = lambda self, x: self.map_vector_to_canonical(x) if np.ndim(x) == 1 else self.map_column_vectors_to_canonical(x)  # noqa: E731
    map_from_diagonal = lambda self, x: self.map_vector_from_canonical(x) if np.ndim(x) == 1 else self.map_column_vectors_from_canonical(x)  # noqa: E731

    def _from_canonical_similitude(self, canonical):
        normals = canonical.reflection_vectors_matrix
        if normals.shape[1] == 0:
            return self.identity_similitude(canonical.scaling_factor)
        return self.similitude(self._canonical_to_witt(normals), canonical.scaling_factor)

    # ------------------------------------------------------------------------------ metric kernels
    def _apply_metric_rows(self, x: np.ndarray) -> np.ndarray:
        """``M·x`` on the leading axis: swap each null pair, negate a negative tail."""
        r = self._r
        y = np.array(x, dtype=np.float64, copy=True)
        y[0 : 2 * r : 2], y[1 : 2 * r : 2] = x[1 : 2 * r : 2], x[0 : 2 * r : 2]
        if self._tail_sign < 0:
            y[2 * r :] = -y[2 * r :]
        return y

    def right_multiply_by_metric(self, matrix) -> np.ndarray:
        """``A·M``: swap column pairs, negate a negative tail's columns."""
        return self._apply_metric_rows(np.asarray(U.as_matrix(matrix), dtype=np.float64).T).T.copy()

    def transpose_metric_multiply(self, a, b) -> np.ndarray:
        """``Aᵀ·M·B`` with the C# summation order (pairs first, then the tail)."""
        a = U.as_matrix(a)
        n, r = self.dimensions, self._r
        vec = np.ndim(b) == 1
        bm = U.as_matrix(b[:, None] if vec else b)
        if a.shape[0] != n or bm.shape[0] != n:
            raise ValueError("Row counts must match Dimensions.")
        out = np.empty((a.shape[1], bm.shape[1]))
        for i in range(a.shape[1]):
            for j in range(bm.shape[1]):
                s = 0.0
                for pp in range(r):
                    idx = 2 * pp
                    s += a[idx, i] * bm[idx + 1, j] + a[idx + 1, i] * bm[idx, j]
                if self._tail_sign > 0:
                    for k in range(2 * r, n):
                        s += a[k, i] * bm[k, j]
                else:
                    for k in range(2 * r, n):
                        s -= a[k, i] * bm[k, j]
                out[i, j] = s
        return out[:, 0] if vec else out

    def transpose_multiply_metric(self, a) -> np.ndarray:
        """``Aᵀ·M`` (``p × n``): pair columns swapped, tail columns negated when ``TailSign < 0``."""
        a = U.as_matrix(a)
        if a.shape[0] != self.dimensions:
            raise ValueError("A row count must equal Dimensions.")
        return self._apply_metric_rows(a).T.copy()

    def apply_metric_in_place_to_columns(self, m: np.ndarray) -> None:
        """``m ← M·m`` in place."""
        m[...] = self._apply_metric_rows(m)

    def right_multiply_by_metric_in_place(self, m: np.ndarray) -> None:
        """``m ← m·M`` in place."""
        m[...] = self.right_multiply_by_metric(m)

    def apply_metric_in_place(self, values: np.ndarray) -> None:
        """``v ← M·v`` in place."""
        values[...] = self._apply_metric_rows(values)

    def enforce_witt_metric_skew_symmetry(self, generator) -> np.ndarray:
        """Project ``L`` onto the metric-skew generators: ``K = L·M``, ``K ← ½(K − Kᵀ)``, ``L = K·M``.

        The C# extension ``EnforceWittMetricSkewSymmetryInPlace`` lives outside the QuadraticSpaces
        folder; this is its defining projection.
        """
        k = self.right_multiply_by_metric(generator)
        k = 0.5 * (k - k.T)
        return self.right_multiply_by_metric(k)

    # ------------------------------------------------------------------------------ metric
    def get_metric_coordinate_transform(self):
        return np.eye(self.dimensions) if self.is_positive_definite else None

    def is_isometry_in_exp_image(self, isometry) -> bool:
        if self._r == 0:
            return self._is_isometry_in_exp_image_core(isometry, True)
        return self.canonical_space.is_isometry_in_exp_image(self.map_matrix_to_canonical(isometry))

    def exp_of_isometry_generator_core(self, generator) -> np.ndarray:
        if generator is None:
            raise ValueError("generator")
        return self.map_matrix_from_canonical(self.canonical_space.exp_of_generator_core(self.map_matrix_to_canonical(generator)))

    def is_valid(self) -> bool:
        return True

    def is_same_metric(self, metric) -> bool:
        if metric is self:
            return True
        return (
            isinstance(metric, WittQuadraticSpace)
            and metric.dimensions == self.dimensions
            and metric._p == self._p
            and metric._q == self._q
        )

    def metric_matrix_item(self, i: int, j: int) -> float:
        n = self.dimensions
        if not (0 <= i < n and 0 <= j < n):
            raise IndexError("Index out of range.")
        if i < 2 * self._r:
            return 1.0 if (i ^ 1) == j else 0.0
        return self._tail_sign if i == j else 0.0

    def metric_matrix_diagonal_item(self, i: int) -> float:
        if not 0 <= i < self.dimensions:
            raise IndexError("Index out of range.")
        return 0.0 if i < 2 * self._r else self._tail_sign

    def get_metric_matrix_diagonal(self) -> np.ndarray:
        d = np.zeros(self.dimensions)
        d[2 * self._r :] = self._tail_sign
        return d

    def get_metric_weighted_vector(self, vector) -> np.ndarray:
        if vector is None:
            raise ValueError("vector")
        return self._apply_metric_rows(U.as_vector(vector))

    def get_metric_weighted_column_vectors(self, column_vector_matrix) -> np.ndarray:
        if column_vector_matrix is None:
            raise ValueError("columnVectorMatrix")
        return self._apply_metric_rows(U.as_matrix(column_vector_matrix))

    def _check_pair(self, u, v):
        if u is None or v is None:
            raise ValueError("Vectors must not be None.")
        ua, va = U.as_vector(u), U.as_vector(v)
        n = self.dimensions
        if ua.shape[0] != n or va.shape[0] != n:
            raise ValueError("Vector dimension mismatch.")
        return ua, va

    def inner_product(self, u, v) -> float:
        ua, va = self._check_pair(u, v)
        return U.dot(ua, U.apply_witt_metric(va, self._r, self._tail_sign))

    def norm_squared(self, v) -> float:
        return self.inner_product(v, v)

    def distance_squared(self, u, v) -> float:
        ua, va = self._check_pair(u, v)
        w = ua - va
        return U.dot(w, U.apply_witt_metric(w, self._r, self._tail_sign))

    def inverse_pseudoscalar_weight(self) -> float:
        det_inverse = 1.0 if (self._q & 1) == 0 else -1.0
        return -det_inverse if U.reverse_is_negative_of_grade(self.dimensions) else det_inverse

    # ------------------------------------------------------------------------------ elements
    @staticmethod
    def _subspace_type():
        from ..subspaces.witt import WittSubspace

        return WittSubspace

    def scalar(self, weight: float = 1.0):
        return self._subspace_type()(self, np.zeros((self.dimensions, 0)), weight, True)

    def pseudoscalar(self, weight: float = 1.0):
        return self._subspace_type()(self, np.eye(self.dimensions), weight, True)

    def _create_subspace(self, basis, weight: float, assume_orthonormal: bool):
        return self._subspace_type()(self, basis, weight, assume_orthonormal)

    def bivector_from_coefficients_matrix(self, coefficient_matrix):
        from ..bivectors.witt import WittBivector

        return WittBivector(self, coefficient_matrix)

    def similitude(self, normal_vectors, scaling_factor: float = 1.0):
        from ..similitudes.witt import WittSimilitude

        return WittSimilitude(self, normal_vectors, scaling_factor)

    # ------------------------------------------------------------------------------ generators
    def bivector_isometry_generator_from_coefficients_matrix(self, bivector) -> np.ndarray:
        return self.right_multiply_by_metric(bivector)

    def bivector_coefficients_from_isometry_generator_matrix(self, bivector) -> np.ndarray:
        if bivector is None:
            raise ValueError("bivector")
        n = self.dimensions
        b = U.as_matrix(bivector)
        if b.shape != (n, n):
            raise ValueError("Matrix must be square and match the space dimensions.")
        k = self.right_multiply_by_metric(b)
        c = 0.5 * (k - k.T)
        np.fill_diagonal(c, 0.0)
        # C# writes c_ij = ½(k_ij − k_ji) for i < j and c_ji = −c_ij (exact negation)
        iu = np.triu_indices(n, 1)
        c[iu[1], iu[0]] = -c[iu]
        return c

    def bivector_isometry_generator_matrix_from_rotor_matrix(self, rotor) -> np.ndarray:
        if rotor is None:
            raise ValueError("rotor")
        n = self.dimensions
        r = U.as_matrix(rotor)
        if r.shape != (n, n):
            raise ValueError("Rotor matrix must match the space dimensions.")
        canonical_log = self.canonical_space.bivector_isometry_generator_matrix_from_rotor_matrix(self.map_matrix_to_canonical(r))
        return self.enforce_witt_metric_skew_symmetry(self.map_matrix_from_canonical(canonical_log))

    # ------------------------------------------------------------------------------ similitudes
    def similitude_from_bivector_isometry_generator_matrix(self, bivector):
        if bivector is None:
            raise ValueError("bivector")
        l = U.as_matrix(bivector)
        n = self.dimensions
        if l.shape != (n, n):
            raise ValueError("Matrix must be square and match the space dimensions.")
        if not self.is_metric_skew_symmetric(l):
            raise ValueError("Matrix is not a bivector isometry generator (metric skew-symmetric) of this space.")
        canon_rotor = self.canonical_space.exp_of_generator_core(self.map_matrix_to_canonical(l))
        return self._from_canonical_similitude(self.canonical_space.similitude_from_isometry_core(canon_rotor, 1.0))

    def similitude_from_isometry_matrix(self, matrix, scaling_factor: float):
        if matrix is None:
            raise ValueError("matrix")
        a = U.as_matrix(matrix)
        n = self.dimensions
        if a.shape != (n, n):
            raise ValueError("Matrix must be square and match the space dimensions.")
        if not math.isfinite(scaling_factor):
            raise ValueError("Scaling factor must be finite.")
        if not self.is_metric_isometry(a):
            raise ValueError("Matrix is not a metric isometry of this space.")
        return self._from_canonical_similitude(
            self.canonical_space.similitude_from_isometry_core(self.map_matrix_to_canonical(a), scaling_factor)
        )

    def similitude_from_bivector_coefficients_matrix(self, bivector):
        if bivector is None:
            raise ValueError("bivector")
        c = np.array(U.as_matrix(bivector), dtype=np.float64)
        n = self.dimensions
        if c.shape != (n, n):
            raise ValueError("Bivector matrix must match the space dimensions.")
        if not U.is_near_skew_symmetric(c, self.tolerances.zero):
            raise ValueError("Not skew-symmetric.")
        c = la.enforce_skew_symmetry(c)
        generator = self.right_multiply_by_metric(c)
        canon_rotor = self.canonical_space.exp_of_generator_core(self.map_matrix_to_canonical(generator))
        return self._from_canonical_similitude(self.canonical_space.similitude_from_isometry_core(canon_rotor, 1.0))

    def get_invariant_eigenspaces(self, linear_map) -> dict:
        return self.get_generalized_eigenspaces(linear_map)

    # ------------------------------------------------------------------------------ random
    def random_orthonormal_matrix(self, rng=None, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        return self.map_matrix_from_canonical(self.canonical_space.random_orthonormal_matrix(rng, min_value, max_value))

    def random_bivector_isometry_generator_matrix(self, rng, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        c = la.random_skew_matrix(rng, self.dimensions, min_value, max_value)
        return self.right_multiply_by_metric(c)

    def random_bivector_matrix(self, rng, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        return self.random_bivector_isometry_generator_matrix(rng, min_value, max_value)

    # ------------------------------------------------------------------------------ conversions
    def to_canonical_space(self) -> CanonicalQuadraticSpace:
        return CanonicalQuadraticSpace.from_signature(self._p, self._q, 0, self.tolerances)

    def get_hadamard_matrix(self) -> np.ndarray:
        if self._hadamard is None:
            n, r, t = self.dimensions, self._r, self._t
            h = np.zeros((n, n))
            for c in range(r):
                h[2 * c, c] = INV_SQRT2
                h[2 * c + 1, c] = INV_SQRT2
            for c in range(t):
                h[2 * r + c, r + c] = 1.0
            for c in range(r):
                h[2 * c, r + t + c] = INV_SQRT2
                h[2 * c + 1, r + t + c] = -INV_SQRT2
            h.setflags(write=False)
            self._hadamard = h
        return self._hadamard

    def get_hadamard_matrix_inverse(self) -> np.ndarray:
        if self._hadamard_inverse is None:
            hi = np.array(self.get_hadamard_matrix().T)
            hi.setflags(write=False)
            self._hadamard_inverse = hi
        return self._hadamard_inverse

    def to_sylvester_space(self, orthogonal_matrix=None):
        from .sylvester import SylvesterQuadraticSpace

        metric_space = self.to_canonical_space()
        if orthogonal_matrix is None:
            return SylvesterQuadraticSpace.sylvester(metric_space, self.get_hadamard_matrix())
        u = U.as_matrix(orthogonal_matrix)
        n, r, t = self.dimensions, self._r, self._t
        if u.shape != (n, n):
            raise ValueError("Orthogonal matrix must match the space dimensions.")
        q = np.empty((n, n))
        a, b = u[:, 0 : 2 * r : 2], u[:, 1 : 2 * r : 2]
        q[:, :r] = (a + b) * INV_SQRT2
        q[:, r + t :] = (a - b) * INV_SQRT2
        q[:, r : r + t] = u[:, 2 * r : 2 * r + t]
        return SylvesterQuadraticSpace.sylvester(metric_space, q)

    # Grassmann-style aliases used by the shared evaluators
    def is_isometry(self, matrix) -> bool:
        return self.is_metric_isometry(matrix)

    def is_anti_isometry(self, matrix) -> bool:
        return self.is_anti_isometry_map(matrix)

    def is_similarity(self, matrix):
        return self.is_similarity_map(matrix)

    def is_skew_symmetric(self, matrix) -> bool:
        return self.is_metric_skew_symmetric(matrix)

    def is_orthonormal(self, basis) -> bool:
        return self.is_metric_orthonormal(basis)


__all__ = ["WittQuadraticSpace", "INV_SQRT2"]
