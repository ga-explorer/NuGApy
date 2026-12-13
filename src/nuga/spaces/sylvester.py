"""Port of ``Spaces/SylvesterQuadraticSpace.cs``: a general symmetric metric written as

    M = Q · diag(s ⊙ η) · Qᵀ

with ``Q`` orthogonal, ``s > 0`` the squared scalings and ``η ∈ {−1, 0, +1}ⁿ`` the signature of the
base :class:`CanonicalQuadraticSpace`. The maps ``T = diag(√s)·Qᵀ`` (to the base space) and
``T⁻¹ = Q·diag(1/√s)`` (from it) carry every metric algorithm (exp, log, reflections,
factorization, blade decomposition) to the diagonal base and back.

MathNet ``Evd(Symmetric)`` is replaced by :func:`numpy.linalg.eigh` (ascending eigenvalues, as
MathNet). ``SymmetricMultiply`` / ``SymmetricCongruence`` keep the C# lane order bit for bit.
"""

from __future__ import annotations

import math

import numpy as np

from ..kernels import linalg as la
from ..kernels import utils as U
from ..tolerances import NumericalLinearAlgebraTolerances
from .canonical import CanonicalQuadraticSpace
from .quadratic import QuadraticSpace
from .quadratic_base import QuadraticSpaceMetricMatrixKind


def _tol(dimensions: int, tolerances) -> NumericalLinearAlgebraTolerances:
    if tolerances is None:
        return NumericalLinearAlgebraTolerances.from_dimensions(dimensions)
    if isinstance(tolerances, (int, float)):
        return NumericalLinearAlgebraTolerances.from_dimensions(dimensions, float(tolerances))
    return tolerances.set_dimensions(dimensions)


def _normalize_column_signs(frame: np.ndarray) -> np.ndarray:
    """A8: make the largest-|entry| of each column positive, unconditionally, so the
    basis (and Q for repeated eigenvalues) no longer depends on LAPACK sign choices."""
    frame = np.array(frame, dtype=np.float64)
    for c in range(frame.shape[1]):
        r = int(np.argmax(np.abs(frame[:, c])))
        if frame[r, c] < 0.0:
            frame[:, c] = -frame[:, c]
    return frame


def _is_square_orthogonal(q: np.ndarray, tol: float) -> bool:
    n = q.shape[0]
    if q.shape != (n, n) or not np.all(np.isfinite(q)):
        return False
    return U.max_abs(q.T @ q - np.eye(n)) <= tol


def _is_prefix_all_positive(pattern) -> bool:
    return all(p == 1 for p in pattern[:-1])


class SylvesterQuadraticSpace(QuadraticSpace):
    # ------------------------------------------------------------------------------ factories
    @classmethod
    def _wrap(cls, base: CanonicalQuadraticSpace, tolerances=None) -> "SylvesterQuadraticSpace":
        n = base.dimensions
        tol = base.tolerances if tolerances is None else _tol(n, tolerances)
        return cls(base, np.ones(n), np.eye(n), tol)

    @classmethod
    def euclidean(cls, dimensions: int, tolerances=None):
        return cls._wrap(CanonicalQuadraticSpace.euclidean(dimensions), tolerances)

    @classmethod
    def semi_euclidean(cls, p: int, q: int, tolerances=None):
        if p < 1 or q < 1:          # A5: was `p < 0 or q < 0`; matches CanonicalQuadraticSpace
            raise ValueError("p and q must be at least 1 (use euclidean/anti_euclidean "
                             "for a definite metric).")
        return cls._wrap(CanonicalQuadraticSpace.semi_euclidean(p, q), tolerances)

    @classmethod
    def minkowski(cls, dimensions: int, tolerances=None):
        return cls._wrap(CanonicalQuadraticSpace.minkowski(dimensions), tolerances)

    @classmethod
    def lorentzian(cls, dimensions: int, tolerances=None):
        return cls._wrap(CanonicalQuadraticSpace.lorentzian(dimensions), tolerances)

    @classmethod
    def galilean(cls, dimensions: int, tolerances=None):
        return cls._wrap(CanonicalQuadraticSpace.galilean(dimensions), tolerances)

    # Factories with the names used by the canonical and Witt families.
    @classmethod
    def anti_euclidean(cls, dimensions: int, tolerances=None):
        return cls._wrap(CanonicalQuadraticSpace.anti_euclidean(dimensions), tolerances)

    @classmethod
    def from_signature(cls, p: int, q: int, r: int = 0, tolerances=None):
        return cls._wrap(CanonicalQuadraticSpace.from_signature(p, q, r), tolerances)

    @classmethod
    def diagonal(cls, metric_matrix_diagonal, tolerances=None):
        """Diagonal space with M = diag(d). Deviation from C#: ``Diagonal(d)`` there wraps
        ``CanonicalQuadraticSpace.Canonical(d)`` directly, but a canonical space must hold entries in
        {-1, 0, +1} (C# ``Debug.Assert``), so any other value breaks M, M⁺, weighting and validity.
        Here the signs go to the canonical base and |d| (1 on zero entries) to the scaling vector, so
        M = diag(s∘η) = diag(d) exactly; for d in {-1, 0, +1} the result is identical to C#."""
        d = np.asarray(metric_matrix_diagonal, dtype=np.float64).ravel()
        if not np.all(np.isfinite(d)):
            raise ValueError("Metric diagonal entries must be finite.")
        n = d.shape[0]
        eta = np.sign(d)
        scaling = np.where(d == 0.0, 1.0, np.abs(d))
        base = CanonicalQuadraticSpace.canonical(eta)
        tol = base.tolerances if tolerances is None else _tol(n, tolerances)
        if np.all(scaling == 1.0):
            return cls._wrap(base, tolerances)
        return cls(CanonicalQuadraticSpace.canonical(eta, tol), scaling, np.eye(n), tol)

    @classmethod
    def sylvester(cls, *args, tolerances=None):
        """``sylvester(M[, tol])``, ``sylvester(base, Q)`` or ``sylvester(base, s, Q[, tol])``."""
        if args and isinstance(args[0], CanonicalQuadraticSpace):
            base = args[0]
            if len(args) == 2:
                n = base.dimensions
                return cls(base, np.ones(n), U.as_matrix(args[1]), base.tolerances if tolerances is None else _tol(n, tolerances))
            s, q = args[1], args[2]
            tol = args[3] if len(args) > 3 else tolerances
            return cls(base, np.asarray(s, dtype=np.float64), U.as_matrix(q), _tol(base.dimensions, tol))
        m = U.as_matrix(args[0])
        tol = args[1] if len(args) > 1 else tolerances
        return cls._from_metric_matrix(m, _tol(m.shape[0], tol))

    @classmethod
    def _from_metric_matrix(cls, metric_matrix: np.ndarray, tolerances: NumericalLinearAlgebraTolerances):
        m = np.array(metric_matrix, dtype=np.float64)
        n = m.shape[0]
        if m.shape != (n, n) or not np.all(np.isfinite(m)):
            raise ValueError("Metric matrix must be a finite square matrix.")
        sym = U.symmetrize(m)
        eigenvalues, frame = np.linalg.eigh(sym)
        eigenvalues = np.array(eigenvalues, dtype=np.float64)
        max_abs = float(np.max(np.abs(eigenvalues))) if n else 0.0
        if not math.isfinite(max_abs):
            raise RuntimeError("Spectral decomposition produced non-finite eigenvalues.")
        threshold = tolerances.zero * max_abs
        eigenvalues[np.abs(eigenvalues) <= threshold] = 0.0
        if not _is_square_orthogonal(frame, tolerances.zero):
            new_q = np.zeros((n, n))
            i = 0
            while i < n:
                j = i + 1
                while j < n and abs(eigenvalues[j] - eigenvalues[i]) <= threshold:
                    j += 1
                if j - i == 1:
                    new_q[:, i] = frame[:, i] / np.linalg.norm(frame[:, i])
                else:
                    qq, _ = np.linalg.qr(frame[:, i:j])
                    new_q[:, i:j] = qq[:, : j - i]
                i = j
            frame = new_q
        frame = _normalize_column_signs(frame)   # A8: unconditional, both branches
        signature = np.where(eigenvalues == 0.0, 0.0, np.sign(eigenvalues))
        scaling = np.where(eigenvalues == 0.0, 1.0, np.abs(eigenvalues))
        base = CanonicalQuadraticSpace.canonical(signature, tolerances)
        return cls(base, scaling, frame, tolerances)

    # ------------------------------------------------------------------------------ construction
    def __init__(self, base_metric_space: CanonicalQuadraticSpace, squared_scaling_vector, orthogonal_frame, tolerances) -> None:
        if base_metric_space is None or squared_scaling_vector is None or orthogonal_frame is None:
            raise ValueError("Arguments must not be None.")
        n = base_metric_space.dimensions
        super().__init__(n, tolerances)
        q = np.array(U.as_matrix(orthogonal_frame), dtype=np.float64)
        s = np.array(squared_scaling_vector, dtype=np.float64).ravel()
        if q.shape != (n, n):
            raise ValueError("orthogonalFrame must be the same dimension as base metric space")
        if not _is_square_orthogonal(q, self.tolerances.zero):
            raise ValueError("orthogonalFrame must be an orthogonal matrix")
        if s.shape[0] != n:
            raise ValueError("squaredScalingVector must be the same dimension as base metric space")
        if np.any(~(s > 0.0)) or np.any(~np.isfinite(s)):
            raise ValueError("elements of squaredScalingVector must be finite and strictly positive")
        self._base = base_metric_space
        for a in (q, s):
            a.setflags(write=False)
        self._q, self._s = q, s
        sv = np.sqrt(s)
        self._to_base = sv[:, None] * q.T
        self._from_base = q * (1.0 / sv)[None, :]
        self._to_base_t = self._to_base.T
        self._from_base_t = self._from_base.T
        eta = base_metric_space.eta
        metric_diag = s * eta
        inverse_diag = np.where(eta == 0.0, 0.0, eta / s)
        metric = U.symmetric_congruence_lane(q, metric_diag)
        inverse = U.symmetric_congruence_lane(q, inverse_diag)
        for a in (metric, inverse, self._to_base, self._from_base, self._to_base_t, self._from_base_t):
            a.setflags(write=False)
        self._metric, self._inverse = metric, inverse
        self._is_diagonal = None
        self._is_unit_scaling = None
        self._pattern_computed = False
        self._pattern = None
        self._mct_computed = False
        self._mct = None

    def __repr__(self) -> str:
        return f"SylvesterQuadraticSpace(n={self.dimensions}, η={[float(x) for x in self._base.eta]})"

    # ------------------------------------------------------------------------------ properties
    @property
    def base_metric_space(self) -> CanonicalQuadraticSpace:
        return self._base

    @property
    def orthogonal_frame(self) -> np.ndarray:
        return self._q

    @property
    def squared_scaling_vector(self) -> np.ndarray:
        return self._s

    @property
    def metric_matrix_kind(self):
        return QuadraticSpaceMetricMatrixKind.SYMMETRIC

    @property
    def metric_matrix(self) -> np.ndarray:
        return self._metric

    @property
    def metric_matrix_inverse(self) -> np.ndarray:
        return self._inverse

    @property
    def metric_matrix_determinant(self):
        """Base determinant times Πs (``DeterminantData.Times(GetProductViaLog)``)."""
        sign, log_abs, _ = self._base.metric_matrix_determinant
        if sign == 0:
            return (0, -math.inf, 0.0)
        log_abs = log_abs + float(np.sum(np.log(self._s)))
        return (sign, log_abs, sign * U.cs_exp(log_abs))

    @property
    def is_unit_scaling(self) -> bool:
        if self._is_unit_scaling is None:
            self._is_unit_scaling = bool(np.all(np.abs(self._s - 1.0) <= self.tolerances.zero))
        return self._is_unit_scaling

    @property
    def _canonical_pattern(self):
        if self._pattern_computed:
            return self._pattern
        pattern = None
        if self.is_diagonal:
            n = self.dimensions
            tol = self.tolerances.zero * max(1.0, n)
            pattern = []
            for i in range(n):
                d = self._metric[i, i]
                if abs(d - 1.0) <= tol:
                    pattern.append(1)
                elif abs(d + 1.0) <= tol:
                    pattern.append(-1)
                elif abs(d) <= tol:
                    pattern.append(0)
                else:
                    pattern = None
                    break
        self._pattern = pattern
        self._pattern_computed = True
        return pattern

    is_positive_definite = property(lambda self: self._base.is_positive_definite)
    is_negative_definite = property(lambda self: self._base.is_negative_definite)
    is_definite = property(lambda self: self._base.is_definite)
    is_pseudo_euclidean = property(lambda self: self._base.is_pseudo_euclidean)

    @property
    def is_euclidean(self) -> bool:
        return self._base.is_euclidean and self.is_unit_scaling

    @property
    def is_galilean(self) -> bool:
        p = self._canonical_pattern
        return bool(p) and p[-1] == 0 and _is_prefix_all_positive(p)

    @property
    def is_minkowski(self) -> bool:
        p = self._canonical_pattern
        return bool(p) and p[-1] == -1 and _is_prefix_all_positive(p)

    @property
    def is_canonical(self) -> bool:
        return self._canonical_pattern is not None

    @property
    def is_diagonal(self) -> bool:
        if self._is_diagonal is None:
            self._is_diagonal = self._compute_is_diagonal()
        return self._is_diagonal

    def _compute_is_diagonal(self) -> bool:
        if U.max_abs(self._q - np.eye(self.dimensions)) <= self.tolerances.zero:
            return True
        m = self._metric
        tol = self.tolerances.zero * U.max_abs(m)
        off = m - np.diag(np.diag(m))
        return bool(np.all(np.abs(off) <= tol))

    # ------------------------------------------------------------------------------ maps
    # names shared with the Witt family (the canonical space is the "base" space of both)
    canonical_space = property(lambda self: self._base)
    signature = property(lambda self: self._base.signature)

    def to_canonical_space(self) -> CanonicalQuadraticSpace:
        """The canonical (signature) space of this metric, i.e. :attr:`base_metric_space`."""
        return self._base

    def map_vector_to_canonical(self, v) -> np.ndarray:
        return self.map_vector_to_base_space(v)

    def map_vector_from_canonical(self, v) -> np.ndarray:
        return self.map_vector_from_base_space(v)

    def map_column_vectors_to_canonical(self, columns) -> np.ndarray:
        return self.map_column_vectors_to_base_space(columns)

    def map_column_vectors_from_canonical(self, columns) -> np.ndarray:
        return self.map_column_vectors_from_base_space(columns)

    def map_vector_to_base_space(self, v) -> np.ndarray:
        return self._to_base @ U.as_vector(v)

    def map_vector_from_base_space(self, v) -> np.ndarray:
        return self._from_base @ U.as_vector(v)

    def map_column_vectors_to_base_space(self, v) -> np.ndarray:
        return self._to_base @ U.as_matrix(v)

    def map_column_vectors_from_base_space(self, v) -> np.ndarray:
        return self._from_base @ U.as_matrix(v)

    def map_operator_to_base_space(self, m) -> np.ndarray:
        return self._to_base @ U.as_matrix(m) @ self._from_base

    def map_operator_from_base_space(self, m) -> np.ndarray:
        return self._from_base @ U.as_matrix(m) @ self._to_base

    def map_bilinear_form_to_base_space(self, m) -> np.ndarray:
        return self._from_base_t @ U.as_matrix(m) @ self._from_base

    def map_bilinear_form_from_base_space(self, m) -> np.ndarray:
        return self._to_base_t @ U.as_matrix(m) @ self._to_base

    def map_bivector_to_base_space(self, b) -> np.ndarray:
        return self._to_base @ U.as_matrix(b) @ self._to_base_t

    def map_bivector_from_base_space(self, b) -> np.ndarray:
        return self._from_base @ U.as_matrix(b) @ self._from_base_t

    def map_to_diagonal(self, x) -> np.ndarray:
        return self.map_vector_to_base_space(x) if np.ndim(x) == 1 else self.map_column_vectors_to_base_space(x)

    def map_from_diagonal(self, x) -> np.ndarray:
        return self.map_vector_from_base_space(x) if np.ndim(x) == 1 else self.map_column_vectors_from_base_space(x)

    def _from_base_similitude(self, canon_similitude):
        normals = canon_similitude.reflection_vectors_matrix
        if normals.shape[1] == 0:
            return self.identity_similitude(canon_similitude.scaling_factor)
        return self.similitude(self._from_base @ normals, canon_similitude.scaling_factor)

    # ------------------------------------------------------------------------------ metric
    def get_metric_coordinate_transform(self):
        if not self._mct_computed:
            diag_transform = self._base.get_metric_coordinate_transform()
            if diag_transform is not None:
                self._mct = diag_transform @ self._to_base
            self._mct_computed = True
        return self._mct

    def is_isometry_in_exp_image(self, isometry) -> bool:
        return self._base.is_isometry_in_exp_image(self.map_operator_to_base_space(isometry))

    def exp_of_isometry_generator_core(self, generator) -> np.ndarray:
        if generator is None:
            raise ValueError("generator")
        return self.map_operator_from_base_space(self._base.exp_of_generator_core(self.map_operator_to_base_space(generator)))

    def is_valid(self) -> bool:
        m = self._metric
        return self._base.is_valid() and bool(np.all(np.isfinite(m))) and U.max_abs(m - m.T) <= self.tolerances.zero * max(1.0, U.max_abs(m))

    def is_same_metric(self, metric) -> bool:
        if metric is self:
            return True
        if not isinstance(metric, QuadraticSpace) or metric.dimensions != self.dimensions:
            return False
        a, b = self._metric, np.asarray(metric.metric_matrix, dtype=np.float64)
        max_diff = U.max_abs(a - b)
        max_abs = max(U.max_abs(a), U.max_abs(b))
        return max_diff <= self.tolerances.equivalence * max(1.0, max_abs)

    def metric_matrix_item(self, i: int, j: int) -> float:
        return float(self._metric[i, j])

    def metric_matrix_diagonal_item(self, i: int) -> float:
        return float(self._metric[i, i])

    def get_metric_matrix_diagonal(self) -> np.ndarray:
        return np.array(np.diag(self._metric))

    def get_metric_weighted_vector(self, vector) -> np.ndarray:
        if vector is None:
            raise ValueError("vector")
        v = U.as_vector(vector)
        if v.shape[0] != self.dimensions:
            raise ValueError("Vector dimension mismatch.")
        return U.symmetric_multiply(self._metric, v)

    def get_metric_weighted_column_vectors(self, column_vector_matrix) -> np.ndarray:
        if column_vector_matrix is None:
            raise ValueError("columnVectorMatrix")
        x = U.as_matrix(column_vector_matrix)
        n = self.dimensions
        if x.shape[0] != n:
            raise ValueError(f"Matrix row count ({x.shape[0]}) must match metric dimensions ({n}).")
        if x.shape[1] == 0:
            return np.zeros((n, 0))
        return U.symmetric_multiply(self._metric, x)

    def _check_pair(self, u, v):
        if u is None or v is None:
            raise ValueError("Vectors must not be None.")
        ua, va = U.as_vector(u), U.as_vector(v)
        n = self.dimensions
        if ua.shape[0] != n or va.shape[0] != n:
            raise ValueError("Vector dimension mismatch.")
        return ua, va

    def norm_squared(self, v) -> float:
        return self.inner_product(v, v)

    def inner_product(self, u, v) -> float:
        ua, va = self._check_pair(u, v)
        return U.dot(ua, U.symmetric_multiply(self._metric, va))

    def distance_squared(self, u, v) -> float:
        ua, va = self._check_pair(u, v)
        w = ua - va
        return U.dot(w, U.symmetric_multiply(self._metric, w))

    # ------------------------------------------------------------------------------ elements
    @staticmethod
    def _subspace_type():
        from ..subspaces.sylvester import SylvesterSubspace

        return SylvesterSubspace

    def scalar(self, weight: float = 1.0):
        return self._subspace_type()(self, np.zeros((self.dimensions, 0)), weight, True)

    def pseudoscalar(self, weight: float = 1.0):
        return self._subspace_type()(self, np.eye(self.dimensions), weight, True)

    def _create_subspace(self, basis, weight: float, assume_orthonormal: bool):
        return self._subspace_type()(self, basis, weight, assume_orthonormal)

    def bivector_from_coefficients_matrix(self, coefficient_matrix):
        from ..bivectors.sylvester import SylvesterBivector

        return SylvesterBivector(self, coefficient_matrix)

    def similitude(self, normal_vectors, scaling_factor: float = 1.0):
        from ..similitudes.sylvester import SylvesterSimilitude

        return SylvesterSimilitude(self, normal_vectors, scaling_factor)

    # ------------------------------------------------------------------------------ generators
    def bivector_coefficients_from_isometry_generator_matrix(self, bivector) -> np.ndarray:
        return self.map_bivector_from_base_space(
            self._base.bivector_coefficients_from_isometry_generator_matrix(self.map_operator_to_base_space(bivector))
        )

    def bivector_isometry_generator_matrix_from_rotor_matrix(self, rotor) -> np.ndarray:
        return self.map_operator_from_base_space(
            self._base.bivector_isometry_generator_matrix_from_rotor_matrix(self.map_operator_to_base_space(rotor))
        )

    def bivector_isometry_generator_from_coefficients_matrix(self, bivector) -> np.ndarray:
        return U.as_matrix(bivector) @ self._metric

    # ------------------------------------------------------------------------------ similitudes
    def similitude_from_bivector_isometry_generator_matrix(self, bivector):
        if bivector is None:
            raise ValueError("bivector")
        l = U.as_matrix(bivector)
        n = self.dimensions
        if l.shape != (n, n):
            raise ValueError("Matrix must be square and match the metric space dimensions.")
        if not self.is_metric_skew_symmetric(l):
            raise ValueError("Matrix is not a bivector isometry generator (metric skew-symmetric) of this space.")
        canon_rotor = self._base.exp_of_generator_core(self.map_operator_to_base_space(l))
        return self._from_base_similitude(self._base.similitude_from_isometry_core(canon_rotor, 1.0))

    def similitude_from_bivector_coefficients_matrix(self, bivector):
        if bivector is None:
            raise ValueError("bivector")
        c = np.array(U.as_matrix(bivector), dtype=np.float64)
        n = self.dimensions
        if c.shape != (n, n):
            raise ValueError("Bivector matrix must match the space dimensions.")
        if not U.is_near_skew_symmetric(c, self.tolerances.zero):
            raise ValueError("Input matrix is not skew-symmetric")
        c = la.enforce_skew_symmetry(c)
        generator = self.bivector_isometry_generator_from_coefficients_matrix(c)
        canon_rotor = self._base.exp_of_generator_core(self.map_operator_to_base_space(generator))
        return self._from_base_similitude(self._base.similitude_from_isometry_core(canon_rotor, 1.0))

    def similitude_from_isometry_matrix(self, matrix, scaling_factor: float):
        if matrix is None:
            raise ValueError("matrix")
        a = U.as_matrix(matrix)
        n = self.dimensions
        if a.shape != (n, n):
            raise ValueError("Matrix must be square and match the metric space dimensions.")
        if not math.isfinite(scaling_factor):
            raise ValueError("Scaling factor must be finite.")
        if not self.is_metric_isometry(a):
            raise ValueError("Matrix is not a metric isometry of this space.")
        return self._from_base_similitude(self._base.similitude_from_isometry_core(self.map_operator_to_base_space(a), scaling_factor))

    def get_invariant_eigenspaces(self, linear_map) -> dict:
        return self.get_generalized_eigenspaces(linear_map)

    # ------------------------------------------------------------------------------ orthogonal bases
    def get_metric_orthogonal_basis(self, basis_vectors) -> np.ndarray:
        b = U.as_matrix(basis_vectors)
        canon = self.map_column_vectors_to_base_space(b)
        gram = canon.T @ self._base.get_metric_weighted_column_vectors(canon)
        _, w = np.linalg.eigh(U.symmetrize(gram))
        return b @ w

    def get_metric_orthogonal_basis_via_mgs(self, basis_vectors) -> np.ndarray:
        u = np.array(self.map_column_vectors_to_base_space(basis_vectors), dtype=np.float64)
        d = np.asarray(self._base.metric_matrix_diagonal, dtype=np.float64)
        k = u.shape[1]
        zero = self.tolerances.zero
        for p in range(2):
            for i in range(k):
                ui = u[:, i]
                u_mu = 0.0
                for r in range(u.shape[0]):
                    u_mu += ui[r] * d[r] * ui[r]
                if p == 0 and abs(u_mu) < zero:
                    raise RuntimeError("Encountered a null (isotropic) vector. Metric Gram-Schmidt cannot proceed in this indefinite metric.")
                if abs(u_mu) < zero:
                    continue
                for j in range(i + 1, k):
                    u_mv = 0.0
                    for r in range(u.shape[0]):
                        u_mv += ui[r] * d[r] * u[r, j]
                    u[:, j] -= ui * (u_mv / u_mu)
        return self.map_column_vectors_from_base_space(u)

    # ------------------------------------------------------------------------------ random
    def random_bivector_isometry_generator_matrix(self, rng, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        return self.map_operator_from_base_space(self._base.random_bivector_isometry_generator_matrix(rng, min_value, max_value))

    def random_bivector_matrix(self, rng, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        return self.random_bivector_isometry_generator_matrix(rng, min_value, max_value)

    def random_orthonormal_matrix(self, rng=None, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        return self.map_operator_from_base_space(self._base.random_orthonormal_matrix(rng, min_value, max_value))

    # ------------------------------------------------------------------------------ conversions
    def to_sylvester_space(self, orthogonal_matrix=None):
        if orthogonal_matrix is None:
            return self
        return SylvesterQuadraticSpace(self._base, self._s, U.as_matrix(orthogonal_matrix) @ self._q, self.tolerances)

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


__all__ = ["SylvesterQuadraticSpace"]
