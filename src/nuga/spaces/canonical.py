"""Port of ``Spaces/CanonicalQuadraticSpace.cs``: a diagonal metric ``M = diag(η)`` with
``ηᵢ ∈ {−1, 0, +1}`` (Euclidean, anti-Euclidean, Minkowski, Lorentzian, Galilean, any signature,
and the "Witt-ordered" diagonal layouts).

C# helpers that live outside the QuadraticSpaces folder are replaced by NumPy/SciPy equivalents:
``ExpViaPade`` → :func:`scipy.linalg.expm`, ``LogOfMetricOrthogonal`` → the real principal
:func:`scipy.linalg.logm` followed by the same metric-skew projection, and the MathNet random
extensions (``GetMathNetRealMetricSkewSymmetricDenseMatrix`` / ``GetMathNetMetricOrthogonalMatrix``)
→ ``C·diag(η)`` with uniform skew ``C`` and ``exp`` of such a generator.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla

from ..kernels.determinants import DeterminantData
from ..kernels.orthogonal import log_of_plane_isometry, log_of_small_isometry
from ..kernels import linalg as la
from ..kernels import utils as U
from ..tolerances import NumericalLinearAlgebraTolerances
from .quadratic import QuadraticSpace
from .quadratic_base import QuadraticSpaceMetricMatrixKind

MACHINE_EPSILON = 2.220446049250313e-16


def _tolerances(dimensions: int, tolerances) -> NumericalLinearAlgebraTolerances:
    if tolerances is None:
        return NumericalLinearAlgebraTolerances.from_dimensions(dimensions)
    if isinstance(tolerances, NumericalLinearAlgebraTolerances):
        return tolerances.set_dimensions(dimensions)
    return NumericalLinearAlgebraTolerances.from_dimensions(dimensions, float(tolerances))


def _submatrix_determinant(a: np.ndarray, indices: list[int]) -> float:
    return float(np.linalg.det(a[np.ix_(indices, indices)])) if indices else 1.0


def _log_of_metric_orthogonal(rotor: np.ndarray) -> np.ndarray:
    """Real principal logarithm of a metric isometry in the identity component."""
    log = np.asarray(sla.logm(rotor))
    if np.iscomplexobj(log):
        scale = max(1.0, float(np.linalg.norm(log)))
        if float(np.max(np.abs(log.imag))) > 1e-8 * scale:
            raise RuntimeError("The isometry has no real logarithm (not in the identity component's exp image).")
        log = log.real
    if not np.all(np.isfinite(log)):
        raise RuntimeError("Logarithm of the isometry is not finite.")
    return np.array(log, dtype=np.float64)


# ------------------------------------------------------------------------------- static kernels
from ..kernels.reflections import factorize_isometry_into_reflections  # noqa: E402,F401


def factorize_isometry_to_normals(isometry, eta: np.ndarray, dim: int, null_tolerance: float = 0.0):
    current = np.array(U.as_matrix(isometry), dtype=np.float64)
    reflections = factorize_isometry_into_reflections(current, eta, dim, null_tolerance)
    if not reflections:
        return None
    return np.column_stack(reflections)


def project_generator_in_place(values: np.ndarray, eta: np.ndarray, dim: int) -> None:
    """Port of ``ProjectGeneratorInPlace``: the nearest ``L`` with ``diag(η)·L`` skew (radical
    columns cleared, radical rows free)."""
    for j in range(dim):
        dj = eta[j]
        if dj == 0.0:
            values[:, j] = 0.0
            continue
        values[j, j] = 0.0
        for i in range(j + 1, dim):
            di = eta[i]
            if di == 0.0:
                continue
            skew_val = 0.5 * (values[i, j] * di - values[j, i] * dj)
            values[i, j] = skew_val * di
            values[j, i] = -skew_val * dj


def random_metric_orthogonal_matrix(rng: np.random.Generator, eta: np.ndarray, tolerance: float = 1e-12) -> np.ndarray:
    """Shared metric-orthogonal kernel (GAFL ``GetMathNetMetricOrthogonalMatrix(eta)``).

    Draws a random skew coefficient matrix C on [-1, 1], forms the metric-skew generator C·diag(eta) and returns its
    exponential. Grassmann, Euclidean, canonical, Sylvester and Witt spaces all call this kernel, so the same seed
    gives the same isometry in every representation of the same metric, as in the C# library.
    """
    eta = np.asarray(eta, dtype=np.float64)
    n = eta.shape[0]
    generator = la.random_skew_matrix(rng, n, -1.0, 1.0) * eta[None, :]
    generator[:, eta == 0.0] = 0.0
    project_generator_in_place(generator, eta, n)
    definite = bool(np.all(eta > 0.0) or np.all(eta < 0.0))
    return exp_of_projected_generator(generator, definite, tolerance)


def exp_of_projected_generator(projected: np.ndarray, definite: bool, tolerance: float) -> np.ndarray:
    if definite:
        return la.exp_of_skew_symmetric(la.enforce_skew_symmetry(projected), tolerance)
    return sla.expm(projected)


# =================================================================================================
class CanonicalQuadraticSpace(QuadraticSpace):
    # ---------------------------------------------------------------------------- factories
    @classmethod
    def canonical(cls, metric_matrix_diagonal, tolerances=None) -> "CanonicalQuadraticSpace":
        eta = np.array(metric_matrix_diagonal, dtype=np.float64).ravel()
        return cls(eta, _tolerances(eta.shape[0], tolerances))

    @classmethod
    def euclidean(cls, dimensions: int, tolerances=None) -> "CanonicalQuadraticSpace":
        return cls.canonical(np.ones(dimensions), _tolerances(dimensions, tolerances))

    @classmethod
    def anti_euclidean(cls, dimensions: int, tolerances=None) -> "CanonicalQuadraticSpace":
        return cls.canonical(-np.ones(dimensions), _tolerances(dimensions, tolerances))

    @classmethod
    def semi_euclidean(cls, p: int, q: int, tolerances=None) -> "CanonicalQuadraticSpace":
        if p < 1 or q < 1:
            raise ValueError("p and q must be at least 1.")
        return cls.canonical([1.0] * p + [-1.0] * q, _tolerances(p + q, tolerances))

    @classmethod
    def minkowski(cls, dimensions: int, tolerances=None) -> "CanonicalQuadraticSpace":
        return cls.canonical([1.0 if i < dimensions - 1 else -1.0 for i in range(dimensions)], _tolerances(dimensions, tolerances))

    @classmethod
    def lorentzian(cls, dimensions: int, tolerances=None) -> "CanonicalQuadraticSpace":
        return cls.canonical([1.0 if i == 0 else -1.0 for i in range(dimensions)], _tolerances(dimensions, tolerances))

    @classmethod
    def galilean(cls, dimensions: int, tolerances=None) -> "CanonicalQuadraticSpace":
        return cls.canonical([1.0 if i < dimensions - 1 else 0.0 for i in range(dimensions)], _tolerances(dimensions, tolerances))

    @classmethod
    def from_signature(cls, p: int, q: int, r: int = 0, tolerances=None) -> "CanonicalQuadraticSpace":
        if p < 0 or q < 0 or r < 0:
            raise ValueError("Signature counts must be non-negative.")
        return cls.canonical([1.0] * p + [-1.0] * q + [0.0] * r, _tolerances(p + q + r, tolerances))

    @classmethod
    def witt(cls, p: int, q: int, r: int = 0, tolerances=None) -> "CanonicalQuadraticSpace":
        """Diagonal layout matching the Witt ordering: (+1, −1) pairs, then the ± tail, then radicals."""
        if p < 0 or q < 0 or r < 0:
            raise ValueError("Signature counts must be non-negative.")
        m = min(p, q)
        eta = [1.0, -1.0] * m + [1.0] * (p - m) + [-1.0] * (q - m) + [0.0] * r
        return cls.canonical(eta, _tolerances(p + q + r, tolerances))

    @classmethod
    def witt_minkowski(cls, dimensions: int, tolerances=None) -> "CanonicalQuadraticSpace":
        return cls.witt(dimensions - 1, 1, 0, tolerances)

    @classmethod
    def witt_lorentzian(cls, dimensions: int, tolerances=None) -> "CanonicalQuadraticSpace":
        return cls.witt(1, dimensions - 1, 0, tolerances)

    # ---------------------------------------------------------------------------- construction
    def __init__(self, metric_matrix_diagonal, tolerances: NumericalLinearAlgebraTolerances) -> None:
        eta = np.array(metric_matrix_diagonal, dtype=np.float64).ravel()
        # The canonical family stores a signature, not a general diagonal metric: every algorithm
        # (M⁺ = M, the reflection kernels, the null tests) assumes η_i ∈ {−1, 0, +1}. Other diagonals
        # belong to SylvesterQuadraticSpace.diagonal, which keeps |d_i| as a scaling vector.
        if not np.all((eta == 1.0) | (eta == -1.0) | (eta == 0.0)):
            raise ValueError("A canonical metric diagonal must contain only -1, 0 and +1; "
                             "use SylvesterQuadraticSpace.diagonal for a general diagonal metric.")
        super().__init__(eta.shape[0], tolerances)
        eta.setflags(write=False)
        self._eta = eta
        m = np.diag(eta)
        m.setflags(write=False)
        self._metric = m
        n = eta.shape[0]
        all_positive = bool(np.all(eta == 1.0))
        all_negative = bool(np.all(eta == -1.0))
        non_degenerate = bool(np.all(eta != 0.0))
        prefix_ones = n > 0 and bool(np.all(eta[: n - 1] == 1.0))
        self._is_euclidean = all_positive
        self._is_positive_definite = all_positive
        self._is_negative_definite = all_negative
        self._is_definite = all_positive or all_negative
        self._is_pseudo_euclidean = non_degenerate
        self._is_galilean = n > 0 and eta[n - 1] == 0.0 and prefix_ones
        self._is_minkowski = n > 0 and eta[n - 1] == -1.0 and prefix_ones
        self._det = None

    def __repr__(self) -> str:
        return f"CanonicalQuadraticSpace({[float(x) for x in self._eta]})"

    @property
    def eta(self) -> np.ndarray:
        return self._eta

    @property
    def metric_matrix_diagonal(self) -> np.ndarray:
        return self._eta

    # ---------------------------------------------------------------------------- metric data
    @property
    def metric_matrix_kind(self):
        return QuadraticSpaceMetricMatrixKind.DIAGONAL

    @property
    def metric_matrix(self) -> np.ndarray:
        return self._metric

    @property
    def metric_matrix_inverse(self) -> np.ndarray:
        return self._metric

    @property
    def metric_matrix_determinant(self):
        """``det diag(η)`` as a :class:`DeterminantData` (unpacks as ``(sign, log|det|, value)``)."""
        if self._det is None:
            z = self.tolerances.zero
            self._det = DeterminantData.from_product(0.0 if abs(d) <= z else d for d in self._eta)
        return self._det

    is_positive_definite = property(lambda self: self._is_positive_definite)
    is_negative_definite = property(lambda self: self._is_negative_definite)
    is_definite = property(lambda self: self._is_definite)
    is_euclidean = property(lambda self: self._is_euclidean)
    is_galilean = property(lambda self: self._is_galilean)
    is_minkowski = property(lambda self: self._is_minkowski)
    signature = property(lambda self: (int(np.sum(self._eta > 0.0)), int(np.sum(self._eta < 0.0)),
                                       int(np.sum(self._eta == 0.0))))
    is_diagonal = property(lambda self: True)
    is_pseudo_euclidean = property(lambda self: self._is_pseudo_euclidean)
    is_canonical = property(lambda self: True)

    def is_valid(self) -> bool:
        return bool(np.all((self._eta == 0.0) | (self._eta == 1.0) | (self._eta == -1.0)))

    def is_same_metric(self, metric) -> bool:
        if metric is self:
            return True
        from .quadratic_base import QuadraticSpaceBase
        if not isinstance(metric, QuadraticSpaceBase) or metric.dimensions != self.dimensions:
            return False
        if isinstance(metric, CanonicalQuadraticSpace):
            return bool(np.array_equal(self._eta, metric._eta))
        # A6: compare the actual metric matrices numerically, exactly as the Sylvester
        # implementation does, so is_same_metric is symmetric across representations.
        other_matrix = np.asarray(metric.metric_matrix, dtype=np.float64)
        max_diff = U.max_abs(self._metric - other_matrix)
        max_abs = max(U.max_abs(self._metric), U.max_abs(other_matrix))
        return max_diff <= self.tolerances.equivalence * max(1.0, max_abs)

    def get_metric_weighted_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector, self.dimensions)      # A4: reject wrong lengths, not broadcast
        if self._is_euclidean:
            return np.array(v, copy=True)
        return v * self._eta

    def get_metric_matrix_diagonal(self) -> np.ndarray:
        return self._eta.copy()

    def metric_matrix_item(self, i: int, j: int) -> float:
        n = self.dimensions
        if not (0 <= i < n and 0 <= j < n):
            raise IndexError((i, j))
        return float(self._eta[i]) if i == j else 0.0

    def metric_matrix_diagonal_item(self, i: int) -> float:
        return float(self._eta[i])

    def get_metric_coordinate_transform(self):
        return np.eye(self.dimensions) if self._is_positive_definite else None

    def get_metric_weighted_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector)
        if self._is_euclidean:
            return np.array(v, copy=True)
        return v * self._eta

    def get_metric_weighted_column_vectors(self, column_vector_matrix) -> np.ndarray:
        m = U.as_matrix(column_vector_matrix)
        if m.shape[0] != self.dimensions:
            raise ValueError(f"Matrix row count ({m.shape[0]}) must match metric dimensions ({self.dimensions}).")
        if self._is_euclidean:
            return np.array(m, copy=True)
        out = np.where(self._eta[:, None] > 0.0, m, -m)
        out[self._eta == 0.0, :] = 0.0
        return out

    # ---------------------------------------------------------------------------- products
    def _check_pair(self, u, v):
        ua = U.as_vector(u)
        va = U.as_vector(v)
        n = self.dimensions
        if ua.shape[0] != n or va.shape[0] != n:
            raise ValueError("Vector dimension mismatch.")
        return ua, va

    def norm_squared(self, v) -> float:
        return self.inner_product(v, v)

    def inner_product(self, u, v) -> float:
        ua, va = self._check_pair(u, v)
        if self._is_euclidean:
            return U.dot(ua, va)
        return U.diagonal_dot(ua, va, self._eta) if self._is_definite else U.diagonal_dot2(ua, va, self._eta)

    def distance_squared(self, u, v) -> float:
        ua, va = self._check_pair(u, v)
        if not self._is_definite:
            return U.diagonal_distance_squared2(ua, va, self._eta)
        w = ua - va
        return U.dot(w, w) if self._is_euclidean else U.diagonal_dot(w, w, self._eta)

    # ---------------------------------------------------------------------------- constructors
    @staticmethod
    def _subspace_type():
        from ..subspaces.canonical import CanonicalSubspace

        return CanonicalSubspace

    def scalar(self, weight: float = 1.0):
        return self._subspace_type()(self, np.zeros((self.dimensions, 0)), weight, True)

    def pseudoscalar(self, weight: float = 1.0):
        return self._subspace_type()(self, np.eye(self.dimensions), weight, True)

    def _create_subspace(self, basis, weight: float, assume_orthonormal: bool):
        return self._subspace_type()(self, basis, weight, assume_orthonormal)

    def bivector_from_coefficients_matrix(self, coefficient_matrix):
        from ..bivectors.canonical import CanonicalBivector

        return CanonicalBivector(self, coefficient_matrix)

    def similitude(self, normal_vectors, scaling_factor: float = 1.0):
        from ..similitudes.canonical import CanonicalSimilitude

        return CanonicalSimilitude(self, normal_vectors, scaling_factor)

    # ---------------------------------------------------------------------------- generators
    def bivector_isometry_generator_from_coefficients_matrix(self, bivector) -> np.ndarray:
        c = U.as_matrix(bivector)
        out = c * self._eta[None, :]
        out[:, self._eta == 0.0] = 0.0
        return out

    def bivector_coefficients_from_isometry_generator_matrix(self, bivector) -> np.ndarray:
        l = U.as_matrix(bivector)
        n = self.dimensions
        if l.shape != (n, n):
            raise ValueError("Matrix must be square and match the metric space dimensions.")
        eta = self._eta
        c = np.zeros((n, n))
        for j in range(n):
            ej = eta[j]
            for i in range(j):
                ei = eta[i]
                if ei != 0.0 and ej != 0.0:
                    cij = 0.5 * (ej * l[i, j] - ei * l[j, i])
                elif ej != 0.0:
                    cij = ej * l[i, j]
                elif ei != 0.0:
                    cij = -ei * l[j, i]
                else:
                    cij = 0.0
                c[i, j] = cij
                c[j, i] = -cij
        return c

    def _log_of_radical_fixing_isometry(self, rotor: np.ndarray) -> np.ndarray:
        dim = self.dimensions
        eta = self._eta
        non_radical = [i for i in range(dim) if eta[i] != 0.0]
        radical = [i for i in range(dim) if eta[i] == 0.0]
        m, z = len(non_radical), len(radical)
        tolerance = self.metric_check_tolerance * max(1.0, float(np.linalg.norm(rotor)))
        for r in radical:
            for i in range(dim):
                expected = 1.0 if i == r else 0.0
                if not abs(rotor[i, r] - expected) <= tolerance:
                    raise RuntimeError("The isometry does not fix the radical (null) subspace pointwise; it has no bivector logarithm.")
        result = np.zeros((dim, dim))
        if m == 0:
            return result
        quotient_rotor = rotor[np.ix_(non_radical, non_radical)]
        quotient_space = CanonicalQuadraticSpace.canonical(eta[non_radical], self.tolerances)
        k = np.array(quotient_space.bivector_isometry_generator_matrix_from_rotor_matrix(quotient_rotor))
        result[np.ix_(non_radical, non_radical)] = k
        if z == 0:
            return result
        w = rotor[np.ix_(radical, non_radical)]
        if float(np.linalg.norm(w)) == 0.0:
            return result
        augmented = np.zeros((2 * m, 2 * m))
        augmented[:m, :m] = k
        augmented[:m, m:] = np.eye(m)
        phi = sla.expm(augmented)[:m, m:]
        ell = np.linalg.solve(phi.T, w.T).T
        result[np.ix_(radical, non_radical)] = ell
        return result

    def bivector_isometry_generator_matrix_from_rotor_matrix(self, rotor) -> np.ndarray:
        r = U.as_matrix(rotor)
        dim = self.dimensions
        if r.shape != (dim, dim):
            raise ValueError("Rotor matrix must be square and match the space dimensions.")
        if self._is_positive_definite or self._is_negative_definite:
            return la.enforce_skew_symmetry(la.log_of_orthogonal(r, self.tolerances.zero))
        if not self._is_pseudo_euclidean:
            return self._log_of_radical_fixing_isometry(r)
        eta = self._eta
        skew = 0.5 * (r - eta[:, None] * eta[None, :] * r.T) if np.all(eta != 0.0) else None
        l = None
        if skew is not None:
            l = log_of_small_isometry(skew, r)
            if l is None:
                l = log_of_plane_isometry(skew, r)
        if l is None:
            l = _log_of_metric_orthogonal(r)
        eta = self._eta
        projected = np.zeros((dim, dim))
        for j in range(dim):
            ej = eta[j]
            if ej == 0.0:
                continue
            for i in range(dim):
                ei = eta[i]
                lij = l[i, j]
                projected[i, j] = lij if ei == 0.0 else 0.5 * (lij - ei * ej * l[j, i])
        return projected

    def exp_of_generator_core(self, generator) -> np.ndarray:
        projected = np.array(U.as_matrix(generator), dtype=np.float64)
        project_generator_in_place(projected, self._eta, self.dimensions)
        return exp_of_projected_generator(projected, self._is_definite, self.tolerances.zero)

    def exp_of_isometry_generator_core(self, generator) -> np.ndarray:
        return self.exp_of_generator_core(generator)

    def similitude_from_isometry_core(self, isometry, scale: float):
        normals = factorize_isometry_to_normals(isometry, self._eta, self.dimensions, self.tolerances.zero)
        return self.identity_similitude(scale) if normals is None else self.similitude(normals, scale)

    def is_isometry_in_exp_image(self, isometry) -> bool:
        if self._is_definite:
            return self._is_isometry_in_exp_image_core(isometry, True)
        n = self.dimensions
        a = U.as_matrix(isometry)
        if a.shape != (n, n):
            return False
        eta = self._eta
        tol = self.metric_check_tolerance
        positive, negative = [], []
        for r in range(n):
            if eta[r] > 0.0:
                positive.append(r)
                continue
            if eta[r] < 0.0:
                negative.append(r)
                continue
            col = a[:, r]
            norm_sq = float(np.sum(col * col))
            delta = col.copy()
            delta[r] -= 1.0
            if not math.sqrt(float(np.sum(delta * delta))) <= tol * max(1.0, math.sqrt(norm_sq)):
                return False
        if not positive or not negative:
            non_radical = negative if not positive else positive
            return not non_radical or _submatrix_determinant(a, non_radical) > 0.0
        if not _submatrix_determinant(a, positive) > 0.0 or not _submatrix_determinant(a, negative) > 0.0:
            return False
        return self._is_isometry_in_exp_image_core(a, False)

    # ---------------------------------------------------------------------------- similitudes
    def similitude_from_bivector_coefficients_matrix(self, bivector):
        c = np.array(U.as_matrix(bivector), dtype=np.float64)
        dim = self.dimensions
        if c.shape != (dim, dim):
            raise ValueError("Bivector matrix must match the space dimensions.")
        if not U.is_near_skew_symmetric(c, self.tolerances.zero):
            raise ValueError("Input matrix is not skew-symmetric")
        c = la.enforce_skew_symmetry(c)
        generator = self.bivector_isometry_generator_from_coefficients_matrix(c)
        return self.similitude_from_isometry_core(self.exp_of_generator_core(generator), 1.0)

    def similitude_from_bivector_isometry_generator_matrix(self, bivector):
        l = U.as_matrix(bivector)
        dim = self.dimensions
        if l.shape != (dim, dim):
            raise ValueError("Matrix must be square and match the metric space dimensions.")
        if not self.is_metric_skew_symmetric(l):
            raise ValueError("Matrix is not a bivector isometry generator (metric skew-symmetric) of this space.")
        return self.similitude_from_isometry_core(self.exp_of_generator_core(l), 1.0)

    def similitude_from_isometry_matrix(self, matrix, scaling_factor: float):
        a = U.as_matrix(matrix)
        dim = self.dimensions
        if a.shape != (dim, dim):
            raise ValueError("Matrix must be square and match the metric space dimensions.")
        if not math.isfinite(scaling_factor):
            raise ValueError("Scaling factor must be finite.")
        if not self.is_metric_isometry(a):
            raise ValueError("Matrix is not a metric isometry of this space.")
        return self.similitude_from_isometry_core(a, scaling_factor)

    def get_invariant_eigenspaces(self, linear_map) -> dict:
        return self.get_generalized_eigenspaces(linear_map)

    # ---------------------------------------------------------------------------- random
    def random_bivector_isometry_generator_matrix(self, rng, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        c = la.random_skew_matrix(rng, self.dimensions, min_value, max_value)
        return self.bivector_isometry_generator_from_coefficients_matrix(c)

    def random_bivector_matrix(self, rng, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        return self.random_bivector_isometry_generator_matrix(rng, min_value, max_value)

    def random_orthonormal_matrix(self, rng=None, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        # min_value / max_value are accepted for signature compatibility and not used, as in C#.
        return random_metric_orthogonal_matrix(rng, self._eta, self.tolerances.zero)

    # ---------------------------------------------------------------------------- conversions
    def to_canonical_space(self):
        return self

    def to_sylvester_space(self, orthogonal_matrix=None):
        from .sylvester import SylvesterQuadraticSpace

        q = np.eye(self.dimensions) if orthogonal_matrix is None else U.as_matrix(orthogonal_matrix)
        return SylvesterQuadraticSpace.sylvester(self, q)

    # Grassmann-style aliases used by the evaluators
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
