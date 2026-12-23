"""Port of ``Spaces/QuadraticSpaceBase.cs``: the representation-independent part of a quadratic space.

A quadratic space is R^n with a symmetric metric matrix M. Every concrete representation
(Euclidean, Canonical, Sylvester, Witt) derives from :class:`QuadraticSpaceBase` and supplies the
metric data and products; this class supplies the shared metric tests, frame maps and the
optimal-frame Newton iteration. Like the C# class it holds a :class:`GrassmannSpace` of the same
dimension and tolerances (``base_grassmann_space``).
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from enum import Enum

import numpy as np
import scipy.linalg as sla

from ..kernels import linalg as la
from ..kernels import utils as U
from ..tolerances import NumericalAccuracyWarning, NumericalLinearAlgebraTolerances
from .grassmann import GrassmannSpace


class QuadraticSpaceMetricMatrixKind(Enum):
    """Port of ``QuadraticSpaceMetricMatrixKind``."""

    EUCLIDEAN = 0  #: M = I
    DIAGONAL = 1  #: diagonal M (canonical form, entries in {−1, 0, +1})
    SYMMETRIC = 2  #: general symmetric M (Sylvester)
    WITT = 3  #: null pairs [[0, 1], [1, 0]] and a diagonal ±1 tail


def _nearest_orthogonal_matrix(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    return u @ vt


def _l1_norm(a: np.ndarray) -> float:
    return float(np.max(np.sum(np.abs(a), axis=0))) if a.size else 0.0


class QuadraticSpaceBase(ABC):
    def __init__(self, dimensions: int, tolerances: NumericalLinearAlgebraTolerances) -> None:
        if dimensions < 1:
            raise ValueError("dimensions")
        if not tolerances.is_valid():
            raise ValueError("tolerances")
        self._base_grassmann_space = GrassmannSpace.grassmann(dimensions, tolerances)
        self._metric_entry_scale: float | None = None
        self._metric_rank: int | None = None
        self._is_degenerate: bool | None = None

    # ------------------------------------------------------------------------------ basic data
    @property
    def base_grassmann_space(self) -> GrassmannSpace:
        return self._base_grassmann_space

    @property
    def dimensions(self) -> int:
        return self._base_grassmann_space.dimensions

    @property
    def tolerances(self) -> NumericalLinearAlgebraTolerances:
        return self._base_grassmann_space.tolerances

    @property
    def metric_check_tolerance(self) -> float:
        return self._base_grassmann_space.metric_check_tolerance

    @property
    @abstractmethod
    def metric_matrix_kind(self) -> QuadraticSpaceMetricMatrixKind: ...

    @property
    @abstractmethod
    def metric_matrix(self) -> np.ndarray:
        """M (read-only array; C# ``protected internal MetricMatrix``)."""

    @property
    @abstractmethod
    def metric_matrix_inverse(self) -> np.ndarray:
        """M⁻¹, or the pseudo-inverse M⁺ for a degenerate metric."""

    @property
    @abstractmethod
    def metric_matrix_determinant(self):
        """det M as a :class:`DeterminantData`; it unpacks as ``(sign, log_abs, value)``."""

    @property
    def metric_entry_scale(self) -> float:
        if self._metric_entry_scale is None:
            m = self.metric_matrix
            self._metric_entry_scale = float(np.max(np.abs(m))) if m.size else 0.0
        return self._metric_entry_scale

    @property
    def metric_rank(self) -> int:
        if self._metric_rank is None:
            m = self.metric_matrix
            inv = self.metric_matrix_inverse
            mask = m != 0.0
            trace = float(np.sum(m[mask] * inv[mask]))
            self._metric_rank = int(round(trace))
        return self._metric_rank

    @property
    def is_degenerate(self) -> bool:
        if self._is_degenerate is None:
            m = self.metric_matrix
            s = np.linalg.svd(m, compute_uv=False)
            self._is_degenerate = bool(s.size and (s[-1] <= self.tolerances.rank * max(s[0], 0.0) or s[0] == 0.0))
        return self._is_degenerate

    @property
    @abstractmethod
    def is_positive_definite(self) -> bool: ...

    @property
    @abstractmethod
    def is_negative_definite(self) -> bool: ...

    @property
    @abstractmethod
    def is_definite(self) -> bool: ...

    @property
    @abstractmethod
    def is_euclidean(self) -> bool: ...

    @property
    @abstractmethod
    def is_galilean(self) -> bool: ...

    @property
    @abstractmethod
    def is_minkowski(self) -> bool: ...

    @property
    @abstractmethod
    def is_pseudo_euclidean(self) -> bool: ...

    @property
    @abstractmethod
    def is_canonical(self) -> bool: ...

    @property
    def is_non_euclidean(self) -> bool:
        return not self.is_euclidean

    @property
    @abstractmethod
    def is_diagonal(self) -> bool: ...

    @property
    def is_non_euclidean_diagonal(self) -> bool:
        return self.is_diagonal and not self.is_euclidean

    @property
    def is_non_diagonal(self) -> bool:
        return not self.is_diagonal

    # ------------------------------------------------------------- metric-invariant classification
    @property
    def signature(self) -> tuple[int, int, int]:
        """``(p, q, r)``: the numbers of positive, negative and zero eigenvalues of the metric.

        Unlike ``is_minkowski`` / ``is_galilean``, which describe the standard coordinate layout of each
        family (C# semantics), the signature depends only on the metric, so it agrees across the
        Euclidean, canonical, Sylvester and Witt representations of the same metric. Concrete classes
        override this with an exact count; the default reads the spectrum of ``M``.
        """
        m = np.asarray(self.metric_matrix, dtype=np.float64)
        if m.size == 0:
            return (0, 0, 0)
        evals = np.linalg.eigvalsh(0.5 * (m + m.T))
        cutoff = self.tolerances.rank * max(1.0, float(np.max(np.abs(evals))))
        p = int(np.sum(evals > cutoff))
        q = int(np.sum(evals < -cutoff))
        return (p, q, self.dimensions - p - q)

    @property
    def has_minkowski_signature(self) -> bool:
        """True for signature ``(n − 1, 1, 0)`` with ``n ≥ 2``, in any coordinate layout."""
        p, q, r = self.signature
        return q == 1 and r == 0 and p >= 1

    @property
    def has_galilean_signature(self) -> bool:
        """True for signature ``(n − 1, 0, 1)`` with ``n ≥ 2``, in any coordinate layout."""
        p, q, r = self.signature
        return q == 0 and r == 1 and p >= 1

    # ------------------------------------------------------------- optimal frame isometry (Newton)
    def _get_optimal_frame_isometry_via_newton_core(self, frame_a, frame_b, euclidean_fallback, proper_rotation: bool) -> np.ndarray:
        a = U.as_matrix(frame_a)
        b = U.as_matrix(frame_b)
        n = self.dimensions
        # A7: validate before any Newton work; raises ValueError on shape mismatch.
        self.validate_frame_pair(a, b)
        if float(np.linalg.norm(b - a)) <= self.tolerances.geometric * max(1.0, float(np.linalg.norm(a))):
            return np.eye(n)

        metric = self.metric_matrix
        if self.is_degenerate:
            return self._optimal_frame_isometry_degenerate(a, b, proper_rotation)

        try:
            reciprocal_a = self.get_reciprocal_frame(a)
            xa = b @ (reciprocal_a.T @ metric)
            if a.shape[1] < n:
                euclidean_map = euclidean_fallback(a, b)
                completion, flip_normal = self._try_metric_complement_completion(a, b, euclidean_map)
                if completion is not None:
                    x = xa + completion
                    if proper_rotation and flip_normal is not None and not np.linalg.det(x) > 0.0:
                        x = x @ self._metric_reflection_matrix(flip_normal)
                else:
                    reciprocal_b = self.get_reciprocal_frame(b)
                    projector_a = a @ (reciprocal_a.T @ metric)
                    projector_b = b @ (reciprocal_b.T @ metric)
                    identity = np.eye(n)
                    x = xa + (identity - projector_b) @ euclidean_map @ (identity - projector_a)
            else:
                x = xa
        except (ValueError, np.linalg.LinAlgError, ArithmeticError):
            x = b @ np.linalg.pinv(a)

        polar = self._nearest_metric_isometry_by_newton(x)
        if polar is None:
            fallback = euclidean_fallback(a, b)
            if not self.is_metric_isometry(fallback):
                warnings.warn("The metric-polar Newton iteration did not converge; returning the Euclidean "
                              "optimal map, which is not a metric isometry of this space.",
                              NumericalAccuracyWarning, stacklevel=3)
            return fallback
        if proper_rotation and self.is_definite and not np.linalg.det(polar) > 0.0:
            return self._nearest_definite_rotation(x)
        return polar

    def _optimal_frame_isometry_degenerate(self, a, b, proper_rotation: bool) -> np.ndarray:
        """Optimal frame isometry for a degenerate metric.

        In coordinates ``y = T·x`` that diagonalise the metric as ``diag(η_N, 0)`` (``T`` built from the
        spectral decomposition ``M = V·diag(d)·Vᵀ``), every metric isometry has the block form
        ``[[A, 0], [X, Y]]`` with ``A`` an isometry of the non-degenerate part and ``Y`` invertible: the
        radical is mapped into itself and is otherwise unconstrained. ``A`` comes from the canonical
        space of the non-degenerate part (Newton polar iteration), and ``[X, Y]`` is the minimum-norm
        correction of ``[0, I]`` that maps the radical coordinates of A onto those of B, so the map is
        exact whenever an exact isometry exists. (Before, the Euclidean Procrustes map was returned,
        which is not a metric isometry.)
        """
        from .canonical import CanonicalQuadraticSpace

        n = self.dimensions
        metric = np.asarray(self.metric_matrix, dtype=np.float64)
        evals, vecs = np.linalg.eigh(0.5 * (metric + metric.T))
        cutoff = self.tolerances.rank * max(1.0, float(np.max(np.abs(evals))))
        nondeg = np.abs(evals) > cutoff
        vn, vr = vecs[:, nondeg], vecs[:, ~nondeg]
        sqrt_d = np.sqrt(np.abs(evals[nondeg]))
        t = np.vstack([sqrt_d[:, None] * vn.T, vr.T])
        t_inv = np.hstack([vn / sqrt_d[None, :], vr])
        nn = int(np.sum(nondeg))
        ya, yb = t @ a, t @ b
        if nn > 0:
            sub = CanonicalQuadraticSpace.canonical(np.sign(evals[nondeg]), self.tolerances.set_dimensions(nn))
            if proper_rotation:
                block = sub.get_optimal_frame_rotation_matrix(ya[:nn], yb[:nn])
            else:
                block = sub.get_optimal_frame_isometry_matrix(ya[:nn], yb[:nn])
        else:
            block = np.zeros((0, 0))
        r = n - nn
        rows = np.hstack([np.zeros((r, nn)), np.eye(r)])
        correction = (yb[nn:] - ya[nn:]) @ np.linalg.pinv(ya, rcond=self.tolerances.rank)
        candidate = rows + correction
        y_block = candidate[:, nn:]
        y_ok = r == 0 or (np.linalg.cond(y_block) < 1.0 / self.tolerances.rank
                          and (not proper_rotation or np.linalg.det(y_block) > 0.0))
        if not y_ok:
            # keep Y = I and fit X alone (always invertible and proper)
            x_part = (yb[nn:] - ya[nn:]) @ np.linalg.pinv(ya[:nn], rcond=self.tolerances.rank) if nn else np.zeros((r, 0))
            candidate = np.hstack([x_part, np.eye(r)])
        q_y = np.zeros((n, n))
        q_y[:nn, :nn] = block
        q_y[nn:, :] = candidate
        return t_inv @ q_y @ t

    def _try_metric_complement_completion(self, frame_a, frame_b, euclidean_map):
        flip_normal = None
        complement_a = self._metric_orthonormal_complement(frame_a)
        complement_b = self._metric_orthonormal_complement(frame_b)
        if complement_a is None or complement_b is None:
            return None, None
        positive_a, negative_a = complement_a
        positive_b, negative_b = complement_b
        if positive_a.shape[1] != positive_b.shape[1] or negative_a.shape[1] != negative_b.shape[1]:
            return None, None
        n = self.dimensions
        completion = np.zeros((n, n))
        if positive_a.shape[1] > 0:
            u = _nearest_orthogonal_matrix(positive_b.T @ (euclidean_map @ positive_a))
            completion = completion + positive_b @ u @ self.get_metric_weighted_column_vectors(positive_a).T
            flip_normal = positive_a[:, -1].copy()
        if negative_a.shape[1] > 0:
            v = _nearest_orthogonal_matrix(negative_b.T @ (euclidean_map @ negative_a))
            completion = completion - negative_b @ v @ self.get_metric_weighted_column_vectors(negative_a).T
            if flip_normal is None:
                flip_normal = negative_a[:, -1].copy()
        return completion, flip_normal

    def _metric_orthonormal_complement(self, frame):
        n = self.dimensions
        k = frame.shape[1]
        if k == 0 or k >= n:
            return None
        _, s, vt = np.linalg.svd(self.get_metric_weighted_column_vectors(frame).T, full_matrices=True)
        if not s[0] > 0.0 or not s[k - 1] > self.tolerances.rank * s[0]:
            return None
        m = n - k
        complement = vt[k:, :].T
        evals, evecs = np.linalg.eigh(self.get_metric_gram_matrix(complement))
        vectors = complement @ evecs
        max_abs = float(np.max(np.abs(evals))) if m else 0.0
        positive, negative = [], []
        for i in range(m):
            lam = float(evals[i])
            if not abs(lam) > self.tolerances.rank * max(1.0, max_abs):
                return None
            column = vectors[:, i] / math.sqrt(abs(lam))
            (positive if lam > 0.0 else negative).append(column)

        def pack(cols):
            return np.column_stack(cols) if cols else np.zeros((n, 0))

        return pack(positive), pack(negative)

    def _metric_reflection_matrix(self, w) -> np.ndarray:
        mw = self.get_metric_weighted_vector(w)
        return np.eye(self.dimensions) - (2.0 / self.inner_product(w, w)) * np.outer(w, mw)

    def _nearest_definite_rotation(self, x) -> np.ndarray:
        n = self.dimensions
        sign = 1.0 if self.is_positive_definite else -1.0
        lower = np.linalg.cholesky(sign * self.metric_matrix)
        x_tilde = np.linalg.solve(lower, x.T @ lower).T
        u, _, vt = np.linalg.svd(x_tilde)
        correction = np.eye(n)
        if np.linalg.det(u @ vt) < 0.0:
            correction[n - 1, n - 1] = -1.0
        rotation_tilde = u @ correction @ vt
        return np.linalg.solve(lower.T, rotation_tilde @ lower.T)

    def _nearest_metric_isometry_by_newton(self, x):
        max_iterations = 30
        n = self.dimensions
        metric = self.metric_matrix
        metric_inverse = self.metric_matrix_inverse
        q = np.array(x, dtype=np.float64)
        previous_difference = float("inf")
        scaling_active = True
        for iteration in range(max_iterations):
            try:
                lu, piv = sla.lu_factor(q, check_finite=True)
            except (ValueError, np.linalg.LinAlgError):
                return None
            pivots = np.abs(np.diag(lu))
            if not np.all(pivots > 0.0) or not np.all(np.isfinite(pivots)):
                return None
            log_abs_det = float(np.sum(np.log(pivots)))
            q_inverse = sla.lu_solve((lu, piv), np.eye(n))
            q_norm = _l1_norm(q)
            q_inverse_norm = _l1_norm(q_inverse)
            if not math.isfinite(q_inverse_norm) or q_norm * q_inverse_norm > 1.0 / U.MACHINE_EPSILON:
                return None
            adjoint_inverse = metric_inverse @ (q_inverse.T @ metric)
            mu = 1.0
            if scaling_active:
                mu = U.cs_exp(-log_abs_det / n)
                if not math.isfinite(mu) or abs(mu - 1.0) <= self.tolerances.equivalence:
                    mu = 1.0
                    scaling_active = False
            nxt = 0.5 * (mu * q + (1.0 / mu) * adjoint_inverse)
            difference = float(np.linalg.norm(nxt - q))
            if not math.isfinite(difference):
                return None
            if difference <= self.tolerances.convergence * max(1.0, float(np.linalg.norm(nxt))):
                return nxt
            if difference >= previous_difference and iteration > 5:
                # Stagnation. For an ill-conditioned isometry the iteration stalls at the rounding
                # floor ~ε·κ(Q)·‖Q‖, above the fixed convergence tolerance, although Q is already an
                # isometry to working precision. Accept it then, by the library's own isometry test.
                return nxt if self.is_metric_isometry(nxt) else None
            previous_difference = difference
            q = nxt
        return q if self.is_metric_isometry(q) else None

    # ------------------------------------------------------------------------------ Gram tests
    def get_metric_gram_matrix(self, basis_matrix) -> np.ndarray:
        b = U.as_matrix(basis_matrix)
        if b.shape[0] != self.dimensions:
            raise ValueError("Basis row count must match the space dimensions.")
        if b.shape[1] == 0:
            return np.zeros((0, 0))
        if self.is_euclidean:
            return U.symmetric_gram(b, b)
        return U.symmetric_gram(b, self.get_metric_weighted_column_vectors(b))

    def _gram_matches_metric(self, matrix, sign: float) -> bool:
        n = self.dimensions
        a = U.as_matrix(matrix)
        ma = self.get_metric_weighted_column_vectors(a)
        norms = U.column_norms(a)
        tol = self.metric_check_tolerance
        mu = self.metric_entry_scale
        g = U.lane_dot_matrix(a, ma)
        expected = sign * self.get_metric_matrix()
        bound = tol * np.maximum(np.abs(expected), mu * np.outer(norms, norms))
        lower = np.tril(np.ones((n, n), dtype=bool))
        return bool(np.all((np.abs(g - expected) <= bound)[lower]))

    def _check_column_gram(self, basis_matrix, pseudo: bool) -> bool:
        b = U.as_matrix(basis_matrix)
        k = b.shape[1]
        mb = self.get_metric_weighted_column_vectors(b)
        norms = U.column_norms(b)
        tol = self.metric_check_tolerance
        mu = self.metric_entry_scale
        g = U.lane_dot_matrix(b, mb) if k else np.zeros((0, 0))
        for i in range(k):
            scale = mu * norms[i] * norms[i]
            gi = g[i, i]
            if pseudo:
                abs_g = abs(gi)
                is_null = abs_g <= tol * scale
                is_unit = abs(abs_g - 1.0) <= tol * max(1.0, scale)
                if not is_null and not is_unit:
                    return False
            elif not abs(gi - 1.0) <= tol * max(1.0, scale):
                return False
            for j in range(i):
                if not abs(g[i, j]) <= tol * mu * norms[i] * norms[j]:
                    return False
        return True

    def _is_isometry_in_exp_image_core(self, isometry, definite: bool) -> bool:
        n = self.dimensions
        a = U.as_matrix(isometry)
        if a.shape != (n, n):
            return False
        if definite:
            return float(np.linalg.det(a)) > 0.0
        if not np.all(np.isfinite(a)):
            return False
        a_norm = float(np.linalg.norm(a))
        t, _ = la.real_schur(a)
        sizes = la.elementary_block_sizes(t)
        determinant_sign = 1
        negatives: list[float] = []
        off_block_sq = 0.0
        k = 0
        for size in sizes:
            end = k + size
            off_block_sq += float(np.sum(t[k:end, end:] ** 2))
            if size == 1:
                lam = t[k, k]
                if lam == 0.0:
                    return False
                if lam < 0.0:
                    determinant_sign = -determinant_sign
                    negatives.append(float(lam))
                k = end
                continue
            ta, tb, tc, td = t[k, k], t[k, k + 1], t[k + 1, k], t[k + 1, k + 1]
            mid = 0.5 * (ta + td)
            half = 0.5 * (ta - td)
            disc = half * half + tb * tc
            if disc < 0.0:
                k = end
                continue
            root = math.sqrt(disc)
            for lam in (mid + root, mid - root):
                if lam == 0.0:
                    return False
                if lam < 0.0:
                    determinant_sign = -determinant_sign
                    negatives.append(float(lam))
            k = end
        if determinant_sign < 0:
            return False
        if not negatives:
            return True
        negatives.sort()
        defect_tolerance = 4.0 * np.cbrt(U.MACHINE_EPSILON * a_norm * off_block_sq)
        start = 0
        while start < len(negatives):
            end = start + 1
            while end < len(negatives) and abs(negatives[end] - negatives[end - 1]) <= max(
                self.tolerances.geometric * max(1.0, abs(negatives[end])), defect_tolerance
            ):
                end += 1
            if (end - start) % 2 != 0:
                return False
            start = end
        return True

    # ------------------------------------------------------------------- representation hooks
    @abstractmethod
    def get_metric_coordinate_transform(self) -> np.ndarray | None:
        """T with TᵀJT-style congruence to the canonical form, or None (C# ``GetMetricCoordinateTransform``)."""

    @abstractmethod
    def exp_of_isometry_generator_core(self, generator) -> np.ndarray: ...

    @abstractmethod
    def is_isometry_in_exp_image(self, isometry) -> bool: ...

    @abstractmethod
    def is_valid(self) -> bool: ...

    @abstractmethod
    def metric_matrix_item(self, i: int, j: int) -> float: ...

    @abstractmethod
    def metric_matrix_diagonal_item(self, i: int) -> float: ...

    # ------------------------------------------------------------------------------ metric data
    def get_metric_matrix(self) -> np.ndarray:
        return np.array(self.metric_matrix, copy=True)

    def get_metric_matrix_inverse(self) -> np.ndarray:
        return np.array(self.metric_matrix_inverse, copy=True)

    @abstractmethod
    def get_metric_matrix_diagonal(self) -> np.ndarray: ...

    @abstractmethod
    def get_metric_weighted_vector(self, vector) -> np.ndarray: ...

    @abstractmethod
    def get_metric_weighted_column_vectors(self, column_vector_matrix) -> np.ndarray: ...

    @abstractmethod
    def inner_product(self, u, v) -> float: ...

    @abstractmethod
    def distance_squared(self, u, v) -> float: ...

    def distance(self, u, v) -> float:
        return math.sqrt(abs(self.distance_squared(u, v)))

    def norm(self, v) -> float:
        return math.sqrt(abs(self.norm_squared(v)))

    @abstractmethod
    def norm_squared(self, v) -> float: ...

    def inverse_pseudoscalar_weight(self) -> float:
        value = self.metric_matrix_determinant.value
        det_inverse = 1.0 / value if value != 0.0 else math.inf
        return -det_inverse if U.reverse_is_negative_of_grade(self.dimensions) else det_inverse

    def is_null_vector(self, v) -> bool:
        x = U.as_vector(v, self.dimensions)
        euclidean_norm_sq = U.dot(x, x)
        zero = self.tolerances.zero
        if self.is_euclidean:
            return euclidean_norm_sq <= zero * zero
        if euclidean_norm_sq <= zero * zero:
            return True
        return abs(self.inner_product(x, x)) <= self.tolerances.equivalence * self.metric_entry_scale * euclidean_norm_sq

    # ------------------------------------------------------------------------------ basis data
    def basis_vector(self, i: int) -> np.ndarray:
        if not 0 <= i < self.dimensions:
            raise IndexError(i)          # A3: was ValueError("i"); Grassmann raises IndexError
        e = np.zeros(self.dimensions)
        e[i] = 1.0
        return e

    def basis_column_vectors(self, *index_list: int) -> np.ndarray:
        if len(index_list) == 1 and not isinstance(index_list[0], (int, np.integer)):
            index_list = tuple(index_list[0])
        if any(i < 0 or i >= self.dimensions for i in index_list):
            raise IndexError(tuple(index_list))   # A3: was ValueError("index_list")
        m = np.zeros((self.dimensions, len(index_list)))
        for c, r in enumerate(index_list):
            m[r, c] = 1.0
        return m

    def concatenate_bases(self, *subspaces) -> np.ndarray:
        if len(subspaces) == 1 and not hasattr(subspaces[0], "subspace_dimensions"):
            subspaces = tuple(subspaces[0])
        if not subspaces:
            raise ValueError("At least one subspace is required.")
        n = self.dimensions
        for s in subspaces:
            if s.space_dimensions != n:
                raise ValueError("All subspaces must belong to the same ambient space.")
        blocks = [s.basis_matrix for s in subspaces if s.subspace_dimensions > 0]
        return np.hstack(blocks) if blocks else np.zeros((n, 0))

    def get_reciprocal_frame(self, frame) -> np.ndarray:
        f = U.as_matrix(frame)
        x = la.reciprocal_frame(f, self.tolerances.rank, None if self.is_euclidean else self._inverse_gram_product)
        if x is not None:
            return x
        return f @ la.symmetric_pseudo_inverse(self.get_metric_gram_matrix(f), self.tolerances.rank)

    def _inverse_gram_product(self, q: np.ndarray) -> np.ndarray | None:
        """``Q (QᵀMQ)⁻¹`` for orthonormal Q, or ``None`` if the Gram matrix is singular to tolerance."""
        lam, v = np.linalg.eigh(U.symmetrize(self.get_metric_gram_matrix(q)))
        if not np.min(np.abs(lam)) > self.tolerances.rank * max(self.metric_entry_scale, float(np.max(np.abs(lam)))):
            return None
        return ((q @ v) / lam) @ v.T

    # ------------------------------------------------------------------------------ frame maps
    def get_optimal_subspace_rotation_matrix(self, frame_a, frame_b, weights=None) -> np.ndarray:
        a, b = U.as_matrix(frame_a), U.as_matrix(frame_b)
        if self.is_euclidean:
            return la.optimal_euclidean_subspace_rotation_of_frames(a, b, weights)
        qa = la.orthonormalize_columns(a)
        qb = la.orthonormalize_columns(b)
        x, _, yt = np.linalg.svd(qa.T @ qb)
        return self.get_optimal_frame_rotation_matrix_via_newton(qa @ x, qb @ yt.T)

    def get_optimal_frame_rotation_matrix(self, frame_a, frame_b, weights=None) -> np.ndarray:
        a, b = U.as_matrix(frame_a), U.as_matrix(frame_b)
        if self.is_euclidean:
            return la.optimal_euclidean_frame_rotation_weighted(a, b, weights)
        if self.is_positive_definite:
            lt = self.get_metric_coordinate_transform()
            if lt is None:
                return la.optimal_euclidean_frame_rotation_weighted(a, b, weights)
            r_euc = la.optimal_euclidean_frame_rotation_weighted(lt @ a, lt @ b, weights)
            return np.linalg.solve(lt, r_euc @ lt)
        return self.get_optimal_frame_rotation_matrix_via_newton(a, b)

    def get_optimal_frame_isometry_matrix(self, frame_a, frame_b, weights=None) -> np.ndarray:
        a, b = U.as_matrix(frame_a), U.as_matrix(frame_b)
        if self.is_euclidean:
            return la.optimal_euclidean_frame_isometry_weighted(a, b, weights)
        if self.is_positive_definite:
            lt = self.get_metric_coordinate_transform()
            if lt is None:
                return la.optimal_euclidean_frame_isometry_weighted(a, b, weights)
            r_euc = la.optimal_euclidean_frame_isometry_weighted(lt @ a, lt @ b, weights)
            return np.linalg.solve(lt, r_euc @ lt)
        return self.get_optimal_frame_isometry_matrix_via_newton(a, b)

    def validate_frame_pair(self, frame_a, frame_b) -> None:
        a, b = U.as_matrix(frame_a), U.as_matrix(frame_b)
        n = self.dimensions
        if a.shape[0] != n or b.shape[0] != n:
            raise ValueError("Frame row count must match the space dimensions.")
        if a.shape[1] != b.shape[1]:
            raise ValueError("Frames must have the same column count.")

    def _frames_agree(self, a, b) -> bool:
        return float(np.linalg.norm(b - a)) <= self.tolerances.geometric * max(1.0, float(np.linalg.norm(a)))

    def get_optimal_frame_rotation_matrix_via_newton(self, frame_a, frame_b) -> np.ndarray:
        a, b = U.as_matrix(frame_a), U.as_matrix(frame_b)
        if self.is_euclidean:
            self.validate_frame_pair(a, b)
            if self._frames_agree(a, b):
                return np.eye(self.dimensions)
            return la.optimal_euclidean_frame_rotation(a, b)
        return self._get_optimal_frame_isometry_via_newton_core(a, b, la.optimal_euclidean_frame_rotation, True)

    def get_optimal_frame_isometry_matrix_via_newton(self, frame_a, frame_b) -> np.ndarray:
        a, b = U.as_matrix(frame_a), U.as_matrix(frame_b)
        if self.is_euclidean:
            self.validate_frame_pair(a, b)
            if self._frames_agree(a, b):
                return np.eye(self.dimensions)
            return la.optimal_euclidean_frame_isometry(a, b)
        return self._get_optimal_frame_isometry_via_newton_core(a, b, la.optimal_euclidean_frame_isometry, False)

    # ------------------------------------------------------------------------------ Gram predicates
    def check_column_euclidean_gram(self, basis_matrix, pseudo: bool) -> bool:
        b = U.as_matrix(basis_matrix)
        k = b.shape[1]
        norms = U.column_norms(b)
        tol = self.metric_check_tolerance
        g = U.lane_dot_matrix(b, b) if k else np.zeros((0, 0))
        for i in range(k):
            scale = norms[i] * norms[i]
            gi = g[i, i]
            if pseudo:
                abs_g = abs(gi)
                if not (abs_g <= tol * scale) and not (abs(abs_g - 1.0) <= tol * max(1.0, scale)):
                    return False
            elif not abs(gi - 1.0) <= tol * max(1.0, scale):
                return False
            for j in range(i):
                if not abs(g[i, j]) <= tol * norms[i] * norms[j]:
                    return False
        return True

    def is_metric_orthonormal(self, basis_matrix) -> bool:
        b = U.as_matrix(basis_matrix)
        if b.shape[0] != self.dimensions:
            return False
        return self.check_column_euclidean_gram(b, False) if self.is_euclidean else self._check_column_gram(b, False)

    def is_metric_pseudo_orthonormal(self, basis_matrix) -> bool:
        b = U.as_matrix(basis_matrix)
        if b.shape[0] != self.dimensions:
            return False
        return self.check_column_euclidean_gram(b, True) if self.is_euclidean else self._check_column_gram(b, True)

    def gram_matches_euclidean(self, matrix, sign: float) -> bool:
        a = U.as_matrix(matrix)
        n = self.dimensions
        norms = U.column_norms(a)
        tol = self.metric_check_tolerance
        g = U.lane_dot_matrix(a, a)
        expected = sign * np.eye(n)
        bound = tol * np.maximum(np.abs(expected), np.outer(norms, norms))
        lower = np.tril(np.ones((n, n), dtype=bool))
        return bool(np.all((np.abs(g - expected) <= bound)[lower]))

    def is_metric_isometry(self, matrix) -> bool:
        a = U.as_matrix(matrix)
        n = self.dimensions
        if a.shape != (n, n):
            return False
        return self.gram_matches_euclidean(a, 1.0) if self.is_euclidean else self._gram_matches_metric(a, 1.0)

    def is_isometry_map(self, matrix) -> bool:
        return self.is_metric_isometry(matrix)

    def is_anti_isometry_map(self, matrix) -> bool:
        a = U.as_matrix(matrix)
        n = self.dimensions
        if a.shape != (n, n):
            return False
        return self.gram_matches_euclidean(a, -1.0) if self.is_euclidean else self._gram_matches_metric(a, -1.0)

    # ------------------------------------------------------------------------------ similarity
    def _square_matrix(self, matrix) -> np.ndarray:
        a = U.as_matrix(matrix)
        n = self.dimensions
        if a.shape != (n, n):
            raise ValueError("Matrix must be square and match the space dimensions.")
        return a

    def get_similarity_map_ratio(self, matrix) -> tuple[float, float]:
        """``(residual, sigma)``: least-squares σ with AᵀMA ≈ σM and ‖AᵀMA − σM‖_F."""
        if self.is_euclidean:
            return self.get_euclidean_similarity_map_ratio(matrix)
        a = self._square_matrix(matrix)
        n = self.dimensions
        ma = self.get_metric_weighted_column_vectors(a)
        gram = U.lane_dot_matrix(a, ma)
        gram = np.tril(gram) + np.tril(gram, -1).T
        m = self.metric_matrix
        num_terms, den_terms = [], []
        for i in range(n):
            for j in range(i + 1):
                mult = 1.0 if i == j else 2.0
                num_terms.append(mult * gram[i, j] * m[i, j])
                den_terms.append(mult * m[i, j] * m[i, j])
        numerator = U.neumaier_sum(num_terms)
        denominator = U.neumaier_sum(den_terms)
        if not denominator > 0.0:
            return math.sqrt(U.dot(gram.ravel(), gram.ravel())), 1.0
        sigma = numerator / denominator
        r = gram - sigma * m
        return math.sqrt(float(np.sum(r * r))), sigma

    def get_euclidean_similarity_map_ratio(self, matrix) -> tuple[float, float]:
        a = self._square_matrix(matrix)
        n = self.dimensions
        gram = U.lane_dot_matrix(a, a)
        gram = np.tril(gram) + np.tril(gram, -1).T
        numerator = U.neumaier_sum(np.diag(gram))
        denominator = U.neumaier_sum([1.0] * n)
        if not denominator > 0.0:
            return math.sqrt(U.dot(gram.ravel(), gram.ravel())), 1.0
        sigma = numerator / denominator
        r = gram - sigma * np.eye(n)
        return math.sqrt(float(np.sum(r * r))), sigma

    def is_similarity_map(self, matrix) -> tuple[bool, float]:
        a = U.as_matrix(matrix)
        if self.is_euclidean:
            error, sigma = self.get_euclidean_similarity_map_ratio(a)
            frob_sq = float(np.sum(a * a))
            scale = max(abs(sigma) * math.sqrt(self.dimensions), frob_sq)
            return error <= self.metric_check_tolerance * max(scale, 5e-324), sigma
        error, sigma = self.get_similarity_map_ratio(a)
        frob_sq = float(np.sum(a * a))
        metric_frobenius = float(np.linalg.norm(self.metric_matrix))
        scale = max(abs(sigma) * metric_frobenius, self.metric_entry_scale * frob_sq)
        return error <= self.metric_check_tolerance * max(scale, 5e-324), sigma

    def estimate_similarity_scale_squared(self, matrix) -> float:
        a = self._square_matrix(matrix)
        n = self.dimensions
        if self.is_euclidean:
            return U.neumaier_sum([U.dot(a[:, i], a[:, i]) for i in range(n)]) / n
        rank = self.metric_rank
        if rank == 0:
            return math.nan
        ma = self.get_metric_weighted_column_vectors(a)
        inverse = self.metric_matrix_inverse
        terms = []
        for i in range(n):
            mii = inverse[i, i]
            if mii != 0.0:
                terms.append(mii * U.dot(a[:, i], ma[:, i]))
            for j in range(i):
                mij = inverse[i, j]
                if mij == 0.0:
                    continue
                terms.append(2.0 * mij * U.dot(a[:, i], ma[:, j]))
        return U.neumaier_sum(terms) / rank

    def estimate_similarity_scale(self, matrix) -> float:
        s2 = self.estimate_similarity_scale_squared(matrix)
        return math.sqrt(s2) if math.isfinite(s2) and s2 > 0.0 else math.nan

    def is_bivector_exp(self, matrix) -> bool:
        return self.is_metric_isometry(matrix) and self.is_isometry_in_exp_image(matrix)

    def is_metric_skew_symmetric(self, matrix) -> bool:
        a = U.as_matrix(matrix)
        n = self.dimensions
        if a.shape != (n, n):
            return False
        if self.is_euclidean:
            return U.is_near_skew_symmetric(a, self.tolerances.zero)
        return U.is_near_skew_symmetric(self.get_metric_weighted_column_vectors(a), self.tolerances.zero)

    # ------------------------------------------------------------------------ bivector conversions
    @abstractmethod
    def bivector_isometry_generator_from_coefficients_matrix(self, bivector) -> np.ndarray: ...

    @abstractmethod
    def bivector_coefficients_from_isometry_generator_matrix(self, bivector) -> np.ndarray: ...

    def bivector_coefficients_matrix_from_rotor_matrix(self, rotor) -> np.ndarray:
        return self.bivector_coefficients_from_isometry_generator_matrix(self.bivector_isometry_generator_matrix_from_rotor_matrix(rotor))

    @abstractmethod
    def bivector_isometry_generator_matrix_from_rotor_matrix(self, rotor) -> np.ndarray: ...

    @abstractmethod
    def random_bivector_isometry_generator_matrix(self, rng: np.random.Generator, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray: ...

    @abstractmethod
    def random_orthonormal_matrix(self, rng: np.random.Generator | None = None, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray: ...

    def align_bases(self, source_basis, target_basis) -> tuple[np.ndarray, np.ndarray]:
        s, t = U.as_matrix(source_basis), U.as_matrix(target_basis)
        if self.is_euclidean:
            return la.align_orthonormal_frame(s, t, self.tolerances.zero)
        m = self.get_optimal_frame_isometry_matrix(s, t)
        return m @ s, m
