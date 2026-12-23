"""Port of ``QuadraticSubspaceBase`` and ``QuadraticSubspace<TSpace, TSubspace, TBivector, TSimilitude>``.

A blade of a quadratic space (V, M) is stored the same way as a Grassmann blade (an orthonormal n x k
basis Q and a weight w), so this class extends :class:`GrassmannSubspace` and overrides every member whose
C# body reads the metric: Gram data, norms, contractions, projections, duals, angles and distances.

Members that are pure Euclidean geometry of the stored frame (spans, orientation, join/meet, slerp, Karcher
mean, Hodge data) are inherited unchanged, exactly as in C#, where ``QuadraticSubspaceBase`` uses the
Euclidean cross-Gram ``QᵀQ'`` for them.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ..kernels import linalg as la
from ..kernels import utils as U
from ..kernels.determinants import DeterminantData
from .grassmann import GrassmannSubspace, _determinant_sign, weighted_determinant

if TYPE_CHECKING:  # pragma: no cover
    from ..spaces.quadratic import QuadraticSpace


class QuadraticSubspace(GrassmannSubspace):
    """A weighted subspace (blade) of a quadratic space with a general symmetric metric M."""

    __slots__ = ("_mq", "_gram", "_gram_det", "_gram_vectors", "_gram_values", "_gram_threshold", "_gram_pinv", "_gram_isqrt", "_metric_reciprocal")

    def __init__(self, space: "QuadraticSpace", basis_vectors, weight: float = 1.0, assume_orthonormal: bool = False) -> None:
        if space is None:
            raise ValueError("space")
        super().__init__(space, basis_vectors, weight, assume_orthonormal)
        self._mq = None
        self._gram = None
        self._gram_det = None
        self._gram_vectors = None
        self._metric_reciprocal = None
        self._gram_values = None
        self._gram_threshold = 0.0
        self._gram_pinv = None
        self._gram_isqrt = None

    # ------------------------------------------------------------- identities

    @property
    def base_space(self) -> "QuadraticSpace":
        return self._space

    @property
    def base_grassmann_space(self):
        return self._space.base_grassmann_space

    @property
    def base_grassmann_subspace(self) -> GrassmannSubspace:
        return GrassmannSubspace(self._space.base_grassmann_space, self._basis, self._weight, True)

    @property
    def _metric_entry_scale(self) -> float:
        return self._space.metric_entry_scale

    @property
    def is_euclidean_metric(self) -> bool:
        return self._space.is_euclidean

    # ---------------------------------------------------------------- Gram data

    @property
    def metric_weighted_basis(self) -> np.ndarray:
        if self._mq is None:
            mq = np.array(self._space.get_metric_weighted_column_vectors(self._basis), dtype=np.float64)
            mq.setflags(write=False)
            self._mq = mq
        return self._mq

    @property
    def metric_gram_matrix(self) -> np.ndarray:
        if self._gram is None:
            k = self.subspace_dimensions
            if k == 0:
                g = np.zeros((0, 0))
            elif self._space.is_euclidean:
                g = np.eye(k)
            else:
                g = U.symmetric_gram(self._basis, self.metric_weighted_basis)
            g.setflags(write=False)
            self._gram = g
        return self._gram

    @property
    def weighted_metric_gram_matrix(self) -> np.ndarray:
        k = self.subspace_dimensions
        g = np.array(self.metric_gram_matrix)
        if k == 0 or self._weight == 1.0:
            return g
        g *= abs(self._weight) ** (2.0 / k)
        if self._weight < 0.0:
            last = k - 1
            g[last, :last] = -g[last, :last]
            g[:last, last] = -g[:last, last]
        return g

    @property
    def metric_gram_matrix_determinant(self) -> tuple[int, float]:
        """``(sign, log|det G|)`` of the metric Gram matrix."""
        det = self.gram_determinant_data
        return det.sign, det.log_abs

    @property
    def gram_determinant_data(self) -> DeterminantData:
        """``det G`` of the metric Gram matrix as a mantissa and an exponent (cached)."""
        if self._gram_det is None:
            if self.subspace_dimensions == 0 or self._space.is_euclidean:
                self._gram_det = DeterminantData(1.0)
            else:
                self._gram_det = DeterminantData.from_square_matrix(self.metric_gram_matrix, self.tolerances.zero)
        return self._gram_det

    def _ensure_gram_spectrum(self) -> None:
        if self._gram_values is not None:
            return
        k = self.subspace_dimensions
        if k == 0:
            self._gram_vectors = np.zeros((0, 0))
            self._gram_values = np.zeros(0)
            self._gram_threshold = 0.0
            return
        if self._space.is_euclidean:
            self._gram_vectors = np.eye(k)
            self._gram_values = np.ones(k)
            self._gram_threshold = self.tolerances.rank
            return
        lam, vec = np.linalg.eigh(self.metric_gram_matrix)
        max_abs = float(np.max(np.abs(lam)))
        self._gram_vectors = vec
        self._gram_values = lam
        self._gram_threshold = self.tolerances.rank * max(self._metric_entry_scale, max_abs)

    @property
    def metric_gram_rank(self) -> int:
        self._ensure_gram_spectrum()
        return int(np.sum(np.abs(self._gram_values) > self._gram_threshold))

    @property
    def metric_gram_pseudo_inverse(self) -> np.ndarray:
        if self._gram_pinv is None:
            k = self.subspace_dimensions
            if k == 0:
                self._gram_pinv = np.zeros((0, 0))
            elif self._space.is_euclidean:
                self._gram_pinv = np.eye(k)
            else:
                self._ensure_gram_spectrum()
                lam = self._gram_values
                big = np.abs(lam) > self._gram_threshold
                f = np.where(big, 1.0 / np.where(big, lam, 1.0), 0.0)
                self._gram_pinv = U.symmetric_spectral_function(self._gram_vectors, f)
        return self._gram_pinv

    @property
    def metric_inverse_square_root(self) -> np.ndarray:
        if self._gram_isqrt is None:
            k = self.subspace_dimensions
            if k == 0:
                self._gram_isqrt = np.zeros((0, 0))
            elif self._space.is_euclidean:
                self._gram_isqrt = np.eye(k)
            else:
                self._ensure_gram_spectrum()
                lam = np.abs(self._gram_values)
                big = lam > self._gram_threshold
                f = np.where(big, 1.0 / np.sqrt(np.where(big, lam, 1.0)), 0.0)
                self._gram_isqrt = U.symmetric_spectral_function(self._gram_vectors, f)
        return self._gram_isqrt

    def is_null(self) -> bool:
        return self.subspace_dimensions > 0 and self.metric_gram_rank < self.subspace_dimensions

    def _definite_gram_sign(self) -> int:
        k = self.subspace_dimensions
        if k == 0:
            return 0
        if self._space.is_euclidean:
            return 1
        lam = np.linalg.eigvalsh(self.metric_gram_matrix)
        threshold = self.tolerances.rank * max(self._metric_entry_scale, float(np.max(np.abs(lam))))
        pos = int(np.sum(lam > threshold))
        neg = int(np.sum(lam < -threshold))
        return 1 if pos == k else (-1 if neg == k else 0)

    def _solve_symmetric(self, system: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        lam, v = np.linalg.eigh(system)
        threshold = self.tolerances.rank * max(self._metric_entry_scale, float(np.max(np.abs(lam))) if lam.size else 0.0)
        c = v.T @ rhs
        big = np.abs(lam) > threshold
        c = np.where(big, c / np.where(big, lam, 1.0), 0.0)
        return v @ c

    def _shared_direction_count(self, other: "QuadraticSubspace") -> int:
        k1, k2 = self.subspace_dimensions, other.subspace_dimensions
        if k1 == 0 or k2 == 0:
            return 0
        s = np.linalg.svd(np.hstack([self._basis, other._basis]), compute_uv=False)
        max_s = float(s[0]) if s.size else 0.0
        rank = int(np.sum(s > self.tolerances.rank * max(1.0, max_s)))
        return int(min(max(k1 + k2 - rank, 0), min(k1, k2)))

    def get_euclidean_rejection_basis(self, target_basis, projection_basis) -> np.ndarray:
        t = U.as_matrix(target_basis)
        p = U.as_matrix(projection_basis)
        if p.shape[1] == 0:
            return t.copy()
        if t.shape[1] == 0:
            return np.zeros((t.shape[0], 0))
        return t - p @ (p.T @ t)

    # ------------------------------------------------------------------- norms

    def hermitian_norm_squared(self) -> float:
        if self.subspace_dimensions == 0:
            return self._weight * self._weight
        return abs(weighted_determinant(self._weight, self._weight, self.gram_determinant_data))

    def hermitian_norm(self) -> float:
        return math.sqrt(abs(self.hermitian_norm_squared()))

    def magnitude_squared(self) -> float:
        if self.subspace_dimensions == 0:
            return self._weight * self._weight
        return weighted_determinant(self._weight, self._weight, self.gram_determinant_data)

    def magnitude(self) -> float:
        return math.sqrt(abs(self.magnitude_squared()))

    def metric_volume(self) -> float:
        """``sqrt(|det G|)``."""
        return self.gram_determinant_data.sqrt_of_abs()

    def pseudoscalar_scaling_factor(self) -> float:
        o = self.pseudoscalar_orientation()
        if o == 0:
            return 0.0
        volume = self.metric_volume()
        if math.isinf(volume) and abs(self._weight) <= self.tolerances.zero:
            return 0.0
        s = self._weight * volume
        return s if o > 0 else -s

    def is_orthogonal_to(self, other: "QuadraticSubspace") -> bool:
        return float(np.linalg.norm(self.get_cross_gram_matrix(other))) < self.tolerances.geometric * max(
            self._metric_entry_scale, 5e-324
        )

    def get_volume_contraction_factor(self, new_subspace: "QuadraticSubspace") -> float:
        if self.is_zero() or new_subspace.is_zero():
            return 0.0
        old, new = self.gram_determinant_data, new_subspace.gram_determinant_data
        if old.sign == 0 or new.sign == 0:
            return 0.0
        return new.divide(old).sqrt_of_abs()

    def get_effective_volume_contraction_factor(self, new_subspace: "QuadraticSubspace") -> float:
        v = self.get_volume_contraction_factor(new_subspace)
        return 0.0 if v == 0.0 else abs(new_subspace._weight / self._weight) * v

    # ----------------------------------------------------------------- addition

    def _combine_same_grade(self, other: "QuadraticSubspace", subtract: bool) -> "QuadraticSubspace":
        k, n = self.subspace_dimensions, self.space_dimensions
        verb = "subtract" if subtract else "add"
        if k != other.subspace_dimensions:
            raise RuntimeError(
                f"Dimension mismatch: Cannot {verb} a grade-{other.subspace_dimensions} subspace "
                f"{'from' if subtract else 'to'} a grade-{k} subspace."
            )
        sgn = -1.0 if subtract else 1.0
        if k == 0:
            return self.with_weight(self._weight + sgn * other._weight)
        if k == 1:
            return self._space.vector(self.to_vector() + sgn * other.to_vector())
        z = self.tolerances.zero
        if k == n - 1:
            n1 = self.get_euclidean_oriented_hyperplane_normal()
            n2 = other.get_euclidean_oriented_hyperplane_normal()
            return self._space.hyperplane_from_euclidean_normal(n1 + sgn * n2)
        if k == n:
            rel = _determinant_sign(self._basis, z) * _determinant_sign(other._basis, z)
            return self.with_weight(self._weight + sgn * other._weight * rel)
        cross = self._basis.T @ other._basis
        frob_sq = float(np.sum(cross * cross))
        if abs(frob_sq - k) > self.tolerances.equivalence * k:
            raise RuntimeError(
                f"Subspaces are not parallel. {'Subtraction' if subtract else 'Addition'} would result in a "
                "mathematically invalid or mixed-grade structure."
            )
        rel = _determinant_sign(cross, 0.0)
        return self.with_weight(self._weight + sgn * other._weight * rel)

    def contains(self, other: "QuadraticSubspace") -> bool:
        c = self._basis.T @ other._basis
        return float(np.linalg.norm(other._basis - self._basis @ c)) < self.tolerances.geometric

    # ------------------------------------------------------------- involutions

    def ga_hermitian_conjugate(self, scalar: float = 1.0) -> "QuadraticSubspace":
        if self.subspace_dimensions == 0:
            return self.times(scalar)
        sign = self.metric_gram_matrix_determinant[0]
        if sign > 0:
            return self.ga_reverse(scalar)
        if sign < 0:
            return self.ga_reverse(-scalar)
        return self.with_weight(0.0)

    def ga_hermitian_inverse(self, scalar: float = 1.0) -> "QuadraticSubspace":
        d = self.hermitian_norm_squared()
        if not (math.isfinite(scalar) and math.isfinite(d) and d != 0.0):
            raise RuntimeError("blade is not invertible")
        return self.ga_hermitian_conjugate(scalar / d)

    def ga_undual(self, scaling_factor: float = 1.0) -> "QuadraticSubspace":
        scale = -scaling_factor if U.reverse_is_negative_of_grade(self.subspace_dimensions) else scaling_factor
        if self._space.is_euclidean:
            return self.hodge_dual(scale)
        image = self._space.subspace(self.metric_weighted_basis, self._weight, False)
        if image.subspace_dimensions != self.subspace_dimensions:
            return self._space.scalar_zero()
        return image.hodge_dual(scale)

    def ga_dual(self, scaling_factor: float = 1.0) -> "QuadraticSubspace":
        inv = self._space.inverse_pseudoscalar_weight()
        if not math.isfinite(inv):
            raise RuntimeError(
                "The dual is undefined in a degenerate metric (the pseudoscalar has no inverse). "
                "Use GaUndual (contraction onto I)."
            )
        return self.ga_undual(inv * scaling_factor)

    def ga_exp(self) -> tuple[float, "QuadraticSubspace"]:
        if self.subspace_dimensions != 2:
            raise RuntimeError("Not a 2-blade")
        signature = self.squared()
        if abs(signature) <= self.tolerances.zero:
            return 1.0, self
        alpha = math.sqrt(abs(signature))
        if signature < 0:
            return math.cos(alpha), self.times(math.sin(alpha) / alpha)
        return U.cs_cosh(alpha), self.times(U.cs_sinh(alpha) / alpha)

    # ----------------------------------------------------------------- products

    def inner_product(self, other: "QuadraticSubspace") -> float:
        k = self.subspace_dimensions
        if k != other.subspace_dimensions:
            return 0.0
        if k == 0:
            return self._weight * other._weight
        det = (
            self.gram_determinant_data
            if self is other
            else DeterminantData.from_square_matrix(self.get_cross_gram_matrix(other), self.tolerances.zero)
        )
        value = weighted_determinant(self._weight, other._weight, det)
        return -value if U.reverse_is_negative_of_grade(k) else value

    # ------------------------------------------------------------------- maps

    def map_using_cga_musical_isomorphism(self) -> "QuadraticSubspace":
        if self._space.is_euclidean:
            return self
        if not self._space.is_minkowski:
            raise RuntimeError("Can't apply this map to a non-Minkowski quadratic subspace")
        n = self.space_dimensions
        ne = n - 2
        b = self._basis.copy()
        ep = self._basis[ne, :]
        em = self._basis[ne + 1, :]
        b[ne, :] = 1.25 * ep - 0.75 * em
        b[ne + 1, :] = 0.75 * ep - 1.25 * em
        return self._from_linear_image(b, self._weight, 0.0)

    # -------------------------------------------------------------- projections

    def get_metric_cross_matrix(self, columns) -> np.ndarray:
        c = U.as_matrix(columns)
        n = self.space_dimensions
        if c.shape[0] != n:
            raise ValueError("Row count must match the space dimensions.")
        return U.cross_product(self.metric_weighted_basis, c)

    def get_metric_cross_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector)
        if v.shape[0] != self.space_dimensions:
            raise ValueError("Vector dimension must match the space dimensions.")
        k = self.subspace_dimensions
        if k == 0:
            return np.zeros(0)
        return np.asarray(U.lane_reduce(self.metric_weighted_basis.T * v[None, :]), dtype=np.float64)

    def get_cross_gram_matrix(self, other: "QuadraticSubspace") -> np.ndarray:
        if self is other:
            return np.array(self.metric_gram_matrix)
        return self.get_metric_cross_matrix(other._basis)

    def project_column_vectors(self, column_vectors) -> np.ndarray:
        c = U.as_matrix(column_vectors)
        n, k = self.space_dimensions, self.subspace_dimensions
        if c.shape[0] != n:
            raise ValueError("Row count must match the space dimensions.")
        if k == 0:
            return np.zeros_like(c)
        if k == n:
            return c.copy()
        return self._basis @ self._projection_coordinates(c)

    def project_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector)
        n, k = self.space_dimensions, self.subspace_dimensions
        if v.shape[0] != n:
            raise ValueError("Vector dimension must match the space dimensions.")
        if k == 0:
            return np.zeros(n)
        if k == n:
            return v.copy()
        return self._basis @ self._projection_coordinates(v)

    # On a degenerate metric the Gram matrix QᵀMQ has squared the condition number of the non-null part of
    # the basis. The reciprocal basis R below is computed from √|M|·Q directly, so G⁺·QᵀMv = Rᵀv keeps the
    # accuracy that the pseudo-inverse of G loses.

    @property
    def metric_reciprocal_basis(self) -> np.ndarray | None:
        """``R = M Q G⁺`` for a degenerate diagonal metric, else ``None`` (then use the Gram matrix)."""
        if self._metric_reciprocal is None:
            self._metric_reciprocal = (self._compute_metric_reciprocal_basis(),)
        return self._metric_reciprocal[0]

    def _compute_metric_reciprocal_basis(self) -> np.ndarray | None:
        if self.subspace_dimensions == 0 or not self._space.is_degenerate:
            return None
        m = self._space.metric_matrix
        d = np.diag(m)
        if np.count_nonzero(m - np.diag(d)):
            return None
        root = np.sqrt(np.abs(d))
        u, s, vt = np.linalg.svd(root[:, None] * self._basis, full_matrices=False)
        rank = self.tolerances.rank
        r = int(np.sum(s * s > rank * max(self._metric_entry_scale, float(s[0]) ** 2)))
        if r == 0:
            return np.zeros_like(self._basis)
        u, s, vt = u[:, :r], s[:r], vt[:r, :]
        # G = V s (UᵀSU) s Vᵀ with S = sign(M): the middle factor carries the signature.
        su = np.sign(d)[:, None] * u
        lam, w = np.linalg.eigh(U.symmetrize(u.T @ su))
        if np.min(np.abs(lam)) <= rank:
            return None
        return root[:, None] * (su @ ((w / lam) @ (w.T @ (vt / s[:, None]))))

    def _projection_coordinates(self, x: np.ndarray) -> np.ndarray:
        """``G⁺ QᵀM x`` for a vector or for the columns of a matrix."""
        reciprocal = self.metric_reciprocal_basis
        if reciprocal is not None:
            return reciprocal.T @ x
        y = self.get_metric_cross_vector(x) if x.ndim == 1 else self.get_metric_cross_matrix(x)
        return y if self._space.is_euclidean else self.metric_gram_pseudo_inverse @ y

    def get_projection_matrix(self) -> np.ndarray:
        n, k = self.space_dimensions, self.subspace_dimensions
        if k == 0:
            return np.zeros((n, n))
        if k == n:
            return np.eye(n)
        if self.metric_reciprocal_basis is not None:
            return self._basis @ self.metric_reciprocal_basis.T
        left = self._basis if self._space.is_euclidean else self._basis @ self.metric_gram_pseudo_inverse
        return left @ self.metric_weighted_basis.T

    def subtract_normal_component(self, normal_vector, factor: float, null_normal_message: str | None = None) -> "QuadraticSubspace":
        nv = U.as_vector(normal_vector)
        n = self.space_dimensions
        if nv.shape[0] != n:
            raise ValueError("Vector dimension must match ambient space dimension.")
        en = U.safe_norm(nv)
        if not en > 0.0 or not math.isfinite(en):
            raise ValueError("Normal vector must be non-zero and finite.")
        mn2 = self._space.norm_squared(nv)
        if not abs(mn2) > self.tolerances.zero * self._metric_entry_scale * en * en:
            raise RuntimeError(null_normal_message or "Reflection undefined for a null vector normal.")
        overlaps = self.get_metric_cross_vector(nv)
        scale = factor / mn2
        b = self._basis - np.outer(nv, scale * overlaps)
        # A reflection (factor 2) keeps every dimension; a projection can lose one.
        size = 0.0 if factor == 2.0 else max(1.0, float(np.linalg.norm(b)))
        return self._from_linear_image(b, self._weight, size)

    def reflect_in_hyper_plane(self, normal) -> "QuadraticSubspace":
        return self.subtract_normal_component(normal, 2.0, "Reflection undefined for a null vector normal.")

    def project_on_hyper_plane(self, normal) -> "QuadraticSubspace":
        return self.subtract_normal_component(normal, 1.0, "Cannot project onto a hyperplane defined by a null vector.")

    # ------------------------------------------------------- duals/complements

    def complement(self, new_scale: float = 1.0) -> "QuadraticSubspace":
        n, k = self.space_dimensions, self.subspace_dimensions
        z = self.tolerances.zero
        if k == 0:
            return self._space.pseudoscalar(new_scale)
        if k == n:
            # Same orientation rule as k < n (det[B | C] > 0): the complement of a full-grade blade
            # is the scalar sign(det B)·s, as in hodge_dual. (A22/A27 had dropped the sign.)
            sign = _determinant_sign(self._basis, z)
            return self._space.scalar(new_scale * (-1.0 if sign < 0 else 1.0))
        if self._space.is_euclidean:
            _, comp = self.get_hodge_dual_data()
            exact = True
        else:
            image = self._space.subspace(self.metric_weighted_basis, 1.0, False)
            _, comp = image.get_hodge_dual_data()
            exact = image.subspace_dimensions == k
        comp = np.array(comp)
        if exact and comp.shape[1] > 0 and _determinant_sign(np.hstack([self._basis, comp]), z) < 0:
            comp[:, 0] *= -1.0
        return self._new(comp, new_scale)

    def get_reciprocal_subspace(self) -> "QuadraticSubspace":
        if self._weight == 0.0:
            raise RuntimeError("Cannot compute the reciprocal of a zero subspace.")
        k = self.subspace_dimensions
        if k == 0:
            return self._space.scalar(1.0 / self._weight)
        if self.is_null():
            raise RuntimeError("Cannot compute the reciprocal of a null (degenerate) subspace.")
        denom = weighted_determinant(self._weight, 1.0, self.gram_determinant_data)
        rev = -1.0 if U.reverse_is_negative_of_grade(k) else 1.0
        return self._new(self._basis, rev / denom)

    def get_reciprocal_basis(self) -> np.ndarray:
        if self._space.is_euclidean:
            return self._basis.copy()
        return self._basis @ self.metric_gram_pseudo_inverse

    def get_euclidean_oriented_hyperplane_normal(self) -> np.ndarray:
        return self.get_grassmann_oriented_hyperplane_normal()

    # --------------------------------------------------------------- factoring

    def factor_out_projection_of_vector(self, v) -> "QuadraticSubspace":
        if self.subspace_dimensions == 0:
            raise RuntimeError("Cannot factor a vector out of a scalar subspace.")
        return self._factor_out_local_vector(self._projection_coordinates(U.as_vector(v, self.space_dimensions)))

    def inverse_projection_of_vector(self, vector) -> "QuadraticSubspace":
        if self.subspace_dimensions == 0:
            raise RuntimeError("Left contraction with a scalar subspace yields zero, which has no inverse.")
        y = self.get_metric_cross_vector(vector)
        x = self._projection_coordinates(U.as_vector(vector))
        proj_sq = float(np.dot(x, y))
        if not abs(proj_sq) > self.tolerances.zero * self._metric_entry_scale * float(np.dot(x, x)):
            raise RuntimeError("The projection of the vector onto the subspace is null or zero. Its inverse is undefined.")
        # Deviation from C#: C# returns Vector(Q·x/⟨x,y⟩), whose zero test (‖v‖ <= Zero) turns a valid but
        # short result (a long input vector) into the zero vector. The direction is passed with unit
        # length and the length goes to the weight, so the result is the same blade without that cut-off.
        d = self._basis @ x
        dn = U.safe_norm(d)
        return self._space.vector(d / dn, weight=dn / proj_sq)

    def _coordinates_in_orthonormal_frame(self, z: np.ndarray, v: np.ndarray) -> np.ndarray:
        # A frame that fills the space needs no metric: the coordinates are exact.
        if self._space.is_euclidean or z.shape[1] == z.shape[0]:
            return z.T @ v
        mz = self._space.get_metric_weighted_column_vectors(z)
        return self._solve_symmetric(U.symmetrize(z.T @ mz), mz.T @ v)

    # ---------------------------------------------------------------- distances

    def _is_metric_orthonormal_basis(self, sign: int) -> bool:
        """True when the metric Gram matrix equals ``sign * I`` to within the rounding
        noise of its own entries (``128 eps mu n``), i.e. when the stored
        Euclidean-orthonormal basis is already M-orthonormal.

        For two such subspaces the metric principal angles and the metric gap coincide
        with the Euclidean ones of the stored bases: the M-orthogonal projector
        ``Q G^-1 Q^T M`` degenerates to the Euclidean projector, so the combined-span
        isometry machinery adds only rounding noise and cost. This holds for every
        subspace of an anti-Euclidean space (``M = -I`` => ``G = -I +- eps``) and for
        every pair constructed inside a definite +-1 block.
        """
        k = self.subspace_dimensions
        if k == 0:
            return True
        g = self.metric_gram_matrix
        tolerance = 128.0 * U.MACHINE_EPSILON * max(1.0, self._metric_entry_scale) * self.space_dimensions
        return bool(np.max(np.abs(g - sign * np.eye(k))) <= tolerance) if k else True

    def get_principal_angles(self, subspace2: "QuadraticSubspace") -> list[float]:
        if self.subspace_dimensions == 0 or subspace2.subspace_dimensions == 0:
            return [math.pi / 2.0]
        if self._space.is_euclidean:
            return la.euclidean_principal_angles(self._basis, subspace2._basis)
        ncg = self.metric_inverse_square_root @ self.get_cross_gram_matrix(subspace2) @ subspace2.metric_inverse_square_root
        sv = np.linalg.svd(ncg, compute_uv=False)
        sign_a = self._definite_gram_sign()
        if sign_a != 0 and sign_a == subspace2._definite_gram_sign() and (sv.size == 0 or sv[0] <= 1.0 + self.tolerances.equivalence):
            # Both stored (Euclidean-orthonormal) bases are already M-orthonormal
            # (G_A ≈ G_B ≈ sign_a·I): the isometry x ↦ sign_a·UᵀMx is the identity on them
            # up to rounding, so the metric principal angles are exactly the Euclidean angles
            # of the stored bases. The combined-span SVD, the G_W eigen-decomposition, |G_W|^(1/2)
            # and the five dense products would only add rounding noise (a 3–6× error
            # amplification for anti-Euclidean spaces) and cost. Anti-Euclidean results are
            # now bit-identical to the Euclidean ones, as the mathematics demands.
            if self._is_metric_orthonormal_basis(sign_a) and subspace2._is_metric_orthonormal_basis(sign_a):
                return la.euclidean_principal_angles(self._basis, subspace2._basis)
            on_a = self._basis @ self.metric_inverse_square_root
            on_b = subspace2._basis @ subspace2.metric_inverse_square_root
            u, s, _ = np.linalg.svd(np.hstack([self._basis, subspace2._basis]), full_matrices=False)
            max_s = float(s[0]) if s.size else 0.0
            rank = int(np.sum(s > max_s * 1e-13))
            w = u[:, :rank]
            gram_w = w.T @ self._space.get_metric_weighted_column_vectors(w)
            lam, vec = np.linalg.eigh(U.symmetrize(gram_w))
            sqrt_gw = U.symmetric_spectral_function(vec, np.sqrt(np.abs(lam)))
            iso_a = sqrt_gw @ (w.T @ on_a)
            iso_b = sqrt_gw @ (w.T @ on_b)
            return la.euclidean_principal_angles(iso_a, iso_b)
        eq = self.tolerances.equivalence
        angles = [math.acos(min(1.0, abs(x))) if abs(x) <= 1.0 + eq else math.acosh(abs(x)) for x in sv]
        shared = self._shared_direction_count(subspace2)
        if shared > 0:
            order = sorted(range(len(angles)), key=lambda i: abs(abs(sv[i]) - 1.0))[:shared]
            for i in order:
                angles[i] = 0.0
        # A32: sorted output, like the Euclidean branch.
        return sorted(angles, reverse=True)

    def get_gap_distance(self, subspace2: "QuadraticSubspace") -> float:
        k1, k2 = self.subspace_dimensions, subspace2.subspace_dimensions
        if k1 == 0 and k2 == 0:
            return 0.0
        if k1 == 0 or k2 == 0 or k1 != k2:
            return 1.0
        if self is subspace2:
            return 0.0
        if self._space.is_euclidean:
            return la.largest_principal_sine(self._basis, subspace2._basis)
        if self.metric_gram_rank == k1 and subspace2.metric_gram_rank == k2:
            projected = self.project_column_vectors(subspace2._basis)
            residual = subspace2._basis - projected
            sign_a = self._definite_gram_sign()
            if sign_a != 0 and sign_a == subspace2._definite_gram_sign():
                # Both stored bases are already M-orthonormal (G_A ≈ G_B ≈ sign_a·I):
                # Q_A·G_A⁻¹·Q_Aᵀ·M is then the Euclidean projector, and the metric gap
                # equals the Euclidean largest principal sine of the stored bases. The
                # residual / |G_B|^(−1/2) / R̂ᵀMR̂ eigenvalue chain below would only add
                # rounding noise and cost.
                if self._is_metric_orthonormal_basis(sign_a) and subspace2._is_metric_orthonormal_basis(sign_a):
                    return la.largest_principal_sine(self._basis, subspace2._basis)
                nr = residual @ subspace2.metric_inverse_square_root
                h = nr.T @ self._space.get_metric_weighted_column_vectors(nr)
                h = (h + h.T) * (0.5 * sign_a)
                largest = max(0.0, float(np.max(np.linalg.eigvalsh(h))))
                return math.sqrt(min(1.0, largest))
            pn = float(np.linalg.norm(projected))
            if float(np.linalg.norm(residual)) <= 1024.0 * U.MACHINE_EPSILON * self.space_dimensions * max(pn, 5e-324):
                return 0.0
            if float(np.linalg.norm(residual)) <= 1e-8 * max(1.0, pn):
                return min(1.0, float(np.linalg.norm(residual)) / max(pn, 1.0))
        ncg = self.metric_inverse_square_root @ self.get_cross_gram_matrix(subspace2) @ subspace2.metric_inverse_square_root
        sv = np.linalg.svd(ncg, compute_uv=False)
        if sv.size == 0:
            return 0.0
        mc = float(sv[-1])
        if mc >= 1.0 - self.tolerances.equivalence:
            return 0.0
        return math.sqrt(1.0 - min(1.0, mc * mc))

    def get_min_principal_angle(self, subspace2: "QuadraticSubspace") -> float:
        return min(self.get_principal_angles(subspace2))

    def get_max_principal_angle(self, subspace2: "QuadraticSubspace") -> float:
        return max(self.get_principal_angles(subspace2))

    # ---------------------------------------------------------------- alignment

    def align_with_basis(self, k: int):
        if not self._space.is_euclidean:
            raise NotImplementedError("AlignWithBasis uses Euclidean reflections and is only defined for a Euclidean metric.")
        return super().align_with_basis(k)

    def align_with_subspace(self, target: "QuadraticSubspace"):
        if not self._space.is_euclidean:
            raise NotImplementedError(
                "AlignWithSubspace uses Euclidean reflections and is only defined for a Euclidean metric."
            )
        return super().align_with_subspace(target)

    # ------------------------------------------------------------ re-targeting

    def set_space(self, space, weight: float | None = None) -> "QuadraticSubspace":
        """Re-interpret the same oriented frame in another quadratic space of equal dimension."""
        if self.space_dimensions != space.dimensions:
            raise RuntimeError("Space dimensions differ.")
        return space.subspace(self._basis, self._weight if weight is None else weight, True)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.to_ga_text()})"


__all__ = ["QuadraticSubspace", "weighted_determinant"]
