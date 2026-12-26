"""Port of ``QuadraticBivectorBase`` and ``QuadraticBivector<TSpace, TSubspace, TBivector, TSimilitude>``.

A bivector of a quadratic space (V, M) is stored as its exactly skew-symmetric coefficient matrix C
(``B = Σ_{i<j} C_ij e_i ∧ e_j``). Its action on vectors is the isometry generator L = C·M, which the
space computes (``bivector_isometry_generator_from_coefficients_matrix``) so that diagonal and Witt
metrics can use their structured kernels.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg as sla

from ..kernels import utils as U
from .grassmann import pfaffian as _pfaffian

if TYPE_CHECKING:  # pragma: no cover
    from ..spaces.quadratic import QuadraticSpace

EXP_TAYLOR_MAX_TERMS = 30
_SPLIT = 134217729.0  # 2^27 + 1 (Dekker split)


def to_exact_skew_dense(m) -> np.ndarray:
    """``s = ½(C_ij − C_ji)`` on the upper triangle, mirrored with a sign; zero diagonal."""
    a = np.array(m, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Bivector coefficient matrix must be square.")
    s = np.triu(0.5 * (a - a.T), 1)
    return s - s.T


def enforce_skew_in_place(a: np.ndarray) -> np.ndarray:
    """``EnforceSkewSymmetryInPlace``: upper = ½(upper − lowerᵀ), lower = −upperᵀ, zero diagonal."""
    return to_exact_skew_dense(a)


def negative_half_trace_of_product(a: np.ndarray, b: np.ndarray) -> float:
    """``−½ tr(A·B)`` with TwoProduct + Neumaier compensation, terms taken column by column (C# order)."""
    x = np.asarray(a, dtype=np.float64).T.ravel()  # a[i, j] in column-major order (j outer, i inner)
    y = np.asarray(b, dtype=np.float64).ravel()  # b[j, i] in the same order
    p = x * y
    # Dekker TwoProduct error term (exact barring overflow)
    xs = _SPLIT * x
    xh = xs - (xs - x)
    xl = x - xh
    ys = _SPLIT * y
    yh = ys - (ys - y)
    yl = y - yh
    e = ((xh * yh - p) + xh * yl + xl * yh) + xl * yl
    e = np.where(np.isfinite(e), e, 0.0)
    terms = np.empty(2 * p.size)
    terms[0::2] = p
    terms[1::2] = e
    return -0.5 * U.neumaier_sum(terms)


class QuadraticBivector:
    """A bivector of a quadratic space."""

    def __init__(self, space: "QuadraticSpace", coefficient_matrix) -> None:
        if space is None:
            raise ValueError("space")
        c = U.real_array(coefficient_matrix, copy=True)
        n = space.dimensions
        if c.shape != (n, n):
            raise ValueError(f"Bivector coefficient matrix must be {n}×{n}.")
        if not U.is_near_skew_symmetric(c, space.tolerances.equivalence):
            raise ValueError("Bivector coefficient matrix must be finite and skew-symmetric.")
        self._space = space
        self._set_coefficients(to_exact_skew_dense(c))

    def _set_coefficients(self, c: np.ndarray) -> None:
        # Adding +0.0 maps -0.0 to +0.0, so in-place updates (e.g. scaling by a negative
        # factor) store bit-identical coefficients to a freshly constructed bivector.
        c = np.add(c, 0.0)
        c.setflags(write=False)
        self._c = c
        self._invalidate_caches()

    def _invalidate_caches(self) -> None:
        self._generator = None
        self._is_simple = None
        self._support_solver = None
        self._support_projector = None
        self._range_solver = None

    # ------------------------------------------------------------------- basics

    @property
    def base_space(self) -> "QuadraticSpace":
        return self._space

    @property
    def dimensions(self) -> int:
        return self._space.dimensions

    grade = 2

    @property
    def tolerances(self):
        return self._space.tolerances

    @property
    def coefficients_matrix(self) -> np.ndarray:
        return self._c

    @property
    def generator_matrix(self) -> np.ndarray:
        if self._generator is None:
            g = np.array(self._space.bivector_isometry_generator_from_coefficients_matrix(self._c), dtype=np.float64)
            g.setflags(write=False)
            self._generator = g
        return self._generator

    def _same(self, other) -> None:
        other_space = other.base_space if hasattr(other, "base_space") else other
        if not self._space.is_same_metric(other_space):
            raise ValueError("Bivectors must belong to the same metric space.")

    def _copy_of(self, c) -> "QuadraticBivector":
        return self._space.bivector_from_coefficients_matrix(c)

    # ---------------------------------------------------------------- operators

    def __add__(self, other: "QuadraticBivector") -> "QuadraticBivector":
        if getattr(other, "is_tangent", False):  # nuga.calculus.spaces handles these
            return NotImplemented
        if not self._space.is_same_metric(other._space):
            raise ValueError("Cannot add bivectors from different metric spaces.")
        return self._copy_of(self._c + other._c)

    def __sub__(self, other: "QuadraticBivector") -> "QuadraticBivector":
        if getattr(other, "is_tangent", False):  # nuga.calculus.spaces handles these
            return NotImplemented
        if not self._space.is_same_metric(other._space):
            raise ValueError("Cannot subtract bivectors from different metric spaces.")
        return self._copy_of(self._c - other._c)

    def __mul__(self, s: float) -> "QuadraticBivector":
        return self._copy_of(self._c * float(s))

    __rmul__ = __mul__

    def __truediv__(self, s: float) -> "QuadraticBivector":
        return self._copy_of(self._c / float(s))

    def __neg__(self) -> "QuadraticBivector":
        return self._copy_of(self._c * -1.0)

    def add_in_place(self, other: "QuadraticBivector") -> None:
        self._same(other)
        self._set_coefficients(self._c + other._c)

    def subtract_in_place(self, other: "QuadraticBivector") -> None:
        self._same(other)
        self._set_coefficients(self._c - other._c)

    def scale_in_place(self, scalar: float) -> None:
        if not math.isfinite(scalar):
            raise ValueError("Scale factor must be finite.")
        self._set_coefficients(self._c * scalar)

    def _is_non_null_norm(self, norm_squared: float) -> bool:
        coeff_norm_sq = 0.5 * U.dot(self._c, self._c)
        mu = self._space.metric_entry_scale
        return abs(norm_squared) > self.tolerances.zero * mu * mu * coeff_norm_sq

    def normalize_in_place(self) -> None:
        ns = self.norm_squared()
        if self._is_non_null_norm(ns):
            self.scale_in_place(1.0 / math.sqrt(abs(ns)))

    def normalize(self) -> "QuadraticBivector":
        ns = self.norm_squared()
        if self._is_non_null_norm(ns):
            return self._copy_of(self._c / math.sqrt(abs(ns)))
        return self._copy_of(self._c)

    # -------------------------------------------------------------------- norms

    def norm_squared(self) -> float:
        g = self.generator_matrix
        return negative_half_trace_of_product(g, g)

    def magnitude(self) -> float:
        return math.sqrt(abs(self.norm_squared()))

    def quad_blade_norm_squared(self) -> float:
        ns = self.norm_squared()
        l2 = self.generator_matrix @ self.generator_matrix
        tr_l4 = float(np.sum(l2 * l2.T))
        return 2.0 * ns * ns - tr_l4

    def inner_product(self, other: "QuadraticBivector") -> float:
        self._same(other)
        return negative_half_trace_of_product(self.generator_matrix, other.generator_matrix)

    def metric_distance_to(self, other: "QuadraticBivector") -> float:
        self._same(other)
        d = self.generator_matrix - other.generator_matrix
        return math.sqrt(abs(negative_half_trace_of_product(d, d)))

    def euclidean_distance_to(self, other: "QuadraticBivector") -> float:
        self._same(other)                       # A12: same metric, not just same dimension
        d = np.triu(self._c - other._c, 1)
        return math.sqrt(float(np.sum(d * d)))

    get_distance_to = euclidean_distance_to

    def get_isometry_generator_matrix(self) -> np.ndarray:
        return np.array(self.generator_matrix)

    def get_2form_matrix(self) -> np.ndarray:
        return to_exact_skew_dense(self._space.get_metric_weighted_column_vectors(self.generator_matrix))

    def enumerate_indexed(self):
        n = self.dimensions
        for i in range(n):
            for j in range(i + 1, n):
                yield i, j, float(self._c[i, j])

    def get_ga_basis_scalar_dictionary(self, scaling_factor: float = 1.0) -> dict[tuple[int, int], float]:
        return {(i, j): scaling_factor * c for i, j, c in self.enumerate_indexed() if c != 0.0}

    # ------------------------------------------------------- determinant/pfaffian

    def determinant(self) -> tuple[int, float]:
        sign, log_abs = U.determinant_sign_in_place(np.array(self._c), self.tolerances.zero)
        return sign, log_abs

    def pfaffian(self) -> tuple[int, float]:
        """``(sign, log|Pf C|)``; a pivot at or below ``zero · max|C|`` makes it zero."""
        n = self.dimensions
        if n % 2 == 1:
            return 0, -math.inf
        max_abs = U.max_abs(self._c)
        if max_abs == 0.0:
            return 0, -math.inf
        return _pfaffian(self._c, self.tolerances.zero * max_abs)

    def pfaffian_value(self) -> float:
        s, la_ = self.pfaffian()
        return 0.0 if s == 0 else s * U.cs_exp(la_)

    # ------------------------------------------------------------- simplicity

    def is_simple_blade(self) -> bool:
        """Probabilistic test ``C³v = −½|C|²_F C v`` on fixed-seed ±1 probes."""
        c = self._c
        fro = float(np.linalg.norm(c))
        if fro == 0.0:
            return True
        if not math.isfinite(fro):
            return False
        half = 0.5 * fro * fro
        rng = np.random.default_rng(0x5EED)
        for _ in range(min(self.dimensions, 4)):
            v = np.where(rng.random(self.dimensions) < 0.5, -1.0, 1.0)
            u1 = c @ v
            u3 = c @ (c @ u1)
            if np.linalg.norm(u3 + half * u1) > self.tolerances.equivalence * half * fro * np.linalg.norm(v):
                return False
        return True

    @property
    def _is_simple_cached(self) -> bool:
        if self._is_simple is None:
            self._is_simple = self.is_simple_blade()
        return self._is_simple

    # --------------------------------------------------------- decompositions

    def get_canonical_subspaces(self) -> list:
        n = self.dimensions
        thr = self.tolerances.zero * U.max_abs(self._c)
        out = []
        for i in range(n):
            for j in range(i + 1, n):
                w = float(self._c[i, j])
                if not abs(w) > thr:
                    continue
                basis = np.zeros((n, 2))
                basis[i, 0] = 1.0
                basis[j, 1] = 1.0
                out.append(self._space.subspace(basis, w, True))
        return out

    def get_invariant_subspaces(self) -> list:
        raise NotImplementedError

    def get_commuting_subspaces(self) -> list:
        raise NotImplementedError

    def decompose_to_blades(self) -> list:
        raise NotImplementedError

    # --------------------------------------------------------------- exponential

    def exp(self):
        return self._space.similitude_from_bivector_coefficients_matrix(self._c)

    def exp_as_matrix(self) -> np.ndarray:
        rotor = self._space.exp_of_isometry_generator_core(self.generator_matrix)
        if not np.all(np.isfinite(rotor)):
            # cosh/sinh of a hyperbolic angle above ~710 overflow; NaN entries (inf − inf) used to be
            # returned silently.
            raise OverflowError("The bivector exponential overflows double precision "
                                "(a hyperbolic angle is too large).")
        return rotor

    def get_cayley_transform_rotor(self) -> np.ndarray:
        l = self.generator_matrix
        n = l.shape[0]
        a = np.eye(n) + l
        lu, piv = sla.lu_factor(a)
        min_pivot = float(np.min(np.abs(np.diag(lu)))) if n else math.inf
        thr = 64.0 * U.MACHINE_EPSILON * n * max(1.0, float(np.max(np.sum(np.abs(a), axis=1))) if n else 0.0)
        if not min_pivot > thr:
            raise RuntimeError("Cayley transform singularity: the isometry generator has an eigenvalue at −1.")
        return sla.lu_solve((lu, piv), np.eye(n) - l)

    def apply_exponential(self, t: float, vector) -> np.ndarray:
        n = self.dimensions
        v = U.as_vector(vector)
        if v.shape[0] != n:
            raise ValueError("Vector dimensions must match the space dimensions.")
        if not math.isfinite(t):
            raise ValueError("The exponent t must be a finite number.")
        if t == 0.0:
            return v.copy()
        a = np.array(self.generator_matrix)
        if t != 1.0:
            a = a * t
        norm_inf = float(np.max(np.sum(np.abs(a), axis=1))) if n else 0.0
        if not math.isfinite(norm_inf):
            raise RuntimeError("The isometry generator matrix contains non-finite entries; the exponential is undefined.")
        step_limit = max(1, n // 2)
        if norm_inf <= step_limit:
            steps = max(1, math.ceil(norm_inf))
            if steps > 1:
                a = a * (1.0 / steps)
            cur = v.copy()
            for _ in range(steps):
                term = cur.copy()
                total = cur.copy()
                for k in range(1, EXP_TAYLOR_MAX_TERMS + 1):
                    term = (a @ term) / k
                    total = total + term
                    if np.max(np.abs(term)) <= U.MACHINE_EPSILON * np.max(np.abs(total)):
                        break
                cur = total
                if not np.all(np.isfinite(cur)):
                    raise OverflowError(f"exp(t*L)·v is not representable in double precision (||t*L||_inf = {norm_inf:g}).")
            return cur
        e = sla.expm(a)
        if not np.all(np.isfinite(e)):
            raise OverflowError(f"exp(t*L) is not representable in double precision (||t*L||_inf = {norm_inf:g}).")
        return e @ v

    def apply_exponential_via_taylor(self, vector) -> np.ndarray:
        return self.apply_exponential(1.0, vector)

    def apply_exponential_via_krylov(self, v, t: float, m: int) -> np.ndarray:
        n = self.dimensions
        v = U.as_vector(v)
        if v.shape[0] != n:
            raise ValueError("Vector dimensions must match the space dimensions.")
        if not math.isfinite(t):
            raise ValueError("The exponent t must be a finite number.")
        if m < 1:
            raise ValueError("The Krylov dimension must be at least 1.")
        m = min(m, n)
        beta = U.safe_norm(v)
        if beta == 0.0:
            return np.zeros(n)
        if not math.isfinite(beta):
            raise ValueError("Vector contains NaN or infinity.")
        l = self.generator_matrix
        l_norm = float(np.linalg.norm(l))
        if l_norm == 0.0 or t == 0.0:
            return v.copy()
        basis = np.zeros((n, m + 1))
        h = np.zeros((m + 1, m))
        breakdown = 64.0 * U.MACHINE_EPSILON * l_norm
        basis[:, 0] = v * (1.0 / beta)
        k = 0
        while k < m:
            w = l @ basis[:, k]
            for _ in range(2):
                for j in range(k + 1):
                    hjk = U.dot(basis[:, j], w)
                    h[j, k] += hjk
                    w = w - hjk * basis[:, j]
            hn = U.safe_norm(w)
            h[k + 1, k] = hn
            if hn <= breakdown:
                k += 1
                break
            basis[:, k + 1] = w * (1.0 / hn)
            k += 1
        e = sla.expm(t * h[:k, :k])
        return basis[:, :k] @ (e[:, 0] * beta)

    # -------------------------------------------------------------- Lie algebra

    def _bracket(self, a_c: np.ndarray, a_l: np.ndarray, b_c: np.ndarray, b_l: np.ndarray):
        out_c = to_exact_skew_dense(a_l @ b_c - b_l @ a_c)
        return out_c, self._space.bivector_isometry_generator_from_coefficients_matrix(out_c)

    def commutator(self, b2: "QuadraticBivector") -> "QuadraticBivector":
        self._same(b2)
        r = self.generator_matrix @ b2._c - b2.generator_matrix @ self._c
        return self._copy_of(to_exact_skew_dense(r))

    adjoint_action = commutator

    def killing_form(self, other: "QuadraticBivector") -> float:
        self._same(other)                       # A11: check first, at every dimension
        n = self.dimensions
        if n <= 2:
            return 0.0
        return -2.0 * (n - 2) * self.inner_product(other)

    def bch_combinator(self, y: "QuadraticBivector") -> "QuadraticBivector":
        """Baker–Campbell–Hausdorff series to third order (brackets built from the generators)."""
        self._same(y)
        x_c, x_l = self._c, self.generator_matrix
        y_c, y_l = y._c, y.generator_matrix
        xy_c, xy_l = self._bracket(x_c, x_l, y_c, y_l)
        x_xy_c, x_xy_l = self._bracket(x_c, x_l, xy_c, xy_l)
        y_xy_c, _ = self._bracket(y_c, y_l, xy_c, xy_l)
        y_x_xy_c, _ = self._bracket(y_c, y_l, x_xy_c, x_xy_l)
        z = x_c + y_c
        z = z + xy_c * (1.0 / 2.0)
        z = z + x_xy_c * (1.0 / 12.0)
        z = z - y_xy_c * (1.0 / 12.0)
        z = z - y_x_xy_c * (1.0 / 24.0)
        return self._copy_of(z)

    def _isometry_inverse(self, r: np.ndarray) -> np.ndarray:
        if self._space.is_euclidean:
            return r.T
        return self._space.metric_matrix_inverse @ self._space.get_metric_weighted_column_vectors(r).T

    def slerp(self, other: "QuadraticBivector", t: float) -> "QuadraticBivector":
        self._same(other)
        if not math.isfinite(t):
            raise ValueError("Interpolation parameter must be finite.")
        if t <= 0.0:
            return self._copy_of(self._c)
        if t >= 1.0:
            return self._copy_of(other._c)
        sp = self._space
        if sp.is_pseudo_euclidean:
            try:
                r0 = self.exp_as_matrix()
                r1 = other.exp_as_matrix()
                rel = sp.bivector_isometry_generator_matrix_from_rotor_matrix(self._isometry_inverse(r0) @ r1) * t
                step = sp.exp_of_isometry_generator_core(rel)
                result_l = sp.bivector_isometry_generator_matrix_from_rotor_matrix(r0 @ step)
                result = sp.bivector_from_isometry_generator_matrix(result_l)
                if math.isfinite(U.max_abs(result._c)):
                    return result
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                pass
        negated = self._copy_of(self._c * -1.0)
        z = negated.bch_combinator(other)
        z.scale_in_place(t)
        return self.bch_combinator(z)

    # --------------------------------------------------------------------- maps

    def map_using(self, m) -> "QuadraticBivector":
        if hasattr(m, "get_similarity_matrix"):
            m = m.get_similarity_matrix()
        m = U.as_matrix(m)
        return self._copy_of(to_exact_skew_dense((m @ self._c) @ m.T))

    def reflect_in_hyperplane(self, normal) -> "QuadraticBivector":
        nv = U.as_vector(normal)
        if nv.shape[0] != self.dimensions:
            raise ValueError("Normal vector dimension must match the space dimension.")
        return self._space.similitude(nv.reshape(-1, 1), 1.0).map_bivector(self)

    def reflect_in_subspace(self, subspace) -> "QuadraticBivector":
        if not self._space.is_same_metric(subspace.base_space):
            raise ValueError("Subspace must belong to the same metric space.")
        n, k = self.dimensions, subspace.subspace_dimensions
        if k == 0 or k == n:
            return self._copy_of(self._c)
        u = subspace.get_reciprocal_basis()
        w = subspace.metric_weighted_basis
        v = self._c @ w
        v3 = w.T @ v
        y = v * 2.0 - (u @ v3) * 2.0
        x = u @ y.T
        upper = np.triu(x - x.T, 1)
        return self._copy_of(self._c + upper - upper.T)

    # ----------------------------------------------------- vector applications

    def apply_matrix(self, vector) -> np.ndarray:
        v = U.as_vector(vector)
        if v.shape[0] != self.dimensions:
            raise ValueError("Vector dimensions must match the space dimensions.")
        return self.generator_matrix @ v

    def left_contraction_with_vector(self, vector) -> np.ndarray:
        return -self.apply_matrix(vector)

    def right_contraction_with_vector(self, vector) -> np.ndarray:
        return self.apply_matrix(vector)

    def _rank_and_svd(self, a: np.ndarray):
        n = self.dimensions
        u, s, vt = np.linalg.svd(a)
        rel = max(n * U.MACHINE_EPSILON, self.tolerances.rank)
        thr = rel * s[0] if s.size else 0.0
        rank = int(np.sum(s > thr))
        return u, s, vt, rank, rel

    def _compute_support_solver(self) -> np.ndarray:
        n = self.dimensions
        l = self.generator_matrix
        ml2 = self._space.get_metric_weighted_column_vectors(l @ l)
        u, s, vt = np.linalg.svd(ml2)
        s_max = float(s[0]) if s.size else 0.0
        thr = max(n * U.MACHINE_EPSILON, self.tolerances.rank) * s_max
        big = s > thr
        f = np.where(big, 1.0 / np.where(big, s, 1.0), 0.0)
        pinv = vt.T @ (u.T * f[:, None])
        return self._space.get_metric_weighted_column_vectors(pinv.T).T

    def _compute_support_projector(self) -> np.ndarray:
        n = self.dimensions
        l = self.generator_matrix
        _, s, vt, rank, _ = self._rank_and_svd(l)
        if rank == 0:
            return np.zeros((n, n))
        if rank == n:
            return np.eye(n)
        kernel = vt[rank:, :].T
        mk = self._space.get_metric_weighted_column_vectors(kernel)
        gram = kernel.T @ mk
        gs = np.linalg.svd(gram, compute_uv=False)
        if gs[-1] > math.sqrt(U.MACHINE_EPSILON) * self._space.metric_entry_scale:
            return np.eye(n) - kernel @ np.linalg.solve(gram, mk.T)
        if self._support_solver is None:
            self._support_solver = self._compute_support_solver()
        return l @ self._support_solver @ l

    def _compute_range_solver(self) -> np.ndarray:
        n = self.dimensions
        l = self.generator_matrix
        u, s, _, rank, rel = self._rank_and_svd(l)
        if rank == 0:
            return np.zeros((n, n))
        ur = u[:, :rank]
        lu = l @ ur
        u2, s2, vt2 = np.linalg.svd(lu, full_matrices=False)
        thr = rel * s2[0]
        pinv = np.zeros((rank, n))
        for i in range(s2.size):
            if not s2[i] > thr:
                break
            pinv = pinv + np.outer(vt2[i, :], u2[:, i]) * (1.0 / s2[i])
        return ur @ pinv

    def project_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector)
        if v.shape[0] != self.dimensions:
            raise ValueError("Vector dimensions must match the space dimensions.")
        ns = self.norm_squared()
        if self._is_simple_cached and self._is_non_null_norm(ns):
            return self.apply_matrix(self.apply_matrix(v)) * (-1.0 / ns)
        if self._support_projector is None:
            self._support_projector = self._compute_support_projector()
        return self._support_projector @ v

    def rejection_of_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector)
        return v - self.project_vector(v)

    def solve_support(self, y) -> np.ndarray:
        yv = U.as_vector(y)
        if yv.shape[0] != self.dimensions:
            raise ValueError("Vector dimensions must match the space dimensions.")
        ns = self.norm_squared()
        if self._is_simple_cached and self._is_non_null_norm(ns):
            return self.apply_matrix(yv) * (-1.0 / ns)
        if self._range_solver is None:
            self._range_solver = self._compute_range_solver()
        return self._range_solver @ yv

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={self.dimensions}, |B|²={self.norm_squared():g})"


__all__ = ["QuadraticBivector", "negative_half_trace_of_product", "to_exact_skew_dense"]
