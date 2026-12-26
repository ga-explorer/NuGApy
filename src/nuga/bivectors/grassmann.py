"""Port of ``GrassmannBivector``: a bivector of a Grassmann space (M = I), stored as its
exactly skew-symmetric coefficient matrix C with ``B = sum_{i<j} C_ij e_i ^ e_j``.

Because M = I the coefficient matrix is also the isometry generator L = C M = C.
"""

from __future__ import annotations

import math
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg as sla

from ..kernels import linalg as la
from ..kernels import utils as U

if TYPE_CHECKING:  # pragma: no cover
    from ..similitudes.grassmann import GrassmannSimilitude
    from ..spaces.grassmann import GrassmannSpace
    from ..subspaces.grassmann import GrassmannSubspace

EXP_TAYLOR_MAX_TERMS = 30


def antisymmetric_part_times_two(x: np.ndarray) -> np.ndarray:
    """``X - X^T`` with an exactly zero diagonal."""
    r = x - x.T
    np.fill_diagonal(r, 0.0)
    return r


def to_exact_skew(c: np.ndarray) -> np.ndarray:
    """Copy whose upper triangle is the negated lower triangle (bitwise skew), zero diagonal."""
    a = np.array(c, dtype=np.float64)
    lower = np.tril(a, -1)
    return lower - lower.T


def pfaffian(c: np.ndarray, zero_threshold: float = 0.0) -> tuple[int, float]:
    """Pfaffian of a skew matrix as ``(sign, log|Pf|)`` by skew Gaussian elimination with pivoting.

    A pivot column whose largest entry is at or below ``zero_threshold`` makes the
    Pfaffian zero: ``(0, -inf)``. Odd dimensions give zero.
    """
    n = c.shape[0]
    if n % 2 == 1:
        return 0, -math.inf
    v = la.enforce_skew_symmetry(c).copy()
    log_abs = 0.0
    negative = False
    for k in range(0, n - 1, 2):
        col = np.abs(v[k + 1 :, k])
        p = int(np.argmax(col)) + k + 1
        best = float(col[p - k - 1])
        if best <= zero_threshold:
            return 0, -math.inf
        if p != k + 1:
            v[[k + 1, p], :] = v[[p, k + 1], :]
            v[:, [k + 1, p]] = v[:, [p, k + 1]]
            negative = not negative
        pivot = v[k, k + 1]
        log_abs += math.log(abs(pivot))
        if pivot < 0.0:
            negative = not negative
        if k + 2 >= n:
            continue
        tau = v[k, k + 2 :] / pivot
        a_k1 = v[k + 2 :, k + 1]
        v[k + 2 :, k + 2 :] += np.outer(tau, a_k1) - np.outer(a_k1, tau)
    return (-1 if negative else 1), log_abs


class GrassmannBivector:
    """A bivector of a Grassmann space."""

    def __init__(self, space: "GrassmannSpace", coefficient_matrix) -> None:
        self._space = space
        c = to_exact_skew(space.validate_bivector_matrix(coefficient_matrix))
        c.setflags(write=False)
        self._c = c

    # ------------------------------------------------------------------ basics

    @property
    def base_space(self) -> "GrassmannSpace":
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
        return self._c

    def _same(self, other: "GrassmannBivector") -> None:
        if not self._space.is_same_metric(other._space):
            raise ValueError("Bivectors must belong to the same metric space.")

    def _copy_of(self, c) -> "GrassmannBivector":
        return self._space.bivector(c)

    # cached plane decompositions ------------------------------------------------
    @cached_property
    def canonical_plane_list(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        return la.skew_planes(self._c)

    @cached_property
    def _support_planes(self):
        planes = self.canonical_plane_list
        maxw = max((w for _, _, w in planes), default=0.0)
        thr = max(self.dimensions * U.MACHINE_EPSILON, self.tolerances.rank) * maxw
        return [p for p in planes if p[2] > thr]

    def _canonical_plane_subspaces(self) -> list["GrassmannSubspace"]:
        return [self._space.subspace(np.column_stack([u1, u2]), w, True) for u1, u2, w in self.canonical_plane_list]

    # ---------------------------------------------------------------- operators

    def __add__(self, other: "GrassmannBivector") -> "GrassmannBivector":
        if getattr(other, "is_tangent", False):  # nuga.calculus.spaces handles these
            return NotImplemented
        self._same(other)
        return self._copy_of(self._c + other._c)

    def __sub__(self, other: "GrassmannBivector") -> "GrassmannBivector":
        if getattr(other, "is_tangent", False):  # nuga.calculus.spaces handles these
            return NotImplemented
        self._same(other)
        return self._copy_of(self._c - other._c)

    def __mul__(self, s: float) -> "GrassmannBivector":
        return self._copy_of(self._c * float(s))

    __rmul__ = __mul__

    def __truediv__(self, s: float) -> "GrassmannBivector":
        return self._copy_of(self._c / float(s))

    def __neg__(self) -> "GrassmannBivector":
        return self._copy_of(-self._c)

    def add(self, other):
        return self + other

    def subtract(self, other):
        return self - other

    def scale(self, s: float) -> "GrassmannBivector":
        if not math.isfinite(s):
            raise ValueError("Scale factor must be finite.")
        return self * s

    def normalize(self) -> "GrassmannBivector":
        m = self.magnitude()
        return self._copy_of(self._c / m) if (m > 0.0 and math.isfinite(m)) else self._copy_of(self._c)

    # -------------------------------------------------------------------- norms

    def norm_squared(self) -> float:
        return 0.5 * U.dot2(self._c, self._c)

    def magnitude(self) -> float:
        return U.safe_norm(self._c) * U.INV_SQRT2

    def quad_blade_norm_squared(self) -> float:
        """``|B ^ B|^2``-type quantity: ``2 |B|^4 - tr(C^4)``; zero exactly for simple bivectors."""
        ns = self.norm_squared()
        sq = self._c @ self._c
        tr_c4 = float(np.sum(sq * sq.T))
        return 2.0 * ns * ns - tr_c4

    def inner_product(self, other: "GrassmannBivector") -> float:
        self._same(other)
        return 0.5 * U.dot2(self._c, other._c)

    def grassmann_distance_to(self, other: "GrassmannBivector") -> float:
        if other.dimensions != self.dimensions:
            raise ValueError("Bivectors must have the same dimensions.")
        return U.safe_norm(self._c - other._c) * U.INV_SQRT2

    def metric_distance_to(self, other: "GrassmannBivector") -> float:
        self._same(other)
        return self.grassmann_distance_to(other)

    get_distance_to = grassmann_distance_to

    def get_isometry_generator_matrix(self) -> np.ndarray:
        return self._c.copy()

    get_2form_matrix = get_isometry_generator_matrix

    def enumerate_indexed(self):
        n = self.dimensions
        for i in range(n):
            for j in range(i + 1, n):
                yield i, j, float(self._c[i, j])

    # ------------------------------------------------------- determinant/pfaffian

    def determinant(self) -> tuple[int, float]:
        """``(sign, log|det C|)``."""
        sign, log_abs = U.determinant_sign_in_place(self._c, self.tolerances.zero)
        return sign, log_abs

    def pfaffian(self) -> tuple[int, float]:
        """``(sign, log|Pf C|)``; exact-zero pivot test as in the C# Grassmann class."""
        return pfaffian(self._c, 0.0)

    def pfaffian_value(self) -> float:
        s, la_ = self.pfaffian()
        return 0.0 if s == 0 else s * U.cs_exp(la_)

    # ------------------------------------------------------------ simplicity

    def is_simple_blade_deterministic(self, tolerance: float | None = None) -> bool:
        planes = self.canonical_plane_list
        if len(planes) <= 1:
            return True
        maxw = max(w for _, _, w in planes)
        thr = (self.tolerances.zero if tolerance is None else tolerance) * maxw
        return sum(1 for _, _, w in planes if w > thr) <= 1

    def is_simple_blade(self) -> bool:
        """Probabilistic test ``C^3 v = -(1/2)|C|_F^2 C v`` on fixed-seed +-1 probes."""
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
            diff = u3 + half * u1
            if np.linalg.norm(diff) > self.tolerances.equivalence * half * fro * np.linalg.norm(v):
                return False
        return True

    # --------------------------------------------------------- decompositions

    def get_canonical_subspaces(self) -> list["GrassmannSubspace"]:
        """One coordinate plane e_i ^ e_j per non-negligible coefficient."""
        n = self.dimensions
        thr = self.tolerances.zero * U.max_abs(self._c)
        out = []
        for i in range(n):
            for j in range(i + 1, n):
                w = self._c[i, j]
                if abs(w) > thr:
                    b = np.zeros((n, 2))
                    b[i, 0] = 1.0
                    b[j, 1] = 1.0
                    out.append(self._space.subspace(b, float(w), True))
        return out

    def get_commuting_subspaces(self) -> list["GrassmannSubspace"]:
        return self._canonical_plane_subspaces()

    get_invariant_subspaces = get_commuting_subspaces
    decompose_to_blades = get_commuting_subspaces

    # ------------------------------------------------------------ exponentials

    def exp(self) -> "GrassmannSimilitude":
        return self._space.similitude_from_skew_planes(self.canonical_plane_list, 1.0)

    def exp_as_matrix(self) -> np.ndarray:
        return la.exp_matrix_from_skew_planes(self.canonical_plane_list, self.dimensions)

    def get_cayley_transform_rotor(self) -> np.ndarray:
        n = self.dimensions
        a = np.eye(n) + self._c
        lu, piv = sla.lu_factor(a)
        min_pivot = float(np.min(np.abs(np.diag(lu)))) if n else math.inf
        thr = 64.0 * U.MACHINE_EPSILON * n * max(1.0, float(np.max(np.sum(np.abs(a), axis=1))))
        if not min_pivot > thr:
            raise RuntimeError("Cayley transform singularity: the isometry generator has an eigenvalue at −1.")
        return sla.lu_solve((lu, piv), np.eye(n) - self._c)

    def apply_exponential(self, t: float, vector) -> np.ndarray:
        """``exp(t L) v`` by scaled Taylor steps (small norms) or a Pade exponential."""
        n = self.dimensions
        v = U.as_vector(vector, n)
        if not math.isfinite(t):
            raise ValueError("The exponent t must be a finite number.")
        if t == 0.0:
            return v.copy()
        a = self._c * t
        norm_inf = float(np.max(np.sum(np.abs(a), axis=1))) if n else 0.0
        if not math.isfinite(norm_inf):
            raise RuntimeError("The isometry generator matrix contains non-finite entries; the exponential is undefined.")
        step_limit = max(1, n // 2)
        if norm_inf <= step_limit:
            steps = max(1, math.ceil(norm_inf))
            if steps > 1:
                a = a / steps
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
                    raise OverflowError("exp(t*L)·v is not representable in double precision.")
            return cur
        e = sla.expm(a)
        if not np.all(np.isfinite(e)):
            raise OverflowError("exp(t*L) is not representable in double precision.")
        return e @ v

    def apply_exponential_via_taylor(self, vector) -> np.ndarray:
        return self.apply_exponential(1.0, vector)

    def apply_exponential_via_krylov(self, v, t: float, m: int) -> np.ndarray:
        """Arnoldi approximation ``beta V_m exp(t H_m) e_1``."""
        n = self.dimensions
        v = U.as_vector(v, n)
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
        l_norm = float(np.linalg.norm(self._c))
        if l_norm == 0.0 or t == 0.0:
            return v.copy()
        basis = np.zeros((n, m + 1))
        h = np.zeros((m + 1, m))
        breakdown = 64.0 * U.MACHINE_EPSILON * l_norm
        basis[:, 0] = v / beta
        k = 0
        while k < m:
            w = self._c @ basis[:, k]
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
            basis[:, k + 1] = w / hn
            k += 1
        e = sla.expm(t * h[:k, :k])
        return basis[:, :k] @ (e[:, 0] * beta)

    def apply_exponential_closed_form(self, t: float, vector) -> np.ndarray:
        planes = [(u1, u2, t * w) for u1, u2, w in self.canonical_plane_list]
        return la.exp_matrix_from_skew_planes(planes, self.dimensions) @ U.as_vector(vector, self.dimensions)

    # -------------------------------------------------------------- Lie algebra

    def commutator(self, b2: "GrassmannBivector") -> "GrassmannBivector":
        self._same(b2)
        return self._copy_of(antisymmetric_part_times_two(self._c @ b2._c))

    adjoint_action = commutator

    def killing_form(self, other: "GrassmannBivector") -> float:
        self._same(other)                       # A11: check first, at every dimension
        n = self.dimensions
        if n <= 2:
            return 0.0
        return -2.0 * (n - 2) * self.inner_product(other)

    def bch_combinator(self, y: "GrassmannBivector") -> "GrassmannBivector":
        """Baker-Campbell-Hausdorff series to third order."""
        self._same(y)
        x, yc = self._c, y._c
        br = lambda a, b: antisymmetric_part_times_two(a @ b)  # noqa: E731
        xy = br(x, yc)
        x_xy = br(x, xy)
        y_xy = br(yc, xy)
        y_x_xy = br(yc, x_xy)
        z = x + yc + xy / 2.0 + x_xy / 12.0 - y_xy / 12.0 - y_x_xy / 24.0
        return self._copy_of(z)

    def slerp(self, other: "GrassmannBivector", t: float) -> "GrassmannBivector":
        self._same(other)
        if not math.isfinite(t):
            raise ValueError("Interpolation parameter must be finite.")
        if t <= 0.0:
            return self._copy_of(self._c)
        if t >= 1.0:
            return self._copy_of(other._c)
        try:
            r0 = self.exp_as_matrix()
            r1 = other.exp_as_matrix()
            rel = self._space.bivector_matrix_from_rotor_matrix(r0.T @ r1) * t
            step = la.exp_matrix_from_skew_planes(la.skew_planes(rel), self.dimensions)
            result = self._space.bivector(self._space.bivector_matrix_from_rotor_matrix(r0 @ step))
            if math.isfinite(U.max_abs(result._c)):
                return result
        except (ValueError, RuntimeError):
            pass
        z = (-self).bch_combinator(other) * t
        return self.bch_combinator(z)

    # --------------------------------------------------------------------- maps

    def map_using(self, m) -> "GrassmannBivector":
        """``M C M^T``; accepts a matrix or a ``GrassmannSimilitude``."""
        if hasattr(m, "get_similarity_matrix"):
            m = m.get_similarity_matrix()
        m = U.as_matrix(m)
        return self._copy_of(la.enforce_skew_symmetry(m @ self._c @ m.T))

    def reflect_in_hyperplane(self, normal) -> "GrassmannBivector":
        nv = U.as_vector(normal, self.dimensions)
        return self._space.similitude(nv.reshape(-1, 1), 1.0).map_bivector(self)

    def reflect_in_subspace(self, subspace: "GrassmannSubspace") -> "GrassmannBivector":
        if not self._space.is_same_metric(subspace.base_grassmann_space):
            raise ValueError("Subspace must belong to the same metric space.")
        n, k = self.dimensions, subspace.subspace_dimensions
        if k == 0 or k == n:
            return self._copy_of(self._c)
        q = subspace.basis_matrix
        v = self._c @ q
        v3 = q.T @ v
        y = 2.0 * v - 2.0 * (q @ v3)
        x = q @ y.T
        delta = np.tril(x - x.T, -1)  # delta_ij for i > j ... mirror C# loop (j over cols, i < j)
        # C#: for j, i<j: delta = x[i,j] - x[j,i]; values[i,j] += delta; values[j,i] -= delta
        upper = np.triu(x - x.T, 1)
        result = self._c + upper - upper.T
        del delta
        return self._copy_of(result)

    # ----------------------------------------------------- vector applications

    def apply_matrix(self, vector) -> np.ndarray:
        return self._c @ U.as_vector(vector, self.dimensions)

    def left_contraction_with_vector(self, vector) -> np.ndarray:
        return -self.apply_matrix(vector)

    def right_contraction_with_vector(self, vector) -> np.ndarray:
        return self.apply_matrix(vector)

    def project_vector(self, vector) -> np.ndarray:
        x = U.as_vector(vector, self.dimensions)
        r = np.zeros_like(x)
        for a, b, _ in self._support_planes:
            r += U.dot(a, x) * a + U.dot(b, x) * b
        return r

    def rejection_of_vector(self, vector) -> np.ndarray:
        x = U.as_vector(vector, self.dimensions)
        return x - self.project_vector(x)

    def solve_support(self, y) -> np.ndarray:
        """Minimum-norm ``x`` in the support with ``C x = y`` (for y in the range)."""
        yv = U.as_vector(y, self.dimensions)
        sol = np.zeros_like(yv)
        for a, b, w in self._support_planes:
            ca = U.dot(a, yv) / w
            cb = U.dot(b, yv) / w
            sol += ca * b - cb * a
        return sol

    def get_ga_basis_scalar_dictionary(self, scaling_factor: float = 1.0) -> dict[tuple[int, int], float]:
        return {(i, j): scaling_factor * c for i, j, c in self.enumerate_indexed() if c != 0.0}

    def __repr__(self) -> str:
        return f"GrassmannBivector(n={self.dimensions}, |B|={self.magnitude():g})"
