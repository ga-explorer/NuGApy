"""Port of ``GrassmannSubspace``: a weighted k-dimensional subspace (blade) of a
``GrassmannSpace`` (M = I).

A blade is stored as an orthonormal n x k basis matrix Q and a scalar weight w,
representing ``w * q_1 ^ q_2 ^ ... ^ q_k``. Instances are immutable.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np
import scipy.linalg as sla

from ..kernels import linalg as la
from ..kernels.determinants import DeterminantData, scaled_product
from ..kernels import utils as U

if TYPE_CHECKING:  # pragma: no cover
    from ..similitudes.grassmann import GrassmannSimilitude
    from ..spaces.grassmann import GrassmannSpace


# ---------------------------------------------------------------- static helpers


def _identity_of_order(k: int) -> np.ndarray:
    return np.eye(k) if k else np.zeros((0, 0))


def _determinant_sign(m: np.ndarray, zero_tolerance: float) -> int:
    if m.size == 0:
        return 1
    sign, _ = U.determinant_sign_in_place(m, zero_tolerance)
    return sign


def _from_svd(u: np.ndarray, s: np.ndarray, vt: np.ndarray, weight: float, tol, n: int):
    max_s = float(s[0]) if s.size else 0.0
    threshold = max(max_s * tol.rank, tol.rank)
    significant = [float(x) for x in s if x > threshold]
    rank = len(significant)
    if rank == 0:
        return np.zeros((n, 0)), 0.0
    basis = u[:, :rank].copy()
    orientation = _determinant_sign(vt[:rank, :rank], tol.zero)
    return basis, DeterminantData.from_product([weight * orientation, *significant]).value


def _positive_qr(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Thin QR with a non-negative diagonal of R."""
    q, r = np.linalg.qr(a, mode="reduced")
    signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
    return q * signs, r * signs[:, None]


def _orthonormalize_by_qr(a: np.ndarray, weight: float, tol):
    """Orthonormal frame and weight of the wedge of the columns of ``a``.

    The columns are scaled to lengths in [1/2, 1) by powers of two before the rank test, so columns of
    very different lengths do not look dependent. The scaling is exact, and the lengths go back into
    the weight. Only a frame that is still nearly dependent goes through the slower SVD.
    """
    n = a.shape[0]
    norms = [U.safe_norm(a[:, j]) for j in range(a.shape[1])]
    if all(x > tol.zero for x in norms):
        exponents = np.array([math.frexp(x)[1] for x in norms])
        q, r = _positive_qr(np.ldexp(a, -exponents))
        diag = np.diag(r)
        if np.all(diag > tol.rank):
            volume = DeterminantData.from_product(diag.tolist())
            volume = volume.times(DeterminantData(weight, int(np.sum(exponents))))
            return q, volume.value
    q, r = _positive_qr(a)
    ur, sr, vtr = np.linalg.svd(r)
    return _from_svd(q @ ur, sr, vtr, weight, tol, n)


def _orthonormalize_image(mapped: np.ndarray, weight: float, floor: float):
    """``(Q, weight')`` of the image of an orthonormal frame under a linear map, or ``None``.

    The lengths of the mapped columns are results of the map, not a choice of the caller, so they are
    compared with ``floor`` (rank tolerance times the size of the map) and not with each other.
    """
    if mapped.shape[1] > mapped.shape[0]:
        return None
    q, r = _positive_qr(mapped)
    diag = np.diag(r)
    if not np.all(diag > floor):
        return None
    return q, DeterminantData.from_product([weight, *diag.tolist()]).value


def _orthonormalize_by_svd(a: np.ndarray, weight: float, tol):
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    return _from_svd(u, s, vt, weight, tol, a.shape[0])


def _initialize_basis(basis: np.ndarray, weight: float, assume_orthonormal: bool, tol):
    if not math.isfinite(weight):
        raise ValueError("Subspace weight must be finite.")
    src = np.array(basis, dtype=np.float64)
    if not np.all(np.isfinite(src)):
        raise ValueError("Basis vectors must be finite.")
    n, cols = src.shape
    if assume_orthonormal or cols == 0:
        return float(weight), src
    if cols == 1:
        norm = U.safe_norm(src)
        if norm <= tol.zero:
            return 0.0, np.zeros((n, 0))
        return float(weight * norm), src / norm
    if cols <= n:
        b, w = _orthonormalize_by_qr(src, weight, tol)
    else:
        b, w = _orthonormalize_by_svd(src, weight, tol)
    return float(w), b


def weighted_determinant(w1: float, w2: float, det: DeterminantData) -> float:
    """``w1 · w2 · det`` without overflow or underflow in between (C# ``WeightedDeterminant``)."""
    return det.times(w1).times(w2).value


def determinant_data(m: np.ndarray, zero_tolerance: float = 0.0) -> DeterminantData:
    """Determinant of a square matrix (empty matrix: det = 1)."""
    if m.size == 0:
        return DeterminantData(1.0)
    # A2: use zero_tolerance: a numerically singular matrix (rank test against the
    # tolerance-scaled largest diagonal) reports sign 0 instead of rounding noise.
    if zero_tolerance > 0.0:
        scale = float(np.max(np.abs(np.diag(m)))) if m.shape[0] else 0.0
        if not scale > 0.0:
            return DeterminantData(1.0)
        _, s, _ = np.linalg.svd(m)
        if s.size and s[0] > 0.0 and s[-1] <= zero_tolerance * max(scale, 1.0) * s[0]:
            return DeterminantData(0.0)
    return DeterminantData.from_square_matrix(m)


def robust_invert(m: np.ndarray, tol) -> np.ndarray:
    u, s, vt = np.linalg.svd(m)
    max_s = float(s[0]) if s.size else 0.0
    threshold = max(tol.rank, m.shape[0] * tol.rank * max_s)
    inv = np.where(s > threshold, 1.0 / np.where(s == 0.0, 1.0, s), 0.0)
    return (vt.T * inv) @ u.T


# ===================================================================== the class


class GrassmannSubspace:
    """A weighted subspace (blade) of a Grassmann space."""

    __slots__ = ("_space", "_basis", "_weight")

    # ndarray (op) subspace must call our reflected operators, as the C# operator(RealVector, Subspace) overloads do,
    # instead of numpy broadcasting the subspace element by element.
    __array_ufunc__ = None

    def __init__(self, space: "GrassmannSpace", basis_vectors, weight: float = 1.0, assume_orthonormal: bool = False) -> None:
        b = U.as_matrix(basis_vectors) if np.size(basis_vectors) else np.zeros((space.dimensions, 0))
        if b.ndim != 2 or b.shape[0] != space.dimensions:
            raise ValueError(f"Basis row count ({b.shape[0]}) must match the space dimensions ({space.dimensions}).")
        self._space = space
        w, basis = _initialize_basis(b, float(weight), assume_orthonormal, space.tolerances)
        basis.setflags(write=False)
        self._weight = w
        self._basis = basis

    # ----------------------------------------------------------------- factories

    @classmethod
    def from_column_vectors(cls, space, basis, weight: float = 1.0, assume_orthonormal: bool = False) -> "GrassmannSubspace":
        return cls(space, basis, weight, assume_orthonormal)

    @classmethod
    def from_vectors(cls, space, vectors: Iterable, weight: float = 1.0, assume_orthonormal: bool = False) -> "GrassmannSubspace":
        vs = [U.as_vector(v) for v in vectors]
        m = np.column_stack(vs) if vs else np.zeros((space.dimensions, 0))
        return cls(space, m, weight, assume_orthonormal)

    @classmethod
    def from_points(cls, space, points: Iterable, subspace_dimension: int, weight: float = 1.0) -> "GrassmannSubspace":
        if subspace_dimension < 0:
            raise ValueError("subspace_dimension must be non-negative")
        data = np.column_stack([U.as_vector(p) for p in points])
        if data.shape[0] != space.dimensions:
            raise ValueError("Point dimension must match the space dimensions.")
        u, s, _ = np.linalg.svd(data, full_matrices=False)
        max_s = float(s[0]) if s.size else 0.0
        rank = int(np.sum(s > max_s * space.tolerances.rank))
        k = min(rank, subspace_dimension)
        return cls(space, u[:, :k], weight, True)

    @staticmethod
    def get_invariant_eigenspaces(space, linear_map):
        return space.get_generalized_eigenspaces(linear_map)

    # ---------------------------------------------------------------- properties

    @property
    def base_grassmann_space(self) -> "GrassmannSpace":
        return self._space

    base_space = base_grassmann_space

    @property
    def basis_matrix(self) -> np.ndarray:
        """Read-only orthonormal basis Q (n x k)."""
        return self._basis

    @property
    def weight(self) -> float:
        return self._weight

    @property
    def abs_weight(self) -> float:
        return abs(self._weight)

    @property
    def tolerances(self):
        return self._space.tolerances

    @property
    def space_dimensions(self) -> int:
        return self._basis.shape[0]

    @property
    def subspace_dimensions(self) -> int:
        return self._basis.shape[1]

    @property
    def dual_subspace_dimensions(self) -> int:
        return self.space_dimensions - self.subspace_dimensions

    @property
    def grade(self) -> int:
        return self._basis.shape[1]

    def __len__(self) -> int:
        return self.subspace_dimensions

    def __getitem__(self, index):
        if isinstance(index, tuple):
            return float(self._basis[index])
        return self._basis[:, index].copy()

    def __iter__(self):
        for j in range(self.subspace_dimensions):
            yield self._basis[:, j].copy()

    @property
    def _metric_entry_scale(self) -> float:
        """Scale of the metric entries (1 for M = I); used by the relative rank thresholds."""
        return 1.0

    @property
    def metric_gram_matrix(self) -> np.ndarray:
        return _identity_of_order(self.subspace_dimensions)

    @property
    def weighted_metric_gram_matrix(self) -> np.ndarray:
        k = self.subspace_dimensions
        g = _identity_of_order(k)
        if k == 0 or self._weight == 1.0:
            return g
        return g * abs(self._weight) ** (2.0 / k)

    # ------------------------------------------------------------------ internals

    def _new(self, basis, weight: float, assume_orthonormal: bool = True) -> "GrassmannSubspace":
        return self._space.subspace(basis, weight, assume_orthonormal)

    def _cross_gram(self, other: "GrassmannSubspace") -> np.ndarray:
        return self._basis.T @ other._basis

    def _sum_squared_principal_sines(self, other: "GrassmannSubspace") -> float:
        c = self._cross_gram(other)
        residual = other._basis - self._basis @ c
        return float(np.sum(residual * residual))

    def _relative_orientation_sign(self, other: "GrassmannSubspace") -> int:
        k = self.subspace_dimensions
        a, b = self._basis, other._basis
        if k == 1:
            return int(np.sign(U.dot(a[:, 0], b[:, 0])))
        if k == 2:
            g00 = U.dot(a[:, 0], b[:, 0])
            g01 = U.dot(a[:, 0], b[:, 1])
            g10 = U.dot(a[:, 1], b[:, 0])
            g11 = U.dot(a[:, 1], b[:, 1])
            return int(np.sign(math.fma(g00, g11, -g01 * g10)))
        sign, _ = U.determinant_sign_in_place(self._cross_gram(other), self.tolerances.zero)
        return sign

    def _combine_same_grade(self, other: "GrassmannSubspace", subtract: bool) -> "GrassmannSubspace":
        k = self.subspace_dimensions
        n = self.space_dimensions
        if other.space_dimensions != n:
            raise ValueError("Subspaces must belong to spaces of the same dimension.")
        if k != other.subspace_dimensions:
            verb = "subtract" if subtract else "add"
            raise RuntimeError(f"Dimension mismatch: Cannot {verb} a grade-{other.subspace_dimensions} subspace {'from' if subtract else 'to'} a grade-{k} subspace.")
        sgn = -1.0 if subtract else 1.0
        if k == 0:
            return self.with_weight(self._weight + sgn * other._weight)
        if k == 1:
            return self._space.vector(self.to_vector() + sgn * other.to_vector())
        if k == n - 1:
            n1 = self.get_grassmann_oriented_hyperplane_normal()
            n2 = other.get_grassmann_oriented_hyperplane_normal()
            return self._space.hyperplane_from_normal(n1 + sgn * n2)
        if k != n and not (self._sum_squared_principal_sines(other) <= self.tolerances.equivalence * k):
            raise RuntimeError(
                f"Subspaces are not parallel. {'Subtraction' if subtract else 'Addition'} would result in a "
                "mathematically invalid or mixed-grade structure."
            )
        rel = float(self._relative_orientation_sign(other))
        return self.with_weight(self._weight + sgn * other._weight * rel)

    def _from_linear_image(self, mapped_basis: np.ndarray, weight: float, map_norm: float) -> "GrassmannSubspace":
        """Blade of the image of an orthonormal basis under a linear map of size ``map_norm``.

        The image is the zero blade if the map loses a dimension: a column that adds no more than
        ``rank · map_norm`` to the span of the columns before it is rounding noise.
        """
        k = mapped_basis.shape[1]
        if k == 0:
            return self._space.subspace(mapped_basis, weight, assume_orthonormal=False)
        if not np.all(np.isfinite(mapped_basis)):
            raise ValueError("Basis vectors must be finite.")
        image = _orthonormalize_image(mapped_basis, weight, self.tolerances.rank * map_norm)
        if image is None:
            return self._space.scalar_zero()
        if math.isfinite(image[1]):
            return self._new(image[0], image[1])
        result = self._space.subspace(mapped_basis, weight, assume_orthonormal=False)
        return result if result.subspace_dimensions == k else self._space.scalar_zero()

    def _vector_contraction(self, v, right: bool) -> "GrassmannSubspace":
        k = self.subspace_dimensions
        if k == 0:
            return self._space.scalar_zero()
        v = U.as_vector(v, self.space_dimensions)
        c = self.get_metric_cross_vector(v)
        if k == 1:
            return self._space.scalar(self._weight * c[0])
        c_norm = U.safe_norm(c)
        v_norm = U.safe_norm(v)
        if not c_norm > self.tolerances.zero * self._metric_entry_scale * v_norm:
            return self._space.scalar_zero()
        vh = c / c_norm
        sign = 1.0 if vh[0] >= 0.0 else -1.0
        vh = vh.copy()
        vh[0] += sign
        factor = 2.0 / U.dot(vh, vh)
        h = np.eye(k) - factor * np.outer(vh, vh)
        null = h[:, 1:].copy()
        null[:, 0] *= -1.0
        weight = self._weight * (-sign * c_norm)
        if right and (k - 1) % 2 != 0:
            weight = -weight
        return self._new(self._basis @ null, weight)

    def _factor_out_local_vector(self, x: np.ndarray) -> "GrassmannSubspace":
        k = self.subspace_dimensions
        x = np.asarray(x, dtype=np.float64)
        x_norm = U.safe_norm(x)
        if not x_norm > 0.0 or not math.isfinite(x_norm):
            raise RuntimeError("The vector to factor out has a zero (or non-finite) component in this subspace.")
        if k == 1:
            return self._space.scalar(self._weight / x[0])
        vh = x / x_norm
        sign = 1.0 if vh[k - 1] >= 0.0 else -1.0
        vh = vh.copy()
        vh[k - 1] += sign
        factor = 2.0 / U.dot(vh, vh)
        q = self._basis
        w = q @ vh
        basis = q[:, : k - 1] - np.outer(w, vh[: k - 1] * factor)
        if sign < 0.0:
            basis[:, 0] *= -1.0
        return self._new(basis, self._weight / x_norm)

    # ---------------------------------------------------------------- predicates

    def is_valid(self, tolerance: float | None = None) -> bool:
        tol = self.tolerances.equivalence if tolerance is None else tolerance
        if not math.isfinite(self._weight):
            return False
        if self.subspace_dimensions == 0:
            return True
        g = self._basis.T @ self._basis
        return bool(np.max(np.abs(g - np.eye(g.shape[0]))) <= tol)

    def is_zero(self) -> bool:
        return self._weight == 0.0

    def is_near_unit_weight(self) -> bool:
        return abs(abs(self._weight) - 1.0) <= self.tolerances.equivalence

    def is_near_zero(self, tolerance: float | None = None) -> bool:
        tol = self.tolerances.zero if tolerance is None else tolerance
        return abs(self._weight) <= tol

    def is_scalar(self) -> bool:
        return self.grade == 0

    def is_vector(self) -> bool:
        return self.grade == 1

    def is_bivector(self) -> bool:
        return self.grade == 2

    def is_trivector(self) -> bool:
        return self.grade == 3

    def is_of_grade(self, grade: int) -> bool:
        return self.grade == grade

    def is_same_span(self, other: "GrassmannSubspace") -> bool:
        if self is other:
            return True
        k, n = self.subspace_dimensions, self.space_dimensions
        if k != other.subspace_dimensions or n != other.space_dimensions:
            return False
        if k == 0 or k == n:
            return True
        return self._sum_squared_principal_sines(other) <= self.tolerances.geometric * k

    def is_same_oriented_span(self, other: "GrassmannSubspace") -> bool:
        if self is other:
            return True
        k, n = self.subspace_dimensions, self.space_dimensions
        if k != other.subspace_dimensions or n != other.space_dimensions:
            return False
        sa, sb = np.sign(self._weight), np.sign(other._weight)
        if k == 0:
            return sa == sb
        if sa == 0 or sb == 0:
            return False
        if k != n and not self.is_same_span(other):
            return False
        return sa * sb * self._relative_orientation_sign(other) > 0

    def is_same_subspace(self, other: "GrassmannSubspace") -> bool:
        if self is other:
            return True
        k, n = self.subspace_dimensions, self.space_dimensions
        if k != other.subspace_dimensions or n != other.space_dimensions:
            return False
        z = self.tolerances.zero
        w1, w2 = self.abs_weight, other.abs_weight
        if w1 <= z and w2 <= z:
            return True
        if w1 <= z or w2 <= z:
            return False
        if not self.is_same_oriented_span(other):
            return False
        return abs(w1 - w2) <= self.tolerances.geometric * max(1.0, w1, w2)

    def is_negative_subspace(self, other: "GrassmannSubspace") -> bool:
        if self is other:
            return False
        k, n = self.subspace_dimensions, self.space_dimensions
        if k != other.subspace_dimensions or n != other.space_dimensions:
            return False
        z = self.tolerances.zero
        if abs(self._weight) <= z or abs(other._weight) <= z:
            return False
        if not self.is_same_span(other):
            return False
        return abs(self.get_relative_scale(other) + 1.0) <= self.tolerances.geometric

    def is_same_unoriented_subspace(self, other: "GrassmannSubspace") -> bool:
        if self is other:
            return True
        k, n = self.subspace_dimensions, self.space_dimensions
        if k != other.subspace_dimensions or n != other.space_dimensions:
            return False
        z = self.tolerances.zero
        a, b = abs(self._weight) <= z, abs(other._weight) <= z
        if a and b:
            return True
        if a or b:
            return False
        if not self.is_same_span(other):
            return False
        return abs(abs(self.get_relative_scale(other)) - 1.0) <= self.tolerances.geometric

    def get_relative_scale(self, other: "GrassmannSubspace") -> float:
        k, n = self.subspace_dimensions, self.space_dimensions
        if k != other.subspace_dimensions or n != other.space_dimensions:
            raise ValueError("Subspaces must share the same ambient and subspace dimensions.")
        if abs(other._weight) < self.tolerances.zero:
            raise ValueError("Cannot compute relative scale against a zero-weight subspace.")
        if k == 0:
            return self._weight / other._weight
        return (self._weight / other._weight) * self._relative_orientation_sign(other)

    def is_orthogonal_to(self, other: "GrassmannSubspace") -> bool:
        return float(np.linalg.norm(self.get_cross_gram_matrix(other))) < self.tolerances.geometric

    def is_isoclinic_to(self, other: "GrassmannSubspace") -> bool:
        if self.subspace_dimensions != other.subspace_dimensions:
            return False
        if self is other:
            return True
        s = np.linalg.svd(self._basis.T @ other._basis, compute_uv=False)
        if s.size == 0:
            return True
        return float(s[0] - s[-1]) < self.tolerances.geometric

    def contains(self, other: "GrassmannSubspace") -> bool:
        c = self._basis.T @ other._basis
        return float(np.linalg.norm(other._basis - self._basis @ c)) < self.tolerances.geometric

    def contains_vector(self, vector) -> bool:
        v = U.as_vector(vector)
        if v.shape[0] != self.space_dimensions:
            raise ValueError("Vector dimension must match ambient space dimension.")
        norm = U.safe_norm(v)
        if norm == 0.0:
            return True
        if self.subspace_dimensions == 0:
            return False
        r = v - self._basis @ (self._basis.T @ v)
        return float(np.linalg.norm(r)) <= self.tolerances.geometric * norm

    # ------------------------------------------------------------------- norms

    def hermitian_norm_squared(self) -> float:
        return self._weight * self._weight

    def hermitian_norm(self) -> float:
        return abs(self._weight)

    def magnitude_squared(self) -> float:
        return self._weight * self._weight

    def magnitude(self) -> float:
        return abs(self._weight)

    def squared(self) -> float:
        m2 = self.magnitude_squared()
        return -m2 if U.reverse_is_negative_of_grade(self.subspace_dimensions) else m2

    def metric_volume(self) -> float:
        return 1.0

    def pseudoscalar_orientation(self) -> int:
        n = self.space_dimensions
        if self.subspace_dimensions != n:
            raise RuntimeError("Subspace must span the full quadratic space (k = n) to evaluate relative orientation.")
        if n == 0 or abs(self._weight) <= self.tolerances.zero:
            return 0
        sign, _ = U.determinant_sign_in_place(self._basis, self.tolerances.zero)
        return int(np.sign(sign))

    def pseudoscalar_scaling_factor(self) -> float:
        o = self.pseudoscalar_orientation()
        if o == 0:
            return 0.0
        return self._weight if o > 0 else -self._weight

    def get_volume_contraction_factor(self, new_subspace: "GrassmannSubspace") -> float:
        return 0.0 if (self.is_zero() or new_subspace.is_zero()) else 1.0

    def get_effective_volume_contraction_factor(self, new_subspace: "GrassmannSubspace") -> float:
        v = self.get_volume_contraction_factor(new_subspace)
        return 0.0 if v == 0.0 else abs(new_subspace._weight / self._weight)

    # ----------------------------------------------------------- weight changes

    def with_weight(self, weight: float) -> "GrassmannSubspace":
        if not math.isfinite(weight):
            raise ValueError("weight")
        return self._new(self._basis, weight)

    def with_scaled_weight(self, factor: float) -> "GrassmannSubspace":
        return self.with_weight(self._weight * factor)

    def clone(self) -> "GrassmannSubspace":
        return self._new(self._basis, self._weight)

    def negative(self) -> "GrassmannSubspace":
        return self.with_weight(-self._weight)

    def times(self, scalar: float) -> "GrassmannSubspace":
        return self.with_weight(self._weight * scalar)

    def divide(self, scalar: float) -> "GrassmannSubspace":
        return self.with_weight(self._weight / scalar)

    def divide_by_magnitude(self) -> "GrassmannSubspace":
        return self.divide(self.magnitude())

    def divide_by_magnitude_squared(self) -> "GrassmannSubspace":
        return self.divide(self.magnitude_squared())

    # ----------------------------------------------------------------- addition

    def add_scalar_subspace(self, scalar: float) -> "GrassmannSubspace":
        if not math.isfinite(scalar):
            raise RuntimeError("NAN not allowed")
        if self.is_zero():
            return self._space.scalar(scalar)
        if scalar == 0.0:
            return self
        if self.subspace_dimensions == 0:
            return self._space.scalar(self._weight + scalar)
        raise RuntimeError("Cannot add a scalar to a non-scalar subspace. Mixed-grade multivectors are not supported.")

    def add_vector_subspace(self, vector) -> "GrassmannSubspace":
        v = U.as_vector(vector)
        if self.is_zero():
            return self._space.vector(v)
        if not np.any(v):
            return self
        if self.subspace_dimensions == 1:
            return self._space.vector(self.to_vector() + v)
        raise RuntimeError("Cannot add a vector to a non-vector subspace. Dimension mismatch.")

    def add_subspace(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        if self.is_zero():
            return other
        if other.is_zero():
            return self
        return self._combine_same_grade(other, subtract=False)

    def subtract_scalar_subspace(self, scalar: float) -> "GrassmannSubspace":
        if not math.isfinite(scalar):
            raise RuntimeError("NAN not allowed")
        if self.is_zero():
            return self._space.scalar(-scalar)
        if scalar == 0.0:
            return self
        if self.subspace_dimensions == 0:
            return self._space.scalar(self._weight - scalar)
        raise RuntimeError("Cannot subtract a scalar from a non-scalar subspace. Mixed-grade multivectors are not supported.")

    def subtract_vector_subspace(self, vector) -> "GrassmannSubspace":
        v = U.as_vector(vector)
        if self.is_zero():
            return self._space.vector(-v)
        if not np.any(v):
            return self
        if self.subspace_dimensions == 1:
            return self._space.vector(self.to_vector() - v)
        raise RuntimeError("Cannot subtract a vector from a non-vector subspace. Dimension mismatch.")

    def subtract_subspace(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        if self.is_zero():
            return other.negative()
        if other.is_zero():
            return self
        return self._combine_same_grade(other, subtract=True)

    # operators
    def __pos__(self):
        return self

    def __neg__(self):
        return self.negative()

    def __add__(self, other):
        if getattr(other, "is_tangent", False):  # nuga.calculus.spaces handles these
            return NotImplemented
        if isinstance(other, GrassmannSubspace):
            return self.add_subspace(other)
        if isinstance(other, (int, float, np.floating, np.integer)):
            return self.add_scalar_subspace(float(other))
        return self.add_vector_subspace(other)

    __radd__ = __add__

    def __sub__(self, other):
        if getattr(other, "is_tangent", False):  # nuga.calculus.spaces handles these
            return NotImplemented
        if isinstance(other, GrassmannSubspace):
            return self.subtract_subspace(other)
        if isinstance(other, (int, float, np.floating, np.integer)):
            return self.subtract_scalar_subspace(float(other))
        return self.subtract_vector_subspace(other)

    def __rsub__(self, other):
        if isinstance(other, (int, float, np.floating, np.integer)):
            return self.negative().add_scalar_subspace(float(other))
        return self.negative().add_vector_subspace(other)

    def __mul__(self, scalar):
        if isinstance(scalar, (int, float, np.floating, np.integer)):
            return self.times(float(scalar))
        return NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        return self.divide(float(scalar))

    def __xor__(self, other):
        if getattr(other, "is_tangent", False):  # nuga.calculus.spaces handles these
            return NotImplemented
        return self.ga_op(other)

    def __invert__(self):
        return self.ga_reverse()

    # ------------------------------------------------------------ basis access

    def get_basis_matrix(self) -> np.ndarray:
        return self._basis.copy()

    def get_weighted_basis_matrix(self) -> np.ndarray:
        return self._weight * self._basis

    def basis_vector(self, index: int) -> np.ndarray:
        return self._basis[:, index].copy()

    def basis_vectors(self) -> list[np.ndarray]:
        return [self._basis[:, j].copy() for j in range(self.subspace_dimensions)]

    get_basis_vectors = basis_vectors

    def spanning_vectors(self) -> list[np.ndarray]:
        g = self.grade
        if g == 0:
            return []
        w = self.abs_weight ** (1.0 / g)
        if abs(w) <= self.tolerances.zero:
            return []
        out = []
        for i in range(g):
            wi = -w if (i == g - 1 and self._weight < 0) else w
            out.append(self._basis[:, i] * wi)
        return out

    def basis_vectors_as_subspaces(self) -> list["GrassmannSubspace"]:
        return [self._space.vector(v) for v in self.basis_vectors()]

    def spanning_vectors_as_subspaces(self) -> list["GrassmannSubspace"]:
        return [self._space.vector(v) for v in self.spanning_vectors()]

    def to_vector(self) -> np.ndarray:
        if not self.is_vector():
            raise RuntimeError("Subspace must be of grade 1 to be converted to a vector.")
        return self._basis[:, 0] * self._weight

    to_vector_as_array_1d = to_vector

    def get_bivector_matrix(self) -> np.ndarray:
        if self.subspace_dimensions != 2:
            raise RuntimeError("Bivector matrix extraction is strictly defined for 2-dimensional subspaces (planes).")
        u, v = self._basis[:, 0], self._basis[:, 1]
        m = np.outer(u, v) - np.outer(v, u)
        if abs(self._weight - 1.0) > self.tolerances.zero:
            m = m * self._weight
        return m

    # ------------------------------------------------------------- involutions

    def ga_reverse(self, scalar: float = 1.0) -> "GrassmannSubspace":
        return self.times(-scalar if U.reverse_is_negative_of_grade(self.subspace_dimensions) else scalar)

    def ga_grade_involution(self, scalar: float = 1.0) -> "GrassmannSubspace":
        return self.times(-scalar if self.subspace_dimensions % 2 else scalar)

    def ga_clifford_conjugate(self, scalar: float = 1.0) -> "GrassmannSubspace":
        return self.times(-scalar if self.subspace_dimensions % 4 in (1, 2) else scalar)

    def ga_hermitian_conjugate(self, scalar: float = 1.0) -> "GrassmannSubspace":
        return self.ga_reverse(scalar)

    def ga_inverse(self, scalar: float = 1.0) -> "GrassmannSubspace":
        d = self.magnitude_squared()
        if not (math.isfinite(scalar) and math.isfinite(d) and d != 0.0):
            raise RuntimeError("blade is not invertible")
        return self.ga_reverse(scalar / d)

    ga_hermitian_inverse = ga_inverse

    def ga_undual(self, scaling_factor: float = 1.0) -> "GrassmannSubspace":
        scale = -scaling_factor if U.reverse_is_negative_of_grade(self.subspace_dimensions) else scaling_factor
        return self.hodge_dual(scale)

    def ga_dual(self, scaling_factor: float = 1.0) -> "GrassmannSubspace":
        return self.ga_undual(self._space.inverse_pseudoscalar_weight() * scaling_factor)

    def ga_exp(self) -> tuple[float, "GrassmannSubspace"]:
        if self.subspace_dimensions != 2:
            raise RuntimeError("Not a 2-blade")
        alpha = abs(self._weight)
        return math.cos(alpha), self.times(U.sinc(alpha))

    # ----------------------------------------------------------------- products

    def ga_op(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        if self.subspace_dimensions == 0:
            return other.times(self._weight)
        if other.subspace_dimensions == 0:
            return self.times(other._weight)
        return self.direct_sum(other)

    outer_product = ga_op

    def ga_sp(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        return self._space.scalar(self.inner_product(other))

    def ga_lcp(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        return self.left_contraction(other)

    def ga_rcp(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        return self.right_contraction(other)

    def ga_fdp(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        return self.symmetric_inner_product(other)

    def inner_product(self, other: "GrassmannSubspace") -> float:
        """Scalar product ``<A ~B>``-style: ``(-1)^{k(k-1)/2} w_A w_B det(Q_A^T Q_B)`` (zero for unequal grades)."""
        k = self.subspace_dimensions
        if k != other.subspace_dimensions:
            return 0.0
        if k == 0:
            return self._weight * other._weight
        if self is other:
            value = self._weight * self._weight
        else:
            det = determinant_data(self.get_cross_gram_matrix(other), self.tolerances.zero)
            value = weighted_determinant(self._weight, other._weight, det)
        return -value if U.reverse_is_negative_of_grade(k) else value

    def symmetric_inner_product(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        if self.subspace_dimensions <= other.subspace_dimensions:
            return self.left_contraction(other)
        return self.right_contraction(other)

    def left_contraction(self, subspace: "GrassmannSubspace") -> "GrassmannSubspace":
        ga, gb = self.subspace_dimensions, subspace.subspace_dimensions
        if ga > gb:
            return self._space.scalar_zero()
        if ga == gb:
            return self._space.scalar(self.inner_product(subspace))
        if ga == 0:
            return subspace.times(self._weight)
        u, s, vt = np.linalg.svd(self.get_cross_gram_matrix(subspace), full_matrices=True)
        threshold = self.tolerances.rank * max(float(s[0]), self._metric_entry_scale)
        significant = [float(x) for x in s if x > threshold]
        if len(significant) < ga:
            return self._space.scalar_zero()
        magnitude = scaled_product(significant)
        local = vt[ga:gb, :].T
        vectors = subspace._basis @ local
        z = self.tolerances.zero
        parity = _determinant_sign(u, z) * _determinant_sign(vt, z)
        rev = -1.0 if U.reverse_is_negative_of_grade(ga) else 1.0
        return self._new(vectors, self._weight * subspace._weight * magnitude * parity * rev)

    def right_contraction(self, subspace: "GrassmannSubspace") -> "GrassmannSubspace":
        ga, gb = self.subspace_dimensions, subspace.subspace_dimensions
        if ga < gb:
            return self._space.scalar_zero()
        if ga == gb:
            return self._space.scalar(self.inner_product(subspace))
        if gb == 0:
            return self.times(subspace._weight)
        u, s, vt = np.linalg.svd(self.get_cross_gram_matrix(subspace), full_matrices=True)
        threshold = self.tolerances.rank * max(float(s[0]), self._metric_entry_scale)
        significant = [float(x) for x in s if x > threshold]
        if len(significant) < gb:
            return self._space.scalar_zero()
        magnitude = scaled_product(significant)
        local = u[:, gb:ga]
        vectors = self._basis @ local
        z = self.tolerances.zero
        parity = _determinant_sign(u, z) * _determinant_sign(vt, z)
        swap = -1.0 if (gb * (ga - gb)) % 2 else 1.0
        rev = -1.0 if U.reverse_is_negative_of_grade(gb) else 1.0
        return self._new(vectors, self._weight * subspace._weight * magnitude * parity * swap * rev)

    def vector_left_contraction(self, v) -> "GrassmannSubspace":
        return self._vector_contraction(v, right=False)

    def vector_right_contraction(self, v) -> "GrassmannSubspace":
        return self._vector_contraction(v, right=True)

    # ------------------------------------------------------------------- maps

    def map_using(self, map_matrix) -> "GrassmannSubspace":
        m = U.as_matrix(map_matrix)
        n = self.space_dimensions
        if m.shape != (n, n):
            raise ValueError("Map matrix must be square and match the space dimensions.")
        return self._from_linear_image(m @ self._basis, self._weight, float(np.linalg.norm(m)))

    def map_using_cga_musical_isomorphism(self) -> "GrassmannSubspace":
        return self

    def rotate_using(self, rotation_planes) -> "GrassmannSubspace":
        """Rotate the basis by a sequence of plane rotations ``(u, v, angle)`` (orthonormal u, v)."""
        b = self._basis.copy()
        for u, v, angle in rotation_planes:
            u = U.as_vector(u)
            v = U.as_vector(v)
            c, s = math.cos(angle), math.sin(angle)
            pu = u @ b
            pv = v @ b
            b = b + np.outer(u, (c - 1.0) * pu - s * pv) + np.outer(v, s * pu + (c - 1.0) * pv)
        return self._new(b, self._weight)

    def zero_out_first_rows(self, k: int) -> "GrassmannSubspace":
        n, m = self.space_dimensions, self.subspace_dimensions
        if k <= 0 or m == 0:
            return self
        if k >= n:
            return self._space.scalar_zero()
        b = self._basis.copy()
        b[:k, :] = 0.0
        return self._from_linear_image(b, self._weight, 1.0)

    def zero_out_last_rows(self, k: int) -> "GrassmannSubspace":
        n, m = self.space_dimensions, self.subspace_dimensions
        if k <= 0 or m == 0:
            return self
        if k >= n:
            return self._space.scalar_zero()
        b = self._basis.copy()
        b[n - k :, :] = 0.0
        return self._from_linear_image(b, self._weight, 1.0)

    # -------------------------------------------------------------- projections

    def get_metric_cross_matrix(self, columns) -> np.ndarray:
        c = U.as_matrix(columns)
        if c.shape[0] != self.space_dimensions:
            raise ValueError("Row count must match the space dimensions.")
        return self._basis.T @ c

    def get_metric_cross_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector)
        if v.shape[0] != self.space_dimensions:
            raise ValueError("Vector dimension must match the space dimensions.")
        return self._basis.T @ v

    def get_cross_gram_matrix(self, other: "GrassmannSubspace") -> np.ndarray:
        if self is other:
            return _identity_of_order(self.subspace_dimensions)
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
        return self._basis @ self.get_metric_cross_matrix(c)

    def project_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector)
        n, k = self.space_dimensions, self.subspace_dimensions
        if v.shape[0] != n:
            raise ValueError("Vector dimension must match the space dimensions.")
        if k == 0:
            return np.zeros(n)
        if k == n:
            return v.copy()
        return self._basis @ self.get_metric_cross_vector(v)

    def project_subspace(self, projected: "GrassmannSubspace") -> "GrassmannSubspace":
        p = self.project_column_vectors(projected._basis)
        return self._from_linear_image(p, projected._weight, max(1.0, float(np.linalg.norm(p))))

    def reject_subspace(self, rejected: "GrassmannSubspace") -> "GrassmannSubspace":
        r = rejected._basis - self.project_column_vectors(rejected._basis)
        return self._from_linear_image(r, rejected._weight, max(1.0, float(np.linalg.norm(r))))

    def reject_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector)
        r = v - self.project_vector(v)
        if np.linalg.norm(r) < self.tolerances.geometric * np.linalg.norm(v):
            return np.zeros_like(v)
        return r

    def to_local_coordinates(self, world_vector) -> np.ndarray:
        v = U.as_vector(world_vector)
        if v.shape[0] != self.space_dimensions:
            raise ValueError("World vector dimension must match space dimension.")
        return self._basis.T @ v

    def to_world_coordinates(self, local_vector) -> np.ndarray:
        v = U.as_vector(local_vector)
        if v.shape[0] != self.subspace_dimensions:
            raise ValueError("Local vector dimension must match subspace dimension.")
        return self._basis @ v

    def get_projection_matrix(self) -> np.ndarray:
        n, k = self.space_dimensions, self.subspace_dimensions
        if k == 0:
            return np.zeros((n, n))
        if k == n:
            return np.eye(n)
        return U.symmetric_outer_gram(self._basis)

    def reflect_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector)
        return 2.0 * self.project_vector(v) - v

    def reflect_column_vectors(self, column_vectors) -> np.ndarray:
        c = U.as_matrix(column_vectors)
        return 2.0 * self.project_column_vectors(c) - c

    def reflect_subspace(self, reflected: "GrassmannSubspace") -> "GrassmannSubspace":
        return self._from_linear_image(self.reflect_column_vectors(reflected._basis), reflected._weight, 0.0)

    def reflect_in_subspace(self, mirror: "GrassmannSubspace") -> "GrassmannSubspace":
        return mirror.reflect_subspace(self)

    def reflect_in_hyper_plane(self, normal) -> "GrassmannSubspace":
        return self.subtract_normal_component(normal, 2.0)

    def project_on_hyper_plane(self, normal) -> "GrassmannSubspace":
        return self.subtract_normal_component(normal, 1.0)

    def subtract_normal_component(self, normal_vector, factor: float) -> "GrassmannSubspace":
        nv = U.as_vector(normal_vector)
        if nv.shape[0] != self.space_dimensions:
            raise ValueError("Vector dimension must match ambient space dimension.")
        norm = U.safe_norm(nv)
        if not norm > 0.0 or not math.isfinite(norm):
            raise ValueError("Normal vector must be non-zero and finite.")
        unit = nv / norm
        b = self._basis - factor * np.outer(unit, unit @ self._basis)
        # A reflection (factor 2) keeps every dimension; a projection can lose one.
        size = 0.0 if factor == 2.0 else max(1.0, float(np.linalg.norm(b)))
        return self._from_linear_image(b, self._weight, size)

    def get_reflection_matrix(self) -> np.ndarray:
        return 2.0 * self.get_projection_matrix() - np.eye(self.space_dimensions)

    def opns_reflect_in_opns_subspace(self, mirror: "GrassmannSubspace") -> "GrassmannSubspace":
        return mirror.reflect_subspace(self)

    def opns_reflect_in_ipns_subspace(self, mirror: "GrassmannSubspace") -> "GrassmannSubspace":
        r = mirror.reflect_subspace(self)
        return r.negative() if self.subspace_dimensions % 2 else r

    def ipns_reflect_in_opns_subspace(self, mirror: "GrassmannSubspace") -> "GrassmannSubspace":
        r = mirror.reflect_subspace(self)
        return r.negative() if (mirror.subspace_dimensions + self.space_dimensions) % 2 else r

    def ipns_reflect_in_ipns_subspace(self, mirror: "GrassmannSubspace") -> "GrassmannSubspace":
        r = mirror.reflect_subspace(self)
        return r.negative() if (mirror.subspace_dimensions + self.subspace_dimensions) % 2 else r

    # ------------------------------------------------------- duals/complements

    def get_hodge_dual_data(self) -> tuple[float, np.ndarray]:
        """``(weight, basis)`` of the Hodge dual, from a Householder QR of the basis."""
        n, k = self.space_dimensions, self.subspace_dimensions
        z = self.tolerances.zero
        if k == 0:
            return self._weight, np.eye(n)
        if k == n:
            return self._weight * _determinant_sign(self._basis, z), np.zeros((n, 0))
        r = self._basis.copy()
        v = np.zeros((n, k))
        applied = [False] * k
        parity = 1.0
        for i in range(k):
            x = r[i:, i]
            norm_x = math.sqrt(float(np.dot(x, x)))
            if norm_x <= z:
                continue
            u1 = r[i, i]
            tau = norm_x if u1 >= 0.0 else -norm_x
            vi = r[i:, i].copy()
            vi[0] = u1 + tau
            vi /= math.sqrt(float(np.dot(vi, vi)))
            v[i:, i] = vi
            dots = vi @ r[i:, i:]
            r[i:, i:] -= 2.0 * np.outer(vi, dots)
            r[i + 1 :, i] = 0.0
            applied[i] = True
            parity = -parity
        dual_dim = n - k
        basis = np.zeros((n, dual_dim))
        basis[k:, :] = np.eye(dual_dim)
        for i in range(k - 1, -1, -1):
            if not applied[i]:
                continue
            vi = v[i:, i]
            basis[i:, :] -= 2.0 * np.outer(vi, vi @ basis[i:, :])
        r_sign = float(np.prod(np.sign(np.diag(r)[:k])))
        return self._weight * float(np.sign(parity * r_sign)), basis

    def complement(self, new_scale: float = 1.0) -> "GrassmannSubspace":
        n, k = self.space_dimensions, self.subspace_dimensions
        if k == 0:
            return self._space.pseudoscalar(new_scale)
        if k == n:
            # det[B | C] > 0 orientation rule, as for k < n: the scalar carries sign(det B).
            sign = _determinant_sign(self._basis, self.tolerances.zero)
            return self._space.scalar(new_scale * (-1.0 if sign < 0 else 1.0))
        _, comp = self.get_hodge_dual_data()
        comp = comp.copy()
        if _determinant_sign(np.hstack([self._basis, comp]), self.tolerances.zero) < 0:
            comp[:, 0] *= -1.0
        return self._new(comp, new_scale)

    def hodge_dual(self, scaling_factor: float = 1.0) -> "GrassmannSubspace":
        n, k = self.space_dimensions, self.subspace_dimensions
        if k == 0:
            return self._space.pseudoscalar(self._weight * scaling_factor)
        if k == n:
            return self._space.scalar(self._weight * scaling_factor * _determinant_sign(self._basis, self.tolerances.zero))
        w, b = self.get_hodge_dual_data()
        return self._new(b, w * scaling_factor)

    def hodge_undual(self, scaling_factor: float = 1.0) -> "GrassmannSubspace":
        n, k = self.space_dimensions, self.subspace_dimensions
        sign = 1 - ((k & ~n & 1) << 1)
        return self.hodge_dual(scaling_factor * sign)

    # -------------------------------------------------------- set operations

    def join(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        da, db = self.subspace_dimensions, other.subspace_dimensions
        if da == 0 and db == 0:
            return self._space.scalar(1.0)
        if da == 0:
            return other.with_weight(1.0)
        if db == 0:
            return self.with_weight(1.0)
        span = self._space.subspace(np.hstack([self._basis, other._basis]))
        return self._space.scalar(1.0) if span.subspace_dimensions == 0 else span.with_weight(1.0)

    union = join

    def meet(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        if self.subspace_dimensions == 0 or other.subspace_dimensions == 0:
            return self._space.scalar_zero()
        u, s, _ = np.linalg.svd(self._basis.T @ other._basis)
        common = [i for i in range(s.size) if s[i] >= 1.0 - self.tolerances.rank]
        if not common:
            return self._space.scalar_zero()
        return self._new(self._basis @ u[:, common], 1.0)

    intersection = meet

    def symmetric_difference(self, other: "GrassmannSubspace") -> "GrassmannSubspace":
        j = self.join(other)
        m = self.meet(other)
        if m.subspace_dimensions == 0:
            return j
        if j.subspace_dimensions == m.subspace_dimensions:
            return self._space.scalar_zero()
        qj, qm = j._basis, m._basis
        span = self._space.subspace(qj - qm @ (qm.T @ qj))
        return self._space.scalar_zero() if span.subspace_dimensions == 0 else span.with_weight(1.0)

    def direct_sum(self, *others: "GrassmannSubspace") -> "GrassmannSubspace":
        if len(others) == 1 and isinstance(others[0], (list, tuple)):
            others = tuple(others[0])
        if not others:
            return self
        n = self.space_dimensions
        total_dim = self.subspace_dimensions
        total_w = self._weight
        for o in others:
            if o.space_dimensions != n:
                raise ValueError("All subspaces must belong to spaces of the same dimension.")
            total_dim += o.subspace_dimensions
            total_w *= o._weight
        if total_dim > n:
            return self._space.scalar_zero()
        combined = np.hstack([self._basis] + [o._basis for o in others])
        return self._from_linear_image(combined, total_w, 1.0)

    def get_reciprocal_subspace(self) -> "GrassmannSubspace":
        if self._weight == 0.0:
            raise RuntimeError("Cannot compute the reciprocal of a zero subspace.")
        k = self.subspace_dimensions
        if k == 0:
            return self._space.scalar(1.0 / self._weight)
        rev = -1.0 if U.reverse_is_negative_of_grade(k) else 1.0
        return self._new(self._basis, rev / self._weight)

    def get_reciprocal_basis(self) -> np.ndarray:
        return self._basis.copy()

    def get_grassmann_oriented_hyperplane_normal(self) -> np.ndarray:
        if self.subspace_dimensions != self.space_dimensions - 1:
            raise RuntimeError("Subspace must be a hyperplane (dimension n-1).")
        w, b = self.get_hodge_dual_data()
        return b[:, 0] * w

    # --------------------------------------------------------------- factoring

    def factor_out(self, subspace: "GrassmannSubspace") -> "GrassmannSubspace":
        k, m = self.subspace_dimensions, subspace.subspace_dimensions
        tol = self.tolerances
        if m == 0:
            if abs(subspace._weight) <= tol.zero:
                raise RuntimeError("Cannot factor out a zero-weight scalar.")
            return self._new(self._basis, self._weight / subspace._weight)
        if m > k:
            raise RuntimeError("Cannot factor out a subspace of higher dimension.")
        if abs(subspace._weight) <= tol.zero:
            raise RuntimeError("Cannot factor out a zero-weight subspace.")
        x = self._basis.T @ subspace._basis
        if np.any(np.abs(x.T @ x - np.eye(m)) > tol.geometric):
            raise RuntimeError("The provided subspace is not completely contained within this subspace.")
        if m == k:
            return self._space.scalar(self._weight / subspace._weight * _determinant_sign(x, tol.zero))
        q, _ = np.linalg.qr(x, mode="complete")
        dim_a = k - m
        ua = q[:, m : m + dim_a].copy()
        if _determinant_sign(np.hstack([ua, x]), tol.zero) < 0:
            ua[:, 0] *= -1.0
        return self._new(self._basis @ ua, self._weight / subspace._weight)

    def factor_out_vector(self, v) -> "GrassmannSubspace":
        v = U.as_vector(v)
        if v.shape[0] != self.space_dimensions:
            raise ValueError("Vector dimension must match the space dimensions.")
        if self.subspace_dimensions == 0:
            raise RuntimeError("Cannot factor a vector out of a scalar subspace.")
        vn = U.safe_norm(v)
        if not vn > self.tolerances.zero:
            raise RuntimeError("Cannot factor out a zero vector.")
        x = self._basis.T @ v
        sine = float(np.linalg.norm(v - self._basis @ x)) / vn
        if sine * sine > self.tolerances.geometric:
            raise RuntimeError("Vector v is not contained in this subspace. The decomposition A = B ∧ v has no exact solution.")
        return self._factor_out_local_vector(x)

    def factor_out_projection_of_vector(self, v) -> "GrassmannSubspace":
        if self.subspace_dimensions == 0:
            raise RuntimeError("Cannot factor a vector out of a scalar subspace.")
        return self._factor_out_local_vector(self.get_metric_cross_vector(v))

    def inverse_projection_of_vector(self, vector) -> "GrassmannSubspace":
        if self.subspace_dimensions == 0:
            raise RuntimeError("Left contraction with a scalar subspace yields zero, which has no inverse.")
        x = self.get_metric_cross_vector(vector)
        xn = U.safe_norm(x)
        if not xn > 0.0 or not math.isfinite(xn):
            raise RuntimeError("The projection of the vector onto the subspace is null or zero. Its inverse is undefined.")
        # Deviation from C#: C# returns Vector(Q·x/‖x‖²), whose zero test (‖v‖ <= Zero) turns a valid but
        # short result (a long input vector) into the zero vector; the length goes to the weight instead.
        return self._space.vector(self._basis @ (x / xn), weight=1.0 / xn)

    def decompose(self, vector, subspace2: "GrassmannSubspace") -> tuple[np.ndarray, np.ndarray]:
        """Split ``v`` into its parts in this subspace and in ``subspace2`` (oblique, not projections).

        Works from one QR factorization ``[Q_A Q_B] = Z R`` of the frames. Forming the Gram matrix of the
        combined frame instead would square its condition number when the subspaces are close.
        """
        v = U.as_vector(vector)
        n = self.space_dimensions
        if v.shape[0] != n or subspace2.space_dimensions != n:
            raise ValueError("Dimension mismatch.")
        da, db = self.subspace_dimensions, subspace2.subspace_dimensions
        if da == 0 and db == 0:
            return np.zeros(n), np.zeros(n)
        if db == 0:
            return self.project_vector(v), np.zeros(n)
        if da == 0:
            return np.zeros(n), subspace2.project_vector(v)
        m = da + db
        frame = np.hstack([self._basis, subspace2._basis])
        if m > n:
            raise RuntimeError("Cannot decompose vector: Subspaces intersect (not a Direct Sum).")
        s = np.linalg.svd(frame, compute_uv=False)
        if not s[m - 1] > self.tolerances.rank * max(1.0, float(s[0])):
            raise RuntimeError("Cannot decompose vector: Subspaces intersect (not a Direct Sum).")
        z, r = np.linalg.qr(frame, mode="reduced")
        x = sla.solve_triangular(r, self._coordinates_in_orthonormal_frame(z, v))
        return self._basis @ x[:da], subspace2._basis @ x[da:]

    def _coordinates_in_orthonormal_frame(self, z: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Coordinates of the metric-orthogonal projection of ``v`` on the span of ``z``."""
        return z.T @ v

    def randomize_basis(self, rng: np.random.Generator, ignore_orientation: bool = False) -> "GrassmannSubspace":
        k = self.subspace_dimensions
        if k == 0:
            return self
        if k == 1:
            flip = 1.0 if rng.random() > 0.5 else -1.0
            return self._new(self._basis * flip, self._weight * flip)
        q, r = np.linalg.qr(rng.standard_normal((k, k)))
        q = q * np.where(np.diag(r) < 0, -1.0, 1.0)
        w = self._weight if ignore_orientation else self._weight * _determinant_sign(q, self.tolerances.zero)
        return self._new(self._basis @ q, w)

    def filter_basis_vectors(self, predicate) -> "GrassmannSubspace":
        cols = [self._basis[:, j] for j in range(self.subspace_dimensions) if predicate(self._basis[:, j])]
        b = np.column_stack(cols) if cols else np.zeros((self.space_dimensions, 0))
        return self._new(b, self._weight)

    # ---------------------------------------------------------------- distances

    def get_principal_angles(self, subspace2: "GrassmannSubspace") -> list[float]:
        if self.subspace_dimensions == 0 or subspace2.subspace_dimensions == 0:
            return [math.pi / 2.0]
        return la.euclidean_principal_angles(self._basis, subspace2._basis)

    def get_min_principal_angle(self, subspace2: "GrassmannSubspace") -> float:
        return self.get_principal_angles(subspace2)[0]

    def get_max_principal_angle(self, subspace2: "GrassmannSubspace") -> float:
        return self.get_principal_angles(subspace2)[-1]

    def get_gap_distance(self, subspace2: "GrassmannSubspace") -> float:
        k1, k2 = self.subspace_dimensions, subspace2.subspace_dimensions
        if k1 == 0 and k2 == 0:
            return 0.0
        if k1 == 0 or k2 == 0 or k1 != k2:
            return 1.0
        if self is subspace2:
            return 0.0
        # A24: largest_principal_sine is the residual-based, cancellation-free gap for
        # Euclidean blades (the generic sqrt(1 - mc^2) tail cancels when the blades
        # share a hyperplane; review §4 / Witt cross-rep).
        return la.largest_principal_sine(self._basis, subspace2._basis)

    def get_geodesic_distance(self, subspace2: "GrassmannSubspace") -> float:
        k1, k2 = self.subspace_dimensions, subspace2.subspace_dimensions
        if k1 == 0 and k2 == 0:
            return 0.0
        angles = list(self.get_principal_angles(subspace2))
        while len(angles) < max(k1, k2):
            angles.append(math.pi / 2.0)
        if not angles:
            return 0.0
        if not all(math.isfinite(t) for t in angles):
            raise RuntimeError("Principal-angle computation produced a non-finite value.")
        return math.sqrt(sum(t * t for t in angles) / len(angles))

    def get_chordal_distance(self, other: "GrassmannSubspace") -> float:
        if self.subspace_dimensions != other.subspace_dimensions:
            raise ValueError("Chordal distance requires subspaces of the exact same dimension.")
        if self is other or self.subspace_dimensions == 0:
            return 0.0
        angles = la.euclidean_principal_angles(self._basis, other._basis)
        return math.sqrt(sum(math.sin(t) ** 2 for t in angles))

    def get_blade_distance(self, other: "GrassmannSubspace") -> float:
        k = self.subspace_dimensions
        w1, w2 = self._weight, other._weight
        if k != other.subspace_dimensions:
            return math.hypot(w1, w2)
        if k == 0:
            return abs(w1 - w2)
        if w1 == 0.0 or w2 == 0.0:
            return math.hypot(w1, w2)
        cross = _determinant_sign(self._basis.T @ other._basis, self.tolerances.zero)
        if cross == 0:
            return math.hypot(w1, w2)
        angles = la.euclidean_principal_angles(self._basis, other._basis)
        if cross > 0:
            omd = 0.0
            for t in angles:
                hs = math.sin(0.5 * t)
                u = 2.0 * hs * hs
                omd = omd * (1.0 - u) + u
        else:
            pc = 1.0
            for t in angles:
                pc *= math.cos(t)
            omd = 1.0 + pc
        d = w1 - w2
        return math.sqrt(max(0.0, d * d + 2.0 * w1 * w2 * omd))

    def get_volume_overlap(self, other: "GrassmannSubspace") -> float:
        if self.subspace_dimensions != other.subspace_dimensions:
            return 0.0
        return abs(determinant_data(self._basis.T @ other._basis, self.tolerances.zero).value)

    def get_frechet_variance(self, subspaces: Sequence["GrassmannSubspace"]) -> float:
        if not subspaces:
            return 0.0
        return sum(self.get_chordal_distance(s) ** 2 for s in subspaces) / len(subspaces)

    # ------------------------------------------------------------ interpolation

    def slerp(self, target: "GrassmannSubspace", t: float) -> "GrassmannSubspace":
        k, n = self.subspace_dimensions, self.space_dimensions
        z = self.tolerances.zero
        if k != target.subspace_dimensions:
            raise ValueError("Subspaces must have the exact same dimension to interpolate.")
        if t <= z:
            return self
        if t >= 1.0 - z:
            return target
        ma = max(z, abs(self._weight))
        mb = max(z, abs(target._weight))
        mag = ma ** (1.0 - t) * mb**t
        if k == 0:
            sa, sb = np.sign(self._weight), np.sign(target._weight)
            sgn = sa if sa == sb else (sa if t < 0.5 else sb)
            return self._new(np.zeros((n, 0)), mag * sgn)
        u, s, vt = np.linalg.svd(self._basis.T @ target._basis)
        v = vt.T
        ua = self._basis @ u
        w = target._basis @ v - ua * s
        basis = np.empty((n, k))
        for j in range(k):
            sin_theta = float(np.linalg.norm(w[:, j]))
            if not sin_theta > 0.0:
                basis[:, j] = ua[:, j]
                continue
            theta = math.atan2(sin_theta, s[j])
            basis[:, j] = math.cos(t * theta) * ua[:, j] + (math.sin(t * theta) / sin_theta) * w[:, j]
        sa = np.sign(self._weight) * (-1 if np.linalg.det(u) < 0.0 else 1)
        sb = np.sign(target._weight) * (-1 if np.linalg.det(v) < 0.0 else 1)
        sgn = sa if sa == sb else (sa if t < 0.5 else sb)
        return self._new(basis, mag * sgn)

    def get_karcher_mean(self, subspaces: Sequence["GrassmannSubspace"], max_iterations: int = 30) -> "GrassmannSubspace":
        if not subspaces:
            raise ValueError("Subspace list cannot be empty.")
        k = subspaces[0].subspace_dimensions
        n = subspaces[0].space_dimensions
        if any(s.subspace_dimensions != k for s in subspaces):
            raise ValueError("All subspaces must have the same dimension to compute a mean.")
        if len(subspaces) == 1 or k == 0:
            return subspaces[0]
        mean = subspaces[0]._basis.copy()
        tol = subspaces[0].tolerances
        for _ in range(max_iterations):
            delta = np.zeros((n, k))
            for sub in subspaces:
                p = sub._basis
                x = p @ robust_invert(mean.T @ p, tol) - mean
                uu, ss, vvt = np.linalg.svd(x, full_matrices=False)
                delta += (uu * np.arctan(ss)) @ vvt
            delta /= len(subspaces)
            if np.linalg.norm(delta) < tol.convergence:
                break
            eu, es, evt = np.linalg.svd(delta, full_matrices=False)
            nxt = ((mean @ evt.T) * np.cos(es) + eu * np.sin(es)) @ evt
            q, r = np.linalg.qr(nxt)
            mean = q * np.where(np.diag(r) < 0, -1.0, 1.0)
        mag = 0.0
        vote = 0
        for sub in subspaces:
            mag += abs(sub._weight)
            rel = _determinant_sign(mean.T @ sub._basis, tol.zero)
            vote += int(np.sign(sub._weight)) * int(np.sign(rel))
        w = mag / len(subspaces) * (-1.0 if vote < 0 else 1.0)
        return self._space.subspace(mean, w, assume_orthonormal=True)

    # ----------------------------------------------------------- least squares

    def solve_constrained_least_squares(self, a, b) -> np.ndarray:
        a = U.as_matrix(a)
        b = U.as_vector(b)
        if a.shape[1] != self.space_dimensions:
            raise ValueError("Matrix column count must match the space dimension.")
        if self.subspace_dimensions == 0:
            return np.zeros(self.space_dimensions)
        z, *_ = np.linalg.lstsq(a @ self._basis, b, rcond=None)
        return self._basis @ z

    def solve_constrained_total_least_squares(self, a, b) -> np.ndarray:
        a = U.as_matrix(a)
        b = U.as_vector(b)
        if a.shape[1] != self.space_dimensions:
            raise ValueError("Matrix column count must match the space dimension.")
        if self.subspace_dimensions == 0:
            return np.zeros(self.space_dimensions)
        aug = np.column_stack([a @ self._basis, b])
        _, sv, vt = np.linalg.svd(aug)
        last = la.refine_smallest_singular_vector(aug, sv, vt[-1, :])
        vz = last[: self.subspace_dimensions]
        vl = last[-1]
        if abs(vl) < self.tolerances.zero:
            raise RuntimeError("Total least squares solution is degenerate: v_last ≈ 0.")
        return self._basis @ (-vz / vl)

    # ---------------------------------------------------------------- alignment

    def align_with_basis(self, k: int) -> tuple["GrassmannSubspace", "GrassmannSimilitude"]:
        basis = self._basis.copy()
        n, m = basis.shape
        z = self.tolerances.zero
        normals = []
        for j in range(min(k, m)):
            x = basis[:, j].copy()
            x[:j] = 0.0
            xsq = float(np.dot(x, x))
            if abs(xsq) < z:
                continue
            alpha = math.sqrt(xsq)
            if x[j] >= 0:
                alpha = -alpha
            v = x.copy()
            v[j] -= alpha
            vsq = float(np.dot(v, v))
            if abs(vsq) < z:
                continue
            basis += np.outer(v, (-2.0 / vsq) * (v @ basis))
            normals.append(v / math.sqrt(vsq))
        normals.reverse()
        aligned = self._space.subspace(basis, self._weight, False)
        mat = np.column_stack(normals) if normals else np.zeros((n, 0))
        return aligned, self._space.similitude(mat)

    def align_with_subspace(self, target: "GrassmannSubspace") -> tuple["GrassmannSubspace", "GrassmannSimilitude"]:
        basis = self._basis.copy()
        n, k = basis.shape
        tv = target._basis
        align_tol = 8.0 * U.MACHINE_EPSILON * max(1, n)
        zsq = self.tolerances.zero ** 2
        refl: list[np.ndarray] = []

        def reflect(normal: np.ndarray, nsq: float) -> None:
            nonlocal basis
            basis = basis + np.outer(normal, (-2.0 / nsq) * (normal @ basis))
            refl.append(normal / math.sqrt(nsq))

        for j in range(min(k, target.subspace_dimensions)):
            x = basis[:, j].copy()
            y = tv[:, j].copy()
            for i in range(j):
                t = tv[:, i]
                tsq = float(np.dot(t, t))
                if tsq <= zsq:
                    continue
                x -= (np.dot(x, t) / tsq) * t
                y -= (np.dot(y, t) / tsq) * t
            xsq, ysq = float(np.dot(x, x)), float(np.dot(y, y))
            if xsq <= zsq or ysq <= zsq:
                continue
            alpha = math.sqrt(xsq / ysq)
            diff = x - alpha * y
            summ = x + alpha * y
            dsq, ssq = float(np.dot(diff, diff)), float(np.dot(summ, summ))
            if math.sqrt(dsq) <= align_tol * math.sqrt(xsq):
                continue
            if dsq >= ssq:
                reflect(diff, dsq)
            else:
                reflect(summ, ssq)
                reflect(y, ysq)
        refl.reverse()
        aligned = self._space.subspace(basis, self._weight, False)
        mat = np.column_stack(refl) if refl else np.zeros((n, 0))
        return aligned, self._space.similitude(mat)

    def align_to(self, reflected: "GrassmannSubspace", target: "GrassmannSubspace") -> "GrassmannSubspace":
        rot = la.optimal_euclidean_subspace_rotation(reflected._basis, target._basis)
        return GrassmannSubspace(self._space, rot @ reflected._basis, reflected._weight, True)

    def get_optimal_subspace_rotation_matrix(self, subspace2: "GrassmannSubspace", weights=None) -> np.ndarray:
        return la.optimal_euclidean_subspace_rotation(self._basis, subspace2._basis, weights)

    def get_optimal_basis_rotation_matrix(self, subspace2: "GrassmannSubspace", weights=None) -> np.ndarray:
        return la.optimal_euclidean_frame_rotation_weighted(self._basis, subspace2._basis, weights)

    # ------------------------------------------------------------------ text

    def get_ga_basis_scalar_dictionary(self, scaling_factor: float = 1.0) -> dict[tuple[int, ...], float]:
        """Outer-product coordinates ``{sorted index tuple: coefficient}`` of the blade."""
        n, k = self.space_dimensions, self.subspace_dimensions
        ws = self._weight * scaling_factor
        scale = abs(ws)
        tol = self.tolerances.zero * scale
        out: dict[tuple[int, ...], float] = {}
        if k == 0:
            if scale > tol:
                out[()] = ws
            return out
        if scale <= tol:
            return out
        q = self._basis
        import itertools

        for comb in itertools.combinations(range(n), k):
            sub = q[list(comb), :]
            if k == 1:
                det = sub[0, 0]
            elif k == 2:
                det = sub[0, 0] * sub[1, 1] - sub[0, 1] * sub[1, 0]
            else:
                det = DeterminantData.from_square_matrix(sub).value
            c = ws * det
            if abs(c) > tol:
                out[comb] = float(c)
        return out

    def _format_terms(self, basis_subscripts, latex: bool) -> str:
        n = self.space_dimensions
        bs = [str(i + 1) for i in range(n)] if basis_subscripts is None else list(basis_subscripts)
        if len(bs) != n:
            raise RuntimeError("basis subscripts must match the space dimension")
        eq = self.tolerances.equivalence
        terms = sorted(
            ((key, c) for key, c in self.get_ga_basis_scalar_dictionary().items() if abs(c) > self.tolerances.zero),
            key=lambda kv: (len(kv[0]), kv[0]),
        )
        if not terms:
            return "0"

        def fmt(x: float) -> str:
            if math.isnan(x):
                return r"\text{NaN}"
            if math.isinf(x):
                return r"\infty"
            if abs(x - round(x)) <= eq:
                return str(int(round(x)))
            if latex:
                for den in range(2, 21):
                    num = round(x * den)
                    if abs(x - num / den) <= eq and num != 0:
                        return f"\\frac{{{int(num)}}}{{{den}}}"
            return f"{x:.6g}"

        out = []
        for idx, (key, c) in enumerate(terms):
            prefix = ("-" if c < 0 else "") if idx == 0 else (" - " if c < 0 else " + ")
            a = abs(c)
            if not key:
                out.append(prefix + fmt(a))
                continue
            coeff = "" if abs(a - 1.0) <= eq else fmt(a) + " "
            label = ",".join(bs[i] for i in key)
            blade = f"\\boldsymbol{{e}}_{{{label}}}" if latex else f"<{label}>"
            out.append(prefix + coeff + blade)
        return "".join(out)

    def to_ga_text(self, basis_subscripts=None) -> str:
        return self._format_terms(basis_subscripts, latex=False)

    def to_ga_latex(self, basis_subscripts=None) -> str:
        return self._format_terms(basis_subscripts, latex=True)

    def __str__(self) -> str:
        return self.to_ga_text()

    def __repr__(self) -> str:
        return f"GrassmannSubspace(grade={self.grade}, weight={self._weight:g}, n={self.space_dimensions})"
