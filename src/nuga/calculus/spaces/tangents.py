"""Vectors, bivectors, blades and similitudes of the quadratic spaces together with their first derivatives.

A tangent holds an object of the library and its rates along one or more directions. Its methods have the names of
the methods of the library objects, so that a function can be written once and evaluated on both. The value always
comes from the library, and the rates follow from exact rules. Arguments that are plain library objects, arrays or
numbers count as constants.
"""

from __future__ import annotations

import math
import numbers
from typing import Sequence

import numpy as np
import scipy.linalg as sla

from ...kernels import utils as U
from ...subspaces.grassmann import GrassmannSubspace
from ..scalar_jet import ScalarJet
from .geodesics import distance_rates, karcher_mean_rates, slerp_rates
from .matrix_functions import (adjugate_and_determinant, exponential_rates, logarithm_derivative,
                               logarithm_rates, skew_part, trace_of_product, transpose)
from .rates import QuadraticSimilitudeRate, QuadraticSubspaceRate

# A residual above this fraction of its terms means that the rates break a condition that the operation needs.
_COMPATIBILITY = 1e-8


def _metric(space) -> np.ndarray:
    return np.asarray(space.get_metric_matrix(), dtype=np.float64)


def _scalar(x, p: int) -> tuple[float, np.ndarray]:
    """Value and rates of a number or a ScalarJet."""
    if isinstance(x, ScalarJet):
        if x.truncation.size != p + 1:
            raise ValueError("the scalar has rates for a different number of directions")
        return x.value, np.array(x.coefficients[1:])
    if isinstance(x, numbers.Real):
        return float(x), np.zeros(p)
    raise TypeError(f"expected a number, got {type(x).__name__}")


def _is_scalar(x) -> bool:
    return isinstance(x, (ScalarJet, numbers.Real))


class _Tangent:
    """Common part of the tangents: a value, and the number of directions."""

    __slots__ = ()
    __array_ufunc__ = None
    is_tangent = True

    def _same_space(self, other) -> None:
        if other.count != self.count:
            raise ValueError("the operands have rates for different numbers of directions")
        if not self.space.is_same_metric(other.space):
            raise ValueError("the operands belong to spaces with different metrics")


# ------------------------------------------------------------------------------------------------------- vectors


class VectorTangent(_Tangent):
    """A vector of a quadratic space and its rates."""

    __slots__ = ("space", "value", "rates")

    def __init__(self, space, value, rates) -> None:
        self.space = space
        self.value = U.as_vector(value, space.dimensions)
        r = np.asarray(rates, dtype=np.float64)
        self.rates = r.reshape(1, -1) if r.ndim == 1 else r
        if self.rates.ndim != 2 or self.rates.shape[1] != space.dimensions:
            raise ValueError("each rate needs one entry per dimension")

    @classmethod
    def from_components(cls, space, components: Sequence) -> "VectorTangent":
        """A vector from its components, which are numbers or :class:`ScalarJet`."""
        p = next((c.truncation.size - 1 for c in components if isinstance(c, ScalarJet)), 1)
        pairs = [_scalar(c, p) for c in components]
        return cls(space, [v for v, _ in pairs], np.array([r for _, r in pairs]).T.reshape(p, len(pairs)))

    @property
    def count(self) -> int:
        """The number of directions."""
        return self.rates.shape[0]

    def derivative(self, k: int = 1) -> np.ndarray:
        """The rate along direction k, counted from 1."""
        return self.rates[k - 1].copy()

    def _part(self, space, rows) -> "VectorTangent":
        """Some of the components as a vector of another space."""
        return VectorTangent(space, self.value[rows], self.rates[:, rows])

    def _lift(self, x) -> "VectorTangent":
        if isinstance(x, VectorTangent):
            self._same_space(x)
            return x
        return VectorTangent(self.space, x, np.zeros_like(self.rates))

    def __len__(self) -> int:
        return self.value.shape[0]

    def __getitem__(self, i: int) -> ScalarJet:
        return ScalarJet.from_rates(self.value[i], self.rates[:, i])

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __add__(self, other):
        o = self._lift(other)
        return VectorTangent(self.space, self.value + o.value, self.rates + o.rates)

    __radd__ = __add__

    def __neg__(self):
        return VectorTangent(self.space, -self.value, -self.rates)

    def __sub__(self, other):
        return self + (-self._lift(other))

    def __rsub__(self, other):
        return self._lift(other) - self

    def __mul__(self, s):
        if not _is_scalar(s):
            return NotImplemented
        v, d = _scalar(s, self.count)
        return VectorTangent(self.space, self.value * v, self.rates * v + np.outer(d, self.value))

    __rmul__ = __mul__

    def __truediv__(self, s):
        if not _is_scalar(s):
            return NotImplemented
        return self * (1.0 / s)

    def __rmatmul__(self, matrix):
        """``A @ x`` for a constant matrix."""
        m = U.as_matrix(matrix)
        space = self.space
        if m.ndim == 2 and m.shape[0] != space.dimensions and getattr(space, "is_euclidean", False):
            space = type(space).euclidean(m.shape[0])  # a rectangular matrix maps to another Euclidean space
        return VectorTangent(space, m @ self.value, self.rates @ m.T)

    def inner_product(self, other) -> ScalarJet:
        """The metric inner product."""
        o = self._lift(other)
        ma = self.space.get_metric_weighted_vector(self.value)
        mb = self.space.get_metric_weighted_vector(o.value)
        return ScalarJet.from_rates(self.space.inner_product(self.value, o.value), self.rates @ mb + o.rates @ ma)

    def norm_squared(self) -> ScalarJet:
        mv = self.space.get_metric_weighted_vector(self.value)
        return ScalarJet.from_rates(self.space.norm_squared(self.value), 2.0 * (self.rates @ mv))

    def norm(self) -> ScalarJet:
        """``√|x·x|``."""
        return abs(self.norm_squared()).sqrt()

    def dot(self, other) -> ScalarJet:
        """The Euclidean dot product of the components."""
        o = self._lift(other)
        return ScalarJet.from_rates(float(self.value @ o.value), self.rates @ o.value + o.rates @ self.value)

    def to_subspace(self) -> "SubspaceTangent":
        """The vector as a blade of grade 1."""
        return SubspaceTangent.from_vectors([self])

    def outer_product(self, other) -> "BivectorTangent":
        """``x ∧ y`` as a bivector."""
        o = self._lift(other)
        x = np.einsum("pi,j->pij", self.rates, o.value) + np.einsum("i,pj->pij", self.value, o.rates)
        return BivectorTangent(self.space.bivector_from_outer_product(self.value, o.value), x - transpose(x))

    def __repr__(self) -> str:
        return f"VectorTangent({self.value}, directions={self.count})"


# ----------------------------------------------------------------------------------------------------- bivectors


class BivectorTangent(_Tangent):
    """A bivector of a quadratic space and the rates of its coefficient matrix."""

    __slots__ = ("value", "rates")

    def __init__(self, value, rates) -> None:
        self.value = value
        r = np.asarray(rates, dtype=np.float64)
        self.rates = r[None] if r.ndim == 2 else r
        if self.rates.shape[1:] != (value.dimensions, value.dimensions):
            raise ValueError("each rate needs the shape of the coefficient matrix")
        self.rates = skew_part(self.rates)

    @property
    def space(self):
        return self.value.base_space

    @property
    def count(self) -> int:
        """The number of directions."""
        return self.rates.shape[0]

    def derivative(self, k: int = 1):
        """The rate along direction k, counted from 1, as a bivector."""
        return self.space.bivector(self.rates[k - 1])

    def _lift(self, x) -> "BivectorTangent":
        if isinstance(x, BivectorTangent):
            self._same_space(x)
            return x
        return BivectorTangent(x, np.zeros_like(self.rates))

    @property
    def _generators(self) -> tuple[np.ndarray, np.ndarray]:
        return self.value.generator_matrix, self.rates @ _metric(self.space)

    def coefficient(self, i: int, j: int) -> ScalarJet:
        """The coefficient of ``e_i ∧ e_j``."""
        return ScalarJet.from_rates(self.value.coefficients_matrix[i, j], self.rates[:, i, j])

    # ------------------------------------------------------------ linear operations

    def __add__(self, other):
        o = self._lift(other)
        return BivectorTangent(self.value + o.value, self.rates + o.rates)

    __radd__ = __add__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        o = self._lift(other)
        return BivectorTangent(self.value - o.value, self.rates - o.rates)

    def __rsub__(self, other):
        return self._lift(other) - self

    def __mul__(self, s):
        if not _is_scalar(s):
            return NotImplemented
        v, d = _scalar(s, self.count)
        return BivectorTangent(self.value * v, self.rates * v + d[:, None, None] * self.value.coefficients_matrix)

    __rmul__ = __mul__

    def __truediv__(self, s):
        return self * (1.0 / s) if _is_scalar(s) else NotImplemented

    add, subtract, scale = __add__, __sub__, __mul__

    def map_using(self, matrix) -> "BivectorTangent":
        """``A C Aᵀ`` for a constant matrix, or the image by a similitude."""
        if isinstance(matrix, SimilitudeTangent):
            return matrix.map_bivector(self)
        a = U.as_matrix(matrix.get_similarity_matrix() if hasattr(matrix, "get_similarity_matrix") else matrix)
        return BivectorTangent(self.value.map_using(matrix), a @ self.rates @ a.T)

    def commutator(self, other) -> "BivectorTangent":
        """``A × B = (AB - BA)/2``, up to the sign convention of the library method with the same name."""
        o = self._lift(other)
        m = _metric(self.space)
        left = self.rates @ m @ o.value.coefficients_matrix + self.value.coefficients_matrix @ m @ o.rates
        return BivectorTangent(self.value.commutator(o.value), left - transpose(left))

    # --------------------------------------------------------------------- numbers

    def inner_product(self, other) -> ScalarJet:
        o = self._lift(other)
        (l1, d1), (l2, d2) = self._generators, o._generators
        rates = -0.5 * (trace_of_product(d1, l2) + trace_of_product(l1, d2))
        return ScalarJet.from_rates(self.value.inner_product(o.value), rates)

    def norm_squared(self) -> ScalarJet:
        l, d = self._generators
        return ScalarJet.from_rates(self.value.norm_squared(), -trace_of_product(l, d))

    def magnitude(self) -> ScalarJet:
        return abs(self.norm_squared()).sqrt()

    # --------------------------------------------------------------------- vectors

    def apply_matrix(self, vector) -> VectorTangent:
        """``C M x``."""
        x = vector if isinstance(vector, VectorTangent) else VectorTangent(
            self.space, vector, np.zeros((self.count, self.value.dimensions)))
        self._same_space(x)
        l, d = self._generators
        return VectorTangent(self.space, self.value.apply_matrix(x.value), d @ x.value + x.rates @ l.T)

    def left_contraction_with_vector(self, vector) -> VectorTangent:
        return -self.apply_matrix(vector)

    def right_contraction_with_vector(self, vector) -> VectorTangent:
        return self.apply_matrix(vector)

    # ---------------------------------------------------------------- exponentials

    def exp(self) -> "SimilitudeTangent":
        """The exponential, a similitude with scaling factor 1."""
        w = exponential_rates(self.value.generator_matrix, self.rates)
        return SimilitudeTangent(self.value.exp(), np.zeros(self.count), w)

    def cayley(self) -> "SimilitudeTangent":
        """The similitude with the matrix ``(1 + L)⁻¹ (1 - L)`` of ``get_cayley_transform_rotor``."""
        value = self.space.similitude_from_isometry_matrix(self.value.get_cayley_transform_rotor(), 1.0)
        z = np.linalg.inv(np.eye(self.value.dimensions) + self.value.generator_matrix)
        return SimilitudeTangent(value, np.zeros(self.count), -2.0 * (z @ self.rates @ z.T))

    def get_invariant_subspaces(self) -> list["SubspaceTangent"]:
        """The invariant planes of a bivector of a Euclidean space.

        A plane has a derivative only if its angular velocity differs from all others and from zero. If two are
        equal, every pair of planes in their sum is invariant and ``ValueError`` is raised.
        """
        space = self.space
        if not getattr(space, "is_euclidean", True):
            raise ValueError("the derivatives of invariant planes are available in Euclidean spaces only")
        planes = self.value._canonical_plane_subspaces() if hasattr(self.value, "_canonical_plane_subspaces") \
            else self.value.get_invariant_subspaces()
        return self._plane_tangents(planes)

    def _plane_tangents(self, planes) -> list["SubspaceTangent"]:
        size = max((abs(b.weight) for b in planes), default=0.0)
        turn = np.array([[0.0, 1.0], [-1.0, 0.0]])
        out = []
        for i, a in enumerate(planes):
            qa, wa = a.basis_matrix, a.weight
            d = -(self.rates @ qa)
            n = np.zeros_like(d)
            rest = d
            for j, b in enumerate(planes):
                qb, wb = b.basis_matrix, b.weight
                db = qb.T @ d
                rest = rest - qb @ db
                if i == j:
                    continue
                gap = (abs(wa) - abs(wb)) * (abs(wa) + abs(wb))
                if abs(gap) <= 1e-10 * size * size:
                    raise ValueError("an invariant plane has no derivative where two angular velocities coincide")
                # A Z - Z T = D with A² = -ω_b² and T² = -ω_a² gives (ω_a² - ω_b²) Z = A D + D T.
                n = n + qb @ ((wb * turn) @ db + db @ (wa * turn)) / gap
            n = n + rest @ (wa * turn) / (wa * wa)
            rate = np.einsum("i,pij,j->p", qa[:, 0], self.rates, qa[:, 1]) / wa
            out.append(SubspaceTangent(a, rate, n))
        return out

    def __repr__(self) -> str:
        return f"BivectorTangent({self.value!r}, directions={self.count})"


# -------------------------------------------------------------------------------------------------------- blades


def _pinv_rates(g: np.ndarray, dg: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pseudo-inverse of a symmetric matrix, its rates for a constant rank, and a basis of the null space."""
    lam, v = np.linalg.eigh(g)
    big = np.abs(lam) > tolerance
    inverse = (v[:, big] / lam[big]) @ v[:, big].T
    rates = -inverse @ dg @ inverse
    null = v[:, ~big]
    if null.shape[1]:
        z = null @ null.T
        rates = rates + inverse @ inverse @ dg @ z + z @ dg @ inverse @ inverse
    return inverse, rates, null


class SubspaceTangent(_Tangent):
    """A blade ``w · q_1 ∧ … ∧ q_k`` and its rates.

    ``weight_rates`` has the relative rates ρ of the weight, one for each direction. ``basis_rates`` is a stack of n×k
    matrices N with ``Qᵀ N = 0``. :class:`QuadraticSubspaceRate` describes both.
    """

    __slots__ = ("value", "weight_rates", "basis_rates")

    def __init__(self, value, weight_rates, basis_rates) -> None:
        self.value = value
        self.weight_rates = np.asarray(weight_rates, dtype=np.float64).reshape(-1)
        self.basis_rates = np.asarray(basis_rates, dtype=np.float64).reshape((-1,) + value.basis_matrix.shape) \
            if value.subspace_dimensions else np.zeros((self.weight_rates.size,) + value.basis_matrix.shape)
        if self.basis_rates.shape[0] != self.weight_rates.shape[0]:
            raise ValueError("the weight and the basis have rates for different numbers of directions")

    @classmethod
    def from_rates(cls, value, rates: Sequence[QuadraticSubspaceRate]) -> "SubspaceTangent":
        """A blade with its rates along several directions."""
        return cls(value, [r.relative_weight_rate for r in rates], np.array([r.basis_rate for r in rates]))

    @classmethod
    def from_vectors(cls, vectors: Sequence, weight=1.0) -> "SubspaceTangent":
        """``weight · x_1 ∧ … ∧ x_k``. At least one vector must be a :class:`VectorTangent`."""
        lead = next((v for v in vectors if isinstance(v, VectorTangent)), None)
        if lead is None:
            raise ValueError("at least one vector must be a VectorTangent")
        vs = [lead._lift(v) for v in vectors]
        w, dw = _scalar(weight, lead.count)
        a = np.stack([v.value for v in vs], axis=1)
        da = np.stack([v.rates for v in vs], axis=2)
        return cls._from_frame(lead.space.subspace(a, w), w, a, da, cls._relative(w, dw))

    @classmethod
    def scalar(cls, space, value: ScalarJet) -> "SubspaceTangent":
        """A number as a blade of grade 0."""
        p = value.truncation.size - 1
        return cls(space.scalar(value.value), cls._relative(value.value, np.array(value.coefficients[1:])),
                   np.zeros((p, space.dimensions, 0)))

    @staticmethod
    def _relative(w: float, dw: np.ndarray) -> np.ndarray:
        if w == 0.0:
            if np.any(dw):
                raise ValueError("the derivative of a zero blade has no factored form")
            return np.zeros_like(dw)
        return dw / w

    @staticmethod
    def _from_frame(value, c: float, a: np.ndarray, da: np.ndarray, rho: np.ndarray) -> "SubspaceTangent":
        """The rates of ``c · a_1 ∧ … ∧ a_k`` from the rates da of the columns and the relative rates rho of c.

        The rates N and ρ are relative to the weight w of the blade. For nearly dependent columns w has a large relative
        error, so the adjugate is divided by the stored weight instead of a new determinant. This keeps w·N and w·ρ
        accurate.
        """
        k = a.shape[1]
        if value.subspace_dimensions != k or value.weight == 0.0:
            raise ValueError("the result is the zero blade, where the direction of the subspace has no derivative")
        q = value.basis_matrix
        # The columns of X = dA (QᵀA)⁻¹ are the rates of the columns of Q, up to a constant change of basis. The columns
        # are scaled to length 1, so that the products of their lengths cannot overflow.
        sizes = np.linalg.norm(a, axis=0)
        adjugate, det = adjugate_and_determinant((q.T @ a) / sizes)
        factor = float(np.prod(sizes)) * c / value.weight
        x = da @ (adjugate * (factor / sizes)[:, None])
        inside = q.T @ x
        return SubspaceTangent(value, rho * (det * factor) + np.trace(inside, axis1=1, axis2=2), x - q @ inside)

    # ---------------------------------------------------------------------- access

    @property
    def space(self):
        return self.value.base_space

    @property
    def count(self) -> int:
        """The number of directions."""
        return self.weight_rates.shape[0]

    @property
    def subspace_dimensions(self) -> int:
        return self.value.subspace_dimensions

    grade = subspace_dimensions

    @property
    def space_dimensions(self) -> int:
        return self.value.space_dimensions

    @property
    def weight(self) -> ScalarJet:
        """The weight. Its sign depends on the orientation of the stored basis."""
        return ScalarJet.from_rates(self.value.weight, self.value.weight * self.weight_rates)

    def derivative(self, k: int = 1) -> QuadraticSubspaceRate:
        """The rate along direction k, counted from 1."""
        return QuadraticSubspaceRate._of(self.value, self.weight_rates[k - 1], self.basis_rates[k - 1])

    def _constant(self, value) -> "SubspaceTangent":
        return SubspaceTangent(value, np.zeros(self.count), np.zeros((self.count,) + value.basis_matrix.shape))

    def _lift(self, x) -> "SubspaceTangent":
        if isinstance(x, SubspaceTangent):
            self._same_space(x)
            return x
        if isinstance(x, GrassmannSubspace):
            return self._constant(x)
        raise TypeError(f"expected a subspace, got {type(x).__name__}")

    def _vector(self, x) -> VectorTangent:
        if isinstance(x, VectorTangent):
            self._same_space(x)
            return x
        return VectorTangent(self.space, x, np.zeros((self.count, self.space.dimensions)))

    def _with(self, value) -> "SubspaceTangent":
        """The same rates for a blade that differs by a constant factor."""
        return SubspaceTangent(value, self.weight_rates, self.basis_rates)

    def _rebase(self, value) -> "SubspaceTangent":
        """The same rates for the same blade with a different orthonormal basis."""
        turn = self.value.basis_matrix.T @ value.basis_matrix
        return SubspaceTangent(value, self.weight_rates, self.basis_rates @ turn)

    # ---------------------------------------------------------- weight and involutions

    def times(self, s) -> "SubspaceTangent":
        v, d = _scalar(s, self.count)
        rho = self._relative(v, d)
        return SubspaceTangent(self.value.times(v), self.weight_rates + rho, self.basis_rates)

    def divide(self, s) -> "SubspaceTangent":
        return self.times(1.0 / s)

    def __mul__(self, s):
        return self.times(s) if _is_scalar(s) else NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, s):
        return self.divide(s) if _is_scalar(s) else NotImplemented

    def __pos__(self):
        return self

    def __neg__(self):
        return self._with(self.value.negative())

    negative = __neg__

    def with_weight(self, w) -> "SubspaceTangent":
        v, d = _scalar(w, self.count)
        return SubspaceTangent(self.value.with_weight(v), self._relative(v, d), self.basis_rates)

    def ga_reverse(self, scalar=1.0) -> "SubspaceTangent":
        return self._with(self.value.ga_reverse()).times(scalar)

    __invert__ = ga_reverse

    def ga_grade_involution(self, scalar=1.0) -> "SubspaceTangent":
        return self._with(self.value.ga_grade_involution()).times(scalar)

    def ga_clifford_conjugate(self, scalar=1.0) -> "SubspaceTangent":
        return self._with(self.value.ga_clifford_conjugate()).times(scalar)

    def _relative_gram_rate(self) -> np.ndarray:
        """The relative rate of the squared magnitude, ``2ρ + 2 tr(G⁻¹ QᵀMN)``."""
        if self.subspace_dimensions == 0:
            return 2.0 * self.weight_rates
        m = _metric(self.space)
        q = self.value.basis_matrix
        mq = m @ q
        return 2.0 * self.weight_rates + 2.0 * trace_of_product(np.linalg.inv(q.T @ mq), mq.T @ self.basis_rates)

    def ga_inverse(self, scalar=1.0) -> "SubspaceTangent":
        """The inverse. The library raises ``RuntimeError`` for a null blade."""
        value = self.value.ga_inverse()
        rho = self.weight_rates - self._relative_gram_rate()
        return SubspaceTangent(value, rho, self.basis_rates).times(scalar)

    # --------------------------------------------------------------------- numbers

    def inner_product(self, other) -> ScalarJet:
        """The scalar product of two blades. It has a derivative at zero as well."""
        o = self._lift(other)
        k = self.subspace_dimensions
        if k != o.subspace_dimensions:
            return ScalarJet.from_rates(0.0, np.zeros(self.count))
        m = _metric(self.space)
        qa, qb = self.value.basis_matrix, o.value.basis_matrix
        mb = m @ qb
        adj, det = adjugate_and_determinant(qa.T @ mb)
        dk = transpose(self.basis_rates) @ mb + qa.T @ (m @ o.basis_rates)
        rates = (self.weight_rates + o.weight_rates) * det + trace_of_product(adj, dk)
        w = self.value.weight * o.value.weight
        return ScalarJet.from_rates(self.value.inner_product(o.value),
                                    (-w if U.reverse_is_negative_of_grade(k) else w) * rates)

    def magnitude_squared(self) -> ScalarJet:
        """``A ∗ Ã``."""
        s = self.inner_product(self)
        value = ScalarJet.from_rates(self.value.magnitude_squared(), s.coefficients[1:])
        return -value._new((-value.value,) + value.coefficients[1:]) \
            if U.reverse_is_negative_of_grade(self.subspace_dimensions) else value

    def magnitude(self) -> ScalarJet:
        return abs(self.magnitude_squared()).sqrt()

    def divide_by_magnitude(self) -> "SubspaceTangent":
        return self.divide(self.magnitude())

    def squared(self) -> ScalarJet:
        """The scalar ``A²``."""
        s = self.inner_product(self)
        return s._new((self.value.squared(),) + s.coefficients[1:])

    def to_vector(self) -> VectorTangent:
        """The vector of a blade of grade 1."""
        v = self.value.to_vector()
        rates = np.outer(self.weight_rates, v) + self.value.weight * self.basis_rates[:, :, 0]
        return VectorTangent(self.space, v, rates)

    def to_scalar(self) -> ScalarJet:
        """The number of a blade of grade 0."""
        if self.subspace_dimensions:
            raise ValueError("the blade is not a scalar")
        return self.weight

    def to_bivector(self) -> BivectorTangent:
        """The bivector of a blade of grade 2."""
        value = self.space.bivector_from_subspace(self.value)
        q, w = self.value.basis_matrix, self.value.weight
        x = self.basis_rates[:, :, :1] * q[:, 1] + q[:, :1] * transpose(self.basis_rates[:, :, 1:])
        rates = self.weight_rates[:, None, None] * value.coefficients_matrix + w * (x - transpose(x))
        return BivectorTangent(value, rates)

    # -------------------------------------------------------------------- products

    def ga_op(self, other) -> "SubspaceTangent":
        """The outer product with a blade or a vector."""
        o = self._vector(other).to_subspace() if isinstance(other, (VectorTangent, np.ndarray)) else self._lift(other)
        ka, kb = self.subspace_dimensions, o.subspace_dimensions
        value = self.value.ga_op(o.value)
        rho = self.weight_rates + o.weight_rates
        if ka == 0 or kb == 0:
            return SubspaceTangent(value, rho, o.basis_rates if ka == 0 else self.basis_rates)
        if ka + kb > self.space.dimensions:
            return self._constant(value)
        a = np.hstack([self.value.basis_matrix, o.value.basis_matrix])
        return self._from_frame(value, self.value.weight * o.value.weight, a,
                                np.concatenate([self.basis_rates, o.basis_rates], axis=2), rho)

    outer_product = __xor__ = ga_op

    def _cross(self, o) -> tuple[np.ndarray, np.ndarray]:
        """``K = Q_AᵀMQ_B`` and its rates."""
        m = _metric(self.space)
        qa, qb = self.value.basis_matrix, o.value.basis_matrix
        mb = m @ qb
        return qa.T @ mb, transpose(self.basis_rates) @ mb + qa.T @ (m @ o.basis_rates)

    def left_contraction(self, other) -> "SubspaceTangent":
        """``A ⌋ B``."""
        o = self._lift(other)
        ka, kb = self.subspace_dimensions, o.subspace_dimensions
        value = self.value.left_contraction(o.value)
        rho = self.weight_rates + o.weight_rates
        if ka > kb:
            return self._constant(value)
        if ka == 0:
            return SubspaceTangent(value, rho, o.basis_rates)
        if ka == kb:
            return self.scalar(self.space, self.inner_product(o))
        self._require(value, kb - ka)
        k, dk = self._cross(o)
        inverse = np.linalg.pinv(k)
        qb = o.value.basis_matrix
        y = qb.T @ value.basis_matrix
        n = o.basis_rates @ y - qb @ (inverse @ (dk @ y))
        return SubspaceTangent(value, rho + trace_of_product(inverse, dk), n)

    def right_contraction(self, other) -> "SubspaceTangent":
        """``A ⌊ B``."""
        o = self._lift(other)
        ka, kb = self.subspace_dimensions, o.subspace_dimensions
        value = self.value.right_contraction(o.value)
        rho = self.weight_rates + o.weight_rates
        if ka < kb:
            return self._constant(value)
        if kb == 0:
            return SubspaceTangent(value, rho, self.basis_rates)
        if ka == kb:
            return self.scalar(self.space, self.inner_product(o))
        self._require(value, ka - kb)
        k, dk = self._cross(o)
        inverse = np.linalg.pinv(k)
        qa = self.value.basis_matrix
        y = qa.T @ value.basis_matrix
        n = self.basis_rates @ y - qa @ (inverse.T @ (transpose(dk) @ y))
        return SubspaceTangent(value, rho + trace_of_product(inverse, dk), n)

    @staticmethod
    def _require(value, k: int) -> None:
        if value.subspace_dimensions != k or value.weight == 0.0:
            raise ValueError("the result is the zero blade, where the direction of the subspace has no derivative")

    def symmetric_inner_product(self, other) -> "SubspaceTangent":
        o = self._lift(other)
        return self.left_contraction(o) if self.subspace_dimensions <= o.subspace_dimensions else self.right_contraction(o)

    ga_lcp, ga_rcp, ga_fdp = left_contraction, right_contraction, symmetric_inner_product

    def _vector_contraction(self, v, right: bool) -> "SubspaceTangent":
        x = self._vector(v)
        k = self.subspace_dimensions
        if k == 0:
            return self._constant(self.space.scalar_zero())
        blade = x.to_subspace()
        r = self.right_contraction(blade) if right else blade.left_contraction(self)
        method = self.value.vector_right_contraction if right else self.value.vector_left_contraction
        return r._rebase(method(x.value))

    def vector_left_contraction(self, v) -> "SubspaceTangent":
        """``v ⌋ A``."""
        return self._vector_contraction(v, False)

    def vector_right_contraction(self, v) -> "SubspaceTangent":
        """``A ⌊ v``."""
        return self._vector_contraction(v, True)

    # ------------------------------------------------------------------------ duals

    def _hodge(self, value, q=None, n=None, rho=None) -> "SubspaceTangent":
        """The Euclidean complement of the blade with basis q and basis rates n."""
        q = self.value.basis_matrix if q is None else q
        n = self.basis_rates if n is None else n
        v = value.basis_matrix
        return SubspaceTangent(value, self.weight_rates if rho is None else rho, -q @ (transpose(n) @ v))

    def _metric_image(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Basis, basis rates and relative weight rates of the image under the metric matrix."""
        if getattr(self.space, "is_euclidean", True) or self.subspace_dimensions == 0:
            return self.value.basis_matrix, self.basis_rates, self.weight_rates
        m = _metric(self.space)
        a = m @ self.value.basis_matrix
        image = self.space.subspace(a, self.value.weight, False)
        t = self._from_frame(image, self.value.weight, a, m @ self.basis_rates, self.weight_rates)
        return image.basis_matrix, t.basis_rates, t.weight_rates

    def ga_undual(self, scaling_factor=1.0) -> "SubspaceTangent":
        return self._hodge(self.value.ga_undual(), *self._metric_image()).times(scaling_factor)

    def ga_dual(self, scaling_factor=1.0) -> "SubspaceTangent":
        return self._hodge(self.value.ga_dual(), *self._metric_image()).times(scaling_factor)

    def hodge_dual(self, scaling_factor=1.0) -> "SubspaceTangent":
        return self._hodge(self.value.hodge_dual()).times(scaling_factor)

    def hodge_undual(self, scaling_factor=1.0) -> "SubspaceTangent":
        return self._hodge(self.value.hodge_undual()).times(scaling_factor)

    def complement(self, new_scale=1.0) -> "SubspaceTangent":
        """The metric complement with a given weight."""
        q, n, _ = self._metric_image()
        return self._hodge(self.value.complement(), q, n, np.zeros(self.count)).times(new_scale)

    # ------------------------------------------------------------------------- maps

    def map_using(self, matrix) -> "SubspaceTangent":
        """The image under a constant matrix or under a similitude."""
        if isinstance(matrix, SimilitudeTangent):
            return matrix.map_subspace(self)
        a = U.as_matrix(matrix)
        value = self.value.map_using(a)
        return self._from_frame(value, self.value.weight, a @ self.value.basis_matrix, a @ self.basis_rates,
                                self.weight_rates)

    # ------------------------------------------------------------------ projections

    def _project_columns(self, x: np.ndarray, dx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The metric projection of the columns of x and its rates."""
        n, k = self.value.basis_matrix.shape
        if k == 0:
            return np.zeros_like(x), np.zeros_like(dx)
        if k == n:
            return x, dx
        q, dq = self.value.basis_matrix, self.basis_rates
        if getattr(self.space, "is_euclidean", True):
            c = q.T @ x
            y = q @ c
            return y, dq @ c + q @ (transpose(dq) @ (x - y) + q.T @ dx)
        m = _metric(self.space)
        mq = m @ q
        half = mq.T @ dq
        dg = half + transpose(half)
        g = q.T @ mq
        scale = max(float(np.max(np.abs(m))), float(np.max(np.abs(g))))
        inverse, dinverse, null = _pinv_rates(0.5 * (g + g.T), dg, self.value.tolerances.rank * scale)
        c = inverse @ (mq.T @ x)
        y = q @ c
        if null.shape[1]:
            self._check_null_part(m, mq, dg, null)
            mx = mq.T @ x
            dmx = transpose(dq) @ (m @ x) + mq.T @ dx
            return y, dq @ c + q @ (dinverse @ mx + inverse @ dmx)
        # With an orthonormal basis W of the image M·Q the projection is Q (WᵀQ)⁻¹ Wᵀ. The condition number of WᵀQ is smaller
        # than that of the Gram matrix QᵀMQ.
        w, dw, _ = self._metric_image()
        cross = np.linalg.inv(w.T @ q)
        c = cross @ (w.T @ x)
        y = q @ c
        return y, dq @ c + q @ (cross @ (transpose(dw) @ (x - y) + w.T @ (dx - dq @ c)))

    def _check_null_part(self, m, mq, dg, null) -> None:
        moved = m @ self.basis_rates @ null
        rest = moved - mq @ (np.linalg.pinv(mq, rcond=1e-12) @ moved)
        inner = null.T @ dg @ null
        size = float(np.max(np.abs(m))) * float(np.max(np.abs(self.basis_rates), initial=0.0))
        if max(float(np.max(np.abs(rest))), float(np.max(np.abs(inner)))) > _COMPATIBILITY * size:
            raise ValueError("the projection onto a null blade has no derivative in a direction that leaves the null "
                             "blades")

    def project_vector(self, vector) -> VectorTangent:
        x = self._vector(vector)
        _, dy = self._project_columns(x.value[:, None], x.rates[:, :, None])
        return VectorTangent(self.space, self.value.project_vector(x.value), dy[:, :, 0])

    def reject_vector(self, vector) -> VectorTangent:
        x = self._vector(vector)
        return x - self.project_vector(x)

    def reflect_vector(self, vector) -> VectorTangent:
        x = self._vector(vector)
        return 2.0 * self.project_vector(x) - x

    def _map_basis(self, other, value, inside: float, outside: float) -> "SubspaceTangent":
        """The image of a blade under ``inside·P + outside·1``."""
        o = self._lift(other)
        q = o.value.basis_matrix
        y, dy = self._project_columns(q, o.basis_rates)
        return self._from_frame(value, o.value.weight, inside * y + outside * q,
                                inside * dy + outside * o.basis_rates, o.weight_rates)

    def project_subspace(self, projected) -> "SubspaceTangent":
        """The projection of another blade onto this one."""
        o = self._lift(projected)
        return self._map_basis(o, self.value.project_subspace(o.value), 1.0, 0.0)

    def reject_subspace(self, rejected) -> "SubspaceTangent":
        """The rejection of another blade from this one."""
        o = self._lift(rejected)
        return self._map_basis(o, self.value.reject_subspace(o.value), -1.0, 1.0)

    def reflect_subspace(self, reflected) -> "SubspaceTangent":
        """The reflection of another blade in this one."""
        o = self._lift(reflected)
        return self._map_basis(o, self.value.reflect_subspace(o.value), 2.0, -1.0)

    def reflect_in_subspace(self, mirror) -> "SubspaceTangent":
        return self._lift(mirror).reflect_subspace(self)

    def _signed_reflection(self, mirror, grade: int) -> "SubspaceTangent":
        r = self.reflect_in_subspace(mirror)
        return -r if grade % 2 else r

    def opns_reflect_in_opns_subspace(self, mirror) -> "SubspaceTangent":
        return self.reflect_in_subspace(mirror)

    def opns_reflect_in_ipns_subspace(self, mirror) -> "SubspaceTangent":
        return self._signed_reflection(mirror, self.subspace_dimensions)

    def ipns_reflect_in_opns_subspace(self, mirror) -> "SubspaceTangent":
        return self._signed_reflection(mirror, mirror.subspace_dimensions + self.space.dimensions)

    def ipns_reflect_in_ipns_subspace(self, mirror) -> "SubspaceTangent":
        return self._signed_reflection(mirror, mirror.subspace_dimensions + self.subspace_dimensions)

    def _subtract_normal(self, normal, factor: float, value) -> "SubspaceTangent":
        v = self._vector(normal)
        size = float(np.linalg.norm(v.value))
        x, dx = v.value / size, v.rates / size
        m = _metric(self.space)
        q, dq = self.value.basis_matrix, self.basis_rates
        mx = m @ x
        square = float(x @ mx)
        c = (mx @ q) / square
        dc = (dx @ m @ q + mx @ dq - 2.0 * (dx @ mx)[:, None] * c) / square
        a = q - factor * np.outer(x, c)
        da = dq - factor * (dx[:, :, None] * c + x[:, None] * dc[:, None, :])
        return self._from_frame(value, self.value.weight, a, da, self.weight_rates)

    def reflect_in_hyper_plane(self, normal) -> "SubspaceTangent":
        """The reflection in the hyperplane with a given normal. The library raises for a null normal."""
        return self._subtract_normal(normal, 2.0, self.value.reflect_in_hyper_plane(self._vector(normal).value))

    def project_on_hyper_plane(self, normal) -> "SubspaceTangent":
        return self._subtract_normal(normal, 1.0, self.value.project_on_hyper_plane(self._vector(normal).value))

    # --------------------------------------------------------------------- addition

    def add_subspace(self, other) -> "SubspaceTangent":
        """The sum of two blades of the same grade.

        The sum of two blades is a blade for the grades 0, 1, n-1 and n. For the other grades both blades must have
        the same span, and must keep it.
        """
        return self._add(other, 1.0)

    def subtract_subspace(self, other) -> "SubspaceTangent":
        return self._add(other, -1.0)

    def __add__(self, other):
        return self._add(other, 1.0)

    def __sub__(self, other):
        return self._add(other, -1.0)

    __radd__ = __add__

    def __rsub__(self, other):
        return self._lift(other)._add(self, -1.0)

    def __rxor__(self, other):
        return self._lift(other).ga_op(self)

    def _add(self, other, sign: float) -> "SubspaceTangent":
        o = self._lift(other)
        value = self.value.add_subspace(o.value) if sign > 0 else self.value.subtract_subspace(o.value)
        if self.value.weight == 0.0:
            return o if sign > 0 else -o
        if o.value.weight == 0.0:
            return self
        k, n = self.subspace_dimensions, self.space.dimensions
        self._require(value, k)
        if k == 1:
            return self._from_vector(value, self.to_vector() + sign * o.to_vector())
        if k == n - 1 and k > 1:
            a, b = self.hodge_dual().to_vector(), o.hodge_dual().to_vector()
            line = (a + sign * b).to_subspace()
            return line._hodge(value)
        qc = value.basis_matrix
        if k and k < n:
            gap = float(np.max(np.abs(self.basis_rates @ (self.value.basis_matrix.T @ qc)
                                      - o.basis_rates @ (o.value.basis_matrix.T @ qc)), initial=0.0))
            size = max(float(np.max(np.abs(t.basis_rates), initial=0.0)) for t in (self, o))
            if gap > _COMPATIBILITY * size:
                raise ValueError("the sum does not stay a blade, because the two spans move apart")
        parts = []
        for t, s in ((self, 1.0), (o, sign)):
            weight = s * t.value.weight * (np.sign(np.linalg.det(qc.T @ t.value.basis_matrix)) if k else 1.0)
            parts.append(weight * t.weight_rates)
        n_c = self.basis_rates @ (self.value.basis_matrix.T @ qc)
        return SubspaceTangent(value, (parts[0] + parts[1]) / value.weight, n_c)

    def _from_vector(self, value, v: VectorTangent) -> "SubspaceTangent":
        return self._from_frame(value, 1.0, v.value[:, None], v.rates[:, :, None], np.zeros(self.count))

    # -------------------------------------------------------------- join and meet

    def _span_rates(self, q: np.ndarray, parts) -> np.ndarray:
        """The rates of an orthonormal basis q of the span of several subspaces with given bases and rates."""
        f = np.hstack([q.T @ b for b, _ in parts])
        d = np.concatenate([db for _, db in parts], axis=2)
        d = d - q @ (q.T @ d)
        n = d @ np.linalg.pinv(f)
        size = max(float(np.max(np.abs(db), initial=0.0)) for _, db in parts)
        if float(np.max(np.abs(n @ f - d), initial=0.0)) > _COMPATIBILITY * size:
            raise ValueError("the dimension of the join or the meet changes in this direction, so it has no derivative")
        return n

    def join(self, other) -> "SubspaceTangent":
        """The span of two subspaces, with weight 1. Its dimension must stay the same along the directions."""
        o = self._lift(other)
        value = self.value.join(o.value)
        zero = np.zeros(self.count)
        if self.subspace_dimensions == 0 or o.subspace_dimensions == 0:
            return SubspaceTangent(value, zero, self.basis_rates if o.subspace_dimensions == 0 else o.basis_rates)
        n = self._span_rates(value.basis_matrix, [(t.value.basis_matrix, t.basis_rates) for t in (self, o)])
        return SubspaceTangent(value, zero, n)

    union = join

    def meet(self, other) -> "SubspaceTangent":
        """The intersection of two subspaces, with weight 1. Its dimension must stay the same along the directions."""
        o = self._lift(other)
        value = self.value.meet(o.value)
        if value.subspace_dimensions == 0:
            return self._constant(value)
        # The complement of the meet is the join of the complements.
        q = value.basis_matrix
        v = _complement(q)
        parts = []
        for t in (self, o):
            b = t.value.basis_matrix
            c = _complement(b)
            parts.append((c, -b @ (transpose(t.basis_rates) @ c)))
        if v.shape[1] == 0:
            return self._constant(value)
        dv = self._span_rates(v, parts)
        return SubspaceTangent(value, np.zeros(self.count), -v @ (transpose(dv) @ q))

    intersection = meet

    # --------------------------------------------------------------------- angles

    def get_principal_angles(self, other) -> list[ScalarJet]:
        """The metric principal angles, in the order of the library method.

        A single angle has a derivative only where it is different from the others, from zero and from a right angle.
        Zero angles that every pair of subspaces of these dimensions has keep the rate zero.
        """
        o = self._lift(other)
        values = self.value.get_principal_angles(o.value)
        if self.subspace_dimensions == 0 or o.subspace_dimensions == 0:
            return [ScalarJet.from_rates(v, np.zeros(self.count)) for v in values]
        space = self.space
        a, b = self._euclidean_pair(o)
        qa, qb = a.value.basis_matrix, b.value.basis_matrix
        na, nb = a.basis_rates, b.basis_rates
        u, s, vt = np.linalg.svd(qa.T @ qb)
        count = len(values)
        fixed = max(0, self.subspace_dimensions + o.subspace_dimensions - space.dimensions)
        descending = count > 1 and values[0] > values[-1]
        out = []
        for i in range(count):  # from the smallest angle to the largest
            value = values[count - 1 - i] if descending else values[i]
            if i < fixed:
                out.append(ScalarJet.from_rates(value, np.zeros(self.count)))
                continue
            c = float(s[i])
            p, q = qa @ u[:, i], qb @ vt[i]
            e, f = q - qa @ (qa.T @ q), p - qb @ (qb.T @ p)
            sine = float(np.linalg.norm(e))
            neighbours = [values[count - 1 - j] if descending else values[j] for j in (i - 1, i + 1) if 0 <= j < count]
            if sine <= 1e-10 or c <= 1e-10 or any(abs(value - w) <= 1e-10 for w in neighbours):
                raise ValueError("a principal angle has no derivative at zero, at a right angle, or where two angles "
                                 "coincide")
            rate = -((na @ u[:, i]) @ e / sine + (nb @ vt[i]) @ f / float(np.linalg.norm(f)))
            out.append(ScalarJet.from_rates(value, rate))
        return out[::-1] if descending else out

    def _euclidean_pair(self, other) -> tuple["SubspaceTangent", "SubspaceTangent"]:
        """Both blades in coordinates with the metric 1 or -1."""
        space = self.space
        if getattr(space, "is_euclidean", True):
            return self, other
        sign = 1.0 if space.is_positive_definite else -1.0 if space.is_negative_definite else 0.0
        if sign == 0.0:
            raise ValueError("the derivatives of principal angles are available for definite metrics only")
        factor = np.linalg.cholesky(sign * _metric(space)).T
        return self._euclidean_image(factor), other._euclidean_image(factor)

    # ------------------------------------------------------------------ geodesics

    def get_geodesic_distance(self, other) -> ScalarJet:
        """The root of the mean square of the principal angles. Equal angles and zero angles cause no problem.

        ``ValueError`` is raised where the distance is zero or an angle is a right angle.
        """
        o = self._lift(other)
        value = self.value.get_geodesic_distance(o.value)
        if self.subspace_dimensions == 0 or o.subspace_dimensions == 0:
            return ScalarJet.from_rates(value, np.zeros(self.count))
        return ScalarJet.from_rates(value, distance_rates(*self._euclidean_pair(o), value))

    def slerp(self, target, t) -> "SubspaceTangent":
        """The interpolation of the library method. The number t can have rates as well."""
        o = self._lift(target)
        v, dt = _scalar(t, self.count)
        value = self.value.slerp(o.value, v)
        if not 0.0 <= v <= 1.0:  # the library method returns one of the ends
            end = self if v < 0.0 else o
            return end._rebase(value) if end.subspace_dimensions else end
        return SubspaceTangent(value, *slerp_rates(self, o, v, dt, value))

    def get_karcher_mean(self, subspaces: Sequence, max_iterations: int = 100) -> "SubspaceTangent":
        """The mean of several blades, as the library method. The blades can be tangents or constants."""
        blades = [self._lift(b) for b in subspaces]
        value = self.value.get_karcher_mean([b.value for b in blades], max_iterations)
        return SubspaceTangent(value, *karcher_mean_rates(blades, value))

    def _euclidean_image(self, factor: np.ndarray) -> "SubspaceTangent":
        """The blade in the coordinates ``factor · x``, where the metric is Euclidean."""
        a = factor @ self.value.basis_matrix
        value = self.space.subspace(a, 1.0, False)
        return self._from_frame(value, 1.0, a, factor @ self.basis_rates, np.zeros(self.count))

    def __repr__(self) -> str:
        return f"SubspaceTangent({self.value!r}, directions={self.count})"


def _complement(q: np.ndarray) -> np.ndarray:
    return np.linalg.qr(q, mode="complete")[0][:, q.shape[1]:]


# --------------------------------------------------------------------------------------------------- similitudes


class SimilitudeTangent(_Tangent):
    """A similitude ``S = s·R`` and its rates: ``S' = (σ + W M) S``.

    ``scale_rates`` has the relative rates σ, one for each direction, and ``bivector_rates`` the skew-symmetric
    matrices W. :class:`QuadraticSimilitudeRate` describes both.
    """

    __slots__ = ("value", "scale_rates", "bivector_rates")

    def __init__(self, value, scale_rates, bivector_rates) -> None:
        self.value = value
        self.scale_rates = np.asarray(scale_rates, dtype=np.float64).reshape(-1)
        w = np.asarray(bivector_rates, dtype=np.float64)
        self.bivector_rates = skew_part(w[None] if w.ndim == 2 else w)
        n = value.space_dimensions
        if self.bivector_rates.shape != (self.scale_rates.shape[0], n, n):
            raise ValueError("each direction needs a number and a matrix of the size of the space")

    @classmethod
    def from_rates(cls, value, rates: Sequence[QuadraticSimilitudeRate]) -> "SimilitudeTangent":
        """A similitude with its rates along several directions."""
        return cls(value, [r.relative_scale_rate for r in rates], np.array([r.bivector_rate for r in rates]))

    @classmethod
    def from_normals(cls, normals: Sequence, scaling_factor=1.0) -> "SimilitudeTangent":
        """The product of the reflections with the given normals. At least one must be a :class:`VectorTangent`."""
        lead = next((v for v in normals if isinstance(v, VectorTangent)), None)
        if lead is None:
            raise ValueError("at least one normal must be a VectorTangent")
        vs = [lead._lift(v) for v in normals]
        s, ds = _scalar(scaling_factor, lead.count)
        if s == 0.0:
            raise ValueError("a similitude needs a scaling factor other than zero")
        space = lead.space
        value = space.similitude(np.stack([v.value for v in vs], axis=1), s)
        m = _metric(space)
        n = space.dimensions
        w = np.zeros((lead.count, n, n))
        # The velocity of H·S is W_H + H W_S Hᵀ, so the last normal comes first. A skew W has mᵀWm = 0, and for
        # H = 1 - f x mᵀ this leaves H W Hᵀ = W + f (x aᵀ - a xᵀ) with a = W m. No term has f², which would lose digits
        # for a nearly null normal.
        for v in reversed(vs):
            # The scale is a power of two, so x has no rounding error. The method of the space keeps the square of a
            # nearly null vector accurate.
            size = math.ldexp(1.0, math.frexp(float(np.max(np.abs(v.value))))[1])
            x = v.value / size
            half = (v.rates / size - w @ (m @ x))[:, :, None] * (x * (2.0 / space.norm_squared(x)))
            w = w + half - transpose(half)
        return cls(value, ds / s, w)

    @property
    def space(self):
        return self.value.base_space

    @property
    def count(self) -> int:
        """The number of directions."""
        return self.scale_rates.shape[0]

    @property
    def scaling_factor(self) -> ScalarJet:
        return ScalarJet.from_rates(self.value.scaling_factor, self.value.scaling_factor * self.scale_rates)

    def derivative(self, k: int = 1) -> QuadraticSimilitudeRate:
        """The rate along direction k, counted from 1."""
        return QuadraticSimilitudeRate(self.value, self.scale_rates[k - 1], self.bivector_rates[k - 1])

    def _lift(self, x) -> "SimilitudeTangent":
        if isinstance(x, SimilitudeTangent):
            self._same_space(x)
            return x
        n = self.value.space_dimensions
        return SimilitudeTangent(x, np.zeros(self.count), np.zeros((self.count, n, n)))

    @property
    def _velocity(self) -> np.ndarray:
        """``σ + W M``."""
        n = self.value.space_dimensions
        return self.scale_rates[:, None, None] * np.eye(n) + self.bivector_rates @ _metric(self.space)

    # ----------------------------------------------------------------- group operations

    def compose(self, other) -> "SimilitudeTangent":
        """``S₁ S₂``, which applies S₂ first."""
        o = self._lift(other)
        r = self.value.get_isometry_matrix()
        return SimilitudeTangent(self.value.compose(o.value), self.scale_rates + o.scale_rates,
                                 self.bivector_rates + r @ o.bivector_rates @ r.T)

    __mul__ = compose

    def __rmul__(self, other):
        return self._lift(other).compose(self)

    def __truediv__(self, other):
        return self.compose(self._lift(other).get_inverse())

    def __rtruediv__(self, other):
        return self._lift(other).compose(self.get_inverse())

    def get_inverse(self) -> "SimilitudeTangent":
        value = self.value.get_inverse()
        r = value.get_isometry_matrix()
        return SimilitudeTangent(value, -self.scale_rates, -(r @ self.bivector_rates @ r.T))

    def with_scaling_factor(self, s) -> "SimilitudeTangent":
        v, d = _scalar(s, self.count)
        if v == 0.0:
            raise ValueError("a similitude needs a scaling factor other than zero")
        return SimilitudeTangent(self.value.with_scaling_factor(v), d / v, self.bivector_rates)

    def map_similitude(self, transformation) -> "SimilitudeTangent":
        """``S T S⁻¹``."""
        o = self._lift(transformation)
        value = self.value.map_similitude(o.value)
        r, r2 = self.value.get_isometry_matrix(), value.get_isometry_matrix()
        w = self.bivector_rates + r @ o.bivector_rates @ r.T - r2 @ self.bivector_rates @ r2.T
        return SimilitudeTangent(value, o.scale_rates, w)

    def get_logarithm_bivector(self) -> BivectorTangent:
        """The bivector B with ``exp(B) = R``, for a similitude in the image of the exponential.

        Raises ``ValueError`` at a half turn, where the logarithm jumps.
        """
        value = self.value.get_logarithm_bivector()
        generator = value.generator_matrix
        r = self.value.get_isometry_matrix()
        # In a dense metric the stored logarithm can have an error of some tens of eps. One Newton step removes it from
        # the rates. For a boost with a large R the residual has no accurate digits, so the step is left out.
        if not getattr(self.space, "is_euclidean", True) and np.max(np.sum(np.abs(r), axis=1)) < 10.0:
            generator = generator + logarithm_derivative(generator, r - sla.expm(generator))
        return BivectorTangent(value, logarithm_rates(generator, self.bivector_rates))

    # ---------------------------------------------------------------------------- maps

    def map_vector(self, vector) -> VectorTangent:
        x = vector if isinstance(vector, VectorTangent) else VectorTangent(
            self.space, vector, np.zeros((self.count, self.value.space_dimensions)))
        self._same_space(x)
        y = self.value.map_vector(x.value)
        return VectorTangent(self.space, y, self._velocity @ y + x.rates @ self.value.get_similarity_matrix().T)

    def map_subspace(self, subspace) -> SubspaceTangent:
        n = self.value.space_dimensions
        if not isinstance(subspace, SubspaceTangent):
            k = subspace.subspace_dimensions
            subspace = SubspaceTangent(subspace, np.zeros(self.count), np.zeros((self.count, n, k)))
        self._same_space(subspace)
        a = self.value.map_column_vectors(subspace.value.basis_matrix)
        da = self._velocity @ a + self.value.get_similarity_matrix() @ subspace.basis_rates
        return SubspaceTangent._from_frame(self.value.map_subspace(subspace.value), subspace.value.weight, a, da,
                                           subspace.weight_rates)

    def map_bivector(self, bivector) -> BivectorTangent:
        if not isinstance(bivector, BivectorTangent):
            bivector = BivectorTangent(bivector, np.zeros_like(self.bivector_rates))
        self._same_space(bivector)
        value = self.value.map_bivector(bivector.value)
        s = self.value.get_similarity_matrix()
        half = self._velocity @ value.coefficients_matrix
        return BivectorTangent(value, s @ bivector.rates @ s.T + half - transpose(half))

    def __repr__(self) -> str:
        return f"SimilitudeTangent({self.value!r}, directions={self.count})"


__all__ = ["BivectorTangent", "SimilitudeTangent", "SubspaceTangent", "VectorTangent"]
