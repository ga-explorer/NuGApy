"""Alternating forms ``ω(v_1, …, v_k)``."""

from __future__ import annotations

import math
import numbers
from itertools import combinations
from typing import Mapping, Sequence

import numpy as np

from ..algebra.algebra import GeometricAlgebra, as_algebra
from ..algebra.multivector import Multivector
from ..calculus.multivector_jet import MultivectorJet, outermorphism
from .bilinear import BilinearForm


class AlternatingForm:
    """A number ``ω(v_1, …, v_k)`` that is linear in k vectors and changes its sign when two of them change places.

    A form of degree 1 is a linear form, and one of degree 0 is a number. The components are the values for the basis vectors,
    ``ω_ij… = ω(e_i, e_j, …)``. They are stored as the coefficients of a k-vector, but the values do not depend on a metric. So the forms
    work in every algebra, including the degenerate ones of PGA. Only the methods for vectors, inner products and the Hodge dual need
    the metric.
    """

    __slots__ = ("degree", "components")

    def __init__(self, components: Multivector, degree: int | None = None) -> None:
        """The form with the coefficients of a k-vector as its components. The degree is only necessary for the form 0."""
        grades = components.grades()
        if degree is None:
            degree = grades[0] if grades else 0
        if any(g != degree for g in grades):
            raise ValueError("the components of a form have one grade, its degree")
        n = components.algebra.dimension
        if degree < 0 or (n is not None and degree > n):
            raise ValueError("the degree is between 0 and the dimension")
        self.degree = degree
        """The number of vectors."""
        self.components = components
        """The values for the basis vectors, as the coefficients of a k-vector."""

    # ------------------------------------------------------------------------------------------------------ factories

    @classmethod
    def linear(cls, space, coefficients) -> "AlternatingForm":
        """The linear form ``v ↦ Σ c_i v^i``."""
        return cls(Multivector.vector(space, coefficients), 1)

    @classmethod
    def from_components(cls, space, degree: int, components: Mapping[tuple[int, ...], float]) -> "AlternatingForm":
        """The form with the given values ``ω(e_i, e_j, …)``. For each set of basis vectors give one order."""
        ga = as_algebra(space)
        total = ga.zero()
        for index, value in components.items():
            index = (index,) if isinstance(index, numbers.Integral) else tuple(index)
            if len(index) != degree or len(set(index)) != degree:
                raise ValueError(f"expected {degree} different basis vectors, got {index}")
            total = total + ga.blade_term(index, value)
        return cls(total, degree)

    @classmethod
    def coordinate(cls, space, *indices: int) -> "AlternatingForm":
        """``dx^i ∧ dx^j ∧ …``, which is 1 for the basis vectors ``e_i, e_j, …``."""
        return cls.from_components(space, len(indices), {tuple(indices): 1.0})

    @classmethod
    def volume(cls, space) -> "AlternatingForm":
        """The signed volume of n vectors in the metric."""
        ga = as_algebra(space)
        return cls(ga.pseudoscalar() * _volume_unit(ga), ga.dimension)

    @classmethod
    def from_multivector(cls, x: Multivector, degree: int | None = None) -> "AlternatingForm":
        """The form with the inner products as its values. A vector a gives ``v ↦ a·v``, and a blade ``a ∧ b ∧ …`` gives the determinant of
        the inner products, which is ``x̃ ∗ (v_1 ∧ … ∧ v_k)``."""
        return cls(lower(x), degree)

    @classmethod
    def from_bilinear(cls, form: BilinearForm) -> "AlternatingForm":
        """The skew part of a bilinear form."""
        return cls(as_algebra(form.space).bivector(0.5 * (form.matrix - form.matrix.T)), 2)

    # ---------------------------------------------------------------------------------------------- values and products

    @property
    def algebra(self) -> GeometricAlgebra:
        return self.components.algebra

    def __call__(self, *vectors) -> float:
        """``ω(v_1, …, v_k)`` for multivectors or coordinates of vectors. One argument can also be the k-vector ``v_1 ∧ … ∧ v_k``."""
        ga = self.algebra
        if len(vectors) == 1 and isinstance(vectors[0], (Multivector, MultivectorJet)):
            blade = vectors[0]
        elif len(vectors) == self.degree:
            blade = ga.scalar(1.0)
            for v in vectors:
                blade = blade ^ (v if isinstance(v, (Multivector, MultivectorJet)) else Multivector.vector(ga, v))
        else:
            raise ValueError(f"expected {self.degree} vectors")
        return evaluate(self.components, blade)

    def __getitem__(self, indices) -> float:
        """The component ``ω(e_i, e_j, …)``."""
        return self.components[indices]

    def wedge(self, other: "AlternatingForm") -> "AlternatingForm":
        """``α ∧ β``. For two linear forms ``(α ∧ β)(u, v) = α(u) β(v) − α(v) β(u)``."""
        k = self.degree + other.degree
        n = self.algebra.dimension
        return AlternatingForm(self.components.op(other.components), k if n is None else min(k, n))

    __xor__ = wedge

    def interior(self, vector) -> "AlternatingForm":
        """``ι_v ω``, the form ``(v_2, …, v_k) ↦ ω(v, v_2, …, v_k)``."""
        if self.degree == 0:
            raise ValueError("a form of degree 0 has no interior product")
        v = vector if isinstance(vector, Multivector) else Multivector.vector(self.algebra, vector)
        return AlternatingForm(v.elcp(self.components), self.degree - 1)

    def pullback(self, map, space=None) -> "AlternatingForm":
        """``(f*ω)(v_1, …) = ω(f(v_1), …)`` for a linear map f into the space of this form.

        ``map`` is an :class:`~nuga.outermorphisms.Outermorphism`, or a matrix with the algebra or space of its columns. The pullback uses the
        transpose of the matrix, not the adjoint, so it works in degenerate metrics."""
        if space is None:
            space = getattr(map, "input_space", None) or getattr(map, "space", None)
            if space is None:
                raise ValueError("a matrix needs the algebra or the space of its columns")
        a = np.asarray(getattr(map, "matrix", map), dtype=np.float64)
        ga = as_algebra(space)
        if a.shape != (self.algebra.dimension, ga.dimension):
            raise ValueError(f"expected a matrix of the shape {(self.algebra.dimension, ga.dimension)}")
        return AlternatingForm(outermorphism([ga.vector(row) for row in a], self.components), self.degree)

    # ------------------------------------------------------------------------------------------------------- arithmetic

    def _check(self, other: "AlternatingForm") -> Multivector:
        if other.degree != self.degree:
            raise ValueError("the forms have different degrees")
        return other.components

    def __add__(self, other):
        return AlternatingForm(self.components + self._check(other), self.degree) if isinstance(other, AlternatingForm) else NotImplemented

    def __sub__(self, other):
        return AlternatingForm(self.components - self._check(other), self.degree) if isinstance(other, AlternatingForm) else NotImplemented

    def __neg__(self):
        return AlternatingForm(-self.components, self.degree)

    def __mul__(self, factor):
        return AlternatingForm(self.components * float(factor), self.degree) if isinstance(factor, numbers.Real) else NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, factor):
        return AlternatingForm(self.components / float(factor), self.degree) if isinstance(factor, numbers.Real) else NotImplemented

    def isclose(self, other: "AlternatingForm", rtol: float = 1e-9, atol: float = 1e-12) -> bool:
        """Whether the components are equal within a tolerance."""
        return self.degree == other.degree and self.components.isclose(other.components, rtol, atol)

    # ----------------------------------------------------------------------------------------------------------- metric

    def to_multivector(self) -> Multivector:
        """The k-vector x with ``x̃ ∗ (v_1 ∧ … ∧ v_k) = ω(v_1, …, v_k)``. For a linear form it is the vector a with ``a·v = ω(v)``. A
        degenerate metric raises ``ValueError``."""
        return raise_indices(self.components)

    def to_bilinear(self, space) -> BilinearForm:
        """A form of degree 2 as a :class:`BilinearForm` of a space."""
        if self.degree != 2:
            raise ValueError("only a form of degree 2 is a bilinear form")
        return BilinearForm.from_matrix(space, self.components.to_skew_matrix(space.dimensions))

    def inner_product(self, other: "AlternatingForm") -> float:
        """``⟨α, β⟩``, the inner product of the k-vectors of both forms. For ``dx^i ∧ dx^j ∧ …`` in a Euclidean basis it is 1."""
        self._check(other)
        return evaluate(self.components, other.to_multivector())

    def hodge_dual(self) -> "AlternatingForm":
        """The form ``⋆ω`` of degree n − k with ``α ∧ ⋆ω = ⟨α, ω⟩ vol`` for every α of degree k."""
        return AlternatingForm(hodge(self.components), self.algebra.dimension - self.degree)

    def __repr__(self) -> str:
        return f"AlternatingForm(degree={self.degree}, {self.components!r})"


# ------------------------------------------------------------------- operations on components, which may carry derivatives


def evaluate(components, blade):
    """The sum of the products of equal components."""
    return blade.reverse().esp(components) if isinstance(blade, MultivectorJet) else components.reverse().esp(blade)


def _volume_unit(ga: GeometricAlgebra) -> float:
    return math.sqrt(abs(float(np.linalg.det(np.asarray(ga.metric_matrix())))))


def _metric_rows(ga: GeometricAlgebra, inverse: bool) -> list[Multivector]:
    m = np.asarray(ga.metric_matrix(), dtype=np.float64)
    if inverse:
        s = np.linalg.svd(m, compute_uv=False)
        if not s[-1] > 1e-12 * s[0]:
            raise ValueError("this needs a metric that is not degenerate")
        m = np.linalg.inv(m)
        m = 0.5 * (m + m.T)
    return ga.vectors(m)


def lower(x):
    """The components of the form of a multivector."""
    return outermorphism(_metric_rows(x.algebra, False), x)


def raise_indices(components):
    """The multivector of a form."""
    return outermorphism(_metric_rows(components.algebra, True), components)


def hodge(components):
    ga = components.algebra
    volume = ga.pseudoscalar() * _volume_unit(ga)
    x = raise_indices(components).reverse()
    return x.map(lambda c: c.elcp(volume)) if isinstance(x, MultivectorJet) else x.elcp(volume)


def basis_forms(space, degree: int) -> "Sequence[AlternatingForm]":
    ga = as_algebra(space)
    return [AlternatingForm.coordinate(ga, *c) for c in combinations(range(ga.dimension), degree)]


__all__ = ["AlternatingForm"]
