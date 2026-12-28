"""Differential forms: an alternating form at every point of a flat space."""

from __future__ import annotations

import numbers
from typing import Callable, Mapping, Sequence

import numpy as np

from ..algebra.algebra import GeometricAlgebra, as_algebra
from ..algebra.multivector import Multivector
from ..calculus.integration import IntegralEstimate, IntegrationDomain, QuadratureRule
from ..calculus.multivector_jet import MultivectorJet, outermorphism
from ..calculus.operators import _as_multivector, _directional, _Evaluation
from ..calculus.scalar_jet import ScalarJet
from ..calculus.truncation import Truncation
from .alternating import AlternatingForm, _metric_rows, _volume_unit, evaluate, hodge, lower, raise_indices


class DifferentialForm:
    """An alternating form of a fixed degree at every point.

    The components are a function of the position vector that also works on multivectors with derivatives, as the functions of
    ``nuga.calculus`` do. So the exterior derivative is exact, and it can be applied again.

    The exterior derivative, the wedge product, the pullback and the integral do not need a metric. Only the codifferential, the
    Laplacian, the Hodge dual and the conversions from and to fields do. Forms have up to 2ⁿ components, so they are for small
    dimensions.
    """

    def __init__(self, space, degree: int, components: Callable) -> None:
        """``components(x)`` returns the components of the form at x as the coefficients of a k-vector, see :class:`AlternatingForm`, or a
        number for the degree 0."""
        self.algebra: GeometricAlgebra = as_algebra(space)
        if self.algebra.dimension is None:
            raise ValueError("differential forms need an algebra with a fixed dimension")
        if not 0 <= degree <= self.algebra.dimension:
            raise ValueError("the degree is between 0 and the dimension")
        self.degree = degree
        """The dimension of the curves, surfaces or solids that the form is for."""
        self._components = components

    # ------------------------------------------------------------------------------------------------------ factories

    @classmethod
    def function(cls, space, f: Callable) -> "DifferentialForm":
        """A function with real values as a form of degree 0."""
        return cls(space, 0, f)

    @classmethod
    def constant(cls, form: AlternatingForm) -> "DifferentialForm":
        """The same form at every point."""
        return cls(form.algebra, form.degree, lambda x: form.components)

    @classmethod
    def coordinate(cls, space, *indices: int) -> "DifferentialForm":
        """``dx^i ∧ dx^j ∧ …``."""
        return cls.constant(AlternatingForm.coordinate(space, *indices))

    @classmethod
    def from_components(cls, space, degree: int, components: "Mapping[tuple[int, ...], Callable | float]") -> "DifferentialForm":
        """``Σ f_ij…(x) dx^i ∧ dx^j ∧ …`` from the functions f. For ``y dx − x dy`` this is ``{0: lambda x: x[1], 1: lambda x: -x[0]}``."""
        ga = as_algebra(space)
        terms = [(AlternatingForm.from_components(ga, degree, {i: 1.0}).components, c) for i, c in components.items()]

        def f(x):
            total = ga.zero()
            for blade, c in terms:
                total = total + blade * (c(x) if callable(c) else float(c))
            return total

        return cls(ga, degree, f)

    @classmethod
    def from_field(cls, space, degree: int, field: Callable) -> "DifferentialForm":
        """The form of a field of k-vectors by the inner product. For a vector field F it is ``v ↦ F·v``, and its integral along a curve is
        the work of F."""
        return cls(space, degree, lambda x: lower(_as_multivector(x.algebra, field(x))))

    @classmethod
    def flux(cls, space, field: Callable) -> "DifferentialForm":
        """The form of degree n − 1 whose integral over a hypersurface is the flux of a vector field. ``∫_∂V flux = ∫_V ∂·F vol``.

        A surface has the orientation of its normal N if N followed by its tangent vectors has the orientation of the space."""
        ga = as_algebra(space)
        volume = ga.pseudoscalar() * _volume_unit(ga)

        def f(x):
            v = field(x)
            return v.elcp(volume)

        return cls(ga, ga.dimension - 1, f)

    # -------------------------------------------------------------------------------------------------- values, algebra

    def components(self, x):
        """The components at x, a k-vector. The point may carry derivatives, and then the result does."""
        c = self._components(x)
        return _as_multivector(self.algebra, float(c) if isinstance(c, numbers.Real) else c)

    def __call__(self, x: Multivector) -> AlternatingForm:
        """The form at a point."""
        return AlternatingForm(self.components(x), self.degree)

    def _check(self, other: "DifferentialForm") -> "DifferentialForm":
        if other.algebra.dimension != self.algebra.dimension or other.degree != self.degree:
            raise ValueError("the forms have different degrees or dimensions")
        return other

    def _with(self, degree: int, components: Callable) -> "DifferentialForm":
        return DifferentialForm(self.algebra, degree, components)

    def __add__(self, other):
        if not isinstance(other, DifferentialForm):
            return NotImplemented
        self._check(other)
        return self._with(self.degree, lambda x: self.components(x) + other.components(x))

    def __sub__(self, other):
        return self + (-other) if isinstance(other, DifferentialForm) else NotImplemented

    def __neg__(self):
        return self._with(self.degree, lambda x: -self.components(x))

    def __mul__(self, factor):
        """The product with a number or with a function of the position that has real values."""
        if isinstance(factor, numbers.Real):
            return self._with(self.degree, lambda x: self.components(x) * float(factor))
        return self._with(self.degree, lambda x: self.components(x) * factor(x)) if callable(factor) else NotImplemented

    __rmul__ = __mul__

    def wedge(self, other: "DifferentialForm") -> "DifferentialForm":
        """``α ∧ β``."""
        k = self.degree + other.degree
        if k > self.algebra.dimension:
            return self._with(self.algebra.dimension, lambda x: self.algebra.zero())
        return self._with(k, lambda x: self.components(x) ^ other.components(x))

    __xor__ = wedge

    def interior(self, field: "Callable | Multivector") -> "DifferentialForm":
        """``ι_F ω`` for a vector field or a constant vector."""
        if self.degree == 0:
            raise ValueError("a form of degree 0 has no interior product")
        return self._with(self.degree - 1, lambda x: _elcp(field(x) if callable(field) else field, self.components(x)))

    # ------------------------------------------------------------------------------------------------------ derivatives

    def _rates(self, x) -> list:
        """The derivatives of the components by the coordinates."""
        return _directional(self.components, x, _units(self.algebra))

    def exterior_derivative(self) -> "DifferentialForm":
        """``dω``. By Stokes' theorem its integral over a domain is the integral of ω over the boundary. ``d(dω) = 0``."""
        n = self.algebra.dimension
        if self.degree == n:
            return self._with(n, lambda x: self.algebra.zero())

        def f(x):
            total = self.algebra.zero()
            for e, r in zip(_units(self.algebra), self._rates(x)):
                total = total + (e ^ r)
            return total

        return self._with(self.degree + 1, f)

    def codifferential(self) -> "DifferentialForm":
        """``δω``, of degree k − 1. For the form of a vector field F it is ``−∂·F``. It is the adjoint of d."""
        if self.degree == 0:
            return self._with(0, lambda x: 0.0)
        rows = _metric_rows(self.algebra, True)

        def f(x):
            total = self.algebra.zero()
            for up, r in zip(rows, self._rates(x)):
                total = total - _elcp(up, r)
            return total

        return self._with(self.degree - 1, f)

    def laplacian(self) -> "DifferentialForm":
        """``∂²ω = −(dδ + δd)ω``, the Laplacian of every component. It has the sign of the usual Laplacian of functions."""
        first = self.codifferential().exterior_derivative() if self.degree > 0 else None
        second = self.exterior_derivative().codifferential() if self.degree < self.algebra.dimension else None
        return -(first + second if first is not None and second is not None else first or second)

    def hodge_dual(self) -> "DifferentialForm":
        """``⋆ω``, see :meth:`AlternatingForm.hodge_dual`."""
        return self._with(self.algebra.dimension - self.degree, lambda x: hodge(self.components(x)))

    def to_field(self) -> Callable:
        """The field of k-vectors with ``from_field(field) = ω``."""
        return lambda x: raise_indices(self.components(x))

    def pullback(self, map: Callable, space) -> "DifferentialForm":
        """``f*ω`` along a map ``y ↦ f(y)`` from the given algebra or space, such as a change of coordinates. The integral of ``f*ω`` over a
        domain is the integral of ω over the image of the domain."""
        ga = as_algebra(space)
        n = self.algebra.dimension
        if self.degree > ga.dimension:
            raise ValueError("the pullback is zero, because the degree is larger than the dimension of the space of y")

        def f(y):
            units = _units(ga)
            r = _Evaluation(map, Truncation.directions(len(units)), [y], [dict(enumerate(units, 1))])
            columns = [r.derivative(j + 1) for j in range(len(units))]
            rows = []
            for i in range(n):
                row = ga.zero()
                for e, c in zip(units, columns):
                    row = row + e * c[i]
                rows.append(row)
            return outermorphism(rows, self.components(r.derivative(0)))

        return DifferentialForm(ga, self.degree, f)

    # -------------------------------------------------------------------------------------------------------- integrals

    def _integrand(self, domain: IntegrationDomain) -> Callable:
        if domain.dimension != self.degree or domain.algebra.dimension != self.algebra.dimension:
            raise ValueError(f"a form of degree {self.degree} needs a domain with {self.degree} dimensions in the same space")
        return lambda x, blade: evaluate(self.components(x), blade)

    def integrate(self, domain: IntegrationDomain, *, order=8) -> float:
        """``∫ ω`` over an oriented domain with the dimension of the degree."""
        return float(domain.integrate_directed(self._integrand(domain), order=order))

    def integrate_adaptive(self, domain: IntegrationDomain, **options) -> IntegralEstimate:
        """The integral with an error estimate. The options are those of :meth:`IntegrationDomain.integrate_adaptive`."""
        return domain.integrate_directed_adaptive(self._integrand(domain), **options)

    def is_closed(self, points: Sequence[Multivector], tolerance: float = 1e-10) -> bool:
        """Whether ``dω`` is zero at the given points, relative to the size of ω and its derivatives. This is a test at these points and
        not a proof."""
        for x in points:
            rates = self._rates(x)
            total = self.algebra.zero()
            for e, r in zip(_units(self.algebra), rates):
                total = total + (e ^ r)
            if total.enorm() > tolerance * (self.components(x).enorm() + sum(r.enorm() for r in rates)):
                return False
        return True

    def potential(self, center: Multivector | None = None, *, order: int = 16) -> "DifferentialForm":
        """A form α with ``dα = ω`` for a closed form ω, by the formula of Poincaré. For the form of a conservative field it is the
        potential with the value 0 at the center.

        ω must be closed and smooth on all segments from the center to the points of interest. α is an integral over the segment with the
        given number of Gauss nodes, so it is exact if the components are polynomials with a degree up to ``2·order − k``."""
        if self.degree == 0:
            raise ValueError("a form of degree 0 has no potential")
        c = self.algebra.zero() if center is None else center
        rule = QuadratureRule.gauss_legendre(order)
        k = self.degree

        def f(x):
            d = x - c
            total = self.algebra.zero()
            for (t,), w in zip(rule.nodes.tolist(), rule.weights.tolist()):
                total = total + _elcp(d, self.components(c + d * t)) * (w * t ** (k - 1))
            return total

        return self._with(k - 1, f)

    def __repr__(self) -> str:
        return f"DifferentialForm(degree={self.degree}, dimension={self.algebra.dimension})"


def _units(ga: GeometricAlgebra) -> list[Multivector]:
    return ga.vectors(np.eye(ga.dimension))


def _elcp(a, b):
    if isinstance(a, Multivector) and isinstance(b, MultivectorJet):
        return b.map(lambda c: a.elcp(c))
    return a.elcp(b)


__all__ = ["DifferentialForm"]
