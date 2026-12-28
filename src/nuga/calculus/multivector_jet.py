"""Multivectors that carry their derivatives."""

from __future__ import annotations

import math
import numbers
from typing import Callable, Sequence

import numpy as np

from ..algebra import basis as _b
from ..algebra.multivector import Multivector
from .scalar_jet import ScalarJet, common_truncation
from .truncation import Truncation

_EPS = float(np.finfo(np.float64).eps)


class MultivectorJet:
    """An immutable multivector with its derivatives, stored as the coefficients of a truncated series.

    A function written with the methods and operators of :class:`~nuga.algebra.Multivector` also accepts a jet, and then
    returns its value together with its exact derivatives. The products follow the product rule
    ``A∗∂(FG) = (A∗∂F)G + F(A∗∂G)``, with the order of the factors kept. Results that are numbers are
    :class:`ScalarJet` objects.

    The class is not called a dual multivector, because :meth:`dual` is the dual of geometric algebra.
    """

    __slots__ = ("truncation", "coefficients")
    __array_ufunc__ = None

    def __init__(self, truncation: Truncation, coefficients: Sequence[Multivector]) -> None:
        c = tuple(coefficients)
        if len(c) != truncation.size:
            raise ValueError(f"expected {truncation.size} coefficients, got {len(c)}")
        for x in c[1:]:
            c[0]._coerce(x)
        self.truncation = truncation
        self.coefficients = c

    # ------------------------------------------------------------------ factories

    @classmethod
    def constant(cls, truncation: Truncation, value: Multivector) -> "MultivectorJet":
        """A multivector whose derivatives are zero."""
        zero = value._new({})
        return cls(truncation, (value,) + (zero,) * (truncation.size - 1))

    @classmethod
    def variable(cls, value: Multivector, direction: Multivector, order: int = 1) -> "MultivectorJet":
        """``value + t·direction`` up to the given order in t."""
        zero = value._new({})
        return cls(Truncation.taylor(order), (value, direction, *(zero,) * (order - 1))[: order + 1])

    @classmethod
    def from_directions(cls, value: Multivector, directions: Sequence[Multivector]) -> "MultivectorJet":
        """``value + Σ t_i·directions[i]`` to first order."""
        directions = tuple(directions)
        return cls(Truncation.directions(len(directions)), (value, *directions))

    @classmethod
    def nested(cls, truncation: Truncation, values: Sequence, terms: "Sequence[dict]",
               outer: Truncation | None = None) -> "list[MultivectorJet]":
        """For each value the jet ``value + Σ t_k·terms[k]`` with the coefficients k of a truncation.

        The values and the terms may carry derivatives already. The results then have a :meth:`Truncation.product`, and
        :meth:`inner_derivative` gives the new derivatives as jets. ``outer`` is a truncation that the results must begin with."""
        for x in (*values, *(v for d in terms for v in d.values())):
            if isinstance(x, MultivectorJet):
                outer = x.truncation if outer is None else common_truncation(outer, x.truncation)
        t = truncation if outer is None else Truncation.product(outer, truncation)
        step = truncation.size
        jets = []
        for value, d in zip(values, terms):
            c = [(value.value if isinstance(value, MultivectorJet) else value)._new({})] * t.size
            for k, v in ((0, value), *d.items()):
                if isinstance(v, MultivectorJet):
                    c[k::step] = v._embedded(outer).coefficients
                else:
                    c[k] = v
            jets.append(cls(t, c))
        return jets

    @classmethod
    def from_scalar_jet(cls, algebra, x: ScalarJet) -> "MultivectorJet":
        """The jet of a number as a multivector of grade 0."""
        return cls(x.truncation, [algebra.scalar(c) for c in x.coefficients])

    # --------------------------------------------------------------------- access

    @property
    def value(self) -> Multivector:
        return self.coefficients[0]

    @property
    def algebra(self):
        return self.coefficients[0].algebra

    space = algebra

    def derivative(self, k: int = 1) -> Multivector:
        """Derivative number k: the k-th derivative of a Taylor jet, or the derivative along direction k."""
        factor = self.truncation.factors[k]
        return self.coefficients[k] if factor == 1.0 else self.coefficients[k] * factor

    def inner_derivative(self, k: int = 1) -> "MultivectorJet":
        """Derivative k of the inner series of a :meth:`Truncation.product`, as a series in the outer variables."""
        t = self.truncation
        factor, step = t.inner.factors[k], t.inner.size
        return MultivectorJet(t.outer, [c if factor == 1.0 else c * factor for c in self.coefficients[k::step]])

    @property
    def span_dimension(self) -> int:
        """The number of basis vectors that the value and the derivatives need."""
        return max(c.span_dimension for c in self.coefficients)

    def is_k_vector(self, grade: int | None = None) -> bool:
        """Whether the value and the derivatives have only this grade."""
        return all(c.is_k_vector(grade) for c in self.coefficients)

    def __getitem__(self, indices) -> ScalarJet:
        """The coefficient of one basis blade."""
        return ScalarJet(self.truncation, [c[indices] for c in self.coefficients])

    @property
    def scalar_part(self) -> ScalarJet:
        return ScalarJet(self.truncation, [c.scalar_part for c in self.coefficients])

    def _new(self, coefficients) -> "MultivectorJet":
        r = object.__new__(MultivectorJet)
        r.truncation, r.coefficients = self.truncation, tuple(coefficients)
        return r

    def _embedded(self, truncation: Truncation) -> "MultivectorJet":
        """The same multivector in a product that begins with its truncation. It does not depend on the other variables."""
        if truncation is self.truncation:
            return self
        stride = self.truncation.stride_in(truncation)
        if not stride:
            raise ValueError("the jets have different truncations")
        c = [self.value._new({})] * truncation.size
        c[::stride] = self.coefficients
        return MultivectorJet(truncation, c)

    def _common(self, other) -> "tuple[MultivectorJet, MultivectorJet] | None":
        """Both multivectors with the same truncation."""
        if isinstance(other, (MultivectorJet, ScalarJet)) and other.truncation is not self.truncation:
            a = self._embedded(common_truncation(self.truncation, other.truncation))
            return a, a._lift(other)
        o = self._lift(other)
        return None if o is None else (self, o)

    def _lift(self, other) -> "MultivectorJet | None":
        if isinstance(other, MultivectorJet):
            self.value._coerce(other.value)
            return other._embedded(self.truncation)
        if isinstance(other, ScalarJet):
            if other.truncation.stride_in(self.truncation) == 0:
                raise ValueError("the jets have different truncations")
            return self._new(self.value._new({0: c}) for c in other._embedded(self.truncation).coefficients)
        if isinstance(other, (Multivector, numbers.Real)):
            zero = self.value._new({})
            return self._new((self.value._coerce(other),) + (zero,) * (self.truncation.size - 1))
        return None

    def _required(self, other) -> "tuple[MultivectorJet, MultivectorJet]":
        p = self._common(other)
        if p is None:
            raise TypeError(f"cannot combine MultivectorJet with {type(other).__name__}")
        return p

    # ---------------------------------------------------------------- linear maps

    def map(self, linear: Callable[[Multivector], Multivector]) -> "MultivectorJet":
        """The image under a fixed **linear** map, such as a :class:`~nuga.algebra.LinearMap`. The map is applied to
        every coefficient, so the result is wrong for a function that is not linear."""
        return self._new(linear(c) for c in self.coefficients)

    def grade(self, k: int):
        return self.map(lambda x: x.grade(k))

    def even_part(self):
        return self.map(Multivector.even_part)

    def odd_part(self):
        return self.map(Multivector.odd_part)

    def reverse(self):
        return self.map(Multivector.reverse)

    def grade_involution(self):
        return self.map(Multivector.grade_involution)

    def clifford_conjugate(self):
        return self.map(Multivector.clifford_conjugate)

    def dual(self, n: int | None = None):
        return self.map(lambda x: x.dual(n))

    def undual(self, n: int | None = None):
        return self.map(lambda x: x.undual(n))

    def edual(self, n: int | None = None):
        return self.map(lambda x: x.edual(n))

    def eundual(self, n: int | None = None):
        return self.map(lambda x: x.eundual(n))

    # ------------------------------------------------------------------- products

    def bilinear(self, other, product: Callable[[Multivector, Multivector], Multivector]) -> "MultivectorJet":
        """Any product that is linear in both factors, by the product rule."""
        x, y = self._required(other)
        a, b = x.coefficients, y.coefficients
        out = []
        for pairs in x.truncation.pairs:
            terms: dict[int, float] = {}
            for i, j in pairs:
                if a[i]._terms and b[j]._terms:
                    for k, v in product(a[i], b[j])._terms.items():
                        terms[k] = terms.get(k, 0.0) + v
            out.append(self.value._new(terms))
        return x._new(out)

    def _scalar_bilinear(self, other, product: Callable[[Multivector, Multivector], float]) -> ScalarJet:
        x, y = self._required(other)
        a, b = x.coefficients, y.coefficients
        return ScalarJet(x.truncation, [math.fsum(product(a[i], b[j]) for i, j in pairs) for pairs in x.truncation.pairs])

    def gp(self, other):
        return self.bilinear(other, Multivector.gp)

    def op(self, other):
        return self.bilinear(other, Multivector.op)

    def lcp(self, other):
        return self.bilinear(other, Multivector.lcp)

    def rcp(self, other):
        return self.bilinear(other, Multivector.rcp)

    def fdp(self, other):
        return self.bilinear(other, Multivector.fdp)

    def hip(self, other):
        return self.bilinear(other, Multivector.hip)

    def cp(self, other):
        return self.bilinear(other, Multivector.cp)

    def acp(self, other):
        return self.bilinear(other, Multivector.acp)

    def sp(self, other) -> ScalarJet:
        return self._scalar_bilinear(other, Multivector.sp)

    def egp(self, other):
        return self.bilinear(other, Multivector.egp)

    def elcp(self, other):
        return self.bilinear(other, Multivector.elcp)

    def ercp(self, other):
        return self.bilinear(other, Multivector.ercp)

    def efdp(self, other):
        return self.bilinear(other, Multivector.efdp)

    def ehip(self, other):
        return self.bilinear(other, Multivector.ehip)

    def ecp(self, other):
        return self.bilinear(other, Multivector.ecp)

    def eacp(self, other):
        return self.bilinear(other, Multivector.eacp)

    def esp(self, other) -> ScalarJet:
        return self._scalar_bilinear(other, Multivector.esp)

    scalar_product = sp
    commutator = cp
    anti_commutator = acp

    # ---------------------------------------------------------------------- norms

    def norm_squared(self) -> ScalarJet:
        """``X ∗ ~X`` in the metric."""
        return self.sp(self.reverse())

    def norm(self) -> ScalarJet:
        """``sqrt(|X ∗ ~X|)``. It has no derivative at a null multivector, which raises ``ValueError``."""
        return abs(self.norm_squared()).sqrt()

    def enorm_squared(self) -> ScalarJet:
        """The sum of the squared coefficients."""
        return self.esp(self.reverse())

    def enorm(self) -> ScalarJet:
        """The Euclidean norm of the coefficients."""
        return self.enorm_squared().sqrt()

    def normalized(self):
        return self / self.norm()

    def enormalized(self):
        return self / self.enorm()

    # --------------------------------------------------------- inverses and powers

    def versor_inverse(self):
        """``~X / (X ∗ ~X)``. This is the inverse only while X stays a versor or a blade; use :meth:`inverse` if the
        derivatives point out of the set of versors."""
        return self.reverse() / self.norm_squared()

    def hermitian_inverse(self):
        return self.reverse() / self.enorm_squared()

    def inverse(self):
        """The inverse Y of any invertible multivector, with the derivatives from ``(XY)' = 0``."""
        x, y0 = self.coefficients, self.value.inverse()
        y = [y0]
        for pairs in self.truncation.pairs[1:]:
            total = self.value._new({})
            for i, j in pairs:
                if i and x[i]._terms:
                    total = total + x[i].gp(y[j])
            y.append(-y0.gp(total))
        return self._new(y)

    def __pow__(self, n: int):
        if not isinstance(n, numbers.Integral):
            return NotImplemented
        base = self if n >= 0 else self.inverse()
        n = abs(int(n))
        result = self._lift(1.0)
        while n:
            if n & 1:
                result = result.gp(base)
            n >>= 1
            if n:
                base = base.gp(base)
        return result

    # ------------------------------------------------------------------ functions

    def exp(self):
        """The exponential for the geometric product. Its derivatives are right for arguments that do not commute with
        their derivatives."""
        s = self.scalar_part
        x = self - s
        m = x.value.enorm()
        if not math.isfinite(m):
            raise ValueError("the exponential needs finite coefficients")
        halvings = max(0, math.ceil(math.log2(2.0 * m))) if m > 0.5 else 0
        r = (x * math.ldexp(1.0, -halvings))._power_series(0, 1, lambda n: 1.0 / n)
        for _ in range(halvings):
            r = r.gp(r)
        r = r * s.exp()
        return r._new((self.value.exp(),) + r.coefficients[1:])

    def _power_series(self, first: int, step: int, ratio: Callable[[int], float]):
        base = self if step == 1 else self.gp(self)
        power = self._lift(1.0) if first == 0 else self
        c, total = 1.0, power
        for n in range(1, 301):
            c *= ratio(n)
            power = base.gp(power)
            term = power * c
            total = total + term
            if all(t.enorm() <= 1e-3 * _EPS * s.enorm() for t, s in zip(term.coefficients, total.coefficients)):
                return total
        raise ArithmeticError("the power series did not converge")

    def sin(self):
        return self._power_series(1, 2, lambda n: -1.0 / (2 * n * (2 * n + 1)))

    def cos(self):
        return self._power_series(0, 2, lambda n: -1.0 / ((2 * n - 1) * 2 * n))

    def sinh(self):
        return self._power_series(1, 2, lambda n: 1.0 / (2 * n * (2 * n + 1)))

    def cosh(self):
        return self._power_series(0, 2, lambda n: 1.0 / ((2 * n - 1) * 2 * n))

    # ------------------------------------------------------------------ operators

    def __add__(self, other):
        p = self._common(other)
        return NotImplemented if p is None else p[0]._new(a + b for a, b in zip(p[0].coefficients, p[1].coefficients))

    __radd__ = __add__

    def __sub__(self, other):
        p = self._common(other)
        return NotImplemented if p is None else p[0]._new(a - b for a, b in zip(p[0].coefficients, p[1].coefficients))

    def __rsub__(self, other):
        o = self._lift(other)
        return NotImplemented if o is None else o - self

    def __neg__(self):
        return self._new(-a for a in self.coefficients)

    def __pos__(self):
        return self

    def __mul__(self, other):
        if isinstance(other, numbers.Real):
            return self._new(a * other for a in self.coefficients)
        p = self._common(other)
        return NotImplemented if p is None else p[0].gp(p[1])

    def __rmul__(self, other):
        if isinstance(other, numbers.Real):
            return self * other
        o = self._lift(other)
        return NotImplemented if o is None else o.gp(self)

    def __truediv__(self, other):
        if isinstance(other, numbers.Real):
            return self._new(a / other for a in self.coefficients)
        if isinstance(other, ScalarJet):
            p = self.gp(1.0 / other)
            return p._new((self.value / other.value,) + p.coefficients[1:])
        return NotImplemented

    def __xor__(self, other):
        p = self._common(other)
        return NotImplemented if p is None else p[0].op(p[1])

    def __rxor__(self, other):
        o = self._lift(other)
        return NotImplemented if o is None else o.op(self)

    def __or__(self, other):
        """``|`` is the left contraction."""
        p = self._common(other)
        return NotImplemented if p is None else p[0].lcp(p[1])

    def __ror__(self, other):
        o = self._lift(other)
        return NotImplemented if o is None else o.lcp(self)

    def __invert__(self):
        return self.reverse()

    def __repr__(self) -> str:
        return f"MultivectorJet({self.truncation!r}, {', '.join(map(repr, self.coefficients))})"


def versor_map(versor, x):
    """``V X̂ V⁻¹`` (``V X V⁻¹`` for an even V), where the versor, the multivector or both may be jets."""
    value = versor.value if isinstance(versor, MultivectorJet) else versor
    if not (value.is_even() or value.is_odd()):
        raise ValueError("a versor is even or odd")
    if value.is_odd():
        x = x.grade_involution()
    if isinstance(x, MultivectorJet) and not isinstance(versor, MultivectorJet):
        inverse = versor.versor_inverse()
        return x.map(lambda c: versor.gp(c).gp(inverse))
    return versor * x * versor.versor_inverse()


def outermorphism(images: Sequence, x):
    """The outermorphism that maps the basis vector i to ``images[i]``, applied to x. The images, x or both may be jets,
    so this differentiates with respect to the linear map as well. The images may belong to another algebra than x."""
    cache: dict[int, object] = {}

    def image(blade: int):
        if blade not in cache:
            top = 1 << (blade.bit_length() - 1)
            rest = blade ^ top
            v = images[blade.bit_length() - 1]
            cache[blade] = image(rest) ^ v if rest else v
        return cache[blade]

    first = x.value if isinstance(x, MultivectorJet) else x
    parts = x.coefficients if isinstance(x, MultivectorJet) else (x,)
    blades = {b for c in parts for b in c._terms}
    if any(b.bit_length() > len(images) for b in blades):
        raise ValueError("x uses basis vectors without an image")
    total = (images[0].value if images and isinstance(images[0], MultivectorJet) else images[0] if images else first)._new({})
    for b in sorted(blades):
        c = x[_b.indices_of(b)]
        if not b and isinstance(c, ScalarJet):
            c = MultivectorJet.from_scalar_jet(total.algebra, c)
        total = total + (image(b) * c if b else c)
    return total


__all__ = ["MultivectorJet", "outermorphism", "versor_map"]
