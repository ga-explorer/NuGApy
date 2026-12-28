"""Real numbers that carry their derivatives."""

from __future__ import annotations

import math
import numbers
from typing import Callable, Sequence

from ..algebra.multivector import Multivector
from .truncation import Truncation


def _binomial(p: float, k: int) -> float:
    value = 1.0
    for i in range(k):
        value *= (p - i) / (i + 1)
    return value


def common_truncation(a: Truncation, b: Truncation) -> Truncation:
    """The larger of two truncations, which must begin with the smaller one."""
    if a is b or b.stride_in(a):
        return a
    if a.stride_in(b):
        return b
    raise ValueError("the jets have different truncations")


class ScalarJet:
    """An immutable number with its derivatives, stored as the coefficients of a truncated series.

    ``jet.value`` is the number and ``jet.derivative(k)`` its derivative k. The usual functions exist as methods and as
    functions of this module, and ``numpy.sin(jet)`` and similar calls work too. ``math.sin(jet)`` raises ``TypeError``,
    because it would drop the derivatives. Comparisons use the value only.
    """

    __slots__ = ("truncation", "coefficients")
    __array_ufunc__ = None

    def __init__(self, truncation: Truncation, coefficients: Sequence[float]) -> None:
        c = tuple(float(v) for v in coefficients)
        if len(c) != truncation.size:
            raise ValueError(f"expected {truncation.size} coefficients, got {len(c)}")
        self.truncation = truncation
        self.coefficients = c

    # ------------------------------------------------------------------ factories

    @classmethod
    def constant(cls, truncation: Truncation, value: float) -> "ScalarJet":
        """A number whose derivatives are zero."""
        return cls(truncation, (value,) + (0.0,) * (truncation.size - 1))

    @classmethod
    def variable(cls, value: float, rate: float = 1.0, order: int = 1) -> "ScalarJet":
        """``value + rate·t`` up to the given order in t."""
        return cls(Truncation.taylor(order), (value, rate, *(0.0,) * (order - 1))[: order + 1])

    @classmethod
    def from_rates(cls, value: float, rates: Sequence[float]) -> "ScalarJet":
        """A number with its first derivatives along several directions."""
        rates = tuple(rates)
        return cls(Truncation.directions(len(rates)), (value, *rates))

    # --------------------------------------------------------------------- access

    @property
    def value(self) -> float:
        return self.coefficients[0]

    def derivative(self, k: int = 1) -> float:
        """Derivative number k: the k-th derivative of a Taylor jet, or the derivative along direction k."""
        return self.coefficients[k] * self.truncation.factors[k]

    def inner_derivative(self, k: int = 1) -> "ScalarJet":
        """Derivative k of the inner series of a :meth:`Truncation.product`, as a series in the outer variables."""
        t = self.truncation
        factor, step = t.inner.factors[k], t.inner.size
        return ScalarJet(t.outer, [c * factor for c in self.coefficients[k::step]])

    def _new(self, coefficients) -> "ScalarJet":
        r = object.__new__(ScalarJet)
        r.truncation, r.coefficients = self.truncation, tuple(coefficients)
        return r

    def _embedded(self, truncation: Truncation) -> "ScalarJet":
        """The same number in a product that begins with its truncation. It does not depend on the other variables."""
        if truncation is self.truncation:
            return self
        c = [0.0] * truncation.size
        c[:: self.truncation.stride_in(truncation)] = self.coefficients
        return ScalarJet(truncation, c)

    def _common(self, other) -> "tuple[ScalarJet, ScalarJet] | None":
        """Both numbers with the same truncation."""
        if isinstance(other, ScalarJet) and other.truncation is not self.truncation:
            t = common_truncation(self.truncation, other.truncation)
            return self._embedded(t), other._embedded(t)
        o = self._lift(other)
        return None if o is None else (self, o)

    def _lift(self, other) -> "ScalarJet | None":
        if isinstance(other, ScalarJet):
            if other.truncation.stride_in(self.truncation) == 0:
                raise ValueError("the jets have different truncations")
            return other._embedded(self.truncation)
        if isinstance(other, numbers.Real):
            return self._new((float(other),) + (0.0,) * (self.truncation.size - 1))
        return None

    # ----------------------------------------------------------------- arithmetic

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
            s = float(other)
            return self._new(a * s for a in self.coefficients)
        if isinstance(other, Multivector):
            from .multivector_jet import MultivectorJet

            return MultivectorJet(self.truncation, [other * a for a in self.coefficients])
        p = self._common(other)
        if p is None:
            return NotImplemented
        a, b = p[0].coefficients, p[1].coefficients
        return p[0]._new(math.fsum(a[i] * b[j] for i, j in pairs) for pairs in p[0].truncation.pairs)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, numbers.Real):
            s = float(other)
            return self._new(a / s for a in self.coefficients)
        p = self._common(other)
        if p is None:
            return NotImplemented
        a, b = p[0].coefficients, p[1].coefficients
        q: list[float] = []
        for k, pairs in enumerate(p[0].truncation.pairs):
            q.append((a[k] - math.fsum(q[i] * b[j] for i, j in pairs if j)) / b[0])
        return p[0]._new(q)

    def __rtruediv__(self, other):
        o = self._lift(other)
        return NotImplemented if o is None else o / self

    def __pow__(self, p):
        if isinstance(p, ScalarJet):
            return (p * self.log()).exp()
        if not isinstance(p, numbers.Real):
            return NotImplemented
        p, x = float(p), self.value
        whole = p.is_integer()
        if x < 0.0 and not whole:
            raise ValueError("a negative number has no real power with a fractional exponent")

        def term(k: int) -> float:
            if whole and 0.0 <= p < k:
                return 0.0
            if x == 0.0 and p < k:
                raise ValueError(f"x^{p:g} has no derivative of order {k} at zero")
            return _binomial(p, k) * x ** (p - k)

        return self._compose([term(k) for k in range(self.truncation.order + 1)])

    def __rpow__(self, base):
        if not isinstance(base, numbers.Real):
            return NotImplemented
        return (self * math.log(base)).exp()

    def __abs__(self):
        if self.value == 0.0 and any(self.coefficients):
            raise ValueError("|x| has no derivative at zero")
        return -self if self.value < 0.0 else self

    # ---------------------------------------------------------------- comparisons

    @staticmethod
    def _value_of(other) -> float:
        return other.value if isinstance(other, ScalarJet) else other

    def __lt__(self, other):
        return self.value < self._value_of(other)

    def __le__(self, other):
        return self.value <= self._value_of(other)

    def __gt__(self, other):
        return self.value > self._value_of(other)

    def __ge__(self, other):
        return self.value >= self._value_of(other)

    # ------------------------------------------------------------------ functions

    def _compose(self, series: Sequence[float]) -> "ScalarJet":
        """``Σ series[k]·(x - value)^k``, the function whose Taylor coefficients at the value are given."""
        nilpotent = self._new((0.0,) + self.coefficients[1:])
        result = self._lift(series[-1])
        for c in reversed(series[:-1]):
            result = result * nilpotent + c
        return self._new((float(series[0]),) + result.coefficients[1:])

    def _by_integration(self, value: float, derivative: Callable[["ScalarJet"], "ScalarJet"]) -> "ScalarJet":
        """The function with the given value whose derivative is known as a function."""
        order = self.truncation.order
        if order == 0:
            return self._new((value,))
        d = derivative(ScalarJet.variable(self.value, 1.0, order - 1)).coefficients
        return self._compose([value] + [d[k - 1] / k for k in range(1, order + 1)])

    def _periodic(self, cycle: Sequence[float]) -> "ScalarJet":
        return self._compose([cycle[k % len(cycle)] / math.factorial(k) for k in range(self.truncation.order + 1)])

    def _riccati(self, value: float, sign: float) -> "ScalarJet":
        """The solution of ``y' = 1 + sign·y²``."""
        c = [value]
        for k in range(self.truncation.order):
            square = math.fsum(c[i] * c[k - i] for i in range(k + 1))
            c.append(((1.0 if k == 0 else 0.0) + sign * square) / (k + 1))
        return self._compose(c)

    def exp(self):
        return self._periodic([math.exp(self.value)])

    def log(self):
        return self._by_integration(math.log(self.value), lambda x: 1.0 / x)

    def sqrt(self):
        return self ** 0.5

    def sin(self):
        s, c = math.sin(self.value), math.cos(self.value)
        return self._periodic([s, c, -s, -c])

    def cos(self):
        s, c = math.sin(self.value), math.cos(self.value)
        return self._periodic([c, -s, -c, s])

    def tan(self):
        return self._riccati(math.tan(self.value), 1.0)

    def sinh(self):
        return self._periodic([math.sinh(self.value), math.cosh(self.value)])

    def cosh(self):
        return self._periodic([math.cosh(self.value), math.sinh(self.value)])

    def tanh(self):
        return self._riccati(math.tanh(self.value), -1.0)

    def arcsin(self):
        return self._by_integration(math.asin(self.value), lambda x: ((1.0 - x) * (1.0 + x)) ** -0.5)

    def arccos(self):
        return self._by_integration(math.acos(self.value), lambda x: -(((1.0 - x) * (1.0 + x)) ** -0.5))

    def arctan(self):
        return self._by_integration(math.atan(self.value), lambda x: 1.0 / (1.0 + x * x))

    def arcsinh(self):
        return self._by_integration(math.asinh(self.value), lambda x: (1.0 + x * x) ** -0.5)

    def arccosh(self):
        return self._by_integration(math.acosh(self.value), lambda x: ((x - 1.0) * (x + 1.0)) ** -0.5)

    def arctanh(self):
        return self._by_integration(math.atanh(self.value), lambda x: 1.0 / ((1.0 - x) * (1.0 + x)))

    def __repr__(self) -> str:
        return f"ScalarJet({', '.join(f'{c:g}' for c in self.coefficients)})"


def _function(name: str, plain: Callable[[float], float]):
    def f(x):
        return getattr(x, name)() if isinstance(x, ScalarJet) else plain(x)

    f.__name__ = f.__qualname__ = name
    f.__doc__ = f"``{name}(x)`` for a number or a :class:`ScalarJet`."
    return f


exp = _function("exp", math.exp)
log = _function("log", math.log)
sqrt = _function("sqrt", math.sqrt)
sin = _function("sin", math.sin)
cos = _function("cos", math.cos)
tan = _function("tan", math.tan)
sinh = _function("sinh", math.sinh)
cosh = _function("cosh", math.cosh)
tanh = _function("tanh", math.tanh)
arcsin = _function("arcsin", math.asin)
arccos = _function("arccos", math.acos)
arctan = _function("arctan", math.atan)
arcsinh = _function("arcsinh", math.asinh)
arccosh = _function("arccosh", math.acosh)
arctanh = _function("arctanh", math.atanh)


def arctan2(y, x):
    """The angle of the point (x, y), for numbers or jets."""
    if not isinstance(y, ScalarJet) and not isinstance(x, ScalarJet):
        return math.atan2(y, x)
    x0, y0 = ScalarJet._value_of(x), ScalarJet._value_of(y)
    size = math.hypot(x0, y0)
    if size == 0.0:
        raise ValueError("the angle has no derivative at the origin")
    c, s = x0 / size, y0 / size
    # The rotation by -angle puts the point on the positive x axis, where only the tangent of a tiny angle is left.
    turned = ((y * c - x * s) / (x * c + y * s)).arctan()
    return turned._new((math.atan2(y0, x0),) + turned.coefficients[1:])


__all__ = ["ScalarJet", "arccos", "arccosh", "arcsin", "arcsinh", "arctan", "arctan2", "arctanh", "cos", "cosh", "exp",
           "log", "sin", "sinh", "sqrt", "tan", "tanh"]
