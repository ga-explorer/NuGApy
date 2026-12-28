"""The rules for multiplying truncated power series.

A jet stores a value and some of its derivatives as the coefficients of a truncated series. A :class:`Truncation` lists
the coefficients that exist and says which pairs of them contribute to each coefficient of a product. The products,
inverses and functions of jets are written once, for all truncations:

* :meth:`Truncation.taylor`: one direction, all orders up to m. The multicomplex step of Lantoine et al. (2012) has the
  same purpose, but its step size leaves an error.
* :meth:`Truncation.directions`: first derivatives along p directions, which share the computation of the value.
* :meth:`Truncation.multilinear`: the mixed derivative along r different directions, such as the second differential.
* :meth:`Truncation.product`: a series whose coefficients are series. A derivative of a function that contains a derivative needs it.
"""

from __future__ import annotations

import math
from functools import lru_cache


class Truncation:
    """An immutable truncation rule. Get one from the factories, which return the same object for the same arguments."""

    __slots__ = ("kind", "count", "degrees", "pairs", "factors", "outer", "inner")

    def __init__(self, kind: str, count: int, degrees: tuple[int, ...], pairs, factors: tuple[float, ...],
                 outer: "Truncation | None" = None, inner: "Truncation | None" = None) -> None:
        self.kind = kind
        self.count = count
        #: Total degree of each coefficient. The coefficients are sorted so that a product never needs a later one.
        self.degrees = degrees
        #: ``pairs[k]`` holds the index pairs (i, j) with ``t_i t_j = t_k``.
        self.pairs = pairs
        #: Derivative k is ``factors[k]`` times coefficient k.
        self.factors = factors
        #: The two factors of a product, or None.
        self.outer, self.inner = outer, inner

    @staticmethod
    @lru_cache(maxsize=None)
    def taylor(order: int) -> "Truncation":
        """Coefficients of 1, t, t², …, t^order."""
        if order < 0:
            raise ValueError("the order must not be negative")
        size = order + 1
        pairs = tuple(tuple((i, k - i) for i in range(k + 1)) for k in range(size))
        return Truncation("taylor", order, tuple(range(size)), pairs, tuple(float(math.factorial(k)) for k in range(size)))

    @staticmethod
    @lru_cache(maxsize=256)
    def directions(count: int) -> "Truncation":
        """Coefficients of 1, t_1, …, t_count, where every product t_i t_j is zero."""
        if count < 0:
            raise ValueError("the number of directions must not be negative")
        pairs = (((0, 0),),) + tuple(((0, k), (k, 0)) for k in range(1, count + 1))
        return Truncation("directions", count, (0,) + (1,) * count, pairs, (1.0,) * (count + 1))

    @staticmethod
    @lru_cache(maxsize=None)
    def multilinear(count: int) -> "Truncation":
        """Coefficients of every product of different t_1, …, t_count, where t_i² = 0. Index k is a bit mask."""
        if not 0 <= count <= 12:
            raise ValueError("the number of directions must be between 0 and 12")
        size = 1 << count
        pairs = tuple(tuple((i, k ^ i) for i in range(k + 1) if i & k == i) for k in range(size))
        return Truncation("multilinear", count, tuple(k.bit_count() for k in range(size)), pairs, (1.0,) * size)

    @staticmethod
    @lru_cache(maxsize=256)
    def product(outer: "Truncation", inner: "Truncation") -> "Truncation":
        """Series in the variables of ``inner``, whose coefficients are series in the variables of ``outer``. Coefficient
        ``i * inner.size + j`` belongs to coefficient i of the outer and j of the inner series."""
        m = inner.size
        size = outer.size * m
        if size > 1 << 14:
            raise ValueError("the nested derivatives need too many coefficients")
        pairs = tuple(tuple((a * m + c, b * m + d) for a, b in p for c, d in q) for p in outer.pairs for q in inner.pairs)
        return Truncation("product", size, tuple(a + b for a in outer.degrees for b in inner.degrees), pairs,
                          tuple(a * b for a in outer.factors for b in inner.factors), outer, inner)

    def stride_in(self, other: "Truncation") -> int:
        """The distance in ``other`` between the coefficients of this truncation, or 0 if ``other`` is not a product that
        begins with it. It is 1 for the same truncation."""
        stride = 1
        while other is not self:
            if other.outer is None:
                return 0
            stride *= other.inner.size
            other = other.outer
        return stride

    @property
    def size(self) -> int:
        """The number of coefficients, with the value."""
        return len(self.degrees)

    @property
    def order(self) -> int:
        """The highest total degree."""
        return max(self.degrees)

    def __repr__(self) -> str:
        if self.outer is not None:
            return f"Truncation.product({self.outer!r}, {self.inner!r})"
        return f"Truncation.{self.kind}({self.count})"


__all__ = ["Truncation"]
