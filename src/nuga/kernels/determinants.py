"""Determinants and other products as a mantissa and a separate exponent (C# ``DeterminantData``).

A product of many factors can leave the range of a double although the final result does not.
Adding logarithms avoids that, but loses digits: an error of ``eps * |log x|`` in the logarithm is a
relative error of the same size in ``x``. A mantissa in [1, 2) with an integer exponent has neither
problem.
"""

from __future__ import annotations

import math
from typing import Iterable, Iterator

import numpy as np

_LN2 = 0.69314718055994530942


def _ldexp(mantissa: float, exponent: int) -> float:
    try:
        return math.ldexp(mantissa, max(-10000, min(10000, exponent)))
    except OverflowError:
        return math.copysign(math.inf, mantissa)


class DeterminantData:
    """An immutable real number ``mantissa * 2**exponent`` with ``1 <= |mantissa| < 2`` (or 0).

    Iterating gives ``(sign, log_abs, value)``, so results can be unpacked like a tuple.
    """

    __slots__ = ("_mantissa", "_exponent")

    def __init__(self, value: float = 1.0, exponent: int = 0) -> None:
        value = float(value)
        if value == 0.0:
            self._mantissa, self._exponent = 0.0, 0
        elif not math.isfinite(value):
            self._mantissa, self._exponent = value, 0
        else:
            m, e = math.frexp(value)
            self._mantissa, self._exponent = 2.0 * m, int(exponent) + e - 1

    @classmethod
    def from_product(cls, factors: Iterable[float]) -> "DeterminantData":
        result = cls(1.0)
        for factor in factors:
            result = result.times(float(factor))
        return result

    @classmethod
    def from_square_matrix(cls, matrix, pivot_tolerance: float = 0.0) -> "DeterminantData":
        """Determinant by Gaussian elimination with partial pivoting; zero if a pivot column has no
        entry above ``pivot_tolerance``. The determinant of an empty matrix is 1."""
        a = np.array(matrix, dtype=np.float64)
        n = a.shape[0]
        result = cls(1.0)
        for col in range(n):
            p = col + int(np.argmax(np.abs(a[col:, col])))
            if not (abs(a[p, col]) > pivot_tolerance):
                return cls(0.0)
            if p != col:
                a[[col, p], col:] = a[[p, col], col:]
                result = -result
            pivot = a[col, col]
            result = result.times(float(pivot))
            a[col + 1:, col + 1:] -= np.outer(a[col + 1:, col] / pivot, a[col, col + 1:])
        return result

    # --------------------------------------------------------------------- values

    @property
    def mantissa(self) -> float:
        return self._mantissa

    @property
    def exponent(self) -> int:
        return self._exponent

    @property
    def sign(self) -> int:
        return (self._mantissa > 0.0) - (self._mantissa < 0.0)

    @property
    def value(self) -> float:
        """The number as a double: ±inf on overflow, 0 on underflow."""
        return _ldexp(self._mantissa, self._exponent)

    @property
    def log_abs(self) -> float:
        if self._mantissa == 0.0:
            return -math.inf
        if -1000 < self._exponent < 1000:
            return math.log(abs(self.value))
        return math.log(abs(self._mantissa)) + self._exponent * _LN2

    def sqrt_of_abs(self) -> float:
        """``sqrt(|x|)``, also when ``x`` itself overflows or underflows."""
        m = abs(self._mantissa)
        if self._exponent & 1:
            m *= 2.0
        return _ldexp(math.sqrt(m), self._exponent >> 1)

    # ----------------------------------------------------------------- operations

    def times(self, other: "DeterminantData | float") -> "DeterminantData":
        if not isinstance(other, DeterminantData):
            other = DeterminantData(other)
        return DeterminantData(self._mantissa * other._mantissa, self._exponent + other._exponent)

    def divide(self, other: "DeterminantData | float") -> "DeterminantData":
        if not isinstance(other, DeterminantData):
            other = DeterminantData(other)
        if other._mantissa == 0.0:
            raise ZeroDivisionError("Cannot divide by a zero determinant.")
        return DeterminantData(self._mantissa / other._mantissa, self._exponent - other._exponent)

    def __neg__(self) -> "DeterminantData":
        return DeterminantData(-self._mantissa, self._exponent)

    def __abs__(self) -> "DeterminantData":
        return DeterminantData(abs(self._mantissa), self._exponent)

    __mul__ = times
    __rmul__ = times
    __truediv__ = divide

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DeterminantData):
            return NotImplemented
        return self._mantissa == other._mantissa and self._exponent == other._exponent

    def __hash__(self) -> int:
        return hash((self._mantissa, self._exponent))

    def __iter__(self) -> Iterator[float]:
        return iter((self.sign, self.log_abs, self.value))

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index):
        return (self.sign, self.log_abs, self.value)[index]

    def __repr__(self) -> str:
        return f"DeterminantData({self.value!r})"


def scaled_product(values: Iterable[float]) -> float:
    """Product of the values without overflow or underflow in between."""
    return DeterminantData.from_product(values).value


__all__ = ["DeterminantData", "scaled_product"]
