"""Dense multivectors in the Clifford algebra of a :class:`QuadraticForm`.

Representation
--------------
A multivector stores ``2**n`` real coefficients on the *outer-product basis*:
coefficient ``k`` multiplies ``e_A = e_{a1} ^ e_{a2} ^ ... ^ e_{am}`` where
``a1 < a2 < ... < am`` are the set bits of ``k``. Basis indices are 0-based.

Because the basis is built from the outer product, the same representation
works for every symmetric metric, diagonal or not. The geometric product uses
the Chevalley recursion

    e_i X = e_i ^ X + e_i _| X
    (e_a ^ R) X = e_a (R X) - (e_a _| R) X

so a non-diagonal metric needs no change of basis.

The product table is dense, ``(2**n)**3`` floats, built once per space and
cached. That is fine up to ``MAX_DIMENSION``; a sparse or bitwise kernel for
larger spaces is a follow-up.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .form import QuadraticForm

FloatArray = NDArray[np.float64]

MAX_DIMENSION = 7


# --------------------------------------------------------------------- bit helpers


def _grade(mask: int) -> int:
    return mask.bit_count()


def _bits(mask: int) -> list[int]:
    out, i = [], 0
    while mask:
        if mask & 1:
            out.append(i)
        mask >>= 1
        i += 1
    return out


def _reorder_sign(a: int, b: int) -> float:
    """Sign of sorting the concatenated index lists of blades ``a`` then ``b``."""
    a >>= 1
    swaps = 0
    while a:
        swaps += (a & b).bit_count()
        a >>= 1
    return -1.0 if swaps & 1 else 1.0


# ------------------------------------------------------------------ algebra tables


class _Algebra:
    """Per-space cached tables: product table and grade masks."""

    def __init__(self, space: QuadraticForm) -> None:
        n = space.dimension
        if n > MAX_DIMENSION:
            raise ValueError(f"dense multivectors support dimension <= {MAX_DIMENSION}, got {n}")
        self.n = n
        self.size = 1 << n
        self.metric = np.array(space.metric)
        self.grades = np.array([_grade(k) for k in range(self.size)])
        self.reverse_signs = np.array([-1.0 if (g * (g - 1) // 2) & 1 else 1.0 for g in self.grades])
        self.involution_signs = np.array([-1.0 if g & 1 else 1.0 for g in self.grades])
        self.outer_table = self._build_outer_table()
        self.geometric_table = self._build_geometric_table()

    def _build_outer_table(self) -> FloatArray:
        size = self.size
        t = np.zeros((size, size, size))
        for a in range(size):
            for c in range(size):
                if not a & c:
                    t[a, a | c, c] = _reorder_sign(a, c)
        return t

    def _vector_left_contraction(self, i: int, mask: int) -> list[tuple[float, int]]:
        """``e_i _| e_A`` as a list of ``(coefficient, blade)`` terms."""
        terms = []
        for j, b in enumerate(_bits(mask)):
            m = self.metric[i, b]
            if m != 0.0:
                terms.append(((-1.0) ** j * m, mask ^ (1 << b)))
        return terms

    def _vector_times(self, i: int, x: FloatArray) -> FloatArray:
        """``e_i X`` applied to every column of ``x`` (rows are blade indices)."""
        out = np.zeros_like(x)
        bit = 1 << i
        for mask in range(self.size):
            row = x[mask]
            if not row.any():
                continue
            if not mask & bit:
                out[mask | bit] += _reorder_sign(bit, mask) * row
            for coef, target in self._vector_left_contraction(i, mask):
                out[target] += coef * row
        return out

    def _build_geometric_table(self) -> FloatArray:
        """``t[A, K, C]`` = coefficient of ``e_K`` in ``e_A e_C``."""
        size = self.size
        left = np.zeros((size, size, size))  # left[A] is the matrix of X -> e_A X
        left[0] = np.eye(size)
        for mask in range(1, size):
            low = (mask & -mask).bit_length() - 1
            rest = mask ^ (1 << low)
            mat = self._vector_times(low, left[rest])
            for coef, target in self._vector_left_contraction(low, rest):
                mat -= coef * left[target]
            left[mask] = mat
        return left


@lru_cache(maxsize=32)
def _algebra(space: QuadraticForm) -> _Algebra:
    return _Algebra(space)


# ---------------------------------------------------------------------- Multivector


class Multivector:
    """An immutable element of the Clifford algebra ``Cl(V, Q)``."""

    __slots__ = ("_space", "_coefficients")
    __array_priority__ = 1000  # so ``float * mv`` dispatches to Multivector

    def __init__(self, space: QuadraticForm, coefficients: ArrayLike) -> None:
        alg = _algebra(space)
        c = np.array(coefficients, dtype=np.float64)
        if c.shape != (alg.size,):
            raise ValueError(f"expected {alg.size} coefficients, got shape {c.shape}")
        c.setflags(write=False)
        self._space = space
        self._coefficients = c

    # ------------------------------------------------------------------ factories

    @classmethod
    def zero(cls, space: QuadraticForm) -> "Multivector":
        return cls(space, np.zeros(1 << space.dimension))

    @classmethod
    def scalar(cls, space: QuadraticForm, value: float) -> "Multivector":
        c = np.zeros(1 << space.dimension)
        c[0] = value
        return cls(space, c)

    @classmethod
    def vector(cls, space: QuadraticForm, coordinates: ArrayLike) -> "Multivector":
        x = np.asarray(coordinates, dtype=np.float64)
        if x.shape != (space.dimension,):
            raise ValueError(f"expected {space.dimension} coordinates, got shape {x.shape}")
        c = np.zeros(1 << space.dimension)
        c[[1 << i for i in range(space.dimension)]] = x
        return cls(space, c)

    @classmethod
    def basis_blade(cls, space: QuadraticForm, indices: Iterable[int], weight: float = 1.0) -> "Multivector":
        """``weight * e_{i1} ^ e_{i2} ^ ...`` for indices in the order given."""
        idx = list(indices)
        if len(set(idx)) != len(idx):
            return cls.zero(space)
        mask, sign = 0, 1.0
        for i in idx:
            if not 0 <= i < space.dimension:
                raise IndexError(f"basis index {i} out of range for dimension {space.dimension}")
            sign *= _reorder_sign(mask, 1 << i)
            mask |= 1 << i
        c = np.zeros(1 << space.dimension)
        c[mask] = sign * weight
        return cls(space, c)

    @classmethod
    def pseudoscalar(cls, space: QuadraticForm) -> "Multivector":
        return cls.basis_blade(space, range(space.dimension))

    # ----------------------------------------------------------------- properties

    @property
    def space(self) -> QuadraticForm:
        return self._space

    @property
    def coefficients(self) -> FloatArray:
        """Read-only array of the ``2**n`` outer-basis coefficients."""
        return self._coefficients

    @property
    def scalar_part(self) -> float:
        return float(self._coefficients[0])

    @property
    def vector_part(self) -> FloatArray:
        return self._coefficients[[1 << i for i in range(self._space.dimension)]].copy()

    def grades(self, tol: float = 0.0) -> list[int]:
        """Grades with a coefficient whose magnitude exceeds ``tol``."""
        alg = _algebra(self._space)
        return sorted({int(g) for g in alg.grades[np.abs(self._coefficients) > tol]})

    # ---------------------------------------------------------- unary operations

    def grade(self, k: int) -> "Multivector":
        """Grade projection ``<X>_k``."""
        alg = _algebra(self._space)
        return self._new(np.where(alg.grades == k, self._coefficients, 0.0))

    def reverse(self) -> "Multivector":
        return self._new(_algebra(self._space).reverse_signs * self._coefficients)

    def grade_involution(self) -> "Multivector":
        return self._new(_algebra(self._space).involution_signs * self._coefficients)

    def clifford_conjugate(self) -> "Multivector":
        return self.reverse().grade_involution()

    def norm_squared(self) -> float:
        """``<X ~X>_0``; equals ``Q(v)`` for a vector ``v``."""
        return (self * self.reverse()).scalar_part

    def inverse(self) -> "Multivector":
        """Inverse of a versor or blade, ``~X / (X ~X)``, when ``X ~X`` is a non-zero scalar."""
        rev = self.reverse()
        prod = self * rev
        s = prod.scalar_part
        tol = self._space.tolerances
        scale = max(1.0, float(np.max(np.abs(prod._coefficients))))
        if abs(s) <= tol.zero * scale or not np.allclose(prod._coefficients[1:], 0.0, atol=tol.equivalence * scale):
            raise ValueError("multivector is not an invertible versor (X ~X is not a non-zero scalar)")
        return rev * (1.0 / s)

    # --------------------------------------------------------- binary operations

    def geometric_product(self, other: "Multivector") -> "Multivector":
        self._check_same_space(other)
        t = _algebra(self._space).geometric_table
        return self._new(np.einsum("a,akc,c->k", self._coefficients, t, other._coefficients))

    def outer_product(self, other: "Multivector") -> "Multivector":
        self._check_same_space(other)
        t = _algebra(self._space).outer_table
        return self._new(np.einsum("a,akc,c->k", self._coefficients, t, other._coefficients))

    def left_contraction(self, other: "Multivector") -> "Multivector":
        """``A _| B = sum_{r <= s} <A_r B_s>_{s-r}``."""
        return self._graded_product(other, lambda r, s: s - r if s >= r else None)

    def right_contraction(self, other: "Multivector") -> "Multivector":
        """``A |_ B = sum_{r >= s} <A_r B_s>_{r-s}``."""
        return self._graded_product(other, lambda r, s: r - s if r >= s else None)

    def scalar_product(self, other: "Multivector") -> float:
        return (self * other).scalar_part

    def commutator(self, other: "Multivector") -> "Multivector":
        """``(AB - BA) / 2``."""
        return (self * other - other * self) * 0.5

    # -------------------------------------------------------------- comparisons

    def isclose(self, other: "Multivector", rtol: float = 1e-9, atol: float = 1e-12) -> bool:
        return self._space == other._space and bool(
            np.allclose(self._coefficients, other._coefficients, rtol=rtol, atol=atol)
        )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, float)):
            other = Multivector.scalar(self._space, float(other))
        if not isinstance(other, Multivector):
            return NotImplemented
        return self._space == other._space and bool(np.array_equal(self._coefficients, other._coefficients))

    __hash__ = None  # type: ignore[assignment]

    # ----------------------------------------------------------------- operators

    def __add__(self, other: "Multivector | float") -> "Multivector":
        return self._new(self._coefficients + self._coerce(other)._coefficients)

    __radd__ = __add__

    def __sub__(self, other: "Multivector | float") -> "Multivector":
        return self._new(self._coefficients - self._coerce(other)._coefficients)

    def __rsub__(self, other: float) -> "Multivector":
        return self._coerce(other) - self

    def __neg__(self) -> "Multivector":
        return self._new(-self._coefficients)

    def __mul__(self, other: "Multivector | float") -> "Multivector":
        if isinstance(other, Multivector):
            return self.geometric_product(other)
        if isinstance(other, (int, float, np.floating, np.integer)):
            return self._new(self._coefficients * float(other))
        return NotImplemented

    def __rmul__(self, other: float) -> "Multivector":
        if isinstance(other, (int, float, np.floating, np.integer)):
            return self._new(self._coefficients * float(other))
        return NotImplemented

    def __truediv__(self, other: float) -> "Multivector":
        if isinstance(other, (int, float, np.floating, np.integer)):
            return self._new(self._coefficients / float(other))
        return NotImplemented

    def __xor__(self, other: "Multivector") -> "Multivector":
        return self.outer_product(self._coerce(other))

    def __or__(self, other: "Multivector") -> "Multivector":
        """``|`` is the left contraction."""
        return self.left_contraction(self._coerce(other))

    def __invert__(self) -> "Multivector":
        """``~X`` is the reverse."""
        return self.reverse()

    # --------------------------------------------------------------------- repr

    def __repr__(self) -> str:
        terms = []
        for k, c in enumerate(self._coefficients):
            if c != 0.0:
                name = "" if k == 0 else "e" + "".join(str(i) for i in _bits(k))
                terms.append(f"{c:g}" + (f"*{name}" if name else ""))
        return "Multivector(" + (" + ".join(terms) if terms else "0") + ")"

    # ------------------------------------------------------------------- helpers

    def _new(self, coefficients: FloatArray) -> "Multivector":
        return Multivector(self._space, coefficients)

    def _coerce(self, other: "Multivector | float") -> "Multivector":
        if isinstance(other, Multivector):
            self._check_same_space(other)
            return other
        if isinstance(other, (int, float, np.floating, np.integer)):
            return Multivector.scalar(self._space, float(other))
        raise TypeError(f"cannot combine Multivector with {type(other).__name__}")

    def _check_same_space(self, other: "Multivector") -> None:
        if self._space != other._space:
            raise ValueError("multivectors belong to different quadratic spaces")

    def _graded_product(self, other: "Multivector", target_grade) -> "Multivector":
        self._check_same_space(other)
        n = self._space.dimension
        out = Multivector.zero(self._space)
        for r in range(n + 1):
            a = self.grade(r)
            if not a._coefficients.any():
                continue
            for s in range(n + 1):
                k = target_grade(r, s)
                if k is None:
                    continue
                b = other.grade(s)
                if b._coefficients.any():
                    out = out + (a * b).grade(k)
        return out


def vectors(space: QuadraticForm, rows: Sequence[ArrayLike]) -> list[Multivector]:
    """Convenience: one :class:`Multivector` per coordinate row."""
    return [Multivector.vector(space, r) for r in rows]
