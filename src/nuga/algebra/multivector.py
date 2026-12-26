"""Sparse multivectors (C# ``XGaFloat64Multivector`` and its subclasses).

A multivector stores a dictionary from basis blades (bit masks, see :mod:`nuga.algebra.basis`) to non-zero
coefficients. One class covers what the C# library splits by grade into scalars, vectors, bivectors,
k-vectors and graded multivectors.

Products never drop small terms: an exact zero is removed, a tiny number is kept. Use
:meth:`Multivector.drop_small_terms` or :meth:`Multivector.is_near_zero` where rounding noise matters.
"""

from __future__ import annotations

import math
import numbers
from types import MappingProxyType
from typing import Callable, Iterable, Iterator, Mapping

import numpy as np

from ..kernels.utils import real_array
from . import basis as _b
from .algebra import GeometricAlgebra, as_algebra

_MAX_DENSE = 20
_MAX_MATRIX = 12
_EPS = float(np.finfo(np.float64).eps)


class Multivector:
    """An immutable element of a :class:`GeometricAlgebra`.

    ``space`` is a :class:`GeometricAlgebra`, a :class:`QuadraticForm` or a space of ``nuga.spaces``. ``terms`` is a
    mapping from bit-mask blades to coefficients, or an array of ``2**n`` coefficients indexed by the bit mask.

    Operators: ``*`` geometric product, ``^`` outer product, ``|`` left contraction, ``~`` reverse.
    """

    __slots__ = ("_algebra", "_terms", "_cache", "_bits")
    __array_priority__ = 1000  # so that ``numpy_float * mv`` calls Multivector.__rmul__

    def __init__(self, space, terms) -> None:
        algebra = as_algebra(space)
        n = algebra.dimension
        if isinstance(terms, Mapping):
            if any(isinstance(v, (complex, np.complexfloating)) for v in terms.values()):
                raise TypeError("complex input is not supported. For derivatives use nuga.calculus instead of a complex step.")
            t = {int(k): float(v) for k, v in terms.items() if v != 0.0}
        else:
            c = real_array(terms)
            if c.ndim != 1 or c.size == 0 or c.size & (c.size - 1):
                raise ValueError(f"expected a one-dimensional array of 2**n coefficients, got shape {c.shape}")
            if n is not None and c.size != 1 << n:
                raise ValueError(f"expected {1 << n} coefficients, got {c.size}")
            keys = np.nonzero(c)[0]
            t = dict(zip(keys.tolist(), c[keys].tolist()))
        bits = max(t).bit_length() if t else 0
        if t and min(t) < 0:
            raise ValueError("basis blades must be non-negative bit masks")
        if n is not None and bits > n:
            raise IndexError(f"basis index {bits - 1} out of range for dimension {n}")
        self._algebra, self._terms, self._bits, self._cache = algebra, t, bits, None

    def _new(self, terms: dict[int, float]) -> "Multivector":
        """Wrap terms that are known to be valid, without exact zeros."""
        r = object.__new__(Multivector)
        r._algebra, r._cache = self._algebra, None
        r._terms = {k: v for k, v in terms.items() if v != 0.0}
        r._bits = max(r._terms).bit_length() if r._terms else 0
        return r

    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if self._cache is None:
            n = len(self._terms)
            self._cache = (np.fromiter(self._terms.keys(), np.int64, n), np.fromiter(self._terms.values(), np.float64, n))
        return self._cache

    # ------------------------------------------------------------------ factories

    @classmethod
    def zero(cls, space) -> "Multivector":
        """The multivector 0 of an algebra."""
        return cls(space, {})

    @classmethod
    def scalar(cls, space, value: float) -> "Multivector":
        """A scalar of an algebra."""
        return cls(space, {0: value})

    @classmethod
    def vector(cls, space, coordinates) -> "Multivector":
        """The vector with the given coordinates."""
        algebra = as_algebra(space)
        x = real_array(coordinates)
        if x.ndim != 1 or (algebra.dimension is not None and x.size != algebra.dimension):
            raise ValueError(f"expected {algebra.dimension} coordinates, got shape {x.shape}")
        return algebra.vector(x)

    @classmethod
    def basis_blade(cls, space, indices: Iterable[int], weight: float = 1.0) -> "Multivector":
        """``weight * e_{i1} ∧ e_{i2} ∧ ...`` for indices in the order given."""
        return as_algebra(space).blade_term(indices, weight)

    @classmethod
    def pseudoscalar(cls, space, n: int | None = None) -> "Multivector":
        """``e_0 ∧ ... ∧ e_{n-1}``."""
        return as_algebra(space).pseudoscalar(n)

    # ----------------------------------------------------------------- properties

    @property
    def algebra(self) -> GeometricAlgebra:
        """The :class:`GeometricAlgebra` of this multivector."""
        return self._algebra

    @property
    def space(self):
        """The :class:`QuadraticForm` of an algebra of fixed dimension."""
        return self._algebra.form

    @property
    def terms(self) -> Mapping[int, float]:
        """Read-only view of the stored ``{blade: coefficient}`` pairs."""
        return MappingProxyType(self._terms)

    def __len__(self) -> int:
        """Number of stored terms."""
        return len(self._terms)

    def __iter__(self) -> Iterator[tuple[tuple[int, ...], float]]:
        """``(basis indices, coefficient)`` pairs, sorted by grade and blade."""
        for k in sorted(self._terms, key=lambda b: (b.bit_count(), b)):
            yield _b.indices_of(k), self._terms[k]

    def __getitem__(self, indices) -> float:
        """Coefficient of ``e_{i1} ∧ e_{i2} ∧ ...``: ``mv[0]``, ``mv[0, 2]``; ``mv[()]`` is the scalar part."""
        sign, blade = _b.blade_of((indices,) if isinstance(indices, numbers.Integral) else indices)
        return sign * self._terms.get(blade, 0.0) if sign else 0.0

    def __bool__(self) -> bool:
        return bool(self._terms)

    @property
    def is_zero(self) -> bool:
        """True if no term is stored. This test is exact."""
        return not self._terms

    @property
    def span_dimension(self) -> int:
        """One more than the largest basis index in use (C# ``VSpaceDimensions``)."""
        return self._bits

    @property
    def scalar_part(self) -> float:
        """The coefficient of grade 0."""
        return self._terms.get(0, 0.0)

    @property
    def vector_part(self) -> np.ndarray:
        """Coordinates of the grade-1 part."""
        return self.to_vector()

    @property
    def coefficients(self) -> np.ndarray:
        """Read-only array of all ``2**n`` coefficients, for an algebra of fixed dimension."""
        c = self.to_array()
        c.setflags(write=False)
        return c

    def grades(self, tol: float = 0.0) -> list[int]:
        """Grades with a coefficient whose magnitude exceeds ``tol``."""
        return sorted({k.bit_count() for k, v in self._terms.items() if abs(v) > tol})

    def is_k_vector(self, grade: int | None = None) -> bool:
        """True if all terms have the same (or the given) grade. Zero counts as every grade."""
        g = self.grades()
        return not g or (len(g) == 1 and grade in (None, g[0]))

    def is_even(self) -> bool:
        """True if all grades are even."""
        return all(k.bit_count() % 2 == 0 for k in self._terms)

    def is_odd(self) -> bool:
        """True if all grades are odd."""
        return all(k.bit_count() % 2 == 1 for k in self._terms)

    def _dense_size(self, n: int | None) -> int:
        if n is None:
            n = self._algebra.dimension if self._algebra.dimension is not None else self._bits
        if n < self._bits:
            raise ValueError(f"the multivector uses basis index {self._bits - 1}, so n = {n} is too small")
        return n

    # ---------------------------------------------------------------- conversions

    def to_array(self, n: int | None = None) -> np.ndarray:
        """All ``2**n`` coefficients, indexed by the bit mask of the blade."""
        n = self._dense_size(n)
        if n > _MAX_DENSE:
            raise ValueError(f"an array of 2**{n} coefficients is too large")
        c = np.zeros(1 << n)
        if self._terms:
            c[list(self._terms)] = list(self._terms.values())
        return c

    def to_vector(self, n: int | None = None) -> np.ndarray:
        """Coordinates of the grade-1 part."""
        x = np.zeros(self._dense_size(n))
        for k, v in self._terms.items():
            if k.bit_count() == 1:
                x[k.bit_length() - 1] = v
        return x

    def to_skew_matrix(self, n: int | None = None) -> np.ndarray:
        """The skew matrix C of the grade-2 part ``Σ_{i<j} C[i, j] e_i ∧ e_j``, as in ``nuga.bivectors``."""
        n = self._dense_size(n)
        c = np.zeros((n, n))
        for k, v in self._terms.items():
            if k.bit_count() == 2:
                i, j = _b.indices_of(k)
                c[i, j], c[j, i] = v, -v
        return c

    def in_algebra(self, space) -> "Multivector":
        """The same coefficients on the outer-product basis of another algebra."""
        return Multivector(space, self._terms)

    # ------------------------------------------------------------- parts of terms

    def grade(self, k: int) -> "Multivector":
        """Grade projection ``<X>_k``."""
        return self._new({b: v for b, v in self._terms.items() if b.bit_count() == k})

    def part(self, predicate: Callable[[tuple[int, ...], float], bool]) -> "Multivector":
        """Terms for which ``predicate(indices, coefficient)`` is true."""
        return self._new({b: v for b, v in self._terms.items() if predicate(_b.indices_of(b), v)})

    def even_part(self) -> "Multivector":
        """The terms of even grade."""
        return self._new({b: v for b, v in self._terms.items() if b.bit_count() % 2 == 0})

    def odd_part(self) -> "Multivector":
        """The terms of odd grade."""
        return self._new({b: v for b, v in self._terms.items() if b.bit_count() % 2 == 1})

    def drop_small_terms(self, tolerance: float = 1e-12) -> "Multivector":
        """Remove terms with ``|coefficient| <= tolerance`` (absolute)."""
        return self._new({b: v for b, v in self._terms.items() if abs(v) > tolerance})

    def map_coefficients(self, f: Callable[[float], float]) -> "Multivector":
        """Every stored coefficient ``c`` replaced by ``f(c)``."""
        return self._new({b: float(f(v)) for b, v in self._terms.items()})

    # ---------------------------------------------------------------- involutions

    def _signed(self, sign: Callable[[int], int]) -> "Multivector":
        return self._new({b: v if sign(b.bit_count()) > 0 else -v for b, v in self._terms.items()})

    def reverse(self) -> "Multivector":
        """Grade k is multiplied by ``(-1)^(k(k-1)/2)``."""
        return self._signed(_b.reverse_sign)

    def grade_involution(self) -> "Multivector":
        """Grade k is multiplied by ``(-1)^k``."""
        return self._signed(_b.grade_involution_sign)

    def clifford_conjugate(self) -> "Multivector":
        """Grade k is multiplied by ``(-1)^(k(k+1)/2)``."""
        return self._signed(_b.clifford_conjugate_sign)

    # --------------------------------------------------------------------- norms

    def norm_squared(self) -> float:
        """``X ∗ ~X`` in the metric. It can be negative, or zero for a non-zero X."""
        return self.sp(self.reverse())

    def norm(self) -> float:
        """``sqrt(|X ∗ ~X|)``."""
        return math.sqrt(abs(self.norm_squared()))

    def enorm_squared(self) -> float:
        """Sum of the squared coefficients. It does not depend on the metric."""
        return math.fsum(v * v for v in self._terms.values())

    def enorm(self) -> float:
        """Euclidean norm of the coefficients."""
        return math.hypot(*self._terms.values())

    def normalized(self) -> "Multivector":
        """``X / norm``; raises for a null or zero multivector."""
        n = self.norm()
        if not n > 0.0:
            raise ValueError("a null multivector has no normalized form")
        return self / n

    def enormalized(self) -> "Multivector":
        """``X / enorm``."""
        n = self.enorm()
        if not n > 0.0:
            raise ValueError("the zero multivector has no normalized form")
        return self / n

    # ------------------------------------------------------------------- products

    def _product(self, kind: str, other, euclidean: bool = False, commuting: bool | None = None) -> "Multivector":
        other = self._coerce(other)
        return self._new(self._algebra._terms_product(kind, self, other, euclidean, commuting))

    def gp(self, other) -> "Multivector":
        """Geometric product."""
        return self._product("gp", other)

    def op(self, other) -> "Multivector":
        """Outer product ``A ∧ B``."""
        return self._product("op", other)

    def lcp(self, other) -> "Multivector":
        """Left contraction ``A ⌋ B = Σ <A_r B_s>_{s-r}``."""
        return self._product("lcp", other)

    def rcp(self, other) -> "Multivector":
        """Right contraction ``A ⌊ B = Σ <A_r B_s>_{r-s}``."""
        return self._product("rcp", other)

    def sp(self, other) -> float:
        """Scalar product ``A ∗ B = <A B>_0``."""
        return self._product("sp", other).scalar_part

    def fdp(self, other) -> "Multivector":
        """Fat-dot product ``Σ <A_r B_s>_{|r-s|}``."""
        return self._product("fdp", other)

    def hip(self, other) -> "Multivector":
        """Hestenes inner product: the fat-dot product without the scalar parts."""
        return self._product("hip", other)

    def cp(self, other) -> "Multivector":
        """Commutator product ``(AB - BA)/2``."""
        other = self._coerce(other)
        if not self._algebra.is_orthogonal:
            return (self.gp(other) - other.gp(self)) * 0.5
        return self._product("gp", other, commuting=False)

    def acp(self, other) -> "Multivector":
        """Anti-commutator product ``(AB + BA)/2``."""
        other = self._coerce(other)
        if not self._algebra.is_orthogonal:
            return (self.gp(other) + other.gp(self)) * 0.5
        return self._product("gp", other, commuting=True)

    # The same products with all basis vectors orthonormal, whatever the metric of the algebra.

    def egp(self, other) -> "Multivector":
        """Geometric product in the Euclidean metric."""
        return self._product("gp", other, True)

    def elcp(self, other) -> "Multivector":
        """Left contraction in the Euclidean metric."""
        return self._product("lcp", other, True)

    def ercp(self, other) -> "Multivector":
        """Right contraction in the Euclidean metric."""
        return self._product("rcp", other, True)

    def esp(self, other) -> float:
        """Scalar product in the Euclidean metric."""
        return self._product("sp", other, True).scalar_part

    def efdp(self, other) -> "Multivector":
        """Fat-dot product in the Euclidean metric."""
        return self._product("fdp", other, True)

    def ehip(self, other) -> "Multivector":
        """Hestenes inner product in the Euclidean metric."""
        return self._product("hip", other, True)

    def ecp(self, other) -> "Multivector":
        """Commutator product in the Euclidean metric."""
        return self._product("gp", other, True, False)

    def eacp(self, other) -> "Multivector":
        """Anti-commutator product in the Euclidean metric."""
        return self._product("gp", other, True, True)

    geometric_product = gp
    outer_product = op
    left_contraction = lcp
    right_contraction = rcp
    scalar_product = sp
    commutator = cp
    anti_commutator = acp

    # --------------------------------------------------- inverses, powers, duals

    def versor_inverse(self) -> "Multivector":
        """``~X / (X ~X)`` for a versor or blade. Only the scalar part of ``X ~X`` is looked at."""
        s = self.norm_squared()
        if s == 0.0 or not math.isfinite(1.0 / s):
            raise ValueError("a null multivector has no inverse")
        return self.reverse() / s

    def hermitian_inverse(self) -> "Multivector":
        """``~X / |X|²`` with the Euclidean coefficient norm. For a versor or blade of a Euclidean metric this
        is the inverse; in other metrics it is only a pseudo-inverse that always exists for ``X ≠ 0``."""
        s = self.enorm_squared()
        if s == 0.0:
            raise ValueError("the zero multivector has no inverse")
        return self.reverse() / s

    def inverse_by_matrix(self) -> "Multivector":
        """Inverse of any invertible multivector, by solving ``X Y = 1`` as a linear system.

        Only the basis vectors in use enter the system, up to 12 of them.
        """
        used = 0
        for b in self._terms:
            used |= b
        idx = _b.indices_of(used)
        if self.is_zero or len(idx) > _MAX_MATRIX:
            raise ValueError("the zero multivector has no inverse" if self.is_zero else f"more than {_MAX_MATRIX} basis vectors")
        blades = [sum(1 << i for j, i in enumerate(idx) if m >> j & 1) for m in range(1 << len(idx))]
        position = {b: j for j, b in enumerate(blades)}
        a = np.zeros((len(blades), len(blades)))
        for j, b in enumerate(blades):
            for k, v in self.gp(self._new({b: 1.0}))._terms.items():
                if k not in position:
                    raise ValueError("the metric couples the basis vectors in use to others")
                a[position[k], j] = v
        rhs = np.zeros(len(blades))
        rhs[0] = 1.0
        s = np.linalg.svd(a, compute_uv=False)
        if not s[-1] > 8.0 * len(blades) * _EPS * s[0]:
            raise ValueError("multivector is not invertible")
        y = np.linalg.solve(a, rhs)
        y += np.linalg.solve(a, rhs - a @ y)  # one step of iterative refinement
        y[np.abs(y) <= _EPS * float(np.linalg.norm(y))] = 0.0
        return self._new(dict(zip(blades, y.tolist())))

    def inverse(self) -> "Multivector":
        """``Y`` with ``X Y = Y X = 1``. Uses :meth:`versor_inverse` when ``X ~X`` is a scalar, and
        :meth:`inverse_by_matrix` otherwise. Raises ``ValueError`` if X is not invertible."""
        p = self.gp(self.reverse())
        s = p.scalar_part
        size = max(self.enorm_squared(), p.enorm())
        rest = p - s
        if rest.enorm() <= 1e-12 * abs(s):
            if not abs(s) > 1e-12 * size:
                raise ValueError("multivector is not invertible: it is null")
            return self.reverse() / s
        if rest.enorm() <= 1e-12 * size and not abs(s) > 1e-12 * size:
            raise ValueError("multivector is not invertible: it is null")
        return self.inverse_by_matrix()

    def __pow__(self, n: int) -> "Multivector":
        """Integer power with the geometric product; negative powers use :meth:`inverse`."""
        if not isinstance(n, numbers.Integral):
            return NotImplemented
        base = self if n >= 0 else self.inverse()
        n = abs(int(n))
        result = self._new({0: 1.0})
        while n:
            if n & 1:
                result = result.gp(base)
            n >>= 1
            if n:
                base = base.gp(base)
        return result

    def dual(self, n: int | None = None) -> "Multivector":
        """``X ⌋ I⁻¹`` with I the pseudoscalar of the first n basis vectors. Not defined for a degenerate metric."""
        return self.lcp(self._algebra.pseudoscalar_inverse(n))

    def undual(self, n: int | None = None) -> "Multivector":
        """``X ⌋ I``, the inverse of :meth:`dual`."""
        return self.lcp(self._algebra.pseudoscalar(n))

    def edual(self, n: int | None = None) -> "Multivector":
        """The dual in the Euclidean metric. Defined for every metric of the algebra."""
        return self.elcp(self._algebra.pseudoscalar(n).reverse())

    def eundual(self, n: int | None = None) -> "Multivector":
        """The inverse of :meth:`edual`."""
        return self.elcp(self._algebra.pseudoscalar(n))

    # ------------------------------------------------------------------ functions

    def _scalar_square(self) -> float | None:
        """``X²`` if it is a scalar, else ``None``."""
        square = self.gp(self)
        s = square.scalar_part
        # Dropping the rest N of X² changes exp(X) by about N/2, so N is compared with the size of exp(X), which
        # is at least 1. Two nearly parallel vectors give a tiny blade whose square is mostly rounding error.
        return s if (square - s).enorm() <= 8.0 * _EPS * max(1.0, self.enorm_squared()) else None

    def exp(self) -> "Multivector":
        """``exp(X)`` for the geometric product.

        A scalar part becomes a factor, a term with scalar square (such as a 2-blade) has a closed form, and
        everything else uses the Taylor series with scaling and squaring.
        """
        s = self.scalar_part
        x = self - s if s else self
        factor = math.exp(s)
        square = x._scalar_square()
        if square is None:
            return x.exp_by_taylor() * factor
        a = math.sqrt(abs(square))
        if square < 0.0:
            c, f = math.cos(a), math.sin(a) / a
        elif square > 0.0:
            c, f = math.cosh(a), math.sinh(a) / a
        else:
            c, f = 1.0, 1.0
        return (x * f + c) * factor

    def _power_series(self, first: int, step: int, ratio: Callable[[int], float], tolerance: float) -> "Multivector":
        # The sum stops when a term is negligible against the partial sum, which also ends it for nilpotent
        # arguments, whose powers become exactly zero.
        base = self if step == 1 else self.gp(self)
        power = self._new({0: 1.0}) if first == 0 else self
        c, total = 1.0, power
        for n in range(1, 301):
            c *= ratio(n)
            power = base.gp(power)
            term = power * c
            total = total + term
            if term.enorm() <= tolerance * max(1.0, total.enorm()):
                return total
        raise ArithmeticError("the power series did not converge")

    def exp_by_taylor(self, tolerance: float = _EPS) -> "Multivector":
        """``exp(X/2^s)^(2^s)`` with ``|X/2^s| <= 1/2``."""
        m = self.enorm()
        if not math.isfinite(m):
            raise ValueError("the exponential needs finite coefficients")
        s = max(0, math.ceil(math.log2(2.0 * m))) if m > 0.5 else 0
        r = (self * math.ldexp(1.0, -s))._power_series(0, 1, lambda n: 1.0 / n, tolerance * 1e-3)
        for _ in range(s):
            r = r.gp(r)
        return r

    def sin(self, tolerance: float = _EPS) -> "Multivector":
        """``X - X³/3! + ...``."""
        return self._power_series(1, 2, lambda n: -1.0 / (2 * n * (2 * n + 1)), tolerance)

    def cos(self, tolerance: float = _EPS) -> "Multivector":
        """``1 - X²/2! + ...``."""
        return self._power_series(0, 2, lambda n: -1.0 / ((2 * n - 1) * 2 * n), tolerance)

    def sinh(self, tolerance: float = _EPS) -> "Multivector":
        """``X + X³/3! + ...``."""
        return self._power_series(1, 2, lambda n: 1.0 / (2 * n * (2 * n + 1)), tolerance)

    def cosh(self, tolerance: float = _EPS) -> "Multivector":
        """``1 + X²/2! + ...``."""
        return self._power_series(0, 2, lambda n: 1.0 / ((2 * n - 1) * 2 * n), tolerance)

    # -------------------------------------------------------- products as matrices

    def left_product_matrix(self, product: str = "gp", n: int | None = None) -> np.ndarray:
        """Matrix of ``Y -> product(X, Y)`` on arrays of :meth:`to_array`. ``product`` is a method name such as
        ``"gp"``, ``"op"``, ``"lcp"`` or ``"egp"``."""
        return self._product_matrix(n, lambda y: getattr(self, product)(y))

    def right_product_matrix(self, product: str = "gp", n: int | None = None) -> np.ndarray:
        """Matrix of ``Y -> product(Y, X)``."""
        return self._product_matrix(n, lambda y: getattr(y, product)(self))

    def _product_matrix(self, n: int | None, f) -> np.ndarray:
        n = self._dense_size(n)
        if n > _MAX_MATRIX:
            raise ValueError(f"product matrices are limited to {_MAX_MATRIX} basis vectors")
        m = np.zeros((1 << n, 1 << n))
        for j in range(1 << n):
            r = f(self._new({j: 1.0}))
            m[:, j] = r.to_array(n) if isinstance(r, Multivector) else np.eye(1, 1 << n)[0] * r
        return m

    # ----------------------------------------------------------------- comparisons

    def is_near_zero(self, tolerance: float = 1e-12) -> bool:
        """True if all coefficients are at most ``tolerance`` in magnitude (absolute)."""
        return all(abs(v) <= tolerance for v in self._terms.values())

    def isclose(self, other, rtol: float = 1e-9, atol: float = 1e-12) -> bool:
        """True if every coefficient differs by at most ``atol + rtol · |coefficient of other|``."""
        if isinstance(other, Multivector):
            if self._algebra != other._algebra:
                return False
        else:
            other = self._coerce(other)
        return all(
            abs(self._terms.get(k, 0.0) - other._terms.get(k, 0.0)) <= atol + rtol * abs(other._terms.get(k, 0.0))
            for k in self._terms.keys() | other._terms.keys()
        )

    def is_blade(self, tolerance: float = 1e-10) -> bool:
        """True if X is a k-vector that is the outer product of k vectors."""
        from .convert import blade_factors

        try:
            blade_factors(self, tolerance)
        except ValueError:
            return False
        return True

    def is_versor(self, tolerance: float = 1e-10) -> bool:
        """True if X has one parity, ``X ~X`` is a non-zero scalar, and X maps vectors to vectors."""
        if self.is_zero or not (self.is_even() or self.is_odd()):
            return False
        p = self.gp(self.reverse())
        s = p.scalar_part
        size = self.enorm_squared()
        if not abs(s) > tolerance * size or (p - s).enorm() > tolerance * size:
            return False
        for i in range(self._bits):
            y = self.gp(self._new({1 << i: 1.0})).gp(self.reverse())
            if (y - y.grade(1)).enorm() > tolerance * size:
                return False
        return True

    def __eq__(self, other: object) -> bool:
        if isinstance(other, numbers.Real):
            return self._terms == ({0: float(other)} if other else {})
        if not isinstance(other, Multivector):
            return NotImplemented
        return self._algebra == other._algebra and self._terms == other._terms

    __hash__ = None  # type: ignore[assignment]

    # ----------------------------------------------------------------- operators

    def _coerce(self, other) -> "Multivector":
        if isinstance(other, Multivector):
            if other._algebra is not self._algebra and other._algebra != self._algebra:
                raise ValueError("multivectors belong to different algebras")
            return other
        if isinstance(other, numbers.Real):
            return self._new({0: float(other)})
        raise TypeError(f"cannot combine Multivector with {type(other).__name__}")

    def _is_operand(self, other) -> bool:
        return isinstance(other, (Multivector, numbers.Real))

    def __add__(self, other) -> "Multivector":
        if not self._is_operand(other):
            return NotImplemented
        t = dict(self._terms)
        for k, v in self._coerce(other)._terms.items():
            t[k] = t.get(k, 0.0) + v
        return self._new(t)

    __radd__ = __add__

    def __sub__(self, other) -> "Multivector":
        if not self._is_operand(other):
            return NotImplemented
        t = dict(self._terms)
        for k, v in self._coerce(other)._terms.items():
            t[k] = t.get(k, 0.0) - v
        return self._new(t)

    def __rsub__(self, other) -> "Multivector":
        return -self + other

    def __neg__(self) -> "Multivector":
        return self._new({k: -v for k, v in self._terms.items()})

    def __pos__(self) -> "Multivector":
        return self

    def __mul__(self, other) -> "Multivector":
        if isinstance(other, Multivector):
            return self.gp(other)
        if isinstance(other, numbers.Real):
            s = float(other)
            return self._new({k: v * s for k, v in self._terms.items()})
        return NotImplemented

    def __rmul__(self, other) -> "Multivector":
        return self * other if isinstance(other, numbers.Real) else NotImplemented

    def __truediv__(self, other) -> "Multivector":
        if isinstance(other, numbers.Real):
            s = float(other)
            return self._new({k: v / s for k, v in self._terms.items()})
        return NotImplemented

    def __xor__(self, other) -> "Multivector":
        return self.op(other) if self._is_operand(other) else NotImplemented

    def __rxor__(self, other) -> "Multivector":
        return self * other if isinstance(other, numbers.Real) else NotImplemented

    def __or__(self, other) -> "Multivector":
        """``|`` is the left contraction."""
        return self.lcp(other) if self._is_operand(other) else NotImplemented

    def __ror__(self, other) -> "Multivector":
        return self * other if isinstance(other, numbers.Real) else NotImplemented

    def __invert__(self) -> "Multivector":
        """``~X`` is the reverse."""
        return self.reverse()

    # ------------------------------------------------------------------------ text

    def __repr__(self) -> str:
        terms = [f"{v:g}" + (f"*{_b.blade_name(sum(1 << i for i in idx))}" if idx else "") for idx, v in self]
        return "Multivector(" + (" + ".join(terms) if terms else "0") + ")"

    def to_latex(self, basis_subscripts: list[str] | None = None) -> str:
        r"""LaTeX text such as ``2 + 3 \boldsymbol{e}_{0,2}``."""
        parts = []
        for idx, v in self:
            name = ",".join(str(i) if basis_subscripts is None else basis_subscripts[i] for i in idx)
            sign = "-" if v < 0.0 else ("+" if parts else "")
            text = f"{abs(v):.10g}" + (rf" \boldsymbol{{e}}_{{{name}}}" if idx else "")
            parts.append(f"{sign} {text}" if parts else f"{sign}{text}")
        return " ".join(parts) if parts else "0"


__all__ = ["Multivector"]
