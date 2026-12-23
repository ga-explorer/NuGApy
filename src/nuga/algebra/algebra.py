"""The geometric algebra object: a metric plus factories for its elements (C# ``XGaFloat64Processor``)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import numpy as np

from . import basis as _b
from .form import QuadraticForm

if TYPE_CHECKING:  # pragma: no cover
    from .multivector import Multivector

_MAX_TABLE_DIMENSION = 7
_VECTOR_PAIRS = 48  # from this many pairs of terms on, NumPy is faster than a Python loop
_CHUNK = 1 << 21


class GeometricAlgebra:
    """A geometric (Clifford) algebra with sparse multivectors.

    There are two kinds of metric:

    * ``GeometricAlgebra(q, r)`` has an **unbounded** number of basis vectors, as in the C# library: indices
      ``0 .. q-1`` square to -1, ``q .. q+r-1`` square to 0, and all others to +1. Memory and time depend only on
      the number of stored terms.
    * :meth:`from_signature`, :meth:`from_diagonal`, :meth:`from_metric` and :meth:`from_space` have a fixed
      dimension and any symmetric metric matrix, in the coordinate order of the rest of NuGApy (positive
      directions first). The metric does not have to be diagonal: coefficients refer to the *outer-product* basis,
      and the geometric product follows from ``e_i X = e_i ∧ X + e_i ⌋ X``.

    Two algebras are equal if their metrics are equal, and only then can their elements be combined.
    """

    def __init__(self, q: int = 0, r: int = 0) -> None:
        if q < 0 or r < 0:
            raise ValueError("signature counts must be non-negative")
        self._form: QuadraticForm | None = None
        self._negative = (1 << q) - 1
        self._null = ((1 << r) - 1) << q
        self._scaled: dict[int, float] = {}
        self._key: tuple = ("unbounded", q, r)
        self._init_caches()

    def _init_caches(self) -> None:
        self._blade_products: dict[tuple[int, int], dict[int, float]] = {}
        self._table: np.ndarray | None = None

    # ------------------------------------------------------------------ factories

    @classmethod
    def from_form(cls, form: QuadraticForm) -> "GeometricAlgebra":
        """The algebra of a :class:`QuadraticForm`, in the same coordinates."""
        self = cls.__new__(cls)
        self._form = form
        self._negative = self._null = 0
        self._scaled = {}
        if form.is_diagonal:
            for i, d in enumerate(np.diag(form.metric).tolist()):
                if d == -1.0:
                    self._negative |= 1 << i
                elif d == 0.0:
                    self._null |= 1 << i
                elif d != 1.0:
                    self._scaled[i] = d
        self._key = ("form", form.metric.shape, form.metric.tobytes())
        self._init_caches()
        return self

    @classmethod
    def from_metric(cls, metric) -> "GeometricAlgebra":
        """Any symmetric metric matrix."""
        return cls.from_form(QuadraticForm(metric))

    @classmethod
    def from_diagonal(cls, diagonal: Sequence[float]) -> "GeometricAlgebra":
        """Metric ``diag(diagonal)`` with any real entries."""
        return cls.from_form(QuadraticForm.from_diagonal(diagonal))

    @classmethod
    def from_signature(cls, p: int, q: int = 0, r: int = 0) -> "GeometricAlgebra":
        """Metric ``diag(+1 * p, -1 * q, 0 * r)``."""
        return cls.from_form(QuadraticForm.from_signature(p, q, r))

    @classmethod
    def from_space(cls, space) -> "GeometricAlgebra":
        """The algebra of a quadratic space of ``nuga.spaces``, in the same coordinates."""
        metric = getattr(space, "metric_matrix", None)
        return cls.from_form(QuadraticForm(np.eye(space.dimensions) if metric is None else metric))

    @classmethod
    def euclidean(cls, dimension: int | None = None) -> "GeometricAlgebra":
        """All basis vectors square to +1. Without a dimension the basis is unbounded."""
        return cls() if dimension is None else cls.from_signature(dimension)

    @classmethod
    def projective(cls) -> "GeometricAlgebra":
        """``e0² = 0``, all others +1."""
        return cls(0, 1)

    @classmethod
    def conformal(cls) -> "GeometricAlgebra":
        """``e0² = -1``, all others +1. See :class:`nuga.algebra.ConformalSpace`."""
        return cls(1, 0)

    # ----------------------------------------------------------------- properties

    @property
    def form(self) -> QuadraticForm:
        """The bilinear form of an algebra of fixed dimension."""
        if self._form is None:
            raise ValueError("this algebra has an unbounded number of basis vectors and no metric matrix")
        return self._form

    @property
    def dimension(self) -> int | None:
        """Number of basis vectors, or ``None`` if it is unbounded."""
        return None if self._form is None else self._form.dimension

    @property
    def is_orthogonal(self) -> bool:
        """True if the metric is diagonal in the basis."""
        return self._form is None or self._form.is_diagonal

    def metric_matrix(self, n: int | None = None) -> np.ndarray:
        """Metric of the first n basis vectors."""
        n = self._size(n)
        if self._form is not None:
            return np.array(self._form.metric[:n, :n])
        return np.diag([self.square(i) for i in range(n)])

    def square(self, i: int) -> float:
        """``e_i²``."""
        self._check_index(i)
        if self._form is not None:
            return float(self._form.metric[i, i])
        return -1.0 if self._negative >> i & 1 else (0.0 if self._null >> i & 1 else 1.0)

    def _size(self, n: int | None) -> int:
        d = self.dimension
        if n is None:
            if d is None:
                raise ValueError("give the number of basis vectors, because this algebra has no fixed dimension")
            return d
        if n < 0 or (d is not None and n > d):
            raise ValueError(f"the number of basis vectors {n} is not between 0 and {d}")
        return n

    def _check_index(self, i: int) -> None:
        d = self.dimension
        if i < 0 or (d is not None and i >= d):
            raise IndexError(f"basis index {i} out of range for dimension {d}")

    def __eq__(self, other: object) -> bool:
        return self._key == other._key if isinstance(other, GeometricAlgebra) else NotImplemented

    def __hash__(self) -> int:
        return hash(self._key)

    def __repr__(self) -> str:
        if self._form is None:
            return f"GeometricAlgebra(q={self._key[1]}, r={self._key[2]})"
        return f"GeometricAlgebra(p={self._form.signature.p}, q={self._form.signature.q}, r={self._form.signature.r})"

    # ------------------------------------------------------------------- elements

    def multivector(self, terms: "Mapping[int, float] | Sequence[float] | np.ndarray") -> "Multivector":
        """From ``{blade: coefficient}`` with bit-mask blades, or from an array indexed by the bit mask."""
        from .multivector import Multivector

        return Multivector(self, terms)

    def zero(self) -> "Multivector":
        """The multivector 0."""
        return self.multivector({})

    def scalar(self, value: float) -> "Multivector":
        """A scalar as a multivector."""
        return self.multivector({0: float(value)})

    def vector(self, *coordinates) -> "Multivector":
        """``vector(1, 2, 3)`` or ``vector([1, 2, 3])``."""
        x = np.asarray(coordinates[0] if len(coordinates) == 1 and np.ndim(coordinates[0]) else coordinates, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError("vector coordinates must be one-dimensional")
        return self.multivector({1 << i: c for i, c in enumerate(x.tolist())})

    def vectors(self, matrix) -> list["Multivector"]:
        """One vector for each column of a matrix."""
        return [self.vector(c) for c in np.asarray(matrix, dtype=np.float64).T]

    def vector_term(self, i: int, value: float = 1.0) -> "Multivector":
        """``value * e_i``."""
        return self.blade_term([i], value)

    def blade_term(self, indices: Iterable[int], value: float = 1.0) -> "Multivector":
        """``value * e_{i1} ∧ e_{i2} ∧ ...`` for indices in the order given."""
        idx = list(indices)
        for i in idx:
            self._check_index(i)
        sign, blade = _b.blade_of(idx)
        return self.multivector({blade: sign * float(value)} if sign else {})

    def bivector(self, matrix) -> "Multivector":
        """From a skew matrix C, ``Σ_{i<j} C[i, j] e_i ∧ e_j``."""
        c = np.asarray(matrix, dtype=np.float64)
        if c.ndim != 2 or c.shape[0] != c.shape[1]:
            raise ValueError("a bivector needs a square skew-symmetric matrix")
        if np.any(np.abs(c + c.T) > 1e-12 * max(1.0, float(np.max(np.abs(c), initial=0.0)))):
            raise ValueError("matrix is not skew-symmetric")
        i, j = np.nonzero(np.triu(c, 1))
        return self.multivector({(1 << a) | (1 << b): 0.5 * (c[a, b] - c[b, a]) for a, b in zip(i.tolist(), j.tolist())})

    def pseudoscalar(self, n: int | None = None) -> "Multivector":
        """``e_0 ∧ ... ∧ e_{n-1}``."""
        return self.multivector({(1 << self._size(n)) - 1: 1.0})

    def pseudoscalar_inverse(self, n: int | None = None) -> "Multivector":
        """``I⁻¹``; raises for a degenerate metric."""
        return self.pseudoscalar(n).versor_inverse()

    def outer_product(self, factors: Iterable["Multivector"]) -> "Multivector":
        """The wedge of all factors, 1 for an empty list."""
        result = self.scalar(1.0)
        for f in factors:
            result = result.op(f)
        return result

    def geometric_product(self, factors: Iterable["Multivector"]) -> "Multivector":
        """The geometric product of all factors, 1 for an empty list."""
        result = self.scalar(1.0)
        for f in factors:
            result = result.gp(f)
        return result

    # --------------------------------------------------------------------- random

    def random_vector(self, rng: np.random.Generator, n: int | None = None) -> "Multivector":
        """A vector with coordinates uniform on [-1, 1]."""
        return self.vector(rng.uniform(-1.0, 1.0, self._size(n)))

    def random_k_vector(self, rng: np.random.Generator, grade: int, n: int | None = None) -> "Multivector":
        """All coefficients of one grade, uniform on [-1, 1]. Not a blade in general."""
        from itertools import combinations

        blades = [sum(1 << i for i in c) for c in combinations(range(self._size(n)), grade)]
        return self.multivector(dict(zip(blades, rng.uniform(-1.0, 1.0, len(blades)).tolist())))

    def random_blade(self, rng: np.random.Generator, grade: int, n: int | None = None) -> "Multivector":
        """The outer product of random vectors."""
        return self.outer_product([self.random_vector(rng, n) for _ in range(grade)])

    def random_multivector(self, rng: np.random.Generator, n: int | None = None) -> "Multivector":
        """All coefficients of all grades uniform on [-1, 1]."""
        return self.multivector(rng.uniform(-1.0, 1.0, 1 << self._size(n)))

    # ----------------------------------------------------------- product kernels

    def _terms_product(self, kind: str, x: "Multivector", y: "Multivector", euclidean: bool,
                       commuting: bool | None = None) -> dict[int, float]:
        """Terms of a product. ``commuting`` keeps only the pairs of basis blades that commute (True) or
        anti-commute (False), which gives the anti-commutator and the commutator without cancellation."""
        a, b = x._terms, y._terms
        if not a or not b:
            return {}
        if not euclidean and kind != "op" and not self.is_orthogonal:
            return self._general_product(kind, x, y)
        if kind == "sp":
            return self._scalar_product(a, b, euclidean)
        metric_free = euclidean or kind == "op"
        if len(a) * len(b) >= _VECTOR_PAIRS and max(x._bits, y._bits) <= 62:
            return self._vectorized_product(kind, x, y, metric_free, commuting)
        out: dict[int, float] = {}
        neg, null, scaled = (0, 0, None) if metric_free else (self._negative, self._null, self._scaled)
        for ia, va in a.items():
            mask = _b.swap_parity_mask(ia)
            for ib, vb in b.items():
                common = ia & ib
                if common & null or not _b.is_product_term(kind, ia, ib):
                    continue
                if commuting is not None and commuting == bool((ia.bit_count() * ib.bit_count() - common.bit_count()) & 1):
                    continue
                v = va * vb
                if ((mask & ib).bit_count() + (common & neg).bit_count()) & 1:
                    v = -v
                if scaled:
                    for i in _b.iterate_indices(common):
                        v *= scaled.get(i, 1.0)
                k = ia ^ ib
                out[k] = out.get(k, 0.0) + v
        return out

    def _scalar_product(self, a: dict[int, float], b: dict[int, float], euclidean: bool) -> dict[int, float]:
        if len(a) > len(b):
            a, b = b, a
        values = []
        for k, va in a.items():
            vb = b.get(k)
            if vb is None:
                continue
            w = float(_b.reverse_sign(k.bit_count()))
            values.append(va * vb * (w if euclidean else w * self._blade_square(k)))
        return {0: math.fsum(values)} if values else {}

    def _blade_square(self, blade: int) -> float:
        """Product of the squares of the basis vectors of a blade, for a diagonal metric."""
        if blade & self._null:
            return 0.0
        w = -1.0 if (blade & self._negative).bit_count() & 1 else 1.0
        if self._scaled:
            for i in _b.iterate_indices(blade):
                w *= self._scaled.get(i, 1.0)
        return w

    def _vectorized_product(self, kind, x, y, metric_free, commuting) -> dict[int, float]:
        ia, va = x._arrays()
        ib, vb = y._arrays()
        mask = ia >> 1
        shift = 1
        while shift < 64:
            mask = mask ^ (mask >> shift)
            shift <<= 1
        rows = max(1, _CHUNK // len(ib))
        ids_out, values_out = [], []
        for start in range(0, len(ia), rows):
            a = ia[start:start + rows, None]
            common = a & ib
            parity = np.bitwise_count(mask[start:start + rows, None] & ib)
            if kind == "gp":
                keep = None
            elif kind == "op":
                keep = common == 0
            elif kind == "lcp":
                keep = common == a
            elif kind == "rcp":
                keep = common == ib
            else:
                keep = (common == a) | (common == ib)
                if kind == "hip":
                    keep &= (a != 0) & (ib != 0)
            if commuting is not None:
                odd = (np.bitwise_count(a) * np.bitwise_count(ib) - np.bitwise_count(common)) & 1
                keep = (odd == (0 if commuting else 1)) if keep is None else keep & (odd == (0 if commuting else 1))
            v = va[start:start + rows, None] * vb
            if not metric_free:
                low = (1 << 62) - 1
                if self._null & low:
                    alive = (common & (self._null & low)) == 0
                    keep = alive if keep is None else keep & alive
                if self._negative & low:
                    parity = parity + np.bitwise_count(common & (self._negative & low))
                for i, d in self._scaled.items():
                    v = np.where(common >> i & 1, v * d, v)
            v = np.where(parity & 1, -v, v)
            ids = a ^ ib
            if keep is None:
                ids_out.append(ids.ravel())
                values_out.append(v.ravel())
            else:
                ids_out.append(ids[keep])
                values_out.append(v[keep])
        ids, v = np.concatenate(ids_out), np.concatenate(values_out)
        if ids.size == 0:
            return {}
        if max(x._bits, y._bits) <= 16:
            total = np.bincount(ids, weights=v)
            keys = np.nonzero(total)[0]
            return dict(zip(keys.tolist(), total[keys].tolist()))
        keys, inverse = np.unique(ids, return_inverse=True)
        return dict(zip(keys.tolist(), np.bincount(inverse, weights=v).tolist()))

    # A metric that is not diagonal -------------------------------------------------------------------

    def _general_product(self, kind: str, x: "Multivector", y: "Multivector") -> dict[int, float]:
        n = self.dimension
        if n <= _MAX_TABLE_DIMENSION and kind == "gp" and len(x._terms) * len(y._terms) > (1 << n):
            c = np.einsum("a,akc,c->k", x.to_array(n), self._geometric_table(), y.to_array(n), optimize=["einsum_path", (0, 1), (0, 1)])
            return dict(enumerate(c.tolist()))
        out: dict[int, float] = {}
        for ia, va in x._terms.items():
            for ib, vb in y._terms.items():
                grade = None
                if kind != "gp":
                    grade = _b.product_grade(kind, ia.bit_count(), ib.bit_count())
                    if grade is None:
                        continue
                w = va * vb
                for k, c in self._blade_product(ia, ib).items():
                    if grade is None or k.bit_count() == grade:
                        out[k] = out.get(k, 0.0) + w * c
        return out

    def _contract_basis_vector(self, i: int, blade: int) -> dict[int, float]:
        """``e_i ⌋ e_B``."""
        row = self._form.metric[i]
        out, sign = {}, 1.0
        for b in _b.iterate_indices(blade):
            m = float(row[b])
            if m != 0.0:
                out[blade ^ (1 << b)] = sign * m
            sign = -sign
        return out

    def _blade_product(self, a: int, b: int) -> dict[int, float]:
        """``e_A e_B`` by the recursion ``(e_i ∧ R) X = e_i (R X) - (e_i ⌋ R) X``."""
        if a == 0:
            return {b: 1.0}
        if b == 0:
            return {a: 1.0}
        key = (a, b)
        hit = self._blade_products.get(key)
        if hit is not None:
            return hit
        low = a & -a
        i, rest = low.bit_length() - 1, a ^ low
        out: dict[int, float] = {}
        for k, c in self._blade_product(rest, b).items():
            if not k & low:
                t = k | low
                out[t] = out.get(t, 0.0) + _b.op_sign(low, k) * c
            for t, m in self._contract_basis_vector(i, k).items():
                out[t] = out.get(t, 0.0) + m * c
        for r, m in self._contract_basis_vector(i, rest).items():
            for t, c in self._blade_product(r, b).items():
                out[t] = out.get(t, 0.0) - m * c
        out = {k: v for k, v in out.items() if v != 0.0}
        self._blade_products[key] = out
        return out

    def _geometric_table(self) -> np.ndarray:
        """``t[A, K, C]``: the coefficient of ``e_K`` in ``e_A e_C``."""
        if self._table is None:
            size = 1 << self.dimension
            t = np.zeros((size, size, size))
            for a in range(size):
                for c in range(size):
                    for k, v in self._blade_product(a, c).items():
                        t[a, k, c] = v
            self._table = t
        return self._table


def as_algebra(space) -> GeometricAlgebra:
    """A :class:`GeometricAlgebra` from itself, a :class:`QuadraticForm` or a space of ``nuga.spaces``."""
    if isinstance(space, GeometricAlgebra):
        return space
    if isinstance(space, QuadraticForm):
        cached = _FORM_ALGEBRAS.get(space)
        if cached is None:
            if len(_FORM_ALGEBRAS) >= 32:
                _FORM_ALGEBRAS.pop(next(iter(_FORM_ALGEBRAS)))
            cached = _FORM_ALGEBRAS[space] = GeometricAlgebra.from_form(space)
        return cached
    if hasattr(space, "dimensions"):
        return GeometricAlgebra.from_space(space)
    raise TypeError(f"cannot make a geometric algebra from {type(space).__name__}")


_FORM_ALGEBRAS: dict[QuadraticForm, GeometricAlgebra] = {}
