"""Double-double oracle arithmetic: a stand-in for GAFL ``Float128``, ``Float128Complex`` and ``Float128Matrix``.

The C# oracle evaluators compute their ground truth in GAFL's double-double type (about 106 significant bits). That
type is not part of the QuadraticSpaces folder, so this module provides the same operations on an mpmath context with
a 106-bit mantissa. The oracle's own error is then about κ·1e-32, sixteen orders of magnitude below the double
precision errors being measured, which is the property the harness relies on.

Scalars are ``mpf`` / ``mpc`` values of :data:`ctx`; matrices are :class:`DDMatrix`, a thin wrapper around a NumPy
object array of such scalars. Methods keep the C# names in snake_case.

Assumed definitions (the GAFL sources are not in the folder; inferred from how the harness uses them):

* ``relative_distance(a, t)`` = ‖a − t‖_F / ‖t‖_F, or ‖a‖_F when t = 0.
* ``orthonormalize`` is rank revealing: modified Gram–Schmidt with one re-orthogonalisation pass that drops a column
  whose remaining norm is at most 1e-20 of its own norm (the threshold of ``RankAndNullspace``); scaling one column
  does not change which other columns are kept.
* ``span_distance(a, b)`` = ‖Q_a − Q_b·(Q_bᵀ·Q_a)‖₂ = sine of the largest principal angle between the spans, with
  +∞ when the spans have different dimensions.
* ``containment_residual(s, q)`` = ‖q − Q_s·(Q_sᵀ·q)‖_F / ‖q‖_F.
* ``principal_log`` is the real part of mpmath's principal ``logm`` (the callers only ask for it when no eigenvalue
  lies on the closed negative real axis, so the imaginary part is round-off).
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import mpmath
import numpy as np

ctx = mpmath.MPContext()
ctx.prec = 106

ZERO = ctx.mpf(0)
ONE = ctx.mpf(1)

_mpf_type = type(ZERO)
_mpc_type = type(ctx.mpc(0))


# ---------------------------------------------------------------------------------------------------------------------
# Scalars
# ---------------------------------------------------------------------------------------------------------------------

def dd(x) -> "mpmath.mpf":
    """A double-double scalar with exactly the value of ``x`` (a float, int or mpf)."""
    if isinstance(x, _mpf_type) and x.context is ctx:
        return x
    return ctx.mpf(x)


def ddc(re, im=0.0):
    return ctx.mpc(dd(re), dd(im))


def from_complex(z: complex):
    return ctx.mpc(z.real, z.imag)


def hi(x) -> float:
    """The leading double of a double-double value (``Float128.High``): the value rounded to the nearest double."""
    return float(x)


def to_double(x) -> float:
    return float(x)


def is_zero(x) -> bool:
    return x == 0


def is_finite(x) -> bool:
    if isinstance(x, _mpc_type):
        return ctx.isfinite(x.real) and ctx.isfinite(x.imag)
    return bool(ctx.isfinite(x))


def dd_abs(x):
    return abs(x)


def dd_sqrt(x):
    return ctx.sqrt(x)


def inv_sqrt(x):
    return ONE / ctx.sqrt(x)


def sign(x) -> int:
    return 0 if x == 0 else (1 if x > 0 else -1)


def abs_double(z) -> float:
    return float(abs(z))


def abs_squared(z):
    if isinstance(z, _mpc_type):
        return z.real * z.real + z.imag * z.imag
    return z * z


def re(z):
    return z.real if isinstance(z, _mpc_type) else z


def im(z):
    return z.imag if isinstance(z, _mpc_type) else ZERO


def conj(z):
    return ctx.conj(z) if isinstance(z, _mpc_type) else z


def describe(x) -> str:
    if isinstance(x, _mpc_type):
        return f"{ctx.nstr(x.real, 17)}{'+' if x.imag >= 0 else '-'}{ctx.nstr(abs(x.imag), 17)}i"
    return ctx.nstr(x, 17)


PI = ctx.pi


# ---------------------------------------------------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------------------------------------------------

def _to_object(values) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    out = np.empty(a.shape, dtype=object)
    flat_in = a.ravel()
    flat_out = out.ravel()
    for i in range(flat_in.size):
        flat_out[i] = ctx.mpf(float(flat_in[i]))
    return out


def _zeros(rows: int, cols: int) -> np.ndarray:
    out = np.empty((rows, cols), dtype=object)
    out.fill(ZERO)
    return out


class DDMatrix:
    """A dense matrix of double-double scalars (``Float128Matrix``). Vectors are n×1 matrices."""

    __slots__ = ("a",)

    def __init__(self, rows_or_array, cols: int | None = None):
        if cols is not None:
            self.a = _zeros(int(rows_or_array), int(cols))
        else:
            arr = rows_or_array
            if not isinstance(arr, np.ndarray) or arr.dtype != object:
                raise TypeError("DDMatrix expects an object array; use DDMatrix.from_real")
            if arr.ndim != 2:
                raise ValueError("DDMatrix expects a 2-D array")
            self.a = arr

    # -- construction ------------------------------------------------------------------------------------------------

    @staticmethod
    def from_real(m) -> "DDMatrix":
        m = np.asarray(m, dtype=float)
        if m.ndim == 1:
            m = m.reshape(-1, 1)
        return DDMatrix(_to_object(m))

    @staticmethod
    def from_vector(v) -> "DDMatrix":
        return DDMatrix(_to_object(np.asarray(v, dtype=float).reshape(-1, 1)))

    @staticmethod
    def from_values(values: Sequence[Sequence]) -> "DDMatrix":
        rows = len(values)
        cols = len(values[0]) if rows else 0
        out = _zeros(rows, cols)
        for i in range(rows):
            for j in range(cols):
                out[i, j] = dd(values[i][j])
        return DDMatrix(out)

    @staticmethod
    def from_columns(columns: Sequence["DDMatrix"], rows: int | None = None) -> "DDMatrix":
        if not columns:
            return DDMatrix(rows or 0, 0)
        return DDMatrix(np.hstack([c.a for c in columns]))

    @staticmethod
    def identity(n: int) -> "DDMatrix":
        out = _zeros(n, n)
        for i in range(n):
            out[i, i] = ONE
        return DDMatrix(out)

    @staticmethod
    def zeros(rows: int, cols: int) -> "DDMatrix":
        return DDMatrix(rows, cols)

    def copy(self) -> "DDMatrix":
        return DDMatrix(self.a.copy())

    # -- shape and access --------------------------------------------------------------------------------------------

    @property
    def rows(self) -> int:
        return self.a.shape[0]

    @property
    def columns(self) -> int:
        return self.a.shape[1]

    @property
    def shape(self):
        return self.a.shape

    def __getitem__(self, idx):
        return self.a[idx]

    def __setitem__(self, idx, value):
        self.a[idx] = dd(value) if not isinstance(value, _mpc_type) else value

    def column(self, j: int) -> "DDMatrix":
        return DDMatrix(self.a[:, j:j + 1].copy())

    def set_column(self, j: int, v: "DDMatrix") -> None:
        self.a[:, j] = v.a[:, 0]

    def sub_columns(self, start: int, count: int) -> "DDMatrix":
        return DDMatrix(self.a[:, start:start + count].copy())

    def sub_matrix(self, r0: int, nr: int, c0: int, nc: int) -> "DDMatrix":
        return DDMatrix(self.a[r0:r0 + nr, c0:c0 + nc].copy())

    def append(self, other: "DDMatrix") -> "DDMatrix":
        """Columns of this matrix followed by the columns of ``other``."""
        return DDMatrix(np.hstack([self.a, other.a]))

    def entries(self) -> list:
        return list(self.a.ravel(order="F"))

    # -- arithmetic --------------------------------------------------------------------------------------------------

    def transpose(self) -> "DDMatrix":
        return DDMatrix(self.a.T.copy())

    @property
    def T(self) -> "DDMatrix":
        return self.transpose()

    def __add__(self, other: "DDMatrix") -> "DDMatrix":
        return DDMatrix(self.a + other.a)

    def __sub__(self, other: "DDMatrix") -> "DDMatrix":
        return DDMatrix(self.a - other.a)

    def __neg__(self) -> "DDMatrix":
        return DDMatrix(-self.a)

    def __mul__(self, other):
        if isinstance(other, DDMatrix):
            return self.matmul(other)
        return self.scale(other)

    def __rmul__(self, other):
        return self.scale(other)

    def __matmul__(self, other: "DDMatrix") -> "DDMatrix":
        return self.matmul(other)

    def __truediv__(self, s):
        s = dd(s) if not isinstance(s, (_mpf_type, _mpc_type)) else s
        return DDMatrix(self.a / s)

    def matmul(self, other: "DDMatrix") -> "DDMatrix":
        if self.columns != other.rows:
            raise ValueError(f"shape mismatch {self.shape} * {other.shape}")
        if self.columns == 0:
            return DDMatrix(self.rows, other.columns)
        return DDMatrix(self.a.dot(other.a))

    def scale(self, s) -> "DDMatrix":
        s = dd(s) if not isinstance(s, (_mpf_type, _mpc_type)) else s
        return DDMatrix(self.a * s)

    def map(self, f: Callable) -> "DDMatrix":
        out = np.empty(self.a.shape, dtype=object)
        flat_in = self.a.ravel()
        flat_out = out.ravel()
        for i in range(flat_in.size):
            flat_out[i] = f(flat_in[i])
        return DDMatrix(out)

    # -- norms -------------------------------------------------------------------------------------------------------

    def frobenius_norm_squared(self):
        s = ZERO
        for x in self.a.ravel():
            s += abs_squared(x)
        return s

    def frobenius_norm(self):
        return ctx.sqrt(self.frobenius_norm_squared())

    @property
    def norm(self) -> float:
        """‖A‖_F as a double (``Float128Matrix.Norm``)."""
        return float(self.frobenius_norm())

    def max_abs(self) -> float:
        return max((float(abs(x)) for x in self.a.ravel()), default=0.0)

    def is_finite(self) -> bool:
        return all(is_finite(x) for x in self.a.ravel())

    # -- conversion --------------------------------------------------------------------------------------------------

    def to_real(self) -> np.ndarray:
        out = np.empty(self.a.shape, dtype=float)
        flat_in = self.a.ravel()
        flat_out = out.ravel()
        for i in range(flat_in.size):
            flat_out[i] = float(flat_in[i])
        return out

    def to_real_vector(self) -> np.ndarray:
        return self.to_real().reshape(-1)

    def to_column_major_array(self) -> np.ndarray:
        return self.to_real().ravel(order="F")

    def _mp(self):
        return ctx.matrix(self.a.tolist()) if self.a.size else ctx.matrix(self.rows, self.columns)

    @staticmethod
    def _from_mp(m, real: bool = True) -> "DDMatrix":
        out = np.empty((m.rows, m.cols), dtype=object)
        for i in range(m.rows):
            for j in range(m.cols):
                v = m[i, j]
                out[i, j] = v.real if real and isinstance(v, _mpc_type) else v
        return DDMatrix(out)

    def __repr__(self) -> str:
        return f"DDMatrix({self.rows}x{self.columns}: {np.array2string(self.to_real(), precision=6)})"

    __str__ = __repr__

    # -- linear algebra ----------------------------------------------------------------------------------------------

    def determinant(self):
        if self.rows != self.columns:
            raise ValueError("determinant of a non-square matrix")
        if self.rows == 0:
            return ONE
        return ctx.det(self._mp())

    def inverse(self) -> "DDMatrix":
        if self.rows == 0:
            return DDMatrix(0, 0)
        return DDMatrix._from_mp(ctx.inverse(self._mp()))

    def solve(self, b: "DDMatrix") -> "DDMatrix":
        """X with A·X = B (A square)."""
        if self.rows == 0:
            return DDMatrix(0, b.columns)
        a = self._mp()
        cols = []
        for j in range(b.columns):
            x = ctx.lu_solve(a, ctx.matrix(b.a[:, j].tolist()))
            cols.append([x[i] for i in range(x.rows)])
        out = np.empty((self.columns, b.columns), dtype=object)
        for j, c in enumerate(cols):
            for i, v in enumerate(c):
                out[i, j] = v
        return DDMatrix(out)

    def orthonormalize(self, relative_tolerance: float = 1e-20) -> "DDMatrix":
        """Rank-revealing modified Gram–Schmidt with re-orthogonalisation; dependent columns are dropped."""
        n, m = self.shape
        if m == 0:
            return DDMatrix(n, 0)
        q: list[np.ndarray] = []
        for j in range(m):
            v = self.a[:, j].copy()
            s0 = ZERO
            for i in range(n):
                s0 += v[i] * v[i]
            scale = float(ctx.sqrt(s0))
            for _ in range(2):
                for u in q:
                    c = ZERO
                    for i in range(n):
                        c += u[i] * v[i]
                    v = v - u * c
            s = ZERO
            for i in range(n):
                s += v[i] * v[i]
            norm = ctx.sqrt(s)
            if not (float(norm) > relative_tolerance * scale) or scale == 0.0:
                continue
            q.append(v / norm)
        if not q:
            return DDMatrix(n, 0)
        return DDMatrix(np.column_stack(q))

    # -- matrix functions --------------------------------------------------------------------------------------------

    @staticmethod
    def exp(a: "DDMatrix") -> "DDMatrix":
        if a.rows == 0:
            return DDMatrix(0, 0)
        return DDMatrix._from_mp(ctx.expm(a._mp()))

    @staticmethod
    def principal_log(a: "DDMatrix") -> "DDMatrix":
        if a.rows == 0:
            return DDMatrix(0, 0)
        return DDMatrix._from_mp(ctx.logm(a._mp()), real=True)

    # -- distances ---------------------------------------------------------------------------------------------------

    @staticmethod
    def relative_distance(a: "DDMatrix", t: "DDMatrix") -> float:
        if a.shape != t.shape:
            return math.inf
        d = float((a - t).frobenius_norm())
        s = float(t.frobenius_norm())
        return d / s if s > 0.0 else d

    @staticmethod
    def span_distance(a: "DDMatrix", b: "DDMatrix") -> float:
        qa = a.orthonormalize()
        qb = b.orthonormalize()
        if qa.columns != qb.columns:
            return math.inf
        if qa.columns == 0:
            return 0.0
        r = qa - qb * (qb.transpose() * qa)
        return _spectral_norm(r)

    @staticmethod
    def containment_residual(s: "DDMatrix", q: "DDMatrix") -> float:
        qs = s.orthonormalize()
        nq = float(q.frobenius_norm())
        if nq == 0.0:
            return 0.0
        r = q - qs * (qs.transpose() * q) if qs.columns else q
        return float(r.frobenius_norm()) / nq


def _spectral_norm(r: DDMatrix) -> float:
    """Largest singular value, through the eigenvalues of rᵀr (enough accuracy for a distance in doubles)."""
    if r.size_zero():
        return 0.0
    g = (r.transpose() * r).to_real()
    w = np.linalg.eigvalsh(g)
    return float(math.sqrt(max(float(w[-1]), 0.0)))


def _size_zero(self: DDMatrix) -> bool:
    return self.a.size == 0


DDMatrix.size_zero = _size_zero  # type: ignore[attr-defined]


def dd_matrix(x) -> DDMatrix:
    """Coerce a NumPy matrix / vector or a DDMatrix into a DDMatrix."""
    if isinstance(x, DDMatrix):
        return x
    return DDMatrix.from_real(x)


def hstack(blocks: Iterable[DDMatrix], rows: int) -> DDMatrix:
    blocks = list(blocks)
    if not blocks:
        return DDMatrix(rows, 0)
    return DDMatrix(np.hstack([b.a for b in blocks]))
