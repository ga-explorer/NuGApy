"""Port of ``QuadraticSpacesUtils``: small numerical kernels.

The C# kernels work on column-major ``double[]`` arrays and SIMD lanes. Here
they take NumPy arrays. Plain dot products use NumPy (BLAS); the compensated
kernels (``*2`` variants, Neumaier sums) are explicit loops with ``math.fma``
so that their error bounds hold.
"""

from __future__ import annotations

import math

import numpy as np

MACHINE_EPSILON = 2.220446049250313e-16
INV_SQRT2 = 0.70710678118654752440


def real_array(x, copy: bool = False) -> np.ndarray:
    """A float64 array. Complex input raises ``TypeError``, because NumPy would drop the imaginary parts."""
    if np.iscomplexobj(x):
        raise TypeError("complex input is not supported. For derivatives use nuga.calculus instead of a complex step.")
    return np.array(x, dtype=np.float64) if copy else np.asarray(x, dtype=np.float64)


def as_vector(v, n: int | None = None) -> np.ndarray:
    x = real_array(v)
    if x.ndim == 2 and 1 in x.shape:
        x = x.reshape(-1)
    if x.ndim != 1:
        raise ValueError(f"expected a vector, got shape {x.shape}")
    if n is not None and x.shape[0] != n:
        raise ValueError("Vector dimension mismatch.")
    return x


def as_matrix(m, rows: int | None = None, cols: int | None = None) -> np.ndarray:
    x = real_array(m)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2:
        raise ValueError(f"expected a matrix, got shape {x.shape}")
    if rows is not None and x.shape[0] != rows:
        raise ValueError(f"expected {rows} rows, got {x.shape[0]}")
    if cols is not None and x.shape[1] != cols:
        raise ValueError(f"expected {cols} columns, got {x.shape[1]}")
    return x


def lane_reduce(products: np.ndarray) -> np.ndarray:
    """Sum along the last axis in the fixed lane order of the C# kernels.

    Element ``i`` goes to lane ``i mod 4`` (sequential accumulation per lane), the lanes are combined as
    ``(l0 + l1) + (l2 + l3)`` and the last ``n mod 4`` terms are added one at a time. The result is
    bit-identical to ``QuadraticSpacesUtils.Dot`` on any CPU.
    """
    p = np.asarray(products, dtype=np.float64)
    n = p.shape[-1]
    m = n // 4
    lead = p.shape[:-1]
    if m > 0:
        head = p[..., : 4 * m].reshape(lead + (m, 4))
        # numpy.cumsum is strictly sequential, so the last row holds each lane's running sum
        lanes = np.cumsum(head, axis=-2)[..., -1, :] + 0.0
        total = (lanes[..., 0] + lanes[..., 1]) + (lanes[..., 2] + lanes[..., 3])
    else:
        total = np.zeros(lead)
    for i in range(4 * m, n):
        total = total + p[..., i]
    return total


def lane_dot_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``R[i, j] = lane_reduce(x[:, i] * y[:, j])`` for ``x`` (n × k1) and ``y`` (n × k2).

    Bit-identical to ``lane_reduce(x.T[:, None, :] * y.T[None, :, :])`` but accumulates the four
    k1 × k2 lane matrices row group by row group, in the same sequential order as the ``cumsum`` of
    ``lane_reduce``, so the memory is O(k1·k2) instead of O(k1·k2·n) (134 MB plus a copy at
    n = k = 256).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.shape[0]
    k1, k2 = x.shape[1], y.shape[1]
    m = n // 4
    if m > 0:
        lanes = [np.multiply.outer(x[l], y[l]) for l in range(4)]
        for g in range(1, m):
            base = 4 * g
            for l in range(4):
                lanes[l] = lanes[l] + np.multiply.outer(x[base + l], y[base + l])
        lanes = [lane + 0.0 for lane in lanes]
        total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
    else:
        total = np.zeros((k1, k2))
    for i in range(4 * m, n):
        total = total + np.multiply.outer(x[i], y[i])
    return total


def dot(a, b) -> float:
    """Σ aᵢbᵢ in the fixed lane order (bit-identical to the C# ``Dot`` kernel)."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError("Vector lengths differ.")
    return float(lane_reduce(a * b))


def diagonal_dot(a, b, d) -> float:
    """Σ aᵢ(dᵢbᵢ) in the fixed lane order."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    d = np.asarray(d, dtype=np.float64).ravel()
    if a.shape != b.shape or a.shape != d.shape:
        raise ValueError("Vector lengths differ.")
    return float(lane_reduce(a * (d * b)))


def apply_witt_metric(x, null_pairs: int, tail_sign: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.empty_like(x)
    p = 2 * null_pairs
    y[0:p:2] = x[1:p:2]
    y[1:p:2] = x[0:p:2]
    y[p:] = tail_sign * x[p:]
    return y


def symmetric_congruence(q: np.ndarray, d) -> np.ndarray:
    """``Q diag(d) Q^T``, exactly symmetric."""
    r = (q * np.asarray(d)) @ q.T
    return symmetrize(r)


def symmetrize(a: np.ndarray) -> np.ndarray:
    """Copy of ``a`` whose upper triangle mirrors the lower one exactly."""
    a = np.array(a, dtype=np.float64)
    iu = np.triu_indices(a.shape[0], 1)
    a[iu] = a.T[iu]
    return a


def column_norms(a: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("ij,ij->j", a, a))


def max_abs(values) -> float:
    v = np.asarray(values, dtype=np.float64)
    return float(np.max(np.abs(v))) if v.size else 0.0


def is_near_skew_symmetric(a: np.ndarray, relative_tolerance: float) -> bool:
    a = np.asarray(a, dtype=np.float64)
    m = max_abs(a)
    if not math.isfinite(m):
        return False
    if m == 0.0:
        return True
    return bool(np.all(np.abs(a + a.T) <= relative_tolerance * m))


def neumaier_sum(values) -> float:
    s = 0.0
    c = 0.0
    for v in values:
        v = float(v)
        t = s + v
        if abs(s) >= abs(v):
            c += (s - t) + v
        else:
            c += (v - t) + s
        s = t
    return s + c


def determinant_2x2_symmetric(a: float, d: float, b: float) -> float:
    w = b * b
    e = math.fma(-b, b, w)
    f = math.fma(a, d, -w)
    return f + e


def sinc(x: float) -> float:
    return 1.0 if x == 0.0 else math.sin(x) / x


def sinhc(x: float) -> float:
    if x == 0.0:
        return 1.0
    try:
        return math.sinh(x) / x
    except OverflowError:  # .NET Math.Sinh returns ±inf
        return math.inf


def safe_norm(x) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    s = float(np.dot(x, x))
    if math.isfinite(s) and s > 1e-280:
        return math.sqrt(s)
    scale = max_abs(x)
    if not (scale > 0.0) or not math.isfinite(scale):
        return scale
    r = x / scale
    return scale * math.sqrt(float(np.dot(r, r)))


def symmetric_gram(b: np.ndarray, mb: np.ndarray) -> np.ndarray:
    """Gram matrix ``G[i, j] = Dot(MB[:, i], B[:, j])`` for ``j <= i``, mirrored (exactly symmetric, lane order)."""
    b = np.asarray(b, dtype=np.float64)
    mb = np.asarray(mb, dtype=np.float64)
    k = b.shape[1]
    if k == 0:
        return np.zeros((0, 0))
    full = lane_dot_matrix(mb, b)
    lower = np.tril(full)
    return lower + np.tril(full, -1).T


def symmetric_outer_gram(b: np.ndarray) -> np.ndarray:
    """``B B^T``, exactly symmetric."""
    return symmetrize(b @ b.T)


def symmetric_spectral_function(v: np.ndarray, f) -> np.ndarray:
    """``V diag(f) V^T``, exactly symmetric."""
    return symmetric_congruence(v, f)


def determinant_sign_in_place(m: np.ndarray, pivot_tolerance: float) -> tuple[int, float]:
    """Sign and log|det| by Gaussian elimination with partial pivoting.

    Returns ``(0, -inf)`` when a pivot column has no entry above the tolerance.
    """
    a = np.array(m, dtype=np.float64)
    n = a.shape[0]
    sign = 1
    log_abs = 0.0
    for col in range(n):
        p = col + int(np.argmax(np.abs(a[col:, col])))
        piv = abs(a[p, col])
        if not (piv > pivot_tolerance):
            return 0, -math.inf
        if p != col:
            a[[col, p], col:] = a[[p, col], col:]
            sign = -sign
        pivot = a[col, col]
        log_abs += math.log(abs(pivot))
        if pivot < 0.0:
            sign = -sign
        factors = a[col + 1 :, col] / pivot
        a[col + 1 :, col + 1 :] -= np.outer(factors, a[col, col + 1 :])
    return sign, log_abs


def two_product(a: float, b: float) -> tuple[float, float]:
    p = a * b
    return p, math.fma(a, b, -p)


def diagonal_dot2(a, b, d) -> float:
    """Compensated ``sum a_i d_i b_i`` (Ogita-Rump-Oishi Dot2 with FMA)."""
    s = 0.0
    c = 0.0
    for ai, bi, di in zip(np.asarray(a, float), np.asarray(b, float), np.asarray(d, float)):
        db = di * bi
        p = ai * db
        pe = math.fma(ai, db, -p)
        nxt = s + p
        z = nxt - s
        c += (s - (nxt - z)) + (p - z) + pe
        s = nxt
    return s + c


def dot2(a, b) -> float:
    """Compensated dot product (Dot2)."""
    s = 0.0
    c = 0.0
    for ai, bi in zip(np.asarray(a, float).ravel(), np.asarray(b, float).ravel()):
        p = ai * bi
        pe = math.fma(ai, bi, -p)
        nxt = s + p
        z = nxt - s
        c += (s - (nxt - z)) + (p - z) + pe
        s = nxt
    return s + c


def diagonal_distance_squared2(a, b, d) -> float:
    s = 0.0
    c = 0.0
    for ai, bi, di in zip(np.asarray(a, float), np.asarray(b, float), np.asarray(d, float)):
        if di == 0.0:
            continue
        mb = -bi
        x = ai + mb
        z0 = x - ai
        xe = (ai - (x - z0)) + (mb - z0)
        sq = x * x
        sqe = math.fma(x, x, -sq) + 2.0 * x * xe
        if di < 0.0:
            sq, sqe = -sq, -sqe
        nxt = s + sq
        z = nxt - s
        c += (s - (nxt - z)) + (sq - z) + sqe
        s = nxt
    return s + c


def reverse_is_negative_of_grade(grade: int) -> bool:
    """True when the reverse of a grade-k blade is its negative: k mod 4 in {2, 3}."""
    return (grade % 4) >= 2


def cross_product(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``C[i, j] = Dot(A[:, i], X[:, j])`` in the fixed lane order (C# ``QuadraticSpacesUtils.CrossProduct``)."""
    a = np.asarray(a, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if a.shape[1] == 0 or x.shape[1] == 0:
        return np.zeros((a.shape[1], x.shape[1]))
    return lane_dot_matrix(a, x)


def symmetric_congruence_lane(q: np.ndarray, d) -> np.ndarray:
    """C# ``SymmetricCongruence``: ``Q diag(d) Qᵀ`` with entry ``(i, j), j ≤ i`` equal to
    ``Dot(Q[i, :]·d, Q[j, :])`` in the fixed lane order, mirrored to the upper triangle."""
    q = np.asarray(q, dtype=np.float64)
    n = q.shape[0]
    if n == 0:
        return np.zeros((0, 0))
    scaled = q * np.asarray(d, dtype=np.float64)[None, :]
    full = lane_dot_matrix(scaled.T, q.T)
    return np.tril(full) + np.tril(full, -1).T


def symmetric_multiply(m: np.ndarray, x: np.ndarray) -> np.ndarray:
    """C# ``SymmetricMultiply``: ``yᵢ = Dot(M[:, i], x)`` in the fixed lane order (``M`` symmetric).
    ``x`` may be a vector or a matrix of column vectors."""
    m = np.asarray(m, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return lane_reduce(m.T * x[None, :])
    return lane_dot_matrix(m, x)


# .NET Math.Exp / Math.Cosh / Math.Sinh return ±infinity on overflow; Python's math functions raise
# OverflowError instead. The library uses these wrappers so that it overflows the way C# does.
def cs_exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def cs_cosh(x: float) -> float:
    try:
        return math.cosh(x)
    except OverflowError:
        return math.inf


def cs_sinh(x: float) -> float:
    try:
        return math.sinh(x)
    except OverflowError:
        return math.copysign(math.inf, x)
