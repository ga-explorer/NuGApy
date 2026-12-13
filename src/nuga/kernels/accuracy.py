"""Port of ``SimilitudeAccuracy``: compensated (error-free transformation) kernels.

``two_sum`` and ``two_product`` are vectorised over NumPy arrays; ``two_product`` uses
Dekker's splitting, which is exact without an FMA instruction.
"""

from __future__ import annotations

import numpy as np

_SPLITTER = 134217729.0  # 2**27 + 1


def two_sum(a, b):
    s = a + b
    bv = s - a
    e = (a - (s - bv)) + (b - bv)
    return s, e


def _split(a):
    c = _SPLITTER * a
    hi = c - (c - a)
    return hi, a - hi


def two_product(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def compensated_dot(a, b) -> float:
    """Dot2 (Ogita-Rump-Oishi): result as if computed in twice the working precision."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    p, pe = two_product(a, b)
    s = 0.0
    comp = float(np.sum(pe))
    for x in p:
        t = s + x
        bv = t - s
        comp += (s - (t - bv)) + (x - bv)
        s = t
    return s + comp


def apply_versor_in_place(x: np.ndarray, normals: np.ndarray, co_normals: np.ndarray, norms_sq: np.ndarray, scale: float) -> np.ndarray:
    """Apply ``scale * H(n_0) H(n_1) ... H(n_{k-1})`` to ``x`` (the last normal acts first).

    ``normals``/``co_normals`` are n x k; ``H(n) x = x - 2 <x, m> n / <n, m>`` with m the co-normal.
    """
    x = np.array(x, dtype=np.float64)
    err = np.zeros_like(x)
    for r in range(norms_sq.shape[0] - 1, -1, -1):
        x = x + err
        err[:] = 0.0
        dot = compensated_dot(x, co_normals[:, r])
        if dot == 0.0:
            continue
        tau = -2.0 * dot / norms_sq[r]
        p, pe = two_product(tau, normals[:, r])
        s, se = two_sum(x, p)
        x = s
        err = pe + se
    if scale != 1.0:
        return (x + err) * scale
    return x + err


def map_columns(m: np.ndarray, normals: np.ndarray, co_normals: np.ndarray, norms_sq: np.ndarray, scale: float) -> np.ndarray:
    """Column-wise ``apply_versor_in_place``, vectorised over the columns."""
    x = np.array(m, dtype=np.float64)
    if x.shape[1] == 0 or norms_sq.shape[0] == 0:
        return x * scale if scale != 1.0 else x
    err = np.zeros_like(x)
    for r in range(norms_sq.shape[0] - 1, -1, -1):
        x = x + err
        err[:] = 0.0
        # compensated column dots
        p, pe = two_product(x, co_normals[:, r : r + 1])
        dots = _csum_columns(p, pe)
        tau = -2.0 * dots / norms_sq[r]
        pp, ppe = two_product(normals[:, r : r + 1], tau[None, :])
        s, se = two_sum(x, pp)
        x = s
        err = ppe + se
    x = x + err
    return x * scale if scale != 1.0 else x


def _csum_columns(p: np.ndarray, pe: np.ndarray) -> np.ndarray:
    """``[_csum(p[:, j], pe[:, j]) for j]`` vectorised across the columns.

    The rows are still summed one at a time in the same order, and the error term of each column is
    the same pairwise ``np.sum`` of that column, so every result is bit-identical to ``_csum``; only the
    Python loop over columns is gone (n iterations per reflection instead of n·m).
    """
    m = p.shape[1]
    comp = np.sum(np.ascontiguousarray(pe.T), axis=1)     # row-wise pairwise sums == np.sum(pe[:, j])
    s = np.zeros(m)
    for v in p:
        t = s + v
        bv = t - s
        comp = comp + ((s - (t - bv)) + (v - bv))
        s = t
    return s + comp


def _csum(p: np.ndarray, pe: np.ndarray) -> float:
    s = 0.0
    comp = float(np.sum(pe))
    for v in p:
        t = s + v
        bv = t - s
        comp += (s - (t - bv)) + (v - bv)
        s = t
    return s + comp


def enforce_skew_symmetry(b: np.ndarray) -> np.ndarray:
    a = 0.5 * (b - b.T)
    np.fill_diagonal(a, 0.0)
    return a


def map_bivector(b: np.ndarray, normals: np.ndarray, co_normals: np.ndarray, norms_sq: np.ndarray, scale: float) -> np.ndarray:
    """``s^2 V B V^T`` for the versor V, one rank-2 update per reflection (last normal first)."""
    b = enforce_skew_symmetry(np.asarray(b, dtype=np.float64))
    n = b.shape[0]
    for r in range(norms_sq.shape[0] - 1, -1, -1):
        normal = normals[:, r]
        co = co_normals[:, r]
        c = -2.0 / norms_sq[r]
        p = b @ co
        if not np.any(p):
            continue
        # C#: B[i,j] += c n_j p_i - c p_j n_i for i < j, mirrored
        upd = np.outer(p, normal) - np.outer(normal, p)
        b = b + c * upd
        b = np.triu(b, 1) - np.triu(b, 1).T
    s2 = scale * scale
    return b * s2 if s2 != 1.0 else b
