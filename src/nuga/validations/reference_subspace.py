"""Port of ``ReferenceBlade`` and ``ReferenceSubspace``: an independent Plücker-coordinate model of
blades used as the ground truth by the subspace evaluators.

A grade-k blade of R^n is stored by its C(n, k) coordinates in the order of the k-subsets of
{0, …, n−1} encoded as bit masks and enumerated by Gosper's hack (the C# order).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def _combinations(n: int, k: int) -> tuple[tuple[int, ...], dict[int, int]]:
    if n < 0 or n > 62 or k < 0 or k > n:
        raise ValueError(f"Invalid combination ({n} choose {k}).")
    masks: list[int] = []
    if k == 0:
        masks.append(0)
    else:
        limit = 1 << n
        m = (1 << k) - 1
        while m < limit:
            masks.append(m)
            c = m & -m
            r = m + c
            m = (((r ^ m) >> 2) // c) | r
    return tuple(masks), {mask: i for i, mask in enumerate(masks)}


def masks(n: int, k: int) -> tuple[int, ...]:
    return _combinations(n, k)[0]


def index(n: int, k: int) -> dict[int, int]:
    return _combinations(n, k)[1]


def mask_to_indices(mask: int) -> tuple[int, ...]:
    out = []
    i = 0
    while mask:
        if mask & 1:
            out.append(i)
        mask >>= 1
        i += 1
    return tuple(out)


def reverse_sign(k: int) -> int:
    return 1 if ((k * (k - 1) // 2) & 1) == 0 else -1


def grade_involution_sign(k: int) -> int:
    return 1 if (k & 1) == 0 else -1


def reorder_sign(a: int, b: int) -> int:
    swaps = 0
    a >>= 1
    while a:
        swaps += bin(a & b).count("1")
        a >>= 1
    return 1 if (swaps & 1) == 0 else -1


def norm(values) -> float:
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return 0.0
    scale = float(np.max(np.abs(v)))
    if scale == 0.0 or not math.isfinite(scale):
        return scale
    x = v / scale
    return scale * math.sqrt(float(np.sum(x * x)))


def determinant(a) -> float:
    """Gaussian elimination with partial pivoting (exact-zero pivot gives 0), C# column loop."""
    m = np.array(a, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("Square matrix required.")
    size = m.shape[0]
    det = 1.0
    for c in range(size):
        p = c + int(np.argmax(np.abs(m[c:, c])))
        best = abs(m[p, c])
        if best == 0.0:
            return 0.0
        if p != c:
            m[[c, p], c:] = m[[p, c], c:]
            det = -det
        pivot = m[c, c]
        det *= pivot
        f = m[c + 1 :, c] / pivot
        m[c + 1 :, c + 1 :] -= np.outer(f, m[c, c + 1 :])
    return float(det)


@dataclass(frozen=True)
class ReferenceBlade:
    grade: int
    coordinates: np.ndarray

    @property
    def norm(self) -> float:
        return norm(self.coordinates)

    def scale(self, factor: float) -> "ReferenceBlade":
        return ReferenceBlade(self.grade, factor * self.coordinates)

    def add(self, other: "ReferenceBlade", other_factor: float = 1.0) -> "ReferenceBlade":
        if other.grade != self.grade or other.coordinates.shape != self.coordinates.shape:
            raise ValueError("Blades of different grades cannot be added coordinate-wise.")
        return ReferenceBlade(self.grade, self.coordinates + other_factor * other.coordinates)


ZERO = ReferenceBlade(0, np.zeros(1))


def blade(basis, weight: float | None = None) -> ReferenceBlade:
    """Plücker coordinates ``w·det(B[S, :])`` of the blade spanned by the columns of ``basis``,
    or of a subspace object when called with a single argument."""
    if weight is None:
        sub = basis
        return blade(sub.basis_matrix, sub.weight)
    b = np.asarray(basis, dtype=np.float64)
    n, k = b.shape
    if k > n:
        return ZERO
    ms = masks(n, k)
    coords = np.empty(len(ms))
    for t, mask in enumerate(ms):
        rows = list(mask_to_indices(mask))
        coords[t] = weight * (determinant(b[rows, :]) if k else 1.0)
    return ReferenceBlade(k, coords)


def pseudoscalar(n: int) -> ReferenceBlade:
    return ReferenceBlade(n, np.ones(1))


def left_contraction(n: int, a: ReferenceBlade, b: ReferenceBlade) -> ReferenceBlade:
    if a.grade > b.grade:
        return ZERO
    g = b.grade - a.grade
    masks_b = masks(n, b.grade)
    index_a = index(n, a.grade)
    index_g = index(n, g)
    result = np.zeros(len(masks(n, g)))
    for tb, t in enumerate(masks_b):
        beta = b.coordinates[tb]
        if beta == 0.0:
            continue
        s = t
        while True:
            if bin(s).count("1") == a.grade:
                alpha = a.coordinates[index_a[s]]
                if alpha != 0.0:
                    result[index_g[t & ~s]] += reorder_sign(s, t) * alpha * beta
            if s == 0:
                break
            s = (s - 1) & t
    return ReferenceBlade(g, result)


def error(actual: ReferenceBlade, expected: ReferenceBlade, scale: float) -> float:
    denominator = max(expected.norm, scale, 5e-324)
    if actual.grade != expected.grade or actual.coordinates.shape != expected.coordinates.shape:
        return (actual.norm + expected.norm) / denominator
    return norm(actual.coordinates - expected.coordinates) / denominator


def same_values(a, b) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    return a.shape == b.shape and bool(np.array_equal(a, b))


def is_exactly_symmetric(a) -> bool:
    a = np.asarray(a)
    return bool(np.array_equal(a, a.T))


def condition_number(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return 1.0
    s = np.linalg.svd(a, compute_uv=False)
    smallest = float(s[-1])
    return max(1.0, float(s[0]) / smallest) if smallest > 0.0 else math.inf


def span_projector(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q.shape[1] == 0:
        return np.zeros((q.shape[0], q.shape[0]))
    return q @ q.T
