"""Canonical decomposition of an orthogonal matrix (C# ``OrthogonalMatrixDecomposition``) and the
logarithms of isometries that build on it.

Every orthogonal matrix is a product of commuting rotations in mutually orthogonal planes and at most
one hyperplane reflection. A general eigen-solver is not suitable for finding them: for repeated
eigenvalues it can return dependent vectors, and it does not say how the eigenvalues -1 pair up into
half turns. Only orthogonal transformations are used here. The eigenvalues cos(θ) of the symmetric part
split the space into three invariant subspaces. Near θ = 0 and θ = π the planes come from the skew part,
whose values sin(θ) are well-conditioned there. Between them, a plane is spanned by an eigenvector x of
the symmetric part and Q·x, and is then deflated.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import scipy.linalg as sla



class RotationPlane(NamedTuple):
    """The rotation takes the unit vector ``u`` towards the orthogonal unit vector ``v`` by an angle in (0, π]."""

    u: np.ndarray
    v: np.ndarray
    cos: float
    sin: float

    @property
    def angle(self) -> float:
        return math.atan2(self.sin, self.cos)

    @property
    def is_half_turn(self) -> bool:
        return self.cos < 0.0 and self.sin == 0.0


def is_near_orthogonal(matrix, tolerance: float = 1e-10) -> bool:
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        return False
    return bool(np.all(np.abs(a.T @ a - np.eye(a.shape[0])) <= tolerance))


def _splitting_threshold(cosines: np.ndarray, lo: float, hi: float) -> float:
    """Middle of the widest gap of the cosines in ``(lo, hi)``; it never separates the two equal
    cosines of one rotation plane."""
    points = np.concatenate([[lo], np.sort(cosines[(cosines > lo) & (cosines < hi)]), [hi]])
    k = int(np.argmax(np.diff(points)))
    return 0.5 * float(points[k] + points[k + 1])


def _skew_canonical_planes(matrix: np.ndarray):
    """Orthonormal pairs ``(u, v)`` with ``A u = σ v``, ``A v = -σ u`` for the skew part ``A``, and the
    remaining kernel vector for odd sizes."""
    n = matrix.shape[0]
    a = 0.5 * (matrix - matrix.T)
    # The Hessenberg form of a skew matrix is tridiagonal. It maps the even coordinates to the odd ones by
    # a bidiagonal matrix, whose singular vectors span the invariant planes.
    t, q = sla.hessenberg(a, calc_q=True) if n > 2 else (a, np.eye(n))
    even, odd = (n + 1) // 2, n // 2
    if odd == 0:
        return [], q[:, 0]
    b = np.zeros((odd, even))
    for j in range(odd):
        b[j, j] = 0.5 * (t[2 * j + 1, 2 * j] - t[2 * j, 2 * j + 1])
        if j + 1 < even:
            b[j, j + 1] = 0.5 * (t[2 * j + 1, 2 * j + 2] - t[2 * j + 2, 2 * j + 1])
    w, _, zt = np.linalg.svd(b)
    planes = [(q[:, 0::2] @ zt[k], q[:, 1::2] @ w[:, k]) for k in range(odd)]
    return planes, (q[:, 0::2] @ zt[odd] if even > odd else None)


class OrthogonalMatrixDecomposition:
    """Planes and optional reflection normal of a real orthogonal matrix."""

    def __init__(self, matrix) -> None:
        a = np.array(matrix, dtype=np.float64)
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError("The matrix must be square.")
        self.dimensions = a.shape[0]
        self.planes: list[RotationPlane] = []
        self.reflection_normal: np.ndarray | None = None
        if self.dimensions == 0:
            return
        cosines, vectors = np.linalg.eigh(0.5 * (a + a.T))
        upper = _splitting_threshold(cosines, 0.2, 0.8)
        lower = _splitting_threshold(cosines, -0.8, -0.2)
        self._add_outer(a, vectors[:, cosines >= upper], False)
        self._add_middle(a, vectors[:, (cosines < upper) & (cosines >= lower)])
        self._add_outer(a, vectors[:, cosines < lower], True)

    def _add_plane(self, a: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
        """Add the rotation in span(u, v), with its angle taken from the matrix itself."""
        ru, rv = a @ u, a @ v
        c = 0.5 * float(u @ ru + v @ rv)
        s = 0.5 * float(v @ ru - u @ rv)
        norm = math.hypot(c, s)
        c, s = c / norm, s / norm
        # Angles at the rounding error level are not distinguishable from 0 or π.
        if abs(s) <= 0.5e-16 * self.dimensions:
            if c > 0.0:
                return
            c, s = -1.0, 0.0
        self.planes.append(RotationPlane(u, v, c, s) if s >= 0.0 else RotationPlane(v, u, c, -s))

    def _add_outer(self, a: np.ndarray, basis: np.ndarray, is_lower: bool) -> None:
        if basis.shape[1] == 0:
            return
        planes, kernel = _skew_canonical_planes(basis.T @ (a @ basis))
        for u, v in planes:
            self._add_plane(a, basis @ u, basis @ v)
        if is_lower and kernel is not None:
            self.reflection_normal = basis @ kernel

    def _add_middle(self, a: np.ndarray, basis: np.ndarray) -> None:
        while basis.shape[1] >= 2:
            r = basis.T @ (a @ basis)
            u = np.linalg.eigh(0.5 * (r + r.T))[1][:, 0]
            v = r @ u
            for _ in range(2):
                v = v - (v @ u) * u
                v = v / np.linalg.norm(v)
            self._add_plane(a, basis @ u, basis @ v)
            if basis.shape[1] == 2:
                return
            basis = basis @ np.linalg.qr(np.column_stack([u, v]), mode="complete")[0][:, 2:]

    def to_matrix(self) -> np.ndarray:
        """The orthogonal matrix rebuilt from the planes and the reflection normal."""
        m = np.eye(self.dimensions)
        for u, v, c, s in self.planes:
            m += (c - 1.0) * (np.outer(u, u) + np.outer(v, v)) + s * (np.outer(v, u) - np.outer(u, v))
        if self.reflection_normal is not None:
            m -= 2.0 * np.outer(self.reflection_normal, self.reflection_normal)
        return m

    def get_logarithm(self) -> np.ndarray:
        """``Σ θ (v uᵀ - u vᵀ)``. A reflection has no real logarithm."""
        if self.reflection_normal is not None:
            raise ValueError("Real logarithm does not exist for an orthogonal matrix with det = -1.")
        m = np.zeros((self.dimensions, self.dimensions))
        for p in self.planes:
            x = p.angle * np.outer(p.v, p.u)
            m += x - x.T
        return m


# ---------------------------------------------------------------------------- logarithms of isometries

_SMALL_LIMIT = 0.0625
_ASINH = [1.0]
for _m in range(1, 7):
    _ASINH.append(-_ASINH[-1] * (2 * _m - 1) ** 2 / (2.0 * _m * (2 * _m + 1)))


def log_of_small_isometry(skew_part: np.ndarray, isometry: np.ndarray) -> np.ndarray | None:
    """``log(M)`` of an isometry close to the identity, or ``None`` if it is not close.

    The metric-skew part ``S = (M - M⁻¹)/2`` equals ``sinh(L)``, so ``L = asinh(S)``. A logarithm of M itself
    has an error relative to the norm of M, and this series one relative to the norm of L.
    """
    n = isometry.shape[0]
    if not float(np.linalg.norm(skew_part)) <= _SMALL_LIMIT:
        return None
    # sinh(L) is also small for angles near π, so the symmetric part must be close to the identity too.
    if not float(np.linalg.norm(isometry - skew_part - np.eye(n))) <= _SMALL_LIMIT:
        return None
    square = skew_part @ skew_part
    correction = np.zeros((n, n))
    for m in range(len(_ASINH) - 1, 0, -1):
        correction = square @ (correction + _ASINH[m] * np.eye(n))
    return skew_part + skew_part @ correction


def log_of_plane_isometry(skew_part: np.ndarray, isometry: np.ndarray) -> np.ndarray | None:
    """``log(M)`` of an isometry of a 2D or 3D space with determinant 1, or ``None`` in all other cases.

    Such an isometry moves only the vectors of one plane, so ``S = (M - M⁻¹)/2`` is a multiple of L and the
    factor is a smooth function of half the trace of the map in the plane. The eigenvalues of a boost
    differ by ``e^(2λ)``, which is the error factor of a logarithm computed from them; S avoids it.
    """
    n = isometry.shape[0]
    if n not in (2, 3) or not np.all(np.isfinite(skew_part)):
        return None
    c = 0.5 * (float(np.trace(isometry)) - (n - 2))
    # The plane is not defined by S near c = -1 (a half turn). Below -1 there is no real logarithm.
    if not c > -0.9 or not np.linalg.det(isometry) > 0.0:
        return None
    if c > 2.0:
        factor = math.acosh(c) / math.sqrt((c - 1.0) * (c + 1.0))
    else:
        t2 = (c - 1.0) / (c + 1.0)
        t = math.sqrt(abs(t2))
        ratio = 1.0 if t == 0.0 else (math.atanh(t) if t2 > 0.0 else math.atan(t)) / t
        factor = 2.0 * ratio / (c + 1.0)
    return skew_part * factor


def log_of_orthogonal(matrix) -> np.ndarray:
    """Principal logarithm of a rotation matrix, exactly skew-symmetric. Raises for ``det = -1``."""
    r = np.asarray(matrix, dtype=np.float64)
    n = r.shape[0]
    if n < 2:
        if n == 1 and r[0, 0] < 0.0:
            raise ValueError("Real logarithm does not exist for an orthogonal matrix with det = -1.")
        return np.zeros((n, n))
    if np.linalg.det(r) < 0.0:
        raise ValueError("Real logarithm does not exist for an orthogonal matrix with det = -1.")
    skew = 0.5 * (r - r.T)
    log = log_of_small_isometry(skew, r)
    if log is None:
        log = OrthogonalMatrixDecomposition(r).get_logarithm()
    return 0.5 * (log - log.T)


__all__ = ["OrthogonalMatrixDecomposition", "RotationPlane", "is_near_orthogonal",
           "log_of_orthogonal", "log_of_plane_isometry", "log_of_small_isometry"]
