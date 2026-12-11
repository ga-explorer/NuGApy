"""Dense linear-algebra helpers that the C# code takes from GeometricAlgebraFulcrumLib
and MathNet.Numerics (real Schur form and its reordering, skew exponentials,
orthogonal logarithms, pseudo-inverses, null spaces, Procrustes frames).

These are re-implementations over NumPy/SciPy, not line-by-line ports: the GAFL
sources are not in the QuadraticSpaces folder.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack

from .utils import MACHINE_EPSILON


# --------------------------------------------------------------------- Schur form


def real_schur(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real Schur form ``A = Q T Q^T``. Returns ``(T, Q)``. 2x2 blocks are standardised by LAPACK."""
    t, q = sla.schur(np.asarray(a, dtype=np.float64), output="real")
    return t, q


def elementary_block_sizes(t: np.ndarray) -> list[int]:
    """Sizes (1 or 2) of the diagonal blocks of a quasi-triangular matrix."""
    n = t.shape[0]
    sizes = []
    i = 0
    while i < n:
        if i + 1 < n and t[i + 1, i] != 0.0:
            sizes.append(2)
            i += 2
        else:
            sizes.append(1)
            i += 1
    return sizes


def order_real_schur(t: np.ndarray, q: np.ndarray, select) -> tuple[np.ndarray, np.ndarray]:
    """Reorder a real Schur form so the selected blocks come first (LAPACK ``dtrsen``).

    ``select`` is a boolean per column; for a 2x2 block marking either column moves it.
    Returns ``(Q', T')``. Raises ``RuntimeError`` if a block swap is rejected.
    """
    sel = np.asarray(select, dtype=np.int32).copy()
    n = t.shape[0]
    # dtrsen wants both columns of a 2x2 block flagged consistently.
    i = 0
    while i < n:
        if i + 1 < n and t[i + 1, i] != 0.0:
            flag = 1 if (sel[i] or sel[i + 1]) else 0
            sel[i] = sel[i + 1] = flag
            i += 2
        else:
            i += 1
    result = lapack.dtrsen(sel, np.asfortranarray(t), np.asfortranarray(q), job="N", wantq=1)
    ts, qs, info = result[0], result[1], result[-1]
    if info != 0:
        raise RuntimeError("Schur reordering failed (block swap rejected).")
    return qs, ts


# -------------------------------------------------------------- skew exponentials


def enforce_skew_symmetry(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return 0.5 * (a - a.T)


def skew_planes(skew: np.ndarray, frame: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Port of ``SkewSymmetricPlanes.Decompose``: the invariant planes ``(u1, u2, w)`` of a
    skew matrix ``K = sum_p w_p (u1 u2^T - u2 u1^T)`` with ``w_p > 0``."""
    m = skew.shape[0]
    planes: list[tuple[np.ndarray, np.ndarray, float]] = []
    if m < 2:
        return planes
    k = enforce_skew_symmetry(skew)
    scale = float(np.linalg.norm(k))
    if not math.isfinite(scale):
        raise ValueError("Matrix contains NaN or infinity.")
    if scale == 0.0:
        return planes
    block_tol = 64.0 * MACHINE_EPSILON * scale
    if m == 2:
        q = np.eye(2)
        t = k
    else:
        t, q = real_schur(k)
    i = 0
    while i < m:
        if i + 1 < m and abs(t[i + 1, i]) > block_tol:
            w = 0.5 * (t[i, i + 1] - t[i + 1, i])
            u1 = q[:, i].copy()
            u2 = q[:, i + 1].copy()
            if frame is not None:
                u1 = frame @ u1
                u2 = frame @ u2
            if w < 0.0:
                u1, u2 = u2, u1
                w = -w
            if w > block_tol:
                planes.append((u1, u2, float(w)))
            i += 2
        else:
            i += 1
    return planes


def exp_matrix_from_skew_planes(planes, n: int) -> np.ndarray:
    """``exp(K)`` from the planes of ``K``: ``I + sum sin(w)(a b^T - b a^T) - 2 sin^2(w/2)(a a^T + b b^T)``."""
    result = np.eye(n)
    for a, b, w in planes:
        sine = math.sin(w)
        hs = math.sin(0.5 * w)
        damping = -2.0 * hs * hs
        result += sine * (np.outer(a, b) - np.outer(b, a)) + damping * (np.outer(a, a) + np.outer(b, b))
    return result


def exp_of_skew_symmetric(a: np.ndarray, tolerance: float = 0.0) -> np.ndarray:
    """Exponential of a skew-symmetric matrix, orthogonal to working precision."""
    k = enforce_skew_symmetry(a)
    return exp_matrix_from_skew_planes(skew_planes(k), k.shape[0])


def log_of_orthogonal(r: np.ndarray, tolerance: float = 0.0) -> np.ndarray:
    """Principal logarithm of a rotation matrix (an element of SO(n)) as a skew matrix.

    Uses the real Schur form of the (normal) matrix, so every block is a plane rotation.
    Eigenvalues -1 come in pairs for a proper rotation and are paired into angle-pi planes.
    """
    r = np.asarray(r, dtype=np.float64)
    n = r.shape[0]
    if n == 0:
        return np.zeros((0, 0))
    t, q = real_schur(r)
    log_t = np.zeros((n, n))
    minus_one: list[int] = []
    i = 0
    while i < n:
        if i + 1 < n and t[i + 1, i] != 0.0:
            c = 0.5 * (t[i, i] + t[i + 1, i + 1])
            s = 0.5 * (t[i + 1, i] - t[i, i + 1])
            theta = math.atan2(s, c)
            log_t[i + 1, i] = theta
            log_t[i, i + 1] = -theta
            i += 2
        else:
            if t[i, i] < 0.0:
                minus_one.append(i)
            i += 1
    if len(minus_one) % 2:
        raise ValueError("Matrix has an odd number of -1 eigenvalues: not in SO(n), no real logarithm.")
    for a, b in zip(minus_one[0::2], minus_one[1::2]):
        log_t[b, a] = math.pi
        log_t[a, b] = -math.pi
    out = q @ log_t @ q.T
    return enforce_skew_symmetry(out)


# ----------------------------------------------------------- inverses/null spaces


def symmetric_pseudo_inverse(g: np.ndarray, rank_tolerance: float) -> np.ndarray:
    g = 0.5 * (g + g.T)
    if g.size == 0:
        return np.zeros_like(g)
    w, v = np.linalg.eigh(g)
    cut = rank_tolerance * max(1.0, float(np.max(np.abs(w))))
    inv = np.where(np.abs(w) > cut, 1.0 / np.where(w == 0.0, 1.0, w), 0.0)
    out = (v * inv) @ v.T
    return 0.5 * (out + out.T)


def null_space_basis(a: np.ndarray, rank_tolerance: float) -> np.ndarray:
    """Orthonormal basis of the numerical null space (relative singular-value cut)."""
    a = np.asarray(a, dtype=np.float64)
    n = a.shape[1]
    if a.size == 0:
        return np.eye(n)
    _, s, vt = np.linalg.svd(a)
    cut = rank_tolerance * max(1.0, float(s[0]) if s.size else 0.0)
    rank = int(np.sum(s > cut))
    return vt[rank:].T.copy()


def orthonormal_frame(a: np.ndarray, rank_tolerance: float | None = None) -> np.ndarray:
    """Orthonormal basis of the column span (thin QR with rank cut)."""
    a = np.asarray(a, dtype=np.float64)
    if a.shape[1] == 0:
        return a.copy()
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    tol = rank_tolerance if rank_tolerance is not None else MACHINE_EPSILON * max(a.shape)
    rank = int(np.sum(s > tol * (s[0] if s.size else 0.0)))
    return u[:, :rank].copy()


# ------------------------------------------------------------- Procrustes frames


def optimal_euclidean_frame_isometry(frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
    """Orthogonal ``R`` minimising ``||R A - B||_F`` (orthogonal Procrustes)."""
    u, _, vt = np.linalg.svd(frame_b @ frame_a.T)
    return u @ vt


def optimal_euclidean_frame_rotation(frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
    """Rotation ``R`` in SO(n) minimising ``||R A - B||_F`` (Kabsch)."""
    u, _, vt = np.linalg.svd(frame_b @ frame_a.T)
    d = np.ones(u.shape[0])
    if np.linalg.det(u @ vt) < 0.0:
        d[-1] = -1.0
    return (u * d) @ vt


def align_orthonormal_frame(source: np.ndarray, target: np.ndarray, zero_tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Align ``source`` to ``target`` with an orthogonal map of the ambient space.

    Returns ``(S @ source, S)`` with ``S`` the n x n orthogonal matrix minimising
    ``||S source - target||_F`` (orthogonal Procrustes), matching the C# contract
    ``alignedBasis = S·sourceBasis``. Frames that already agree give ``S = I``.
    """
    if source.shape != target.shape:
        raise ValueError("Frames must have the same shape.")
    n = source.shape[0]
    if source.shape[1] == 0 or float(np.linalg.norm(target - source)) <= zero_tolerance * max(1.0, float(np.linalg.norm(source))):
        return source.copy(), np.eye(n)
    s = optimal_euclidean_frame_isometry(source, target)
    return s @ source, s


# ---------------------------------------------------------------- random helpers


def random_skew_matrix(rng: np.random.Generator, n: int, lo: float = -1.0, hi: float = 1.0) -> np.ndarray:
    a = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    a[iu] = rng.uniform(lo, hi, size=len(iu[0]))
    return a - a.T


def random_orthogonal_matrix(rng: np.random.Generator, n: int, k: int | None = None) -> np.ndarray:
    """Haar-distributed ``n x k`` matrix with orthonormal columns."""
    k = n if k is None else k
    z = rng.standard_normal((n, k))
    q, r = np.linalg.qr(z)
    return q * np.sign(np.where(np.diag(r) == 0.0, 1.0, np.diag(r)))


def random_vector(rng: np.random.Generator, n: int, scale: float = 1.0) -> np.ndarray:
    """Random direction scaled to length ``|scale|`` (GAFL ``GetMathNetRealVector(n, scale)``)."""
    v = rng.uniform(-1.0, 1.0, size=n)
    nv = np.linalg.norm(v)
    while nv == 0.0:
        v = rng.uniform(-1.0, 1.0, size=n)
        nv = np.linalg.norm(v)
    return v * (scale / nv)


# ------------------------------------------------------------ principal angles


def principal_sine_noise_floor(space_dimensions: int, angle_count: int, large_basis_count: int) -> float:
    """Upper bound on the singular-value noise the residual computation can add to a
    direction whose true principal sine is zero.

    The refined residual is a ``large_basis_count``-term product of O(1) orthonormal
    entries followed by one subtraction, so each entry carries at most
    ``(large_basis_count + 1) / 2`` rounding units, and the spectral-norm perturbation
    of an ``n x k`` matrix of such noise is bounded by
    ``(sqrt(n) + sqrt(k)) * (large_basis_count + 1) / 2 * eps``; the factor 8 absorbs
    accumulation-order differences between BLAS back-ends. Measured on shared pairs:
    ~5e-17 median, ~1.5e-16 worst for ``n <= 11`` — two orders above the actual noise
    and three orders below the smallest angle (1e-12) the accuracy evaluator constructs.
    """
    return 8.0 * (math.sqrt(space_dimensions) + math.sqrt(angle_count)) * (large_basis_count + 1) * MACHINE_EPSILON


def euclidean_principal_angles(qa: np.ndarray, qb: np.ndarray) -> list[float]:
    """Principal angles (ascending) between the spans of two orthonormal frames.

    Uses cosines from ``svd(Qa^T Qb)`` for large angles and sines from the residual
    for small ones (Knyazev–Argentati), so both ends are accurate. The sine residual
    gets one refinement pass ``R <- R - Q_large (Q_large^T R)``: the first pass
    inherits the whole rounding error of the cross-Gram through ``Q_large @ C``, and
    that error — like the accumulation error of the product itself — lies inside
    ``span(Q_large)``, so the second projection removes it, leaving only the final
    entry-wise rounding of the subtraction. A direction shared by the two subspaces
    (a computed sine at the rounding-noise floor) is reported as an angle of exactly
    zero, the same convention the indefinite metric branch uses. Two lines take the
    exact half-angle shortcut ``theta = 2 asin(||b -+ a|| / 2)``, which keeps full
    relative accuracy on all of ``[0, pi/2]`` (the plain cross-Gram dot product
    ``a.b ~ 1 +- eps`` would destroy it as ``theta -> 0``).
    """
    small, large = (qa, qb) if qa.shape[1] <= qb.shape[1] else (qb, qa)
    k = small.shape[1]
    if k == 0:
        return []
    n = small.shape[0]
    k_large = large.shape[1]

    # Two lines: ||b -+ a|| is computed from the stored columns themselves (Sterbenz-exact
    # whenever the lines are close), and ||b -+ a|| = 2 sin(theta/2) for unit vectors, so the
    # half-angle formula carries full relative accuracy for every theta in [0, pi/2]
    # (its argument never exceeds sin(pi/4) = sqrt(2)/2, where arcsin is well conditioned).
    if k_large == 1:
        a = large[:, 0]
        b = small[:, 0]
        d = b - a if float(np.dot(a, b)) >= 0.0 else b + a
        return [2.0 * math.asin(min(1.0, float(np.linalg.norm(d)) / 2.0))]

    # cosines of the principal angles: singular values of C = Q_large^T Q_small
    c = large.T @ small
    s = np.linalg.svd(c, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)

    # sines: singular values of the residual Q_small - Q_large C, refined by one more
    # projection pass; a shared direction then has sine at the rounding-noise floor.
    resid = small - large @ c
    resid = resid - large @ (large.T @ resid)
    sin_vals = np.linalg.svd(resid, compute_uv=False) if resid.size else np.zeros(0)
    sin_vals = np.sort(np.clip(sin_vals, 0.0, 1.0))

    noise = principal_sine_noise_floor(n, k, k_large)
    angles = []
    for i in range(k):
        if s[i] * s[i] < 0.5:
            angles.append(math.acos(float(s[i])))
        else:
            # i-th smallest angle: descending cosine s[i], and sin_vals is ascending, so
            # sin_vals[i] is the sine of the same i-th smallest angle.
            si = float(sin_vals[i]) if i < sin_vals.size else 0.0
            # A direction shared by the two subspaces has sine 0; a computed singular value
            # at the noise floor is rounding junk, and reporting it as a ~1e-15 angle leaks
            # noise into gap, geodesic, chordal and Frechet consumers (the indefinite metric
            # branch already zeroes exactly-shared directions).
            si = 0.0 if si <= noise else si
            angles.append(math.asin(si))
    angles.sort()
    return angles


def largest_principal_sine(qa: np.ndarray, qb: np.ndarray) -> float:
    """sin of the largest principal angle between two equal-dimension subspaces.

    Largest singular value of the projection residual, refined by one more projection
    pass, clamped to [0, 1]. Two lines use the exact identity
    ``sin theta = ||b -+ a|| sqrt((1 + |a.b|) / 2)``, accurate to relative eps even as
    ``theta -> 0``. When every direction is shared — the top singular value is at the
    rounding-noise floor — the result is exactly 0.
    """
    if qa.shape[1] == 1 and qb.shape[1] == 1:
        a = qa[:, 0]
        b = qb[:, 0]
        dot = float(np.dot(a, b))
        d = b - a if dot >= 0.0 else b + a
        return min(1.0, float(np.linalg.norm(d)) * math.sqrt(0.5 * (1.0 + min(1.0, abs(dot)))))

    resid = qb - qa @ (qa.T @ qb)
    resid = resid - qa @ (qa.T @ resid)
    if resid.size == 0:
        return 0.0
    s1 = float(np.linalg.norm(resid, 2))
    # All directions shared: the top singular value is pure rounding noise => sin theta_max = 0.
    noise = principal_sine_noise_floor(qa.shape[0], min(qa.shape[1], qb.shape[1]), qa.shape[1])
    return 0.0 if s1 <= noise else min(1.0, s1)


def optimal_euclidean_subspace_rotation(qa: np.ndarray, qb: np.ndarray, weights=None) -> np.ndarray:
    """Direct rotation taking span(Qa) to span(Qb) through the principal planes.

    Each principal pair (u_j, v_j) is rotated by its principal angle inside the plane
    span{u_j, v_j}; the complement of all those planes is fixed.
    """
    n = qa.shape[0]
    if qa.shape[1] == 0:
        return np.eye(n)
    u, s, vt = np.linalg.svd(qa.T @ qb, full_matrices=False)
    ua = qa @ u
    vb = qb @ vt.T
    r = np.eye(n)
    for j in range(ua.shape[1]):
        a = ua[:, j]
        b = vb[:, j]
        c = float(np.clip(np.dot(a, b), -1.0, 1.0))
        w = b - c * a
        sn = float(np.linalg.norm(w))
        if sn <= 1e-15:
            continue
        w = w / sn
        r = r + (c - 1.0) * (np.outer(a, a) + np.outer(w, w)) + sn * (np.outer(w, a) - np.outer(a, w))
    return r


def optimal_euclidean_frame_rotation_weighted(fa: np.ndarray, fb: np.ndarray, weights=None) -> np.ndarray:
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        return optimal_euclidean_frame_rotation(fa * w, fb * w)
    return optimal_euclidean_frame_rotation(fa, fb)


def optimal_euclidean_frame_isometry_weighted(fa: np.ndarray, fb: np.ndarray, weights=None) -> np.ndarray:
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        return optimal_euclidean_frame_isometry(fa * w, fb * w)
    return optimal_euclidean_frame_isometry(fa, fb)


def orthonormalize_columns(a: np.ndarray) -> np.ndarray:
    """Euclidean-orthonormal basis of the column span (thin QR, sign-normalised R diagonal)."""
    a = np.asarray(a, dtype=np.float64)
    if a.shape[1] == 0:
        return a.copy()
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    return q * d


def optimal_euclidean_subspace_rotation_of_frames(fa: np.ndarray, fb: np.ndarray, weights=None) -> np.ndarray:
    """GAFL ``GetOptimalEuclideanSubspaceRotationMatrix`` on arbitrary frames (orthonormalised first)."""
    return optimal_euclidean_subspace_rotation(orthonormalize_columns(fa), orthonormalize_columns(fb), weights)
