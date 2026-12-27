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

from .orthogonal import log_of_orthogonal as _log_of_orthogonal
from .utils import MACHINE_EPSILON


# --------------------------------------------------------------------- exponential


_PADE_13 = [1.0]
for _k in range(1, 14):
    _PADE_13.append(_PADE_13[-1] * (14 - _k) / (_k * (27 - _k)))


def matrix_exponential(a: np.ndarray) -> np.ndarray:
    """``exp(A)`` by scaling, the Padé approximation of degree 13 and squaring.

    It scales to the 1-norm 2 or less. ``scipy.linalg.expm`` scales less and can lose three digits for norms between 3 and 20."""
    n = a.shape[0]
    size = float(np.max(np.sum(np.abs(a), axis=0), initial=0.0))
    if not math.isfinite(size):
        raise ValueError("The matrix must be finite.")
    squarings = max(math.frexp(size)[1] - 1, 0)
    x, one = np.ldexp(a, -squarings), np.eye(n)
    square = x @ x
    even, odd = _PADE_13[12] * one, _PADE_13[13] * one
    for k in range(10, -1, -2):
        even, odd = even @ square + _PADE_13[k] * one, odd @ square + _PADE_13[k + 1] * one
    odd = x @ odd
    # This form of (V - U)⁻¹ (V + U) has smaller rounding errors, because the matrix of the system is near the identity.
    result = one + 2.0 * np.linalg.solve(even - odd, odd)
    for _ in range(squarings):
        result = result @ result
    return result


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
    """Principal logarithm of a rotation matrix as a skew matrix, from its invariant planes
    (see :mod:`nuga.kernels.orthogonal`). ``tolerance`` is accepted for compatibility and not used."""
    return _log_of_orthogonal(r)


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


def _refine_frame_isometry(isometry: np.ndarray, frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
    """Newton refinement of a Procrustes solution for frames with small residuals.

    The SVD of the cross-covariance ``B Aᵀ`` loses accuracy in proportion to the square of the condition
    number of the frame. A Newton step uses only the residual ``E = B - R A`` and removes that error: with
    ``A = P Σ Kᵀ`` the correction is ``exp(Ω) R``, where in the basis ``R P`` the skew matrix Ω has the entries
    ``(F_ij σ_j - σ_i F_ji) / (σ_i² + σ_j²)`` with ``F = (R P)ᵀ E K``. Frames with large residuals are
    returned unchanged.
    """
    n = frame_a.shape[0]
    if frame_a.shape[1] == 0:
        return isometry
    p, s, kt = np.linalg.svd(frame_a)
    rank = int(np.sum(s > 1e-12 * s[0])) if s.size else 0
    if rank == 0:
        return isometry
    sigma = np.zeros(n)
    sigma[:rank] = s[:rank]
    k = kt[:rank].T
    total = sigma[:, None] ** 2 + sigma[None, :] ** 2
    result = isometry
    for _ in range(2):
        basis = result @ p
        f = np.zeros((n, n))
        f[:, :rank] = basis.T @ ((frame_b - result @ frame_a) @ k)
        # Valid only while the residual is small against the length of the frame in each direction.
        if not np.all(np.linalg.norm(f[:, :rank], axis=0) <= 1e-3 * sigma[:rank]):
            return result
        x = f * sigma[None, :]
        omega = np.divide(x - x.T, total, out=np.zeros((n, n)), where=total > 0.0)
        if not np.all(np.isfinite(omega)):
            return result
        updated = (basis + basis @ (omega + 0.5 * omega @ omega)) @ p.T
        # One step back to the nearest orthogonal matrix.
        result = updated + 0.5 * updated @ (np.eye(n) - updated.T @ updated)
        if float(np.max(np.abs(omega))) <= 1e-9:
            break
    return result


def refine_smallest_singular_vector(a: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """One step of inverse iteration, ``v ← (AᵀA)⁻¹ v``, for the last right singular vector of ``a``.

    The SVD finds this vector with an absolute error, which can hide its small components if the columns
    of A have very different lengths. The triangular solves with ``A = QR`` keep them.
    """
    k = a.shape[1]
    if a.shape[0] < k:
        return v
    r = np.linalg.qr(a, mode="r")
    if np.any(np.diag(r) == 0.0):
        return v
    with np.errstate(all="ignore"):
        x = sla.solve_triangular(r, sla.solve_triangular(r, v, trans="T", check_finite=False), check_finite=False)
        norm = float(np.linalg.norm(x))
        if not norm > 0.0 or not math.isfinite(norm):
            m = float(np.max(np.abs(x)))
            if not m > 0.0 or not math.isfinite(m):
                return v
            x = x / m
            norm = float(np.linalg.norm(x))
    return x / norm


def optimal_euclidean_frame_isometry(frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
    """Orthogonal ``R`` minimising ``||R A - B||_F`` (orthogonal Procrustes)."""
    u, _, vt = np.linalg.svd(frame_b @ frame_a.T)
    return _refine_frame_isometry(u @ vt, frame_a, frame_b)


def optimal_euclidean_frame_rotation(frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
    """Rotation ``R`` in SO(n) minimising ``||R A - B||_F`` (Kabsch)."""
    u, _, vt = np.linalg.svd(frame_b @ frame_a.T)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        # Not the unconstrained minimum, so the refinement does not apply to it.
        u[:, -1] *= -1.0
        return u @ vt
    return _refine_frame_isometry(r, frame_a, frame_b)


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


def reciprocal_frame(frame: np.ndarray, rank_tolerance: float, inverse_gram_product=None) -> np.ndarray | None:
    """``X`` with ``Xᵀ M F = I`` in span(F), or ``None`` when the frame is not independent enough.

    ``F = Q R`` gives ``X = L R⁻ᵀ`` with ``L = Q (QᵀMQ)⁻¹``, which ``inverse_gram_product`` computes (``L = Q``
    for M = I). The Gram matrix of F itself would square its condition number.
    """
    n, k = frame.shape
    if k > n:
        return None
    if k == 0:
        return frame.copy()
    norms = np.linalg.norm(frame, axis=0)
    if not np.all(norms > 0.0) or not np.all(np.isfinite(norms)):
        return None
    exponents = np.frexp(norms)[1]
    q, r = np.linalg.qr(np.ldexp(frame, -exponents), mode="reduced")
    if not np.all(np.abs(np.diag(r)) > rank_tolerance):
        return None
    left = q if inverse_gram_product is None else inverse_gram_product(q)
    if left is None:
        return None
    # X Rᵀ = L, so R Xᵀ = Lᵀ.
    return np.ldexp(sla.solve_triangular(r, left.T).T, -exponents)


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
        w = np.sqrt(np.asarray(weights, dtype=float))  # minimises Σ w_i |R a_i - b_i|²
        return optimal_euclidean_frame_rotation(fa * w, fb * w)
    return optimal_euclidean_frame_rotation(fa, fb)


def optimal_euclidean_frame_isometry_weighted(fa: np.ndarray, fb: np.ndarray, weights=None) -> np.ndarray:
    if weights is not None:
        w = np.sqrt(np.asarray(weights, dtype=float))  # minimises Σ w_i |R a_i - b_i|²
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
