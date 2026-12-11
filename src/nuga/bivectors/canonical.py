"""Port of ``CanonicalBivector``: a bivector of a diagonal metric ``diag(η)``.

Definite metrics (and n ≤ 3) use the Euclidean Schur planes of ``C``. Indefinite and degenerate
metrics first try a *metric-commuting* decomposition (``TryDecomposeMetricCommuting``): spectral
projectors of ``S = L²`` (``L = C·diag(η)``) split ``C`` into ``L``-invariant, mutually commuting,
``M``-orthogonal planes, with a separate treatment of the nilpotent (null) block. When that fails
the Euclidean planes are used.
"""

from __future__ import annotations

import math

import numpy as np

from ..kernels import linalg as la
from .quadratic import QuadraticBivector

_REL = 1e-9
_MACHINE_EPSILON = 2.220446049250313e-16
_EPS = 5e-324


def _scale_columns(a: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64) * np.asarray(d)[None, :]


def _try_orthonormal_plane(a: np.ndarray, b: np.ndarray, weight: float, rel: float):
    a_norm = float(np.linalg.norm(a))
    if not (a_norm > 0.0) or not math.isfinite(a_norm):
        return None
    e1 = a / a_norm
    b_norm = max(float(np.linalg.norm(b)), _EPS)
    perp = b - float(e1 @ b) * e1
    perp = perp - float(e1 @ perp) * e1
    rho = float(np.linalg.norm(perp))
    if not rho > rel * b_norm:
        return None
    return e1, perp / rho, weight * a_norm * rho


def _canonicalize_planes(planes, c_norm: float) -> list:
    floor = _REL * c_norm
    result = []
    for u1, u2, weight in planes:
        if not math.isfinite(weight):
            raise RuntimeError("Canonical plane weight is NaN or infinity.")
        if abs(weight) <= floor:
            continue
        plane = _try_orthonormal_plane(np.asarray(u1), np.asarray(u2), weight, _REL)
        if plane is not None:
            result.append(plane)
            continue
        wedge_norm = abs(weight) * float(np.linalg.norm(u1)) * float(np.linalg.norm(u2))
        if wedge_norm > floor:
            raise RuntimeError("Canonical plane could not be orthonormalised above round-off.")
    return result


def _try_add_rank_two_plane(block: np.ndarray, c_norm: float, planes: list) -> bool:
    u, s, _ = np.linalg.svd(block)
    rank = int(np.sum(s > 1e-9 * c_norm))
    if rank == 0:
        return True
    if rank != 2:
        return False
    p = u[:, 0]
    q = u[:, 1]
    planes.append((p, q, float(p @ (block @ q))))
    return True


def _jacobi_eigen(symmetric: np.ndarray):
    n = symmetric.shape[0]
    a = np.array(symmetric, dtype=np.float64)
    v = np.eye(n)
    for _ in range(100):
        off = sum(a[p, q] * a[p, q] for p in range(n) for q in range(p + 1, n))
        if off <= 1e-300:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if a[p, q] == 0.0:
                    continue
                theta = (a[q, q] - a[p, p]) / (2.0 * a[p, q])
                # A26: theta^2 overflows when |theta| is huge; the rotation angle is
                # then ~ 1/(2 theta), computable without squaring.
                if abs(theta) > 1e150:
                    t = 0.5 / theta                     # sign-correct: t -> 1/(2θ)
                else:
                    t = (1.0 if theta >= 0.0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                akp = a[:, p].copy()
                akq = a[:, q].copy()
                a[:, p] = c * akp - s * akq
                a[:, q] = s * akp + c * akq
                apk = a[p, :].copy()
                aqk = a[q, :].copy()
                a[p, :] = c * apk - s * aqk
                a[q, :] = s * apk + c * aqk
                vkp = v[:, p].copy()
                vkq = v[:, q].copy()
                v[:, p] = c * vkp - s * vkq
                v[:, q] = s * vkp + c * vkq
    return np.diag(a).copy(), v


def _null_block_planes(c0: np.ndarray, eta: np.ndarray, c_norm: float):
    n = c0.shape[0]
    planes = []
    u0, s0, _ = np.linalg.svd(c0)
    rank0 = int(np.sum(s0 > _REL * c_norm))
    if rank0 == 0:
        return planes
    if rank0 == 2:
        p = u0[:, 0]
        q = u0[:, 1]
        planes.append((p, q, float(p @ (c0 @ q))))
        return planes
    g0 = _scale_columns(c0, eta)
    gu, gs, _ = np.linalg.svd(g0)
    g_max = float(np.max(gs)) if gs.size else 0.0
    k = int(np.sum(gs > _REL * g_max))
    if k > 0:
        hb = gu[:, :k]
        uc = hb.T @ g0
        mp = np.diag([1.0 / x if x != 0.0 else 0.0 for x in eta])
        gram = uc @ mp @ uc.T
        lam, q = _jacobi_eigen(gram)
        lambda_max = float(np.max(np.abs(lam)))
        if np.any(np.abs(lam) <= _REL * lambda_max):
            return None
        sq = np.sqrt(np.abs(lam))
        t = q * sq[None, :]
        s = (q.T / sq[:, None])
        heads = hb @ t
        u_matrix = uc.T @ s.T
        partners = mp @ u_matrix
        for j in range(k):
            h = heads[:, j]
            v = partners[:, j]
            h_norm = float(np.linalg.norm(h))
            plane = _try_orthonormal_plane(h / h_norm, v, h_norm, _REL)
            if plane is None:
                return None
            planes.append(plane)
    remainder = np.array(c0)
    for p, q, w in planes:
        remainder = remainder - (np.outer(p, q) - np.outer(q, p)) * w
    if float(np.linalg.norm(_scale_columns(remainder, eta))) > 1e-9 * c_norm:
        return None
    planes.extend(la.skew_planes(remainder))
    return planes


def _verify_invariant_commuting(l: np.ndarray, planes, eta: np.ndarray, l_norm: float) -> bool:
    generators = []
    for u1, u2, w in planes:
        basis = np.column_stack([u1, u2])
        lq = l @ basis
        if float(np.linalg.norm(lq - basis @ (basis.T @ lq))) > 1e-8 * l_norm:
            return False
        generators.append(_scale_columns(np.outer(u1, u2) - np.outer(u2, u1), eta) * w)
    scale = l_norm * l_norm
    for i in range(len(generators)):
        for j in range(i + 1, len(generators)):
            product = generators[i] @ generators[j]
            if float(np.linalg.norm(product - generators[j] @ generators[i])) > 1e-8 * scale:
                return False
            if abs(float(np.trace(product))) > 1e-8 * scale:
                return False
    return True


def _cluster_values(values, tolerance: float) -> list[float]:
    groups: list[list[float]] = []
    for v in sorted(values):
        if groups and abs(v - groups[-1][-1]) <= tolerance:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / len(g) for g in groups]


def _try_decompose_metric_commuting(c: np.ndarray, eta: np.ndarray, c_norm: float):
    n = c.shape[0]
    identity = np.eye(n)
    nilpotency_rel = 64.0 * n * _MACHINE_EPSILON
    l = _scale_columns(c, eta)
    s = l @ l
    s_scale = max(float(np.max(np.linalg.svd(s, compute_uv=False))) if n else 0.0, _EPS)
    powers = [identity]
    ranks = []
    power = identity
    for k in range(1, n + 2):
        power = power @ s
        powers.append(power)
        threshold = nilpotency_rel * s_scale ** k
        ranks.append(int(np.sum(np.linalg.svd(power, compute_uv=False) > threshold)))
    idx = 0
    while idx < len(ranks) - 1 and ranks[idx] != ranks[idx + 1]:
        idx += 1
    r = ranks[idx]
    sk_u, _, sk_vt = np.linalg.svd(powers[idx + 1])
    basis = np.zeros((n, n))
    kernel_only = np.zeros((n, n))
    for j in range(n - r):
        kv = sk_vt[r + j]
        basis[:, j] = kv
        kernel_only[:, j] = kv
    for j in range(r):
        basis[:, n - r + j] = sk_u[:, j]
    basis_inverse = np.linalg.inv(basis)
    p0 = kernel_only @ basis_inverse
    pr = identity - p0
    nonzero_projectors = []
    if r > 0:
        s_in_basis = basis_inverse @ s @ basis
        sr = s_in_basis[n - r :, n - r :]
        coupling = float(np.linalg.norm(s_in_basis[: n - r, n - r :])) + float(np.linalg.norm(s_in_basis[n - r :, : n - r]))
        if coupling > 1e-8 * s_scale:
            return None
        sr_eigenvalues = np.linalg.eigvals(sr)
        if np.any(np.abs(sr_eigenvalues.imag) > 1e-7 * s_scale):
            return None
        mus = _cluster_values(sr_eigenvalues.real.tolist(), _REL * s_scale)
        for lam in mus:
            proj = pr
            for mu in mus:
                if mu != lam:
                    proj = (proj @ (s - identity * mu)) * (1.0 / (lam - mu))
            nonzero_projectors.append(proj)
    planes: list = []
    for proj in nonzero_projectors:
        if not _try_add_rank_two_plane(proj @ c @ proj.T, c_norm, planes):
            return None
    null_planes = _null_block_planes(p0 @ c @ p0.T, eta, c_norm)
    if null_planes is None:
        return None
    planes.extend(null_planes)
    planes = [p for p in planes if not abs(p[2]) <= _REL * c_norm]
    residual = np.array(c)
    for u1, u2, w in planes:
        residual = residual - (np.outer(u1, u2) - np.outer(u2, u1)) * w
    if float(np.linalg.norm(residual)) > 1e-9 * c_norm:
        return None
    l_norm = max(float(np.linalg.norm(l)), _EPS)
    return planes if _verify_invariant_commuting(l, planes, eta, l_norm) else None


class CanonicalBivector(QuadraticBivector):
    def _invalidate_caches(self) -> None:
        super()._invalidate_caches()
        self._planes = None

    def _compute_canonical_planes(self) -> list:
        space = self._space
        c = la.enforce_skew_symmetry(self._c)
        c_norm = float(np.linalg.norm(c))
        if not math.isfinite(c_norm):
            raise RuntimeError("Bivector coefficients contain NaN or infinity.")
        if c_norm == 0.0:
            return []
        use_euclidean_form = space.dimensions <= 3 or space.is_positive_definite or space.is_negative_definite
        if use_euclidean_form:
            raw = la.skew_planes(c)
        else:
            raw = _try_decompose_metric_commuting(c, space.metric_matrix_diagonal, c_norm)
            if raw is None:
                raw = la.skew_planes(c)
        return _canonicalize_planes(raw, c_norm)

    @property
    def canonical_plane_list(self) -> list:
        if getattr(self, "_planes", None) is None:
            self._planes = self._compute_canonical_planes()
        return self._planes

    def _enumerate_canonical_planes(self) -> list:
        return [self._space.subspace(np.column_stack([u1, u2]), w, True) for u1, u2, w in self.canonical_plane_list]

    def get_invariant_subspaces(self) -> list:
        return self._enumerate_canonical_planes()

    def get_commuting_subspaces(self) -> list:
        return self._enumerate_canonical_planes()

    def decompose_to_blades(self) -> list:
        return self._enumerate_canonical_planes()


__all__ = ["CanonicalBivector"]
