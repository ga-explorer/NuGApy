"""Factorisation of a metric isometry into the smallest number of reflections.

The kernel is shared by every space (C# ``IsometryReflectionFactorization``). It works in canonical coordinates,
where the metric is ``M = diag(η)`` with entries ±1 and 0, and it returns normals with ``A = H(n0) H(n1) ...``.

**How many reflections are needed.** Let ``r = rank(A − I)``, and let ``d`` be the dimension of the part of
``im(A − I)`` that lies in the radical of the metric. The smallest number of reflections is ``r + d``, or ``r + d + 2``
if A ≠ I and the span of the normals is totally isotropic. For a non-degenerate metric ``d = 0``, and this is
Scherk's theorem, the sharp form of the Cartan–Dieudonné theorem. The minimum is at most the dimension n, with one
exception: a translation along a null direction in the signature (1, 1, 1) needs 4 reflections, with n = 3.

**Algorithm.**

1. *Elimination.* The normal ``A e_j − e_j`` maps ``A e_j`` to ``e_j`` and lowers the rank of ``A − I`` by one. The
   column with the best pivot is used in each step. This is always sufficient for a definite metric.
2. *Schur form.* If a pivot is almost null, the kernel uses ``A = I − U S⁻¹ Uᵀ M``, where U is an orthonormal basis of
   the span of the normals and ``S + Sᵀ = Uᵀ M U``. A basis in which S is triangular consists of reflection normals. The
   real Schur form gives such a basis up to 2×2 blocks, and each block is split into two normals.
3. *Two more reflections.* If the map cannot be reproduced accurately, or if S is skew, one reflection in a basis
   vector is split off first. This is only done while the number of reflections stays at most n.

The product of the normals is compared with A before a result of an indefinite or degenerate metric is accepted.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla

MACHINE_EPSILON = 2.220446049250313e-16
_SQRT_EPSILON = math.sqrt(MACHINE_EPSILON)
_MIXING_TRIES = 12
_MAX_SPLIT_VECTORS = 8


def _product_error(normals, eta: np.ndarray, a: np.ndarray) -> float:
    """Largest entry of ``|H(n0) H(n1) ... − A|``."""
    p = np.eye(eta.shape[0])
    for v in reversed(normals):
        c = v * eta
        q = float(c @ v)
        if q == 0.0:
            return math.inf
        p -= np.outer(v, (2.0 / q) * (c @ p))
    error = float(np.max(np.abs(p - a)))
    return error if math.isfinite(error) else math.inf


def _eliminate(a: np.ndarray, eta: np.ndarray, tolerance: float, min_quality: float):
    """Pivoted reduction to the identity with one reflection per step; ``a`` is overwritten.

    Returns None if the best pivot is almost null, that is, if ``|⟨n, n⟩| < min_quality·‖n‖²``.
    """
    n = eta.shape[0]
    active = np.flatnonzero(eta)
    radical = np.flatnonzero(eta == 0.0)
    normals: list[np.ndarray] = []
    while active.size:
        m = active.size
        e = eta[active]
        rows = np.concatenate([active, radical])
        s = a[np.ix_(rows, active)]
        d = np.arange(m)
        head = s[d, d].copy()
        squares = s * s
        squares[d, d] = 0.0
        tail_euclid = squares.sum(axis=0)
        tail_metric = e @ squares[:m]
        # a_jj − 1, without cancellation for a_jj near 1: η_j (a_jj² − 1) = −tail_metric.
        positive = head > 0.0
        dj = np.where(positive, -e * tail_metric / np.where(positive, head + 1.0, 1.0), head - 1.0)
        q = e * dj * dj + tail_metric
        size = dj * dj + tail_euclid
        if math.sqrt(float(size.max())) <= tolerance:
            return normals
        usable = size > tolerance * tolerance
        score = np.where(usable, q * q / np.where(usable, size, 1.0), 0.0)
        t = int(np.argmax(score))
        if q[t] == 0.0 or not abs(q[t]) >= min_quality * size[t]:
            # What is left may be a translation x + z ⟨w, x⟩, which is a product of two reflections.
            rest = size - squares[m:].sum(axis=0)
            if radical.size == 1 and float(rest.max()) <= tolerance * tolerance:
                w = np.zeros(n)
                w[active] = s[m] * e
                qw = float(w @ (eta * w))
                if abs(qw) >= min_quality * float(w @ w):
                    scale = 1.0 / math.sqrt(abs(qw))
                    first, second = w * scale, w * scale
                    first[radical[0]] = 0.25 * qw * scale
                    second[radical[0]] = -0.25 * qw * scale
                    return normals + [first, second]
            return None
        j = active[t]
        v = np.zeros(n)
        v[rows] = s[:, t]
        v[j] = dj[t]
        v /= math.sqrt(abs(q[t]))
        overlap = (v[active] * e) @ s[:m]
        a[np.ix_(rows, active)] = s - np.outer(v[rows], math.copysign(2.0, q[t]) * overlap)
        a[:, j] = 0.0
        a[j, :] = 0.0
        a[j, j] = 1.0
        normals.append(v)
        active = np.delete(active, t)
    return normals


def _wall_matrix(a: np.ndarray, eta: np.ndarray, tolerance: float) -> np.ndarray:
    """The matrix E with ``A = I − E M`` whose row space and column space are both the span of the normals.

    For a non-degenerate metric it is ``(I − A) M``. The radical columns of E are not determined by A. They follow from
    the extension of A to an isometry of a larger, non-degenerate space. The free skew part of that extension is chosen
    so that the rank of E is as small as possible.
    """
    w = np.flatnonzero(eta)
    z = np.flatnonzero(eta == 0.0)
    e = eta[w]
    b = a[np.ix_(w, w)]
    result = np.zeros_like(a)
    y = (np.eye(w.size) - b) * e
    result[np.ix_(w, w)] = y
    if z.size:
        c = a[np.ix_(z, w)]
        ce = c * e
        g = b @ ce.T
        corner = 0.5 * (ce @ c.T)
        if z.size > 1 and np.any(y):
            k = ce @ (np.linalg.pinv(y, rcond=min(1.0, tolerance / float(np.linalg.norm(y, 2)))) @ g)
            corner = corner - 0.5 * (k - k.T)
        result[np.ix_(z, w)] = -ce
        result[np.ix_(w, z)] = g
        result[np.ix_(z, z)] = corner
    return result


def _split_block(s: np.ndarray):
    """Columns c1, c2 with ``c2ᵀ S c1 = 0`` for a 2×2 block S, chosen to keep ``|cᵀ S c|/‖c‖²`` large; None if S is skew."""
    det = s[0, 0] * s[1, 1] - s[0, 1] * s[1, 0]
    _, v = np.linalg.eigh(0.5 * (s + s.T))
    v0, v1 = v[:, 0], v[:, 1]
    candidates = [v0, v1, np.array([1.0, 0.0]), np.array([0.0, 1.0]), (v0 + v1) / math.sqrt(2.0), (v0 - v1) / math.sqrt(2.0)]
    # The directions with ‖S c‖² = |det S| give two pivots of the same size.
    g, u = np.linalg.eigh(s.T @ s - abs(det) * np.eye(2))
    if g[0] < 0.0 < g[1]:
        x, y = math.sqrt(g[1]), math.sqrt(-g[0])
        h = math.hypot(x, y)
        candidates += [(x * u[:, 0] + y * u[:, 1]) / h, (x * u[:, 0] - y * u[:, 1]) / h]
    best, chosen = 0.0, None
    for c in candidates:
        sc = s @ c
        pivot = abs(float(c @ sc))
        norm_sq = float(sc @ sc)
        quality = min(pivot, abs(det) * pivot / norm_sq) if norm_sq > 0.0 else 0.0
        if quality > best:
            best, chosen = quality, c
    if chosen is None:
        return None
    sc = s @ chosen
    second = np.array([sc[1], -sc[0]])
    return np.column_stack([chosen, second / np.linalg.norm(second)])


def _schur_normals(basis: np.ndarray, matrix: np.ndarray, is_inverse: bool):
    """Normals from the real Schur form of S, or of S⁻¹ if ``is_inverse``; None if a block is skew."""
    t, q = sla.schur(matrix)
    vectors = basis @ q
    k = t.shape[0]
    normals: list[np.ndarray] = []
    i = 0
    while i < k:
        if i + 1 < k and t[i + 1, i] != 0.0:
            block = t[i : i + 2, i : i + 2]
            c = _split_block(np.linalg.inv(block) if is_inverse else block)
            if c is None:
                return None
            pair = vectors[:, i : i + 2] @ c
            normals += [pair[:, 0], pair[:, 1]]
            i += 2
        else:
            normals.append(vectors[:, i].copy())
            i += 1
    return normals


class _Search:
    """Keeps the most accurate factorisation found so far."""

    def __init__(self, a: np.ndarray, eta: np.ndarray, norm: float, accepted_error: float,
                 radical_scale: float, null_tolerance: float) -> None:
        self.a, self.eta, self.norm, self.accepted = a, eta, norm, accepted_error
        # Weights of the Euclidean norm in the original scale of the radical coordinates.
        self.weights = null_tolerance * np.where(eta == 0.0, radical_scale * radical_scale, 1.0)
        self.normals: list[np.ndarray] | None = None
        self.error = math.inf
        self.has_null_normals = False

    @property
    def done(self) -> bool:
        return self.error <= self.accepted

    def offer(self, normals) -> None:
        if normals is None:
            return
        if any(not abs(float(self.eta @ (v * v))) > float(self.weights @ (v * v)) for v in normals):
            self.has_null_normals = True
            return
        error = _product_error(normals, self.eta, self.a)
        if error < self.error:
            self.normals, self.error = normals, error

    def add_schur(self, b: np.ndarray, prefix: list[np.ndarray], tolerance: float, limit: int) -> None:
        """Offers ``prefix`` followed by the normals of b, if there are at most ``limit`` of them."""
        eta = self.eta
        e = _wall_matrix(b, eta, tolerance)
        u, sigma, _ = np.linalg.svd(e)
        rank = int(np.sum(sigma > tolerance))
        if rank + len(prefix) > limit:
            return
        if rank == 0:
            self.offer(list(prefix))
            return
        u = u[:, :rank]
        s_inverse = u.T @ e @ u
        try:
            s = np.linalg.inv(s_inverse)
            # The symmetric part of S is known. Using it removes the errors that small rotation angles amplify.
            s = 0.5 * (s - s.T) + 0.5 * (u.T @ (eta[:, None] * u))
            for is_inverse in (True, False) if self.norm > 2.0 else (False, True):
                normals = _schur_normals(u, s_inverse if is_inverse else s, is_inverse)
                self.offer(None if normals is None else prefix + normals)
                if self.done:
                    return
            if rank <= 2:
                return
            # A skew block is mixed with the other blocks by splitting off a general normal first.
            rng = np.random.default_rng(0)
            for _ in range(_MIXING_TRIES):
                c = rng.normal(size=rank)
                c /= np.linalg.norm(c)
                sc = s @ c
                if abs(float(c @ sc)) < 1e-3 / self.norm:
                    continue
                y = np.linalg.svd(sc[None, :])[2][1:].T
                normals = _schur_normals(u @ y, y.T @ s @ y, False)
                self.offer(None if normals is None else prefix + [u @ c] + normals)
                if self.done:
                    return
        except np.linalg.LinAlgError:
            return

    def add_split(self, tolerance: float, limit: int) -> None:
        """Splits off a reflection in a basis vector, then factorises the rest."""
        for j in np.flatnonzero(self.eta)[:_MAX_SPLIT_VECTORS]:
            v = np.zeros(self.eta.shape[0])
            v[j] = 1.0
            b = self.a.copy()
            b[j] = -b[j]
            self.add_schur(b, [v], tolerance, limit)
            if self.done:
                return


def factorize_isometry_into_reflections(
    a: np.ndarray, eta: np.ndarray, dim: int, null_tolerance: float = 0.0
) -> list[np.ndarray]:
    """Normals ``n0, n1, ...`` with ``A = H(n0) H(n1) ...`` for an isometry A of ``diag(η)``. ``a`` is modified.

    The list has the smallest possible length, unless that would lose accuracy and a longer list with at most
    ``dim`` normals does not. It is longer than ``dim`` only if no shorter list reproduces A to about ``√ε·‖A‖``.
    Normals with ``|⟨n, n⟩| <= null_tolerance·‖n‖²`` are not used, because similitudes reject them.
    Raises RuntimeError if A does not fix the radical pointwise or is not an isometry.
    """
    if not np.all(np.isfinite(a)):
        raise ValueError("Matrix contains NaN or infinity.")
    eta = np.asarray(eta, dtype=np.float64)
    regular = np.flatnonzero(eta)
    radical = np.flatnonzero(eta == 0.0)

    for j in radical:
        deviation = a[:, j].copy()
        deviation[j] -= 1.0
        if float(np.linalg.norm(deviation)) > _SQRT_EPSILON * max(1.0, float(np.linalg.norm(a[:, j]))):
            raise RuntimeError(
                "Cannot decompose isometry: it does not fix the radical (null) subspace pointwise; such maps are not products of reflections."
            )
    if regular.size == 0:
        return []
    a[:, radical] = 0.0
    a[radical, radical] = 1.0

    # Rescaling the radical coordinates is a symmetry of the metric. It keeps far translations well scaled.
    radical_scale = 1.0
    if radical.size:
        radical_scale = max(1.0, float(np.max(np.abs(a[np.ix_(radical, regular)]))))
        a[np.ix_(radical, regular)] /= radical_scale

    # The deviation of the columns from ⟨a_j, a_j⟩ = η_j measures the errors of the input.
    columns = a[:, regular]
    norm = max(1.0, math.sqrt(float(np.max(np.sum(columns * columns, axis=0)))))
    defect = float(np.max(np.abs(eta @ (columns * columns) - eta[regular])))
    noise = 2.0 * math.sqrt(dim) * defect / norm
    tolerance = 8.0 * MACHINE_EPSILON * dim * norm + noise
    accepted_error = min((16.0 * MACHINE_EPSILON * dim * norm + 4.0 * noise) * norm, 1e-2 * norm)

    normals = _eliminate(a.copy(), eta, tolerance, min(0.1, 1.0 / norm))
    if normals is None or not (np.all(eta > 0.0) or np.all(eta < 0.0)):
        search = _Search(a, eta, norm, accepted_error, radical_scale, null_tolerance)
        search.offer(normals)
        if not search.done:
            search.add_schur(a, [], tolerance, dim)
        if not search.done:
            search.add_split(tolerance, dim)
        if not search.done and not search.error <= _SQRT_EPSILON * norm:
            # Treat smaller deviations from the identity as zero, and only then allow more than n reflections.
            search.add_schur(a, [], _SQRT_EPSILON * norm, dim)
            if not search.error <= _SQRT_EPSILON * norm:
                search.add_split(tolerance, dim + 2)
        # For norm > 1e12 the rounding errors allow any result, so an error above 1% of the norm is never accepted.
        limit = min(1e-2 * norm, max(1e-4 * norm, 100.0 * accepted_error))
        if search.normals is None or not search.error <= limit:
            if norm * norm * MACHINE_EPSILON > 1.0:
                raise RuntimeError(
                    f"Cannot decompose isometry: its condition number (about {norm * norm:.1e}) exceeds "
                    "1/ε, so it cannot be factorized into reflections in double precision."
                )
            if search.normals is None and search.has_null_normals:
                raise RuntimeError(
                    "Cannot decompose isometry: a reflection normal is null to working precision, "
                    "for example because of a very long translation."
                )
            raise RuntimeError("Cannot decompose isometry: the input is not a metric isometry.")
        normals = search.normals

    if radical_scale != 1.0:
        for v in normals:
            v[radical] *= radical_scale
    return normals
