"""Batched scale-rotations, vector-valued (VV) convolution and VV Fourier transforms over a Euclidean space.

This module is new in NuGApy (it has no counterpart in the C# ``QuadraticSpaces`` folder it was ported from) and
is the reference implementation that NuGA-Rust and NuGA.NET port. It serves the rotor-based signal theory of
Dalal and Sandoval ("Vector Signals and Invariant Systems: Re-Tooling Linear Systems Theory", *Signals* 6(2):28,
2025) and closely related transforms, but every function is plain linear algebra on arrays and can be used on its
own.

Representation and conventions
------------------------------
* A signal is a ``(T, n)`` real array: ``T`` samples of a vector of the Euclidean space R^n (orthonormal basis,
  metric = identity). Only Euclidean spaces are supported; nothing here applies to indefinite metrics.
* ``reference`` is the index ``r`` of the reference axis ``e = e_r`` (Dalal uses ``e_1``, i.e. ``reference=0``).
* **Polar similitude.** For ``x != 0`` with unit direction ``x̂``, write ``c = x̂·e``, ``w = x̂ - c e``,
  ``s = |w|``, ``θ = atan2(s, c) ∈ [0, π]`` and ``b = w / s``. The *polar rotation* ``R_x`` is the rotation by ``θ``
  in the plane ``e ∧ b`` that takes ``e`` to ``x̂`` (the smallest such rotation); its matrix is

      M = I + (c - 1)(e eᵀ + b bᵀ) + s (b eᵀ - e bᵀ).

  The *polar similitude* is ``v ↦ |x| M v``, i.e. ``|x| X^{-1/2} v X^{1/2}`` with ``X = e x̂`` in Dalal's notation
  (his eq. (4.16)). As a NuGA similitude it is ``space.similitude([m, e], |x|)``: the normal columns are ``m`` and
  ``e`` with ``m = cos(θ/2) e + sin(θ/2) b``; NuGA applies the **last** column first (reflection in ``e``, then in
  ``m``), as in the versor product ``m e v e m``.
* Degenerate samples get a status code (see :data:`POLAR_REGULAR` ...): a zero vector has no direction; ``x̂ = e``
  gives the identity; ``x̂ = -e`` (``s`` below ``antipodal_tolerance`` with ``c < 0``) has no unique rotation plane.
  How an antipodal sample is treated is chosen by ``antipodal``: ``"skip"`` (it contributes nothing, and is
  counted), ``"raise"`` (``ValueError``) or a fallback vector ``p`` not parallel to ``e`` (the rotation by π in
  ``e ∧ p``).
* Near ``-e`` the polar rotation is intrinsically ill-conditioned (the plane direction ``b`` is determined by
  components of size ``s``); the functions compute ``s`` and ``b`` from the off-reference components directly,
  so the relative error of ``b`` is about ``eps / s`` and no cancellation of ``1 + c`` is involved.
* **Planes.** A plane is an orthonormal pair ``(u, w)``, read with the complex structure ``z = x·u + i x·w``.
  Planes are passed as a ``(P, 2, n)`` array; a row ``w = 0`` marks a *line* (the odd axis left over by the
  canonical totally orthogonal planes of an odd ``n``), whose component is real.
* Fourier transforms use ``X(ω) = Σ_k z(t_k) e^{-iω t_k} Δt`` with ``t_k = t0 + kΔt`` (a Riemann sum of
  ``∫ z(t) e^{-iωt} dt``).

The sample spacing ``dt`` multiplies every convolution and transform sum, so the discrete results approximate the
continuous integrals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "POLAR_REGULAR", "POLAR_ZERO", "POLAR_ALIGNED", "POLAR_ANTIPODAL",
    "PolarDecomposition", "VVConvolution",
    "polar_decomposition", "polar_rotation_matrices", "polar_similarity_matrices", "polar_reflection_normals",
    "polar_similitudes", "scale_rotate_batch", "map_vectors_by_reflections_batch",
    "matrix_sequence_convolve", "vv_convolve", "vv_convolve_at",
    "canonical_planes", "invariant_planes", "planar_components", "planar_spectra", "planar_spectra_dft",
    "planar_inverse_dft", "sandwich_fourier_transform",
]

POLAR_REGULAR = 0     #: ``0 < θ < π``: a unique rotation plane
POLAR_ZERO = 1        #: ``|x| <= zero_tolerance``: no direction (the similitude is the zero map)
POLAR_ALIGNED = 2     #: ``x̂ = e`` (``s`` small, ``c > 0``): the rotation is the identity
POLAR_ANTIPODAL = 3   #: ``x̂ = -e`` (``s`` small, ``c < 0``): no unique rotation plane

DEFAULT_ANTIPODAL_TOLERANCE = 1e-12
#: Above ``T·L`` (or ``n·n`` scalar convolutions of length ``T + L - 1``) ``method="auto"`` switches to FFTs.
FFT_CROSSOVER = 4096


# --------------------------------------------------------------------------------------------- validation
def _signal(x, name: str = "x", n: int | None = None) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 1 and n is not None and a.shape[0] == n:
        a = a[None, :]
    if a.ndim != 2:
        raise ValueError(f"{name} must be a (T, n) array of vectors; got shape {a.shape}.")
    if n is not None and a.shape[1] != n:
        raise ValueError(f"{name} has vectors of dimension {a.shape[1]}; expected {n}.")
    if a.shape[1] < 1:
        raise ValueError(f"{name} must have at least one coordinate.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinity.")
    return a


def _reference(reference: int, n: int) -> int:
    r = int(reference)
    if not 0 <= r < n:
        raise ValueError(f"reference index {reference} is out of range for dimension {n}.")
    return r


def _step(dt: float) -> float:
    d = float(dt)
    if not (math.isfinite(d) and d > 0.0):
        raise ValueError("dt must be a positive finite number.")
    return d


# --------------------------------------------------------------------------------------------- polar data
@dataclass(frozen=True)
class PolarDecomposition:
    """Polar data of a batch of vectors, one row per sample (see the module notes)."""

    reference: int
    magnitudes: np.ndarray     #: ``|x|``, shape (T,)
    cosines: np.ndarray        #: ``c = cos θ``, shape (T,)
    sines: np.ndarray          #: ``s = sin θ >= 0``, shape (T,)
    angles: np.ndarray         #: ``θ = atan2(s, c) ∈ [0, π]``, shape (T,)
    plane_vectors: np.ndarray  #: ``b`` (unit, ⊥ e), shape (T, n); zero rows where undefined
    status: np.ndarray         #: status codes, int8, shape (T,)

    @property
    def count(self) -> int:
        return int(self.magnitudes.shape[0])

    @property
    def dimensions(self) -> int:
        return int(self.plane_vectors.shape[1])


def polar_decomposition(x, reference: int = 0, *, antipodal_tolerance: float = DEFAULT_ANTIPODAL_TOLERANCE,
                        zero_tolerance: float = 0.0) -> PolarDecomposition:
    """Magnitude, angle from ``e_reference`` and rotation-plane vector of each row of ``x``.

    ``s`` is computed from the off-reference coordinates as ``|x_⊥| / |x|`` (no cancellation), ``c`` as
    ``x_r / |x|``; both are scaled by the largest coordinate first, so tiny or huge vectors do not underflow or
    overflow. A sample is aligned/antipodal when ``s <= antipodal_tolerance``.
    """
    a = _signal(x)
    t_count, n = a.shape
    r = _reference(reference, n)
    if not (antipodal_tolerance >= 0.0 and zero_tolerance >= 0.0):
        raise ValueError("Tolerances must be non-negative.")
    scale = np.max(np.abs(a), axis=1)
    safe = np.where(scale > 0.0, scale, 1.0)
    u = a / safe[:, None]
    mag_u = np.sqrt(np.einsum("ij,ij->i", u, u))
    mags = mag_u * scale
    perp = u.copy()
    perp[:, r] = 0.0
    perp_u = np.sqrt(np.einsum("ij,ij->i", perp, perp))
    status = np.full(t_count, POLAR_REGULAR, dtype=np.int8)
    zero = ~(mags > zero_tolerance)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(zero, 1.0, u[:, r] / np.where(zero, 1.0, mag_u))
        s = np.where(zero, 0.0, perp_u / np.where(zero, 1.0, mag_u))
    c = np.clip(c, -1.0, 1.0)
    s = np.clip(s, 0.0, 1.0)
    degenerate = ~zero & (s <= antipodal_tolerance)
    status[zero] = POLAR_ZERO
    status[degenerate & (c > 0.0)] = POLAR_ALIGNED
    status[degenerate & ~(c > 0.0)] = POLAR_ANTIPODAL
    regular = status == POLAR_REGULAR
    b = np.zeros_like(a)
    b[regular] = perp[regular] / perp_u[regular, None]
    # exact values at the degenerate ends keep M exactly the identity / undefined
    c = np.where(status == POLAR_ALIGNED, 1.0, np.where(status == POLAR_ANTIPODAL, -1.0, c))
    s = np.where(regular, s, 0.0)
    mags = np.where(zero, 0.0, mags)
    theta = np.where(status == POLAR_ANTIPODAL, math.pi, np.arctan2(s, c))
    return PolarDecomposition(r, mags, c, s, theta, b, status)


def _as_polar(x_or_pd, reference: int, antipodal_tolerance: float, zero_tolerance: float) -> PolarDecomposition:
    if isinstance(x_or_pd, PolarDecomposition):
        return x_or_pd
    return polar_decomposition(x_or_pd, reference, antipodal_tolerance=antipodal_tolerance, zero_tolerance=zero_tolerance)


def _resolve_antipodal(pd: PolarDecomposition, antipodal):
    """Returns ``(c, s, b, active)`` with the antipodal policy applied; ``active`` marks samples that contribute."""
    if isinstance(antipodal, str) and antipodal not in ("skip", "raise"):
        raise ValueError('antipodal must be "skip", "raise" or a fallback vector.')
    c, s, b = pd.cosines.copy(), pd.sines.copy(), pd.plane_vectors.copy()
    anti = pd.status == POLAR_ANTIPODAL
    active = pd.status != POLAR_ZERO
    if np.any(anti):
        if isinstance(antipodal, str):
            if antipodal == "raise":
                k = int(np.flatnonzero(anti)[0])
                raise ValueError(f"Sample {k} points along -e_{pd.reference}: the polar rotation has no unique plane.")
            active = active & ~anti
        else:
            p = np.asarray(antipodal, dtype=float).reshape(-1)
            if p.shape[0] != pd.dimensions or not np.all(np.isfinite(p)):
                raise ValueError("The antipodal fallback vector must be a finite vector of the space.")
            q = p.copy()
            q[pd.reference] = 0.0
            nq = float(np.linalg.norm(q))
            if not nq > 0.0:
                raise ValueError("The antipodal fallback vector must not be parallel to the reference axis.")
            b[anti] = q / nq
            c[anti], s[anti] = -1.0, 0.0
    return c, s, b, active


def polar_rotation_matrices(x, reference: int = 0, *, antipodal="skip",
                            antipodal_tolerance: float = DEFAULT_ANTIPODAL_TOLERANCE,
                            zero_tolerance: float = 0.0) -> np.ndarray:
    """``(T, n, n)`` matrices ``M_k`` of the polar rotations (zero matrices for samples that do not contribute)."""
    pd = _as_polar(x, reference, antipodal_tolerance, zero_tolerance)
    c, s, b, active = _resolve_antipodal(pd, antipodal)
    n, r = pd.dimensions, pd.reference
    e = np.zeros(n)
    e[r] = 1.0
    eye = np.eye(n)
    ee = np.outer(e, e)
    bb = np.einsum("ti,tj->tij", b, b)
    be = np.einsum("ti,j->tij", b, e)
    m = eye[None] + (c - 1.0)[:, None, None] * (ee[None] + bb) + s[:, None, None] * (be - np.transpose(be, (0, 2, 1)))
    m[~active] = 0.0
    return m


def polar_similarity_matrices(x, reference: int = 0, *, antipodal="skip",
                              antipodal_tolerance: float = DEFAULT_ANTIPODAL_TOLERANCE,
                              zero_tolerance: float = 0.0) -> np.ndarray:
    """``(T, n, n)`` similarity matrices ``|x_k| M_k`` of the polar similitudes (Dalal's scale-rotation)."""
    pd = _as_polar(x, reference, antipodal_tolerance, zero_tolerance)
    return pd.magnitudes[:, None, None] * polar_rotation_matrices(pd, antipodal=antipodal)


def polar_reflection_normals(x, reference: int = 0, *, antipodal="skip",
                             antipodal_tolerance: float = DEFAULT_ANTIPODAL_TOLERANCE,
                             zero_tolerance: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reflection normals of the polar similitudes.

    Returns ``(normals, scaling, active)``: ``normals`` has shape ``(T, 2, n)`` with ``normals[k] = [m_k, e]`` in
    NuGA's column order (``e`` is applied first), ``scaling = |x_k|`` and ``active`` marks the samples that
    contribute. ``m = cos(θ/2) e + sin(θ/2) b`` is computed from the half angle, which is accurate for all ``θ``.
    """
    pd = _as_polar(x, reference, antipodal_tolerance, zero_tolerance)
    c, s, b, active = _resolve_antipodal(pd, antipodal)
    theta = np.arctan2(s, c)
    theta = np.where((pd.status == POLAR_ANTIPODAL) & active, math.pi, theta)
    n, r = pd.dimensions, pd.reference
    e = np.zeros(n)
    e[r] = 1.0
    m = np.cos(theta / 2.0)[:, None] * e[None] + np.sin(theta / 2.0)[:, None] * b
    normals = np.stack([m, np.broadcast_to(e, m.shape)], axis=1).copy()
    return normals, pd.magnitudes.copy(), active


def polar_similitudes(space, x, reference: int = 0, *, antipodal="skip",
                      antipodal_tolerance: float = DEFAULT_ANTIPODAL_TOLERANCE, zero_tolerance: float = 0.0) -> list:
    """The polar similitudes as NuGA similitude objects of the Euclidean ``space`` (``None`` where undefined)."""
    if "Euclidean" not in type(space).__name__:
        raise ValueError("Polar similitudes are defined for Euclidean spaces only.")
    a = _signal(x, n=space.dimensions)
    normals, scaling, active = polar_reflection_normals(a, reference, antipodal=antipodal,
                                                        antipodal_tolerance=antipodal_tolerance,
                                                        zero_tolerance=zero_tolerance)
    return [space.similitude(normals[k].T.copy(), float(scaling[k])) if active[k] else None for k in range(len(scaling))]


# --------------------------------------------------------------------------------------------- batched maps
def scale_rotate_batch(x, v, reference: int = 0, *, antipodal="skip",
                       antipodal_tolerance: float = DEFAULT_ANTIPODAL_TOLERANCE, zero_tolerance: float = 0.0) -> np.ndarray:
    """Pairwise scale-rotations ``|x_k| R_{x_k}(v_k)``: the batched form of ``polar_similitude(x_k).map_vector(v_k)``.

    ``v`` is ``(T, n)``, or one vector ``(n,)`` applied to every sample. Samples that do not contribute (zero
    ``x``, skipped antipodal ``x``) give zero rows. Cost ``O(T n)``.
    """
    pd = _as_polar(x, reference, antipodal_tolerance, zero_tolerance)
    n, r = pd.dimensions, pd.reference
    vv = np.asarray(v, dtype=float)
    vv = np.broadcast_to(vv, (pd.count, n)) if vv.ndim == 1 else vv
    vv = _signal(vv, "v", n)
    if vv.shape[0] != pd.count:
        raise ValueError("x and v must have the same number of samples.")
    c, s, b, active = _resolve_antipodal(pd, antipodal)
    va = vv[:, r]
    vb = np.einsum("ij,ij->i", vv, b)
    k1 = va * (c - 1.0) - vb * s
    k2 = va * s + vb * (c - 1.0)
    out = vv + k2[:, None] * b
    out[:, r] += k1
    out *= pd.magnitudes[:, None]
    out[~active] = 0.0
    return out


def map_vectors_by_reflections_batch(normals, scaling, v) -> np.ndarray:
    """Applies one similitude per sample, given by reflection normals: ``out_k = scaling_k · (H_{k,0} ⋯ H_{k,K-1}) v_k``.

    ``normals`` has shape ``(T, K, n)``; as in ``space.similitude(columns)``, the **last** normal of each row is
    applied first. Normals need not be unit (each reflection is ``v - 2 (v·m)/(m·m) m``); a zero normal raises.
    ``scaling`` is a scalar or ``(T,)``. This is the generic batched similitude map; the polar case is
    :func:`scale_rotate_batch`.
    """
    nm = np.asarray(normals, dtype=float)
    if nm.ndim != 3:
        raise ValueError("normals must be a (T, K, n) array.")
    t_count, k_count, n = nm.shape
    vv = _signal(v, "v", n)
    if vv.shape[0] != t_count:
        raise ValueError("normals and v must have the same number of samples.")
    sc = np.broadcast_to(np.asarray(scaling, dtype=float), (t_count,))
    if not (np.all(np.isfinite(nm)) and np.all(np.isfinite(sc))):
        raise ValueError("normals and scaling must be finite.")
    nn = np.einsum("tki,tki->tk", nm, nm)
    if np.any(nn <= 0.0):
        raise ValueError("A reflection normal is zero.")
    out = vv.copy()
    for k in range(k_count - 1, -1, -1):
        d = np.einsum("ti,ti->t", out, nm[:, k]) / nn[:, k]
        out -= (2.0 * d)[:, None] * nm[:, k]
    return out * sc[:, None]


# --------------------------------------------------------------------------------------------- convolution
def _next_pow2(m: int) -> int:
    p = 1
    while p < m:
        p <<= 1
    return p


def _choose_method(method: str, t_count: int, l_count: int) -> str:
    if method not in ("auto", "direct", "fft"):
        raise ValueError('method must be "auto", "direct" or "fft".')
    if method != "auto":
        return method
    return "fft" if min(t_count, l_count) > 32 and t_count * l_count > FFT_CROSSOVER else "direct"


def matrix_sequence_convolve(s, h, dt: float = 1.0, method: str = "auto") -> np.ndarray:
    """Causal convolution of a matrix sequence with a vector sequence: ``y_k = Δt Σ_{j} S_j h_{k-j}``.

    ``s`` is ``(T, n, n)`` (for example the similarity matrices of any similitude sequence: polar, TOP-wise or
    user-defined rotors), ``h`` is ``(L, n)`` sampled from ``t = 0``. The output has the length ``T`` of ``s``.
    ``method="fft"`` evaluates the ``n²`` scalar convolutions with real FFTs of length ``≥ T + L - 1``; ``"direct"``
    sums the terms; ``"auto"`` picks FFTs for long sequences.
    """
    sm = np.asarray(s, dtype=float)
    if sm.ndim != 3 or sm.shape[1] != sm.shape[2]:
        raise ValueError("s must be a (T, n, n) array.")
    t_count, n, _ = sm.shape
    hh = _signal(h, "h", n)
    if not np.all(np.isfinite(sm)):
        raise ValueError("s contains NaN or infinity.")
    d = _step(dt)
    l_count = hh.shape[0]
    if t_count == 0:
        return np.zeros((0, n))
    if _choose_method(method, t_count, l_count) == "direct":
        y = np.zeros((t_count, n))
        for j in range(min(l_count, t_count)):
            y[j:] += np.einsum("tab,b->ta", sm[: t_count - j], hh[j])
        return y * d
    p = _next_pow2(t_count + l_count - 1)
    sf = np.fft.rfft(sm, p, axis=0)                 # (p/2+1, n, n)
    hf = np.fft.rfft(hh, p, axis=0)                 # (p/2+1, n)
    yf = np.einsum("fab,fb->fa", sf, hf)
    return np.fft.irfft(yf, p, axis=0)[:t_count] * d


@dataclass(frozen=True)
class VVConvolution:
    """Output of :func:`vv_convolve`."""

    y: np.ndarray                #: (T, n) output on the grid of x
    zero_count: int              #: samples of x with |x| <= zero_tolerance (they contribute nothing)
    antipodal_count: int         #: samples of x along -e (skipped, or rotated by the fallback plane)
    method: str                  #: "direct" or "fft"


def vv_convolve(x, h, dt: float = 1.0, reference: int = 0, *, method: str = "auto", antipodal="skip",
                antipodal_tolerance: float = DEFAULT_ANTIPODAL_TOLERANCE, zero_tolerance: float = 0.0) -> VVConvolution:
    """Dalal's VV convolution (his eq. (4.29f)) on a uniform grid.

    ``y_k = Δt Σ_j |x_j| R_{x_j}(h_{k-j})``, with ``x`` given as ``(T, n)`` on ``t_j = t0 + jΔt`` and the impulse
    response ``h = T{e δ}`` as ``(L, n)`` on ``0, Δt, …``; ``y`` is returned on the grid of ``x``. ``"direct"`` costs
    ``O(T L n)``; ``"fft"`` writes the sum as ``n²`` scalar convolutions of the entries of ``|x_j| M_j`` with the
    components of ``h`` (:func:`matrix_sequence_convolve`), ``O(n² (T + L) log(T + L))``.
    """
    pd = polar_decomposition(x, reference, antipodal_tolerance=antipodal_tolerance, zero_tolerance=zero_tolerance)
    n, r = pd.dimensions, pd.reference
    hh = _signal(h, "h", n)
    d = _step(dt)
    t_count, l_count = pd.count, hh.shape[0]
    chosen = _choose_method(method, t_count, l_count)
    zero_count = int(np.count_nonzero(pd.status == POLAR_ZERO))
    anti_count = int(np.count_nonzero(pd.status == POLAR_ANTIPODAL))
    if chosen == "fft":
        y = matrix_sequence_convolve(polar_similarity_matrices(pd, antipodal=antipodal), hh, d, "fft")
        return VVConvolution(y, zero_count, anti_count, "fft")
    c, s, b, active = _resolve_antipodal(pd, antipodal)
    y = np.zeros((t_count, n))
    ha = hh[:, r]
    for j in np.flatnonzero(active):
        m = min(l_count, t_count - j)
        hv = hh[:m]
        vb = hv @ b[j]
        k1 = ha[:m] * (c[j] - 1.0) - vb * s[j]
        k2 = ha[:m] * s[j] + vb * (c[j] - 1.0)
        rot = hv + k2[:, None] * b[j][None, :]
        rot[:, r] += k1
        y[j: j + m] += pd.magnitudes[j] * rot
    return VVConvolution(y * d, zero_count, anti_count, "direct")


def vv_convolve_at(x, h, dt: float, indices, reference: int = 0, *, antipodal="skip",
                   antipodal_tolerance: float = DEFAULT_ANTIPODAL_TOLERANCE, zero_tolerance: float = 0.0) -> np.ndarray:
    """The VV convolution at selected output indices only (direct sums, ``O(len(indices) · L · n)``)."""
    a = _signal(x)
    n = a.shape[1]
    hh = _signal(h, "h", n)
    d = _step(dt)
    idx = np.asarray(indices, dtype=int).reshape(-1)
    if np.any(idx < 0) or np.any(idx >= a.shape[0]):
        raise ValueError("An output index is out of range.")
    out = np.zeros((idx.shape[0], n))
    for q, k in enumerate(idx):
        j0 = max(0, k - hh.shape[0] + 1)
        js = np.arange(j0, k + 1)
        out[q] = scale_rotate_batch(a[js], hh[k - js], reference, antipodal=antipodal,
                                    antipodal_tolerance=antipodal_tolerance, zero_tolerance=zero_tolerance).sum(axis=0) * d
    return out


# --------------------------------------------------------------------------------------------- planes and spectra
def canonical_planes(n: int) -> np.ndarray:
    """Dalal's canonical totally orthogonal planes ``j_k = e_{2k-1} e_{2k}`` as ``(⌈n/2⌉, 2, n)`` pairs ``(u, w)``.

    For odd ``n`` the last entry is the line ``(e_n, 0)`` (Dalal embeds R^n in R^{n+1}; the extra axis carries
    nothing, so the last component is real).
    """
    n = int(n)
    if n < 1:
        raise ValueError("The dimension must be positive.")
    p = (n + 1) // 2
    planes = np.zeros((p, 2, n))
    for k in range(p):
        planes[k, 0, 2 * k] = 1.0
        if 2 * k + 1 < n:
            planes[k, 1, 2 * k + 1] = 1.0
    return planes


def invariant_planes(bivector) -> tuple[np.ndarray, np.ndarray]:
    """Invariant planes and rates of a Euclidean bivector (via ``decompose_to_blades``): ``(planes (P,2,n), rates (P,))``.

    A signal ``x(t) = exp(t L) x0`` generated by the bivector's isometry generator rotates in plane ``p`` at the
    rate ``rates[p]``; its planar spectra in these planes (rather than the canonical ones) each show one line.
    """
    blades = bivector.decompose_to_blades()
    if not blades:
        return np.zeros((0, 2, 0)), np.zeros(0)
    planes = np.stack([np.asarray(bl.basis_matrix, dtype=float).T for bl in blades])
    rates = np.array([float(bl.weight) for bl in blades])
    return planes, rates


def _planes(planes, n: int) -> np.ndarray:
    pl = canonical_planes(n) if planes is None else np.asarray(planes, dtype=float)
    if pl.ndim != 3 or pl.shape[1] != 2 or pl.shape[2] != n:
        raise ValueError(f"planes must be a (P, 2, {n}) array of (u, w) pairs.")
    if not np.all(np.isfinite(pl)):
        raise ValueError("planes contain NaN or infinity.")
    for k in range(pl.shape[0]):
        u, w = pl[k]
        nu, nw = float(u @ u), float(w @ w)
        if abs(nu - 1.0) > 1e-9 or abs(float(u @ w)) > 1e-9 or not (nw == 0.0 or abs(nw - 1.0) <= 1e-9):
            raise ValueError(f"Plane {k} is not an orthonormal pair (u, w) (w may be zero for a line).")
    return pl


def planar_components(x, planes=None) -> np.ndarray:
    """Complex planar components ``z_p(t_k) = x_k·u_p + i x_k·w_p``, shape ``(P, T)``."""
    a = _signal(x)
    pl = _planes(planes, a.shape[1])
    return (a @ pl[:, 0].T + 1j * (a @ pl[:, 1].T)).T


def planar_spectra(x, dt: float, t0: float, omegas, planes=None) -> np.ndarray:
    """Planar spectra ``X_p(ω) = Σ_k z_p(t_k) e^{-iω t_k} Δt`` at arbitrary frequencies, shape ``(P, W)``.

    With the canonical planes this is Dalal's eq. (5.19) (each planar component read as a complex signal).
    Cost ``O(P T W)``; for the DFT grid use :func:`planar_spectra_dft`.
    """
    z = planar_components(x, planes)
    d = _step(dt)
    w = np.asarray(omegas, dtype=float).reshape(-1)
    if not np.all(np.isfinite(w)) or not math.isfinite(float(t0)):
        raise ValueError("omegas and t0 must be finite.")
    t = float(t0) + d * np.arange(z.shape[1])
    out = np.empty((z.shape[0], w.shape[0]), dtype=complex)
    chunk = max(1, (1 << 20) // max(1, z.shape[1]))
    for a in range(0, w.shape[0], chunk):
        e = np.exp(-1j * np.outer(t, w[a: a + chunk]))
        out[:, a: a + chunk] = z @ e
    return out * d


def planar_spectra_dft(x, dt: float, t0: float = 0.0, planes=None) -> tuple[np.ndarray, np.ndarray]:
    """Planar spectra on the DFT grid ``ω_q = 2π q / (T Δt)`` (``q`` in ``numpy.fft.fftfreq`` order), by FFT.

    Returns ``(omegas (T,), spectra (P, T))`` with the same normalisation as :func:`planar_spectra`.
    """
    z = planar_components(x, planes)
    d = _step(dt)
    t_count = z.shape[1]
    omegas = 2.0 * math.pi * np.fft.fftfreq(t_count, d)
    spectra = np.fft.fft(z, axis=1) * (d * np.exp(-1j * omegas * float(t0)))[None, :]
    return omegas, spectra


def planar_inverse_dft(spectra, dt: float, t0: float = 0.0, planes=None, n: int | None = None) -> np.ndarray:
    """Inverse of :func:`planar_spectra_dft`: ``x_k = Σ_p (u_p Re z_p(t_k) + w_p Im z_p(t_k))``, shape ``(T, n)``.

    Exact (to rounding) when the planes are orthonormal and together span R^n, e.g. the canonical planes or the
    invariant planes of a non-degenerate generator. For a line (``w = 0``) the imaginary part is discarded.
    """
    sp = np.asarray(spectra, dtype=complex)
    if sp.ndim != 2:
        raise ValueError("spectra must be a (P, T) array.")
    if planes is None:
        if n is None:
            raise ValueError("Give the dimension n when using the canonical planes.")
        pl = _planes(None, int(n))
    else:
        pl = np.asarray(planes, dtype=float)
        pl = _planes(pl, pl.shape[2])
    if pl.shape[0] != sp.shape[0]:
        raise ValueError("spectra and planes disagree on the number of planes.")
    d = _step(dt)
    t_count = sp.shape[1]
    omegas = 2.0 * math.pi * np.fft.fftfreq(t_count, d)
    z = np.fft.ifft(sp * np.exp(1j * omegas * float(t0))[None, :] / d, axis=1)
    return z.real.T @ pl[:, 0] + z.imag.T @ pl[:, 1]


def sandwich_fourier_transform(x, dt: float, t0: float, plane, omegas) -> np.ndarray:
    """Dalal's sandwich Fourier transform (his eq. (5.1)) in one plane ``j = u ∧ w``, as vectors, shape ``(W, n)``.

    ``F_j{x}(ω) = Σ_k e^{j ω t_k/2} x_k e^{-j ω t_k/2} Δt``. The sandwich rotates the in-plane part by ``-ω t``
    (with the convention that ``e^{-jθ/2} v e^{jθ/2}`` turns ``u`` toward ``w``) and leaves the rest fixed, so
    ``F_j{x}(ω) = u Re Z(ω) + w Im Z(ω) + Σ_k x_{⊥,k} Δt`` with ``Z`` the spectrum of ``z = x·u + i x·w``.
    """
    a = _signal(x)
    pl = _planes(np.asarray(plane, dtype=float).reshape(1, 2, a.shape[1]), a.shape[1])
    if float(pl[0, 1] @ pl[0, 1]) == 0.0:
        raise ValueError("The sandwich transform needs a plane (w must be a unit vector).")
    u, w = pl[0]
    zspec = planar_spectra(a, dt, t0, omegas, pl)[0]
    perp = a - np.outer(a @ u, u) - np.outer(a @ w, w)
    dc = perp.sum(axis=0) * _step(dt)
    return np.outer(zspec.real, u) + np.outer(zspec.imag, w) + dc[None, :]
