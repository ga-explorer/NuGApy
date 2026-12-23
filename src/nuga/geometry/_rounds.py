"""Orthonormal bases of conformal rounds and tangents, and the centre and squared radius of such a
basis (C# ``ConformalRoundUtils``). Shared by the canonical ``(e₊, e₋)`` and the Witt ``(e_o, e_∞)`` models.

Every vector of the span is ``w·e_o + v + s·e_∞`` with a Euclidean part v. The span has one direction P with a
nonzero weight w, and k - 1 directions ``dᵢ + δᵢ·e_∞`` with zero weight. The centre c satisfies ``c·dᵢ = δᵢ``, and
``c - p`` lies in the span of the dᵢ, where ``p = v/w`` for P. The squared radius is ``|c - p|² - P²/w²`` for a direct
(OPNS) blade and its negative for a dual one.

If all basis vectors had a weight, the rounding errors of their coefficients would become errors of about
``ε·|c|²`` relative to c. :func:`create_basis` puts the weight in one vector only and makes that vector as short as
possible, so rounds far from the origin keep their accuracy.
"""

from __future__ import annotations

import math

import numpy as np

from ..kernels.utils import MACHINE_EPSILON


def create_basis(center: np.ndarray, attitude: np.ndarray, squared_radius: float,
                 origin_squared_norm: float, infinity_squared_norm: float):
    """Basis of ``(e_o + c + ½(|c|² + ρ²) e_∞) ∧ T_c[E]``, orthonormal in the Euclidean metric of the coordinates.

    ``attitude`` holds an orthonormal basis of E in its columns. The last two arguments are the Euclidean squared
    norms of the coordinates of ``e_o`` and ``e_∞``. Returns ``(euclidean, weights, infinities, factor)``: the
    Euclidean parts, the coefficients of ``e_o`` and ``e_∞``, and the factor between the blade and the wedge of the
    basis vectors.
    """
    n, k = center.shape[0], attitude.shape[1]
    a = np.array(attitude[:n, :], dtype=np.float64)
    y = a.T @ center
    p = center - a @ y
    factor = 1.0

    # Rotate the attitude basis so that only its first vector a has a component along c: c·a = pivot.
    pivot = float(y[0]) if k == 1 else math.hypot(*y)
    if k > 1 and pivot > 0.0:
        if y[0] >= 0.0:
            pivot = -pivot
        h = y.copy()
        h[0] -= pivot
        a -= np.outer(a @ h, (2.0 / float(h @ h)) * h)
        factor = -1.0

    # P = e_o + c⊥ + ½(|c|² + ρ²)·e_∞ + pivot·a, minus its projection on the translated vector a + pivot·e_∞.
    translated_squared = 1.0 + infinity_squared_norm * pivot * pivot
    infinity = 0.5 * (float(p @ p) - pivot * pivot + squared_radius) / translated_squared
    weights, infinities = np.zeros(k + 1), np.zeros(k + 1)
    if k > 0:
        translated = math.sqrt(translated_squared)
        p = p - (infinity * infinity_squared_norm * pivot) * a[:, 0]
        a[:, 0] /= translated
        infinities[1] = pivot / translated
        factor *= translated
    norm = math.sqrt(origin_squared_norm + infinity_squared_norm * infinity * infinity + float(p @ p))
    weights[0] = 1.0 / norm
    infinities[0] = infinity / norm
    return np.column_stack([p / norm, a]), weights, infinities, factor * norm


def decode(euclidean: np.ndarray, weights: np.ndarray, infinities: np.ndarray, is_tangent: bool) -> tuple[np.ndarray, float]:
    """Centre c and ρ² of the blade, where ρ² has the sign for a direct (OPNS) blade.

    A tangent of grade 1 is a null vector, so ``w = |v|²/(2s)`` gives its weight without cancellation when the point
    is far from the origin. ``is_tangent`` allows this and returns ``ρ² = 0``.
    """
    k = euclidean.shape[1]
    norm = math.hypot(*weights) if k else 0.0
    # The coefficients of a unit vector have rounding errors of about ε, so a smaller weight carries no information.
    if not norm > 64.0 * MACHINE_EPSILON or not math.isfinite(norm):
        raise RuntimeError("Degenerate round: ∞⌋X vanishes, so the blade has no centre.")

    # The reflection H = I - 2hhᵀ/(hᵀh) maps the weights to (∓norm, 0, ..., 0). The same H acts on the columns.
    w = -norm if weights[0] >= 0.0 else norm
    h = weights.copy()
    h[0] -= w
    scaled = (2.0 / float(h @ h)) * h
    v = euclidean - np.outer(euclidean @ h, scaled)
    s = infinities - float(infinities @ h) * scaled

    square = float(v[:, 0] @ v[:, 0])
    if is_tangent and k == 1 and abs(s[0]) > abs(w):
        w = square / (2.0 * s[0])
    point = v[:, 0] / w
    point_square = square / w / w - 2.0 * (s[0] / w)
    if k == 1:
        return point, 0.0 if is_tangent else -point_square

    # c = p + D·(DᵀD)⁻¹·(δ - Dᵀp) through D = QR: c - p = Q·R⁻ᵀ·(δ - Dᵀp).
    d = v[:, 1:]
    q, r = np.linalg.qr(d)
    offset = q @ np.linalg.solve(r.T, s[1:] - d.T @ point)
    return point + offset, 0.0 if is_tangent else float(offset @ offset) - point_square


__all__ = ["create_basis", "decode"]
