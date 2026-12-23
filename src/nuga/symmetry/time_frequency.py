"""Time–frequency analysis of vector signals: channel-uniform maps and instantaneous polarization.

Theorem 14: a map applied to every channel alike commutes with every channel matrix, so symmetrical components can be
taken before or after windowing. Theorem 15: the polarization split of the analytic signal gives the instantaneous
ellipse. Signals have shape (T, N).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .polarization import PolarizationResult, polarization
from .transforms import SequenceTransform


class ChannelUniformAnalysis:
    """A linear map on scalar signals applied to every channel.

    ``linear_map`` takes an array (T, N) and returns an array (coefficients, N), acting along the first axis.
    """

    def __init__(self, name: str, input_length: int, linear_map: Callable[[np.ndarray], np.ndarray]) -> None:
        self.name, self.input_length, self._map = name, input_length, linear_map

    def apply(self, x) -> np.ndarray:
        """The map applied to every channel of x, shape (T, N)."""
        x = np.asarray(x)
        if len(x) != self.input_length:
            raise ValueError(f"Expected {self.input_length} samples.")
        return self._map(x[:, None])[:, 0] if x.ndim == 1 else self._map(x)

    def commutation_defect(self, g, x) -> float:
        """max |W(g x) − g W(x)|, zero up to rounding for every channel matrix g."""
        g, x = np.asarray(g), np.asarray(x)
        return float(np.max(np.abs(self.apply(x @ g.T) - self.apply(x) @ g.T)))

    @classmethod
    def stft(cls, window, hop: int, length: int, circular: bool = True) -> "ChannelUniformAnalysis":
        """Windowed unitary DFTs; coefficient index frame·L + bin.

        ``circular`` lets frames wrap around (then the STFT is a frame, see :func:`circular_stft_frame_bounds`);
        otherwise only the frames that fit are kept.
        """
        window = np.asarray(window, dtype=float)
        size = len(window)
        if hop < 1 or size > length:
            raise ValueError("Need 1 ≤ hop and window length ≤ signal length.")
        starts = np.arange(length // hop if circular else (length - size) // hop + 1) * hop
        index = (starts[:, None] + np.arange(size)) % length

        def run(x):
            frames = np.fft.fft(window[None, :, None] * x[index], axis=1, norm="ortho")
            return frames.reshape(-1, x.shape[1])

        return cls(f"STFT (L = {size}, hop {hop}{', circular' if circular else ''})", length, run)

    @classmethod
    def analytic(cls, length: int) -> "ChannelUniformAnalysis":
        """The analytic map x ↦ x + jHx."""
        return cls("analytic map", length, analytic_signal)


def circular_stft_frame_bounds(window, hop: int, length: int) -> tuple[float, float]:
    """(A, B) with A‖x‖² ≤ ‖STFT x‖² ≤ B‖x‖²; A = B for a periodic Hann window with hop L/4."""
    total = np.zeros(length)
    w2 = np.square(np.asarray(window, dtype=float))
    for s in range(0, length - hop + 1, hop):
        np.add.at(total, (s + np.arange(len(w2))) % length, w2)
    return float(total.min()), float(total.max())


def periodic_hann(length: int) -> np.ndarray:
    """sin²(πn/L). (The symmetric Hann window is ``numpy.hanning``.)"""
    return np.sin(np.pi * np.arange(length) / length) ** 2


def sequence_projectors(n: int) -> np.ndarray:
    """The projectors sₖsₖᴴ, shape (n, n, n)."""
    s = SequenceTransform(n).matrix
    return np.einsum("ik,jk->kij", s, s.conj())


def piece_energies(analysis, projectors) -> np.ndarray:
    """Energy per (piece, coefficient) of an analysis (coefficients, N); summed over pieces it is the tile energy."""
    return np.sum(np.abs(np.einsum("pij,cj->pci", np.asarray(projectors), np.asarray(analysis))) ** 2, axis=2)


# ---------------------------------------------------------------- instantaneous polarization

def analytic_signal(x) -> np.ndarray:
    """x + jHx along the first axis (SciPy's convention: DC and Nyquist are kept once, so Re z = x for real x)."""
    x = np.asarray(x)
    t = len(x)
    m = np.arange(t)
    mask = np.where((m == 0) | (2 * m == t), 1.0, np.where(2 * m < t, 2.0, 0.0))
    return np.fft.ifft(np.fft.fft(x, axis=0) * mask.reshape((-1,) + (1,) * (x.ndim - 1)), axis=0)


def instantaneous_polarization(z, t: int) -> PolarizationResult:
    """The polarization split of the analytic signal at sample t."""
    return polarization(np.asarray(z)[t])


def _gram(w):
    a, b = np.asarray(w).real, np.asarray(w).imag
    return np.sum(a * a, -1), np.sum(b * b, -1), np.sum(a * b, -1)


def semi_axes(w) -> tuple[np.ndarray, np.ndarray]:
    """Semi-axes (major, minor) of the ellipse Re(w e^{jφ}); works on the last axis of an array of coefficients."""
    aa, bb, ab = _gram(w)
    mean, radius = 0.5 * (aa + bb), np.hypot(0.5 * (aa - bb), ab)
    major2 = mean + radius
    # The product of the semi-axes is the area √(aa·bb − ab²), so the minor axis needs no cancelling difference.
    area = np.sqrt(np.maximum(aa * bb - ab * ab, 0.0))
    major = np.sqrt(major2)
    return major, np.divide(area, major, out=np.zeros_like(area), where=major > 0)


def major_axis(w) -> np.ndarray:
    """Unit major-axis direction of the ellipse (up to sign), on the last axis."""
    w = np.asarray(w)
    aa, bb, ab = _gram(w)
    angle = np.asarray(0.5 * np.arctan2(2 * ab, aa - bb))[..., None]
    axis = np.cos(angle) * w.real + np.sin(angle) * w.imag
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    return np.divide(axis, norm, out=axis.copy(), where=norm > 0)


def instantaneous_symmetrical_components(z) -> np.ndarray:
    """q(t) = Sₙᴴ z(t) for every t, shape (T, n)."""
    z = np.asarray(z)
    return SequenceTransform(z.shape[1]).analyze(z)


def major_axis_turns(z, p, q, step: int = 4) -> float:
    """Turns of the major axis over the record, in the oriented plane (p, q), from a least-squares line."""
    z = np.asarray(z)
    times = np.arange(0, len(z), step)
    axis = major_axis(z[times])
    doubled = np.unwrap(2 * np.arctan2(axis @ np.asarray(q), axis @ np.asarray(p)))
    return float(np.polyfit(times, doubled, 1)[0] / 2 * len(z) / (2 * math.pi))
