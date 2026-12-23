"""Polarization: every Fourier coefficient of a vector signal is a pair of counter-rotating circles.

Theorem 6: with an oriented orthonormal basis (p, q) of the plane of z and e± = (p ± jq)/√2, z = αe₊ + βe₋. The
curves Re(αe₊e^{jθ}) and Re(βe₋e^{jθ}) are circles of radii |α|/√2 and |β|/√2 that turn in opposite senses, and the
ellipse Re(z e^{jθ}) has semi-axes (|α| ± |β|)/√2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from ._kernels import bilinear_dot, unit_roots
from .operators import is_self_conjugate_sequence
from .transforms import SequenceTransform, harmonic_count, phasor


# ---------------------------------------------------------------- isotropy

def is_isotropic(w, tolerance: float = 1e-12) -> bool:
    """True when w·w = 0 (no conjugation), that is, when Re(w e^{jθ}) is a circle."""
    norm2 = float(np.sum(np.abs(w) ** 2))
    return abs(bilinear_dot(w, w)) <= tolerance * max(norm2, 5e-324)


def sequence_self_product(n: int, k: int) -> complex:
    """sₖ·sₖ, computed by summation. It is 1 when 2k ≡ 0 (mod n) and 0 otherwise (Theorem 10)."""
    return complex(np.mean(unit_roots(n, 2 * k * np.arange(n))))


def radius_spread(w, samples: int = 721) -> float:
    """max − min of ‖Re(w e^{jθ})‖ over equally spaced angles; zero for a circle."""
    e = unit_roots(samples, np.arange(samples))
    r = np.linalg.norm(np.outer(e, w).real, axis=1)
    return float(r.max() - r.min())


# ---------------------------------------------------------------- decomposition of one coefficient

@dataclass(frozen=True)
class CircularComponent:
    """The component c·e±, whose trajectory Re(c e± e^{jθ}) is a circle in the oriented plane (p, q)."""

    coefficient: complex
    is_plus: bool
    p: np.ndarray
    q: np.ndarray

    @property
    def basis(self) -> np.ndarray:
        """The isotropic unit vector e₊ or e₋ = (p ± jq)/√2."""
        return (self.p + (1j if self.is_plus else -1j) * self.q) / math.sqrt(2)

    @property
    def phasor(self) -> np.ndarray:
        """The component c·e± itself."""
        return self.coefficient * self.basis

    @property
    def radius(self) -> float:
        """``sqrt(|ρ²|)`` of an IPNS sphere."""
        return abs(self.coefficient) / math.sqrt(2)

    @property
    def sense(self) -> int:
        """+1 when the point turns from p to q (e₋), −1 when it turns from p to −q (e₊)."""
        return -1 if self.is_plus else 1

    def evaluate(self, theta: float) -> np.ndarray:
        """The point Re(c e± e^{jθ})."""
        return (self.phasor * np.exp(1j * theta)).real


@dataclass(frozen=True)
class PolarizationResult:
    """The two circles of a coefficient. ``out_of_plane_residual`` is non-zero only for a prescribed plane."""

    plus: CircularComponent
    minus: CircularComponent
    is_linear: bool
    out_of_plane_residual: float

    @property
    def semi_major(self) -> float:
        """The larger semi-axis of the ellipse."""
        return (abs(self.plus.coefficient) + abs(self.minus.coefficient)) / math.sqrt(2)

    @property
    def semi_minor(self) -> float:
        """The smaller semi-axis of the ellipse."""
        return abs(abs(self.plus.coefficient) - abs(self.minus.coefficient)) / math.sqrt(2)

    @property
    def energy(self) -> float:
        """|c₊|² + |c₋|², which equals ‖z‖² for a plane that contains z."""
        return abs(self.plus.coefficient) ** 2 + abs(self.minus.coefficient) ** 2

    def reconstruct(self) -> np.ndarray:
        """The sum of the two components."""
        return self.plus.phasor + self.minus.phasor


def polarization_in_plane(z, p, q) -> PolarizationResult:
    """Split z in a prescribed oriented orthonormal plane. This is linear in z."""
    z = np.asarray(z, dtype=complex)
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    plus, minus = (replace(c, coefficient=complex(np.vdot(c.basis, z)))
                   for c in (CircularComponent(0j, True, p, q), CircularComponent(0j, False, p, q)))
    a, b = z.real, z.imag
    cross = math.sqrt(max(0.0, float((a @ a) * (b @ b) - (a @ b) ** 2)))
    return PolarizationResult(plus, minus, cross <= 1e-12 * max(1.0, float(a @ a + b @ b)),
                              float(np.linalg.norm(z - plus.phasor - minus.phasor)))


def polarization(z, tolerance: float = 1e-12) -> PolarizationResult:
    """Split z in its own plane span{Re z, Im z}, oriented by Re z ∧ Im z. Exact, but not additive in z."""
    z = np.asarray(z, dtype=complex)
    if z.ndim != 1 or len(z) < 2:
        raise ValueError("Polarization needs a vector with at least two channels.")
    a, b = z.real, z.imag
    na, scale = np.linalg.norm(a), max(np.linalg.norm(a), np.linalg.norm(b))
    if scale == 0:
        eye = np.eye(len(z))
        return replace(polarization_in_plane(z, eye[0], eye[1]), is_linear=True)
    lead, other = (a, b) if na >= tolerance * scale else (b, a)
    p = lead / np.linalg.norm(lead)
    r = other - (p @ other) * p
    linear = bool(np.linalg.norm(r) <= tolerance * scale)
    if linear:  # any plane through p works: use the coordinate axis least aligned with p
        r = np.eye(len(z))[np.argmin(np.abs(p))]
        r = r - (p @ r) * p
    q = r / np.linalg.norm(r)
    q -= (p @ q) * p  # one more step keeps q ⟂ p when z is almost linearly polarized
    return replace(polarization_in_plane(z, p, q / np.linalg.norm(q)), is_linear=linear)


# ---------------------------------------------------------------- the polarized harmonic spectrum

class PlaneMode(Enum):
    """Planes fixed by the channel symmetry (a linear analysis) or adapted to each coefficient (not additive)."""

    SYMMETRY_FIXED = "symmetry-fixed"
    SIGNAL_ADAPTIVE = "signal-adaptive"


@dataclass(frozen=True)
class SpectrumComponent:
    """One component Re(w e^{j2πmt/T}); ``circle`` is None for an oscillation along a line."""

    harmonic: int
    piece: int
    phasor: np.ndarray
    circle: CircularComponent | None = None

    @property
    def is_circle(self) -> bool:
        """False for an oscillation along a line."""
        return self.circle is not None

    @property
    def size(self) -> float:
        """The circle radius, or the half-length of the line."""
        return self.circle.radius if self.circle else float(np.linalg.norm(self.phasor))


def sequence_plane(n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The oriented orthonormal plane √2(Re sₖ, Im sₖ) of the sequence pair (k, n − k), 0 < k < n/2."""
    s = math.sqrt(2) * SequenceTransform(n).balanced_set(k)
    return s.real, s.imag


@dataclass(frozen=True)
class PolarizedHarmonicSpectrum:
    """The analysis time → channels → geometry of a real periodic signal; every step preserves energy.

    In symmetry-fixed mode each harmonic is split into its n sequence components; the pair (k, n−k) is a pair of
    counter-rotating circles in one plane, and the zero and alternating sequences are lines (Theorem 10).
    """

    period: int
    channels: int
    mode: PlaneMode
    components: tuple[SpectrumComponent, ...]

    @classmethod
    def analyze(cls, x, mode: PlaneMode = PlaneMode.SYMMETRY_FIXED) -> "PolarizedHarmonicSpectrum":
        """The spectrum of a real signal of shape (T, N)."""
        x = np.asarray(x, dtype=float)
        period, n = x.shape
        seq = SequenceTransform(n)
        planes = {k: sequence_plane(n, k) for k in range(1, (n + 1) // 2)}
        parts = [SpectrumComponent(0, -1, phasor(x, 0) / 2)]
        for m in range(1, harmonic_count(period) + 1):
            z = phasor(x, m)
            if mode is PlaneMode.SIGNAL_ADAPTIVE:
                pol = polarization(z)
                parts += [SpectrumComponent(m, 0, c.phasor, c) for c in (pol.plus, pol.minus)]
                continue
            for k, qk in enumerate(seq.analyze(z)):
                circle = None
                if not is_self_conjugate_sequence(n, k):
                    circle = CircularComponent(complex(qk), 2 * k < n, *planes[min(k, n - k)])
                parts.append(SpectrumComponent(m, k, qk * seq.balanced_set(k), circle))
        if period % 2 == 0:
            parts.append(SpectrumComponent(period // 2, -1, phasor(x, period // 2) / 2))
        return cls(period, n, mode, tuple(parts))

    def reconstruct(self) -> np.ndarray:
        """The signal of shape (T, N)."""
        t = np.arange(self.period)
        return sum(np.outer(unit_roots(self.period, c.harmonic * t), c.phasor).real for c in self.components)

    @property
    def energy(self) -> float:
        """Equal to ‖x‖²."""
        t = self.period
        return sum((t if c.harmonic in (0, t / 2) else t / 2) * float(np.sum(np.abs(c.phasor) ** 2))
                   for c in self.components)
