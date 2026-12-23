"""Passivity, gain and stability on the symmetry classes (Theorems 19–21).

An operator A is passive when ⟨x, Ax⟩ ≥ 0 for every x. Projecting on a symmetry class never decreases
λ_min(½(A + Aᵀ)) and never increases the gain ‖A‖₂.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .groups import SymmetryGroup
from .operators import CirculantOperator, _mirror
from .transforms import dft_matrix


def symmetric_part(a) -> np.ndarray:
    """½(A + Aᵀ)."""
    a = np.asarray(a, dtype=float)
    return 0.5 * (a + a.T)


def min_symmetric_eigenvalue(a) -> float:
    """The passivity margin λ_min(½(A + Aᵀ)); negative when A is not passive."""
    return float(np.linalg.eigvalsh(symmetric_part(a))[0])


def is_passive(a, tolerance: float = 1e-12) -> bool:
    """True if the symmetric part of A is positive semidefinite."""
    return min_symmetric_eigenvalue(a) >= -tolerance


def gain(a) -> float:
    """The L² gain ‖A‖₂."""
    return float(np.linalg.norm(a, 2))


@dataclass(frozen=True)
class PassivityCertificate:
    """Theorem 19(c): λ_min(sym A) ≥ margin − residual, with the margin of the projection of A."""

    margin: float
    residual: float
    frobenius_residual: float

    @property
    def lower_bound(self) -> float:
        """The guaranteed lower bound margin − residual of λ_min(sym A)."""
        return self.margin - self.residual

    @property
    def certified(self) -> bool:
        """A is strictly passive."""
        return self.residual < self.margin

    @property
    def frobenius_certified(self) -> bool:
        """The cheaper sufficient condition ρ_G(A)‖A‖_F < margin."""
        return self.frobenius_residual < self.margin


def certify_passivity(a, group: SymmetryGroup) -> PassivityCertificate:
    """Passivity of A from the projection on the class of the group and the size of the rest (Theorem 19(c))."""
    a = np.asarray(a, dtype=float)
    projected = group.average(a)
    residual = a - projected
    return PassivityCertificate(min_symmetric_eigenvalue(projected), gain(residual), float(np.linalg.norm(residual)))


def operator_from_surface(surface) -> np.ndarray:
    """The real operator on flattened signals (T, n) of a ℤₙ × ℤ_T convolution with transfer surface H(k, m).

    It is passive exactly when Re H ≥ 0 everywhere (Theorem 19(a)).
    """
    h = np.asarray(surface, dtype=complex)
    n, period = h.shape
    w = np.kron(dft_matrix(period), dft_matrix(n))
    a = w.conj().T @ (h.T.ravel()[:, None] * w)
    if np.max(np.abs(a.imag)) > 1e-9 * max(1.0, float(np.max(np.abs(a)))):
        raise ValueError("The surface must satisfy H(−k, −m) = conj H(k, m) for a real operator.")
    return a.real


def min_real_part(surface) -> float:
    """min Re H over the transfer surface."""
    return float(np.min(np.real(surface)))


def symmetrize_surface(surface) -> np.ndarray:
    """½(H + conj H(−k, −m)), the surface of a real operator."""
    h = np.asarray(surface, dtype=complex)
    return 0.5 * (h + _mirror(h).conj())


@dataclass(frozen=True)
class MemorylessPassivity:
    """A real 2 × 2 map split as rI + sJ plus a conjugate-linear part of size |b|: passive iff r ≥ |b| (Theorem 20(b))."""

    r: float
    s: float
    conjugate_magnitude: float

    #: ρ_J of a passive memoryless map is at most 1/√2.
    PASSIVE_RHO_BOUND = 1 / math.sqrt(2)

    @classmethod
    def from_matrix(cls, m) -> "MemorylessPassivity":
        """The split of a real 2 × 2 matrix."""
        m = np.asarray(m, dtype=float)
        if m.shape != (2, 2):
            raise ValueError("A 2 × 2 map is required.")
        return cls(float(m[0, 0] + m[1, 1]) / 2, float(m[1, 0] - m[0, 1]) / 2,
                   math.hypot(m[0, 0] - m[1, 1], m[0, 1] + m[1, 0]) / 2)

    @classmethod
    def from_dq_gains(cls, d_gain: float, q_gain: float) -> "MemorylessPassivity":
        """The split of ``diag(d_gain, q_gain)``."""
        return cls((d_gain + q_gain) / 2, 0.0, abs(d_gain - q_gain) / 2)

    @property
    def is_passive(self) -> bool:
        """True iff ``r ≥ |b|``."""
        return self.r >= self.conjugate_magnitude - 1e-15

    @property
    def rho_j(self) -> float:
        """The conjugate-linear share of the map."""
        d = math.hypot(self.r, self.s, self.conjugate_magnitude)
        return 0.0 if d == 0 else self.conjugate_magnitude / d


class BalancedStability:
    """Stability of a balanced (circulant) state matrix, one scalar test per sequence (Theorem 21).

    Any perturbation with ‖Δ‖₂ < ``margin`` = −max Re μₖ, balanced or not, leaves the loop stable (Bauer–Fike).
    """

    def __init__(self, first_column) -> None:
        self.loop = CirculantOperator(first_column)
        self.sequence_eigenvalues = self.loop.eigenvalues
        self.margin = -float(np.max(self.sequence_eigenvalues.real))

    @property
    def is_stable(self) -> bool:
        """True if all eigenvalues have a negative real part."""
        return self.margin > 0

    def certifies(self, perturbation) -> bool:
        """True if the gain ‖Δ‖₂ of the perturbation is below the margin."""
        return gain(perturbation) < self.margin

    def spectral_abscissa(self, perturbation) -> float:
        """The largest real part of the eigenvalues of the perturbed matrix."""
        return float(np.max(np.linalg.eigvals(self.loop.matrix + perturbation).real))
