"""SU(2) symmetry of dual-polarization signals: polarization-independent operators are quaternions (Theorem 13).

A Jones vector (Ex, Ey) is realified as (Re Ex, Re Ey, Im Ex, Im Ey). The commutant of SU(2) is spanned by I, the common
phase rotation i, the antilinear map 𝐣: (Ex, Ey) ↦ (−Ēy, Ēx) and 𝐤 = i𝐣. On m modes it is M_m(ℍ).
"""

from __future__ import annotations

import numpy as np

from ._kernels import as_rng, frobenius_inner, realify
from .commutant import IrreducibleType, IsotypicComponent
from .groups import FiniteMatrixGroup, ProductGroup, SymmetryGroup, quarter_turn, quarter_turn_matrix
from .operators import hilbert_matrix

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)

UNIT_I = quarter_turn_matrix(2)
UNIT_J = np.array([[0.0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]])
UNIT_K = UNIT_I @ UNIT_J
QUATERNION_BASIS = np.array([np.eye(4), UNIT_I, UNIT_J, UNIT_K])


def on_modes(g, modes: int = 1) -> np.ndarray:
    """The realification of I_m ⊗ g: the 2 × 2 complex matrix g on every mode."""
    return realify(np.kron(np.eye(modes), g))


def _suffix(modes: int) -> str:
    return "ℝ⁴" if modes == 1 else f"ℝ⁴ ⊗ ℝ^{modes}"


def quaternion_group(modes: int = 1) -> FiniteMatrixGroup:
    """Q₈ = ⟨iσx, iσy⟩ on m modes."""
    return FiniteMatrixGroup(f"Q8 on {_suffix(modes)}", [on_modes(1j * PAULI[k], modes) for k in (0, 1)])


class SpecialUnitaryPolarizationGroup(SymmetryGroup):
    """SU(2) on m Jones vectors. Its average is that of the finite subgroup Q₈, which has the same commutant."""

    def __init__(self, modes: int = 1) -> None:
        if modes < 1:
            raise ValueError("At least one mode is required.")
        self.modes, self.dimension, self.name = modes, 4 * modes, f"SU(2) on {_suffix(modes)}"
        self.generators = [on_modes(1j * s, modes) for s in PAULI]
        self._q8 = quaternion_group(modes)

    def average(self, a) -> np.ndarray:
        """The average ``∫ g A g⁻¹ dg`` over the group."""
        return self._q8.average(a)


def special_unitary(modes: int = 1) -> SpecialUnitaryPolarizationGroup:
    """SU(2) on m modes; commutant M_m(ℍ), dimension 4m²."""
    return SpecialUnitaryPolarizationGroup(modes)


def unitary(modes: int = 1) -> ProductGroup:
    """U(2) = SU(2) × U(1) on m modes; commutant M_m(ℂ), dimension 2m²."""
    return ProductGroup(special_unitary(modes), quarter_turn(2 * modes), f"U(2) on {_suffix(modes)}")


def random_su2(rng=None) -> np.ndarray:
    """A Haar-random element of SU(2)."""
    q = as_rng(rng).standard_normal(4)
    a, b, c, d = q / np.linalg.norm(q)
    return np.array([[a + 1j * b, -c + 1j * d], [c + 1j * d, a - 1j * b]])


def to_quaternion(a) -> np.ndarray:
    """The coefficients (a, b, c, d) of the SU(2) average a·I + b·i + c·𝐣 + d·𝐤 of a 4 × 4 operator."""
    a = np.asarray(a, dtype=float)
    if a.shape != (4, 4):
        raise ValueError("A 4 × 4 operator is required.")
    return np.array([frobenius_inner(e, a) / 4 for e in QUATERNION_BASIS])


def from_quaternion(q) -> np.ndarray:
    """a·I + b·i + c·𝐣 + d·𝐤."""
    return np.tensordot(np.asarray(q, dtype=float), QUATERNION_BASIS, axes=1)


def passband_generators(period: int) -> list[np.ndarray]:
    """The su(2) generators on real two-channel signals, with i realised by the Hilbert transform.

    Together with the time shift their commutant is the set of complex scalar filters (Theorem 13(c)).
    """
    h, eye = hilbert_matrix(period), np.eye(period)
    return [np.kron(h, PAULI[0].real), np.kron(eye, (1j * PAULI[1]).real), np.kron(h, PAULI[2].real)]


def predicted_time_invariant_class_dimension(period: int) -> int:
    """T + 1 for odd T."""
    if period % 2 == 0:
        raise ValueError("Use an odd period (no Nyquist bin).")
    return period + 1


def su2_decomposition(modes: int = 1) -> list[IsotypicComponent]:
    """The isotypic decomposition of ``modes`` copies of the Jones space."""
    return [IsotypicComponent("Jones space ℂ²", IrreducibleType.QUATERNIONIC, 4, modes)]
