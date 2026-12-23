"""The ladder of operator classes: less symmetry means a larger class (Table 4 and Corollary 1.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from . import groups as _g
from .commutant import OperatorClass
from .dihedral import dihedral_on_circuits, dihedral_phase_shift, dihedral_phase_shift_with_quarter_turn
from .groups import SymmetryGroup
from .operators import rho


class SymmetryRung(NamedTuple):
    """One row of the ladder: a symmetry and everything it fixes."""

    symmetry: str
    operator_class: str
    transform: str
    transfer_object: str
    source: str


LADDER_TABLE: tuple[SymmetryRung, ...] = (
    SymmetryRung("SO(N), N ≥ 3, with time shifts", "Scalar filters", "Fourier transform",
                 "One real-coefficient filter", "Dalal; Cor. 1.1"),
    SymmetryRung("SO(2)ᴹ (TOPs torus) + shifts", "Per-plane complex filters", "Per-plane FT",
                 "M complex responses", "Dalal TOPs; Cor. 1.2"),
    SymmetryRung("SU(2) on dual-polarization ℝ⁴ + shifts",
                 "Quaternion filters; time-invariant part complex scalar", "FT per polarization pair",
                 "One quaternion per frequency", "Thm 13"),
    SymmetryRung("Dₙ × U(1)_J (one frequency)", "Balanced reciprocal circuits", "Generalized Clarke Cₙ",
                 "⌊n/2⌋+1 complex gains, λₖ = λₙ₋ₖ", "Thm 12"),
    SymmetryRung("Dₙ × U(1)_J on c circuits", "Coupled reciprocal circuits", "Cₙ per circuit",
                 "c × c complex matrix per piece", "Thm 12, Prop. 12.1"),
    SymmetryRung("ℤₙ × U(1)_J (one frequency)", "Balanced circuits", "DFT over phases (Thm 8 sparse form)",
                 "n complex sequence gains", "Cor. 1.3"),
    SymmetryRung("ℤₙ only (one frequency)", "Balanced, widely linear", "Modal projectors + J-split",
                 "Complex gains + conjugate k → −k blocks", "Montoya–Eid; Cor. 1.3, Thm 2"),
    SymmetryRung("ℤₙ × ℤ_T (periodic)", "Balanced LTI periodic systems", "2-D DFT", "Surface H(k, m)", "Thm 3; Thm 4"),
    SymmetryRung("ℤₙ × twisted shifts at ω₀", "Balanced rotating-frame systems", "2-D DFT + mirror pairing",
                 "2 × 2 widely linear blocks on (ω, 2ω₀ − ω)", "Thm 5; passivity Thm 20"),
    SymmetryRung("ℤ_T₀ (period-T₀ shifts only)", "LPTV systems", "Harmonic transfer function",
                 "Matrix of sidebands", "literature"),
    SymmetryRung("None (time shifts only)", "All LTI multichannel systems", "FT + polarization split",
                 "Full matrix Ĥ(ω)", "Thm 3; Thm 6"),
    SymmetryRung("off the ladder", "Steered (rotor) convolutions: nonlinear", "none",
                 "Linear part h₁ (Haar projection) + nonlinear part", "Thms 16–18"),
)


@dataclass(frozen=True)
class PhasorRung:
    """A computable rung on the phasor space ℝ²ⁿ with the predicted dimension of its class."""

    name: str
    group: SymmetryGroup
    class_dimension: int


def cyclic_rungs(n: int) -> list[PhasorRung]:
    """ℤₙ × U(1)_J × ⟨K⟩ (n), ℤₙ × U(1)_J (2n), ℤₙ (4n), U(1)_J (2n²)."""
    return [
        PhasorRung("one real gain per sequence", _g.cyclic_phase_shift_with_quarter_turn_and_conjugation(n), n),
        PhasorRung("balanced circuits", _g.cyclic_phase_shift_with_quarter_turn(n), 2 * n),
        PhasorRung("balanced widely linear", _g.cyclic_phase_shift(n), 4 * n),
        PhasorRung("complex-linear", _g.quarter_turn(n), 2 * n * n),
    ]


def dihedral_rungs(n: int) -> list[PhasorRung]:
    """The cyclic rungs with phase-order reversal added."""
    return [
        PhasorRung("balanced reciprocal circuits", dihedral_phase_shift_with_quarter_turn(n), 2 * (n // 2 + 1)),
        PhasorRung("balanced reciprocal widely linear", dihedral_phase_shift(n), 4 * (n // 2 + 1)),
    ]


def circuit_rungs(n: int, circuits: int) -> list[PhasorRung]:
    """The ladder of c stacked n-phase circuits; dimensions 8, 16, 24 for n = 3, c = 2."""
    pieces, c2 = n // 2 + 1, 2 * circuits ** 2
    rungs = [PhasorRung("identical transposed circuits (sum/difference modes)",
                        dihedral_on_circuits(n, 2, include_circuit_swaps=True), 4 * pieces)] if circuits == 2 else []
    return rungs + [
        PhasorRung("transposed circuits (coupled reciprocal)", dihedral_on_circuits(n, circuits), c2 * pieces),
        PhasorRung("untransposed balanced circuits", dihedral_on_circuits(n, circuits, include_reversal=False), c2 * n),
    ]


def classify(a, rungs: list[PhasorRung] | None = None) -> list[tuple[PhasorRung, float]]:
    """ρ_G of a phasor operator (2n × 2n) for every rung (default: :func:`cyclic_rungs`)."""
    a = np.asarray(a, dtype=float)
    if len(a) % 2:
        raise ValueError("A phasor operator acts on ℝ²ⁿ.")
    return [(r, rho(a, r.group)) for r in (cyclic_rungs(len(a) // 2) if rungs is None else rungs)]


class SymmetrySignalModel:
    """A signal model (filters, signals, shifts) given by one choice of symmetry on signals of shape (T, N).

    The shifts are the generators of the symmetry and the filters are the operators that commute with it.
    """

    def __init__(self, symmetry: SymmetryGroup, period: int, channels: int) -> None:
        if symmetry.dimension != period * channels:
            raise ValueError("The symmetry must act on the signal space of dimension T·N.")
        self.symmetry, self.period, self.channels = symmetry, period, channels
        self.filters = OperatorClass(symmetry)

    @classmethod
    def cyclic_periodic(cls, channels: int, period: int) -> "SymmetrySignalModel":
        """ℤₙ × ℤ_T: balanced periodic polyphase signals. Its Fourier transform is :func:`~nuga.symmetry.joint_dft`,
        and the response of a filter is :meth:`ConvolutionOperator.transfer_surface`."""
        return cls(_g.channel_and_time(_g.cyclic_channel_shift(channels), period), period, channels)

    def is_filter(self, a, tolerance: float = 1e-10) -> bool:
        """True if A commutes with the symmetry."""
        return self.filters.contains(a, tolerance)

    def nearest_filter(self, a) -> np.ndarray:
        """The best approximation of A among the filters."""
        return self.symmetry.average(a)

    def rho(self, a) -> float:
        """The relative distance of A from the filters."""
        return rho(a, self.symmetry)

    def random_filter(self, rng=None) -> np.ndarray:
        """A random operator that commutes with the symmetry."""
        return self.filters.random(rng)
