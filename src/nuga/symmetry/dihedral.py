"""Dihedral channel symmetry Dₙ = ⟨P, R⟩: cyclic phase shift P and phase-order reversal R (Theorem 12).

Each rotation plane is of complex type under ℤₙ but of real type under Dₙ, so on c copies of ℝⁿ the commutant is a sum of
full matrix algebras M_c(ℝ), one per piece. With the quarter-turn J the class is the balanced *reciprocal* circuits.
Copies are stacked: index copy·n + i.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .commutant import IrreducibleType, IsotypicComponent
from .groups import FiniteMatrixGroup, ProductGroup, cyclic_shift_matrix, quarter_turn, reversal_matrix
from .transforms import ClarkeTransform


@dataclass(frozen=True)
class DihedralPiece:
    """One isotypic piece of Dₙ on ℝⁿ; ``basis`` holds its one or two orthonormal vectors as rows."""

    label: str
    basis: np.ndarray

    @property
    def projector(self) -> np.ndarray:
        """The orthogonal projector on the piece."""
        return self.basis.T @ self.basis

    @property
    def dimension(self) -> int:
        """The dimension of the piece, 1 or 2."""
        return len(self.basis)


def _check(n: int) -> None:
    if n < 3:
        raise ValueError("Dₙ is used here for n ≥ 3.")


def dihedral_on_copies(n: int, copies: int) -> FiniteMatrixGroup:
    """Dₙ on ``copies`` stacked copies of ℝⁿ, as I ⊗ g."""
    _check(n)
    eye = np.eye(copies)
    space = f"ℝ^{n}" if copies == 1 else f"ℝ^{n} ⊗ ℝ^{copies}"
    return FiniteMatrixGroup(f"D{n} on {space}",
                             [np.kron(eye, cyclic_shift_matrix(n)), np.kron(eye, reversal_matrix(n))])


def dihedral(n: int) -> FiniteMatrixGroup:
    """Dₙ on ℝⁿ. Commutant: symmetric circulants, dimension ⌊n/2⌋ + 1."""
    return dihedral_on_copies(n, 1)


def dihedral_phase_shift(n: int) -> FiniteMatrixGroup:
    """Dₙ on the phasor space ℝ²ⁿ without J: dimension 4(⌊n/2⌋ + 1), not commutative."""
    return dihedral_on_copies(n, 2)


def dihedral_phase_shift_with_quarter_turn(n: int) -> ProductGroup:
    """Dₙ × U(1)_J: balanced reciprocal circuits, dimension 2(⌊n/2⌋ + 1)."""
    return ProductGroup(dihedral_phase_shift(n), quarter_turn(n), f"D{n} × U(1)_J on ℝ^{2 * n}")


def dihedral_on_circuits(n: int, circuits: int, include_reversal: bool = True,
                         include_circuit_swaps: bool = False) -> ProductGroup:
    """The symmetry of c stacked n-phase circuits on ℂⁿ ⊗ ℂᶜ, index (Re | Im)·cn + circuit·n + phase.

    Without reversal: ℤₙ × U(1)_J (untransposed circuits). ``include_circuit_swaps`` adds all permutations of identical
    circuits.
    """
    _check(n)
    if circuits < 1:
        raise ValueError("At least one circuit is required.")
    copies = np.eye(2 * circuits)
    gens = [np.kron(copies, cyclic_shift_matrix(n))]
    if include_reversal:
        gens.append(np.kron(copies, reversal_matrix(n)))
    swaps = include_circuit_swaps and circuits > 1
    if swaps:
        transposition = np.eye(circuits)[[1, 0, *range(2, circuits)]]
        gens.append(np.kron(np.kron(np.eye(2), transposition), np.eye(n)))
        if circuits > 2:
            gens.append(np.kron(np.kron(np.eye(2), cyclic_shift_matrix(circuits)), np.eye(n)))
    name = f"{'D' if include_reversal else 'ℤ'}{n}{f' × S{circuits}' if swaps else ''}"
    return ProductGroup(FiniteMatrixGroup(f"{name} on {circuits} circuits", gens), quarter_turn(circuits * n),
                        f"{name} × U(1)_J on ℂ^{n} ⊗ ℂ^{circuits}")


def dihedral_pieces(n: int) -> list[DihedralPiece]:
    """The pieces of ℝⁿ (rows of the Clarke matrix): zero sequence, planes (k, n−k), alternating sequence (even n)."""
    c = ClarkeTransform(n).matrix
    pieces = [DihedralPiece("zero sequence", c[:1])]
    pieces += [DihedralPiece(f"plane of sequences ({k}, {n - k})", c[2 * k - 1:2 * k + 1])
               for k in range(1, (n - 1) // 2 + 1)]
    if n % 2 == 0:
        pieces.append(DihedralPiece("alternating sequence", c[n - 1:]))
    return pieces


def dihedral_decomposition(n: int, copies: int = 1) -> list[IsotypicComponent]:
    """Dₙ on c copies of ℝⁿ: every piece is of real type with multiplicity c."""
    return [IsotypicComponent(p.label, IrreducibleType.REAL, p.dimension, copies) for p in dihedral_pieces(n)]


def dihedral_circuit_decomposition(n: int, circuits: int = 1) -> list[IsotypicComponent]:
    """Dₙ × U(1)_J on c circuits: every piece is one complex-type block of multiplicity c."""
    return [IsotypicComponent(p.label, IrreducibleType.COMPLEX, 2 * p.dimension, circuits) for p in dihedral_pieces(n)]


def transfer_blocks(a, n: int, copies: int) -> list[np.ndarray]:
    """The c × c real matrix M_ρ of every piece of an equivariant operator A = Σ M_ρ ⊗ Π_ρ."""
    blocks = np.asarray(a, dtype=float).reshape(copies, n, copies, n)
    return [np.einsum("i,ricj,j->rc", p.basis[0], blocks, p.basis[0]) for p in dihedral_pieces(n)]


def from_transfer_blocks(blocks, n: int) -> np.ndarray:
    """A = Σ M_ρ ⊗ Π_ρ, the inverse of :func:`transfer_blocks`."""
    pieces = dihedral_pieces(n)
    if len(blocks) != len(pieces):
        raise ValueError("One block per piece is required.")
    return sum(np.kron(b, p.projector) for b, p in zip(blocks, pieces))
