"""Commutants: the operators that commute with a symmetry, computed numerically and predicted by Theorem 1.

Theorem 1 (real Schur structure): if V = ⊕ Wᵢ^{mᵢ} with inequivalent real irreducibles Wᵢ of type 𝔻ᵢ ∈ {ℝ, ℂ, ℍ}, the
commutant is ⊕ M_{mᵢ}(𝔻ᵢ), of real dimension Σ mᵢ² dim 𝔻ᵢ.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Sequence

import numpy as np

from ._kernels import commutation_constraint, commutator, frobenius_inner, null_space_of_symmetric_psd, unvectorize
from ._kernels import as_rng
from .groups import SymmetryGroup


class IrreducibleType(IntEnum):
    """Type of a real irreducible representation; the value is the real dimension of its division algebra."""

    REAL = 1
    COMPLEX = 2
    QUATERNIONIC = 4


@dataclass(frozen=True)
class IsotypicComponent:
    """``multiplicity`` copies of one irreducible of real dimension ``irrep_dimension``."""

    label: str
    type: IrreducibleType
    irrep_dimension: int
    multiplicity: int

    @property
    def transfer_dimension(self) -> int:
        """m² · dim 𝔻: an equivariant operator acts on the block as an m × m matrix over 𝔻."""
        return self.multiplicity ** 2 * int(self.type)


def commutant_basis(group: SymmetryGroup, relative_tolerance: float = 1e-10) -> np.ndarray:
    """A Frobenius-orthonormal basis of the commutant, shape (dim, D, D)."""
    return basis_commuting_with(group.generators, relative_tolerance)


def basis_commuting_with(matrices: Iterable, relative_tolerance: float = 1e-10) -> np.ndarray:
    """A Frobenius-orthonormal basis of {A : AX = XA for every given X}."""
    gram, d = 0.0, 0
    for x in matrices:
        d = len(x)
        c = commutation_constraint(x)
        gram = gram + c.T @ c
    if d == 0:
        raise ValueError("At least one matrix is required.")
    null = null_space_of_symmetric_psd(gram, relative_tolerance)
    return np.array([unvectorize(v, d) for v in null.T]).reshape(-1, d, d)


def commutant_dimension(group: SymmetryGroup, relative_tolerance: float = 1e-10) -> int:
    """The dimension of the commutant."""
    return len(commutant_basis(group, relative_tolerance))


def project_onto_basis(a, basis) -> np.ndarray:
    """Σ ⟨B, A⟩ B for a Frobenius-orthonormal basis; by Theorem 2 this equals the group average."""
    a = np.asarray(a, dtype=float)
    return sum((frobenius_inner(b, a) * b for b in basis), np.zeros_like(a))


def schur_prediction(components: Iterable[IsotypicComponent]) -> int:
    """Σ mᵢ² dim 𝔻ᵢ."""
    return sum(c.transfer_dimension for c in components)


def classify_irreducible(group: SymmetryGroup) -> IrreducibleType:
    """The type of an *irreducible* representation, from its commutant dimension."""
    d = commutant_dimension(group)
    if d not in (1, 2, 4):
        raise ValueError(f"Commutant dimension {d}: the representation is not irreducible.")
    return IrreducibleType(d)


class OperatorClass:
    """The algebra of all real-linear operators that commute with a symmetry (the paper's class 𝒜(G))."""

    def __init__(self, symmetry: SymmetryGroup) -> None:
        self.symmetry = symmetry
        self._basis: np.ndarray | None = None

    @property
    def basis(self) -> np.ndarray:
        """A Frobenius-orthonormal basis, shape (dim, D, D)."""
        if self._basis is None:
            self._basis = commutant_basis(self.symmetry)
        return self._basis

    @property
    def dimension(self) -> int:
        """The number of free real parameters."""
        return len(self.basis)

    def contains(self, a, tolerance: float = 1e-10) -> bool:
        """True if the distance of A from the class is at most the tolerance."""
        a = np.asarray(a, dtype=float)
        scale = max(1.0, float(np.linalg.norm(a)))
        return all(np.linalg.norm(commutator(a, x)) <= tolerance * scale * max(1.0, float(np.linalg.norm(x)))
                   for x in self.symmetry.generators)

    def random(self, rng=None) -> np.ndarray:
        """The group average of a matrix with standard normal entries."""
        d = self.symmetry.dimension
        return self.symmetry.average(as_rng(rng).standard_normal((d, d)))


# ---------------------------------------------------------------- closed-form decompositions

def cyclic_decomposition(n: int, copies: int = 1) -> Sequence[IsotypicComponent]:
    """ℤₙ on ``copies`` copies of ℝⁿ: zero sequence, alternating sequence (even n), and the planes (k, n−k)."""
    parts = [IsotypicComponent("zero sequence", IrreducibleType.REAL, 1, copies)]
    if n % 2 == 0:
        parts.append(IsotypicComponent("alternating sequence", IrreducibleType.REAL, 1, copies))
    parts += [IsotypicComponent(f"sequence pair ({k}, {n - k})", IrreducibleType.COMPLEX, 2, copies)
              for k in range(1, (n - 1) // 2 + 1)]
    return parts


def quarter_turn_decomposition(n: int) -> Sequence[IsotypicComponent]:
    """U(1)_J on ℝ²ⁿ: n copies of ℂ."""
    return [IsotypicComponent("ℂ with J", IrreducibleType.COMPLEX, 2, n)]


def cyclic_with_quarter_turn_decomposition(n: int) -> Sequence[IsotypicComponent]:
    """ℤₙ × U(1)_J: one complex character per sequence."""
    return [IsotypicComponent(f"sequence {k}", IrreducibleType.COMPLEX, 2, 1) for k in range(n)]


def cyclic_with_quarter_turn_and_conjugation_decomposition(n: int) -> Sequence[IsotypicComponent]:
    """ℤₙ × U(1)_J × ⟨K⟩, whose class is the real circulants. K maps the sequence k to n − k, so these two form one block of
    complex type. The zero sequence and, for even n, the alternating sequence are of real type."""
    parts = [IsotypicComponent("zero sequence", IrreducibleType.REAL, 2, 1)]
    if n % 2 == 0:
        parts.append(IsotypicComponent("alternating sequence", IrreducibleType.REAL, 2, 1))
    return parts + [IsotypicComponent(f"sequence pair ({k}, {n - k})", IrreducibleType.COMPLEX, 4, 1) for k in range(1, (n - 1) // 2 + 1)]


def special_orthogonal_decomposition(n: int) -> Sequence[IsotypicComponent]:
    """SO(N) on ℝᴺ: one irreducible, of complex type only for N = 2."""
    return [IsotypicComponent(f"ℝ^{n}", IrreducibleType.COMPLEX if n == 2 else IrreducibleType.REAL, n, 1)]


def torus_decomposition(planes: int) -> Sequence[IsotypicComponent]:
    """SO(2)ᴹ on ℝ²ᴹ: M inequivalent planes of complex type."""
    return [IsotypicComponent(f"plane {p}", IrreducibleType.COMPLEX, 2, 1) for p in range(planes)]
