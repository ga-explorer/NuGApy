"""Symmetry groups: compact groups acting orthogonally on a real space.

A group is described by two things. ``generators`` are matrices X such that an operator A commutes with the group
exactly when AX = XA for every X (group generators for finite groups, Lie-algebra generators for connected ones).
``average(A)`` is the Haar average ∫ g A g⁻¹ dg, which Theorem 2 identifies with the orthogonal projection onto the
operators that commute with the group.

Layouts: a phasor vector z ∈ ℂⁿ is embedded as (Re z, Im z) ∈ ℝ²ⁿ. A signal with T samples of N channels is an array of
shape (T, N) flattened row by row (index t·N + i), so a channel matrix g acts as I_T ⊗ g and a time matrix τ as τ ⊗ I_N.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque

import numpy as np

from ._kernels import realify, unit_roots


def quarter_turn_matrix(n: int) -> np.ndarray:
    """J on ℝ²ⁿ: multiplication by j, (Re z, Im z) ↦ (−Im z, Re z). J² = −I."""
    zero, eye = np.zeros((n, n)), np.eye(n)
    return np.block([[zero, -eye], [eye, zero]])


def conjugation_matrix(n: int) -> np.ndarray:
    """K on ℝ²ⁿ: (Re z, Im z) ↦ (Re z, −Im z). It anticommutes with J."""
    return np.diag(np.r_[np.ones(n), -np.ones(n)])


def cyclic_shift_matrix(n: int) -> np.ndarray:
    """(P u)ᵢ = u_{i−1}: phase a → b → c → …"""
    return np.roll(np.eye(n), 1, axis=0)


def reversal_matrix(n: int) -> np.ndarray:
    """(R u)ᵢ = u_{−i mod n}: keep phase a and reverse the phase order."""
    return np.eye(n)[-np.arange(n) % n]


def to_realified(z) -> np.ndarray:
    """(Re z, Im z) of a phasor vector."""
    z = np.asarray(z, dtype=complex)
    return np.concatenate([z.real, z.imag])


def from_realified(mu) -> np.ndarray:
    """Inverse of :func:`to_realified`."""
    mu = np.asarray(mu, dtype=float)
    if mu.size % 2:
        raise ValueError("A realified vector must have even length.")
    n = mu.size // 2
    return mu[:n] + 1j * mu[n:]


class SymmetryGroup(ABC):
    """A compact group acting orthogonally on ℝᴰ."""

    name: str
    dimension: int
    generators: list[np.ndarray]

    @abstractmethod
    def average(self, a) -> np.ndarray:
        """The Haar average ∫ g A g⁻¹ dg."""

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


class FiniteMatrixGroup(SymmetryGroup):
    """A finite group of orthogonal matrices, closed under multiplication from its generators.

    ``elements`` has shape (order, D, D). Products are identified after rounding to 1e-9.
    """

    def __init__(self, name: str, generators, max_order: int = 20000) -> None:
        self.name = name
        self.generators = [np.asarray(g, dtype=float) for g in generators]
        if not self.generators:
            raise ValueError("At least one generator is required.")
        self.dimension = self.generators[0].shape[0]

        def key(m):
            return (np.round(m, 9) + 0.0).tobytes()  # + 0.0 turns −0 into 0

        elements = [np.eye(self.dimension)]
        keys = {key(elements[0])}
        frontier = deque(elements)
        while frontier:
            g = frontier.popleft()
            for x in self.generators:
                product = x @ g
                k = key(product)
                if k in keys:
                    continue
                keys.add(k)
                elements.append(product)
                frontier.append(product)
                if len(elements) > max_order:
                    raise ValueError(f"Group '{name}' exceeds {max_order} elements.")
        self.elements = np.array(elements)

    @property
    def order(self) -> int:
        """The number of elements."""
        return len(self.elements)

    def average(self, a) -> np.ndarray:
        """The average ``∫ g A g⁻¹ dg`` over the group."""
        g = self.elements
        return (g @ np.asarray(a, dtype=float) @ g.transpose(0, 2, 1)).mean(axis=0)

    def character_prediction(self) -> float:
        """(1/|G|) Σ tr(g)², which equals the dimension of the commutant."""
        return float(np.mean(np.trace(self.elements, axis1=1, axis2=2) ** 2))


class CircleGroup(SymmetryGroup):
    """U(1) = {exp(φJ)} for a complex structure J (J² = −I). Its average is the complex-linear part ½(A − JAJ)."""

    def __init__(self, name: str, j) -> None:
        j = np.asarray(j, dtype=float)
        if np.linalg.norm(j @ j + np.eye(len(j))) > 1e-9:
            raise ValueError("J must satisfy J² = −I.")
        self.name, self.j, self.dimension, self.generators = name, j, len(j), [j]

    def average(self, a) -> np.ndarray:
        """The average ``∫ g A g⁻¹ dg`` over the group."""
        a = np.asarray(a, dtype=float)
        return 0.5 * (a - self.j @ a @ self.j)


class RotationGroup(SymmetryGroup):
    """SO(N) on ℝᴺ. For N ≥ 3 only scalar multiples of I commute with it (Corollary 1.1)."""

    def __init__(self, n: int) -> None:
        if n < 2:
            raise ValueError("SO(N) needs N ≥ 2.")
        self.name, self.dimension, self.generators = f"SO({n}) on ℝ^{n}", n, []
        for i in range(n):
            for j in range(i + 1, n):
                x = np.zeros((n, n))
                x[i, j], x[j, i] = -1, 1
                self.generators.append(x)

    def average(self, a) -> np.ndarray:
        """The average ``∫ g A g⁻¹ dg`` over the group."""
        a = np.asarray(a, dtype=float)
        if self.dimension >= 3:
            return np.eye(self.dimension) * (np.trace(a) / self.dimension)
        j = self.generators[0]
        return 0.5 * (a - j @ a @ j)


class TorusGroup(SymmetryGroup):
    """SO(2)ᴹ acting on the M coordinate planes (e_{2p}, e_{2p+1}) of ℝ²ᴹ: totally orthogonal planes (Corollary 1.2)."""

    def __init__(self, planes: int) -> None:
        if planes < 1:
            raise ValueError("At least one plane is required.")
        self.planes, self.dimension = planes, 2 * planes
        self.name = f"SO(2)^{planes} (TOPs torus) on ℝ^{2 * planes}"
        self.generators = []
        for p in range(planes):
            x = np.zeros((2 * planes, 2 * planes))
            x[2 * p, 2 * p + 1], x[2 * p + 1, 2 * p] = -1, 1
            self.generators.append(x)

    def average(self, a) -> np.ndarray:
        """The average ``∫ g A g⁻¹ dg`` over the group."""
        a = np.asarray(a, dtype=float)
        out = np.zeros_like(a)
        j2 = np.array([[0.0, -1.0], [1.0, 0.0]])
        for p in range(self.planes):
            s = slice(2 * p, 2 * p + 2)
            out[s, s] = 0.5 * (a[s, s] - j2 @ a[s, s] @ j2)
        return out


class PermutationGroup(SymmetryGroup):
    """All permutations of the coordinates of ℝⁿ. Only ``a I + b 1 1ᵀ`` commutes with them, for n ≥ 2."""

    def __init__(self, n: int) -> None:
        if n < 2:
            raise ValueError("At least two coordinates are required.")
        swap = np.eye(n)[[1, 0, *range(2, n)]]
        self.name, self.dimension, self.generators = f"S{n} on ℝ^{n}", n, [cyclic_shift_matrix(n), swap]

    def average(self, a) -> np.ndarray:
        """The average ``∫ g A g⁻¹ dg`` over the group."""
        a, n = np.asarray(a, dtype=float), self.dimension
        diagonal = np.trace(a) / n
        others = (np.sum(a) - np.trace(a)) / (n * (n - 1))
        return np.full((n, n), others) + (diagonal - others) * np.eye(n)


class ProductGroup(SymmetryGroup):
    """The group generated by two *commuting* symmetries of one space; averages compose."""

    def __init__(self, first: SymmetryGroup, second: SymmetryGroup, name: str | None = None) -> None:
        if first.dimension != second.dimension:
            raise ValueError("Both groups must act on the same space.")
        self.first, self.second, self.dimension = first, second, first.dimension
        self.name = name or f"{first.name} × {second.name}"
        self.generators = [*first.generators, *second.generators]

    def average(self, a) -> np.ndarray:
        """The average ``∫ g A g⁻¹ dg`` over the group."""
        return self.first.average(self.second.average(a))


class LiftedChannelGroup(SymmetryGroup):
    """A channel group acting on signals as I_T ⊗ g (the same g on every sample)."""

    def __init__(self, channel_group: SymmetryGroup, period: int) -> None:
        self.channel_group, self.period = channel_group, period
        self.dimension = period * channel_group.dimension
        self.name = f"{channel_group.name} lifted to signals (T = {period})"
        self.generators = [np.kron(np.eye(period), x) for x in channel_group.generators]

    def average(self, a) -> np.ndarray:
        """The average ``∫ g A g⁻¹ dg`` over the group."""
        a, n = np.asarray(a, dtype=float), self.channel_group.dimension
        out = np.empty_like(a)
        for t in range(0, self.dimension, n):
            for s in range(0, self.dimension, n):
                out[t:t + n, s:s + n] = self.channel_group.average(a[t:t + n, s:s + n])
        return out


# ---------------------------------------------------------------- channel symmetries

def phase_permutations(n: int) -> PermutationGroup:
    """All permutations of n phases: devices that treat every pair of phases alike."""
    return PermutationGroup(n)


def dual_three_phase(reciprocal: bool = False) -> FiniteMatrixGroup:
    """Two three-phase windings a₁b₁c₁, a₂b₂c₂ whose axes are 30° apart, on the six phase quantities.

    A turn by 30° maps a₁ to a₂, and a₂ to −c₁, because the axis at 60° is opposite to the one at 240°. The group has 12
    elements and three planes: one for the fundamental and harmonics 12k ± 1, one for harmonics 12k ± 5 and one for the zero
    sequences and harmonics 12k ± 3. ``reciprocal`` adds the reflection that keeps the axis of a₁.
    """
    angles = np.array([0, 120, 240, 30, 150, 270])

    def matrix(images) -> np.ndarray:
        difference = np.subtract.outer(angles, np.asarray(images)) % 360
        return (difference == 0).astype(float) - (difference == 180)

    generators = [matrix(angles + 30)] + ([matrix(-angles)] if reciprocal else [])
    return FiniteMatrixGroup("dual three-phase windings" + (" with reflection" if reciprocal else ""), generators)


def cyclic_channel_shift(n: int) -> FiniteMatrixGroup:
    """ℤₙ on ℝⁿ. Commutant: real circulants, dimension n."""
    return FiniteMatrixGroup(f"ℤ{n} on ℝ^{n}", [cyclic_shift_matrix(n)])


def cyclic_phase_shift(n: int) -> FiniteMatrixGroup:
    """ℤₙ on the phasor space ℝ²ⁿ, without J. Commutant dimension 4n."""
    return FiniteMatrixGroup(f"ℤ{n} on ℝ^{2 * n}", [np.kron(np.eye(2), cyclic_shift_matrix(n))])


def quarter_turn(n: int) -> CircleGroup:
    """U(1)_J on ℝ²ⁿ. Commutant: all complex-linear maps, dimension 2n²."""
    return CircleGroup(f"U(1)_J on ℝ^{2 * n}", quarter_turn_matrix(n))


def phasor_conjugation(n: int) -> FiniteMatrixGroup:
    """⟨K⟩ ≅ ℤ₂ on ℝ²ⁿ."""
    return FiniteMatrixGroup(f"⟨K⟩ on ℝ^{2 * n}", [conjugation_matrix(n)])


def cyclic_phase_shift_with_quarter_turn(n: int) -> ProductGroup:
    """ℤₙ × U(1)_J: balanced circuits, one complex gain per sequence (dimension 2n)."""
    return ProductGroup(cyclic_phase_shift(n), quarter_turn(n), f"ℤ{n} × U(1)_J on ℝ^{2 * n}")


def cyclic_phase_shift_with_quarter_turn_and_conjugation(n: int) -> FiniteMatrixGroup:
    """ℤₙ × U(1)_J × ⟨K⟩: real circulants, with conjugate gains for the sequences k and n − k (dimension n).

    Built as the finite group ⟨P, J, K⟩; ⟨J⟩ ≅ ℤ₄ and U(1)_J have the same commutant and hence the same average.
    """
    return FiniteMatrixGroup(f"ℤ{n} × U(1)_J × ⟨K⟩ on ℝ^{2 * n}",
                             [np.kron(np.eye(2), cyclic_shift_matrix(n)), quarter_turn_matrix(n), conjugation_matrix(n)])


def special_orthogonal(n: int) -> RotationGroup:
    """SO(n) on ℝⁿ."""
    return RotationGroup(n)


def tops_torus(planes: int) -> TorusGroup:
    """The torus of rotations in the given number of coordinate planes."""
    return TorusGroup(planes)


# ---------------------------------------------------------------- time symmetries

def time_shift(period: int, channels: int) -> FiniteMatrixGroup:
    """Plain time shifts ℤ_T on signals; the commutant is the set of periodic convolutions (Theorem 3)."""
    return FiniteMatrixGroup(f"ℤ{period} time shifts (N = {channels})",
                             [np.kron(cyclic_shift_matrix(period), np.eye(channels))])


def twisted_shift_matrix(period: int, base_bin: int, s: int) -> np.ndarray:
    """Complex T × T matrix of (T_s z)(t) = e^{jω₀s} z(t − s), ω₀ = 2π·base_bin/T."""
    return np.roll(np.eye(period), s, axis=0) * complex(unit_roots(period, base_bin * s))


def twisted_time_shift(period: int, base_bin: int) -> FiniteMatrixGroup:
    """Twisted shifts on a complex scalar signal, realified on ℝ²ᵀ: time shifts seen in a rotating frame."""
    return FiniteMatrixGroup(f"twisted shifts (ω₀ at bin {base_bin}) on ℂ^{period}",
                             [realify(twisted_shift_matrix(period, base_bin, 1))])


def plain_shift_on_complex_signal(period: int, s: int) -> np.ndarray:
    """The plain time shift on (Re z, Im z) ∈ ℝ²ᵀ."""
    return realify(twisted_shift_matrix(period, 0, s))


def lift_to_signals(channel_group: SymmetryGroup, period: int) -> LiftedChannelGroup:
    """The channel group acting on every sample of a signal of the given period."""
    return LiftedChannelGroup(channel_group, period)


def channel_and_time(channel_group: SymmetryGroup, period: int) -> ProductGroup:
    """Γ × {time shifts}, the symmetry of Theorem 3."""
    return ProductGroup(lift_to_signals(channel_group, period), time_shift(period, channel_group.dimension),
                        f"{channel_group.name} × ℤ{period}")
