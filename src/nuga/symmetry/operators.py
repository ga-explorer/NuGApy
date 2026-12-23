"""Operators of the symmetry classes and the distance of an operator from a class.

Theorem 2: the group average is the orthogonal (Frobenius) projection onto the operators that commute with the group,
so ρ_G(A) = ‖A − average(A)‖/‖A‖ is the relative distance of A from the class.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._kernels import as_rng, commutator, realify, unit_roots
from .groups import SymmetryGroup, twisted_shift_matrix
from .transforms import SequenceTransform, dft_matrix, joint_dft


# ---------------------------------------------------------------- equivariant projection

def project(a, group: SymmetryGroup) -> np.ndarray:
    """The best approximation of A among the operators that commute with the group."""
    return group.average(a)


def rho(a, group: SymmetryGroup) -> float:
    """ρ_G(A) = ‖A − average(A)‖/‖A‖ ∈ [0, 1] (0 for A = 0)."""
    a = np.asarray(a, dtype=float)
    norm = np.linalg.norm(a)
    return 0.0 if norm == 0 else float(np.linalg.norm(a - group.average(a)) / norm)


@dataclass(frozen=True)
class NestedResidual:
    """Squared distances to the class of a smaller group, of a larger group, and between the two projections."""

    to_small: float
    to_large: float
    between: float

    @property
    def pythagoras_defect(self) -> float:
        """|to_large − (to_small + between)|, zero by Theorem 2."""
        return abs(self.to_large - (self.to_small + self.between))


def nested_residual(a, smaller: SymmetryGroup, larger: SymmetryGroup) -> NestedResidual:
    """The nested identity for groups G₁ ⊂ G₂: it splits a distance into one part per layer of symmetry."""
    a = np.asarray(a, dtype=float)
    p1, p2 = smaller.average(a), larger.average(a)
    return NestedResidual(*(float(np.sum(d * d)) for d in (a - p1, a - p2, p1 - p2)))


def complex_linear_part(a, j) -> np.ndarray:
    """½(A − JAJ), which commutes with the complex structure J."""
    return 0.5 * (a - j @ a @ j)


def conjugate_linear_part(a, j) -> np.ndarray:
    """½(A + JAJ), which anticommutes with J."""
    return 0.5 * (a + j @ a @ j)


def rho_j(a, j) -> float:
    """‖[A, J]‖/(2‖A‖), the conjugate-linear share of A."""
    norm = np.linalg.norm(a)
    return 0.0 if norm == 0 else float(np.linalg.norm(commutator(a, j)) / (2 * norm))


# ---------------------------------------------------------------- balanced operators at one frequency

class CirculantOperator:
    """A balanced phase-domain operator Z_ij = c_{(i−j) mod n}, with Z sₖ = λₖ sₖ for the balanced sets sₖ."""

    def __init__(self, first_column) -> None:
        self.first_column = np.array(first_column, dtype=complex)
        n = self.phases = len(self.first_column)
        i = np.arange(n)
        self.matrix = self.first_column[(i[:, None] - i) % n]
        self.eigenvalues = np.fft.fft(self.first_column)
        self._sequences = SequenceTransform(n)

    @classmethod
    def random(cls, n: int, rng=None, reciprocal: bool = False) -> "CirculantOperator":
        """A circulant with random complex entries; symmetric when ``reciprocal`` is true."""
        rng = as_rng(rng)
        c = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        if reciprocal:
            for k in range(1, n // 2 + 1):
                c[n - k] = c[k]
        return cls(c)

    def apply(self, u) -> np.ndarray:
        """``Z u``."""
        return self.matrix @ np.asarray(u)

    def apply_via_sequences(self, u) -> np.ndarray:
        """Sₙ diag(λ) Sₙᴴ u (Proposition 3.1)."""
        return self._sequences.synthesize(self.eigenvalues * self._sequences.analyze(u))

    def apply_via_balanced_sets(self, u) -> np.ndarray:
        """Σ Z(qₖsₖ): pass the physical balanced sets through Z and add."""
        q = self._sequences.analyze(u)
        return (self.matrix @ (self._sequences.matrix * q)).sum(axis=1)

    def draft_route(self, u) -> np.ndarray:
        """A counterexample: weighting the balanced sets by the *phase* phasors gives diag(λ)u, not Zu."""
        s = self._sequences
        return s.analyze((self.matrix @ (s.matrix * np.asarray(u))).sum(axis=1))

    def is_reciprocal(self, tolerance: float = 1e-12) -> bool:
        """Z = Zᵀ."""
        return bool(np.linalg.norm(self.matrix - self.matrix.T) <= tolerance * max(1.0, np.linalg.norm(self.matrix)))

    def reciprocity_gap(self) -> float:
        """max |λₖ − λ_{n−k}|, zero for a reciprocal device (Theorem 9(d))."""
        lam = self.eigenvalues[1:]
        return float(np.max(np.abs(lam - lam[::-1]), initial=0.0))


# ---------------------------------------------------------------- convolutions

class ConvolutionOperator:
    """The periodic convolution y(t) = Σ h(s) x(t − s) with real N × N taps, ``taps`` of shape (T, N, N).

    With taps that commute with a channel group Γ these are all operators that commute with Γ × {time shifts}
    (Theorem 3). For circulant taps the 2-D DFT turns the operator into multiplication by a surface H(k, m).
    """

    def __init__(self, taps) -> None:
        self.taps = np.array(taps, dtype=float)
        if self.taps.ndim != 3 or self.taps.shape[1] != self.taps.shape[2] or len(self.taps) == 0:
            raise ValueError("Taps must have shape (T, N, N) with T ≥ 1.")
        self.period, self.channels = self.taps.shape[:2]

    @classmethod
    def from_circulant_kernel(cls, kernel) -> "ConvolutionOperator":
        """Balanced convolution from a kernel c[i, s] (n × T): tap s is the circulant with first column c[:, s]."""
        kernel = np.asarray(kernel, dtype=float)
        i = np.arange(len(kernel))
        return cls(np.moveaxis(kernel[(i[:, None] - i) % len(kernel)], 2, 0))

    @classmethod
    def random_equivariant(cls, channel_group: SymmetryGroup, period: int, rng=None) -> "ConvolutionOperator":
        """A convolution with random taps that commute with the channel group."""
        rng, n = as_rng(rng), channel_group.dimension
        return cls([channel_group.average(rng.standard_normal((n, n))) for _ in range(period)])

    def apply(self, x) -> np.ndarray:
        """Direct evaluation on a signal of shape (T, N)."""
        x = np.asarray(x, dtype=float)
        if x.shape != (self.period, self.channels):
            raise ValueError(f"Expected a signal of shape ({self.period}, {self.channels}).")
        t = np.arange(self.period)
        return np.einsum("sij,tsj->ti", self.taps, x[(t[:, None] - t) % self.period])

    def transfer_matrices(self) -> np.ndarray:
        """Ĥ(m) = Σ h(s) e^{−j2πms/T}, shape (T, N, N)."""
        return np.fft.fft(self.taps, axis=0)

    def transfer_surface(self) -> np.ndarray:
        """H(k, m) = sₖᴴ Ĥ(m) sₖ, shape (N, T), for circulant taps: Y(k, m) = H(k, m) X(k, m)."""
        s = SequenceTransform(self.channels).matrix
        return np.einsum("ik,mij,jk->km", s.conj(), self.transfer_matrices(), s)

    def to_matrix(self) -> np.ndarray:
        """The operator on flattened signals: block (t, t′) is h(t − t′)."""
        t = np.arange(self.period)
        d = self.period * self.channels
        return self.taps[(t[:, None] - t) % self.period].transpose(0, 2, 1, 3).reshape(d, d)


# ---------------------------------------------------------------- Hilbert transform

def _zero_mean_bins(period: int) -> np.ndarray:
    m = np.arange(period)
    return (m != 0) & (2 * m != period)


def _hilbert_multiplier(period: int) -> np.ndarray:
    m = np.arange(period)
    return np.where(_zero_mean_bins(period), np.where(2 * m < period, -1j, 1j), 0)


def hilbert(x) -> np.ndarray:
    """The channel-wise periodic Hilbert transform (multiplier −j·sign m, zero at DC and Nyquist) of a real signal."""
    x = np.asarray(x, dtype=float)
    mult = _hilbert_multiplier(len(x)).reshape((-1,) + (1,) * (x.ndim - 1))
    return np.fft.ifft(mult * np.fft.fft(x, axis=0), axis=0).real


def hilbert_matrix(period: int, channels: int = 1) -> np.ndarray:
    """The Hilbert transform on flattened signals. H² = −(zero-mean projector), and every time-invariant operator
    commutes with H (Theorem 4)."""
    f = dft_matrix(period)
    return np.kron((f.conj().T @ (_hilbert_multiplier(period)[:, None] * f)).real, np.eye(channels))


def zero_mean_projector(period: int, channels: int = 1) -> np.ndarray:
    """The projector onto the signals without DC (and, for even T, Nyquist) component."""
    f = dft_matrix(period)
    return np.kron((f.conj().T @ (_zero_mean_bins(period)[:, None] * f)).real, np.eye(channels))


def conjugate_part_on_zero_mean(a, period: int, channels: int = 1) -> np.ndarray:
    """½(P₀AP₀ + HAH), the conjugate-linear part relative to H; zero for every time-invariant A."""
    h, p = hilbert_matrix(period, channels), zero_mean_projector(period, channels)
    return 0.5 * (p @ a @ p + h @ a @ h)


# ---------------------------------------------------------------- rotating-frame operators

class RotatingFrameOperator:
    """A rotating-frame ("dq") operator on a complex periodic signal z(t) = x_α + j x_β.

    In the frame z_dq = e^{−jω₀t} z it is z_dq ↦ a ∗ z_dq + b ∗ conj(z_dq), with ω₀ at bin ``base_bin``. These are the
    operators that commute with the twisted shifts (Theorem 5). Bin m is coupled only to itself and its mirror 2m₀ − m.
    """

    def __init__(self, base_bin: int, a, b) -> None:
        self.a, self.b = np.array(a, dtype=complex), np.array(b, dtype=complex)
        if self.a.ndim != 1 or self.a.shape != self.b.shape:
            raise ValueError("Kernels a and b must be vectors of the same length.")
        self.period = len(self.a)
        self.base_bin = base_bin % self.period
        self._a_hat, self._b_hat = np.fft.fft(self.a), np.fft.fft(self.b)

    @classmethod
    def from_dq_gains(cls, period: int, base_bin: int, d_gain: float, q_gain: float) -> "RotatingFrameOperator":
        """Memoryless gains on the d and q axes."""
        a, b = np.zeros(period), np.zeros(period)
        a[0], b[0] = (d_gain + q_gain) / 2, (d_gain - q_gain) / 2
        return cls(base_bin, a, b)

    @classmethod
    def from_multipliers(cls, base_bin: int, a, b) -> "RotatingFrameOperator":
        """From the unscaled DFTs A(ν), B(ν) of the kernels."""
        return cls(base_bin, np.fft.ifft(a), np.fft.ifft(b))

    def apply(self, z) -> np.ndarray:
        """Apply to z, time along the first axis."""
        z = np.asarray(z, dtype=complex)
        shape = (-1,) + (1,) * (z.ndim - 1)
        frame = unit_roots(self.period, self.base_bin * np.arange(self.period)).reshape(shape)
        zdq = frame.conj() * z
        spectrum = (self._a_hat.reshape(shape) * np.fft.fft(zdq, axis=0)
                    + self._b_hat.reshape(shape) * np.fft.fft(zdq.conj(), axis=0))
        return frame * np.fft.ifft(spectrum, axis=0)

    def to_real_matrix(self) -> np.ndarray:
        """The operator on (Re z, Im z) ∈ ℝ²ᵀ."""
        eye = np.eye(self.period)
        y = self.apply(np.hstack([eye, 1j * eye]))
        return np.vstack([y.real, y.imag])

    def mirror_bin(self, m: int) -> int:
        """The bin 2·base_bin − m that is coupled to bin m."""
        return (2 * self.base_bin - m) % self.period

    def frequency_response(self, m: int) -> tuple[complex, complex]:
        """Gain of input bin m into bin m, and gain of conj X(m) into the mirror bin."""
        return (complex(self._a_hat[(m - self.base_bin) % self.period]),
                complex(self._b_hat[(self.base_bin - m) % self.period]))

    def pair_rho(self, m: int) -> float:
        """The conjugate-linear share |B|/√(|A|² + |B|²) of the mirror pair through bin m."""
        direct, mirror = map(abs, self.frequency_response(m))
        denominator = math.hypot(direct, mirror)
        return 0.0 if denominator == 0 else mirror / denominator

    def augmented_block(self, nu: int) -> np.ndarray:
        """M(ν) = [[A(ν), B(ν)], [conj B(−ν), conj A(−ν)]] (Theorem 20)."""
        t, a, b = self.period, self._a_hat, self._b_hat
        return np.array([[a[nu % t], b[nu % t]], [np.conj(b[-nu % t]), np.conj(a[-nu % t])]])

    def min_augmented_hermitian_eigenvalue(self) -> float:
        """min over ν of λ_min(½(M + Mᴴ)); it equals λ_min of the symmetric part of :meth:`to_real_matrix`."""
        m = np.array([self.augmented_block(nu) for nu in range(self.period)])
        return float(np.linalg.eigvalsh(0.5 * (m + m.conj().transpose(0, 2, 1))).min())

    def is_passive(self, tolerance: float = 1e-12) -> bool:
        """⟨x, Lx⟩ ≥ 0 for every x (Theorem 20)."""
        return self.min_augmented_hermitian_eigenvalue() >= -tolerance

    def twisted_shift(self, s: int) -> np.ndarray:
        """The realified twisted shift, which commutes with the operator."""
        return realify(twisted_shift_matrix(self.period, self.base_bin, s))


# ---------------------------------------------------------------- several coupled circuits

def transposed_line(n: int, self_terms, mutual_terms) -> np.ndarray:
    """The cn × cn phase impedance of c transposed n-phase circuits (index circuit·n + phase).

    Block (a, b) has ``self_terms[a, b]`` on its diagonal and ``mutual_terms[a, b]`` elsewhere.
    """
    zs, zm = np.asarray(self_terms, dtype=complex), np.asarray(mutual_terms, dtype=complex)
    if zs.ndim != 2 or zs.shape[0] != zs.shape[1] or zs.shape != zm.shape:
        raise ValueError("The self and mutual tables must both be c × c.")
    return np.kron(zs - zm, np.eye(n)) + np.kron(zm, np.ones((n, n)))


def sequence_domain(z, n: int) -> np.ndarray:
    """(I ⊗ Sₙ)ᴴ Z (I ⊗ Sₙ), index circuit·n + sequence."""
    z = np.asarray(z, dtype=complex)
    if z.ndim != 2 or z.shape[0] != z.shape[1] or len(z) % n:
        raise ValueError("Z must be square of size c·n.")
    s = np.kron(np.eye(len(z) // n), SequenceTransform(n).matrix)
    return s.conj().T @ z @ s


def sequence_networks(z, n: int) -> np.ndarray:
    """The c × c network of every sequence, shape (n, c, c) (Proposition 12.1)."""
    zq = sequence_domain(z, n)
    return np.array([zq[k::n, k::n] for k in range(n)])


def from_sequence_networks(networks) -> np.ndarray:
    """Inverse of :func:`sequence_networks` for a matrix without coupling between sequences."""
    networks = np.asarray(networks, dtype=complex)
    n, c = networks.shape[:2]
    zq = np.zeros((c * n, c * n), dtype=complex)
    for k in range(n):
        zq[k::n, k::n] = networks[k]
    s = np.kron(np.eye(c), SequenceTransform(n).matrix)
    return s @ zq @ s.conj().T


def off_sequence_coupling(z, n: int) -> float:
    """Norm of the coupling between different sequences; zero when every n × n block is circulant."""
    zq = sequence_domain(z, n)
    k = np.arange(len(zq)) % n
    return float(np.linalg.norm(zq[k[:, None] != k]))


def predicted_networks(n: int, self_terms, mutual_terms) -> tuple[np.ndarray, np.ndarray]:
    """Zero-sequence network zs + (n−1)zm and the network zs − zm of all other sequences."""
    zs, zm = np.asarray(self_terms), np.asarray(mutual_terms)
    return zs + (n - 1) * zm, zs - zm


# ---------------------------------------------------------------- invariants

def parseval_defect(x) -> float:
    """|‖x‖² − Σ|X(k, m)|²| of the joint DFT (Theorem 9(a))."""
    return abs(float(np.sum(np.square(x))) - float(np.sum(np.abs(joint_dft(x)) ** 2)))


def real_pairing_defect(spectrum) -> float:
    """max |X(−k, −m) − conj X(k, m)| (Theorem 9(b)); zero for the spectrum of a real signal."""
    s = np.asarray(spectrum)
    return float(np.max(np.abs(_mirror(s) - s.conj())))


def _mirror(s: np.ndarray) -> np.ndarray:
    n, t = s.shape
    return s[np.ix_(-np.arange(n) % n, -np.arange(t) % t)]


def is_self_conjugate_sequence(n: int, k: int) -> bool:
    """True for k = 0 and, for even n, k = n/2."""
    return 2 * k % n == 0
