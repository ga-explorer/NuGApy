"""Transforms attached to the cyclic symmetries: sequence, Clarke, joint and analytic transforms, and the DFT rotor.

All DFTs are unitary (factor 1/√L), except the amplitude phasor of :func:`phasor`. Signals have shape (T, N): time
first, as in :mod:`nuga.signals`. Indices are 0-based; the sequence bin k carries sₖ = (α^{ik})ᵢ/√n, α = e^{j2π/n}.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from typing import NamedTuple, Sequence

import numpy as np
import scipy.linalg

from ._kernels import complex_rank, realify, unit_roots
from .groups import reversal_matrix


def dft_matrix(length: int) -> np.ndarray:
    """The unitary DFT matrix e^{−j2πmt/L}/√L."""
    k = np.arange(length)
    return unit_roots(length, np.outer(k, k), -1) / math.sqrt(length)


def dft(x, axis: int = 0) -> np.ndarray:
    """Forward unitary DFT along ``axis`` (time is axis 0)."""
    return np.fft.fft(x, axis=axis, norm="ortho")


def idft(x, axis: int = 0) -> np.ndarray:
    """Inverse unitary DFT along ``axis``."""
    return np.fft.ifft(x, axis=axis, norm="ortho")


# ---------------------------------------------------------------- symmetrical components

class PhaseOrder(Enum):
    ABC = "abc"
    ACB = "acb"


class SequenceLabel(Enum):
    ZERO = "zero"
    POSITIVE = "positive"
    NEGATIVE = "negative"
    ALTERNATING = "alternating"
    HIGHER = "higher"


class SequenceTransform:
    """Symmetrical components: Sₙ has columns sₖ; analysis q = Sₙᴴu, synthesis u = Sₙq.

    Sₙ diagonalises every circulant (balanced) operator.
    """

    def __init__(self, n: int) -> None:
        if n < 2:
            raise ValueError("At least two phases are required.")
        self.phases = n
        self.matrix = dft_matrix(n).conj()

    def balanced_set(self, k: int) -> np.ndarray:
        """The balanced set sₖ, a unit vector."""
        return self.matrix[:, k % self.phases].copy()

    def analyze(self, u) -> np.ndarray:
        """Sequence phasors along the last axis of ``u``."""
        return np.asarray(u) @ self.matrix.conj()

    def synthesize(self, q) -> np.ndarray:
        """``u = Sₙ q``."""
        return np.asarray(q) @ self.matrix.T

    def component(self, u, k: int) -> np.ndarray:
        """qₖsₖ, the projection of ``u`` on the k-th sequence."""
        s = self.balanced_set(k)
        return np.vdot(s, u) * s

    def fortescue_analysis_matrix(self) -> np.ndarray:
        """Fortescue's classical analysis matrix α^{ik}/n = Sₙ/√n."""
        return self.matrix / math.sqrt(self.phases)

    @staticmethod
    def label(n: int, k: int, order: PhaseOrder = PhaseOrder.ABC) -> SequenceLabel:
        """Physical name of sₖ. In abc order phase b lags, so the positive sequence is k = n − 1, not k = 1."""
        k %= n
        if k == 0:
            return SequenceLabel.ZERO
        if 2 * k == n:
            return SequenceLabel.ALTERNATING
        if k == positive_sequence_bin(n, order):
            return SequenceLabel.POSITIVE
        return SequenceLabel.NEGATIVE if k in (1, n - 1) else SequenceLabel.HIGHER


def positive_sequence_bin(n: int, order: PhaseOrder = PhaseOrder.ABC) -> int:
    """The index k of the positive sequence sₖ."""
    return n - 1 if order is PhaseOrder.ABC else 1


class ClarkeTransform:
    """The real orthogonal (generalised Clarke) matrix Cₙ, rows [zero, cos₁, sin₁, cos₂, sin₂, …, alternating]."""

    def __init__(self, n: int) -> None:
        if n < 3:
            raise ValueError("The Clarke transform needs n ≥ 3.")
        self.phases, self.pair_count = n, (n - 1) // 2
        i, k = np.arange(n), np.arange(1, self.pair_count + 1)
        w = unit_roots(n, np.outer(k, i)) * math.sqrt(2.0 / n)
        c = np.empty((n, n))
        c[0] = 1 / math.sqrt(n)
        c[1:2 * self.pair_count:2] = w.real
        c[2:2 * self.pair_count + 1:2] = w.imag
        if n % 2 == 0:
            c[-1] = (1 - 2 * (i % 2)) / math.sqrt(n)
        self.matrix = c

    def analyze(self, u) -> np.ndarray:
        """Z = Cₙu in the row order of ``matrix``."""
        return self.matrix @ np.asarray(u)

    def get_plane_outermorphism(self, *pairs: int):
        """The reduced transform from the n channels to the planes of some sequence pairs k, or of all pairs if none is given.

        It is an :class:`~nuga.outermorphisms.Outermorphism` between Euclidean spaces with the two rows cosₖ, sinₖ for each pair, so it also
        maps bivectors, such as the voltage-current bivector u ∧ i. The rows are orthonormal. The components it leaves out are lost.
        """
        from ..outermorphisms import Outermorphism
        from ..spaces.euclidean import EuclideanQuadraticSpace

        pairs = pairs or tuple(range(1, self.pair_count + 1))
        if len(set(pairs)) != len(pairs) or not all(1 <= k <= self.pair_count for k in pairs):
            raise ValueError(f"Expected different pairs from 1 to {self.pair_count}.")
        rows = [r for k in pairs for r in (2 * k - 1, 2 * k)]
        return Outermorphism.from_matrix(EuclideanQuadraticSpace.euclidean(self.phases), self.matrix[rows],
                                         EuclideanQuadraticSpace.euclidean(len(rows)))


@dataclass(frozen=True)
class PlaneTransfer:
    """A 2 × 2 block from the Clarke plane of pair ``pair`` into the phase plane of ``sequence``."""

    sequence: int
    pair: int
    block: np.ndarray
    orientation_preserving: bool
    weight: float


class SparseSequenceRealization:
    """Theorem 8: q = Sₙᴴu through the constant real Clarke stage and a sparse map with entries 0, ±1, ±1/√2.

    q₀ = Z₀, qₖ = (Z_{c,k} − jZ_{s,k})/√2, q_{n−k} = (Z_{c,k} + jZ_{s,k})/√2, and q_{n/2} = Z_alt for even n.
    """

    def __init__(self, n: int) -> None:
        self.clarke, self.phases = ClarkeTransform(n), n
        s = 1 / math.sqrt(2)
        m = np.zeros((n, n), dtype=complex)
        m[0, 0] = 1
        for k in range(1, self.clarke.pair_count + 1):
            m[k, 2 * k - 1:2 * k + 1] = s, -1j * s
            m[n - k, 2 * k - 1:2 * k + 1] = s, 1j * s
        if n % 2 == 0:
            m[n // 2, n - 1] = 1
        self.complex_transfer = m
        self.transfer_matrix = realify(m)

    def analyze(self, u) -> np.ndarray:
        """``q = Sₙᴴ u`` along the last axis."""
        return self.complex_transfer @ self.clarke.analyze(u)

    def plane_transfers(self) -> list[PlaneTransfer]:
        """For every pair k: an orientation-reversing block into k and an orientation-preserving one into n − k."""
        out = []
        for k in range(1, self.clarke.pair_count + 1):
            for target in (k, self.phases - k):
                block = self.transfer_matrix[np.ix_([target, target + self.phases], [2 * k - 1, 2 * k])]
                det = float(np.linalg.det(block))
                out.append(PlaneTransfer(target, k, block, det > 0, math.sqrt(abs(det))))
        return out


# ---------------------------------------------------------------- signal transforms

def joint_dft(x) -> np.ndarray:
    """X[k, m] over ℤₙ × ℤ_T (sequence × harmonic) of a real signal of shape (T, n) (Theorem 3)."""
    x = np.asarray(x)
    return np.fft.fft2(x, norm="ortho").T


def inverse_joint_dft(spectrum) -> np.ndarray:
    """The real signal (T, n) of a spectrum with X(−k, −m) = conj X(k, m); the imaginary part is dropped."""
    return np.fft.ifft2(np.asarray(spectrum).T, norm="ortho").real


def harmonic_count(period: int) -> int:
    """The number of positive harmonics that excludes DC and Nyquist."""
    return (period + 1) // 2 - 1


def phasor(x, harmonic: int) -> np.ndarray:
    """The amplitude phasor (2/T) Σ x(t) e^{−j2πmt/T}: x(t) = Σ Re(x̂(m) e^{j2πmt/T})."""
    x = np.asarray(x)
    t = len(x)
    return (2 / t) * (unit_roots(t, harmonic * np.arange(t), -1) @ x)


def analytic_map(x) -> np.ndarray:
    """The phasors x̂(1), …, x̂(M) as rows. √(T/2)·‖x̂‖ = ‖x‖ for signals without DC and Nyquist (Corollary 4.1)."""
    x = np.asarray(x)
    t = len(x)
    return (2 / t) * np.fft.fft(x, axis=0)[1:harmonic_count(t) + 1]


def inverse_analytic_map(phasors, period: int) -> np.ndarray:
    """The real signal without DC and Nyquist part of the phasors of :func:`analytic_map`."""
    phasors = np.asarray(phasors)
    e = unit_roots(period, np.outer(np.arange(period), np.arange(1, len(phasors) + 1)))
    return (e @ phasors).real


# ---------------------------------------------------------------- the DFT as a rotor

class DftEigenvalue(Enum):
    """The eigenvalues of the unitary DFT."""

    ONE = 1
    MINUS_ONE = -1
    MINUS_J = -1j
    J = 1j


class DftMultiplicities(NamedTuple):
    """Eigenvalue multiplicities for 1, −1, −j, j."""

    one: int
    minus_one: int
    minus_j: int
    j: int

    @classmethod
    def predicted(cls, n: int) -> "DftMultiplicities":
        """The McClellan–Parks multiplicities."""
        return cls(n // 4 + 1, (n + 2) // 4, (n + 1) // 4, (n - 1) // 4)


_SIGNATURE = {DftEigenvalue.ONE: (1, 1), DftEigenvalue.MINUS_ONE: (-1, 1),
              DftEigenvalue.MINUS_J: (1, -1), DftEigenvalue.J: (-1, -1)}
_ANGLE = {DftEigenvalue.ONE: 0.0, DftEigenvalue.MINUS_ONE: math.pi,
          DftEigenvalue.MINUS_J: -math.pi / 2, DftEigenvalue.J: math.pi / 2}


def dft_eigenvalue_angle(eigenvalue: DftEigenvalue, alternative_branch: bool = False) -> float:
    """The rotation angle of an eigenspace: 0, π (or −π on the alternative branch), −π/2, π/2."""
    angle = _ANGLE[eigenvalue]
    return -angle if alternative_branch and eigenvalue is DftEigenvalue.MINUS_ONE else angle


def _realify_imaginary(s: np.ndarray) -> np.ndarray:
    """[[0, −S], [S, 0]]: the realification of jS."""
    zero = np.zeros_like(s)
    return np.block([[zero, -s], [s, zero]])


class DftCartanStructure:
    """Theorem 11: the N-point DFT as exp(jK) with K = (π/4)(I + R − 2H), H the Hartley and R the reversal matrix.

    The projectors onto the eigenspaces are ¼(I ± H)(I ± R), so no eigenvector is ever computed.
    """

    def __init__(self, n: int) -> None:
        if n < 2:
            raise ValueError("N ≥ 2 is required.")
        self.size = n
        self.dft = dft_matrix(n)
        k = np.arange(n)
        w = unit_roots(n, np.outer(k, k))
        self.hartley = (w.real + w.imag) / math.sqrt(n)
        self.reversal = reversal_matrix(n)
        eye = np.eye(n)
        self.logarithm = (math.pi / 4) * (eye + self.reversal - 2 * self.hartley)
        self.alternative_logarithm = (math.pi / 4) * (2 * self.hartley @ self.reversal - eye - self.reversal)
        self._projectors = {e: 0.25 * (eye + h * self.hartley) @ (eye + r * self.reversal)
                            for e, (h, r) in _SIGNATURE.items()}

    def projector(self, eigenvalue: DftEigenvalue) -> np.ndarray:
        """The real symmetric spectral projector of one eigenvalue."""
        return self._projectors[eigenvalue]

    def multiplicity(self, eigenvalue: DftEigenvalue) -> int:
        """The multiplicity of one eigenvalue."""
        return round(float(np.trace(self.projector(eigenvalue))))

    @property
    def multiplicities(self) -> DftMultiplicities:
        """The multiplicities of all four eigenvalues."""
        return DftMultiplicities(*(self.multiplicity(e) for e in DftEigenvalue))

    def real_eigenbasis(self, eigenvalue: DftEigenvalue) -> np.ndarray:
        """Real orthonormal eigenvectors as columns."""
        values, vectors = np.linalg.eigh(self.projector(eigenvalue))
        return vectors[:, values > 0.5]

    def eigenblade(self, eigenvalue: DftEigenvalue) -> np.ndarray:
        """The bivector Σ (P)_kl e_k ∧ ē_l as the skew matrix [[0, −P], [P, 0]]."""
        return _realify_imaginary(self.projector(eigenvalue))

    @property
    def generator(self) -> np.ndarray:
        """B = [[0, −K], [K, 0]], with exp(B) the realified DFT."""
        return _realify_imaginary(self.logarithm)

    def fractional_power(self, t: float, alternative_branch: bool = False) -> np.ndarray:
        """The fractional DFT Σ e^{jtθ} P, a one-parameter group with value I at 0 and F at 1."""
        return sum(np.exp(1j * t * dft_eigenvalue_angle(e, alternative_branch)) * p for e, p in self._projectors.items())

    def real_fractional_path(self, t: float, alternative_branch: bool = False) -> np.ndarray:
        """exp(tB), the realified fractional DFT."""
        return realify(self.fractional_power(t, alternative_branch))

    @property
    def predicted_commutant_dimension(self) -> int:
        """Corollary 11.1: (2m₁)² + (2m₋₁)² + 2(mⱼ + m₋ⱼ)²."""
        m = self.multiplicities
        return 4 * m.one ** 2 + 4 * m.minus_one ** 2 + 2 * (m.j + m.minus_j) ** 2

    @property
    def spin_lift_period(self) -> int:
        """Corollary 11.2: 8 when N ≡ 0 or 3 (mod 4), else 4."""
        m = self.multiplicities
        return 4 if (m.j + m.minus_j) % 2 == 0 else 8

    @staticmethod
    def predicted_spin_lift_period(n: int) -> int:
        """The period for size n, without computing the projectors."""
        return 8 if n % 4 in (0, 3) else 4

    @property
    def spin_lift_scalar_part(self) -> float:
        """Π cos(θᵢ/2), which vanishes because −1 is always an eigenvalue."""
        return math.prod(math.cos(_ANGLE[e] / 2) ** self.multiplicity(e) for e in DftEigenvalue)


class RealifiedDftRotor:
    """Theorem 7: the realified DFT is a rotation of ℝ²ᴺ with fourth power I and angles 0, ±π/2, π."""

    def __init__(self, n: int) -> None:
        if n < 2:
            raise ValueError("N ≥ 2 is required.")
        self.size = n
        self.complex_matrix = dft_matrix(n)
        self.matrix = realify(self.complex_matrix)

    @cached_property
    def cartan(self) -> DftCartanStructure:
        """The :class:`DftCartanStructure` of the same size."""
        return DftCartanStructure(self.size)

    def eigenvalue_multiplicities(self) -> DftMultiplicities:
        """Computed numerically as N − rank(F − λI)."""
        return DftMultiplicities(*(self.size - complex_rank(self.complex_matrix - e.value * np.eye(self.size), 1e-9)
                                   for e in DftEigenvalue))

    @property
    def generator(self) -> np.ndarray:
        """The skew matrix B with exp(B) the realified DFT."""
        return self.cartan.generator

    def fractional_path(self, t: float) -> np.ndarray:
        """exp(tB): the phase frame at t = 0, the sequence frame at t = 1."""
        return self.cartan.real_fractional_path(t)

    @property
    def spin_lift_period(self) -> int:
        """The order of the DFT in the spin group: 4 or 8."""
        return self.cartan.spin_lift_period


def jordan_wigner_gammas(m: int) -> np.ndarray:
    """The 2m generators of Cl(2m, 0) as 2ᵐ × 2ᵐ complex matrices, shape (2m, 2ᵐ, 2ᵐ)."""
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1.0 + 0j, -1.0])
    gammas = []
    for k in range(m):
        for p in (x, y):
            g = np.eye(1, dtype=complex)
            for q in range(m):
                g = np.kron(g, z if q < k else p if q == k else np.eye(2))
            gammas.append(g)
    return np.array(gammas)


class SpinLift:
    """The spinor S = exp(¼ Σ B_ab γ_aγ_b) of the rotation exp(B), as a 2ᵐ × 2ᵐ matrix (for small m)."""

    def __init__(self, skew_generator) -> None:
        b = np.asarray(skew_generator, dtype=float)
        if b.ndim != 2 or b.shape[0] != b.shape[1] or len(b) % 2:
            raise ValueError("The generator must be a square matrix of even size.")
        self.generator = b
        self.gammas = jordan_wigner_gammas(len(b) // 2)
        half = np.einsum("ab,bij->aij", b - np.diag(np.diag(b)), self.gammas)
        self.spinor = scipy.linalg.expm(0.25 * np.einsum("aij,ajk->ik", self.gammas, half))
        self.rotation = scipy.linalg.expm(b)

    def embed(self, v) -> np.ndarray:
        """γ(v) = Σ vₐγₐ."""
        return np.tensordot(np.asarray(v), self.gammas, axes=1)

    def vector_action_error(self) -> float:
        """max_b ‖S γ_b S⁻¹ − Σ Q_ab γₐ‖."""
        inverse = np.linalg.inv(self.spinor)
        return max(float(np.linalg.norm(self.spinor @ g @ inverse - self.embed(self.rotation[:, b])))
                   for b, g in enumerate(self.gammas))

    @property
    def scalar_part(self) -> complex:
        """The scalar part of the spinor."""
        return complex(np.trace(self.spinor) / len(self.spinor))

    def period(self, max_period: int = 16, tolerance: float = 1e-9) -> int:
        """The smallest p with Sᵖ = I, or 0."""
        eye = np.eye(len(self.spinor))
        power = eye
        for p in range(1, max_period + 1):
            power = power @ self.spinor
            if np.linalg.norm(power - eye) < tolerance:
                return p
        return 0

    @staticmethod
    def closed_product(cartan: DftCartanStructure, gammas: Sequence[np.ndarray]) -> np.ndarray:
        """Theorem 11(d): the lift of the DFT rotor as a product over its invariant planes (equal up to sign)."""
        gammas = np.asarray(gammas)
        eye = np.eye(gammas.shape[1], dtype=complex)
        product, s = eye, 1 / math.sqrt(2)
        for e in (DftEigenvalue.MINUS_ONE, DftEigenvalue.MINUS_J, DftEigenvalue.J):
            for v in cartan.real_eigenbasis(e).T:
                blade = np.tensordot(v, gammas[:cartan.size], axes=1) @ np.tensordot(v, gammas[cartan.size:], axes=1)
                factor = {DftEigenvalue.MINUS_ONE: -blade, DftEigenvalue.J: s * (eye - blade),
                          DftEigenvalue.MINUS_J: s * (eye + blade)}[e]
                product = product @ factor
        return product
