"""Causal passivity of state-space models, and the exact stability margin of loops that are not normal.

Theorem 19 tests the passivity of a transfer function on the frequency axis. A causal device also needs all poles inside the
stability region. Theorem 21 has a margin for normal matrices, which this module extends to all matrices. Both tests look for the
minimum of a function over all frequencies. The frequencies where such a function has a given value are eigenvalues of a matrix,
so no frequency grid is needed.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

import numpy as np

from .groups import SymmetryGroup
from .modes import Mode, ModeDecomposition

# Poles that are closer to the unit circle than this belong to it.
_BOUNDARY = 1e-9


def _modes_of(group: SymmetryGroup | ModeDecomposition) -> ModeDecomposition:
    return group if isinstance(group, ModeDecomposition) else ModeDecomposition(group)


def _minimize(value: Callable[[complex], float], crossings: Callable[[float, complex], np.ndarray], angles) -> tuple[float, float]:
    """The minimum of a function on the unit circle, and its angle.

    ``crossings(level, start)`` returns numbers z. The points of the circle where the function has the value ``level`` are among
    them, if it is larger at ``start``. ``angles`` are the first points. If the function has the same value at all of them, it must
    be constant.
    """
    angles = np.asarray(angles, dtype=np.float64)
    values = np.array([value(cmath.exp(1j * a)) for a in angles])
    size = float(np.max(np.abs(values)))
    for _ in range(50):
        best, top = int(np.argmin(values)), int(np.argmax(values))
        if values[top] - values[best] <= 1e-13 * size:
            break
        # The function is below the level between two crossings. Other eigenvalues do no harm.
        z = crossings(float(values[best]), cmath.exp(1j * angles[top]))
        a = np.sort(np.angle(z[np.isfinite(z) & (z != 0.0)]))
        if not a.size:
            break
        more = np.concatenate([a, 0.5 * (a + np.append(a[1:], a[0] + 2.0 * math.pi))])
        found = np.array([value(cmath.exp(1j * x)) for x in more])
        k = int(np.argmin(found))
        gain = values[best] - found[k]
        if gain <= 0.0:
            break
        angles, values = np.append(angles, more[k]), np.append(values, found[k])
        if gain <= 1e-14 * size:
            break
    best = int(np.argmin(values))
    return float(values[best]), math.remainder(float(angles[best]), 2.0 * math.pi)


def _pencil(e: np.ndarray, f: np.ndarray, start: complex) -> np.ndarray:
    """The finite numbers z for which z E − F is singular. It must be regular at ``start``."""
    mu = np.linalg.eigvals(np.linalg.solve(start * e - f, e))
    mu = mu[np.abs(mu) > 1e-300]
    return start - 1.0 / mu


# ------------------------------------------------------------------------------------------------------------- passivity


class ModePassivity(NamedTuple):
    """The passivity of one mode."""

    mode: Mode | None
    """The mode of the ports, or None for a test without a symmetry."""
    margin: float
    """The smallest eigenvalue of the Hermitian part of the transfer block over all frequencies, or −∞ if a pole forbids passivity."""
    frequency: float
    """Where the smallest value is: radians for each unit of time, or for each step of a discrete model."""
    is_passive: bool


@dataclass(frozen=True)
class CausalPassivity:
    """The result of :meth:`StateSpaceModel.passivity`."""

    modes: list[ModePassivity]

    @property
    def is_passive(self) -> bool:
        """True if the device never gives back more energy than it got."""
        return all(m.is_passive for m in self.modes)

    @property
    def worst(self) -> ModePassivity:
        """The mode with the smallest margin."""
        return min(self.modes, key=lambda m: m.margin)

    @property
    def margin(self) -> float:
        """The resistance that can be taken away from every port without losing passivity."""
        return self.worst.margin


@dataclass(frozen=True)
class StateSpaceModel:
    """The system ``x' = A x + B u``, ``y = C x + D u``. For a discrete model, x' is the next state."""

    a: np.ndarray = field(repr=False)
    b: np.ndarray = field(repr=False)
    c: np.ndarray = field(repr=False)
    d: np.ndarray = field(repr=False)
    is_discrete: bool = False

    def __post_init__(self) -> None:
        a, b, c, d = (np.atleast_2d(np.array(x)) + 0.0 for x in (self.a, self.b, self.c, self.d))
        n = a.shape[0]
        if a.shape != (n, n) or b.shape[0] != n or c.shape[1] != n or d.shape != (c.shape[0], b.shape[1]):
            raise ValueError("the matrices do not fit together")
        for name, x in zip("abcd", (a, b, c, d)):
            object.__setattr__(self, name, x)

    def response(self, frequency: float) -> np.ndarray:
        """The transfer matrix at a frequency, in radians for each unit of time or for each step."""
        if math.isinf(frequency):
            return self.d + 0j
        return self._transfer(cmath.exp(1j * frequency) if self.is_discrete else 1j * frequency)

    def _transfer(self, z: complex) -> np.ndarray:
        return self.d + self.c @ np.linalg.solve(z * np.eye(len(self.a)) - self.a, self.b + 0j)

    def _bilinear(self, rate: float | None = None) -> tuple["StateSpaceModel", float]:
        if self.is_discrete:
            return self, 0.0
        n = len(self.a)
        if not n:
            return StateSpaceModel(self.a, self.b, self.c, self.d, True), rate or 1.0
        if rate is None:
            speeds = np.abs(np.linalg.eigvals(self.a))
            speeds = speeds[speeds > 1e-9 * np.max(speeds, initial=0.0)]
            rate = float(np.exp(np.mean(np.log(speeds)))) if speeds.size else 1.0
            # An unstable pole can be equal to the rate.
            while np.linalg.cond(rate * np.eye(n) - self.a) > 1e8 * max(1.0, np.linalg.norm(self.a, 2) / rate):
                rate *= 1.1
        inverse = np.linalg.inv(rate * np.eye(n) - self.a)
        root = math.sqrt(2.0 * rate)
        return StateSpaceModel(inverse @ (rate * np.eye(n) + self.a), root * (inverse @ self.b), root * (self.c @ inverse),
                               self.d + self.c @ inverse @ self.b, True), rate

    def discretized(self, rate: float) -> "StateSpaceModel":
        """The discrete model with ``s = rate · (z − 1) / (z + 1)``.

        This bilinear transform keeps passivity, the margin and the storage function. For steps of the time T, the rate is 2/T.
        """
        if self.is_discrete:
            raise ValueError("the model is discrete already")
        return self._bilinear(rate)[0]

    def passivity(self, group: SymmetryGroup | ModeDecomposition | None = None, tolerance: float = 1e-9) -> CausalPassivity:
        """Tests if the model is passive, with one small test for each mode of a symmetry of the ports.

        The model is passive if and only if its transfer matrix is positive real. That includes lossless parts, whose poles are
        on the boundary of the stability region: these poles must be simple, and their residues must be positive semidefinite.
        They have no influence on the margin.

        ``group`` acts on the ports, and the transfer matrix must commute with it. ``tolerance`` is relative to the size of the
        transfer matrix.
        """
        m = self.d.shape[0]
        if self.d.shape != (m, m):
            raise ValueError("a passive model needs as many outputs as inputs")
        model, rate = self._bilinear()

        def frequency(angle: float) -> float:
            if self.is_discrete:
                return angle
            return math.inf if abs(angle) > math.pi - 1e-12 else rate * math.tan(0.5 * angle)

        if group is None:
            parts = [(None, np.eye(m))]
        else:
            modes = _modes_of(group)
            for z in (1.3 + 0.4j, -0.7 + 1.1j, 0.2 - 1.6j):
                h = model._transfer(z)
                if max(np.max(np.abs(x - modes.operator(modes.blocks(x)))) for x in (h.real, h.imag)) > 1e-8 * np.max(np.abs(h)):
                    raise ValueError("the transfer matrix does not commute with the group")
            parts = [(mode, mode.analysis[0] / np.linalg.norm(mode.analysis[0, 0])) for mode in modes]
        result = []
        for mode, u in parts:
            small = StateSpaceModel(model.a, model.b @ u.conj().T, u @ model.c, u @ model.d @ u.conj().T, True)
            margin, angle, size = small._reduced()._margin()
            result.append(ModePassivity(mode, margin, frequency(angle), margin >= -tolerance * size))
        return CausalPassivity(result)

    def _reduced(self) -> "StateSpaceModel":
        """The model without the states that the input does not reach or the output does not show."""
        v = _reachable(self.a, self.b)
        a, b, c = v.conj().T @ self.a @ v, v.conj().T @ self.b, self.c @ v
        w = _reachable(a.conj().T, c.conj().T)
        return StateSpaceModel(w.conj().T @ a @ w, w.conj().T @ b, c @ w, self.d, True)

    def _margin(self) -> tuple[float, float, float]:
        """The margin, its angle and the size of the transfer matrix, for a discrete model without hidden states."""
        a, b, c, d = self.a, self.b, self.c, self.d
        n, m = b.shape
        poles = np.linalg.eigvals(a) if n else np.zeros(0)
        worst = int(np.argmax(np.abs(poles))) if n else 0
        size = float(np.linalg.norm(d, 2) + np.linalg.norm(b, 2) * np.linalg.norm(c, 2)) if n else float(np.linalg.norm(d, 2))
        size = max(size, 1e-300)
        if n and abs(poles[worst]) > 1.0 + _BOUNDARY:
            return -math.inf, cmath.phase(poles[worst]), size
        # A lossless part K (z + λ)/(z − λ) with K = Kᴴ ≥ 0 has no influence on the Hermitian part.
        edge = [p for p in poles if abs(p) >= 1.0 - _BOUNDARY]
        while edge:
            near = [p for p in edge if abs(p - edge[0]) < 1e-6]
            edge = [p for p in edge if abs(p - near[0]) >= 1e-6]
            pole = sum(near) / len(near)
            pole /= abs(pole)
            u, s, vt = np.linalg.svd(a - pole * np.eye(n))
            right, left = vt[n - len(near):].conj().T, u[:, n - len(near):]
            link = left.conj().T @ right
            # A pole that is not simple has fewer eigenvectors.
            if s[n - len(near)] > 1e-6 or np.linalg.svd(link, compute_uv=False)[-1] < 1e-7:
                return -math.inf, cmath.phase(pole), size
            projection = right @ np.linalg.solve(link, left.conj().T)
            k = 0.5 * pole.conjugate() * (c @ projection @ b)
            if np.max(np.abs(k - k.conj().T)) > 1e-7 * size or np.linalg.eigvalsh(0.5 * (k + k.conj().T))[0] < -1e-7 * size:
                return -math.inf, cmath.phase(pole), size
            b, d, a = b - projection @ b, d - k, a - pole * projection
        one, r = np.eye(n), d + d.conj().T

        def value(z: complex) -> float:
            h = d + c @ np.linalg.solve(z * one - a, b + 0j)
            return 0.5 * float(np.linalg.eigvalsh(h + h.conj().T)[0])

        e = np.zeros((2 * n + m,) * 2, dtype=np.complex128)
        e[:n, :n], e[n:2 * n, n:2 * n], e[n:2 * n, 2 * n:] = one, a.conj().T, c.conj().T

        def crossings(level: float, start: complex) -> np.ndarray:
            f = np.block([[a, np.zeros((n, n)), b], [np.zeros((n, n)), one, np.zeros((n, m))],
                          [-c, -b.conj().T, 2.0 * level * np.eye(m) - r]])
            return _pencil(e, f, start)

        count = 2 * n * m + 3
        inside = np.linalg.eigvals(a) if n else np.zeros(0)
        return *_minimize(value, crossings, [2.0 * math.pi * i / count for i in range(count)] + [cmath.phase(p) for p in inside if p]), size

    def storage(self) -> np.ndarray:
        """The smallest matrix X for which ``½ xᵀ X x`` is a storage function: it never grows by more than the supplied ``uᵀ y``.

        The Riccati equation is the one of a Kalman filter for the transposed system. The model must be strictly passive and
        stable. ``ValueError`` is raised otherwise.
        """
        if any(np.iscomplexobj(x) for x in (self.a, self.b, self.c, self.d)):
            raise ValueError("the storage function needs a real model")
        report = self.passivity(tolerance=0.0)
        model, _ = self._bilinear()
        n, f, b, c, r = len(self.a), model.a, model.b, model.c, model.d + model.d.T
        if not report.margin > 0.0 or np.max(np.abs(np.linalg.eigvals(f)), initial=0.0) >= 1.0 - _BOUNDARY:
            raise ValueError("the model is not strictly passive and stable")
        # X = Fᵀ X (1 + G X)⁻¹ F + X₀, where each round doubles the number of steps.
        one, back = np.eye(n), np.linalg.inv(r)
        f, g, x = f - b @ back @ c, -b @ back @ b.T, c.T @ back @ c
        for _ in range(60):
            left = np.linalg.solve(one + g @ x, f)
            more = f.T @ x @ left
            g = g + f @ np.linalg.solve(one + g @ x, g @ f.T)
            f, x = f @ left, x + 0.5 * (more + more.T)
            g = 0.5 * (g + g.T)
            if np.max(np.abs(more), initial=0.0) <= 1e-17 * np.max(np.abs(x), initial=0.0):
                break
        return x


def _reachable(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """An orthonormal basis of the smallest subspace that contains the columns of B and that A maps to itself."""
    n = len(a)
    size = float(np.linalg.norm(a, 2)) if n else 0.0
    basis, new = np.zeros((n, 0)), b / max(float(np.linalg.norm(b, 2)), 1e-300) if n else b
    while new.shape[1] and basis.shape[1] < n:
        for _ in range(2):
            new = new - basis @ (basis.conj().T @ new)
        u, s, _ = np.linalg.svd(new, full_matrices=False)
        new = u[:, s > 1e-11]
        basis = np.hstack([basis, new])
        new = a @ new / max(size, 1e-300)
    return basis


# ------------------------------------------------------------------------------------------------------------- stability


class ModeMargin(NamedTuple):
    """The stability of one mode."""

    mode: Mode | None
    margin: float
    """The size of the smallest complex perturbation of the block that moves an eigenvalue to the boundary of the stability region.
    Zero if the block is not stable."""
    frequency: float
    """The frequency at which it does."""
    eigenvalue_margin: float
    """The distance of the eigenvalues from the boundary, which is the margin of a normal block (Theorem 21). It is negative if the
    block is not stable."""


class StabilityMargin:
    """The unbalance margin of any state matrix, computed for each mode of its symmetry.

    ``x' = (A + Δ) x`` is stable for every perturbation with ``‖Δ‖₂ < margin``, balanced or not. A complex Δ of the size
    ``margin`` exists that makes it unstable. For real perturbations the true margin can be larger. If A is normal, the result is
    the one of :class:`~nuga.symmetry.passivity.BalancedStability`. If not, the distance of the eigenvalues from the boundary
    is too large.

    ``group`` must commute with A. With None, the matrix is one block. For ``is_discrete``, x' is the next state.
    """

    def __init__(self, matrix, group: SymmetryGroup | ModeDecomposition | None = None, is_discrete: bool = False,
                 tolerance: float = 1e-9) -> None:
        a = np.array(matrix)
        a = a.real + 0.0 if not np.any(np.imag(a)) else a
        self.matrix, self.is_discrete = a, is_discrete
        if group is None:
            parts = [(None, a)]
        else:
            if np.iscomplexobj(a):
                raise ValueError("a matrix with a symmetry group must be real")
            modes = _modes_of(group)
            blocks = modes.blocks(a)
            if np.max(np.abs(a - modes.operator(blocks))) > tolerance * np.max(np.abs(a)):
                raise ValueError("the matrix does not commute with the group")
            parts = list(zip(modes, blocks))
        self.modes = [self._test(mode, block) for mode, block in parts]

    def _test(self, mode: Mode | None, a: np.ndarray) -> ModeMargin:
        n, one = len(a), np.eye(len(a))
        poles = np.linalg.eigvals(a)
        distances = 1.0 - np.abs(poles) if self.is_discrete else -poles.real
        k = int(np.argmin(distances))
        frequency = cmath.phase(poles[k]) if self.is_discrete else float(poles[k].imag)
        distance = float(distances[k])
        if distance <= 0.0:
            return ModeMargin(mode, 0.0, frequency, distance)

        def size(z: complex) -> float:
            return float(np.linalg.svd(z * one - a, compute_uv=False)[-1])

        if self.is_discrete:
            def crossings(level: float, start: complex) -> np.ndarray:
                zero, turn = np.zeros((n, n)), level * one
                return _pencil(np.block([[one, zero], [turn, a.conj().T]]), np.block([[a, turn], [zero, one]]), start)

            count = 2 * n + 3
            margin, frequency = _minimize(size, crossings, [2.0 * math.pi * i / count for i in range(count)] + list(np.angle(poles)))
            return ModeMargin(mode, margin, frequency, distance)
        # On the imaginary axis, the crossings are the imaginary eigenvalues of a Hamiltonian matrix.
        frequencies = np.append(poles.imag, 0.0)
        values = np.array([size(1j * w) for w in frequencies])
        best, frequency = float(np.min(values)), float(frequencies[int(np.argmin(values))])
        for _ in range(50):
            w = np.sort(np.linalg.eigvals(np.block([[a, best * one], [-best * one, -a.conj().T]])).imag)
            w = np.concatenate([w, 0.5 * (w[1:] + w[:-1])])
            values = np.array([size(1j * x) for x in w])
            k = int(np.argmin(values))
            gain = best - float(values[k])
            if gain > 0.0:
                best, frequency = float(values[k]), float(w[k])
            if gain <= 1e-14 * best:
                break
        return ModeMargin(mode, best, frequency, distance)

    @property
    def is_stable(self) -> bool:
        return all(m.margin > 0.0 for m in self.modes)

    @property
    def worst(self) -> ModeMargin:
        """The mode with the smallest margin."""
        return min(self.modes, key=lambda m: m.margin)

    @property
    def margin(self) -> float:
        return self.worst.margin

    @property
    def eigenvalue_margin(self) -> float:
        """The distance of the eigenvalues from the boundary."""
        return min(m.eigenvalue_margin for m in self.modes)

    def certifies(self, perturbation) -> bool:
        """True if the perturbation is smaller than the margin."""
        return float(np.linalg.norm(np.asarray(perturbation), 2)) < self.margin

    def smallest_perturbation(self) -> np.ndarray:
        """A complex matrix Δ with ``‖Δ‖₂ = margin`` for which A + Δ has an eigenvalue on the boundary."""
        w = self.worst.frequency
        u, s, vt = np.linalg.svd((cmath.exp(1j * w) if self.is_discrete else 1j * w) * np.eye(len(self.matrix)) - self.matrix)
        return s[-1] * np.outer(u[:, -1], vt[-1])


__all__ = ["CausalPassivity", "ModeMargin", "ModePassivity", "StabilityMargin", "StateSpaceModel"]
