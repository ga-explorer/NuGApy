"""Linear filters for systems with a symmetry.

If the matrices of a system commute with a group, the filter commutes with it too. Each mode of the group then has its own small
filter. A mode that the space contains several times in the same way has several estimates, but only one covariance and gain.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ..symmetry.commutant import IrreducibleType
from ..symmetry.groups import SymmetryGroup
from ..symmetry.modes import Mode, ModeDecomposition
from .covariance import Conditioning, Covariance
from .linear import LinearKalmanFilter, UpdateResult, is_outlier, smooth_backward
from .riccati import FilterStep


def average_covariance(covariance, group: SymmetryGroup) -> Covariance:
    """The mean of ``g P gᵀ`` over a group, the nearest covariance that has the symmetry."""
    p = covariance if isinstance(covariance, Covariance) else Covariance.from_matrix(covariance)
    return Covariance.from_matrix(group.average(p.matrix))


def invariant_subspaces(group: SymmetryGroup) -> list[np.ndarray]:
    """Orthonormal bases of subspaces that every matrix commuting with the group maps to themselves.

    Together they span the space, and they are as small as possible.
    """
    return [b for mode in ModeDecomposition(group) for b in mode.real_bases]


def _realify(a: np.ndarray) -> np.ndarray:
    return np.block([[a.real, -a.imag], [a.imag, a.real]]) if np.iscomplexobj(a) else a


def _columns(a: np.ndarray) -> np.ndarray:
    """The real columns that span the values Re(a z) of all complex vectors z."""
    return np.hstack([a.real, -a.imag]) if np.iscomplexobj(a) else a


class _MeasurementPart(NamedTuple):
    """The independent numbers ``y = T z`` for each repetition of a mode, with ``y = h x + v`` and noise of variance 1."""

    turns: np.ndarray
    matrix: np.ndarray


class _SymmetricSystem:
    """The matrices of a linear system in the coordinates of the modes."""

    def __init__(self, group: SymmetryGroup | ModeDecomposition, tolerance: float) -> None:
        self.modes = group if isinstance(group, ModeDecomposition) else ModeDecomposition(group)
        self.dimension, self.tolerance = self.modes.group.dimension, tolerance
        self.analysis = [m.analysis for m in self.modes]
        # A complex coordinate stands for two real ones.
        self.parts = [1 if m.type == IrreducibleType.REAL else 2 for m in self.modes]

    def split(self, p: Covariance, name: str) -> list[Covariance]:
        result, total, unknown = [], np.zeros((self.dimension,) * 2), 0
        for mode, u, k in zip(self.modes, self.analysis, self.parts):
            root = np.hstack([v @ p.root for v in u]) / math.sqrt(k * len(u))
            lost = np.zeros((mode.size, 0))
            if p.unknown.shape[1]:
                size = float(np.max(np.linalg.norm(p.unknown, axis=1)))
                w, s, _ = np.linalg.svd(np.hstack([v @ p.unknown for v in u]))
                rank = int(np.sum(s > 1e-10 * size))
                # The length of the directions keeps the constant of the likelihood.
                lost = w[:, :rank] * (s[:rank] / math.sqrt(k * len(u)))
                unknown += lost.shape[1] * k * len(u)
            part = Covariance(root, lost).map(np.eye(mode.size))
            result.append(part)
            total += mode.operator(part.root @ part.root.conj().T)
        full = p.root @ p.root.T
        if np.max(np.abs(total - full), initial=0.0) > self.tolerance * np.max(np.abs(full), initial=0.0) or unknown != p.unknown.shape[1]:
            raise ValueError(f"the covariance of the {name} does not have the symmetry. See average_covariance.")
        return result

    def blocks(self, matrix: np.ndarray, name: str) -> list[np.ndarray]:
        blocks = self.modes.blocks(matrix)
        if np.max(np.abs(matrix - self.modes.operator(blocks)), initial=0.0) > self.tolerance * np.max(np.abs(matrix), initial=0.0):
            raise ValueError(f"{name} does not commute with the group")
        return blocks

    def measurement(self, h: np.ndarray, noise) -> tuple[list[_MeasurementPart], np.ndarray, float]:
        """The part of a measurement for each mode, the matrix of the numbers that say nothing about the state, and a constant."""
        # Independent numbers with variance 1. The parts that belong to different repetitions are orthogonal.
        w = Covariance.of(noise, len(h)).whitening
        white = w @ h
        self.blocks(white.T @ white, "Hᵀ R⁻¹ H")
        size = float(np.linalg.norm(white, 2))
        parts, spans = [], [np.zeros((len(h), 0))]
        for u, k in zip(self.analysis, self.parts):
            seen = white @ u.conj().transpose(0, 2, 1)
            _, s, vt = np.linalg.svd(seen[0], full_matrices=False)
            rank = int(np.sum(s > 1e-10 * size))
            s, vt = s[:rank], vt[:rank]
            axes = math.sqrt(k) * (seen @ (vt.conj().T / s))
            spans += [_columns(a) for a in axes]
            parts.append(_MeasurementPart(axes.conj().transpose(0, 2, 1) @ w, s[:, None] * vt / math.sqrt(k)))
        used = np.hstack(spans)
        rest = np.linalg.svd(used)[0][:, used.shape[1]:].T if used.shape[1] else np.eye(len(h))
        return parts, rest @ w, float(np.linalg.slogdet(w)[1])

    def coordinates(self, x: np.ndarray) -> list[np.ndarray]:
        return [(u @ x).T for u in self.analysis]

    def vector(self, parts) -> np.ndarray:
        return sum(np.einsum("iad,ai->d", u.conj(), z).real for u, z in zip(self.analysis, parts))

    def join(self, parts) -> Covariance:
        """The covariance of the whole state from the one of each mode."""
        def collect(columns) -> np.ndarray:
            return np.hstack([_columns(v.conj().T @ c) for u, c in zip(self.analysis, columns) for v in u])

        return Covariance(collect([p.root for p in parts]), collect([p.unknown for p in parts]))


class ModeSteadyState(NamedTuple):
    """The steady state of the filter of one mode. The blocks are the ones of :meth:`~nuga.symmetry.modes.Mode.block`."""

    mode: Mode
    prediction: Covariance
    estimate: Covariance
    closed_loop: np.ndarray


class SymmetricSteadyState(NamedTuple):
    """The steady state of a filter with a symmetry. The covariances, K H and the closed loop belong to the operator class."""

    prediction: Covariance
    estimate: Covariance
    gain: np.ndarray
    closed_loop: np.ndarray
    """``F (1 − K H)``."""
    is_stable: bool
    modes: list[ModeSteadyState]


def symmetric_steady_state(group: SymmetryGroup | ModeDecomposition, matrix, noise, measurement_matrix, measurement_noise,
                           tolerance: float = 1e-9) -> SymmetricSteadyState:
    """The result of :meth:`FilterStep.steady_state` for a system with a symmetry, with one small problem for each mode.

    The arguments are the ones of :class:`FilterStep`, and ``ValueError`` is raised if they do not have the symmetry.
    """
    system = _SymmetricSystem(group, tolerance)
    n = system.dimension
    f = np.array(matrix, dtype=np.float64).reshape(n, n)
    h = np.array(measurement_matrix, dtype=np.float64).reshape(-1, n)
    parts, _, _ = system.measurement(h, measurement_noise)
    modes, gain, stable = [], np.zeros((n, len(h))), True
    for mode, u, block, q, (turns, small) in zip(system.modes, system.analysis, system.blocks(f, "the matrix F"),
                                                 system.split(Covariance.of(noise, n), "noise"), parts):
        result = FilterStep(_realify(block), Covariance(_realify(q.root)), _realify(small), 1.0).steady_state()
        r = small.shape[0]

        def back(a: np.ndarray, rows: int, columns: int) -> np.ndarray:
            if not np.iscomplexobj(block):
                return a
            p, q = a[:rows, :columns] + a[rows:, columns:], a[rows:, :columns] - a[:rows, columns:]
            return 0.5 * (p + 1j * q)

        def covariance(p: Covariance) -> Covariance:
            if not np.iscomplexobj(block):
                return p
            s = mode.size
            root = (p.root[:s] + 1j * p.root[s:]) / math.sqrt(2.0)
            w, t, _ = np.linalg.svd(p.unknown[:s] + 1j * p.unknown[s:])
            return Covariance(root, w[:, :int(np.sum(t > 1e-10 * np.max(t, initial=0.0)))]).map(np.eye(s))

        k = back(result.gain, mode.size, r)
        gain += np.einsum("iad,ab,ibz->dz", u.conj(), k, turns, optimize=True).real
        modes.append(ModeSteadyState(mode, covariance(result.prediction), covariance(result.estimate),
                                     back(result.closed_loop, mode.size, mode.size)))
        stable = stable and result.is_stable
    return SymmetricSteadyState(system.join([m.prediction for m in modes]), system.join([m.estimate for m in modes]), gain,
                                f @ (np.eye(n) - gain @ h), stable, modes)


class _ModeFilter:
    """The filter of one mode: one covariance, and one column of estimates for each repetition."""

    def __init__(self, mean: np.ndarray, covariance: Covariance, parts: int, keep_history: bool) -> None:
        self.mean, self.covariance, self.parts = mean, covariance, parts
        self.log_likelihood = np.zeros(mean.shape[1])
        self.history: list | None = [] if keep_history else None

    def predict(self, f: np.ndarray, q: Covariance, c: np.ndarray) -> None:
        if self.history is not None:
            self.history.append((self.mean, self.covariance, f, c, q))
        self.mean = f @ self.mean + c
        self.covariance = self.covariance.map(f).plus(q)

    def update(self, z: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, float]:
        """The independent real numbers of the innovation, and the logarithm of the density."""
        c = Conditioning(self.covariance, h, Covariance(np.eye(len(h))))
        e = z - h @ self.mean
        y = c.whiten(e, np.abs(z) + np.abs(h) @ np.abs(self.mean))
        constant = -self.parts * (0.5 * (c.rank + c.unknown_rank) * math.log(2.0 * math.pi) + c.log_volume)
        densities = constant - 0.5 * np.sum(np.abs(y) ** 2, axis=0)
        self.mean = self.mean + c.shift(e, y)
        self.covariance = c.posterior
        self.log_likelihood = self.log_likelihood + densities
        numbers = np.concatenate([y.real, y.imag]) if np.iscomplexobj(y) else y
        return numbers.T.reshape(-1), float(np.sum(densities))

    @property
    def state(self) -> tuple:
        return self.mean, self.covariance, self.log_likelihood

    @state.setter
    def state(self, value: tuple) -> None:
        self.mean, self.covariance, self.log_likelihood = value

    def smooth(self) -> list:
        if self.history is None:
            raise ValueError("the filter was made without a history")
        filtered = [(m, p) for m, p, *_ in self.history] + [(self.mean, self.covariance)]
        return smooth_backward(filtered, *[[h[i] for h in self.history] for i in (2, 3, 4)])


class SymmetricKalmanFilter:
    """The filter of :class:`LinearKalmanFilter` for a system with a symmetry, as one small filter for each mode.

    ``group`` acts on the state by orthogonal matrices. The start, F and the process noise must commute with it, and so must
    ``Hᵀ R⁻¹ H`` for each measurement. ``ValueError`` is raised if they do not. The result is the one of the full filter.

    The matrices are checked and split once. As long as the next step has the same matrices, only the small filters have to work.
    """

    def __init__(self, group: SymmetryGroup | ModeDecomposition, mean, covariance, keep_history: bool = True,
                 tolerance: float = 1e-9) -> None:
        self._system = _SymmetricSystem(group, tolerance)
        self.modes = self._system.modes
        self.group, self.tolerance = self.modes.group, tolerance
        mean = np.array(mean, dtype=np.float64).reshape(-1)
        self.log_likelihood = 0.0
        self._last: dict[str, tuple] = {}
        start = self._system.split(Covariance.of(covariance, self.group.dimension), "start")
        self._filters = [_ModeFilter(z, p, k, keep_history)
                         for z, p, k in zip(self._system.coordinates(mean), start, self._system.parts)]

    @property
    def bases(self) -> list[np.ndarray]:
        """The real basis of the state of each filter in :attr:`filters`."""
        return [b for mode in self.modes for b in mode.real_bases]

    @property
    def filters(self) -> list[LinearKalmanFilter]:
        """Copies of the small filters in real coordinates, one for each repetition of each mode. They have no history."""
        result = []
        for f in self._filters:
            p = Covariance(_realify(f.covariance.root), _realify(f.covariance.unknown))
            means = np.concatenate([f.mean.real, f.mean.imag]) if np.iscomplexobj(f.mean) else f.mean
            for mean, density in zip(means.T, f.log_likelihood):
                small = LinearKalmanFilter(mean, p, False)
                small.log_likelihood = float(density)
                result.append(small)
        return result

    @property
    def mode_covariances(self) -> list[Covariance]:
        """The covariance of the coordinates of each mode, complex if the mode is not of real type."""
        return [f.covariance for f in self._filters]

    def _prepare(self, matrix, noise, measurement_matrix, measurement_noise) -> None:
        """Checks and splits the matrices of a system before they are used."""
        self._reuse("step", (matrix, noise, None), self._split_step)
        self._reuse("measurement", (measurement_matrix, measurement_noise), self._system.measurement)

    def predict(self, matrix, noise=None, offset=None, noise_matrix=None) -> None:
        """One step in time, ``x' = F x + c + G w``."""
        n = self.group.dimension
        c = np.zeros(n) if offset is None else np.array(offset, dtype=np.float64).reshape(-1)
        parts = self._reuse("step", (matrix, noise, noise_matrix), self._split_step)
        for small, (block, part), shift in zip(self._filters, parts, self._system.coordinates(c)):
            small.predict(block, part, shift)

    def _reuse(self, name: str, inputs: tuple, create):
        """The result of the last call if it had the same inputs."""
        if any(hasattr(a, "covariance_for") or isinstance(a, Covariance) and a.sources for a in inputs):
            raise ValueError("this filter needs known noises. LinearKalmanFilter can estimate them.")
        last = self._last.get(name)
        if last is None or not all(_is_same(a, b) for a, b in zip(inputs, last[0])):
            result = create(*inputs)
            last = tuple(a if isinstance(a, Covariance) or a is None else np.array(a, dtype=np.float64) for a in inputs), result
            self._last[name] = last
        return last[1]

    def _split_step(self, matrix, noise, noise_matrix) -> list:
        n = self.group.dimension
        f = np.array(matrix, dtype=np.float64).reshape(n, n)
        if noise_matrix is None:
            q = Covariance.of(noise, n)
        else:
            g = np.asarray(noise_matrix, dtype=np.float64)
            q = Covariance.of(noise, g.shape[1]).map(g)
        return list(zip(self._system.blocks(f, "the matrix F"), self._system.split(q, "noise")))

    def update(self, measured, matrix, noise, offset=None, gate: float | None = None) -> UpdateResult:
        """The measurement ``z = H x + c + v``. The noise must not have exact directions, and no value can be missing."""
        z = np.array(measured, dtype=np.float64).reshape(-1)
        if np.any(np.isnan(z)):
            raise ValueError("a missing value breaks the symmetry")
        if offset is not None:
            z = z - offset
        h = np.array(matrix, dtype=np.float64).reshape(z.size, self.group.dimension)
        parts, rest, volume = self._reuse("measurement", (h, noise), self._system.measurement)
        innovation = z - h @ self.mean
        before = [small.state for small in self._filters]
        numbers, likelihood = [], volume
        for small, (turns, block) in zip(self._filters, parts):
            if len(block):
                y, density = small.update((turns @ z).T, block)
                numbers.append(y)
                likelihood += density
        # The part of the measurement that says nothing about the state.
        y = rest @ z
        numbers.append(y)
        likelihood -= 0.5 * (float(y @ y) + y.size * math.log(2.0 * math.pi))
        result = UpdateResult(innovation, np.concatenate(numbers), likelihood)
        if is_outlier(result, gate):
            for small, state in zip(self._filters, before):
                small.state = state
            return result._replace(is_accepted=False)
        self.log_likelihood += likelihood
        return result

    @property
    def mean(self) -> np.ndarray:
        return self._system.vector([f.mean for f in self._filters])

    @property
    def covariance(self) -> Covariance:
        return self._system.join([f.covariance for f in self._filters])

    @property
    def estimate(self):
        """The mean and the covariance as a :class:`~nuga.filtering.gaussian.Gaussian`."""
        from .gaussian import Gaussian

        return Gaussian.vector(self.mean, self.covariance)

    def smooth(self) -> list:
        """The estimates at the start and after each step in time, given all measurements up to now."""
        from .gaussian import Gaussian

        return [Gaussian.vector(self._system.vector([m for m, _ in parts]), self._system.join([p for _, p in parts]))
                for parts in zip(*[f.smooth() for f in self._filters])]


def _is_same(a, b) -> bool:
    if a is b:
        return True
    if isinstance(a, Covariance) and isinstance(b, Covariance):
        return np.array_equal(a.root, b.root) and np.array_equal(a.unknown, b.unknown)
    return not (a is None or b is None or isinstance(a, Covariance) or isinstance(b, Covariance)) and np.array_equal(a, b)


__all__ = ["ModeSteadyState", "SymmetricKalmanFilter", "SymmetricSteadyState", "average_covariance", "invariant_subspaces",
           "symmetric_steady_state"]
