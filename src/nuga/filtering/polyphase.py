"""A Kalman filter for the sequences and harmonics of polyphase signals."""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np
import scipy.linalg as sla

from ..symmetry.groups import FiniteMatrixGroup
from ..symmetry.modes import ModeDecomposition
from .covariance import Covariance
from .linear import LinearKalmanFilter, UpdateResult
from .robust import HuberLoss, RobustLoss
from .symmetric import SymmetricKalmanFilter

# With a robust loss, the weights need more iterations, and wrong samples among the first ones can only be found with more data.
_ROBUST_ITERATIONS = 20
_ROBUST_SAMPLES = 64
# With fewer states, one filter for all states is faster than one for each mode.
_MODE_DIMENSION = 80
_SYMMETRY_CHECK_STEPS = 50
_LAST_RESTART = 1 << 14


class PolyphaseComponent(NamedTuple):
    """One circle of a polyphase signal: ``z e^{2πi k p / n}`` in the phase p, with a phasor z that turns at ``harmonic · f``."""

    sequence: int
    """The index k of the sequence. With the phase order abc of three phases, k = 0 is the zero sequence, k = 1 the negative and
    k = 2 the positive one, as in :meth:`~nuga.symmetry.transforms.SequenceTransform.label`."""
    harmonic: float = 1.0
    """The frequency as a multiple of the frequency f of the tone."""
    tone: int = 0
    """The index of the frequency f, if the signal has several independent ones."""


class PolyphaseEstimate:
    """The components of a signal at one time, with their covariance.

    The state has the numbers Re z and Im z of each component, after the frequencies if these are unknown. All phasors are peak values
    of one phase.
    """

    __slots__ = ("time", "components", "phases", "mean", "covariance", "_nominal", "_unknown")

    def __init__(self, time: float, components, phases: int, mean: np.ndarray, covariance: Covariance, nominal: np.ndarray,
                 unknown: int) -> None:
        self.time, self.components, self.phases, self.mean, self.covariance = time, components, phases, mean, covariance
        self._nominal, self._unknown = nominal, unknown

    @property
    def phasors(self) -> np.ndarray:
        """The complex phasor z of each component. The signal of the phase p is the sum of ``Re(z e^{2πi k p / n})``."""
        z = self.mean[self._unknown:]
        return z[0::2] + 1j * z[1::2]

    @property
    def synchronous_phasors(self) -> np.ndarray:
        """The phasors in frames that turn at the given or first frequency of each component since the first sample. They are
        constant for a steady signal of this frequency."""
        speeds = np.array([c.harmonic * self._nominal[c.tone] for c in self.components])
        return self.phasors * np.exp(-2j * math.pi * speeds * self.time)

    @property
    def amplitudes(self) -> np.ndarray:
        """The amplitude of each component."""
        return np.abs(self.phasors)

    @property
    def amplitude_deviations(self) -> np.ndarray:
        """The standard deviation of each amplitude, to first order. It is not useful for an amplitude that is not larger."""
        result = []
        for i, z in enumerate(self.phasors):
            root = self.phasor_covariance(i)
            if not root.is_finite:
                result.append(math.inf)
            elif z == 0.0:
                result.append(float(np.linalg.norm(root.root, 2)) if root.root.size else 0.0)
            else:
                result.append(float(np.linalg.norm(np.array([z.real, z.imag]) @ root.root)) / abs(z))
        return np.array(result)

    def phasor_covariance(self, index: int) -> Covariance:
        """The covariance of (Re z, Im z) for one component."""
        return self.covariance.block(slice(self._unknown + 2 * index, self._unknown + 2 * index + 2))

    @property
    def frequencies(self) -> np.ndarray:
        """The frequency of each tone."""
        return self.mean[:self._unknown].copy() if self._unknown else self._nominal.copy()

    @property
    def frequency_deviations(self) -> np.ndarray:
        """The standard deviation of each frequency, zero for known ones."""
        return self.covariance.deviations[:self._unknown] if self._unknown else np.zeros(self._nominal.size)

    @property
    def signal(self) -> np.ndarray:
        """The values of all phases without the noise."""
        return _signal_matrix(self.components, self.phases, self._unknown) @ self.mean

    def phase_phasors(self, harmonic: float = 1.0, tone: int = 0) -> tuple[np.ndarray, Covariance]:
        """The phasor of each phase at one frequency, and the covariance of (Re, Im) of these n numbers.

        The phasors describe the ellipse of this frequency in the space of the phases.
        """
        m = _phase_matrix(self.components, self.phases, self._unknown, harmonic, tone)
        v = m @ self.mean
        return v[:self.phases] + 1j * v[self.phases:], self.covariance.map(m)


def _phase_matrix(components, phases: int, unknown: int, harmonic: float | None, tone: int) -> np.ndarray:
    """The matrix from the state to the real and the imaginary parts of the phases, for one frequency or for all."""
    result = np.zeros((2 * phases, unknown + 2 * len(components)))
    angles = 2.0 * math.pi * np.arange(phases) / phases
    for i, c in enumerate(components):
        if harmonic is None or (c.harmonic, c.tone) == (harmonic, tone):
            cos, sin = np.cos(c.sequence * angles), np.sin(c.sequence * angles)
            j = unknown + 2 * i
            result[:phases, j], result[:phases, j + 1], result[phases:, j], result[phases:, j + 1] = cos, -sin, sin, cos
    return result


def _signal_matrix(components, phases: int, unknown: int) -> np.ndarray:
    return _phase_matrix(components, phases, unknown, None, 0)[:phases]


class PolyphaseTracker:
    """Follows the phasors of chosen sequences and harmonics of a polyphase signal, sample by sample.

    The phasors turn at known frequencies, and their amplitude and phase change slowly by random steps. If the frequencies are known,
    this is a linear filter, and its result is the best estimate. Otherwise the frequencies belong to the state. The tracker then
    solves the problem again from the start after 4, 8, 16, … samples, until the errors are so small that the model is almost linear.

    ``frequency`` is the frequency of the only tone, or a list with one for each tone. Tones that are closer than the resolution
    of a Fourier transform can be separated, if the number of components is right.

    ``components`` are :class:`PolyphaseComponent` or tuples (sequence, harmonic, tone). The default has all sequences at the
    fundamental. ``noise`` is the covariance of one sample of all phases, or one variance.

    ``amplitude_noise`` says how fast the phasors change: the variance that Re z and Im z get in one second. It is one number or one
    for each component. A small value gives a smooth result, and a large one follows sudden changes. If it is not known, choose
    the value with the largest :attr:`log_likelihood`.

    ``frequency_deviation`` is the standard deviation of the first frequencies, or None if they are known. ``frequency_noise`` is the
    variance that they get in one second. The first phasors are unknown, or given by ``start``, their complex values and a covariance.

    With a :class:`~nuga.filtering.robust.RobustLoss`, wrong samples get a small weight. ``group_size=1`` gives each phase its own weight,
    and without it a sample has one weight for all phases.

    ``noise`` and ``amplitude_noise`` can be a :class:`~nuga.filtering.noise_estimation.NoiseEstimate`. If the frequencies are unknown, the
    estimates change only in :func:`~nuga.filtering.noise_estimation.fit_noise`.
    """

    def __init__(self, sampling_rate: float, frequency, components: Sequence | None = None, *, noise, amplitude_noise,
                 phases: int = 3, frequency_deviation=None, frequency_noise=0.0, start: tuple | None = None,
                 keep_history: bool = True, loss: RobustLoss | None = None, group_size: int | None = None) -> None:
        self.sampling_rate, self.phases = float(sampling_rate), int(phases)
        self._nominal = np.array(frequency, dtype=np.float64).reshape(-1)
        tones = self._nominal.size
        if components is None:
            components = [(k, 1.0, i) for i in range(tones) for k in range(phases)]
        self.components = [PolyphaseComponent(*c) for c in components]
        if any(not 0 <= c.tone < tones for c in self.components):
            raise ValueError("a component has a tone without a frequency")
        if len({(c.sequence % phases, c.harmonic, c.tone) for c in self.components}) < len(self.components):
            raise ValueError("a component occurs twice")
        count, dt = len(self.components), 1.0 / self.sampling_rate
        self._unknown = 0 if frequency_deviation is None else tones
        self._speeds = np.array([2.0 * math.pi * c.harmonic * dt for c in self.components])
        self._tones = np.array([c.tone for c in self.components], dtype=int)
        self._loss, self._group_size = loss, group_size
        estimates = [q for q in (noise, amplitude_noise) if hasattr(q, "covariance_for")]
        if self._unknown and any(not getattr(q, "estimate", q).is_fixed for q in estimates):
            raise ValueError("with unknown frequencies, the noise can only be estimated by fit_noise")
        self._has_estimates = bool(estimates)
        if not hasattr(amplitude_noise, "covariance_for"):
            amplitude_noise = np.repeat(np.broadcast_to(np.asarray(amplitude_noise, dtype=np.float64), (count,)), 2)
        slow = np.broadcast_to(np.asarray(frequency_noise, dtype=np.float64), (self._unknown,)) if self._unknown else np.zeros(0)
        self._create_step_noise = lambda: Covariance.join(
            Covariance.of(slow, slow.size), Covariance.of(amplitude_noise, 2 * count)).scale_rows(np.full(slow.size + 2 * count, math.sqrt(dt)))
        self._constant_step_noise = None if self._has_estimates else self._create_step_noise()
        self._matrix = _signal_matrix(self.components, self.phases, self._unknown)
        self._noise = noise if self._has_estimates else Covariance.of(noise, self.phases)
        mean, covariance = np.zeros(2 * count), Covariance.unknown_in(2 * count)
        if start is not None:
            z = np.asarray(start[0], dtype=np.complex128).reshape(count)
            mean, covariance = np.column_stack([z.real, z.imag]).reshape(-1), Covariance.of(start[1], 2 * count)
        if self._unknown:
            mean = np.concatenate([self._nominal, mean])
            deviations = np.broadcast_to(np.asarray(frequency_deviation, dtype=np.float64), (tones,))
            covariance = Covariance(sla.block_diag(np.diag(deviations), covariance.root),
                                    np.vstack([np.zeros((tones, covariance.unknown.shape[1])), covariance.unknown]))
        self._start = mean, covariance
        self._keep_history = keep_history
        # With unknown frequencies, the samples are needed until the linear model at the estimate is good enough.
        self._samples: list[np.ndarray] | None = [] if keep_history or self._unknown else None
        self._path: list[np.ndarray] | None = [] if self._unknown else None
        self._next_restart = 4 if self._unknown else 0
        self._count, self._steps_without_modes = 0, 0
        self._is_complete = True
        self._transition = None if self._unknown else self._linearize(mean)
        self._modes = None
        self._filter = self._create_filter()

    @property
    def log_likelihood(self) -> float:
        """The sum of the logarithms of the densities of all samples."""
        return self._filter.log_likelihood

    @property
    def noise_learner(self):
        """What the samples say about the noises that are a ``NoiseEstimate``."""
        return getattr(self._filter, "noise_learner", None)

    @property
    def _step_noise(self) -> Covariance:
        return self._create_step_noise() if self._constant_step_noise is None else self._constant_step_noise

    @property
    def estimate(self) -> PolyphaseEstimate:
        """The components at the time of the last sample. The first sample has the time 0."""
        return self._estimate(max(self._count - 1, 0), self._filter.mean, self._filter.covariance)

    def _estimate(self, step: int, mean, covariance) -> PolyphaseEstimate:
        return PolyphaseEstimate(step / self.sampling_rate, self.components, self.phases, mean, covariance, self._nominal, self._unknown)

    # ------------------------------------------------------------------------------------------------------ the model

    def _linearize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The matrix F and the vector c of ``x' = F x + c`` at a state."""
        u, n = self._unknown, x.size
        f, c = np.eye(n), np.zeros(n)
        frequencies = x[:u] if u else self._nominal
        angles = self._speeds * frequencies[self._tones]
        for i, (cos, sin) in enumerate(zip(np.cos(angles), np.sin(angles))):
            j = u + 2 * i
            f[j:j + 2, j:j + 2] = [[cos, -sin], [sin, cos]]
            if u:
                a, b = f[j:j + 2, j:j + 2] @ x[j:j + 2]
                slope = self._speeds[i] * np.array([-b, a])
                f[j:j + 2, self._tones[i]] = slope
                c[j:j + 2] = -slope * frequencies[self._tones[i]]
        return f, c

    def _create_filter(self):
        """One filter for each mode of the shift of the phases if the noise has this symmetry, or else one for all states."""
        mean, covariance = self._start
        if not self._unknown and mean.size >= _MODE_DIMENSION and not self._has_estimates and self._loss is None:
            turns = [2.0 * math.pi * c.sequence / self.phases for c in self.components]
            shift = sla.block_diag(*[[[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]] for a in turns])
            self._modes = ModeDecomposition(FiniteMatrixGroup("shift of the phases", [shift]))
            try:
                f = SymmetricKalmanFilter(self._modes, mean, covariance, self._keep_history and not self._unknown)
                f._prepare(self._transition[0], self._step_noise, self._matrix, self._noise)
                return f
            except ValueError:
                self._modes = None
        return LinearKalmanFilter(mean, covariance, self._keep_history and not self._unknown)

    # ------------------------------------------------------------------------------------------------------ the filter

    def update(self, sample, gate: float | None = None) -> UpdateResult:
        """Uses the next sample of all phases. The values that are NaN are missing.

        ``gate`` is the probability of the outlier test, such as 0.999. A rejected sample counts as missing.
        """
        z = np.array(sample, dtype=np.float64).reshape(-1)
        if z.size != self.phases:
            raise ValueError(f"expected {self.phases} values")
        if isinstance(self._filter, SymmetricKalmanFilter):
            if np.any(np.isnan(z)):
                self._change_filter(LinearKalmanFilter)
        elif self._modes is not None and not np.any(np.isnan(z)):
            # The influence of a missing value decays, and the covariance gets its symmetry back.
            self._steps_without_modes += 1
            if self._steps_without_modes % _SYMMETRY_CHECK_STEPS == 0:
                self._change_filter(lambda m, p, keep: SymmetricKalmanFilter(self._modes, m, p, keep))
        if self._count:
            f, c = self._transition or self._linearize(self._filter.mean)
            self._filter.predict(f, self._step_noise, c if self._unknown else None)
        self._count += 1
        result = self._update(self._filter, z, gate)
        if self._samples is not None:
            self._samples.append(z if result.is_accepted else np.full(self.phases, np.nan))
        if self._path is not None:
            self._path.append(self._filter.mean)
            if self._count == self._next_restart:
                self._restart()
        return result

    def _update(self, f, sample: np.ndarray, gate: float | None = None, state=None, loss: RobustLoss | None = None) -> UpdateResult:
        if self._loss is None:
            return f.update(sample, self._matrix, self._noise, gate=gate)
        residual = None if state is None else sample - self._matrix @ state
        return f.update(sample, self._matrix, self._noise, gate=gate, loss=loss or self._loss, group_size=self._group_size, _residual=residual)

    def _restart(self) -> None:
        """Replaces the estimate by the most probable one.

        The first estimates are bad, because the phasors and the frequencies are both uncertain. The linear model at them can lead
        the filter to a wrong frequency. After 4, 8, 16, … samples, the phasors for the present frequencies are a good start for a
        new solution with all samples. This ends when the errors are so small that the model is almost linear.
        """
        start = [m for m, _ in self._run([self._filter.mean] * self._count, True)[0]]
        if self._loss is not None and not isinstance(self._loss, HuberLoss):
            # This loss has one best path in the linear model. The result is a safe start for a loss that can have several.
            start = [m for m, _ in self._refine(start, _ROBUST_ITERATIONS, HuberLoss())[0]]
        path, f = self._refine(start, 6 if self._loss is None else _ROBUST_ITERATIONS)
        self._filter = LinearKalmanFilter(f.mean, f.covariance, False)
        self._filter.log_likelihood, self._filter.noise_learner = f.log_likelihood, f.noise_learner
        self._path = [m for m, _ in path]
        now = self.estimate
        is_sure = self._count >= _LAST_RESTART
        if f.covariance.is_finite and not is_sure and (self._loss is None or self._count >= _ROBUST_SAMPLES):
            sizes, errors = np.zeros(self._unknown), np.zeros(self._unknown)
            np.add.at(sizes, self._tones, now.amplitudes ** 2)
            np.maximum.at(errors, self._tones, now.amplitude_deviations)
            is_sure = bool(np.all(errors < 0.1 * np.sqrt(sizes)))
        self._next_restart = 0 if is_sure else 2 * self._count
        if is_sure and not self._keep_history:
            self._samples = self._path = None

    def _change_filter(self, create) -> None:
        try:
            f = create(self._filter.mean, self._filter.covariance, False)
        except ValueError:
            return
        f.log_likelihood = self._filter.log_likelihood
        self._filter, self._is_complete = f, False

    def track(self, samples, gate: float | None = None) -> list[PolyphaseEstimate]:
        """Uses many samples, one in each row, and returns the estimate after each of them."""
        result = []
        for z in np.asarray(samples, dtype=np.float64):
            self.update(z, gate)
            result.append(self.estimate)
        return result

    def smooth(self, max_iterations: int = 10) -> list[PolyphaseEstimate]:
        """The estimates at the times of all samples, given all samples up to now.

        With unknown frequencies or a robust loss, the model is linearised again at the new path until the path is the most probable one.
        """
        if not self._keep_history:
            raise ValueError("the tracker was made without a history")
        if not self._count:
            return []
        if self._unknown:
            path = self._refine(self._path, max_iterations + 1)[0]
        else:
            path = [(g.mean, g.covariance) for g in self._filter.smooth()] if self._is_complete else self._run(None)[0]
            if self._loss is not None:
                path = self._refine([m for m, _ in path], max_iterations + 1)[0]
        return [self._estimate(k, m, p) for k, (m, p) in enumerate(path)]

    def _refine(self, path, max_iterations: int, loss: RobustLoss | None = None) -> tuple[list, LinearKalmanFilter]:
        """Linearises the model at the smoothed path again and again until the path does not change."""
        for _ in range(max_iterations):
            estimates, f = self._run(path, loss=loss)
            change = max(float(np.linalg.norm((x - m) / np.maximum(p.deviations, 1e-300))) for x, (m, p) in zip(path, estimates))
            path = [m for m, _ in estimates]
            if change < 1e-6:
                break
        return estimates, f

    def _run(self, path, is_frequency_known: bool = False, loss: RobustLoss | None = None) -> tuple[list, LinearKalmanFilter]:
        """The smoothed estimates of one filter for all states, linearised at a path if there is one, and this filter.

        With a robust loss, the weights are the ones at the path, except in the first run, which knows only the frequency.
        """
        mean, covariance, noise = *self._start, self._step_noise
        if is_frequency_known:
            u = self._unknown
            mean = np.concatenate([path[0][:u], mean[u:]])
            keep = np.diag(np.arange(mean.size) >= u).astype(float)
            covariance, noise = Covariance(keep @ covariance.root, covariance.unknown), Covariance(keep @ noise.root)
        f = LinearKalmanFilter(mean, covariance)
        for k, z in enumerate(self._samples):
            if k:
                matrix, offset = self._transition or self._linearize(path[k - 1])
                f.predict(matrix, noise, offset)
            self._update(f, z, None, None if path is None or is_frequency_known else path[k], loss)
        return [(g.mean, g.covariance) for g in f.smooth()], f


__all__ = ["PolyphaseComponent", "PolyphaseEstimate", "PolyphaseTracker"]
