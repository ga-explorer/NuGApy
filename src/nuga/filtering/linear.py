"""The linear Kalman filter and its smoother, with square roots."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .covariance import Conditioning, Covariance
from .noise_estimation import NoiseLearner
from .robust import RobustLoss, group_labels, solve_robust


def smooth_backward(filtered, matrices, offsets, noises) -> list[tuple[np.ndarray, Covariance]]:
    """The backward pass. The next state acts as an exact measurement of this state with the noise of the step."""
    result = [filtered[-1]]
    for (mean, covariance), f, c, noise in zip(reversed(filtered[:-1]), reversed(matrices), reversed(offsets), reversed(noises)):
        next_mean, next_covariance = result[-1]
        step = Conditioning(covariance, f, noise)
        e = next_mean - (f @ mean + c)
        gain = step.gain
        # The next state is in the range of the prediction, up to rounding errors.
        result.append((mean + gain @ e, next_covariance.map(gain).plus(step.posterior)))
    return result[::-1]


class UpdateResult(NamedTuple):
    """What a measurement said about the state."""

    innovation: np.ndarray
    """The measured values minus their prediction."""
    normalized_innovation: np.ndarray
    """The innovation as independent numbers with variance 1."""
    log_likelihood: float
    """The logarithm of the density of the measurement. Directions that were unknown before add no infinite constant."""
    is_accepted: bool = True
    """False if the outlier test rejected the measurement."""
    is_converged: bool = True
    """False if the iterated update did not converge."""
    weights: np.ndarray | None = None
    """With a robust loss, the weight of each group of numbers. A small weight belongs to a wrong measurement."""

    @property
    def degrees_of_freedom(self) -> int:
        return self.normalized_innovation.size

    @property
    def normalized_innovation_squared(self) -> float:
        """For a correct filter, a sample of the χ² distribution with :attr:`degrees_of_freedom`."""
        return float(self.normalized_innovation @ self.normalized_innovation)


class LinearKalmanFilter:
    """The Kalman filter for ``x' = F x + c + w`` and ``z = H x + v``.

    The covariances of the start and of the noises are a :class:`Covariance`, a matrix, a list of variances or one variance.
    They can be singular. A start with unknown directions needs no large numbers: ``Covariance.unknown_in(n)``. A noise can also be a
    :class:`~nuga.filtering.noise_estimation.NoiseEstimate`, which the filter then improves with each measurement.
    """

    def __init__(self, mean, covariance, keep_history: bool = True) -> None:
        self.mean = np.array(mean, dtype=np.float64).reshape(-1)
        self.covariance = Covariance.of(covariance, self.mean.size)
        self.log_likelihood = 0.0
        self._history: list | None = [] if keep_history else None
        self.noise_learner: NoiseLearner | None = None
        """What the measurements say about the noises that are a ``NoiseEstimate``."""

    @property
    def dimension(self) -> int:
        return self.mean.size

    @property
    def estimate(self):
        """The mean and the covariance as a :class:`~nuga.filtering.gaussian.Gaussian`."""
        from .gaussian import Gaussian

        return Gaussian.vector(self.mean, self.covariance)

    def predict(self, matrix, noise=None, offset=None, noise_matrix=None) -> None:
        """One step in time, ``x' = F x + c + G w``. ``noise`` is the covariance of w, and G is 1 if it is not given."""
        f = np.array(matrix, dtype=np.float64)
        if f.ndim != 2 or f.shape[1] != self.dimension:
            raise ValueError("the matrix needs one column for each coordinate of the state")
        if noise_matrix is None:
            q = Covariance.of(noise, f.shape[0])
        else:
            g = np.asarray(noise_matrix, dtype=np.float64)
            q = Covariance.of(noise, g.shape[1]).map(g)
        c = np.zeros(f.shape[0]) if offset is None else np.array(offset, dtype=np.float64).reshape(-1)
        if self._history is not None:
            self._history.append((self.mean, self.covariance, f, c, q.fixed))
        self.noise_learner = learner_for(self.noise_learner, q, self.dimension)
        if self.noise_learner is not None:
            self.noise_learner.predict(f, q)
        self.mean = f @ self.mean + c
        self.covariance = self.covariance.map(f).plus(q.fixed)

    def update(self, measured, matrix, noise, offset=None, gate: float | None = None, loss: RobustLoss | None = None,
               group_size: int | None = None, _residual: np.ndarray | None = None) -> UpdateResult:
        """The measurement ``z = H x + c + v``.

        The values that are NaN are missing. ``gate`` is a probability such as 0.999. A measurement is rejected if a correct
        one would be nearer to its prediction with this probability.

        ``loss`` is a :class:`~nuga.filtering.robust.RobustLoss` that lowers the influence of wrong values. Then every ``group_size`` numbers
        in a row get a common weight, or all numbers if it is not given. Use 1 for independent sensors. The filter cannot recognise a
        wrong value before the state is known, and it does not change old weights. :meth:`KalmanFilter.smooth` does.
        """
        check_choice(gate, loss)
        z = np.array(measured, dtype=np.float64).reshape(-1)
        h = np.array(matrix, dtype=np.float64).reshape(z.size, self.dimension)
        r = Covariance.of(noise, z.size)
        if offset is not None:
            z = z - offset
        groups = None if loss is None else group_labels(z.size, group_size)
        present = ~np.isnan(z)
        if not np.all(present):
            z, h, r = z[present], h[present], r.select(present)
            groups = None if groups is None else groups[present]
            _residual = None if _residual is None else _residual[present]
        e = z - h @ self.mean
        c, r, result, solution = condition(lambda q: Conditioning(self.covariance, h, q), e, r, loss, groups, self.covariance.is_finite,
                                           np.abs(z) + np.abs(h) @ np.abs(self.mean), _residual)
        y = result.normalized_innovation
        if is_outlier(result, gate):
            return result._replace(is_accepted=False)
        self.noise_learner = learner_for(self.noise_learner, r, self.dimension)
        if self.noise_learner is not None:
            self.noise_learner.update(c, h, r, e, solution)
        self.mean = self.mean + c.shift(e, y)
        self.covariance = c.posterior
        self.log_likelihood += result.log_likelihood
        return result

    def as_blade(self, measured, matrix, noise):
        """The update with a measurement as a projection, as an :class:`~nuga.filtering.update_geometry.UpdateGeometry`. It does
        not change the filter."""
        from .update_geometry import UpdateGeometry

        return UpdateGeometry(self.mean, self.covariance, measured, matrix, noise)

    def smooth(self) -> list:
        """The estimates at the start and after each step in time, given all measurements up to now.

        Robust measurements keep the weights that they had in the filter. :meth:`KalmanFilter.smooth` finds new ones.
        """
        from .gaussian import Gaussian

        if self._history is None:
            raise ValueError("the filter was made without a history")
        filtered = [(m, p) for m, p, *_ in self._history] + [(self.mean, self.covariance)]
        columns = [[h[i] for h in self._history] for i in (2, 3, 4)]
        return [Gaussian.vector(m, p) for m, p in smooth_backward(filtered, *columns)]


def check_choice(gate, loss) -> None:
    if gate is not None and loss is not None:
        raise ValueError("choose a gate or a robust loss, not both")


def learner_for(learner: NoiseLearner | None, noise: Covariance, dimension: int) -> NoiseLearner | None:
    """The present learner, or a new one when the first noise appears that a filter has to estimate."""
    return NoiseLearner(dimension) if learner is None and noise.sources else learner


def condition(create, innovation, noise: Covariance, loss, groups, is_finite: bool, size=None, residual=None):
    """The conditioning for a normal or a robust measurement, the noise that it used, and the result. ``create(noise)`` makes it."""
    if loss is None or not innovation.size:
        c = create(noise)
        y = c.whiten(innovation, size)
        return c, noise, UpdateResult(innovation, y, c.log_likelihood(y)), None
    s = solve_robust(create, innovation, noise, loss, groups, is_finite, residual)
    y = s.conditioning.whiten(innovation, size)
    density = s.conditioning.log_likelihood(y) + s.correction
    return s.conditioning, s.noise, UpdateResult(innovation, y, density, is_converged=s.is_converged, weights=s.weights), s


def is_outlier(result: UpdateResult, gate: float | None) -> bool:
    from .consistency import chi_squared_quantile

    if gate is None or result.degrees_of_freedom == 0:
        return False
    return result.normalized_innovation_squared > chi_squared_quantile(gate, result.degrees_of_freedom)


__all__ = ["LinearKalmanFilter", "UpdateResult"]
