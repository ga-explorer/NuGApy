"""Tests that tell whether the covariance of a filter agrees with its errors."""

from __future__ import annotations

from typing import Callable, NamedTuple, Sequence

import numpy as np
from scipy.special import gammainc, gammaincinv


def chi_squared_quantile(probability: float, degrees_of_freedom: int) -> float:
    """The number that a sample of the χ² distribution does not exceed with this probability."""
    if not 0.0 <= probability < 1.0:
        raise ValueError("the probability must be at least 0 and less than 1")
    return 2.0 * float(gammaincinv(0.5 * degrees_of_freedom, probability))


class ConsistencyResult(NamedTuple):
    """The test of normalised squared errors against the χ² distribution."""

    mean: float
    """The mean of the normalised squares divided by the degrees of freedom. A correct filter has a value near 1, and a filter
    that trusts its estimate too much has a larger one."""
    lower: float
    upper: float
    """The limits between which the mean of a correct filter is with the given probability."""
    p_value: float
    """The probability that a correct filter has a mean at least as far from the centre of the distribution."""

    @property
    def is_consistent(self) -> bool:
        return self.lower <= self.mean <= self.upper


def check_consistency(normalized_squares: Sequence[float], degrees_of_freedom, probability: float = 0.95) -> ConsistencyResult:
    """The test of independent normalised squares.

    The squares are normalised estimation errors of different runs, or normalised innovations, also of the same run.
    ``degrees_of_freedom`` is one number or one for each square. The errors of one run at different times depend on each other,
    so they need :func:`simulate`, which tests each time alone.
    """
    x = np.asarray(normalized_squares, dtype=np.float64).reshape(-1)
    k = np.broadcast_to(np.asarray(degrees_of_freedom), x.shape)
    total = int(np.sum(k))
    if total == 0:
        raise ValueError("the test needs at least one degree of freedom")
    s = float(np.sum(x))
    side = 0.5 * (1.0 - probability)
    below = float(gammainc(0.5 * total, 0.5 * s)) if np.isfinite(s) else 1.0
    return ConsistencyResult(s / total, chi_squared_quantile(side, total) / total,
                             chi_squared_quantile(1.0 - side, total) / total, 2.0 * min(below, 1.0 - below))


class SimulationResult(NamedTuple):
    """The normalised squared errors of many runs, with one row for each run and one column for each time."""

    normalized_errors: np.ndarray
    degrees_of_freedom: int

    def at(self, time: int, probability: float = 0.95) -> ConsistencyResult:
        """The test of the estimates of all runs at one time."""
        return check_consistency(self.normalized_errors[:, time], self.degrees_of_freedom, probability)

    @property
    def means(self) -> np.ndarray:
        """The mean normalised square at each time, divided by the degrees of freedom."""
        return np.mean(self.normalized_errors, axis=0) / self.degrees_of_freedom


def simulate(run: Callable, count: int, seed: int = 0) -> SimulationResult:
    """Runs a filter many times with random data.

    ``run(random)`` gets a ``numpy.random.Generator``. It makes the true states and the measurements, runs the filter, and
    returns pairs (estimate, true state), one for each time that should be tested.
    """
    rows, dimension = [], None
    for child in np.random.SeedSequence(seed).spawn(count):
        pairs = list(run(np.random.default_rng(child)))
        rows.append([estimate.normalized_error_squared(truth) for estimate, truth in pairs])
        dimension = pairs[0][0].dimension
    return SimulationResult(np.array(rows), dimension)


__all__ = ["ConsistencyResult", "SimulationResult", "check_consistency", "chi_squared_quantile", "simulate"]
