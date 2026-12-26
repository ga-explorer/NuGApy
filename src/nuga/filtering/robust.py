"""Robust loss functions: updates that wrong measurements cannot spoil."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.special import gammainc

from .covariance import Conditioning, Covariance


class RobustLoss:
    """A distribution of the measurement errors with heavier tails than the normal one.

    The numbers of a measurement form groups, such as the coordinates of one point. For a group of m numbers with the residual v
    and the noise R, ``s = vᵀ R⁻¹ v`` is the squared distance in standard deviations. The update looks for the state with the
    largest probability, and it uses R/w instead of R, with a weight w(s) that is small for a distant group. A gate keeps or drops a
    measurement. A loss lowers its influence gradually.
    """

    def weight(self, square: float, size: int) -> float:
        """The weight w(s) of a group with ``size`` numbers."""
        raise NotImplementedError

    def cost(self, square: float, size: int) -> float:
        """The loss ρ(s), which is s for normal errors. Its derivative is the weight."""
        raise NotImplementedError

    def log_density(self, square: float, size: int) -> float:
        """The logarithm of the density of the residual in units of its standard deviations."""
        raise NotImplementedError

    def mean_share(self, size: int) -> float:
        """The mean of ``w s / m`` for errors that agree with R. The estimation of R divides by it."""
        return 1.0

    # ------------------------------------------------------------------------------------------------- for the filters

    def weights(self, residual: np.ndarray, whitenings: "GroupWhitening") -> np.ndarray:
        """The weight of each group."""
        return self.weights_of(whitenings.squares(residual), whitenings.sizes)

    def weights_of(self, squares: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        return np.array([self.weight(s, int(k)) for s, k in zip(squares, sizes)])

    def total(self, squares: np.ndarray, sizes: np.ndarray) -> float:
        """The sum of the losses of all groups."""
        return sum(self.cost(s, int(k)) for s, k in zip(squares, sizes))

    def correction(self, squares: np.ndarray, weights: np.ndarray, sizes: np.ndarray) -> float:
        """The difference between the logarithm of the density and the one of normal errors with the noise R/w."""
        return sum(self.log_density(s, int(k)) + 0.5 * w * s - 0.5 * k * math.log(w) + 0.5 * k * math.log(2.0 * math.pi)
                   for s, w, k in zip(squares, weights, sizes))


class HuberLoss(RobustLoss):
    """Normal errors up to a distance of ``threshold`` standard deviations. A more distant group pulls with a constant force.

    There is one best state for a linear model. Without a threshold, 17.9 % of the correct groups are beyond it. For a single
    number, this is the common threshold 1.345, which loses 5 % of the accuracy if all errors are normal.
    """

    def __init__(self, threshold: float | None = None) -> None:
        if threshold is not None and not threshold > 0.0:
            raise ValueError("the threshold must be positive")
        self.threshold = threshold

    def threshold_for(self, size: int) -> float:
        """The threshold for a group with ``size`` numbers."""
        return _default_threshold(size) if self.threshold is None else self.threshold

    def weight(self, square, size):
        k = self.threshold_for(size)
        return 1.0 if square <= k * k else k / math.sqrt(square)

    def cost(self, square, size):
        k = self.threshold_for(size)
        return square if square <= k * k else 2.0 * k * math.sqrt(square) - k * k

    def log_density(self, square, size):
        return -0.5 * self.cost(square, size) - _huber_log_integral(self.threshold_for(size), size)

    def mean_share(self, size):
        k = self.threshold_for(size)
        beyond = math.exp(math.lgamma(0.5 * (size + 1)) - math.lgamma(0.5 * size)) * math.sqrt(2.0) * k / size
        return float(gammainc(0.5 * size + 1.0, 0.5 * k * k)) + beyond * (1.0 - float(gammainc(0.5 * (size + 1), 0.5 * k * k)))

    def __repr__(self) -> str:
        return f"HuberLoss({self.threshold})"


class StudentTLoss(RobustLoss):
    """Errors with Student's t distribution. A very distant group has almost no influence.

    ``degrees_of_freedom`` is small for heavy tails, and the distribution is the normal one if it is infinite. R is the scale matrix of
    the distribution. The covariance of the errors is larger by the factor ν / (ν − 2). There can be more than one best state, and the
    update finds the one near the prediction.
    """

    def __init__(self, degrees_of_freedom: float = 4.0) -> None:
        if not degrees_of_freedom > 0.0:
            raise ValueError("the degrees of freedom must be positive")
        self.degrees_of_freedom = float(degrees_of_freedom)

    def weight(self, square, size):
        return (self.degrees_of_freedom + size) / (self.degrees_of_freedom + square)

    def cost(self, square, size):
        return (self.degrees_of_freedom + size) * math.log1p(square / self.degrees_of_freedom)

    def log_density(self, square, size):
        v = self.degrees_of_freedom
        return math.lgamma(0.5 * (v + size)) - math.lgamma(0.5 * v) - 0.5 * size * math.log(v * math.pi) - 0.5 * self.cost(square, size)

    def __repr__(self) -> str:
        return f"StudentTLoss({self.degrees_of_freedom})"


_HUBER_PROBABILITY = 0.8213747654313257
"""The probability that one normal number is within 1.345 standard deviations."""


@lru_cache(maxsize=256)
def _default_threshold(size: int) -> float:
    from .consistency import chi_squared_quantile

    return math.sqrt(chi_squared_quantile(_HUBER_PROBABILITY, size))


@lru_cache(maxsize=256)
def _huber_log_integral(k: float, size: int) -> float:
    """The logarithm of the integral of exp(-ρ/2) over all residuals in units of their standard deviations."""
    # The part outside of the threshold is an incomplete gamma function.
    terms = [1.0]
    for j in range(1, size):
        terms.append(terms[-1] * k * k / j)
    outside = math.log(2.0) + 0.5 * size * math.log(math.pi) - math.lgamma(0.5 * size) + math.lgamma(size) \
        - 0.5 * k * k - size * math.log(k) + math.log(sum(terms))
    inside = 0.5 * size * math.log(2.0 * math.pi) + math.log(float(gammainc(0.5 * size, 0.5 * k * k)))
    return float(np.logaddexp(inside, outside))


class GroupWhitening:
    """The units of the residuals of each group. The errors of different groups must be independent."""

    def __init__(self, noise: Covariance, groups: np.ndarray | None) -> None:
        n = noise.dimension
        labels = np.zeros(n, dtype=int) if groups is None else np.asarray(groups, dtype=int).reshape(-1)
        if labels.size != n:
            raise ValueError("each measured number needs a group")
        self.rows = [np.flatnonzero(labels == g) for g in np.unique(labels)]
        self.sizes = np.array([r.size for r in self.rows], dtype=int)
        if len(self.rows) > 1:
            p = noise.root @ noise.root.T
            d = np.sqrt(np.diag(p))
            same = labels[:, None] == labels[None, :]
            if np.any(np.abs(p[~same]) > 1e-10 * np.outer(d, d)[~same]):
                raise ValueError("the errors of different groups must be independent")
        try:
            self._factors = [Covariance(noise.root[r]).whitening for r in self.rows]
        except ValueError:
            raise ValueError("a robust loss needs a noise without exact directions") from None

    def squares(self, residual: np.ndarray) -> np.ndarray:
        """The squared distance s of each group."""
        return np.array([float(np.sum((w @ residual[r]) ** 2)) for w, r in zip(self._factors, self.rows)])

    def divide(self, noise: Covariance, weights: np.ndarray) -> Covariance:
        """The noise R/w."""
        factors = np.ones(noise.dimension)
        for r, w in zip(self.rows, weights):
            factors[r] = 1.0 / math.sqrt(w)
        return noise.scale_rows(factors)


def group_labels(count: int, size: int | None) -> np.ndarray | None:
    """The group of each number if every ``size`` numbers in a row belong together."""
    if size is None:
        return None
    if size < 1 or count % size:
        raise ValueError("the size of the groups must divide the number of values")
    return np.arange(count) // size


class RobustSolution:
    """The conditioning with the noise R/w at the weights that agree with the solution."""

    def __init__(self, conditioning, noise, weights, squares, loss, units, is_converged) -> None:
        self.conditioning, self.noise, self.weights, self.loss = conditioning, noise, weights, loss
        self.rows, self.is_converged = units.rows, is_converged
        self.correction = loss.correction(squares, weights, units.sizes)
        """What the loss adds to the logarithm of the likelihood."""


def solve_robust(condition: Callable[[Covariance], Conditioning], innovation: np.ndarray, noise: Covariance, loss: RobustLoss,
                 groups: np.ndarray | None, is_finite: bool, residual: np.ndarray | None = None) -> RobustSolution:
    """Repeats the solution with new weights until they do not change. Each step reduces the cost.

    With a ``residual`` that is already known from later measurements, the weights are the ones that belong to it.
    """
    units = GroupWhitening(noise, groups)
    if residual is not None:
        squares = units.squares(residual)
        weights = loss.weights_of(squares, units.sizes)
        r = units.divide(noise, weights)
        return RobustSolution(condition(r), r, weights, squares, loss, units, True)
    # With unknown directions the innovation says nothing yet, so all groups start with the same weight.
    weights = loss.weights(innovation, units) if is_finite else np.ones(len(units.rows))
    converged = False
    for _ in range(500):
        r = units.divide(noise, weights)
        c = condition(r)
        # The expected error of the measurement, R S⁻¹ e.
        rest = r.root @ (r.root.T @ (c.whitening_matrix.T @ c.whiten(innovation)))
        squares = units.squares(rest)
        new = loss.weights_of(squares, units.sizes)
        change = float(np.max(np.abs(new - weights) / np.maximum(new, weights), initial=0.0))
        if change <= 1e-11:
            converged = True
            break
        weights = new
    return RobustSolution(c, r, weights, squares, loss, units, converged)


__all__ = ["HuberLoss", "RobustLoss", "StudentTLoss"]
