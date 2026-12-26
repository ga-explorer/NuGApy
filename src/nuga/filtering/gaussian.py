"""Uncertain vectors, versors and subspaces."""

from __future__ import annotations

import math
from typing import Callable, NamedTuple

import numpy as np

from .covariance import Conditioning, Covariance, compress
from .states import ErrorSide, StateSpace, VectorStates, VersorStates, read_numbers


class Gaussian:
    """A state together with the covariance of its small changes.

    The state is ``states.move(mean, δ)`` with a normal distribution of the coordinates δ. The covariance is a
    :class:`Covariance`, a matrix, a list of variances or one variance. The operations keep the terms of first order in δ.
    """

    __slots__ = ("states", "mean", "covariance")

    def __init__(self, states: StateSpace, mean, covariance=None) -> None:
        self.states = states
        self.mean = states.check(mean)
        self.covariance = Covariance.of(covariance, states.dimension)

    @classmethod
    def vector(cls, mean, covariance=None) -> "Gaussian":
        """An uncertain vector."""
        mean = np.array(mean, dtype=np.float64).reshape(-1)
        return cls(VectorStates(mean.size), mean, covariance)

    @property
    def dimension(self) -> int:
        return self.states.dimension

    # --------------------------------------------------------------------------------------------------- distances

    def normalized_error_squared(self, state) -> float:
        """``δᵀ P⁻¹ δ`` for the change δ from the mean to a state. For a correct covariance and the true state it is a sample
        of the χ² distribution with :attr:`dimension` degrees of freedom."""
        return self.covariance.normalized_square(self.states.difference(self.mean, self.states.check(state)))

    def distance(self, state) -> float:
        """The distance of a state from the mean in standard deviations."""
        return math.sqrt(self.normalized_error_squared(state))

    def log_density(self, state) -> float:
        """The logarithm of the density of the coordinates δ of a state."""
        n = self.dimension
        c = Conditioning(self.covariance, np.eye(n), Covariance.zero(n))
        d = self.states.difference(self.mean, self.states.check(state))
        return c.log_likelihood(c.whiten(d, np.abs(d)))

    # --------------------------------------------------------------------------------------------------------- maps

    def map(self, function: Callable, to: StateSpace | None = None, noise=None) -> "Gaussian":
        """The image under a function, which gets the mean as a tangent and returns numbers, vectors or a state of ``to``.

        ``noise`` is the covariance of an independent error of the result.
        """
        value, f = self._derivative(function, to)
        to = to or VectorStates(np.size(value))
        return Gaussian(to, value, self.covariance.map(f).plus(Covariance.of(noise, to.dimension)))

    def _derivative(self, function: Callable, to: StateSpace | None) -> tuple[object, np.ndarray]:
        y = function(self.states.with_rates(self.mean, np.eye(self.dimension)))
        value, rates = read_numbers(y) if to is None else to.read_rates(y)
        if rates is None:
            rates = np.zeros((np.size(value) if to is None else to.dimension, self.dimension))
        return value, rates

    def moved(self, change) -> "Gaussian":
        """The mean after a change. The covariance goes along with the exact derivative of the move."""
        d = np.asarray(change, dtype=np.float64)
        return Gaussian(self.states, self.states.move(self.mean, d),
                        self.covariance.map(self.states.move_derivative(self.mean, d)))

    # ------------------------------------------------------------------------------------------------------ versors

    def _versors(self) -> VersorStates:
        if not isinstance(self.states, VersorStates):
            raise ValueError("this operation needs an uncertain versor")
        return self.states

    def with_side(self, side: ErrorSide | str) -> "Gaussian":
        """The same uncertain versor with its error on the other side. The conversion is exact."""
        s, side = self._versors(), ErrorSide(side)
        if s.side is side:
            return self
        x = self.mean if side is ErrorSide.WORLD else self.mean.get_inverse()
        return Gaussian(s.with_side(side), self.mean, self.covariance.map(s.adjoint(x)))

    def compose(self, first: "Gaussian") -> "Gaussian":
        """The product ``X₁ X₂`` of two independent uncertain versors, which applies ``first`` = X₂ first."""
        s = self._versors()
        a, b = self.with_side(s.side), first.with_side(s.side)
        if s.side is ErrorSide.BODY:
            p = a.covariance.map(s.adjoint(b.mean.get_inverse())).plus(b.covariance)
        else:
            p = a.covariance.plus(b.covariance.map(s.adjoint(a.mean)))
        return Gaussian(s, a.mean.compose(b.mean), p)

    def inverse(self) -> "Gaussian":
        """The inverse of an uncertain versor, with the error on the same side."""
        s = self._versors()
        x = self.mean if s.side is ErrorSide.BODY else self.mean.get_inverse()
        return Gaussian(s, self.mean.get_inverse(), self.covariance.map(s.adjoint(x)))

    # ------------------------------------------------------------------------------------------- fusion and samples

    def fuse(self, other: "Gaussian") -> "Gaussian":
        """The combination of two independent estimates of the same state."""
        from .filters import KalmanFilter, StateMeasurement

        f = KalmanFilter(self, keep_history=False)
        f.update(StateMeasurement(lambda x: x, other))
        return f.estimate

    def sample(self, random: np.random.Generator, count: int | None = None):
        """A random state, or a list of them."""
        if not self.covariance.is_finite:
            raise ValueError("a state with unknown directions has no samples")
        s = self.covariance.root
        draws = [self.states.move(self.mean, s @ random.standard_normal(s.shape[1])) for _ in range(count or 1)]
        return draws[0] if count is None else draws

    # --------------------------------------------------------------------------------------------------- unscented

    def sigma_points(self, center_weight: float = 0.0) -> tuple[list, np.ndarray, np.ndarray]:
        """States that have the mean and the covariance of this distribution, their weights, and their coordinates (columns).

        The points are ``±√(n / (1 - w₀))`` standard deviations away from the mean, which has the weight w₀. All weights are
        positive or zero, so each covariance that is computed from the points has a square root.
        """
        if not self.covariance.is_finite:
            raise ValueError("a state with unknown directions has no sigma points")
        if not 0.0 <= center_weight < 1.0:
            raise ValueError("the weight of the centre must be at least 0 and less than 1")
        s = compress(self.covariance.root)
        k = s.shape[1]
        if k == 0:
            return [self.mean], np.ones(1), np.zeros((self.dimension, 1))
        steps = s * math.sqrt(k / (1.0 - center_weight))
        changes = np.hstack([steps, -steps])
        weights = np.full(2 * k, 0.5 * (1.0 - center_weight) / k)
        if center_weight > 0.0:
            changes = np.hstack([np.zeros((self.dimension, 1)), changes])
            weights = np.append(center_weight, weights)
        return [self.states.move(self.mean, d) for d in changes.T], weights, changes

    def map_unscented(self, function: Callable, to: StateSpace | None = None, noise=None,
                      center_weight: float = 0.0) -> "Gaussian":
        """The image under a function of plain states, from sigma points. The function needs no derivative."""
        points, weights, _ = self.sigma_points(center_weight)
        images = [function(x) for x in points]
        if to is None:
            images = [read_numbers(y)[0] for y in images]
            to = VectorStates(images[0].size)
        mean, deviations = weighted_mean(to, images, weights)
        return Gaussian(to, mean, Covariance(compress(deviations)).plus(Covariance.of(noise, to.dimension)))

    # -------------------------------------------------------------------------------------------------- quadrature

    def quadrature_points(self, order: int = 5) -> tuple[list, np.ndarray, np.ndarray]:
        """The points of Gauss's rule with ``order`` points in each direction, their weights, and their coordinates (columns).

        Means of polynomials in the coordinates are exact up to the degree ``2 order − 1``. The number of points is ``order``
        to the power of the dimension, so the rule is for a few dimensions. Order 2 is similar to :meth:`sigma_points`.

        The root of the covariance is symmetric. If the covariance has a symmetry that changes the order and the signs of the
        coordinates, such as the multiplication of complex numbers by i, then the points have it too.
        """
        if not self.covariance.is_finite:
            raise ValueError("a state with unknown directions has no quadrature points")
        n = self.dimension
        u, s, _ = np.linalg.svd(self.covariance.root) if self.covariance.root.size else (np.eye(n), np.zeros(0), None)
        k = int(np.sum(s > 1e-14 * np.max(s, initial=0.0)))
        if order < 1 or order ** k > 1_000_000:
            raise ValueError("the order must be positive, and the rule can have a million points at most")
        root = (u * s[:n]) @ u.T if k == n else u[:, :k] * s[:k]
        x, w = np.polynomial.hermite_e.hermegauss(order)
        grid = np.array(np.meshgrid(*[x] * k, indexing="ij")).reshape(k, -1) if k else np.zeros((0, 1))
        weights = np.ones(1)
        for _ in range(k):
            weights = np.outer(weights, w / np.sum(w)).reshape(-1)
        changes = root @ grid
        return [self.states.move(self.mean, d) for d in changes.T], weights, changes

    def map_quadrature(self, function: Callable, to: StateSpace | None = None, noise=None, order: int = 5) -> "Gaussian":
        """The image under a function of plain states, from :meth:`quadrature_points`."""
        part = self.best_linear_part(function, to, order)
        return Gaussian(part.states, part.mean, part.covariance.plus(Covariance.of(noise, part.states.dimension)))

    def best_linear_part(self, function: Callable, to: StateSpace | None = None, order: int = 5) -> "LinearPart":
        """The linear function of the coordinates that is nearest to a function in the mean square.

        For a memoryless amplifier with a Gaussian input, the matrix is Bussgang's gain, and the rest is the distortion. If the
        function commutes with the phase of complex numbers and the input has no preferred phase, the matrix does so exactly.
        """
        points, weights, changes = self.quadrature_points(order)
        images = [function(x) for x in points]
        if to is None:
            images = [read_numbers(y)[0] for y in images]
            to = VectorStates(images[0].size)
        mean, deviations = weighted_mean(to, images, weights)
        inputs = changes * np.sqrt(weights)
        u, s, vt = np.linalg.svd(inputs, full_matrices=False)
        k = int(np.sum(s > 1e-13 * np.max(s, initial=0.0)))
        gain = (deviations @ vt[:k].T / s[:k]) @ u[:, :k].T
        # The part of the values that is orthogonal to all linear functions.
        rest = deviations - (deviations @ vt[:k].T) @ vt[:k]
        return LinearPart(to, mean, gain, Covariance(compress(rest)), Covariance(compress(deviations)))

    def __repr__(self) -> str:
        return f"Gaussian({self.mean!r}, deviations={self.covariance.deviations})"


class LinearPart(NamedTuple):
    """A function of an uncertain state as ``move(mean, G δ + e)``, where e is not correlated with the coordinates δ."""

    states: StateSpace
    """The states of the values."""
    mean: object
    """The mean of the values."""
    gain: np.ndarray
    """The matrix G."""
    distortion: Covariance
    """The covariance of e."""
    covariance: Covariance
    """The covariance of the values, ``G P Gᵀ`` plus the one of e."""

    @property
    def linear_share(self) -> float:
        """The part of the total variance that the linear function explains, between 0 and 1."""
        total = float(np.trace(self.covariance.matrix))
        return 1.0 - float(np.trace(self.distortion.matrix)) / total if total > 0.0 else 1.0


def weighted_mean(states: StateSpace, points: list, weights: np.ndarray) -> tuple[object, np.ndarray]:
    """The mean of states, and a root of their covariance with one column for each state."""
    mean = points[int(np.argmax(weights))]
    for _ in range(50):
        changes = np.stack([states.difference(mean, y) for y in points], axis=1)
        step = changes @ weights
        size = float(np.max(np.abs(changes), initial=0.0))
        if float(np.max(np.abs(step), initial=0.0)) <= 1e-13 * size:
            break
        mean = states.move(mean, step)
        if isinstance(states, VectorStates):
            changes = changes - step[:, None]
            break
    return mean, changes * np.sqrt(weights)


__all__ = ["Gaussian", "LinearPart"]
