"""Estimation of the noise covariances from the measurements, while a filter runs or from recorded data.

The filter carries the derivatives of its mean and its covariance by the unknown noise. They give the derivative g of the logarithm of the
likelihood and Fisher's information J for each measurement. The running estimate takes the step ``J⁻¹ g`` with the information of all
measurements up to now, which is the recursive method of maximum likelihood. :func:`fit_noise` repeats the filter over recorded data
until the likelihood is the largest one.
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple, Sequence

import numpy as np

from .covariance import Covariance


class NoiseEstimate:
    """A noise covariance that a filter estimates. It takes the place of the covariance in the methods of the filters.

    ``start`` is a first guess: a positive definite matrix, a list of variances or one variance. ``structure`` says what can change:

    * ``"full"``: the whole matrix,
    * ``"diagonal"``: the variance of each coordinate, if the start is a diagonal matrix,
    * ``"scale"``: one factor for the whole matrix,
    * a group of :mod:`nuga.symmetry`: all matrices that commute with it, if the start commutes with it.

    ``confidence`` is the number of samples that the guess is worth. ``memory`` is the number of measurements after which old ones are
    forgotten, for noise that changes slowly. Without it, the noise is constant and all measurements count.

    The errors of n similar objects in one measurement, such as n markers, can share one estimate for a single object.
    """

    def __init__(self, start, structure="full", confidence: float = 1.0, memory: float | None = None) -> None:
        matrix = np.array(start.matrix if isinstance(start, Covariance) else start, dtype=np.float64)
        if matrix.ndim < 2:
            matrix = np.diag(np.atleast_1d(matrix))
        self._set(matrix)
        if not confidence > 0.0:
            raise ValueError("the confidence must be positive")
        if memory is not None and not memory >= 2.0:
            raise ValueError("the memory must have at least two measurements")
        self.memory = memory
        self.is_fixed = False
        """True to use the present value without changing it."""
        self._basis = _basis(structure, matrix)
        self.information = 0.5 * confidence * np.eye(len(self._basis))
        """Fisher's information about the relative changes of the covariance, in the coordinates of the structure."""

    def _set(self, matrix: np.ndarray) -> None:
        n = len(matrix)
        d = np.sqrt(np.maximum(np.diag(matrix), 0.0))
        if matrix.shape != (n, n) or not n or not np.all(d > 0.0):
            raise ValueError("the noise must have a positive definite covariance")
        values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
        if not values[0] > 1e-14 * values[-1]:
            raise ValueError("the noise must have a positive definite covariance")
        # The symmetric root keeps every structure.
        self._root = (vectors * np.sqrt(values)) @ vectors.T

    @property
    def dimension(self) -> int:
        return len(self._root)

    @property
    def parameter_count(self) -> int:
        """The number of independent changes that the structure allows."""
        return len(self._basis)

    @property
    def matrix(self) -> np.ndarray:
        """The present estimate."""
        return self._root @ self._root.T

    @property
    def variance_deviations(self) -> np.ndarray:
        """The standard deviation of the error of each variance on the diagonal of :attr:`matrix`."""
        rows = np.array([np.diag(d) for d in self._directions()]).T
        return np.sqrt(np.maximum(np.sum(rows * np.linalg.solve(self.information, rows.T).T, axis=1), 0.0))

    def through(self, matrix) -> "MappedNoise":
        """The covariance of ``G w`` for a noise w with this covariance, for example the noise of an acceleration that changes a velocity
        and a position. It remembers this estimate."""
        g = np.asarray(matrix, dtype=np.float64)
        if g.ndim != 2 or g.shape[1] != self.dimension:
            raise ValueError("the matrix needs one column for each coordinate of the noise")
        return MappedNoise(self, g)

    def covariance_for(self, dimension: int) -> Covariance:
        """The covariance of independent copies of the noise with ``dimension`` numbers together."""
        d = self.dimension
        if dimension % d:
            raise ValueError(f"expected a covariance of {dimension} coordinates, not of {d}")
        one = Covariance(self._root, None, [(self, np.eye(d))])
        return one if dimension == d else Covariance.join(*[one] * (dimension // d))

    # ------------------------------------------------------------------------------------------------- for the filters

    def _directions(self) -> np.ndarray:
        """The changes of the covariance for the coordinates of the structure."""
        return self._root @ self._basis @ self._root

    def _move(self, step: np.ndarray) -> np.ndarray:
        """Changes the covariance to ``C (1 + X) C``, and returns the matrix T of the new directions in terms of the old ones."""
        x = np.tensordot(step, self._basis, 1)
        old = self._root
        self._set(old @ (np.eye(self.dimension) + x) @ old)
        turn = np.linalg.solve(old, self._root)
        return np.einsum("bij,aij->ab", self._basis, turn @ self._basis @ turn.T)

    def __repr__(self) -> str:
        return f"NoiseEstimate({self.matrix.tolist()})"


class MappedNoise(NamedTuple):
    """The noise ``G w`` for a noise w with an estimated covariance. The filters read the present value when they use it."""

    estimate: NoiseEstimate
    matrix: np.ndarray

    @property
    def dimension(self) -> int:
        return len(self.matrix)

    def covariance_for(self, dimension: int) -> Covariance:
        if dimension != self.dimension:
            raise ValueError(f"expected a covariance of {dimension} coordinates, not of {self.dimension}")
        return Covariance(self.matrix @ self.estimate._root, None, [(self.estimate, self.matrix)])


_GAIN = 2.0
"""The step after k measurements is ``_GAIN / k`` times the one of a single measurement. With 1, a bad start would have an influence for a very
long time. With 2, the final standard deviation is 15 % larger than the smallest possible one."""


def _basis(structure, start: np.ndarray) -> np.ndarray:
    """An orthonormal basis of the symmetric matrices X with which the covariance C (1 + X) C keeps its structure."""
    n = len(start)
    if isinstance(structure, str):
        if structure == "scale":
            return np.eye(n)[None] / math.sqrt(n)
        if structure == "diagonal":
            if np.any(start != np.diag(np.diag(start))):
                raise ValueError("the start of a diagonal noise must be a diagonal matrix")
            return np.array([np.diag(e) for e in np.eye(n)])
        if structure != "full":
            raise ValueError("the structure must be 'full', 'diagonal', 'scale' or a group")
    full = []
    for i in range(n):
        for j in range(i + 1):
            m = np.zeros((n, n))
            m[i, j] = m[j, i] = 1.0 if i == j else math.sqrt(0.5)
            full.append(m)
    full = np.array(full)
    if isinstance(structure, str):
        return full
    from .symmetric import average_covariance

    def average(m):
        # The mean over the group is linear, so it can be found from positive matrices.
        return average_covariance(m + 2.0 * np.eye(n), structure).matrix - 2.0 * np.eye(n)

    if np.max(np.abs(average_covariance(start, structure).matrix - start)) > 1e-9 * np.max(np.abs(start)):
        raise ValueError("the start does not have the symmetry of the group")
    projection = np.array([[float(np.sum(average(a) * b)) for b in full] for a in full])
    values, vectors = np.linalg.eigh(0.5 * (projection + projection.T))
    return np.tensordot(vectors[:, values > 0.5].T, full, 1)


class NoiseLearner:
    """The derivatives of a filter by the noise estimates that it uses, and what they say about the noise."""

    def __init__(self, dimension: int) -> None:
        self.estimates: list[NoiseEstimate] = []
        self.means = np.zeros((0, dimension))
        self.covariances = np.zeros((0, dimension, dimension))
        self.information = np.zeros((0, 0))
        self.count = 0
        """The number of measurements that changed the estimates."""
        self.score = np.zeros(0)
        """The derivative of the logarithm of the likelihood, if the noise is fixed."""
        self.fisher = np.zeros((0, 0))
        """The information of the measurements alone, if the noise is fixed."""

    def slice_of(self, estimate: NoiseEstimate) -> slice:
        start = 0
        for e in self.estimates:
            if e is estimate:
                break
            start += e.parameter_count
        return slice(start, start + estimate.parameter_count)

    def _changes(self, noise: Covariance) -> np.ndarray:
        """The derivatives of a noise covariance by all parameters."""
        for e, _ in noise.sources:
            if not any(e is x for x in self.estimates):
                self.estimates.append(e)
                k, n = e.parameter_count, self.means.shape[1]
                self.means = np.vstack([self.means, np.zeros((k, n))])
                self.covariances = np.concatenate([self.covariances, np.zeros((k, n, n))])
                self.score = np.append(self.score, np.zeros(k))
                self.information, self.fisher = _extend(self.information, e.information), _extend(self.fisher, np.zeros((k, k)))
        n = noise.dimension
        result = np.zeros((len(self.means), n, n))
        for e, m in noise.sources:
            result[self.slice_of(e)] += m @ e._directions() @ m.T
        return result

    # ----------------------------------------------------------------------------------------------- steps of the filter

    def restart(self, dimension: int) -> None:
        """The state gets other coordinates, and its dependence on the noise is forgotten."""
        self.means = np.zeros((len(self.means), dimension))
        self.covariances = np.zeros((len(self.means), dimension, dimension))

    def map(self, matrix: np.ndarray) -> None:
        """A linear change of the coordinates of the state."""
        self.means = self.means @ matrix.T
        self.covariances = matrix @ self.covariances @ matrix.T

    def predict(self, matrix: np.ndarray, noise: Covariance) -> None:
        added = self._changes(noise)
        self.map(matrix)
        self.covariances = self.covariances + added

    def update(self, conditioning, matrix: np.ndarray, noise: Covariance, innovation: np.ndarray, solution=None) -> None:
        """The measurement with the derivative H, and the noise that was used. ``solution`` is the one of a robust update."""
        added = self._changes(noise)
        if not len(self.means):
            return
        h, k, w = matrix, conditioning.gain, conditioning.whitening_matrix
        spread = h @ self.covariances @ h.T + added
        shift = -self.means @ h.T
        y, whitened, moved = w @ innovation, w @ spread @ w.T, shift @ w.T
        trace = np.trace(whitened, axis1=1, axis2=2)
        if solution is not None:
            # Correct errors with weights below 1 would look too small.
            share = np.concatenate([np.full(r.size, solution.loss.mean_share(r.size) - 1.0) for r in solution.rows])
            order = np.concatenate(solution.rows)
            part = np.zeros(noise.dimension)
            part[order] = share
            if np.any(part):
                of_noise = w @ (part[:, None] * (noise.root @ noise.root.T)) @ w.T
                trace = trace + np.einsum("aij,ji->a", w @ added @ w.T, of_noise)
        score = 0.5 * (np.einsum("i,aij,j->a", y, whitened, y) - trace) - moved @ y
        fisher = 0.5 * np.einsum("aij,bij->ab", whitened, whitened) + moved @ moved.T
        # The state after the measurement.
        gain = self.covariances @ h.T @ w.T - k @ spread @ w.T
        rest = np.eye(self.means.shape[1]) - k @ h
        self.means = self.means + gain @ y + shift @ k.T
        self.covariances = rest @ self.covariances @ rest.T + k @ added @ k.T
        self._learn(score, fisher)

    def _learn(self, score, fisher) -> None:
        self.score = self.score + score
        self.fisher = self.fisher + fisher
        free = np.concatenate([np.full(e.parameter_count, not e.is_fixed) for e in self.estimates])
        if not np.any(free) or not np.any(fisher):
            return
        self.count += 1
        # The first information comes from a bad noise, so its influence decays.
        first = 1.0 - (_GAIN - 1.0) / max(self.count, 2.0 * _GAIN)
        keep = np.concatenate([np.full(e.parameter_count, math.sqrt(first if e.memory is None else min(first, 1.0 - 1.0 / e.memory)))
                               for e in self.estimates])
        self.information = keep[:, None] * self.information * keep + fisher
        step = np.zeros(len(free))
        step[free] = np.linalg.solve(self.information[np.ix_(free, free)], score[free])
        self.move(step)

    def move(self, step: np.ndarray) -> None:
        """Changes all estimates. One step at most doubles or halves each variance."""
        turn = np.eye(len(step))
        spread = np.linalg.inv(self.information)
        for e in self.estimates:
            if not e.is_fixed:
                part = self.slice_of(e)
                values = np.linalg.eigvalsh(np.tensordot(step[part], e._basis, 1))
                turn[part, part] = e._move(step[part] / max(1.0, values[-1], -2.0 * values[0]))
                e.information = np.linalg.inv(spread[part, part])
        self.means = turn @ self.means
        self.covariances = np.tensordot(turn, self.covariances, 1)


def _extend(matrix: np.ndarray, block: np.ndarray) -> np.ndarray:
    n, k = len(matrix), len(block)
    result = np.zeros((n + k, n + k))
    result[:n, :n], result[n:, n:] = matrix, block
    return result


class NoiseFit(NamedTuple):
    """The result of :func:`fit_noise`."""

    log_likelihood: float
    """The largest logarithm of the likelihood."""
    filter: object
    """The filter with the final noise after all measurements, for example for :meth:`KalmanFilter.smooth`."""
    iterations: int
    is_converged: bool


def fit_noise(run: Callable, estimates: Sequence[NoiseEstimate], max_iterations: int = 50, tolerance: float = 1e-6) -> NoiseFit:
    """Finds the noise with the largest likelihood for recorded data.

    ``run()`` makes a filter, gives it all the data, and returns it. The filter must use the ``estimates``, which hold the result at the
    end. Their ``information`` is then the one of the data, and ``variance_deviations`` tells how well the data determine each variance.

    For a linear filter, the derivatives are exact. For a nonlinear one, they leave out the change of the linearisation, so the result
    can differ from the largest likelihood by a small part of its standard deviation. ``tolerance`` is the size of the last step in
    standard deviations.
    """
    estimates = list(estimates)
    before = [e.is_fixed for e in estimates]
    try:
        for e in estimates:
            e.is_fixed = True
        now = run()
        iterations, converged = 0, False
        while True:
            learner = _learner_of(now)
            missing = [e for e in estimates if not any(e is x for x in learner.estimates)]
            if missing:
                raise ValueError("the filter does not use all of the estimates")
            rows = np.concatenate([np.arange(learner.score.size)[learner.slice_of(e)] for e in estimates])
            fisher, score = learner.fisher[np.ix_(rows, rows)], learner.score[rows]
            # Directions that the data say almost nothing about get a small extra information.
            fisher = fisher + 1e-9 * max(float(np.trace(fisher)), 1e-300) * np.eye(len(rows))
            step = np.linalg.solve(fisher, score)
            expected = float(step @ score)
            start = 0
            parts = []
            for e in estimates:
                parts.append(slice(start, start + e.parameter_count))
                e.information = fisher[parts[-1], parts[-1]].copy()
                start += e.parameter_count
            if not expected > tolerance * tolerance:
                converged = True
                break
            if iterations == max_iterations:
                break
            size = 1.0
            for e, part in zip(estimates, parts):
                values = np.linalg.eigvalsh(np.tensordot(step[part], e._basis, 1))
                size = max(size, values[-1] / 3.0, -values[0] / 0.75)
            factor, roots, trial = 1.0 / size, [e._root for e in estimates], None
            while factor > 1e-4 / size:
                for e, part, root in zip(estimates, parts, roots):
                    e._root = root
                    e._move(factor * step[part])
                trial = run()
                if trial.log_likelihood >= now.log_likelihood - 1e-12 * abs(now.log_likelihood):
                    break
                trial = None
                factor *= 0.5
            if trial is None:
                for e, root in zip(estimates, roots):
                    e._root = root
                converged = expected < 1e-4
                break
            gain = trial.log_likelihood - now.log_likelihood
            now = trial
            iterations += 1
            # If a variance goes to zero, the steps do not become small, but the likelihood reaches its limit.
            if gain <= 1e-9 * max(1.0, abs(now.log_likelihood)):
                converged = True
                break
        # The marginal information of each estimate, given that the others are uncertain too.
        inverse = np.linalg.inv(fisher)
        for e, part in zip(estimates, parts):
            e.information = np.linalg.inv(inverse[part, part])
        return NoiseFit(now.log_likelihood, now, iterations, converged)
    finally:
        for e, fixed in zip(estimates, before):
            e.is_fixed = fixed


def _learner_of(filter) -> NoiseLearner:
    learner = getattr(filter, "noise_learner", None)
    if learner is None:
        raise ValueError("the filter does not use all of the estimates")
    return learner


__all__ = ["MappedNoise", "NoiseEstimate", "NoiseFit", "fit_noise"]
