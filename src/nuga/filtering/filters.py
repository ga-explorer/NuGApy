"""The Kalman filter and the smoother for every kind of state."""

from __future__ import annotations

import enum
from typing import Callable, NamedTuple

import numpy as np
import scipy.linalg as sla

from .covariance import Conditioning, Covariance, compress
from .gaussian import Gaussian, weighted_mean
from .linear import LinearKalmanFilter, UpdateResult, check_choice, condition, is_outlier, learner_for, smooth_backward
from .noise_estimation import NoiseLearner
from .robust import GroupWhitening, RobustLoss, RobustSolution, group_labels
from .states import ErrorSide, NumbersWithRates, StateSpace, VectorStates, VersorStates, read_numbers


class UpdateMode(enum.Enum):
    """How a measurement changes the estimate."""

    ITERATED = "iterated"
    """The measurement is linearised at the new estimate, so the estimate is the most probable state."""
    SINGLE_STEP = "single step"
    """The measurement is linearised once, at the prediction."""
    INVARIANT = "invariant"
    """The invariant extended Kalman filter. The measurement is linearised once, with the versor error on the side where the
    derivative does not depend on the estimate, and the coordinates of the covariance stay as they are. If they were moved, the
    side would make no difference, and the result would be the one of ``SINGLE_STEP``."""
    UNSCENTED = "unscented"
    """The function is evaluated at sample points. It needs no derivative."""
    QUADRATURE = "quadrature"
    """The function is evaluated at the points of Gauss's rule. This is more accurate for functions that are far from linear, but
    the number of points grows exponentially with the dimension of the state."""


class StateMeasurement:
    """A measured value of a function of the state.

    ``function`` gets the state as a tangent and returns numbers, vectors, a versor or a blade. For the unscented update it
    gets plain states. ``measured`` is the measured :class:`Gaussian`. If it is a versor or a blade, the curvature of the
    space of the measurement is included, because the derivative of the difference is exact.

    ``invariant_side`` is the side of the versor error for which the measurement has a derivative that does not depend on
    the estimate, if there is one.

    ``needs_rates`` says that the numbers belong to a basis that can jump from one state to the next. Such a measurement has
    no unscented update.

    ``groups`` has a number for each measured number. Those with the same one belong together, such as the coordinates of one point,
    and a robust loss gives them a common weight. Without it, all numbers belong together.
    """

    needs_rates = False

    def __init__(self, function: Callable, measured: Gaussian, invariant_side: ErrorSide | None = None, groups=None) -> None:
        self.function = function
        self.measured = measured
        self.invariant_side = invariant_side
        self.groups = groups

    @classmethod
    def vector(cls, function: Callable, value, noise, invariant_side: ErrorSide | None = None,
               group_size: int | None = None) -> "StateMeasurement":
        """Measured numbers. The values that are NaN are missing. Every ``group_size`` numbers in a row belong to one object."""
        z = np.array(value, dtype=np.float64).reshape(-1)
        r = Covariance.of(noise, z.size)
        groups = group_labels(z.size, group_size)
        present = ~np.isnan(z)
        if np.all(present):
            return cls(function, Gaussian.vector(z, r), invariant_side, groups)

        def only_present(x):
            v, rates = read_numbers(function(x))
            return v[present] if rates is None else NumbersWithRates(v[present], rates[present])

        return cls(only_present, Gaussian.vector(z[present], r.select(present)), invariant_side, None if groups is None else groups[present])

    def residual(self, x) -> np.ndarray:
        """The measured value minus the predicted value, in the coordinates of the measured value."""
        s = self.measured.states
        y = self.function(x)
        return -s.difference(self.measured.mean, s.read_rates(y)[0])

    def linearize(self, states: StateSpace, x) -> tuple[np.ndarray, np.ndarray]:
        """The residual and the derivative of the prediction by the coordinates of the state."""
        s = self.measured.states
        y, rates = s.read_rates(self.function(states.with_rates(x, np.eye(states.dimension))))
        d = s.difference(self.measured.mean, y)
        if rates is None:
            rates = np.zeros((s.dimension, states.dimension))
        if not isinstance(s, VectorStates):
            rates = np.linalg.solve(s.move_derivative_at(self.measured.mean, d, y), rates)
        return -d, rates


class _Step(NamedTuple):
    """One step in time: ``evaluate(x)`` returns the next state, the derivative F, and the noise there."""

    evaluate: Callable
    before: Gaussian
    after: Gaussian
    cross: np.ndarray | None  # for an unscented step, a common root (before, after) of the two states


class KalmanFilter:
    """The Kalman filter for the states of a :class:`~nuga.filtering.states.StateSpace`.

    ``start`` is the uncertain first state. ``mode`` is the default :class:`UpdateMode`. ``gate`` is the default probability
    of the outlier test, such as 0.999, or None for no test. ``loss`` is the default :class:`~nuga.filtering.robust.RobustLoss`, which
    lowers the influence of wrong measurements, or None for normal errors.

    A noise can be a :class:`~nuga.filtering.noise_estimation.NoiseEstimate`, which the filter then improves with each measurement.
    """

    def __init__(self, start: Gaussian, mode: UpdateMode | str = UpdateMode.ITERATED, gate: float | None = None,
                 keep_history: bool = True, loss: RobustLoss | None = None) -> None:
        check_choice(gate, loss)
        self.mode = UpdateMode(mode)
        self.quadrature_order = 5
        """The number of points in each direction for ``UpdateMode.QUADRATURE``."""
        self.gate = gate
        self.loss = loss
        self.log_likelihood = 0.0
        self.noise_learner: NoiseLearner | None = None
        """What the measurements say about the noises that are a ``NoiseEstimate``."""
        self._steps: list[_Step] | None = [] if keep_history else None
        self._restart(start)

    def _restart(self, start: Gaussian) -> None:
        """Begins a new history."""
        self.estimate = self._start = start
        self._steps = None if self._steps is None else []
        self._measurements: list[list[tuple[StateMeasurement, RobustLoss | None]]] = [[]]
        self._has_plain_functions = False
        if self.noise_learner is not None:
            self.noise_learner.restart(start.dimension)

    @property
    def states(self) -> StateSpace:
        return self.estimate.states

    @property
    def mean(self):
        return self.estimate.mean

    @property
    def covariance(self) -> Covariance:
        return self.estimate.covariance

    # -------------------------------------------------------------------------------------------------- prediction

    def predict(self, function: Callable, noise=None, unscented: bool = False, quadrature_order: int | None = None) -> None:
        """One step in time. ``function`` gets the state as a tangent and returns the next state.

        ``noise`` is the covariance of the coordinates of the next state, or a function that returns it for a state. With
        ``unscented`` or a ``quadrature_order`` the function gets plain states, at sigma points or at the points of Gauss's rule.
        """
        s = self.states
        if not callable(noise):
            noise = Covariance.of(noise, s.dimension)

        def noise_at(x) -> Covariance:
            return Covariance.of(noise(x) if callable(noise) else noise, s.dimension)

        def evaluate(x):
            y, f = s.read_rates(function(s.with_rates(x, np.eye(s.dimension))))
            return y, np.zeros((s.dimension,) * 2) if f is None else f, noise_at(x)

        if unscented or quadrature_order is not None:
            points, weights, changes = (self.estimate.sigma_points() if quadrature_order is None
                                        else self.estimate.quadrature_points(quadrature_order))
            mean, deviations = weighted_mean(s, [s.read_rates(function(x))[0] for x in points], weights)
            q = noise_at(self.mean)
            after = Gaussian(s, mean, Covariance(compress(deviations)).plus(q.fixed))
            inputs = changes * np.sqrt(weights)
            self._learn_step(lambda: deviations @ np.linalg.pinv(inputs), q)
            self._advance(_Step(None, self.estimate, after, (inputs, deviations, q.fixed)))
        else:
            self.predict_with(evaluate)

    def predict_with(self, evaluate: Callable) -> None:
        """One step in time with a derivative in closed form.

        ``evaluate(x)`` returns the next state, the matrix of the change of the next state for a change of x, and the
        :class:`Covariance` of the noise in the coordinates of the next state.
        """
        y, f, q = evaluate(self.mean)
        self._learn_step(lambda: f, q)
        self._advance(_Step(evaluate, self.estimate, Gaussian(self.states, y, self.covariance.map(f).plus(q.fixed)), None))

    def _learn_step(self, matrix: Callable, noise: Covariance) -> None:
        self.noise_learner = learner_for(self.noise_learner, noise, self.states.dimension)
        if self.noise_learner is not None:
            self.noise_learner.predict(matrix(), noise)

    def _advance(self, step: _Step) -> None:
        self.estimate = step.after
        if self._steps is not None:
            self._steps.append(step)
            self._measurements.append([])

    # ------------------------------------------------------------------------------------------------------ update

    def update(self, measurement: StateMeasurement, mode: UpdateMode | str | None = None,
               gate: float | None = None, loss: RobustLoss | None = None) -> UpdateResult:
        """Uses a measurement. A ``gate`` or a ``loss`` replaces the default ones of the filter."""
        check_choice(gate, loss)
        mode = self.mode if mode is None else UpdateMode(mode)
        if gate is None and loss is None:
            gate, loss = self.gate, self.loss
        estimate, result, learn = _update(self.estimate, measurement, mode, self.quadrature_order, loss)
        if is_outlier(result, gate):
            return result._replace(is_accepted=False)
        self.noise_learner = learner_for(self.noise_learner, measurement.measured.covariance, self.states.dimension)
        if self.noise_learner is not None:
            learn(self.noise_learner)
        self.estimate = estimate
        self.log_likelihood += result.log_likelihood
        if self._steps is not None:
            self._measurements[-1].append((measurement, loss))
            if mode in (UpdateMode.UNSCENTED, UpdateMode.QUADRATURE):
                self._has_plain_functions = True
        return result

    # ------------------------------------------------------------------------------------------------------ smoother

    def smooth(self, max_iterations: int = 50, tolerance: float = 1e-9) -> list[Gaussian]:
        """The estimates at the start and after each step in time, given all measurements up to now.

        A backward pass over the filter comes first. Then all steps and measurements are linearised again at the new path,
        until the path is the most probable one. ``max_iterations=0`` keeps the result of the backward pass.
        """
        if self._steps is None:
            raise ValueError("the filter was made without a history")
        s = self.states
        path = self._backward()
        if self._has_plain_functions or any(step.evaluate is None for step in self._steps):
            return path
        states = [g.mean for g in path]
        problem = _Problem(s, self._start, self._steps, self._measurements)
        for _ in range(max_iterations):
            cost = problem.weigh(states)
            changes = problem.solve(states)
            size = max(float(np.linalg.norm(d / _positive(g.covariance.root))) for d, g in changes)
            factor = 1.0
            while True:
                try:
                    trial = [s.move(x, factor * d) for x, (d, _) in zip(states, changes)]
                    trial_cost = problem.cost(trial)
                except (ValueError, RuntimeError, ArithmeticError):
                    trial_cost = np.inf
                if trial_cost <= cost * (1.0 + 1e-12) + 1e-12 or factor < 1e-6:
                    break
                factor *= 0.5
            path = [Gaussian(s, x, g.covariance).moved(factor * d) for x, (d, g) in zip(states, changes)]
            states = [g.mean for g in path]
            if factor * size <= tolerance:
                break
        return path

    def _backward(self) -> list[Gaussian]:
        s = self.states
        result = [self.estimate]
        filtered = [step.before for step in self._steps] + [self.estimate]
        for step, now in zip(reversed(self._steps), reversed(filtered[:-1])):
            later = result[-1]
            d = s.difference(step.after.mean, later.mean)
            back = later.covariance.map(np.linalg.inv(s.move_derivative_at(step.after.mean, d, later.mean)))
            if step.cross is None:
                _, f, q = step.evaluate(now.mean)
                c = Conditioning(now.covariance, f, q)
            else:
                here, there, q = step.cross
                c = Conditioning(Covariance(here), np.zeros((s.dimension,) * 2), q, there)
            k = c.gain
            result.append(Gaussian(s, now.mean, back.map(k).plus(c.posterior)).moved(k @ d))
        return result[::-1]


def _positive(root: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(root, axis=1)
    return np.where(d > 0.0, d, 1.0)


class _Problem:
    """All steps and measurements of a filter as one least-squares problem."""

    def __init__(self, states: StateSpace, start: Gaussian, steps, measurements) -> None:
        self.states, self.start, self.steps, self.measurements = states, start, steps, measurements
        self._factors: list | None = None

    def _terms(self, path):
        """The residuals with their covariances, losses and groups."""
        s = self.states
        yield s.difference(self.start.mean, path[0]), self.start.covariance, None, None
        for x, y, step in zip(path[:-1], path[1:], self.steps):
            image, _, q = step.evaluate(x)
            yield s.difference(image, y), q, None, None
        for x, group in zip(path, self.measurements):
            for m, loss in group:
                yield m.residual(x), m.measured.covariance, loss if m.measured.dimension else None, m.groups

    def weigh(self, path) -> float:
        """Sets the weights of the residuals, and returns the cost of the path. The noise of a step can depend on the state, so each
        linearisation needs its own weights. An exact condition gets a small deviation."""
        terms = list(self._terms(path))
        self._factors = [_floored_factor(p, 1e-6 * _positive(p.root)) if loss is None else GroupWhitening(p, groups)
                         for _, p, loss, groups in terms]
        return self._total(terms)

    def cost(self, path) -> float:
        """The sum of the squared residuals in standard deviations, with the present weights."""
        return self._total(self._terms(path))

    def _total(self, terms) -> float:
        return sum(float(np.sum((w @ r) ** 2)) if loss is None else loss.total(w.squares(r), w.sizes)
                   for (r, _, loss, _), w in zip(terms, self._factors))

    def solve(self, path) -> list[tuple[np.ndarray, Gaussian]]:
        """The change of each state in the problem that is linearised at the path, and its covariance there."""
        s = self.states
        d = s.difference(self.start.mean, path[0])
        j = s.move_derivative_at(self.start.mean, d, path[0])
        f = LinearKalmanFilter(-j @ d, self.start.covariance.map(j))
        for k, x in enumerate(path):
            for m, loss in self.measurements[k]:
                r, h = m.linearize(s, x)
                noise = m.measured.covariance.fixed
                if loss is not None and r.size:
                    units = GroupWhitening(noise, m.groups)
                    noise = units.divide(noise, loss.weights(r, units))
                f.update(r, h, noise)
            if k < len(self.steps):
                image, matrix, q = self.steps[k].evaluate(x)
                d = s.difference(image, path[k + 1])
                j = s.move_derivative_at(image, d, path[k + 1])
                f.predict(-j @ s.start_derivative(image, d) @ matrix, q.fixed.map(j), -j @ d)
        return [(g.mean, g) for g in f.smooth()]


def _floored_factor(p: Covariance, floor: np.ndarray) -> np.ndarray:
    """A matrix W with ``Wᵀ W = (P + diag(floor²))⁻¹``, without the unknown directions."""
    root = compress(np.hstack([p.root, np.diag(floor)]))
    w = sla.solve_triangular(root, np.eye(root.shape[0]), lower=True)
    if not p.is_finite:
        q, _ = np.linalg.qr(w @ p.unknown)
        w = w - q @ (q.T @ w)
    return w


# ------------------------------------------------------------------------------------------------------------- updates


def _update(prior: Gaussian, m: StateMeasurement, mode: UpdateMode, order: int,
            loss: RobustLoss | None) -> tuple[Gaussian, UpdateResult, Callable]:
    """The new estimate, the result, and a function that tells a :class:`NoiseLearner` about the update."""
    if mode is UpdateMode.UNSCENTED:
        return _update_with_points(prior, m, *prior.sigma_points(), loss)
    if mode is UpdateMode.QUADRATURE:
        return _update_with_points(prior, m, *prior.quadrature_points(order), loss)
    if mode is UpdateMode.INVARIANT:
        if m.invariant_side is None or not isinstance(prior.states, VersorStates):
            raise ValueError("this measurement or this state has no invariant update")
        s = prior.states
        if s.side is m.invariant_side:
            return _update_once(prior, m, loss, False)
        g, result, learn = _update_once(prior.with_side(m.invariant_side), m, loss, False)
        there, back = (x if s.side is ErrorSide.BODY else x.get_inverse() for x in (prior.mean, g.mean.get_inverse()))

        def learn_on_side(learner: NoiseLearner) -> None:
            learner.map(s.adjoint(there))
            learn(learner)
            learner.map(s.adjoint(back))

        return g.with_side(s.side), result, learn_on_side
    if mode is UpdateMode.SINGLE_STEP or isinstance(prior.states, VectorStates) and m.measured.dimension == 0:
        return _update_once(prior, m, loss)
    return _update_iterated(prior, m, loss)


def _update_once(prior: Gaussian, m: StateMeasurement, loss: RobustLoss | None,
                 moves_covariance: bool = True) -> tuple[Gaussian, UpdateResult, Callable]:
    s, x = prior.states, prior.mean
    r, h = m.linearize(s, x)
    c, noise, result, solution = condition(lambda q: Conditioning(prior.covariance, h, q), r, m.measured.covariance, loss, m.groups,
                                           prior.covariance.is_finite)
    change = c.shift(r, result.normalized_innovation)

    def learn(learner: NoiseLearner) -> None:
        learner.update(c, h, noise, r, solution)
        if moves_covariance:
            learner.map(s.move_derivative(x, change))

    if moves_covariance:
        return Gaussian(s, x, c.posterior).moved(change), result, learn
    return Gaussian(s, s.move(x, change), c.posterior), result, learn


def _update_iterated(prior: Gaussian, m: StateMeasurement, loss: RobustLoss | None) -> tuple[Gaussian, UpdateResult, Callable]:
    """Gauss-Newton steps from the prediction. A step that does not reduce the sum of the squares is halved."""
    s, x, p, noise = prior.states, prior.mean, prior.covariance, m.measured.covariance
    loss = loss if m.measured.dimension else None
    r, h = start = m.linearize(s, x)
    units = _positive(np.hstack([p.root, p.unknown]))
    size = _positive(np.hstack([h @ p.root, h @ p.unknown, noise.root]))
    # Exact parts get a small deviation in the sum of the squares. The steps use the true noise.
    softened = noise.plus(Covariance.from_deviations(1e-6 * size))
    weights = _floored_factor(p, 1e-12 * units), _floored_factor(noise, 1e-6 * size)
    groups = None if loss is None else GroupWhitening(noise, m.groups)

    def get_cost(change, residual) -> float:
        fit = np.sum((weights[1] @ residual) ** 2) if loss is None else loss.total(groups.squares(residual), groups.sizes)
        return float(np.sum((weights[0] @ change) ** 2) + fit)

    change, is_converged = np.zeros(s.dimension), False
    cost, history = get_cost(change, r), []
    influence = None
    for k in range(100 if loss is None else 500):
        used = noise
        if loss is not None:
            # With unknown directions the first residual says nothing yet, so all groups start with the same weight.
            influence = loss.weights(r, groups) if k or p.is_finite else np.ones(len(groups.rows))
            used = groups.divide(noise, influence)
        c = Conditioning(p, h, used)
        e = r + h @ change
        rounding = np.abs(r) + np.abs(h) @ np.abs(change)
        contradiction = None
        try:
            y = c.whiten(e, rounding)
        except ValueError as error:
            # Exact conditions can contradict each other in the linear problem and agree at the solution.
            contradiction = error
            c = Conditioning(p, h, softened)
            y = c.whiten(e, rounding)
        way = c.shift(e, y) - change
        length = float(np.linalg.norm(way / units))
        if length <= 1e-9:
            if contradiction is not None:
                raise contradiction
            change, is_converged = change + way, True
            break
        history.append((change / units, way / units))
        # Large residuals make the steps converge slowly or not at all. Then the last steps give a better one.
        steps = [0.5 ** k * way for k in range(20)]
        if len(history) > 1 and length > 0.1 * float(np.linalg.norm(history[-2][1])):
            steps.insert(0, units * _accelerate(history[-6:]))
        for step in steps:
            trial = change + step
            try:
                r2, h2 = m.linearize(s, s.move(x, trial))
                new_cost = get_cost(trial, r2)
            except (ValueError, ArithmeticError):  # the step leaves the domain of the function
                continue
            if new_cost <= cost * (1.0 + 1e-10) or length <= 1e-6 and np.isfinite(new_cost):
                break
        else:
            break
        change, cost, r, h = trial, new_cost, r2, h2 @ s.move_derivative(x, trial)
    result, solution = UpdateResult(start[0], y, c.log_likelihood(y), is_converged=is_converged, weights=influence), None
    if loss is not None:
        solution = RobustSolution(c, used, influence, groups.squares(r), loss, groups, is_converged)
        result = result._replace(log_likelihood=result.log_likelihood + solution.correction)

    def learn(learner: NoiseLearner) -> None:
        learner.update(c, h, used, e, solution)
        learner.map(s.move_derivative(x, change))

    return Gaussian(s, x, c.posterior).moved(change), result, learn


def _accelerate(history: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """The step to the point where the way to the next estimate is zero, if it is a linear function of the estimate."""
    changes, ways = (np.stack(x, axis=1) for x in zip(*history))
    d = np.diff(ways, axis=1)
    return ways[:, -1] - (np.diff(changes, axis=1) + d) @ np.linalg.lstsq(d, ways[:, -1], rcond=1e-10)[0]


def _update_with_points(prior: Gaussian, m: StateMeasurement, points: list, weights: np.ndarray,
                        changes: np.ndarray, loss: RobustLoss | None) -> tuple[Gaussian, UpdateResult, Callable]:
    if m.needs_rates:
        raise ValueError("this measurement has no update with sample points")
    s, to = prior.states, m.measured.states
    images = [to.read_rates(m.function(x))[0] for x in points]
    mean, deviations = weighted_mean(to, images, weights)
    r = to.difference(mean, m.measured.mean)
    noise = m.measured.covariance
    if not isinstance(to, VectorStates):
        noise = noise.map(np.linalg.inv(to.move_derivative_at(mean, r, m.measured.mean)))
    here = Covariance(changes * np.sqrt(weights))
    zero = np.zeros((to.dimension, s.dimension))
    c, used, result, solution = condition(lambda q: Conditioning(here, zero, q, deviations), r, noise, loss, m.groups, True)
    change = c.shift(r, result.normalized_innovation)

    def learn(learner: NoiseLearner) -> None:
        learner.update(c, deviations @ np.linalg.pinv(here.root), used, r, solution)
        learner.map(s.move_derivative(prior.mean, change))

    return Gaussian(s, prior.mean, c.posterior).moved(change), result, learn


__all__ = ["KalmanFilter", "StateMeasurement", "UpdateMode"]
