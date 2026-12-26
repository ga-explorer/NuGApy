"""The Levenberg-Marquardt method for unknowns that live in a group."""

from __future__ import annotations

import math
from typing import Callable, NamedTuple, TypeVar

import numpy as np

State = TypeVar("State")


class LeastSquaresResult(NamedTuple):
    """The best state that the method found."""

    state: object
    residuals: np.ndarray
    iterations: int
    is_converged: bool

    @property
    def error(self) -> float:
        """The root of the sum of the squared residuals."""
        return float(np.linalg.norm(self.residuals))


# A trial step that is far too long gives numbers that are not finite. The method rejects such a step.
@np.errstate(all="ignore")
def least_squares(evaluate: Callable[[State, bool], tuple[np.ndarray, np.ndarray | None]],
                  move: Callable[[State, np.ndarray], State], start: State, *, max_iterations: int = 100,
                  tolerance: float = 1e-10, size: float = 0.0) -> LeastSquaresResult:
    """Minimise ``½ |r(x)|²``.

    ``evaluate(x, with_rates)`` returns the residuals r and, if asked, their Jacobian matrix for small steps d of
    ``move(x, d)`` from ``d = 0``. The method stops when the Jacobian can explain only the fraction ``tolerance`` of the
    residuals. ``size`` is the size of the numbers whose difference is r. Residuals of ``1e-14 · size`` count as zero.
    """
    x = start
    r, jacobian = evaluate(x, True)
    error = float(np.linalg.norm(r))
    size = max(size, error)
    damping, growth = 1e-3, 4.0
    scales = np.zeros(jacobian.shape[1])
    for iteration in range(max_iterations + 1):
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(jacobian))):
            return LeastSquaresResult(x, r, iteration, False)
        # The part of the residuals that a step can remove to first order.
        scales = np.maximum(scales, np.linalg.norm(jacobian, axis=0))
        units = np.where(scales > 0.0, scales, 1.0)
        scaled = jacobian / units
        full = np.linalg.lstsq(scaled, -r, rcond=1e-13)[0]
        reducible = float(np.linalg.norm(scaled @ full))
        if reducible <= tolerance * error + 1e-14 * size:
            return LeastSquaresResult(x, r, iteration, True)
        if iteration == max_iterations:
            break
        while True:
            root = math.sqrt(damping)
            step = np.linalg.lstsq(np.vstack([scaled, root * np.eye(units.size)]), np.append(-r, np.zeros(units.size)),
                                   rcond=None)[0]
            try:
                candidate = move(x, step / units)
                trial_error = float(np.linalg.norm(evaluate(candidate, False)[0]))
            except (ValueError, RuntimeError, ArithmeticError):  # the step leaves the domain of the function
                trial_error = math.inf
            if trial_error < error:
                predicted = 0.5 * float(np.linalg.norm(scaled @ step)) ** 2 + damping * float(step @ step)
                gain = 0.5 * (error - trial_error) * (error + trial_error) / predicted
                damping = max(damping * max(0.1, 1.0 - (2.0 * gain - 1.0) ** 3), 1e-15)
                growth = 4.0
                break
            damping *= growth
            growth *= 2.0
            if damping > 1e15:
                # No step reduces the error. A possible reduction below the rounding error of |r|² means success.
                return LeastSquaresResult(x, r, iteration, reducible <= 1e-7 * error)
        x = candidate
        r, jacobian = evaluate(x, True)
        error = float(np.linalg.norm(r))
    return LeastSquaresResult(x, r, max_iterations, False)


__all__ = ["LeastSquaresResult", "least_squares"]
