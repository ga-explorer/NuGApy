"""The mean of several linear maps."""

from __future__ import annotations

import math

import numpy as np

from ..kernels.linalg import matrix_exponential
from .derivation import principal_logarithm
from .outermorphism import OperatorOutermorphism, Outermorphism, _create, _same_metric

_ROUNDING = 1e-14
_STALLED = 1e-9


def _mean_of_similitudes(maps, w: np.ndarray) -> Outermorphism | None:
    """The mean of the versors, with the geometric mean of the scaling factors. None if the space or the maps do not allow it."""
    from ..filtering.gaussian import weighted_mean
    from ..filtering.states import VersorStates

    space = maps[0].input_space
    if not all(f.is_similitude() for f in maps):
        return None
    try:
        versors = [f.to_similitude() for f in maps]
        states = VersorStates(space)
        units = [space.similitude_from_isometry_matrix(np.asarray(v.get_isometry_matrix()), 1.0) for v in versors]
        mean, changes = weighted_mean(states, units, w)
    except (ValueError, RuntimeError, ArithmeticError):
        return None
    # The columns are the changes to the units times the roots of their weights.
    if np.linalg.norm(changes @ np.sqrt(w)) > _STALLED * max(float(np.linalg.norm(changes)), _ROUNDING):
        return None
    factor = math.exp(sum(k * math.log(v.scaling_factor) for k, v in zip(w, versors)))
    result = Outermorphism.from_similitude(space.similitude_from_isometry_matrix(np.asarray(mean.get_isometry_matrix()), factor))
    return _create(space, maps[0].output_space, result.matrix, result.inverse().matrix)


def mean(maps, weights=None, max_iterations: int = 200) -> Outermorphism:
    maps = list(maps)
    if not maps:
        raise ValueError("The mean needs at least one map.")
    w = np.ones(len(maps)) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.size != len(maps) or not np.all(w >= 0.0) or not 0.0 < np.sum(w) < math.inf:
        raise ValueError("Expected one weight for each map. The weights must not be negative.")
    w = w / np.sum(w)
    x, y = maps[0].input_space, maps[0].output_space
    if not all(_same_metric(f.input_space, x) and _same_metric(f.output_space, y) for f in maps):
        raise ValueError("The maps must have the same input space and the same output space.")
    if not all(f.is_invertible for f in maps):
        raise ValueError("All maps must be invertible.")
    result = _mean_of_similitudes(maps, w)
    if result is not None:
        return result
    m, last = maps[int(np.argmax(w))], math.inf
    for _ in range(max_iterations):
        logs = [principal_logarithm(OperatorOutermorphism(x, m.solve_many(f.matrix))) for f in maps]
        step = sum(k * a for k, a in zip(w, logs))
        size, change = max(float(np.linalg.norm(a)) for a in logs), float(np.linalg.norm(step))
        # The logarithms have rounding errors, so the steps stop to become smaller at some point.
        if change <= _ROUNDING * size or (change <= _STALLED * max(size, 1.0) and change >= last):
            return m
        m, last = _create(x, y, m.matrix @ matrix_exponential(step)), change
    raise ValueError("The iteration for the mean did not converge, because the maps are too far apart.")
