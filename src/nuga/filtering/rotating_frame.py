"""Filters for systems that are constant in a turning frame."""

from __future__ import annotations

import math

import numpy as np

from ..symmetry.operators import complex_linear_part, conjugate_linear_part
from .covariance import Covariance
from .gaussian import Gaussian
from .linear import LinearKalmanFilter, UpdateResult
from .riccati import FilterStep, SteadyState
from .robust import RobustLoss


def frame_rotation(angle: float, copies: int = 1) -> np.ndarray:
    """The rotation of (Re z, Im z) by ``e^{iφ}`` for ``copies`` complex numbers, such as space vectors in a dq frame."""
    c, s = math.cos(angle) * np.eye(copies), math.sin(angle) * np.eye(copies)
    return np.block([[c, -s], [s, c]])


def complex_structure(copies: int = 1) -> np.ndarray:
    """The matrix of the multiplication by i on (Re z, Im z)."""
    zero, one = np.zeros((copies, copies)), np.eye(copies)
    return np.block([[zero, -one], [one, zero]])


class RotatingFrameFilter:
    """A Kalman filter for a system whose matrices are constant in a frame that turns by the same rotation in each step.

    In the frame, ``x' = F x + c + w`` and ``z = H x + v`` with constant matrices. The state in the frame that stands still is
    ``Tᵏ x`` and the measurement is ``Tₘᵏ z`` in the step k. ``rotation`` and ``measurement_rotation`` are the orthogonal matrices T and
    Tₘ, for example from :func:`frame_rotation`. The filter works in the frame, so it needs no matrices that depend on time, and it
    has a steady state even if the system seen from outside has none.

    With ``uses_steady_gain`` the filter has the gain of the steady state from the beginning. Then only the mean changes, which is as
    cheap as a fixed controller, but the start is not optimal.
    """

    def __init__(self, mean, covariance, matrix, noise, measurement_matrix, measurement_noise, rotation, measurement_rotation,
                 uses_steady_gain: bool = False, keep_history: bool = True) -> None:
        if any(hasattr(q, "covariance_for") for q in (noise, measurement_noise)):
            raise ValueError("this filter needs known noises")
        self.step = FilterStep(matrix, noise, measurement_matrix, measurement_noise)
        self.rotation, self.measurement_rotation = np.array(rotation, dtype=np.float64), np.array(measurement_rotation, dtype=np.float64)
        n, m = self.step.matrix.shape[0], self.step.measurement_matrix.shape[0]
        for t, size in ((self.rotation, n), (self.measurement_rotation, m)):
            if t.shape != (size, size) or np.max(np.abs(t @ t.T - np.eye(size)), initial=0.0) > 1e-12:
                raise ValueError("a rotation must be an orthogonal matrix with the size of the state or of the measurement")
        self._turns = np.eye(n), np.eye(m)
        self._path = [np.eye(n)] if keep_history and not uses_steady_gain else None
        self._count = 0
        self._steady: SteadyState | None = None
        if uses_steady_gain:
            self._steady = self.steady_state()
            if not self._steady.is_stable:
                raise ValueError("the filter has no stable steady state")
            covariance = self._steady.estimate
        self._filter = LinearKalmanFilter(mean, covariance, self._path is not None)

    def steady_state(self) -> SteadyState:
        """The covariances and the gain after a long time, in the frame."""
        return self.step.steady_state()

    def predict(self, offset=None) -> None:
        """One step in time. ``offset`` is the vector c in the frame, for example a known input."""
        s = self.step
        if self._steady is None:
            self._filter.predict(s.matrix, s.noise, offset)
        else:
            self._filter.mean = s.matrix @ self._filter.mean + (0.0 if offset is None else np.asarray(offset, dtype=np.float64))
            self._filter.covariance = self._steady.prediction
        self._count += 1
        turns = self.rotation @ self._turns[0], self.measurement_rotation @ self._turns[1]
        # One Newton step removes the rounding errors that would make the products lose their orthogonality.
        self._turns = turns if self._count % 64 else tuple(1.5 * t - 0.5 * t @ t.T @ t for t in turns)
        if self._path is not None:
            self._path.append(self._turns[0])

    def update(self, measured, gate: float | None = None, loss: RobustLoss | None = None) -> UpdateResult:
        """Uses a measurement in the frame that stands still. With a steady gain, no values can be missing.

        The innovation of the result belongs to the turning frame. A robust ``loss`` gives all values a common weight. It changes the
        gain, so a filter with a steady gain has none.
        """
        z = np.array(measured, dtype=np.float64).reshape(-1)
        missing = np.isnan(z)
        s, turn = self.step, self._turns[1].T
        if loss is not None and self._steady is not None:
            raise ValueError("a filter with a steady gain has no robust update")
        if np.any(missing):
            if self._steady is not None:
                raise ValueError("a filter with a steady gain needs all values")
            # The numbers that are present are combinations of the numbers in the frame.
            rows = self._turns[1][~missing]
            return self._filter.update(z[~missing], rows @ s.measurement_matrix, s.measurement_noise.map(rows), gate=gate, loss=loss)
        if self._steady is None:
            return self._filter.update(turn @ z, s.measurement_matrix, s.measurement_noise, gate=gate, loss=loss)
        before = self._filter.mean, self._steady.prediction, self._filter.log_likelihood
        self._filter.covariance = self._steady.prediction
        result = self._filter.update(turn @ z, s.measurement_matrix, s.measurement_noise, gate=gate)
        self._filter.covariance = self._steady.estimate if result.is_accepted else before[1]
        return result

    @property
    def log_likelihood(self) -> float:
        """The sum of the logarithms of the densities of all measurements."""
        return self._filter.log_likelihood

    @property
    def frame_estimate(self) -> Gaussian:
        """The estimate in the turning frame."""
        return self._filter.estimate

    @property
    def frame(self) -> np.ndarray:
        """The rotation from the turning frame to the one that stands still, at the present step."""
        return self._turns[0].copy()

    @property
    def estimate(self) -> Gaussian:
        """The estimate in the frame that stands still."""
        return self._turned(self._filter.estimate, self._turns[0])

    @staticmethod
    def _turned(g: Gaussian, turn: np.ndarray) -> Gaussian:
        p = g.covariance
        return Gaussian.vector(turn @ g.mean, Covariance(turn @ p.root, turn @ p.unknown))

    def smooth(self, in_frame: bool = False) -> list[Gaussian]:
        """The estimates at the start and after each step in time, given all measurements up to now."""
        if self._path is None:
            raise ValueError("the filter was made without a history")
        path = self._filter.smooth()
        return path if in_frame else [self._turned(g, t) for g, t in zip(path, self._path)]


def mirror_parts(covariance, structure=None) -> tuple[np.ndarray, np.ndarray]:
    """The complex-linear part and the mirror part of a covariance in a turning frame (Theorem 5).

    ``structure`` is the matrix of the multiplication by i, and :func:`complex_structure` is the default. If the frame turns by
    ``e^{iφ}`` in each step, the first part is the mean covariance in the frame that stands still. The mirror part turns there twice as
    fast as the frame. It is zero if a complex filter is enough.
    """
    p = covariance.matrix if isinstance(covariance, Covariance) else np.asarray(covariance, dtype=np.float64)
    j = complex_structure(len(p) // 2) if structure is None else np.asarray(structure, dtype=np.float64)
    return complex_linear_part(p, j), conjugate_linear_part(p, j)


__all__ = ["RotatingFrameFilter", "complex_structure", "frame_rotation", "mirror_parts"]
