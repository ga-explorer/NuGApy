"""Filters as functions of the frequency: Wiener filters, and the responses of steady Kalman filters and smoothers."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ..symmetry.modes import ModeDecomposition
from ..symmetry.operators import ConvolutionOperator
from .covariance import Conditioning, Covariance
from .riccati import FilterStep


class WienerFilter(NamedTuple):
    """The best linear filter for a periodic signal in noise, if both have known spectra."""

    operator: ConvolutionOperator
    """The filter. It has the symmetry that both spectra have."""
    error_spectrum: np.ndarray
    """The spectrum of the error, with the shape (T, N, N)."""

    @property
    def error_covariance(self) -> np.ndarray:
        """The covariance of the error at one time."""
        return np.mean(self.error_spectrum, axis=0).real


def _check_spectrum(spectrum) -> np.ndarray:
    s = np.array(spectrum, dtype=np.complex128)
    if s.ndim != 3 or s.shape[1] != s.shape[2]:
        raise ValueError("a spectrum needs the shape (T, N, N)")
    size = np.max(np.abs(s), initial=0.0)
    mirror = s[-np.arange(len(s))].conj()
    if np.max(np.abs(s - s.conj().transpose(0, 2, 1)), initial=0.0) > 1e-9 * size or np.max(np.abs(s - mirror), initial=0.0) > 1e-9 * size:
        raise ValueError("the spectrum of a real signal is Hermitian, and it is conjugate at −m")
    return 0.5 * (s + mirror)


def wiener_filter(signal_spectrum, noise_spectrum) -> WienerFilter:
    """The filter ``S (S + N)⁻¹`` for each frequency, which gives the least mean squared error for the signal.

    The spectra have the shape (T, N, N). The entry m is the DFT ``Σ R(s) e^{−2πi m s / T}`` of the covariance
    ``R(s) = E[x(t + s) x(t)ᵀ]``. For a balanced signal, the filter multiplies each cell (sequence, harmonic) by one number between
    0 and 1.
    """
    s, n = _check_spectrum(signal_spectrum), _check_spectrum(noise_spectrum)
    if s.shape != n.shape:
        raise ValueError("the spectra need the same shape")
    w = s @ np.linalg.pinv(s + n, rcond=1e-13, hermitian=True)
    return WienerFilter(ConvolutionOperator(np.fft.ifft(w, axis=0).real), s - w @ s)


def state_space_spectrum(matrix, noise, period: int, measurement_matrix=None) -> np.ndarray:
    """The spectrum of the signal ``H x`` of a stable system ``x' = F x + w`` at the frequencies m / T, with the shape (T, N, N)."""
    f = np.array(matrix, dtype=np.float64)
    root = Covariance.of(noise, len(f)).root
    h = np.eye(len(f)) if measurement_matrix is None else np.asarray(measurement_matrix, dtype=np.float64)
    z = np.exp(-2j * math.pi * np.arange(period) / period)[:, None, None]
    a = h @ np.linalg.solve(np.eye(len(f)) - z * f, np.broadcast_to(root, (period, *root.shape)))
    return a @ a.conj().transpose(0, 2, 1)


class SteadyResponse:
    """The transfer matrices of a filter in its steady state.

    The frequencies are angles in radians for each step. The input is the measurement z, and the output is the state.
    """

    def __init__(self, step: FilterStep) -> None:
        self.step, self.steady = step, step.steady_state()
        if not self.steady.is_stable:
            raise ValueError("the filter has no stable steady state")

    def _shift(self, angles) -> np.ndarray:
        return np.exp(-1j * np.atleast_1d(np.asarray(angles, dtype=np.float64)))[:, None, None]

    def filter(self, angles) -> np.ndarray:
        """From z to the estimate that uses the measurements up to the same time. The shape is (angles, n, m)."""
        n, k = self.step.matrix.shape[0], self.steady.gain
        a = (np.eye(n) - k @ self.step.measurement_matrix) @ self.step.matrix
        z = self._shift(angles)
        return np.linalg.solve(np.eye(n) - z * a, np.broadcast_to(k, (len(z), *k.shape)))

    def prediction(self, angles) -> np.ndarray:
        """From z to the estimate of the state that uses the measurements before its time."""
        return self._shift(angles) * (self.step.matrix @ self.filter(angles))

    def smoother(self, angles) -> np.ndarray:
        """From z to the estimate that uses all measurements before and after. For a stable F it is the Wiener filter."""
        g = Conditioning(self.steady.estimate, self.step.matrix, self.step.noise).gain
        one = np.eye(len(g))
        return np.linalg.solve(one - self._shift(angles).conj() * g, (one - g @ self.step.matrix) @ self.filter(angles))

    def mode_blocks(self, responses: np.ndarray, modes: ModeDecomposition) -> list[np.ndarray]:
        """The blocks of ``T H``, the response of the estimate to the true state, for each mode of a symmetry of the system.

        ``responses`` is a result of the other methods. The block of a mode maps its coordinates
        (:meth:`~nuga.symmetry.modes.Mode.coordinates`) of the oscillating state to the ones of the estimate. Positive and negative
        frequencies together describe a complex mode, as positive and negative sequences do.
        """
        t = responses @ self.step.measurement_matrix
        return [np.array([m.block(a.real) + 1j * m.block(a.imag) for a in t]) for m in modes]


__all__ = ["SteadyResponse", "WienerFilter", "state_space_spectrum", "wiener_filter"]
