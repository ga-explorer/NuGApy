"""The symmetry of covariances: distances, a statistical test, estimation from samples, and filters with averaged noise."""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svdvals
from scipy.special import gammaincc, psi

from ..symmetry.groups import SymmetryGroup
from ..symmetry.modes import Mode, ModeDecomposition
from .covariance import Covariance
from .riccati import FilterStep, SteadyState
from .symmetric import average_covariance


def symmetry_shares(covariance, groups: Sequence[SymmetryGroup]) -> np.ndarray:
    """The parts of ``‖P‖²`` that the layers of a chain of symmetries explain. Their sum is 1.

    ``groups`` is a chain in which each group contains the one before it. The result has one number more than the chain. The
    first is the share that breaks even the smallest symmetry. Number i is the share that has the symmetry i − 1 and breaks the
    symmetry i. The last one has all symmetries.
    """
    p = Covariance.of(covariance, groups[0].dimension).matrix
    parts = [p, *[g.average(p) for g in groups], np.zeros_like(p)]
    size = float(np.sum(p * p))
    if size == 0.0:
        raise ValueError("the covariance is zero")
    return np.array([float(np.sum((a - b) ** 2)) for a, b in zip(parts, parts[1:])]) / size


def circularity_coefficients(covariance) -> np.ndarray:
    """How far an uncertain phasor vector is from a proper one: n numbers between 0 and 1, largest first.

    The covariance belongs to (Re z, Im z) of z in ℂⁿ. If all numbers are zero, the errors of z and ``e^{iφ} z`` have the same
    distribution, and a complex filter loses nothing. The number 1 means that some complex combination of z is real.
    """
    p = Covariance.of(covariance, len(covariance) if not isinstance(covariance, Covariance) else covariance.dimension)
    n = p.dimension // 2
    if p.dimension != 2 * n:
        raise ValueError("the covariance needs an even number of coordinates")
    # With whitened z = A u, the pseudo-covariance A⁻¹ E[z zᵀ] A⁻ᵀ has these singular values.
    z = p.root[:n] + 1j * p.root[n:]
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * np.max(s, initial=0.0)))
    white = u[:, :rank].conj().T @ z / s[:rank, None]
    values = np.clip(svdvals(white @ white.T), 0.0, 1.0) if rank else np.zeros(0)
    return np.concatenate([values, np.zeros(n - rank)])


class SymmetryTest(NamedTuple):
    """The likelihood-ratio test of the statement that the distribution of some samples has a symmetry."""

    statistic: float
    """Twice the logarithm of the likelihood ratio, scaled so that its mean is right for few samples too."""
    degrees_of_freedom: int
    """The number of independent conditions that the symmetry puts on a covariance."""
    p_value: float
    """The probability of a value at least as large if the symmetry is true. A small one speaks against the symmetry."""


def _centered(samples, mean) -> tuple[np.ndarray, int]:
    x = np.array(samples, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("the samples must be the rows of a matrix")
    return (x - np.mean(x, axis=0), len(x) - 1) if mean is None else (x - np.asarray(mean, dtype=np.float64), len(x))


def estimate_symmetric_covariance(samples, group: SymmetryGroup, mean=None) -> Covariance:
    """The most likely covariance with a symmetry for normal samples, one in each row.

    The mean of the samples is used if ``mean`` is not given. The symmetry reduces the error, so that fewer samples suffice.
    """
    x, count = _centered(samples, mean)
    if count < 1:
        raise ValueError("there are not enough samples")
    return average_covariance(Covariance((x / math.sqrt(count)).T), group)


def symmetry_test(samples, group: SymmetryGroup | ModeDecomposition, mean=None, simulations: int = 0,
                  random: np.random.Generator | None = None) -> SymmetryTest:
    """Tests if the covariance of normal samples, one in each row, commutes with a group.

    It needs more samples than coordinates. The p-value uses the χ² distribution. With ``simulations`` it comes from this number
    of random data sets, which is exact also for few samples, because the statistic has the same distribution for every
    covariance with the symmetry.
    """
    modes = group if isinstance(group, ModeDecomposition) else ModeDecomposition(group)
    n = modes.group.dimension
    x, count = _centered(samples, mean)
    if x.shape[1] != n:
        raise ValueError(f"the samples need {n} coordinates")
    if count < n:
        raise ValueError("the test needs more samples than coordinates")
    dof = n * (n + 1) // 2 - sum(_symmetric_dimension(m) for m in modes)
    if dof == 0:
        return SymmetryTest(0.0, 0, 1.0)

    def ratio(y) -> float:
        s = y.T @ y / count
        return count * (np.linalg.slogdet(modes.group.average(s))[1] - np.linalg.slogdet(s)[1])

    # The mean of the logarithm of the determinant of a Wishart matrix is known. This makes the mean of the statistic exact.
    expected = sum(m.irrep_dimension * _mean_log_determinant(m.multiplicity, count * m.repetitions, int(m.type)) for m in modes)
    expected = count * (expected - _mean_log_determinant(n, count, 1))
    value = ratio(x) * dof / expected
    if simulations:
        random = random or np.random.default_rng(0)
        draws = np.array([ratio(random.standard_normal((count, n))) for _ in range(simulations)]) * dof / expected
        return SymmetryTest(value, dof, float(1 + np.sum(draws >= value)) / (simulations + 1))
    return SymmetryTest(value, dof, float(gammaincc(0.5 * dof, 0.5 * max(value, 0.0))))


def _symmetric_dimension(mode: Mode) -> int:
    """The number of real parameters of a self-adjoint block."""
    m = mode.multiplicity
    return m + int(mode.type) * m * (m - 1) // 2


def _mean_log_determinant(m: int, count: int, d: int) -> float:
    """The mean of log det of the sample covariance of ``count`` vectors with m entries in ℝ, ℂ or ℍ of the variance 1."""
    return float(np.sum(psi(0.5 * d * (count - np.arange(m))))) - m * math.log(0.5 * d * count)


class AveragedFilterReport(NamedTuple):
    """What a filter loses if it uses averaged noise covariances to get a symmetry."""

    averaged: SteadyState
    """The steady state that the filter with the averaged noise computes."""
    optimal: SteadyState
    """The steady state of the filter with the true noise."""
    actual: Covariance
    """The covariance of the prediction error that the averaged filter really has with the true noise. Its average over the group
    is ``averaged.prediction``, so the total error that the filter reports is right."""

    @property
    def total_variance(self) -> float:
        """The sum of the variances of the prediction error. The averaged filter reports the same number."""
        return float(np.trace(self.actual.matrix))

    @property
    def loss(self) -> float:
        """The relative increase of the sum of the variances against the optimal filter."""
        return self.total_variance / float(np.trace(self.optimal.prediction.matrix)) - 1.0


def averaged_filter_report(group: SymmetryGroup, measurement_group: SymmetryGroup, matrix, noise, measurement_matrix,
                           measurement_noise) -> AveragedFilterReport:
    """Compares the filter with averaged noise covariances with the best one.

    F must commute with the group. H must turn the action of ``group`` on the states into the one of ``measurement_group`` on
    the measurements, with the generators in the same order. Only the noise can break the symmetry.
    """
    f, h = np.array(matrix, dtype=np.float64), np.array(measurement_matrix, dtype=np.float64)
    q, r = Covariance.of(noise, group.dimension), Covariance.of(measurement_noise, measurement_group.dimension)
    pairs = [(f @ g - g @ f, f) for g in group.generators]
    if len(group.generators) == len(measurement_group.generators):
        pairs += [(h @ g - k @ h, h) for g, k in zip(group.generators, measurement_group.generators)]
    else:
        raise ValueError("the two groups need the same number of generators")
    if any(np.max(np.abs(d)) > 1e-9 * np.max(np.abs(a)) for d, a in pairs):
        raise ValueError("F or H does not have the symmetry")
    averaged = FilterStep(f, average_covariance(q, group), h, average_covariance(r, measurement_group)).steady_state()
    optimal = FilterStep(f, q, h, r).steady_state()
    if not (averaged.is_stable and optimal.is_stable):
        raise ValueError("the filter has no stable steady state")
    gain = f @ averaged.gain
    actual = solve_discrete_lyapunov(averaged.closed_loop, q.matrix + gain @ r.matrix @ gain.T)
    return AveragedFilterReport(averaged, optimal, Covariance.from_matrix(0.5 * (actual + actual.T)))


__all__ = ["AveragedFilterReport", "SymmetryTest", "averaged_filter_report", "circularity_coefficients",
           "estimate_symmetric_covariance", "symmetry_shares", "symmetry_test"]
