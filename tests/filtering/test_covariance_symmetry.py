"""Distances, tests and estimates for covariances with a symmetry."""

import numpy as np
import pytest
from scipy.stats import kstest

from nuga.filtering import (Covariance, averaged_filter_report, circularity_coefficients, estimate_symmetric_covariance,
                            symmetry_shares, symmetry_test)
from nuga.symmetry import FiniteMatrixGroup, rho
from nuga.symmetry.dihedral import dihedral_on_copies, reversal_matrix
from nuga.symmetry.dual_polarization import special_unitary
from nuga.symmetry.groups import (cyclic_channel_shift, cyclic_phase_shift, cyclic_phase_shift_with_quarter_turn,
                                  cyclic_shift_matrix, quarter_turn)


def _random_covariance(n, rng):
    a = rng.normal(size=(n, n))
    return a @ a.T / n + 0.1 * np.eye(n)


def test_shares_of_a_chain_of_symmetries():
    p = _random_covariance(6, np.random.default_rng(1))
    small, large = cyclic_phase_shift(3), cyclic_phase_shift_with_quarter_turn(3)
    shares = symmetry_shares(p, [small, large])
    np.testing.assert_allclose(np.sum(shares), 1.0, rtol=1e-14)
    np.testing.assert_allclose([shares[0], shares[0] + shares[1]], [rho(p, small) ** 2, rho(p, large) ** 2], rtol=1e-12)


def test_circularity():
    rng = np.random.default_rng(2)
    p = _random_covariance(8, rng)
    np.testing.assert_allclose(circularity_coefficients(quarter_turn(4).average(p)), 0.0, atol=1e-14)
    # A scalar with independent parts: (a² − b²) / (a² + b²).
    np.testing.assert_allclose(circularity_coefficients(Covariance.from_deviations(3.0, 1.0)), [0.8], rtol=1e-14)
    np.testing.assert_allclose(circularity_coefficients(Covariance.from_deviations(1.0, 0.0)), [1.0], rtol=1e-14)
    # A complex change of the coordinates changes nothing.
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    m = np.block([[a.real, -a.imag], [a.imag, a.real]])
    np.testing.assert_allclose(circularity_coefficients(m @ p @ m.T), circularity_coefficients(p), rtol=1e-10)


@pytest.mark.parametrize("group", [cyclic_channel_shift(4), cyclic_phase_shift_with_quarter_turn(3), special_unitary(1),
                                   dihedral_on_copies(3, 2)], ids=lambda g: g.name)
def test_likelihood_ratio(group):
    n, rng = group.dimension, np.random.default_rng(3)
    root = np.linalg.cholesky(group.average(_random_covariance(n, rng)))
    tests = [symmetry_test(rng.normal(size=(n + 4, n)) @ root.T, group) for _ in range(1500)]
    dof = tests[0].degrees_of_freedom
    # The number of conditions is the rank of the projection of the symmetric matrices.
    basis = [np.outer(np.eye(n)[i], np.eye(n)[j]) + np.outer(np.eye(n)[j], np.eye(n)[i]) for i in range(n) for j in range(i + 1)]
    assert dof == np.linalg.matrix_rank([(b - group.average(b)).ravel() for b in basis], tol=1e-9)
    values = [t.statistic for t in tests]
    assert abs(np.mean(values) / dof - 1.0) < 4.0 * np.std(values) / dof / np.sqrt(len(values))
    # The χ² distribution is good for more samples.
    many = [symmetry_test(rng.normal(size=(20 * n, n)) @ root.T, group).p_value for _ in range(400)]
    assert kstest(many, "uniform").pvalue > 1e-3


def test_simulated_p_values_and_wrong_symmetries():
    group, rng = cyclic_channel_shift(3), np.random.default_rng(4)
    root = np.linalg.cholesky(group.average(_random_covariance(3, rng)))
    values = [symmetry_test(rng.normal(size=(5, 3)) @ root.T, group, simulations=99, random=rng).p_value for _ in range(300)]
    assert kstest(values, "uniform").pvalue > 1e-3
    assert symmetry_test(rng.normal(size=(200, 3)) * [1.0, 1.0, 1.5], group).p_value < 1e-3
    with pytest.raises(ValueError):
        symmetry_test(rng.normal(size=(3, 3)), group)


def test_symmetry_reduces_the_error_of_an_estimate():
    group, rng = dihedral_on_copies(6, 1), np.random.default_rng(5)
    p = group.average(_random_covariance(6, rng))
    root = np.linalg.cholesky(p)
    errors = []
    for _ in range(300):
        x = rng.normal(size=(12, 6)) @ root.T
        errors.append([np.sum((np.cov(x.T) - p) ** 2), np.sum((estimate_symmetric_covariance(x, group).matrix - p) ** 2)])
    plain, symmetric = np.sqrt(np.mean(errors, axis=0))
    assert symmetric < 0.55 * plain
    np.testing.assert_allclose(estimate_symmetric_covariance(x, group, np.zeros(6)).matrix, group.average(x.T @ x / 12), atol=1e-14)


def test_filters_with_averaged_noise():
    rng = np.random.default_rng(6)
    channels = [cyclic_shift_matrix(6), reversal_matrix(6)]
    measured = FiniteMatrixGroup("D6", channels)
    group = FiniteMatrixGroup("D6 with two states", [np.kron(g, np.eye(2)) for g in channels])
    f = group.average(rng.normal(size=(12, 12)))
    f *= 1.02 / np.max(np.abs(np.linalg.eigvals(f)))
    h = np.kron(np.eye(6), [[1.0, 0.0]])
    q, r = _random_covariance(12, rng) + np.diag([4.0] + [0.0] * 11), _random_covariance(6, rng) + np.diag([5.0] + [0.0] * 5)
    report = averaged_filter_report(group, measured, f, q, h, r)
    np.testing.assert_allclose(group.average(report.actual.matrix), report.averaged.prediction.matrix, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(report.total_variance, np.trace(report.averaged.prediction.matrix), rtol=1e-9)
    assert 0.0 < report.loss < 1.0
    assert np.linalg.eigvalsh(report.actual.matrix - report.optimal.prediction.matrix)[0] > -1e-9
    with pytest.raises(ValueError):
        averaged_filter_report(group, measured, q, q, h, r)
