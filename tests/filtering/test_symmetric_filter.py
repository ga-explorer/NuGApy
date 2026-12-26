"""The filters for symmetric systems against the full filter."""

import numpy as np
import pytest

from nuga.filtering import (Covariance, FilterStep, LinearKalmanFilter, SymmetricKalmanFilter, average_covariance,
                            invariant_subspaces, symmetric_steady_state)
from nuga.symmetry import ModeDecomposition
from nuga.symmetry.dihedral import dihedral_on_copies
from nuga.symmetry.dual_polarization import special_unitary
from nuga.symmetry.groups import (FiniteMatrixGroup, cyclic_phase_shift_with_quarter_turn, cyclic_shift_matrix,
                                  special_orthogonal, tops_torus)

RING = FiniteMatrixGroup("a ring of 9 channels with 3 states", [np.kron(cyclic_shift_matrix(9), np.eye(3))])


@pytest.mark.parametrize("group, sizes", [
    (RING, [3, 6, 6, 6, 6]), (special_orthogonal(4), [1, 1, 1, 1]), (tops_torus(3), [2, 2, 2]),
    (dihedral_on_copies(5, 2), [2, 2, 2, 2, 2]), (cyclic_phase_shift_with_quarter_turn(3), [2, 2, 2]), (special_unitary(2), [8])])
def test_invariant_subspaces(group, sizes):
    bases = invariant_subspaces(group)
    assert sorted(b.shape[1] for b in bases) == sizes
    v = np.hstack(bases)
    np.testing.assert_allclose(v.T @ v, np.eye(group.dimension), atol=1e-13)
    a = group.average(np.random.default_rng(1).normal(size=(group.dimension,) * 2))
    for b in bases:
        np.testing.assert_allclose(b @ (b.T @ a @ b), a @ b, atol=1e-12)


@pytest.mark.parametrize("is_unknown", [False, True])
def test_small_filters_give_the_result_of_the_full_filter(is_unknown):
    rng = np.random.default_rng(2)

    def ring(rows, columns, reach=2):
        blocks = [rng.normal(size=(rows, columns)) if j < reach else np.zeros((rows, columns)) for j in range(9)]
        return np.block([[blocks[(j - i) % 9] for j in range(9)] for i in range(9)])

    f = ring(3, 3)
    f *= 0.98 / np.max(np.abs(np.linalg.eigvals(f)))
    h, g, r = ring(2, 3), 0.3 * ring(3, 2), 0.2 * np.eye(18) + 0.05 * ring(2, 2)
    start = Covariance.unknown_in(27) if is_unknown else Covariance(ring(3, 3))
    full, small = LinearKalmanFilter(np.zeros(27), start), SymmetricKalmanFilter(RING, np.zeros(27), start)
    assert len(small.filters) == 5
    for k in range(5):
        z = 5.0 * rng.normal(size=18)
        a, b = full.update(z, h, Covariance(r)), small.update(z, h, Covariance(r))
        np.testing.assert_allclose(b.normalized_innovation_squared, a.normalized_innovation_squared, rtol=1e-9)
        np.testing.assert_allclose(b.log_likelihood, a.log_likelihood, rtol=1e-9)
        assert b.degrees_of_freedom == a.degrees_of_freedom
        if k == 3:
            assert not small.update(100.0 * z, h, Covariance(r), gate=0.99).is_accepted
        full.predict(f, 1.0, np.arange(27.0), g)
        small.predict(f, 1.0, np.arange(27.0), g)
    np.testing.assert_allclose(small.mean, full.mean, atol=1e-10 * np.max(np.abs(full.mean)))
    np.testing.assert_allclose(small.covariance.matrix, full.covariance.matrix, atol=1e-11)
    np.testing.assert_allclose(small.log_likelihood, full.log_likelihood, rtol=1e-10)
    for a, b in zip(full.smooth(), small.smooth()):
        np.testing.assert_allclose(b.mean, a.mean, atol=1e-9 * np.max(np.abs(a.mean)))
        np.testing.assert_allclose(b.covariance.matrix, a.covariance.matrix, atol=1e-9)


def test_more_measured_numbers_than_states():
    group = tops_torus(1)
    h = np.vstack([np.eye(2), np.eye(2)])
    full, small = LinearKalmanFilter([1.0, 2.0], 3.0), SymmetricKalmanFilter(group, [1.0, 2.0], 3.0)
    a, b = (f.update([1.1, 2.0, 0.7, 1.0], h, 0.5) for f in (full, small))
    np.testing.assert_allclose([b.log_likelihood, b.normalized_innovation_squared, b.degrees_of_freedom],
                               [a.log_likelihood, a.normalized_innovation_squared, 4], rtol=1e-12)
    np.testing.assert_allclose(small.mean, full.mean, atol=1e-14)


def test_systems_without_the_symmetry_are_rejected():
    rng = np.random.default_rng(3)
    p = rng.normal(size=(27, 27))
    p = p @ p.T
    with pytest.raises(ValueError):
        SymmetricKalmanFilter(RING, np.zeros(27), p)
    q = average_covariance(p, RING)
    np.testing.assert_allclose(q.matrix, RING.average(p), atol=1e-11)
    f = SymmetricKalmanFilter(RING, np.zeros(27), q)
    with pytest.raises(ValueError):
        f.predict(p)
    with pytest.raises(ValueError):
        f.predict(np.eye(27), p)
    with pytest.raises(ValueError):
        f.update(np.zeros(1), np.eye(27)[:1], 1.0)


GROUPS = [RING, dihedral_on_copies(5, 2), special_unitary(3), FiniteMatrixGroup("one ring of phasors", [
    np.kron(np.eye(4), cyclic_shift_matrix(3))]), cyclic_phase_shift_with_quarter_turn(4), special_orthogonal(4)]


def _system(group, rng):
    """A random system with the symmetry whose measurement space carries the same representation twice."""
    n = group.dimension
    f, a, b, q = (group.average(rng.normal(size=(n, n))) for _ in range(4))
    r = np.eye(2)[:, :, None, None] * group.average(np.eye(n))[None, None]
    r = r.transpose(0, 2, 1, 3).reshape(2 * n, 2 * n) + 0.2 * np.kron([[1.0, 1.0], [1.0, 1.0]], b @ b.T / np.linalg.norm(b @ b.T))
    return 0.97 * f / np.max(np.abs(np.linalg.eigvals(f))), np.vstack([a, b]), Covariance(0.3 * q), Covariance.from_matrix(r)


@pytest.mark.parametrize("start", ["finite", "unknown", "exact"])
@pytest.mark.parametrize("group", GROUPS, ids=[g.name for g in GROUPS])
def test_every_type_of_mode(group, start):
    rng = np.random.default_rng(6)
    n = group.dimension
    f, h, q, r = _system(group, rng)
    p = {"finite": Covariance(group.average(rng.normal(size=(n, n)))), "unknown": Covariance.unknown_in(n), "exact": Covariance.zero(n)}[start]
    x = rng.normal(size=n)
    full, small = LinearKalmanFilter(x, p), SymmetricKalmanFilter(group, x, p)
    for _ in range(4):
        full.predict(f, q, x)
        small.predict(f, q, x)
        z = rng.normal(size=2 * n)
        a, b = full.update(z, h, r), small.update(z, h, r)
        np.testing.assert_allclose([b.log_likelihood, b.normalized_innovation_squared, b.degrees_of_freedom],
                                   [a.log_likelihood, a.normalized_innovation_squared, a.degrees_of_freedom], rtol=1e-9)
        np.testing.assert_allclose(small.mean, full.mean, atol=1e-10)
        np.testing.assert_allclose(small.covariance.matrix, full.covariance.matrix, atol=1e-11)
    for a, b in zip(full.smooth(), small.smooth()):
        np.testing.assert_allclose(b.mean, a.mean, atol=1e-9)
        np.testing.assert_allclose(b.covariance.matrix, a.covariance.matrix, atol=1e-9)
    assert len(small.mode_covariances) == len(small.modes) <= len(small.filters) == len(small.bases)
    np.testing.assert_allclose(sum(v @ s.mean for v, s in zip(small.bases, small.filters)), small.mean, atol=1e-12)
    np.testing.assert_allclose(sum(v @ s.covariance.matrix @ v.T for v, s in zip(small.bases, small.filters)),
                               small.covariance.matrix, atol=1e-12)


@pytest.mark.parametrize("group", GROUPS, ids=[g.name for g in GROUPS])
def test_steady_state_of_every_mode(group):
    f, h, q, r = _system(group, np.random.default_rng(7))
    full, small = FilterStep(f, q, h, r).steady_state(), symmetric_steady_state(group, f, q, h, r)
    assert small.is_stable and full.is_stable
    for a, b in ((small.prediction.matrix, full.prediction.matrix), (small.estimate.matrix, full.estimate.matrix),
                 (small.gain, full.gain), (small.closed_loop, full.closed_loop)):
        np.testing.assert_allclose(a, b, atol=1e-10 * max(1.0, np.max(np.abs(b))))
    modes = ModeDecomposition(group)
    assert modes.defect(small.gain @ h) < 1e-12
    for part in small.modes:
        np.testing.assert_allclose(part.closed_loop, part.mode.block(full.closed_loop), atol=1e-10)
        np.testing.assert_allclose(part.prediction.matrix, part.mode.block(full.prediction.matrix), atol=1e-10)


def test_a_partly_unknown_start():
    group = dihedral_on_copies(4, 2)
    direction = np.kron([[1.0], [0.5]], np.eye(4))
    start = Covariance(np.eye(8), direction)
    full, small = LinearKalmanFilter(np.zeros(8), start), SymmetricKalmanFilter(group, np.zeros(8), start)
    h, z = np.kron([[1.0, 0.2]], np.eye(4)), np.array([1.0, 2.0, 0.0, -1.0])
    np.testing.assert_allclose(small.update(z, h, 0.1).log_likelihood, full.update(z, h, 0.1).log_likelihood, rtol=1e-12)
    np.testing.assert_allclose(small.mean, full.mean, atol=1e-13)
    np.testing.assert_allclose(small.covariance.matrix, full.covariance.matrix, atol=1e-13)
    with pytest.raises(ValueError):
        SymmetricKalmanFilter(group, np.zeros(8), Covariance(np.eye(8), direction[:, :1]))
