"""Passivity of state-space models and stability margins."""

import math

import numpy as np
import pytest

from nuga.symmetry import BalancedStability, ModeDecomposition, StabilityMargin, StateSpaceModel
from nuga.symmetry.groups import FiniteMatrixGroup, cyclic_channel_shift, cyclic_shift_matrix, reversal_matrix


def _lowest(model, frequency):
    h = model.response(frequency)
    return 0.5 * np.linalg.eigvalsh(h + h.conj().T)[0]


@pytest.mark.parametrize("is_discrete", [False, True])
def test_margin_against_a_sweep(is_discrete):
    random = np.random.default_rng(1)
    for _ in range(25):
        m, n = random.integers(1, 3), random.integers(1, 5)
        a = random.normal(size=(n, n))
        poles = np.linalg.eigvals(a)
        a = a * random.uniform(0.2, 0.95) / np.max(np.abs(poles)) if is_discrete else a - (np.max(poles.real) + random.uniform(0.05, 1.0)) * np.eye(n)
        model = StateSpaceModel(a, random.normal(size=(n, m)), random.normal(size=(m, n)), random.normal(size=(m, m)), is_discrete)
        report = model.passivity()
        sweep = [_lowest(model, x if is_discrete else 2.0 * math.tan(0.5 * x)) for x in np.linspace(-3.14, 3.14, 1201)]
        assert -1e-12 < min(sweep) - report.margin < 0.02 * (1.0 + abs(report.margin))
        assert abs(_lowest(model, report.worst.frequency) - report.margin) < 1e-10 * (1.0 + abs(report.margin))
        assert report.is_passive == (report.margin >= 0.0)
        # The margin is the resistance that can be taken away.
        for change, expected in ((0.99, True), (1.01, False)):
            d = model.d - np.eye(m) * (report.margin - (1.0 - change) * 0.1)
            assert StateSpaceModel(model.a, model.b, model.c, d, is_discrete).passivity().is_passive == expected


def test_poles_on_the_boundary():
    def passive(a, b, c, d):
        return StateSpaceModel(a, b, c, d).passivity().is_passive

    # A lossless tank in series with a resistor.
    tank = StateSpaceModel([[0, 1], [-1, 0]], [[1], [0]], [[1, 0]], [[0.3]]).passivity()
    assert tank.is_passive and abs(tank.margin - 0.3) < 1e-14
    assert passive([[0]], [[1]], [[1]], [[0]]) and not passive([[0]], [[1]], [[-1]], [[1]])
    assert not passive([[0, 1], [0, 0]], [[0], [1]], [[1, 0]], [[5]])  # a double integrator
    assert not passive([[0.1]], [[1]], [[1]], [[50]])  # unstable
    assert passive([[0.1, 0], [0, -1]], [[0], [1]], [[1, 1]], [[1]])  # an unstable state that the input does not reach
    # Two inductors with a common coupling: the residue of the integrator needs a symmetric positive matrix.
    assert passive(np.zeros((2, 2)), np.eye(2), [[1, 0.5], [0.5, 1]], np.zeros((2, 2)))
    assert not passive(np.zeros((2, 2)), np.eye(2), [[1, 0.5], [0.2, 1]], np.eye(2))
    assert not passive(np.zeros((2, 2)), np.eye(2), [[1, 2], [2, 1]], np.eye(2))
    # A model without states, and a lossless gyrator.
    assert StateSpaceModel(np.zeros((0, 0)), np.zeros((0, 2)), np.zeros((2, 0)), [[0, 1], [-1, 0]]).passivity().is_passive


def test_modes_of_the_ports():
    random = np.random.default_rng(2)
    shift, turn = cyclic_shift_matrix(3), np.kron(cyclic_shift_matrix(3), np.eye(2))
    states, ports = FiniteMatrixGroup("states", [turn]), cyclic_channel_shift(3)
    joint = FiniteMatrixGroup("both", [np.block([[turn, np.zeros((6, 3))], [np.zeros((3, 6)), shift]])])
    x = joint.average(random.normal(size=(9, 9)))
    a = x[:6, :6] - 2.0 * np.linalg.norm(x[:6, :6], 2) * np.eye(6)
    assert np.allclose(a, states.average(a))
    model = StateSpaceModel(a, x[:6, 6:], x[6:, :6], x[6:, 6:] + 0.3 * np.eye(3))
    whole, parts = model.passivity(), model.passivity(ports)
    assert len(parts.modes) == 2 and abs(whole.margin - parts.margin) < 1e-13
    # Example 22.1: the damping of a converter is negative in the positive sequence up to 23.7 Hz. The series inductor is lossless.
    w = 2.0 * math.pi * 20.0
    converter = StateSpaceModel([[-w]], [[w]], [[-0.12]], [[0.05]])
    report = converter.passivity()
    assert not report.is_passive and abs(report.margin + 0.07) < 1e-15 and abs(report.worst.frequency) < 1e-6
    values = [_lowest(converter, 2.0 * math.pi * f) for f in (5, 10, 20, 30, 50, 100, 200, 500)]
    assert np.allclose(values, [-0.0629, -0.046, -0.010, 0.0131, 0.0334, 0.0454, 0.0488, 0.0498], atol=1e-4)
    with pytest.raises(ValueError):
        StateSpaceModel(np.zeros((0, 0)), np.zeros((0, 3)), np.zeros((3, 0)), np.diag([1, 2, 3])).passivity(ports)


@pytest.mark.parametrize("is_discrete", [False, True])
def test_storage_function(is_discrete):
    random = np.random.default_rng(3)
    a = random.normal(size=(4, 4))
    a = 0.8 * a / np.max(np.abs(np.linalg.eigvals(a))) if is_discrete else a - 4.0 * np.eye(4)
    model = StateSpaceModel(a, random.normal(size=(4, 2)), random.normal(size=(2, 4)), np.zeros((2, 2)), is_discrete)
    model = StateSpaceModel(a, model.b, model.c, (0.1 - model.passivity().margin) * np.eye(2), is_discrete)
    x, r = model.storage(), model.d + model.d.T
    a, b, c = model.a, model.b, model.c
    side = c.T - (a.T @ x @ b if is_discrete else x @ b)
    loss = np.block([[x - a.T @ x @ a, side], [side.T, r - b.T @ x @ b]] if is_discrete else [[-a.T @ x - x @ a, side], [side.T, r]])
    # The loss is never negative, and it is zero for some inputs, because X is the smallest solution.
    values = np.linalg.eigvalsh(loss)
    assert np.linalg.eigvalsh(x)[0] > 0.0 and np.max(np.abs(values[:4])) < 1e-12 and values[4] > 0.0
    if not is_discrete:
        assert np.allclose(model.discretized(3.0).storage(), x, atol=1e-12)
        assert abs(model.discretized(3.0).passivity().margin - 0.1) < 1e-12
    with pytest.raises(ValueError):
        StateSpaceModel(a, b, c, model.d - 0.2 * np.eye(2), is_discrete).storage()


def test_normal_loops():
    # Example 22.2 with A₀ − K₀, and Example C.14.
    group = cyclic_channel_shift(3)
    a = np.array([[-0.6, 1.5, -0.2], [-0.2, -0.6, 1.5], [1.5, -0.2, -0.6]])
    loop = BalancedStability([-1.4, 1.5, -0.2])
    result = StabilityMargin(loop.loop.matrix, group)
    assert abs(result.margin - loop.margin) < 1e-14 and abs(loop.margin - 0.1) < 1e-14
    unbalance = np.diag([1.0, 0.0, 0.0])
    found = [loop.spectral_abscissa(e * unbalance) for e in (0.05, 0.09, 0.15, 0.30)]
    assert np.allclose(found, [-0.0832, -0.0694, -0.0483, 0.0069], atol=6e-5)
    assert abs(loop.spectral_abscissa(0.2819 * unbalance)) < 5e-5
    assert result.certifies(0.09 * unbalance) and not result.certifies(0.15 * unbalance)
    ring = [-1, 0.35, 0, 0, 0, 0, 0, 0.25]
    assert abs(StabilityMargin(BalancedStability(ring).loop.matrix, cyclic_channel_shift(8)).margin - 0.4) < 1e-14
    with pytest.raises(ValueError):
        StabilityMargin(a + unbalance, group)


@pytest.mark.parametrize("is_discrete", [False, True])
def test_loops_that_are_not_normal(is_discrete):
    random = np.random.default_rng(4)
    group = FiniteMatrixGroup("D6 on two circuits", [np.kron(cyclic_shift_matrix(6), np.eye(2)), np.kron(reversal_matrix(6), np.eye(2))])
    modes, circle, ratios = ModeDecomposition(group), np.linspace(-3.14, 3.14, 801), []
    for _ in range(8):
        m = random.normal(size=(12, 12))
        m[::2, 1::2] *= 8.0
        a = group.average(m)
        poles = np.linalg.eigvals(a)
        a = 0.9 * a / np.max(np.abs(poles)) if is_discrete else a - (np.max(poles.real) + 0.5) * np.eye(12)
        result, whole = StabilityMargin(a, modes, is_discrete), StabilityMargin(a, None, is_discrete)
        assert abs(result.margin - whole.margin) < 1e-12 * whole.margin
        points = np.exp(1j * circle) if is_discrete else 5j * np.tan(0.5 * circle)
        sweep = np.min(np.linalg.svd(points[:, None, None] * np.eye(12) - a, compute_uv=False)[:, -1])
        assert -1e-12 < sweep - result.margin < 0.05 * result.margin
        # A perturbation of this size just reaches instability.
        change = result.smallest_perturbation()
        assert abs(np.linalg.norm(change, 2) - result.margin) < 1e-12
        poles = np.linalg.eigvals(a + change)
        assert np.min(np.abs(np.abs(poles) - 1.0 if is_discrete else poles.real)) < 1e-8
        ratios.append(result.eigenvalue_margin / result.margin)
    assert max(ratios) > 2.0
    unstable = StabilityMargin(np.diag([0.5, -3.0]), is_discrete=is_discrete)
    assert not unstable.is_stable and unstable.margin == 0.0
