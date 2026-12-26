"""Worked examples (P, 7 to 22) and communications examples (C) of the paper, version 6.

The numbers are the ones of its Appendix B. Examples 22.1, 22.2 and C.14 are in ``test_causal.py``, and Example C.12 is in
``tests/filtering/test_pose_symmetry_and_quadrature.py``.
"""

import cmath
import math

import numpy as np
import pytest

from nuga.symmetry import (CirculantOperator, DftCartanStructure, PermutationGroup, RotatingFrameOperator, SequenceTransform,
                           StateSpaceModel, SteeredConvolution, analytic_signal, joint_dft, nested_residual, rho, rho_j)
from nuga.symmetry.commutant import commutant_dimension
from nuga.symmetry.dual_polarization import random_su2, special_unitary, unitary
from nuga.symmetry.groups import FiniteMatrixGroup, cyclic_phase_shift, cyclic_shift_matrix, quarter_turn_matrix, reversal_matrix
from nuga.symmetry.operators import sequence_domain
from nuga.symmetry.polarization import polarization
from nuga.symmetry.time_frequency import instantaneous_symmetrical_components
from nuga.symmetry.transforms import dft_matrix

LINE = np.array([[0.25 + 0.85j, 0.05 + 0.40j, 0.05 + 0.35j], [0.05 + 0.40j, 0.25 + 0.85j, 0.05 + 0.40j],
                 [0.05 + 0.35j, 0.05 + 0.40j, 0.25 + 0.85j]])


def _real(z):
    return np.block([[z.real, -z.imag], [z.imag, z.real]])


def _dihedral(n):
    return FiniteMatrixGroup("D", [np.kron(np.eye(2), m) for m in (cyclic_shift_matrix(n), reversal_matrix(n))])


def test_line():
    # P.2, 7.1, 8.1 and 19.1.
    p = cyclic_shift_matrix(3)
    assert abs(np.linalg.norm(p @ LINE - LINE @ p) - 0.1) < 1e-14
    average = cyclic_phase_shift(3).average(_real(LINE))
    z = average[:3, :3] + 1j * average[3:, :3]
    assert abs(z[0, 0] - (0.25 + 0.85j)) < 1e-15 and abs(z[0, 1] - (0.05 + 1.15j / 3)) < 1e-15
    sequences = np.diag(sequence_domain(z, 3))
    assert np.allclose(sequences, [0.35 + 1.61667j, 0.20 + 0.46667j, 0.20 + 0.46667j], atol=1e-5)
    sizes = np.abs(sequence_domain(LINE, 3) - np.diag(sequences))
    assert np.allclose(np.unique(sizes[sizes > 1e-12].round(4)), [abs(0.0144 - 0.0083j), abs(0.0289 + 0.0167j)], atol=1e-4)
    layers = nested_residual(_real(LINE), cyclic_phase_shift(3), _dihedral(3))
    assert abs(rho(_real(LINE), cyclic_phase_shift(3)) - 0.0320) < 5e-5
    assert abs(rho(_real(LINE), _dihedral(3)) - 0.0320) < 5e-5 and layers.pythagoras_defect < 1e-15


def test_machine_and_ring():
    # 14.1: an induction machine is balanced but not reciprocal.
    def impedance(slip):
        rotor, magnetic = 0.03 / slip + 0.1j, 3j
        return 0.02 + 0.1j + rotor * magnetic / (rotor + magnetic)

    positive, negative = impedance(0.03), impedance(1.97)
    assert abs(positive - (0.8683 + 0.4704j)) < 1e-4 and abs(negative - (0.0343 + 0.1968j)) < 1e-4
    f = dft_matrix(3)
    machine = _real(f.conj().T @ np.diag([0.02 + 0.1j, negative, positive]) @ f)
    assert rho(machine, cyclic_phase_shift(3)) < 1e-15 and rho(machine, _dihedral(3)) > 0.4
    # C.8: a ring with different couplings to the next and the previous element.
    column = np.zeros(8)
    column[[0, 1, 7]] = 1.0, 0.3, 0.1
    ring = CirculantOperator(column)
    assert sorted(np.round(ring.eigenvalues[[1, 7]].imag, 4)) == [-0.1414, 0.1414] and abs(ring.eigenvalues[1].real - 1.2828) < 1e-4
    assert abs(rho(_real(np.asarray(ring.matrix) + 0j), _dihedral(8)) - 0.135) < 5e-4


def test_circular_array():
    # C.2 and C.13.
    distance = 2 * 0.6 * np.sin(np.pi * np.arange(8) / 8)
    column = np.full(8, 73 + 42.5j)
    column[1:] = 30 * np.exp(-2j * np.pi * distance[1:]) / (2 * distance[1:])
    array = CirculantOperator(column)
    expected = [55.18 + 25.78j, 9.61 + 54.75j, 56.35 + 1.82j, 128.67 + 54.02j, 139.58 + 93.03j]
    assert np.allclose(array.eigenvalues[:5], expected, atol=6e-3) and np.allclose(array.eigenvalues[1:4], array.eigenvalues[:4:-1])
    # The array is passive, and mode 1 has the smallest resistance. The constant model has no states.
    model = StateSpaceModel(np.zeros((0, 0)), np.zeros((0, 16)), np.zeros((16, 0)), _real(np.asarray(array.matrix)))
    report = model.passivity(_dihedral(8))
    assert report.is_passive and abs(report.margin - 9.61) < 5e-3


def test_harmonics_of_a_rectifier():
    # 9.1: the 5th harmonic has the negative and the 7th the positive sequence.
    t, phase = 2 * np.pi * np.arange(32)[:, None] / 32, 2 * np.pi * np.arange(3) / 3
    x = np.cos(t - phase) + 0.05 * np.cos(t + phase) + 0.20 * np.cos(5 * t + phase) + 0.14 * np.cos(7 * t - phase)
    size = 2 * np.abs(joint_dft(x)) / math.sqrt(32 * 3)
    for (k, m), value in {(2, 1): 1.0, (1, 1): 0.05, (1, 5): 0.2, (2, 7): 0.14}.items():
        assert abs(size[k, m] - value) < 1e-14
        size[k, m] = size[-k, -m] = 0.0
    assert np.max(size) < 1e-14


def test_mirror_coupling():
    # 11.1: 75 Hz in a frame with 50 Hz gives a line at 25 Hz. The bins are multiples of 25 Hz.
    operator = RotatingFrameOperator.from_dq_gains(32, 2, 1.0, 0.6)
    y = np.fft.fft(operator.apply(0.1 * np.exp(2j * np.pi * 3 * np.arange(32) / 32))) / 32
    assert abs(abs(y[3]) - 0.08) < 1e-15 and abs(abs(y[1]) - 0.02) < 1e-15 and np.sum(np.abs(y) > 1e-14) == 2
    assert abs(operator.pair_rho(3) - 0.2425) < 5e-5
    # C.5: a receiver whose Q branch has 5 % more gain and a phase error of 3°.
    error = 1.05 * cmath.exp(-3j * math.pi / 180)
    mu, nu = 0.5 * (1 + error), 0.5 * (1 - error.conjugate())
    assert abs(mu - (1.0243 - 0.0275j)) < 5e-5 and abs(nu - (-0.0243 - 0.0275j)) < 5e-5
    a = np.array([[(mu + nu).real, -(mu - nu).imag], [(mu + nu).imag, (mu - nu).real]])
    assert abs(rho_j(a, quarter_turn_matrix(1)) - 0.0358) < 5e-5
    assert abs(20 * math.log10(abs(mu) / abs(nu)) - 28.93) < 5e-3


def test_polarization():
    # 12.1: phase a sags to 0.5.
    a = cmath.exp(2j * math.pi / 3)
    u = np.array([0.5, a ** 2, a])
    v = SequenceTransform(3).analyze(u) / math.sqrt(3)
    assert np.allclose(v, [-1 / 6, -1 / 6, 5 / 6], atol=1e-15)
    ellipse = polarization(u - np.mean(u))
    assert np.allclose([ellipse.semi_major, ellipse.semi_minor], math.sqrt(1.5) * np.array([1, 2 / 3]), atol=1e-14)
    # C.6: an elliptic wave.
    wave = polarization(np.array([1, 0.5j]))
    assert np.allclose([wave.semi_major, wave.semi_minor], [1, 0.5], atol=1e-15)


def test_rotation_of_the_dft():
    # 18.1 and C.9.
    three = DftCartanStructure(3)
    assert np.allclose(np.sort(np.angle(np.linalg.eigvals(three.fractional_power(0.5)))) * 2 / np.pi, [-0.5, 0, 1], atol=1e-14)
    assert np.allclose(three.fractional_power(1.0), dft_matrix(3), atol=1e-14)
    s = DftCartanStructure(16)
    f, half, part = dft_matrix(16), s.fractional_power(0.5), s.fractional_power(0.3)
    assert np.max(np.abs(half @ half - f)) < 1e-14 and np.max(np.abs(part @ part.conj().T - np.eye(16))) < 1e-14
    assert tuple(s.multiplicities) == (5, 4, 4, 3)


def test_dual_polarization():
    # C.10: the maps that commute with SU(2) are the quaternions, also (x, y) ↦ (−y*, x*).
    assert commutant_dimension(special_unitary()) == 4 and commutant_dimension(unitary()) == 2
    antilinear = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0.0]])
    turn = _real(random_su2(np.random.default_rng(1)))
    assert np.max(np.abs(turn @ antilinear - antilinear @ turn)) < 1e-15
    assert rho(antilinear, unitary()) > 0.9


def test_instantaneous_sag():
    # 20.1: phase a drops to 0.4 from 0.1 s to 0.2 s.
    t = np.arange(1500) / 5000.0
    x = np.cos(2 * np.pi * 50 * t[:, None] - 2 * np.pi * np.arange(3) / 3)
    x[(t >= 0.1) & (t < 0.2), 0] *= 0.4
    v = np.abs(instantaneous_symmetrical_components(analytic_signal(x))) / math.sqrt(3)
    assert np.allclose(np.sort(v[250]), [0.0004, 0.0004, 1.0], atol=2e-3) and np.allclose(np.sort(v[750]), [0.2, 0.2, 0.8], atol=2e-3)


def test_rotor_convolution():
    # 21.1: superposition fails in the second tap.
    h, one, three = np.zeros((4, 3)), np.zeros((4, 3)), np.zeros((4, 3))
    h[0, 0], h[1, 1], one[0, 0], three[0, 2] = 1.0, 0.5, 1.0, 1.0
    t = SteeredConvolution(h)
    assert np.allclose(t.apply(one)[1] + t.apply(three)[1], [0, 1, 0], atol=1e-15)
    assert np.allclose(t.apply(one + three)[:2], [[1, 0, 1], [0, math.sqrt(0.5), 0]], atol=1e-15)
    assert np.allclose(t.linear_part(one + three)[:2], [[1, 0, 1], [0, 0, 0]], atol=1e-15)


@pytest.mark.parametrize("n, dimension", [(3, 6), (5, 10)])
def test_dimension_of_the_class(n, dimension):
    # 7.1: n complex gains, twice as many numbers without J, and 2(⌊n/2⌋ + 1) with the reversal.
    j = quarter_turn_matrix(n)
    shift, turn = (np.kron(np.eye(2), m) for m in (cyclic_shift_matrix(n), reversal_matrix(n)))
    assert commutant_dimension(FiniteMatrixGroup("with J", [shift, j])) == dimension
    assert commutant_dimension(FiniteMatrixGroup("without J", [shift])) == 2 * dimension
    assert commutant_dimension(FiniteMatrixGroup("with R", [shift, turn, j])) == 2 * (n // 2 + 1)
    assert commutant_dimension(PermutationGroup(n)) == 2
