"""Sequence, Clarke, joint and analytic transforms, the DFT rotor, convolutions, Hilbert and rotating frames."""

import math

import numpy as np
import pytest
import scipy.linalg
from numpy.linalg import norm

from nuga.symmetry import dihedral as d
from nuga.symmetry import groups as g
from nuga.symmetry import operators as op
from nuga.symmetry import transforms as t
from nuga.symmetry._kernels import commutation_constraint, null_space_of_symmetric_psd, realify
from nuga.symmetry.ladder import SymmetrySignalModel
from nuga.symmetry.transforms import DftEigenvalue as E

RNG = np.random.default_rng


def cvec(rng, *shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


# ---------------------------------------------------------------- sequences and circulants

def test_fortescue_and_labels():
    a = np.exp(2j * np.pi / 3)
    fortescue = np.array([[1, 1, 1], [1, a, a * a], [1, a * a, a]]) / 3
    seq = t.SequenceTransform(3)
    assert norm(seq.fortescue_analysis_matrix() - fortescue) < 1e-14
    s1 = seq.balanced_set(1)
    assert np.degrees(np.angle(s1[1] / s1[0])) == pytest.approx(120)  # phase b leads: negative sequence in abc order
    assert seq.label(3, 1) is t.SequenceLabel.NEGATIVE and seq.label(3, 2) is t.SequenceLabel.POSITIVE
    assert seq.label(3, 1, t.PhaseOrder.ACB) is t.SequenceLabel.POSITIVE
    assert [seq.label(6, k).value for k in range(6)] == [
        "zero", "negative", "higher", "alternating", "higher", "positive"]
    q = seq.analyze(np.array([1, a * a, a]))
    assert np.allclose(np.abs(q), [0, 0, math.sqrt(3)], atol=1e-14)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 8])
def test_circulants(n):
    rng = RNG(n)
    z, u, seq = op.CirculantOperator.random(n, rng), cvec(rng, n), t.SequenceTransform(n)
    for k in range(n):
        assert norm(z.matrix @ seq.balanced_set(k) - z.eigenvalues[k] * seq.balanced_set(k)) < 1e-13
    y = z.apply(u)
    assert norm(z.apply_via_sequences(u) - y) < 1e-13 and norm(z.apply_via_balanced_sets(u) - y) < 1e-13
    assert norm(z.draft_route(u) - z.eigenvalues * u) < 1e-13 and norm(z.draft_route(u) - y) > 0.1
    assert norm(sum(seq.component(u, k) for k in range(n)) - u) < 1e-13
    r = op.CirculantOperator.random(n, rng, reciprocal=True)
    assert r.is_reciprocal() and r.reciprocity_gap() < 1e-13
    if n > 2:
        assert not z.is_reciprocal() and z.reciprocity_gap() > 1e-3


# ---------------------------------------------------------------- Clarke and the sparse realization

@pytest.mark.parametrize("n", range(3, 13))
def test_clarke_and_sparse_realization(n):
    c = t.ClarkeTransform(n).matrix
    assert np.max(np.abs(c @ c.T - np.eye(n))) < 1e-14
    sparse, u = t.SparseSequenceRealization(n), cvec(RNG(n), n)
    assert norm(sparse.analyze(u) - t.SequenceTransform(n).analyze(u)) < 1e-13
    m = sparse.transfer_matrix
    assert np.max(np.abs(m.T @ m - np.eye(2 * n))) < 1e-14
    assert set(np.unique(np.abs(m))) <= {0.0, 1.0, 1 / math.sqrt(2)}
    assert np.max(np.count_nonzero(m, axis=1)) <= 2
    for p in sparse.plane_transfers():
        assert p.weight == pytest.approx(1 / math.sqrt(2)) and p.orientation_preserving == (p.sequence != p.pair)


def test_three_phase_clarke():
    c, w = t.ClarkeTransform(3).matrix, math.sqrt(2 / 3)
    assert np.allclose(c, [[1 / math.sqrt(3)] * 3, [w, -w / 2, -w / 2], [0, w * math.sqrt(3) / 2, -w * math.sqrt(3) / 2]])
    assert np.count_nonzero(t.SparseSequenceRealization(3).transfer_matrix) == 10


# ---------------------------------------------------------------- the DFT rotor

@pytest.mark.parametrize("n", range(2, 17))
def test_dft_cartan_structure(n):
    c, eye = t.DftCartanStructure(n), np.eye(n)
    h, r, f = c.hartley, c.reversal, c.dft
    assert norm(h @ h - eye) < 1e-12 and norm(r @ r - eye) < 1e-12 and norm(h @ r - r @ h) < 1e-12
    assert norm(f @ f - r) < 1e-12
    assert norm(scipy.linalg.expm(1j * c.logarithm) - f) < 1e-11
    assert norm(scipy.linalg.expm(1j * c.alternative_logarithm) - f) < 1e-11
    total = np.zeros((n, n))
    for e in E:
        p = c.projector(e)
        assert norm(p @ p - p) < 1e-12 and norm(p - p.T) < 1e-12 and norm(f @ p - e.value * p) < 1e-12
        total += p
    assert norm(total - eye) < 1e-12
    assert c.multiplicities == t.DftMultiplicities.predicted(n)
    assert c.spin_lift_period == c.predicted_spin_lift_period(n) and abs(c.spin_lift_scalar_part) < 1e-14


@pytest.mark.parametrize("n", range(2, 10))
def test_realified_dft_rotor(n):
    rotor, eye = t.RealifiedDftRotor(n), np.eye(2 * n)
    q = rotor.matrix
    assert norm(q.T @ q - eye) < 1e-13 and np.linalg.det(q) == pytest.approx(1)
    assert norm(np.linalg.matrix_power(q, 4) - eye) < 1e-12
    assert rotor.eigenvalue_multiplicities() == t.DftMultiplicities.predicted(n)
    b, c = rotor.generator, rotor.cartan
    assert norm(b + b.T) < 1e-13 and norm(scipy.linalg.expm(b) - q) < 1e-11
    blades = math.pi * c.eigenblade(E.MINUS_ONE) + math.pi / 2 * (c.eigenblade(E.J) - c.eigenblade(E.MINUS_J))
    assert norm(b - blades) < 1e-12
    path = rotor.fractional_path
    assert norm(path(0) - eye) < 1e-13 and norm(path(1) - q) < 1e-12 and norm(path(0.3) @ path(0.5) - path(0.8)) < 1e-12
    assert norm(c.fractional_power(0.3, True) @ c.fractional_power(0.7, True) - c.dft) < 1e-12


@pytest.mark.parametrize("n, expected", [(2, 8), (3, 10), (4, 22), (5, 28), (6, 40), (7, 50), (8, 70)])
def test_dft_rotor_commutant_dimension(n, expected):
    assert t.DftCartanStructure(n).predicted_commutant_dimension == expected
    k = commutation_constraint(t.RealifiedDftRotor(n).matrix)
    assert null_space_of_symmetric_psd(k.T @ k).shape[1] == expected


@pytest.mark.parametrize("n, period", [(2, 4), (3, 8), (4, 8), (5, 4), (6, 4)])
def test_spin_lift(n, period):
    c = t.DftCartanStructure(n)
    lift = t.SpinLift(c.generator)
    assert lift.vector_action_error() < 1e-10 and abs(lift.scalar_part) < 1e-12
    assert lift.period() == period == t.RealifiedDftRotor(n).spin_lift_period
    closed = lift.closed_product(c, lift.gammas)
    assert min(norm(closed - lift.spinor), norm(closed + lift.spinor)) < 1e-10


def test_spin_lift_agrees_with_the_geometric_algebra_rotor():
    """The Jordan–Wigner spinor is the matrix image of exp(½B) computed with nuga.algebra."""
    from nuga.algebra import GeometricAlgebra

    b = RNG(3).standard_normal((4, 4))
    b = b - b.T
    lift, ga = t.SpinLift(b), GeometricAlgebra.euclidean(4)
    bivector = sum((0.5 * b[i, j] * ga.blade_term((i, j)) for i in range(4) for j in range(i + 1, 4)), ga.zero())
    image = np.zeros_like(lift.spinor)
    for indices, value in ((tuple(k for k in range(4) if mask >> k & 1), v) for mask, v in bivector.exp().terms.items()):
        m = np.eye(4, dtype=complex)
        for k in indices:
            m = m @ lift.gammas[k]
        image += value * m
    assert norm(image - lift.spinor) < 1e-12


# ---------------------------------------------------------------- convolutions and the joint DFT

def test_convolution_theorem_and_invariants():
    rng, n, period = RNG(31), 3, 12
    h, x = op.ConvolutionOperator.from_circulant_kernel(rng.standard_normal((n, period))), rng.standard_normal((period, n))
    big_x = t.joint_dft(x)
    assert np.max(np.abs(t.joint_dft(h.apply(x)) - h.transfer_surface() * big_x)) < 1e-12
    assert op.real_pairing_defect(big_x) < 1e-13 and op.parseval_defect(x) < 1e-11
    assert np.max(np.abs(t.inverse_joint_dft(big_x) - x)) < 1e-13
    # definition: X(k, m) = sₖᴴ-component of the unitary DFT along time
    assert np.max(np.abs(big_x.T - t.SequenceTransform(n).analyze(t.dft(x)))) < 1e-13
    assert np.max(np.abs((h.to_matrix() @ x.ravel()).reshape(period, n) - h.apply(x))) < 1e-12


@pytest.mark.parametrize("group", [g.cyclic_channel_shift(3), d.dihedral(4), g.special_orthogonal(3)], ids=lambda x: x.name)
def test_equivariant_convolutions(group):
    period, n = 6, group.dimension
    h = op.ConvolutionOperator.random_equivariant(group, period, 32)
    model = SymmetrySignalModel(g.channel_and_time(group, period), period, n)
    assert model.is_filter(h.to_matrix())
    hat = h.transfer_matrices()
    for x in group.generators:
        assert np.max(np.abs(hat @ x - x @ hat)) < 1e-12
    assert np.max(np.abs(hat[-np.arange(period) % period] - hat.conj())) < 1e-12
    a = RNG(1).standard_normal((n * period,) * 2)
    assert not model.is_filter(a) and model.is_filter(model.nearest_filter(a)) and model.rho(a) > 0.5
    if group.name.startswith("D"):  # reciprocal: H(k, m) = H(n − k, m)
        s = h.transfer_surface()
        assert np.max(np.abs(s[1:] - s[:0:-1])) < 1e-13
    with pytest.raises(ValueError):
        SymmetrySignalModel(group, period, n)


@pytest.mark.parametrize("period", [23, 24])
def test_analytic_map(period):
    x = op.zero_mean_projector(period) @ RNG(42).standard_normal((period, 3))
    phasors = t.analytic_map(x)
    assert len(phasors) == t.harmonic_count(period) == 11
    assert norm(x) == pytest.approx(math.sqrt(period / 2) * norm(phasors))
    assert np.max(np.abs(t.inverse_analytic_map(phasors, period) - x)) < 1e-13
    assert norm(phasors[4] - t.phasor(x, 5)) < 1e-13


# ---------------------------------------------------------------- Hilbert transform and rotating frames

@pytest.mark.parametrize("period", [15, 24])
def test_hilbert(period):
    h = op.hilbert_matrix(period)
    assert np.max(np.abs(h @ h + op.zero_mean_projector(period))) < 1e-14
    theta = 2 * np.pi * 5 * np.arange(period) / period + 0.3
    assert np.max(np.abs(op.hilbert(np.cos(theta)) - np.sin(theta))) < 1e-13
    rng = RNG(41)
    x = rng.standard_normal((period, 2))
    assert np.max(np.abs(op.hilbert(x).ravel() - op.hilbert_matrix(period, 2) @ x.ravel())) < 1e-13
    a = op.ConvolutionOperator(rng.standard_normal((period, 2, 2))).to_matrix()
    h2 = op.hilbert_matrix(period, 2)
    assert np.max(np.abs(a @ h2 - h2 @ a)) < 1e-12
    assert norm(op.conjugate_part_on_zero_mean(a, period, 2)) < 1e-12 * norm(a)
    modulation = np.diag(1 + np.cos(2 * np.pi * 3 * np.arange(period) / period))
    assert norm(op.conjugate_part_on_zero_mean(modulation, period)) > 0.1  # time-varying, so not complex-linear


def test_rotating_frame_operator():
    period, base = 48, 6
    f = op.RotatingFrameOperator.from_dq_gains(period, base, 1.0, 0.6)
    m = f.to_real_matrix()
    w, p = f.twisted_shift(1), g.plain_shift_on_complex_signal(period, 1)
    assert np.max(np.abs(m @ w - w @ m)) < 1e-13 and norm(m @ p - p @ m) > 0.05 * norm(m)
    z = np.exp(2j * np.pi * 9 * np.arange(period) / period)
    out, inp = t.dft(f.apply(z)), t.dft(z)
    assert f.mirror_bin(9) == 3
    expected = np.zeros(period)
    expected[[9, 3]] = 0.8, 0.2
    assert np.max(np.abs(np.abs(out) / abs(inp[9]) - expected)) < 1e-12
    assert f.pair_rho(9) == pytest.approx(0.242536, abs=1e-6)
    assert op.rho_j(m, g.quarter_turn_matrix(period)) == pytest.approx(0.242536, abs=1e-6)
    assert op.rho(m, g.twisted_time_shift(period, base)) < 1e-13


def test_rotating_frame_definition():
    rng, period, base = RNG(7), 10, 3
    a, b, z = cvec(rng, period), cvec(rng, period), cvec(rng, period)
    frame = np.exp(2j * np.pi * base * np.arange(period) / period)
    zdq = z / frame
    y = [frame[s] * sum(a[k] * zdq[s - k] + b[k] * np.conj(zdq[s - k]) for k in range(period)) for s in range(period)]
    f = op.RotatingFrameOperator(base, a, b)
    assert norm(f.apply(z) - y) < 1e-12
    assert norm(g.from_realified(f.to_real_matrix() @ g.to_realified(z)) - y) < 1e-12
