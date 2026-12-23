"""Commutants, projections, dihedral, dual-polarization and circuit ladders (Theorems 1, 2, 12, 13)."""

import numpy as np
import pytest
from numpy.linalg import norm

from nuga.symmetry import commutant as c
from nuga.symmetry import dihedral as d
from nuga.symmetry import dual_polarization as dp
from nuga.symmetry import groups as g
from nuga.symmetry import ladder, operators as op
from nuga.symmetry._kernels import realify

RNG = np.random.default_rng


def check(group, theory, expected):
    assert c.schur_prediction(theory) == expected
    assert c.commutant_dimension(group) == expected


@pytest.mark.parametrize("n", range(3, 9))
def test_cyclic_ladder_dimensions(n):
    check(g.cyclic_channel_shift(n), c.cyclic_decomposition(n), n)
    check(g.cyclic_phase_shift(n), c.cyclic_decomposition(n, 2), 4 * n)
    check(g.quarter_turn(n), c.quarter_turn_decomposition(n), 2 * n * n)
    check(g.cyclic_phase_shift_with_quarter_turn(n), c.cyclic_with_quarter_turn_decomposition(n), 2 * n)
    check(g.cyclic_phase_shift_with_quarter_turn_and_conjugation(n),
          c.cyclic_with_quarter_turn_and_conjugation_decomposition(n), n)


@pytest.mark.parametrize("n", range(2, 7))
def test_rotation_invariant_class_collapses(n):
    group = g.special_orthogonal(n)
    check(group, c.special_orthogonal_decomposition(n), 2 if n == 2 else 1)
    assert c.classify_irreducible(group) == (c.IrreducibleType.COMPLEX if n == 2 else c.IrreducibleType.REAL)


@pytest.mark.parametrize("planes", [1, 2, 3])
def test_torus(planes):
    check(g.tops_torus(planes), c.torus_decomposition(planes), 2 * planes)


@pytest.mark.parametrize("group", [
    g.cyclic_channel_shift(5), g.cyclic_phase_shift(4), g.phasor_conjugation(3), g.quarter_turn(3),
    g.special_orthogonal(2), g.special_orthogonal(4), g.tops_torus(3), g.time_shift(4, 2), g.twisted_time_shift(6, 2),
    g.cyclic_phase_shift_with_quarter_turn(3), g.channel_and_time(g.cyclic_channel_shift(3), 4),
    g.channel_and_time(g.special_orthogonal(3), 3), d.dihedral_phase_shift(4), d.dihedral_on_circuits(3, 2),
    d.dihedral_on_circuits(3, 3, include_circuit_swaps=True), dp.special_unitary(2), dp.unitary(1),
], ids=lambda x: x.name)
def test_average_is_the_orthogonal_projection_onto_the_commutant(group):
    a = RNG(1).standard_normal((group.dimension,) * 2)
    average = group.average(a)
    basis = c.commutant_basis(group)
    assert norm(average - c.project_onto_basis(a, basis)) < 1e-12
    assert norm(group.average(average) - average) < 1e-13
    cls = c.OperatorClass(group)
    assert cls.contains(average) and not cls.contains(a) and cls.dimension == len(basis)
    if isinstance(group, g.FiniteMatrixGroup):
        assert group.character_prediction() == pytest.approx(len(basis), abs=1e-9)
    # no member of the class is closer
    for seed in range(20):
        assert norm(a - average - 0.1 * cls.random(seed)) >= norm(a - average) - 1e-13


def test_reducible_representation_is_rejected():
    with pytest.raises(ValueError, match="not irreducible"):
        c.classify_irreducible(g.cyclic_channel_shift(3))


def test_group_order_limit():
    r = np.array([[np.cos(1), -np.sin(1)], [np.sin(1), np.cos(1)]])  # generates an infinite group
    with pytest.raises(ValueError, match="exceeds"):
        g.FiniteMatrixGroup("irrational rotation", [r], max_order=50)


def test_rho_j_and_nested_identity():
    a, j = RNG(2).standard_normal((6, 6)), g.quarter_turn_matrix(3)
    plus, minus = op.complex_linear_part(a, j), op.conjugate_linear_part(a, j)
    assert norm(plus + minus - a) < 1e-14
    assert norm(plus @ j - j @ plus) < 1e-14 and norm(minus @ j + j @ minus) < 1e-14
    assert op.rho_j(a, j) == pytest.approx(norm(minus) / norm(a), abs=1e-14)
    assert op.rho_j(a, j) == pytest.approx(op.rho(a, g.quarter_turn(3)), abs=1e-14)
    z4 = g.FiniteMatrixGroup("⟨J⟩", [j])
    assert z4.order == 4 and norm(z4.average(a) - plus) < 1e-14
    nested = op.nested_residual(a, g.cyclic_phase_shift(3), g.cyclic_phase_shift_with_quarter_turn(3))
    assert nested.pythagoras_defect < 1e-12 * nested.to_large
    assert op.rho(np.zeros((6, 6)), g.quarter_turn(3)) == 0


def test_ladder_classifies_a_balanced_circuit():
    z = realify(op.CirculantOperator.random(3, 25).matrix)
    rhos = {r.class_dimension: v for r, v in ladder.classify(z)}
    assert max(rhos[6], rhos[12], rhos[18]) < 1e-14 and rhos[3] > 0.01
    assert len(ladder.LADDER_TABLE) == 12
    with pytest.raises(ValueError):
        ladder.classify(np.eye(3))


# ---------------------------------------------------------------- dihedral

@pytest.mark.parametrize("n", range(3, 9))
def test_dihedral_dimensions(n):
    e = n // 2 + 1
    group = d.dihedral(n)
    assert group.order == 2 * n
    check(group, d.dihedral_decomposition(n), e)
    check(d.dihedral_phase_shift(n), d.dihedral_decomposition(n, 2), 4 * e)
    check(d.dihedral_phase_shift_with_quarter_turn(n), d.dihedral_circuit_decomposition(n), 2 * e)


def test_dihedral_relations_and_real_type_planes():
    p, r = g.cyclic_shift_matrix(5), g.reversal_matrix(5)
    assert np.array_equal(r @ p @ r, p.T) and norm(r @ p - p @ r) > 1
    basis = d.dihedral_pieces(5)[1].basis

    def restricted(group):
        return g.FiniteMatrixGroup("plane", [basis @ x @ basis.T for x in group.generators])

    assert c.classify_irreducible(restricted(g.cyclic_channel_shift(5))) == c.IrreducibleType.COMPLEX
    assert c.classify_irreducible(restricted(d.dihedral(5))) == c.IrreducibleType.REAL


@pytest.mark.parametrize("n, copies", [(3, 2), (4, 2), (6, 2), (5, 3)])
def test_transfer_blocks_are_an_algebra_isomorphism(n, copies):
    cls, rng = c.OperatorClass(d.dihedral_on_copies(n, copies)), RNG(n)
    a, b = cls.random(rng), cls.random(rng)
    ba, bb, bab = (d.transfer_blocks(m, n, copies) for m in (a, b, a @ b))
    assert norm(d.from_transfer_blocks(ba, n) - a) < 1e-13
    assert all(norm(z - x @ y) < 1e-12 for x, y, z in zip(ba, bb, bab))
    assert norm(a @ b - b @ a) > 1e-3
    assert cls.contains(d.from_transfer_blocks([rng.standard_normal((copies, copies)) for _ in ba], n))


def test_dihedral_with_j_is_the_class_of_reciprocal_circuits():
    group = d.dihedral_phase_shift_with_quarter_turn(5)
    reciprocal = realify(op.CirculantOperator.random(5, 1, reciprocal=True).matrix)
    machine = realify(op.CirculantOperator.random(5, 2).matrix)
    assert op.rho(reciprocal, group) < 1e-14 and op.rho(machine, group) > 0.05
    nested = op.nested_residual(machine, g.cyclic_phase_shift_with_quarter_turn(5), group)
    assert nested.pythagoras_defect < 1e-12 * max(1, nested.to_large) and nested.to_small < 1e-24
    assert all(v < 1e-14 for _, v in ladder.classify(reciprocal, ladder.dihedral_rungs(5)))


# ---------------------------------------------------------------- circuits

@pytest.mark.parametrize("n, circuits", [(3, 1), (3, 2), (4, 2), (5, 2), (3, 3)])
def test_dihedral_on_circuits(n, circuits):
    check(d.dihedral_on_circuits(n, circuits), d.dihedral_circuit_decomposition(n, circuits),
          2 * circuits ** 2 * (n // 2 + 1))


def test_double_circuit_ladder():
    rungs = ladder.circuit_rungs(3, 2)
    assert [r.class_dimension for r in rungs] == [8, 16, 24]
    assert [c.commutant_dimension(r.group) for r in rungs] == [8, 16, 24]


def test_sequence_networks_of_a_double_circuit_line():
    zs = np.array([[0.12 + 0.80j, 0.05 + 0.28j], [0.05 + 0.28j, 0.10 + 0.76j]])
    zm = np.array([[0.05 + 0.33j, 0.05 + 0.27j], [0.05 + 0.27j, 0.05 + 0.31j]])
    z = op.transposed_line(3, zs, zm)
    assert op.off_sequence_coupling(z, 3) < 1e-14
    nets = op.sequence_networks(z, 3)
    zero, others = op.predicted_networks(3, zs, zm)
    assert norm(nets[0] - zero) < 1e-14 and norm(nets[1] - others) < 1e-14 and norm(nets[2] - others) < 1e-14
    # values printed in the paper
    assert np.allclose(nets[0], [[0.22 + 1.46j, 0.15 + 0.82j], [0.15 + 0.82j, 0.20 + 1.38j]], atol=1e-12)
    assert np.allclose(nets[1], [[0.07 + 0.47j, 0.01j], [0.01j, 0.05 + 0.45j]], atol=1e-12)
    assert norm(op.from_sequence_networks(nets) - z) < 1e-13
    zr = realify(z)
    assert op.rho(zr, d.dihedral_on_circuits(3, 2)) < 1e-14
    assert op.rho(zr, d.dihedral_on_circuits(3, 2, include_circuit_swaps=True)) > 1e-3
    # a general circulant block keeps ℤ₃ but separates positive and negative sequence
    machine = realify(np.kron(np.eye(2), op.CirculantOperator([1 + 2j, -0.2 + 0.4j, 0.3 + 0.1j]).matrix))
    assert op.rho(machine, d.dihedral_on_circuits(3, 2, include_reversal=False)) < 1e-14
    assert op.rho(machine, d.dihedral_on_circuits(3, 2)) > 0.1


# ---------------------------------------------------------------- dual polarization

def test_su2_dimensions():
    assert dp.quaternion_group().order == 8
    check(dp.quaternion_group(), dp.su2_decomposition(), 4)
    check(dp.special_unitary(2), dp.su2_decomposition(2), 16)
    assert c.commutant_dimension(dp.unitary()) == 2
    assert c.classify_irreducible(dp.special_unitary()) == c.IrreducibleType.QUATERNIONIC


def test_quaternion_units():
    i, j, k = dp.UNIT_I, dp.UNIT_J, dp.UNIT_K
    for m in (i @ i, j @ j, k @ k, i @ j @ k):
        assert np.array_equal(m, -np.eye(4))
    rng = RNG(5)
    for _ in range(3):
        u = dp.random_su2(rng)
        assert norm(u.conj().T @ u - np.eye(2)) < 1e-15 and np.linalg.det(u) == pytest.approx(1)
        m = dp.on_modes(u)
        assert max(norm(q @ m - m @ q) for q in (i, j, k)) < 1e-15
    e = np.array([1 + 2j, -0.5 + 0.7j])
    assert np.array_equal(g.from_realified(j @ g.to_realified(e)), [-np.conj(e[1]), np.conj(e[0])])
    a = rng.standard_normal((4, 4))
    assert norm(dp.special_unitary().average(a) - dp.from_quaternion(dp.to_quaternion(a))) < 1e-14


@pytest.mark.parametrize("period", [5, 7])
def test_time_invariant_polarization_independent_operators_are_scalar_filters(period):
    basis = c.basis_commuting_with([*dp.passband_generators(period), *g.time_shift(period, 2).generators])
    assert len(basis) == dp.predicted_time_invariant_class_dimension(period)
    h = op.hilbert_matrix(period, 2)
    assert np.max(np.abs(basis @ h - h @ basis)) < 1e-10
