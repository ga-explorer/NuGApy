"""The numerical decomposition into modes against Theorem 1, Table 3 and the commutant."""

import numpy as np
import pytest

from nuga.symmetry import (FiniteMatrixGroup, IrreducibleType, ModeDecomposition, channel_and_time, commutant_dimension,
                           dual_three_phase, phase_permutations, schur_prediction)
from nuga.symmetry.dihedral import dihedral_on_copies, dihedral_phase_shift_with_quarter_turn
from nuga.symmetry.dual_polarization import special_unitary
from nuga.symmetry.groups import (cyclic_channel_shift, cyclic_phase_shift, cyclic_phase_shift_with_quarter_turn,
                                  cyclic_phase_shift_with_quarter_turn_and_conjugation, quarter_turn, special_orthogonal,
                                  tops_torus, twisted_time_shift)

R, C, H = IrreducibleType.REAL, IrreducibleType.COMPLEX, IrreducibleType.QUATERNIONIC
I4 = np.kron(np.eye(2), [[0.0, -1.0], [1.0, 0.0]])
J4 = np.array([[0.0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]])
QUATERNIONS = FiniteMatrixGroup("Q8 on three copies", [np.kron(I4, np.eye(3)), np.kron(J4, np.eye(3))])
CASES = [
    (cyclic_channel_shift(6), [(R, 1, 1), (R, 1, 1), (C, 2, 1), (C, 2, 1)]),
    (cyclic_phase_shift(3), [(R, 1, 2), (C, 2, 2)]),
    (quarter_turn(4), [(C, 2, 4)]),
    (cyclic_phase_shift_with_quarter_turn(5), [(C, 2, 1)] * 5),
    (cyclic_phase_shift_with_quarter_turn_and_conjugation(4), [(R, 2, 1), (R, 2, 1), (C, 4, 1)]),
    (special_orthogonal(5), [(R, 5, 1)]), (special_orthogonal(2), [(C, 2, 1)]), (tops_torus(3), [(C, 2, 1)] * 3),
    (dihedral_on_copies(5, 3), [(R, 1, 3), (R, 2, 3), (R, 2, 3)]),
    (dihedral_phase_shift_with_quarter_turn(3), [(C, 2, 1), (C, 4, 1)]),
    (special_unitary(2), [(H, 4, 2)]), (QUATERNIONS, [(H, 4, 3)]),
    (phase_permutations(5), [(R, 1, 1), (R, 4, 1)]),
    (dual_three_phase(), [(C, 2, 1)] * 3), (dual_three_phase(True), [(R, 2, 1)] * 3),
    (channel_and_time(cyclic_channel_shift(3), 8), None), (twisted_time_shift(12, 3), None),
]


@pytest.mark.parametrize("group, expected", CASES, ids=[g.name for g, _ in CASES])
def test_modes(group, expected):
    rng = np.random.default_rng(4)
    modes = ModeDecomposition(group)
    if expected is not None:
        assert [(m.type, m.irrep_dimension, m.multiplicity) for m in modes] == expected
    assert modes.dimension == schur_prediction(modes.components)
    if group.dimension <= 12:
        assert modes.dimension == commutant_dimension(group)
    n = group.dimension
    e = np.hstack([m.basis.reshape(n, -1) for m in modes])
    np.testing.assert_allclose(e.T @ e, np.eye(n), atol=5e-14)
    a, b = rng.normal(size=(2, n, n))
    pa, pb = group.average(a), group.average(b)
    # The blocks are the average, and they multiply like the operators.
    np.testing.assert_allclose(modes.operator(modes.blocks(a)), pa, atol=5e-14)
    np.testing.assert_allclose(modes.operator([x @ y for x, y in zip(modes.blocks(pa), modes.blocks(pb))]), pa @ pb, atol=5e-13)
    for m, block, transposed in zip(modes, modes.blocks(pa), modes.blocks(pa.T)):
        np.testing.assert_allclose(transposed, block.conj().T, atol=1e-13)
        x = rng.normal(size=n)
        np.testing.assert_allclose(m.coordinates(pa @ x), block @ m.coordinates(x), atol=1e-12)
        np.testing.assert_allclose(m.vector(m.coordinates(x)), m.projector @ x, atol=1e-13)
        assert m.coefficients(a).shape == (m.multiplicity, m.multiplicity, int(m.type))
        # The group acts in the same way on every copy.
        for g in group.generators:
            actions = [m.basis[:, k].T @ g @ m.basis[:, k] for k in range(m.multiplicity)]
            np.testing.assert_allclose(actions, [actions[0]] * len(actions), atol=1e-13)


def test_winding_planes_carry_the_known_harmonics():
    group = dual_three_phase()
    assert group.order == 12
    axes = np.deg2rad([0, 120, 240, 30, 150, 270])
    planes = [m.projector for m in ModeDecomposition(group)]
    homes = {k: [round(np.linalg.norm(p @ np.cos(k * (axes - 0.3))) / np.linalg.norm(np.cos(k * (axes - 0.3))), 12) for p in planes]
             for k in (1, 3, 5, 7, 9, 11, 13)}
    assert homes[1] == homes[11] == homes[13] == [1.0, 0.0, 0.0]
    assert homes[3] == homes[9] == [0.0, 1.0, 0.0]
    assert homes[5] == homes[7] == [0.0, 0.0, 1.0]


def test_a_wrong_average_is_found():
    group = cyclic_channel_shift(4)
    group.average = lambda a: a
    with pytest.raises(ValueError):
        ModeDecomposition(group)
