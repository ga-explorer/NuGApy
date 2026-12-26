"""The symmetry of pose estimates and the best linear part of a function."""

import numpy as np
import pytest

from nuga.filtering import (Gaussian, KalmanFilter, MotorFilter, MotorStates, PoseSymmetry, StateMeasurement, UpdateMode,
                            VectorStates, marker_symmetries)
from nuga.geometry import PGaGeometricSpace

TETRAHEDRON = 2.0 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.0]])
CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1.0)])


def _states(n=3, side="body"):
    return MotorStates(PGaGeometricSpace.create(n), side=side)


def test_symmetries_of_markers():
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    square = np.array([[1, 0], [0, 1], [-1, 0], [0, -1.0]])
    assert [len(marker_symmetries(p)) for p in (TETRAHEDRON, CUBE @ turn, square, square[:1], TETRAHEDRON * [1, 1, 2])] == [24, 48, 8, 2, 8]
    assert len(marker_symmetries(square, "abab")) == 4
    # A square in space also has the reflection at its plane.
    assert len(marker_symmetries(np.column_stack([square, np.zeros(4)]))) == 16
    for r in marker_symmetries(CUBE @ turn):
        images = CUBE @ turn @ r.T
        assert np.max(np.min(np.linalg.norm(images[:, None] - (CUBE @ turn)[None], axis=2), axis=1)) < 1e-14


@pytest.mark.parametrize("side", ["body", "world"])
def test_covariance_of_a_pose(side):
    s = _states(side=side)
    turn, way = np.array([[0, 0, 1.0], [0.6, 0.8, 0], [-0.8, 0.6, 0]]), np.array([1, 2, 3])
    start = Gaussian(s, s.encode(turn, way), 1e4)
    for shift in (np.zeros(3), np.array([1.0, 2.0, 0.0])):
        markers = TETRAHEDRON + shift
        f, symmetry = MotorFilter(start), PoseSymmetry(s, markers)
        if side == "body":
            f.update(f.measurements.points(markers, markers @ turn.T + way, 0.01, seen_from="world"))
        else:
            f.update(f.measurements.points(markers, (markers - way) @ turn, 0.01))
        assert np.allclose(symmetry.center, shift) and symmetry.group.order == 24
        # Position and angles of the centre are two different modes, so they are not correlated.
        assert [(m.irrep_dimension, m.multiplicity) for m in symmetry.modes] == [(3, 1), (3, 1)]
        assert np.array_equal(symmetry.pattern, np.eye(6, dtype=bool))
        p = symmetry.center_covariance(f.covariance)
        assert symmetry.defect(f.covariance) < 1e-6
        # Four markers with the variance 0.01, and Σ |p|² − p pᵀ = 32.
        assert np.allclose(np.diag(p.matrix), [0.0025] * 3 + [0.01 / 32.0] * 3, rtol=1e-4)
        assert np.allclose(symmetry.average(f.covariance).matrix, f.covariance.matrix, atol=1e-8)
        # Seen from another point than the centre, they are correlated.
        assert (np.abs(f.covariance.matrix[:3, 3:]).max() > 1e-4) == bool(np.any(shift))


def test_patterns_of_other_markers():
    s = _states()
    # Without a symmetry every entry can be different from zero.
    assert np.all(PoseSymmetry(s, np.random.default_rng(3).normal(size=(5, 3))).pattern)
    # A square with the normal vector z: the errors of the position in the plane, along z, the tilt and the rotation in the plane.
    square = PoseSymmetry(s, [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    assert np.array_equal(square.pattern, np.eye(6, dtype=bool)) and [m.irrep_dimension for m in square.modes] == [1, 1, 2, 2]
    # A pyramid has no reflection at the plane of its base, so tilt and sideways motion are correlated.
    pyramid = PoseSymmetry(s, [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1]])
    assert sorted((m.irrep_dimension, m.multiplicity) for m in pyramid.modes) == [(1, 1), (1, 1), (2, 2)]
    assert len(PoseSymmetry(_states(2), np.eye(2)).rotations) == 4


def _amplifier(z):
    """The travelling-wave tube of Example C.12."""
    z = z[0] + 1j * z[1]
    p = abs(z) ** 2
    y = 2.1587 * z / (1 + 1.1517 * p) * np.exp(1j * 4.0033 * p / (1 + 9.104 * p))
    return np.array([y.real, y.imag])


def test_best_linear_part():
    # Example C.12: |gain| of the amplifier for a complex Gaussian input.
    for power, expected, ratio in ((0.01, 2.109, 28.1), (0.1, 1.777, 17.0), (0.3, 1.365, 11.9)):
        part = Gaussian.vector([0, 0], 0.5 * power).best_linear_part(_amplifier, order=40)
        g = part.gain
        assert abs(g[0, 0] - g[1, 1]) < 1e-14 and abs(g[0, 1] + g[1, 0]) < 1e-14
        assert abs(np.hypot(g[0, 0], g[1, 0]) - expected) < 2e-3
        assert abs(10.0 * np.log10(part.linear_share / (1.0 - part.linear_share)) - ratio) < 0.1
        assert np.allclose(part.covariance.matrix, g @ g.T * 0.5 * power + part.distortion.matrix, atol=1e-15)
    # Polynomials are exact: for x³, the best line is 3 σ² x, and the mean of x⁶ is 15 σ⁶.
    cube = Gaussian.vector([0], 0.7).best_linear_part(lambda x: x ** 3, order=4)
    assert abs(cube.gain[0, 0] - 2.1) < 1e-13 and abs(cube.covariance.matrix[0, 0] - 15 * 0.7 ** 3) < 1e-12
    assert abs(cube.linear_share - 9 / 15) < 1e-13
    # Two channels with a common phase and correlated amplitudes.
    random = np.random.default_rng(4)
    q = random.normal(size=(2, 2)) + 1j * random.normal(size=(2, 2))
    root = np.block([[q.real, -q.imag], [q.imag, q.real]])
    j = np.kron([[0, -1], [1, 0]], np.eye(2))

    def mix(x):
        z = x[:2] + 1j * x[2:]
        y = z * np.tanh(np.abs(z[::-1]) ** 2)
        return np.concatenate([y.real, y.imag])

    g = Gaussian.vector(np.zeros(4), root @ root.T).best_linear_part(mix).gain
    assert np.max(np.abs(g @ j - j @ g)) < 1e-14


def test_map_quadrature():
    # An angle with a large error, where the mean of the cosine is e^{−σ²/2}.
    g = Gaussian.vector([0.3], 1.0)
    f = lambda x: np.array([np.cos(x[0]), np.sin(x[0])])  # noqa: E731
    exact = np.exp(-0.5) * np.array([np.cos(0.3), np.sin(0.3)])
    assert np.max(np.abs(g.map_quadrature(f, order=12).mean - exact)) < 1e-9 < np.max(np.abs(g.map_unscented(f).mean - exact))
    flat = Gaussian.vector([1.0, 2.0], np.array([[1.0, 1.0], [1.0, 1.0]]))
    points, weights, _ = flat.quadrature_points(3)
    assert len(points) == 3 and abs(np.sum(weights) - 1.0) < 1e-15
    assert np.allclose(flat.map_quadrature(lambda x: x).covariance.matrix, 1.0, atol=1e-14)
    with pytest.raises(ValueError):
        Gaussian.vector(np.zeros(9), 1.0).quadrature_points(8)


def test_update_with_quadrature():
    s = VectorStates(2)
    start = Gaussian(s, [1.0, 0.5], [0.3, 0.2])
    # A linear measurement gives the exact filter.
    h = np.array([[1.0, 2.0]])
    results = []
    for mode in (UpdateMode.QUADRATURE, UpdateMode.SINGLE_STEP):
        f = KalmanFilter(start, mode)
        f.predict(lambda x: x, 0.1, quadrature_order=3 if mode is UpdateMode.QUADRATURE else None)
        f.update(StateMeasurement.vector(lambda x: h @ x, [2.5], 0.1))
        results.append(f)
    assert np.allclose(results[0].mean, results[1].mean, atol=1e-13)
    assert np.allclose(results[0].covariance.matrix, results[1].covariance.matrix, atol=1e-13)
    assert abs(results[0].log_likelihood - results[1].log_likelihood) < 1e-12
    # The prediction of |x|² has the mean and the variance of the exact distribution, which the sigma points do not have.
    m = StateMeasurement.vector(lambda x: np.array([x[0] ** 2 + x[1] ** 2]), [2.0], 0.0)
    f = KalmanFilter(start, "quadrature")
    result = f.update(m)
    variance = 4 * (1 * 0.3 + 0.25 * 0.2) + 2 * (0.09 + 0.04)
    assert np.allclose(result.innovation, 2.0 - (1.25 + 0.5)) and np.allclose(abs(result.normalized_innovation), 0.25 / np.sqrt(variance))
    assert len(f.smooth()) == 1
