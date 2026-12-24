"""Regression tests for the accuracy of the quadratic spaces (the counterpart of the C# ``AccuracyTests``).

Each limit is a small multiple of the rounding error of the inputs. Version 0.5.0 exceeded these limits by several
orders of magnitude, or stopped with an exception.
"""

import math

import numpy as np
import pytest

from nuga.geometry.canonical_cga import CanonicalCGaGeometricSpace
from nuga.geometry.witt_cga import WittCGaGeometricSpace
from nuga.kernels.determinants import DeterminantData
from nuga.kernels.orthogonal import log_of_orthogonal
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.grassmann import GrassmannSpace


def random_rotation(rng, n):
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def relative_error(actual, expected):
    return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


@pytest.mark.parametrize("distance", [1.0, 1e3, 1e5])
@pytest.mark.parametrize("space_class", [CanonicalCGaGeometricSpace, WittCGaGeometricSpace])
def test_rounds_far_from_the_origin_keep_center_and_radius(space_class, distance):
    rng = np.random.default_rng(1)
    n = 3
    space, euclidean = space_class.create(n), EuclideanQuadraticSpace.euclidean(n)
    for trial in range(60):
        direction = rng.standard_normal(n)
        center = direction * (distance / np.linalg.norm(direction))
        squared_radius = 0.5 + rng.random()
        directions = np.linalg.qr(rng.standard_normal((n, 1 + trial % n)))[0]
        # A rounding error of the coordinates moves the round by about distance·ε. If the attitude is nearly orthogonal
        # to the centre, then the orthonormal basis of the blade contains a point that is farther away.
        cosine = np.linalg.norm(directions.T @ center) / distance
        limit = 4e-14 * distance * (1 + 1 / max(cosine, 1 / distance))

        blade = space.opns_round(center, euclidean.subspace(directions), squared_radius)
        decoded = space.decode_opns_round(blade)
        assert np.linalg.norm(decoded.center - center) <= limit
        assert abs(decoded.squared_radius - squared_radius) <= limit * distance


@pytest.mark.parametrize("angle", [1e-2, 1e-3])
def test_projection_fixes_subspaces_near_the_radical(angle):
    rng = np.random.default_rng(2)
    space = CanonicalQuadraticSpace.from_signature(3, 0, 2)
    for _ in range(100):
        basis = rng.standard_normal((5, 2))
        basis[:3] *= angle  # two vectors at a small angle to the radical span(e₄, e₅)
        condition = np.linalg.cond(basis[:3]) * np.linalg.cond(basis[3:])
        if condition > 100:
            continue
        projection = space.subspace(basis).get_projection_matrix()
        assert relative_error(projection @ basis, basis) <= 1e-14 * condition / angle


@pytest.mark.parametrize("angle", [1e-9, 1e-3, 1.0, math.pi - 1e-3, math.pi - 1e-9])
@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_rotation_logarithm_keeps_the_angle(n, angle):
    rng = np.random.default_rng(3)
    for _ in range(20):
        frame = random_rotation(rng, n)
        u, v = frame[:, 0], frame[:, 1]
        generator = np.outer(v, u) - np.outer(u, v)
        plane = np.outer(u, u) + np.outer(v, v)
        rotation = np.eye(n) + math.sin(angle) * generator - 2 * math.sin(angle / 2) ** 2 * plane
        logarithm = log_of_orthogonal(rotation)
        # A rounding error ε of the rotation changes the logarithm by about ε.
        assert np.linalg.norm(logarithm - angle * generator) <= 1e-14 * n
        assert np.array_equal(logarithm, -logarithm.T)


def test_logarithm_of_a_reflection_raises():
    with pytest.raises(ValueError):
        log_of_orthogonal(np.diag([1.0, 1.0, -1.0, 1.0]))


@pytest.mark.parametrize("rapidity", [1e-8, 1e-3, 1.0, 10.0])
def test_boost_logarithm_keeps_the_rapidity(rapidity):
    c, s = math.cosh(rapidity), math.sinh(rapidity)
    space = CanonicalQuadraticSpace.from_signature(1, 1)
    logarithm = space.bivector_isometry_generator_matrix_from_rotor_matrix(np.array([[c, s], [s, c]]))
    assert abs(logarithm[1, 0] - rapidity) <= 1e-14 * rapidity
    assert abs(logarithm[0, 1] - rapidity) <= 1e-14 * rapidity


@pytest.mark.parametrize("orthonormal", [False, True])
@pytest.mark.parametrize("space_class", [EuclideanQuadraticSpace, CanonicalQuadraticSpace])
def test_align_bases_returns_the_map(space_class, orthonormal):
    rng = np.random.default_rng(4)
    for n in range(2, 7):
        space = space_class.euclidean(n)
        for k in range(1, n + 1):
            source = rng.standard_normal((n, k))
            if orthonormal:
                source = np.linalg.qr(source)[0]
            target = random_rotation(rng, n) @ source
            limit = 1e-14 * n * np.linalg.cond(source)
            aligned, isometry = space.align_bases(source, target)
            assert relative_error(aligned, target) <= limit
            assert relative_error(isometry @ source, target) <= limit
            assert relative_error(isometry.T @ isometry, np.eye(n)) <= 1e-14 * n


def test_reciprocal_basis_of_nearly_dependent_vectors():
    basis = np.random.default_rng(5).standard_normal((6, 3))
    basis[:, 2] = basis[:, 0] + 1e-6 * basis[:, 2]
    reciprocal = EuclideanQuadraticSpace.euclidean(6).get_reciprocal_frame(basis)
    # The condition number is about 1e6, so a method that inverts the Gram matrix has an error of about 1e-4.
    assert np.linalg.norm(reciprocal.T @ basis - np.eye(3)) <= 1e-8


@pytest.mark.parametrize("exponent", [-290, -170, 0, 155, 300])
def test_determinants_of_huge_and_tiny_matrices(exponent):
    unit = np.random.default_rng(6).standard_normal((5, 5))
    data = DeterminantData.from_square_matrix(unit * 10.0 ** exponent)
    # The determinant itself overflows or underflows; its sign and logarithm do not.
    sign, logarithm = np.linalg.slogdet(unit)
    assert data.sign == sign
    assert data.log_abs == pytest.approx(logarithm + 5 * exponent * math.log(10), rel=1e-13, abs=1e-12)


def plane_coefficients(blade):
    a, b = blade.basis_matrix.T
    return blade.weight * (np.outer(a, b) - np.outer(b, a))


def test_hyperplane_operations_in_a_grassmann_space():
    rng = np.random.default_rng(3)
    basis, normal = rng.standard_normal((5, 2)), rng.standard_normal(5)
    blade = GrassmannSpace.grassmann(5).subspace(basis)
    unit = normal / np.linalg.norm(normal)
    for factor, result in ((2.0, blade.reflect_in_hyper_plane(normal)), (1.0, blade.project_on_hyper_plane(normal))):
        expected = GrassmannSpace.grassmann(5).subspace(basis - factor * np.outer(unit, unit @ basis))
        assert np.allclose(plane_coefficients(result), plane_coefficients(expected), rtol=0, atol=1e-13)
