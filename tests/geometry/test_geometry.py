"""Tests for the ``nuga.geometry`` port (C# ``Geometry`` folder) and its validators.

The unit tests check a few closed-form facts directly; the suite tests run the Python ports of the C#
geometry validators (``Validations/Geometry``) with small trial counts. Every suite is expected to pass
without exceptions; the C# test bugs fixed in the ports are listed in PORTING_NOTES.md.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from nuga.geometry import (
    AffineSubspace, CanonicalCGaGeometricSpace, CGaBladeKind, PGaGeometricSpace, WittCGaGeometricSpace,
)

SPACES = (CanonicalCGaGeometricSpace, WittCGaGeometricSpace)


@pytest.fixture(autouse=True)
def _quiet():
    warnings.filterwarnings("ignore", category=RuntimeWarning)


# ------------------------------------------------------------------------------------------------------
# Closed-form checks
# ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("space_class", SPACES)
@pytest.mark.parametrize("n", (2, 3, 5))
def test_points_are_null_and_inner_product_is_distance(space_class, n):
    rng = np.random.default_rng(n)
    space = space_class.create(n)
    metric = space.minkowski_space_base
    x, y = rng.normal(size=n), rng.normal(size=n)
    p, q = space.point(x).to_vector(), space.point(y).to_vector()
    assert abs(metric.inner_product(p, p)) < 1e-12
    assert math.isclose(-2.0 * metric.inner_product(p, q), float(np.dot(x - y, x - y)), rel_tol=1e-12)


@pytest.mark.parametrize("space_class", SPACES)
@pytest.mark.parametrize("n", (2, 3, 4))
def test_round_encode_decode(space_class, n):
    rng = np.random.default_rng(10 + n)
    space = space_class.create(n)
    euclidean = space.euclidean_space_base
    center = rng.normal(size=n) * 3.0
    attitude = euclidean.subspace(rng.normal(size=(n, n - 1)))
    for squared_radius in (2.5, -2.5):
        for encode, decode in ((space.opns_round, space.decode_opns_blade), (space.ipns_round, space.decode_ipns_blade)):
            components = decode(encode(center, attitude, squared_radius))
            assert components.kind == CGaBladeKind.ROUND
            assert np.allclose(components.center, center, atol=1e-10)
            assert math.isclose(components.squared_radius, squared_radius, rel_tol=1e-10)


@pytest.mark.parametrize("space_class", SPACES)
def test_hyper_sphere_and_plane_containment(space_class):
    rng = np.random.default_rng(3)
    space = space_class.create(3)
    center = rng.normal(size=3)
    normal = rng.normal(size=3)
    normal /= np.linalg.norm(normal)
    sphere = space.ipns_hyper_sphere(center, 4.0)
    assert space.ipns_round_contains_point(sphere, center + 2.0 * normal)
    assert not space.ipns_round_contains_point(sphere, center)
    plane = space.ipns_hyper_plane(normal, 1.5)
    assert space.ipns_flat_contains_point(plane, 1.5 * normal)
    assert math.isclose(space.ipns_flat_distance_to_point(plane, center), abs(normal @ center - 1.5), rel_tol=1e-10)


@pytest.mark.parametrize("n", (2, 3, 4))
def test_witt_and_canonical_versors_agree_on_points(n):
    rng = np.random.default_rng(20 + n)
    canonical, witt = CanonicalCGaGeometricSpace.create(n), WittCGaGeometricSpace.create(n)
    t, c, x = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    for name, args in (("translation", (t,)), ("transversion", (0.1 * t,)), ("scaling", (c, 1.7)),
                       ("spherical_inversion", (c, 2.0)), ("hyper_plane_reflection", (t, 0.4)),
                       ("point_reflection", (c,))):
        images = []
        for space in (canonical, witt):
            versor = getattr(space, name)(*args)
            mapped = versor.map_subspace(space.point(x))
            images.append(space.decode_ipns_blade(mapped).center)
        assert np.allclose(images[0], images[1], atol=1e-9), name


def test_affine_subspace_projection_and_distance():
    from nuga.spaces.euclidean import EuclideanQuadraticSpace

    metric = EuclideanQuadraticSpace.euclidean(3)
    plane = AffineSubspace.create_from_points(metric, [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0]),
                                                       np.array([0.0, 1.0, 1.0])], 2)
    point = np.array([0.3, -0.2, 4.0])
    assert np.allclose(plane.project(point), [0.3, -0.2, 1.0])
    assert plane.contains(np.array([5.0, 7.0, 1.0]))
    assert not plane.contains(point)


@pytest.mark.parametrize("n", (2, 3))
def test_pga_translation_moves_points(n):
    rng = np.random.default_rng(30 + n)
    pga = PGaGeometricSpace.create(n)
    t, x = rng.normal(size=n), rng.normal(size=n)
    mapped = pga.translation(t).map_subspace(pga.point(x))
    expected = pga.point(x + t)
    assert mapped.subspace_dimensions == expected.subspace_dimensions
    qm, qe = mapped.basis_matrix, expected.basis_matrix
    assert np.allclose(qm @ (qm.T @ qe), qe, atol=1e-10)  # same subspace


# ------------------------------------------------------------------------------------------------------
# Ported C# geometry validators
# ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("space_class", SPACES)
def test_cga_geometric_space_validations(space_class):
    from nuga.validations.cga_geometric_space_validations import CGaGeometricSpaceValidations

    assert CGaGeometricSpaceValidations(space_class).run(2, 4) == []


def test_canonical_cga_validations():
    from nuga.validations.canonical_cga_validations import CanonicalCGaValidations

    assert CanonicalCGaValidations().run(4, 6, repeats=2) == []


@pytest.mark.parametrize("module,cls", (("canonical_cga_accuracy", "CanonicalCGaAccuracyEvaluator"),
                                        ("witt_cga_accuracy", "WittCGaAccuracyEvaluator")))
@pytest.mark.parametrize("n", (2, 3, 4))
def test_cga_accuracy_evaluators(module, cls, n):
    import importlib

    evaluator = getattr(importlib.import_module(f"nuga.validations.{module}"), cls)(n, trials=5)
    evaluator.run_full_benchmark()
    assert evaluator.results
    assert [r.name for r in evaluator.failures()] == []


@pytest.mark.parametrize("n", (2, 3))
def test_cga_implementation_comparison(n):
    from nuga.validations.cga_implementation_comparison import CGaImplementationComparisonEvaluator

    evaluator = CGaImplementationComparisonEvaluator(n, trials=5)
    evaluator.run_full_comparison()
    assert len(evaluator.results) == 16
    assert evaluator.failures() == []


# ---------------------------------------------------------------- PGA versors (CSHARP_UPDATES item 11)
def _pga_locate(blade, n):
    """Euclidean point of a PGA point blade: the common solution of its hyperplanes n·x + δ = 0."""
    q = blade.get_basis_matrix()
    return np.linalg.lstsq(q[:n, :].T, -q[n, :], rcond=None)[0]


def _rodrigues(axis, angle):
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def test_pga_rigid_motions_match_their_euclidean_maps():
    pga = PGaGeometricSpace.create(3)
    x = np.array([0.3, -0.7, 1.1])
    p = np.array([1.0, 2.0, -1.0])
    d = np.array([0.2, -0.4, 1.0])
    ang = 0.7
    r = _rodrigues(d, ang)
    d_unit = d / np.linalg.norm(d)
    cases = [
        (pga.point_reflection(p), 2 * p - x),
        (pga.euclidean_rotation_around_axis_3d(p, d, ang), p + r @ (x - p)),
        (pga.screw_motion_3d(p, d, ang, 2.0), p + r @ (x - p) + 2.0 * d_unit),
        (pga.line_reflection_3d(p, d), p + _rodrigues(d, math.pi) @ (x - p)),
    ]
    for motion, expected in cases:
        np.testing.assert_allclose(_pga_locate(motion.map_subspace(pga.point(x)), 3), expected, atol=1e-9)
    pga2 = PGaGeometricSpace.create(2)
    image = pga2.euclidean_rotation_around_point_2d(np.array([1.0, 1.0]), math.pi / 2).map_subspace(pga2.point(np.array([2.0, 1.0])))
    np.testing.assert_allclose(_pga_locate(image, 2), [1.0, 2.0], atol=1e-12)


def test_pga_motor_to_align_planes_and_look_at():
    pga = PGaGeometricSpace.create(3)
    rng = np.random.default_rng(3)
    for trial in range(50):
        na = rng.standard_normal(3)
        na /= np.linalg.norm(na)
        nb = -na if trial % 5 == 0 else rng.standard_normal(3)
        nb /= np.linalg.norm(nb)
        da, db = 3.0 * rng.standard_normal(2)
        image = pga.motor_to_align_planes(na, da, nb, db).map_subspace(pga.hyper_plane(na, da)).to_vector()
        np.testing.assert_allclose(image / np.linalg.norm(image[:3]), np.r_[nb, db], atol=1e-9)
    position, target, up = np.array([-1.0, 0.5, 2.0]), np.array([3.0, -2.0, 7.0]), np.array([0.2, 1.0, 0.3])
    motor = pga.motor_look_at_3d(position, target, up)
    forward = (target - position) / np.linalg.norm(target - position)
    np.testing.assert_allclose(_pga_locate(motor.map_subspace(pga.point(np.array([0.0, 0.0, -1.0]))), 3), position + forward, atol=1e-12)


def test_pga_motor_bivector_round_trip():
    pga = PGaGeometricSpace.create(3)
    for motor in (pga.euclidean_rotation_around_axis_3d(np.array([1.0, 2.0, -1.0]), np.array([0.2, 0.1, 1.0]), 0.6),
                  pga.translation(np.array([1.0, -2.0, 0.5]))):
        again = pga.motor_from_bivector(pga.bivector_from_motor(motor))
        np.testing.assert_allclose(again.get_isometry_matrix(), motor.get_isometry_matrix(), atol=1e-9)
    screw = pga.screw_motion_3d(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.6, 1.0)
    with pytest.raises(ValueError):
        pga.bivector_from_motor(screw)
    half = pga.motor_interpolate(pga.translation(np.zeros(3)), screw, 0.5)
    np.testing.assert_allclose((half * half).get_isometry_matrix(), screw.get_isometry_matrix(), atol=1e-9)


def test_versors_from_quaternion_objects():
    from nuga.geometry import DualQuaternion as MotionPair
    from nuga.linalg import DualQuaternion, Quaternion

    turn = Quaternion.from_axis_angle([1.0, 2.0, 2.0], 0.7)
    motion = DualQuaternion.motion([1.0, -2.0, 0.5], turn)
    pair = MotionPair.from_rotation_translation(turn, [1.0, -2.0, 0.5])
    x = np.array([0.3, -1.1, 2.0])
    pga = PGaGeometricSpace.create(3)
    np.testing.assert_allclose(pga.euclidean_rotation_from_quaternion_3d(turn).get_similarity_matrix()[:3, :3], turn.to_matrix(),
                               atol=1e-14)
    for space in (CanonicalCGaGeometricSpace.create(3), WittCGaGeometricSpace.create(3)):
        for versor in (space.motor_from_dual_quaternion_3d(motion), space.motor_from_dual_quaternion_3d(pair),
                       space.pga_motor_from_dual_quaternion_3d(motion)):
            y = space.decode_ipns_hyper_sphere_center(versor.map_subspace(space.point(x)))
            np.testing.assert_allclose(y, motion.transform_points(x), atol=1e-13)
    np.testing.assert_allclose(pga.motor_from_dual_quaternion_3d(motion).get_similarity_matrix(),
                               pga.motor_from_dual_quaternion_3d(pair).get_similarity_matrix(), atol=1e-14)


@pytest.mark.parametrize("distance", [0.0, 1.0, 100.0, 1000.0])
@pytest.mark.parametrize("space_class", [CanonicalCGaGeometricSpace, WittCGaGeometricSpace])
def test_scaling_about_a_far_centre(space_class, distance):
    space = space_class.create(3)
    rng = np.random.default_rng(8)
    for factor in (0.02, 0.5, 1.7, 40.0):
        center = np.array([2.0, -1.0, 2.0]) * distance / 3.0
        x = center + rng.normal(size=3)
        expected = center + factor * (x - center)
        for versor in (space.scaling(center, factor), space.dilation(factor, center)):
            y = space.decode_ipns_hyper_sphere_center(versor.map_subspace(space.point(x)))
            # The square of the distance is a coordinate of a conformal point.
            np.testing.assert_allclose(y, expected, atol=2e-12 * (1.0 + np.linalg.norm(center) + np.linalg.norm(expected)) ** 2)
