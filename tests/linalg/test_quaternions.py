"""Quaternions and dual quaternions, checked against SciPy, 4 × 4 matrices and the geometric algebra."""

import math

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from nuga.algebra import GeometricAlgebra
from nuga.linalg import DualNumber, DualQuaternion as DQ, Quaternion, blend
from nuga.linalg import quaternions as q3

RNG = np.random.default_rng(11)


def random_motion(rng=RNG):
    v = rng.normal(size=3)
    return DQ.motion(rng.normal(size=3), Quaternion.from_axis_angle(v, rng.uniform(0.1, 3)))


@pytest.mark.parametrize("angle", [0.0, 1e-8, 0.7, 3.0, math.pi, 4.0])
def test_axis_angle_matches_scipy(angle):
    axis = np.array([1.0, -2, 0.5])
    q = Quaternion.from_axis_angle(axis, angle)
    unit = axis / np.linalg.norm(axis)
    m = Rotation.from_rotvec(angle * unit).as_matrix()
    np.testing.assert_allclose(q.to_matrix(), m, atol=1e-15)
    np.testing.assert_allclose((q * -3).to_matrix(), m, atol=1e-15)
    assert Quaternion.from_matrix(m).is_same_rotation(q)
    assert Quaternion.from_rotation_vector(angle * unit).is_near(q)
    if angle:
        back, back_axis = q.angle_and_axis()
        assert back == pytest.approx(angle)
        np.testing.assert_allclose(back_axis, unit, atol=1e-7)


def test_matrix_round_trip_for_every_pivot():
    for q in (Quaternion(1, .1, .2, .3), Quaternion(.1, 1, .2, .3), Quaternion(.1, .2, -1, .3), Quaternion(.1, .2, .3, 1)):
        assert Quaternion.from_matrix(q.to_matrix()).is_same_rotation(q, 1e-15)


def test_composition_order():
    a, b = Quaternion.from_axis_angle([0, 0, 1], 0.4), Quaternion.from_axis_angle([1, 2, 0], 1.3)
    v = RNG.normal(size=(4, 3))
    np.testing.assert_allclose(a.then(b).rotate(v), b.rotate(a.rotate(v)), atol=1e-14)
    ypr = Quaternion.from_yaw_pitch_roll(0.3, -0.5, 1.1)
    np.testing.assert_allclose(ypr.to_matrix(), Rotation.from_euler("zxy", [1.1, -0.5, 0.3]).as_matrix(), atol=1e-15)


@pytest.mark.parametrize("b", [[0, 0, 1], [1, 1e-9, 0], [-1, 1e-9, 0], [-1, 0, 0], [1, 0, 0], [-3, 2, 1]])
def test_rotation_between_vectors(b):
    b = np.array(b, dtype=float)
    q = Quaternion.between([2, 0, 0], b)
    assert q.norm == pytest.approx(1)
    np.testing.assert_allclose(q.rotate([1, 0, 0]), b / np.linalg.norm(b), atol=1e-15)


def test_quaternion_algebra():
    i, j, k = Quaternion(0, 1), Quaternion(0, 0, 1), Quaternion(0, 0, 0, 1)
    assert i * j == k and j * k == i and k * i == j and i * i == Quaternion(-1)
    q = Quaternion(1, 2, 3, 4)
    assert (q * q.inverse()).is_near(Quaternion.identity())
    assert (q / q).is_near(Quaternion.identity())
    assert (2 * q).norm == pytest.approx(2 * math.sqrt(30))
    with pytest.raises(ZeroDivisionError):
        Quaternion.zero().inverse()


def test_slerp_moves_at_constant_speed_on_the_short_arc():
    a, b = Quaternion.from_axis_angle([0, 0, 1], 0.2), Quaternion.from_axis_angle([0, 0, 1], 1.4)
    for target in (b, -b):
        assert a.slerp(target, 0.25).is_near(Quaternion.from_axis_angle([0, 0, 1], 0.5), 1e-14)
        assert a.lerp(target, 0.5).is_near(a.slerp(b, 0.5), 1e-14)
    assert a.slerp(a, 0.5).is_near(a)


def test_quaternion_as_rotor():
    ga = GeometricAlgebra.euclidean(3)
    q = Quaternion.from_axis_angle([1, 2, -1], 0.9)
    v = RNG.normal(size=3)
    r = q.to_multivector(ga)
    x = r * ga.vector(*v) * r.reverse()
    expected = ga.vector(*q.rotate(v))
    assert max(map(abs, (x - expected).terms.values()), default=0) < 1e-14


# ---------------------------------------------------------------- dual quaternions

def test_motion_matrix_and_composition():
    a, b = random_motion(), random_motion()
    x = RNG.normal(size=(6, 3))
    np.testing.assert_allclose((a * b).to_matrix(), a.to_matrix() @ b.to_matrix(), atol=1e-14)
    np.testing.assert_allclose(DQ.from_matrix(a.to_matrix()).to_matrix(), a.to_matrix(), atol=1e-14)
    np.testing.assert_allclose(a.transform_points(x), x @ a.to_matrix()[:3, :3].T + a.to_matrix()[:3, 3], atol=1e-14)
    np.testing.assert_allclose(a.inverse().transform_points(a.transform_points(x)), x, atol=1e-14)
    np.testing.assert_allclose(a.transform_point(DQ.point(x[0])).position(), a.transform_points(x[0]), atol=1e-14)
    assert a.is_motion() and (a * 3).normalized().is_motion()
    assert (a * 3).norm().real == pytest.approx(3)


def test_lines_and_planes_move_with_their_points():
    a = random_motion()
    p, q, r = RNG.normal(size=(3, 3))
    line = a.transform_line(DQ.line_through(p, q))
    expected = DQ.line_through(a.transform_points(p), a.transform_points(q))
    np.testing.assert_allclose(line.real.vector, expected.real.vector, atol=1e-14)
    np.testing.assert_allclose(line.dual.vector, expected.dual.vector, atol=1e-14)
    plane = q3.join_line_point(DQ.line_through(p, q), DQ.point(r))
    moved = a.transform_plane(plane)
    for x in (p, q, r):
        assert q3.distance_point_plane(DQ.point(x), plane) < 1e-14
        assert q3.distance_point_plane(DQ.point(a.transform_points(x)), moved) < 1e-14


@pytest.mark.parametrize("angle", [0.0, 1e-9, 1e-3, 0.19, 0.21, 2.0, 3.1])
def test_log_and_exp(angle):
    m = DQ.motion([1, 2, 3], Quaternion.from_axis_angle([1, 1, 0], angle))
    log = m.log()
    np.testing.assert_allclose(log.exp().to_matrix(), m.to_matrix(), atol=1e-13)
    # compare with the matrix exponential of the twist 2·log
    w, v = 2 * log.real.vector, 2 * log.dual.vector
    twist = np.zeros((4, 4))
    twist[:3, :3] = [[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]
    twist[:3, 3] = v
    np.testing.assert_allclose(expm(twist), m.to_matrix(), atol=1e-13)
    np.testing.assert_allclose((m.power(0.5) * m.power(0.5)).to_matrix(), m.to_matrix(), atol=1e-13)


def test_screws():
    axis, point = np.array([1.0, 2, 2]) / 3, np.array([1.0, 0, -1])
    s = DQ.screw(axis, 1.2, 0.5, point)
    p = s.screw_parameters()
    np.testing.assert_allclose(p.axis, axis, atol=1e-14)
    assert (p.angle, p.pitch, p.distance) == pytest.approx((1.2, 0.5, 0.6))
    np.testing.assert_allclose(p.point, point - (point @ axis) * axis, atol=1e-14)
    np.testing.assert_allclose(s.transform_points(point), point + 0.6 * axis, atol=1e-14)
    t = DQ.translation([0, 0, 2]).screw_parameters()
    assert (t.angle, t.pitch, t.distance) == (0, math.inf, 2)


def test_interpolation_of_motions():
    a, b = random_motion(), random_motion()
    for f in (a.sclerp, a.lerp):
        np.testing.assert_allclose(f(b, 0).to_matrix(), a.to_matrix(), atol=1e-13)
        np.testing.assert_allclose(f(b, 1).to_matrix(), b.to_matrix(), atol=1e-13)
        np.testing.assert_allclose(f(-b, 0.3).to_matrix(), f(b, 0.3).to_matrix(), atol=1e-13)
    step = a.sclerp(b, 0.5) * a.inverse()
    np.testing.assert_allclose((step * a.sclerp(b, 0.5)).to_matrix(), b.to_matrix(), atol=1e-13)
    np.testing.assert_allclose(blend([a, a, -a], [1, 2, 3]).to_matrix(), a.to_matrix(), atol=1e-14)


def test_reflections_in_a_plane():
    n, d = np.array([1.0, 2, -2]), 3.0
    plane = DQ.plane(n, d)
    mirror = lambda x: x - 2 * (n @ x + d) / (n @ n) * n
    p, q, r = RNG.normal(size=(3, 3))
    np.testing.assert_allclose(plane.reflect_point(DQ.point(p)).position(), mirror(p), atol=1e-14)
    line = plane.reflect_line(DQ.line_through(p, q))
    for x in (p, q):
        assert q3.distance_point_line(DQ.point(mirror(x)), line) < 1e-13
    other = plane.reflect_plane(q3.join_line_point(DQ.line_through(p, q), DQ.point(r)))
    for x in (p, q, r):
        assert q3.distance_point_plane(DQ.point(mirror(x)), other) < 1e-13


def test_incidence():
    p, q = DQ.point([1, 2, 3], 1), DQ.point([4, 0, 2], 2)
    line = q3.join_points(p, q)
    for x in (p, q):
        assert q3.distance_point_line(x, line) < 1e-14
    a, b = DQ.plane([0, 0, 1], -1), DQ.plane([1, 0, 0], -2)
    axis = q3.meet_planes(a, b)
    assert q3.distance_point_line(DQ.point([2, 7, 1]), axis) < 1e-14
    np.testing.assert_allclose(q3.meet_line_plane(axis, DQ.plane([0, 1, 0], -5)).position(), [2, 5, 1], atol=1e-14)
    with pytest.raises(ValueError):
        q3.meet_line_plane(axis, a)
    foot = q3.meet_line_plane(q3.perpendicular_line(p, b), b).position()
    np.testing.assert_allclose(foot, [2, 2, 3], atol=1e-14)
    assert q3.distance_point_plane(p, q3.perpendicular_plane(p, line)) < 1e-14
    np.testing.assert_allclose(q3.closest_point_to_origin(axis).position(), [2, 0, 1], atol=1e-14)
    np.testing.assert_allclose(q3.closest_point_to_origin(b).position(), [2, 0, 0], atol=1e-14)


def test_distances_between_lines():
    x_axis = DQ.line([1, 0, 0], [0, 0, 0])
    assert q3.distance_line_line(x_axis, DQ.line_through([0, 0, 3], [0, 1, 3])) == pytest.approx(3)
    assert q3.distance_line_line(x_axis, DQ.line_through([5, 3, 4], [4, 3, 4])) == pytest.approx(5)
    assert q3.distance_point_point(DQ.point([2, 0, 0], 2), DQ.point([0, 0, 0])) == pytest.approx(1)


def test_dual_numbers():
    q = random_motion()
    n = q.norm()
    assert n.real == pytest.approx(1) and n.dual == pytest.approx(0, abs=1e-15)
    s = q.scalar_product(q)
    assert s.real == pytest.approx(1) and s.dual == pytest.approx(0, abs=1e-15)
    assert (q * DualNumber(2, 0)).real.norm == pytest.approx(2)
