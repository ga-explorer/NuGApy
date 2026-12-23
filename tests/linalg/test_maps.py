"""Rotations, reflections and scalings stored by planes and directions."""

import math

import numpy as np
import pytest
from scipy.stats import ortho_group, special_ortho_group

from nuga.linalg import (DirectionalScaling, HyperplaneReflection, MapSequence, PlanarRotation, angle_between, half_angle,
                         interpolate_orthonormal_frames)

RNG = np.random.default_rng(7)


@pytest.mark.parametrize("angle", [0.0, 1e-9, 0.3, math.pi / 2, 2.0, math.pi - 1e-9, math.pi, 4.0, 2 * math.pi - 1e-9])
def test_half_angle(angle):
    c, s = half_angle(math.cos(angle), math.sin(angle))
    assert (c, s) == pytest.approx((math.cos(angle / 2), math.sin(angle / 2)), abs=2e-15)


@pytest.mark.parametrize("angle", [1e-12, 1e-6, 1.0, 3.0, math.pi - 1e-6])
def test_angle_between_is_accurate_near_the_ends(angle):
    u = np.array([3.0, 0, 0])
    v = 1e200 * np.array([math.cos(angle), math.sin(angle), 0])
    assert angle_between(u, v) == pytest.approx(angle, rel=1e-9)


@pytest.mark.parametrize("n", [2, 3, 6])
def test_planar_rotation(n):
    a, b = RNG.normal(size=(2, n))
    r = PlanarRotation.from_spanning_vectors(a, b)
    np.testing.assert_allclose(r.apply(a) / np.linalg.norm(a), b / np.linalg.norm(b), atol=1e-14)
    m = r.to_matrix()
    np.testing.assert_allclose(m.T @ m, np.eye(n), atol=1e-14)
    assert np.linalg.det(m) == pytest.approx(1)
    x = RNG.normal(size=(5, n))
    np.testing.assert_allclose(r.apply(x), x @ m.T, atol=1e-14)
    np.testing.assert_allclose(r.inverse().apply(r.apply(x)), x, atol=1e-14)
    np.testing.assert_allclose(r.reflections().to_matrix(), m, atol=1e-14)
    np.testing.assert_allclose(r.apply(x) - x, r.project(r.apply(x) - x), atol=1e-14)


def test_planar_rotation_of_opposite_and_parallel_vectors():
    a = np.array([1.0, 2, 3])
    np.testing.assert_allclose(PlanarRotation.from_spanning_vectors(a, -2 * a).apply(a), -a, atol=1e-14)
    np.testing.assert_allclose(PlanarRotation.from_spanning_vectors(a, 2 * a).to_matrix(), np.eye(3), atol=1e-15)


@pytest.mark.parametrize("n", [3, 4, 7])
def test_interpolation_between_planar_rotations(n):
    a, b, c, d = RNG.normal(size=(4, n))
    p, q = PlanarRotation.from_spanning_vectors(a, b, 0.4), PlanarRotation.from_spanning_vectors(c, d, 1.9)
    np.testing.assert_allclose(p.interpolate_to(q, 0).to_matrix(), p.to_matrix(), atol=1e-13)
    np.testing.assert_allclose(p.interpolate_to(q, 1).to_matrix(), q.to_matrix(), atol=1e-13)
    mid = p.interpolate_to(q, 0.5)
    assert mid.angle == pytest.approx(1.15)
    np.testing.assert_allclose(mid.to_matrix() @ mid.to_matrix().T, np.eye(n), atol=1e-13)


def test_interpolation_when_the_second_axis_is_reversed():
    e = np.eye(3)
    p, q = PlanarRotation(e[0], e[1], 0.5), PlanarRotation(e[0], -e[1], 0.5)
    np.testing.assert_allclose(p.interpolate_to(q, 1).to_matrix(), q.to_matrix(), atol=1e-14)


@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_factorizations_of_orthogonal_matrices(n):
    rotation = special_ortho_group.rvs(n, random_state=1)
    s = MapSequence.rotations(rotation)
    assert len(s) <= n // 2 and not s.swaps_handedness
    np.testing.assert_allclose(s.to_matrix(), rotation, atol=1e-13)
    mirror = rotation @ np.diag([-1.0] + [1.0] * (n - 1))
    for s in (MapSequence.orthogonal(mirror), MapSequence.reflections(mirror)):
        assert s.swaps_handedness and len(s) <= n
        np.testing.assert_allclose(s.to_matrix(), mirror, atol=1e-13)
    assert all(isinstance(m, HyperplaneReflection) for m in s)
    with pytest.raises(ValueError):
        MapSequence.rotations(mirror)
    with pytest.raises(ValueError):
        MapSequence.orthogonal(2 * rotation)


def test_reduced_sequence():
    s = MapSequence(6, [PlanarRotation.from_spanning_vectors(*RNG.normal(size=(2, 6))) for _ in range(9)])
    assert len(s.reduced()) <= 3
    np.testing.assert_allclose(s.reduced().to_matrix(), s.to_matrix(), atol=1e-13)


def test_directional_scalings():
    m = RNG.normal(size=(5, 5))
    s = MapSequence.scalings(m)
    np.testing.assert_allclose(s.to_matrix(), m, atol=1e-13)
    np.testing.assert_allclose(s.inverse().to_matrix(), np.linalg.inv(m), rtol=1e-9)
    assert s.swaps_handedness == (np.linalg.det(m) < 0)
    sym = m + m.T
    s = MapSequence.scalings(sym)
    assert len(s) == 5
    np.testing.assert_allclose(s.to_matrix(), sym, atol=1e-13)
    assert len(MapSequence.scalings(np.eye(4))) == 0
    d = DirectionalScaling([0, 2, 0], 3)
    np.testing.assert_allclose(d.apply([1, 1, 1]), [1, 3, 1])
    with pytest.raises(ZeroDivisionError):
        DirectionalScaling([0, 2, 0], 0).inverse()


@pytest.mark.parametrize("n,k", [(3, 3), (5, 5), (3, 2), (6, 3), (4, 1)])
def test_frame_interpolation(n, k):
    a = special_ortho_group.rvs(n, random_state=2)[:, :k]
    b = special_ortho_group.rvs(n, random_state=3)[:, :k]
    np.testing.assert_allclose(interpolate_orthonormal_frames(a, b, 0), a, atol=1e-13)
    np.testing.assert_allclose(interpolate_orthonormal_frames(a, b, 1), b, atol=1e-13)
    mid = interpolate_orthonormal_frames(a, b, 0.5)
    np.testing.assert_allclose(mid.T @ mid, np.eye(k), atol=1e-13)
    # the same frame does not move, also when it is completed with arbitrary directions
    np.testing.assert_allclose(interpolate_orthonormal_frames(a, a, 0.5), a, atol=1e-7)


def test_frames_of_different_handedness_are_refused():
    with pytest.raises(ValueError):
        interpolate_orthonormal_frames(np.eye(3), np.diag([1.0, 1, -1]), 0.5)
