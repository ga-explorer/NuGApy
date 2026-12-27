"""Outermorphisms in PGA, vector signals and filters. The data of all tests is simulated."""

import numpy as np
import pytest

from nuga.filtering import Covariance, Gaussian, HuberLoss, MotorFilter, MotorStates
from nuga.geometry import PGaGeometricSpace, PGaProjectiveMap
from nuga.outermorphisms import Outermorphism
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.symmetry.transforms import ClarkeTransform

from .test_outermorphisms import near, same_blade

K = np.array([[800.0, 2.0, 320.0], [0.0, 780.0, 240.0], [0.0, 0.0, 1.0]])


@pytest.fixture
def r():
    return np.random.default_rng(11)


@pytest.fixture
def p():
    return PGaGeometricSpace.create(3)


def rotation(r, n=3):
    q = np.linalg.qr(r.normal(size=(n, n)))[0]
    return q * np.sign(np.linalg.det(q)) if n % 2 else q


@pytest.fixture
def camera(p, r):
    return p.pinhole_camera(K, rotation(r), [0.1, -0.2, 6.0])


# --------------------------------------------------------------------------------------------------------------- PGA

@pytest.mark.parametrize("n", [2, 3, 4])
def test_affine_maps_of_points_and_planes(n, r):
    p = PGaGeometricSpace.create(n)
    a, t = r.normal(size=(n, n)), r.normal(size=n)
    f = p.affine_map(a, t)
    x, y = r.normal(size=(2, n))
    assert f.is_affine
    near(f.map_points(x), a @ x + t)
    same_blade(f.map_flat(p.point(x, 1.3)), p.point(a @ x + t, 1.3))
    same_blade(f.map_dual_flat(p.dual_point(x)), p.dual_point(a @ x + t))
    near(p.decode_direction(f.map_flat(p.direction(y))), a @ y)
    # Three points of a plane stay on it.
    normal = r.normal(size=n)
    image = p.decode_hyper_plane(f.map_flat(p.hyper_plane(normal, 0.7)))
    x = x - normal * (normal @ x + 0.7) / (normal @ normal)
    assert abs(image.normal @ (a @ x + t) + image.origin_distance) <= 1e-10
    line = f.map_flat(p.line(x, y))
    same_blade(line, p.line(a @ x + t, a @ y))
    same_blade(line.hodge_dual(), f.map_dual_flat(p.dual_line(x, y)))
    same_blade(f.inverse().map_flat(line), p.line(x, y))
    same_blade(f.pull_back_flat(f.map_flat(p.point(x))) * (1 / np.linalg.det(a)), p.point(x), 1e-9)


def test_the_motor_map_agrees_with_the_motor(p, r):
    motor = p.translation(r.normal(size=3)).compose(p.euclidean_rotation(rotation(r)))
    f = p.motor_map(motor)
    x, d = r.normal(size=(2, 3))
    for flat in (p.point(x), p.line(x, d), p.hyper_plane(d, 0.4)):
        same_blade(f.map_flat(flat), motor.map_subspace(flat))


def test_homographies(r):
    p = PGaGeometricSpace.create(2)
    h = np.eye(3) + 0.2 * r.normal(size=(3, 3))
    f, g = p.homography(h), p.homography(np.linalg.inv(h))
    x, y = r.normal(size=(2, 2))
    u, v = f.map_points(np.array([x, y]))
    z = h @ np.append(x, 1.0)
    near(u, z[:2] / z[2])
    near(p.decode_point(f.map_flat(p.point(x))), u)
    line = p.decode_hyper_plane(f.map_flat(p.line(x, y - x)))
    for w in (u, v):
        assert abs(line.normal @ w + line.origin_distance) <= 1e-10
    near((g @ f).matrix, np.eye(3))
    near((g @ f).map_points(x), x)
    with pytest.raises(ValueError):
        p.homography(np.ones((3, 3)))


def test_the_camera(p, camera, r):
    image = camera.output_space
    x, d = r.normal(size=3), r.normal(size=3)
    h = camera.matrix @ np.append(x, 1.0)
    u, v = camera.map_points(np.array([x, x + d]))
    near(u, h[:2] / h[2])
    near(camera.depths(x), [h[2]])
    point = camera.map_flat(p.point(x))
    near(image.decode_point(point), u)
    same_blade(point, image.point(u, h[2]))
    line = image.decode_hyper_plane(camera.map_flat(p.line(x, d)))
    for w in (u, v):
        assert abs(line.normal @ w + line.origin_distance) <= 1e-9 * np.linalg.norm(w)
    same_blade(camera.map_flat(p.line(x, d)).hodge_dual(), camera.map_dual_flat(p.dual_line(x, d)))
    # The line of sight of the image point goes through the point and the centre.
    sight = p.decode_flat(camera.pull_back_flat(image.point(u)), x)
    near(sight.center, x, 1e-9)
    near(p.decode_flat(camera.pull_back_flat(image.point(u)), camera.center()).center, camera.center(), 1e-9)
    near(camera.matrix @ np.append(camera.center(), 1.0) + 1.0, np.ones(3), 1e-9)
    # The plane of the image line contains the line and the centre.
    plane = p.decode_hyper_plane(camera.pull_back_flat(image.line(u, v - u)))
    for w in (x, x + d, camera.center()):
        assert abs(plane.normal @ w + plane.origin_distance) <= 1e-9 * max(1.0, np.linalg.norm(w))
    same_blade(camera.pull_back_dual_flat(image.dual_line(u, v - u)), camera.pull_back_flat(image.line(u, v - u)).hodge_dual())
    # The centre has no image.
    assert abs(camera.map_flat(p.point(camera.center())).weight) <= 1e-9 or camera.map_flat(p.point(camera.center())).is_zero()


def test_camera_errors(p, camera):
    with pytest.raises(ValueError):
        p.pinhole_camera(np.eye(2))
    with pytest.raises(ValueError):
        p.pinhole_camera(np.diag([1.0, 1.0, 0.0]))
    with pytest.raises(ValueError):
        p.affine_map(np.eye(3)).center()
    with pytest.raises(ValueError):
        camera.inverse()
    with pytest.raises(ValueError):
        camera @ camera


def test_a_motor_and_a_camera(p, r):
    motor = p.translation(r.normal(size=3)).compose(p.euclidean_rotation(rotation(r)))
    camera = p.pinhole_camera(K, None, [0.0, 0.0, 8.0])
    moved = camera @ p.motor_map(motor)
    assert isinstance(moved, PGaProjectiveMap)
    x = r.normal(size=3)
    near(moved.map_points(x), camera.map_points(p.motor_map(motor).map_points(x)))


# ----------------------------------------------------------------------------------------------------------- signals

@pytest.mark.parametrize("n", [3, 5, 6])
def test_the_reduced_clarke_transform(n, r):
    clarke = ClarkeTransform(n)
    f = clarke.get_plane_outermorphism()
    x = EuclideanQuadraticSpace.euclidean(n)
    assert f.rank == 2 * clarke.pair_count
    u, i = r.normal(size=(2, n))
    c = f.matrix
    b = f(x.vector(u).ga_op(x.vector(i)))
    same_blade(b, f.output_space.vector(c @ u).ga_op(f.output_space.vector(c @ i)))
    near(f(x.bivector_from_coefficients_matrix(np.outer(u, i) - np.outer(i, u))).coefficients_matrix, np.outer(c @ u, c @ i) - np.outer(c @ i, c @ u))
    # Signals of the planes keep their power and the size of their bivector.
    u, i = c.T @ (c @ u), c.T @ (c @ i)
    near((c @ u) @ (c @ i), u @ i)
    near(f(x.vector(u).ga_op(x.vector(i))).magnitude(), x.vector(u).ga_op(x.vector(i)).magnitude())
    near(f.transpose()(c @ u), u)
    near(clarke.get_plane_outermorphism(1).matrix, clarke.matrix[1:3])
    for bad in ((0,), (1, 1), (clarke.pair_count + 1,)):
        with pytest.raises(ValueError):
            clarke.get_plane_outermorphism(*bad)


# ----------------------------------------------------------------------------------------------------------- filters

def test_a_covariance_maps_with_an_outermorphism(r):
    f = Outermorphism.from_matrix(EuclideanQuadraticSpace.euclidean(4), r.normal(size=(2, 4)), EuclideanQuadraticSpace.euclidean(2))
    a = r.normal(size=(4, 4))
    near(Covariance(a).map(f).matrix, f.matrix @ a @ a.T @ f.matrix.T)


def _scene(p, r, count=8):
    s = MotorStates(p)
    pose = s.exp(np.array([0.3, -0.2, 0.25, 0.4, -0.1, 0.2]))
    return s, pose, r.uniform(-1.5, 1.5, (count, 3)), r.normal(size=(count, 3))


def _sensor(s, pose, frame):
    r, t, _ = s.decode(pose)
    return (lambda x: (x - t) @ r) if frame == "body" else (lambda x: x @ r.T + t)


@pytest.mark.parametrize("frame", ["body", "world"])
def test_the_rates_of_camera_measurements(p, r, frame):
    s, pose, x, d = _scene(p, r)
    camera = p.pinhole_camera(K, rotation(r), [0.0, 0.0, 7.0])
    f = MotorFilter(Gaussian(s, pose, 1.0))
    seen = _sensor(s, pose, frame)
    starts, ends = camera.map_points(seen(x)), camera.map_points(seen(x + d)) + 3.0
    measurements = (f.measurements.camera_points(camera, x, starts + 5.0, 1.0, frame),
                    f.measurements.camera_lines(camera, x, d, starts + 5.0, ends, 1.0, frame))
    for m in measurements:
        residual, rates = m.linearize(s, pose)
        near(m.residual(pose), residual)
        h = 1e-6
        numeric = np.column_stack([(m.residual(s.move(pose, -h * e)) - m.residual(s.move(pose, h * e))) / (2 * h) for e in np.eye(6)])
        near(rates, numeric, 1e-7)
    # Exact image points have no residual, wherever they are on the line.
    exact = f.measurements.camera_lines(camera, x, d, camera.map_points(seen(x + 0.3 * d)), camera.map_points(seen(x - 0.2 * d)), 1.0, frame)
    assert np.max(np.abs(exact.residual(pose))) <= 1e-8


@pytest.mark.parametrize("loss", [None, HuberLoss()])
def test_a_pose_from_image_points_and_lines(p, r, loss):
    s, pose, x, d = _scene(p, r, 12)
    camera = p.pinhole_camera(K, None, [0.0, 0.0, 7.0])
    seen = _sensor(s, pose, "body")
    noise = 0.5
    points = camera.map_points(seen(x)) + noise * r.normal(size=(12, 2))
    starts = camera.map_points(seen(x)) + noise * r.normal(size=(12, 2))
    ends = camera.map_points(seen(x + d)) + noise * r.normal(size=(12, 2))
    if loss is not None:
        points[0] += 150.0  # a wrong match
    f = MotorFilter(Gaussian(s, s.exp(np.zeros(6)), 0.5), loss=loss)
    f.update(f.measurements.camera_points(camera, x, points, noise**2))
    f.update(f.measurements.camera_lines(camera, x, d, starts, ends, noise**2))
    error = s.difference(pose, f.mean)
    sigma = np.sqrt(np.diag(f.covariance.matrix))
    assert np.max(np.abs(error)) <= 0.01 and np.all(np.abs(error) <= 5 * sigma)


def test_camera_measurement_errors(p, r):
    s, pose, x, d = _scene(p, r)
    f = MotorFilter(Gaussian(s, pose, 1.0))
    with pytest.raises(ValueError):
        f.measurements.camera_points(np.eye(3), x, np.zeros((8, 2)), 1.0)
    camera = p.pinhole_camera(K)
    m = f.measurements.camera_lines(camera, np.zeros((1, 3)), d[:1], np.zeros((1, 2)), np.ones((1, 2)), 1.0)
    with pytest.raises(ValueError, match="no image"):
        m.residual(s.exp(np.zeros(6)))
