"""The examples of the API Guide about outermorphisms, with simulated data."""

import numpy as np

from nuga import EuclideanQuadraticSpace, Outermorphism, SylvesterQuadraticSpace
from nuga.estimation import ProjectiveMapFit
from nuga.filtering import Gaussian, MotorFilter, MotorStates, StudentTLoss
from nuga.geometry import PGaGeometricSpace
from nuga.outermorphisms import OutermorphismKind
from nuga.symmetry.transforms import ClarkeTransform


def test_voltage_and_current():
    angle = 0.7 - 2 * np.pi / 3 * np.arange(3)
    u, i = 325 * np.cos(angle), 10 * np.cos(angle - np.pi / 6)
    clarke = ClarkeTransform(3).get_plane_outermorphism()
    bivector = clarke.input_space.bivector_from_outer_product(u, i)
    image = clarke.map_bivector(bivector)
    active, reactive = 1.5 * 3250 * np.cos(np.pi / 6), 1.5 * 3250 * np.sin(np.pi / 6)
    assert abs(clarke.map_vector(u) @ clarke.map_vector(i) - active) <= 1e-9
    assert abs(image.magnitude() - reactive) <= 1e-9 and abs(bivector.magnitude() - reactive) <= 1e-9
    other = clarke.input_space.bivector_from_outer_product(u, i + 2.0)
    assert other.magnitude() > 2700 and abs(clarke.map_bivector(other).magnitude() - reactive) <= 1e-9


def test_a_pose_from_points_and_lines():
    space = PGaGeometricSpace.create(3)
    poses, rng = MotorStates(space), np.random.default_rng(4)
    camera = space.pinhole_camera([[800, 0, 320], [0, 800, 240], [0, 0, 1]])
    points = rng.uniform([-2, -2, 6], [2, 2, 10], (8, 3))
    corners, edges = rng.uniform([-2, -2, 6], [2, 2, 10], (8, 3)), rng.normal(size=(8, 3))
    r, t, _ = poses.decode(poses.exp([0.05, -0.1, 0.08, 0.3, -0.2, 0.1]))

    def see(x):
        return camera.map_points((x - t) @ r) + 0.5 * rng.normal(size=(8, 2))

    seen, starts, ends = see(points), see(corners), see(corners + 0.4 * edges)
    seen[3] += [60, -40]  # a wrong match
    f = MotorFilter(Gaussian(poses, poses.exp(np.zeros(6)), poses.covariance_of(0.5, 0.2)), loss=StudentTLoss())
    f.update(f.measurements.camera_lines(camera, corners, edges, starts, ends, 0.25))
    weights = f.update(f.measurements.camera_points(camera, points, seen, 0.25)).weights
    assert weights[3] < 0.01 < np.min(np.delete(weights, 3))
    assert np.linalg.norm(poses.decode(f.mean)[1] - t) <= 0.05


def test_the_parts_of_a_deformation():
    f = Outermorphism.from_matrix(EuclideanQuadraticSpace.euclidean(2), [[1.2, 0.5], [0.0, 0.9]])
    assert np.allclose(f.singular_value_decomposition().singular_values, [1.3709, 0.7878], atol=1e-4)
    parts = f.polar_decomposition()
    turn = parts.isometry.to_similitude()
    assert abs(np.degrees(turn.get_primary_rotation_angle()) - 13.3925) < 1e-4
    assert OutermorphismKind.ROTATION in parts.isometry.classify()
    velocity = f.log()
    assert abs(np.exp(velocity.trace()) - 1.08) < 1e-13 and abs(f.determinant() - 1.08) < 1e-14
    half = velocity.exp(0.5)
    assert np.allclose((half @ half).matrix, f.matrix, atol=1e-14)


def test_measurements_with_different_weights():
    measured = SylvesterQuadraticSpace.sylvester(np.diag([1 / 0.1**2, 1 / 0.1**2, 1 / 1.0**2]))
    a = np.array([[1.0, 0], [1, 1], [0, 1]])
    f, z = Outermorphism.from_matrix(EuclideanQuadraticSpace.euclidean(2), a, measured), np.array([1.0, 3.0, 5.0])
    w = np.diag([100.0, 100.0, 1.0])
    assert np.allclose(f.pseudoinverse().map_vector(z), np.linalg.solve(a.T @ w @ a, a.T @ w @ z), atol=1e-12)


def test_the_calibration_of_a_camera():
    space, image = PGaGeometricSpace.create(3), PGaGeometricSpace.create(2)
    true = space.pinhole_camera([[800, 0, 320], [0, 800, 240], [0, 0, 1]], translation=[0.1, -0.2, 6])
    corners = [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    points = np.array(corners + [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    seen = np.round(true.map_points(points))
    seen[3] += [40, -25]  # a wrong match
    fit = ProjectiveMapFit(space, image, loss=StudentTLoss()).fit(points, seen)
    camera = fit.map.camera_parameters()
    assert np.allclose(camera.calibration, [[800, 0, 320], [0, 800, 240], [0, 0, 1]], atol=2.0)
    assert np.allclose(camera.translation, [0.1, -0.2, 6], atol=0.02)
    assert fit.weights[3] < 0.001 < np.min(np.delete(fit.weights, 3)) and 0.2 < fit.standard_deviation < 0.4
