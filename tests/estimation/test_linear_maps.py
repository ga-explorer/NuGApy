"""Fits of linear maps, affine maps, homographies and cameras to simulated measurements."""

import numpy as np
import pytest

import nuga
from nuga.estimation import ProjectiveMapFit, fit_outermorphism
from nuga.filtering import HuberLoss, StudentTLoss, SubspaceStates
from nuga.geometry import PGaGeometricSpace

P3, P2 = PGaGeometricSpace.create(3), PGaGeometricSpace.create(2)
C, S = np.cos(0.4), np.sin(0.4)
ROTATION = np.array([[C, 0.0, S], [0.0, 1.0, 0.0], [-S, 0.0, C]])
CALIBRATION = np.array([[800.0, 3.0, 320.0], [0.0, 780.0, 240.0], [0.0, 0.0, 1.0]])
CAMERA = P3.pinhole_camera(CALIBRATION, ROTATION, [0.3, 0.1, 6.0])
HOMOGRAPHY = P2.homography([[1.1, 0.1, 30.0], [-0.05, 0.9, 10.0], [1e-3, -2e-3, 1.0]])
AFFINE = P3.affine_map([[1.0, 0.2, 0.0], [0.1, -1.5, 0.3], [0.0, 0.4, 0.8]], [1.0, 2.0, 3.0])
MAPS = {"camera": (CAMERA, 1.5), "homography": (HOMOGRAPHY, 100.0), "affine": (AFFINE, 2.0)}


def unit(a):
    return a / np.linalg.norm(a)


def near(a, b, tolerance=1e-9):
    assert np.linalg.norm(np.asarray(a) - np.asarray(b)) <= tolerance * np.linalg.norm(b), (a, b)


def make(name, count, r, noise=0.0, wrong=0):
    f, size = MAPS[name]
    x = r.uniform(-size, size, (count, f.matrix.shape[1] - 1))
    y = f.map_points(x)
    y = y + noise * r.normal(size=y.shape)
    y[:wrong] += 60.0 * noise * r.uniform(-1.0, 1.0, (wrong, y.shape[1]))
    return f, x, y


def fitter(f, **options):
    return ProjectiveMapFit(f.input_space, f.output_space, is_affine=f.is_affine, **options)


@pytest.mark.parametrize("name", MAPS)
def test_exact_points(name):
    f, x, y = make(name, 12, np.random.default_rng(1))
    result = fitter(f).fit(x, y)
    assert result.is_converged and result.error <= 1e-9
    near(unit(result.matrix), unit(f.matrix))


@pytest.mark.parametrize("name", ["camera", "homography"])
def test_exact_lines(name):
    f, x, _ = make(name, 24, np.random.default_rng(2))
    lines = x.reshape(12, 2, -1)
    a, b = f.map_points(lines[:, 0]), f.map_points(lines[:, 1])
    # Two other points of each image line
    measured = np.stack([a - 0.2 * (b - a), a + 0.7 * (b - a)], axis=1)
    result = fitter(f).fit(source_lines=lines, target_lines=measured)
    near(unit(result.matrix), unit(f.matrix))
    assert result.line_residuals.shape == (12, 2) and result.residuals.shape == (0, 2)


@pytest.mark.parametrize("loss,wrong", [(None, 0), (HuberLoss(), 0), (StudentTLoss(), 12)])
@pytest.mark.parametrize("name", MAPS)
def test_the_covariance_agrees_with_the_errors(name, loss, wrong):
    squares, deviations = [], []
    for seed in range(40):
        f, x, y = make(name, 40, np.random.default_rng([3, seed]), 0.01, wrong)
        result = fitter(f, loss=loss, start_count=60).fit(x, y)
        point = np.full(x.shape[1], 0.3 * MAPS[name][1])
        error = result.map.map_points(point) - f.map_points(point)
        squares.append(error @ np.linalg.solve(result.point_covariance(point), error) / error.size)
        deviations.append(result.standard_deviation)
        assert wrong == 0 or np.min(result.weights[:wrong]) < 0.5
    # The mean is 1 if the covariance is right. With a loss it is an approximation.
    assert 0.6 <= np.mean(squares) <= 1.7
    assert np.mean(deviations) == pytest.approx(0.01, rel=0.35)


def test_a_known_standard_deviation():
    f, x, y = make("camera", 6, np.random.default_rng(4), 0.1)
    free, given = fitter(f).fit(x, y), fitter(f, standard_deviation=0.1).fit(x, y)
    near(free.matrix, given.matrix)
    assert given.standard_deviation == 0.1 and np.all(np.isfinite(given.covariance))
    # The norm of the matrix is fixed.
    assert np.linalg.norm(given.covariance @ given.matrix.ravel()) <= 1e-12 * np.linalg.norm(given.covariance)


def test_no_redundancy():
    f, x, y = make("homography", 4, np.random.default_rng(5), 0.1)
    result = fitter(f).fit(x, y)
    assert result.error <= 1e-9 and np.isnan(result.standard_deviation) and np.all(np.isnan(result.covariance))


def test_weights_are_inverse_variances():
    f, x, y = make("affine", 10, np.random.default_rng(6), 0.1)
    doubled = fitter(f, standard_deviation=1.0).fit(np.vstack([x, x[:4]]), np.vstack([y, y[:4]]))
    weighted = fitter(f, standard_deviation=1.0).fit(x, y, weights=[2.0] * 4 + [1.0] * 6)
    near(weighted.matrix, doubled.matrix)
    near(weighted.covariance, doubled.covariance)


def test_data_that_do_not_determine_the_map():
    f, x, _ = make("camera", 12, np.random.default_rng(7))
    x[:, 2] = 1.0
    with pytest.raises(ValueError, match="do not determine"):
        fitter(f).fit(x, f.map_points(x))
    with pytest.raises(ValueError, match="unknown numbers"):
        fitter(f).fit(x[:5], f.map_points(x[:5]))


def test_linear_maps():
    r = np.random.default_rng(8)
    x, y = nuga.EuclideanQuadraticSpace.euclidean(3), nuga.CanonicalQuadraticSpace.euclidean(2)
    a, source = r.normal(size=(2, 3)), r.normal(size=(9, 3))
    target = source @ a.T + 0.01 * r.normal(size=(9, 2))
    result = fit_outermorphism(x, source, target, y)
    near(result.matrix, np.linalg.lstsq(source, target)[0].T)
    variance = np.sum(result.residuals ** 2) / 12.0
    near(result.covariance, np.kron(np.eye(2), variance * np.linalg.inv(source.T @ source)))
    target[0] += 5.0
    near(fit_outermorphism(x, source, target, y, loss=StudentTLoss()).matrix, a, 0.05)


def test_parts_of_projective_maps():
    calibration, rotation, translation = CAMERA.camera_parameters()
    near(calibration, CALIBRATION)
    near(rotation, ROTATION)
    near(translation, [0.3, 0.1, 6.0])
    near(P3.homography(np.eye(4)).compose(AFFINE).linear_part().matrix, AFFINE.matrix[:3, :3])
    motor = P3.translation([1.0, 2.0, 3.0]).compose(P3.euclidean_rotation(ROTATION))
    f = P3.motor_map(motor)
    near(f.try_to_motor().get_similarity_matrix(), motor.get_similarity_matrix())
    assert AFFINE.try_to_motor() is None and CAMERA.try_to_motor() is None
    half = P3.affine_map().interpolate(f, 0.5)
    assert half.is_affine
    near((half @ half).matrix, f.matrix)
    with pytest.raises(ValueError):
        HOMOGRAPHY.linear_part()
    with pytest.raises(ValueError):
        HOMOGRAPHY.camera_parameters()


# ------------------------------------------------------------------------------------------- the images of subspaces


@pytest.mark.parametrize("k", [1, 2])
def test_the_covariance_of_the_image_of_a_blade(k):
    r = np.random.default_rng(6)
    q, p = r.normal(size=(4, 4)), r.normal(size=(3, 3))
    x_space = nuga.SylvesterQuadraticSpace.sylvester(q @ q.T + np.eye(4))
    y_space = nuga.SylvesterQuadraticSpace.sylvester(p @ p.T + np.eye(3))
    matrix, source, deviation = r.normal(size=(3, 4)), r.normal(size=(30, 4)), 0.01
    blade, states = x_space.subspace(r.normal(size=(4, k)), 1.3), SubspaceStates(x_space, k)
    root = 0.004 * r.normal(size=(states.dimension, states.dimension))
    exact, squares, alone = source @ matrix.T, [], []
    for _ in range(400):
        fit = fit_outermorphism(x_space, source, exact + deviation * r.normal(size=(30, 3)), y_space, standard_deviation=deviation)
        true = nuga.Outermorphism.from_matrix(x_space, matrix, y_space)
        seen = states.move(blade, root @ r.normal(size=states.dimension))
        image = fit.subspace_covariance(seen, root @ root.T)
        assert image.mean.is_same_span(fit.map(seen))
        squares.append(image.normalized_error_squared(true(blade)) / image.dimension)
        alone.append(fit.subspace_covariance(blade).normalized_error_squared(true(blade)) / image.dimension)
    assert abs(np.mean(squares) - 1.0) < 0.15 and abs(np.mean(alone) - 1.0) < 0.15


def test_the_covariance_of_the_image_of_a_point_and_a_line():
    f, x, y = make("camera", 20, np.random.default_rng(7), 0.5)
    result, points = fitter(f, standard_deviation=0.5).fit(x, y), np.array([[0.2, 0.3, 0.1], [-0.5, 0.4, 0.6]])
    space = nuga.EuclideanQuadraticSpace.euclidean(4)
    homogeneous = np.column_stack([points, np.ones(2)])
    image = result.subspace_covariance(space.subspace(homogeneous[:1].T))
    # The image point u is (u, 1) as a vector. Its derivative by the coordinates of the subspace gives the known covariance.
    step = 1e-6

    def point(blade):
        h = blade.basis_matrix[:, 0]
        return h[:2] / h[2]

    j = np.column_stack([(point(image.states.move(image.mean, step * e)) - point(image.states.move(image.mean, -step * e))) / (2 * step)
                         for e in np.eye(2)])
    near(j @ image.covariance.matrix @ j.T, result.point_covariance(points[0]), 1e-6)
    line = result.subspace_covariance(space.subspace(homogeneous.T))
    ends = f.map_points(points)
    assert line.dimension == 2 and line.mean.subspace_dimensions == 2
    assert abs(np.linalg.det(np.column_stack([line.mean.basis_matrix, np.append(result.map.map_points(points[1:])[0], 1.0)]))) < 1e-9
    assert line.normalized_error_squared(line.mean.base_space.subspace(np.column_stack([ends, np.ones(2)]).T)) < 20.0


def test_an_unknown_covariance_of_the_map():
    result = fit_outermorphism(nuga.EuclideanQuadraticSpace.euclidean(2), np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="standard deviation"):
        result.subspace_covariance(nuga.EuclideanQuadraticSpace.euclidean(2).subspace(np.eye(2)[:, :1]))
