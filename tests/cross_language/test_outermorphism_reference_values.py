"""The shared values of outermorphisms, projective maps and cameras."""

import numpy as np

from nuga.filtering import Gaussian, HuberLoss, MotorFilter, MotorStates, StudentTLoss
from nuga.geometry import PGaGeometricSpace
from nuga.outermorphisms import Outermorphism
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace
from nuga.symmetry.transforms import ClarkeTransform

from .test_reference_values import check, load


def projector(blade):
    return blade.basis_matrix @ blade.basis_matrix.T


def blade_matrix(blade):
    """A 2-blade as its skew matrix, which does not depend on the basis."""
    u, v = blade.basis_matrix.T
    return blade.weight * (np.outer(u, v) - np.outer(v, u))


def test_maps_between_spaces():
    inputs, outputs = load("outermorphism-map")
    space, output = CanonicalQuadraticSpace.from_signature(3, 1, 0), EuclideanQuadraticSpace.euclidean(3)
    f = Outermorphism.from_matrix(space, inputs["a"], output)
    check(outputs, {
        "vector": f.map_vector(inputs["x"][0]),
        "blade": blade_matrix(f.map_subspace(space.subspace(inputs["plane"], 1.5))),
        "bivector": f.map_bivector(space.bivector_from_coefficients_matrix(inputs["c"])).coefficients_matrix,
        "adjoint": f.adjoint().matrix,
        "compound": f.compound_matrix(2),
        "kernel": projector(f.kernel()),
        "pull_back": projector(f.pull_back(output.subspace(inputs["target"]))),
    })


def test_operators():
    inputs, outputs = load("outermorphism-operator")
    space, x = CanonicalQuadraticSpace.from_signature(3, 1, 0), inputs["x"][0]
    f, blade = Outermorphism.from_matrix(space, inputs["a"]), space.subspace(inputs["plane"])
    similitude = space.similitude_from_bivector(space.bivector_from_coefficients_matrix(inputs["c"]), 2.0)
    check(outputs, {
        "determinant": f.determinant(),
        "inverse": f.inverse().matrix,
        "power": f.power(3).matrix,
        "normal": f.map_hyperplane_normal(x),
        "dual_blade": blade_matrix(f.map_dual_subspace(blade)),
        "hyperplane_reflection": Outermorphism.hyperplane_reflection(space, x).matrix,
        "projection": Outermorphism.subspace_projection(blade).matrix,
        "rejection": Outermorphism.subspace_rejection(blade).matrix,
        "reflection": Outermorphism.subspace_reflection(blade).matrix,
        "similitude": Outermorphism.from_similitude(similitude).matrix,
        "coordinates": Outermorphism.change_of_coordinates(space, WittQuadraticSpace.witt(3, 1)).matrix,
    })


def test_projective_maps():
    inputs, outputs = load("outermorphism-projective")
    p, x, d = PGaGeometricSpace.create(3), inputs["x"][0], inputs["d"][0]
    camera = p.pinhole_camera(inputs["calibration"], None, inputs["translation"][0])
    line = camera.output_space.decode_hyper_plane(camera.map_flat(p.line(x, d)))
    sign = np.sign(line.normal[0])
    check(outputs, {
        "homography": p.homography(inputs["h"]).map_points(x),
        "image": camera.map_points(x),
        "depth": camera.depths(x),
        "center": camera.center(),
        "line_normal": sign * line.normal,
        "line_distance": sign * line.origin_distance,
        "clarke": ClarkeTransform(6).get_plane_outermorphism(1).matrix,
    })


def test_cameras():
    inputs, outputs = load("outermorphism-cameras")
    x, d, points, starts, ends = (inputs[k] for k in ("x", "d", "points", "starts", "ends"))
    p = PGaGeometricSpace.create(3)
    s, camera, results = MotorStates(p), p.pinhole_camera(inputs["calibration"], None, [0.0, 0.0, 7.0]), {}
    for name, loss in {"normal": None, "huber": HuberLoss(), "student": StudentTLoss(3)}.items():
        f = MotorFilter(Gaussian(s, s.exp(np.zeros(6)), 0.1), loss=loss)
        seen_points = f.measurements.camera_points(camera, x, points, 0.36)
        seen_lines = f.measurements.camera_lines(camera, x, d, starts, ends, 0.36)
        if loss is None:
            results |= {"points_residual": seen_points.residual(f.mean), "lines_residual": np.abs(seen_lines.residual(f.mean))}
        f.update(seen_lines)
        f.update(seen_points)
        rotation, translation, _ = s.decode(f.mean)
        results |= {f"{name}_rotation": rotation, f"{name}_translation": translation, f"{name}_covariance": f.covariance.matrix}
    check(outputs, results)
