"""The shared values of the decompositions, generators and fits of outermorphisms."""

import numpy as np

from nuga.estimation import ProjectiveMapFit, fit_outermorphism
from nuga.filtering import HuberLoss, StudentTLoss
from nuga.geometry import PGaGeometricSpace
from nuga.outermorphisms import OuterDerivation, Outermorphism
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace

from .test_outermorphism_reference_values import projector
from .test_reference_values import check, load


def test_functions():
    inputs, outputs = load("outermorphism-functions")
    x, y = (SylvesterQuadraticSpace.sylvester(inputs[k]) for k in ("metric_in", "metric_out"))
    e = EuclideanQuadraticSpace.euclidean(4)
    f, g = Outermorphism.from_matrix(x, inputs["a"], y), Outermorphism.from_matrix(e, inputs["square"], x)
    h = Outermorphism.from_matrix(e, inputs["square"])
    svd, polar, blade = f.singular_value_decomposition(), g.polar_decomposition(), x.subspace(inputs["plane"])
    restriction = f.restrict(blade).matrix
    rotation = OuterDerivation.from_bivector(h.skew_bivector()).exp()
    check(outputs, {
        "singular_values": svd.singular_values,
        "principal_plane": projector(svd.input_subspace(2)),
        "largest_gain": svd.largest_gain(2),
        "isometry": polar.isometry.matrix,
        "stretch": polar.stretch.matrix,
        "output_stretch": polar.output_stretch().matrix,
        "pseudoinverse": f.pseudoinverse().matrix,
        "low_rank": f.low_rank_approximation(2).matrix,
        "condition_number": g.condition_number(),
        "volume_factor": f.volume_factor(blade),
        "restriction": restriction @ restriction.T,
        "adjugate": h.adjugate().matrix,
        "characteristic": h.characteristic_coefficients(),
        "trace": h.trace(),
        "symmetric": h.symmetric_part().matrix,
        "nearest_similitude": h.nearest_similitude().get_similarity_matrix(),
        "log_determinant": h.sign_and_log_determinant()[1],
        "kinds": [m.classify().value for m in (
            f, h, rotation, Outermorphism.subspace_projection(blade), Outermorphism.hyperplane_reflection(e, inputs["a"][0]),
            Outermorphism.scaling(e, -2.0))],
    })


def test_generators():
    inputs, outputs = load("outermorphism-generators")
    space = CanonicalQuadraticSpace.from_signature(3, 1, 0)
    d, e = (OuterDerivation.from_matrix(space, inputs[k]) for k in "ab")
    f = d.exp()
    polar = f.polar_decomposition()
    check(outputs, {
        "exponential": f.matrix,
        "long_exponential": d.exp(9.0).matrix,
        "logarithm": f.log().matrix,
        "fractional_power": f.fractional_power(0.3).matrix,
        "interpolation": f.interpolate(e.exp(), 0.25).matrix,
        "commutator": d.commutator(e).matrix,
        "compound": d.compound_matrix(2),
        "symmetric": d.symmetric_part().matrix,
        "skew": d.skew_bivector().coefficients_matrix,
        "flow": OuterDerivation.from_bivector(d.skew_bivector()).exp().matrix,
        "bivector": d.map_bivector(space.bivector_from_coefficients_matrix(inputs["c"])).coefficients_matrix,
        "isometry": polar.isometry.matrix,
        "stretch": polar.stretch.matrix,
    })


def test_fits():
    inputs, outputs = load("outermorphism-fits")
    space, plane, e = PGaGeometricSpace.create(3), PGaGeometricSpace.create(2), EuclideanQuadraticSpace.euclidean(3)
    x, image, affine = inputs["x"], inputs["image"], inputs["affine"]
    lines, seen = (np.stack([inputs[a], inputs[b]], axis=1) for a, b in (("starts", "ends"), ("first", "last")))
    camera = ProjectiveMapFit(space, plane)
    results = {
        "camera": camera.fit(x, image),
        "lines": camera.fit(x, image, lines, seen),
        "huber": ProjectiveMapFit(space, plane, loss=HuberLoss()).fit(x, inputs["wrong"]),
        "student": ProjectiveMapFit(space, plane, loss=StudentTLoss(3)).fit(x, inputs["wrong"]),
        "affine": ProjectiveMapFit(space, is_affine=True).fit(x, affine),
        "vectors": fit_outermorphism(e, x, affine),
    }
    actual = {}
    for name, result in results.items():
        a = result.matrix
        actual |= {
            f"{name}_matrix": a / (np.linalg.norm(a) * np.sign(a[-1, -1])),
            f"{name}_sigma": result.standard_deviation,
            f"{name}_weights": result.weights,
            f"{name}_residuals": result.residuals,
        }
    parts = results["camera"].map.camera_parameters()
    actual |= {
        "camera_covariance": results["camera"].point_covariance([0.3, 0.2, -0.1]),
        "calibration": parts.calibration,
        "rotation": parts.rotation,
        "translation": parts.translation,
    }
    # The iterations stop far below the noise, but above the rounding errors.
    check(outputs, actual, 1e-7)
