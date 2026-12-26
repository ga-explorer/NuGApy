"""The shared values of rates in CGA and PGA, fits, geodesics, sensitivity and curved surfaces."""

import numpy as np
import pytest

from nuga.algebra import GeometricAlgebra
from nuga.calculus import ScalarJet, VectorManifold, cos, sin
from nuga.calculus import spaces as qc
from nuga.estimation import TransformationFit, fit_flat, fit_round
from nuga.geometry import CanonicalCGaGeometricSpace, PGaGeometricSpace, WittCGaGeometricSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace

from .test_reference_values import check, load


def carried(rows, rates, space):
    return tuple(qc.VectorTangent(space, x, d) for x, d in zip(rows, rates))


@pytest.mark.parametrize("name,geometry", [("canonical", CanonicalCGaGeometricSpace), ("witt", WittCGaGeometricSpace),
                                           ("pga", PGaGeometricSpace)])
def test_geometry(name, geometry):
    inputs, outputs = load(f"geometry-{name}")
    g, space = geometry.create(3), EuclideanQuadraticSpace.euclidean(3)
    center, direction = (qc.VectorTangent(space, inputs[k][0], inputs["d" + k][0]) for k in "xd")
    numbers, y = inputs["numbers"][0], inputs["y"][0]
    s, t = (ScalarJet.from_rates(numbers[i], [numbers[i + 1]]) for i in (0, 2))
    plane = space.subspace(inputs["a"], 1.0)

    motor = g.screw_motion_3d(center, direction, s, t)
    velocity, body = g.get_velocity(motor), g.get_velocity(motor, in_body=True)
    results = {"linear": velocity.linear, "angular": velocity.angular, "body_linear": body.linear, "body_angular": body.angular,
               "pitch": velocity.pitch, "speed": velocity.angular_speed}
    if name == "pga":
        line = g.decode_line_3d(g.line(center, direction, s))
        hyper_plane = g.decode_hyper_plane(motor.map_subspace(g.hyper_plane(direction, t)))
        results |= {
            "point": g.decode_point(motor.map_subspace(g.point(y))).derivative(),
            "direction": line.direction.derivative(), "moment": line.moment.derivative(),
            "normal": hyper_plane.normal.derivative(), "distance": hyper_plane.origin_distance.derivative()}
    else:
        blade = g.opns_round(center, plane, 2.0 + t * t, 1.5)
        moved = g.loxodromic_transformation(center, direction, s).map_subspace(blade)
        image = g.decode_opns_round(moved)
        results |= {
            "center": image.center.derivative(), "squared_radius": image.squared_radius.derivative(),
            "weight": g.decode_opns_round_weight(moved).derivative(),
            "attitude": image.get_vga_attitude().to_bivector().derivative().coefficients_matrix,
            "distance": g.opns_round_distance_to_point(blade, y + 5.0).derivative()}
    check(outputs, results)


def test_fits():
    inputs, outputs = load("fits")
    source, target, normals = (inputs[k] for k in ("source", "target", "normals"))
    pga, cga = PGaGeometricSpace.create(3), CanonicalCGaGeometricSpace.create(3)
    rigid = TransformationFit(pga, "rigid")
    closed = rigid.points(source, target)
    planes = rigid.points_to_planes(source, target, normals, start=closed.transformation)
    similar = TransformationFit(cga, "similarity").points(source, target)
    first, second, third = (pga.decode_motion(closed.transformation), pga.decode_motion(planes.transformation),
                            cga.decode_motion(similar.transformation))
    check(outputs, {
        "rotation": first.rotation, "translation": first.translation, "error": closed.error,
        "planes_rotation": second.rotation, "planes_translation": second.translation, "planes_error": planes.error,
        "similar_rotation": third.rotation, "similar_translation": third.translation, "similar_scale": third.scaling_factor})


def test_fitted_objects():
    inputs, outputs = load("fitted-objects")
    space = EuclideanQuadraticSpace.euclidean(3)
    plane = fit_flat(carried(inputs["flat"], inputs["rates"], space), 2)
    sphere = fit_round(carried(inputs["ring"], inputs["rates"], space))
    check(outputs, {
        "flat_center": plane.center.derivative(), "flat_attitude": plane.attitude.to_bivector().derivative().coefficients_matrix,
        "flat_error": plane.squared_error.derivative(), "center": sphere.center.value, "center_rate": sphere.center.derivative(),
        "radius": sphere.radius.value, "radius_rate": sphere.radius.derivative()})


def test_geodesics():
    inputs, outputs = load("geodesics")
    space = SylvesterQuadraticSpace.sylvester(inputs["metric"])
    start, target = space.subspace(inputs["a"], 1.0), space.subspace(inputs["b"], 1.0)
    u, v = (space.bivector_from_coefficients_matrix(inputs[k]) for k in "uv")
    moving = qc.SubspaceTangent.from_vectors(list(carried(inputs["a"].T, inputs["da"].T, space)))
    direction = qc.tangent_bivector(start, u)
    y = inputs["y"]
    check(outputs, {
        "logarithm": qc.geodesic_logarithm(start, target).coefficients_matrix,
        "logarithm_rate": qc.geodesic_logarithm(moving, target).derivative().coefficients_matrix,
        "exponential": qc.geodesic_exponential(start, direction).get_bivector_matrix(),
        "transport": qc.parallel_transport(start, direction, qc.tangent_bivector(start, v)).coefficients_matrix,
        "curvature": qc.sectional_curvature(start, u, v),
        "distance_rate": moving.get_geodesic_distance(target).derivative(),
        "exponential_adjoint": qc.exponential_adjoint(u, y), "logarithm_adjoint": qc.logarithm_adjoint(u.exp(), y - y.T),
        "exponential_condition": qc.exponential_condition(u), "logarithm_condition": qc.logarithm_condition(u.exp())})


def test_manifolds():
    inputs, outputs = load("manifolds")
    ga = GeometricAlgebra.from_diagonal([-1.0, 1.0, 1.0, 1.0])
    e = list(ga.vectors(np.eye(4)))
    form, x = inputs["form"], inputs["x"][0]
    a, b = (ga.vector(inputs[k][0]) for k in "ab")
    c = ga.multivector(dict(enumerate(inputs["c"][0].tolist())))
    quadric = VectorManifold.from_equations(
        lambda y: sum(form[i, j] * y[i] * y[j] for i in range(4) for j in range(4))).at(ga.vector(x))
    surface = VectorManifold.from_parametrization(
        lambda u, v: (cos(u) * e[1] + sin(u) * e[2]) * (3.0 + cos(v)) + sin(v) * e[3] + (0.3 * u * v) * e[0], 2).at(x[0], x[1])

    def field(y):
        return y * c * y

    results = {"quadric_normal": quadric.normal.to_array(4)}
    for name, g in (("quadric", quadric), ("surface", surface)):
        values = {"blade": g.tangent_blade, "shape": g.shape_bivector(a), "curvature": g.curvature_bivector(a, b),
                  "mean": g.mean_curvature_vector, "derivative": g.vector_derivative(field), "divergence": g.divergence(field),
                  "curl": g.curl(field), "laplacian": g.laplacian(field)}
        results |= {f"{name}_{key}": value.to_array(4) for key, value in values.items()}
        results |= {f"{name}_sectional": g.sectional_curvature(a, b), f"{name}_ricci": g.ricci_curvature(a, b),
                    f"{name}_scalar": g.scalar_curvature()}
    check(outputs, results)
