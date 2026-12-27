"""The results that NuGApy and the C# library NuGA.NET must share.

``reference-values.json`` is written by the C# test ``NuGA.NET.Tests/CrossLanguage/ReferenceValueTests.cs``. It holds
the inputs and the C# results; every value is a list of rows. A complex value has its real rows first, then its
imaginary rows.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from nuga import calculus as gc
from nuga import symmetry
from nuga.algebra import GeometricAlgebra
from nuga.calculus import spaces as qc
from nuga.geometry.canonical_cga import CanonicalCGaGeometricSpace
from nuga.linalg import DualQuaternion, Quaternion
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace

CASES = json.loads((Path(__file__).parent / "reference-values.json").read_text(encoding="utf-8"))


def load(name):
    case = CASES[name]
    return tuple({key: np.array(rows) for key, rows in case[part].items()} for part in ("Inputs", "Outputs"))


def check(outputs, results, tolerance=1e-10):
    assert set(outputs) == set(results)
    for key, expected in outputs.items():
        actual = results[key]
        if isinstance(actual, Quaternion):
            actual = actual.to_array()
        elif isinstance(actual, DualQuaternion):
            actual = np.vstack([actual.real.to_array(), actual.dual.to_array()])
        actual = np.atleast_2d(np.asarray(actual))
        if np.iscomplexobj(actual):
            actual = np.vstack([actual.real, actual.imag])
        assert actual.shape == expected.shape, key
        scale = max(1.0, np.abs(expected).max())
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance * scale, err_msg=key)


def make_space(family, signature, metric):
    p, q, r = (int(x) for x in signature)
    if family == "euclidean":
        return EuclideanQuadraticSpace.euclidean(p)
    if family == "witt":
        return WittQuadraticSpace.witt(p, q)
    if family == "sylvester":
        return SylvesterQuadraticSpace.sylvester(metric)
    return CanonicalQuadraticSpace.from_signature(p, q, r)


@pytest.mark.parametrize("family", ["canonical", "euclidean", "witt", "degenerate", "sylvester"])
def test_quadratic_spaces(family):
    inputs, outputs = load(f"space-{family}")
    space = make_space(family, inputs["signature"][0], inputs["metric"])
    assert space.signature == tuple(inputs["signature"][0])
    a, b, x, frame = inputs["a"], inputs["b"], inputs["x"][0], inputs["frame"]
    plane = space.subspace(a, 1.5)
    bivector = space.bivector_from_coefficients_matrix(inputs["c"])
    isometry = bivector.exp_as_matrix()
    similitude = space.similitude_from_bivector(bivector, 2.0)
    outer = plane.ga_op(space.subspace(b)).basis_matrix
    complement = plane.complement().basis_matrix
    check(outputs, {
        "projection": plane.project_vector(x),
        "plane_magnitude_squared": plane.magnitude_squared(),
        "plane_matrix": plane.get_bivector_matrix(),
        "outer_projector": outer @ outer.T,
        "complement_projector": complement @ complement.T,
        "exp": isometry,
        "similarity": similitude.get_similarity_matrix(),
        "log": similitude.get_logarithm_bivector().coefficients_matrix,
        "frame_image": space.get_optimal_frame_isometry_matrix(frame, isometry @ frame) @ frame,
    })


def test_conformal_round():
    inputs, outputs = load("conformal-round")
    cga = CanonicalCGaGeometricSpace.create(3)
    attitude = EuclideanQuadraticSpace.euclidean(3).subspace(inputs["directions"])
    blade = cga.opns_round(inputs["center"][0], attitude, 1.3, 2.0)
    decoded = cga.decode_opns_round(blade)
    check(outputs, {
        "center": decoded.center,
        "squared_radius": decoded.squared_radius,
        "magnitude_squared": blade.magnitude_squared(),
        "attitude": cga.decode_opns_blade_cga_attitude(blade).get_bivector_matrix(),
        "point": cga.point(inputs["point"][0]).to_vector(),
    })


@pytest.mark.parametrize("name", ["canonical", "dense"])
def test_multivectors(name):
    inputs, outputs = load(f"multivectors-{name}")
    ga = GeometricAlgebra.from_metric(inputs["metric"])
    n = len(inputs["metric"])
    a, b = (ga.multivector(dict(enumerate(inputs[k][0].tolist()))) for k in "ab")
    check(outputs, {key: [getattr(a, key)(b).terms.get(i, 0.0) for i in range(1 << n)] for key in outputs})


def test_quaternions():
    inputs, outputs = load("quaternions")
    q = Quaternion.from_axis_angle(inputs["axis"][0], 1.1)
    q2 = Quaternion.from_axis_angle(inputs["axis2"][0], 2.3)
    v = inputs["v"][0]
    check(outputs, {
        "q": q, "product": q * q2, "rotated": q.rotate(v), "first_then_second": q.then(q2).rotate(v),
        "slerp": q.slerp(q2, 0.3), "yaw_pitch_roll": Quaternion.from_yaw_pitch_roll(0.3, -0.5, 1.1),
    })


def test_dual_quaternions():
    inputs, outputs = load("dual-quaternions")
    axis, axis2, v, t1, t2 = (inputs[k][0] for k in ("axis", "axis2", "v", "t1", "t2"))
    m = DualQuaternion.motion(t1, Quaternion.from_axis_angle(axis, 1.1))
    m2 = DualQuaternion.motion(t2, Quaternion.from_axis_angle(axis2, 2.3))
    check(outputs, {
        "motion": m, "product": m * m2, "log": m.log(), "power": m.power(0.4), "inverse": m.inverse(),
        "sclerp": m.sclerp(m2, 0.3), "point": m.transform_points(v), "vector": m.transform_vectors(v),
        "line": m.transform_line(DualQuaternion.line(v, np.cross(v, t1))),
        "plane": m.transform_plane(DualQuaternion.plane(axis, 0.7)),
        "screw": DualQuaternion.screw(axis, 1.1, 0.5, t1),
    })


def test_symmetry_operators():
    inputs, outputs = load("symmetry")
    u, z = (inputs[k][0] + 1j * inputs[k][1] for k in "uz")
    x, a, n = inputs["samples"], inputs["a"], len(u)
    groups, operators = symmetry.groups, symmetry.operators
    split = symmetry.polarization.polarization(u)
    kernel, signal = inputs["kernel"].T, inputs["x"].T     # time first in Python
    check(outputs, {
        "sequences": symmetry.SequenceTransform(n).analyze(u),
        "clarke": symmetry.ClarkeTransform(n).analyze(u),
        "plus": split.plus.phasor, "minus": split.minus.phasor,
        "cyclic": operators.project(a, groups.cyclic_phase_shift(n)),
        "dihedral": operators.project(a, symmetry.dihedral.dihedral_phase_shift(n)),
        "dihedral_quarter_turn": operators.project(a, symmetry.dihedral.dihedral_phase_shift_with_quarter_turn(n)),
        "torus": operators.project(a, groups.tops_torus(n)),
        "rotations": operators.project(a, groups.special_orthogonal(2 * n)),
        "dimensions": [symmetry.commutant_dimension(g) for g in (
            groups.cyclic_phase_shift(n), symmetry.dihedral.dihedral_phase_shift(n),
            groups.cyclic_phase_shift_with_quarter_turn(n), groups.quarter_turn(n))],
        "joint_dft": symmetry.joint_dft(x),
        "analytic": symmetry.analytic_signal(x),
        "hilbert": symmetry.hilbert(x),
        "rotating_frame": symmetry.RotatingFrameOperator.from_dq_gains(len(z), 2, 1.5, -0.5).apply(z),
        "steered": symmetry.SteeredConvolution(kernel, symmetry.steered.minimal_rotor).apply(signal).T,
        "steered_algebra": symmetry.SteeredConvolution(kernel, symmetry.steered.left_multiplication).apply(signal).T,
    })


@pytest.mark.parametrize("family", ["canonical", "euclidean", "witt", "degenerate", "sylvester"])
def test_space_calculus(family):
    inputs, outputs = load(f"calculus-{family}")
    space = make_space(family, inputs["signature"][0], inputs["metric"])
    x, dx = inputs["x"][0], inputs["dx"][0]

    def blade(name):
        columns = zip(inputs[name].T, inputs["d" + name].T)
        return qc.SubspaceTangent.from_vectors([qc.VectorTangent(space, v, d) for v, d in columns])

    def span(t):
        half = t.derivative().basis_rate @ t.value.basis_matrix.T
        return half + half.T

    a, b, vector = blade("a"), blade("b"), qc.VectorTangent(space, x, dx)
    bivector = qc.BivectorTangent(space.bivector_from_coefficients_matrix(inputs["c"]), inputs["dc"])
    turn = bivector.exp().with_scaling_factor(vector[0] + 3.0)
    results = {
        "blade": a.to_bivector().derivative().coefficients_matrix,
        "outer_span": span(a.ga_op(vector.to_subspace())),
        "contraction": a.left_contraction(b).to_vector().derivative(),
        "scalar_product": a.inner_product(space.subspace(inputs["b"][:, :2])).derivative(),
        "projection": a.project_vector(vector).derivative(),
        "reflection": b.reflect_vector(vector).derivative(),
        "similarity": turn.derivative().similarity_matrix_rate(),
        "log": turn.get_logarithm_bivector().derivative().coefficients_matrix,
        "image_vector": turn.map_vector(vector).derivative(),
        "image_blade": turn.map_subspace(a).to_bivector().derivative().coefficients_matrix,
        "euclidean_gradient": qc.gradient(lambda v: v.norm_squared() * v[0], x, space=space, pairing="euclidean"),
        "divergence": qc.divergence(lambda v: v * v.norm_squared(), x, space=space),
    }
    if "curl" in outputs:
        results["curl"] = qc.curl(lambda v: v * v[1], x, space=space).coefficients_matrix
    check(outputs, results)


def test_multivector_calculus():
    inputs, outputs = load("calculus-multivectors")
    ga = GeometricAlgebra.from_metric(inputs["metric"])
    n = len(inputs["metric"])
    x, a, b = (ga.multivector(dict(enumerate(inputs[k][0].tolist()))) for k in "xab")
    v = ga.vector(inputs["v"][0])
    results = {
        "product": gc.differential(lambda y: y * b * y, x, a),
        "inverse": gc.differential(lambda y: y.inverse(), x, a),
        "second_inverse": gc.higher_differential(lambda y: y.inverse(), x, a, 2),
        "exp": gc.differential(lambda y: (y * 0.25).exp(), x, a),
        "derivative": gc.derivative(lambda y: y * b * y, x),
        "adjoint": gc.adjoint(lambda y: y * y, x, b),
        "vector_derivative": gc.vector_derivative(lambda y: y * b * y, v),
        "laplacian": gc.laplacian(lambda y: y * b * y, v),
    }
    check(outputs, {key: value.to_array(n) for key, value in results.items()})
