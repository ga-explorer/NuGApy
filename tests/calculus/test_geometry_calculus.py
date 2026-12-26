"""Rates through the CGA and PGA classes against differences, and the new PGA decoders."""

import math

import numpy as np
import pytest

import nuga.calculus as gc
from nuga.algebra import GeometricAlgebra
from nuga.algebra.conformal import ConformalSpace
from nuga.calculus import ScalarJet
from nuga.calculus import spaces as qc
from nuga.calculus.spaces import operators
from nuga.geometry import CanonicalCGaGeometricSpace, CGaBladeComponents, PGaGeometricSpace, WittCGaGeometricSpace

GEOMETRIES = {"pga": PGaGeometricSpace, "canonical": CanonicalCGaGeometricSpace, "witt": WittCGaGeometricSpace}
CGA = ("canonical", "witt")


# ------------------------------------------------------------------------------------- numbers that describe a result


def _form(shape):
    return np.random.default_rng(5).normal(size=shape)


def numbers_of(x) -> np.ndarray:
    """Numbers that do not depend on the basis that a blade stores."""
    if isinstance(x, CGaBladeComponents):
        x = (x.get_vga_attitude(), x.get_vga_normal(), x.center, x.squared_radius)
    if isinstance(x, tuple):
        return np.concatenate([numbers_of(y) for y in x])
    if hasattr(x, "basis_matrix"):
        q = x.basis_matrix
        volume = np.linalg.det(_form(q.shape).T @ q) if q.shape[1] else 1.0
        return np.append((q @ q.T).ravel(), x.weight * volume)
    if hasattr(x, "get_similarity_matrix"):
        return np.asarray(x.get_similarity_matrix()).ravel()
    return np.atleast_1d(np.asarray(x, dtype=float)).ravel()


def values_of(x) -> np.ndarray:
    if isinstance(x, CGaBladeComponents):
        x = (x.get_vga_attitude(), x.get_vga_normal(), x.center, x.squared_radius)
    if isinstance(x, tuple):
        return np.concatenate([values_of(y) for y in x])
    return numbers_of(x.value if hasattr(x, "value") else x)


def rates_of(x) -> np.ndarray:
    """The rates of :func:`numbers_of`."""
    if isinstance(x, CGaBladeComponents):
        x = (x.get_vga_attitude(), x.get_vga_normal(), x.center, x.squared_radius)
    if isinstance(x, tuple):
        return np.concatenate([rates_of(y) for y in x])
    if isinstance(x, qc.SubspaceTangent):
        q, n, rho = x.value.basis_matrix, x.basis_rates[0], x.weight_rates[0]
        volume = 1.0
        if q.shape[1]:
            s = _form(q.shape).T @ q
            volume = np.linalg.det(s)
            rho = rho + np.trace(np.linalg.solve(s, _form(q.shape).T @ n))
        return np.append((n @ q.T + q @ n.T).ravel(), x.value.weight * volume * rho)
    if isinstance(x, qc.SimilitudeTangent):
        return (x._velocity @ x.value.get_similarity_matrix()).ravel()
    if isinstance(x, qc.VectorTangent):
        return x.rates[0]
    if isinstance(x, ScalarJet):
        return np.array(x.coefficients[1:])
    return np.zeros_like(numbers_of(x))


def check(space, f, args, rates, tolerance=2e-8):
    """The rates of f against differences with two steps of extrapolation. A rate None marks a constant."""

    def moved(t):
        return [x if d is None else d.move(t) if hasattr(d, "move") else x + t * d for x, d in zip(args, rates)]

    def carried(x, d):
        if d is None:
            return x
        if isinstance(d, float):
            return ScalarJet.from_rates(float(x), [d])
        return qc.VectorTangent(space, x, d) if isinstance(d, np.ndarray) \
            else operators.tangent(x, [d])

    result = f(*map(carried, args, rates))
    value = numbers_of(f(*args))
    assert np.max(np.abs(values_of(result) - value)) <= 1e-13 * (1.0 + np.max(np.abs(value)))
    a, b, c = ((numbers_of(f(*moved(h))) - numbers_of(f(*moved(-h)))) / (2.0 * h) for h in (3e-3, 1.5e-3, 7.5e-4))
    difference = (16.0 * (4.0 * c - b) / 3.0 - (4.0 * b - a) / 3.0) / 15.0
    assert np.max(np.abs(rates_of(result) - difference)) <= tolerance * (1.0 + np.max(np.abs(difference)))


class Inputs:
    """Random arguments with random rates."""

    def __init__(self, geometry, n: int, seed: int) -> None:
        self.rng = np.random.default_rng(100 * seed + n)
        self.space = geometry.euclidean_space_base
        self.n = n

    def vector(self):
        return self.rng.normal(size=self.n), self.rng.normal(size=self.n)

    def number(self):
        return float(self.rng.normal()), float(self.rng.normal())

    def positive(self):
        return 1.5 + abs(float(self.rng.normal())), float(self.rng.normal())

    def blade(self, k: int):
        a = self.space.subspace(self.rng.normal(size=(self.n, k)), self.rng.uniform(1.0, 2.0)) if k else self.space.scalar(1.3)
        return a, qc.QuadraticSubspaceRate.from_coordinates(a, self.rng.normal(size=k * (self.n - k) + 1))

    def check(self, f, *pairs):
        check(self.space, f, [p[0] for p in pairs], [p[1] for p in pairs])


@pytest.fixture(params=[2, 3, 4])
def n(request):
    return request.param


def inputs(name, n, seed=1):
    g = GEOMETRIES[name].create(n)
    return g, Inputs(g, n, seed)


# ----------------------------------------------------------------------------------------------------------- versors


@pytest.mark.parametrize("name", GEOMETRIES)
def test_motions(name, n):
    g, r = inputs(name, n)
    x, y, s, w = r.vector(), r.vector(), r.number(), r.positive()
    r.check(g.translation, x)
    r.check(g.translation_from_points, x, y)
    r.check(g.hyper_plane_reflection, x, s)
    r.check(g.point_reflection, x)
    if n == 2:
        r.check(g.euclidean_rotation_around_point_2d, x, s)
    if n == 3:
        r.check(g.euclidean_rotation_around_axis_3d, x, y, s)
        r.check(g.screw_motion_3d, x, y, s, w)
        r.check(getattr(g, "line_reflection_3d", None) or g.pga_line_reflection_3d, x, y)

    def glide(normal, distance, t):
        q = normal.dot(t) / normal.dot(normal)
        f = getattr(g, "glide_reflection", None) or g.pga_glide_reflection
        return f(normal, distance, t - normal * q)

    r.check(glide, x, s, y)

    def align(a, da, b, db):
        size = [v.norm() if hasattr(v, "norm") else np.linalg.norm(v) for v in (a, b)]
        f = getattr(g, "motor_to_align_planes", None) or g.pga_motor_to_align_planes
        return f(a / size[0], da, b / size[1], db)

    r.check(align, x, s, y, w)


@pytest.mark.parametrize("name", CGA)
def test_conformal_maps(name, n):
    g, r = inputs(name, n)
    x, y, s, w, plane = r.vector(), r.vector(), r.number(), r.positive(), r.blade(2)
    r.check(g.transversion, x)
    r.check(g.scaling, w)
    r.check(g.scaling, x, w)
    r.check(g.dilation, w, x)
    r.check(g.spherical_inversion, x, s)
    r.check(g.origin_hyper_plane_reflection, x)
    r.check(g.loxodromic_transformation, x, y, s)
    r.check(g.loxodromic_transformation, x, s, w)
    r.check(g.euclidean_rotation_from_plane_angle, x, y, s)
    r.check(g.euclidean_rotation_from_plane_angle, plane, s)
    r.check(lambda f, t, p, a: g.scaled_rigid_body_motion(f, t, p, 0.0, a), w, x, plane, s)
    r.check(lambda f, t, d, a: g.scaled_rigid_body_motion(f, t, plane[0], d, a), w, x, s, s)
    r.check(g.circular_rotation, x, w, y, s)
    r.check(g.circle_reflection, x, w, r.blade(1), s)
    e = g.euclidean_space_base.similitude(r.rng.normal(size=(n, 2)), 1.7)
    r.check(g.euclidean_similitude, (e, qc.QuadraticSimilitudeRate.from_coordinates(e, r.rng.normal(size=1 + n * (n - 1) // 2))))
    if n == 2:
        r.check(g.euclidean_rotation_2d, s)
    if n == 3:
        r.check(g.euclidean_rotation_3d, x, s)


def test_motor_interpolation_and_look_at():
    g, r = inputs("pga", 3)
    x, y, z, s, w = r.vector(), r.vector(), r.vector(), r.number(), r.number()
    r.check(g.motor_look_at_3d, x, y, z)
    r.check(lambda p, d, a, v, t: g.motor_interpolate(g.screw_motion_3d(p, d, a, 1.0), g.translation(v), t), x, y, s, z,
            (0.4, w[1]))


# ------------------------------------------------------------------------------------------------- encoders, decoders


@pytest.mark.parametrize("name", CGA)
@pytest.mark.parametrize("kind", ["opns_direction", "ipns_direction", "opns_flat", "ipns_flat", "opns_tangent",
                                  "ipns_tangent", "opns_round", "ipns_round"])
def test_cga_blades(name, kind, n):
    g, r = inputs(name, n)
    parts = ["center", "vga_attitude", "vga_normal", "cga_attitude", "cga_normal", "weight"]
    if "direction" in kind:
        parts = parts[1:]
    if "round" in kind:
        parts.append("squared_radius")
    for k in range(n + 1):
        if kind == "ipns_flat" and k == n:
            continue
        x, y, w, s = r.vector(), r.vector(), r.positive(), r.positive()
        args = [x, r.blade(k)] if "direction" not in kind else [r.blade(k)]
        if "round" in kind:
            args.append(s)
        args.append(w)
        encode, decode = getattr(g, kind), getattr(g, "decode_" + kind)
        r.check(encode, *args)
        r.check(lambda *a: decode(encode(*a)), *args)
        r.check(lambda *a: tuple(getattr(g, f"decode_{kind}_{p}")(encode(*a)) for p in parts), *args)
        if "flat" in kind and k < n:
            far = (y[0] + 5.0, y[1])
            r.check(lambda *a: getattr(g, kind + "_distance_to_point")(encode(*a[:-1]), a[-1]), *args, far)
        if "round" in kind and k:
            far = (y[0] + 5.0, y[1])
            r.check(lambda *a: getattr(g, kind + "_distance_to_point")(encode(*a[:-1]), a[-1]), *args, far)


@pytest.mark.parametrize("name", CGA)
def test_cga_vectors(name, n):
    g, r = inputs(name, n)
    x, s, w = r.vector(), r.number(), r.positive()
    r.check(g.point, x, w)
    r.check(g.opns_round_seed, x, s, w)
    r.check(g.ipns_flat_from_normal, s, r.blade(1), w)
    r.check(lambda *a: (g.ipns_hyper_sphere(*a), g.decode_ipns_hyper_sphere(g.ipns_hyper_sphere(*a)),
                        g.decode_ipns_hyper_sphere_weight(g.ipns_hyper_sphere(*a))), x, w, w)
    r.check(lambda *a: (g.ipns_hyper_plane(*a), g.decode_ipns_hyper_plane(g.ipns_hyper_plane(*a)),
                        g.decode_ipns_hyper_plane_weight(g.ipns_hyper_plane(*a)),
                        g.decode_opns_hyper_plane_center(g.ipns_hyper_plane(*a).ga_undual())), x, s, w)


@pytest.mark.parametrize("name", GEOMETRIES)
def test_flats_and_rounds_through_points(name, n):
    g, r = inputs(name, n)
    names = ["flat_from_points"] if name == "pga" else ["opns_flat_from_points", "ipns_flat_from_points",
                                                        "opns_real_round", "ipns_real_round", "ipns_imaginary_round"]
    for k in range(1, n):
        points = [r.vector() for _ in range(k + 1)]
        for f in names:
            r.check(lambda *p: getattr(g, f)(g.euclidean_space_base, *p), *points)


def test_pga_blades(n):
    g, r = inputs("pga", n)
    x, y, s, w = r.vector(), r.vector(), r.number(), r.positive()
    r.check(lambda *a: (g.point(*a), g.dual_point(*a), g.decode_point(g.point(*a))), x, w)
    r.check(lambda *a: (g.hyper_plane(*a), tuple(g.decode_hyper_plane(g.hyper_plane(*a)))), x, s, w)
    r.check(lambda *a: (g.direction(*a), g.dual_direction(*a), g.decode_direction(g.direction(*a))), x, w)
    r.check(lambda *a: (g.line(*a), g.dual_line(*a)), x, y, w)
    r.check(g.ideal_line, x, w)
    for k in range(n + 1):
        a = r.blade(k)
        r.check(lambda *z: (g.flat(*z), g.dual_flat(*z)), x, a, w)
        r.check(g.euclidean_subspace, a)
        if k < n:
            r.check(lambda c, a, w, p: tuple(g.decode_flat(g.flat(c, a, w), p)), x, a, w, y)
            r.check(lambda c, a: g.reflection(g.flat(c, a)), x, a)
    if n == 3:
        r.check(g.line_from_plucker, x, y, w)
        r.check(lambda *z: tuple(g.decode_line_3d(g.line(*z))), x, y, w)


# --------------------------------------------------------------------------------------------------- plain decoders


def test_pga_decoders_invert_the_encoders(n):
    g, r = inputs("pga", n)
    x, _ = r.vector()
    for k in range(n + 1):
        a, _ = r.blade(k)
        flat = g.flat(x, a, -0.7)
        z = g.decode_flat(flat, x)
        assert z.attitude.is_same_subspace(a.times(-0.7))
        np.testing.assert_allclose(z.center, x, atol=1e-13)
        assert not g.is_ideal(flat)
    np.testing.assert_allclose(g.decode_point(g.point(x, 3.0)), x, atol=1e-13)
    np.testing.assert_allclose(g.decode_direction(g.direction(x, 3.0)), 3.0 * x, atol=1e-13)
    normal, distance, weight = g.decode_hyper_plane(g.hyper_plane(x, 0.4, 2.0))
    np.testing.assert_allclose(weight * np.append(normal, distance), 2.0 * np.append(x, 0.4), atol=1e-13)
    assert g.is_ideal(g.direction(x)) and g.is_ideal(g.ideal_line(x)) and g.is_ideal(g.e0())
    with pytest.raises(ValueError, match="infinity"):
        g.decode_center(g.ideal_line(x))
    with pytest.raises(ValueError, match="finite"):
        g.decode_direction(g.point(x))


def test_pga_line_from_plucker_round_trip():
    g, r = inputs("pga", 3)
    d, c = r.vector()[0], r.vector()[0]
    line = g.decode_line_3d(g.line_from_plucker(d, np.cross(c, d), 2.0))
    size = np.linalg.norm(d)
    np.testing.assert_allclose(line.direction, d / size, atol=1e-13)
    np.testing.assert_allclose(line.moment, np.cross(c, d) / size, atol=1e-13)
    assert line.weight == pytest.approx(2.0 * size)


def test_pga_reflection_in_a_flat_is_an_involution(n):
    g, r = inputs("pga", n)
    x, _ = r.vector()
    for k in range(n):
        a, _ = r.blade(k)
        s = g.reflection(g.flat(x, a)).get_similarity_matrix()
        np.testing.assert_allclose(s @ s, np.eye(n + 1), atol=1e-12)
        q = a.basis_matrix
        p = r.rng.normal(size=n)
        expected = 2.0 * (x + q @ (q.T @ (p - x))) - p
        np.testing.assert_allclose(g.decode_point(g.reflection(g.flat(x, a)).map_subspace(g.point(p))), expected, atol=1e-12)


# ------------------------------------------------------------------------------------------------------- velocities


def test_velocities_agree_in_all_geometries():
    results = []
    for name in GEOMETRIES:
        g, r = inputs(name, 3)
        x, a = (qc.VectorTangent(r.space, *r.vector()) for _ in range(2))
        t, h = (ScalarJet.from_rates(v, [d]) for v, d in (r.number(), r.number()))
        motor = g.screw_motion_3d(x, a, t, h)
        rotation, translation, _ = g.decode_motion(motor.value)
        fixed, body = g.get_velocity(motor), g.get_velocity(motor, in_body=True)
        y = r.rng.normal(size=3)
        image = rotation @ y + translation
        if name == "pga":
            point = g.decode_point(motor.map_subspace(g.point(y)))
        else:
            point = g.decode_ipns_hyper_sphere_center(motor.map_subspace(g.point(y)))
        np.testing.assert_allclose(point.value, image, atol=1e-13)
        np.testing.assert_allclose(point.rates[0], fixed.at(image), atol=1e-13)
        np.testing.assert_allclose(rotation @ body.at(y), fixed.at(image), atol=1e-13)
        # The points of the axis move along the axis by pitch · ω.
        np.testing.assert_allclose(fixed.at(fixed.axis_point), fixed.pitch * fixed.angular_velocity, atol=1e-13)
        results.append(np.concatenate([fixed.linear, fixed.angular.ravel(), body.linear, body.angular.ravel()]))
    np.testing.assert_allclose(results[1:], [results[0]] * 2, atol=1e-13)


def test_velocity_of_a_similarity():
    for name in CGA:
        g, r = inputs(name, 3)
        x, y = r.vector(), r.rng.normal(size=3)
        motor = g.scaling(qc.VectorTangent(r.space, *x), ScalarJet.from_rates(2.0, [0.5]))
        v = g.get_velocity(motor)
        rotation, translation, scale = g.decode_motion(motor.value)
        assert scale == pytest.approx(2.0)
        np.testing.assert_allclose(v.at(2.0 * y - x[0]), 0.5 * (y - x[0]) - x[1], atol=1e-13)
        np.testing.assert_allclose(g.get_velocity(motor, in_body=True).at(y) * scale, v.at(2.0 * y - x[0]), atol=1e-13)
        with pytest.raises(ValueError, match="similarity"):
            g.get_velocity(g.transversion(qc.VectorTangent(r.space, *x)))


# --------------------------------------------------------------------------------------------- accuracy, limits, XGa


@pytest.mark.parametrize("name", CGA)
@pytest.mark.parametrize("kind", ["opns", "ipns"])
def test_rates_far_from_the_origin(name, kind):
    """The rates of a round lose no more digits than its centre and radius."""
    g, r = inputs(name, 3)
    far = 100.0
    for k in range(1, 4):
        (c, dc), a = r.vector(), r.blade(k)
        c = far * c
        blade = getattr(g, kind + "_round")(qc.VectorTangent(r.space, c, dc), qc.SubspaceTangent.from_rates(a[0], [a[1]]),
                                            ScalarJet.from_rates(1.5, [0.5]))
        z = getattr(g, f"decode_{kind}_round")(blade)
        assert np.max(np.abs(z.center.rates[0] - dc)) <= 1e-7
        assert abs(z.squared_radius.coefficients[1] - 0.5) <= 1e-7


def test_limits():
    g, r = inputs("canonical", 3)
    p, dp = r.vector()
    x = qc.VectorTangent(r.space, p, dp)
    flat = g.opns_flat(x, r.blade(1)[0])
    with pytest.raises(ValueError, match="zero"):
        g.opns_flat_distance_to_point(flat, p)
    with pytest.raises(ValueError):
        g.pga_motor_to_align_planes(x, 0.0, -x, 1.0)
    pga = inputs("pga", 3)[0]
    with pytest.raises(ValueError, match="infinity"):
        pga.decode_point(pga.direction(x))


def test_operators_accept_geometry():
    g, r = inputs("canonical", 3)
    a, b, x = (r.vector()[0] for _ in range(3))

    def radius(p):
        return g.decode_opns_round(g.opns_real_round(g.euclidean_space_base, p, a, b)).real_radius

    gradient = qc.gradient(radius, x, space=r.space)
    h = 1e-5
    difference = [(radius(x + h * e) - radius(x - h * e)) / (2.0 * h) for e in np.eye(3)]
    np.testing.assert_allclose(gradient, difference, atol=1e-8)


def test_multivector_conformal_space():
    rng = np.random.default_rng(3)
    s, ga = ConformalSpace(3), GeometricAlgebra.euclidean(3)
    p, q, u, v, a = rng.normal(size=(5, 3))
    functions = [
        lambda x: s.radius(s.to_ipns(s.round_through(x, p, u, v))),
        lambda x: s.center(s.to_ipns(s.round_through(p, x, u, v))),
        lambda x: s.distance_from_origin(s.to_ipns(s.flat_through(x, p, u))),
        lambda x: s.distance_from_origin(s.to_ipns(s.flat(x, x ^ ga.vector(p)))),
        lambda x: s.squared_distance(s.point(x), s.point(p)),
        lambda x: s.squared_distance(s.point(p), s.point(x)),
        lambda x: s.squared_radius(s.sphere(x, x[0] * x[1])),
        lambda x: s.normal(s.hyperplane(x, x[0])),
    ]

    def numbers(y):
        return y.to_vector(3) if hasattr(y, "to_vector") else np.asarray(y)

    for f in functions:
        exact = numbers(gc.differential(f, ga.vector(q), ga.vector(a)))
        c, d = ((numbers(f(ga.vector(q + h * a))) - numbers(f(ga.vector(q - h * a)))) / (2.0 * h) for h in (1e-3, 5e-4))
        np.testing.assert_allclose(exact, (4.0 * d - c) / 3.0, atol=1e-8 * (1.0 + np.max(np.abs(exact))))
    center = gc.higher_differential(lambda x: s.center(s.sphere(x * 2.0, 1.0)), ga.vector(q), ga.vector(a), 2)
    assert math.isclose(center.enorm(), 0.0, abs_tol=1e-14)
