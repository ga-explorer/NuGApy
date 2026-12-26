"""Derivative rules of the geometric spaces.

The methods of ``CanonicalCGaGeometricSpace``, ``WittCGaGeometricSpace`` and ``PGaGeometricSpace`` also accept arguments
that carry rates: a ``VectorTangent`` of the Euclidean space for a point or a direction, a ``ScalarJet`` for a number or
an angle, and a ``SubspaceTangent`` for an attitude or for a blade to decode. :func:`with_rates` sends such calls to a
rule of this module. A call with plain arguments reaches the original method unchanged.

A rule takes the value from the original method and adds the rates. For encoders and versors the rates come from the
velocity field of the moving object (see :mod:`nuga.geometry.motions`). The general outer product would give the same
rates with a larger error, because the vectors of an object far from the origin are nearly parallel.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from ..calculus.scalar_jet import ScalarJet
from ..calculus.spaces.tangents import (BivectorTangent, SimilitudeTangent, SubspaceTangent, VectorTangent, _scalar,
                                        _Tangent)
from ._vectors import PolarAngle, vec
from .motions import (VelocityField, axis_rotation, compose_fields, plane_reflection, plane_rotation)


def _t(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


def has_rates(x) -> bool:
    """Whether an argument carries rates."""
    if isinstance(x, (_Tangent, ScalarJet)):
        return True
    return isinstance(x, (list, tuple)) and any(has_rates(y) for y in x)


def plain(x):
    """An argument without its rates."""
    if isinstance(x, (_Tangent, ScalarJet)):
        return x.value
    if isinstance(x, (list, tuple)):
        return type(x)(plain(y) for y in x)
    return x


def _count(args) -> int:
    for x in args:
        if isinstance(x, _Tangent):
            return x.count
        if isinstance(x, ScalarJet):
            return x.truncation.size - 1
        if isinstance(x, (list, tuple)) and has_rates(x):
            return _count(x)
    raise TypeError("no argument has rates")


def weighted(factory, weight):
    """The blade ``factory(weight)`` of a fixed subspace. The weight can be a number or a ScalarJet."""
    if not isinstance(weight, ScalarJet):
        return factory(weight)
    value = factory(weight.value)
    dw = np.array(weight.coefficients[1:])
    return SubspaceTangent(value, _relative(weight.value, dw), np.zeros((dw.size,) + value.basis_matrix.shape))


class _Call:
    """The arguments of a call as values and rates."""

    def __init__(self, space, method, args, kwargs) -> None:
        self.space = space
        self.p = _count([*args, *kwargs.values()])
        self._method, self._args, self._kwargs = method, args, kwargs

    def value(self):
        """The result of the original method for the values of the arguments."""
        return self._method(self.space, *map(plain, self._args), **{k: plain(v) for k, v in self._kwargs.items()})

    @property
    def euclidean(self):
        return self.space.euclidean_space_base

    @property
    def n(self) -> int:
        return self.euclidean.dimensions

    def vector(self, x, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        n = self.n if n is None else n
        if isinstance(x, VectorTangent):
            if x.count != self.p or x.value.size != n:
                raise ValueError(f"expected a vector with {n} entries and rates for {self.p} directions")
            return x.value, x.rates
        if isinstance(x, (list, tuple)) and has_rates(x):
            pairs = [_scalar(c, self.p) for c in x]
            return vec([v for v, _ in pairs], n), np.array([r for _, r in pairs]).T
        return vec(x, n), np.zeros((self.p, n))

    def number(self, x) -> tuple[float, np.ndarray]:
        return _scalar(x.radians_value if isinstance(x, PolarAngle) else x, self.p)

    def tangent(self, value, rates) -> VectorTangent:
        """A vector of the Euclidean space with its rates."""
        return VectorTangent(self.euclidean, value, rates)

    def jet(self, value: float, rates) -> ScalarJet:
        return ScalarJet.from_rates(value, rates)

    def blade(self, x) -> SubspaceTangent:
        """A blade with rates. The rates of a plain blade are zero."""
        if isinstance(x, SubspaceTangent):
            if x.count != self.p:
                raise ValueError("the arguments have rates for different numbers of directions")
            return x
        return SubspaceTangent(x, np.zeros(self.p), np.zeros((self.p,) + x.basis_matrix.shape))

    def spin(self, attitude: SubspaceTangent) -> np.ndarray:
        """The angular rates that turn the span of a blade: ``N Qᵀ - Q Nᵀ``."""
        x = attitude.basis_rates @ attitude.value.basis_matrix.T
        return x - _t(x)

    def rule(self, name: str, *args):
        """The result of another method of the space."""
        return getattr(self.space, name)(*args)


class _CallSize:
    """The numbers of a call that the bivector rules need."""

    def __init__(self, space, p: int, n: int) -> None:
        self.space, self.p, self.n = space, p, n


# ----------------------------------------------------------------------------------------------------- coordinates


def _relative(w: float, dw: np.ndarray) -> np.ndarray:
    return SubspaceTangent._relative(w, dw)


def _remove_offsets(q_last: np.ndarray, ds: np.ndarray, usable: np.ndarray) -> tuple[int, np.ndarray]:
    """A basis vector and its multiples that cancel the rates ds of the offsets.

    The offsets of planes far from the origin are large, and so are their rates. The span of the blade contains a
    vector with a large offset, so a multiple of it can take their place. This changes the rates only inside the span.
    Without it, the projection out of the span would lose digits.
    """
    size = np.where(usable, np.abs(q_last), 0.0)
    j = int(np.argmax(size))
    return j, ds / q_last[j] if size[j] > 0.5 else np.zeros_like(ds)


def _moved(c: _Call, value, point, dpoint, angular, rho, dsquare=None,
           contains_infinity: bool = False) -> SubspaceTangent:
    """The rates of a CGA blade that turns about a point while the point moves.

    ``dsquare`` has the rates of ρ² for a direct round ``(e_o + c + ½(|c|² + ρ²) e_∞) ∧ …``.
    """
    q = value.basis_matrix
    if value.subspace_dimensions == 0:
        return SubspaceTangent(value, rho, np.zeros((c.p,) + q.shape))
    v, w, s = c.space._to_null_coordinates(q)
    arm = v - np.outer(point, w)
    dv = angular @ arm + np.einsum("pi,j->pij", dpoint, w)
    ds = dpoint @ v - (angular @ point) @ arm
    if dsquare is not None:
        ds = ds + 0.5 * np.outer(dsquare, w)
    if contains_infinity:
        # A flat contains e_∞, so the offsets change only the weight.
        ei = -c.space._cga_ei_neg_vector
        rho = rho + ds @ (q.T @ ei)
        ds = np.zeros_like(ds)
    else:
        j, factors = _remove_offsets(s, ds, w == 0.0)
        if np.any(factors):
            rho = rho + factors[:, j]
            dv = dv - np.einsum("i,pj->pij", v[:, j], factors)
            ds = np.zeros_like(ds)
    zero = np.zeros_like(w)
    x = np.stack([c.space._from_null_coordinates(dv[i], zero, ds[i]) for i in range(c.p)])
    return SubspaceTangent._from_frame(value, value.weight, q, x, rho)


def _null_vector(c: _Call, value, weight, v, dv, ds) -> SubspaceTangent:
    """The rates of a CGA blade ``w (v + … + s e_∞)`` of grade 1 whose e_o coefficient is constant."""
    w, dw = weight
    a = value.to_vector()[:, None] / (w if w else 1.0)
    x = np.stack([c.space._from_null_coordinates(dv[i][:, None], np.zeros(1), np.array([ds[i]])) for i in range(c.p)])
    return SubspaceTangent._from_frame(value, w, a, x, _relative(w, dw))


def cga_similitude(c: _Call, value, field: VelocityField) -> SimilitudeTangent:
    """A CGA versor whose map moves the points with a velocity field."""
    g = c.space
    n = c.n
    eye = g._from_null_coordinates(np.eye(n), np.zeros(n), np.zeros(n))
    eo, ei = g._cga_eo_vector, -g._cga_ei_neg_vector
    half = 0.5 * (eye @ field.angular @ eye.T)
    half = half - np.einsum("pi,j->pij", field.linear @ eye.T, ei) - np.einsum("pi,j->pij", field.special @ eye.T, eo)
    half = half + field.scale[:, None, None] * np.outer(eo, ei)
    return SimilitudeTangent(value, np.zeros(c.p), half - _t(half))


def cga_velocity_field(g, similitude: SimilitudeTangent) -> VelocityField:
    """The velocity field of a CGA versor."""
    n = g.euclidean_space_base.dimensions
    m = np.asarray(g.minkowski_space_base.get_metric_matrix(), dtype=np.float64)
    eye = g._from_null_coordinates(np.eye(n), np.zeros(n), np.zeros(n))
    columns = np.column_stack([g._cga_eo_vector, -g._cga_ei_neg_vector, eye])
    parts = [g._to_null_coordinates(l) for l in similitude.bivector_rates @ m @ columns]
    v = np.stack([x[0] for x in parts])
    w = np.stack([x[1] for x in parts])
    return VelocityField(v[:, :, 0], 0.5 * (v[:, :, 2:] - _t(v[:, :, 2:])), -w[:, 0], v[:, :, 1])


def pga_similitude(c: _Call, value, field: VelocityField) -> SimilitudeTangent:
    """A PGA versor whose map moves the points with a rigid velocity field."""
    n = c.n
    w = np.zeros((c.p, n + 1, n + 1))
    w[:, :n, :n] = field.angular
    w[:, :n, n] = field.linear
    w[:, n, :n] = -field.linear
    return SimilitudeTangent(value, np.zeros(c.p), w)


def pga_velocity_field(g, similitude: SimilitudeTangent) -> VelocityField:
    n = g.euclidean_space_base.dimensions
    w = similitude.bivector_rates
    return VelocityField.of(w[:, :n, n].copy(), w[:, :n, :n].copy())


# ----------------------------------------------------------------------------------------- points of flats and spheres


def _frame_of_points(c: _Call, points, attitude, origin, dorigin) -> SubspaceTangent:
    """The blade of the differences of points and an origin, with its rates."""
    q = attitude.basis_matrix
    x = np.stack([p[0] - origin for p in points], axis=1)
    dx = np.stack([p[1] - dorigin for p in points], axis=2)
    d = dx - q @ (q.T @ dx)
    f = q.T @ x
    n = d @ np.linalg.pinv(f)
    size = float(np.max(np.abs(dx), initial=0.0))
    if float(np.max(np.abs(n @ f - d), initial=0.0)) > 1e-8 * size:
        raise ValueError("the points leave the common flat, whose dimension changes in this direction")
    # The weight is the volume of the differences, the product of their singular values.
    return SubspaceTangent(attitude, np.einsum("ij,pji->p", np.linalg.pinv(x), dx), n)


def _attitude_center(c: _Call, base, points):
    values = [c.vector(p) for p in points]
    attitude, center = base.get_affine_flat_attitude_center([v for v, _ in values])
    dcenter = np.mean([d for _, d in values], axis=0)
    if attitude.subspace_dimensions == 0:
        return c.blade(attitude), c.tangent(center, dcenter)
    return _frame_of_points(c, values, attitude, center, dcenter), c.tangent(center, dcenter)


def _attitude_sphere(c: _Call, base, points):
    """Attitude, centre and squared radius of the sphere through k + 1 points of a k-dimensional flat."""
    values = [c.vector(p) for p in points]
    attitude, center, radius = base.get_subspace_sphere([v for v, _ in values])
    p0, dp0 = values[0]
    k = attitude.subspace_dimensions
    if len(values) != k + 1:
        raise ValueError("the sphere through points has a derivative only for k + 1 points in general position")
    if k == 0:
        return c.blade(attitude), c.tangent(center, dp0), c.jet(0.0, np.zeros(c.p))
    frame = _frame_of_points(c, values[1:], attitude, p0, dp0)
    # The centre c = p₀ + Q y satisfies xᵢ·(c - p₀) = ½|xᵢ|² for the differences xᵢ.
    x = np.stack([v - p0 for v, _ in values[1:]])
    dx = np.stack([d - dp0 for _, d in values[1:]], axis=1)
    arm = center - p0
    q, n = attitude.basis_matrix, frame.basis_rates
    y = q.T @ arm
    right = np.einsum("pij,ij->pi", dx, x) - dx @ arm - (n @ y) @ x.T
    darm = n @ y + np.linalg.solve(x @ q, right.T).T @ q.T
    return frame, c.tangent(center, dp0 + darm), c.jet(radius * radius, 2.0 * darm @ arm)


# -------------------------------------------------------------------------------------------------- shared versor rules


class _Motions:
    """Versors of Euclidean motions. A subclass writes the velocity field into the bivector of its space."""

    def __init__(self, to_similitude, plane_sign: float) -> None:
        self.similitude = to_similitude
        self.sign = plane_sign  # the plane n·x = δ has the coordinate sign·δ

    def rules(self) -> dict:
        names = [n for n in dir(self) if not n.startswith("_") and n not in ("rules", "similitude", "sign")]
        return {n: getattr(self, n) for n in names}

    def translation(self, c, a):
        return self.similitude(c, c.value(), VelocityField.of(c.vector(a)[1]))

    def translation_from_points(self, c, a, b):
        return self.similitude(c, c.value(), VelocityField.of(c.vector(b)[1] - c.vector(a)[1]))

    def _plane(self, c, normal, distance):
        d, dd = c.number(distance)
        return plane_reflection(*c.vector(normal), self.sign * d, self.sign * dd)

    def hyper_plane_reflection(self, c, normal, distance):
        return self.similitude(c, c.value(), self._plane(c, normal, distance)[2])

    def point_reflection(self, c, point):
        return self.similitude(c, c.value(), VelocityField.of(2.0 * c.vector(point)[1]))

    def _about(self, c, rotation, point):
        r, w = rotation
        return self.similitude(c, c.value(), VelocityField.about_point(w, r, *c.vector(point)))

    def _turn_2d(self, c, angle):
        t, dt = c.number(angle)
        e = np.eye(2)
        zero = np.zeros((c.p, 2))
        return plane_rotation(e[0], zero, e[1], zero, t, dt)

    def euclidean_rotation_around_point_2d(self, c, point, angle):
        return self._about(c, self._turn_2d(c, angle), point)

    def _turn_3d(self, c, axis, angle):
        return axis_rotation(*c.vector(axis, 3), *c.number(angle), c.space.tolerances.zero)

    def euclidean_rotation_around_axis_3d(self, c, point, axis, angle):
        return self._about(c, self._turn_3d(c, axis, angle), point)

    def screw_motion_3d(self, c, point, axis, angle, distance):
        r, w = self._turn_3d(c, axis, angle)
        field = VelocityField.about_point(w, r, *c.vector(point, 3))
        a, da = c.vector(axis, 3)
        h, dh = c.number(distance)
        size = float(np.linalg.norm(a))
        d, dd = a / size, da / size
        dd = dd - np.outer(dd @ d, d)
        return self.similitude(c, c.value(), field.after_translation(h * d, np.outer(dh, d) + h * dd))

    def euclidean_rotation(self, c, rotation):
        """The rotation is a ``SimilitudeTangent`` of the Euclidean space with scaling factor 1."""
        value = c._method(c.space, rotation.value.get_isometry_matrix())
        return self.similitude(c, value, VelocityField.of(angular=rotation.bivector_rates))

    def _line_reflection(self, c, point, direction):
        return self._about(c, self._turn_3d(c, direction, math.pi), point)

    def _glide_reflection(self, c, normal, distance, translation):
        (n, dn), (t, dt) = c.vector(normal), c.vector(translation)
        rate = dn @ t + dt @ n
        size = float(np.linalg.norm(n)) * float(np.max(np.abs(dt), initial=0.0)) \
            + float(np.linalg.norm(t)) * float(np.max(np.abs(dn), initial=0.0))
        if float(np.max(np.abs(rate), initial=0.0)) > 1e-8 * size:
            raise ValueError("the translation must stay orthogonal to the plane normal")
        return self.similitude(c, c.value(), self._plane(c, normal, distance)[2].after_translation(t, dt))

    def _align_planes(self, c, na, da, nb, db):
        value = c.value()
        a, b = c.tangent(*c.vector(na)), c.tangent(*c.vector(nb))
        x, y = (c.jet(*c.number(d)) for d in (da, db))
        if self.unit_normals:
            a, x, b, y = a / a.norm(), x / a.norm(), b / b.norm(), y / b.norm()
        bisector = a + b
        if float(np.linalg.norm(bisector.value)) <= math.sqrt(c.space.tolerances.geometric):
            raise ValueError("the motor that aligns two opposite planes jumps, so it has no derivative")
        _, _, first = self._plane(c, a, x)
        r, t, second = self._plane(c, bisector, x + y)
        return self.similitude(c, value, compose_fields(second, r, t, first))


# ----------------------------------------------------------------------------------------------------------------- PGA


class _PGaMotions(_Motions):
    unit_normals = False
    line_reflection_3d = _Motions._line_reflection
    glide_reflection = _Motions._glide_reflection
    motor_to_align_planes = _Motions._align_planes


def _pga_moved(c: _Call, value, point, dpoint, angular, rho) -> SubspaceTangent:
    """The rates of a PGA blade, a product of planes ``n + δ e_0``, that turns about a moving point."""
    q = value.basis_matrix
    n = c.n
    if q.shape[1] == 0:
        return SubspaceTangent(value, rho, np.zeros((c.p,) + q.shape))
    v = q[:n, :]
    x = np.zeros((c.p,) + q.shape)
    x[:, :n, :] = angular @ v
    ds = (angular @ point - dpoint) @ v
    j, factors = _remove_offsets(q[n, :], ds, np.ones(q.shape[1], dtype=bool))
    if np.any(factors):
        rho = rho + factors[:, j]
        x[:, :n, :] -= np.einsum("i,pj->pij", v[:, j], factors)
    else:
        x[:, n, :] = ds
    return SubspaceTangent._from_frame(value, value.weight, q, x, rho)


def _pga_vector(c, vector, last, weight) -> SubspaceTangent:
    (v, dv), (d, dd), (w, dw) = c.vector(vector), c.number(last), c.number(weight)
    space = c.space.galilean_space_base
    x = VectorTangent(space, np.append(v, d), np.column_stack([dv, dd]))
    t = SubspaceTangent.from_vectors([x], ScalarJet.from_rates(w, dw))
    return t


def _pga_point(c, position, weight=1.0):
    w, dw = c.number(weight)
    x, dx = c.vector(position)
    return _pga_moved(c, c.value(), x, dx, np.zeros((c.p, c.n, c.n)), _relative(w, dw))


def _pga_hyper_plane(c, normal, distance, weight=1.0):
    return _pga_vector(c, normal, distance, weight)._rebase(c.value())


def _pga_direction(c, direction, weight=1.0):
    return _pga_vector(c, direction, 0.0, weight).hodge_dual()._rebase(c.value())


def _pga_dual_direction(c, direction, weight=1.0):
    return _pga_vector(c, direction, 0.0, weight)._rebase(c.value())


def _pga_flat(c, center, attitude, weight=1.0):
    w, dw = c.number(weight)
    a = c.blade(attitude)
    x, dx = c.vector(center)
    return _pga_moved(c, c.value(), x, dx, c.spin(a), a.weight_rates + _relative(w, dw))


def _pga_line(c, position, direction, weight=1.0):
    return c.rule("flat", position, c.tangent(*c.vector(direction)).to_subspace(), weight)


def _pga_line_from_plucker(c, direction, moment, weight=1.0):
    d, m = c.vector(direction, 3), c.vector(moment, 3)
    s = float(d[0] @ d[0])
    if s < c.space.tolerances.geometric:
        raise ValueError("Direction cannot be zero.")
    p = np.cross(d[0], m[0]) / s
    dp = (np.cross(d[1], m[0]) + np.cross(d[0], m[1])) / s - np.outer(2.0 * (d[1] @ d[0]) / s, p)
    return c.rule("line", c.tangent(p, dp), c.tangent(*d), weight)


def _pga_ideal_line(c, normal, weight=1.0):
    return c.rule("hyper_plane", normal, 0.0).ga_op(c.space.e0()).times(weight)._rebase(c.value())


def _pga_flat_from_points(c, base, *points):
    attitude, center = _attitude_center(c, base, points)
    return c.rule("flat", center, attitude)


def _hodge_of(name: str):
    def rule(c, *args, **kwargs):
        return getattr(c.space, name)(*args, **kwargs).hodge_dual()

    return rule


def _embedded(c, attitude, set_unit_weight=False):
    """A Euclidean blade in the coordinates of a larger space."""
    value = c.value()
    q = attitude.value.basis_matrix
    e = value.basis_matrix @ q.T if q.shape[1] else np.zeros((value.space_dimensions, q.shape[0]))
    rho = np.zeros(c.p) if set_unit_weight else attitude.weight_rates
    # The basis vectors of the Euclidean space keep their coordinates, so the rates only need zero rows.
    rows = c.space._euclidean_rows()
    n = np.zeros((c.p,) + e.shape[:1] + q.shape[1:])
    n[:, rows, :] = attitude.basis_rates
    return SubspaceTangent(value, rho, n)


def _pga_reflection(c, flat):
    value = c.value()
    n = c.n
    center = _pga_solve(c, flat, None)
    a = flat.value.basis_matrix[:n, :]
    x = SubspaceTangent._from_frame(c.euclidean.subspace(a, 1.0), 1.0, a, flat.basis_rates[:, :n, :], np.zeros(c.p))
    q = x.value.basis_matrix
    field = VelocityField.about_point(2.0 * c.spin(x), np.eye(n) - 2.0 * (q @ q.T), center.value, center.rates)
    return pga_similitude(c, value, field)


def _pga_motor_from_bivector(c, bivector):
    b = bivector if isinstance(bivector, BivectorTangent) else bivector.to_bivector()
    return b.exp()


def _motor_interpolate(c, a, b, t):
    lead = next(x for x in (a, b) if isinstance(x, SimilitudeTangent)) if has_rates((a, b)) else None
    if lead is None:
        n = c.space._dim
        lead = SimilitudeTangent(a, np.zeros(c.p), np.zeros((c.p, n, n)))
    a, b = lead._lift(a), lead._lift(b)
    r = (b.compose(a.get_inverse()).get_logarithm_bivector() * c.jet(*c.number(t))).exp().compose(a)
    return SimilitudeTangent(c.value(), r.scale_rates, r.bivector_rates)


def _look_at(c, position, target, up):
    p, t, u = (c.tangent(*c.vector(x, 3)) for x in (position, target, up))

    def cross(x, y):
        return c.tangent(np.cross(x.value, y.value), np.cross(x.rates, y.value) + np.cross(x.value, y.rates))

    value = c.value()
    f = t - p
    f = f / f.norm()
    r = cross(f, u)
    r = r / r.norm()
    up = cross(r, f)
    m = np.column_stack([r.value, up.value, -f.value])
    dm = np.stack([r.rates, up.rates, -f.rates], axis=2)
    w = dm @ m.T
    return pga_similitude(c, value, VelocityField.of_motion(0.5 * (w - _t(w)), p.value, p.rates))


def _pga_solve(c, flat: SubspaceTangent, probe):
    """The point of a flat nearest to a probe point."""
    n = c.n
    x, dx = c.vector(probe) if probe is not None else (np.zeros(n), np.zeros((c.p, n)))
    q, dq = flat.value.basis_matrix, flat.basis_rates
    a, d = q[:n, :], q[n, :]
    point = c.space._nearest_point(flat.value, None if probe is None else x)
    if flat.subspace_dimensions == 0:
        return c.tangent(point, dx)
    # y = x - A z with (AᵀA) z = Aᵀx + δ.
    g = a.T @ a
    z = np.linalg.solve(g, a.T @ x + d)
    da, dd = dq[:, :n, :], dq[:, n, :]
    inside = _t(da) @ a
    right = da.transpose(0, 2, 1) @ x + dx @ a + dd - (inside + _t(inside)) @ z
    dz = np.linalg.solve(g, right.T).T
    return c.tangent(point, dx - da @ z - dz @ a.T)


def _pga_decode_center(c, flat, probe_point=None):
    return _pga_solve(c, c.blade(flat), probe_point)


def _pga_decode_attitude(c, flat):
    value = c.value()
    n = c.n
    k = flat.subspace_dimensions
    if k == 0:
        return SubspaceTangent(value, flat.weight_rates, np.zeros((c.p, n, n)))
    a = flat.value.basis_matrix[:n, :]
    star = c.euclidean.subspace(a, flat.value.weight)
    t = SubspaceTangent._from_frame(star, flat.value.weight, a, flat.basis_rates[:, :n, :], flat.weight_rates)
    return t.ga_undual(c.space._parity(n - k))._rebase(value)


def _pga_decode_direction(c, blade):
    v = blade.hodge_undual().to_vector()
    return c.tangent(c.value(), v.rates[:, :c.n])


_PGA = {
    **_PGaMotions(pga_similitude, -1.0).rules(),
    "point": _pga_point, "hyper_plane": _pga_hyper_plane, "direction": _pga_direction, "flat": _pga_flat,
    "line": _pga_line, "line_from_plucker": _pga_line_from_plucker, "ideal_line": _pga_ideal_line,
    "flat_from_points": _pga_flat_from_points, "dual_direction": _pga_dual_direction,
    "dual_point": _hodge_of("point"), "dual_hyper_plane": _hodge_of("hyper_plane"), "dual_line": _hodge_of("line"),
    "dual_flat": _hodge_of("flat"), "euclidean_subspace": _embedded, "reflection": _pga_reflection,
    "motor_from_bivector": _pga_motor_from_bivector, "motor_interpolate": _motor_interpolate,
    "motor_look_at_3d": _look_at, "decode_center": _pga_decode_center, "decode_attitude": _pga_decode_attitude,
    "decode_direction": _pga_decode_direction,
}


# ----------------------------------------------------------------------------------------------------------------- CGA


class _CGaMotions(_Motions):
    unit_normals = True
    pga_line_reflection_3d = _Motions._line_reflection
    pga_glide_reflection = _Motions._glide_reflection
    pga_motor_to_align_planes = _Motions._align_planes

    def pga_translation_from_points(self, c, a, b):
        return self.translation_from_points(c, a, b)

    def origin_hyper_plane_reflection(self, c, normal):
        return self.similitude(c, c.value(), self._plane(c, normal, 0.0)[2])

    def transversion(self, c, v):
        return self.similitude(c, c.value(), VelocityField.of(special=2.0 * c.vector(v)[1]))

    def scaling(self, c, center, factor=None):
        if factor is None:
            center, factor = np.zeros(c.n), center
        x, dx = c.vector(center)
        s, ds = c.number(factor)
        rate = ds / s
        return self.similitude(c, c.value(), VelocityField.of((1.0 - s) * dx - np.outer(rate, x), scale=rate))

    def dilation(self, c, factor, center):
        return self.scaling(c, center, factor)

    def euclidean_similitude(self, c, similitude):
        field = VelocityField.of(angular=similitude.bivector_rates, scale=similitude.scale_rates)
        return self.similitude(c, c.value(), field)

    def euclidean_rotation_2d(self, c, angle):
        return self.similitude(c, c.value(), VelocityField.of(angular=self._turn_2d(c, angle)[1]))

    def euclidean_rotation_3d(self, c, axis, angle):
        return self.similitude(c, c.value(), VelocityField.of(angular=self._turn_3d(c, axis, angle)[1]))

    def _plane_turn(self, c, plane, angle):
        t, dt = c.number(angle)
        sign = float(np.sign(plane.value.weight))
        q, n = plane.value.basis_matrix, plane.basis_rates
        return plane_rotation(q[:, 0], n[:, :, 0], q[:, 1], n[:, :, 1], sign * t, sign * dt)

    def euclidean_rotation_from_plane_angle(self, c, *args):
        if len(args) == 2:
            _, w = self._plane_turn(c, c.blade(args[0]), args[1])
        else:
            t, dt = c.number(args[2])
            _, w = plane_rotation(*c.vector(args[0]), *c.vector(args[1]), t, dt, c.space.tolerances.zero)
        return self.similitude(c, c.value(), VelocityField.of(angular=w))

    def scaled_rigid_body_motion(self, c, factor, translation, plane, distance, angle):
        value = c.value()
        s, ds = c.number(factor)
        t, dt = c.vector(translation)
        b = c.blade(plane)
        d, dd = c.number(distance)
        if (d != 0.0 or np.any(dd)) and np.any(b.basis_rates):
            raise ValueError("the rotation centre depends on the basis of the plane blade, so a moving plane has a "
                             "derivative only for a rotation about the origin")
        r, w = self._plane_turn(c, b, angle)
        u = b.value.basis_matrix[:, 0]
        field = VelocityField.about_point(w, r, d * u, np.outer(dd, u))
        rate = ds / s
        # The field of y ↦ s y after the rotation: the linear part scales with s.
        field = VelocityField.of(s * field.linear, field.angular, rate)
        return self.similitude(c, value, field.after_translation(t, dt))

    def loxodromic_transformation(self, c, a, b, factor):
        f, df = c.number(factor)
        if np.ndim(plain(b)) == 0:
            w, dw = c.vector(a)
            size = float(np.linalg.norm(w))
            h, dh = c.number(b)
            value = c.value()
            if size == 0.0:
                raise ValueError("Translation direction cannot be zero.")
            d, dd = w / size, dw / size
            dd = dd - np.outer(dd @ d, d)
            field = VelocityField.of(np.zeros((c.p, c.n)), scale=df / f)
            return self.similitude(c, value, field.after_translation(h * d, np.outer(dh, d) + h * dd))
        value = c.value()
        p, q = (_sphere_vector(c, c.vector(x), (0.0, np.zeros(c.p))) for x in (a, b))
        x = c.jet(-0.5 * f, -0.5 * df).exp()
        return _of_normals(value, [p * x - q * (1.0 / x), p - q])

    def spherical_inversion(self, c, center, squared_radius):
        return _of_normals(c.value(), [_sphere_vector(c, c.vector(center), c.number(squared_radius))])

    def circle_reflection(self, c, center, squared_radius, plane, distance):
        value = c.value()
        return _of_normals(value, [_sphere_vector(c, c.vector(center), c.number(squared_radius)),
                                   _plane_vector(c, _plane_normal(c, plane), c.number(distance))])

    def circular_rotation(self, c, *args):
        value = c.value()
        if len(args) == 5:
            center, square, plane, distance, angle = args
            sphere = _sphere_vector(c, c.vector(center), c.number(square))
            plane = _plane_vector(c, _plane_normal(c, plane), c.number(distance))
        else:
            center, radius, normal, angle = args
            x = c.tangent(*c.vector(center))
            unit = c.tangent(*c.vector(normal))
            unit = unit / unit.norm()
            r = c.jet(*c.number(radius))
            sphere = _sphere_vector(c, (x.value, x.rates), c.number(r * r))
            plane = _plane_vector(c, (unit.value, unit.rates), c.number(unit.dot(x)))
        sphere = sphere / sphere.norm()
        plane = plane - sphere * plane.inner_product(sphere)
        plane = plane / plane.norm()
        half = 0.5 * c.jet(*c.number(angle))
        return _of_normals(value, [sphere * half.cos() + plane * half.sin(), sphere])


def _of_normals(value, normals) -> SimilitudeTangent:
    t = SimilitudeTangent.from_normals(normals)
    return SimilitudeTangent(value, t.scale_rates, t.bivector_rates)


def _cga_vector(c, v, dv, w, s, ds) -> VectorTangent:
    g = c.space
    value = g._from_null_coordinates(v[:, None], np.array([w]), np.array([s]))[:, 0]
    rates = [g._from_null_coordinates(dv[i][:, None], np.zeros(1), np.array([ds[i]]))[:, 0] for i in range(c.p)]
    return VectorTangent(g.minkowski_space_base, value, np.array(rates))


def _sphere_vector(c, center, square) -> VectorTangent:
    (x, dx), (r, dr) = center, square
    return _cga_vector(c, x, dx, 1.0, 0.5 * (float(x @ x) - r), dx @ x - 0.5 * dr)


def _plane_vector(c, normal, distance) -> VectorTangent:
    return _cga_vector(c, *normal, 0.0, *distance)


def _plane_normal(c, plane):
    b = c.blade(plane)
    v = b.to_vector() if b.subspace_dimensions == 1 else b.ga_dual().to_vector()
    v = v / v.norm()
    return v.value, v.rates


def _cga_point(c, point, weight=1.0):
    x, dx = c.vector(point)
    return _null_vector(c, c.value(), c.number(weight), x, dx, dx @ x)


def _cga_hyper_plane(c, normal, distance, weight=1.0):
    x, dx = c.vector(normal)
    return _null_vector(c, c.value(), c.number(weight), x, dx, c.number(distance)[1])


def _cga_sphere_seed(sign: float):
    def rule(c, center, squared_radius, weight=1.0):
        x, dx = c.vector(center)
        return _null_vector(c, c.value(), c.number(weight), x, dx, dx @ x + 0.5 * sign * c.number(squared_radius)[1])

    return rule


def _cga_direction(c, attitude, weight=1.0):
    a = c.blade(attitude)
    zero = np.zeros(c.n)
    return _moved(c, c.value(), zero, np.zeros((c.p, c.n)), c.spin(a), a.weight_rates + _relative(*c.number(weight)))


def _cga_flat(is_opns: bool):
    def rule(c, center, attitude, weight=1.0):
        a = c.blade(attitude)
        return _moved(c, c.value(), *c.vector(center), c.spin(a), a.weight_rates + _relative(*c.number(weight)),
                      contains_infinity=is_opns)

    return rule


def _cga_round(c, center, attitude, squared_radius, weight=1.0):
    a = c.blade(attitude)
    return _moved(c, c.value(), *c.vector(center), c.spin(a), a.weight_rates + _relative(*c.number(weight)),
                  c.number(squared_radius)[1])


def _cga_flat_from_normal(c, distance, normal, weight=1.0):
    b = c.blade(normal)
    d, dd = c.number(distance)
    k = b.subspace_dimensions
    if k > 1 and (d != 0.0 or np.any(dd)) and np.any(b.basis_rates):
        raise ValueError("the offset direction depends on the basis of the normal blade, so a moving normal has a "
                         "derivative only for grade 1 or for a flat through the origin")
    value = c.value()
    rho = b.weight_rates + _relative(*c.number(weight))
    if k == 0:
        return SubspaceTangent(value, rho, np.zeros((c.p,) + value.basis_matrix.shape))
    q = b.value.basis_matrix
    first = np.eye(k)[0]
    a = c.space._from_null_coordinates(q, np.zeros(k), d * first)
    da = np.stack([c.space._from_null_coordinates(b.basis_rates[i], np.zeros(k), dd[i] * first) for i in range(c.p)])
    return SubspaceTangent._from_frame(value, b.value.weight * plain(weight), a, da, rho)


def _cga_flat_from_points(name: str):
    def rule(c, base, *points):
        attitude, center = _attitude_center(c, base, points)
        return getattr(c.space, name)(center, attitude)

    return rule


def _cga_round_from_points(name: str, sign: float):
    def rule(c, base, *points):
        attitude, center, square = _attitude_sphere(c, base, points)
        return getattr(c.space, name)(center, attitude, sign * square)

    return rule


def _cga_euclidean_part(c, blade):
    value = c.value()
    if blade.subspace_dimensions == 0:
        return SubspaceTangent(value, blade.weight_rates, np.zeros((c.p, c.n, 0)))
    v = c.space._to_null_coordinates(blade.value.basis_matrix)[0]
    dv = np.stack([c.space._to_null_coordinates(x)[0] for x in blade.basis_rates])
    return SubspaceTangent._from_frame(value, blade.value.weight, v, dv, blade.weight_rates)


def _cga_decode_round(c, blade, is_ipns=False, is_tangent=False):
    """Centre and squared radius with their rates."""
    g = c.space
    center, square = c.value()
    v, w, s = g._to_null_coordinates(blade.value.basis_matrix)
    k = w.size
    norm = float(np.linalg.norm(w))
    h = w.copy()
    h[0] += norm if w[0] >= 0.0 else -norm
    turn = np.eye(k) - np.outer(h, (2.0 / float(h @ h)) * h)
    v, s = v @ turn, s @ turn
    w0 = -norm if w[0] >= 0.0 else norm
    parts = [g._to_null_coordinates(x @ turn) for x in blade.basis_rates]
    dv, dw, ds = (np.stack([x[i] for x in parts]) for i in range(3))
    p = v[:, 0]
    if is_tangent and k == 1 and abs(s[0]) > abs(w0):
        w0 = float(p @ p) / (2.0 * s[0])
    p, z = p / w0, s[0] / w0
    dp = dv[:, :, 0] / w0 - np.outer(dw[:, 0] / w0, p)
    dz = ds[:, 0] / w0 - dw[:, 0] / w0 * z
    if k == 1:
        dcenter, dsquare = dp, 2.0 * (dz - dp @ p)
    else:
        # c = p + D y with (DᵀD) y = δ - Dᵀp. The rates of the columns of D lose their part with a weight.
        d, delta = v[:, 1:], s[1:]
        r = dw[:, 1:] / w0
        dd = dv[:, :, 1:] - np.einsum("i,pj->pij", v[:, 0], r)
        ddelta = ds[:, 1:] - s[0] * r
        gram = d.T @ d
        y = np.linalg.solve(gram, delta - d.T @ p)
        offset = d @ y
        inside = _t(dd) @ d
        right = ddelta - _t(dd) @ p - dp @ d - (inside + _t(inside)) @ y
        doffset = dd @ y + np.linalg.solve(gram, right.T).T @ d.T
        dcenter = dp + doffset
        dsquare = 2.0 * (doffset @ offset - dp @ p + dz)
    if is_tangent:
        return c.tangent(center, dcenter), 0.0
    return c.tangent(center, dcenter), c.jet(square, -dsquare if is_ipns else dsquare)


def _cga_point_vector(c, point):
    x, dx = c.vector(point)
    v = _cga_vector(c, x, dx, 1.0, 0.5 * float(x @ x), dx @ x)
    return VectorTangent(v.space, c.value(), v.rates)


def _null_parts(c, s: VectorTangent):
    v, w, z = c.space._to_null_coordinates(s.value[:, None])
    dv, dw, dz = c.space._to_null_coordinates(s.rates.T)
    return c.tangent(v[:, 0], dv.T), c.jet(float(w[0]), dw), c.jet(float(z[0]), dz)


def _cga_extract_point(c, v, w):
    x, weight, _ = _null_parts(c, v)
    t = x / weight
    return c.tangent(c.value(), t.rates)


def _cga_plane_normal_core(c, s):
    x, _, _ = _null_parts(c, s)
    return x.to_subspace()._with(c.value())


def _cga_plane_center_core(c, s, probe_point):
    value = c.value()
    if not isinstance(s, VectorTangent):
        s = VectorTangent(c.space.minkowski_space_base, s, np.zeros((c.p, c.space._dim)))
    x, _, delta = _null_parts(c, s)
    q = c.tangent(*(c.vector(probe_point) if probe_point is not None else c.vector(np.zeros(c.n))))
    return c.tangent(value, (q - x * ((x.dot(q) - delta) / x.dot(x))).rates)


def _cga_sphere_core(c, s):
    ok, w, center, square = c.value()
    if not ok:
        return ok, w, center, square
    x, weight, z = _null_parts(c, s)
    y = x / weight
    r = y.dot(y) - 2.0 * (z / weight)
    return ok, c.jet(w, weight.coefficients[1:]), c.tangent(center, y.rates), c.jet(square, r.coefficients[1:])


def _cga_plane_vector_norm(c, blade):
    x, _, _ = _null_parts(c, blade.to_vector())
    return x.dot(x).sqrt()


def _distance(c, squared: ScalarJet, point: VectorTangent) -> ScalarJet:
    # Below this size only rounding errors decide the direction to the point.
    if squared.value <= (c.space.tolerances.geometric * max(1.0, float(np.linalg.norm(point.value)))) ** 2:
        raise ValueError("the distance has no derivative where it is zero")
    return squared.sqrt()


def _distance_to(name: str, with_probe: bool):
    def rule(c, blade, point):
        p = c.tangent(*c.vector(point))
        b = c.blade(blade)
        d = p - (getattr(c.space, name)(b, p) if with_probe else getattr(c.space, name)(b))
        return _distance(c, d.dot(d), p)

    return rule


def _distance_to_round(is_ipns: bool):
    def rule(c, blade, point):
        g = c.space
        b = c.blade(blade)
        center, square = g._decode_round(b, is_ipns)
        p = c.tangent(*c.vector(point))
        x = p - center
        if is_ipns:
            across = g.decode_ipns_round_vga_normal(b).project_vector(x)
            along = x - across
        else:
            along = g.decode_opns_round_vga_attitude(b).project_vector(x)
            across = x - along
        length = _distance(c, along.dot(along), p)
        rest = length - square.sqrt() if square > 0.0 else length
        return _distance(c, across.dot(across) + rest * rest, p)

    return rule


def _by_value(c, *args, **kwargs):
    return c.value()


_CGA = {
    **_CGaMotions(cga_similitude, 1.0).rules(),
    "point": _cga_point, "ipns_hyper_plane": _cga_hyper_plane, "opns_round_seed": _cga_sphere_seed(1.0),
    "ipns_hyper_sphere": _cga_sphere_seed(-1.0), "opns_direction": _cga_direction, "opns_flat": _cga_flat(True),
    "ipns_flat": _cga_flat(False), "opns_round": _cga_round, "ipns_flat_from_normal": _cga_flat_from_normal,
    "opns_flat_from_points": _cga_flat_from_points("opns_flat"), "ipns_flat_from_points": _cga_flat_from_points("ipns_flat"),
    "opns_real_round": _cga_round_from_points("opns_round", 1.0),
    "opns_imaginary_round": _cga_round_from_points("opns_round", -1.0),
    "ipns_real_round": _cga_round_from_points("ipns_round", 1.0),
    "ipns_imaginary_round": _cga_round_from_points("ipns_round", -1.0),
    "euclidean_subspace": _embedded, "get_cga_euclidean_part": _cga_euclidean_part, "_decode_round": _cga_decode_round,
    "_point_vector": _cga_point_vector, "_extract_euclidean_point": _cga_extract_point,
    "_ipns_hyper_plane_vga_normal_core": _cga_plane_normal_core,
    "_ipns_hyper_plane_center_core": _cga_plane_center_core, "_try_decode_ipns_hyper_sphere_core": _cga_sphere_core,
    "_euclidean_norm_of_vector": _cga_plane_vector_norm,
    "opns_flat_distance_to_point": _distance_to("decode_opns_flat_center", True),
    "ipns_flat_distance_to_point": _distance_to("decode_ipns_flat_center", True),
    "opns_tangent_distance_to_point": _distance_to("decode_opns_tangent_center", False),
    "ipns_tangent_distance_to_point": _distance_to("decode_ipns_tangent_center", False),
    "opns_round_distance_to_point": _distance_to_round(False), "ipns_round_distance_to_point": _distance_to_round(True),
    "_is_ei_wedge_zero": _by_value, "_is_ei_contraction_zero": _by_value, "_is_null_blade": _by_value,
    "_is_point_metric_orthogonal_to": _by_value, "opns_flat_contains_point": _by_value,
    "opns_round_contains_point": _by_value,
}

_RULES = {"pga": _PGA, "cga": _CGA}


def with_rates(family: str):
    """A class decorator that lets the methods of a geometric space accept arguments with rates."""
    rules = _RULES[family]

    def wrap(method, rule):
        @functools.wraps(method)
        def call(self, *args, **kwargs):
            if any(map(has_rates, args)) or any(map(has_rates, kwargs.values())):
                return rule(_Call(self, method, args, kwargs), *args, **kwargs)
            return method(self, *args, **kwargs)

        return call

    def decorate(cls):
        for name, method in list(vars(cls).items()):
            if name in rules and callable(method):
                setattr(cls, name, wrap(method, rules[name]))
        return cls

    return decorate


__all__ = ["has_rates", "plain", "weighted", "with_rates"]
