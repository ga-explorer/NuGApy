"""Port of ``PGaGeometricSpace``: projective GA (dual / IPNS form) over a Galilean canonical space."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ..kernels.utils import real_array
from ..similitudes.canonical import CanonicalSimilitude
from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from . import _rates
from ._rates import has_rates, with_rates
from ._vectors import (DualQuaternion, angle as _angle, quaternion as as_quaternion, quaternion_rotation_matrix,
                       rotation_translation, vec)
from .motions import RigidVelocity
from .projective_maps import PGaProjectiveMap, affine_matrix


def _axis_frame_3d(axis_direction, zero_tol: float):
    """Unit axis ``d`` and two unit vectors ``u, v`` with ``(u, v, d)`` right-handed (C# inline code)."""
    a = vec(axis_direction, 3)
    axis_norm = float(np.linalg.norm(a))
    if axis_norm < zero_tol:
        return None
    d = a / axis_norm
    if abs(d[0]) < abs(d[1]):
        u = np.array([0.0, -d[2], d[1]]) if abs(d[0]) < abs(d[2]) else np.array([-d[1], d[0], 0.0])
    else:
        u = np.array([d[2], 0.0, -d[0]]) if abs(d[1]) < abs(d[2]) else np.array([-d[1], d[0], 0.0])
    u = u / np.linalg.norm(u)
    v = np.array([d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]])
    return d, u, v


class PGaPlane(NamedTuple):
    """A hyperplane ``n·x + δ = 0`` with a unit normal, and the weight of its blade."""

    normal: np.ndarray
    origin_distance: float
    weight: float


class PGaLine(NamedTuple):
    """A line of the three-dimensional space with a unit direction, its moment and the weight of its blade.

    The moment is ``c × d`` for any point c of the line.
    """

    direction: np.ndarray
    moment: np.ndarray
    weight: float


class PGaFlat(NamedTuple):
    """The attitude of a flat, whose weight is the weight of the flat, and the point of the flat nearest to a probe."""

    attitude: object
    center: np.ndarray


class EuclideanMotion(NamedTuple):
    """The map ``x ↦ s R x + t``."""

    rotation: np.ndarray
    translation: np.ndarray
    scaling_factor: float = 1.0


@with_rates("pga")
class PGaGeometricSpace:
    """PGA: points are grade-n blades (meets of hyperplanes), hyperplanes are vectors ``n + δ e0``."""

    @classmethod
    def create(cls, base=None, euclidean_space_base=None) -> "PGaGeometricSpace":
        """``create(n)``, ``create(euclidean_space)``, ``create(galilean_space)`` or ``create(galilean, euclidean)``."""
        if isinstance(base, (int, np.integer)):
            return cls(CanonicalQuadraticSpace.galilean(int(base) + 1), EuclideanQuadraticSpace.euclidean(int(base)))
        if isinstance(base, EuclideanQuadraticSpace):
            return cls(CanonicalQuadraticSpace.galilean(base.dimensions + 1), base)
        if euclidean_space_base is None:
            euclidean_space_base = EuclideanQuadraticSpace.euclidean(base.dimensions - 1)
        return cls(base, euclidean_space_base)

    def __init__(self, galilean_space_base: CanonicalQuadraticSpace, euclidean_space_base: EuclideanQuadraticSpace) -> None:
        if galilean_space_base.dimensions - 1 != euclidean_space_base.dimensions:
            raise RuntimeError("Galilean space dimensions must be Euclidean dimensions + 1.")
        if not galilean_space_base.is_galilean:
            raise RuntimeError("Quadratic space has a non-Galilean signature.")
        self.galilean_space_base = galilean_space_base
        self.euclidean_space_base = euclidean_space_base

    @property
    def tolerances(self):
        return self.galilean_space_base.tolerances

    @property
    def _dim(self) -> int:
        return self.galilean_space_base.dimensions

    # ------------------------------------------------------------------ elements (dual PGA / IPNS)
    def e0(self, weight: float = 1.0):
        v = np.zeros(self._dim)
        v[-1] = 1.0
        return self.galilean_space_base.vector(v, weight=weight)

    def euclidean_subspace(self, euclidean_direction, set_unit_weight: bool = False):
        basis_e = euclidean_direction.basis_matrix
        k = basis_e.shape[1]
        weight = 1.0 if set_unit_weight else euclidean_direction.weight
        if k == 0:
            return self.galilean_space_base.scalar(weight)
        m = np.zeros((self._dim, k))
        m[: basis_e.shape[0], :] = basis_e
        return self.galilean_space_base.subspace(m, weight, assume_orthonormal=True)

    def point(self, position, weight: float = 1.0):
        """``(e1 - x1 e0) ∧ (e2 - x2 e0) ∧ ...``."""
        dim = self._dim
        n = dim - 1
        p = vec(position)
        if p.shape[0] != n:
            raise ValueError(f"Position dimension must be {n}.")
        m = np.zeros((dim, n))
        for i in range(n):
            m[i, i] = 1.0
            m[dim - 1, i] = -p[i]
        return self.galilean_space_base.subspace(m, weight, assume_orthonormal=False)

    def hyper_plane(self, normal, origin_distance: float, weight: float = 1.0):
        dim = self._dim
        n = dim - 1
        nv = vec(normal)
        if nv.shape[0] != n:
            raise ValueError(f"Normal dimension must be {n}.")
        v = np.zeros(dim)
        v[:n] = nv
        v[dim - 1] = origin_distance
        return self.galilean_space_base.vector(v, weight=weight)

    def line(self, position, direction, weight: float = 1.0):
        """A line through ``position`` with ``direction``."""
        return self.flat(position, self.euclidean_space_base.vector(vec(direction)), weight)

    def line_from_plucker(self, direction, moment, weight: float = 1.0):
        """C# ``Line(ILinFloat64Vector3D direction, ILinFloat64Vector3D moment)``: a 3D line from Plücker coordinates."""
        if self._dim != 4:
            raise RuntimeError("Plücker line creation is only valid in 3D Euclidean spaces (4D PGA).")
        d = vec(direction, 3)
        m = vec(moment, 3)
        dir_sq = float(d @ d)
        if dir_sq < self.tolerances.geometric:
            raise ValueError("Direction cannot be zero.")
        p = np.cross(d, m) / dir_sq
        return self.line(p, d, weight)

    def direction(self, direction, weight: float = 1.0):
        """An ideal point: the Hodge dual of the plane through the origin with this normal."""
        dim = self._dim
        n = dim - 1
        d = vec(direction)
        if d.shape[0] != n:
            raise ValueError(f"Direction dimension must be {n}.")
        v = np.zeros(dim)
        v[:n] = d
        return self.galilean_space_base.vector(v, weight=weight).hodge_dual()

    def ideal_line(self, normal_direction, weight: float = 1.0):
        return self.hyper_plane(normal_direction, 0.0).ga_op(self.e0()).with_scaled_weight(weight)

    def flat(self, center, attitude, weight: float = 1.0):
        """A flat through ``center`` with Euclidean ``attitude`` (see :meth:`flat_from_points` for the points overload)."""
        dim = self._dim
        n = dim - 1
        k = attitude.subspace_dimensions
        parity = -1.0 if k % 2 == 0 else 1.0
        star = attitude.ga_dual(parity)
        k_star = star.subspace_dimensions
        if k_star == 0:
            return self.galilean_space_base.scalar(weight * star.weight)
        c = vec(center)
        a = star.basis_matrix
        m = np.zeros((dim, k_star))
        m[:n, :] = a[:n, :]
        for col in range(k_star):
            dist = 0.0
            for row in range(n):
                dist += c[row] * a[row, col]
            m[dim - 1, col] = -dist
        return self.galilean_space_base.subspace(m, star.weight * weight, assume_orthonormal=False)

    def flat_from_points(self, euclidean_space_base: EuclideanQuadraticSpace, *points):
        attitude, center = euclidean_space_base.get_affine_flat_attitude_center([vec(p) for p in points])
        return self.flat(center, attitude)

    # ------------------------------------------------------------------ primal elements
    def dual_point(self, position, weight: float = 1.0):
        return self.point(position, weight).hodge_dual()

    def dual_hyper_plane(self, normal, distance: float, weight: float = 1.0):
        return self.hyper_plane(normal, distance, weight).hodge_dual()

    def dual_line(self, position, direction, weight: float = 1.0):
        return self.line(position, direction, weight).hodge_dual()

    def dual_direction(self, direction, weight: float = 1.0):
        dim = self._dim
        n = dim - 1
        d = vec(direction)
        if d.shape[0] != n:
            raise ValueError(f"Direction dimension must be {n}.")
        v = np.zeros(dim)
        v[:n] = d
        return self.galilean_space_base.vector(v, weight=weight)

    def dual_flat(self, center, attitude, weight: float = 1.0):
        return self.flat(center, attitude, weight).hodge_dual()

    # ------------------------------------------------------------------ decoders (dual PGA / IPNS)
    def _euclidean_rows(self) -> slice:
        return slice(0, self._dim - 1)

    def _parity(self, attitude_dimension: int) -> float:
        """The sign between the attitude of a flat and the normal blade that :meth:`flat` stores."""
        return -1.0 if attitude_dimension % 2 == 0 else 1.0

    def is_ideal(self, blade) -> bool:
        """Whether the element lies at infinity: ``e_0 ∧ X = 0``, so the blade has no finite point."""
        q = blade.value.basis_matrix if has_rates(blade) else blade.basis_matrix
        if q.shape[1] == 0:
            return False
        # The blade contains e_0 if the Euclidean parts of its vectors are dependent.
        smallest = float(np.linalg.svd(q[:-1, :], compute_uv=False)[-1]) if q.shape[1] < self._dim else 0.0
        return smallest <= self.tolerances.geometric

    def _check_finite(self, blade) -> None:
        if self.is_ideal(blade):
            raise ValueError("the element lies at infinity, so it has no position")

    def _nearest_point(self, flat, probe_point) -> np.ndarray:
        n = self._dim - 1
        x = np.zeros(n) if probe_point is None else vec(probe_point, n)
        self._check_finite(flat)
        if flat.subspace_dimensions == 0:
            return x.copy()
        # The planes nⱼ·x + δⱼ = 0 of the flat are the columns of the basis.
        a, d = flat.basis_matrix[:n, :], flat.basis_matrix[n, :]
        q, r = np.linalg.qr(a)
        return x - q @ np.linalg.solve(r.T, a.T @ x + d)

    def decode_center(self, flat, probe_point=None) -> np.ndarray:
        """The point of a flat nearest to a probe point, or to the origin."""
        return self._nearest_point(flat, probe_point)

    def decode_attitude(self, flat):
        """The weighted Euclidean attitude of a flat, the inverse of :meth:`flat`."""
        n = self._dim - 1
        k = flat.subspace_dimensions
        if k == 0:
            return self.euclidean_space_base.scalar(flat.weight).ga_undual(self._parity(n))
        self._check_finite(flat)
        star = self.euclidean_space_base.subspace(np.array(flat.basis_matrix[:n, :]), flat.weight)
        return star.ga_undual(self._parity(n - k))

    def decode_flat(self, flat, probe_point=None) -> PGaFlat:
        """Attitude and centre of a finite flat."""
        return PGaFlat(self.decode_attitude(flat), self.decode_center(flat, probe_point))

    def decode_point(self, blade) -> np.ndarray:
        """The position of a finite point."""
        if blade.subspace_dimensions != self._dim - 1:
            raise ValueError(f"A point is a blade of grade {self._dim - 1}.")
        return self.decode_center(blade)

    def decode_direction(self, blade) -> np.ndarray:
        """The weighted direction of an ideal point, the inverse of :meth:`direction`."""
        if blade.subspace_dimensions != self._dim - 1:
            raise ValueError(f"An ideal point is a blade of grade {self._dim - 1}.")
        if not self.is_ideal(blade):
            raise ValueError("the point is finite, so it is not a direction")
        return np.array(blade.hodge_undual().to_vector()[: self._dim - 1])

    def decode_hyper_plane(self, blade) -> PGaPlane:
        """Unit normal, distance and weight of a finite hyperplane, for ``weight · (n + δ e_0)``."""
        if blade.subspace_dimensions != 1:
            raise ValueError("A hyperplane is a blade of grade 1.")
        self._check_finite(blade)
        v = blade.to_vector()
        if has_rates(v):
            normal = v._part(self.euclidean_space_base, self._euclidean_rows())
            size = normal.norm()
            return PGaPlane(normal / size, v[self._dim - 1] / size, size)
        size = float(np.linalg.norm(v[:-1]))
        return PGaPlane(v[:-1] / size, float(v[-1]) / size, size)

    def decode_line_3d(self, blade) -> PGaLine:
        """Direction, moment and weight of a finite line, the inverse of :meth:`line` and :meth:`line_from_plucker`."""
        if self._dim != 4:
            raise RuntimeError("Line decoding is only valid in 3D Euclidean spaces (4D PGA).")
        if blade.subspace_dimensions != 2:
            raise ValueError("A line is a blade of grade 2.")
        direction = self.decode_attitude(blade).to_vector()
        center = self.decode_center(blade)
        if has_rates(direction):
            size = direction.norm()
            d = direction / size
            m = type(d)(d.space, np.cross(center.value, d.value),
                        np.cross(center.rates, d.value) + np.cross(center.value, d.rates))
            return PGaLine(d, m, size)
        direction = np.asarray(direction, dtype=np.float64)
        size = float(np.linalg.norm(direction))
        d = direction / size
        return PGaLine(d, np.cross(center, d), size)

    def decode_motion(self, motor) -> EuclideanMotion:
        """Rotation matrix and translation of a versor. The matrix has determinant -1 for an odd versor."""
        n = self._dim - 1
        s = np.asarray(motor.get_similarity_matrix(), dtype=np.float64)
        r = s[:n, :n].copy()
        # The versor maps the plane n + δ e_0 to R n + (δ - R n·t) e_0.
        return EuclideanMotion(r, -r @ s[n, :n])

    def get_velocity(self, motor, direction: int = 1, in_body: bool = False) -> RigidVelocity:
        """The velocity of a moving body along a direction, from its motor with rates.

        The result is in the fixed frame, or in the frame of the body if ``in_body`` is true.
        """
        field = _rates.pga_velocity_field(self, motor)
        velocity = RigidVelocity(field.linear[direction - 1], field.angular[direction - 1])
        return velocity.in_body(*self.decode_motion(motor.value)[:2]) if in_body else velocity

    # ------------------------------------------------------------------ versors
    def _sim(self, normals) -> CanonicalSimilitude:
        return CanonicalSimilitude(self.galilean_space_base, normals, 1.0)

    def _identity(self) -> CanonicalSimilitude:
        return self.galilean_space_base.similitude(np.zeros((self._dim, 0)))

    def reflection(self, pga_flat) -> CanonicalSimilitude:
        """The reflection in a finite flat: in a plane, about a line, or in a point."""
        if pga_flat.subspace_dimensions == 0:
            return self._identity()
        self._check_finite(pga_flat)
        # The reflections in the planes of the flat commute only if their Euclidean normals are orthogonal. The columns
        # of the basis are orthogonal together with their e_0 entries, which is a different condition.
        q = pga_flat.basis_matrix
        r = np.linalg.qr(q[:-1, :], mode="r")
        return self._sim(np.linalg.solve(r.T, q.T).T)

    def motor_from_bivector(self, pga_bivector) -> CanonicalSimilitude:
        """Motor ``exp(B)`` of a PGA 2-blade, read as bivector coefficients ``C`` (generator ``L = C M``).

        C# passes the coefficient matrix where an isometry generator is expected; in the degenerate
        Galilean metric ``C`` is not metric-skew, so the C# result is not the exponential of ``B``
        (CSHARP_UPDATES.md item 11).
        """
        if pga_bivector.subspace_dimensions != 2:
            raise ValueError("Generator must be a 2-blade (bivector).")
        return self.galilean_space_base.similitude_from_bivector_coefficients_matrix(pga_bivector.get_bivector_matrix())

    def bivector_from_motor(self, motor: CanonicalSimilitude):
        """The 2-blade ``B`` with ``exp(B) = motor`` (inverse of :meth:`motor_from_bivector`).

        The logarithm must be simple (a rotation about a line or a translation); a general screw
        motion has a non-simple logarithm and raises ``ValueError``. C# passes the generator matrix
        ``L``, which is not skew-symmetric here, so it always fails (CSHARP_UPDATES.md item 11).
        """
        log = motor.get_logarithm_bivector()
        if not log.is_simple_blade():
            raise ValueError("The motor logarithm is not a simple bivector (for example a screw motion).")
        return self.galilean_space_base.bivector_subspace_from_matrix(log.coefficients_matrix)

    def motor_interpolate(self, motor_a: CanonicalSimilitude, motor_b: CanonicalSimilitude, t: float) -> CanonicalSimilitude:
        if t <= 0.0:
            return motor_a
        if t >= 1.0:
            return motor_b
        m_rel = motor_b.compose(motor_a.get_inverse())
        b = m_rel.get_logarithm_matrix() * t
        return self.galilean_space_base.similitude_from_bivector_isometry_generator_matrix(b).compose(motor_a)

    def motor_look_at_3d(self, position, target, up) -> CanonicalSimilitude:
        if self._dim != 4:
            raise RuntimeError("LookAt motor is only valid in 3D Euclidean spaces (4D PGA).")
        p, t, upv = vec(position, 3), vec(target, 3), vec(up, 3)
        f = t - p
        f_norm = math.sqrt(float(f @ f))
        if f_norm < self.tolerances.geometric:
            raise ValueError("Position and target are too close.")
        f = f / f_norm
        r = np.array([f[1] * upv[2] - f[2] * upv[1], f[2] * upv[0] - f[0] * upv[2], f[0] * upv[1] - f[1] * upv[0]])
        r_norm = math.sqrt(float(r @ r))
        if r_norm < self.tolerances.geometric:
            raise ValueError("Up vector is parallel to forward vector.")
        r = r / r_norm
        u = np.array([r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]])
        # Local-to-world rotation: its columns are the images of the local x, y and z axes.
        # C# fills these vectors in as rows (the inverse rotation), so the local -Z axis does
        # not point at the target (CSHARP_UPDATES.md item 11).
        rot = np.column_stack([r, u, -f])
        return self.translation(p).compose(self.euclidean_rotation(rot))

    def translation(self, pga_translation_vector) -> CanonicalSimilitude:
        a = vec(pga_translation_vector)
        a_norm = float(np.linalg.norm(a))
        if a_norm < self.tolerances.geometric:
            return self._identity()
        dim = self._dim
        n = dim - 1
        normals = np.zeros((dim, 2))
        normals[:n, 0] = a[:n] / a_norm
        normals[:n, 1] = a[:n] / a_norm
        normals[n, 1] = 0.5 * a_norm
        return self.galilean_space_base.similitude(normals)

    def translation_from_points(self, from_point, to_point) -> CanonicalSimilitude:
        n = self._dim - 1
        a, b = vec(from_point), vec(to_point)
        if a.shape[0] != n or b.shape[0] != n:
            raise ValueError(f"Points must have dimension {n}.")
        return self.translation(b - a)

    def hyper_plane_reflection(self, euclidean_normal, origin_distance: float) -> CanonicalSimilitude:
        dim = self._dim
        n = dim - 1
        nv = vec(euclidean_normal)
        if nv.shape[0] != n:
            raise ValueError(f"Normal dimension must be {n}.")
        m = np.zeros((dim, 1))
        m[:n, 0] = nv
        m[dim - 1, 0] = origin_distance
        return self._sim(m)

    def euclidean_rotation_around_point_2d(self, euclidean_point, angle) -> CanonicalSimilitude:
        dim = self._dim
        if dim - 1 != 2:
            raise RuntimeError("This method is only valid for 2D Euclidean spaces.")
        ang = _angle(angle)
        if abs(ang.radians_value) < self.tolerances.geometric:
            return self._identity()
        c, s = ang.half_polar_angle()
        p = vec(euclidean_point, 2)
        m = np.zeros((dim, 2))
        # Column 0 is applied last: the hyperplane turned by θ/2 (x ↦ R(θ) x about p, counterclockwise).
        # C# lists the two hyperplanes in the other order, which rotates by -θ (CSHARP_UPDATES.md item 11).
        m[0, 1], m[1, 1] = 1.0, 0.0
        m[0, 0], m[1, 0] = c, s
        m[dim - 1, 1] = -p[0]
        m[dim - 1, 0] = -(p[0] * c + p[1] * s)
        return self._sim(m)

    def euclidean_rotation_around_axis_3d(self, euclidean_point, axis_direction, angle) -> CanonicalSimilitude:
        dim = self._dim
        if dim - 1 != 3:
            raise RuntimeError("This method is only valid for 3D Euclidean spaces.")
        ang = _angle(angle)
        if abs(ang.radians_value) < self.tolerances.geometric:
            return self._identity()
        frame = _axis_frame_3d(axis_direction, self.tolerances.zero)
        if frame is None:
            raise ValueError("Axis direction cannot be zero.")
        _, u, v = frame
        c, s = ang.half_polar_angle()
        n1, n2 = u, c * u + s * v
        p = vec(euclidean_point, 3)
        m = np.zeros((dim, 2))
        # n1 is applied first, so it is the last column (right-hand rotation by θ about the axis;
        # C# applies n2 first and rotates by -θ, CSHARP_UPDATES.md item 11).
        m[:3, 1], m[:3, 0] = n1, n2
        m[dim - 1, 1] = -float(p @ n1)
        m[dim - 1, 0] = -float(p @ n2)
        return self._sim(m)

    def screw_motion_3d(self, euclidean_axis_point, axis_direction, rotation_angle, translation_distance: float) -> CanonicalSimilitude:
        dim = self._dim
        if dim - 1 != 3:
            raise RuntimeError("Screw motion is only valid for 3D Euclidean spaces.")
        ang = _angle(rotation_angle)
        needs_rot = abs(ang.radians_value) > self.tolerances.geometric
        needs_tr = abs(translation_distance) > self.tolerances.geometric
        if not needs_rot and not needs_tr:
            return self._identity()
        frame = _axis_frame_3d(axis_direction, self.tolerances.zero)
        if frame is None:
            raise ValueError("Axis direction cannot be zero.")
        d, u, v = frame
        cols = []
        if needs_rot:
            c, s = ang.half_polar_angle()
            n1, n2 = u, c * u + s * v
            p = vec(euclidean_axis_point, 3)
            c1 = np.zeros(dim); c1[:3] = n1; c1[dim - 1] = -float(p @ n1)
            c2 = np.zeros(dim); c2[:3] = n2; c2[dim - 1] = -float(p @ n2)
            cols += [c2, c1]  # n1 applied first (see euclidean_rotation_around_axis_3d)
        if needs_tr:
            c1 = np.zeros(dim); c1[:3] = d
            c2 = np.zeros(dim); c2[:3] = d; c2[dim - 1] = translation_distance / 2.0
            cols += [c1, c2]
        return self._sim(np.column_stack(cols))

    def euclidean_rotation(self, euclidean_rotation) -> CanonicalSimilitude:
        dim = self._dim
        n = dim - 1
        r = np.asarray(euclidean_rotation, dtype=float)
        if r.shape != (n, n):
            raise ValueError("Rotation matrix must match Euclidean dimensions.")
        m = np.zeros((dim, dim))
        m[:n, :n] = r
        m[n, n] = 1.0
        return self.galilean_space_base.similitude_from_isometry_matrix(m, 1.0)

    def euclidean_rotation_from_quaternion_3d(self, quaternion) -> CanonicalSimilitude:
        if self._dim - 1 != 3:
            raise RuntimeError("This method is only valid for 3D Euclidean spaces.")
        q = as_quaternion(quaternion)
        if float(np.linalg.norm(q)) < self.tolerances.zero:
            raise ValueError("Quaternion cannot be zero.")
        return self.euclidean_rotation(quaternion_rotation_matrix(q))

    def motor_from_dual_quaternion_3d(self, dual_quaternion: DualQuaternion) -> CanonicalSimilitude:
        r, t = rotation_translation(dual_quaternion)
        return self.translation(t).compose(self.euclidean_rotation_from_quaternion_3d(r))

    def point_reflection(self, euclidean_point) -> CanonicalSimilitude:
        dim = self._dim
        n = dim - 1
        p = vec(euclidean_point)
        if p.shape[0] != n:
            raise ValueError(f"Point dimension must be {n}.")
        m = np.zeros((dim, n))
        for i in range(n):
            m[i, i] = 1.0
            # The hyperplane x_i = p_i is e_i - p_i e0 (see point()); C# writes +p_i, which
            # reflects in -p (CSHARP_UPDATES.md item 11).
            m[dim - 1, i] = -p[i]
        return self._sim(m)

    def line_reflection_3d(self, point_on_line, line_direction) -> CanonicalSimilitude:
        dim = self._dim
        if dim - 1 != 3:
            raise RuntimeError("Line reflection is only valid for 3D Euclidean spaces.")
        frame = _axis_frame_3d(line_direction, self.tolerances.zero)
        if frame is None:
            raise ValueError("Line direction cannot be zero.")
        _, u, v = frame
        p = vec(point_on_line, 3)
        m = np.zeros((dim, 2))
        m[:3, 0], m[:3, 1] = u, v
        m[dim - 1, 0] = -float(p @ u)
        m[dim - 1, 1] = -float(p @ v)
        return self._sim(m)

    def glide_reflection(self, euclidean_normal, origin_distance: float, translation_vector) -> CanonicalSimilitude:
        dim = self._dim
        n = dim - 1
        nv, t = vec(euclidean_normal), vec(translation_vector)
        if nv.shape[0] != n or t.shape[0] != n:
            raise ValueError(f"Vectors must have dimension {n}.")
        t_norm = float(np.linalg.norm(t))
        if t_norm < self.tolerances.geometric:
            return self.hyper_plane_reflection(nv, origin_distance)
        if abs(float(nv @ t)) > self.tolerances.geometric:
            raise ValueError("Translation vector must be orthogonal to the plane normal for a proper glide reflection.")
        m = np.zeros((dim, 3))
        m[:n, 0] = nv
        m[dim - 1, 0] = origin_distance
        t_dir = t / t_norm
        m[:n, 1] = t_dir
        m[:n, 2] = t_dir
        m[dim - 1, 2] = 0.5 * t_norm
        return self._sim(m)

    def motor_to_align_planes(self, normal_a, dist_a: float, normal_b, dist_b: float) -> CanonicalSimilitude:
        """Motor that maps the oriented plane ``n_a + δ_a e0`` onto ``n_b + δ_b e0`` (unit normals).

        Generic case: the reflection in plane A, then in the bisector plane ``(n_a + n_b)/|n_a + n_b|``.
        Anti-parallel normals: a half-turn about a line of the mid-plane, i.e. reflections in the
        mid-plane ``n_a + ½(δ_a - δ_b) e0`` and in a plane orthogonal to it.
        C# stores plane A in column 0, which the similitude applies last, so its motor is the
        reverse composition; its anti-parallel branch reflects in A and a plane orthogonal to A,
        which leaves A in place (CSHARP_UPDATES.md item 11).
        """
        dim = self._dim
        n = dim - 1
        na, nb = vec(normal_a), vec(normal_b)
        if na.shape[0] != n or nb.shape[0] != n:
            raise ValueError(f"Normals must have dimension {n}.")
        bis = na + nb
        bis_sq = float(bis @ bis)
        m = np.zeros((dim, 2))
        if bis_sq < self.tolerances.geometric:
            ortho = np.zeros(n)
            max_idx = int(np.argmax(np.abs(na)))
            ortho[(max_idx + 1) % n] = 1.0
            tangent = ortho - float(ortho @ na) * na
            tangent = tangent / np.linalg.norm(tangent)
            m[:n, 1] = na
            m[dim - 1, 1] = (dist_a - dist_b) / 2.0
            m[:n, 0] = tangent
            return self._sim(m)
        mag = math.sqrt(bis_sq)
        # The last column is applied first: plane A, then the bisector plane.
        m[:n, 1] = na
        m[dim - 1, 1] = dist_a
        m[:n, 0] = bis / mag
        m[dim - 1, 0] = (dist_a + dist_b) / mag
        return self._sim(m)

    # ------------------------------------------------------------------ affine maps, homographies and cameras
    def affine_map(self, linear=None, translation=None, output_space: "PGaGeometricSpace | None" = None):
        """The map ``x ↦ L x + t``, as a :class:`~nuga.geometry.PGaProjectiveMap`. L need not be invertible or square."""
        matrix = affine_matrix(self._dim - 1, linear, translation, None if output_space is None else output_space._dim - 1)
        return PGaProjectiveMap(self, output_space or self._of_dimensions(matrix.shape[0] - 1), matrix)

    def motor_map(self, motor):
        """The map of a versor. With it, a motor can be combined with a camera or an affine map."""
        r, t = self.decode_motion(motor)[:2]
        return self.affine_map(r, t)

    def homography(self, matrix, output_space: "PGaGeometricSpace | None" = None):
        """The map ``(x, 1) ↦ H (x, 1)`` of homogeneous coordinates, for an invertible matrix H."""
        result = PGaProjectiveMap(self, output_space or self, matrix)
        if not result.outermorphism.is_invertible:
            raise ValueError("The matrix of a homography must be invertible.")
        return result

    def pinhole_camera(self, calibration, rotation=None, translation=None, image_space: "PGaGeometricSpace | None" = None):
        """The camera ``(u, 1) ∝ K (R x + t)``, which maps to a space with one dimension less.

        R and t take the coordinates of the world to those of the camera, which looks along its last axis. K is the calibration matrix.
        """
        n = self._dim - 1
        k = real_array(calibration)
        if n < 2 or k.shape != (n, n):
            raise ValueError(f"The calibration matrix must have the size {n}×{n}.")
        matrix = k @ affine_matrix(n, rotation, translation, n)[:n]
        result = PGaProjectiveMap(self, image_space or self._of_dimensions(n - 1), matrix)
        if result.outermorphism.rank < n:
            raise ValueError("The calibration and the rotation must be invertible.")
        return result

    def _of_dimensions(self, n: int) -> "PGaGeometricSpace":
        return self if n == self._dim - 1 else PGaGeometricSpace.create(n)


__all__ = ["EuclideanMotion", "PGaFlat", "PGaGeometricSpace", "PGaLine", "PGaPlane"]
