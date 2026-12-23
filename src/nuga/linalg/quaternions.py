"""Quaternions as rotors of 3-D space, and dual quaternions for rigid motions, points, lines and planes.

Conventions (those of the C# library, so stored components can be exchanged):

* A :class:`Quaternion` is stored as (w, x, y, z). The rotation by θ about the unit axis n (right-hand rule) is
  ``(cos θ/2, −sin θ/2 · n)``: the imaginary part is the bivector part of a geometric-algebra rotor.
  This is the conjugate of the convention of most graphics libraries (and of SciPy).
* The real part of a :class:`DualQuaternion` motion is ``(cos θ/2, +sin θ/2 · n)``, the usual convention for rigid
  motions. :meth:`DualQuaternion.rotation` returns the rotation as a :class:`Quaternion`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, NamedTuple, Sequence

import numpy as np

DEFAULT_TOLERANCE = 1e-12


def _vec3(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if v.shape != (3,):
        raise ValueError("A 3-D vector is required.")
    return v


def _unit3(v, what: str = "axis") -> np.ndarray:
    v = _vec3(v)
    norm = math.hypot(*v)
    if norm == 0:
        raise ValueError(f"The {what} must not be zero.")
    return v / norm


@dataclass(frozen=True, slots=True)
class Quaternion:
    """w + x i + y j + z k.

    With the rotor convention of this class the product ``a * b`` rotates by a first and then by b, which is what
    ``a.then(b)`` says in words. (The real parts of :class:`DualQuaternion` compose the other way round.)
    """

    w: float
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    # ---- creation

    @classmethod
    def identity(cls) -> "Quaternion":
        """The quaternion 1."""
        return cls(1.0)

    @classmethod
    def zero(cls) -> "Quaternion":
        """The quaternion 0."""
        return cls(0.0)

    @classmethod
    def from_scalar_vector(cls, scalar: float, vector) -> "Quaternion":
        """``scalar + v_x i + v_y j + v_z k``."""
        return cls(float(scalar), *_vec3(vector).tolist())

    @classmethod
    def from_axis_angle(cls, axis, angle: float) -> "Quaternion":
        """Right-handed rotation by ``angle`` (radians) about ``axis``."""
        return cls.from_scalar_vector(math.cos(angle / 2), -math.sin(angle / 2) * _unit3(axis))

    @classmethod
    def from_rotation_vector(cls, vector) -> "Quaternion":
        """The rotation about ``vector`` by its length in radians."""
        v = _vec3(vector)
        angle = math.hypot(*v)
        return cls.from_scalar_vector(math.cos(angle / 2), -0.5 * np.sinc(angle / (2 * math.pi)) * v)

    @classmethod
    def from_matrix(cls, m) -> "Quaternion":
        """From a 3 × 3 rotation matrix (Shepperd's method); the sign is chosen so that w ≥ 0."""
        m = np.asarray(m, dtype=float)
        if m.shape != (3, 3):
            raise ValueError("A 3 × 3 matrix is required.")
        t = np.trace(m)
        k = int(np.argmax([t, *np.diag(m)]))
        if k == 0:
            q = np.array([1 + t, m[1, 2] - m[2, 1], m[2, 0] - m[0, 2], m[0, 1] - m[1, 0]])
        else:
            i = k - 1
            j, l = (i + 1) % 3, (i + 2) % 3
            q = np.empty(4)
            q[0] = m[j, l] - m[l, j]
            q[1 + i] = 1 + m[i, i] - m[j, j] - m[l, l]
            q[1 + j] = m[i, j] + m[j, i]
            q[1 + l] = m[i, l] + m[l, i]
        q /= np.linalg.norm(q)
        return cls(*(-q if q[0] < 0 else q).tolist())

    @classmethod
    def from_yaw_pitch_roll(cls, yaw: float, pitch: float, roll: float) -> "Quaternion":
        """Roll about z first, then pitch about x, then yaw about y."""
        return (cls.from_axis_angle((0, 0, 1), roll).then(cls.from_axis_angle((1, 0, 0), pitch))
                .then(cls.from_axis_angle((0, 1, 0), yaw)))

    @classmethod
    def between(cls, source, target) -> "Quaternion":
        """The shortest rotation that takes the direction of ``source`` to that of ``target``.

        Opposite vectors are rotated by a half-turn about an axis orthogonal to ``source``.
        """
        a, b = _unit3(source, "source vector"), _unit3(target, "target vector")
        # half-angle from the two diagonals of the rhombus: accurate for nearly equal and nearly opposite vectors
        plus, minus = np.linalg.norm(a + b), np.linalg.norm(b - a)
        n = np.cross(a, b - a if plus >= minus else b + a)
        norm = np.linalg.norm(n)
        if norm == 0:
            n = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
            norm = np.linalg.norm(n)
        q = np.r_[plus, -minus * n / norm] / math.hypot(plus, minus)
        return cls(*q.tolist())

    # ---- components

    @property
    def vector(self) -> np.ndarray:
        """The part (x, y, z) as an array."""
        return np.array([self.x, self.y, self.z])

    def to_array(self) -> np.ndarray:
        """(w, x, y, z)."""
        return np.array([self.w, self.x, self.y, self.z])

    def dot(self, other: "Quaternion") -> float:
        """The Euclidean inner product of the four components."""
        return self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z

    @property
    def norm(self) -> float:
        """The Euclidean length of the four components."""
        return math.hypot(self.w, self.x, self.y, self.z)

    def is_near(self, other: "Quaternion", tolerance: float = DEFAULT_TOLERANCE) -> bool:
        """True if the components differ by at most the tolerance."""
        return (self - other).norm <= tolerance

    def is_same_rotation(self, other: "Quaternion", tolerance: float = DEFAULT_TOLERANCE) -> bool:
        """q and −q are the same rotation."""
        a, b = self.normalized(), other.normalized()
        return min((a - b).norm, (a + b).norm) <= tolerance

    # ---- arithmetic

    def __neg__(self):
        return Quaternion(-self.w, -self.x, -self.y, -self.z)

    def __add__(self, o):
        return Quaternion(self.w + o.w, self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o):
        return Quaternion(self.w - o.w, self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, o):
        """The Hamilton product, or multiplication by a number."""
        if not isinstance(o, Quaternion):
            return Quaternion(self.w * o, self.x * o, self.y * o, self.z * o)
        a, b, c, d, e, f, g, h = self.w, self.x, self.y, self.z, o.w, o.x, o.y, o.z
        return Quaternion(a * e - b * f - c * g - d * h, a * f + b * e + c * h - d * g,
                          a * g - b * h + c * e + d * f, a * h + b * g - c * f + d * e)

    __rmul__ = __mul__  # only reached for numbers

    def __truediv__(self, o):
        return self * o.inverse() if isinstance(o, Quaternion) else self * (1.0 / o)

    def conjugate(self) -> "Quaternion":
        """``w - x i - y j - z k``."""
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def inverse(self) -> "Quaternion":
        """``conjugate / norm²``."""
        n = self.norm
        if n == 0:
            raise ZeroDivisionError("The zero quaternion has no inverse.")
        return self.conjugate() * (1 / n) * (1 / n)

    def normalized(self) -> "Quaternion":
        """The quaternion divided by its norm."""
        n = self.norm
        if n == 0:
            raise ZeroDivisionError("The zero quaternion cannot be normalized.")
        return self * (1 / n)

    # ---- rotations

    def to_matrix(self) -> np.ndarray:
        """The 3 × 3 rotation matrix (the quaternion need not be normalized)."""
        w, x, y, z = self.normalized().to_array()
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
                         [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
                         [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]])

    def rotate(self, v) -> np.ndarray:
        """Rotate one vector or an array of vectors of shape (..., 3)."""
        return np.asarray(v, dtype=float) @ self.to_matrix().T

    def then(self, *others: "Quaternion") -> "Quaternion":
        """This rotation followed by the others in order."""
        out = self
        for q in others:
            out = out * q
        return out

    def angle_and_axis(self) -> tuple[float, np.ndarray]:
        """The angle in [0, 2π) and unit axis; the identity gives angle 0 and the axis (1, 1, 1)/√3."""
        v = -self.vector
        s = math.hypot(*v)
        if s == 0:
            return 0.0, np.full(3, 1 / math.sqrt(3))
        return 2 * math.atan2(s, self.w), v / s

    def to_rotation_vector(self) -> np.ndarray:
        """axis · angle in radians, for the equivalent rotation by at most π."""
        angle, axis = (self if self.w >= 0 else -self).angle_and_axis()
        return angle * axis

    def lerp(self, other: "Quaternion", t: float) -> "Quaternion":
        """Normalized linear interpolation along the shorter arc."""
        return (self * (1 - t) + other * (t if self.dot(other) >= 0 else -t)).normalized()

    def slerp(self, other: "Quaternion", t: float) -> "Quaternion":
        """Interpolation of two unit quaternions at constant speed along the shorter arc."""
        c = self.dot(other)
        if c < 0:
            other, c = -other, -c
        perp = other - self
        perp = perp - self * perp.dot(self)
        s = perp.norm
        if s == 0:
            return self
        theta = t * math.atan2(s, c)
        return (self * math.cos(theta) + perp * (math.sin(theta) / s)).normalized()

    def to_multivector(self, algebra=None):
        """The rotor w + z e₁₂ + x e₂₃ + y e₃₁ of a 3-D Euclidean :class:`~nuga.algebra.GeometricAlgebra`.

        For a unit quaternion, ``R v R̃`` with this rotor equals :meth:`rotate`.
        """
        from ..algebra import GeometricAlgebra

        algebra = algebra or GeometricAlgebra.euclidean(3)
        return algebra.multivector({0: self.w, 0b011: self.z, 0b110: self.x, 0b101: -self.y})


class DualNumber(NamedTuple):
    """real + ε dual."""

    real: float
    dual: float


class ScrewParameters(NamedTuple):
    """Rotation by ``angle`` about the line through ``point`` with direction ``axis``, with translation
    ``pitch · angle`` along it. A pure translation has angle 0, infinite pitch and its length in ``distance``."""

    axis: np.ndarray
    angle: float
    pitch: float
    point: np.ndarray
    distance: float


@dataclass(frozen=True, slots=True)
class DualQuaternion:
    """real + ε dual.

    ======  =========================================================
    motion  real = unit quaternion, dual = ½ t · real
    point   real = weight w, dual = w·position (imaginary part)
    line    real = direction v, dual = moment m = p × v (Plücker)
    plane   real = normal n, dual = d (scalar): points with n·x + d = 0
    ======  =========================================================
    """

    real: Quaternion
    dual: Quaternion = Quaternion(0.0)

    # ---- creation

    @classmethod
    def identity(cls) -> "DualQuaternion":
        """The motion that moves nothing."""
        return cls(Quaternion(1.0))

    @classmethod
    def point(cls, position, weight: float = 1.0) -> "DualQuaternion":
        """The point ``position / weight``: like homogeneous coordinates, the position is not multiplied."""
        return cls(Quaternion(float(weight)), Quaternion.from_scalar_vector(0, position))

    @classmethod
    def line(cls, direction, moment) -> "DualQuaternion":
        """Plücker coordinates; direction and moment must be orthogonal."""
        v, m = _vec3(direction), _vec3(moment)
        if abs(v @ m) > 1e-9 * np.linalg.norm(v) * np.linalg.norm(m):
            raise ValueError("The direction and moment of a line must be orthogonal.")
        return cls(Quaternion.from_scalar_vector(0, v), Quaternion.from_scalar_vector(0, m))

    @classmethod
    def line_through(cls, p, q) -> "DualQuaternion":
        """The line from the position p to the position q."""
        p, q = _vec3(p), _vec3(q)
        return cls.line(q - p, np.cross(p, q - p))

    @classmethod
    def plane(cls, normal, d: float) -> "DualQuaternion":
        """{x : normal·x + d = 0}."""
        return cls(Quaternion.from_scalar_vector(0, normal), Quaternion(float(d)))

    @classmethod
    def translation(cls, t) -> "DualQuaternion":
        """The motion x ↦ x + t."""
        return cls(Quaternion(1.0), Quaternion.from_scalar_vector(0, 0.5 * _vec3(t)))

    @classmethod
    def motion(cls, translation, rotation: Quaternion) -> "DualQuaternion":
        """The motion x ↦ rotation(x) + translation."""
        r = rotation.normalized().conjugate()
        return cls(r, Quaternion.from_scalar_vector(0, 0.5 * _vec3(translation)) * r)

    @classmethod
    def from_matrix(cls, m) -> "DualQuaternion":
        """From a 4 × 4 rigid transformation acting on column vectors."""
        m = np.asarray(m, dtype=float)
        if m.shape != (4, 4):
            raise ValueError("A 4 × 4 matrix is required.")
        return cls.motion(m[:3, 3], Quaternion.from_matrix(m[:3, :3]))

    @classmethod
    def screw(cls, axis, angle: float, pitch: float = 0.0, point=(0.0, 0.0, 0.0)) -> "DualQuaternion":
        """Rotation about the line (point, axis) with translation ``pitch · angle`` along it."""
        n = _unit3(axis)
        m = np.cross(_vec3(point), n)
        half, dist = angle / 2, pitch * angle / 2
        s, c = math.sin(half), math.cos(half)
        return cls(Quaternion.from_scalar_vector(c, s * n), Quaternion.from_scalar_vector(-dist * s, dist * c * n + s * m))

    # ---- algebra

    def __neg__(self):
        return DualQuaternion(-self.real, -self.dual)

    def __add__(self, o):
        return DualQuaternion(self.real + o.real, self.dual + o.dual)

    def __sub__(self, o):
        return DualQuaternion(self.real - o.real, self.dual - o.dual)

    def __mul__(self, o):
        if isinstance(o, DualNumber):
            return DualQuaternion(self.real * o.real, self.real * o.dual + self.dual * o.real)
        if not isinstance(o, DualQuaternion):
            return DualQuaternion(self.real * o, self.dual * o)
        return DualQuaternion(self.real * o.real, self.real * o.dual + self.dual * o.real)

    __rmul__ = __mul__

    def swapped(self) -> "DualQuaternion":
        """The parts exchanged (the "dual" of the C# library)."""
        return DualQuaternion(self.dual, self.real)

    def conjugate(self) -> "DualQuaternion":
        """Both quaternion parts conjugated: the inverse of a unit motion."""
        return DualQuaternion(self.real.conjugate(), self.dual.conjugate())

    def dual_conjugate(self) -> "DualQuaternion":
        """The dual part negated."""
        return DualQuaternion(self.real, -self.dual)

    def combined_conjugate(self) -> "DualQuaternion":
        """Both conjugations together."""
        return DualQuaternion(self.real.conjugate(), -self.dual.conjugate())

    def norm(self) -> DualNumber:
        """The norm as a :class:`DualNumber`."""
        r = self.real.norm
        return DualNumber(0.0, 0.0) if r == 0 else DualNumber(r, self.real.dot(self.dual) / r)

    def scalar_product(self, o: "DualQuaternion") -> DualNumber:
        """The scalar product as a :class:`DualNumber`."""
        return DualNumber(self.real.dot(o.real), self.real.dot(o.dual) + self.dual.dot(o.real))

    def screw_product(self, o: "DualQuaternion") -> "DualQuaternion":
        """The dual cross product of two lines: the vector part of the product."""
        p = self * o
        return DualQuaternion(Quaternion(0.0, *p.real.vector.tolist()), Quaternion(0.0, *p.dual.vector.tolist()))

    def inverse(self) -> "DualQuaternion":
        """The inverse for the product; the real part must not vanish."""
        r = self.real.inverse()
        return DualQuaternion(r, -(r * self.dual * r))

    def normalized(self) -> "DualQuaternion":
        """Unit real part, with the dual part made orthogonal to it."""
        n = self.real.norm
        if n == 0:
            raise ZeroDivisionError("The real part is zero.")
        r, d = self.real * (1 / n), self.dual * (1 / n)
        return DualQuaternion(r, d - r * r.dot(d))

    def normalized_flat(self) -> "DualQuaternion":
        """A line with unit direction, or a plane with unit normal."""
        n = self.real.norm
        if n == 0:
            raise ZeroDivisionError("The direction or normal is zero.")
        return self * (1 / n)

    def log(self) -> "DualQuaternion":
        """The logarithm of a motion (two pure quaternions), for the rotation by at most π."""
        q = self.normalized()
        if q.real.w < 0:
            q = -q
        r, d, c = q.real.vector, q.dual.vector, q.real.w
        s = math.hypot(*r)
        h = math.atan2(s, c)
        h2 = h * h
        scale = 1.0 if s == 0 else h / s
        if h < 0.1:  # series of (1 − h cot h)/sin²h, whose closed form cancels
            factor = scale * scale * (1 / 3 + h2 * (1 / 45 + h2 * (2 / 945 + h2 * (1 / 4725 + h2 * 2 / 93555))))
        else:
            factor = (1 - scale * c) / (s * s)
        return DualQuaternion(Quaternion.from_scalar_vector(0, scale * r),
                              Quaternion.from_scalar_vector(0, scale * d - q.dual.w * factor * r))

    def exp(self) -> "DualQuaternion":
        """The exponential of a pure dual quaternion."""
        a, b = self.real.vector, self.dual.vector
        h = math.hypot(*a)
        h2 = h * h
        sinc = 1.0 if h == 0 else math.sin(h) / h
        factor = (-1 / 3 + h2 * (1 / 30 + h2 * (-1 / 840 + h2 / 45360))) if h < 0.1 else (math.cos(h) - sinc) / h2
        ab = float(a @ b)
        return DualQuaternion(Quaternion.from_scalar_vector(math.cos(h), sinc * a),
                              Quaternion.from_scalar_vector(-ab * sinc, sinc * b + ab * factor * a))

    def power(self, t: float) -> "DualQuaternion":
        """``exp(t · log)``: the fraction t of the screw motion."""
        return (self.log() * t).exp()

    # ---- motions

    def is_motion(self, tolerance: float = DEFAULT_TOLERANCE) -> bool:
        """True for a unit real part and a dual part orthogonal to it."""
        return abs(self.real.norm - 1) <= tolerance and abs(self.real.dot(self.dual)) <= tolerance

    def rotation(self) -> Quaternion:
        """The rotation part, in the convention of :class:`Quaternion`."""
        return self.real.normalized().conjugate()

    def translation_vector(self) -> np.ndarray:
        """The translation t of x ↦ R x + t."""
        n = self.real.norm
        return (self.dual * (2 / n) * (self.real.conjugate() * (1 / n))).vector

    def to_matrix(self) -> np.ndarray:
        """The 4 × 4 matrix of the motion, acting on column vectors."""
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = self.rotation().to_matrix(), self.translation_vector()
        return m

    def transform_points(self, points) -> np.ndarray:
        """Move positions, shape (..., 3)."""
        return self.rotation().rotate(points) + self.translation_vector()

    def transform_vectors(self, vectors) -> np.ndarray:
        """Rotate free vectors, shape (..., 3)."""
        return self.rotation().rotate(vectors)

    def transform_line(self, line: "DualQuaternion") -> "DualQuaternion":
        """Move a line."""
        return self * line * self.conjugate()

    def transform_plane(self, plane: "DualQuaternion") -> "DualQuaternion":
        """Move a plane."""
        return self * plane * self.combined_conjugate()

    def transform_point(self, point: "DualQuaternion") -> "DualQuaternion":
        """Move a point given as a dual quaternion."""
        return self * point * self.combined_conjugate()

    def screw_parameters(self) -> ScrewParameters:
        """Axis, angle in [0, π], pitch, the axis point nearest to the origin, and the distance along the axis."""
        q = -self if self.real.w < 0 else self
        t = q.translation_vector()
        r = q.real.normalized()
        s = math.hypot(*r.vector)
        angle = 2 * math.atan2(s, r.w)
        if angle < DEFAULT_TOLERANCE:
            length = float(np.linalg.norm(t))
            axis = t / length if length > 0 else np.zeros(3)
            return ScrewParameters(axis, 0.0, math.inf if length > 0 else 0.0, np.zeros(3), length)
        n = r.vector / s
        along = float(n @ t)
        perp = t - along * n
        return ScrewParameters(n, angle, along / angle, 0.5 * (perp + np.cross(n, perp) * (r.w / s)), along)

    def lerp(self, other: "DualQuaternion", t: float) -> "DualQuaternion":
        """Normalized linear interpolation (dual linear blending of two motions)."""
        return blend([self, other], [1 - t, t])

    def sclerp(self, other: "DualQuaternion", t: float) -> "DualQuaternion":
        """Screw interpolation: constant-speed motion along the screw from this motion to the other."""
        return (self * (self.conjugate() * other).power(t)).normalized()

    # ---- geometry

    def reflect_point(self, p: "DualQuaternion") -> "DualQuaternion":
        """Reflect a point in this plane."""
        n = self.normalized_flat()
        return -(n * p.conjugate() * n)

    def reflect_plane(self, plane: "DualQuaternion") -> "DualQuaternion":
        """Reflect a plane in this plane."""
        n = self.normalized_flat()
        return -(n * plane.conjugate() * n)

    def reflect_line(self, line: "DualQuaternion") -> "DualQuaternion":
        """Reflect a line in this plane."""
        n = self.normalized_flat()
        return n * line.combined_conjugate() * n.conjugate()

    def position(self) -> np.ndarray:
        """The position of a point."""
        if self.real.w == 0:
            raise ZeroDivisionError("A point at infinity has no position.")
        return self.dual.vector / self.real.w


def blend(motions: Sequence[DualQuaternion], weights: Iterable[float]) -> DualQuaternion:
    """Normalized weighted sum of motions, with antipodal representatives flipped to agree."""
    weights = list(weights)
    if len(motions) != len(weights):
        raise ValueError("Motions and weights must have the same length.")
    total = DualQuaternion(Quaternion(0.0))
    for q, w in zip(motions, weights):
        total = total + (q if total.real.dot(q.real) >= 0 else -q) * w
    return total.normalized()


# ---------------------------------------------------------------- incidence of points, lines and planes

def join_points(p: DualQuaternion, q: DualQuaternion) -> DualQuaternion:
    """The line through two (weighted) points."""
    a, b = p.dual.vector, q.dual.vector
    return DualQuaternion.line(b * p.real.w - a * q.real.w, np.cross(a, b))


def join_line_point(line: DualQuaternion, p: DualQuaternion) -> DualQuaternion:
    """The plane that contains a line and a point."""
    v, m, x = line.real.vector, line.dual.vector, p.dual.vector
    return DualQuaternion.plane(np.cross(v, x) + m * p.real.w, -float(m @ x))


def meet_planes(a: DualQuaternion, b: DualQuaternion) -> DualQuaternion:
    """The line in which two planes meet."""
    n1, n2 = a.real.vector, b.real.vector
    return DualQuaternion.line(np.cross(n1, n2), n2 * a.dual.w - n1 * b.dual.w)


def meet_line_plane(line: DualQuaternion, plane: DualQuaternion) -> DualQuaternion:
    """The point in which a line meets a plane."""
    v, m, n = line.real.vector, line.dual.vector, plane.real.vector
    w = float(v @ n)
    if abs(w) <= DEFAULT_TOLERANCE * np.linalg.norm(v) * np.linalg.norm(n):
        raise ValueError("The line and plane are parallel and do not intersect.")
    return DualQuaternion.point(np.cross(n, m) - v * plane.dual.w, w)


def perpendicular_line(p: DualQuaternion, plane: DualQuaternion) -> DualQuaternion:
    """The line through a point orthogonal to a plane."""
    n = plane.real.vector
    return DualQuaternion.line(n * p.real.w, np.cross(p.dual.vector, n))


def perpendicular_plane(p: DualQuaternion, line: DualQuaternion) -> DualQuaternion:
    """The plane through a point orthogonal to a line."""
    v = line.real.vector
    return DualQuaternion.plane(v * p.real.w, -float(v @ p.dual.vector))


def closest_point_to_origin(flat: DualQuaternion) -> DualQuaternion:
    """The point of a line or plane nearest to the origin."""
    n = flat.real.vector
    if np.any(flat.dual.vector) or flat.dual.w == 0:
        return DualQuaternion.point(np.cross(n, flat.dual.vector), float(n @ n))
    return DualQuaternion.point(-flat.dual.w * n, float(n @ n))


def distance_point_point(p: DualQuaternion, q: DualQuaternion) -> float:
    """The distance of two points."""
    return float(np.linalg.norm(p.position() - q.position()))


def distance_point_line(p: DualQuaternion, line: DualQuaternion) -> float:
    """The distance of a point from a line."""
    v = line.real.vector
    return float(np.linalg.norm(np.cross(p.position(), v) - line.dual.vector) / np.linalg.norm(v))


def distance_point_plane(p: DualQuaternion, plane: DualQuaternion) -> float:
    """The distance of a point from a plane."""
    n = plane.real.vector
    return float(abs(n @ p.position() + plane.dual.w) / np.linalg.norm(n))


def distance_line_line(a: DualQuaternion, b: DualQuaternion) -> float:
    """The distance of two lines, also for parallel ones."""
    a, b = a.normalized_flat(), b.normalized_flat()
    v1, v2, m1, m2 = a.real.vector, b.real.vector, a.dual.vector, b.dual.vector
    sine = float(np.linalg.norm(np.cross(v1, v2)))
    if sine > DEFAULT_TOLERANCE:
        return abs(float(v1 @ m2 + v2 @ m1)) / sine
    return float(np.linalg.norm(m1 - m2 * math.copysign(1.0, float(v1 @ v2))))
