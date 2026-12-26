"""Velocities of moving points, and Euclidean motions with their rates.

A map of the Euclidean space that changes with a parameter moves its image points with a velocity field. For a conformal
map the field at the image point y is::

    v(y) = a + Ω y + λ y + ½ |y|² b - (b·y) y

with a vector a, a skew-symmetric matrix Ω, a number λ and a vector b. Rigid motions have λ = 0 and b = 0. CGA and PGA
store the same field as different bivectors, so the rate rules of the geometric spaces first find the field and then
write it in their own coordinates.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np


def _t(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


class VelocityField(NamedTuple):
    """The fields of several directions: ``linear`` (p×n), ``angular`` (p×n×n), ``scale`` (p) and ``special`` (p×n)."""

    linear: np.ndarray
    angular: np.ndarray
    scale: np.ndarray
    special: np.ndarray

    @classmethod
    def of(cls, linear=None, angular=None, scale=None, special=None) -> "VelocityField":
        """A field from the parts that are not zero."""
        p, n = next(x.shape[0] for x in (linear, angular, scale, special) if x is not None), None
        for x in (linear, angular, special):
            if x is not None:
                n = x.shape[1]
        return cls(np.zeros((p, n)) if linear is None else linear, np.zeros((p, n, n)) if angular is None else angular,
                   np.zeros(p) if scale is None else scale, np.zeros((p, n)) if special is None else special)

    def after_translation(self, t: np.ndarray, dt: np.ndarray) -> "VelocityField":
        """The field of the map followed by the translation by t, for a field without special part."""
        return self._replace(linear=self.linear + dt - self.angular @ t - self.scale[:, None] * t)

    @classmethod
    def of_motion(cls, angular: np.ndarray, t: np.ndarray, dt: np.ndarray, scale=None) -> "VelocityField":
        """The field of ``x ↦ s R x + t`` with ``R' = Ω R`` and ``s' = λ s``."""
        zero = cls.of(np.zeros_like(dt), angular, scale)
        return zero.after_translation(t, dt)

    @classmethod
    def about_point(cls, angular: np.ndarray, rotation: np.ndarray, p: np.ndarray, dp: np.ndarray) -> "VelocityField":
        """The field of the rotation R about the point p."""
        return cls.of_motion(angular, p - rotation @ p, dp - dp @ rotation.T - angular @ (rotation @ p))


class RigidVelocity:
    """The velocity of a moving body: the velocity field ``v(x) = a + Ω x + λ x``.

    ``linear`` is the velocity of the point at the origin, ``angular`` the skew-symmetric matrix Ω and ``scale`` the
    relative rate λ of the lengths. In three dimensions the field with λ = 0 is a screw, and :attr:`angular_velocity`,
    :attr:`axis_point` and :attr:`pitch` describe it.
    """

    __slots__ = ("linear", "angular", "scale")

    def __init__(self, linear, angular, scale: float = 0.0) -> None:
        self.linear = np.array(linear, dtype=np.float64).reshape(-1)
        self.angular = np.array(angular, dtype=np.float64)
        self.scale = float(scale)
        n = self.linear.size
        if self.angular.shape != (n, n):
            raise ValueError("the angular part must be a square matrix of the size of the linear part")

    @property
    def dimensions(self) -> int:
        return self.linear.size

    def at(self, point) -> np.ndarray:
        """The velocity of the point of the body that is at this position now."""
        x = np.asarray(point, dtype=np.float64).reshape(-1)
        return self.linear + self.angular @ x + self.scale * x

    @property
    def angular_speed(self) -> float:
        """``√(½ Σ Ωᵢⱼ²)``. In two and three dimensions this is the usual angular speed."""
        return float(np.linalg.norm(self.angular)) / math.sqrt(2.0)

    @property
    def angular_velocity(self) -> np.ndarray:
        """The vector ω with ``Ω x = ω × x``, in three dimensions."""
        self._require_3d()
        w = self.angular
        return np.array([w[2, 1], w[0, 2], w[1, 0]])

    @property
    def pitch(self) -> float:
        """The advance along the screw axis for each radian, ``ω·a / |ω|²``. Infinite for a translation."""
        w = self.angular_velocity
        s = float(w @ w)
        if s > 0.0:
            return float(w @ self.linear) / s
        return math.inf if np.any(self.linear) else 0.0

    @property
    def axis_point(self) -> np.ndarray:
        """The point of the screw axis nearest to the origin, ``ω × a / |ω|²``."""
        w = self.angular_velocity
        s = float(w @ w)
        if not s > 0.0:
            raise ValueError("a translation has no screw axis at a finite position")
        return np.cross(w, self.linear) / s

    def in_body(self, rotation, translation, scaling_factor: float = 1.0) -> "RigidVelocity":
        """The same velocity in the coordinates of the body, whose position is ``x ↦ s R x + t``."""
        r = np.asarray(rotation, dtype=np.float64)
        return RigidVelocity(r.T @ self.at(translation) / scaling_factor, r.T @ self.angular @ r, self.scale)

    def _require_3d(self) -> None:
        if self.dimensions != 3:
            raise ValueError("this quantity is defined in three dimensions only")

    def __repr__(self) -> str:
        return f"RigidVelocity(linear={self.linear}, angular={self.angular.tolist()}, scale={self.scale})"


# ------------------------------------------------------------------------------------------------- rotations and planes


def plane_rotation(u, du, v, dv, angle: float, dangle, tolerance: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The rotation by an angle in the plane of u and v, from u towards v, and its angular rates ``R' = Ω R``."""
    b = np.outer(v, u) - np.outer(u, v)
    db = np.einsum("pi,j->pij", dv, u) + np.einsum("i,pj->pij", v, du)
    db = db - _t(db)
    size = float(np.linalg.norm(b)) / math.sqrt(2.0)
    if not size > tolerance:
        raise ValueError("the vectors must span a plane")
    j = b / size
    dj = db / size
    dj = dj - 0.5 * np.einsum("pij,ij->p", dj, j)[:, None, None] * j
    c, s = math.cos(angle), math.sin(angle)
    versed = 2.0 * math.sin(0.5 * angle) ** 2
    r = np.eye(len(u)) + s * j + versed * (j @ j)
    djj = dj @ j + j @ dj
    # The part of dR that moves the angle is θ'·J·R, so only the rate of the plane goes through Rᵀ.
    w = (s * dj + versed * djj) @ r.T
    return r, np.asarray(dangle)[:, None, None] * j + 0.5 * (w - _t(w))


def axis_rotation(axis, daxis, angle: float, dangle, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """The right-handed rotation about an axis in three dimensions, and its angular rates."""
    size = float(np.linalg.norm(axis))
    if not size > tolerance:
        raise ValueError("Axis direction cannot be zero.")
    d = axis / size
    dd = daxis / size
    dd = dd - np.outer(dd @ d, d)
    c, s = math.cos(angle), math.sin(angle)
    versed = 2.0 * math.sin(0.5 * angle) ** 2
    w = np.outer(dangle, d) + s * dd + versed * np.cross(d, dd)
    k = cross_matrix(d)
    return np.eye(3) + s * k + versed * (k @ k), cross_matrix(w)


def cross_matrix(w: np.ndarray) -> np.ndarray:
    """The matrix of ``x ↦ w × x``, for one vector or for a stack of vectors."""
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    zero = np.zeros_like(x)
    return np.stack([np.stack([zero, -z, y], -1), np.stack([z, zero, -x], -1), np.stack([-y, x, zero], -1)], -2)


def plane_reflection(normal, dnormal, distance: float, ddistance) -> tuple[np.ndarray, np.ndarray, VelocityField]:
    """The reflection in the plane ``n·x = δ``: its matrix, its translation part and its velocity field."""
    size = float(np.linalg.norm(normal))
    if size == 0.0:
        raise ValueError("Plane normal cannot be zero.")
    n, dn = normal / size, dnormal / size
    along = dn @ n
    dn = dn - np.outer(along, n)
    d, dd = distance / size, np.asarray(ddistance) / size - along * (distance / size)
    half = np.einsum("pi,j->pij", dn, n)
    field = VelocityField.of(2.0 * (np.outer(dd, n) - d * dn), 2.0 * (half - _t(half)))
    return np.eye(n.size) - 2.0 * np.outer(n, n), 2.0 * d * n, field


def compose_fields(second: VelocityField, rotation: np.ndarray, translation: np.ndarray, first: VelocityField) -> VelocityField:
    """The field of the motion ``x ↦ R (M₁ x) + t``, where the second motion has the rotation R and the translation t."""
    w = rotation @ first.angular @ rotation.T
    return VelocityField.of(second.linear + first.linear @ rotation.T - w @ translation, second.angular + w)


__all__ = ["RigidVelocity", "VelocityField"]
