"""Small stand-ins for the C# ``Float64`` value types the Geometry classes take.

The C# overloads accept ``LinFloat64Vector2D/3D/4D``, ``LinFloat64PolarAngle``,
``LinFloat64Quaternion`` and ``LinFloat64DualQuaternion``. In Python a vector is any
array-like, an angle is a float in radians (or a :class:`PolarAngle`), a quaternion is
``(w, x, y, z)`` or a :class:`nuga.linalg.Quaternion`, and a dual quaternion is the small
record :class:`DualQuaternion` or a :class:`nuga.linalg.DualQuaternion`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..kernels.utils import real_array
from ..linalg.quaternions import Quaternion


def vec(v, n: int | None = None) -> np.ndarray:
    x = real_array(v).reshape(-1)
    if n is not None and x.shape[0] != n:
        raise ValueError(f"expected a {n}-vector, got {x.shape[0]} entries")
    return x


@dataclass(frozen=True)
class PolarAngle:
    """``LinFloat64PolarAngle``: an angle in radians."""

    radians_value: float

    def half_polar_angle(self) -> tuple[float, float]:
        h = 0.5 * self.radians_value
        return math.cos(h), math.sin(h)

    @property
    def cos_value(self) -> float:
        return math.cos(self.radians_value)

    @property
    def sin_value(self) -> float:
        return math.sin(self.radians_value)

    @property
    def cos(self) -> float:
        return math.cos(self.radians_value)

    @property
    def sin(self) -> float:
        return math.sin(self.radians_value)


def angle(a) -> PolarAngle:
    return a if isinstance(a, PolarAngle) else PolarAngle(float(a))


def quaternion(q) -> np.ndarray:
    """``(w, x, y, z)`` as an array, for the rotation ``x -> q x q̃`` (vector part ``+sin(θ/2)·axis``).

    A :class:`nuga.linalg.Quaternion` rotates by ``q̃ x q``, so its conjugate is taken.
    """
    if isinstance(q, Quaternion):
        return q.conjugate().to_array()
    return vec(q, 4)


def rotation_translation(motion) -> tuple[np.ndarray, np.ndarray]:
    """Rotation quaternion (see :func:`quaternion`) and translation of a :class:`DualQuaternion` of this module or of
    ``nuga.linalg``."""
    if hasattr(motion, "get_rotation"):
        return motion.get_rotation(), motion.get_translation()
    return quaternion(motion.rotation()), motion.translation_vector()


def quaternion_multiply(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quaternion_conjugate(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quaternion_rotation_matrix(q) -> np.ndarray:
    """The rotation matrix of a quaternion after normalization (same formula as the C# code)."""
    w, x, y, z = vec(q, 4) / np.linalg.norm(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])


@dataclass(frozen=True)
class DualQuaternion:
    """``LinFloat64DualQuaternion`` ``q_r + ε q_d`` of a rigid motion (rotation first, then translation)."""

    real: np.ndarray
    dual: np.ndarray

    @classmethod
    def from_rotation_translation(cls, rotation, translation) -> "DualQuaternion":
        r = quaternion(rotation)
        r = r / np.linalg.norm(r)
        t = np.concatenate([[0.0], vec(translation, 3)])
        return cls(r, 0.5 * quaternion_multiply(t, r))

    @classmethod
    def from_translation_rotation(cls, translation, rotation) -> "DualQuaternion":
        """``LinFloat64DualQuaternion.TranslationRotation(t, r)``: rotate by ``r``, then translate by ``t``."""
        return cls.from_rotation_translation(rotation, translation)

    def get_rotation(self) -> np.ndarray:
        return np.array(self.real, dtype=float)

    def get_translation(self) -> np.ndarray:
        r = np.asarray(self.real, dtype=float)
        t = 2.0 * quaternion_multiply(np.asarray(self.dual, dtype=float), quaternion_conjugate(r)) / float(r @ r)
        return t[1:]


__all__ = ["vec", "PolarAngle", "angle", "quaternion", "quaternion_rotation_matrix", "DualQuaternion"]
