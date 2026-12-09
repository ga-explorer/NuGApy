"""Shared helpers for the ported Geometry (CGA / PGA) validation classes.

The C# validations use Math.NET vectors and matrices, GAFL ``Random`` extensions and FluentAssertions.
These helpers give the Python ports the same vocabulary:

* :class:`CgaRandom`: ``NextDouble``, ``Next``, ``GetFloat64``, ``GetMathNetRealVector`` and friends. It
  also forwards every ``numpy.random.Generator`` method, so it can be passed to ``random_subspace``.
* vector helpers (``l2``, ``dot``, ``fro``, ...) and GAFL vector extension maps (``apply_*``).
* ``check`` / ``check_approx`` / ``check_equal``: raise :class:`AssertionError` like FluentAssertions.
"""

from __future__ import annotations

import math

import numpy as np

from ..geometry._vectors import DualQuaternion, PolarAngle, quaternion
from .random import CsRandom

DEFAULT_TOLERANCE = 1e-12  # Float64Utils.DefaultTolerance


# ------------------------------------------------------------------------------------------ random
class CgaRandom(CsRandom):
    """``System.Random`` plus the GAFL extensions used by the Geometry validations."""

    def __getattr__(self, name):  # numpy Generator methods (uniform, normal, ...) for random_subspace
        return getattr(self.generator, name)

    def get_float_64(self, lo: float = 0.0, hi: float = 1.0) -> float:
        return float(lo + (hi - lo) * self.generator.random())

    def get_math_net_real_vector(self, n: int, scale: float = 1.0) -> np.ndarray:
        return scale * self.generator.uniform(-1.0, 1.0, n)

    def get_math_net_rotation_matrix(self, n: int) -> np.ndarray:
        q = self.orthogonal_matrix(n)
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        return q

    def get_math_net_orthogonal_matrix(self, n: int) -> np.ndarray:
        return self.orthogonal_matrix(n)

    def get_math_net_real_symmetric_dense_matrix(self, n: int) -> np.ndarray:
        a = self.real_matrix(n, n)
        return 0.5 * (a + a.T)


# ------------------------------------------------------------------------------------------ assertions
def check(condition, message: str = "") -> None:
    if not bool(condition):
        raise AssertionError(message or "Expected condition to be true.")


def check_approx(actual, expected, tolerance: float, message: str = "") -> None:
    a, e = float(actual), float(expected)
    if not abs(a - e) <= tolerance:
        raise AssertionError(f"{message} (expected {e!r} +/- {tolerance!r}, got {a!r})")


def check_equal(actual, expected, message: str = "") -> None:
    if actual != expected:
        raise AssertionError(f"{message} (expected {expected!r}, got {actual!r})")


def check_be_one_of(actual, *options, message: str = "") -> None:
    if actual not in options:
        raise AssertionError(f"{message} (expected one of {options!r}, got {actual!r})")


# ------------------------------------------------------------------------------------------ numerics
def l2(v) -> float:
    return float(np.linalg.norm(np.asarray(v, dtype=float).reshape(-1)))


def dot(a, b) -> float:
    return float(np.dot(np.asarray(a, dtype=float).reshape(-1), np.asarray(b, dtype=float).reshape(-1)))


def fro(m) -> float:
    return float(np.linalg.norm(np.asarray(m, dtype=float)))


def det(m) -> float:
    m = np.asarray(m, dtype=float)
    return 1.0 if m.size == 0 else float(np.linalg.det(m))


def linf(v) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.max(np.abs(v))) if v.size else 0.0


def is_near_zero(x, tolerance: float = DEFAULT_TOLERANCE) -> bool:
    """GAFL ``IsNearZero``: ``|x| <= tolerance`` (vectors: every component)."""
    if np.ndim(x) > 0:
        return linf(x) <= tolerance
    return abs(float(x)) <= tolerance


def is_near_equal(a, b, tolerance: float = DEFAULT_TOLERANCE) -> bool:
    """GAFL ``IsNearEqual``: scalars by ``|a - b|``; vectors by ``‖a - b‖₂`` (assumption, see PORTING_NOTES)."""
    if np.ndim(a) == 0 and np.ndim(b) == 0:
        a, b = float(a), float(b)
        if a == b:
            return True
        return abs(a - b) <= tolerance
    return l2(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) <= tolerance


def dense(*args):
    """``Vector.Build.Dense(n)``, ``DenseOfArray``, ``Matrix.Build.Dense(r, c[, f])``."""
    if len(args) == 1:
        a = args[0]
        if np.ndim(a) == 0:
            return np.zeros(int(a))
        return np.array(a, dtype=float)
    if len(args) == 2:
        r, c = args
        if callable(c):
            return np.array([float(c(i)) for i in range(int(r))])
        return np.zeros((int(r), int(c)))
    r, c, f = args
    if callable(f):
        return np.array([[float(f(i, j)) for j in range(int(c))] for i in range(int(r))])
    return np.full((int(r), int(c)), float(f))


def vdense(n, value=0.0):
    """``Vector.Build.Dense(n[, value | f])``."""
    if np.ndim(n) > 0:
        return np.array(n, dtype=float)
    if callable(value):
        return np.array([float(value(i)) for i in range(int(n))])
    return np.full(int(n), float(value))


def mdense(r, c, value=0.0):
    """``Matrix.Build.Dense(r, c[, value | f])``."""
    if callable(value):
        return np.array([[float(value(i, j)) for j in range(int(c))] for i in range(int(r))]).reshape(int(r), int(c))
    return np.full((int(r), int(c)), float(value))


def columns(*vectors) -> np.ndarray:
    """``Matrix.Build.DenseOfColumnVectors``: accepts the vectors or one list of them."""
    if len(vectors) == 1 and np.ndim(vectors[0]) != 1:
        vectors = vectors[0]
    vectors = [np.asarray(v, dtype=float).reshape(-1) for v in vectors]
    if not vectors:
        return np.zeros((0, 0))
    return np.column_stack(vectors)


def vec_of(*xs) -> np.ndarray:
    return np.array([float(x) for x in xs])


def sub_vector(v, start: int, count: int) -> np.ndarray:
    return np.array(np.asarray(v, dtype=float)[start:start + count])


def trim_end(v, k: int) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.array(v[: len(v) - k])


def quat(w, x, y, z) -> np.ndarray:
    """``LinFloat64Quaternion.Create(w, x, y, z)``."""
    return np.array([float(w), float(x), float(y), float(z)])


def normalized(x):
    """``.Normalize()``: components/objects with a ``normalize`` method, else ``x / ‖x‖₂``."""
    if hasattr(x, "normalize"):
        return x.normalize()
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x)


def sincos(x: float):
    return math.sin(x), math.cos(x)


def sign(x: float) -> int:
    return (x > 0) - (x < 0)


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def is_blank(s) -> bool:
    return s is None or not str(s).strip()


def rad(x: float) -> PolarAngle:
    return PolarAngle(float(x))


# ------------------------------------------------------------------------------------------ GAFL vector maps
def apply_translation(p, t) -> np.ndarray:
    return np.asarray(p, dtype=float) + np.asarray(t, dtype=float)


def apply_uniform_scaling(p, s: float, c) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    return c + s * (np.asarray(p, dtype=float) - c)


def apply_linear_map(p, m) -> np.ndarray:
    return np.asarray(m, dtype=float) @ np.asarray(p, dtype=float)


def apply_hyper_plane_reflection(p, distance: float, normal) -> np.ndarray:
    """Reflection in ``{x : n·x = d}``: ``x - 2(n·x - d)/|n|² n``."""
    p = np.asarray(p, dtype=float)
    n = np.asarray(normal, dtype=float)
    return p - 2.0 * (float(n @ p) - distance) / float(n @ n) * n


def apply_point_reflection(p, c) -> np.ndarray:
    return 2.0 * np.asarray(c, dtype=float) - np.asarray(p, dtype=float)


def apply_conformal_transversion(p, t) -> np.ndarray:
    """``x ↦ (x + |x|² t) / (1 + 2 t·x + |t|²|x|²)`` (the special conformal transformation)."""
    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=float)
    xx = float(p @ p)
    return (p + xx * t) / (1.0 + 2.0 * float(t @ p) + float(t @ t) * xx)


__all__ = [
    "CgaRandom", "DEFAULT_TOLERANCE", "DualQuaternion", "PolarAngle", "quaternion", "check", "check_approx",
    "check_equal", "check_be_one_of", "l2", "dot", "fro", "det", "linf", "is_near_zero", "is_near_equal", "dense", "vdense", "mdense", "columns", "vec_of",
    "sub_vector", "trim_end", "quat", "normalized", "sincos", "sign", "clamp", "is_blank", "rad", "apply_translation", "apply_uniform_scaling", "apply_linear_map",
    "apply_hyper_plane_reflection", "apply_point_reflection", "apply_conformal_transversion",
]
