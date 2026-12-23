"""Numerical algorithms on bivectors of Euclidean algebras."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import scipy.linalg as sla

from ..kernels import linalg as la
from .algebra import GeometricAlgebra
from .maps import MapSequence, Rotor
from .multivector import Multivector

_CONGRUENCE_TOLERANCE = 1e-8


class BivectorPlane(NamedTuple):
    """A term ``weight · u ∧ v`` of a bivector, with orthonormal u and v and a positive weight."""

    u: np.ndarray
    v: np.ndarray
    weight: float


def invariant_planes(bivector: Multivector) -> list[BivectorPlane]:
    """``B = Σ w_p u_p ∧ v_p`` in mutually orthogonal planes (Euclidean metric). The planes commute, so
    ``exp(B)`` is the product of the exponentials of the terms."""
    return [BivectorPlane(u, v, w) for u, v, w in la.skew_planes(bivector.to_skew_matrix())]


def clustering_index(bivector: Multivector) -> float:
    """Smallest distance between two eigenvalues ``±i w`` of the skew matrix of a bivector. A small value means
    that its invariant planes are not well determined."""
    w = np.linalg.eigvalsh(1j * bivector.to_skew_matrix())
    return float(np.min(np.diff(w))) if w.size > 1 else math.inf


def is_near_tridiagonal(bivector: Multivector, tolerance: float = 1e-12) -> bool:
    """True if only terms ``e_i ∧ e_{i+1}`` are present."""
    return all(abs(v) <= tolerance or (len(idx) == 2 and idx[1] == idx[0] + 1) for idx, v in bivector)


def tridiagonalize(bivector: Multivector) -> tuple[Multivector, np.ndarray]:
    """``(T, Q)`` with an orthogonal matrix Q and a bivector T with only terms ``e_i ∧ e_{i+1}``, such that the
    outermorphism of Q maps T to B."""
    a = bivector.to_skew_matrix()
    n = a.shape[0]
    h, q = sla.hessenberg(a, calc_q=True) if n > 2 else (a, np.eye(n))
    d = np.array([0.5 * (h[i, i + 1] - h[i + 1, i]) for i in range(n - 1)])
    return bivector.algebra.bivector(np.diag(d, 1) - np.diag(d, -1)), q


def exp_bivector_4d(bivector: Multivector) -> Multivector:
    """Closed form of ``exp(B)`` for a bivector of 4D Euclidean space.

    The self-dual part of B, on the basis ``(e01 + e23, e02 - e13, e03 + e12)``, commutes with the anti-self-dual
    part, and each exponential is, up to an idempotent factor, that of a quaternion.
    """
    b = _coefficients_4d(bivector)
    p, m = _split(b)
    np_, nm = math.hypot(*p), math.hypot(*m)
    sp = 0.5 if np_ == 0.0 else 0.5 * math.sin(np_) / np_
    sm = 0.5 if nm == 0.0 else 0.5 * math.sin(nm) / nm
    j = _join(p * sp, m * sm)
    s, d = 0.5 * (np_ + nm), 0.5 * (np_ - nm)
    return _bivector_4d(bivector.algebra, j) + bivector.algebra.multivector(
        {0: math.cos(s) * math.cos(d), 0b1111: math.sin(s) * math.sin(d)})


def align_bivectors_4d(source: Multivector, target: Multivector) -> MapSequence:
    """Two simple rotors of 4D Euclidean space that together rotate ``source`` onto ``target``.

    The bivectors must be congruent up to their length, or ``ValueError`` is raised. The self-dual and
    anti-self-dual parts are aligned as 3D vectors, which stays accurate for nearly equal and nearly opposite
    bivectors.
    """
    parts = []
    for x in (source, target):
        b = _coefficients_4d(x)
        size = float(np.linalg.norm(b))
        if not size > 0.0 or not math.isfinite(size):
            raise ValueError("the bivectors must be finite and non-zero")
        parts.append(_split(b / size))
    (p1, m1), (p2, m2) = parts
    for a, b in ((p1, p2), (m1, m2)):
        if abs(float(np.linalg.norm(a) - np.linalg.norm(b))) > _CONGRUENCE_TOLERANCE:
            raise ValueError("no rotation takes the first bivector to the second one")
    # The products of the self-dual basis elements have the opposite handedness of the anti-self-dual ones.
    axis_p, angle_p = _axis_angle(p2, p1)
    axis_m, angle_m = _axis_angle(m1, m2)
    algebra = source.algebra
    rotors = []
    for sign in (1.0, -1.0):
        half = 0.25 * (angle_p + sign * angle_m)
        plane = _bivector_4d(algebra, _join(0.5 * axis_p, 0.5 * sign * axis_m))
        rotors.append(Rotor(plane * math.sin(half) + math.cos(half)))
    return MapSequence(rotors)


def _coefficients_4d(b: Multivector) -> np.ndarray:
    if b.span_dimension > 4 or not b.is_k_vector(2):
        raise ValueError("expected a bivector of 4D space")
    if any(b.algebra.square(i) != 1.0 for i in range(min(4, b.algebra.dimension or 4))):
        raise ValueError("this algorithm needs a Euclidean metric")
    return np.array([b[0, 1], b[0, 2], b[0, 3], b[1, 2], b[1, 3], b[2, 3]])


def _bivector_4d(algebra: GeometricAlgebra, b: np.ndarray) -> Multivector:
    return algebra.multivector(dict(zip((0b11, 0b101, 0b1001, 0b110, 0b1010, 0b1100), b.tolist())))


def _split(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (np.array([b[0] + b[5], b[1] - b[4], b[2] + b[3]]), np.array([b[0] - b[5], b[1] + b[4], b[2] - b[3]]))


def _join(p: np.ndarray, m: np.ndarray) -> np.ndarray:
    return np.array([p[0] + m[0], p[1] + m[1], p[2] + m[2], p[2] - m[2], m[1] - p[1], p[0] - m[0]])


def _axis_angle(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, float]:
    """Unit axis and angle of a 3D rotation from the direction of u to that of v."""
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    # Parts this small are rounding noise in a unit bivector and need no rotation.
    if nu <= _CONGRUENCE_TOLERANCE or nv <= _CONGRUENCE_TOLERANCE:
        return np.array([1.0, 0.0, 0.0]), 0.0
    u, v = u / nu, v / nv
    c = float(u @ v)
    angle = math.atan2(float(np.linalg.norm(np.cross(u, v))), c)
    # The short sum or difference keeps the axis orthogonal to nearly parallel vectors.
    axis = np.cross(u, v + u if c < 0.0 else v - u)
    if not float(np.linalg.norm(axis)) > 0.0:
        axis = np.cross(u, np.eye(3)[int(np.argmin(np.abs(u)))])
    return axis / float(np.linalg.norm(axis)), angle


__all__ = ["BivectorPlane", "align_bivectors_4d", "clustering_index", "exp_bivector_4d", "invariant_planes",
           "is_near_tridiagonal", "tridiagonalize"]
