"""Port of ``CanonicalCGaBladeComponents`` / ``WittCGaBladeComponents``.

The two C# structs are identical apart from the type of their CGA space; every member is
coordinate-free. Python keeps one implementation, :class:`CGaBladeComponents`, and the two
names as thin subclasses.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from ._rates import has_rates
from .enums import CGaBladeKind

DEFAULT_TOLERANCE = 1e-12
_GOLDEN_RATIO = 1.6180339887498949
_STD_NORMAL = NormalDist(0.0, 1.0)


def _is_near_equal_vectors(a, b, tol: float) -> bool:
    """``Vector.IsNearEqual``: ``‖a - b‖₂ ≤ tol``."""
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))) <= tol


def _is_near_equal(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _sqrt(x):
    return x.sqrt() if has_rates(x) else math.sqrt(x)


def _copy(x):
    return x if has_rates(x) else x.copy()


class CGaBladeComponents:
    """Immutable Euclidean decomposition (kind, weighted attitude or normal, centre, squared radius) of a CGA blade."""

    __slots__ = ("cga_space", "kind", "_subspace_base", "_is_attitude", "center", "squared_radius")

    # ------------------------------------------------------------------ factories
    @classmethod
    def direction_from_attitude(cls, cga_space, subspace_base):
        return cls(cga_space, CGaBladeKind.DIRECTION, subspace_base, True, np.zeros(cga_space.euclidean_space_base.dimensions), 0.0)

    @classmethod
    def direction_from_normal(cls, cga_space, subspace_base):
        return cls(cga_space, CGaBladeKind.DIRECTION, subspace_base, False, np.zeros(cga_space.euclidean_space_base.dimensions), 0.0)

    @classmethod
    def flat_from_attitude(cls, cga_space, subspace_base, center):
        return cls(cga_space, CGaBladeKind.FLAT, subspace_base, True, center, 0.0)

    @classmethod
    def flat_from_normal(cls, cga_space, subspace_base, center):
        return cls(cga_space, CGaBladeKind.FLAT, subspace_base, False, center, 0.0)

    @classmethod
    def tangent_from_attitude(cls, cga_space, subspace_base, center):
        return cls(cga_space, CGaBladeKind.TANGENT, subspace_base, True, center, 0.0)

    @classmethod
    def tangent_from_normal(cls, cga_space, subspace_base, center):
        return cls(cga_space, CGaBladeKind.TANGENT, subspace_base, False, center, 0.0)

    @classmethod
    def round_from_attitude(cls, cga_space, subspace_base, center, squared_radius: float):
        return cls(cga_space, CGaBladeKind.ROUND, subspace_base, True, center, squared_radius)

    @classmethod
    def round_from_normal(cls, cga_space, subspace_base, center, squared_radius: float):
        return cls(cga_space, CGaBladeKind.ROUND, subspace_base, False, center, squared_radius)

    def __init__(self, cga_space, kind: CGaBladeKind, subspace_base, is_attitude: bool, center, squared_radius: float) -> None:
        self.cga_space = cga_space
        self.kind = kind
        self._subspace_base = subspace_base
        self._is_attitude = is_attitude
        self.center = center if has_rates(center) else np.array(center, dtype=float).reshape(-1)
        self.squared_radius = squared_radius if has_rates(squared_radius) else float(squared_radius)

    # ------------------------------------------------------------------ properties
    @property
    def euclidean_space_base(self):
        return self.cga_space.euclidean_space_base

    @property
    def minkowski_space_base(self):
        return self.cga_space.minkowski_space_base

    @property
    def tolerances(self):
        return self.minkowski_space_base.tolerances

    @property
    def signed_radius(self) -> float:
        return -_sqrt(-self.squared_radius) if self.squared_radius < 0 else _sqrt(self.squared_radius)

    @property
    def real_radius(self) -> float:
        return _sqrt(abs(self.squared_radius))

    @property
    def is_direction(self) -> bool:
        return self.kind == CGaBladeKind.DIRECTION

    @property
    def is_flat(self) -> bool:
        return self.kind == CGaBladeKind.FLAT

    @property
    def is_tangent(self) -> bool:
        return self.kind == CGaBladeKind.TANGENT

    @property
    def is_round(self) -> bool:
        return self.kind == CGaBladeKind.ROUND

    @property
    def is_real_round(self) -> bool:
        return self.kind == CGaBladeKind.ROUND and self.squared_radius >= 0

    @property
    def is_imaginary_round(self) -> bool:
        return self.kind == CGaBladeKind.ROUND and self.squared_radius < 0

    def is_valid(self) -> bool:
        if self.kind != CGaBladeKind.ROUND and self.squared_radius != 0.0:
            return False
        return math.isfinite(self.squared_radius)

    # ------------------------------------------------------------------ comparison
    def is_same_as(self, components: "CGaBladeComponents", normalize=False, tolerance: float = DEFAULT_TOLERANCE) -> bool:
        """``IsSameAs(c, tolerance)`` / ``IsSameAs(c, normalize, tolerance)``; a float second argument is the tolerance."""
        if not isinstance(normalize, bool):
            tolerance, normalize = float(normalize), False
        return (components.kind == self.kind
                and _is_near_equal_vectors(components.center, self.center, tolerance)
                and _is_near_equal(components.squared_radius, self.squared_radius, tolerance)
                and components.get_vga_attitude(normalize).is_same_subspace(self.get_vga_attitude(normalize)))

    def is_same_as_unoriented(self, components: "CGaBladeComponents", normalize: bool = False) -> bool:
        tol = self.tolerances.equivalence
        return (components.kind == self.kind
                and _is_near_equal_vectors(components.center, self.center, tol)
                and _is_near_equal(components.squared_radius, self.squared_radius, tol)
                and components.get_vga_attitude(normalize).is_same_unoriented_subspace(self.get_vga_attitude(normalize)))

    def is_attitude_same_as(self, attitude, normalize: bool = False) -> bool:
        if attitude is None:
            raise ValueError("attitude")
        if normalize:
            w = attitude.magnitude()
            if not abs(w) <= self.tolerances.zero:
                attitude = attitude.divide(w)
        return self.get_vga_attitude(normalize).is_same_subspace(attitude)

    # ------------------------------------------------------------------ weight, attitude, normal
    def get_weight(self) -> float:
        return self._subspace_base.magnitude()

    def normalize(self) -> "CGaBladeComponents":
        """Attitude (or normal) weight scaled to magnitude 1 with its sign kept."""
        w = self.get_weight()
        sub = self._subspace_base if abs(w) <= self.tolerances.zero else self._subspace_base.divide(w)
        return type(self)(self.cga_space, self.kind, sub, self._is_attitude, _copy(self.center), self.squared_radius)

    def get_vga_attitude(self, normalize: bool = False):
        if normalize:
            w = self.get_weight()
            if not abs(w) <= self.tolerances.zero:
                return self._subspace_base.divide(w) if self._is_attitude else self._subspace_base.ga_undual(1.0 / w)
        return self._subspace_base if self._is_attitude else self._subspace_base.ga_undual()

    def get_cga_attitude(self, normalize: bool = False):
        return self.cga_space.euclidean_subspace(self.get_vga_attitude(normalize))

    def get_vga_normal(self, normalize: bool = False):
        if normalize:
            w = self.get_weight()
            if not abs(w) <= self.tolerances.zero:
                return self._subspace_base.ga_dual(1.0 / w) if self._is_attitude else self._subspace_base.divide(w)
        return self._subspace_base.ga_dual() if self._is_attitude else self._subspace_base

    def get_cga_normal(self, normalize: bool = False):
        return self.cga_space.euclidean_subspace(self.get_vga_normal(normalize))

    # ------------------------------------------------------------------ re-encoding
    def get_opns_direction_blade(self):
        return self.cga_space.opns_direction(self.get_vga_attitude())

    def get_opns_tangent_blade(self):
        return self.cga_space.opns_tangent(self.center, self.get_vga_attitude())

    def get_opns_flat_blade(self):
        return self.cga_space.opns_flat(self.center, self.get_vga_attitude())

    def get_opns_round_blade(self, squared_radius: float | None = None):
        sq = self.squared_radius if squared_radius is None else squared_radius
        return self.cga_space.opns_round(self.center, self.get_vga_attitude(), sq)

    def get_ipns_direction_blade(self):
        return self.cga_space.ipns_direction(self.get_vga_attitude())

    def get_ipns_tangent_blade(self):
        return self.cga_space.ipns_tangent(self.center, self.get_vga_attitude())

    def get_ipns_flat_blade(self):
        return self.cga_space.ipns_flat(self.center, self.get_vga_attitude())

    def get_ipns_round_blade(self, squared_radius: float | None = None):
        sq = self.squared_radius if squared_radius is None else squared_radius
        return self.cga_space.ipns_round(self.center, self.get_vga_attitude(), sq)

    # ------------------------------------------------------------------ points
    def get_point_pair_endpoints(self) -> tuple[np.ndarray, np.ndarray]:
        """``(c + ρ d̂, c - ρ d̂)`` of a real point pair; the centre twice for a tangent or zero radius."""
        if self.kind not in (CGaBladeKind.ROUND, CGaBladeKind.TANGENT):
            raise RuntimeError("Endpoints are defined only for point pairs (grade-1 rounds or tangents).")
        att = self.get_vga_attitude()
        if att.subspace_dimensions != 1:
            raise RuntimeError("Endpoints are defined only for point pairs (1-dimensional attitude).")
        radius = self.real_radius
        if self.kind == CGaBladeKind.TANGENT or radius <= self.tolerances.zero:
            return _copy(self.center), _copy(self.center)
        if self.is_imaginary_round:
            raise RuntimeError("An imaginary point pair has no real endpoints.")
        scale = -radius if att.weight < 0 else radius
        offset = scale * np.asarray(att.basis_vector(0), dtype=float)
        return self.center + offset, self.center - offset

    def get_supporting_simplex_points(self, simplex_radius: float | None = None) -> list[np.ndarray]:
        """The ``k + 1`` vertices of a regular simplex of circumradius ``|r|`` in the attitude, about the centre.

        With no radius the real radius is used (1 when it is below ``tolerances.zero``).
        """
        if simplex_radius is None:
            simplex_radius = 1.0 if self.real_radius < self.tolerances.zero else self.real_radius
        if not math.isfinite(simplex_radius):
            raise ValueError("Radius cannot be NaN or infinite.")
        att = self.get_vga_attitude()
        k = att.subspace_dimensions
        if k == 0:
            return [_copy(self.center)]
        r = abs(simplex_radius)
        num = k + 1
        basis = [np.asarray(att.basis_vector(j), dtype=float) for j in range(k)]
        coords = np.zeros((num, k))
        remaining = 1.0
        for j in range(k):
            dj = math.sqrt(max(0.0, remaining))
            cj = dj / (k - j)
            coords[j, j] = dj
            for i in range(j + 1, num):
                coords[i, j] = -cj
            remaining -= cj * cj
        points = []
        for i in range(num):
            p = _copy(self.center)
            for j in range(k):
                coeff = r * coords[i, j]
                if coeff == 0.0:
                    continue
                p += coeff * basis[j]
            points.append(p)
        return points

    def get_supporting_points(self, point_count: int, radius: float | None = None) -> list[np.ndarray]:
        """``point_count`` points on the carrier sphere: a simplex for ``k + 1`` points, else quasi-uniform."""
        if radius is None:
            radius = 1.0 if self.real_radius < self.tolerances.zero else self.real_radius
        if not math.isfinite(radius):
            raise ValueError("Radius cannot be NaN or infinite.")
        if point_count < 1:
            raise ValueError("Point count must be at least 1.")
        att = self.get_vga_attitude()
        k = att.subspace_dimensions
        radius = abs(radius)
        if k == 0 or radius <= self.tolerances.zero:
            return [_copy(self.center) for _ in range(point_count)]
        if point_count == k + 1:
            return self.get_supporting_simplex_points(radius)
        if point_count < 2:
            raise ValueError("Point count must be at least 2 for dimensions >= 1 when not forming a minimal simplex.")
        basis = [np.asarray(att.basis_vector(j), dtype=float) for j in range(k)]
        points = []
        local = np.zeros(k)
        for i in range(point_count):
            if k == 1:
                local[0] = ((1.0 if i % 2 == 0 else -1.0) if self.kind == CGaBladeKind.ROUND and self.squared_radius > 0
                            else -1.0 + 2.0 * i / (point_count - 1))
            elif k == 2:
                a = 2.0 * math.pi * i / point_count
                local[0], local[1] = math.cos(a), math.sin(a)
            elif k == 3:
                cos_phi = 1.0 - 2.0 * (i + 0.5) / point_count
                sin_phi = math.sqrt(max(0.0, 1.0 - cos_phi * cos_phi))
                theta = 2.0 * math.pi * i / _GOLDEN_RATIO
                local[0] = sin_phi * math.cos(theta)
                local[1] = sin_phi * math.sin(theta)
                local[2] = cos_phi
            else:
                self._fill_quasi_uniform_sphere_point(local, i)
            p = _copy(self.center)
            for j in range(k):
                coeff = radius * local[j]
                if coeff == 0.0:
                    continue
                p += coeff * basis[j]
            points.append(p)
        return points

    @staticmethod
    def _next_prime(p: int) -> int:
        c = p + 1
        while True:
            is_prime = c >= 2
            d = 2
            while d * d <= c and is_prime:
                if c % d == 0:
                    is_prime = False
                d += 1
            if is_prime:
                return c
            c += 1

    @classmethod
    def _fill_quasi_uniform_sphere_point(cls, local: np.ndarray, index: int) -> None:
        """Halton point (first ``k`` primes) through the inverse normal CDF, normalized onto ``S^(k-1)``."""
        k = local.shape[0]
        norm_sq = 0.0
        prime = 1
        for j in range(k):
            prime = cls._next_prime(prime)
            u, f, m = 0.0, 1.0, index + 1
            while m > 0:
                f /= prime
                u += f * (m % prime)
                m //= prime
            u = min(max(u, 1e-12), 1.0 - 1e-12)
            z = _STD_NORMAL.inv_cdf(u)
            local[j] = z
            norm_sq += z * z
        norm = math.sqrt(norm_sq)
        if norm > 0.0:
            local /= norm
        else:
            local[:] = 0.0
            local[0] = 1.0

    def __str__(self) -> str:
        names = {CGaBladeKind.DIRECTION: "Direction", CGaBladeKind.FLAT: "Flat",
                 CGaBladeKind.TANGENT: "Tangent", CGaBladeKind.ROUND: "Round"}
        return ("Euclidean Components of " + names.get(self.kind, "Undefined") + "\n"
                + "   Squared Radius: " + repr(self.squared_radius) + "\n"
                + "           Center: " + self.euclidean_space_base.to_ga_text(self.center) + "\n"
                + "Weighted Attitude: " + self.get_vga_attitude().to_ga_text() + "\n")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(kind={self.kind.name}, center={self.center.tolist()}, squared_radius={self.squared_radius})"


class CanonicalCGaBladeComponents(CGaBladeComponents):
    """Components of a :class:`CanonicalCGaGeometricSpace` blade."""

    __slots__ = ()


class WittCGaBladeComponents(CGaBladeComponents):
    """Components of a :class:`WittCGaGeometricSpace` blade."""

    __slots__ = ()


__all__ = ["CGaBladeComponents", "CanonicalCGaBladeComponents", "WittCGaBladeComponents"]
