"""Conformal space on sparse multivectors (C# ``XGaFloat64ConformalSpace``).

The metric is that of :meth:`GeometricAlgebra.conformal`: ``e0² = -1``, ``e1² = +1``, and the Euclidean basis
vectors are ``e2, e3, ...``. With the origin ``o = (e0 - e1)/2`` and infinity ``∞ = e0 + e1``, ``o · ∞ = -1``:

* point ``P = x + ½ x² ∞ + o``, a null vector with ``P · Q = -½ |p - q|²``;
* sphere ``S = c + ½ (c² - ρ²) ∞ + o``;
* hyperplane ``Π = n + δ ∞``.

These are *IPNS* elements: ``X · P = 0`` for the points on them. *OPNS* elements (``X ∧ P = 0``) are outer products
of points, and of ∞ for flats. ``to_opns`` and ``to_ipns`` convert between the two by duality.

``nuga.geometry`` has larger models of conformal geometry on top of the quadratic spaces, with encoders and decoders
for all kinds of blades. They use the coordinate order ``(x, e₊, e₋)`` or ``(e_o, e_∞, x)``.
"""

from __future__ import annotations

import math

import numpy as np

from .algebra import GeometricAlgebra
from .multivector import Multivector


class ConformalSpace:
    """The conformal model of an n-dimensional Euclidean space."""

    def __init__(self, euclidean_dimension: int) -> None:
        if euclidean_dimension < 0:
            raise ValueError("the dimension must not be negative")
        self.euclidean_dimension = euclidean_dimension
        self.dimension = euclidean_dimension + 2
        self.algebra = GeometricAlgebra.conformal()
        self.origin: Multivector = self.algebra.vector(0.5, -0.5)
        self.infinity: Multivector = self.algebra.vector(1.0, 1.0)

    def _coordinates(self, x) -> np.ndarray:
        if isinstance(x, Multivector):
            if not x.is_k_vector(1):
                raise ValueError("expected a vector")
            return x.to_vector(self.euclidean_dimension)
        c = np.asarray(x, dtype=np.float64)
        if c.ndim != 1 or c.size > self.euclidean_dimension:
            raise ValueError(f"expected at most {self.euclidean_dimension} coordinates")
        return np.concatenate([c, np.zeros(self.euclidean_dimension - c.size)])

    # ------------------------------------------------------------------- encoders

    def euclidean_blade(self, blade) -> Multivector:
        """A Euclidean vector (array) or multivector with its basis moved from ``e0, e1, ...`` to ``e2, e3, ...``."""
        if not isinstance(blade, Multivector):
            return self.algebra.vector(np.concatenate([[0.0, 0.0], self._coordinates(blade)]))
        if blade.span_dimension > self.euclidean_dimension:
            raise ValueError("the blade uses more basis vectors than the Euclidean space has")
        return self.algebra.multivector({k << 2: v for k, v in blade.terms.items()})

    def point(self, position) -> Multivector:
        """``x + ½ x² ∞ + o``."""
        return self.sphere(position, 0.0)

    def sphere(self, center, squared_radius: float) -> Multivector:
        """IPNS hypersphere; a negative ``squared_radius`` gives an imaginary sphere."""
        c = self._coordinates(center)
        s = float(c @ c) - squared_radius
        return self.algebra.vector(np.concatenate([[0.5 * (s + 1.0), 0.5 * (s - 1.0)], c]))

    def hyperplane(self, normal, distance: float) -> Multivector:
        """IPNS hyperplane ``n + δ ∞`` of the points with ``n · x = δ``."""
        return self.algebra.vector(np.concatenate([[distance, distance], self._coordinates(normal)]))

    def round_through(self, *points) -> Multivector:
        """OPNS round ``P_1 ∧ ... ∧ P_k``: a point pair, circle, sphere, ..., through the points.

        It is computed as ``P_1 ∧ (P_2 - P_1) ∧ ...`` with the differences of the coordinates taken before they are
        squared, which keeps the accuracy for points that are close to each other and far from the origin.
        """
        x = [self._coordinates(p) for p in points]
        if not 1 <= len(x) <= self.euclidean_dimension + 1:
            raise ValueError("wrong number of points")
        result = self.point(x[0])
        for y in x[1:]:
            d = y - x[0]
            result = result.op(self.euclidean_blade(d) + self.infinity * (0.5 * float(d @ (y + x[0]))))
        return result

    def flat_through(self, *points) -> Multivector:
        """OPNS flat ``P_1 ∧ ... ∧ P_k ∧ ∞``: a line, plane, ..., through the points."""
        x = [self._coordinates(p) for p in points]
        if not 1 <= len(x) <= self.euclidean_dimension + 1:
            raise ValueError("wrong number of points")
        result = self.origin + self.euclidean_blade(x[0])
        for y in x[1:]:
            result = result.op(self.euclidean_blade(y - x[0]))
        return result.op(self.infinity)

    def flat(self, position, direction_blade: Multivector) -> Multivector:
        """OPNS flat ``P ∧ E ∧ ∞`` through a point, with the direction of a Euclidean blade."""
        return (self.origin + self.euclidean_blade(position)).op(self.euclidean_blade(direction_blade)).op(self.infinity)

    def direction(self, direction_blade) -> Multivector:
        """OPNS direction ``E ∧ ∞``."""
        return self.euclidean_blade(direction_blade).op(self.infinity)

    def to_opns(self, ipns: Multivector) -> Multivector:
        """``X ⌋ I``."""
        return ipns.undual(self.dimension)

    def to_ipns(self, opns: Multivector) -> Multivector:
        """``X ⌋ I⁻¹``."""
        return opns.dual(self.dimension)

    # ------------------------------------------------------------------- decoders

    def weight(self, vector: Multivector) -> float:
        """``-∞ · X``, the coefficient of the origin."""
        return vector[0] - vector[1]

    def _euclidean_part(self, vector: Multivector) -> np.ndarray:
        return vector.to_vector(self.dimension)[2:]

    def _nonzero_weight(self, vector: Multivector) -> float:
        w = self.weight(vector)
        if w == 0.0:
            raise ValueError("the element has weight zero, so it has no finite position")
        return w

    def center(self, sphere_or_point: Multivector) -> np.ndarray:
        """Position of a point or centre of an IPNS sphere, whatever its weight."""
        return self._euclidean_part(sphere_or_point) / self._nonzero_weight(sphere_or_point)

    position = center

    def squared_radius(self, sphere: Multivector) -> float:
        """ρ² of an IPNS sphere, negative for an imaginary one."""
        # S·S = w²ρ². The squares of the coordinates on e0 and e1 grow like |c|⁴ and nearly cancel, so their
        # difference is used in the factored form (S0 - S1)(S0 + S1) with S0 - S1 = w.
        w = self._nonzero_weight(sphere)
        e = self._euclidean_part(sphere)
        return (float(e @ e) / w - (sphere[0] + sphere[1])) / w

    def radius(self, sphere: Multivector) -> float:
        """``sqrt(|ρ²|)`` of an IPNS sphere."""
        return math.sqrt(abs(self.squared_radius(sphere)))

    def normal(self, hyperplane: Multivector) -> np.ndarray:
        """Normal n of an IPNS hyperplane ``n + δ ∞``."""
        return self._euclidean_part(hyperplane)

    def distance_from_origin(self, hyperplane: Multivector) -> float:
        """Signed distance ``δ / |n|``."""
        return 0.5 * (hyperplane[0] + hyperplane[1]) / float(np.linalg.norm(self.normal(hyperplane)))

    def squared_distance(self, point1: Multivector, point2: Multivector) -> float:
        """``-2 P · Q`` for points of any weight."""
        return -2.0 * point1.sp(point2) / (self._nonzero_weight(point1) * self._nonzero_weight(point2))


__all__ = ["ConformalSpace"]
