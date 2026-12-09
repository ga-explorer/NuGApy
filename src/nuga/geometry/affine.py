"""Port of ``AffineSubspace``: a Euclidean linear subspace shifted by an origin."""

from __future__ import annotations

import math

import numpy as np

from ..subspaces.euclidean import EuclideanSubspace
from ._vectors import vec


class AffineSubspace:
    """``A = { origin + v | v in linear_subspace_base }``.

    The linear part is a :class:`EuclideanSubspace`; it holds the basis (tangent vectors) and the weight.
    """

    @classmethod
    def create_from_points(cls, metric, points, subspace_dimension: int) -> "AffineSubspace":
        """Affine PCA: the centroid is the origin and the SVD of the centred points gives the directions."""
        pts = [vec(p) for p in points]
        if not pts:
            raise ValueError("Point set cannot be empty.")
        m = np.column_stack(pts)
        centroid = m.sum(axis=1) / m.shape[1]
        centered = m - centroid[:, None]
        linear = EuclideanSubspace.from_points(metric, list(centered.T), subspace_dimension)
        return cls(centroid, linear)

    def __init__(self, origin, linear_subspace_base: EuclideanSubspace) -> None:
        origin = vec(origin)
        if origin.shape[0] != linear_subspace_base.space_dimensions:
            raise ValueError("Origin dimension must match subspace ambient dimension.")
        self._origin = origin
        self._linear = linear_subspace_base

    @property
    def origin(self) -> np.ndarray:
        return self._origin

    @property
    def linear_subspace_base(self) -> EuclideanSubspace:
        return self._linear

    @property
    def base_space_base(self):
        return self._linear.base_space

    @property
    def ambient_dimension(self) -> int:
        return self._origin.shape[0]

    @property
    def subspace_dimension(self) -> int:
        return self._linear.subspace_dimensions

    # coordinate conversions
    def to_local_coordinates(self, world_point) -> np.ndarray:
        return self._linear.to_local_coordinates(vec(world_point) - self._origin)

    def to_global_coordinates(self, local_vector) -> np.ndarray:
        return self._origin + self._linear.to_world_coordinates(vec(local_vector))

    # projections and containment
    def project(self, point) -> np.ndarray:
        return self._origin + self._linear.project_vector(vec(point) - self._origin)

    def distance_to(self, other) -> float:
        """Distance to a point (array-like) or the gap to another :class:`AffineSubspace`."""
        if isinstance(other, AffineSubspace):
            diff = other._origin - self._origin
            union = self._linear.union(other._linear)
            return float(np.linalg.norm(union.reject_vector(diff)))
        p = vec(other)
        return float(np.linalg.norm(p - self.project(p)))

    def contains(self, point) -> bool:
        return self.distance_to(point) < self._linear.tolerances.geometric

    # intersections and relations
    def intersection(self, other: "AffineSubspace") -> "AffineSubspace | None":
        """The common affine subspace, or ``None`` when the two are parallel or skew."""
        tol = self._linear.tolerances.geometric
        dim_a = self.subspace_dimension
        sys_matrix = np.hstack([self._linear.get_basis_matrix(), -other._linear.get_basis_matrix()])
        rhs = other._origin - self._origin
        u, s, vt = np.linalg.svd(sys_matrix, full_matrices=True)
        s_inv = np.zeros((sys_matrix.shape[1], sys_matrix.shape[0]))
        if s.size:
            rank_tol = tol * s[0]
            for i in range(s.size):
                if s[i] > rank_tol:
                    s_inv[i, i] = 1.0 / s[i]
        solution = vt.T @ s_inv @ u.T @ rhs
        x1 = self.to_global_coordinates(solution[:dim_a])
        if other.distance_to(x1) > tol:
            return None
        return AffineSubspace(x1, self._linear.intersection(other._linear))

    # transformations
    def translate(self, translation) -> "AffineSubspace":
        return AffineSubspace(self._origin + vec(translation), self._linear)

    def transform(self, rotation, translation) -> "AffineSubspace":
        r = np.asarray(rotation, dtype=float)
        return AffineSubspace(r @ self._origin + vec(translation), self._linear.map_using(r))

    def join(self, other: "AffineSubspace") -> "AffineSubspace":
        """The affine hull: directions of both plus the vector joining the origins; keeps this origin."""
        vectors = list(self._linear.basis_vectors()) + list(other._linear.basis_vectors()) + [other._origin - self._origin]
        new_linear = EuclideanSubspace.from_vectors(self.base_space_base, vectors)
        return AffineSubspace(self._origin, new_linear)

    def project_clamped(self, point, min_local, max_local) -> np.ndarray:
        local = np.array(self.to_local_coordinates(point), dtype=float)
        for i in range(local.shape[0]):
            if local[i] < min_local[i]:
                local[i] = min_local[i]
            elif local[i] > max_local[i]:
                local[i] = max_local[i]
        return self.to_global_coordinates(local)

    def hodge_dual(self) -> "AffineSubspace":
        """The normal space through the same origin."""
        if self._linear.subspace_dimensions >= self.ambient_dimension:
            raise RuntimeError("Cannot compute dual of a full-rank space (it is empty).")
        return AffineSubspace(self._origin, self._linear.ga_dual())

    def is_parallel_to(self, other: "AffineSubspace", angle_tolerance_radians: float = 1e-5) -> bool:
        return self._linear.get_max_principal_angle(other._linear) < angle_tolerance_radians

    def is_orthogonal_to(self, other: "AffineSubspace", angle_tolerance_radians: float = 1e-5) -> bool:
        return abs(self._linear.get_min_principal_angle(other._linear) - math.pi / 2.0) < angle_tolerance_radians

    def __repr__(self) -> str:
        return f"AffineSubspace(origin={self._origin.tolist()}, dim={self.subspace_dimension})"


__all__ = ["AffineSubspace"]
