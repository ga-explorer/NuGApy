"""Port of ``EuclideanSubspace``: a blade of a Euclidean quadratic space (M = I).

Every metric-aware member of :class:`QuadraticSubspace` short-circuits on ``is_euclidean``; the
Euclidean-only members below delegate to the Grassmann algorithms as the C# class does.
"""

from __future__ import annotations

from typing import Iterable

from ..kernels import linalg as la
from .grassmann import GrassmannSubspace
from .quadratic import QuadraticSubspace


class EuclideanSubspace(QuadraticSubspace):
    __slots__ = ()

    @classmethod
    def _from_grassmann_subspace(cls, space, g: GrassmannSubspace) -> "EuclideanSubspace":
        return cls(space, g.basis_matrix, g.weight, True)

    @classmethod
    def from_column_vectors(cls, space, basis, weight: float = 1.0, assume_orthonormal: bool = False) -> "EuclideanSubspace":
        g = GrassmannSubspace.from_column_vectors(space.base_grassmann_space, basis, weight, assume_orthonormal)
        return cls._from_grassmann_subspace(space, g)

    @classmethod
    def from_vectors(cls, space, vectors: Iterable, weight: float = 1.0, assume_orthonormal: bool = False) -> "EuclideanSubspace":
        g = GrassmannSubspace.from_vectors(space.base_grassmann_space, vectors, weight, assume_orthonormal)
        return cls._from_grassmann_subspace(space, g)

    @classmethod
    def from_points(cls, space, points: Iterable, subspace_dimension: int, weight: float = 1.0) -> "EuclideanSubspace":
        g = GrassmannSubspace.from_points(space.base_grassmann_space, points, subspace_dimension, weight)
        return cls._from_grassmann_subspace(space, g)

    @staticmethod
    def get_invariant_eigenspaces(space, linear_map) -> dict:
        eig = GrassmannSubspace.get_invariant_eigenspaces(space.base_grassmann_space, linear_map)
        return {key: EuclideanSubspace._from_grassmann_subspace(space, sub) for key, sub in eig.items()}

    def align_to(self, reflected: "EuclideanSubspace", target: "EuclideanSubspace") -> "EuclideanSubspace":
        rot = la.optimal_euclidean_subspace_rotation(reflected.basis_matrix, target.basis_matrix)
        return EuclideanSubspace(self._space, rot @ reflected.basis_matrix, reflected.weight, True)

    def get_optimal_subspace_rotation_matrix(self, subspace2: "EuclideanSubspace", weights=None):
        return la.optimal_euclidean_subspace_rotation(self._basis, subspace2._basis, weights)

    def get_optimal_basis_rotation_matrix(self, subspace2: "EuclideanSubspace", weights=None):
        return la.optimal_euclidean_frame_rotation_weighted(self._basis, subspace2._basis, weights)

    def get_min_principal_angle(self, subspace2: "EuclideanSubspace") -> float:
        return self.get_principal_angles(subspace2)[0]

    def get_max_principal_angle(self, subspace2: "EuclideanSubspace") -> float:
        return self.get_principal_angles(subspace2)[-1]


__all__ = ["EuclideanSubspace"]
