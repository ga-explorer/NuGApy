"""Port of ``Spaces/EuclideanQuadraticSpace.cs``: M = I, with every algorithm that does not depend on
the representation delegated to the inner :class:`GrassmannSpace` (``base_grassmann_space``)."""

from __future__ import annotations

import math

import numpy as np

from ..kernels.determinants import DeterminantData
from ..kernels import utils as U
from ..tolerances import NumericalLinearAlgebraTolerances
from . import grassmann as _g
from .quadratic import QuadraticSpace
from .quadratic_base import QuadraticSpaceMetricMatrixKind


class EuclideanQuadraticSpace(QuadraticSpace):
    @classmethod
    def euclidean(cls, dimensions: int, tolerances: float | NumericalLinearAlgebraTolerances | None = None) -> "EuclideanQuadraticSpace":
        if tolerances is None:
            tol = NumericalLinearAlgebraTolerances.from_dimensions(dimensions)
        elif isinstance(tolerances, NumericalLinearAlgebraTolerances):
            tol = tolerances.set_dimensions(dimensions)
        else:
            tol = NumericalLinearAlgebraTolerances.from_dimensions(dimensions, float(tolerances))
        return cls(dimensions, tol)

    def __init__(self, dimensions: int, tolerances: NumericalLinearAlgebraTolerances) -> None:
        if dimensions < 0:
            raise ValueError("dimensions")
        super().__init__(dimensions, tolerances)
        m = np.eye(dimensions)
        m.setflags(write=False)
        self._metric = m

    def __repr__(self) -> str:
        return f"EuclideanQuadraticSpace({self.dimensions})"

    def _from_grassmann_similitude(self, similitude):
        return self.similitude(similitude.reflection_vectors_matrix, similitude.scaling_factor)

    # ------------------------------------------------------------------------------ metric data
    @property
    def metric_matrix_kind(self):
        return QuadraticSpaceMetricMatrixKind.EUCLIDEAN

    @property
    def metric_matrix(self) -> np.ndarray:
        return self._metric

    @property
    def metric_matrix_inverse(self) -> np.ndarray:
        return self._metric

    @property
    def metric_matrix_determinant(self):
        return DeterminantData(1.0)

    is_degenerate = property(lambda self: False)
    is_positive_definite = property(lambda self: True)
    is_negative_definite = property(lambda self: False)
    is_definite = property(lambda self: True)
    is_euclidean = property(lambda self: True)
    is_galilean = property(lambda self: False)
    is_minkowski = property(lambda self: False)
    signature = property(lambda self: (self.dimensions, 0, 0))
    is_diagonal = property(lambda self: True)
    is_pseudo_euclidean = property(lambda self: True)
    is_canonical = property(lambda self: True)

    def is_valid(self) -> bool:
        return self.base_grassmann_space.is_valid()

    def is_same_metric(self, metric) -> bool:
        return isinstance(metric, EuclideanQuadraticSpace) and self.base_grassmann_space.is_same_metric(metric.base_grassmann_space)

    def metric_matrix_diagonal_item(self, i: int) -> float:
        if not 0 <= i < self.dimensions:
            raise IndexError(i)
        return 1.0

    def get_metric_matrix_diagonal(self) -> np.ndarray:
        return np.ones(self.dimensions)

    def metric_matrix_item(self, i: int, j: int) -> float:
        n = self.dimensions
        if not (0 <= i < n and 0 <= j < n):
            raise IndexError((i, j))
        return 1.0 if i == j else 0.0

    def get_metric_coordinate_transform(self) -> np.ndarray:
        return np.eye(self.dimensions)

    def is_isometry_in_exp_image(self, isometry) -> bool:
        return self.base_grassmann_space.is_isometry_in_exp_image(isometry)

    def exp_of_isometry_generator_core(self, generator) -> np.ndarray:
        return _g.exp_of_projected_generator(_g.project_generator(U.as_matrix(generator)), self.tolerances.zero)

    def get_invariant_eigenspaces(self, linear_map) -> dict:
        return {k: self.subspace(v) for k, v in self.base_grassmann_space.get_invariant_eigenspaces(linear_map).items()}

    def get_metric_weighted_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector, self.dimensions)      # A4: dimension-checked like Grassmann's
        return np.array(v, copy=True)

    def get_metric_weighted_column_vectors(self, column_vector_matrix) -> np.ndarray:
        return np.array(U.as_matrix(column_vector_matrix), copy=True)

    # ------------------------------------------------------------------------------ products
    def norm_squared(self, v) -> float:
        return self.base_grassmann_space.norm_squared(v)

    def inner_product(self, u, v) -> float:
        return self.base_grassmann_space.inner_product(u, v)

    def distance_squared(self, u, v) -> float:
        return self.base_grassmann_space.distance_squared(u, v)

    def inverse_pseudoscalar_weight(self) -> float:
        return self.base_grassmann_space.inverse_pseudoscalar_weight()

    # ------------------------------------------------------------------------------ constructors
    @staticmethod
    def _subspace_type():
        from ..subspaces.euclidean import EuclideanSubspace

        return EuclideanSubspace

    def scalar(self, weight: float = 1.0):
        return self._subspace_type()(self, np.zeros((self.dimensions, 0)), weight, True)

    def pseudoscalar(self, weight: float = 1.0):
        return self._subspace_type()(self, np.eye(self.dimensions), weight, True)

    def _create_subspace(self, basis, weight: float, assume_orthonormal: bool):
        return self._subspace_type()(self, basis, weight, assume_orthonormal)

    def bivector_from_coefficients_matrix(self, coefficient_matrix):
        from ..bivectors.euclidean import EuclideanBivector

        return EuclideanBivector(self, coefficient_matrix)

    def similitude(self, normal_vectors, scaling_factor: float = 1.0):
        from ..similitudes.euclidean import EuclideanSimilitude

        return EuclideanSimilitude(self, normal_vectors, scaling_factor)

    # ------------------------------------------------------------------------- point fitting
    def subspace_from_points(self, points, subspace_dimension: int, weight: float = 1.0):
        return self.subspace(self.base_grassmann_space.subspace_from_points(points, subspace_dimension, weight))

    def get_affine_flat_attitude_center(self, points):
        sub, center = self.base_grassmann_space.get_affine_flat_attitude_center(points)
        return self.subspace(sub), center

    def get_affine_flat_normal_distance(self, points):
        sub, distance = self.base_grassmann_space.get_affine_flat_normal_distance(points)
        return self.subspace(sub), distance

    def get_subspace_sphere(self, points):
        sub, center, radius = self.base_grassmann_space.get_subspace_sphere(points)
        return self.subspace(sub), center, radius

    # ------------------------------------------------------------------------- bivector conversions
    def bivector_isometry_generator_matrix_from_rotor_matrix(self, rotor) -> np.ndarray:
        return self.base_grassmann_space.bivector_matrix_from_rotor_matrix(rotor)

    def bivector_isometry_generator_from_coefficients_matrix(self, bivector) -> np.ndarray:
        from ..bivectors.grassmann import to_exact_skew

        return to_exact_skew(self.base_grassmann_space.validate_bivector_matrix(bivector))

    def bivector_coefficients_from_isometry_generator_matrix(self, bivector) -> np.ndarray:
        l = U.as_matrix(bivector)
        n = self.dimensions
        if l.shape != (n, n):
            raise ValueError("Matrix must be square and match the metric space dimensions.")
        return _half_skew_part(l)

    # ------------------------------------------------------------------------- similitudes
    def similitude_from_bivector_coefficients_matrix(self, bivector):
        return self._from_grassmann_similitude(self.base_grassmann_space.similitude_from_bivector_matrix(bivector))

    def similitude_from_bivector_isometry_generator_matrix(self, bivector):
        return self._from_grassmann_similitude(self.base_grassmann_space.similitude_from_bivector_matrix(bivector))

    def similitude_from_isometry_matrix(self, matrix, scaling_factor: float):
        return self._from_grassmann_similitude(self.base_grassmann_space.similitude_from_isometry_matrix(matrix, scaling_factor))

    def rotation(self, plane, angle: float):
        if plane.subspace_dimensions != 2:
            raise ValueError(f"Rotation requires a grade-2 subspace (a plane). Received grade-{plane.subspace_dimensions}.")
        if plane.space_dimensions != self.dimensions:
            raise ValueError("Plane space dimension must match ambient space dimension.")
        return self._from_grassmann_similitude(self.base_grassmann_space.rotation(plane.base_grassmann_subspace, angle))

    def composite_rotation(self, *plane_angle_pairs):
        pairs = list(plane_angle_pairs[0]) if len(plane_angle_pairs) == 1 and not isinstance(plane_angle_pairs[0], tuple) else list(plane_angle_pairs)
        return self._from_grassmann_similitude(
            self.base_grassmann_space.composite_rotation([(p.base_grassmann_subspace, a) for p, a in pairs])
        )

    def reflection(self, subspace):
        if subspace.space_dimensions != self.dimensions:
            raise ValueError("Subspace dimension must match ambient space dimension.")
        return self._from_grassmann_similitude(self.base_grassmann_space.reflection(subspace.base_grassmann_subspace))

    def composite_reflection(self, *subspaces):
        subs = list(subspaces[0]) if len(subspaces) == 1 and not hasattr(subspaces[0], "subspace_dimensions") else list(subspaces)
        return self._from_grassmann_similitude(self.base_grassmann_space.composite_reflection([s.base_grassmann_subspace for s in subs]))

    def random_similitude_with_log(self, rng, reflection_count: int, scaling_factor: float):
        return self._from_grassmann_similitude(self.base_grassmann_space.random_similitude_with_log(rng, reflection_count, scaling_factor))

    # ------------------------------------------------------------------------- random
    def random_bivector_isometry_generator_matrix(self, rng, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        return self.base_grassmann_space.random_bivector_matrix(rng, min_value, max_value)

    def random_bivector_matrix(self, rng, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        return self.random_bivector_isometry_generator_matrix(rng, min_value, max_value)

    def random_orthonormal_matrix(self, rng=None, min_value: float = -1.0, max_value: float = 1.0) -> np.ndarray:
        return self.base_grassmann_space.random_orthonormal_matrix(rng, min_value, max_value)

    # ------------------------------------------------------------------------- conversions
    def to_canonical_space(self):
        return self.base_grassmann_space.to_canonical_space()

    def to_sylvester_space(self, orthogonal_matrix=None):
        return self.base_grassmann_space.to_sylvester_space(orthogonal_matrix)

    # Grassmann-style aliases used by the space evaluators
    def is_isometry(self, matrix) -> bool:
        return self.is_metric_isometry(matrix)

    def is_anti_isometry(self, matrix) -> bool:
        return self.is_anti_isometry_map(matrix)

    def is_similarity(self, matrix):
        return self.is_similarity_map(matrix)

    def is_skew_symmetric(self, matrix) -> bool:
        return self.is_metric_skew_symmetric(matrix)

    def is_orthonormal(self, basis) -> bool:
        return self.is_metric_orthonormal(basis)


def _half_skew_part(l: np.ndarray) -> np.ndarray:
    """C = ½(L − Lᵀ), filled from the strict lower triangle (same arithmetic as the C# kernels)."""
    n = l.shape[0]
    c = np.zeros((n, n))
    il = np.tril_indices(n, -1)
    vals = 0.5 * (l[il] - l.T[il])
    c[il] = vals
    c.T[il] = -vals
    return c
