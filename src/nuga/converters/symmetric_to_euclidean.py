"""Eigen-decomposition converter between a positive-definite Sylvester space with unit
eigenvalues and the Euclidean space. Port of ``Converters/SymmetricToEuclideanConverter.cs``."""

from __future__ import annotations

import numpy as np

from ..spaces.euclidean import EuclideanQuadraticSpace
from ..subspaces.euclidean import EuclideanSubspace
from ..subspaces.sylvester import SylvesterSubspace


class SymmetricToEuclideanConverter:
    def __init__(self, symmetric_space_base) -> None:
        self.symmetric_space_base = symmetric_space_base
        eigenvalues, v = np.linalg.eigh(np.asarray(symmetric_space_base.metric_matrix, dtype=float))
        tol = symmetric_space_base.tolerances.equivalence
        if not all(abs(x - 1.0) <= tol for x in eigenvalues):
            raise RuntimeError("The metric is not Euclidean (all eigenvalues must be one).")
        self._reverse = v
        self._forward = v.T.copy()
        self.euclidean_space_base = EuclideanQuadraticSpace.euclidean(
            symmetric_space_base.dimensions, symmetric_space_base.tolerances
        )

    def to_euclidean(self, obj):
        from ..similitudes.sylvester import SylvesterSimilitude

        if isinstance(obj, SylvesterSubspace):
            return EuclideanSubspace(self.euclidean_space_base, self._forward @ obj.basis_matrix, obj.weight, True)
        if isinstance(obj, SylvesterSimilitude):
            return self.euclidean_space_base.similitude(self._forward @ obj.reflection_vectors_matrix, obj.scaling_factor)
        return self._forward @ np.asarray(obj, dtype=float)

    def to_symmetric(self, obj):
        from ..similitudes.euclidean import EuclideanSimilitude

        if isinstance(obj, EuclideanSubspace):
            return SylvesterSubspace(self.symmetric_space_base, self._reverse @ obj.basis_matrix, obj.weight, True)
        if isinstance(obj, EuclideanSimilitude):
            return self.symmetric_space_base.similitude(self._reverse @ obj.reflection_vectors_matrix, obj.scaling_factor)
        return self._reverse @ np.asarray(obj, dtype=float)
