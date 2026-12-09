"""Linear change of coordinates between two Sylvester spaces.
Port of ``Converters/BilinearSpaceConverter.cs``."""

from __future__ import annotations

import math

import numpy as np


def _is_numerically_degenerate(m: np.ndarray, tolerance: float) -> bool:
    """Math.NET-extension ``IsNumericallyDegenerate``: smallest singular value at or below
    ``tolerance`` times the largest (or the matrix is empty / non-square)."""
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.size == 0:
        return True
    s = np.linalg.svd(m, compute_uv=False)
    return not (s[-1] > tolerance * max(1.0, s[0]))


class BilinearSpaceConverter:
    def __init__(self, source, target, forward_map) -> None:
        a = np.asarray(forward_map, dtype=float)
        if source.dimensions != a.shape[1] or target.dimensions != a.shape[0]:
            raise ValueError("Map dimensions must match the source and target space dimensions.")
        self.source_space_base = source
        self.target_space_base = target
        self.forward_map = a
        if _is_numerically_degenerate(a, source.tolerances.rank):
            raise ValueError("The forward map must be strictly invertible.")
        self.reverse_map = np.linalg.inv(a)
        m1 = np.asarray(source.metric_matrix, dtype=float)
        m2 = np.asarray(target.metric_matrix, dtype=float)
        diff = a.T @ m2 @ a - m1
        self.is_isometry = bool(np.linalg.norm(diff) < source.tolerances.geometric * math.sqrt(source.dimensions))

    # vectors -------------------------------------------------------------------------------
    def to_target(self, obj):
        from ..subspaces.sylvester import SylvesterSubspace

        if isinstance(obj, SylvesterSubspace):
            return self.target_space_base.subspace(self.forward_map @ obj.basis_matrix, obj.weight, False)
        return self.forward_map @ np.asarray(obj, dtype=float)

    def to_source(self, obj):
        from ..subspaces.sylvester import SylvesterSubspace

        if isinstance(obj, SylvesterSubspace):
            return self.source_space_base.subspace(self.reverse_map @ obj.basis_matrix, obj.weight, False)
        return self.reverse_map @ np.asarray(obj, dtype=float)

    # transformations ------------------------------------------------------------------------
    def map_transformation_to_target(self, source_transformation) -> np.ndarray:
        return self.forward_map @ np.asarray(source_transformation, dtype=float) @ self.reverse_map

    def map_transformation_to_source(self, target_transformation) -> np.ndarray:
        return self.reverse_map @ np.asarray(target_transformation, dtype=float) @ self.forward_map

    def to_target_symmetric_similarity(self, source_map):
        target = self.map_transformation_to_target(source_map.get_similarity_matrix())
        return self.target_space_base.similitude_from_similarity_matrix(target)
