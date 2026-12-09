"""Eigen-decomposition converter between a Sylvester space and its diagonal
(canonical) equivalent. Port of ``Converters/SymmetricToDiagonalConverter.cs``.

Deviation from C#: C# builds the canonical space from the raw eigenvalues, but a canonical
space holds only {-1, 0, +1} (enforced there by ``Debug.Assert`` alone), so for any other
eigenvalue the diagonal space's metric, inverse and reflections are wrong while the
orthogonal map V^T makes vectors look right. Here the eigenvalues must be within the
equivalence tolerance of -1, 0 or +1 and are stored as exact signs; other metrics raise
``RuntimeError`` and should use :class:`SymmetricToInertiaConverter`, which rescales by
sqrt|lambda|. For metrics that meet the contract the result is the C# result."""

from __future__ import annotations

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace
from ..subspaces.canonical import CanonicalSubspace
from ..subspaces.sylvester import SylvesterSubspace


class SymmetricToDiagonalConverter:
    def __init__(self, symmetric_space_base) -> None:
        self.symmetric_space_base = symmetric_space_base
        eigenvalues, v = np.linalg.eigh(np.asarray(symmetric_space_base.metric_matrix, dtype=float))
        tol = symmetric_space_base.tolerances.equivalence
        signs = np.zeros_like(eigenvalues)
        for i, lam in enumerate(eigenvalues):
            if abs(lam) <= tol:
                continue
            if abs(abs(lam) - 1.0) > tol:
                raise RuntimeError(
                    "The metric eigenvalues must be -1, 0 or +1; use SymmetricToInertiaConverter for other metrics.")
            signs[i] = 1.0 if lam > 0 else -1.0
        self._reverse = v
        self._forward = v.T.copy()
        self.diagonal_space_base = CanonicalQuadraticSpace.canonical(signs, symmetric_space_base.tolerances)

    def to_diagonal(self, obj):
        from ..similitudes.sylvester import SylvesterSimilitude

        if isinstance(obj, SylvesterSubspace):
            return CanonicalSubspace(self.diagonal_space_base, self._forward @ obj.basis_matrix, obj.weight, True)
        if isinstance(obj, SylvesterSimilitude):
            return self.diagonal_space_base.similitude(self._forward @ obj.reflection_vectors_matrix, obj.scaling_factor)
        return self._forward @ np.asarray(obj, dtype=float)

    def to_symmetric(self, obj):
        from ..similitudes.canonical import CanonicalSimilitude

        if isinstance(obj, CanonicalSubspace):
            return SylvesterSubspace(self.symmetric_space_base, self._reverse @ obj.basis_matrix, obj.weight, True)
        if isinstance(obj, CanonicalSimilitude):
            return self.symmetric_space_base.similitude(self._reverse @ obj.reflection_vectors_matrix, obj.scaling_factor)
        return self._reverse @ np.asarray(obj, dtype=float)
