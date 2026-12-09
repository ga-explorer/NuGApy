"""Congruence converter from a Sylvester space to its inertia form diag(+1, -1, 0).
Port of ``Converters/SymmetricToInertiaConverter.cs``: with M = V L V^T and
S = diag(1/sqrt|l|) (1 on null directions), the reverse map is P = V S and the
forward map is P^-1 = S^-1 V^T."""

from __future__ import annotations

import math

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace
from ..subspaces.canonical import CanonicalSubspace
from ..subspaces.sylvester import SylvesterSubspace


class SymmetricToInertiaConverter:
    def __init__(self, symmetric_space_base, zero_tolerance: float = 1e-12) -> None:
        self.symmetric_space_base = symmetric_space_base
        n = symmetric_space_base.dimensions
        eigenvalues, v = np.linalg.eigh(np.asarray(symmetric_space_base.metric_matrix, dtype=float))
        d = np.zeros(n)
        s = np.ones(n)
        s_inv = np.ones(n)
        for i, lam in enumerate(eigenvalues):
            if abs(lam) <= zero_tolerance:
                continue
            d[i] = 1.0 if lam > 0 else -1.0
            s[i] = 1.0 / math.sqrt(abs(lam))
            s_inv[i] = math.sqrt(abs(lam))
        self.inertia_space_base = CanonicalQuadraticSpace.canonical(d, symmetric_space_base.tolerances)
        reverse = v.copy()
        for j in range(n):
            if abs(s[j] - 1.0) >= 1e-15:
                reverse[:, j] *= s[j]
        forward = v.T.copy()
        for i in range(n):
            if abs(s_inv[i] - 1.0) >= 1e-15:
                forward[i, :] *= s_inv[i]
        self._reverse, self._forward = reverse, forward

    def to_inertia(self, obj):
        from ..similitudes.sylvester import SylvesterSimilitude

        if isinstance(obj, SylvesterSubspace):
            return CanonicalSubspace(self.inertia_space_base, self._forward @ obj.basis_matrix, obj.weight, False)
        if isinstance(obj, SylvesterSimilitude):
            return self.inertia_space_base.similitude(self._forward @ obj.reflection_vectors_matrix, obj.scaling_factor)
        return self._forward @ np.asarray(obj, dtype=float)

    def to_symmetric(self, obj):
        from ..similitudes.canonical import CanonicalSimilitude

        if isinstance(obj, CanonicalSubspace):
            return SylvesterSubspace(self.symmetric_space_base, self._reverse @ obj.basis_matrix, obj.weight, False)
        if isinstance(obj, CanonicalSimilitude):
            return self.symmetric_space_base.similitude(self._reverse @ obj.reflection_vectors_matrix, obj.scaling_factor)
        return self._reverse @ np.asarray(obj, dtype=float)
