"""Port of ``SylvesterSubspace``: a blade of a :class:`SylvesterQuadraticSpace`."""

from __future__ import annotations

import numpy as np

from ..kernels import utils as U
from .quadratic import QuadraticSubspace


class SylvesterSubspace(QuadraticSubspace):
    __slots__ = ()

    def get_metric_orthogonal_basis(self) -> np.ndarray:
        """``B·W`` with ``W`` the eigenvectors of the metric Gram matrix ``BᵀMB``."""
        if self._space.is_euclidean:
            return np.array(self.basis_matrix, copy=True)
        _, w = np.linalg.eigh(U.symmetrize(self.metric_gram_matrix))
        return self.basis_matrix @ w

    def get_metric_orthogonal_basis_via_mgs(self) -> np.ndarray:
        return self._space.get_metric_orthogonal_basis_via_mgs(self.basis_matrix)


__all__ = ["SylvesterSubspace"]
