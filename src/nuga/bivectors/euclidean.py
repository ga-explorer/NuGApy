"""Port of ``EuclideanBivector``: a bivector of a Euclidean quadratic space (L = C)."""

from __future__ import annotations

import math

import numpy as np

from ..kernels import linalg as la
from ..kernels import utils as U
from .grassmann import pfaffian as _pfaffian
from .quadratic import QuadraticBivector


class SchurReduction:
    """Python stand-in for ``SparseSkewSymmetricMatrixSchurReduction.Result``: ``C = Q·T·Qᵀ`` with an
    orthogonal ``Q`` whose leading column pairs span the canonical planes (``rates`` = ω_k) and whose
    trailing columns span the kernel. Only the members the C# validations use are provided."""

    __slots__ = ("q", "rates")

    def __init__(self, planes, n: int) -> None:
        cols = [c for u1, u2, _ in planes for c in (u1, u2)]
        q = np.column_stack(cols) if cols else np.zeros((n, 0))
        if q.shape[1] < n:
            # orthonormal completion of the plane frame (kernel of C)
            u, _, _ = np.linalg.svd(np.eye(n) - q @ q.T)
            q = np.hstack([q, u[:, : n - q.shape[1]]])
        self.q = q
        self.rates = [w for _, _, w in planes]

    def apply_forward_to_vector(self, v) -> np.ndarray:
        """Schur coordinates ``Qᵀv``."""
        return self.q.T @ U.as_vector(v)

    def apply_inverse_to_vector(self, x) -> np.ndarray:
        """World coordinates ``Q·x``."""
        return self.q @ U.as_vector(x)


class EuclideanBivector(QuadraticBivector):
    def _invalidate_caches(self) -> None:
        super()._invalidate_caches()
        self._planes = None
        self._schur = None

    def get_schur_reduction(self) -> SchurReduction:
        """Cached real Schur reduction (C# ``GetSchurReduction``)."""
        if getattr(self, "_schur", None) is None:
            self._schur = SchurReduction(self.canonical_plane_list, self.dimensions)
        return self._schur

    @property
    def canonical_plane_list(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Canonical (Schur) planes ``(u1, u2, ω)`` with ω > 0 (``SkewSymmetricPlanes.Decompose``)."""
        if self._planes is None:
            self._planes = la.skew_planes(self._c)
        return self._planes

    def _enumerate_canonical_planes(self) -> list:
        return [self._space.subspace(np.column_stack([u1, u2]), w, True) for u1, u2, w in self.canonical_plane_list]

    def pfaffian(self) -> tuple[int, float]:
        """Euclidean override: only an exactly-zero pivot column makes the Pfaffian zero."""
        if self.dimensions % 2 == 1:
            return 0, -math.inf
        return _pfaffian(self._c, 0.0)

    def is_simple_blade_deterministic(self, tolerance: float | None = None) -> bool:
        planes = self.canonical_plane_list
        if len(planes) <= 1:
            return True
        max_w = max(w for _, _, w in planes)
        thr = (self.tolerances.zero if tolerance is None else tolerance) * max_w
        return sum(1 for _, _, w in planes if w > thr) <= 1

    def get_commuting_subspaces(self) -> list:
        return self._enumerate_canonical_planes()

    def get_invariant_subspaces(self) -> list:
        return self._enumerate_canonical_planes()

    def decompose_to_blades(self) -> list:
        return self._enumerate_canonical_planes()

    def apply_exponential_closed_form(self, t: float, vector) -> np.ndarray:
        v = U.as_vector(vector)
        if v.shape[0] != self.dimensions:
            raise ValueError("Vector dimensions must match the space dimensions.")
        planes = [(u1, u2, t * w) for u1, u2, w in self.canonical_plane_list]
        return la.exp_matrix_from_skew_planes(planes, self.dimensions) @ v


__all__ = ["EuclideanBivector", "SchurReduction"]
