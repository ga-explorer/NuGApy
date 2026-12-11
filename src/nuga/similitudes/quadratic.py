"""Port of ``QuadraticSimilitudeBase`` and ``QuadraticSimilitude<TSpace, TSubspace, TBivector, TSimilitude>``.

A similitude is the scaled versor ``s · H(n_0) H(n_1) … H(n_{k-1})`` with the metric reflections
``H(n) x = x − 2 ⟨x, n⟩_M / ⟨n, n⟩_M · n``. The normals are rescaled by powers of two, their co-normals
``M n`` are cached, and every application uses the compensated kernels of ``SimilitudeAccuracy``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ..kernels import accuracy as A
from ..kernels import utils as U
from .grassmann import GrassmannSimilitude

if TYPE_CHECKING:  # pragma: no cover
    from ..spaces.quadratic import QuadraticSpace


def validate_and_weight_normals(space: "QuadraticSpace", normals: np.ndarray):
    """``(unit normals, co-normals, compensated norms²)``; raises for zero or null normals."""
    dim = space.dimensions
    if normals.shape[0] != dim:
        raise ValueError(f"Normal vectors matrix has {normals.shape[0]} rows but the space has {dim} dimensions.")
    k = normals.shape[1]
    if not np.all(np.isfinite(normals)):
        bad = int(np.argmax(~np.isfinite(normals).all(axis=0)))
        raise RuntimeError(f"Normal vector at index {bad} contains NaN/Infinity.")
    unit = np.empty_like(normals)
    for r in range(k):
        col = normals[:, r]
        m = float(np.max(np.abs(col))) if dim else 0.0
        if not m > 0.0:
            raise RuntimeError(f"Normal vector at index {r} is zero. Reflections along zero vectors are undefined.")
        e = math.frexp(m)[1] - 1
        unit[:, r] = np.ldexp(col, -e)
    co = unit if (k == 0 or space.is_euclidean) else np.array(space.get_metric_weighted_column_vectors(unit), dtype=np.float64)
    norms_sq = np.empty(k)
    mu = space.metric_entry_scale
    zero = space.tolerances.zero
    for r in range(k):
        u = unit[:, r]
        ns = A.compensated_dot(u, co[:, r])
        en = U.safe_norm(u)
        if not math.isfinite(ns) or not (abs(ns) / en / en > zero * mu):
            raise RuntimeError(
                f"Normal vector at index {r} is null/light-like or zero. Reflections along null vectors are undefined."
            )
        norms_sq[r] = ns
    return unit, co, norms_sq


class QuadraticSimilitude(GrassmannSimilitude):
    """A similitude (scaled product of metric reflections) of a quadratic space."""

    def __init__(self, space: "QuadraticSpace", normal_vectors, scaling_factor: float = 1.0) -> None:
        if space is None:
            raise ValueError("space")
        if not math.isfinite(scaling_factor):
            raise ValueError("Scaling factor must be finite.")
        n = space.dimensions
        m = np.array(normal_vectors, dtype=np.float64)
        # Only a shapeless empty input (e.g. []) means "no reflections"; an empty 2-D matrix keeps its row count, so
        # an (n+1) x 0 matrix is rejected by the row check below, as in C# ValidateAndWeightNormals.
        if m.size == 0 and m.ndim != 2:
            m = np.zeros((n, 0))
        if m.ndim == 1:
            m = m.reshape(-1, 1)
        unit, co, norms_sq = validate_and_weight_normals(space, m)
        m.setflags(write=False)
        self._space = space
        self._normals = m
        self._scale = float(scaling_factor)
        self._unit = unit
        self._conormals = co
        self._norms_sq = norms_sq

    def _check_same(self, obj, message: str) -> None:
        if not self._space.is_same_metric(obj.base_space):
            raise ValueError(message)

    # ------------------------------------------------------------- predicates

    def count_negative_norm_reflections(self) -> int:
        return int(np.sum(self._norms_sq < 0.0))

    def is_in_identity_component(self) -> bool:
        return self.count % 2 == 0 and self.count_negative_norm_reflections() % 2 == 0

    def is_rotation(self) -> bool:
        return abs(self._scale - 1.0) <= self.tolerances.zero and self.is_scaled_rotation()

    def has_bivector_logarithm(self) -> bool:
        if not self.is_scaled_rotation():
            return False
        if self._space.is_positive_definite or self._space.is_negative_definite:
            # A13: a definite rotor also has to lie in the identity component and be a
            # proper rotation: exp(image) == component(det > 0) for definite metrics.
            return self.is_in_identity_component() and float(np.linalg.det(self.get_isometry_matrix())) > 0.0
        rotor = self.get_isometry_matrix()
        try:
            log = self.get_logarithm_matrix()
            back = self._space.exp_of_isometry_generator_core(log)
            scale = max(1.0, float(np.linalg.norm(rotor)))
            return float(np.linalg.norm(back - rotor)) <= self.tolerances.geometric * scale
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            return False

    # ---------------------------------------------------------------- logarithm

    def get_logarithm_matrix(self) -> np.ndarray:
        if not self.is_scaled_rotation():
            raise RuntimeError(
                "A real bivector logarithm needs a positive scaling factor and a transformation in the identity component."
            )
        return self._space.bivector_isometry_generator_matrix_from_rotor_matrix(self.get_isometry_matrix())

    def get_logarithm_bivector(self):
        return self._space.bivector_from_isometry_generator_matrix(self.get_logarithm_matrix())

    # ------------------------------------------------------------- hyperplanes

    def normalize_reflections(self):
        return self._space.similitude(self._unit / np.sqrt(np.abs(self._norms_sq)), self._scale)

    def reflect_in_hyperplane(self, normal):
        nv = U.as_vector(normal)
        if nv.shape[0] != self.space_dimensions:
            raise ValueError("Normal vector dimension must match the space dimension.")
        refl = self._space.similitude(nv.reshape(-1, 1), 1.0)
        return self._space.similitude(refl._map_columns(self._normals, 1.0), self._scale)

    def reflect_in_subspace(self, subspace):
        self._check_same(subspace, "Subspace must belong to the same metric space.")
        k = subspace.subspace_dimensions
        if k == 0 or k == self.space_dimensions:
            return self._space.similitude(self._normals, self._scale)
        if subspace.is_null():
            raise RuntimeError("Reflection in a null (degenerate) subspace is not an isometry.")
        return self._space.similitude(subspace.reflect_column_vectors(self._normals), self._scale)

    # ------------------------------------------------------------ object maps

    def map_subspace(self, subspace):
        self._check_same(subspace, "Subspace must belong to the same metric space.")
        return super().map_subspace(subspace)

    def map_bivector(self, bivector):
        self._check_same(bivector, "Bivector must belong to the same metric space.")
        c = A.map_bivector(bivector.coefficients_matrix, self._unit, self._conormals, self._norms_sq, self._scale)
        return self._space.bivector_from_coefficients_matrix(c)

    def is_invariant_subspace(self, subspace) -> bool:
        self._check_same(subspace, "Subspace must belong to the same metric space.")
        return super().is_invariant_subspace(subspace)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={self.space_dimensions}, reflections={self.count}, scale={self._scale:g})"


__all__ = ["QuadraticSimilitude", "validate_and_weight_normals"]
