"""Blade factories shared by every space class (C# ``QuadraticSpace<…>`` / ``GrassmannSpace`` members).

The algorithms are identical in the C# Grassmann and generic quadratic-space classes, so they live
here once. A host class provides ``dimensions``, ``tolerances``, ``scalar``, ``pseudoscalar``,
``basis_column_vectors`` and ``_create_subspace(basis, weight, assume_orthonormal)``.
"""

from __future__ import annotations

import itertools
import math
from typing import Iterable, Mapping

import numpy as np

from ..kernels import linalg as la
from ..kernels import utils as U


class BladeFactoryMixin:
    __slots__ = ()

    def subspace(self, basis, weight: float = 1.0, assume_orthonormal: bool = False) -> "GrassmannSubspace":
        if isinstance(basis, Mapping):
            return self.subspace_from_blade_terms(basis)
        if hasattr(basis, "basis_matrix") and hasattr(basis, "weight"):
            # Subspace(GrassmannSubspace): same basis and weight, taken as orthonormal
            return self._create_subspace(np.array(basis.basis_matrix, copy=True), basis.weight, True)
        if not isinstance(basis, np.ndarray) and isinstance(basis, (list, tuple)) and basis and np.ndim(basis[0]) == 1:
            basis = np.column_stack([U.as_vector(v) for v in basis])
        return self._create_subspace(basis, weight, assume_orthonormal)

    def subspace_from_rows(self, rows, weight: float = 1.0, assume_orthonormal: bool = False) -> "GrassmannSubspace":
        return self.subspace(np.asarray(rows, dtype=float).T, weight, assume_orthonormal)

    def subspace_from_columns(self, cols, weight: float = 1.0, assume_orthonormal: bool = False) -> "GrassmannSubspace":
        return self.subspace(np.asarray(cols, dtype=float), weight, assume_orthonormal)

    def subspace_from_blade_terms(self, blade_terms: Mapping) -> "GrassmannSubspace":
        """A blade from its outer-product coordinates ``{index tuple: coefficient}``.

        Index tuples are sorted ascending (the C# ``IndexSet``). The terms must all have
        the same grade and describe a simple blade.
        """
        n = self.dimensions
        tol = self.tolerances.zero
        terms: dict[tuple[int, ...], float] = {}
        k = -1
        for key, value in blade_terms.items():
            idx = tuple(sorted(int(i) for i in (key if isinstance(key, Iterable) else (key,))))
            if abs(value) <= tol:
                continue
            if idx and idx[-1] >= n:
                raise ValueError(f"IndexSet {idx} contains indices outside the valid range [0, {n - 1}].")
            grade = len(idx)
            if k < 0:
                k = grade
            elif grade != k:
                raise ValueError(f"Mixed-grade multivectors are not supported. Expected grade {k}, found grade {grade}.")
            terms[idx] = terms.get(idx, 0.0) + float(value)
        if not terms:
            return self.scalar_zero()
        if k == 0:
            return self.scalar(sum(terms.values()))
        pivot_key = max(terms, key=lambda kk: abs(terms[kk]))
        p_s = terms[pivot_key]
        if abs(p_s) <= tol:
            return self.scalar_zero()
        if k == 1:
            v = np.zeros(n)
            for idx, c in terms.items():
                v[idx[0]] = c
            return self.vector(v)
        if k == n:
            return self.pseudoscalar(p_s)
        s_arr = list(pivot_key)
        s_set = set(s_arr)
        basis = np.zeros((n, k))
        for c in range(k):
            basis[s_arr[c], c] = 1.0
        for r in range(n):
            if r in s_set:
                continue
            for c in range(k):
                s_c = s_arr[c]
                t_key = tuple(sorted((s_set - {s_c}) | {r}))
                j = sum(1 for i in range(k) if i != c and s_arr[i] < r)
                sign = 1.0 if ((c - j) & 1) == 0 else -1.0
                basis[r, c] = sign * terms.get(t_key, 0.0) / p_s
        return self.subspace(basis, p_s, assume_orthonormal=False)

    def vector(self, *args, weight: float = 1.0) -> "GrassmannSubspace":
        """``vector(v)`` / ``vector(v, weight)`` with an n-vector (C# ``Vector(RealVector, double weight)``), or
        ``vector(x0, x1, ...)`` padded with zeros (C# ``Vector(params double[])``)."""
        if len(args) == 2 and np.ndim(args[0]) == 1 and np.ndim(args[1]) == 0:
            args, weight = (args[0],), float(args[1])
        if len(args) == 1 and np.ndim(args[0]) == 1:
            v = U.as_vector(args[0])
            if v.shape[0] != self.dimensions:
                if v.shape[0] > self.dimensions:
                    raise RuntimeError(f"Vector dimension ({v.shape[0]}) cannot exceed space dimension ({self.dimensions}).")
                v = np.concatenate([v, np.zeros(self.dimensions - v.shape[0])])
        else:
            vals = [float(x) for x in args]
            if len(vals) > self.dimensions:
                raise RuntimeError(f"Vector dimension ({len(vals)}) cannot exceed space dimension ({self.dimensions}).")
            v = np.zeros(self.dimensions)
            v[: len(vals)] = vals
        norm = float(np.linalg.norm(v))
        if norm <= self.tolerances.zero:
            return self.vector_zero()
        return self.subspace((v / norm).reshape(-1, 1), weight * norm, assume_orthonormal=True)

    def vector_zero(self) -> "GrassmannSubspace":
        return self.subspace(np.zeros((self.dimensions, 0)), 0.0, True)

    def basis_subspace(self, *indices: int, weight: float = 1.0) -> "GrassmannSubspace":
        return self.subspace(self.basis_column_vectors(*indices), weight, True)

    def basis_subspaces(self, grade: int | None = None):
        if grade is None:
            for g in range(self.dimensions + 1):
                yield from self.basis_subspaces(g)
            return
        n = self.dimensions
        if grade < 0 or grade > n:
            return
        if grade == 0:
            yield self.scalar()
        elif grade == 1:
            for i in range(n):
                yield self.basis_subspace(i)
        elif grade == n:
            yield self.pseudoscalar()
        else:
            for idx in itertools.combinations(range(n), grade):
                yield self.basis_subspace(*idx)

    def bivector_subspace(self, v1, v2, weight: float = 1.0) -> "GrassmannSubspace":
        return self.subspace(np.column_stack([U.as_vector(v1), U.as_vector(v2)]), weight)

    def bivector_subspace_2d(self, xy: float) -> "GrassmannSubspace":
        if self.dimensions != 2:
            raise RuntimeError("space must be 2-dimensional")
        return self.pseudoscalar(xy)

    def bivector_subspace_3d(self, xy: float, xz: float, yz: float) -> "GrassmannSubspace":
        if self.dimensions != 3:
            raise RuntimeError("space must be 3-dimensional")
        return self.hyperplane_from_normal(np.array([yz, -xz, xy]))

    def trivector_3d(self, scalar123: float) -> "GrassmannSubspace":
        if self.dimensions != 3:
            raise RuntimeError("space must be 3-dimensional")
        return self.pseudoscalar(scalar123)

    def bivector_subspace_from_matrix(self, bivector_matrix) -> "GrassmannSubspace":
        n = self.dimensions
        b = U.as_matrix(bivector_matrix, n, n)
        if n < 2:
            raise RuntimeError("A bivector requires at least two dimensions.")
        if not U.is_near_skew_symmetric(b, self.tolerances.zero):
            raise ValueError("Bivector matrix must be skew-symmetric.")
        upper = np.abs(np.triu(b, 1))
        r, c = np.unravel_index(int(np.argmax(upper.T)), upper.shape)[::-1]
        # argmax over the transpose gives column-major scan order like the C# loop
        max_val = float(upper[r, c]) if upper.size else 0.0
        if max_val <= self.tolerances.zero:
            return self.basis_subspace(0, 1, weight=0.0)
        first = b[:, r].copy()
        second = b[:, c].copy()
        first /= math.sqrt(U.dot(first, first))
        for _ in range(2):
            second -= U.dot(first, second) * first
        norm_v = math.sqrt(U.dot(second, second))
        if not norm_v > 0.0:
            raise ValueError("Bivector matrix is numerically degenerate.")
        second /= norm_v
        weight = U.dot(first, b @ second)
        residual = b - weight * (np.outer(first, second) - np.outer(second, first))
        if not (np.linalg.norm(residual) <= max(self.tolerances.geometric, 64.0 * U.MACHINE_EPSILON * n) * np.linalg.norm(b)):
            raise ValueError("Bivector matrix is not simple (not a 2-blade); it cannot be represented by a subspace.")
        return self.subspace(np.column_stack([first, second]), weight, assume_orthonormal=True)

    def hyperplane_from_normal(self, normal, weight: float = 1.0) -> "GrassmannSubspace":
        n = self.dimensions
        normal = U.as_vector(normal, n)
        mag = float(np.linalg.norm(normal))
        if mag < self.tolerances.zero:
            return self.subspace(np.eye(n)[:, : n - 1], 0.0, True)
        final_weight = weight * mag
        u = normal / mag
        sign = 1.0 if u[n - 1] >= 0.0 else -1.0
        v = u.copy()
        v[n - 1] += sign
        vsq = float(np.dot(v, v))
        h = np.eye(n) - (2.0 / vsq) * np.outer(v, v)
        basis = h[:, : n - 1].copy()
        if n > 1:
            basis[:, 0] *= sign
        return self.subspace(basis, final_weight, assume_orthonormal=True)

    def scalar_zero(self) -> "GrassmannSubspace":
        return self.scalar(0.0)

    def hyperplane_from_euclidean_normal(self, normal, weight: float = 1.0):
        return self.hyperplane_from_normal(normal, weight)


def _spectral():
    from . import grassmann

    return grassmann


class EigenspaceMixin:
    """Schur-based eigenspace drivers (identical in the C# Grassmann and generic spaces)."""

    __slots__ = ()

    def _add_or_merge(self, result: dict, key: complex, basis: np.ndarray) -> None:
        if key in result:
            result[key] = self.subspace(np.hstack([result[key].basis_matrix, basis]), 1.0, assume_orthonormal=False)
        else:
            result[key] = self.subspace(basis, 1.0, assume_orthonormal=True)

    def get_generalized_eigenspaces(self, linear_map) -> dict[complex, object]:
        a = U.as_matrix(linear_map)
        n = a.shape[0]
        if a.shape[1] != n:
            raise ValueError("Matrix must be square")
        result: dict = {}
        if n == 0:
            return result
        spec = _spectral().analyze_spectrum(a, self.tolerances)
        if spec.a_norm == 0.0:
            result[0j] = self.subspace(np.eye(n), 1.0, assume_orthonormal=True)
            return result
        for cl in range(spec.cluster_count):
            cluster = _spectral().summarize_cluster(spec, cl)
            basis = None
            if spec.is_block_diagonal:
                basis = _spectral().schur_columns(spec, cluster)
            elif cluster.reorderable:
                lead = _spectral().try_leading_invariant_subspace(spec, cluster)
                if lead is not None:
                    basis = lead[0]
            if basis is None:
                basis = _spectral().generalized_eigenspace_basis(spec.a, cluster.re, cluster.im, cluster.multiplicity)
            self._add_or_merge(result, complex(cluster.re, cluster.im), basis)
        return result

    def _standard_eigenspace_basis(self, spec, cluster, scale: float) -> np.ndarray:
        n = spec.a.shape[0]
        is_real = cluster.im == 0.0
        if spec.is_block_diagonal:
            return _spectral().schur_columns(spec, cluster)
        if cluster.reorderable:
            lead = _spectral().try_leading_invariant_subspace(spec, cluster)
            if lead is not None:
                basis, t11 = lead
                m = cluster.multiplicity
                shifted = t11 - cluster.re * np.eye(m)
                p = shifted if is_real else shifted @ shifted + (cluster.im**2) * np.eye(m)
                threshold = 10.0 * self.tolerances.rank * (scale if is_real else scale * scale)
                return basis @ _spectral().small_null_space_basis(p, threshold)
        full = spec.a - cluster.re * np.eye(n)
        q = full if is_real else full @ full + (cluster.im**2) * np.eye(n)
        return la.null_space_basis(q, self.tolerances.rank)

    def get_standard_eigenspaces(self, linear_map) -> dict[complex, object]:
        a = U.as_matrix(linear_map)
        n = a.shape[0]
        if a.shape[1] != n:
            raise ValueError("Matrix must be square.")
        results: dict = {}
        if n == 0:
            return results
        spec = _spectral().analyze_spectrum(a, self.tolerances)
        if spec.a_norm == 0.0:
            results[0j] = self.subspace(np.eye(n), 1.0, assume_orthonormal=True)
            return results
        scale = max(1.0, spec.t_scale)
        for cl in range(spec.cluster_count):
            cluster = _spectral().summarize_cluster(spec, cl)
            basis = self._standard_eigenspace_basis(spec, cluster, scale)
            single = _spectral().cluster_spread(spec, cluster) <= 1e-3 * scale
            if single and basis.shape[1] > 0 and _spectral().invariance_residual(spec.a, basis) <= self.tolerances.geometric:
                self._add_or_merge(results, complex(cluster.re, cluster.im), basis)
                continue
            for s in cluster.entries:
                e = spec.entries[s]
                member = _spectral().SpectralCluster(e.size, e.re, e.im, False, [s])
                mb = self._standard_eigenspace_basis(spec, member, scale)
                if mb.shape[1] > 0:
                    self._add_or_merge(results, complex(e.re, e.im), mb)
        return results
