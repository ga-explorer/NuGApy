"""Exact coordinate converter between the Witt, canonical (metric) and Sylvester
representations of one non-degenerate quadratic space of signature (p, q).

Port of ``Converters/WittMetricConverter.cs``.

Layouts (r = min(p, q) null pairs, t = |p - q| tail entries, ts = r + t):

* Witt coordinates: ``(e0, f0, e1, f1, ..., u0, ..., u_{t-1})``
* Metric coordinates: ``(s0 .. s_{r-1}, u0 .. u_{t-1}, tau0 .. tau_{r-1})``
* Sylvester coordinates coincide with Witt coordinates (identity bridge).

All conversions use the closed-form Hadamard formulas of the C# class (the same
rounded 1/sqrt(2) constant both ways, the same order of operations), so the
results agree with C# bit for bit up to numpy's own rounding of the same
expressions. Vectors convert as ``v -> S v``; operators, Gram matrices and
bivector coefficient matrices convert as ``X -> S X S^T``; similitudes convert
their reflection normals and keep the scale factor.
"""

from __future__ import annotations

import math

import numpy as np

from ..spaces.witt import WittQuadraticSpace

from ..kernels.utils import INV_SQRT2   # A28: single kernel constant


class WittMetricConverter:
    # ------------------------------------------------------------------ factories
    @classmethod
    def euclidean(cls, dimensions: int, tolerances=None) -> "WittMetricConverter":
        return cls(dimensions, 0, tolerances)

    @classmethod
    def anti_euclidean(cls, dimensions: int, tolerances=None) -> "WittMetricConverter":
        return cls(0, dimensions, tolerances)

    @classmethod
    def minkowski(cls, dimensions: int, tolerances=None) -> "WittMetricConverter":
        if dimensions < 2:
            raise ValueError("Minkowski space requires at least two dimensions.")
        return cls(dimensions - 1, 1, tolerances)

    @classmethod
    def witt(cls, positive_dimensions: int, negative_dimensions: int, tolerances=None) -> "WittMetricConverter":
        return cls(positive_dimensions, negative_dimensions, tolerances)

    # ---------------------------------------------------------------- construction
    def __init__(self, positive_dimensions: int, negative_dimensions: int, tolerances=None) -> None:
        p, q = int(positive_dimensions), int(negative_dimensions)
        if p < 0 or q < 0 or p + q < 1:
            raise ValueError("Invalid signature.")
        if isinstance(tolerances, (int, float)):
            from ..tolerances import NumericalLinearAlgebraTolerances

            tolerances = NumericalLinearAlgebraTolerances.from_dimensions(p + q, float(tolerances))
        elif tolerances is not None:
            tolerances = tolerances.set_dimensions(p + q)
        self.base_witt_space = WittQuadraticSpace.witt(p, q, tolerances)
        self.base_metric_space = self.base_witt_space.to_canonical_space()
        self.base_quadratic_space = self.base_witt_space.to_sylvester_space()
        self._p, self._q = p, q
        self._r = min(p, q)
        self._t = abs(p - q)
        self._ts = self._r + self._t
        self._n = p + q

    @property
    def dimensions(self) -> int:
        return self._n

    @property
    def positive_dimensions(self) -> int:
        return self._p

    @property
    def negative_dimensions(self) -> int:
        return self._q

    # ------------------------------------------------------------ row transforms
    def _check_vector(self, v) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        if v.ndim != 1 or v.shape[0] != self._n:
            raise ValueError(f"Vector dimension ({v.shape[0] if v.ndim else 0}) must match space dimension ({self._n}).")
        return v

    def _check_rows(self, m) -> np.ndarray:
        m = np.asarray(m, dtype=float)
        if m.ndim != 2 or m.shape[0] != self._n:
            raise ValueError(f"Column-vector matrix must have {self._n} rows.")
        return m

    def _check_square(self, m) -> np.ndarray:
        m = np.asarray(m, dtype=float)
        if m.shape != (self._n, self._n):
            raise ValueError(f"Matrix must be square ({self._n}x{self._n}).")
        return m

    def _w2m_rows(self, x: np.ndarray) -> np.ndarray:
        # x: (n, k); returns S x
        r, t, ts = self._r, self._t, self._ts
        out = np.empty_like(x, dtype=float)
        a, b = x[0 : 2 * r : 2], x[1 : 2 * r : 2]
        out[:r] = (a + b) * INV_SQRT2
        out[ts : ts + r] = (a - b) * INV_SQRT2
        out[r : r + t] = x[2 * r : 2 * r + t]
        return out

    def _m2w_rows(self, x: np.ndarray) -> np.ndarray:
        # x: (n, k); returns S^T x
        r, t, ts = self._r, self._t, self._ts
        out = np.empty_like(x, dtype=float)
        s, tau = x[:r], x[ts : ts + r]
        out[0 : 2 * r : 2] = (s + tau) * INV_SQRT2
        out[1 : 2 * r : 2] = (s - tau) * INV_SQRT2
        out[2 * r : 2 * r + t] = x[r : r + t]
        return out

    # -------------------------------------------------------------------- vectors
    def witt_to_metric_vector(self, vector) -> np.ndarray:
        return self._w2m_rows(self._check_vector(vector))

    def metric_to_witt_vector(self, vector) -> np.ndarray:
        return self._m2w_rows(self._check_vector(vector))

    def witt_to_quadratic_vector(self, vector) -> np.ndarray:
        return np.array(vector, dtype=float)

    def quadratic_to_witt_vector(self, vector) -> np.ndarray:
        return np.array(vector, dtype=float)

    def metric_to_quadratic_vector(self, vector) -> np.ndarray:
        return self.metric_to_witt_vector(vector)

    def quadratic_to_metric_vector(self, vector) -> np.ndarray:
        return self.witt_to_metric_vector(vector)

    # ------------------------------------------------------------- column vectors
    def witt_to_metric_column_vectors(self, column_vectors) -> np.ndarray:
        return self._w2m_rows(self._check_rows(column_vectors))

    def metric_to_witt_column_vectors(self, column_vectors) -> np.ndarray:
        return self._m2w_rows(self._check_rows(column_vectors))

    def witt_to_quadratic_column_vectors(self, column_vectors) -> np.ndarray:
        return np.array(column_vectors, dtype=float)

    def quadratic_to_witt_column_vectors(self, column_vectors) -> np.ndarray:
        return np.array(column_vectors, dtype=float)

    def metric_to_quadratic_column_vectors(self, column_vectors) -> np.ndarray:
        return self.metric_to_witt_column_vectors(column_vectors)

    def quadratic_to_metric_column_vectors(self, column_vectors) -> np.ndarray:
        return self.witt_to_metric_column_vectors(column_vectors)

    # ------------------------------------------------------- two-sided matrices
    def witt_to_metric_matrix(self, matrix) -> np.ndarray:
        """X_m = S X_w S^T (rows first, then columns, as in C#)."""
        m = self._check_square(matrix)
        if self._r == 0:
            return np.array(m)
        temp = self._w2m_rows(m)
        return self._w2m_rows(temp.T).T.copy()

    def metric_to_witt_matrix(self, matrix) -> np.ndarray:
        m = self._check_square(matrix)
        if self._r == 0:
            return np.array(m)
        temp = self._m2w_rows(m)
        return self._m2w_rows(temp.T).T.copy()

    def witt_to_quadratic_matrix(self, matrix) -> np.ndarray:
        return np.array(matrix, dtype=float)

    def quadratic_to_witt_matrix(self, matrix) -> np.ndarray:
        return np.array(matrix, dtype=float)

    def metric_to_quadratic_matrix(self, matrix) -> np.ndarray:
        return self.metric_to_witt_matrix(matrix)

    def quadratic_to_metric_matrix(self, matrix) -> np.ndarray:
        return self.witt_to_metric_matrix(matrix)

    # ----------------------------------------------- bivector coefficient matrices
    def witt_to_metric_bivector_coefficients(self, coefficients) -> np.ndarray:
        """C_m = S C_w S^T using the C# 2x2 block formulas (0.5 * four-term sums)."""
        cw = self._check_square(coefficients)
        r, t, ts = self._r, self._t, self._ts
        cm = np.zeros((self._n, self._n))
        e, f = slice(0, 2 * r, 2), slice(1, 2 * r, 2)
        tw, tm = slice(2 * r, 2 * r + t), slice(r, r + t)
        sp, tl = slice(0, r), slice(ts, ts + r)
        c00, c01, c10, c11 = cw[e, e], cw[e, f], cw[f, e], cw[f, f]
        cm[sp, sp] = 0.5 * (c00 + c01 + c10 + c11)
        cm[sp, tl] = 0.5 * (c00 - c01 + c10 - c11)
        cm[tl, sp] = 0.5 * (c00 + c01 - c10 - c11)
        cm[tl, tl] = 0.5 * (c00 - c01 - c10 + c11)
        c0, c1 = cw[e, tw], cw[f, tw]
        cm[sp, tm] = (c0 + c1) * INV_SQRT2
        cm[tl, tm] = (c0 - c1) * INV_SQRT2
        c0, c1 = cw[tw, e], cw[tw, f]
        cm[tm, sp] = (c0 + c1) * INV_SQRT2
        cm[tm, tl] = (c0 - c1) * INV_SQRT2
        cm[tm, tm] = cw[tw, tw]
        return cm

    def metric_to_witt_bivector_coefficients(self, coefficients) -> np.ndarray:
        """C_w = S^T C_m S using the C# 2x2 block formulas."""
        cm = self._check_square(coefficients)
        r, t, ts = self._r, self._t, self._ts
        cw = np.zeros((self._n, self._n))
        e, f = slice(0, 2 * r, 2), slice(1, 2 * r, 2)
        tw, tm = slice(2 * r, 2 * r + t), slice(r, r + t)
        sp, tl = slice(0, r), slice(ts, ts + r)
        s_s, s_t, t_s, t_t = cm[sp, sp], cm[sp, tl], cm[tl, sp], cm[tl, tl]
        cw[e, e] = 0.5 * (s_s + s_t + t_s + t_t)
        cw[e, f] = 0.5 * (s_s - s_t + t_s - t_t)
        cw[f, e] = 0.5 * (s_s + s_t - t_s - t_t)
        cw[f, f] = 0.5 * (s_s - s_t - t_s + t_t)
        c0, c1 = cm[sp, tm], cm[tl, tm]
        cw[e, tw] = (c0 + c1) * INV_SQRT2
        cw[f, tw] = (c0 - c1) * INV_SQRT2
        c0, c1 = cm[tm, sp], cm[tm, tl]
        cw[tw, e] = (c0 + c1) * INV_SQRT2
        cw[tw, f] = (c0 - c1) * INV_SQRT2
        cw[tw, tw] = cm[tm, tm]
        return cw

    # ----------------------------------------------------------------- objects
    def witt_to_metric_subspace(self, subspace):
        if subspace.base_space is not self.base_witt_space:
            raise ValueError("Subspace does not belong to the base Witt space.")
        return self.base_metric_space.subspace(
            self.witt_to_metric_column_vectors(subspace.basis_matrix), subspace.weight, True
        )

    def metric_to_witt_subspace(self, subspace):
        if subspace.base_space is not self.base_metric_space:
            raise ValueError("Subspace does not belong to the base metric space.")
        return self.base_witt_space.subspace(
            self.metric_to_witt_column_vectors(subspace.basis_matrix), subspace.weight, True
        )

    def witt_to_metric_bivector(self, bivector):
        if bivector.base_space is not self.base_witt_space:
            raise ValueError("Bivector does not belong to the base Witt space.")
        return self.base_metric_space.bivector_from_coefficients_matrix(
            self.witt_to_metric_bivector_coefficients(bivector.coefficients_matrix)
        )

    def metric_to_witt_bivector(self, bivector):
        if bivector.base_space is not self.base_metric_space:
            raise ValueError("Bivector does not belong to the base metric space.")
        return self.base_witt_space.bivector_from_coefficients_matrix(
            self.metric_to_witt_bivector_coefficients(bivector.coefficients_matrix)
        )

    def witt_to_quadratic_bivector(self, bivector):
        return self.base_quadratic_space.bivector_from_coefficients_matrix(bivector.coefficients_matrix)

    def quadratic_to_witt_bivector(self, bivector):
        return self.base_witt_space.bivector_from_coefficients_matrix(bivector.coefficients_matrix)

    def witt_to_metric_similitude(self, similitude):
        if similitude.base_space is not self.base_witt_space:
            raise ValueError("Similitude does not belong to the base Witt space.")
        return self.base_metric_space.similitude(
            self.witt_to_metric_column_vectors(similitude.reflection_vectors_matrix), similitude.scaling_factor
        )

    def metric_to_witt_similitude(self, similitude):
        if similitude.base_space is not self.base_metric_space:
            raise ValueError("Similitude does not belong to the base metric space.")
        return self.base_witt_space.similitude(
            self.metric_to_witt_column_vectors(similitude.reflection_vectors_matrix), similitude.scaling_factor
        )
