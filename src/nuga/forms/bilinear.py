"""Bilinear forms ``b(x, y) = xᵀ B y`` on a quadratic space."""

from __future__ import annotations

from functools import cached_property

import numpy as np
import scipy.linalg as sla

from ..kernels import utils as U
from ..outermorphisms import OperatorOutermorphism, OuterDerivation, Outermorphism
from ..outermorphisms.outermorphism import _orthonormal_coordinates, _require_same_metric


class BilinearForm:
    """A number ``b(x, y) = xᵀ B y`` for two vectors, linear in both, such as an inertia, a stiffness, a weight or a power.

    A form belongs to a space, but its values do not depend on the metric. So it works in every space, including the degenerate ones of
    PGA. The metric matters only for the conversions to operators and bivectors, and for the principal axes.
    """

    def __init__(self, space, matrix) -> None:
        b = np.array(U.as_matrix(matrix), dtype=np.float64)
        if b.shape != (space.dimensions,) * 2 or not np.all(np.isfinite(b)):
            raise ValueError("Expected a finite square matrix of the dimension of the space.")
        b.setflags(write=False)
        self._space, self._matrix = space, b

    # ------------------------------------------------------------------------------------------------------ factories

    @staticmethod
    def from_matrix(space, matrix) -> "BilinearForm":
        """The form ``xᵀ B y``. The numbers of B are ``b(e_i, e_j)``."""
        return BilinearForm(space, matrix)

    @staticmethod
    def from_metric(space) -> "BilinearForm":
        """The inner product of the space."""
        return BilinearForm(space, space.metric_matrix)

    @staticmethod
    def from_operator(f: OperatorOutermorphism) -> "BilinearForm":
        """The form ``⟨x, f(y)⟩``. It is symmetric if f is self-adjoint."""
        return BilinearForm(f.space, np.asarray(f.space.metric_matrix) @ f.matrix)

    @staticmethod
    def from_bivector(bivector) -> "BilinearForm":
        """The skew form ``⟨x, B·y⟩`` of a bivector B."""
        return BilinearForm.from_operator(OuterDerivation.from_bivector(bivector).to_outermorphism())

    # ----------------------------------------------------------------------------------------------- numbers and values

    @property
    def space(self):
        return self._space

    @property
    def matrix(self) -> np.ndarray:
        """The matrix B. It is read-only."""
        return self._matrix

    def __call__(self, x, y) -> float:
        """``b(x, y)``."""
        n = self._space.dimensions
        return float(U.as_vector(x, n) @ self._matrix @ U.as_vector(y, n))

    def quadratic(self, x) -> float:
        """``b(x, x)``. Only the symmetric part contributes."""
        return self(x, x)

    def evaluate_many(self, x, y=None) -> np.ndarray:
        """The matrix of all ``b(x_i, y_j)`` for the columns of two matrices. Without ``y`` both are the same."""
        n = self._space.dimensions
        x = U.as_matrix(x, n)
        return x.T @ self._matrix @ (x if y is None else U.as_matrix(y, n))

    def evaluate_blades(self, x, y) -> float:
        """The extension to blades of the same grade: the determinant of the numbers ``b(x_i, y_j)`` for ``x_1 ∧ … ∧ x_k`` and
        ``y_1 ∧ … ∧ y_k``.

        It is 0 for different grades. For the metric it is ``x · ỹ`` with the reverse ỹ, so the value of two equal blades is the square
        of their volume."""
        _require_same_metric(self._space, x.base_space)
        _require_same_metric(self._space, y.base_space)
        if x.subspace_dimensions != y.subspace_dimensions:
            return 0.0
        value = x.weight * y.weight
        if x.subspace_dimensions > 0:
            value *= float(np.linalg.det(self.evaluate_many(x.basis_matrix, y.basis_matrix)))
        return value

    # ----------------------------------------------------------------------------------------------------- arithmetic

    def _check(self, other: "BilinearForm") -> "BilinearForm":
        _require_same_metric(self._space, other._space)
        return other

    def __add__(self, other):
        return BilinearForm(self._space, self._matrix + self._check(other)._matrix) if isinstance(other, BilinearForm) else NotImplemented

    def __sub__(self, other):
        return BilinearForm(self._space, self._matrix - self._check(other)._matrix) if isinstance(other, BilinearForm) else NotImplemented

    def __neg__(self):
        return BilinearForm(self._space, -self._matrix)

    def __mul__(self, factor):
        return BilinearForm(self._space, float(factor) * self._matrix) if np.isscalar(factor) else NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, divisor):
        return BilinearForm(self._space, self._matrix / float(divisor)) if np.isscalar(divisor) else NotImplemented

    def __repr__(self) -> str:
        return f"BilinearForm({type(self._space).__name__}({self._space.dimensions}))"

    # ----------------------------------------------------------------------------------------------- parts and properties

    def transpose(self) -> "BilinearForm":
        """The form ``b(y, x)``."""
        return BilinearForm(self._space, self._matrix.T)

    def symmetric_part(self) -> "BilinearForm":
        return BilinearForm(self._space, 0.5 * (self._matrix + self._matrix.T))

    def skew_part(self) -> "BilinearForm":
        return BilinearForm(self._space, 0.5 * (self._matrix - self._matrix.T))

    def _is_small(self, difference: np.ndarray) -> bool:
        return bool(np.linalg.norm(difference) <= self._space.tolerances.geometric * np.linalg.norm(self._matrix))

    def is_symmetric(self) -> bool:
        """True if ``b(x, y) = b(y, x)``."""
        return self._is_small(self._matrix - self._matrix.T)

    def is_skew(self) -> bool:
        """True if ``b(x, x) = 0``."""
        return self._is_small(self._matrix + self._matrix.T)

    @cached_property
    def _factors(self):
        """``(U, s, V, d)`` with ``D B D = U diag(s) Vᵀ``, where the diagonal D brings all rows and columns to the size 1."""
        d = _balance(self._matrix)
        u, s, vt = np.linalg.svd(self._matrix * d[:, None] * d)
        return u, s, vt.T, d

    @cached_property
    def rank(self) -> int:
        """The rank of the matrix B. It does not depend on the units of the coordinates."""
        s = self._factors[1]
        return int(np.sum(s > self._space.tolerances.rank * s[0]))

    @property
    def is_degenerate(self) -> bool:
        """True if there is a vector ``x ≠ 0`` with ``b(x, y) = 0`` for all y."""
        return self.rank < self._space.dimensions

    def radical(self):
        """The subspace of all x with ``b(y, x) = 0`` for all y, with weight 1. It is the scalar 1 if there is none.

        ``transpose().radical()`` is the one of the first argument. Both are equal for symmetric and skew forms."""
        _, _, v, d = self._factors
        if not self.is_degenerate:
            return self._space.scalar(1.0)
        return self._space.subspace(np.linalg.qr(d[:, None] * v[:, self.rank:])[0], 1.0, assume_orthonormal=True)

    def orthogonal_complement(self, subspace):
        """The subspace of all y with ``b(x, y) = 0`` for all x of a subspace, with weight 1."""
        _require_same_metric(self._space, subspace.base_space)
        rows = subspace.basis_matrix.T @ self._matrix
        return Outermorphism.from_matrix(self._space, np.vstack([rows, np.zeros((self._space.dimensions - len(rows), rows.shape[1]))])).kernel()

    @cached_property
    def signature(self) -> tuple[int, int, int]:
        """The numbers of positive, negative and zero squares of the symmetric part. They are the same in every basis."""
        s = 0.5 * (self._matrix + self._matrix.T)
        d = _balance(s)
        e = np.linalg.eigvalsh(s * d[:, None] * d)
        limit = self._space.tolerances.rank * float(np.max(np.abs(e)))
        p, q = int(np.sum(e > limit)), int(np.sum(e < -limit))
        return p, q, len(e) - p - q

    def is_positive_definite(self) -> bool:
        """True if ``b(x, x) > 0`` for all ``x ≠ 0``."""
        return self.signature[0] == self._space.dimensions

    def is_positive_semidefinite(self) -> bool:
        """True if ``b(x, x) ≥ 0`` for all x."""
        return self.signature[1] == 0

    def is_indefinite(self) -> bool:
        """True if ``b(x, x)`` takes both signs."""
        return self.signature[0] > 0 and self.signature[1] > 0

    # ----------------------------------------------------------------------------------------------------------- maps

    def pull_back(self, f: Outermorphism) -> "BilinearForm":
        """The form ``b(f(x), f(y))`` on the input space of a map f."""
        _require_same_metric(f.output_space, self._space)
        return BilinearForm(f.input_space, f.matrix.T @ self._matrix @ f.matrix)

    def compound_matrix(self, grade: int) -> np.ndarray:
        """The matrix of :meth:`evaluate_blades` for the basis blades of a grade, in the order of ascending bit masks."""
        return Outermorphism.from_matrix(self._space, self._matrix).compound_matrix(grade)

    def to_operator(self) -> OperatorOutermorphism:
        """The operator f with ``b(x, y) = ⟨x, f(y)⟩``. The metric must not be degenerate."""
        if self._space.is_degenerate:
            raise ValueError("The metric is degenerate, so the form belongs to no operator.")
        return Outermorphism.from_matrix(self._space, np.asarray(self._space.metric_matrix_inverse) @ self._matrix)

    def to_bivector(self):
        """The bivector B with ``⟨x, B·y⟩`` equal to the skew part. The metric must not be degenerate."""
        return self.to_operator().skew_bivector()

    def to_quadratic_space(self):
        """The space with the symmetric part as its metric."""
        from ..spaces.sylvester import SylvesterQuadraticSpace

        return SylvesterQuadraticSpace.sylvester(0.5 * (self._matrix + self._matrix.T))

    # ------------------------------------------------------------------------------------------------- principal axes

    def principal_axes(self, relative_to: "BilinearForm | None" = None) -> "PrincipalAxes":
        """The solutions of ``b(x, v) = λ m(x, v)`` for all x, where b is this symmetric form and m is the metric or a second form.

        m must be symmetric and positive definite. For a stiffness b and a mass m, the vectors are the modes of the vibration and
        ``sqrt(λ)`` are the angular frequencies."""
        if not self.is_symmetric():
            raise ValueError("Only a symmetric form has principal axes. Use symmetric_part.")
        if relative_to is None:
            to, back = _orthonormal_coordinates(self._space)
        else:
            self._check(relative_to)
            if not (relative_to.is_symmetric() and relative_to.is_positive_definite()):
                raise ValueError("The second form must be symmetric and positive definite.")
            m = 0.5 * (relative_to._matrix + relative_to._matrix.T)
            d = 1.0 / np.sqrt(np.diag(m))
            lower = np.linalg.cholesky(m * d[:, None] * d)
            to = lower.T / d
            back = d[:, None] * sla.solve_triangular(lower.T, np.eye(len(d)))
        a = back.T @ self._matrix @ back
        values, vectors = np.linalg.eigh(0.5 * (a + a.T))
        return PrincipalAxes(self._space, values, back @ vectors, vectors.T @ to)

    def nearest_positive(self, lower_limit: float = 0.0, relative_to: "BilinearForm | None" = None) -> "BilinearForm":
        """The nearest symmetric form whose principal values are not below a limit.

        The principal values below the limit are raised to it. Distances are those of the metric or of the second form, as in
        :meth:`principal_axes`. A form that is not symmetric first loses its skew part."""
        axes = self.symmetric_part().principal_axes(relative_to)
        return axes.to_form(np.maximum(axes.values, lower_limit))


class PrincipalAxes:
    """The principal values λ and axes v of a symmetric form, ``b(x, v_i) = λ_i m(x, v_i)`` with ``m(v_i, v_j) = δ_ij``."""

    def __init__(self, space, values: np.ndarray, vectors: np.ndarray, rows: np.ndarray) -> None:
        self.space = space
        self.values = values
        """The numbers λ in ascending order."""
        self.vectors = vectors
        """The axes, one in each column."""
        self._rows = rows

    def subspace(self, first: int, count: int = 1):
        """The outer product of ``count`` axes in a row, for example of those with equal values."""
        if count < 1 or first < 0 or first + count > self.values.size:
            raise ValueError("There are no such axes.")
        return self.space.subspace(self.vectors[:, first:first + count], 1.0)

    def to_form(self, values=None) -> BilinearForm:
        """The form with the same axes and other values, or the original form."""
        s = self.values if values is None else np.asarray(values, dtype=np.float64).reshape(self.values.shape)
        b = self._rows.T @ (s[:, None] * self._rows)
        return BilinearForm(self.space, 0.5 * (b + b.T))


def _balance(b: np.ndarray) -> np.ndarray:
    """Powers of two d, so that the largest entries of the rows and columns of ``d_i b_ij d_j`` have about the size 1."""
    a, d = np.abs(b), np.ones(len(b))
    for _ in range(8):
        size = np.maximum(np.max(a, axis=0), np.max(a, axis=1))
        step = np.where(size > 0.0, np.ldexp(1.0, np.rint(-0.5 * np.log2(np.where(size > 0.0, size, 1.0))).astype(int)), 1.0)
        if np.all(step == 1.0):
            break
        a, d = a * step[:, None] * step, d * step
    return d


__all__ = ["BilinearForm", "PrincipalAxes"]
