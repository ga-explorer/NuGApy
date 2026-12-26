"""The sensitivity of the exponential and the logarithm of bivectors to errors of their arguments.

A condition number κ says how many digits a result can lose: a relative error e of the argument can cause a relative error
κ·e of the result. Errors are measured by the root of the sum of the squared matrix entries.

The estimates need only a few derivatives and adjoint derivatives, not the matrix of the derivative for all directions.
"""

from __future__ import annotations

import math

import numpy as np

from ...kernels import utils as U
from .matrix_functions import exponential_rates, logarithm_rates, skew_part


def _metric(space) -> np.ndarray:
    return np.asarray(space.get_metric_matrix(), dtype=np.float64)


def exponential_adjoint(bivector, y) -> np.ndarray:
    """The adjoint derivative of the exponential.

    For each bivector rate C' (a skew-symmetric coefficient matrix) and each matrix Y the sum of the products of the entries
    of Y and of the derivative of the matrix ``exp(B)`` along C' equals the sum for the result and C'. If Y is the gradient of
    a function by the entries of ``exp(B)``, the result is its gradient by the coefficient matrix of B.
    """
    m = _metric(bivector.base_space)
    r = bivector.exp().get_isometry_matrix()
    return exponential_rates(bivector.generator_matrix.T, skew_part(U.as_matrix(y) @ (m @ r).T)[None])[0]


def logarithm_adjoint(similitude, y) -> np.ndarray:
    """The adjoint derivative of the logarithm.

    For each angular velocity W of the similitude and each skew-symmetric matrix Y the sum of the products of the entries of Y
    and of the rate of ``get_logarithm_bivector()`` equals the sum for the result and W. ``ValueError`` is raised at a half
    turn, where the logarithm jumps.
    """
    generator = similitude.get_logarithm_bivector().generator_matrix
    return logarithm_rates(generator.T, skew_part(U.as_matrix(y))[None])[0]


def _start(n: int) -> np.ndarray:
    # The fractions of k² φ look random, and every language gives the same numbers.
    k = np.arange(1.0, n * n + 1)
    return skew_part((k * k * 0.6180339887498949 % 1.0 - 0.5).reshape(n, n))


def _root_of_largest_eigenvalue(apply, n: int) -> float:
    """The root of the largest eigenvalue of a symmetric operator on the skew-symmetric matrices, by power iteration."""
    x = _start(n)
    size = 0.0
    for _ in range(100):
        x = x / np.linalg.norm(x)
        y = apply(x)
        new = float(np.linalg.norm(y))
        if not math.isfinite(new) or new == 0.0:
            return new
        x = y
        if abs(new - size) <= 1e-4 * new:
            break
        size = new
    return math.sqrt(new)


def exponential_condition(bivector) -> float:
    """An estimate of the relative condition number of ``bivector.exp()``. It is a lower bound, in general within 1%."""
    n = bivector.dimensions
    size = float(np.linalg.norm(bivector.coefficients_matrix))
    if n < 2 or size == 0.0:
        return 0.0
    m = _metric(bivector.base_space)
    generator = bivector.generator_matrix
    r = bivector.exp().get_isometry_matrix()
    mr = m @ r

    def apply(c: np.ndarray) -> np.ndarray:
        w = exponential_rates(generator, c[None])[0]
        return exponential_rates(generator.T, skew_part(w @ mr @ mr.T)[None])[0]

    return _root_of_largest_eigenvalue(apply, n) * size / float(np.linalg.norm(r))


def logarithm_condition(similitude) -> float:
    """An estimate of the relative condition number of ``similitude.get_logarithm_bivector()`` for errors that keep the
    similitude an isometry times a number. It is a lower bound, in general within 1%.

    It is infinite at a half turn, where the logarithm jumps, and at the identity, where the logarithm is zero.
    """
    bivector = similitude.get_logarithm_bivector()
    n = similitude.space_dimensions
    size = float(np.linalg.norm(bivector.coefficients_matrix))
    if n < 2:
        return 0.0
    if size == 0.0:
        return math.inf
    space = similitude.base_space
    if getattr(space, "is_degenerate", False):
        raise ValueError("the condition number of the logarithm needs a metric that is not degenerate")
    generator = bivector.generator_matrix
    r = similitude.get_isometry_matrix()
    mr = _metric(space) @ r
    # The squared size of the change W M R of the matrix is a quadratic form of W with the matrix G = M R Rᵀ M.
    lam, v = np.linalg.eigh(mr @ mr.T)
    pairs = 2.0 / np.add.outer(lam, lam)

    def apply(w: np.ndarray) -> np.ndarray:
        # The rates C = L⁻¹(W) of the logarithm, for the operator L⁻ᵀ G⁻¹ L⁻¹ with the same largest eigenvalue.
        x = logarithm_rates(generator.T, w[None])[0]
        x = v @ (pairs * (v.T @ x @ v)) @ v.T
        return logarithm_rates(generator, skew_part(x)[None])[0]

    try:
        return _root_of_largest_eigenvalue(apply, n) * float(np.linalg.norm(r)) / size
    except ValueError:
        return math.inf


__all__ = ["exponential_adjoint", "exponential_condition", "logarithm_adjoint", "logarithm_condition"]
