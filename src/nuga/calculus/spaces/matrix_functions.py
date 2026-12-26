"""Derivatives of the matrix functions that the bivectors and the similitudes need.

Arguments named ``rates`` are stacks of matrices with the shape (p, n, n), one matrix for each direction.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla

# B_k / k! of the series x / (exp(x) - 1).
_BERNOULLI = (1.0, -1 / 2, 1 / 12, 0.0, -1 / 720, 0.0, 1 / 30240, 0.0, -1 / 1209600, 0.0, 1 / 47900160, 0.0,
              -691 / 1307674368000, 0.0, 1 / 74724249600, 0.0, -3617 / 10670622842880000)


def transpose(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


def skew_part(a: np.ndarray) -> np.ndarray:
    """``(A - Aᵀ)/2`` of each matrix of a stack."""
    return 0.5 * (a - transpose(a))


def _halvings(generator: np.ndarray, size: float) -> int:
    norm = float(np.max(np.sum(np.abs(generator), axis=1), initial=0.0))
    if not math.isfinite(norm):
        raise OverflowError("the generator is not finite")
    return max(0, math.frexp(norm / size)[1]) if norm > 0.0 else 0


def exponential_rates(generator: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """``∫₀¹ exp(s L) C' exp(s Lᵀ) ds`` for each C' of ``rates``.

    For ``L = C M`` with a skew-symmetric C and a symmetric M, the derivative of ``R = exp(C M)`` along C' is
    ``W M R`` with this skew-symmetric integral W. No inverse of M is needed.
    """
    n = generator.shape[0]
    if n == 0 or rates.shape[0] == 0:
        return np.zeros_like(rates)
    steps = _halvings(generator, 0.5)
    h = math.ldexp(1.0, -steps)
    step = generator * h
    term = rates * h
    total = term
    for k in range(2, 30):
        product = step @ term
        term = (product - transpose(product)) / k  # the terms are skew-symmetric, so T Lᵀ = -(L T)ᵀ
        total = total + term
        if np.max(np.abs(term)) <= 1e-18 * np.max(np.abs(total)):
            break
    factor = sla.expm(step)
    for _ in range(steps):  # W(2h) = W(h) + exp(hL) W(h) exp(hL)ᵀ
        total = total + factor @ total @ factor.T
        factor = factor @ factor
    return skew_part(total)


def logarithm_rates(generator: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """The inverse of :func:`exponential_rates`: the rates C' of the logarithm for the rates W of ``exp(L)``.

    Raises ``ValueError`` at a half turn, where the logarithm jumps from one branch to another.
    """
    n = generator.shape[0]
    if n == 0 or rates.shape[0] == 0:
        return np.zeros_like(rates)
    t, u = sla.schur(generator, output="complex")
    if np.min(np.abs(np.exp(np.diag(t)) + 1.0)) <= 1e-12 * n:
        raise ValueError("the logarithm has no derivative at a half turn")
    y = u.conj().T @ rates @ u.conj()
    steps = _halvings(generator, 0.25)
    h = 1.0
    trsyl, = sla.get_lapack_funcs(("trsyl",), (t,))
    for _ in range(steps):  # solve W(2h) = W(h) + F W(h) Fᵀ with F = exp(hL) for W(h)
        h *= 0.5
        f, g = sla.expm(t * h), sla.expm(t * -h)
        f, g = np.triu(f), np.triu(g)
        solved = []
        for z in y:
            x, scale, info = trsyl(g, f.conj(), g @ z, tranb="C")
            if info < 0:  # pragma: no cover
                raise RuntimeError("the Sylvester equation could not be solved")
            solved.append(x * scale)
        y = np.stack(solved)
    w = u @ y @ u.T
    w = skew_part(w.real)
    step = generator * h
    total, term = w * _BERNOULLI[0], w
    for c in _BERNOULLI[1:]:
        product = step @ term
        term = product - transpose(product)
        total = total + c * term
    return skew_part(total) / h


def logarithm_derivative(generator: np.ndarray, change: np.ndarray) -> np.ndarray:
    """The Fréchet derivative of the principal logarithm at ``exp(L)`` for a change of ``exp(L)``."""
    t, u = sla.schur(generator, output="complex")
    y = u.conj().T @ change @ u
    h = 1.0
    trsyl, = sla.get_lapack_funcs(("trsyl",), (t,))
    for _ in range(_halvings(generator, 0.25)):  # solve E(2h) = F E(h) + E(h) F with F = exp(hL) for E(h)
        h *= 0.5
        f = np.triu(sla.expm(t * h))
        x, scale, info = trsyl(f, f, y)
        if info < 0:  # pragma: no cover
            raise RuntimeError("the Sylvester equation could not be solved")
        y = x * scale
    step = generator * h
    term = (u @ y @ u.conj().T).real @ sla.expm(-step)
    total = term
    for c in _BERNOULLI[1:]:
        term = step @ term - term @ step
        total = total + c * term
    return total / h


def adjugate_and_determinant(k: np.ndarray) -> tuple[np.ndarray, float]:
    """``(adj K, det K)`` of a square matrix. It works for a singular matrix as well."""
    m = k.shape[0]
    if m == 0:
        return np.zeros((0, 0)), 1.0
    u, s, vt = np.linalg.svd(k)
    if s[-1] > 1e-3 * s[0]:  # the inverse has smaller rounding errors than the singular vectors here
        det = float(np.linalg.det(k))
        return np.linalg.inv(k) * det, det
    sign = float(np.sign(np.linalg.det(u) * np.linalg.det(vt)))
    others = np.array([np.prod(np.delete(s, i)) for i in range(m)])
    return sign * (vt.T * others) @ u.T, sign * float(np.prod(s))


def trace_of_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``tr(A B)`` for stacks of matrices."""
    return np.sum(a * transpose(b), axis=(-2, -1))


__all__ = ["adjugate_and_determinant", "exponential_rates", "logarithm_derivative", "logarithm_rates", "skew_part",
           "trace_of_product", "transpose"]
