"""Small linear-algebra kernels shared by the symmetry-operator modules."""

from __future__ import annotations

import numpy as np

DEFAULT_TOLERANCE = 1e-9


def frobenius_inner(a, b) -> float:
    """tr(AᵀB) = Σ AᵢⱼBᵢⱼ, the inner product in which a group average is an orthogonal projection (Theorem 2)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("Matrices must have the same shape.")
    return float(np.vdot(a, b).real)


def commutator(a, x) -> np.ndarray:
    """[A, X] = AX − XA."""
    return a @ x - x @ a


def vectorize(a) -> np.ndarray:
    """Column-major vec(A), so that vec(AX) = (Xᵀ ⊗ I) vec(A) and vec(XA) = (I ⊗ X) vec(A)."""
    return np.asarray(a).ravel(order="F")


def unvectorize(v, dimension: int) -> np.ndarray:
    """Inverse of :func:`vectorize` for a square matrix."""
    v = np.asarray(v)
    if v.size != dimension * dimension:
        raise ValueError("Vector length must equal dimension².")
    return v.reshape((dimension, dimension), order="F")


def commutation_constraint(x) -> np.ndarray:
    """C_X = Xᵀ ⊗ I − I ⊗ X, whose null space is {vec(A) : AX = XA}."""
    x = np.asarray(x, dtype=float)
    eye = np.eye(x.shape[0])
    return np.kron(x.T, eye) - np.kron(eye, x)


def null_space_of_symmetric_psd(m, relative_tolerance: float = 1e-10) -> np.ndarray:
    """Orthonormal null-space basis (as columns) of a symmetric positive semidefinite matrix."""
    values, vectors = np.linalg.eigh(m)
    scale = max(1.0, float(np.max(np.abs(values))))
    return vectors[:, np.abs(values) <= relative_tolerance * scale]


def realify(m) -> np.ndarray:
    """The real matrix [[Re M, −Im M], [Im M, Re M]] acting on (Re u, Im u)."""
    m = np.asarray(m, dtype=complex)
    return np.block([[m.real, -m.imag], [m.imag, m.real]])


def complex_rank(m, relative_tolerance: float = 1e-10) -> int:
    """Number of singular values above ``relative_tolerance · max(1, σ₁)``."""
    s = np.linalg.svd(np.asarray(m), compute_uv=False)
    return 0 if s.size == 0 else int(np.count_nonzero(s > relative_tolerance * max(1.0, float(s[0]))))


def bilinear_dot(a, b) -> complex:
    """Σ aᵢbᵢ, without conjugation (Theorems 6(d) and 10)."""
    return complex(np.sum(np.asarray(a) * np.asarray(b)))


def unit_roots(order: int, exponents, sign: int = 1) -> np.ndarray:
    """exp(±2πj·e/order) with the integer exponents reduced modulo ``order`` first."""
    return np.exp(sign * 2j * np.pi * (np.asarray(exponents) % order) / order)


def as_rng(rng=None) -> np.random.Generator:
    """A NumPy generator from ``None``, an integer seed or a generator."""
    return np.random.default_rng(rng)
