"""Steered (rotor) convolutions: (T_h x)(t) = Σ |x(τ)| Φ(x̂(τ)) h(t − τ) (Theorems 16–18).

A steering field Φ maps a unit vector u to a rotation with Φ(u)e₁ = u. The convolution is time-invariant and positively
homogeneous, but linear for every kernel only when Φ is a bilinear product, which exists for N = 1, 2, 4, 8. Signals
and kernels have shape (T, N).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ._kernels import as_rng

SteeringField = Callable[[np.ndarray], np.ndarray]


def minimal_rotor(u) -> np.ndarray:
    """The rotation in the plane e₁ ∧ u that takes e₁ to the unit vector u.

    At u = −e₁, where it is not defined, the half-turn in e₁ ∧ e₂ is returned.
    """
    u = np.asarray(u, dtype=float)
    n = len(u)
    w = u.copy()
    w[0] = 0.0
    s = np.linalg.norm(w)
    if s < 1e-15:
        out = np.eye(n)
        if u[0] <= 0:
            out[0, 0] = out[1, 1] = -1
        return out
    v = w / s
    out = np.eye(n) + (u[0] - 1) * np.outer(v, v)
    out[0, 0] = u[0]
    out[:, 0] += s * v
    out[0, :] -= s * v
    return out


def cayley_dickson_product(a, b) -> np.ndarray:
    """Product in ℝ, ℂ, ℍ, 𝕆, … for vectors of length 2ᵏ, with e₁ = 1."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = len(a)
    if n == 1 and len(b) == 1:
        return a * b
    if n % 2 or len(b) != n:
        raise ValueError("Lengths must be equal powers of two.")
    m = n // 2

    def conj(v):
        return np.r_[v[:1], -v[1:]]

    a1, a2, b1, b2 = a[:m], a[m:], b[:m], b[m:]
    return np.r_[cayley_dickson_product(a1, b1) - cayley_dickson_product(conj(b2), a2),
                 cayley_dickson_product(b2, a1) + cayley_dickson_product(a2, conj(b1))]


def linear_steering_exists(n: int) -> bool:
    """Hurwitz: only N = 1, 2, 4, 8."""
    return n in (1, 2, 4, 8)


def left_multiplication(u) -> np.ndarray:
    """The matrix of v ↦ uv in ℝ, ℂ, ℍ or 𝕆; for a unit u it is a steering rotation."""
    u = np.asarray(u, dtype=float)
    if not linear_steering_exists(len(u)):
        raise ValueError("Normed division algebras exist only for N = 1, 2, 4, 8 (Hurwitz).")
    return np.column_stack([cayley_dickson_product(u, e) for e in np.eye(len(u))])


def random_rotation(n: int, rng=None) -> np.ndarray:
    """A Haar-random rotation in SO(N)."""
    q, r = np.linalg.qr(as_rng(rng).standard_normal((n, n)))
    q = q * np.where(np.diag(r) < 0, -1.0, 1.0)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def stabilizer_factor(steering: SteeringField, g, u) -> np.ndarray:
    """Φ(u)⁻¹ g⁻¹ Φ(gu), a rotation that fixes e₁."""
    g, u = np.asarray(g), np.asarray(u)
    return steering(u).T @ g.T @ steering(g @ u)


class SteeredConvolution:
    """T_h for a kernel (T, N) and a steering field (default: the minimal rotor of Dalal's rotor convolution)."""

    def __init__(self, kernel, steering: SteeringField = minimal_rotor) -> None:
        self.kernel = np.array(kernel, dtype=float)
        if self.kernel.ndim != 2:
            raise ValueError("The kernel must have shape (T, N).")
        self.steering = steering
        self.period, self.channels = self.kernel.shape

    def with_kernel(self, kernel) -> "SteeredConvolution":
        """The same steering field with another kernel."""
        return SteeredConvolution(kernel, self.steering)

    @property
    def aligned_kernel(self) -> np.ndarray:
        """h₁ = ⟨e₁, h⟩, the scalar kernel of the linear part."""
        return self.kernel[:, 0].copy()

    @property
    def perpendicular_kernel(self) -> np.ndarray:
        """h − h₁e₁."""
        k = self.kernel.copy()
        k[:, 0] = 0
        return k

    def _check(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.shape != self.kernel.shape:
            raise ValueError(f"Expected a signal of shape {self.kernel.shape}.")
        return x

    def apply(self, x) -> np.ndarray:
        """``T_h x`` for a signal of shape (T, N)."""
        x = self._check(x)
        y = np.zeros_like(x)
        for tau, r in enumerate(np.linalg.norm(x, axis=1)):
            if r > 0:
                y += np.roll(self.kernel @ (r * self.steering(x[tau] / r)).T, tau, axis=0)
        return y

    def linear_part(self, x) -> np.ndarray:
        """h₁ ∗ x on every channel: the projection of T_h on the rotation-equivariant operators (Theorem 18)."""
        x = self._check(x)
        t = np.arange(self.period)
        return self.aligned_kernel[(t[:, None] - t) % self.period] @ x

    def nonlinear_part(self, x) -> np.ndarray:
        """T_{h⊥}x; T_h x = h₁ ∗ x + T_{h⊥}x exactly (Theorem 16(b))."""
        return self.with_kernel(self.perpendicular_kernel).apply(x)

    def haar_average(self, x, samples: int, rng=None) -> np.ndarray:
        """Monte Carlo average of g⁻¹T_h[gx]; it converges to :meth:`linear_part` like samples^{−1/2}."""
        x, rng = self._check(x), as_rng(rng)
        total = np.zeros_like(x)
        for _ in range(samples):
            g = random_rotation(self.channels, rng)
            total += self.apply(x @ g.T) @ g
        return total / samples

    def wiener_kernel(self) -> np.ndarray:
        """Best linear kernel h₁I + h⊥e₁ᵀ/(N−1) − e₁h⊥ᵀ of the minimal rotor for white Gaussian input, (T, N, N)."""
        n = self.channels
        out = self.kernel[:, 0, None, None] * np.eye(n)
        out[:, :, 0] += self.perpendicular_kernel / (n - 1)
        out[:, 0, :] -= self.perpendicular_kernel
        return out
