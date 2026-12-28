"""Quadrature rules for intervals, boxes, periodic coordinates and simplices."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np


class QuadratureRule:
    """Points and weights of an integral over a box ``[0, 1]^m`` or over the simplex ``u_i ≥ 0, Σ u_i ≤ 1``. All weights are
    positive."""

    __slots__ = ("nodes", "weights")

    def __init__(self, nodes, weights) -> None:
        nodes, weights = np.array(nodes, dtype=np.float64), np.array(weights, dtype=np.float64)
        if nodes.ndim != 2 or weights.shape != nodes.shape[:1]:
            raise ValueError("expected a matrix with one node in each row, and one weight for each node")
        nodes.setflags(write=False)
        weights.setflags(write=False)
        self.nodes = nodes
        """One node in each row."""
        self.weights = weights
        """One weight for each node."""

    @property
    def dimension(self) -> int:
        """The number of coordinates."""
        return self.nodes.shape[1]

    def __len__(self) -> int:
        return len(self.weights)

    @staticmethod
    @lru_cache(maxsize=128)
    def gauss_legendre(count: int) -> "QuadratureRule":
        """The rule of Gauss and Legendre on [0, 1]. It is exact for polynomials up to the degree ``2·count − 1``."""
        if not 1 <= count <= 1000:
            raise ValueError("the number of nodes must be between 1 and 1000")
        nodes, weights = np.zeros(count), np.zeros(count)
        for i in range((count + 1) // 2):
            x = math.cos(math.pi * (i + 0.75) / (count + 0.5))
            for _ in range(100):
                p, d = _legendre(count, x)
                step = p / d
                x -= step
                if abs(step) <= 1e-15:
                    break
            if 2 * i + 1 == count:
                x = 0.0
            _, d = _legendre(count, x)
            nodes[i], nodes[count - 1 - i] = 0.5 * (1.0 - x), 0.5 * (1.0 + x)
            weights[i] = weights[count - 1 - i] = 1.0 / ((1.0 - x * x) * d * d)
        return QuadratureRule(nodes[:, None], weights)

    @staticmethod
    @lru_cache(maxsize=128)
    def periodic(count: int) -> "QuadratureRule":
        """Equal weights at equal distances, for a function whose period is the interval. It is exact for trigonometric polynomials up
        to the degree ``count − 1``, and it converges faster than any power for a smooth function."""
        if count < 1:
            raise ValueError("the rule needs at least one node")
        return QuadratureRule((np.arange(count)[:, None] + 0.5) / count, np.full(count, 1.0 / count))

    @staticmethod
    @lru_cache(maxsize=128)
    def simplex(dimension: int, count: int) -> "QuadratureRule":
        """A rule on the simplex with ``count^dimension`` nodes, exact for polynomials up to the total degree
        ``2·count − dimension``.

        It is the Gauss rule of a box that is mapped to the simplex, so the nodes are not symmetric in the corners."""
        if dimension < 1:
            raise ValueError("a simplex needs at least one dimension")
        box = QuadratureRule.product([QuadratureRule.gauss_legendre(count)] * dimension)
        nodes, weights, rest = np.zeros_like(box.nodes), box.weights.copy(), np.ones(len(box))
        for i in range(dimension):
            nodes[:, i] = rest * box.nodes[:, i]
            weights *= rest
            rest = rest * (1.0 - box.nodes[:, i])
        return QuadratureRule(nodes, weights)

    @staticmethod
    def product(rules: "Sequence[QuadratureRule]") -> "QuadratureRule":
        """The rule on the product of the domains. The first coordinate changes slowest."""
        nodes, weights = np.zeros((1, 0)), np.ones(1)
        for r in rules:
            nodes = np.hstack([np.repeat(nodes, len(r), axis=0), np.tile(r.nodes, (len(weights), 1))])
            weights = np.kron(weights, r.weights)
        return QuadratureRule(nodes, weights)


def _legendre(n: int, x: float) -> tuple[float, float]:
    """The Legendre polynomial of degree n and its derivative."""
    a, b = 1.0, x
    for k in range(2, n + 1):
        a, b = b, ((2 * k - 1) * x * b - (k - 1) * a) / k
    return b, n * (x * b - a) / (x * x - 1.0)


__all__ = ["QuadratureRule"]
