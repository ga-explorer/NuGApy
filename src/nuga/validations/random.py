"""A ``System.Random``-shaped wrapper over :class:`numpy.random.Generator`.

The C# evaluators call ``NextDouble``, ``Next(k)`` and the GAFL extensions
``GetMathNetRealVector`` / ``GetMathNetRealDenseMatrix`` / ``GetMathNetOrthogonalMatrix``. The
streams differ from .NET's, so only the distributions are reproduced (uniform entries in [−1, 1];
Haar-like orthonormal columns from the QR factor of such a matrix).
"""

from __future__ import annotations

import numpy as np


class CsRandom:
    def __init__(self, seed: int | None = None) -> None:
        self.generator = np.random.default_rng(seed)

    # System.Random ------------------------------------------------------------------------------
    def next_double(self) -> float:
        return float(self.generator.random())

    def next(self, upper: int | None = None) -> int:
        if upper is None:
            return int(self.generator.integers(0, 2**31 - 1))
        if upper <= 0:
            return 0
        return int(self.generator.integers(0, upper))

    def next_in(self, lower: int, upper: int) -> int:
        """``Next(lower, upper)``: uniform in [lower, upper), ``lower`` when the range is empty."""
        if upper <= lower:
            return int(lower)
        return int(self.generator.integers(lower, upper))

    def shuffled(self, items) -> list:
        items = list(items)
        return [items[i] for i in self.generator.permutation(len(items))]

    # GAFL MathNet extensions ------------------------------------------------------------------
    def real_vector(self, n: int) -> np.ndarray:
        return self.generator.uniform(-1.0, 1.0, n)

    def real_matrix(self, rows: int, cols: int) -> np.ndarray:
        return self.generator.uniform(-1.0, 1.0, (rows, cols))

    def orthogonal_matrix(self, n: int, k: int | None = None) -> np.ndarray:
        k = n if k is None else k
        if k == 0:
            return np.zeros((n, 0))
        q, r = np.linalg.qr(self.real_matrix(n, n))
        q = q * np.sign(np.where(np.diag(r) == 0.0, 1.0, np.diag(r)))
        return q[:, :k].copy()
