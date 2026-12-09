"""Port of ``GrassmannReferenceMetricContext`` / ``ReferenceMetricContext``.

The intended metric ``M`` of a test space, independent of the library: a frame ``F`` with
``FᵀMF = J = diag(signs)`` (signs in {−1, 0, +1}) and ``F⁻¹``. Canonical: ``F = I``. Witt: the
Hadamard frame. Sylvester: ``F = Q·diag(1/√|λ|)``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class ReferenceMetricContext:
    def __init__(self, metric, frame, frame_inverse, signs: Sequence[float]) -> None:
        metric = np.array(metric, dtype=np.float64)
        frame = np.array(frame, dtype=np.float64)
        frame_inverse = np.array(frame_inverse, dtype=np.float64)
        signs = np.array(signs, dtype=np.float64)
        n = metric.shape[0]
        if metric.shape != (n, n) or frame.shape != (n, n) or frame_inverse.shape != (n, n) or signs.shape != (n,):
            raise ValueError("Inconsistent reference metric dimensions.")
        if np.any((signs != 0.0) & (signs != 1.0) & (signs != -1.0)):
            raise ValueError("Reference signs must be in {-1, 0, +1}.")

        self.dimensions = n
        self.metric = metric
        self.frame = frame
        self.frame_inverse = frame_inverse
        self.signs = signs
        self.positive_axes = [i for i in range(n) if signs[i] > 0.0]
        self.negative_axes = [i for i in range(n) if signs[i] < 0.0]
        self.radical_axes = [i for i in range(n) if signs[i] == 0.0]
        self.metric_norm = 0.0 if n == 0 else float(np.linalg.norm(metric, 2))

        j = np.diag(signs)
        self.metric_pseudo_inverse = frame @ j @ frame.T
        if not self.radical_axes:
            self.radical_projector = np.zeros((n, n))
        else:
            fz = frame[:, self.radical_axes]
            self.radical_projector = fz @ np.linalg.inv(fz.T @ fz) @ fz.T

        # Self-check of the reference data
        frame_scale = max(1.0, np.linalg.norm(frame) ** 2 * self.metric_scale)
        congruence = float(np.linalg.norm(frame.T @ metric @ frame - j))
        if not congruence <= 1e-9 * frame_scale:
            raise RuntimeError(f"Reference frame is inconsistent: ‖FᵀMF − J‖_F = {congruence:.3E}.")
        inverse = float(np.linalg.norm(frame @ frame_inverse - np.eye(n)))
        if not inverse <= 1e-9 * max(1.0, np.linalg.norm(frame) * np.linalg.norm(frame_inverse)):
            raise RuntimeError(f"Reference frame inverse is inconsistent: ‖F·F⁻¹ − I‖_F = {inverse:.3E}.")

    # ------------------------------------------------------------------------------------------
    @property
    def metric_scale(self) -> float:
        return self.metric_norm if self.metric_norm > 0.0 else 1.0

    @property
    def positive_count(self) -> int:
        return len(self.positive_axes)

    @property
    def negative_count(self) -> int:
        return len(self.negative_axes)

    @property
    def radical_count(self) -> int:
        return len(self.radical_axes)

    @property
    def rank(self) -> int:
        return self.positive_count + self.negative_count

    @property
    def is_non_degenerate(self) -> bool:
        return not self.radical_axes

    # ------------------------------------------------------------------------------------------
    @classmethod
    def from_diagonal_signs(cls, eta: Sequence[float]) -> "ReferenceMetricContext":
        signs = np.array(eta, dtype=np.float64)
        n = signs.shape[0]
        return cls(np.diag(signs), np.eye(n), np.eye(n), signs)

    @classmethod
    def from_witt(cls, positive_dimensions: int, negative_dimensions: int) -> "ReferenceMetricContext":
        p, q = positive_dimensions, negative_dimensions
        if p < 0 or q < 0 or p + q == 0:
            raise ValueError("positive_dimensions")
        n = p + q
        r = min(p, q)
        t = abs(p - q)
        tail_sign = 1.0 if p >= q else -1.0
        h = float(np.sqrt(0.5))

        metric = np.zeros((n, n))
        for c in range(r):
            metric[2 * c, 2 * c + 1] = 1.0
            metric[2 * c + 1, 2 * c] = 1.0
        for c in range(t):
            metric[2 * r + c, 2 * r + c] = tail_sign

        frame = np.zeros((n, n))
        signs = np.zeros(n)
        for c in range(r):
            frame[2 * c, c] = h
            frame[2 * c + 1, c] = h
            signs[c] = 1.0
            frame[2 * c, r + t + c] = h
            frame[2 * c + 1, r + t + c] = -h
            signs[r + t + c] = -1.0
        for c in range(t):
            frame[2 * r + c, r + c] = 1.0
            signs[r + c] = tail_sign
        return cls(metric, frame, frame.T, signs)

    @classmethod
    def from_eigen_frame(cls, metric, orthogonal_frame, eigenvalues: Sequence[float]) -> "ReferenceMetricContext":
        lam = np.array(eigenvalues, dtype=np.float64)
        root = np.where(lam == 0.0, 1.0, np.sqrt(np.abs(lam)))
        signs = np.sign(lam)
        q = np.array(orthogonal_frame, dtype=np.float64)
        return cls(metric, q @ np.diag(1.0 / root), np.diag(root) @ q.T, signs)

    # ------------------------------------------------------------------------------------------
    def from_canonical_operator(self, canonical_operator) -> np.ndarray:
        """``F·D·F⁻¹``: an operator given in canonical (J) coordinates, in the user's coordinates."""
        return self.frame @ np.asarray(canonical_operator, dtype=np.float64) @ self.frame_inverse

    def axis(self, i: int) -> np.ndarray:
        return self.frame[:, i].copy()
