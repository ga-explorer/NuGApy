"""Port of ``Validations/WittSpaceRobustnessEvaluator.cs``.

Compares the numerical stability of a canonical diagonal pseudo-Euclidean space
(``CanonicalQuadraticSpace.witt(p, q)``) with the isomorphic Witt space
(``WittQuadraticSpace.witt(p, q)``) on eight self-consistency tests. Each test returns
``(metric_error, witt_error)``, the maximum residual over its iterations.

Matrix residuals use the spectral norm, as Math.NET's ``Matrix.L2Norm()`` does.
The C# ``Debug.Assert`` calls in the rotor-logarithm test are kept as ``assert``
statements (active unless Python runs with ``-O``).
"""

from __future__ import annotations

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from .random import CsRandom


def _l2m(m) -> float:
    return float(np.linalg.norm(np.asarray(m, dtype=float), 2))


def _l2v(v) -> float:
    return float(np.linalg.norm(np.asarray(v, dtype=float)))


class WittSpaceRobustnessEvaluator:
    def __init__(self, p: int, q: int, seed: int = 42) -> None:
        self.diagonal_space = CanonicalQuadraticSpace.witt(p, q)
        self.witt_space = WittQuadraticSpace.witt(p, q)
        self.dimensions = p + q
        self._random = CsRandom(seed)

    @property
    def _gen(self) -> np.random.Generator:
        return self._random.generator

    def _generate_random_vector(self) -> np.ndarray:
        # Range [-10, 10] to stress floating-point boundaries.
        return np.array([self._random.next_double() * 20.0 - 10.0 for _ in range(self.dimensions)])

    # ------------------------------------------------------------------------------------ tests
    def evaluate_distance_and_inner_product_consistency(self, iterations: int = 1000) -> tuple[float, float]:
        """|d(u,v)^2 - (|u|^2 + |v|^2 - 2<u,v>)| in both spaces."""
        d_max = w_max = 0.0
        for _ in range(iterations):
            u = self._generate_random_vector()
            v = self._generate_random_vector()
            for space, is_diag in ((self.diagonal_space, True), (self.witt_space, False)):
                norm_sq = space.norm_squared(u) + space.norm_squared(v)
                err = abs(space.distance_squared(u, v) - (norm_sq - 2 * space.inner_product(u, v)))
                if is_diag:
                    d_max = max(d_max, err)
                else:
                    w_max = max(w_max, err)
        return d_max, w_max

    def evaluate_metric_orthogonality_precision(self, iterations: int = 500) -> tuple[float, float]:
        """||Q^T M Q - M||_2 for random metric-orthonormal matrices."""
        d_max = w_max = 0.0
        for _ in range(iterations):
            dq = self.diagonal_space.random_orthonormal_matrix(self._gen)
            wq = self.witt_space.random_orthonormal_matrix(self._gen)
            dm, wm = self.diagonal_space.metric_matrix, self.witt_space.metric_matrix
            d_max = max(d_max, _l2m(dq.T @ dm @ dq - dm))
            w_max = max(w_max, _l2m(wq.T @ wm @ wq - wm))
        return d_max, w_max

    def evaluate_generator_skew_symmetry(self, iterations: int = 500) -> tuple[float, float]:
        """||M B + B^T M||_2 for random isometry generators with coefficients in [-5, 5]."""
        d_max = w_max = 0.0
        for _ in range(iterations):
            db = self.diagonal_space.random_bivector_isometry_generator_matrix(self._gen, -5, 5)
            wb = self.witt_space.random_bivector_isometry_generator_matrix(self._gen, -5, 5)
            dm, wm = self.diagonal_space.metric_matrix, self.witt_space.metric_matrix
            d_max = max(d_max, _l2m(dm @ db + db.T @ dm))
            w_max = max(w_max, _l2m(wm @ wb + wb.T @ wm))
        return d_max, w_max

    def evaluate_norm_preservation_under_isometry(self, iterations: int = 1000) -> tuple[float, float]:
        d_max = w_max = 0.0
        for _ in range(iterations):
            v = self._generate_random_vector()
            dq = self.diagonal_space.random_orthonormal_matrix(self._gen)
            wq = self.witt_space.random_orthonormal_matrix(self._gen)
            d_max = max(d_max, abs(self.diagonal_space.norm_squared(v) - self.diagonal_space.norm_squared(dq @ v)))
            w_max = max(w_max, abs(self.witt_space.norm_squared(v) - self.witt_space.norm_squared(wq @ v)))
        return d_max, w_max

    def evaluate_rotor_logarithm_precision(self, iterations: int = 100) -> tuple[float, float]:
        """||C - log(exp(C))||_2 for bivectors with coefficients in [-0.5, 0.5]."""
        d_max = w_max = 0.0
        ds, ws = self.diagonal_space, self.witt_space
        for _ in range(iterations):
            dc = ds.random_bivector(self._gen, -0.5, 0.5).coefficients_matrix
            wc = ws.random_bivector(self._gen, -0.5, 0.5).coefficients_matrix
            dr = ds.similitude_from_bivector_coefficients_matrix(dc).get_isometry_matrix()
            wr = ws.similitude_from_bivector_coefficients_matrix(wc).get_isometry_matrix()
            assert ds.is_metric_isometry(dr)
            assert ws.is_metric_isometry(wr)
            d_log = ds.bivector_from_rotor_matrix(dr).coefficients_matrix
            w_log = ws.bivector_from_rotor_matrix(wr).coefficients_matrix
            d_max = max(d_max, _l2m(dc - d_log))
            w_max = max(w_max, _l2m(wc - w_log))
        return d_max, w_max

    def evaluate_similitude_mapping_precision(self, iterations: int = 1000) -> tuple[float, float]:
        """||Q v - SimilitudeFromIsometryMatrix(Q).MapVector(v)||_2."""
        d_max = w_max = 0.0
        for _ in range(iterations):
            v = self._generate_random_vector()
            dq = self.diagonal_space.random_orthonormal_matrix(self._gen)
            wq = self.witt_space.random_orthonormal_matrix(self._gen)
            d_sim = self.diagonal_space.similitude_from_isometry_matrix(dq, 1.0)
            w_sim = self.witt_space.similitude_from_isometry_matrix(wq, 1.0)
            d_max = max(d_max, _l2v(dq @ v - d_sim.map_vector(v)))
            w_max = max(w_max, _l2v(wq @ v - w_sim.map_vector(v)))
        return d_max, w_max

    def evaluate_bivector_inner_product_precision(self, iterations: int = 500) -> tuple[float, float]:
        """|B1 . B2 - (-1/2 Tr(L1 L2))| for bivectors with coefficients in [-2, 2]."""
        d_max = w_max = 0.0
        for _ in range(iterations):
            d1 = self.diagonal_space.random_bivector(self._gen, -2.0, 2.0)
            d2 = self.diagonal_space.random_bivector(self._gen, -2.0, 2.0)
            w1 = self.witt_space.random_bivector(self._gen, -2.0, 2.0)
            w2 = self.witt_space.random_bivector(self._gen, -2.0, 2.0)
            d_manual = -0.5 * np.trace(d1.get_isometry_generator_matrix() @ d2.get_isometry_generator_matrix())
            w_manual = -0.5 * np.trace(w1.get_isometry_generator_matrix() @ w2.get_isometry_generator_matrix())
            d_max = max(d_max, abs(d1.inner_product(d2) - d_manual))
            w_max = max(w_max, abs(w1.inner_product(w2) - w_manual))
        return d_max, w_max

    def evaluate_similarity_decomposition_accuracy(self, iterations: int = 500) -> tuple[float, float]:
        """||A - SimilitudeFromSimilarityMatrix(A).GetSimilarityMatrix()||_2 with A = 2.5 Q."""
        d_max = w_max = 0.0
        for _ in range(iterations):
            dq = self.diagonal_space.random_orthonormal_matrix(self._gen)
            wq = self.witt_space.random_orthonormal_matrix(self._gen)
            scale = 2.5
            da, wa = dq * scale, wq * scale
            d_rec = self.diagonal_space.similitude_from_similarity_matrix(da).get_similarity_matrix()
            w_rec = self.witt_space.similitude_from_similarity_matrix(wa).get_similarity_matrix()
            d_max = max(d_max, _l2m(da - d_rec))
            w_max = max(w_max, _l2m(wa - w_rec))
        return d_max, w_max

    # ---------------------------------------------------------------------------------- driver
    TESTS = (
        ("[1] Distance / Inner Product Consistency (Max Residual)", "evaluate_distance_and_inner_product_consistency"),
        ("[2] Isometry Metric-Orthogonality Drift (Max Residual)", "evaluate_metric_orthogonality_precision"),
        ("[3] Lie Algebra Skew-Symmetry Drift (Max Residual)", "evaluate_generator_skew_symmetry"),
        ("[4] Norm Preservation Under Rotations (Max Drift)", "evaluate_norm_preservation_under_isometry"),
        ("[5] Rotor Exponential / Logarithm Round-Trip (Max Residual)", "evaluate_rotor_logarithm_precision"),
        ("[6] Similitude Vector Mapping Precision (Max Residual)", "evaluate_similitude_mapping_precision"),
        ("[7] Bivector Inner Product Consistency (Max Residual)", "evaluate_bivector_inner_product_precision"),
        ("[8] Similarity Matrix Decomposition Accuracy (Max Residual)", "evaluate_similarity_decomposition_accuracy"),
    )

    def run_full_evaluation(self) -> str:
        """Run the eight tests and return the C#-formatted report. Results are also kept in
        ``self.results`` as ``{title: (metric_error, witt_error)}``; a test that raises is
        recorded as ``(nan, nan)`` with the exception in ``self.errors`` (C# would throw)."""
        self.results: dict[str, tuple[float, float]] = {}
        self.errors: dict[str, str] = {}
        lines = [
            "--- Quadratic Space Robustness Evaluation ---",
            f"Dimensions: {self.dimensions} (p: {self.witt_space.positive_dimensions}, "
            f"q: {self.witt_space.negative_dimensions})",
            "---------------------------------------------",
        ]
        for i, (title, method) in enumerate(self.TESTS):
            try:
                d, w = getattr(self, method)()
            except Exception as exc:  # noqa: BLE001
                self.errors[title] = f"{type(exc).__name__}: {exc}"
                d = w = float("nan")
            self.results[title] = (d, w)
            lines.append(title)
            lines.append(f"    MetricSpace: {d:.4E}")
            lines.append(f"    WittSpace:   {w:.4E}")
            if title in self.errors:
                lines.append(f"    (raised {self.errors[title]})")
            if i < len(self.TESTS) - 1:
                lines.append("")
        lines.append("---------------------------------------------")
        return "\n".join(lines) + "\n"

    @staticmethod
    def test_evaluation() -> None:
        print(WittSpaceRobustnessEvaluator(5, 2).run_full_evaluation())
