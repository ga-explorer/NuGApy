"""Port of ``Validations/Spaces/GrassmannSpaceAccuracyEvaluator.cs``.

Every benchmark keeps the C# reference formula, error definition and report line. Differences:

* ``RunAlignBasesBenchmark`` builds the map from the returned n×n orthogonal matrix ``S``
  (``aligned = S·source``, the documented ``AlignBases`` contract) instead of treating ``S``'s
  columns as reflection normals, which the C# test does and which only works by accident.
* ``RunCrossRepresentationConsistencyBenchmark`` needs the Canonical, Sylvester and Witt
  spaces. It runs once those modules exist and is skipped (no result line) before that.
* ``RunMetricWeightedVector/Columns`` call ``get_metric_weighted_vector`` /
  ``get_metric_weighted_column_vectors``; the C# version compares the input with itself.
"""

from __future__ import annotations

import math

import numpy as np

from ..kernels import linalg as la
from ..kernels.utils import reverse_is_negative_of_grade
from ..spaces.grassmann import GrassmannSpace
from . import grassmann_checks as chk
from .base import EvaluatorBase
from .reference_metric import ReferenceMetricContext
from .statistics import DataStatistics

ARG = chk.ARGUMENT_EXCEPTION
INVALID = chk.INVALID_OPERATION_EXCEPTION


def reference_plane_rotation(a, b, theta: float) -> np.ndarray:
    """I + (cos θ − 1)(a aᵀ + b bᵀ) + sin θ (b aᵀ − a bᵀ): rotates a toward b by θ."""
    n = a.shape[0]
    return (
        np.eye(n)
        + (math.cos(theta) - 1.0) * (np.outer(a, a) + np.outer(b, b))
        + math.sin(theta) * (np.outer(b, a) - np.outer(a, b))
    )


def reference_subspace_reflection(orthonormal_basis, n: int) -> np.ndarray:
    """2·B·Bᵀ − I (−I for an empty B)."""
    if orthonormal_basis.shape[1] == 0:
        return -np.eye(n)
    return 2.0 * orthonormal_basis @ orthonormal_basis.T - np.eye(n)


def span_mismatch(basis, expected) -> float:
    if basis.shape[1] != expected.shape[1]:
        return 1.0
    if expected.shape[1] == 0:
        return 0.0

    def residual(b, x):
        return np.linalg.norm(x - b @ (np.linalg.pinv(b) @ x)) / max(np.linalg.norm(x), 5e-324)

    return float(residual(basis, expected) + residual(expected, basis))


def bit_mismatches(a, b) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return 1.0 + max(a.size, b.size)
    return float(np.sum(a != b))


def reference_reflection_product(normals, scale: float) -> np.ndarray:
    """s·H(n₀)·H(n₁)⋯H(n_{k−1}), H(n) = I − 2nnᵀ/(nᵀn)."""
    n = normals.shape[0]
    result = np.eye(n)
    for c in range(normals.shape[1]):
        v = normals[:, c]
        result = result @ (np.eye(n) - 2.0 / float(v @ v) * np.outer(v, v))
    return scale * result


class GrassmannSpaceAccuracyEvaluator(EvaluatorBase):
    chk = chk

    def __init__(self, dimensions: int, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(dimensions, trials, seed, verbose)
        self.space = GrassmannSpace.grassmann(dimensions)
        self.reference = ReferenceMetricContext.from_diagonal_signs([1.0] * dimensions)

    # ---------------------------------------------------------------------------------------- run
    def benchmarks(self):
        return [
            # 1. Metric properties
            self.run_metric_matrix_structure_benchmark,
            # 2. Inner product, norm, distance
            self.run_inner_product_formula_benchmark,
            self.run_norm_squared_consistency_benchmark,
            self.run_distance_squared_formula_benchmark,
            self.run_distance_norm_relation_benchmark,
            self.run_null_vector_detection_benchmark,
            # 3. Basis and subspace construction
            self.run_basis_vector_benchmark,
            self.run_basis_column_vectors_benchmark,
            self.run_concatenate_bases_benchmark,
            # 4. Metric-weighted operations
            self.run_metric_weighted_vector_benchmark,
            self.run_metric_weighted_columns_benchmark,
            self.run_metric_gram_matrix_benchmark,
            self.run_reciprocal_frame_benchmark,
            # 5. Orthogonality and alignment
            self.run_metric_orthonormality_benchmark,
            self.run_align_bases_benchmark,
            # 6. Isometry and similarity checks
            self.run_isometry_map_benchmark,
            self.run_isometry_map_rejection_benchmark,
            self.run_anti_isometry_map_benchmark,
            self.run_anti_isometry_map_robustness_benchmark,
            self.run_similarity_map_ratio_benchmark,
            self.run_similarity_map_ratio_robustness_benchmark,
            self.run_estimate_similarity_scale_benchmark,
            self.run_exp_image_decision_benchmark,
            # 7. Optimal rotation methods
            self.run_optimal_frame_rotation_matrix_benchmark,
            self.run_optimal_subspace_rotation_matrix_benchmark,
            self.run_optimal_frame_rotation_matrix_via_newton_benchmark,
            self.run_optimal_frame_maps_benchmark,
            # 8. Subspace creation methods
            self.run_scalar_and_pseudoscalar_benchmark,
            self.run_subspace_and_vector_benchmark,
            self.run_hyperplane_from_grassmann_normal_benchmark,
            self.run_bivector_subspace_from_matrix_benchmark,
            # 9. Similitude and bivector methods
            self.run_similitude_from_bivector_matrix_benchmark,
            self.run_similitude_from_isometry_matrix_benchmark,
            self.run_isometry_factorization_stress_benchmark,
            self.run_similitude_from_similarity_matrix_benchmark,
            self.run_similitude_from_bivector_benchmark,
            self.run_plane_exponential_branches_benchmark,
            self.run_identity_similitude_benchmark,
            # 10. Rotor <-> bivector roundtrips
            self.run_bivector_from_rotor_matrix_roundtrip_benchmark,
            self.run_bivector_from_rotor_similitude_benchmark,
            # 11. Eigenspaces
            self.run_standard_eigenspaces_benchmark,
            self.run_invariant_eigenspaces_benchmark,
            self.run_generalized_eigenspaces_benchmark,
            # 13. Text / LaTeX export
            self.run_ga_text_and_latex_benchmark,
            # 14. Base space properties
            self.run_inverse_pseudoscalar_weight_benchmark,
            self.run_same_metric_benchmark,
            self.run_similarity_map_detection_benchmark,
            # 15. Utility subspaces
            self.run_zero_subspaces_benchmark,
            self.run_basis_subspaces_benchmark,
            self.run_subspace_from_rows_columns_enumerable_benchmark,
            self.run_subspace_from_dictionary_benchmark,
            # 16. Bivector & multivector construction
            self.run_bivector_and_multivector_benchmark,
            # 17. Random generators & misc accessors
            self.run_random_generators_benchmark,
            self.run_random_generator_contracts_benchmark,
            self.run_tolerances_validity_benchmark,
            self.run_vector_from_double_array_benchmark,
            self.run_basis_subspace_params_benchmark,
            self.run_similitude_with_normals_benchmark,
            # 18. Grassmann geometric API
            self.run_rotation_benchmark,
            self.run_reflection_benchmark,
            self.run_composite_transforms_benchmark,
            self.run_random_similitude_with_log_benchmark,
            self.run_point_fitting_benchmark,
            # 19. Contracts, determinism, cross-representation consistency
            self.run_input_validation_contracts_benchmark,
            self.run_kernel_determinism_benchmark,
            self.run_cross_representation_consistency_benchmark,
        ]

    # ------------------------------------------------------------------------------- helpers
    @property
    def n(self) -> int:
        return self.dimensions

    def _rv(self, n=None):
        return self._random.real_vector(self.n if n is None else n)

    def _rm(self, rows, cols):
        return self._random.real_matrix(rows, cols)

    def _random_proper_rotation(self) -> np.ndarray:
        q = self._random.orthogonal_matrix(self.n)
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        return q

    def _defective_map(self) -> np.ndarray:
        n = self.n
        j = np.zeros((n, n))
        j[0, 0] = 0.5
        if n >= 2:
            j[1, 1] = 0.5
            j[0, 1] = 1.0
        for i in range(2, n):
            j[i, i] = i
        q = self._random.orthogonal_matrix(n)
        return q @ j @ q.T

    # ======================================================================= 1. Metric properties
    def run_metric_matrix_structure_benchmark(self):
        s = DataStatistics()
        s.add(self.frobenius(self.space.get_metric_matrix() - np.eye(self.n)))
        self.print_results("Metric Matrix Identity Structure (‖M - I‖_F)", s)

    # ======================================================================= 2. Inner product etc.
    def run_inner_product_formula_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            expected = 0.0
            for i in range(self.n):
                expected += u[i] * v[i]
            s.add(abs(self.space.inner_product(u, v) - expected))
        self.print_results("Inner Product Formula (|⟨u,v⟩ - Σuᵢvᵢ|)", s)

    def run_norm_squared_consistency_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._rv()
            s.add(abs(self.space.norm_squared(v) - self.space.inner_product(v, v)))
        self.print_results("Norm Squared Consistency (|‖v‖² - ⟨v,v⟩|)", s)

    def run_distance_squared_formula_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            d = u - v
            s.add(abs(self.space.distance_squared(u, v) - self.space.inner_product(d, d)))
        self.print_results("Distance Squared Formula (|d² - ⟨u-v,u-v⟩|)", s)

    def run_distance_norm_relation_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            dist_err = abs(self.space.distance(u, v) - math.sqrt(abs(self.space.distance_squared(u, v))))
            norm_err = abs(self.space.norm(u) - math.sqrt(abs(self.space.norm_squared(u))))
            s.add(dist_err + norm_err)
        self.print_results("Distance/Norm Relation (|d-√d²| + |‖v‖-√‖v‖²|)", s)

    def run_null_vector_detection_benchmark(self):
        s = DataStatistics()
        zero_tol = self.space.tolerances.zero
        zero_vector = np.zeros(self.n)
        for _ in range(self.trials):
            v = self._rv()
            direction = v / np.linalg.norm(v)
            m = 0.0
            m += 0.0 if self.space.is_null_vector(zero_vector) else 1.0
            m += 0.0 if self.space.is_null_vector(direction * (0.5 * zero_tol)) else 1.0
            m += 1.0 if self.space.is_null_vector(direction * (2.0 * zero_tol)) else 0.0
            m += 1.0 if self.space.is_null_vector(v) else 0.0
            s.add(m)
        self.print_results("Null Vector Detection (wrong decisions per trial)", s)

    # ======================================================================= 3. Basis construction
    def run_basis_subspace_params_benchmark(self):
        s = DataStatistics()
        n = self.n
        indices = list(dict.fromkeys([0, n // 2, n - 1]))
        sub = self.space.basis_subspace(*indices)
        err = 0.0 if sub.subspace_dimensions == len(indices) else 1.0
        if sub.subspace_dimensions == len(indices):
            basis = sub.basis_matrix
            for r in range(n):
                for c, idx in enumerate(indices):
                    err += abs(basis[r, c] - (1.0 if r == idx else 0.0))
        s.add(err)
        self.print_results("Basis Subspace From Explicit Indices", s)

    def run_basis_vector_benchmark(self):
        s = DataStatistics()
        max_err = 0.0
        for i in range(self.n):
            e = self.space.basis_vector(i)
            for j in range(self.n):
                max_err = max(max_err, abs(e[j] - (1.0 if i == j else 0.0)))
        s.add(max_err)
        self.print_results("Basis Vector Structure (max |eᵢⱼ - δᵢⱼ|)", s)

    def run_basis_column_vectors_benchmark(self):
        s = DataStatistics()
        indices = list(range(min(self.n, 3)))
        mat = self.space.basis_column_vectors(*indices)
        max_err = 0.0
        for col, idx in enumerate(indices):
            for row in range(self.n):
                max_err = max(max_err, abs(mat[row, col] - (1.0 if row == idx else 0.0)))
        s.add(max_err)
        self.print_results("Basis Column Vectors Structure (max |Mᵢⱼ - δ|)", s)

    def run_concatenate_bases_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            subspaces = [
                self.space.subspace(self._random.orthogonal_matrix(self.n, k), 1.0, True) for k in range(1, min(self.n, 4) + 1)
            ]
            combined = self.space.concatenate_bases(*subspaces)
            err = 0.0
            offset = 0
            for sub in subspaces:
                k = sub.subspace_dimensions
                err += float(np.sum(np.abs(combined[:, offset : offset + k] - sub.basis_matrix)))
                offset += k
            s.add(err)
        self.print_results("Concatenate Bases Consistency (Σ|combined - subspace|)", s)

    # ======================================================================= 4. Metric-weighted ops
    def run_metric_weighted_vector_benchmark(self):
        s = DataStatistics()
        m = self.space.get_metric_matrix()
        for _ in range(self.trials):
            v = self._rv()
            s.add(float(np.linalg.norm(self.space.get_metric_weighted_vector(v) - m @ v)))
        self.print_results("Metric-Weighted Vector (‖M·v - result‖₂)", s)

    def run_metric_weighted_columns_benchmark(self):
        s = DataStatistics()
        m = self.space.get_metric_matrix()
        cols = min(self.n, 5)
        for _ in range(self.trials):
            b = self._rm(self.n, cols)
            s.add(self.frobenius(self.space.get_metric_weighted_column_vectors(b) - m @ b))
        self.print_results("Metric-Weighted Columns (‖M·B - result‖_F)", s)

    def run_metric_gram_matrix_benchmark(self):
        s = DataStatistics()
        m = self.space.get_metric_matrix()
        cols = min(self.n, 4)
        for _ in range(self.trials):
            b = self._rm(self.n, cols)
            s.add(self.frobenius(self.space.get_metric_gram_matrix(b) - b.T @ m @ b))
        self.print_results("Metric Gram Matrix (‖G - BᵀMB‖_F)", s)

    def run_reciprocal_frame_benchmark(self):
        s = DataStatistics()
        m = self.space.get_metric_matrix()
        cols = min(self.n, 4)
        for _ in range(self.trials):
            a = self._rm(self.n, cols)
            rec = self.space.get_reciprocal_frame(a)
            s.add(self.frobenius(a.T @ m @ rec - np.eye(cols)))
        self.print_results("Reciprocal Frame (‖AᵀM·A_recip - I‖_F)", s)

    # ======================================================================= 5. Orthogonality
    def run_metric_orthonormality_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        zero = self.space.tolerances.zero
        for _ in range(self.trials):
            ortho = self._rm(self.n, k).copy()
            for j in range(k):
                for i in range(j):
                    dot = self.space.inner_product(ortho[:, j], ortho[:, i])
                    norm_i = self.space.norm_squared(ortho[:, i])
                    if abs(norm_i) > zero:
                        ortho[:, j] -= (dot / norm_i) * ortho[:, i]
                norm_j = self.space.norm_squared(ortho[:, j])
                if abs(norm_j) > zero:
                    ortho[:, j] *= 1.0 / math.sqrt(abs(norm_j))
            gram_err = self.frobenius(self.space.get_metric_gram_matrix(ortho) - np.eye(k))
            s.add(gram_err + (0.0 if self.space.is_orthonormal(ortho) else 1.0))
        self.print_results("Metric Orthonormality (‖Gram-I‖_F + predicate mismatch)", s)

    def run_align_bases_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        m = self.space.get_metric_matrix()
        for _ in range(self.trials):
            source = (self.space.random_bivector(self._random.generator) * 1.5).exp_as_matrix()[:, :k]
            target = (self.space.random_bivector(self._random.generator) * 0.1).exp_as_matrix() @ source
            aligned, t = self.space.align_bases(source, target)
            target_norm = self.frobenius(target)
            iso = self.frobenius(t.T @ m @ t - m)
            alignment = self.frobenius(aligned - target) / target_norm
            mapping = self.frobenius(t @ source - aligned) / target_norm
            s.add(iso + alignment + mapping)
        self.print_results("Align Bases (isometry + alignment + mapping error)", s)

    # ======================================================================= 6. Isometry / similarity
    def run_isometry_map_benchmark(self):
        s = DataStatistics()
        m = self.space.get_metric_matrix()
        for _ in range(self.trials):
            r = self.space.random_bivector(self._random.generator).exp_as_matrix()
            q = self._random.orthogonal_matrix(self.n)
            err = self.frobenius(r.T @ m @ r - m)
            err += 0.0 if self.space.is_isometry(r) else 1.0
            err += 0.0 if self.space.is_isometry(q) else 1.0
            err += 1.0 if self.space.is_isometry((1.0 + 1e-3) * q) else 0.0
            s.add(err)
        self.print_results("Isometry Map (‖RᵀMR - M‖_F + predicate errors)", s)

    def run_isometry_map_rejection_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(1.0 if self.space.is_isometry(self._rm(self.n, self.n)) else 0.0)
        self.print_results("Isometry Map Rejection (false-positive rate)", s)

    def run_anti_isometry_map_benchmark(self):
        s = DataStatistics()
        s.add(1.0 if self.space.is_anti_isometry(-np.eye(self.n)) else 0.0)
        self.print_results("Anti-Isometry Rejection of -I", s)

    def run_anti_isometry_map_robustness_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            a = self._rm(self.n, self.n)
            try:
                self.space.is_anti_isometry(a)
                s.add(0.0)
            except Exception:  # noqa: BLE001
                s.add(1.0)
        self.print_results("Anti-Isometry Robustness (exception rate)", s)

    def run_similarity_map_ratio_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            scale = 1.0 + self._random.next_double()
            sq = scale * scale
            residual, sigma = self.space.get_similarity_map_ratio(scale * self._random.orthogonal_matrix(self.n))
            s.add(residual / sq + abs(sigma - sq) / sq)
        self.print_results("Similarity Map Ratio (relative residual + |σ-scale²|/scale²)", s)

    def run_similarity_map_ratio_robustness_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            _, sigma = self.space.get_similarity_map_ratio(self._rm(self.n, self.n))
            s.add(1.0 if math.isnan(sigma) else 0.0)
        self.print_results("Similarity Map Ratio Robustness (NaN rate)", s)

    def run_estimate_similarity_scale_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            scale = 1.0 + self._random.next_double()
            sq = scale * scale
            m = scale * self._random.orthogonal_matrix(self.n)
            est = self.space.estimate_similarity_scale(m)
            est_sq = self.space.estimate_similarity_scale_squared(m)
            s.add(abs(est - scale) / scale + abs(est_sq - sq) / sq)
        self.print_results("Estimate Similarity Scale (|s-est|/s + |s²-est²|/s²)", s)

    def run_exp_image_decision_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                s.add(self.chk.exp_image_decision_errors(self.space, self.reference, self._random))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("IsBivectorExp (det sign, −I parity, reflection products)", s)

    def run_similarity_map_detection_benchmark(self):
        s = DataStatistics()
        n = self.n
        for _ in range(self.trials):
            ok, sigma = self.space.is_similarity(2.0 * np.eye(n))
            err = 0.0 if ok else 1.0
            err += 1.0 if math.isnan(sigma) else abs(sigma - 4.0) / 4.0
            scale = 0.5 + 1.5 * self._random.next_double()
            q = self.chk.random_reflection_product(self.reference, self._random, 1 + 2 * self._random.next(max(1, (n + 1) // 2)), 0.5)
            ok2, sigma2 = self.space.is_similarity(scale * q)
            err += 0.0 if ok2 else 1.0
            err += abs(sigma2 - scale * scale) / (scale * scale)
            err += 1.0 if self.space.is_similarity(self._rm(n, n))[0] else 0.0
            s.add(err)
        self.print_results("Similarity Map Detection (2·I, s·Q accepted with σ; random rejected)", s)

    # ======================================================================= 7. Optimal rotations
    def run_optimal_frame_rotation_matrix_benchmark(self):
        s, proper = DataStatistics(), DataStatistics()
        k = min(self.n, 5)
        m = self.space.get_metric_matrix()
        for _ in range(self.trials):
            a = self._rm(self.n, k)
            b = self._random_proper_rotation() @ a
            r = la.optimal_euclidean_frame_rotation(a, b)
            s.add(self.frobenius(r.T @ m @ r - m) + self.frobenius(r @ a - b) / max(1.0, self.frobenius(b)))
            proper.add(0.0 if np.linalg.det(r) > 0.0 else 1.0)
        self.print_results("Optimal Frame Rotation (isometry + reconstruction error)", s)
        self.print_results("Optimal Frame Rotation (improper result rate, det ≤ 0)", proper)

    def run_optimal_subspace_rotation_matrix_benchmark(self):
        s, proper = DataStatistics(), DataStatistics()
        k = min(self.n, 3)
        m = self.space.get_metric_matrix()
        for _ in range(self.trials):
            a = self._rm(self.n, k)
            b = self._rm(self.n, k)
            r = la.optimal_euclidean_subspace_rotation(la.orthonormal_frame(a), la.orthonormal_frame(b))
            ra = r @ a
            projected = b @ (np.linalg.pinv(b) @ ra)
            s.add(self.frobenius(r.T @ m @ r - m) + self.frobenius(ra - projected) / self.frobenius(a))
            proper.add(0.0 if np.linalg.det(r) > 0.0 else 1.0)
        self.print_results("Optimal Subspace Rotation (isometry + span-mapping error)", s)
        self.print_results("Optimal Subspace Rotation (improper result rate, det ≤ 0)", proper)

    def run_optimal_frame_rotation_matrix_via_newton_benchmark(self):
        s, proper = DataStatistics(), DataStatistics()
        k = min(self.n, 4)
        m = self.space.get_metric_matrix()
        for _ in range(self.trials):
            a1, b1 = self._rm(self.n, k), self._rm(self.n, k)
            r1 = self.space.get_optimal_frame_rotation_matrix(a1, b1)
            a2 = self._rm(self.n, k)
            b2 = self._random_proper_rotation() @ a2
            r2 = self.space.get_optimal_frame_rotation_matrix(a2, b2)
            err = self.frobenius(r1.T @ m @ r1 - m) + self.frobenius(r2.T @ m @ r2 - m)
            err += self.frobenius(r2 @ a2 - b2) / max(1.0, self.frobenius(b2))
            s.add(err)
            proper.add((0.0 if np.linalg.det(r1) > 0.0 else 0.5) + (0.0 if np.linalg.det(r2) > 0.0 else 0.5))
        self.print_results("Optimal Frame Rotation via Newton (isometry + reconstruction error)", s)
        self.print_results("Optimal Frame Rotation via Newton (improper result rate, det ≤ 0)", proper)

    def run_optimal_frame_maps_benchmark(self):
        s, improper = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            e, i = self.chk.optimal_frame_maps_error(
                self.space, self.reference, self._random, la.optimal_euclidean_frame_rotation, la.optimal_euclidean_frame_isometry
            )
            s.add(e)
            improper.add(i)
        self.print_results("Optimal Frame Rotation/Isometry (+ViaNewton) reconstruction (isometry variants were untested)", s)
        self.print_results("Optimal Frame Rotation/Isometry (improper rotation rate)", improper)

    # ======================================================================= 8. Subspace creation
    def run_scalar_and_pseudoscalar_benchmark(self):
        s = DataStatistics()
        scalar = self.space.scalar(2.5)
        err = (0.0 if scalar.subspace_dimensions == 0 else 1.0) + abs(scalar.weight - 2.5)
        ps = self.space.pseudoscalar(3.0)
        err += (0.0 if ps.subspace_dimensions == self.n else 1.0) + abs(ps.weight - 3.0)
        err += self.frobenius(ps.basis_matrix - np.eye(self.n))
        s.add(err)
        self.print_results("Scalar & Pseudoscalar Construction", s)

    def run_subspace_and_vector_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        for _ in range(self.trials):
            v = self._rv()
            vec = self.space.vector(v, weight=2.0)
            err = 0.0 if vec.subspace_dimensions == 1 else 1.0
            err += abs(vec.weight - 2.0 * np.linalg.norm(v))
            err += abs(np.linalg.norm(vec.basis_matrix[:, 0]) - 1.0)
            sub = self.space.subspace(self._rm(self.n, k), 1.5)
            err += 0.0 if sub.subspace_dimensions == k else 1.0
            g = sub.basis_matrix.T @ sub.basis_matrix
            for i in range(k):
                for j in range(i, k):
                    err += abs(g[i, j] - (1.0 if i == j else 0.0))
            s.add(err)
        self.print_results("Subspace & Vector Construction", s)

    def run_hyperplane_from_grassmann_normal_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            normal = self._rv()
            weight = 2.0
            hyper = self.space.hyperplane_from_normal(normal, weight)
            err = 0.0 if hyper.subspace_dimensions == self.n - 1 else 1.0
            err += float(np.sum(np.abs(normal @ hyper.basis_matrix)))
            err += abs(hyper.weight - weight * np.linalg.norm(normal))
            s.add(err)
        self.print_results("Hyperplane From Grassmann Normal", s)

    def run_bivector_subspace_from_matrix_benchmark(self):
        s = DataStatistics()
        if self.n < 2:
            return
        for _ in range(self.trials):
            biv = self.space.random_bivector_subspace(self._random.generator)
            sub = self.space.bivector_subspace_from_matrix(biv.get_bivector_matrix())
            err = 0.0 if sub.subspace_dimensions == 2 else 1.0
            err += self.frobenius(sub.get_bivector_matrix() - biv.get_bivector_matrix())
            err += abs(sub.weight**2 * np.linalg.det(biv.metric_gram_matrix) - biv.magnitude_squared())
            s.add(err)
        self.print_results("Bivector Subspace From Matrix Reconstruction", s)

    # ======================================================================= 9. Similitudes
    def run_similitude_from_bivector_matrix_benchmark(self):
        s = DataStatistics()
        m = self.space.get_metric_matrix()
        sqrt_n = math.sqrt(self.n)
        for _ in range(self.trials):
            l = self.space.random_bivector(self._random.generator).get_isometry_generator_matrix()
            sim = self.space.similitude_from_bivector_matrix(l)
            r = sim.get_similarity_matrix()
            err = self.frobenius(r - self.chk.reference_exp(l)) / sqrt_n
            err += self.frobenius(r.T @ m @ r - m) + abs(sim.scaling_factor - 1.0)
            s.add(err)
        self.print_results("Similitude From Bivector Isometry Generator Matrix (‖R - exp(L)‖)", s)

    def run_similitude_from_bivector_benchmark(self):
        s = DataStatistics()
        scale = 1.5
        m = self.space.get_metric_matrix()
        sqrt_n = math.sqrt(self.n)
        if self.n < 2:
            return
        for _ in range(self.trials):
            u = self.space.random_vector(self._random.generator).basis_matrix[:, 0]
            v = self.space.random_vector(self._random.generator).basis_matrix[:, 0]
            sub = self.space.bivector_subspace(u, v, 2.0)
            sim = self.space.similitude_from_bivector(sub, scale)
            r = sim.get_similarity_matrix()
            a, b = sub.basis_matrix[:, 0], sub.basis_matrix[:, 1]
            c = sub.weight * (np.outer(a, b) - np.outer(b, a))
            expected = scale * self.chk.reference_exp(c)
            err = self.frobenius(r - expected) / (scale * sqrt_n)
            err += self.frobenius(r.T @ m @ r - scale * scale * m) / (scale * scale)
            err += abs(sim.scaling_factor - scale)
            s.add(err)
        self.print_results("Similitude From Bivector Subspace (‖R - s·exp(C)‖)", s)

    def run_similitude_with_normals_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        scale = 1.5
        m = self.space.get_metric_matrix()
        sqrt_n = math.sqrt(self.n)
        for _ in range(self.trials):
            normals = self._rm(self.n, k)
            expected = reference_reflection_product(normals, scale)
            sim = self.space.similitude(normals, scale)
            r = sim.get_similarity_matrix()
            err = self.frobenius(r - expected) / (scale * sqrt_n)
            err += self.frobenius(r.T @ m @ r - scale * scale * m) / (scale * scale)
            err += abs(sim.scaling_factor - scale)
            s.add(err)
        self.print_results("Similitude With Explicit Reflection Normals (‖R - s·ΠH(nᵢ)‖)", s)

    def run_similitude_from_isometry_matrix_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            r = (self.space.random_bivector(self._random.generator) * 0.1).exp_as_matrix()
            s.add(self.frobenius(r - self.space.similitude_from_isometry_matrix(r, 1.0).get_similarity_matrix()))
        self.print_results("Similitude From Isometry Matrix Roundtrip", s)

    def run_isometry_factorization_stress_benchmark(self):
        s = DataStatistics()
        for trial in range(self.trials):
            s.add(self.chk.isometry_factorization_error(self.space, self.reference, self._random, trial))
        self.print_results("Isometry Factorization Stress (improper, permutations, −I, large angles; + parity)", s)

    def run_similitude_from_similarity_matrix_benchmark(self):
        s = DataStatistics()
        scale = 1.5
        for _ in range(self.trials):
            r = (self.space.random_bivector(self._random.generator) * 0.1).exp_as_matrix()
            sim = self.space.similitude_from_similarity_matrix(scale * r)
            s.add(self.frobenius(scale * r - sim.get_similarity_matrix()) + abs(sim.scaling_factor - scale))
        self.print_results("Similitude From Similarity Matrix Extraction", s)

    def run_plane_exponential_branches_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(self.chk.plane_exponential_branches_error(self.space, self.reference, self._random))
        self.print_results("Similitude From Bivector — angles up to 3.1 rad (worst case per trial)", s)

    def run_identity_similitude_benchmark(self):
        s = DataStatistics()
        f = 2.435
        sim = self.space.identity_similitude(f)
        s.add(self.frobenius(sim.get_similarity_matrix() - f * np.eye(self.n)) + abs(sim.scaling_factor - f))
        self.print_results("Identity Similitude (‖R - scale·I‖_F)", s)

    # ======================================================================= 10. Rotor <-> bivector
    def run_bivector_from_rotor_matrix_roundtrip_benchmark(self):
        s, principal = DataStatistics(), DataStatistics()
        sqrt_n = math.sqrt(self.n)
        for _ in range(self.trials):
            biv = self.space.random_bivector(self._random.generator)
            r = biv.exp_as_matrix()
            recovered = self.space.bivector_from_rotor_matrix(r)
            s.add(self.frobenius(r - self.chk.reference_exp(recovered.coefficients_matrix)) / sqrt_n)

            c, l = self.chk.random_generator(self.reference, self._random, 0.5)
            p = self.space.bivector_from_rotor_matrix(self.chk.reference_exp(l)).coefficients_matrix
            principal.add(self.frobenius(p - c) / max(self.frobenius(c), 5e-324) if self.n >= 2 else 0.0)
        self.print_results("Bivector From Rotor Matrix Roundtrip (‖exp(log(R)) - R‖_F/√n)", s)
        self.print_results("Bivector From Rotor Matrix (principal log recovers C, relative)", principal)

    def run_bivector_from_rotor_similitude_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            biv = self.space.random_bivector(self._random.generator)
            recovered = self.space.bivector_from_rotor_similitude(biv.exp())
            s.add(self.frobenius(biv.exp_as_matrix() - recovered.exp_as_matrix()))
        self.print_results("Bivector From Rotor Similitude Roundtrip", s)

    # ======================================================================= 11. Eigenspaces
    def run_standard_eigenspaces_benchmark(self):
        s, d = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            a = self._rm(self.n, self.n)
            s.add(self.chk.standard_eigenspace_error(a, self.space.get_standard_eigenspaces(a)))
            dm = self._defective_map()
            res = self.space.get_standard_eigenspaces(dm)
            err = self.chk.standard_eigenspace_error(dm, res)
            expected = 1   # B2: the defective map has a single 2x2 Jordan block (n>=2)
                           # or a plain 1x1 block (n=1): standard eigenspace dim is 1 in
                           # both cases; the conditional was dead code.
            err += 0.0 if self.chk.eigenspace_dimension_at(res, 0.5) == expected else 1.0
            d.add(err)
        self.print_results("Standard Eigenspaces (random maps: structure + residual)", s)
        self.print_results("Standard Eigenspaces (defective map: structure + residual)", d)

    def _generalized_like(self, fn, label: str):
        s, d = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            a = self._rm(self.n, self.n)
            s.add(self.chk.generalized_eigenspace_error(a, fn(a)))
            dm = self._defective_map()
            res = fn(dm)
            err = self.chk.generalized_eigenspace_error(dm, res)
            expected = 2 if self.n >= 2 else 1
            err += 0.0 if self.chk.eigenspace_dimension_at(res, 0.5) == expected else 1.0
            d.add(err)
        self.print_results(f"{label} Eigenspaces (random maps: structure + invariance)", s)
        self.print_results(f"{label} Eigenspaces (defective map: structure + invariance)", d)

    def run_invariant_eigenspaces_benchmark(self):
        self._generalized_like(self.space.get_invariant_eigenspaces, "Invariant")

    def run_generalized_eigenspaces_benchmark(self):
        self._generalized_like(self.space.get_generalized_eigenspaces, "Generalized")

    # ======================================================================= 13. Text export
    def run_ga_text_and_latex_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._rv()
            err = 0.0
            try:
                self.space.to_ga_text(v)
            except Exception:  # noqa: BLE001
                err += 1.0
            try:
                self.space.to_ga_latex(v)
            except Exception:  # noqa: BLE001
                err += 1.0
            s.add(err)
        self.print_results("GA Text/LaTeX Export Robustness (exception rate)", s)

    # ======================================================================= 14. Base properties
    def run_inverse_pseudoscalar_weight_benchmark(self):
        s = DataStatistics()
        expected = -1.0 if reverse_is_negative_of_grade(self.n) else 1.0
        s.add(abs(self.space.inverse_pseudoscalar_weight() - expected))
        self.print_results("Inverse Pseudoscalar Weight (±1)", s)

    def run_same_metric_benchmark(self):
        s = DataStatistics()
        s.add(0.0 if self.space.is_same_metric(self.space) else 1.0)
        self.print_results("Same-Metric Reflexivity", s)

    # ======================================================================= 15. Utility subspaces
    def run_zero_subspaces_benchmark(self):
        s = DataStatistics()
        sz = self.space.scalar_zero()
        err = (0.0 if sz.subspace_dimensions == 0 else 1.0) + abs(sz.weight)
        vz = self.space.vector_zero()
        err += (0.0 if vz.subspace_dimensions == 0 else 1.0) + abs(vz.weight)
        s.add(err)
        self.print_results("Zero Scalar/Vector Subspaces", s)

    def run_basis_subspaces_benchmark(self):
        s = DataStatistics()
        err = 0.0 if self.space.basis_subspace(0).subspace_dimensions == 1 else 1.0
        if self.n >= 2:
            err += 0.0 if self.space.basis_subspace(0, 1).subspace_dimensions == 2 else 1.0
        err += 0.0 if len(list(self.space.basis_subspaces())) == 2**self.n else 1.0
        if self.n >= 2:
            for sub in self.space.basis_subspaces(2):
                err += 0.0 if sub.subspace_dimensions == 2 else 1.0
        s.add(err)
        self.print_results("Basis Subspaces Structure", s)

    def run_subspace_from_rows_columns_enumerable_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 2)
        for _ in range(self.trials):
            m = self._rm(self.n, k)
            err = 0.0 if self.space.subspace_from_columns(m).subspace_dimensions == k else 1.0
            err += 0.0 if self.space.subspace_from_rows(m.T).subspace_dimensions == k else 1.0
            err += 0.0 if self.space.subspace([m[:, j] for j in range(k)]).subspace_dimensions == k else 1.0
            s.add(err)
        self.print_results("Subspace From Rows/Columns/Enumerable Consistency", s)

    def run_subspace_from_dictionary_benchmark(self):
        empty = DataStatistics()
        sub = self.space.subspace({})
        empty.add((0.0 if sub.subspace_dimensions == 0 else 1.0) + abs(sub.weight))
        self.print_results("Subspace From Empty Dictionary", empty)

        trials = min(self.trials, 20 * (self.n + 1))
        s = DataStatistics()
        for trial in range(trials):
            s.add(self.chk.blade_terms_error(self.space, self._random, trial % (self.n + 1)))
        self.print_results("Subspace From Blade Terms (Plücker coordinates reproduced, all grades)", s)

    # ======================================================================= 16. Bivector construction
    def run_bivector_and_multivector_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            err = self.frobenius(self.space.zero_bivector().coefficients_matrix)
            u = self.space.random_vector(self._random.generator).basis_matrix[:, 0]
            v = self.space.random_vector(self._random.generator).basis_matrix[:, 0]
            wedge = np.outer(u, v) - np.outer(v, u)
            err += self.frobenius(self.space.bivector_from_outer_product(u, v).coefficients_matrix - wedge)
            if self.n >= 2:
                sub = self.space.bivector_subspace(u, v)
                a, b = sub.basis_matrix[:, 0], sub.basis_matrix[:, 1]
                expected = sub.weight * (np.outer(a, b) - np.outer(b, a))
                err += self.frobenius(self.space.bivector_from_subspace(sub).coefficients_matrix - expected)
                err += self.frobenius(self.space.bivector_from_subspace_sum([sub, sub]).coefficients_matrix - 2.0 * expected)
            if self.n == 2:
                err += 0.0 if self.space.bivector_subspace_2d(2.0).subspace_dimensions == 2 else 1.0
            if self.n == 3:
                err += 0.0 if self.space.bivector_subspace_3d(1.0, 2.0, 3.0).subspace_dimensions == 2 else 1.0
                err += 0.0 if self.space.trivector_3d(5.0).subspace_dimensions == 3 else 1.0
            s.add(err)
        self.print_results("Bivector & Multivector Construction (coefficient deviations)", s)

    # ======================================================================= 17. Random generators
    def run_random_generators_benchmark(self):
        s = DataStatistics()
        g = self._random.generator
        for _ in range(self.trials):
            err = 0.0 if self.space.random_scalar(g).subspace_dimensions == 0 else 1.0
            err += 0.0 if self.space.random_vector(g).subspace_dimensions == 1 else 1.0
            if self.n >= 2:
                err += 0.0 if self.space.random_bivector_subspace(g).subspace_dimensions == 2 else 1.0
            if self.n >= 1:
                err += 0.0 if self.space.random_hyperplane(g).subspace_dimensions == self.n - 1 else 1.0
            k = min(self.n, 3)
            err += 0.0 if self.space.random_subspace(k, g).subspace_dimensions == k else 1.0
            s.add(err)
        self.print_results("Random Generators Dimension Consistency", s)

    def run_random_generator_contracts_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(self.chk.random_generators_error(self.space, self.reference, self._random))
        self.print_results("Random Generator Contracts (skew, orthogonal, RandomSimilitude; 10 = exception)", s)

    def run_tolerances_validity_benchmark(self):
        s = DataStatistics()
        t = self.space.tolerances
        s.add(1.0 if t is None else (0.0 if t.is_valid() else 1.0))
        self.print_results("Tolerances Validity", s)

    def run_vector_from_double_array_benchmark(self):
        s = DataStatistics()
        n = self.n
        for _ in range(self.trials):
            err = 0.0
            array = np.array([self._random.next_double() for _ in range(n)])
            sub = self.space.vector(array)
            norm = math.sqrt(float(np.sum(array * array)))
            if norm > self.space.tolerances.zero:
                err += 0.0 if sub.subspace_dimensions == 1 else 1.0
                err += abs(float(sub.basis_matrix[:, 0] @ (array / norm)) - 1.0)
            else:
                err += 0.0 if sub.subspace_dimensions == 0 else 1.0
            if n >= 2:
                sub2 = self.space.vector(array[: n - 1])
                err += 0.0 if sub2.subspace_dimensions == 1 else 1.0
                err += abs(sub2.basis_matrix[n - 1, 0])
            err += 0.0 if self.space.vector().subspace_dimensions == 0 else 1.0
            s.add(err)
        self.print_results("Vector From Double Array", s)

    # ======================================================================= 18. Geometric API
    def run_rotation_benchmark(self):
        s = DataStatistics()
        sqrt_n = math.sqrt(self.n)
        if self.n < 2:
            return
        for _ in range(self.trials):
            try:
                basis = self.chk.random_orthonormal_columns(self._random, self.n, 2)
                plane = self.space.subspace(basis, 1.0, assume_orthonormal=True)
                theta = -3.0 + 6.0 * self._random.next_double()
                sim = self.space.rotation(plane, theta)
                r = sim.get_similarity_matrix()
                expected = reference_plane_rotation(plane.basis_matrix[:, 0], plane.basis_matrix[:, 1], theta)
                err = self.frobenius(r - expected) / sqrt_n
                err += abs(np.linalg.det(r) - 1.0) + abs(sim.scaling_factor - 1.0)
                zero = self.space.rotation(plane, 0.0)
                err += self.frobenius(zero.get_similarity_matrix() - np.eye(self.n))
                err += 0.0 if zero.reflection_vectors_matrix.shape[1] == 0 else 1.0
                line = self.space.subspace(self.chk.random_orthonormal_columns(self._random, self.n, 1), 1.0, assume_orthonormal=True)
                err += self.chk.expect_throws(ARG, lambda: self.space.rotation(line, theta))
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Rotation(plane, θ) (vs plane rotation; zero angle; grade contract)", s)

    def run_reflection_benchmark(self):
        s = DataStatistics()
        sqrt_n = math.sqrt(self.n)
        for trial in range(self.trials):
            try:
                k = trial % (self.n + 1)
                basis = self.chk.random_orthonormal_columns(self._random, self.n, k)
                subspace = self.space.scalar() if k == 0 else self.space.subspace(basis, 1.0, assume_orthonormal=True)
                sim = self.space.reflection(subspace)
                r = sim.get_similarity_matrix()
                err = self.frobenius(r - reference_subspace_reflection(basis, self.n)) / sqrt_n
                err += abs(np.linalg.det(r) - (1.0 if (self.n - k) % 2 == 0 else -1.0))
                err += abs(sim.scaling_factor - 1.0)
                if k == self.n:
                    err += 0.0 if sim.reflection_vectors_matrix.shape[1] == 0 else 1.0
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Reflection(subspace) = 2·P_S − I (all grades)", s)

    def run_composite_transforms_benchmark(self):
        s = DataStatistics()
        sqrt_n = math.sqrt(self.n)
        if self.n < 2:
            return
        for trial in range(self.trials):
            try:
                count = 2 + trial % 2
                pairs = []
                expected_rotation = np.eye(self.n)
                for i in range(count):
                    plane = self.space.subspace(self.chk.random_orthonormal_columns(self._random, self.n, 2), 1.0, assume_orthonormal=True)
                    theta = 0.0 if i == 0 and trial % 3 == 0 else -3.0 + 6.0 * self._random.next_double()
                    pairs.append((plane, theta))
                    expected_rotation = (
                        reference_plane_rotation(plane.basis_matrix[:, 0], plane.basis_matrix[:, 1], theta) @ expected_rotation
                    )
                err = self.frobenius(self.space.composite_rotation(pairs).get_similarity_matrix() - expected_rotation) / sqrt_n

                subspaces = []
                expected_reflection = np.eye(self.n)
                for _ in range(count):
                    k = self._random.next(self.n + 1)
                    basis = self.chk.random_orthonormal_columns(self._random, self.n, k)
                    subspaces.append(self.space.scalar() if k == 0 else self.space.subspace(basis, 1.0, assume_orthonormal=True))
                    expected_reflection = reference_subspace_reflection(basis, self.n) @ expected_reflection
                err += self.frobenius(self.space.composite_reflection(subspaces).get_similarity_matrix() - expected_reflection) / sqrt_n

                err += self.chk.expect_throws(ARG, lambda: self.space.composite_rotation([]))
                err += self.chk.expect_throws(ARG, lambda: self.space.composite_reflection([]))
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Composite Rotation / Reflection (order F_last⋯F_0, zero angle, empty-list contract)", s)

    def run_random_similitude_with_log_benchmark(self):
        s = DataStatistics()
        g = self._random.generator
        for _ in range(self.trials):
            try:
                count = 2 * (1 + self._random.next(max(1, self.n // 2)))
                scale = 0.5 + 1.5 * self._random.next_double()
                sim = self.space.random_similitude_with_log(g, count, scale)
                m = sim.get_similarity_matrix()
                err = self.chk.isometry_error(self.reference, m / scale)
                err += 0.0 if np.linalg.det(m) > 0.0 else 1.0
                err += abs(sim.scaling_factor - scale) / scale
                err += 0.0 if sim.reflection_vectors_matrix.shape[1] == count else 1.0
                err += self.chk.expect_throws(ARG, lambda: self.space.random_similitude_with_log(g, count + 1, scale))
                err += self.chk.expect_throws(ARG, lambda: self.space.random_similitude_with_log(g, count, 0.0))
                err += self.chk.expect_throws(ARG, lambda: self.space.random_similitude_with_log(g, count, -scale))
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("RandomSimilitudeWithLog (proper, orthogonal, count, scale; contracts)", s)

    def run_point_fitting_benchmark(self):
        n = self.n
        lin, aff, hyp, sph = DataStatistics(), DataStatistics(), DataStatistics(), DataStatistics()
        rnd = self._random
        for _ in range(self.trials):
            k = max(1, min(n - 1, 3))
            d_basis = self.chk.random_orthonormal_columns(rnd, n, k)

            try:
                points = [d_basis @ self.chk.random_vector(rnd, k) for _ in range(k + 3)]
                sub = self.space.subspace_from_points(points, k)
                lin.add(span_mismatch(sub.basis_matrix, d_basis))
            except Exception:  # noqa: BLE001
                lin.add(10.0)

            try:
                c0 = 3.0 * self.chk.random_vector(rnd, n)
                points = [c0 + d_basis @ self.chk.random_vector(rnd, k) for _ in range(k + 3)]
                mean = np.sum(points, axis=0) / len(points)
                attitude, center = self.space.get_affine_flat_attitude_center(points)
                err = np.linalg.norm(center - mean) / max(1.0, np.linalg.norm(mean))
                err += span_mismatch(attitude.basis_matrix, d_basis)
                aff.add(float(err))
            except Exception:  # noqa: BLE001
                aff.add(10.0)

            try:
                frame = self.chk.random_orthonormal_columns(rnd, n, n)
                normal = frame[:, 0]
                tangent = frame[:, 1:]
                d = (-1.0 if rnd.next(2) == 0 else 1.0) * (0.2 + 1.8 * rnd.next_double())
                points = [d * normal + (tangent @ self.chk.random_vector(rnd, n - 1) if n > 1 else np.zeros(n)) for _ in range(n + 2)]
                normal_subspace, distance = self.space.get_affine_flat_normal_distance(points)
                if normal_subspace.subspace_dimensions != 1:
                    err = 1.0
                else:
                    b0 = normal_subspace.basis_matrix[:, 0]
                    alignment = float(b0 @ normal)
                    err = 1.0 - abs(alignment)
                    err += abs(distance - d * np.sign(alignment)) / abs(d)
                hyp.add(err)
            except Exception:  # noqa: BLE001
                hyp.add(10.0)

            try:
                if n < 2:
                    raise ValueError("circle needs n >= 2")
                center = 2.0 * self.chk.random_vector(rnd, n)
                radius = 0.5 + 1.5 * rnd.next_double()
                plane = self.chk.random_orthonormal_columns(rnd, n, 2)
                a, b = plane[:, 0], plane[:, 1]
                circle = []
                for i in range(5):
                    t = 2.0 * math.pi * (i + 0.3 * rnd.next_double()) / 5.0
                    circle.append(center + radius * (math.cos(t) * a + math.sin(t) * b))
                circle_sub, circle_center, circle_radius = self.space.get_subspace_sphere(circle)
                err = np.linalg.norm(circle_center - center) / radius
                err += abs(circle_radius - radius) / radius
                err += span_mismatch(circle_sub.basis_matrix, plane)

                sphere = []
                for _ in range(n + 2):
                    direction = self.chk.random_vector(rnd, n)
                    sphere.append(center + radius * direction / np.linalg.norm(direction))
                sphere_sub, sphere_center, sphere_radius = self.space.get_subspace_sphere(sphere)
                err += np.linalg.norm(sphere_center - center) / radius
                err += abs(sphere_radius - radius) / radius
                err += 0.0 if sphere_sub.subspace_dimensions == n else 1.0
                sph.add(float(err))
            except Exception:  # noqa: BLE001
                sph.add(10.0)

        self.print_results("SubspaceFromPoints (span of the points)", lin)
        self.print_results("GetAffineFlatAttitudeCenter (mean + attitude span)", aff)
        self.print_results("GetAffineFlatNormalDistance (normal direction + signed distance)", hyp)
        self.print_results("GetSubspaceSphere (circle and full sphere: center, radius, span)", sph)

    # ======================================================================= 19. Contracts etc.
    def run_input_validation_contracts_benchmark(self):
        s = DataStatistics()
        try:
            s.add(self.chk.input_validation_errors(self.space, self.reference, self._random))
        except Exception:  # noqa: BLE001
            s.add(100.0)
        self.print_results("Input Validation Contracts (unmet expectations)", s)

    def run_kernel_determinism_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(self.chk.kernel_determinism_mismatches(self.space, lambda x: np.array(x, copy=True), self._random))
        self.print_results("Kernel Determinism (bit mismatches vs documented lane order)", s)

    def run_cross_representation_consistency_benchmark(self):
        """Grassmann vs Canonical/Sylvester/Witt: bit-identical metric products and decisions."""
        try:
            from ..spaces.canonical import CanonicalQuadraticSpace
            from ..spaces.sylvester import SylvesterQuadraticSpace
            from ..spaces.witt import WittQuadraticSpace
        except ImportError:
            return  # the other representations are not ported yet

        n = self.n
        rnd = self._random
        canonical = CanonicalQuadraticSpace.euclidean(n)
        sylvester = SylvesterQuadraticSpace.euclidean(n)
        witt = WittQuadraticSpace.euclidean(n)
        others = [canonical, sylvester, witt]
        space = self.space

        bits_s, decisions_s, deviation_s = DataStatistics(), DataStatistics(), DataStatistics()
        iso_tol = max(space.tolerances.geometric, 64.0 * self.chk.MACHINE_EPSILON * max(1, n))

        for _ in range(self.trials):
            try:
                bits = 0.0
                decisions = 0.0
                u = self.chk.random_wide_range_array(rnd, n)
                v = self.chk.random_wide_range_array(rnd, n)
                b = self._rm(n, min(n, 4))
                r = self.chk.reference_exp(self.chk.random_skew(rnd, n, 1.0))
                near_isometry = (1.0 + 2.0 * rnd.next_double() * iso_tol) * r
                near_zero = v * (2.0 * rnd.next_double() * space.tolerances.zero / np.linalg.norm(v))
                skew = self.chk.random_skew(rnd, n, 1.0)
                symmetric = self.chk.random_dense(rnd, n, n)
                near_skew = skew + rnd.next_double() * space.tolerances.zero * (symmetric + symmetric.T)

                for other in others:
                    bits += 0.0 if space.inner_product(u, v) == other.inner_product(u, v) else 1.0
                    bits += 0.0 if space.norm_squared(v) == other.norm_squared(v) else 1.0
                    bits += 0.0 if space.distance_squared(u, v) == other.distance_squared(u, v) else 1.0
                    bits += bit_mismatches(space.get_metric_gram_matrix(b), other.get_metric_gram_matrix(b))
                    decisions += 0.0 if space.is_isometry(near_isometry) == other.is_metric_isometry(near_isometry) else 1.0
                    decisions += 0.0 if space.is_null_vector(near_zero) == other.is_null_vector(near_zero) else 1.0
                    decisions += 0.0 if space.is_skew_symmetric(near_skew) == other.is_metric_skew_symmetric(near_skew) else 1.0

                if n >= 2:
                    plane_basis = self.chk.random_orthonormal_columns(rnd, n, 2)
                    weight = 4.0 * rnd.next_double() - 2.0
                    normals = space.similitude_from_bivector(space.subspace(plane_basis, weight, True)).reflection_vectors_matrix
                    for other in others:
                        bits += bit_mismatches(
                            other.similitude_from_bivector(other.subspace(plane_basis, weight, True)).reflection_vectors_matrix, normals
                        )

                generator_normals = space.similitude_from_bivector_matrix(skew).reflection_vectors_matrix
                bits += bit_mismatches(canonical.similitude_from_bivector_isometry_generator_matrix(skew).reflection_vectors_matrix, generator_normals)
                bits += bit_mismatches(witt.similitude_from_bivector_isometry_generator_matrix(skew).reflection_vectors_matrix, generator_normals)

                bits_s.add(bits)
                decisions_s.add(decisions)

                expected = space.similitude_from_bivector_matrix(skew).get_similarity_matrix()
                deviation = self.frobenius(
                    sylvester.similitude_from_bivector_isometry_generator_matrix(skew).get_similarity_matrix() - expected
                ) / math.sqrt(n)
                log_grassmann = space.bivector_matrix_from_rotor_matrix(r)
                for other in others:
                    deviation += self.frobenius(other.bivector_isometry_generator_matrix_from_rotor_matrix(r) - log_grassmann) / max(
                        1.0, self.frobenius(log_grassmann)
                    )
                deviation_s.add(deviation)
            except Exception:  # noqa: BLE001
                bits_s.add(10.0)
                decisions_s.add(10.0)
                deviation_s.add(10.0)

        self.print_results("Cross-Representation: Grassmann vs Canonical/Sylvester/Witt (bit mismatches)", bits_s)
        self.print_results("Cross-Representation: decisions near thresholds (disagreements)", decisions_s)
        self.print_results("Cross-Representation: Sylvester exp and all logs (relative deviation)", deviation_s)


def run_full_benchmarks(dimensions_list=None, trials: int = 1000, seed: int = 42, verbose: bool = True, min_dimensions: int = 2, max_dimensions: int = 13):
    if dimensions_list is None:
        dimensions_list = range(min_dimensions, max_dimensions + 1)
    results = []
    for n in dimensions_list:
        results.extend(GrassmannSpaceAccuracyEvaluator(n, trials, seed, verbose).run_full_benchmark())
    return results
