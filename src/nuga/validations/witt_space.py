"""Port of ``Validations/Spaces/WittSpaceAccuracyEvaluator.cs``.

One evaluator per named Witt space from :func:`witt_spaces.get_spaces`. Benchmarks run in the C#
``RunFullBenchmark`` order and keep the C# result titles. The reference metric is the explicit Witt
matrix of :meth:`ReferenceMetricContext.from_witt` (``partner``/``sign`` permutation form), the
Hadamard frame is its eigen-frame.

Python analogues of the C# sparse storage paths: NumPy has a single dense storage type, so the
"sparse" inputs are fed as Fortran-ordered copies or strided views (as in
:func:`quadratic_checks.storage_path_consistency`); results must be bit-identical.
"""

from __future__ import annotations

import math

import numpy as np

from ..kernels import utils as U
from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.quadratic_base import QuadraticSpaceMetricMatrixKind
from ..spaces.witt import WittQuadraticSpace
from . import quadratic_checks as chk
from .canonical_space import CanonicalSpaceAccuracyEvaluator as _Can
from .canonical_space import bit_mismatches
from .statistics import DataStatistics
from .witt_spaces import WittEvaluatorBase, get_spaces


def _fro(a) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)))


def _relative(actual, expected) -> float:
    return _fro(np.asarray(actual) - np.asarray(expected)) / max(1.0, _fro(expected))


def _alt_storage(a: np.ndarray) -> np.ndarray:
    """Stand-in for MathNet's sparse storage: a Fortran-ordered copy (matrices) or a strided view."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        buf = np.zeros(2 * a.shape[0])
        buf[::2] = a
        return buf[::2]
    return np.asfortranarray(a.copy())


class WittSpaceAccuracyEvaluator(WittEvaluatorBase):
    # Benchmarks whose C# text is identical to the canonical evaluator (verified by a method diff)
    run_basis_vector_benchmark = _Can.run_basis_vector_benchmark
    run_metric_weighted_vector_benchmark = _Can.run_metric_weighted_vector_benchmark
    run_anti_isometry_map_robustness_benchmark = _Can.run_anti_isometry_map_robustness_benchmark
    run_similarity_map_ratio_robustness_benchmark = _Can.run_similarity_map_ratio_robustness_benchmark
    run_scalar_and_pseudoscalar_benchmark = _Can.run_scalar_and_pseudoscalar_benchmark
    run_identity_similitude_benchmark = _Can.run_identity_similitude_benchmark
    run_ga_text_and_latex_benchmark = _Can.run_ga_text_and_latex_benchmark
    run_same_metric_benchmark = _Can.run_same_metric_benchmark
    run_tolerances_validity_benchmark = _Can.run_tolerances_validity_benchmark
    run_derived_properties_benchmark = _Can.run_derived_properties_benchmark
    # Same C# semantics, differing only in random-call spelling
    run_basis_column_vectors_benchmark = _Can.run_basis_column_vectors_benchmark
    run_concatenate_bases_benchmark = _Can.run_concatenate_bases_benchmark
    run_norm_squared_benchmark = _Can.run_norm_squared_benchmark
    run_distance_squared_benchmark = _Can.run_distance_squared_benchmark
    run_distance_norm_relation_benchmark = _Can.run_distance_norm_relation_benchmark
    run_metric_weighted_columns_benchmark = _Can.run_metric_weighted_columns_benchmark
    run_metric_gram_matrix_benchmark = _Can.run_metric_gram_matrix_benchmark
    run_reciprocal_frame_benchmark = _Can.run_reciprocal_frame_benchmark
    run_subspace_and_vector_benchmark = _Can.run_subspace_and_vector_benchmark
    run_hyperplane_from_euclidean_normal_benchmark = _Can.run_hyperplane_from_euclidean_normal_benchmark
    run_zero_subspaces_benchmark = _Can.run_zero_subspaces_benchmark
    run_basis_subspaces_benchmark = _Can.run_basis_subspaces_benchmark
    run_subspace_from_rows_columns_enumerable_benchmark = _Can.run_subspace_from_rows_columns_enumerable_benchmark
    run_subspace_from_dictionary_benchmark = _Can.run_subspace_from_dictionary_benchmark
    run_bivector_and_multivector_benchmark = _Can.run_bivector_and_multivector_benchmark
    run_random_generators_benchmark = _Can.run_random_generators_benchmark
    run_vector_from_double_array_benchmark = _Can.run_vector_from_double_array_benchmark
    run_basis_subspace_params_benchmark = _Can.run_basis_subspace_params_benchmark
    run_input_validation_contracts_benchmark = _Can.run_input_validation_contracts_benchmark
    run_storage_path_consistency_benchmark = _Can.run_storage_path_consistency_benchmark
    run_plane_exponential_branches_benchmark = _Can.run_plane_exponential_branches_benchmark
    run_bivector_generator_conversion_benchmark = _Can.run_bivector_generator_conversion_benchmark
    run_exp_image_decision_benchmark = _Can.run_exp_image_decision_benchmark
    _rv = _Can._rv
    _rm = _Can._rm

    def __init__(self, space, space_name: str, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(space, space_name, trials, seed, verbose)
        m = self.reference.metric
        n = self.n
        self._partner = np.zeros(n, dtype=int)
        self._sign = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if m[i, j] != 0.0:
                    self._partner[i] = j
                    self._sign[i] = m[i, j]

    def benchmarks(self):
        return [
            self.run_metric_properties_benchmark, self.run_metric_matrix_structure_benchmark,
            self.run_metric_matrix_inverse_benchmark, self.run_metric_matrix_determinant_benchmark,
            self.run_get_metric_matrix_diagonal_benchmark, self.run_metric_matrix_items_benchmark,
            self.run_inner_product_formula_benchmark, self.run_norm_squared_benchmark, self.run_distance_squared_benchmark,
            self.run_distance_norm_relation_benchmark, self.run_null_vector_detection_benchmark, self.run_basis_vector_benchmark,
            self.run_basis_column_vectors_benchmark, self.run_concatenate_bases_benchmark,
            self.run_metric_weighted_vector_benchmark, self.run_metric_weighted_vector_swaps_null_pairs_benchmark,
            self.run_metric_weighted_columns_benchmark, self.run_metric_gram_matrix_benchmark,
            self.run_reciprocal_frame_benchmark, self.run_witt_metric_kernels_benchmark, self.run_witt_canonical_maps_benchmark,
            self.run_metric_orthonormality_benchmark, self.run_align_bases_benchmark, self.run_isometry_map_benchmark,
            self.run_isometry_map_rejection_benchmark, self.run_anti_isometry_map_benchmark,
            self.run_anti_isometry_map_robustness_benchmark, self.run_similarity_map_ratio_benchmark,
            self.run_similarity_map_ratio_robustness_benchmark, self.run_estimate_similarity_scale_benchmark,
            self.run_similarity_map_detection_benchmark, self.run_exp_image_decision_benchmark,
            self.run_optimal_frame_rotation_benchmark, self.run_optimal_subspace_rotation_benchmark,
            self.run_scalar_and_pseudoscalar_benchmark, self.run_subspace_and_vector_benchmark,
            self.run_hyperplane_from_euclidean_normal_benchmark, self.run_bivector_subspace_from_matrix_benchmark,
            self.run_similitude_from_bivector_matrix_benchmark, self.run_similitude_from_isometry_matrix_benchmark,
            self.run_isometry_factorization_stress_benchmark, self.run_similitude_from_similarity_matrix_benchmark,
            self.run_similitude_from_bivector_benchmark, self.run_plane_exponential_branches_benchmark,
            self.run_identity_similitude_benchmark, self.run_similitude_from_bivector_coefficient_matrix_benchmark,
            self.run_bivector_from_rotor_matrix_roundtrip_benchmark, self.run_bivector_from_rotor_similitude_benchmark,
            self.run_bivector_generator_conversion_benchmark, self.run_is_metric_skew_symmetric_benchmark,
            self.run_standard_eigenspaces_benchmark, self.run_invariant_eigenspaces_benchmark,
            self.run_generalized_eigenspaces_benchmark, self.run_metric_coordinate_transform_benchmark,
            self.run_ga_text_and_latex_benchmark, self.run_validity_and_matrix_items_benchmark,
            self.run_metric_matrix_accessor_consistency_benchmark, self.run_inverse_pseudoscalar_weight_benchmark,
            self.run_same_metric_benchmark, self.run_same_metric_different_metrics_benchmark,
            self.run_zero_subspaces_benchmark, self.run_basis_subspaces_benchmark,
            self.run_subspace_from_rows_columns_enumerable_benchmark, self.run_subspace_from_dictionary_benchmark,
            self.run_bivector_and_multivector_benchmark, self.run_bivector_from_coefficients_matrix_benchmark,
            self.run_bivector_from_isometry_generator_matrix_benchmark, self.run_bivector_from_outer_product_benchmark,
            self.run_bivector_from_subspace_benchmark, self.run_bivector_from_subspace_sum_benchmark,
            self.run_random_generators_benchmark, self.run_random_similitude_benchmark, self.run_storage_kind_benchmark,
            self.run_tolerances_validity_benchmark, self.run_vector_from_double_array_benchmark,
            self.run_basis_subspace_params_benchmark, self.run_similitude_with_normals_benchmark,
            self.run_derived_properties_benchmark, self.run_witt_specific_properties_benchmark,
            self.run_factory_methods_benchmark, self.run_input_validation_contracts_benchmark,
            self.run_kernel_determinism_benchmark, self.run_storage_path_consistency_benchmark,
            self.run_representation_consistency_benchmark,
        ]

    # ---------------------------------------------------------------------------------- helpers
    @property
    def m(self) -> np.ndarray:
        return np.asarray(self.space.metric_matrix, dtype=np.float64)

    def apply_reference_metric(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return self._sign * x[self._partner]

    def reference_left_multiply(self, a) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        return self._sign[:, None] * a[self._partner, :]

    def reference_right_multiply(self, a) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        return self._sign[None, :] * a[:, self._partner]

    def _random_bivector(self):
        return self.space.random_bivector(self._random.generator)

    # ---------------------------------------------------------------------------------- metric data
    def run_metric_properties_benchmark(self):
        s = DataStatistics()
        sp, n = self.space, self.n
        p, q = sp.positive_dimensions, sp.negative_dimensions
        m = self.m
        is_diagonal = bool(np.all((m == 0.0) | np.eye(n, dtype=bool)))
        is_canonical = is_minkowski = False
        if is_diagonal:
            d = np.diag(m)
            signs = bool(np.all((d == 1.0) | (d == -1.0)))
            is_canonical = signs
            is_minkowski = signs and int(np.sum(d == -1.0)) == 1 and m[n - 1, n - 1] == -1.0
        err = 0.0
        err += n != p + q
        err += sp.euclidean_dimensions != abs(p - q)
        err += sp.null_pair_count != min(p, q)
        err += sp.is_diagonal != is_diagonal
        err += sp.is_non_diagonal != (not is_diagonal)
        err += sp.is_canonical != is_canonical
        err += sp.is_minkowski != is_minkowski
        err += bool(sp.is_galilean)
        err += sp.is_euclidean != (q == 0)
        err += sp.is_non_euclidean != (q > 0)
        err += sp.is_positive_definite != (q == 0)
        err += sp.is_negative_definite != (p == 0)
        err += sp.is_definite != (p == 0 or q == 0)
        err += not sp.is_pseudo_euclidean
        err += bool(sp.is_degenerate)
        err += sp.metric_matrix_kind != QuadraticSpaceMetricMatrixKind.WITT
        s.add(float(err))
        self.print_results("Metric Properties Consistency", s)

    def run_metric_matrix_structure_benchmark(self):
        s = DataStatistics()
        m = self.m
        err = bit_mismatches(m, self.reference.metric) if m.shape == (self.n, self.n) else 1.0
        err += bit_mismatches(m, m.T)
        s.add(err)
        self.print_results("Metric Matrix Structure (bit mismatches vs reference Witt matrix)", s)

    def run_get_metric_matrix_diagonal_benchmark(self):
        s = DataStatistics()
        d = np.asarray(self.space.get_metric_matrix_diagonal())
        err = 0.0 if d.shape[0] == self.n else 1.0
        if d.shape[0] == self.n:
            err += float(np.sum(d != np.diag(self.reference.metric)))
        s.add(err)
        self.print_results("Metric Diagonal (0 on null pairs, tail sign on the tail)", s)

    def run_metric_matrix_items_benchmark(self):
        s = DataStatistics()
        ref = self.reference.metric
        err = 0.0
        for i in range(self.n):
            err += 0.0 if self.space.metric_matrix_diagonal_item(i) == ref[i, i] else 1.0
            for j in range(self.n):
                err += 0.0 if self.space.metric_matrix_item(i, j) == ref[i, j] else 1.0
        s.add(err)
        self.print_results("Metric Matrix Item Accessors (mismatches)", s)

    def run_validity_and_matrix_items_benchmark(self):
        s = DataStatistics()
        n, ref, sp = self.n, self.reference.metric, self.space
        err = 0.0 if sp.is_valid() else 1.0
        for i in range(n):
            for j in range(n):
                err += 0.0 if sp.metric_matrix_item(i, j) == ref[i, j] else 1.0
        err += chk.expect_throws(IndexError, lambda: sp.metric_matrix_item(-1, 0))
        err += chk.expect_throws(IndexError, lambda: sp.metric_matrix_item(0, n))
        err += chk.expect_throws(IndexError, lambda: sp.metric_matrix_diagonal_item(n))
        s.add(err)
        self.print_results("Validity & Metric Matrix Items (+ index range contract)", s)

    def run_metric_matrix_inverse_benchmark(self):
        s = DataStatistics()
        m, mi = self.m, np.asarray(self.space.metric_matrix_inverse)
        s.add(_fro(m - mi) + _fro(m @ mi - np.eye(self.n)))
        self.print_results("Metric Matrix Inverse = Self (M² = I)", s)

    def run_metric_matrix_determinant_benchmark(self):
        s = DataStatistics()
        _, log_abs, value = self.space.metric_matrix_determinant
        expected = 1.0 if self.space.negative_dimensions % 2 == 0 else -1.0
        value_inverse = 1.0 / value if value != 0.0 else math.inf
        s.add(abs(value - expected) + abs(value_inverse - expected) + abs(log_abs))
        self.print_results("Metric Determinant = (-1)^q", s)

    def run_inner_product_formula_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            expected = float(u @ (self.reference.metric @ v))
            s.add(abs(self.space.inner_product(u, v) - expected) / max(1.0, float(np.linalg.norm(u) * np.linalg.norm(v))))
        self.print_results("Inner Product Formula (vs uᵀ·M_ref·v)", s)

    def run_metric_weighted_vector_swaps_null_pairs_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._rv()
            for i in range(self.n):
                if self._random.next(3) == 0:
                    v[i] = 0.0
            expected = self.apply_reference_metric(v)
            dense = self.space.get_metric_weighted_vector(v)
            sparse = self.space.get_metric_weighted_vector(_alt_storage(v))
            s.add(float(np.sum(dense != expected) + np.sum(sparse != expected)))
        self.print_results("Metric-Weighted Vector Swaps Null Pairs / Signs Tail (bit mismatches, dense + sparse)", s)

    def run_null_vector_detection_benchmark(self):
        s = DataStatistics()
        sp, n, ref = self.space, self.n, self.reference
        r = min(sp.positive_dimensions, sp.negative_dimensions)
        zero_tol, equivalence = sp.tolerances.zero, sp.tolerances.equivalence
        light = off = None
        if ref.positive_count > 0 and ref.negative_count > 0:
            fp, fn = ref.axis(ref.positive_axes[-1]), ref.axis(ref.negative_axes[-1])
            light, off = fp + fn, fp + 1.01 * fn
        for _ in range(self.trials):
            mm = 0.0 if sp.is_null_vector(np.zeros(n)) else 1.0
            v = self._rv()
            mm += 0.0 if sp.is_null_vector(v / np.linalg.norm(v) * (0.5 * zero_tol)) else 1.0
            for i in range(2 * r):
                mm += 0.0 if sp.is_null_vector(sp.basis_vector(i)) else 1.0
            for k in range(r):
                total = np.zeros(n)
                total[2 * k] = total[2 * k + 1] = 1.0
                diff = total.copy()
                diff[2 * k + 1] = -1.0
                mm += 1.0 if sp.is_null_vector(total) else 0.0
                mm += 1.0 if sp.is_null_vector(diff) else 0.0
            for i in range(2 * r, n):
                mm += 1.0 if sp.is_null_vector(sp.basis_vector(i)) else 0.0
            if light is not None:
                mm += 0.0 if sp.is_null_vector(light) else 1.0
                mm += 1.0 if sp.is_null_vector(off) else 0.0
            e = float(v @ v)
            expected = e <= zero_tol * zero_tol or abs(float(v @ (ref.metric @ v))) <= equivalence * sp.metric_entry_scale * e
            mm += 0.0 if sp.is_null_vector(v) == expected else 1.0
            s.add(mm)
        self.print_results("Null Vector Detection (wrong decisions per trial)", s)

    # ---------------------------------------------------------------------------------- Witt kernels
    def run_witt_metric_kernels_benchmark(self):
        exact_s, sum_s = DataStatistics(), DataStatistics()
        n, sp = self.n, self.space
        p = min(n, 3)
        for _ in range(self.trials):
            try:
                a = np.array(self._rm(n, p))
                a_sparse = _alt_storage(a)
                square = np.array(self._rm(n, n))
                b = np.array(self._rm(n, p))
                v = np.array(self._rv())
                exact = 0.0
                expected_atm = self.reference_left_multiply(a).T
                exact += bit_mismatches(sp.transpose_multiply_metric(a), expected_atm)
                exact += bit_mismatches(sp.transpose_multiply_metric(a_sparse), expected_atm)
                columns = a.copy()
                sp.apply_metric_in_place_to_columns(columns)
                exact += bit_mismatches(columns, self.reference_left_multiply(a))
                right = square.copy()
                sp.right_multiply_by_metric_in_place(right)
                expected_right = self.reference_right_multiply(square)
                exact += bit_mismatches(right, expected_right)
                exact += bit_mismatches(sp.right_multiply_by_metric(square), expected_right)
                exact += bit_mismatches(sp.right_multiply_by_metric(_alt_storage(square)), expected_right)
                values = v.copy()
                sp.apply_metric_in_place(values)
                expected_mv = self.apply_reference_metric(v)
                exact += float(np.sum(values != expected_mv))
                exact += bit_mismatches(sp.get_metric_weighted_column_vectors(a_sparse), self.reference_left_multiply(a))
                exact_s.add(exact)
                expected_atmv = a.T @ expected_mv
                scale = max(1.0, float(np.linalg.norm(expected_atmv)))
                total = float(np.linalg.norm(sp.transpose_metric_multiply(a, v) - expected_atmv)) / scale
                total += float(np.linalg.norm(sp.transpose_metric_multiply(a_sparse, _alt_storage(v)) - expected_atmv)) / scale
                expected_atmb = a.T @ self.reference_left_multiply(b)
                total += _relative(sp.transpose_metric_multiply(a, b), expected_atmb)
                total += _relative(sp.transpose_metric_multiply(a_sparse, _alt_storage(b)), expected_atmb)
                sum_s.add(total)
            except Exception:  # noqa: BLE001
                exact_s.add(10.0)
                sum_s.add(10.0)
        self.print_results("Witt metric kernels — swap/sign kernels (bit mismatches, dense + sparse)", exact_s)
        self.print_results("Witt metric kernels — TransposeMetricMultiply (relative)", sum_s)

    def run_witt_canonical_maps_benchmark(self):
        n, sp, ref = self.n, self.space, self.reference
        h = np.asarray(ref.frame)
        ht = h.T
        r = min(sp.positive_dimensions, sp.negative_dimensions)
        bit_s = DataStatistics()
        bits = bit_mismatches(sp.get_hadamard_matrix(), h)
        bits += bit_mismatches(sp.get_hadamard_matrix_inverse(), ht)
        canonical = sp.to_canonical_space()
        canonical_diagonal = np.diag(np.asarray(canonical.get_metric_matrix_diagonal(), dtype=np.float64))
        bits += bit_mismatches(canonical_diagonal, np.diag(np.asarray(ref.signs, dtype=np.float64)))
        bit_s.add(bits)
        self.print_results("Hadamard frame, inverse and canonical signature (bit mismatches)", bit_s)
        s, copy_s = DataStatistics(), DataStatistics()
        sylvester = sp.to_sylvester_space()
        for _ in range(self.trials):
            try:
                a = self._rm(n, n)
                x = self._rm(n, min(n, 3))
                u, v = self._rv(), self._rv()
                to_c = sp.map_matrix_to_canonical(a)
                from_c = sp.map_matrix_from_canonical(a)
                cols_to = sp.map_column_vectors_to_canonical(x)
                cols_from = sp.map_column_vectors_from_canonical(x)
                err = _relative(to_c, ht @ a @ h)
                err += _relative(from_c, h @ a @ ht)
                err += _relative(cols_to, ht @ x)
                err += _relative(cols_from, h @ x)
                err += _relative(sp.map_matrix_from_canonical(to_c), a)
                err += _relative(sp.map_column_vectors_from_canonical(cols_to), x)
                err += _fro(ht @ self.m @ h - canonical_diagonal)
                err += abs(sp.inner_product(u, v) - canonical.inner_product(ht @ u, ht @ v)) / max(1.0, float(np.linalg.norm(u) * np.linalg.norm(v)))
                err += _relative(sylvester.metric_matrix, ref.metric)
                uu = chk.random_orthonormal_columns(self._random, n, n)
                err += _relative(sp.to_sylvester_space(uu).metric_matrix, uu @ ref.metric @ uu.T)
                s.add(err)
                if r == 0:
                    copy_s.add(bit_mismatches(to_c, a) + bit_mismatches(from_c, a) + bit_mismatches(cols_to, x) + bit_mismatches(cols_from, x))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Witt ↔ Canonical maps (vs Hᵀ·A·H etc., round trips, inner product, Sylvester frames)", s)
        if r == 0:
            self.print_results("Witt ↔ Canonical maps without null pairs are exact copies (bit mismatches)", copy_s)

    # ---------------------------------------------------------------------------------- bases
    def run_metric_orthonormality_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        metric = self.reference.metric
        sp = self.space
        for _ in range(self.trials):
            ortho = np.array(self._rm(self.n, k))
            signs = np.zeros(k)
            null_pivot = False
            for j in range(k):
                for _pass in range(2):
                    for i in range(j):
                        if signs[i] == 0.0:
                            continue
                        ci = ortho[:, i].copy()
                        projection = float(ortho[:, j] @ (metric @ ci)) / signs[i]
                        ortho[:, j] -= projection * ci
                cj = ortho[:, j]
                ns = float(cj @ (metric @ cj))
                if abs(ns) <= 1e-8 * float(cj @ cj):
                    null_pivot = True
                    continue
                signs[j] = math.copysign(1.0, ns)
                ortho[:, j] *= 1.0 / math.sqrt(abs(ns))
            gram = sp.get_metric_gram_matrix(ortho)
            err = _fro(gram - np.diag(signs)) / max(1.0, _fro(ortho) ** 2)
            if not null_pivot:
                err += 0.0 if sp.is_metric_pseudo_orthonormal(ortho) else 1.0
                err += 0.0 if sp.is_metric_orthonormal(ortho) == bool(np.all(signs > 0.0)) else 1.0
                perturbed = ortho.copy()
                perturbed[:, 0] *= 1.01
                err += 1.0 if sp.is_metric_pseudo_orthonormal(perturbed) else 0.0
                err += 1.0 if sp.is_metric_orthonormal(perturbed) else 0.0
            s.add(err)
        self.print_results("Metric Orthonormality (reference Gram–Schmidt; Gram + both predicates)", s)

    def run_align_bases_benchmark(self):
        s = DataStatistics()
        n, k, ref, sp = self.n, min(self.n, 3), self.reference, self.space
        frame = np.asarray(ref.frame)[:, :k]
        for _ in range(self.trials):
            try:
                source = chk.reference_exp(chk.random_generator(ref, self._random, 1.0)[1]) @ frame
                target = chk.reference_exp(chk.random_generator(ref, self._random, 0.1)[1]) @ source
                aligned, mp = sp.align_bases(source, target)
                aligned, mp = np.asarray(aligned), np.asarray(mp)
                err = 0.0 if aligned.shape == (n, k) else 1.0
                # C#: Euclidean → Similitude(map).GetSimilarityMatrix(). The Python Euclidean branch
                # already returns the n×n map (see PORTING_NOTES), so it is scored directly.
                t = mp if mp.shape == (n, n) or not sp.is_euclidean else sp.similitude(mp, 1.0).get_similarity_matrix()
                if t.shape != (n, n):
                    err += 1.0
                else:
                    tn = _fro(target)
                    err += chk.isometry_error(ref, t)
                    err += _fro(aligned - target) / tn
                    err += _fro(t @ source - aligned) / tn
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Align Bases (isometry + alignment + mapping error)", s)

    # ---------------------------------------------------------------------------------- isometries
    def run_isometry_map_benchmark(self):
        s = DataStatistics()
        ref, sp = self.reference, self.space
        for _ in range(self.trials):
            rotor = chk.reference_exp(chk.random_generator(ref, self._random, 0.5)[1])
            reflections = chk.random_reflection_product(ref, self._random, 1 + self._random.next(min(3, self.n)), 0.25)
            permutation = chk.signed_permutation_isometry(ref, self._random)
            err = 0.0 if sp.is_isometry_map(rotor) else 1.0
            err += 0.0 if sp.is_isometry_map(reflections) else 1.0
            err += 0.0 if sp.is_isometry_map(permutation) else 1.0
            err += 1.0 if sp.is_isometry_map((1.0 + 1e-3) * rotor) else 0.0
            s.add(err)
        self.print_results("IsIsometryMap (accepts exp / reflections / permutations, rejects (1+1e-3)·R)", s)

    def run_isometry_map_rejection_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(1.0 if self.space.is_isometry_map(self._rm(self.n, self.n)) else 0.0)
        self.print_results("IsIsometryMap on random matrix (false-positive)", s)

    def run_anti_isometry_map_benchmark(self):
        s = DataStatistics()
        ref, sp, n = self.reference, self.space, self.n
        identity = np.eye(n)
        err = 1.0 if sp.is_anti_isometry_map(-1.0 * identity) else 0.0
        err += 1.0 if sp.is_anti_isometry_map(identity) else 0.0
        if ref.positive_count == ref.negative_count:
            swap = np.zeros((n, n))
            for a, b in zip(ref.positive_axes, ref.negative_axes):
                swap[a, b] = swap[b, a] = 1.0
            anti = ref.from_canonical_operator(swap)
            err += 0.0 if sp.is_anti_isometry_map(anti) else 1.0
            err += 1.0 if sp.is_isometry_map(anti) else 0.0
        s.add(err)
        self.print_results("Anti-Isometry (rejects ±I, accepts the ± frame swap for p = q)", s)

    def run_similarity_map_ratio_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            scale = 1.0 + self._random.next_double()
            sq = scale * scale
            q = chk.random_reflection_product(self.reference, self._random, min(self.n, 3), 0.5)
            q_norm_sq = max(1.0, _fro(q) ** 2)
            residual, sigma = self.space.get_similarity_map_ratio(scale * q)
            s.add(residual / (sq * q_norm_sq) + abs(sigma - sq) / sq)
        self.print_results("Similarity Map Ratio (relative residual + |σ-s²|/s²)", s)

    def run_estimate_similarity_scale_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                scale = 1.0 + self._random.next_double()
                r = (self._random_bivector() * 0.1).exp_as_matrix()
                m = scale * r
                err = abs(self.space.estimate_similarity_scale(m) - scale) / scale
                err += abs(self.space.estimate_similarity_scale_squared(m) - scale * scale) / (scale * scale)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Estimate Similarity Scale", s)

    def run_similarity_map_detection_benchmark(self):
        s = DataStatistics()
        ok, sigma = self.space.is_similarity_map(2.0 * np.eye(self.n))
        s.add((0.0 if ok else 1.0) + (1.0 if math.isnan(sigma) else 0.0))
        self.print_results("Similarity Map Detection", s)

    # ---------------------------------------------------------------------------------- optimal rotations
    def run_optimal_frame_rotation_benchmark(self):
        s, improper = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            e, i = chk.optimal_frame_maps_error(self.space, self.reference, self._random)
            s.add(e)
            improper.add(i)
        self.print_results("Optimal Frame Rotation/Isometry (+ViaNewton) reconstruction", s)
        self.print_results("Optimal Frame Rotation/Isometry (improper rotation rate)", improper)

    def run_optimal_subspace_rotation_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        ref = self.reference
        for _ in range(self.trials):
            try:
                a = self._rm(self.n, k)
                b = chk.reference_exp(chk.random_generator(ref, self._random, 0.3)[1]) @ a
                r = self.space.get_optimal_subspace_rotation_matrix(a, b)
                err = chk.isometry_error(ref, r)
                if self.space.is_euclidean:
                    ra = r @ a
                    err += _fro(ra - b @ (np.linalg.pinv(b) @ ra)) / _fro(ra)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Optimal Subspace Rotation (isometry; + span mapping when Euclidean)", s)

    # ---------------------------------------------------------------------------------- subspaces
    def run_bivector_subspace_from_matrix_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            biv = self.space.random_bivector_subspace(self._random.generator)
            sub = self.space.bivector_subspace_from_matrix(biv.get_bivector_matrix())
            err = 0.0 if sub.subspace_dimensions == 2 else 1.0
            err += _fro(sub.get_bivector_matrix() - biv.get_bivector_matrix())
            s.add(err)
        self.print_results("Bivector Subspace From Matrix", s)

    # ---------------------------------------------------------------------------------- similitudes
    def run_similitude_from_bivector_matrix_benchmark(self):
        s = DataStatistics()
        ref = self.reference
        for _ in range(self.trials):
            try:
                l = chk.random_generator(ref, self._random, 0.3)[1]
                sim = self.space.similitude_from_bivector_isometry_generator_matrix(l)
                r = sim.get_similarity_matrix()
                err = _relative(r, chk.reference_exp(l)) + chk.isometry_error(ref, r) + abs(sim.scaling_factor - 1.0)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Bivector Isometry Generator (‖R - exp(L)‖)", s)

    def run_similitude_from_isometry_matrix_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                r = (self._random_bivector() * 0.1).exp_as_matrix()
                r2 = self.space.similitude_from_isometry_matrix(r, 1.0).get_similarity_matrix()
                s.add(_fro(r - r2))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Isometry Matrix Roundtrip", s)

    def run_isometry_factorization_stress_benchmark(self):
        s = DataStatistics()
        for trial in range(self.trials):
            s.add(chk.isometry_factorization_error(self.space, self.reference, self._random, trial))
        self.print_results("Isometry Factorization Stress (reconstruction + parity; 10 = exception)", s)

    def run_similitude_from_similarity_matrix_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                r = (self._random_bivector() * 0.1).exp_as_matrix()
                m = 1.5 * r
                sim = self.space.similitude_from_similarity_matrix(m)
                s.add(_fro(m - sim.get_similarity_matrix()) + abs(sim.scaling_factor - 1.5))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Similarity Matrix", s)

    def run_similitude_from_bivector_benchmark(self):
        s = DataStatistics()
        scale = 1.5
        for _ in range(self.trials):
            try:
                u, v = self._rv(), self._rv()
                sub = self.space.bivector_subspace(u / np.linalg.norm(u), v / np.linalg.norm(v), 2.0)
                sim = self.space.similitude_from_bivector(sub, scale)
                r = sim.get_similarity_matrix()
                a, b = sub.basis_matrix[:, 0], sub.basis_matrix[:, 1]
                c = sub.weight * (np.outer(a, b) - np.outer(b, a))
                exponential = chk.reference_exp(c @ self.reference.metric)
                err = _fro(r - scale * exponential) / (scale * max(1.0, _fro(exponential)))
                err += abs(sim.scaling_factor - scale)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Bivector Subspace (‖R - s·exp(CM)‖)", s)

    def run_similitude_from_bivector_coefficient_matrix_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                c, l = chk.random_generator(self.reference, self._random, 0.5)
                sim = self.space.similitude_from_bivector_coefficients_matrix(c)
                s.add(_relative(sim.get_similarity_matrix(), chk.reference_exp(l)) + abs(sim.scaling_factor - 1.0))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Bivector Coefficients Matrix (‖R - exp(CM)‖)", s)

    def run_bivector_from_rotor_matrix_roundtrip_benchmark(self):
        s = DataStatistics()
        ref = self.reference
        for _ in range(self.trials):
            try:
                c, l = chk.random_generator(ref, self._random, 0.2)
                r = chk.reference_exp(l)
                recovered = self.space.bivector_from_rotor_matrix(r).coefficients_matrix
                err = _relative(chk.reference_exp(recovered @ ref.metric), r)
                err += _fro(recovered - c) / _fro(c)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Bivector From Rotor Matrix Roundtrip (coefficients + exp)", s)

    def run_bivector_from_rotor_similitude_benchmark(self):
        s = DataStatistics()
        ref = self.reference
        for _ in range(self.trials):
            try:
                c, l = chk.random_generator(ref, self._random, 0.2)
                expected = chk.reference_exp(l)
                rotor = self.space.similitude_from_bivector_isometry_generator_matrix(l)
                recovered = self.space.bivector_from_rotor_similitude(rotor).coefficients_matrix
                err = _relative(chk.reference_exp(recovered @ ref.metric), expected)
                err += _fro(recovered - c) / _fro(c)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Bivector From Rotor Similitude (coefficients + exp)", s)

    def run_is_metric_skew_symmetric_benchmark(self):
        s = DataStatistics()
        sp = self.space
        has_null_pairs = min(sp.positive_dimensions, sp.negative_dimensions) > 0
        for _ in range(self.trials):
            c, l = chk.random_generator(self.reference, self._random, 1.0)
            err = 0.0 if sp.is_metric_skew_symmetric(l) else 1.0
            err += 1.0 if sp.is_metric_skew_symmetric(self._rm(self.n, self.n)) else 0.0
            if has_null_pairs:
                err += 1.0 if sp.is_metric_skew_symmetric(c) else 0.0
            s.add(err)
        self.print_results("IsMetricSkewSymmetric (accept C·M; reject random matrix and raw C)", s)

    def run_similitude_with_normals_benchmark(self):
        s = DataStatistics()
        ref = self.reference
        k = min(self.n, 3)
        scale = 1.5
        for _ in range(self.trials):
            try:
                normals = np.zeros((self.n, k))
                product = np.eye(self.n)
                for c in range(k):
                    normal = chk.random_non_null_normal(ref, self._random, 1e-3)
                    normals[:, c] = normal
                    product = product @ chk.reference_reflection(ref, normal)
                sim = self.space.similitude(normals, scale)
                r = sim.get_similarity_matrix()
                err = _fro(r - scale * product) / (scale * max(1.0, _fro(product)))
                err += chk.isometry_error(ref, r / scale)
                err += abs(sim.scaling_factor - scale)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude With Normals (‖R - s·ΠH(nᵢ)‖)", s)

    def run_random_similitude_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(chk.random_generators_error(self.space, self.reference, self._random))
        self.print_results("Random Generator Contracts (metric-skew, isometry, RandomSimilitude; 10 = exception)", s)

    # ---------------------------------------------------------------------------------- eigenspaces
    def _eigen(self, fn, error_fn, expected_dim: int, title: str, suffix: str):
        s, d = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            try:
                a = self._rm(self.n, self.n)
                s.add(error_fn(a, fn(a)))
            except Exception:  # noqa: BLE001
                s.add(10.0)
            try:
                dm = chk.defective_map(self._random, self.n)
                res = fn(dm)
                err = error_fn(dm, res)
                err += 0.0 if chk.eigenspace_dimension_at(res, 0.5) == expected_dim else 1.0
                d.add(err)
            except Exception:  # noqa: BLE001
                d.add(10.0)
        self.print_results(f"{title} (random maps: {suffix})", s)
        self.print_results(f"{title} (defective map: {suffix})", d)

    def run_standard_eigenspaces_benchmark(self):
        self._eigen(self.space.get_standard_eigenspaces, chk.standard_eigenspace_error, 1, "Standard Eigenspaces", "structure + residual")

    def run_invariant_eigenspaces_benchmark(self):
        self._eigen(self.space.get_invariant_eigenspaces, chk.generalized_eigenspace_error, 2, "Invariant Eigenspaces", "structure + invariance")

    def run_generalized_eigenspaces_benchmark(self):
        self._eigen(self.space.get_generalized_eigenspaces, chk.generalized_eigenspace_error, 2, "Generalized Eigenspaces", "structure + invariance")

    # ---------------------------------------------------------------------------------- accessors
    def run_metric_coordinate_transform_benchmark(self):
        s = DataStatistics()
        lt = self.space.get_metric_coordinate_transform()
        if self.space.is_positive_definite:
            if lt is None or np.shape(lt) != (self.n, self.n):
                err = 1.0
            else:
                lt = np.asarray(lt)
                err = _fro(lt.T @ lt - self.m) / max(1.0, _fro(self.m))
        else:
            err = 0.0 if lt is None else 1.0
        s.add(err)
        self.print_results("Metric Coordinate Transform (LᵀL = M; null if not positive definite)", s)

    def run_metric_matrix_accessor_consistency_benchmark(self):
        s = DataStatistics()
        sp = self.space
        mi = np.asarray(sp.get_metric_matrix_inverse())
        err = _fro(np.asarray(sp.get_metric_matrix()) - sp.metric_matrix)
        err += _fro(mi - sp.metric_matrix_inverse)
        err += _fro(mi - sp.metric_matrix)
        s.add(err)
        self.print_results("Metric Matrix Accessor Consistency", s)

    def run_inverse_pseudoscalar_weight_benchmark(self):
        s = DataStatistics()
        weight = self.space.inverse_pseudoscalar_weight()
        value = self.space.metric_matrix_determinant[2]
        det_inv = 1.0 / value if value != 0.0 else math.inf
        expected = -det_inv if U.reverse_is_negative_of_grade(self.n) else det_inv
        s.add(0.0 if math.isinf(expected) else abs(weight - expected))
        self.print_results("Inverse Pseudoscalar Weight", s)

    def run_same_metric_different_metrics_benchmark(self):
        s = DataStatistics()
        p, q = self.space.positive_dimensions, self.space.negative_dimensions
        other = WittQuadraticSpace.witt(p - 1, q + 1) if p > 0 else WittQuadraticSpace.witt(p + 1, q - 1)
        err = 1.0 if self.space.is_same_metric(other) else 0.0
        err += 0.0 if self.space.is_same_metric(WittQuadraticSpace.witt(p, q)) else 1.0
        s.add(err)
        self.print_results("IsSameMetric (rejects same-dimension other signature, accepts rebuilt copy)", s)

    # ---------------------------------------------------------------------------------- bivectors
    def run_bivector_from_coefficients_matrix_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            biv = self._random_bivector()
            biv2 = self.space.bivector_from_coefficients_matrix(biv.coefficients_matrix)
            s.add(_fro(biv.coefficients_matrix - biv2.coefficients_matrix))
        self.print_results("Bivector From Coefficients Matrix Roundtrip", s)

    def run_bivector_from_isometry_generator_matrix_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            biv = self._random_bivector()
            biv2 = self.space.bivector_from_isometry_generator_matrix(biv.get_isometry_generator_matrix())
            s.add(_fro(biv.coefficients_matrix - biv2.coefficients_matrix))
        self.print_results("Bivector From Isometry Generator Matrix Roundtrip", s)

    def run_bivector_from_outer_product_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            biv = self.space.bivector_from_outer_product(u, v)
            s.add(_fro(biv.coefficients_matrix - (np.outer(u, v) - np.outer(v, u))))
        self.print_results("Bivector From Outer Product", s)

    def run_bivector_from_subspace_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            sub = self.space.random_bivector_subspace(self._random.generator)
            biv = self.space.bivector_from_subspace(sub)
            u, v = sub.basis_matrix[:, 0], sub.basis_matrix[:, 1]
            s.add(_fro(biv.coefficients_matrix - (np.outer(u, v) - np.outer(v, u)) * sub.weight))
        self.print_results("Bivector From Subspace", s)

    def run_bivector_from_subspace_sum_benchmark(self):
        s = DataStatistics()
        g = self._random.generator
        for _ in range(self.trials):
            s1 = self.space.random_bivector_subspace(g)
            s2 = self.space.random_bivector_subspace(g)
            biv = self.space.bivector_from_subspace_sum([s1, s2])
            b1 = self.space.bivector_from_subspace(s1)
            b2 = self.space.bivector_from_subspace(s2)
            s.add(_fro(biv.coefficients_matrix - (b1.coefficients_matrix + b2.coefficients_matrix)))
        self.print_results("Bivector From Subspace Sum", s)

    # ---------------------------------------------------------------------------------- misc
    def run_storage_kind_benchmark(self):
        s = DataStatistics()
        s.add(0.0 if self.space.metric_matrix_kind == QuadraticSpaceMetricMatrixKind.WITT else 1.0)
        self.print_results("Storage Kind Is Witt", s)

    def run_witt_specific_properties_benchmark(self):
        s = DataStatistics()
        sp = self.space
        p, q = sp.positive_dimensions, sp.negative_dimensions
        err = 0.0
        err += p < 0 or q < 0 or p + q == 0
        err += self.n != p + q
        err += sp.null_pair_count != min(p, q)
        err += sp.tail_dimensions != abs(p - q)
        err += sp.euclidean_dimensions != abs(p - q)
        err += sp.tail_sign != (1.0 if p >= q else -1.0)
        err += sp.metric_rank != self.n
        err += sp.metric_entry_scale != 1.0
        try:
            d = np.asarray(sp.to_canonical_space().get_metric_matrix_diagonal())
            err += int(np.sum(d == 1.0)) != p
            err += int(np.sum(d == -1.0)) != q
        except Exception:  # noqa: BLE001
            err += 1.0
        s.add(float(err))
        self.print_results("Witt-Specific Properties (counters for every signature)", s)

    def run_factory_methods_benchmark(self):
        s = DataStatistics()
        W, sp, dim = WittQuadraticSpace, self.space, self.n
        err = 0.0
        e = W.euclidean(dim)
        err += e.dimensions != dim or e.positive_dimensions != dim or e.negative_dimensions != 0
        err += (not e.is_euclidean) or e.null_pair_count != 0
        e_tol = W.euclidean(dim, sp.tolerances)
        err += e_tol.dimensions != dim or not e_tol.is_same_metric(e)
        if dim >= 2:
            m = W.minkowski(dim)
            err += m.dimensions != dim or m.positive_dimensions != dim - 1 or m.negative_dimensions != 1
            err += m.null_pair_count != 1 or m.is_euclidean or m.is_definite
            d = np.asarray(m.to_canonical_space().get_metric_matrix_diagonal())
            err += int(np.sum(d == 1.0)) != dim - 1 or int(np.sum(d == -1.0)) != 1
            m_tol = W.minkowski(dim, sp.tolerances)
            err += not m_tol.is_same_metric(m)
        w = W.witt(sp.positive_dimensions, sp.negative_dimensions)
        err += w.dimensions != dim or not w.is_same_metric(sp)
        err += _fro(w.metric_matrix - sp.metric_matrix) != 0.0
        s.add(float(err))
        self.print_results("Factory Methods", s)

    def run_kernel_determinism_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(chk.kernel_determinism_mismatches(self.space, self.apply_reference_metric, self._random))
        self.print_results("Kernel Determinism (bit mismatches vs documented lane order)", s)

    def run_representation_consistency_benchmark(self):
        sp, ref, n = self.space, self.reference, self.n
        sylvester = sp.to_sylvester_space()
        r = min(sp.positive_dimensions, sp.negative_dimensions)
        canonical = None
        if r == 0:
            canonical = CanonicalQuadraticSpace.euclidean(n) if sp.positive_dimensions > 0 else CanonicalQuadraticSpace.anti_euclidean(n)
        dev_s, dec_s, bit_s = DataStatistics(), DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            try:
                _, l = chk.random_generator(ref, self._random, 0.5)
                rr = chk.reference_exp(l)
                dev = _relative(sp.similitude_from_bivector_isometry_generator_matrix(l).get_similarity_matrix(),
                                sylvester.similitude_from_bivector_isometry_generator_matrix(l).get_similarity_matrix())
                dev += _relative(sp.similitude_from_isometry_matrix(rr, 1.0).get_similarity_matrix(),
                                 sylvester.similitude_from_isometry_matrix(rr, 1.0).get_similarity_matrix())
                dev += _relative(sp.bivector_isometry_generator_matrix_from_rotor_matrix(rr),
                                 sylvester.bivector_isometry_generator_matrix_from_rotor_matrix(rr))
                dev_s.add(dev)
                dec = 0.0
                reflection = chk.reference_reflection(ref, chk.random_non_null_normal(ref, self._random, 0.25))
                dec += 0.0 if sp.is_bivector_exp(rr) == sylvester.is_bivector_exp(rr) else 1.0
                dec += 0.0 if sp.is_bivector_exp(reflection) == sylvester.is_bivector_exp(reflection) else 1.0
                if ref.positive_count > 0 and ref.negative_count > 0:
                    flip = chk.positive_negative_flip_isometry(ref, self._random)
                    dec += 0.0 if sp.is_bivector_exp(flip) == sylvester.is_bivector_exp(flip) else 1.0
                dec_s.add(dec)
                if canonical is not None:
                    bits = 0.0
                    u = chk.random_wide_range_array(self._random, n)
                    v = chk.random_wide_range_array(self._random, n)
                    bits += 0.0 if sp.inner_product(u, v) == canonical.inner_product(u, v) else 1.0
                    basis = self._rm(n, min(n, 4))
                    bits += bit_mismatches(sp.get_metric_gram_matrix(basis), canonical.get_metric_gram_matrix(basis))
                    bits += bit_mismatches(sp.similitude_from_bivector_isometry_generator_matrix(l).reflection_vectors_matrix,
                                           canonical.similitude_from_bivector_isometry_generator_matrix(l).reflection_vectors_matrix)
                    perturbed = l + 1e-3 * self._rm(n, n)
                    bits += bit_mismatches(sp.bivector_coefficients_from_isometry_generator_matrix(perturbed),
                                           canonical.bivector_coefficients_from_isometry_generator_matrix(perturbed))
                    bit_s.add(bits)
            except Exception:  # noqa: BLE001
                dev_s.add(10.0)
                dec_s.add(10.0)
                if canonical is not None:
                    bit_s.add(10.0)
        self.print_results("Witt vs Sylvester equivalent (exp / factorisation / log, relative)", dev_s)
        self.print_results("Witt vs Sylvester equivalent (IsBivectorExp disagreements)", dec_s)
        if canonical is not None:
            self.print_results("Witt without null pairs vs Canonical (bit mismatches)", bit_s)


def run_full_benchmarks(dimensions_list=None, trials: int = 1000, seed: int = 42, verbose: bool = True, min_dimensions: int = 2, max_dimensions: int = 12):
    dims = list(dimensions_list) if dimensions_list is not None else list(range(min_dimensions, max_dimensions + 1))
    results = []
    for n in dims:
        for name, space in get_spaces(n, n):
            results.extend(WittSpaceAccuracyEvaluator(space, name, trials, seed, verbose).run_full_benchmark())
    return results


__all__ = ["WittSpaceAccuracyEvaluator", "run_full_benchmarks"]
