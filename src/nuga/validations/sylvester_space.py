"""Port of ``Validations/Spaces/SylvesterSpaceAccuracyEvaluator.cs``.

Benchmarks whose C# text is identical to ``CanonicalSpaceAccuracyEvaluator`` are reused from
:class:`CanonicalSpaceAccuracyEvaluator`; the metric-relative variants and the Sylvester-only
benchmarks (reference metric, base-space maps, ``Sylvester(M)`` reconstruction, frame rotation,
metric-orthogonal bases, factories, RandomSimilitude) are ported here. Every error is relative to
the exact eigen-data of the test space (``M = Q·diag(λ)·Qᵀ``).
"""

from __future__ import annotations

import math

import numpy as np

from ..kernels import utils as U
from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.quadratic_base import QuadraticSpaceMetricMatrixKind
from ..spaces.sylvester import SylvesterQuadraticSpace as S
from . import quadratic_checks as chk
from .canonical_space import CanonicalSpaceAccuracyEvaluator as _Can
from .statistics import DataStatistics
from .sylvester_spaces import SylvesterEvaluatorBase, run_family, symmetric_congruence


def _fro(a) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)))


def _l2(v) -> float:
    return float(np.linalg.norm(np.ravel(v)))


_TINY = 5e-324


class SylvesterSpaceAccuracyEvaluator(SylvesterEvaluatorBase):
    chk = chk
    # --- verbatim C# matches -------------------------------------------------------------------
    _rv = _Can._rv
    _rm = _Can._rm
    _defective_map = _Can._defective_map
    _random_metric_isometry = _Can._random_metric_isometry
    _random_bivector = _Can._random_bivector
    _eigen = _Can._eigen
    run_distance_norm_relation_benchmark = _Can.run_distance_norm_relation_benchmark
    run_basis_vector_benchmark = _Can.run_basis_vector_benchmark
    run_basis_column_vectors_benchmark = _Can.run_basis_column_vectors_benchmark
    run_anti_isometry_map_robustness_benchmark = _Can.run_anti_isometry_map_robustness_benchmark
    run_similarity_map_ratio_robustness_benchmark = _Can.run_similarity_map_ratio_robustness_benchmark
    run_exp_image_decision_benchmark = _Can.run_exp_image_decision_benchmark
    run_optimal_frame_maps_benchmark = _Can.run_optimal_frame_maps_benchmark
    run_scalar_and_pseudoscalar_benchmark = _Can.run_scalar_and_pseudoscalar_benchmark
    run_subspace_and_vector_benchmark = _Can.run_subspace_and_vector_benchmark
    run_isometry_factorization_stress_benchmark = _Can.run_isometry_factorization_stress_benchmark
    run_identity_similitude_benchmark = _Can.run_identity_similitude_benchmark
    run_bivector_generator_conversion_benchmark = _Can.run_bivector_generator_conversion_benchmark
    run_standard_eigenspaces_benchmark = _Can.run_standard_eigenspaces_benchmark
    run_invariant_eigenspaces_benchmark = _Can.run_invariant_eigenspaces_benchmark
    run_generalized_eigenspaces_benchmark = _Can.run_generalized_eigenspaces_benchmark
    run_ga_text_and_latex_benchmark = _Can.run_ga_text_and_latex_benchmark
    run_same_metric_benchmark = _Can.run_same_metric_benchmark
    run_zero_subspaces_benchmark = _Can.run_zero_subspaces_benchmark
    run_basis_subspaces_benchmark = _Can.run_basis_subspaces_benchmark
    run_subspace_from_rows_columns_enumerable_benchmark = _Can.run_subspace_from_rows_columns_enumerable_benchmark
    run_subspace_from_dictionary_benchmark = _Can.run_subspace_from_dictionary_benchmark
    run_tolerances_validity_benchmark = _Can.run_tolerances_validity_benchmark
    run_basis_subspace_params_benchmark = _Can.run_basis_subspace_params_benchmark
    run_derived_properties_benchmark = _Can.run_derived_properties_benchmark
    run_input_validation_contracts_benchmark = _Can.run_input_validation_contracts_benchmark
    run_storage_path_consistency_benchmark = _Can.run_storage_path_consistency_benchmark
    run_plane_exponential_branches_benchmark = _Can.run_plane_exponential_branches_benchmark
    run_concatenate_bases_benchmark = _Can.run_concatenate_bases_benchmark
    run_isometry_map_rejection_benchmark = _Can.run_isometry_map_rejection_benchmark
    # B3: the deliberate noqa'd override below (scaling the bivector by 1/‖M‖) is the
    # real definition; this dead alias is removed.
    run_vector_from_double_array_benchmark = _Can.run_vector_from_double_array_benchmark

    def benchmarks(self):
        return [
            self.run_metric_matrix_reference_benchmark, self.run_metric_properties_benchmark,
            self.run_metric_matrix_inverse_benchmark, self.run_metric_matrix_determinant_benchmark,
            self.run_inverse_pseudoscalar_weight_benchmark, self.run_inner_product_formula_benchmark,
            self.run_norm_squared_benchmark, self.run_distance_squared_benchmark, self.run_distance_norm_relation_benchmark,
            self.run_null_vector_detection_benchmark, self.run_basis_vector_benchmark, self.run_basis_column_vectors_benchmark,
            self.run_concatenate_bases_benchmark, self.run_metric_weighted_vector_benchmark,
            self.run_metric_weighted_columns_benchmark, self.run_metric_gram_matrix_benchmark,
            self.run_reciprocal_frame_benchmark, self.run_base_space_maps_benchmark,
            self.run_sylvester_reconstruction_benchmark, self.run_to_sylvester_space_benchmark,
            self.run_metric_orthogonal_basis_benchmark, self.run_metric_orthonormality_benchmark,
            self.run_align_bases_benchmark, self.run_isometry_map_benchmark, self.run_isometry_map_rejection_benchmark,
            self.run_anti_isometry_map_benchmark, self.run_anti_isometry_map_robustness_benchmark,
            self.run_similarity_map_ratio_benchmark, self.run_similarity_map_ratio_robustness_benchmark,
            self.run_estimate_similarity_scale_benchmark, self.run_similarity_map_detection_benchmark,
            self.run_exp_image_decision_benchmark, self.run_optimal_frame_rotation_benchmark,
            self.run_optimal_subspace_rotation_benchmark, self.run_optimal_frame_rotation_via_newton_benchmark,
            self.run_optimal_frame_maps_benchmark, self.run_scalar_and_pseudoscalar_benchmark,
            self.run_subspace_and_vector_benchmark, self.run_hyperplane_from_euclidean_normal_benchmark,
            self.run_bivector_subspace_from_matrix_benchmark, self.run_similitude_from_bivector_matrix_benchmark,
            self.run_similitude_from_isometry_matrix_benchmark, self.run_isometry_factorization_stress_benchmark,
            self.run_similitude_from_similarity_matrix_benchmark, self.run_similitude_from_bivector_benchmark,
            self.run_plane_exponential_branches_benchmark, self.run_identity_similitude_benchmark,
            self.run_similitude_with_normals_benchmark, self.run_random_similitude_benchmark,
            self.run_bivector_from_rotor_matrix_roundtrip_benchmark, self.run_bivector_from_rotor_similitude_benchmark,
            self.run_bivector_generator_conversion_benchmark, self.run_standard_eigenspaces_benchmark,
            self.run_invariant_eigenspaces_benchmark, self.run_generalized_eigenspaces_benchmark,
            self.run_metric_coordinate_transform_benchmark, self.run_ga_text_and_latex_benchmark,
            self.run_validity_benchmark, self.run_metric_matrix_accessor_consistency_benchmark,
            self.run_same_metric_benchmark, self.run_same_metric_different_metrics_benchmark,
            self.run_zero_subspaces_benchmark, self.run_basis_subspaces_benchmark,
            self.run_subspace_from_rows_columns_enumerable_benchmark, self.run_subspace_from_dictionary_benchmark,
            self.run_bivector_and_multivector_benchmark, self.run_random_generators_benchmark,
            self.run_random_isometry_generators_benchmark, self.run_storage_kind_benchmark,
            self.run_tolerances_validity_benchmark, self.run_vector_from_double_array_benchmark,
            self.run_basis_subspace_params_benchmark, self.run_derived_properties_benchmark,
            self.run_factory_methods_benchmark, self.run_input_validation_contracts_benchmark,
            self.run_kernel_determinism_benchmark, self.run_storage_path_consistency_benchmark,
        ]

    # ---------------------------------------------------------------------------------- helpers
    @property
    def m(self) -> np.ndarray:
        return self.reference_metric

    def _isometry_error(self, r) -> float:
        m = self.reference_metric
        return _fro(r.T @ m @ r - m) / (self.metric_norm * max(1.0, _fro(r) ** 2))

    def _metric_reflection(self, w) -> np.ndarray:
        mw = self.reference_metric @ w
        return np.eye(self.n) - (2.0 / float(w @ mw)) * np.outer(w, mw)

    def _metric_reflection_product(self, normals) -> np.ndarray:
        result = np.eye(self.n)
        for c in range(normals.shape[1]):
            result = result @ self._metric_reflection(normals[:, c])
        return result

    def _acceptable(self, w, ratio: float) -> bool:
        mw = self.reference_metric @ w
        mn = _l2(mw)
        return abs(float(w @ mw)) >= ratio * _l2(w) * mn and mn > 0.0

    def _random_non_null_normal(self, ratio: float) -> np.ndarray:
        ts, rnd, n = self.test_space, self._random, self.n
        for _ in range(200):
            w = rnd.real_vector(n)
            if self._acceptable(w, ratio):
                return w
        non_radical = ts.positive_indices + ts.negative_indices
        if not non_radical:
            raise RuntimeError("The metric has no non-null direction.")
        for _ in range(200):
            q = ts.eigen_vector(non_radical[rnd.next(len(non_radical))])
            noise = rnd.real_vector(n)
            w = q + noise * (0.3 / _l2(noise))
            if self._acceptable(w, ratio):
                return w
        return ts.eigen_vector(non_radical[rnd.next(len(non_radical))]) * (1.0 if rnd.next(2) == 0 else -1.0)

    def _random_proper_metric_rotation(self) -> np.ndarray:
        q = self._random.orthogonal_matrix(self.n)
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        ts = self.test_space
        l = ts.metric_square_root_factor()
        l_inv = ts.frame @ np.diag([1.0 / math.sqrt(x) for x in ts.eigenvalues])
        return l_inv @ q @ l

    def _scaled_random_bivector(self, scale: float):
        return self.space.random_bivector(self._random.generator) * (scale / self.metric_norm)

    def _off_diagonal_gram_error(self, w) -> float:
        g = w.T @ self.reference_metric @ w
        off = g - np.diag(np.diag(g))
        return _fro(off) / (self.metric_norm * max(_fro(w) ** 2, _TINY))

    @staticmethod
    def _span_residual(projector, w) -> float:
        return _fro(w - projector @ w) / max(_fro(w), _TINY)

    @staticmethod
    def _factory_error(space, expected_diagonal) -> float:
        expected = np.diag(expected_diagonal)
        err = _fro(space.metric_matrix - expected)
        err += 0.0 if space.dimensions == len(expected_diagonal) else 1.0
        err += 0.0 if space.is_diagonal else 1.0
        err += 0.0 if space.is_canonical else 1.0
        return err

    # ---------------------------------------------------------------------------------- metric data
    def run_metric_matrix_reference_benchmark(self):
        s = DataStatistics()
        sp, ref, n = self.space, self.reference_metric, self.n
        m = sp.metric_matrix
        if m.shape != (n, n):
            err = 1.0
        else:
            err = _fro(m - ref) / max(_fro(ref), _TINY)
            err += 0.0 if np.array_equal(m, m.T) else 1.0
            err += _fro(sp.get_metric_matrix() - m)
            diag = sp.get_metric_matrix_diagonal()
            for i in range(n):
                err += abs(diag[i] - m[i, i]) + abs(sp.metric_matrix_diagonal_item(i) - m[i, i])
                for j in range(n):
                    err += abs(sp.metric_matrix_item(i, j) - m[i, j])
        s.add(err)
        self.print_results("Metric Matrix vs Q·diag(λ)·Qᵀ (+ symmetry + accessors)", s)

    def run_metric_properties_benchmark(self):
        s = DataStatistics()
        sp, ref, n, ts = self.space, self.reference_metric, self.n, self.test_space
        tol = 1e-9
        max_abs = U.max_abs(ref)
        is_diagonal = all(abs(ref[i, j]) <= tol * max_abs for i in range(n) for j in range(n) if i != j)
        pattern = None
        if is_diagonal:
            pattern = []
            for i in range(n):
                d = ref[i, i]
                if abs(d - 1.0) <= tol:
                    pattern.append(1)
                elif abs(d + 1.0) <= tol:
                    pattern.append(-1)
                elif abs(d) <= tol:
                    pattern.append(0)
                else:
                    pattern = None
                    break
        prefix_positive = pattern is not None and all(x == 1 for x in pattern[: n - 1])
        is_canonical = pattern is not None
        is_minkowski = pattern is not None and prefix_positive and pattern[n - 1] == -1
        is_galilean = pattern is not None and prefix_positive and pattern[n - 1] == 0
        is_euclidean = pattern is not None and all(x == 1 for x in pattern)
        is_unit = all(abs(abs(x) - 1.0) <= tol for x in ts.eigenvalues if x != 0.0)
        p, q, r = ts.positive_count, ts.negative_count, ts.null_count
        checks = [
            (sp.is_diagonal, is_diagonal), (sp.is_non_diagonal, not is_diagonal), (sp.is_canonical, is_canonical),
            (sp.is_minkowski, is_minkowski), (sp.is_galilean, is_galilean), (sp.is_euclidean, is_euclidean),
            (sp.is_non_euclidean, not is_euclidean), (sp.is_unit_scaling, is_unit),
            (sp.is_positive_definite, q == 0 and r == 0), (sp.is_negative_definite, p == 0 and r == 0),
            (sp.is_definite, r == 0 and (p == 0 or q == 0)), (sp.is_pseudo_euclidean, r == 0),
            (sp.is_degenerate, r > 0), (sp.metric_rank, p + q),
            (sp.metric_matrix_kind, QuadraticSpaceMetricMatrixKind.SYMMETRIC),
        ]
        err = sum(0.0 if bool(a == b) else 1.0 for a, b in checks)
        err += abs(sp.metric_entry_scale - max_abs) / max(max_abs, _TINY)
        eta = np.asarray(sp.base_metric_space.get_metric_matrix_diagonal())
        err += 0.0 if int(np.sum(eta > 0.0)) == p else 1.0
        err += 0.0 if int(np.sum(eta < 0.0)) == q else 1.0
        err += 0.0 if int(np.sum(eta == 0.0)) == r else 1.0
        err += 0.0 if sp.base_metric_space.dimensions == n else 1.0
        s.add(err)
        self.print_results("Metric Properties Consistency (mismatches)", s)

    def run_metric_matrix_inverse_benchmark(self):
        s = DataStatistics()
        m, p, ref = self.space.metric_matrix, self.space.metric_matrix_inverse, self.test_space.reference_metric_inverse
        mn, pn = max(_fro(m), _TINY), max(_fro(p), _TINY)
        err = _fro(p - ref) / max(_fro(ref), _TINY)
        mp, pm = m @ p, p @ m
        err += _fro(mp @ m - m) / (mn * mn * pn) + _fro(pm @ p - p) / (pn * pn * mn)
        err += _fro(mp - mp.T) / (mn * pn) + _fro(pm - pm.T) / (mn * pn)
        s.add(err)
        self.print_results("Metric Matrix Inverse (vs reference + Penrose conditions, relative)", s)

    def run_metric_matrix_determinant_benchmark(self):
        s = DataStatistics()
        ts = self.test_space
        _, log_abs, value = self.space.metric_matrix_determinant
        value_inverse = 1.0 / value if value != 0.0 else math.inf
        if ts.null_count == 0:
            ref_log = sum(math.log(abs(x)) for x in ts.eigenvalues)
            ref_sign = 1 if ts.negative_count % 2 == 0 else -1
            err = abs(log_abs - ref_log) + (0.0 if int(np.sign(value)) == ref_sign else 1.0) + abs(value * value_inverse - 1.0)
        else:
            err = (0.0 if value == 0.0 else 1.0) + (0.0 if math.isinf(value_inverse) else 1.0)
        s.add(err)
        self.print_results("Metric Determinant Data (vs Π λ)", s)

    def run_inverse_pseudoscalar_weight_benchmark(self):
        if self.space.is_degenerate:
            return
        s = DataStatistics()
        prod = 1.0
        for x in self.test_space.eigenvalues:
            prod *= x
        det_inv = 1.0 / prod
        expected = -det_inv if U.reverse_is_negative_of_grade(self.n) else det_inv
        s.add(abs(self.space.inverse_pseudoscalar_weight() - expected) / max(abs(expected), _TINY))
        self.print_results("Inverse Pseudoscalar Weight (relative)", s)

    def run_inner_product_formula_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            expected = float(u @ (self.m @ v))
            s.add(abs(self.space.inner_product(u, v) - expected) / (self.metric_norm * _l2(u) * _l2(v)))
        self.print_results("Inner Product Formula (relative)", s)

    def run_norm_squared_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._rv()
            s.add(abs(self.space.norm_squared(v) - self.space.inner_product(v, v)) / (self.metric_norm * float(v @ v)))
        self.print_results("Norm Squared Consistency (relative)", s)

    def run_distance_squared_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            d = u - v
            expected = float(d @ (self.m @ d))
            s.add(abs(self.space.distance_squared(u, v) - expected) / (self.metric_norm * max(float(d @ d), _TINY)))
        self.print_results("Distance Squared Formula (relative)", s)

    def run_null_vector_detection_benchmark(self):
        s = DataStatistics()
        sp, ts, n = self.space, self.test_space, self.n
        zero_tol, equivalence = sp.tolerances.zero, sp.tolerances.equivalence
        ev = ts.eigenvalues
        dominant = max(range(n), key=lambda i: (abs(ev[i]), -i))
        light, off = ts.light_like_vector(), ts.light_like_vector(1.01)
        for _ in range(self.trials):
            m = 0.0 if sp.is_null_vector(np.zeros(n)) else 1.0
            v = self._rv()
            m += 0.0 if sp.is_null_vector(v / _l2(v) * (0.5 * zero_tol)) else 1.0
            if ev[dominant] != 0.0:
                m += 1.0 if sp.is_null_vector(ts.eigen_vector(dominant) * (2.0 * zero_tol)) else 0.0
            for r in ts.null_indices:
                m += 0.0 if sp.is_null_vector(ts.eigen_vector(r)) else 1.0
            if light is not None and off is not None:
                m += 0.0 if sp.is_null_vector(light) else 1.0
                m += 1.0 if sp.is_null_vector(off) else 0.0
            e = float(v @ v)
            expected = e <= zero_tol * zero_tol or abs(sp.norm_squared(v)) <= equivalence * sp.metric_entry_scale * e
            m += 0.0 if sp.is_null_vector(v) == expected else 1.0
            s.add(m)
        self.print_results("Null Vector Detection (wrong decisions per trial)", s)

    def run_metric_weighted_vector_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._rv()
            s.add(_l2(self.space.get_metric_weighted_vector(v) - self.m @ v) / (self.metric_norm * _l2(v)))
        self.print_results("Metric-Weighted Vector (relative)", s)

    def run_metric_weighted_columns_benchmark(self):
        s, cols = DataStatistics(), min(self.n, 5)
        for _ in range(self.trials):
            b = self._rm(self.n, cols)
            s.add(_fro(self.space.get_metric_weighted_column_vectors(b) - self.m @ b) / (self.metric_norm * _fro(b)))
        self.print_results("Metric-Weighted Columns (relative)", s)

    def run_metric_gram_matrix_benchmark(self):
        s, cols = DataStatistics(), min(self.n, 4)
        for _ in range(self.trials):
            b = self._rm(self.n, cols)
            g = self.space.get_metric_gram_matrix(b)
            err = _fro(g - b.T @ self.m @ b) / (self.metric_norm * _fro(b) ** 2)
            err += 0.0 if _fro(g - g.T) == 0.0 else 1.0
            s.add(err)
        self.print_results("Metric Gram Matrix (relative + exact symmetry)", s)

    def run_reciprocal_frame_benchmark(self):
        if self.space.is_degenerate:
            return
        s, cols = DataStatistics(), min(self.n, 4)
        for _ in range(self.trials):
            a = self._rm(self.n, cols)
            gram = a.T @ self.m @ a
            conditioning = max(1.0, float(np.linalg.cond(gram)))
            rec = self.space.get_reciprocal_frame(a)
            s.add(_fro(a.T @ self.m @ rec - np.eye(cols)) / conditioning)
        self.print_results("Reciprocal Frame (relative to κ(G))", s)

    # ---------------------------------------------------------------------------------- Sylvester maps
    def run_base_space_maps_benchmark(self):
        s = DataStatistics()
        sp, n, ref = self.space, self.n, self.reference_metric
        eta = np.asarray(sp.base_metric_space.get_metric_matrix_diagonal(), dtype=np.float64)
        eta_m = np.diag(eta)
        cond = max(1.0, self.test_space.base_map_condition_squared)
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            err = _l2(sp.map_vector_from_base_space(sp.map_vector_to_base_space(v)) - v) / (_l2(v) * cond)
            tu, tv = sp.map_vector_to_base_space(u), sp.map_vector_to_base_space(v)
            base_inner = 0.0
            for i in range(n):
                base_inner += eta[i] * tu[i] * tv[i]
            err += abs(sp.inner_product(u, v) - base_inner) / (self.metric_norm * _l2(u) * _l2(v) * cond)
            err += _fro(sp.map_bilinear_form_to_base_space(sp.metric_matrix) - eta_m) / (math.sqrt(n) * cond)
            err += _fro(sp.map_bilinear_form_from_base_space(eta_m) - ref) / (_fro(ref) * cond)
            a = self._rm(n, n)
            err += _fro(sp.map_operator_from_base_space(sp.map_operator_to_base_space(a)) - a) / (_fro(a) * cond)
            c = sp.random_bivector(self._random.generator).coefficients_matrix
            err += _fro(sp.map_bivector_from_base_space(sp.map_bivector_to_base_space(c)) - c) / (_fro(c) * cond)
            base_gen = sp.map_bivector_to_base_space(c) @ eta_m
            mapped_gen = sp.map_operator_to_base_space(c @ ref)
            err += _fro(mapped_gen - base_gen) / (max(_fro(base_gen), _fro(c) * self.metric_norm) * cond)
            err += _l2(sp.map_to_diagonal(v) - sp.map_vector_to_base_space(v))
            err += _l2(sp.map_from_diagonal(v) - sp.map_vector_from_base_space(v))
            s.add(err)
        self.print_results("Base-Space Maps (round trips, inner product, bilinear forms, generators)", s)

    def run_sylvester_reconstruction_benchmark(self):
        s, sp, ts = DataStatistics(), self.space, self.test_space
        err = 0.0
        try:
            rebuilt = S.sylvester(sp.get_metric_matrix())
            err += 0.0 if rebuilt.is_same_metric(sp) else 1.0
            err += 0.0 if sp.is_same_metric(rebuilt) else 1.0
            err += _fro(rebuilt.metric_matrix - sp.metric_matrix) / max(_fro(sp.metric_matrix), _TINY)
            eta = np.asarray(rebuilt.base_metric_space.get_metric_matrix_diagonal())
            err += 0.0 if int(np.sum(eta > 0.0)) == ts.positive_count else 1.0
            err += 0.0 if int(np.sum(eta < 0.0)) == ts.negative_count else 1.0
            err += 0.0 if int(np.sum(eta == 0.0)) == ts.null_count else 1.0
            for a, b in ((rebuilt.is_positive_definite, sp.is_positive_definite), (rebuilt.is_negative_definite, sp.is_negative_definite),
                         (rebuilt.is_degenerate, sp.is_degenerate), (rebuilt.is_euclidean, sp.is_euclidean)):
                err += 0.0 if a == b else 1.0
        except Exception:  # noqa: BLE001
            err += 10.0
        s.add(err)
        self.print_results("Sylvester(M) Reconstruction of the Same Metric", s)

    def run_to_sylvester_space_benchmark(self):
        s, sp = DataStatistics(), self.space
        for _ in range(self.trials):
            err = 0.0 if sp.to_sylvester_space() is sp else 1.0
            try:
                u = self._random.orthogonal_matrix(self.n)
                rotated = sp.to_sylvester_space(u)
                expected = u @ self.reference_metric @ u.T
                err += _fro(rotated.metric_matrix - expected) / max(_fro(expected), _TINY)
                err += 0.0 if rotated.metric_rank == sp.metric_rank else 1.0
                err += 0.0 if rotated.is_positive_definite == sp.is_positive_definite else 1.0
            except Exception:  # noqa: BLE001
                err += 10.0
            s.add(err)
        self.print_results("ToSylvesterSpace (identity + rotated frame M' = U·M·Uᵀ)", s)

    def run_metric_orthogonal_basis_benchmark(self):
        evd, mgs, exc = DataStatistics(), DataStatistics(), DataStatistics()
        mgs_tested, k = 0, min(self.n, 3)
        for _ in range(self.trials):
            b = self._rm(self.n, k)
            projector = b @ np.linalg.pinv(b)
            try:
                w = self.space.get_metric_orthogonal_basis(b)
                evd.add(self._off_diagonal_gram_error(w) + self._span_residual(projector, w))
            except Exception:  # noqa: BLE001
                evd.add(10.0)
            try:
                w = self.space.get_metric_orthogonal_basis_via_mgs(b)
                mgs.add(self._off_diagonal_gram_error(w) + self._span_residual(projector, w))
                exc.add(0.0)
                mgs_tested += 1
            except RuntimeError:
                exc.add(1.0 if self.space.is_definite else 0.0)
            except Exception:  # noqa: BLE001
                mgs.add(10.0)
                exc.add(1.0)
                mgs_tested += 1
        self.print_results("GetMetricOrthogonalBasis (diagonal Gram + same span)", evd)
        if mgs_tested > 0:
            self.print_results("GetMetricOrthogonalBasisViaMgs (diagonal Gram + same span)", mgs)
        self.print_results("GetMetricOrthogonalBasisViaMgs (unexpected exception rate)", exc)

    def run_metric_orthonormality_benchmark(self):
        s, k, ref, n = DataStatistics(), min(self.n, 3), self.reference_metric, self.n
        null_threshold = 1e-10 * self.metric_norm
        for _ in range(self.trials):
            ortho = np.array(self._rm(n, k))
            for j in range(k):
                for i in range(j):
                    ci = ortho[:, i].copy()
                    nrm_i = float(ci @ (ref @ ci))
                    if abs(nrm_i) <= null_threshold * float(ci @ ci):
                        continue
                    dot = float(ortho[:, j] @ (ref @ ci))
                    ortho[:, j] -= dot / nrm_i * ortho[:, i]
                cj = ortho[:, j]
                nrm_j = float(cj @ (ref @ cj))
                if abs(nrm_j) > null_threshold * float(cj @ cj):
                    ortho[:, j] *= 1.0 / math.sqrt(abs(nrm_j))
            g = self.space.get_metric_gram_matrix(ortho)
            expected = np.diag([float(np.sign(g[i, i])) if abs(g[i, i]) > 1e-8 else 0.0 for i in range(k)])
            scale = max(1.0, self.metric_norm * _fro(ortho) ** 2)
            err = _fro(g - expected) / scale
            if not self.space.is_degenerate:
                err += 0.0 if self.space.is_metric_pseudo_orthonormal(ortho) else 1.0
            s.add(err)
        self.print_results("Metric Orthonormality (relative)", s)

    def run_align_bases_benchmark(self):
        if not self.space.is_pseudo_euclidean:
            return
        s, n, k = DataStatistics(), self.n, min(self.n, 3)
        frame = self.test_space.pseudo_orthonormal_frame()[:, :k]
        for _ in range(self.trials):
            try:
                source = self._scaled_random_bivector(1.5).exp_as_matrix() @ frame
                target = self._scaled_random_bivector(0.1).exp_as_matrix() @ source
                aligned, mp = self.space.align_bases(source, target)
                aligned, mp = np.asarray(aligned), np.asarray(mp)
                err = float(aligned.shape[0] != n) + float(aligned.shape[1] != k) + float(mp.shape[0] != n)
                # Deviation (see PORTING_NOTES): the Euclidean branch returns the n x n map itself.
                t = mp
                if t.shape[1] != n:
                    err += 1.0
                else:
                    tn = _fro(target)
                    err += self._isometry_error(t) + _fro(aligned - target) / tn + _fro(t @ source - aligned) / tn
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Align Bases (isometry + alignment + mapping error)", s)

    def run_isometry_map_benchmark(self):
        s, sp = DataStatistics(), self.space
        for _ in range(self.trials):
            err = 0.0
            if sp.is_pseudo_euclidean:
                err += 0.0 if sp.is_isometry_map(self._scaled_random_bivector(0.1).exp_as_matrix()) else 0.5
            err += 0.0 if sp.is_isometry_map(self._random_metric_isometry()) else (0.5 if sp.is_pseudo_euclidean else 1.0)
            s.add(err)
        self.print_results("IsIsometryMap on isometries (false-negative rate)", s)

    def run_anti_isometry_map_benchmark(self):
        s, ts, n = DataStatistics(), self.test_space, self.n
        err = 1.0 if self.space.is_anti_isometry_map(-np.eye(n)) else 0.0
        if ts.null_count == 0 and ts.positive_count == ts.negative_count and ts.positive_count > 0:
            swap = np.zeros((n, n))
            for a, b in zip(ts.positive_indices, ts.negative_indices):
                swap[a, b] = swap[b, a] = 1.0
            f = ts.pseudo_orthonormal_frame()
            err += 0.0 if self.space.is_anti_isometry_map(f @ swap @ np.linalg.inv(f)) else 1.0
        s.add(err)
        self.print_results("Anti-Isometry (rejects -I, accepts a ± swap for p = q)", s)

    def run_similarity_map_ratio_benchmark(self):
        s = DataStatistics()
        mf = max(_fro(self.reference_metric), _TINY)
        for _ in range(self.trials):
            scale = 1.0 + self._random.next_double()
            sq = scale * scale
            q = self._random_metric_isometry()
            q_norm_sq = max(1.0, _fro(q) ** 2)
            residual, sigma = self.space.get_similarity_map_ratio(scale * q)
            s.add(residual / (sq * q_norm_sq * mf) + abs(sigma - sq) / sq)
        self.print_results("Similarity Map Ratio (relative residual + |σ-s²|/s²)", s)

    def run_estimate_similarity_scale_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            scale = 1.0 + self._random.next_double()
            sq = scale * scale
            m = scale * self._random_metric_isometry()
            s.add(abs(self.space.estimate_similarity_scale(m) - scale) / scale + abs(self.space.estimate_similarity_scale_squared(m) - sq) / sq)
        self.print_results("Estimate Similarity Scale (|s-est|/s + |s²-est²|/s²)", s)

    def run_similarity_map_detection_benchmark(self):
        s = DataStatistics()
        ok, sigma = self.space.is_similarity_map(2.0 * np.eye(self.n))
        s.add((0.0 if ok else 1.0) + (1.0 if math.isnan(sigma) else abs(sigma - 4.0) / 4.0))
        self.print_results("Similarity Map Detection (2·I, σ = 4)", s)

    def run_optimal_frame_rotation_benchmark(self):
        if not self.space.is_positive_definite:
            return
        s, proper, k = DataStatistics(), DataStatistics(), min(self.n, 5)
        for _ in range(self.trials):
            try:
                a = self._rm(self.n, k)
                b = self._random_proper_metric_rotation() @ a
                r = self.space.get_optimal_frame_rotation_matrix(a, b)
                s.add(self._isometry_error(r) + _fro(r @ a - b) / max(1.0, _fro(b)))
                proper.add(0.0 if np.linalg.det(r) > 0.0 else 1.0)
            except Exception:  # noqa: BLE001
                s.add(10.0)
                proper.add(1.0)
        self.print_results("Optimal Frame Rotation (isometry + reconstruction error)", s)
        self.print_results("Optimal Frame Rotation (improper result rate, det ≤ 0)", proper)

    def run_optimal_subspace_rotation_benchmark(self):
        if not self.space.is_positive_definite:
            return
        s, proper, k = DataStatistics(), DataStatistics(), min(self.n, 3)
        for _ in range(self.trials):
            try:
                a, b = self._rm(self.n, k), self._rm(self.n, k)
                r = self.space.get_optimal_subspace_rotation_matrix(a, b)
                ra = r @ a
                s.add(self._isometry_error(r) + _fro(ra - b @ (np.linalg.pinv(b) @ ra)) / _fro(ra))
                proper.add(0.0 if np.linalg.det(r) > 0.0 else 1.0)
            except Exception:  # noqa: BLE001
                s.add(10.0)
                proper.add(1.0)
        self.print_results("Optimal Subspace Rotation (isometry + span-mapping error)", s)
        self.print_results("Optimal Subspace Rotation (improper result rate, det ≤ 0)", proper)

    # The Newton variant differs from the canonical text only in scaling the bivector by 1/‖M‖
    def run_optimal_frame_rotation_via_newton_benchmark(self):  # noqa: F811
        if not self.space.is_pseudo_euclidean:
            return
        s, proper, k = DataStatistics(), DataStatistics(), min(self.n, 4)
        sp = self.space
        for _ in range(self.trials):
            try:
                err, improper = 0.0, 0.0
                weight = 0.5 if sp.is_euclidean else 1.0
                if sp.is_euclidean:
                    a1, b1 = self._rm(self.n, k), self._rm(self.n, k)
                    r1 = sp.get_optimal_frame_rotation_matrix_via_newton(a1, b1)
                    err += self._isometry_error(r1)
                    improper += 0.0 if np.linalg.det(r1) > 0.0 else weight
                a2 = self._rm(self.n, k)
                b2 = self._scaled_random_bivector(0.1).exp_as_matrix() @ a2
                r2 = sp.get_optimal_frame_rotation_matrix_via_newton(a2, b2)
                err += self._isometry_error(r2) + _fro(r2 @ a2 - b2) / max(1.0, _fro(b2))
                improper += 0.0 if np.linalg.det(r2) > 0.0 else weight
                s.add(err)
                proper.add(improper)
            except Exception:  # noqa: BLE001
                s.add(10.0)
                proper.add(1.0)
        self.print_results("Optimal Frame Rotation via Newton (isometry + reconstruction error)", s)
        self.print_results("Optimal Frame Rotation via Newton (improper result rate, det ≤ 0)", proper)

    # ---------------------------------------------------------------------------------- subspaces
    def run_hyperplane_from_euclidean_normal_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            normal = self._rv()
            hyper = self.space.hyperplane_from_euclidean_normal(normal, 2.0)
            err = 0.0 if hyper.subspace_dimensions == self.n - 1 else 1.0
            err += float(np.sum(np.abs(normal @ hyper.basis_matrix))) / _l2(normal)
            err += abs(hyper.weight - 2.0 * _l2(normal))
            s.add(err)
        self.print_results("Hyperplane From Euclidean Normal", s)

    def run_bivector_subspace_from_matrix_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                biv = self.space.random_bivector_subspace(self._random.generator)
                sub = self.space.bivector_subspace_from_matrix(biv.get_bivector_matrix())
                err = 0.0 if sub.subspace_dimensions == 2 else 1.0
                err += _fro(sub.get_bivector_matrix() - biv.get_bivector_matrix()) / max(abs(biv.weight), _TINY)
                wsq = max(sub.weight * sub.weight, _TINY)
                err += abs(wsq * np.linalg.det(biv.metric_gram_matrix) - biv.magnitude_squared()) / (wsq * self.metric_norm**2)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Bivector Subspace From Matrix (relative)", s)

    # ---------------------------------------------------------------------------------- similitudes
    def run_similitude_from_bivector_matrix_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                l = chk.random_generator(ref, self._random, 0.1)[1]
                sim = self.space.similitude_from_bivector_isometry_generator_matrix(l)
                r = sim.get_similarity_matrix()
                expected = chk.reference_exp(l)
                s.add(_fro(r - expected) / max(1.0, _fro(expected)) + self._isometry_error(r) + abs(sim.scaling_factor - 1.0))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Bivector Isometry Generator Matrix (‖R - exp(L)‖, all signatures)", s)

    def run_similitude_from_isometry_matrix_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                r = chk.reference_exp(chk.random_generator(ref, self._random, 0.1)[1])
                r2 = self.space.similitude_from_isometry_matrix(r, 1.0).get_similarity_matrix()
                s.add(_fro(r - r2) / max(1.0, _fro(r) ** 2))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Isometry Matrix Roundtrip (relative, all signatures)", s)

    def run_similitude_from_similarity_matrix_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                scale = 0.5 + 1.5 * self._random.next_double()
                m = scale * chk.reference_exp(chk.random_generator(ref, self._random, 0.1)[1])
                sim = self.space.similitude_from_similarity_matrix(m)
                s.add(_fro(m - sim.get_similarity_matrix()) / _fro(m) + abs(sim.scaling_factor - scale) / scale)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Similarity Matrix (relative, all signatures)", s)

    def run_similitude_from_bivector_benchmark(self):
        s, scale = DataStatistics(), 1.5
        for _ in range(self.trials):
            try:
                u, v = self._rv(), self._rv()
                sub = self.space.bivector_subspace(u / _l2(u), v / _l2(v), 2.0 / self.metric_norm)
                sim = self.space.similitude_from_bivector(sub, scale)
                r = sim.get_similarity_matrix()
                a, b = sub.basis_matrix[:, 0], sub.basis_matrix[:, 1]
                c = sub.weight * (np.outer(a, b) - np.outer(b, a))
                expo = chk.reference_exp(c @ self.reference_metric)
                s.add(_fro(r - scale * expo) / (scale * max(1.0, _fro(expo))) + abs(sim.scaling_factor - scale))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Bivector Subspace (‖R - s·exp(CM)‖)", s)

    def run_similitude_with_normals_benchmark(self):
        s, k, scale = DataStatistics(), min(self.n, 3), 1.5
        for _ in range(self.trials):
            try:
                normals = np.column_stack([self._random_non_null_normal(1e-3) for _ in range(k)])
                product = self._metric_reflection_product(normals)
                sim = self.space.similitude(normals, scale)
                r = sim.get_similarity_matrix()
                err = _fro(r - scale * product) / (scale * max(1.0, _fro(product)))
                err += self._isometry_error(r / scale) + abs(sim.scaling_factor - scale)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude With Normals (‖R - s·ΠH(nᵢ)‖)", s)

    def run_random_similitude_benchmark(self):
        ts = self.test_space
        rank = ts.positive_count + ts.negative_count
        if rank == 0:
            return
        s, scale, ref = DataStatistics(), 1.5, self.reference_metric
        for _ in range(self.trials):
            try:
                k = self._random.next_in(1, rank + 1)
                sim = self.space.random_similitude(self._random.generator, k, scale)
                m = sim.get_similarity_matrix()
                r = m / scale
                err = _fro(m.T @ ref @ m - scale * scale * ref) / (scale * scale * max(1.0, _fro(r) ** 2) * self.metric_norm)
                err += (0.0 if sim.count == k else 1.0) + abs(sim.scaling_factor - scale)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("RandomSimilitude (SᵀMS = s²M, k ≤ rank M, relative; 10 = exception)", s)
        if rank < self.n:
            rejection = DataStatistics()
            try:
                self.space.random_similitude(self._random.generator, rank + 1, scale)
                rejection.add(1.0)
            except ValueError:
                rejection.add(0.0)
            except Exception:  # noqa: BLE001
                rejection.add(1.0)
            self.print_results("RandomSimilitude rejects k > rank M", rejection)

    def run_bivector_from_rotor_matrix_roundtrip_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s, p = DataStatistics(), ref.radical_projector
        for _ in range(self.trials):
            try:
                c, l = chk.random_generator(ref, self._random, 0.05)
                r = chk.reference_exp(l)
                rec = self.space.bivector_from_rotor_matrix(r).coefficients_matrix
                err = _fro(chk.reference_exp(rec @ self.reference_metric) - r) / _fro(r)
                err += _fro(rec - (c - p @ c @ p)) / _fro(c)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Bivector From Rotor Matrix Roundtrip (relative, all signatures)", s)

    def run_bivector_from_rotor_similitude_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        es, ls, p = DataStatistics(), DataStatistics(), ref.radical_projector
        for _ in range(self.trials):
            c, l = chk.random_generator(ref, self._random, 0.05)
            expected = chk.reference_exp(l)
            try:
                sim = self.space.similitude_from_bivector_coefficients_matrix(c)
                es.add(_fro(sim.get_similarity_matrix() - expected) / _fro(expected) + abs(sim.scaling_factor - 1.0))
                rec = self.space.bivector_from_rotor_similitude(sim).coefficients_matrix
                err = _fro(chk.reference_exp(rec @ self.reference_metric) - expected) / _fro(expected)
                err += _fro(rec - (c - p @ c @ p)) / _fro(c)
                ls.add(err)
            except Exception:  # noqa: BLE001
                es.add(10.0)
                ls.add(10.0)
        self.print_results("Similitude From Bivector Coefficients Matrix (‖R - exp(CM)‖, relative)", es)
        self.print_results("Bivector From Rotor Similitude (coefficients + exp roundtrip, relative)", ls)

    # ---------------------------------------------------------------------------------- accessors
    def run_metric_coordinate_transform_benchmark(self):
        s = DataStatistics()
        lt = self.space.get_metric_coordinate_transform()
        ref = self.reference_metric
        if self.space.is_positive_definite:
            err = 1.0 if lt is None or np.shape(lt) != (self.n, self.n) else _fro(lt.T @ lt - ref) / _fro(ref)
        else:
            err = 0.0 if lt is None else 1.0
        s.add(err)
        self.print_results("Metric Coordinate Transform (LᵀL = M; null if not positive definite)", s)

    def run_validity_benchmark(self):
        s = DataStatistics()
        s.add((0.0 if self.space.is_valid() else 1.0) + (0.0 if self.space.base_metric_space.is_valid() else 1.0))
        self.print_results("Validity (space + base space)", s)

    def run_metric_matrix_accessor_consistency_benchmark(self):
        s, sp = DataStatistics(), self.space
        s.add(_fro(sp.get_metric_matrix() - sp.metric_matrix) + _fro(sp.get_metric_matrix_inverse() - sp.metric_matrix_inverse))
        self.print_results("Metric Matrix Accessor Consistency", s)

    def run_same_metric_different_metrics_benchmark(self):
        s, err, ref = DataStatistics(), 0.0, self.reference_metric
        try:
            err += 1.0 if self.space.is_same_metric(S.sylvester(1.5 * ref)) else 0.0
            err += 1.0 if self.space.is_same_metric(S.sylvester(-1.0 * ref)) else 0.0
            err += 0.0 if self.space.is_same_metric(S.sylvester(ref)) else 1.0
        except Exception:  # noqa: BLE001
            err += 10.0
        s.add(err)
        self.print_results("IsSameMetric (rejects 1.5·M and -M, accepts a rebuilt copy)", s)

    def run_bivector_and_multivector_benchmark(self):
        s, sp, g = DataStatistics(), self.space, self._random.generator
        for _ in range(self.trials):
            err = _fro(sp.zero_bivector().coefficients_matrix)
            u = sp.random_vector(g).basis_matrix[:, 0]
            v = sp.random_vector(g).basis_matrix[:, 0]
            wedge = np.outer(u, v) - np.outer(v, u)
            err += _fro(sp.bivector_from_outer_product(u, v).coefficients_matrix - wedge) / max(_fro(wedge), _TINY)
            sub = sp.bivector_subspace(u, v)
            a, b = sub.basis_matrix[:, 0], sub.basis_matrix[:, 1]
            expected = sub.weight * (np.outer(a, b) - np.outer(b, a))
            scale = max(_fro(expected), _TINY)
            err += _fro(sp.bivector_from_subspace(sub).coefficients_matrix - expected) / scale
            err += _fro(sp.bivector_from_subspace_sum([sub, sub]).coefficients_matrix - 2.0 * expected) / scale
            if self.n == 2:
                err += 0.0 if sp.bivector_subspace_2d(2.0).subspace_dimensions == 2 else 1.0
            if self.n == 3:
                err += 0.0 if sp.bivector_subspace_3d(1.0, 2.0, 3.0).subspace_dimensions == 2 else 1.0
                err += 0.0 if sp.trivector_3d(5.0).subspace_dimensions == 3 else 1.0
            s.add(err)
        self.print_results("Bivector & Multivector Construction (relative coefficient deviations)", s)

    def run_random_generators_benchmark(self):
        s, sp, g = DataStatistics(), self.space, self._random.generator
        for _ in range(self.trials):
            err = 0.0 if sp.random_scalar(g).subspace_dimensions == 0 else 1.0
            err += 0.0 if sp.random_vector(g).subspace_dimensions == 1 else 1.0
            if self.n >= 2:
                err += 0.0 if sp.random_bivector_subspace(g).subspace_dimensions == 2 else 1.0
            err += 0.0 if sp.random_hyperplane(g).subspace_dimensions == self.n - 1 else 1.0
            k = min(self.n, 3)
            err += 0.0 if sp.random_subspace(k, g).subspace_dimensions == k else 1.0
            s.add(err)
        self.print_results("Random Generators", s)

    def run_random_isometry_generators_benchmark(self):
        s, sp, ref = DataStatistics(), self.space, self.reference_metric
        for _ in range(self.trials):
            try:
                l = sp.random_bivector_isometry_generator_matrix(self._random.generator)
                ml = ref @ l
                err = _fro(ml + ml.T) / (self.metric_norm * max(_fro(l), _TINY))
                err += 0.0 if sp.is_metric_skew_symmetric(l) else 1.0
                r = sp.random_orthonormal_matrix(self._random.generator)
                err += self._isometry_error(r) + (0.0 if sp.is_isometry_map(r) else 1.0)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Random Isometry Generator / Orthonormal Matrix (metric-skew + isometry)", s)

    def run_storage_kind_benchmark(self):
        s = DataStatistics()
        s.add(0.0 if self.space.metric_matrix_kind == QuadraticSpaceMetricMatrixKind.SYMMETRIC else 1.0)
        self.print_results("Storage Kind Is Symmetric", s)

    def run_factory_methods_benchmark(self):
        s, n, err = DataStatistics(), self.n, 0.0
        try:
            fe = self._factory_error
            err += fe(S.euclidean(n), [1.0] * n)
            err += fe(S.euclidean(n, self.space.tolerances), [1.0] * n)
            p = max(1, n // 2)
            err += fe(S.semi_euclidean(p, n - p), [1.0 if i < p else -1.0 for i in range(n)])
            mink = [1.0 if i < n - 1 else -1.0 for i in range(n)]
            err += fe(S.minkowski(n), mink)
            err += fe(S.minkowski(n, self.space.tolerances), mink)
            err += fe(S.lorentzian(n), [1.0 if i == 0 else -1.0 for i in range(n)])
            err += fe(S.galilean(n), [1.0 if i < n - 1 else 0.0 for i in range(n)])
            diagonal = [0.0 if i % 3 == 2 else (1.0 if i % 2 == 0 else -1.0) for i in range(n)]
            err += fe(S.diagonal(diagonal), diagonal)
            err += 0.0 if S.minkowski(n).is_minkowski else 1.0
            err += 0.0 if S.galilean(n).is_galilean else 1.0
            err += 0.0 if S.euclidean(n).is_euclidean else 1.0
            frame = self._random.orthogonal_matrix(n)
            base = CanonicalQuadraticSpace.minkowski(n)
            rotated = S.sylvester(base, frame)
            expected = symmetric_congruence(frame, list(base.get_metric_matrix_diagonal()))
            err += _fro(rotated.metric_matrix - expected) / _fro(expected)
        except Exception:  # noqa: BLE001
            err += 10.0
        s.add(err)
        self.print_results("Factory Methods (exact metric matrices)", s)

    def run_kernel_determinism_benchmark(self):
        s, n = DataStatistics(), self.n
        metric = np.asarray(self.space.metric_matrix, dtype=np.float64)

        def apply_metric(x):
            return np.array([chk.lane_dot(metric[:, i], x) for i in range(n)])

        for _ in range(self.trials):
            s.add(chk.kernel_determinism_mismatches(self.space, apply_metric, self._random))
        self.print_results("Kernel Determinism (bit mismatches vs documented lane order)", s)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    return run_family(SylvesterSpaceAccuracyEvaluator, dimensions_list, trials, seed, verbose)


__all__ = ["SylvesterSpaceAccuracyEvaluator", "run_full_benchmarks"]
