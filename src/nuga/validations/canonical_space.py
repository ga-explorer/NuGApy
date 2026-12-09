"""Port of ``Validations/Spaces/CanonicalSpaceAccuracyEvaluator.cs``.

One evaluator per named diagonal (canonical) space from :func:`canonical_spaces.get_spaces`.
Benchmarks run in the C# ``RunFullBenchmark`` order and keep the C# result titles. The
representation-consistency benchmark compares against ``SylvesterQuadraticSpace.diagonal(η)``
and is skipped while the Sylvester family is not available.
"""

from __future__ import annotations

import math

import numpy as np

from ..kernels import utils as U
from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.quadratic_base import QuadraticSpaceMetricMatrixKind
from . import quadratic_checks as chk
from .canonical_spaces import CanonicalEvaluatorBase, get_spaces
from .statistics import DataStatistics


def _fro(a) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)))


def bit_mismatches(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return 1.0 + max(a.size, b.size)
    return float(np.sum(a != b))


class CanonicalSpaceAccuracyEvaluator(CanonicalEvaluatorBase):
    chk = chk

    def benchmarks(self):
        return [
            self.run_metric_properties_benchmark,
            self.run_metric_matrix_diagonal_benchmark,
            self.run_metric_matrix_inverse_benchmark,
            self.run_metric_matrix_determinant_benchmark,
            self.run_inner_product_formula_benchmark,
            self.run_norm_squared_benchmark,
            self.run_distance_squared_benchmark,
            self.run_distance_norm_relation_benchmark,
            self.run_null_vector_detection_benchmark,
            self.run_basis_vector_benchmark,
            self.run_basis_column_vectors_benchmark,
            self.run_concatenate_bases_benchmark,
            self.run_metric_weighted_vector_benchmark,
            self.run_metric_weighted_columns_benchmark,
            self.run_metric_gram_matrix_benchmark,
            self.run_reciprocal_frame_benchmark,
            self.run_metric_orthonormality_benchmark,
            self.run_align_bases_benchmark,
            self.run_isometry_map_benchmark,
            self.run_isometry_map_rejection_benchmark,
            self.run_anti_isometry_map_benchmark,
            self.run_anti_isometry_map_robustness_benchmark,
            self.run_similarity_map_ratio_benchmark,
            self.run_similarity_map_ratio_robustness_benchmark,
            self.run_estimate_similarity_scale_benchmark,
            self.run_exp_image_decision_benchmark,
            self.run_optimal_frame_rotation_benchmark,
            self.run_optimal_subspace_rotation_benchmark,
            self.run_optimal_frame_rotation_via_newton_benchmark,
            self.run_optimal_frame_maps_benchmark,
            self.run_scalar_and_pseudoscalar_benchmark,
            self.run_subspace_and_vector_benchmark,
            self.run_hyperplane_from_euclidean_normal_benchmark,
            self.run_bivector_subspace_from_matrix_benchmark,
            self.run_similitude_from_bivector_matrix_benchmark,
            self.run_similitude_from_isometry_matrix_benchmark,
            self.run_isometry_factorization_stress_benchmark,
            self.run_similitude_from_similarity_matrix_benchmark,
            self.run_similitude_from_bivector_benchmark,
            self.run_plane_exponential_branches_benchmark,
            self.run_identity_similitude_benchmark,
            self.run_bivector_from_rotor_matrix_roundtrip_benchmark,
            self.run_bivector_from_rotor_similitude_benchmark,
            self.run_bivector_generator_conversion_benchmark,
            self.run_standard_eigenspaces_benchmark,
            self.run_invariant_eigenspaces_benchmark,
            self.run_generalized_eigenspaces_benchmark,
            self.run_metric_coordinate_transform_benchmark,
            self.run_ga_text_and_latex_benchmark,
            self.run_validity_and_matrix_items_benchmark,
            self.run_metric_matrix_accessor_consistency_benchmark,
            self.run_inverse_pseudoscalar_weight_benchmark,
            self.run_same_metric_benchmark,
            self.run_similarity_map_detection_benchmark,
            self.run_zero_subspaces_benchmark,
            self.run_basis_subspaces_benchmark,
            self.run_subspace_from_rows_columns_enumerable_benchmark,
            self.run_subspace_from_dictionary_benchmark,
            self.run_bivector_and_multivector_benchmark,
            self.run_random_generators_benchmark,
            self.run_random_generator_contracts_benchmark,
            self.run_storage_kind_benchmark,
            self.run_tolerances_validity_benchmark,
            self.run_vector_from_double_array_benchmark,
            self.run_basis_subspace_params_benchmark,
            self.run_similitude_with_normals_benchmark,
            self.run_derived_properties_benchmark,
            self.run_same_metric_different_metrics_benchmark,
            self.run_input_validation_contracts_benchmark,
            self.run_kernel_determinism_benchmark,
            self.run_storage_path_consistency_benchmark,
            self.run_representation_consistency_benchmark,
        ]

    # ------------------------------------------------------------------------------- helpers
    @property
    def diag(self) -> np.ndarray:
        return np.asarray(self.space.metric_matrix_diagonal, dtype=np.float64)

    @property
    def m(self) -> np.ndarray:
        return np.asarray(self.space.metric_matrix, dtype=np.float64)

    def _rv(self, n=None):
        return self._random.real_vector(self.n if n is None else n)

    def _rm(self, rows, cols):
        return self._random.real_matrix(rows, cols)

    def _isometry_error(self, r) -> float:
        m = self.m
        return _fro(r.T @ m @ r - m) / max(1.0, _fro(r) ** 2)

    def _metric_reflection(self, w) -> np.ndarray:
        mw = self.m @ w
        q = float(w @ mw)
        return np.eye(self.n) - (2.0 / q) * np.outer(w, mw)

    def _random_non_null_normal(self, ratio: float) -> np.ndarray:
        for _ in range(1000):
            w = self._rv()
            e = float(w @ w)
            if e > 0.0 and abs(self.space.norm_squared(w)) >= ratio * e:
                return w
        for i in range(self.n):
            if self.space.metric_matrix_diagonal_item(i) != 0.0:
                return np.asarray(self.space.basis_vector(i), dtype=np.float64)
        raise RuntimeError("The metric has no non-null direction.")

    def _random_metric_isometry(self) -> np.ndarray:
        result = np.eye(self.n)
        for _ in range(min(self.n, 3)):
            result = result @ self._metric_reflection(self._random_non_null_normal(0.5))
        return result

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

    def _random_bivector(self):
        return self.space.random_bivector(self._random.generator)

    # =========================================================================== metric data
    def run_metric_properties_benchmark(self):
        sp, diag, tol, n = self.space, self.diag, self.space.tolerances, self.n
        s = DataStatistics()
        err = 0.0 if sp.is_diagonal else 1.0
        err += 0.0 if sp.is_euclidean == bool(np.all(np.abs(diag - 1.0) < tol.equivalence)) else 1.0
        if n >= 2:
            head_one = bool(np.all(np.abs(diag[: n - 1] - 1.0) < tol.equivalence))
            minkowski = head_one and abs(diag[n - 1] + 1.0) < tol.equivalence
            galilean = head_one and abs(diag[n - 1]) < tol.equivalence
            err += 0.0 if sp.is_minkowski == minkowski else 1.0
            err += 0.0 if sp.is_galilean == galilean else 1.0
        all_pos = bool(np.all(diag > tol.zero))
        all_neg = bool(np.all(diag < -tol.zero))
        rank = int(np.sum(np.abs(diag) > tol.zero))
        err += 0.0 if sp.is_positive_definite == all_pos else 1.0
        err += 0.0 if sp.is_negative_definite == all_neg else 1.0
        err += 0.0 if sp.is_definite == (all_pos or all_neg) else 1.0
        err += 0.0 if sp.is_pseudo_euclidean == (rank == n) else 1.0
        err += 0.0 if sp.metric_rank == rank else 1.0
        err += abs(sp.metric_entry_scale - (1.0 if rank > 0 else 0.0))
        det = sp.metric_matrix_determinant[2]
        err += 0.0 if sp.is_degenerate == (abs(det) < tol.rank) else 1.0
        err += 0.0 if sp.is_non_euclidean == (not sp.is_euclidean) else 1.0
        err += 0.0 if sp.is_non_euclidean_diagonal == (sp.is_diagonal and not sp.is_euclidean) else 1.0
        err += 0.0 if sp.is_non_diagonal is False else 1.0
        s.add(err)
        self.print_results("Metric Properties Consistency", s)

    def run_metric_matrix_diagonal_benchmark(self):
        s = DataStatistics()
        m, diag, n = self.m, self.diag, self.n
        err = 0.0 if m.shape == (n, n) else 1.0
        for i in range(n):
            for j in range(n):
                err += abs(m[i, j] - (diag[i] if i == j else 0.0))
        s.add(err)
        self.print_results("Metric Matrix Diagonal Structure", s)

    def run_metric_matrix_inverse_benchmark(self):
        s = DataStatistics()
        m = self.m
        p = np.asarray(self.space.metric_matrix_inverse, dtype=np.float64)
        if not self.space.is_degenerate:
            err = _fro(m @ p - np.eye(self.n))
        else:
            mp, pm = m @ p, p @ m
            err = _fro(mp @ m - m) + _fro(pm @ p - p) + _fro(mp - mp.T) + _fro(pm - pm.T)
        s.add(err)
        self.print_results("Metric Matrix Inverse (inverse / Penrose conditions)", s)

    def run_metric_matrix_determinant_benchmark(self):
        s = DataStatistics()
        _, log_abs, value = self.space.metric_matrix_determinant
        value_inverse = 1.0 / value if value != 0.0 else math.inf
        expected = float(np.linalg.det(self.m))
        err = abs(value - expected)
        if abs(expected) > self.space.tolerances.zero:
            err += abs(value_inverse - 1.0 / expected)
            err += abs(log_abs - math.log(abs(expected)))
        elif not math.isinf(value_inverse):
            err += 1.0
        s.add(err)
        self.print_results("Metric Determinant Data", s)

    def run_inner_product_formula_benchmark(self):
        s = DataStatistics()
        diag = self.diag
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            expected = 0.0
            for i in range(self.n):
                expected += u[i] * v[i] * diag[i]
            s.add(abs(self.space.inner_product(u, v) - expected))
        self.print_results("Inner Product Formula", s)

    def run_norm_squared_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._rv()
            s.add(abs(self.space.norm_squared(v) - self.space.inner_product(v, v)))
        self.print_results("Norm Squared Consistency", s)

    def run_distance_squared_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            d = u - v
            s.add(abs(self.space.distance_squared(u, v) - self.space.inner_product(d, d)))
        self.print_results("Distance Squared Formula", s)

    def run_distance_norm_relation_benchmark(self):
        s = DataStatistics()
        sp = self.space
        for _ in range(self.trials):
            u, v = self._rv(), self._rv()
            d_err = abs(sp.distance(u, v) - math.sqrt(abs(sp.distance_squared(u, v))))
            n_err = abs(sp.norm(u) - math.sqrt(abs(sp.norm_squared(u))))
            s.add(d_err + n_err)
        self.print_results("Distance/Norm Relation", s)

    def run_null_vector_detection_benchmark(self):
        s = DataStatistics()
        sp, diag, n = self.space, self.diag, self.n
        zero_tol, equivalence = sp.tolerances.zero, sp.tolerances.equivalence
        positive = next((i for i in range(n) if diag[i] > 0.0), -1)
        negative = next((i for i in range(n) if diag[i] < 0.0), -1)
        non_radical = next((i for i in range(n) if diag[i] != 0.0), -1)
        radicals = [i for i in range(n) if diag[i] == 0.0]
        for _ in range(self.trials):
            m = 0.0 if sp.is_null_vector(np.zeros(n)) else 1.0
            v = self._rv()
            m += 0.0 if sp.is_null_vector(v / np.linalg.norm(v) * (0.5 * zero_tol)) else 1.0
            if non_radical >= 0:
                tiny = np.zeros(n)
                tiny[non_radical] = 2.0 * zero_tol
                m += 1.0 if sp.is_null_vector(tiny) else 0.0
            for r in radicals:
                m += 0.0 if sp.is_null_vector(sp.basis_vector(r)) else 1.0
            if positive >= 0 and negative >= 0:
                light = np.zeros(n)
                light[positive] = light[negative] = 1.0
                m += 0.0 if sp.is_null_vector(light) else 1.0
                off = np.zeros(n)
                off[positive], off[negative] = 1.0, 1.01
                m += 1.0 if sp.is_null_vector(off) else 0.0
            e = float(v @ v)
            expected = e <= zero_tol * zero_tol or abs(sp.norm_squared(v)) <= equivalence * sp.metric_entry_scale * e
            m += 0.0 if sp.is_null_vector(v) == expected else 1.0
            s.add(m)
        self.print_results("Null Vector Detection (wrong decisions per trial)", s)

    # =========================================================================== bases
    def run_basis_vector_benchmark(self):
        s = DataStatistics()
        err = 0.0
        for i in range(self.n):
            e = np.asarray(self.space.basis_vector(i), dtype=np.float64)
            err += 0.0 if e.shape[0] == self.n else 1.0
            for j in range(self.n):
                err += abs(e[j] - (1.0 if j == i else 0.0))
        s.add(err)
        self.print_results("Basis Vector Structure", s)

    def run_basis_column_vectors_benchmark(self):
        s = DataStatistics()
        indices = list(range(min(self.n, 3)))
        mat = np.asarray(self.space.basis_column_vectors(indices), dtype=np.float64)
        err = (0.0 if mat.shape[0] == self.n else 1.0) + (0.0 if mat.shape[1] == len(indices) else 1.0)
        for c, idx in enumerate(indices):
            for r in range(self.n):
                err += abs(mat[r, c] - (1.0 if r == idx else 0.0))
        s.add(err)
        self.print_results("Basis Column Vectors Structure", s)

    def run_concatenate_bases_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            subs = [self.space.subspace(self._random.orthogonal_matrix(self.n, k), 1.0, True) for k in range(1, min(self.n, 4) + 1)]
            combined = self.space.concatenate_bases(*subs)
            err, offset = 0.0, 0
            for sub in subs:
                k = sub.subspace_dimensions
                err += float(np.sum(np.abs(combined[:, offset : offset + k] - sub.basis_matrix)))
                offset += k
            s.add(err)
        self.print_results("Concatenate Bases", s)

    def run_metric_weighted_vector_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._rv()
            s.add(float(np.linalg.norm(self.space.get_metric_weighted_vector(v) - self.m @ v)))
        self.print_results("Metric-Weighted Vector", s)

    def run_metric_weighted_columns_benchmark(self):
        s = DataStatistics()
        cols = min(self.n, 5)
        for _ in range(self.trials):
            b = self._rm(self.n, cols)
            s.add(_fro(self.space.get_metric_weighted_column_vectors(b) - self.m @ b))
        self.print_results("Metric-Weighted Columns", s)

    def run_metric_gram_matrix_benchmark(self):
        s = DataStatistics()
        cols = min(self.n, 4)
        for _ in range(self.trials):
            b = self._rm(self.n, cols)
            s.add(_fro(self.space.get_metric_gram_matrix(b) - b.T @ self.m @ b))
        self.print_results("Metric Gram Matrix", s)

    def run_reciprocal_frame_benchmark(self):
        if self.space.is_degenerate:
            return
        s = DataStatistics()
        cols = min(self.n, 4)
        for _ in range(self.trials):
            a = self._rm(self.n, cols)
            rec = self.space.get_reciprocal_frame(a)
            s.add(_fro(a.T @ self.m @ rec - np.eye(cols)))
        self.print_results("Reciprocal Frame", s)

    def run_metric_orthonormality_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        k = min(ref.rank, 3)
        metric = ref.metric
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
            gram = self.space.get_metric_gram_matrix(ortho)
            err = _fro(gram - np.diag(signs)) / max(1.0, _fro(ortho) ** 2)
            if not null_pivot:
                err += 0.0 if self.space.is_metric_pseudo_orthonormal(ortho) else 1.0
                err += 0.0 if self.space.is_metric_orthonormal(ortho) == bool(np.all(signs > 0.0)) else 1.0
                perturbed = ortho.copy()
                perturbed[:, 0] *= 1.01
                err += 1.0 if self.space.is_metric_pseudo_orthonormal(perturbed) else 0.0
                err += 1.0 if self.space.is_metric_orthonormal(perturbed) else 0.0
            s.add(err)
        self.print_results("Metric Orthonormality (reference Gram–Schmidt; Gram + both predicates, accept and reject)", s)

    def run_align_bases_benchmark(self):
        if not self.space.is_pseudo_euclidean:
            return
        s = DataStatistics()
        n, k = self.n, min(self.n, 3)
        for _ in range(self.trials):
            try:
                source = (self._random_bivector() * 1.5).exp_as_matrix()[:, :k]
                target = (self._random_bivector() * 0.1).exp_as_matrix() @ source
                aligned, mp = self.space.align_bases(source, target)
                aligned, mp = np.asarray(aligned), np.asarray(mp)
                err = 0.0
                err += 0.0 if aligned.shape[0] == n else 1.0
                err += 0.0 if aligned.shape[1] == k else 1.0
                err += 0.0 if mp.shape[0] == n else 1.0
                # Deviation (see PORTING_NOTES): the Euclidean branch returns the n x n map S itself
                # (aligned = S·source), so it is scored directly rather than read as reflection normals.
                t = mp
                if t.shape[1] != n:
                    err += 1.0
                else:
                    tn = _fro(target)
                    err += self._isometry_error(t)
                    err += _fro(aligned - target) / tn
                    err += _fro(t @ source - aligned) / tn
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Align Bases (isometry + alignment + mapping error)", s)

    # =========================================================================== isometries
    def run_isometry_map_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        for _ in range(self.trials):
            rotor = chk.reference_exp(chk.random_generator(ref, self._random, 0.5)[1])
            reflections = chk.random_reflection_product(ref, self._random, 1 + self._random.next(min(3, ref.rank)), 0.25)
            permutation = chk.signed_permutation_isometry(ref, self._random)
            err = 0.0 if self.space.is_isometry_map(rotor) else 1.0
            err += 0.0 if self.space.is_isometry_map(reflections) else 1.0
            err += 0.0 if self.space.is_isometry_map(permutation) else 1.0
            err += 1.0 if self.space.is_isometry_map((1.0 + 1e-3) * rotor) else 0.0
            s.add(err)
        self.print_results("IsIsometryMap (accepts exp / reflections / permutations, rejects (1+1e-3)·R)", s)

    def run_isometry_map_rejection_benchmark(self):
        if self.reference.rank == 0:
            return
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(1.0 if self.space.is_isometry_map(self._rm(self.n, self.n)) else 0.0)
        self.print_results("IsIsometryMap on random matrix (false-positive)", s)

    def run_anti_isometry_map_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        identity = np.eye(self.n)
        err = 1.0 if self.space.is_anti_isometry_map(-1.0 * identity) else 0.0
        err += 1.0 if self.space.is_anti_isometry_map(identity) else 0.0
        if ref.positive_count == ref.negative_count:
            swap = np.zeros((self.n, self.n))
            for a, b in zip(ref.positive_axes, ref.negative_axes):
                swap[a, b] = swap[b, a] = 1.0
            for z in ref.radical_axes:
                swap[z, z] = 1.0
            err += 0.0 if self.space.is_anti_isometry_map(swap) else 1.0
            err += 1.0 if self.space.is_isometry_map(swap) else 0.0
        s.add(err)
        self.print_results("Anti-Isometry (rejects ±I, accepts the ± axis swap for p = q)", s)

    def run_anti_isometry_map_robustness_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                self.space.is_anti_isometry_map(self._rm(self.n, self.n))
                s.add(0.0)
            except Exception:  # noqa: BLE001
                s.add(1.0)
        self.print_results("Anti-Isometry Robustness (exception rate)", s)

    def run_similarity_map_ratio_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            scale = 1.0 + self._random.next_double()
            sq = scale * scale
            q = self._random_metric_isometry()
            q_norm_sq = max(1.0, _fro(q) ** 2)
            residual, sigma = self.space.get_similarity_map_ratio(scale * q)
            s.add(residual / (sq * q_norm_sq) + abs(sigma - sq) / sq)
        self.print_results("Similarity Map Ratio (relative residual + |σ-scale²|/scale²)", s)

    def run_similarity_map_ratio_robustness_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            _, sigma = self.space.get_similarity_map_ratio(self._rm(self.n, self.n))
            s.add(1.0 if math.isnan(sigma) else 0.0)
        self.print_results("Similarity Map Ratio (NaN rate)", s)

    def run_estimate_similarity_scale_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            scale = 1.0 + self._random.next_double()
            sq = scale * scale
            m = scale * self._random_metric_isometry()
            est = self.space.estimate_similarity_scale(m)
            est_sq = self.space.estimate_similarity_scale_squared(m)
            s.add(abs(est - scale) / scale + abs(est_sq - sq) / sq)
        self.print_results("Estimate Similarity Scale (|s-est|/s + |s²-est²|/s²)", s)

    def run_exp_image_decision_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                s.add(chk.exp_image_decision_errors(self.space, self.reference, self._random))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("IsBivectorExp (identity component, real-log, radical-fixing decisions)", s)

    # =========================================================================== optimal rotations
    def run_optimal_frame_rotation_benchmark(self):
        if not self.space.is_positive_definite:
            return
        s, proper = DataStatistics(), DataStatistics()
        k = min(self.n, 5)
        for _ in range(self.trials):
            a = self._rm(self.n, k)
            b = self._random_proper_rotation() @ a
            r = self.space.get_optimal_frame_rotation_matrix(a, b)
            s.add(self._isometry_error(r) + _fro(r @ a - b) / max(1.0, _fro(b)))
            proper.add(0.0 if np.linalg.det(r) > 0.0 else 1.0)
        self.print_results("Optimal Frame Rotation (isometry + reconstruction error)", s)
        self.print_results("Optimal Frame Rotation (improper result rate, det ≤ 0)", proper)

    def run_optimal_subspace_rotation_benchmark(self):
        if not self.space.is_positive_definite:
            return
        s, proper = DataStatistics(), DataStatistics()
        k = min(self.n, 3)
        for _ in range(self.trials):
            a, b = self._rm(self.n, k), self._rm(self.n, k)
            r = self.space.get_optimal_subspace_rotation_matrix(a, b)
            ra = r @ a
            span = _fro(ra - b @ (np.linalg.pinv(b) @ ra)) / _fro(a)
            s.add(self._isometry_error(r) + span)
            proper.add(0.0 if np.linalg.det(r) > 0.0 else 1.0)
        self.print_results("Optimal Subspace Rotation (isometry + span-mapping error)", s)
        self.print_results("Optimal Subspace Rotation (improper result rate, det ≤ 0)", proper)

    def run_optimal_frame_rotation_via_newton_benchmark(self):
        if not self.space.is_pseudo_euclidean:
            return
        s, proper = DataStatistics(), DataStatistics()
        k = min(self.n, 4)
        for _ in range(self.trials):
            try:
                err, improper = 0.0, 0.0
                weight = 0.5 if self.space.is_euclidean else 1.0
                if self.space.is_euclidean:
                    a1, b1 = self._rm(self.n, k), self._rm(self.n, k)
                    r1 = self.space.get_optimal_frame_rotation_matrix_via_newton(a1, b1)
                    err += self._isometry_error(r1)
                    improper += 0.0 if np.linalg.det(r1) > 0.0 else weight
                a2 = self._rm(self.n, k)
                b2 = (self._random_bivector() * 0.1).exp_as_matrix() @ a2
                r2 = self.space.get_optimal_frame_rotation_matrix_via_newton(a2, b2)
                err += self._isometry_error(r2)
                err += _fro(r2 @ a2 - b2) / max(1.0, _fro(b2))
                improper += 0.0 if np.linalg.det(r2) > 0.0 else weight
                s.add(err)
                proper.add(improper)
            except Exception:  # noqa: BLE001
                s.add(10.0)
                proper.add(1.0)
        self.print_results("Optimal Frame Rotation via Newton (isometry + reconstruction error)", s)
        self.print_results("Optimal Frame Rotation via Newton (improper result rate, det ≤ 0)", proper)

    def run_optimal_frame_maps_benchmark(self):
        if not self.reference.is_non_degenerate:
            return
        s, improper = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            e, i = chk.optimal_frame_maps_error(self.space, self.reference, self._random)
            s.add(e)
            improper.add(i)
        self.print_results("Optimal Frame Rotation/Isometry (+ViaNewton) reconstruction", s)
        self.print_results("Optimal Frame Rotation/Isometry (improper rotation rate)", improper)

    # =========================================================================== subspace creation
    def run_scalar_and_pseudoscalar_benchmark(self):
        s = DataStatistics()
        scalar = self.space.scalar(2.5)
        err = (0.0 if scalar.subspace_dimensions == 0 else 1.0) + abs(scalar.weight - 2.5)
        ps = self.space.pseudoscalar(3.0)
        err += (0.0 if ps.subspace_dimensions == self.n else 1.0) + abs(ps.weight - 3.0)
        err += _fro(ps.basis_matrix - np.eye(self.n))
        s.add(err)
        self.print_results("Scalar & Pseudoscalar Construction", s)

    def run_subspace_and_vector_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        for _ in range(self.trials):
            v = self._rv()
            vec = self.space.vector(v, weight=2.0)
            err = 0.0 if vec.subspace_dimensions == 1 else 1.0
            err += abs(vec.weight - 2.0 * float(np.linalg.norm(v)))
            err += abs(float(np.linalg.norm(vec.basis_matrix[:, 0])) - 1.0)
            sub = self.space.subspace(self._rm(self.n, k), 1.5)
            err += 0.0 if sub.subspace_dimensions == k else 1.0
            cols = sub.basis_matrix
            for i in range(k):
                for j in range(i, k):
                    err += abs(float(cols[:, i] @ cols[:, j]) - (1.0 if i == j else 0.0))
            s.add(err)
        self.print_results("Subspace & Vector Construction", s)

    def run_hyperplane_from_euclidean_normal_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            normal = self._rv()
            hyper = self.space.hyperplane_from_euclidean_normal(normal, 2.0)
            err = 0.0 if hyper.subspace_dimensions == self.n - 1 else 1.0
            err += float(np.sum(np.abs(normal @ hyper.basis_matrix)))
            err += abs(hyper.weight - 2.0 * float(np.linalg.norm(normal)))
            s.add(err)
        self.print_results("Hyperplane From Euclidean Normal", s)

    def run_bivector_subspace_from_matrix_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            biv = self.space.random_bivector_subspace(self._random.generator)
            sub = self.space.bivector_subspace_from_matrix(biv.get_bivector_matrix())
            err = 0.0 if sub.subspace_dimensions == 2 else 1.0
            err += _fro(sub.get_bivector_matrix() - biv.get_bivector_matrix())
            err += abs(sub.weight**2 * np.linalg.det(biv.metric_gram_matrix) - biv.magnitude_squared())
            s.add(err)
        self.print_results("Bivector Subspace From Matrix", s)

    # =========================================================================== similitudes
    def run_similitude_from_bivector_matrix_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                l = chk.random_generator(ref, self._random, 0.3)[1]
                expected = chk.reference_exp(l)
                sim = self.space.similitude_from_bivector_isometry_generator_matrix(l)
                r = sim.get_similarity_matrix()
                err = _fro(r - expected) / max(1.0, _fro(expected))
                err += chk.isometry_error(ref, r)
                err += abs(sim.scaling_factor - 1.0)
                s.add(err)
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
                r = chk.reference_exp(chk.random_generator(ref, self._random, 0.3)[1])
                r2 = self.space.similitude_from_isometry_matrix(r, 1.0).get_similarity_matrix()
                s.add(_fro(r - r2) / max(1.0, _fro(r) ** 2))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Isometry Matrix Roundtrip (all signatures)", s)

    def run_isometry_factorization_stress_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        for trial in range(self.trials):
            s.add(chk.isometry_factorization_error(self.space, ref, self._random, trial))
        self.print_results("Isometry Factorization Stress (reconstruction + parity; 10 = exception)", s)
        if ref.radical_count > 0:
            contract = DataStatistics()
            contract.add(chk.factorization_contract_errors(self.space, ref))
            self.print_results("Isometry Factorization Contract (non-radical-fixing isometries throw InvalidOperationException)", contract)

    def run_similitude_from_similarity_matrix_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        for _ in range(self.trials):
            try:
                scale = 0.5 + 1.5 * self._random.next_double()
                m = scale * chk.reference_exp(chk.random_generator(ref, self._random, 0.3)[1])
                sim = self.space.similitude_from_similarity_matrix(m)
                err = _fro(m - sim.get_similarity_matrix()) / _fro(m)
                err += abs(sim.scaling_factor - scale) / scale
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Similarity Matrix (all signatures, relative)", s)

    def run_similitude_from_bivector_benchmark(self):
        s = DataStatistics()
        scale = 1.5
        g = self._random.generator
        for _ in range(self.trials):
            try:
                u = self.space.random_vector(g)
                v = self.space.random_vector(g)
                sub = self.space.bivector_subspace(u.basis_matrix[:, 0], v.basis_matrix[:, 0], 2.0)
                sim = self.space.similitude_from_bivector(sub, scale)
                r = sim.get_similarity_matrix()
                a, b = sub.basis_matrix[:, 0], sub.basis_matrix[:, 1]
                c = sub.weight * (np.outer(a, b) - np.outer(b, a))
                exponential = chk.reference_exp(c @ self.m)
                err = _fro(r - scale * exponential) / (scale * max(1.0, _fro(exponential)))
                err += abs(sim.scaling_factor - scale)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Similitude From Bivector Subspace (‖R - s·exp(CM)‖)", s)

    def run_plane_exponential_branches_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(chk.plane_exponential_branches_error(self.space, self.reference, self._random))
        self.print_results("Similitude From Bivector — every PlaneExponential branch (worst case per trial)", s)

    def run_identity_similitude_benchmark(self):
        s = DataStatistics()
        f = 2.435
        sim = self.space.identity_similitude(f)
        s.add(_fro(sim.get_similarity_matrix() - f * np.eye(self.n)) + abs(sim.scaling_factor - f))
        self.print_results("Identity Similitude", s)

    def run_bivector_from_rotor_matrix_roundtrip_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        p = ref.radical_projector
        for _ in range(self.trials):
            try:
                c, l = chk.random_generator(ref, self._random, 0.2)
                r = chk.reference_exp(l)
                recovered = self.space.bivector_from_rotor_matrix(r).coefficients_matrix
                expected = c - p @ c @ p
                err = _fro(chk.reference_exp(recovered @ ref.metric) - r) / _fro(r)
                err += _fro(recovered - expected) / _fro(c)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Bivector From Rotor Matrix Roundtrip (all signatures; radical–radical part excluded)", s)

    def run_bivector_from_rotor_similitude_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        exp_s, log_s = DataStatistics(), DataStatistics()
        p = ref.radical_projector
        for _ in range(self.trials):
            c, l = chk.random_generator(ref, self._random, 0.2)
            expected = chk.reference_exp(l)
            try:
                sim = self.space.similitude_from_bivector_coefficients_matrix(c)
                r = sim.get_similarity_matrix()
                exp_s.add(_fro(r - expected) / _fro(expected) + abs(sim.scaling_factor - 1.0))
                recovered = self.space.bivector_from_rotor_similitude(sim).coefficients_matrix
                err = _fro(chk.reference_exp(recovered @ ref.metric) - expected) / _fro(expected)
                err += _fro(recovered - (c - p @ c @ p)) / _fro(c)
                log_s.add(err)
            except Exception:  # noqa: BLE001
                exp_s.add(10.0)
                log_s.add(10.0)
        self.print_results("Similitude From Bivector Coefficients Matrix (‖R - exp(CM)‖, relative)", exp_s)
        self.print_results("Bivector From Rotor Similitude (coefficients + exp roundtrip, relative)", log_s)

    def run_bivector_generator_conversion_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(chk.generator_conversion_error(self.space, self.reference, self._random))
        self.print_results("Bivector ↔ Generator Conversion (C·M, projection, radical loss, rotor log)", s)

    def run_similitude_with_normals_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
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
        self.print_results("Similitude With Normals (‖R - s·ΠH(nᵢ)‖, all signatures)", s)

    # =========================================================================== eigenspaces
    def _eigen(self, fn, error_fn, expected_dim: int, title: str, suffix: str):
        s, d = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            try:
                a = self._rm(self.n, self.n)
                s.add(error_fn(a, fn(a)))
            except Exception:  # noqa: BLE001
                s.add(10.0)
            try:
                dm = self._defective_map()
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

    # =========================================================================== metric accessors
    def run_metric_coordinate_transform_benchmark(self):
        s = DataStatistics()
        lt = self.space.get_metric_coordinate_transform()
        if self.space.is_positive_definite:
            if lt is None or np.shape(lt) != (self.n, self.n):
                err = 1.0
            else:
                lt = np.asarray(lt)
                err = _fro(lt.T @ lt - self.reference.metric)
                for i in range(self.n):
                    err += abs(lt[i, i] - math.sqrt(self.reference.signs[i]))
        else:
            err = 0.0 if lt is None else 1.0
        s.add(err)
        self.print_results("Metric Coordinate Transform (LᵀL = M; null if not positive definite)", s)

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
        self.print_results("ToGaText / ToGaLaTeX", s)

    def run_validity_and_matrix_items_benchmark(self):
        s = DataStatistics()
        diag = self.diag
        err = 0.0 if self.space.is_valid() else 1.0
        for i in range(self.n):
            err += abs(self.space.metric_matrix_diagonal_item(i) - diag[i])
            for j in range(self.n):
                err += abs(self.space.metric_matrix_item(i, j) - (diag[i] if i == j else 0.0))
        s.add(err)
        self.print_results("Validity & Metric Matrix Items", s)

    def run_metric_matrix_accessor_consistency_benchmark(self):
        s = DataStatistics()
        ref = self.reference
        metric_copy = np.array(self.space.get_metric_matrix(), dtype=np.float64)
        inverse_copy = np.array(self.space.get_metric_matrix_inverse(), dtype=np.float64)
        err = _fro(metric_copy - self.space.metric_matrix)
        err += _fro(inverse_copy - self.space.metric_matrix_inverse)
        err += _fro(inverse_copy - ref.metric_pseudo_inverse)
        original = float(self.space.metric_matrix[0, 0])
        metric_copy[0, 0] = original + 7.0
        inverse_copy[0, 0] = original + 7.0
        err += 0.0 if self.space.metric_matrix[0, 0] == original else 1.0
        err += 0.0 if self.space.metric_matrix_inverse[0, 0] == ref.metric_pseudo_inverse[0, 0] else 1.0
        s.add(err)
        self.print_results("Metric Matrix Accessor Consistency (copies, pseudo-inverse, independence)", s)

    def run_inverse_pseudoscalar_weight_benchmark(self):
        s = DataStatistics()
        det = 1.0
        for x in self.reference.signs:
            det *= x
        weight = self.space.inverse_pseudoscalar_weight()
        if det == 0.0:
            s.add(0.0 if math.isinf(weight) else 1.0)
        else:
            expected = -1.0 / det if U.reverse_is_negative_of_grade(self.n) else 1.0 / det
            s.add(abs(weight - expected))
        self.print_results("Inverse Pseudoscalar Weight (vs ±1/Πη)", s)

    def run_same_metric_benchmark(self):
        s = DataStatistics()
        s.add(0.0 if self.space.is_same_metric(self.space) else 1.0)
        self.print_results("Same-Metric Reflexivity", s)

    def run_similarity_map_detection_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        s = DataStatistics()
        n = self.n
        for _ in range(self.trials):
            ok, sigma = self.space.is_similarity_map(2.0 * np.eye(n))
            err = 0.0 if ok else 1.0
            err += 1.0 if math.isnan(sigma) else abs(sigma - 4.0) / 4.0
            scale = 0.5 + 1.5 * self._random.next_double()
            h = chk.random_reflection_product(ref, self._random, 1 + self._random.next(min(3, ref.rank)), 0.5)
            ok2, sigma2 = self.space.is_similarity_map(scale * h)
            err += 0.0 if ok2 else 1.0
            err += abs(sigma2 - scale * scale) / (scale * scale)
            err += 1.0 if self.space.is_similarity_map(self._rm(n, n))[0] else 0.0
            s.add(err)
        self.print_results("Similarity Map Detection (2·I, s·H accepted with σ; random rejected)", s)

    # =========================================================================== utility subspaces
    def run_zero_subspaces_benchmark(self):
        s = DataStatistics()
        sz = self.space.scalar_zero()
        err = (0.0 if sz.subspace_dimensions == 0 else 1.0) + abs(sz.weight)
        vz = self.space.vector_zero()
        err += (0.0 if vz.subspace_dimensions == 0 else 1.0) + abs(vz.weight)
        s.add(err)
        self.print_results("ScalarZero / VectorZero", s)

    def run_basis_subspaces_benchmark(self):
        s = DataStatistics()
        sp = self.space
        err = 0.0 if sp.basis_subspace(0).subspace_dimensions == 1 else 1.0
        if self.n >= 2:
            err += 0.0 if sp.basis_subspace(0, 1).subspace_dimensions == 2 else 1.0
        err += 0.0 if len(list(sp.basis_subspaces())) == 2**self.n else 1.0
        if self.n >= 2:
            for sub in sp.basis_subspaces(2):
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
        self.print_results("Subspace From Rows/Columns/Enumerable", s)

    def run_subspace_from_dictionary_benchmark(self):
        empty = DataStatistics()
        sub = self.space.subspace({})
        empty.add((0.0 if sub.subspace_dimensions == 0 else 1.0) + abs(sub.weight))
        self.print_results("Subspace From Empty Dictionary", empty)
        trials = min(self.trials, 20 * (self.n + 1))
        s = DataStatistics()
        for trial in range(trials):
            s.add(chk.blade_terms_error(self.space, self._random, trial % (self.n + 1)))
        self.print_results("Subspace From Blade Terms (Plücker coordinates reproduced, all grades)", s)

    def run_bivector_and_multivector_benchmark(self):
        s = DataStatistics()
        sp, g = self.space, self._random.generator
        for _ in range(self.trials):
            err = _fro(sp.zero_bivector().coefficients_matrix)
            u = sp.random_vector(g).basis_matrix[:, 0]
            v = sp.random_vector(g).basis_matrix[:, 0]
            wedge = np.outer(u, v) - np.outer(v, u)
            err += _fro(sp.bivector_from_outer_product(u, v).coefficients_matrix - wedge)
            sub = sp.bivector_subspace(u, v)
            a, b = sub.basis_matrix[:, 0], sub.basis_matrix[:, 1]
            expected = sub.weight * (np.outer(a, b) - np.outer(b, a))
            err += _fro(sp.bivector_from_subspace(sub).coefficients_matrix - expected)
            err += _fro(sp.bivector_from_subspace_sum([sub, sub]).coefficients_matrix - 2.0 * expected)
            if self.n == 2:
                err += 0.0 if sp.bivector_subspace_2d(2.0).subspace_dimensions == 2 else 1.0
            if self.n == 3:
                err += 0.0 if sp.bivector_subspace_3d(1.0, 2.0, 3.0).subspace_dimensions == 2 else 1.0
                err += 0.0 if sp.trivector_3d(5.0).subspace_dimensions == 3 else 1.0
            s.add(err)
        self.print_results("Bivector & Multivector Construction (coefficient deviations)", s)

    # =========================================================================== random & misc
    def run_random_generators_benchmark(self):
        s = DataStatistics()
        sp, g = self.space, self._random.generator
        for _ in range(self.trials):
            err = 0.0 if sp.random_scalar(g).subspace_dimensions == 0 else 1.0
            err += 0.0 if sp.random_vector(g).subspace_dimensions == 1 else 1.0
            if self.n >= 2:
                err += 0.0 if sp.random_bivector_subspace(g).subspace_dimensions == 2 else 1.0
            if self.n >= 1:
                err += 0.0 if sp.random_hyperplane(g).subspace_dimensions == self.n - 1 else 1.0
            k = min(self.n, 3)
            err += 0.0 if sp.random_subspace(k, g).subspace_dimensions == k else 1.0
            s.add(err)
        self.print_results("Random Generators", s)

    def run_random_generator_contracts_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(chk.random_generators_error(self.space, self.reference, self._random))
        self.print_results("Random Generator Contracts (metric-skew, isometry, RandomSimilitude; 10 = exception)", s)

    def run_storage_kind_benchmark(self):
        s = DataStatistics()
        s.add(0.0 if self.space.metric_matrix_kind == QuadraticSpaceMetricMatrixKind.DIAGONAL else 1.0)
        self.print_results("Storage Kind Is Diagonal", s)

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
        self.print_results("Basis Subspace From Indices", s)

    def run_derived_properties_benchmark(self):
        sp = self.space
        s = DataStatistics()
        err = 0.0 if sp.is_non_euclidean == (not sp.is_euclidean) else 1.0
        err += 0.0 if sp.is_non_euclidean_diagonal == (sp.is_diagonal and not sp.is_euclidean) else 1.0
        err += 0.0 if sp.is_non_diagonal == (not sp.is_diagonal) else 1.0
        s.add(err)
        self.print_results("Derived Boolean Properties", s)

    def run_same_metric_different_metrics_benchmark(self):
        if self.n == 0:
            return
        s = DataStatistics()
        diag = self.diag.copy()
        diag[0] = 1.0 if diag[0] == 0.0 else -diag[0]
        other = CanonicalQuadraticSpace.canonical(diag)
        s.add(1.0 if self.space.is_same_metric(other) else 0.0)
        self.print_results("Different Metrics Rejected", s)

    def run_input_validation_contracts_benchmark(self):
        s = DataStatistics()
        try:
            s.add(chk.input_validation_errors(self.space, self.reference, self._random))
        except Exception:  # noqa: BLE001
            s.add(100.0)
        self.print_results("Input Validation Contracts (unmet expectations)", s)

    def run_kernel_determinism_benchmark(self):
        s = DataStatistics()
        eta = np.asarray(self.reference.signs, dtype=np.float64)

        def apply_metric(x):
            return eta * np.asarray(x, dtype=np.float64)

        for _ in range(self.trials):
            s.add(chk.kernel_determinism_mismatches(self.space, apply_metric, self._random))
        self.print_results("Kernel Determinism (bit mismatches vs documented lane order)", s)

    def run_storage_path_consistency_benchmark(self):
        mism, dev = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            try:
                m, d = chk.storage_path_consistency(self.space, self._random)
                mism.add(m)
                dev.add(d)
            except Exception:  # noqa: BLE001
                mism.add(10.0)
                dev.add(10.0)
        self.print_results("Storage Paths: dense vs sparse (bit mismatches)", mism)
        self.print_results("Storage Paths: generator C·M dense vs sparse (relative deviation)", dev)

    def run_representation_consistency_benchmark(self):
        ref = self.reference
        if ref.rank == 0:
            return
        try:
            from ..spaces.sylvester import SylvesterQuadraticSpace
        except ImportError:
            return
        sp, n = self.space, self.n
        sylvester = SylvesterQuadraticSpace.diagonal(list(ref.signs), sp.tolerances)
        bits_s, dev_s = DataStatistics(), DataStatistics()
        iso_tol = max(sp.tolerances.geometric, 64.0 * chk.MACHINE_EPSILON * max(1, n))
        for _ in range(self.trials):
            try:
                bits = 0.0
                u = chk.random_wide_range_array(self._random, n)
                v = chk.random_wide_range_array(self._random, n)
                bits += 0.0 if sp.inner_product(u, v) == sylvester.inner_product(u, v) else 1.0
                bits += 0.0 if sp.norm_squared(v) == sylvester.norm_squared(v) else 1.0
                bits += 0.0 if sp.distance_squared(u, v) == sylvester.distance_squared(u, v) else 1.0
                b = self._rm(n, min(n, 4))
                bits += bit_mismatches(sp.get_metric_gram_matrix(b), sylvester.get_metric_gram_matrix(b))
                r = chk.reference_exp(chk.random_generator(ref, self._random, 0.5)[1])
                near = (1.0 + 2.0 * self._random.next_double() * iso_tol) * r
                bits += 0.0 if sp.is_metric_isometry(near) == sylvester.is_metric_isometry(near) else 1.0
                tiny = v * (2.0 * self._random.next_double() * sp.tolerances.zero / float(np.linalg.norm(v)))
                bits += 0.0 if sp.is_null_vector(tiny) == sylvester.is_null_vector(tiny) else 1.0
                plane = chk.random_orthonormal_columns(self._random, n, 2)
                weight = 4.0 * self._random.next_double() - 2.0
                cn = sp.similitude_from_bivector(sp.subspace(plane, weight, True)).reflection_vectors_matrix
                sn = sylvester.similitude_from_bivector(sylvester.subspace(plane, weight, True)).reflection_vectors_matrix
                bits += bit_mismatches(cn, sn)
                bits_s.add(bits)

                l = chk.random_generator(ref, self._random, 0.5)[1]
                dev = 0.0
                ec = sp.similitude_from_bivector_isometry_generator_matrix(l).get_similarity_matrix()
                es = sylvester.similitude_from_bivector_isometry_generator_matrix(l).get_similarity_matrix()
                dev += _fro(ec - es) / max(1.0, _fro(ec))
                lc = sp.bivector_isometry_generator_matrix_from_rotor_matrix(r)
                ls = sylvester.bivector_isometry_generator_matrix_from_rotor_matrix(r)
                dev += _fro(lc - ls) / max(1.0, _fro(lc))
                cc = sp.bivector_coefficients_from_isometry_generator_matrix(l)
                cs = sylvester.bivector_coefficients_from_isometry_generator_matrix(l)
                dev += _fro(cc - cs) / max(1.0, _fro(cc))
                dev_s.add(dev)
            except Exception:  # noqa: BLE001
                bits_s.add(10.0)
                dev_s.add(10.0)
        self.print_results("Representation Consistency vs Sylvester.Diagonal(η) (bit mismatches)", bits_s)
        self.print_results("Representation Consistency vs Sylvester.Diagonal(η) (exp / log / coefficients, relative)", dev_s)


def run_full_benchmarks(dimensions_list=None, trials: int = 1000, seed: int = 42, verbose: bool = True, min_dimensions: int = 2, max_dimensions: int = 11):
    dims = list(dimensions_list) if dimensions_list is not None else list(range(min_dimensions, max_dimensions + 1))
    results = []
    for n in dims:
        for name, space in get_spaces(n, n, seed):
            results.extend(CanonicalSpaceAccuracyEvaluator(space, name, trials, seed, verbose).run_full_benchmark())
    return results


__all__ = ["CanonicalSpaceAccuracyEvaluator", "bit_mismatches", "run_full_benchmarks"]
