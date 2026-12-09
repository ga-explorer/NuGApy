"""Port of ``Spaces/QuadraticSpacesEuclideanAccuracyEvaluator.cs``: Euclidean-metric cross-representation accuracy.

EuclideanQuadraticSpace(n) is the reference; ``CanonicalQuadraticSpace.euclidean(n)``,
``SylvesterQuadraticSpace.euclidean(n)`` and ``WittQuadraticSpace.euclidean(n)`` carry the same metric M = I, so every
computation they expose must agree: bit for bit where the library documents a shared kernel, otherwise within
rounding. Inputs are identical (no frame change). Each benchmark keeps one statistics object per representation.

Python differences: ``Subspace(IEnumerable<vector>)`` is exercised with the stacked column matrix, and the
``LinFloat64Trivector3D`` argument of ``Trivector3D`` is its scalar.
"""

from __future__ import annotations

import math

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.sylvester import SylvesterQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from .cross_rep_common import (
    MACHINE_EPSILON, CrossRepresentationEvaluatorBase, PerSpaceStatistics, bit_mismatches, basis_matrix,
    random_dense, random_skew, random_wide_range_array, reference_exp, relative_deviation, span_mismatch,
    plucker_terms,
)
from .oracle_common import get, rng

_NAMES = ("Canonical", "Sylvester", "Witt")


def _det_parts(data):
    sign, log_abs, value = data
    return float(value), (math.inf if value == 0 else 1.0 / float(value)), float(log_abs)


def _throws(action) -> bool:
    try:
        action()
    except Exception:  # noqa: BLE001
        return True
    return False


def subspace_mismatch(actual, expected) -> float:
    """dimension mismatch + relative weight deviation + span mismatch of the bases."""
    return ((0.0 if actual.subspace_dimensions == expected.subspace_dimensions else 1.0)
            + relative_deviation(float(actual.weight), float(expected.weight))
            + span_mismatch(basis_matrix(actual), basis_matrix(expected)))


def subspace_bit_mismatches(actual, expected) -> float:
    return ((0.0 if actual.subspace_dimensions == expected.subspace_dimensions else 1.0)
            + (0.0 if float(actual.weight) == float(expected.weight) else 1.0)
            + bit_mismatches(basis_matrix(actual), basis_matrix(expected)))


class QuadraticSpacesEuclideanAccuracyEvaluator(CrossRepresentationEvaluatorBase):
    @classmethod
    def run_full_benchmarks(cls, trials: int = 1000, seed: int = 42, min_dimensions: int = 2,
                            max_dimensions: int = 13):
        out = []
        for n in range(min_dimensions, max_dimensions + 1):
            e = cls(n, trials, seed)
            e.run_full_benchmark()
            out.append(e)
        return out

    def __init__(self, dimensions: int, trials: int = 1000, seed: int = 42):
        super().__init__("", dimensions, trials, seed)
        self.euclidean_space = EuclideanQuadraticSpace.euclidean(dimensions)
        self.canonical_space = CanonicalQuadraticSpace.euclidean(dimensions)
        self.sylvester_space = SylvesterQuadraticSpace.euclidean(dimensions)
        self.witt_space = WittQuadraticSpace.euclidean(dimensions)

    @property
    def named_others(self):
        return [("Canonical", self.canonical_space), ("Sylvester", self.sylvester_space), ("Witt", self.witt_space)]

    def _stats(self) -> PerSpaceStatistics:
        return PerSpaceStatistics(_NAMES)

    def benchmarks(self):
        return [
            self.run_metric_data_benchmark, self.run_kernel_arithmetic_benchmark,
            self.run_null_vector_decision_benchmark, self.run_basis_frame_benchmark,
            self.run_predicate_decision_benchmark, self.run_similarity_detection_benchmark,
            self.run_optimal_maps_benchmark, self.run_subspace_construction_benchmark,
            self.run_basis_subspaces_catalog_benchmark, self.run_subspace_from_dictionary_benchmark,
            self.run_bivector_construction_benchmark, self.run_similitude_construction_benchmark,
            self.run_generator_conversion_benchmark, self.run_eigenspaces_benchmark,
            self.run_random_generator_benchmark, self.run_coordinate_transform_text_benchmark,
            self.run_representation_specific_api_benchmark,
        ]

    def run_full_benchmark(self):
        self.out(f"--- Accuracy Benchmark: Euclidean Metric Cross-Representation (dim={self.dimensions}) over "
                 f"{self.trials} trials ---")
        self.out("    EuclideanQuadraticSpace vs CanonicalQuadraticSpace / SylvesterQuadraticSpace / WittQuadraticSpace")
        self.out("")
        for b in self.benchmarks():
            b()
        return self.results

    # -- references ---------------------------------------------------------------------------------------------------

    def reference_reflection_product(self, normals) -> np.ndarray:
        n = self.dimensions
        result = np.eye(n)
        for c in range(normals.shape[1]):
            normal = normals[:, c]
            result = result @ (np.eye(n) - (2.0 / float(normal @ normal)) * np.outer(normal, normal))
        return result

    def defective_map(self) -> np.ndarray:
        n = self.dimensions
        j = np.zeros((n, n))
        j[0, 0] = 0.5
        if n >= 2:
            j[1, 1] = 0.5
            j[0, 1] = 1.0
        for i in range(2, n):
            j[i, i] = i
        q = self._random.orthogonal_matrix(n)
        return q @ (j @ q.T)

    # -- 1. metric data -----------------------------------------------------------------------------------------------

    def run_metric_data_benchmark(self):
        stats = self._stats()
        e = self.euclidean_space
        metric = e.get_metric_matrix()
        det = _det_parts(e.metric_matrix_determinant)
        n = self.dimensions
        for name, other in self.named_others:
            err = 0.0
            err += 0.0 if get(other, "is_euclidean") == get(e, "is_euclidean") else 10.0
            err += bit_mismatches(other.get_metric_matrix(), metric)
            err += bit_mismatches(other.get_metric_matrix_inverse(), e.get_metric_matrix_inverse())
            err += bit_mismatches(other.get_metric_matrix_diagonal(), e.get_metric_matrix_diagonal())
            od = _det_parts(other.metric_matrix_determinant)
            err += abs(od[0] - det[0]) + abs(od[1] - det[1]) + abs(od[2] - det[2])
            for i in range(n):
                err += abs(other.metric_matrix_diagonal_item(i) - e.metric_matrix_diagonal_item(i))
                for j in range(n):
                    err += abs(other.metric_matrix_item(i, j) - e.metric_matrix_item(i, j))
            err += 0.0 if get(other, "metric_rank") == get(e, "metric_rank") else 1.0
            err += abs(get(other, "metric_entry_scale") - get(e, "metric_entry_scale"))
            err += 0.0 if get(other, "is_valid") == get(e, "is_valid") else 1.0
            for flag in ("is_positive_definite", "is_negative_definite", "is_definite", "is_degenerate",
                         "is_galilean", "is_minkowski", "is_pseudo_euclidean", "is_diagonal", "is_canonical",
                         "is_non_euclidean", "is_non_euclidean_diagonal", "is_non_diagonal"):
                err += 0.0 if get(other, flag) == get(e, flag) else 1.0
            err += 0.0 if get(other, "metric_check_tolerance") == get(e, "metric_check_tolerance") else 1.0
            og, eg = get(other, "base_grassmann_space"), get(e, "base_grassmann_space")
            err += 0.0 if og.dimensions == eg.dimensions else 1.0
            err += 0.0 if og.tolerances.zero == eg.tolerances.zero else 1.0
            err += 0.0 if og.tolerances.geometric == eg.tolerances.geometric else 1.0
            err += abs(get(other, "inverse_pseudoscalar_weight") - get(e, "inverse_pseudoscalar_weight"))
            err += 0.0 if other.tolerances.zero == e.tolerances.zero else 1.0
            err += 0.0 if other.tolerances.geometric == e.tolerances.geometric else 1.0
            err += self._factory_overload_errors(name)
            err += self._representation_metric_data_errors(name, metric)
            stats[name].add(err)
        self.print_results("Metric Data & Classification Flags vs Euclidean (mismatches + deviations)", stats)

    def _factory_overload_errors(self, name: str) -> float:
        n = self.dimensions
        e = self.euclidean_space
        zero_tol = 2.0 * e.tolerances.zero
        cls = {"Canonical": CanonicalQuadraticSpace, "Sylvester": SylvesterQuadraticSpace}.get(name, WittQuadraticSpace)
        err = 0.0
        for arg in (zero_tol, e.tolerances):
            ref = EuclideanQuadraticSpace.euclidean(n, arg)
            built = cls.euclidean(n, arg)
            err += bit_mismatches(built.get_metric_matrix(), ref.get_metric_matrix())
            err += 0.0 if built.tolerances.zero == ref.tolerances.zero else 1.0
            err += 0.0 if get(built, "is_euclidean") == get(ref, "is_euclidean") else 1.0
        return err

    def _representation_metric_data_errors(self, name, metric) -> float:
        n = self.dimensions
        cs, ss, w = self.canonical_space, self.sylvester_space, self.witt_space
        identity = np.eye(n)
        if name == "Canonical":
            return relative_deviation(cs.to_sylvester_space().get_metric_matrix(), metric)
        if name == "Sylvester":
            return (relative_deviation(ss.to_sylvester_space().get_metric_matrix(), metric)
                    + (0.0 if get(ss, "is_unit_scaling") else 1.0)
                    + bit_mismatches(ss.base_metric_space.get_metric_matrix(), cs.get_metric_matrix())
                    + (0.0 if get(ss.base_metric_space, "is_euclidean") == get(cs, "is_euclidean") else 1.0))
        return (relative_deviation(w.to_sylvester_space().get_metric_matrix(), metric)
                + (0.0 if w.positive_dimensions == n else 1.0)
                + (0.0 if w.negative_dimensions == 0 else 1.0)
                + (0.0 if w.null_pair_count == 0 else 1.0)
                + (0.0 if w.tail_dimensions == n else 1.0)
                + (0.0 if w.euclidean_dimensions == n else 1.0)
                + (0.0 if w.tail_sign == 1.0 else 1.0)
                + bit_mismatches(w.get_hadamard_matrix(), identity)
                + bit_mismatches(w.get_hadamard_matrix_inverse(), identity)
                + bit_mismatches(w.to_canonical_space().get_metric_matrix(), cs.get_metric_matrix())
                + (0.0 if get(w.to_canonical_space(), "is_euclidean") == get(cs, "is_euclidean") else 1.0))

    # -- 2. kernel arithmetic -----------------------------------------------------------------------------------------

    def run_kernel_arithmetic_benchmark(self):
        bit_stats, dev_stats = self._stats(), self._stats()
        n = self.dimensions
        e = self.euclidean_space
        columns = min(n, 4)
        for _ in range(self.trials):
            try:
                u = random_wide_range_array(self._random, n)
                v = random_wide_range_array(self._random, n)
                b = random_dense(self._random, n, columns)
                for name, other in self.named_others:
                    bits = 0.0
                    bits += 0.0 if e.inner_product(u, v) == other.inner_product(u, v) else 1.0
                    bits += 0.0 if e.norm_squared(v) == other.norm_squared(v) else 1.0
                    bits += 0.0 if e.distance_squared(u, v) == other.distance_squared(u, v) else 1.0
                    bits += bit_mismatches(e.get_metric_gram_matrix(b), other.get_metric_gram_matrix(b))
                    bit_stats[name].add(bits)
                    dev = 0.0
                    dev += relative_deviation(other.distance(u, v), e.distance(u, v))
                    dev += relative_deviation(other.norm(u), e.norm(u))
                    dev += relative_deviation(other.get_metric_weighted_vector(u), e.get_metric_weighted_vector(u))
                    dev += relative_deviation(other.get_metric_weighted_column_vectors(b),
                                              e.get_metric_weighted_column_vectors(b))
                    dev_stats[name].add(dev)
            except Exception:  # noqa: BLE001
                bit_stats.add_all(10.0)
                dev_stats.add_all(10.0)
        self.print_results("Kernel Arithmetic vs Euclidean (bit mismatches)", bit_stats)
        self.print_results("Kernel Arithmetic vs Euclidean (relative deviations)", dev_stats)

    # -- 3. null vectors ----------------------------------------------------------------------------------------------

    def run_null_vector_decision_benchmark(self):
        stats = self._stats()
        e = self.euclidean_space
        zero_tol = e.tolerances.zero
        zero = np.zeros(self.dimensions)
        for _ in range(self.trials):
            try:
                v = self._random.real_vector(self.dimensions)
                d = v / np.linalg.norm(v)
                near_null = d * (2.0 * self._random.next_double() * zero_tol)
                near_non_null = d * ((2.0 + 2.0 * self._random.next_double()) * zero_tol)
                for name, other in self.named_others:
                    stats[name].add(sum(0.0 if e.is_null_vector(x) == other.is_null_vector(x) else 1.0
                                        for x in (zero, near_null, near_non_null, v)))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Null Vector Decisions vs Euclidean (disagreements)", stats)

    # -- 4. basis frames ----------------------------------------------------------------------------------------------

    def run_basis_frame_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        e = self.euclidean_space
        columns = min(n, 4)
        indices = list(dict.fromkeys([0, n // 2, n - 1]))
        for _ in range(self.trials):
            try:
                frame = random_dense(self._random, n, columns)
                for name, other in self.named_others:
                    err = 0.0
                    for i in range(n):
                        err += bit_mismatches(other.basis_vector(i), e.basis_vector(i))
                    if n >= 2:
                        err += bit_mismatches(other.basis_column_vectors(0, n - 1), e.basis_column_vectors(0, n - 1))
                    err += bit_mismatches(other.basis_column_vectors(*indices), e.basis_column_vectors(*indices))
                    err += relative_deviation(other.get_reciprocal_frame(frame), e.get_reciprocal_frame(frame))
                    stats[name].add(err)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Basis Frames & Reciprocal Frames vs Euclidean (bit mismatches + deviations)", stats)

    # -- 5. predicates ------------------------------------------------------------------------------------------------

    def run_predicate_decision_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        e = self.euclidean_space
        columns = min(n, 3)
        neg_identity = -np.eye(n)
        isometry_tol = max(e.tolerances.geometric, 64.0 * MACHINE_EPSILON * max(1, n))
        for _ in range(self.trials):
            try:
                skew = random_skew(self._random, n, 1.0)
                rotor = reference_exp(skew)
                count = 1 + self._random.next(max(1, n))
                improper = self.reference_reflection_product(random_dense(self._random, n, count))
                near_isometry = (1.0 + 2.0 * self._random.next_double() * isometry_tol) * rotor
                dense = self._random.real_matrix(n, n)
                orthonormal = self._random.orthogonal_matrix(n, columns)
                symmetric = random_dense(self._random, n, n) + random_dense(self._random, n, n).T
                near_skew = skew + (self._random.next_double() * e.tolerances.zero) * symmetric
                checks = [
                    (lambda s, x: s.is_metric_isometry(x), near_isometry),
                    (lambda s, x: s.is_isometry_map(x), rotor), (lambda s, x: s.is_isometry_map(x), improper),
                    (lambda s, x: s.is_isometry_map(x), dense),
                    (lambda s, x: s.is_anti_isometry_map(x), neg_identity),
                    (lambda s, x: s.is_anti_isometry_map(x), dense),
                    (lambda s, x: s.is_metric_orthonormal(x), orthonormal),
                    (lambda s, x: s.is_metric_orthonormal(x), dense),
                    (lambda s, x: s.is_metric_pseudo_orthonormal(x), orthonormal),
                    (lambda s, x: s.check_column_euclidean_gram(x, False), orthonormal),
                    (lambda s, x: s.check_column_euclidean_gram(x, True), orthonormal),
                    (lambda s, x: s.gram_matches_euclidean(x, 1.0), rotor),
                    (lambda s, x: s.gram_matches_euclidean(x, 1.0), dense),
                    (lambda s, x: s.gram_matches_euclidean(x, -1.0), dense),
                    (lambda s, x: s.is_metric_skew_symmetric(x), skew),
                    (lambda s, x: s.is_metric_skew_symmetric(x), symmetric),
                    (lambda s, x: s.is_metric_skew_symmetric(x), near_skew),
                    (lambda s, x: s.is_bivector_exp(x), rotor), (lambda s, x: s.is_bivector_exp(x), improper),
                    (lambda s, x: s.is_bivector_exp(x), neg_identity),
                ]
                for name, other in self.named_others:
                    stats[name].add(sum(0.0 if f(e, x) == f(other, x) else 1.0 for f, x in checks))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Metric Predicate Decisions vs Euclidean (disagreements)", stats)

    # -- 6. similarity detection --------------------------------------------------------------------------------------

    def run_similarity_detection_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        e = self.euclidean_space
        for _ in range(self.trials):
            try:
                scale = 1.0 + self._random.next_double()
                scale_sq = scale * scale
                s = scale * self._random.orthogonal_matrix(n)
                dense = self._random.real_matrix(n, n)
                ratio_res, ratio_sigma = e.get_similarity_map_ratio(s)
                eu_res, eu_sigma = e.get_euclidean_similarity_map_ratio(s)
                is_sim, sim_sigma = e.is_similarity_map(s)
                reject = e.is_similarity_map(dense)[0]
                est, est_sq = e.estimate_similarity_scale(s), e.estimate_similarity_scale_squared(s)
                for name, other in self.named_others:
                    err = 0.0
                    r, sg = other.get_similarity_map_ratio(s)
                    err += abs(r - ratio_res) / max(1.0, scale_sq) + abs(sg - ratio_sigma) / ratio_sigma
                    r, sg = other.get_euclidean_similarity_map_ratio(s)
                    err += abs(r - eu_res) / max(1.0, scale_sq) + abs(sg - eu_sigma) / eu_sigma
                    ok, sg = other.is_similarity_map(s)
                    err += (0.0 if ok == is_sim else 1.0) + abs(sg - sim_sigma) / sim_sigma
                    err += 0.0 if other.is_similarity_map(dense)[0] == reject else 1.0
                    err += abs(other.estimate_similarity_scale(s) - est) / scale
                    err += abs(other.estimate_similarity_scale_squared(s) - est_sq) / scale_sq
                    stats[name].add(err)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Similarity Detection vs Euclidean (deviations + decision disagreements)", stats)

    # -- 7. optimal maps ----------------------------------------------------------------------------------------------

    def run_optimal_maps_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        e = self.euclidean_space
        columns = min(n, 4)
        for _ in range(self.trials):
            try:
                a = random_dense(self._random, n, columns)
                b = random_dense(self._random, n, columns)
                rotor = reference_exp(random_skew(self._random, n, 0.3))
                a_rot = random_dense(self._random, n, columns)
                b_rot = rotor @ a_rot
                improper = self.reference_reflection_product(
                    random_dense(self._random, n, 1 + self._random.next(max(1, n))))
                b_imp = improper @ a_rot
                weights = np.array([0.25 + self._random.next_double() for _ in range(columns)])
                tall = random_dense(self._random, n + 1, columns)
                narrow = random_dense(self._random, n, max(0, columns - 1))
                ref_valid = not _throws(lambda: e.validate_frame_pair(a_rot, b_rot))
                ref_tall = _throws(lambda: e.validate_frame_pair(tall, b_rot))
                ref_narrow = _throws(lambda: e.validate_frame_pair(a_rot, narrow))
                ref_null = _throws(lambda: e.validate_frame_pair(None, b_rot))
                for name, other in self.named_others:
                    rd = relative_deviation
                    err = 0.0
                    err += rd(other.get_optimal_frame_rotation_matrix(a_rot, b_rot),
                              e.get_optimal_frame_rotation_matrix(a_rot, b_rot))
                    err += rd(other.get_optimal_subspace_rotation_matrix(a, b), e.get_optimal_subspace_rotation_matrix(a, b))
                    err += rd(other.get_optimal_frame_isometry_matrix(a_rot, b_imp),
                              e.get_optimal_frame_isometry_matrix(a_rot, b_imp))
                    err += rd(other.get_optimal_frame_rotation_matrix_via_newton(a_rot, b_rot),
                              e.get_optimal_frame_rotation_matrix_via_newton(a_rot, b_rot))
                    err += rd(other.get_optimal_frame_isometry_matrix_via_newton(a_rot, b_imp),
                              e.get_optimal_frame_isometry_matrix_via_newton(a_rot, b_imp))
                    err += rd(other.get_optimal_frame_rotation_matrix(a_rot, b_rot, weights),
                              e.get_optimal_frame_rotation_matrix(a_rot, b_rot, weights))
                    err += rd(other.get_optimal_subspace_rotation_matrix(a, b, weights),
                              e.get_optimal_subspace_rotation_matrix(a, b, weights))
                    err += rd(other.get_optimal_frame_isometry_matrix(a_rot, b_imp, weights),
                              e.get_optimal_frame_isometry_matrix(a_rot, b_imp, weights))
                    err += 0.0 if (not _throws(lambda: other.validate_frame_pair(a_rot, b_rot))) == ref_valid else 1.0
                    err += 0.0 if _throws(lambda: other.validate_frame_pair(tall, b_rot)) == ref_tall else 1.0
                    err += 0.0 if _throws(lambda: other.validate_frame_pair(a_rot, narrow)) == ref_narrow else 1.0
                    err += 0.0 if _throws(lambda: other.validate_frame_pair(None, b_rot)) == ref_null else 1.0
                    aligned, sim = other.align_bases(a_rot, b_rot)
                    aligned_e, sim_e = e.align_bases(a_rot, b_rot)
                    err += rd(aligned, aligned_e) + rd(sim, sim_e)
                    stats[name].add(err)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Optimal Maps, Validation & Alignment vs Euclidean (relative deviations + disagreements)",
                           stats)

    # -- 8. subspace construction -------------------------------------------------------------------------------------

    def run_subspace_construction_benchmark(self):
        mismatch_stats, bit_stats = self._stats(), self._stats()
        n = self.dimensions
        columns = min(n, 3)
        plane_columns = min(2, n)
        for _ in range(self.trials):
            try:
                plane_basis = self._random.orthogonal_matrix(n, plane_columns)
                if n >= 2:
                    a, b1 = plane_basis[:, 0], plane_basis[:, 1]
                    plane_skew = np.outer(a, b1) - np.outer(b1, a)
                else:
                    plane_skew = np.zeros((1, 1))
                vector_array = np.array([2.0 * self._random.next_double() - 1.0 for _ in range(n)])
                x = dict(weight=1.5 + self._random.next_double(), vector=self._random.real_vector(n),
                         second_vector=self._random.real_vector(n), normal=self._random.real_vector(n),
                         vector_array=vector_array, short_array=vector_array[:max(1, n - 1)].copy(),
                         basis=self._random.real_matrix(n, columns), orthonormal_basis=plane_basis,
                         plane_skew=plane_skew)
                for name, space in self.named_others:
                    m, b = self._subspace_construction_errors(space, x)
                    mismatch_stats[name].add(m)
                    bit_stats[name].add(b)
            except Exception:  # noqa: BLE001
                mismatch_stats.add_all(10.0)
                bit_stats.add_all(10.0)
        self.print_results("Subspace Construction vs Euclidean (dimensions / weight / span)", mismatch_stats)
        self.print_results("Subspace Construction vs Euclidean (bit mismatches)", bit_stats)

    def _subspace_construction_errors(self, space, x):
        n = self.dimensions
        e = self.euclidean_space
        acc = [0.0, 0.0]

        def compare(actual, expected):
            acc[0] += subspace_mismatch(actual, expected)
            acc[1] += subspace_bit_mismatches(actual, expected)

        wt = x["weight"]
        compare(space.scalar(wt), e.scalar(wt))
        compare(space.scalar_zero(), e.scalar_zero())
        compare(space.pseudoscalar(wt), e.pseudoscalar(wt))
        compare(space.vector_zero(), e.vector_zero())
        compare(space.vector(x["vector"], weight=wt), e.vector(x["vector"], weight=wt))
        compare(space.vector(x["vector_array"]), e.vector(x["vector_array"]))
        compare(space.vector(x["short_array"]), e.vector(x["short_array"]))
        compare(space.vector(), e.vector())
        compare(space.basis_subspace(0), e.basis_subspace(0))
        compare(space.basis_subspace(1, weight=wt), e.basis_subspace(1, weight=wt))
        if n >= 2:
            compare(space.basis_subspace(0, n - 1), e.basis_subspace(0, n - 1))
        indices = list(dict.fromkeys([0, n // 2, n - 1]))
        compare(space.basis_subspace(*indices), e.basis_subspace(*indices))
        compare(space.hyperplane_from_euclidean_normal(x["normal"], wt), e.hyperplane_from_euclidean_normal(x["normal"], wt))
        compare(space.subspace(x["basis"], wt), e.subspace(x["basis"], wt))
        compare(space.subspace(x["orthonormal_basis"], wt, True), e.subspace(x["orthonormal_basis"], wt, True))
        compare(space.subspace_from_columns(x["basis"]), e.subspace_from_columns(x["basis"]))
        compare(space.subspace_from_rows(x["basis"].T), e.subspace_from_rows(x["basis"].T))
        stacked = np.column_stack(list(x["basis"].T))
        compare(space.subspace(stacked), e.subspace(stacked))
        if n >= 2:
            compare(space.bivector_subspace(x["vector"], x["second_vector"], wt),
                    e.bivector_subspace(x["vector"], x["second_vector"], wt))
            fa, sa = list(x["vector"]), list(x["second_vector"])
            compare(space.bivector_subspace(fa, sa, wt), e.bivector_subspace(fa, sa, wt))
            compare(space.bivector_subspace_from_matrix(x["plane_skew"]), e.bivector_subspace_from_matrix(x["plane_skew"]))
        if n == 2:
            compare(space.bivector_subspace_2d(1.5), e.bivector_subspace_2d(1.5))
        if n == 3:
            compare(space.bivector_subspace_3d(1.0, 2.0, 3.0), e.bivector_subspace_3d(1.0, 2.0, 3.0))
            compare(space.trivector_3d(5.0), e.trivector_3d(5.0))
        concatenation = space.concatenate_bases(space.subspace(x["orthonormal_basis"], 1.0, True),
                                                space.vector(x["vector"], weight=wt))
        expected = e.concatenate_bases(e.subspace(x["orthonormal_basis"], 1.0, True), e.vector(x["vector"], weight=wt))
        acc[1] += bit_mismatches(concatenation, expected)
        return acc[0], acc[1]

    # -- 9. catalogues ------------------------------------------------------------------------------------------------

    def run_basis_subspaces_catalog_benchmark(self):
        stats = self._stats()
        e = self.euclidean_space
        for name, space in self.named_others:
            err = 0.0
            ea, aa = list(e.basis_subspaces()), list(space.basis_subspaces())
            err += 0.0 if len(aa) == len(ea) else 1.0
            err += sum(subspace_bit_mismatches(a, x) for a, x in zip(aa, ea))
            for grade in range(self.dimensions + 1):
                eg, ag = list(e.basis_subspaces(grade)), list(space.basis_subspaces(grade))
                err += 0.0 if len(ag) == len(eg) else 1.0
                err += sum(subspace_bit_mismatches(a, x) for a, x in zip(ag, eg))
            stats[name].add(err)
        self.print_results("Basis Subspace Catalogues vs Euclidean (bit mismatches)", stats)

    # -- 10. blade terms ----------------------------------------------------------------------------------------------

    def run_subspace_from_dictionary_benchmark(self):
        mismatch_stats, bit_stats = self._stats(), self._stats()
        n = self.dimensions
        e = self.euclidean_space
        for trial in range(min(self.trials, 20 * (n + 1))):
            try:
                grade = trial % (n + 1)
                weight = (-1.0 if self._random.next(2) == 0 else 1.0) * (0.5 + 1.5 * self._random.next_double())
                basis = random_dense(self._random, n, grade)
                terms = plucker_terms(basis, grade, weight, n)
                for name, space in self.named_others:
                    s, x = space.subspace_from_blade_terms(terms), e.subspace_from_blade_terms(terms)
                    es, ex = space.subspace_from_blade_terms({}), e.subspace_from_blade_terms({})
                    mismatch_stats[name].add(subspace_mismatch(s, x) + subspace_mismatch(es, ex))
                    bit_stats[name].add(subspace_bit_mismatches(s, x) + subspace_bit_mismatches(es, ex))
            except Exception:  # noqa: BLE001
                mismatch_stats.add_all(10.0)
                bit_stats.add_all(10.0)
        self.print_results("Subspace From Blade Terms vs Euclidean (dimensions / weight / span)", mismatch_stats)
        self.print_results("Subspace From Blade Terms vs Euclidean (bit mismatches)", bit_stats)

    # -- 11. bivectors ------------------------------------------------------------------------------------------------

    def run_bivector_construction_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        e = self.euclidean_space
        for _ in range(self.trials):
            try:
                coefficients = random_skew(self._random, n, 1.0)
                rotor = reference_exp(0.5 * random_skew(self._random, n, 1.0))
                u, v = self._random.real_vector(n), self._random.real_vector(n)
                plane_weight = 0.5 + 1.5 * self._random.next_double()
                for name, space in self.named_others:
                    def dev(actual, expected):
                        return relative_deviation(actual.coefficients_matrix, expected.coefficients_matrix)

                    err = 0.0
                    err += dev(space.zero_bivector(), e.zero_bivector())
                    err += dev(space.bivector_from_coefficients_matrix(coefficients),
                               e.bivector_from_coefficients_matrix(coefficients))
                    err += dev(space.bivector_from_isometry_generator_matrix(coefficients),
                               e.bivector_from_isometry_generator_matrix(coefficients))
                    err += dev(space.bivector_from_outer_product(u, v), e.bivector_from_outer_product(u, v))
                    if n >= 2:
                        plane = space.bivector_subspace(u, v, plane_weight)
                        eplane = e.bivector_subspace(u, v, plane_weight)
                        err += dev(space.bivector_from_subspace(plane), e.bivector_from_subspace(eplane))
                        err += dev(space.bivector_from_subspace_sum([plane, plane]),
                                   e.bivector_from_subspace_sum([eplane, eplane]))
                    err += dev(space.bivector_from_rotor_matrix(rotor), e.bivector_from_rotor_matrix(rotor))
                    err += dev(space.bivector_from_rotor_similitude(space.similitude_from_isometry_matrix(rotor, 1.0)),
                               e.bivector_from_rotor_similitude(e.similitude_from_isometry_matrix(rotor, 1.0)))
                    stats[name].add(err)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Bivector Construction vs Euclidean (relative deviations)", stats)

    # -- 12. similitudes ----------------------------------------------------------------------------------------------

    def run_similitude_construction_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        e = self.euclidean_space
        plane_columns = min(2, n)
        for _ in range(self.trials):
            try:
                plane_basis = self._random.orthogonal_matrix(n, plane_columns)
                if n >= 2:
                    a, b = plane_basis[:, 0], plane_basis[:, 1]
                    plane_skew = 0.4 * (np.outer(a, b) - np.outer(b, a))
                else:
                    plane_skew = np.zeros((1, 1))
                scale = 0.5 + self._random.next_double()
                plane_weight = 0.5 + self._random.next_double()
                u, v = self._random.real_vector(n), self._random.real_vector(n)
                generator = random_skew(self._random, n, 0.5)
                normals = self._random.real_matrix(n, min(n, 3))
                rotor = reference_exp(random_skew(self._random, n, 0.5))
                improper = self.reference_reflection_product(self._random.real_matrix(n, min(n, 3)))
                for name, space in self.named_others:
                    def cmp(actual, expected):
                        return (relative_deviation(actual.get_similarity_matrix(), expected.get_similarity_matrix())
                                + relative_deviation(get(actual, "scaling_factor"), get(expected, "scaling_factor"))
                                + bit_mismatches(get(actual, "reflection_vectors_matrix"),
                                                 get(expected, "reflection_vectors_matrix")))

                    err = 0.0
                    err += cmp(space.identity_similitude(scale), e.identity_similitude(scale))
                    err += cmp(space.similitude(normals, scale), e.similitude(normals, scale))
                    err += cmp(space.similitude_from_bivector_coefficients_matrix(plane_skew),
                               e.similitude_from_bivector_coefficients_matrix(plane_skew))
                    err += cmp(space.similitude_from_bivector_isometry_generator_matrix(generator),
                               e.similitude_from_bivector_isometry_generator_matrix(generator))
                    err += cmp(space.similitude_from_isometry_matrix(rotor, scale),
                               e.similitude_from_isometry_matrix(rotor, scale))
                    err += cmp(space.similitude_from_isometry_matrix(improper, scale),
                               e.similitude_from_isometry_matrix(improper, scale))
                    err += cmp(space.similitude_from_similarity_matrix(scale * rotor),
                               e.similitude_from_similarity_matrix(scale * rotor))
                    if n >= 2:
                        plane = space.bivector_subspace(u, v, plane_weight)
                        eplane = e.bivector_subspace(u, v, plane_weight)
                        err += cmp(space.similitude_from_bivector(plane, scale), e.similitude_from_bivector(eplane, scale))
                        err += cmp(space.similitude_from_bivector(space.bivector_from_coefficients_matrix(plane_skew)),
                                   e.similitude_from_bivector(e.bivector_from_coefficients_matrix(plane_skew)))
                    stats[name].add(err)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Similitude Construction vs Euclidean (relative deviations + normal bit mismatches)", stats)

    # -- 13. generator conversion -------------------------------------------------------------------------------------

    def run_generator_conversion_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        e = self.euclidean_space
        for _ in range(self.trials):
            try:
                c = random_skew(self._random, n, 1.0)
                symmetric = random_dense(self._random, n, n) + random_dense(self._random, n, n).T
                perturbed = c + 1e-3 * symmetric
                small_rotor = reference_exp(0.2 * c)
                rotor = reference_exp(c)
                for name, other in self.named_others:
                    rd = relative_deviation
                    err = 0.0
                    err += rd(other.bivector_isometry_generator_from_coefficients_matrix(c),
                              e.bivector_isometry_generator_from_coefficients_matrix(c))
                    err += rd(other.bivector_coefficients_from_isometry_generator_matrix(c),
                              e.bivector_coefficients_from_isometry_generator_matrix(c))
                    err += rd(other.bivector_coefficients_from_isometry_generator_matrix(perturbed),
                              e.bivector_coefficients_from_isometry_generator_matrix(perturbed))
                    err += rd(other.bivector_coefficients_matrix_from_rotor_matrix(small_rotor),
                              e.bivector_coefficients_matrix_from_rotor_matrix(small_rotor))
                    err += rd(other.bivector_isometry_generator_matrix_from_rotor_matrix(rotor),
                              e.bivector_isometry_generator_matrix_from_rotor_matrix(rotor))
                    stats[name].add(err)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Generator Conversion & Rotor Logarithms vs Euclidean (relative deviations)", stats)

    # -- 14. eigenspaces ----------------------------------------------------------------------------------------------

    @staticmethod
    def _eigenspace_mismatch(expected: dict, actual: dict) -> float:
        err = 0.0
        entries = list(actual.items())
        used = [False] * len(entries)
        for lam, es in expected.items():
            tol = 1e-6 * max(1.0, abs(complex(lam)))
            index = -1
            for j, (key, _) in enumerate(entries):
                if not used[j] and abs(complex(key) - complex(lam)) <= tol:
                    index = j
                    break
            if index < 0:
                err += 1.0
                continue
            used[index] = True
            err += subspace_mismatch(entries[index][1], es)
        return err + sum(1.0 for u in used if not u)

    def run_eigenspaces_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        e = self.euclidean_space
        for _ in range(self.trials):
            try:
                m = self._random.real_matrix(n, n)
                defective = self.defective_map()
                for name, space in self.named_others:
                    err = 0.0
                    for lm in (m, defective):
                        err += self._eigenspace_mismatch(e.get_standard_eigenspaces(lm), space.get_standard_eigenspaces(lm))
                        err += self._eigenspace_mismatch(e.get_invariant_eigenspaces(lm),
                                                         space.get_invariant_eigenspaces(lm))
                        err += self._eigenspace_mismatch(e.get_generalized_eigenspaces(lm),
                                                         space.get_generalized_eigenspaces(lm))
                    stats[name].add(err)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Eigenspace Decompositions vs Euclidean (eigenvalue pairs + subspace mismatches)", stats)

    # -- 15. random generators ----------------------------------------------------------------------------------------

    def run_random_generator_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        grade = min(2, max(1, n - 1))
        for trial in range(self.trials):
            try:
                for name, space in self.named_others:
                    stats[name].add(self._random_generator_errors(space, trial, grade))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Random Generators vs Euclidean (same seed: bit mismatches + deviations)", stats)

    def _random_generator_errors(self, space, trial, grade) -> float:
        n = self.dimensions
        e = self.euclidean_space
        seed = 7919 * (trial + 1) + n
        count = max(1, min(n, 1 + trial % 3))
        scale = 0.5 + self._random.next_double()
        sb = subspace_bit_mismatches
        err = 0.0
        err += 0.0 if float(space.random_scalar(rng(seed)).weight) == float(e.random_scalar(rng(seed)).weight) else 1.0
        err += sb(space.random_vector(rng(seed), -2.0, 3.0), e.random_vector(rng(seed), -2.0, 3.0))
        if n >= 2:
            err += sb(space.random_bivector_subspace(rng(seed)), e.random_bivector_subspace(rng(seed)))
        err += sb(space.random_hyperplane(rng(seed)), e.random_hyperplane(rng(seed)))
        err += sb(space.random_subspace(grade, rng(seed)), e.random_subspace(grade, rng(seed)))
        err += bit_mismatches(space.random_bivector(rng(seed)).coefficients_matrix,
                              e.random_bivector(rng(seed)).coefficients_matrix)
        err += bit_mismatches(space.random_bivector_isometry_generator_matrix(rng(seed), -1.0, 1.0),
                              e.random_bivector_isometry_generator_matrix(rng(seed), -1.0, 1.0))
        err += bit_mismatches(space.random_orthonormal_matrix(rng(seed), -1.0, 1.0),
                              e.random_orthonormal_matrix(rng(seed), -1.0, 1.0))
        s = space.random_similitude(rng(seed), count, scale)
        se = e.random_similitude(rng(seed), count, scale)
        err += relative_deviation(s.get_similarity_matrix(), se.get_similarity_matrix())
        err += 0.0 if get(s, "scaling_factor") == get(se, "scaling_factor") else 1.0
        err += bit_mismatches(get(s, "reflection_vectors_matrix"), get(se, "reflection_vectors_matrix"))
        q = np.asarray(space.random_orthonormal_matrix(), dtype=float)
        err += float(np.linalg.norm(q.T @ q - np.eye(n))) / n
        return err

    # -- 16. coordinate transforms and text ---------------------------------------------------------------------------

    def run_coordinate_transform_text_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        e = self.euclidean_space
        subscripts = [f"e{i}" for i in range(n)]
        for _ in range(self.trials):
            try:
                v = self._random.real_vector(n)
                for name, space in self.named_others:
                    err = 0.0
                    t, et = space.get_metric_coordinate_transform(), e.get_metric_coordinate_transform()
                    if t is None or et is None:
                        err += 1.0
                    else:
                        t = np.asarray(t, dtype=float)
                        err += relative_deviation(t, et)
                        err += float(np.linalg.norm(t.T @ t - e.get_metric_matrix()))
                    err += 0.0 if space.to_ga_text(v) == e.to_ga_text(v) else 1.0
                    err += 0.0 if space.to_ga_latex(v) == e.to_ga_latex(v) else 1.0
                    err += 0.0 if space.to_ga_text(v, subscripts) == e.to_ga_text(v, subscripts) else 1.0
                    err += 0.0 if space.to_ga_latex(v, subscripts) == e.to_ga_latex(v, subscripts) else 1.0
                    stats[name].add(err)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Coordinate Transform & GA Text vs Euclidean (deviations + text mismatches)", stats)

    # -- 17. representation-specific members --------------------------------------------------------------------------

    def run_representation_specific_api_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        columns = min(n, 4)
        for _ in range(self.trials):
            try:
                v = self._random.real_vector(n)
                frame = random_dense(self._random, n, columns)
                square = self._random.real_matrix(n, n)
                form = random_dense(self._random, n, n) + random_dense(self._random, n, n).T
                biv = random_skew(self._random, n, 1.0)
                sylvester = self._sylvester_api_errors(v, frame, square, form, biv)
                stats["Canonical"].add(0.0)
                stats["Sylvester"].add(sylvester)
                stats["Witt"].add(0.0)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Representation-Specific Members vs Euclidean Metric (identity maps + orthogonalization)",
                           stats)

    def _sylvester_api_errors(self, v, frame, square, form, biv) -> float:
        s = self.sylvester_space
        bm = bit_mismatches
        err = 0.0
        err += bm(s.map_vector_to_base_space(v), v) + bm(s.map_vector_from_base_space(v), v)
        err += bm(s.map_column_vectors_to_base_space(frame), frame) + bm(s.map_column_vectors_from_base_space(frame), frame)
        err += bm(s.map_operator_to_base_space(square), square) + bm(s.map_operator_from_base_space(square), square)
        err += bm(s.map_bilinear_form_to_base_space(form), form) + bm(s.map_bilinear_form_from_base_space(form), form)
        err += bm(s.map_bivector_to_base_space(biv), biv) + bm(s.map_bivector_from_base_space(biv), biv)
        err += bm(s.map_to_diagonal(v), v) + bm(s.map_from_diagonal(v), v)
        err += bm(s.map_to_diagonal(frame), frame) + bm(s.map_from_diagonal(frame), frame)
        err += bm(s.map_vector_from_base_space(s.map_vector_to_base_space(v)), v)
        err += bm(s.map_column_vectors_from_base_space(s.map_column_vectors_to_base_space(frame)), frame)
        err += bm(s.map_operator_from_base_space(s.map_operator_to_base_space(square)), square)
        err += self._metric_orthogonalization_errors(s.get_metric_orthogonal_basis(frame), frame)
        err += self._metric_orthogonalization_errors(s.get_metric_orthogonal_basis_via_mgs(frame), frame)
        return err

    def _metric_orthogonalization_errors(self, orthogonal, basis) -> float:
        g = np.asarray(self.sylvester_space.get_metric_gram_matrix(orthogonal), dtype=float)
        off = float(np.sum(np.abs(np.tril(g, -1))))
        return off + span_mismatch(orthogonal, basis)
