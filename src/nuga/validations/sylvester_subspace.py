"""Port of ``Validations/Subspaces/SylvesterSubspaceAccuracyEvaluator.cs``.

The structural benchmarks whose C# text matches ``CanonicalSubspaceAccuracyEvaluator`` (up to the
n ≥ 1 guards the canonical port already carries) are reused from
:class:`CanonicalSubspaceAccuracyEvaluator`. The Sylvester-specific ones (constructor, relative
local/world roundtrip, metric-orthogonal bases, magnitude-preserving isometries scaled by ‖M‖,
κ(G)-relative gap distance, SetSpace with span check) are ported here.
"""

from __future__ import annotations

import numpy as np

from ..spaces.sylvester import SylvesterQuadraticSpace
from .canonical_subspace import CanonicalSubspaceAccuracyEvaluator as _Can
from .quadratic_subspace_suite import QuadraticSubspaceSuite, fro, l2
from .statistics import DataStatistics
from .sylvester_spaces import SylvesterEvaluatorBase, run_family


class SylvesterSubspaceAccuracyEvaluator(SylvesterEvaluatorBase):
    # Benchmarks shared verbatim with the canonical evaluator
    rsub = _Can.rsub
    run_constructor_benchmark = _Can.run_constructor_benchmark
    run_constructor_assume_orthonormal_benchmark = _Can.run_constructor_assume_orthonormal_benchmark
    run_scalar_subspace_benchmark = _Can.run_scalar_subspace_benchmark
    run_vector_subspace_benchmark = _Can.run_vector_subspace_benchmark
    run_zero_vector_benchmark = _Can.run_zero_vector_benchmark
    run_grade_queries_benchmark = _Can.run_grade_queries_benchmark
    run_dual_subspace_dimensions_benchmark = _Can.run_dual_subspace_dimensions_benchmark
    run_set_weight_benchmark = _Can.run_set_weight_benchmark
    run_negative_benchmark = _Can.run_negative_benchmark
    run_times_divide_benchmark = _Can.run_times_divide_benchmark
    run_to_world_coordinates_in_subspace_benchmark = _Can.run_to_world_coordinates_in_subspace_benchmark
    run_operators_match_methods_benchmark = _Can.run_operators_match_methods_benchmark
    run_operators_unary_plus_benchmark = _Can.run_operators_unary_plus_benchmark
    run_align_with_basis_benchmark = _Can.run_align_with_basis_benchmark
    run_get_bivector_matrix_skew_benchmark = _Can.run_get_bivector_matrix_skew_benchmark
    run_to_ga_text_benchmark = _Can.run_to_ga_text_benchmark
    run_pseudoscalar_benchmark = _Can.run_pseudoscalar_benchmark
    run_to_vector_benchmark = _Can.run_to_vector_benchmark
    run_spanning_vectors_benchmark = _Can.run_spanning_vectors_benchmark
    run_enumeration_benchmark = _Can.run_enumeration_benchmark
    run_euclidean_hyperplane_normal_benchmark = _Can.run_euclidean_hyperplane_normal_benchmark
    run_filter_basis_vectors_benchmark = _Can.run_filter_basis_vectors_benchmark
    run_basis_vectors_as_subspaces_benchmark = _Can.run_basis_vectors_as_subspaces_benchmark

    def __init__(self, test_space, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(test_space, trials, seed, verbose)
        self.suite = QuadraticSubspaceSuite(self.space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [
            self.run_constructor_benchmark, self.run_constructor_assume_orthonormal_benchmark, self.run_scalar_subspace_benchmark,
            self.run_vector_subspace_benchmark, self.run_zero_vector_benchmark, self.run_grade_queries_benchmark,
            self.run_dual_subspace_dimensions_benchmark, self.run_set_weight_benchmark, self.run_negative_benchmark,
            self.run_times_divide_benchmark, self.run_sylvester_metric_orthogonal_basis_benchmark,
            self.run_local_world_coordinate_roundtrip_benchmark, self.run_to_world_coordinates_in_subspace_benchmark,
            self.run_gap_distance_benchmark, self.run_operators_match_methods_benchmark, self.run_operators_unary_plus_benchmark,
            self.run_map_using_isometry_benchmark, self.run_align_with_basis_benchmark, self.run_get_bivector_matrix_skew_benchmark,
            self.run_to_ga_text_benchmark, self.run_pseudoscalar_benchmark, self.run_to_vector_benchmark,
            self.run_spanning_vectors_benchmark, self.run_enumeration_benchmark, self.run_euclidean_hyperplane_normal_benchmark,
            self.run_set_space_benchmark, self.run_filter_basis_vectors_benchmark, self.run_basis_vectors_as_subspaces_benchmark,
            self.suite.run_all,
        ]

    # ---------------------------------------------------------------------------------- helpers
    def _gram_scale(self, k: int) -> float:
        return self.metric_norm**k

    def _weighted_gram_scale(self, sub) -> float:
        return max(sub.weight * sub.weight, 5e-324) * self._gram_scale(sub.subspace_dimensions)

    def _off_diagonal_gram_error(self, w) -> float:
        g = w.T @ self.reference_metric @ w
        off = g - np.diag(np.diag(g))
        return float(np.linalg.norm(off)) / (self.metric_norm * max(fro(w) ** 2, 5e-324))

    @staticmethod
    def _span_residual(projector, w) -> float:
        return fro(w - projector @ w) / max(fro(w), 5e-324)

    def _gram_condition_number(self, sub) -> float:
        if sub.subspace_dimensions == 0:
            return 1.0
        q = sub.basis_matrix
        sv = np.linalg.svd(q.T @ self.reference_metric @ q, compute_uv=False)
        return max(1.0, sv[0] / sv[-1]) if sv[-1] > 0.0 else float("inf")

    # ---------------------------------------------------------------------------------- benchmarks
    def run_sylvester_metric_orthogonal_basis_benchmark(self):
        evd, mgs = DataStatistics(), DataStatistics()
        mgs_tested = 0
        k = min(self.n, 3)
        for _ in range(self.trials):
            sub = self.rsub(k)
            q = sub.basis_matrix
            projector = q @ q.T
            try:
                w = sub.get_metric_orthogonal_basis()
                evd.add(self._off_diagonal_gram_error(w) + self._span_residual(projector, w))
            except Exception:  # noqa: BLE001
                evd.add(10.0)
            try:
                w = sub.get_metric_orthogonal_basis_via_mgs()
                mgs.add(self._off_diagonal_gram_error(w) + self._span_residual(projector, w))
                mgs_tested += 1
            except RuntimeError:
                pass
            except Exception:  # noqa: BLE001
                mgs.add(10.0)
                mgs_tested += 1
        self.print_results("SylvesterSubspace.GetMetricOrthogonalBasis (diagonal Gram + span)", evd)
        if mgs_tested > 0:
            self.print_results("SylvesterSubspace.GetMetricOrthogonalBasisViaMgs (diagonal Gram + span)", mgs)

    def run_local_world_coordinate_roundtrip_benchmark(self):
        s, k = DataStatistics(), min(self.n, 3)
        for _ in range(self.trials):
            sub = self.rsub(k)
            local = self._random.real_vector(k)
            world = sub.to_world_coordinates(local)
            s.add(l2(np.ravel(sub.to_local_coordinates(world)) - local) / l2(local))
        self.print_results("Local ↔ World Roundtrip", s)

    def run_gap_distance_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            s1, s2 = self.rsub(k), self.rsub(k)
            k1 = self._gram_condition_number(s1)
            conditioning = max(k1, self._gram_condition_number(s2))
            gap = s1.get_gap_distance(s2)
            gap_reverse = s2.get_gap_distance(s1)
            same = s1.get_gap_distance(s1.randomize_basis(self._random.generator))
            err = max(0.0, -gap) + max(0.0, gap - 1.0)
            err += abs(gap * gap - gap_reverse * gap_reverse) / conditioning
            err += same * same / k1
            s.add(err)
        self.print_results("Gap Distance (squared, relative to κ(G))", s)

    def run_map_using_isometry_benchmark(self):
        if not self.space.is_pseudo_euclidean:
            return
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            try:
                sub = self.rsub(k)
                r = (self.space.random_bivector(self._random.generator) * (0.1 / self.metric_norm)).exp_as_matrix()
                mapped = sub.map_using(r)
                amplification = max(1.0, float(np.linalg.norm(r, 2))) ** (2 * k)
                err = abs(mapped.magnitude_squared() - sub.magnitude_squared()) / (self._weighted_gram_scale(sub) * amplification)
                if self.space.is_euclidean:
                    err += abs(mapped.abs_weight - sub.abs_weight)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("MapUsing Isometry Preserves Magnitude (relative)", s)

    def run_set_space_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        new_space = SylvesterQuadraticSpace.euclidean(self.n)
        for _ in range(self.trials):
            sub = self.rsub(k)
            moved = sub.set_space(new_space)
            err = float(abs(moved.subspace_dimensions - sub.subspace_dimensions) + abs(moved.space_dimensions - sub.space_dimensions))
            err += 0.0 if moved.is_same_span(sub.set_space(new_space)) else 1.0
            s.add(err)
        self.print_results("SetSpace", s)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    return run_family(SylvesterSubspaceAccuracyEvaluator, dimensions_list, trials, seed, verbose)


__all__ = ["SylvesterSubspaceAccuracyEvaluator", "run_full_benchmarks"]
