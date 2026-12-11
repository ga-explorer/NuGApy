"""Port of ``Validations/Subspaces/WittSubspaceAccuracyEvaluator.cs``.

The structural benchmarks are textually those of the canonical evaluator and are reused from
:class:`CanonicalSubspaceAccuracyEvaluator`; SetSpace targets ``WittQuadraticSpace.Euclidean`` and
the Witt null-pair / tail structure check is ported here.
"""

from __future__ import annotations

import numpy as np

from ..spaces.witt import WittQuadraticSpace
from .canonical_subspace import CanonicalSubspaceAccuracyEvaluator as _Can
from .quadratic_subspace_suite import QuadraticSubspaceSuite
from .statistics import DataStatistics
from .witt_spaces import WittEvaluatorBase, run_family


class WittSubspaceAccuracyEvaluator(WittEvaluatorBase):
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
    run_local_world_coordinate_roundtrip_benchmark = _Can.run_local_world_coordinate_roundtrip_benchmark
    run_to_world_coordinates_in_subspace_benchmark = _Can.run_to_world_coordinates_in_subspace_benchmark
    run_operators_match_methods_benchmark = _Can.run_operators_match_methods_benchmark
    run_operators_unary_plus_benchmark = _Can.run_operators_unary_plus_benchmark
    run_get_bivector_matrix_skew_benchmark = _Can.run_get_bivector_matrix_skew_benchmark
    run_to_ga_text_benchmark = _Can.run_to_ga_text_benchmark
    run_pseudoscalar_benchmark = _Can.run_pseudoscalar_benchmark
    run_to_vector_benchmark = _Can.run_to_vector_benchmark
    run_spanning_vectors_benchmark = _Can.run_spanning_vectors_benchmark
    run_enumeration_benchmark = _Can.run_enumeration_benchmark
    run_euclidean_hyperplane_normal_benchmark = _Can.run_euclidean_hyperplane_normal_benchmark
    run_filter_basis_vectors_benchmark = _Can.run_filter_basis_vectors_benchmark
    run_basis_vectors_as_subspaces_benchmark = _Can.run_basis_vectors_as_subspaces_benchmark

    def __init__(self, space, space_name: str, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(space, space_name, trials, seed, verbose)
        self.suite = QuadraticSubspaceSuite(space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [
            self.run_constructor_benchmark, self.run_constructor_assume_orthonormal_benchmark, self.run_scalar_subspace_benchmark,
            self.run_vector_subspace_benchmark, self.run_zero_vector_benchmark, self.run_grade_queries_benchmark,
            self.run_dual_subspace_dimensions_benchmark, self.run_set_weight_benchmark, self.run_negative_benchmark,
            self.run_times_divide_benchmark, self.run_local_world_coordinate_roundtrip_benchmark,
            self.run_to_world_coordinates_in_subspace_benchmark, self.run_operators_match_methods_benchmark,
            self.run_operators_unary_plus_benchmark, self.run_get_bivector_matrix_skew_benchmark, self.run_to_ga_text_benchmark,
            self.run_pseudoscalar_benchmark, self.run_to_vector_benchmark, self.run_spanning_vectors_benchmark,
            self.run_enumeration_benchmark, self.run_euclidean_hyperplane_normal_benchmark, self.run_set_space_benchmark,
            self.run_filter_basis_vectors_benchmark, self.run_basis_vectors_as_subspaces_benchmark,
            self.suite.run_all, self.run_witt_null_pair_structure_benchmark,
        ]

    def run_set_space_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        new_space = WittQuadraticSpace.euclidean(self.n)
        for _ in range(self.trials):
            sub = self.rsub(k)
            moved = sub.set_space(new_space)
            err = float(abs(moved.subspace_dimensions - sub.subspace_dimensions)
                        + abs(moved.space_dimensions - sub.space_dimensions))
            err += 0.0 if moved.is_same_span(sub.set_space(new_space)) else 1.0   # B5
            s.add(err)
        self.print_results("SetSpace", s)

    def run_witt_null_pair_structure_benchmark(self):
        s = DataStatistics()
        sp, n = self.space, self.n
        err = 0.0
        try:
            p, q, r = sp.positive_dimensions, sp.negative_dimensions, sp.null_pair_count
            err += 0.0 if r == min(p, q) else 1.0
            err += 0.0 if sp.tail_dimensions == abs(p - q) else 1.0
            err += 0.0 if sp.tail_sign == (1.0 if p >= q else -1.0) else 1.0
            for i in range(r):
                a, b = sp.basis_vector(2 * i), sp.basis_vector(2 * i + 1)
                for e in (a, b):
                    line = sp.vector(e)
                    err += 0.0 if line.is_null() else 1.0
                    err += abs(line.magnitude_squared())
                err += abs(sp.vector(a + b).magnitude_squared() - 2.0)
                err += abs(sp.vector(a - b).magnitude_squared() + 2.0)
                plane = sp.basis_subspace(2 * i, 2 * i + 1)
                err += 1.0 if plane.is_null() else 0.0
                err += abs(plane.squared() - 1.0)
            for j in range(2 * r, n):
                axis = sp.basis_subspace(j)
                err += 1.0 if axis.is_null() else 0.0
                err += abs(axis.magnitude_squared() - sp.tail_sign)
        except MemoryError:
            raise
        except Exception:  # noqa: BLE001 - C# catch (Exception e) when not OOM
            err += 10.0
        s.add(err)
        self.print_results("Witt null-pair / tail structure (r = min(p, q), TailSign)", s)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    return run_family(WittSubspaceAccuracyEvaluator, dimensions_list, trials, seed, verbose)


__all__ = ["WittSubspaceAccuracyEvaluator", "run_full_benchmarks"]
