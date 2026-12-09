"""Port of ``Validations/Subspaces/QuadraticSubspacesEuclideanAccuracyEvaluator.cs``.

Cross-representation accuracy evaluator for the Euclidean metric on the subspace (blade) classes: ``EuclideanSubspace``
(the reference), ``CanonicalSubspace``, ``SylvesterSubspace`` and ``WittSubspace`` over the Euclidean space of each
representation. All four carry ``M = I``, so every subspace computation must agree: bit for bit where the library
delegates to the shared Grassmann kernel, otherwise within rounding of the Euclidean class. Each benchmark builds a
blade identically in the four spaces and compares one computation of the Canonical, Sylvester and Witt classes against
the Euclidean class: bit-level where the kernel is shared, by dimension, weight and span otherwise, and by decision for
predicates.

Porting notes: rows without a Python counterpart are skipped, namely the ``ToVGa*`` conversions, ``ToVectorNd``,
``ToVector2D/3D/4D`` and ``ToVectorCopyToArray1D``. ``new Random(seed)`` for ``RandomizeBasis`` becomes
``numpy.random.default_rng(seed)``, identically on both sides.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.sylvester import SylvesterQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from ..subspaces.canonical import CanonicalSubspace
from ..subspaces.euclidean import EuclideanSubspace
from ..subspaces.witt import WittSubspace
from .cross_rep_common import (
    CrossRepresentationEvaluatorBase,
    PerSpaceStatistics,
    bit_mismatches,
    random_skew,
    reference_exp,
    relative_deviation,
    span_mismatch,
)
from .oracle_common import rng

REPRESENTATION_NAMES = ("Canonical", "Sylvester", "Witt")


def _random_frame(random, rows: int, columns: int) -> np.ndarray:
    if columns <= 0:
        return np.zeros((rows, 0))
    return random.orthogonal_matrix(rows, min(rows, max(1, columns)))


def _subspace_mismatch(actual, expected) -> float:
    return ((0.0 if actual.subspace_dimensions == expected.subspace_dimensions else 1.0)
            + relative_deviation(float(actual.weight), float(expected.weight))
            + span_mismatch(actual.get_basis_matrix(), expected.get_basis_matrix()))


def _subspace_bits(actual, expected) -> float:
    return ((0.0 if actual.subspace_dimensions == expected.subspace_dimensions else 1.0)
            + (0.0 if float(actual.weight) == float(expected.weight) else 1.0)
            + bit_mismatches(actual.get_basis_matrix(), expected.get_basis_matrix()))


def _det_value(det) -> float:
    sign, log_abs = det[0], det[1]
    return 0.0 if sign == 0 else float(sign) * float(np.exp(log_abs))


def _det_value_inverse(det) -> float:
    value = _det_value(det)
    return float("inf") if value == 0.0 else 1.0 / value


def _enumerable_deviation(actual, expected) -> float:
    return float(sum(relative_deviation(float(a), float(e)) for a, e in zip(list(actual), list(expected))))


def _same(a, b) -> float:
    return 0.0 if a == b else 1.0


class QuadraticSubspacesEuclideanAccuracyEvaluator(CrossRepresentationEvaluatorBase):
    """EuclideanSubspace (reference) vs CanonicalSubspace / SylvesterSubspace / WittSubspace."""

    def __init__(self, dimensions: int, trials: int = 1000, seed: int = 42):
        super().__init__("", dimensions, trials, seed)
        self.euclidean_space = EuclideanQuadraticSpace.euclidean(dimensions)
        self.canonical_space = CanonicalQuadraticSpace.euclidean(dimensions)
        self.sylvester_space = SylvesterQuadraticSpace.euclidean(dimensions)
        self.witt_space = WittQuadraticSpace.euclidean(dimensions)
        self.named_others = [("Canonical", self.canonical_space), ("Sylvester", self.sylvester_space),
                             ("Witt", self.witt_space)]

    @staticmethod
    def run_full_benchmarks(trials: int = 1000, seed: int = 42, min_dimensions: int = 2, max_dimensions: int = 13,
                            dimensions_list=None) -> list["QuadraticSubspacesEuclideanAccuracyEvaluator"]:
        dims = list(dimensions_list) if dimensions_list else list(range(min_dimensions, max_dimensions + 1))
        evaluators = []
        for n in dims:
            e = QuadraticSubspacesEuclideanAccuracyEvaluator(n, trials, seed)
            e.run_full_benchmark()
            evaluators.append(e)
        return evaluators

    def _stats(self) -> PerSpaceStatistics:
        return PerSpaceStatistics(REPRESENTATION_NAMES)

    def _measure_all(self, stats: PerSpaceStatistics, measure: Callable) -> None:
        """C# local ``Measure`` called for the three representations inside one try block."""
        for name, space in self.named_others:
            stats[name].add(measure(space))

    def run_full_benchmark(self) -> None:
        self.out(f"--- Accuracy Benchmark: Euclidean Metric Cross-Representation, Subspaces (dim={self.dimensions}) "
                 f"over {self.trials} trials ---")
        self.out("    EuclideanSubspace vs CanonicalSubspace / SylvesterSubspace / WittSubspace")
        self.out("")
        self.run_construction_state_benchmark()
        self.run_span_predicate_benchmark()
        self.run_weight_algebra_benchmark()
        self.run_dual_benchmark()
        self.run_product_benchmark()
        self.run_projection_reflection_benchmark()
        self.run_join_factor_benchmark()
        self.run_angle_distance_benchmark()
        self.run_linear_map_benchmark()
        self.run_decompose_interpolate_benchmark()
        self.run_alignment_benchmark()
        self.run_export_random_benchmark()
        self.run_factory_operator_benchmark()

    # -- 1. Construction state ---------------------------------------------------------------------------------------

    def run_construction_state_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        grade = 1 + (1 if n > 2 else 0)
        for _ in range(self.trials):
            try:
                basis = _random_frame(r, n, grade)
                other_basis = _random_frame(r, n, grade)
                weight = 1.5 + r.next_double()
                other_weight = -1.0 - r.next_double()
                unit_weight = 0.5 + 1.5 * r.next_double()
                pseudoscalar_basis = _random_frame(r, n, n)
                for name, space in self.named_others:
                    stats[name].add(self._construction_state_errors(
                        space, basis, other_basis, weight, other_weight, unit_weight, pseudoscalar_basis, grade))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Construction State & Gram Data vs Euclidean (bit mismatches + deviations + flags)", stats)

    def _construction_state_errors(self, space, basis, other_basis, weight, other_weight, unit_weight,
                                   pseudoscalar_basis, grade) -> float:
        e = self.euclidean_space
        blade, expected = space.subspace(basis, weight), e.subspace(basis, weight)
        cross, expected_cross = space.subspace(other_basis, other_weight), e.subspace(other_basis, other_weight)
        err = 0.0
        err += _subspace_bits(blade, expected)
        for attr in ("space_dimensions", "dual_subspace_dimensions", "grade", "weight", "abs_weight"):
            err += _same(getattr(blade, attr), getattr(expected, attr))
        err += _same(len(blade), len(expected))

        err += _same(blade.is_valid(), expected.is_valid())
        err += _same(blade.is_valid(1e-9), expected.is_valid(1e-9))
        for name in ("is_zero", "is_near_unit_weight", "is_near_zero", "is_scalar", "is_vector", "is_bivector",
                     "is_trivector"):
            err += _same(getattr(blade, name)(), getattr(expected, name)())
        err += _same(blade.is_near_zero(1e-12), expected.is_near_zero(1e-12))
        err += _same(blade.is_of_grade(grade), expected.is_of_grade(grade))

        for attr in ("metric_gram_matrix", "weighted_metric_gram_matrix", "metric_gram_pseudo_inverse",
                     "metric_inverse_square_root"):
            err += bit_mismatches(getattr(blade, attr), getattr(expected, attr))
        err += bit_mismatches(blade.get_reciprocal_basis(), expected.get_reciprocal_basis())
        err += _same(blade.metric_gram_rank, expected.metric_gram_rank)

        det, expected_det = blade.metric_gram_matrix_determinant, expected.metric_gram_matrix_determinant
        err += abs(_det_value(det) - _det_value(expected_det))
        err += abs(_det_value_inverse(det) - _det_value_inverse(expected_det))
        err += abs(float(det[1]) - float(expected_det[1]))
        err += _same(det[0] == 0, expected_det[0] == 0)
        err += _same(det[0] > 0, expected_det[0] > 0)

        err += abs(blade.metric_volume() - expected.metric_volume())
        for name in ("hermitian_norm_squared", "hermitian_norm", "magnitude_squared", "squared", "magnitude"):
            err += relative_deviation(getattr(blade, name)(), getattr(expected, name)())
        err += relative_deviation(blade.inner_product(blade), expected.inner_product(expected))
        err += relative_deviation(blade.inner_product(cross), expected.inner_product(expected_cross))

        full = space.subspace(pseudoscalar_basis, unit_weight)
        expected_full = e.subspace(pseudoscalar_basis, unit_weight)
        err += _subspace_bits(full, expected_full)
        o, eo = full.pseudoscalar_orientation(), expected_full.pseudoscalar_orientation()
        err += _same(o == 0, eo == 0)
        err += _same(o > 0, eo > 0)
        err += abs(full.pseudoscalar_scaling_factor() - expected_full.pseudoscalar_scaling_factor())
        return err

    # -- 2. Span predicates ---------------------------------------------------------------------------------------------

    def run_span_predicate_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        for _ in range(self.trials):
            try:
                grade = 1 + r.next(max(1, min(n, 3)))
                basis = _random_frame(r, n, grade)
                same_span_frame = basis @ reference_exp(0.3 * random_skew(r, grade, 0.1))
                independent = _random_frame(r, n, grade)
                outside = r.real_vector(n)
                weight = 0.5 + 1.5 * r.next_double()
                ow = weight * 0.5 + 0.5

                def measure(space):
                    blade, rotated, other = (space.subspace(basis, weight), space.subspace(same_span_frame, weight),
                                             space.subspace(independent, ow))
                    eb, er, eo = e.subspace(basis, weight), e.subspace(same_span_frame, weight), e.subspace(independent, ow)
                    err = 0.0
                    err += _same(blade.is_same_span(rotated), eb.is_same_span(er))
                    err += _same(blade.is_same_span(other), eb.is_same_span(eo))
                    err += _same(blade.is_same_oriented_span(rotated), eb.is_same_oriented_span(er))
                    err += _same(blade.is_same_oriented_span(other), eb.is_same_oriented_span(eo))
                    err += _same(blade.is_same_subspace(rotated), eb.is_same_subspace(er))
                    err += _same(blade.is_same_subspace(other), eb.is_same_subspace(eo))
                    err += _same(blade.is_negative_subspace(blade.negative()), eb.is_negative_subspace(eb.negative()))
                    err += _same(blade.is_same_unoriented_subspace(rotated), eb.is_same_unoriented_subspace(er))
                    err += relative_deviation(blade.get_relative_scale(rotated), eb.get_relative_scale(er))
                    err += relative_deviation(blade.get_relative_scale(other.times(2.0)),
                                              eb.get_relative_scale(eo.times(2.0)))
                    err += _same(blade.contains_vector(basis[:, 0]), eb.contains_vector(basis[:, 0]))
                    err += _same(blade.contains_vector(outside), eb.contains_vector(outside))
                    err += _same(blade.contains(other), eb.contains(eo))
                    err += _same(blade.contains(rotated), eb.contains(er))
                    err += _same(blade.is_orthogonal_to(other), eb.is_orthogonal_to(eo))
                    err += _same(blade.is_isoclinic_to(rotated), eb.is_isoclinic_to(er))
                    err += _same(blade.is_null(), eb.is_null())
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Span & Orientation Predicates vs Euclidean (disagreements + scale deviations)", stats)

    # -- 3. Weight algebra ------------------------------------------------------------------------------------------------

    def run_weight_algebra_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        columns = min(2, n)
        scale = 0.5 + 1.5 * r.next_double()
        sm = _subspace_mismatch
        for _ in range(self.trials):
            try:
                basis = _random_frame(r, n, columns)
                parallel_basis = np.array(basis)
                vector = r.real_vector(n)
                weight = 0.5 + 1.5 * r.next_double()
                pw = weight * 0.5 + 0.25

                def measure(space):
                    blade, parallel = space.subspace(basis, weight), space.subspace(parallel_basis, pw)
                    sb, vb = space.scalar(weight), space.vector(vector, weight)
                    eb, ep = e.subspace(basis, weight), e.subspace(parallel_basis, pw)
                    es, ev = e.scalar(weight), e.vector(vector, weight)
                    err = 0.0
                    for name in ("with_weight", "with_scaled_weight", "times", "divide"):
                        err += sm(getattr(blade, name)(scale), getattr(eb, name)(scale))
                    for name in ("clone", "negative", "divide_by_magnitude", "divide_by_magnitude_squared"):
                        err += sm(getattr(blade, name)(), getattr(eb, name)())
                    for name in ("ga_reverse", "ga_grade_involution", "ga_clifford_conjugate", "ga_hermitian_conjugate",
                                 "ga_inverse", "ga_hermitian_inverse"):
                        err += sm(getattr(blade, name)(), getattr(eb, name)())
                        err += sm(getattr(blade, name)(scale), getattr(eb, name)(scale))
                    err += sm(blade.get_reciprocal_subspace(), eb.get_reciprocal_subspace())
                    err += sm(sb.ga_op(blade), es.ga_op(eb))
                    err += sm(blade.ga_op(sb), eb.ga_op(es))
                    err += sm(sb.add_scalar_subspace(scale), es.add_scalar_subspace(scale))
                    err += sm(sb.subtract_scalar_subspace(scale), es.subtract_scalar_subspace(scale))
                    err += sm(vb.add_vector_subspace(vector), ev.add_vector_subspace(vector))
                    err += sm(vb.subtract_vector_subspace(vector), ev.subtract_vector_subspace(vector))
                    err += sm(blade.add_subspace(parallel), eb.add_subspace(ep))
                    err += sm(blade.subtract_subspace(parallel), eb.subtract_subspace(ep))
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Weight Algebra & Involutions vs Euclidean (dimensions / weight / span)", stats)

    # -- 4. Duals ------------------------------------------------------------------------------------------------------------

    def run_dual_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        sm = _subspace_mismatch
        for trial in range(self.trials):
            try:
                grade = trial % (n + 1)
                basis = _random_frame(r, n, min(grade, n))
                weight = 0.5 + 1.5 * r.next_double()
                scale = 0.5 + 1.5 * r.next_double()

                def measure(space):
                    blade, eb = space.subspace(basis, weight), e.subspace(basis, weight)
                    err = 0.0
                    for name in ("ga_undual", "ga_dual", "hodge_dual", "hodge_undual", "complement"):
                        err += sm(getattr(blade, name)(), getattr(eb, name)())
                    for name in ("ga_undual", "ga_dual", "hodge_dual", "hodge_undual", "complement"):
                        err += sm(getattr(blade, name)(scale), getattr(eb, name)(scale))
                    dual_weight, dual_basis = blade.get_hodge_dual_data()
                    expected_weight, expected_basis = eb.get_hodge_dual_data()
                    err += relative_deviation(float(dual_weight), float(expected_weight))
                    err += sm(space.subspace(dual_basis, dual_weight, True), e.subspace(expected_basis, expected_weight, True))
                    if blade.subspace_dimensions == n - 1:
                        err += relative_deviation(blade.get_euclidean_oriented_hyperplane_normal(),
                                                  eb.get_euclidean_oriented_hyperplane_normal())
                    if blade.subspace_dimensions == 2:
                        scalar_part, blade_part = blade.ga_exp()
                        es, ebp = eb.ga_exp()
                        err += relative_deviation(float(scalar_part), float(es))
                        err += sm(blade_part, ebp)
                    if blade.subspace_dimensions > 0:
                        err += _same(blade[0, 0], eb[0, 0])
                        err += bit_mismatches(blade[0], eb[0])
                        err += bit_mismatches(blade.basis_vector(0), eb.basis_vector(0))
                        err += bit_mismatches(list(blade)[0], list(eb)[0])
                        err += sm(list(blade.basis_vectors_as_subspaces())[0], list(eb.basis_vectors_as_subspaces())[0])
                        err += sm(list(blade.spanning_vectors_as_subspaces())[0],
                                  list(eb.spanning_vectors_as_subspaces())[0])
                        err += bit_mismatches(np.column_stack(blade.basis_vectors()), np.column_stack(eb.basis_vectors()))
                        err += bit_mismatches(np.column_stack(blade.spanning_vectors()),
                                              np.column_stack(eb.spanning_vectors()))
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Duals & Hodge Data vs Euclidean (subspace mismatches + deviations)", stats)

    # -- 5. Products ---------------------------------------------------------------------------------------------------------

    def run_product_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        sm = _subspace_mismatch
        for _ in range(self.trials):
            try:
                grade_a = 1 + r.next(max(1, n))
                grade_b = 1 + r.next(max(1, n))
                basis_a = _random_frame(r, n, grade_a)
                basis_b = _random_frame(r, n, grade_b)
                vector = r.real_vector(n)
                inside = (basis_a @ _random_frame(r, grade_a, 1))[:, 0]
                weight = 0.5 + 1.5 * r.next_double()
                other_weight = 0.25 + 0.5 * r.next_double()
                rotation = reference_exp(0.2 * random_skew(r, n, 0.1))
                extra_basis = _random_frame(r, n, 1)

                def measure(space):
                    a, b = space.subspace(basis_a, weight), space.subspace(basis_b, other_weight)
                    ea, eb = e.subspace(basis_a, weight), e.subspace(basis_b, other_weight)
                    err = 0.0
                    if grade_a + grade_b <= n:
                        err += sm(a.ga_op(b), ea.ga_op(eb))
                        err += sm(a.direct_sum(b), ea.direct_sum(eb))
                        if grade_a + grade_b < n:
                            c, ec = space.subspace(extra_basis, 1.0), e.subspace(extra_basis, 1.0)
                            err += sm(a.direct_sum(b, c), ea.direct_sum(eb, ec))
                    for name in ("ga_sp", "ga_lcp", "ga_rcp", "ga_fdp", "left_contraction", "right_contraction"):
                        err += sm(getattr(a, name)(b), getattr(ea, name)(eb))
                    for v in (inside, vector):
                        err += sm(a.vector_left_contraction(v), ea.vector_left_contraction(v))
                        err += sm(a.vector_right_contraction(v), ea.vector_right_contraction(v))
                    ra, era = a.map_using(rotation), ea.map_using(rotation)
                    err += relative_deviation(a.get_volume_contraction_factor(ra), ea.get_volume_contraction_factor(era))
                    err += relative_deviation(a.get_effective_volume_contraction_factor(ra),
                                              ea.get_effective_volume_contraction_factor(era))
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Products & Contractions vs Euclidean (subspace mismatches + deviations)", stats)

    # -- 6. Projections and reflections --------------------------------------------------------------------------------------

    def run_projection_reflection_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        sm = _subspace_mismatch
        rd = relative_deviation
        columns = min(n, 2)
        for _ in range(self.trials):
            try:
                basis = _random_frame(r, n, columns)
                same_grade = _random_frame(r, n, columns)
                normal = r.real_vector(n)
                vector = r.real_vector(n)
                inside = (basis @ _random_frame(r, columns, 1))[:, 0]
                targets = r.real_matrix(n, min(n, 3))
                weight = 0.5 + 1.5 * r.next_double()

                def measure(space):
                    blade, other = space.subspace(basis, weight), space.subspace(same_grade, 1.0)
                    eb, eo = e.subspace(basis, weight), e.subspace(same_grade, 1.0)
                    err = 0.0
                    err += rd(blade.project_vector(vector), eb.project_vector(vector))
                    err += rd(blade.project_vector(inside), eb.project_vector(inside))
                    err += rd(blade.project_column_vectors(targets), eb.project_column_vectors(targets))
                    err += rd(blade.reject_vector(vector), eb.reject_vector(vector))
                    err += sm(blade.project_subspace(other), eb.project_subspace(eo))
                    err += sm(blade.reject_subspace(other), eb.reject_subspace(eo))
                    err += rd(blade.get_projection_matrix(), eb.get_projection_matrix())
                    err += rd(blade.get_reflection_matrix(), eb.get_reflection_matrix())
                    err += rd(blade.reflect_vector(vector), eb.reflect_vector(vector))
                    err += rd(blade.reflect_column_vectors(targets), eb.reflect_column_vectors(targets))
                    for name in ("reflect_subspace", "reflect_in_subspace", "opns_reflect_in_opns_subspace",
                                 "opns_reflect_in_ipns_subspace", "ipns_reflect_in_opns_subspace",
                                 "ipns_reflect_in_ipns_subspace"):
                        err += sm(getattr(blade, name)(other), getattr(eb, name)(eo))
                    err += sm(blade.reflect_in_hyper_plane(normal), eb.reflect_in_hyper_plane(normal))
                    err += sm(blade.project_on_hyper_plane(normal), eb.project_on_hyper_plane(normal))
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Projections & Reflections vs Euclidean (deviations + subspace mismatches)", stats)

    # -- 7. Joins and factoring -------------------------------------------------------------------------------------------------

    def run_join_factor_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        sm = _subspace_mismatch
        columns = min(2, n)
        for _ in range(self.trials):
            try:
                shared = _random_frame(r, n, 1)
                rest_a = _random_frame(r, n, max(0, columns - 1))
                rest_b = _random_frame(r, n, max(0, columns - 1))
                basis_a = np.hstack([shared, rest_a])
                basis_b = np.hstack([shared, rest_b])
                factor_vector = basis_a[:, 0]
                inside = (basis_a @ _random_frame(r, columns, 1))[:, 0]
                outside = r.real_vector(n)
                weight = 0.5 + 1.5 * r.next_double()

                def measure(space):
                    a, b, factor = space.subspace(basis_a, weight), space.subspace(basis_b, 1.0), space.vector(factor_vector)
                    ea, eb, ef = e.subspace(basis_a, weight), e.subspace(basis_b, 1.0), e.vector(factor_vector)
                    err = 0.0
                    for name in ("join", "union", "meet", "intersection", "symmetric_difference"):
                        err += sm(getattr(a, name)(b), getattr(ea, name)(eb))
                    err += sm(a.factor_out(factor), ea.factor_out(ef))
                    if columns > 1:
                        err += sm(a.factor_out_vector(inside), ea.factor_out_vector(inside))
                    err += sm(a.factor_out_projection_of_vector(inside), ea.factor_out_projection_of_vector(inside))
                    err += sm(a.inverse_projection_of_vector(inside), ea.inverse_projection_of_vector(inside))
                    err += relative_deviation(a.to_local_coordinates(outside), ea.to_local_coordinates(outside))
                    err += relative_deviation(a.to_world_coordinates(a.to_local_coordinates(outside)),
                                              ea.to_world_coordinates(ea.to_local_coordinates(outside)))
                    err += sm(a.filter_basis_vectors(lambda v: np.linalg.norm(v) > 0.5),
                              ea.filter_basis_vectors(lambda v: np.linalg.norm(v) > 0.5))
                    err += _subspace_bits(a.randomize_basis(rng(2024 + n), ignore_orientation=True),
                                          ea.randomize_basis(rng(2024 + n), ignore_orientation=True))
                    err += _subspace_bits(a.randomize_basis(rng(2025 + n)), ea.randomize_basis(rng(2025 + n)))
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Joins, Meets & Factoring vs Euclidean (subspace mismatches + deviations)", stats)

    # -- 8. Angles and distances -----------------------------------------------------------------------------------------------

    def run_angle_distance_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        rd = relative_deviation
        columns = min(2, n)
        for _ in range(self.trials):
            try:
                basis_a = _random_frame(r, n, columns)
                basis_b = _random_frame(r, n, columns)
                rotation = reference_exp(0.05 * random_skew(r, n, 0.1))
                rotated_basis = rotation @ basis_a
                weight = 0.5 + 1.5 * r.next_double()

                def measure(space):
                    a, b, rot = space.subspace(basis_a, weight), space.subspace(basis_b, 1.0), space.subspace(rotated_basis, 1.0)
                    ea, eb, er = e.subspace(basis_a, weight), e.subspace(basis_b, 1.0), e.subspace(rotated_basis, 1.0)
                    err = 0.0
                    err += _enumerable_deviation(a.get_principal_angles(b), ea.get_principal_angles(eb))
                    err += _enumerable_deviation(a.get_principal_angles(rot), ea.get_principal_angles(er))
                    err += rd(a.get_gap_distance(b), ea.get_gap_distance(eb))
                    err += rd(a.get_gap_distance(rot), ea.get_gap_distance(er))
                    for name in ("get_geodesic_distance", "get_chordal_distance", "get_blade_distance",
                                 "get_volume_overlap"):
                        err += rd(getattr(a, name)(b), getattr(ea, name)(eb))
                    err += rd(a.get_frechet_variance([a, b, rot]), ea.get_frechet_variance([ea, eb, er]))
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Principal Angles & Distances vs Euclidean (relative deviations)", stats)

    # -- 9. Linear maps --------------------------------------------------------------------------------------------------------

    def _reference_reflection_product(self, normals) -> np.ndarray:
        n = self.dimensions
        result = np.eye(n)
        for c in range(normals.shape[1]):
            v = normals[:, c]
            result = result @ (np.eye(n) - (2.0 / float(v @ v)) * np.outer(v, v))
        return result

    def run_linear_map_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        sm = _subspace_mismatch
        rd = relative_deviation
        columns = min(2, n)
        for _ in range(self.trials):
            try:
                basis = _random_frame(r, n, columns)
                target = _random_frame(r, n, columns)
                rotor = reference_exp(0.3 * random_skew(r, n, 0.5))
                improper = self._reference_reflection_product(r.real_matrix(n, min(n, 3)))
                dense = r.real_matrix(n, n)
                vector = r.real_vector(n)
                k = 1 + n // 2
                weight = 0.5 + 1.5 * r.next_double()

                def measure(space):
                    blade, other = space.subspace(basis, weight), space.subspace(target, 1.0)
                    eb, eo = e.subspace(basis, weight), e.subspace(target, 1.0)
                    err = 0.0
                    for m in (rotor, improper, dense):
                        err += sm(blade.map_using(m), eb.map_using(m))
                    err += sm(blade.map_using_cga_musical_isomorphism(), eb.map_using_cga_musical_isomorphism())
                    for kk in (1, k):
                        err += sm(blade.zero_out_first_rows(kk), eb.zero_out_first_rows(kk))
                        err += sm(blade.zero_out_last_rows(kk), eb.zero_out_last_rows(kk))
                    err += rd(blade.get_metric_cross_matrix(target), eb.get_metric_cross_matrix(target))
                    err += rd(blade.get_metric_cross_vector(vector), eb.get_metric_cross_vector(vector))
                    err += rd(blade.get_cross_gram_matrix(other), eb.get_cross_gram_matrix(eo))
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Linear Maps & Basis Manipulation vs Euclidean (subspace mismatches + deviations)", stats)

    # -- 10. Decompose, slerp, Karcher mean --------------------------------------------------------------------------------------

    def run_decompose_interpolate_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        sm = _subspace_mismatch
        rd = relative_deviation
        columns = min(2, n)
        rows = n + 3
        for _ in range(self.trials):
            try:
                basis_a = _random_frame(r, n, columns)
                basis_b = _random_frame(r, n, max(0, n - columns))
                vector = r.real_vector(n)
                target_basis = _random_frame(r, n, columns)
                target_weight = 0.5 + 1.5 * r.next_double()
                t = 0.25 + 0.5 * r.next_double()
                system = r.real_matrix(rows, n)
                rhs = r.real_vector(rows)
                weight = 0.5 + 1.5 * r.next_double()
                seed = 2024 + n

                def measure(space):
                    a, b, tg = (space.subspace(basis_a, weight), space.subspace(basis_b, 1.0),
                                space.subspace(target_basis, target_weight))
                    ea, eb, et = (e.subspace(basis_a, weight), e.subspace(basis_b, 1.0),
                                  e.subspace(target_basis, target_weight))
                    err = 0.0
                    this_, other_ = a.decompose(vector, b)
                    e_this, e_other = ea.decompose(vector, eb)
                    err += rd(this_, e_this)
                    err += rd(other_, e_other)
                    err += sm(a.slerp(tg, t), ea.slerp(et, t))
                    group = [a, tg, tg.randomize_basis(rng(seed), ignore_orientation=True)]
                    egroup = [ea, et, et.randomize_basis(rng(seed), ignore_orientation=True)]
                    err += sm(a.get_karcher_mean(group), ea.get_karcher_mean(egroup))
                    err += rd(a.solve_constrained_least_squares(system, rhs), ea.solve_constrained_least_squares(system, rhs))
                    err += rd(a.solve_constrained_total_least_squares(system, rhs),
                              ea.solve_constrained_total_least_squares(system, rhs))
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Decompose, Slerp & Karcher Mean vs Euclidean (deviations + subspace mismatches)", stats)

    # -- 11. Alignment ---------------------------------------------------------------------------------------------------------

    def run_alignment_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        sm = _subspace_mismatch
        rd = relative_deviation
        columns = min(3, n)
        for _ in range(self.trials):
            try:
                basis = _random_frame(r, n, columns)
                target_basis = _random_frame(r, n, columns)
                weight = 0.5 + 1.5 * r.next_double()

                def measure(space):
                    blade, target = space.subspace(basis, weight), space.subspace(target_basis, 1.0)
                    eb, et = e.subspace(basis, weight), e.subspace(target_basis, 1.0)
                    err = 0.0
                    for (aligned, sim), (e_aligned, e_sim) in ((blade.align_with_basis(1), eb.align_with_basis(1)),
                                                               (blade.align_with_subspace(target),
                                                                eb.align_with_subspace(et))):
                        err += sm(aligned, e_aligned)
                        err += rd(sim.get_similarity_matrix(), e_sim.get_similarity_matrix())
                        err += rd(float(sim.scaling_factor), float(e_sim.scaling_factor))
                        err += bit_mismatches(sim.reflection_vectors_matrix, e_sim.reflection_vectors_matrix)
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Alignment vs Euclidean (subspace mismatches + similitude deviations)", stats)

    # -- 12. Exports -------------------------------------------------------------------------------------------------------------

    def run_export_random_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        e = self.euclidean_space
        columns = min(2, n)
        for _ in range(self.trials):
            try:
                vector_basis = _random_frame(r, n, 1)
                blade_basis = _random_frame(r, n, columns)
                trivector_basis = _random_frame(r, n, min(3, n))
                labels = [chr(ord("a") + i % 26) for i in range(n)]
                vector_weight = 0.5 + 1.5 * r.next_double()
                scale = 0.5 + 1.5 * r.next_double()

                def measure(space):
                    vb, blade = space.subspace(vector_basis, vector_weight), space.subspace(blade_basis, 1.0)
                    evb, eb = e.subspace(vector_basis, vector_weight), e.subspace(blade_basis, 1.0)
                    err = 0.0
                    for args in ((), (scale,)):
                        d, ed = blade.get_ga_basis_scalar_dictionary(*args), eb.get_ga_basis_scalar_dictionary(*args)
                        err += _same(len(d), len(ed))
                        for key, value in ed.items():
                            err += 0.0 if key in d and d[key] == value else 1.0
                    err += _same(blade.to_ga_text(), eb.to_ga_text())
                    err += _same(blade.to_ga_latex(), eb.to_ga_latex())
                    err += _same(blade.to_ga_text(labels), eb.to_ga_text(labels))
                    err += _same(blade.to_ga_latex(labels), eb.to_ga_latex(labels))
                    err += _same(str(blade), str(eb))
                    # Skipped (no Python counterpart): ToVGaScalar / ToVGaVector / ToVGaBivector / ToVGaKVector /
                    # ToVGaMultivector, ToVectorNd, ToVector2D/3D/4D and ToVectorCopyToArray1D.
                    if n >= 3:
                        tv, etv = space.subspace(trivector_basis, 1.0), e.subspace(trivector_basis, 1.0)
                        err += _same(tv.to_ga_text(), etv.to_ga_text())
                    err += relative_deviation(vb.to_vector(), evb.to_vector())
                    err += bit_mismatches(vb.to_vector_as_array_1d(), evb.to_vector_as_array_1d())
                    err += bit_mismatches(blade.get_basis_matrix(), eb.get_basis_matrix())
                    err += bit_mismatches(blade.get_weighted_basis_matrix(), eb.get_weighted_basis_matrix())
                    if blade.subspace_dimensions == 2:
                        err += relative_deviation(blade.get_bivector_matrix(), eb.get_bivector_matrix())
                    err += bit_mismatches(space.concatenate_bases(blade, vb), e.concatenate_bases(eb, evb))
                    return err

                self._measure_all(stats, measure)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Exports & Conversions vs Euclidean (dictionary / text / matrix mismatches)", stats)

    # -- 13. Factories and operators ---------------------------------------------------------------------------------------------

    def run_factory_operator_benchmark(self) -> None:
        stats = self._stats()
        n = self.dimensions
        r = self._random
        columns = min(2, n)
        for _ in range(self.trials):
            try:
                inputs = (_random_frame(r, n, columns), r.real_vector(n), 0.5 + 1.5 * r.next_double(),
                          0.25 + 0.5 * r.next_double(), 0.5 + 1.5 * r.next_double())
                stats["Canonical"].add(self._factory_errors(self.canonical_space, CanonicalSubspace, inputs))
                stats["Sylvester"].add(self._operator_errors(self.sylvester_space, inputs))
                stats["Witt"].add(self._factory_errors(self.witt_space, WittSubspace, inputs))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Factories & Operators vs Euclidean (bit / subspace mismatches)", stats)

    def _factory_errors(self, space, cls, inputs) -> float:
        basis, _vector, weight, _ow, _scale = inputs
        e = self.euclidean_space
        err = 0.0
        err += _subspace_bits(cls.from_column_vectors(space, basis, weight),
                              EuclideanSubspace.from_column_vectors(e, basis, weight))
        err += _subspace_bits(cls.from_vectors(space, list(basis.T), weight),
                              EuclideanSubspace.from_vectors(e, list(basis.T), weight))
        return err + self._operator_errors(space, inputs)

    def _operator_errors(self, space, inputs) -> float:
        basis, vector, weight, other_weight, scale = inputs
        e = self.euclidean_space
        sm = _subspace_mismatch
        sb, vb = space.scalar(weight), space.vector(vector, weight)
        blade, parallel = space.subspace(basis, weight), space.subspace(basis, other_weight)
        es, ev = e.scalar(weight), e.vector(vector, weight)
        eb, ep = e.subspace(basis, weight), e.subspace(basis, other_weight)
        err = 0.0
        err += sm(+blade, +eb)
        err += sm(-blade, -eb)
        err += sm(sb + scale, es + scale)
        err += sm(scale + sb, scale + es)
        err += sm(sb - scale, es - scale)
        err += sm(scale - sb, scale - es)
        err += sm(vb + vector, ev + vector)
        err += sm(vector + vb, vector + ev)
        err += sm(vb - vector, ev - vector)
        err += sm(vector - vb, vector - ev)
        err += sm(blade + parallel, eb + ep)
        err += sm(blade - parallel, eb - ep)
        err += sm(scale * blade, scale * eb)
        err += sm(blade * scale, eb * scale)
        err += sm(blade / scale, eb / scale)
        return err
