"""Port of ``Validations/Subspaces/CanonicalSubspaceAccuracyEvaluator.cs``: structural benchmarks,
the generic :class:`QuadraticSubspaceSuite` and the optimized metric cross kernels, run on every
canonical test space of :func:`canonical_spaces.get_spaces`."""

from __future__ import annotations

import math

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace
from . import quadratic_checks as chk
from .canonical_spaces import CanonicalEvaluatorBase, get_spaces
from .base import EvaluatorBase
from .quadratic_subspace_suite import QuadraticSubspaceSuite, fro, l2
from .statistics import DataStatistics


class CanonicalSubspaceAccuracyEvaluator(CanonicalEvaluatorBase):
    def __init__(self, space, space_name: str, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(space, space_name, trials, seed, verbose)
        self.suite = QuadraticSubspaceSuite(space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [
            self.run_constructor_benchmark, self.run_constructor_assume_orthonormal_benchmark, self.run_scalar_subspace_benchmark,
            self.run_vector_subspace_benchmark, self.run_zero_vector_benchmark, self.run_grade_queries_benchmark,
            self.run_dual_subspace_dimensions_benchmark, self.run_set_weight_benchmark, self.run_negative_benchmark,
            self.run_times_divide_benchmark, self.run_local_world_coordinate_roundtrip_benchmark,
            self.run_to_world_coordinates_in_subspace_benchmark, self.run_gap_distance_benchmark,
            self.run_operators_match_methods_benchmark, self.run_operators_unary_plus_benchmark,
            self.run_map_using_isometry_benchmark, self.run_align_with_basis_benchmark, self.run_get_bivector_matrix_skew_benchmark,
            self.run_to_ga_text_benchmark, self.run_pseudoscalar_benchmark, self.run_to_vector_benchmark,
            self.run_spanning_vectors_benchmark, self.run_enumeration_benchmark, self.run_euclidean_hyperplane_normal_benchmark,
            self.run_set_space_benchmark, self.run_filter_basis_vectors_benchmark, self.run_basis_vectors_as_subspaces_benchmark,
            self.suite.run_all, self.run_optimized_metric_cross_kernels_benchmark,
        ]

    def rsub(self, k: int):
        return self.space.random_subspace(k, self._random.generator)

    # --------------------------------------------------------------------------------------------
    def run_constructor_benchmark(self):
        n, s = self.n, DataStatistics()
        k = min(n, 3)
        for _ in range(self.trials):
            sub = self.space.subspace(self._random.real_matrix(n, k), 2.0)
            err = 0.0 if sub.is_valid() else 1.0
            err += sub.subspace_dimensions != k
            err += sub.space_dimensions != n
            err += not math.isfinite(sub.weight)
            err += fro(sub.basis_matrix.T @ sub.basis_matrix - np.eye(k))
            s.add(float(err))
        self.print_results("Constructor (QᵀQ = I)", s)

    def run_constructor_assume_orthonormal_benchmark(self):
        n, s = self.n, DataStatistics()
        k = min(n, 2)
        for _ in range(self.trials):
            q = np.linalg.qr(self._random.real_matrix(n, k))[0][:, :k]
            w = 1.0 + 3.0 * self._random.next_double()
            sub = self.space.subspace(q, w, True)
            s.add(abs(sub.weight - w) + (0.0 if sub.is_valid() else 1.0))
        self.print_results("Constructor With AssumeOrthonormal", s)

    def run_scalar_subspace_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            w = 1.0 + 5.0 * self._random.next_double()
            sc = self.space.scalar(w)
            err = float(sc.subspace_dimensions != 0) + float(sc.space_dimensions != self.n) + float(not sc.is_scalar())
            s.add(err + abs(sc.weight - w))
        self.print_results("Scalar Subspace", s)

    def run_vector_subspace_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._random.real_vector(self.n)
            w = 1.0 + 2.0 * self._random.next_double()
            sub = self.space.vector(v, weight=w)
            err = float(sub.subspace_dimensions != 1) + float(not sub.is_vector())
            err += abs(sub.weight - w * l2(v)) + abs(l2(sub.basis_matrix[:, 0]) - 1.0)
            s.add(err)
        self.print_results("Vector Subspace", s)

    def run_zero_vector_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(abs(self.space.vector(np.zeros(self.n)).weight))
        self.print_results("Zero Vector Subspace", s)

    def run_grade_queries_benchmark(self):
        sp, n = self.space, self.n
        err = 0.0
        sc = sp.scalar()
        err += (not sc.is_scalar()) or sc.is_vector() or sc.grade != 0
        if n >= 1:
            v = sp.basis_subspace(0)
            err += (not v.is_vector()) or v.is_scalar() or v.is_bivector() or v.grade != 1
        if n >= 2:
            b = sp.basis_subspace(0, 1)
            err += (not b.is_bivector()) or b.is_vector() or b.grade != 2
        if n >= 3:
            t = sp.basis_subspace(0, 1, 2)
            err += (not t.is_trivector()) or t.grade != 3
        s = DataStatistics()
        s.add(float(err))
        self.print_results("Grade Queries", s)

    def run_dual_subspace_dimensions_benchmark(self):
        k = min(self.n, 3)
        sub = self.space.basis_subspace(*range(k))
        s = DataStatistics()
        s.add(abs(sub.dual_subspace_dimensions - (self.n - k)))
        self.print_results("DualSubspaceDimensions", s)

    def run_set_weight_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            sub = self.rsub(k)
            w = 1.0 + 10.0 * self._random.next_double()
            m = sub.with_weight(w)
            s.add(abs(m.weight - w) + float(not m.is_same_span(sub)))
        self.print_results("WithWeight", s)

    def run_negative_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            sub = self.rsub(k)
            neg = sub.negative()
            s.add(abs(neg.weight + sub.weight) + float(not neg.is_same_span(sub)) + float(not neg.is_negative_subspace(sub)))
        self.print_results("Negative", s)

    def run_times_divide_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            sub = self.rsub(k)
            f = 0.5 + 3.0 * self._random.next_double()
            s.add(abs(sub.times(f).weight - sub.weight * f) + abs(sub.divide(f).weight - sub.weight / f))
        self.print_results("Times/Divide", s)

    def run_local_world_coordinate_roundtrip_benchmark(self):
        s, k = DataStatistics(), min(self.n, 3)
        for _ in range(self.trials):
            sub = self.rsub(k)
            local = self._random.real_vector(k)
            s.add(l2(np.ravel(sub.to_local_coordinates(sub.to_world_coordinates(local))) - local))
        self.print_results("Local ↔ World Roundtrip", s)

    def run_to_world_coordinates_in_subspace_benchmark(self):
        s, k = DataStatistics(), min(self.n, 3)
        for _ in range(self.trials):
            sub = self.rsub(k)
            local = self._random.real_vector(k)
            s.add(0.0 if sub.contains_vector(sub.to_world_coordinates(local)) else 1.0)
        self.print_results("ToWorldCoordinates ∈ Subspace", s)

    def run_gap_distance_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            s1 = self.rsub(k)
            s2 = self.rsub(k)
            gap = s1.get_gap_distance(s2)
            gap_reverse = s2.get_gap_distance(s1)
            same = s1.get_gap_distance(s1.randomize_basis(self._random.generator))
            s.add(max(0.0, -gap) + max(0.0, gap - 1.0) + abs(gap - gap_reverse) + same)
        self.print_results("Gap Distance", s)

    def run_operators_match_methods_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            sub = self.rsub(k)
            f = 0.5 + 3.0 * self._random.next_double()
            err = abs((-sub).weight - sub.negative().weight)
            err += abs((sub * f).weight - sub.times(f).weight)
            err += abs((sub / f).weight - sub.divide(f).weight)
            s.add(err)
        self.print_results("Operators vs methods", s)

    def run_operators_unary_plus_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            sub = self.rsub(k)
            plus = +sub
            s.add((0.0 if plus.is_same_span(sub) else 1.0) + abs(plus.weight - sub.weight))
        self.print_results("Unary Plus", s)

    def run_map_using_isometry_benchmark(self):
        if not self.space.is_pseudo_euclidean:
            return
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            sub = self.rsub(k)
            r = (self.space.random_bivector(self._random.generator) * 0.1).exp_as_matrix()
            mapped = sub.map_using(r)
            weight_sq = max(sub.weight * sub.weight, 5e-324)
            err = abs(mapped.magnitude_squared() - sub.magnitude_squared()) / weight_sq
            if self.space.is_euclidean:
                err += abs(mapped.abs_weight - sub.abs_weight)
            s.add(err)
        self.print_results("MapUsing Isometry Preserves Magnitude", s)

    def run_align_with_basis_benchmark(self):
        n, s, k = self.n, DataStatistics(), min(self.n, 3)
        for _ in range(self.trials):
            sub = self.rsub(k)
            if not self.space.is_euclidean:
                try:
                    sub.align_with_basis(k)
                    s.add(1.0)
                except NotImplementedError:
                    s.add(0.0)
                except Exception:  # noqa: BLE001
                    s.add(10.0)
                continue
            try:
                aligned, similitude = sub.align_with_basis(k)
                t = similitude.get_similarity_matrix()
                err = 0.0 if aligned.is_valid() else 1.0
                err += aligned.subspace_dimensions != sub.subspace_dimensions
                err += abs(aligned.weight - sub.weight)
                err += fro(t.T @ t - np.eye(n))
                if aligned.subspace_dimensions == sub.subspace_dimensions:
                    err += fro(aligned.basis_matrix - t @ sub.basis_matrix)
                    for c in range(min(k, aligned.subspace_dimensions)):
                        col = aligned.basis_matrix[:, c]
                        unit = self.space.basis_vector(c) * (1.0 if col[c] >= 0.0 else -1.0)
                        err += l2(col - unit)
                s.add(float(err))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("AlignWithBasis", s)

    def run_get_bivector_matrix_skew_benchmark(self):
        if self.n < 2:
            return
        s = DataStatistics()
        for _ in range(self.trials):
            m = np.asarray(self.space.random_bivector_subspace(self._random.generator).get_bivector_matrix())
            err = fro(m + m.T)
            try:
                self.space.basis_subspace(0).get_bivector_matrix()
                err += 1.0
            except RuntimeError:
                pass
            s.add(err)
        self.print_results("GetBivectorMatrix Skew", s)

    def run_to_ga_text_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            sub = self.rsub(k)
            err = 0.0
            for check in (lambda: not sub.to_ga_text(), lambda: not sub.to_ga_latex(), lambda: self.space.scalar_zero().to_ga_text() != "0"):
                try:
                    err += float(bool(check()))
                except Exception:  # noqa: BLE001
                    err += 1.0
            s.add(err)
        self.print_results("ToGaText / ToGaLaTeX", s)

    def run_pseudoscalar_benchmark(self):
        if self.space.is_degenerate:
            return
        err = 0.0
        err += self.space.pseudoscalar().pseudoscalar_orientation() not in (-1, 0, 1)
        factor = self.space.pseudoscalar(2.0).pseudoscalar_scaling_factor()
        err += math.isnan(factor) or abs(factor) < 1e-300
        s = DataStatistics()
        s.add(float(err))
        self.print_results("Pseudoscalar", s)

    def run_to_vector_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._random.real_vector(self.n)
            sub = self.space.vector(v, weight=2.0)
            vec = np.ravel(sub.to_vector())
            err = l2(vec - 2.0 * v)
            err += float(np.sum(np.abs(np.ravel(sub.to_vector_as_array_1d())[: self.n] - vec[: self.n])))
            if self.n >= 2:
                try:
                    self.space.basis_subspace(0, 1).to_vector()
                    err += 1.0
                except RuntimeError:
                    pass
            s.add(err)
        self.print_results("ToVector", s)

    def run_spanning_vectors_benchmark(self):
        k = min(self.n, 3)
        if k == 0:
            return
        s = DataStatistics()
        for _ in range(self.trials):
            sub = self.rsub(k)
            span = list(sub.spanning_vectors())
            err = float(abs(len(span) - k))
            if not self.space.subspace(np.column_stack(span)).is_same_span(sub):
                err += 1.0
            s.add(err)
        self.print_results("SpanningVectors Reconstruction", s)

    def run_enumeration_benchmark(self):
        s, k = DataStatistics(), min(self.n, 3)
        for _ in range(self.trials):
            sub = self.rsub(k)
            err = float(abs(len(sub) - k))
            for i in range(k):
                err += l2(np.ravel(sub[i]) - sub.basis_matrix[:, i])
            s.add(err)
        self.print_results("IReadOnlyList Enumeration", s)

    def run_euclidean_hyperplane_normal_benchmark(self):
        if self.n < 2:
            return
        hyper = self.space.basis_subspace(*range(self.n - 1))
        nrm = np.ravel(hyper.get_euclidean_oriented_hyperplane_normal())
        err = sum(abs(float(nrm @ hyper.basis_matrix[:, c])) for c in range(hyper.subspace_dimensions))
        if self.n >= 3:
            try:
                self.space.basis_subspace(0).get_euclidean_oriented_hyperplane_normal()
                err += 1.0
            except RuntimeError:
                pass
        s = DataStatistics()
        s.add(err)
        self.print_results("Euclidean Hyperplane Normal", s)

    def run_set_space_benchmark(self):
        s, k = DataStatistics(), min(self.n, 2)
        for _ in range(self.trials):
            sub = self.rsub(k)
            moved = sub.set_space(CanonicalQuadraticSpace.euclidean(self.n))
            s.add(abs(moved.subspace_dimensions - sub.subspace_dimensions) + abs(moved.space_dimensions - sub.space_dimensions))
        self.print_results("SetSpace", s)

    def run_filter_basis_vectors_benchmark(self):
        if self.n < 3:
            return
        sub = self.space.basis_subspace(0, 1, 2)
        e0 = self.space.basis_vector(0)
        filtered = sub.filter_basis_vectors(lambda v: float(np.ravel(v) @ e0) > 0.5)
        s = DataStatistics()
        s.add(0.0 if filtered.subspace_dimensions <= 3 else 1.0)
        self.print_results("FilterBasisVectors", s)

    def run_basis_vectors_as_subspaces_benchmark(self):
        s, k = DataStatistics(), min(self.n, 3)
        for _ in range(self.trials):
            sub = self.rsub(k)
            basis_subs = list(sub.basis_vectors_as_subspaces())
            err = float(abs(len(basis_subs) - k))
            err += sum(1.0 for b in basis_subs if not b.is_vector())
            err += abs(len(list(sub.spanning_vectors_as_subspaces())) - k)
            s.add(err)
        self.print_results("Basis/Spanning Vectors as Subspaces", s)

    def run_optimized_metric_cross_kernels_benchmark(self):
        n, rnd = self.n, self._random
        accuracy, bits = DataStatistics(), DataStatistics()
        m_ref = self.reference.metric
        for _ in range(self.trials):
            k = rnd.next_in(1, n + 1)
            sub = self.space.subspace(chk.random_dense(rnd, n, k), 1.0)
            m = 1 + rnd.next(3)
            x = np.column_stack([chk.random_wide_range_array(rnd, n) for _ in range(m)])
            v = chk.random_wide_range_array(rnd, n)
            try:
                fast = sub.get_metric_cross_matrix_optimized(x)
                exact = sub.get_metric_cross_matrix(x)
                fast_vector = np.ravel(sub.get_metric_cross_vector_optimized(v))
                exact_vector = np.ravel(sub.get_metric_cross_vector(v))
                expected = sub.basis_matrix.T @ m_ref @ x
                expected_vector = sub.basis_matrix.T @ (m_ref @ v)
                accuracy.add(fro(fast - expected) / fro(x) + l2(fast_vector - expected_vector) / l2(v))
                mismatches = float(np.sum(fast != exact)) + float(np.sum(fast_vector != exact_vector))
                bits.add(mismatches)
            except MemoryError:
                raise
            except Exception:  # noqa: BLE001
                accuracy.add(10.0)
                bits.add(10.0)
        self.print_results("GetMetricCross{Matrix,Vector}Optimized vs Qᵀ·M_ref·X (relative)", accuracy)
        self.print_results("GetMetricCross{Matrix,Vector}Optimized bit identity with the deterministic kernel (Vector<double>.Count = 4)", bits)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True,
                        display_tolerance: float = EvaluatorBase.DEFAULT_DISPLAY_TOLERANCE):
    """Run the full canonical-subspace accuracy benchmark on every space of every dimension.

    ``display_tolerance`` sets the reporting gate of every benchmark of every evaluator
    (including the generic ``QuadraticSubspaceSuite``, which prints through the same
    ``print_results``); the default accepts the intrinsic double-precision plateau
    (see ``EvaluatorBase.DEFAULT_DISPLAY_TOLERANCE``).
    """
    results = []
    for n in dimensions_list:
        for name, space in get_spaces(n, n, seed):
            evaluator = CanonicalSubspaceAccuracyEvaluator(space, name, trials, seed, verbose)
            evaluator.display_tolerance = display_tolerance
            results.extend(evaluator.run_full_benchmark())
    return results
