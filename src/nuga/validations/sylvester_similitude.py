"""Port of ``Validations/Similitudes/SylvesterSimilitudeAccuracyEvaluator.cs``: structural checks,
base-space consistency ``S = T⁻¹·S_b·T`` and the generic :class:`QuadraticSimilitudeSuite` on every
Sylvester test space."""

from __future__ import annotations

import math

import numpy as np

from .quadratic_similitude_suite import QuadraticSimilitudeSuite
from .statistics import DataStatistics
from .sylvester_spaces import SylvesterEvaluatorBase, run_family


class SylvesterSimilitudeAccuracyEvaluator(SylvesterEvaluatorBase):
    def __init__(self, test_space, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(test_space, trials, seed, verbose)
        self.suite = QuadraticSimilitudeSuite(self.space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [
            self.run_basic_properties_benchmark,
            self.run_base_space_consistency_benchmark,
            self.run_map_subspace_zero_grade_benchmark,
            self.run_operators_compose_benchmark,
            self.run_tolerances_valid_benchmark,
            self.suite.run_all,
        ]

    # ---------------------------------------------------------------------------------- helpers
    def _acceptable(self, w) -> bool:
        mw = self.reference_metric @ w
        mw_norm = float(np.linalg.norm(mw))
        return mw_norm > 0.0 and abs(float(w @ mw)) >= 0.25 * float(np.linalg.norm(w)) * mw_norm

    def random_well_conditioned_normal(self) -> np.ndarray:
        ts, rnd, n = self.test_space, self._random, self.n
        for _ in range(200):
            w = rnd.real_vector(n)
            if self._acceptable(w):
                return w
        non_radical = ts.positive_indices + ts.negative_indices
        if not non_radical:
            raise RuntimeError("The metric has no non-null direction.")
        for _ in range(200):
            q = ts.eigen_vector(non_radical[rnd.next(len(non_radical))])
            noise = rnd.real_vector(n)
            w = q + noise * (0.3 / float(np.linalg.norm(noise)))
            if self._acceptable(w):
                return w
        return ts.eigen_vector(non_radical[rnd.next(len(non_radical))])

    def random_similitude(self):
        count = self._random.next_in(0, self.n + 1)
        scale = 1.0 + 0.5 * self._random.next_double()
        if count == 0:
            return self.space.identity_similitude(scale)
        normals = np.column_stack([self.random_well_conditioned_normal() for _ in range(count)])
        return self.space.similitude(normals, scale)

    def _reflection_norm(self, w) -> float:
        mw = self.reference_metric @ w
        h = np.eye(self.n) - (2.0 / float(w @ mw)) * np.outer(w, mw)
        return float(np.linalg.norm(h, 2))

    def _reflection_chain_norm(self, sim) -> float:
        chain = 1.0
        for i in range(sim.count):
            chain *= self._reflection_norm(sim.get_reflection_vector(i))
        return max(abs(sim.scaling_factor) * chain, 5e-324)

    # ---------------------------------------------------------------------------------- benchmarks
    def run_basic_properties_benchmark(self):
        n, s = self.n, DataStatistics()
        for _ in range(self.trials):
            sim = self.random_similitude()
            count = sim.count
            err = float(sim.space_dimensions != n) + float(sim.is_proper_rotation != (count % 2 == 0))
            err += float(len(list(sim)) != count)
            for i in range(count):
                err += float(np.asarray(sim[i]).shape[0] != n)
                err += float(np.linalg.norm(np.asarray(sim[i]) - sim.get_reflection_vector(i)))
            m = sim.get_reflection_vectors_matrix()
            err += float(m.shape[0] != n) + float(m.shape[1] != count)
            s.add(err)
        self.print_results("Basic Structural Properties", s)

    def run_base_space_consistency_benchmark(self):
        s = DataStatistics()
        sp = self.space
        conditioning = max(1.0, self.test_space.base_map_condition_squared)
        for _ in range(self.trials):
            try:
                sim = self.random_similitude()
                m = sim.get_similarity_matrix()
                base_normals = sp.map_column_vectors_to_base_space(sim.get_reflection_vectors_matrix())
                base_sim = sp.base_metric_space.similitude(base_normals, sim.scaling_factor)
                from_base = sp.map_operator_from_base_space(base_sim.get_similarity_matrix())
                s.add(float(np.linalg.norm(m - from_base)) / (self._reflection_chain_norm(sim) * math.sqrt(self.n) * conditioning))
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Base-Space Consistency (S = T⁻¹·S_b·T)", s)

    def run_map_subspace_zero_grade_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            sim = self.random_similitude()
            scalar = self.space.scalar(2.5)
            mapped = sim.map_subspace(scalar)
            s.add((0.0 if mapped.subspace_dimensions == 0 else 1.0) + abs(mapped.weight - scalar.weight))
        self.print_results("MapSubspace Grade 0", s)

    def run_operators_compose_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            a, b = self.random_similitude(), self.random_similitude()
            c1, c2 = a * b, a.compose(b)
            err = float(c1.count != c2.count) + abs(c1.scaling_factor - c2.scaling_factor)
            err += float(np.linalg.norm(c1.get_similarity_matrix() - c2.get_similarity_matrix()))
            err += float(np.linalg.norm((a / b).get_similarity_matrix() - (a * b.get_inverse()).get_similarity_matrix()))
            s.add(err)
        self.print_results("Operators * and / vs methods", s)

    def run_tolerances_valid_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            tol = self.random_similitude().tolerances
            s.add((1.0 if tol is None else 0.0) + (1.0 if tol is not None and not tol.is_valid() else 0.0))
        self.print_results("Tolerances Validity", s)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    return run_family(SylvesterSimilitudeAccuracyEvaluator, dimensions_list, trials, seed, verbose)


__all__ = ["SylvesterSimilitudeAccuracyEvaluator", "run_full_benchmarks"]
