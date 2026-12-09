"""Port of ``Validations/Similitudes/CanonicalSimilitudeAccuracyEvaluator.cs``: structural checks
and the generic :class:`QuadraticSimilitudeSuite` on every canonical test space."""

from __future__ import annotations

import numpy as np

from .canonical_spaces import CanonicalEvaluatorBase, get_spaces
from .quadratic_similitude_suite import QuadraticSimilitudeSuite
from .statistics import DataStatistics


class CanonicalSimilitudeAccuracyEvaluator(CanonicalEvaluatorBase):
    def __init__(self, space, space_name: str, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(space, space_name, trials, seed, verbose)
        self.suite = QuadraticSimilitudeSuite(space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [self.run_basic_properties_benchmark, self.run_map_subspace_zero_grade_benchmark,
                self.run_operators_compose_benchmark, self.run_tolerances_valid_benchmark, self.suite.run_all]

    def random_well_conditioned_normal(self) -> np.ndarray:
        for _ in range(1000):
            v = self._random.real_vector(self.n)
            euclidean_sq = float(v @ v)
            if euclidean_sq > 0.0 and abs(self.space.norm_squared(v)) >= 0.25 * euclidean_sq:
                return v
        for i in range(self.n):
            if self.space.metric_matrix_diagonal_item(i) != 0.0:
                e = np.zeros(self.n)
                e[i] = 1.0
                return e
        raise RuntimeError("The metric has no non-null direction.")

    def random_similitude(self):
        count = self._random.next_in(0, self.n + 1)
        scale = 1.0 + 0.5 * self._random.next_double()
        if count == 0:
            return self.space.identity_similitude(scale)
        normals = np.column_stack([self.random_well_conditioned_normal() for _ in range(count)])
        return self.space.similitude(normals, scale)

    def run_basic_properties_benchmark(self):
        n, s = self.n, DataStatistics()
        for _ in range(self.trials):
            sim = self.random_similitude()
            count = sim.count
            err = 0.0
            err += sim.space_dimensions != n
            err += sim.is_proper_rotation != (count % 2 == 0)
            err += len(list(sim)) != count
            for i in range(count):
                err += np.asarray(sim[i]).shape[0] != n
                err += float(np.linalg.norm(np.asarray(sim[i]) - sim.get_reflection_vector(i)))
            m = sim.get_reflection_vectors_matrix()
            err += m.shape[0] != n
            err += m.shape[1] != count
            s.add(float(err))
        self.print_results("Basic Structural Properties", s)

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
            a = self.random_similitude()
            b = self.random_similitude()
            c1 = a * b
            c2 = a.compose(b)
            err = float(c1.count != c2.count) + abs(c1.scaling_factor - c2.scaling_factor)
            err += float(np.linalg.norm(c1.get_similarity_matrix() - c2.get_similarity_matrix()))
            err += float(np.linalg.norm((a / b).get_similarity_matrix() - (a * b.get_inverse()).get_similarity_matrix()))
            s.add(err)
        self.print_results("Operators * and / vs methods", s)

    def run_tolerances_valid_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            tol = self.random_similitude().tolerances
            err = 1.0 if tol is None else 0.0
            if tol is not None and not tol.is_valid():
                err += 1.0
            s.add(err)
        self.print_results("Tolerances Validity", s)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    results = []
    for n in dimensions_list:
        for name, space in get_spaces(n, n, seed):
            results.extend(CanonicalSimilitudeAccuracyEvaluator(space, name, trials, seed, verbose).run_full_benchmark())
    return results
