"""Port of ``Validations/Bivectors/CanonicalBivectorAccuracyEvaluator.cs``: triangle inequality
(positive-definite metrics only) and the generic :class:`QuadraticBivectorSuite` on every canonical
test space."""

from __future__ import annotations

import numpy as np

from .canonical_spaces import CanonicalEvaluatorBase, get_spaces
from .quadratic_bivector_suite import QuadraticBivectorSuite
from .statistics import DataStatistics


class CanonicalBivectorAccuracyEvaluator(CanonicalEvaluatorBase):
    def __init__(self, space, space_name: str, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(space, space_name, trials, seed, verbose)
        self.suite = QuadraticBivectorSuite(space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [self.run_triangle_inequality_benchmark, self.suite.run_all]

    def run_triangle_inequality_benchmark(self):
        if not np.all(np.diag(self.space.metric_matrix) > 0):
            return
        s = DataStatistics()
        g = self._random.generator
        for _ in range(self.trials):
            a = self.space.random_bivector(g)
            b = self.space.random_bivector(g)
            c = self.space.random_bivector(g)
            s.add(max(0.0, a.metric_distance_to(c) - a.metric_distance_to(b) - b.metric_distance_to(c)))
        self.print_results("Triangle Inequality (max(0, dAC - dAB - dBC))", s)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    results = []
    for n in dimensions_list:
        for name, space in get_spaces(n, n, seed):
            results.extend(CanonicalBivectorAccuracyEvaluator(space, name, trials, seed, verbose).run_full_benchmark())
    return results
