"""Port of ``Validations/Bivectors/WittBivectorAccuracyEvaluator.cs``: triangle inequality
(positive-definite metrics only) and the generic :class:`QuadraticBivectorSuite` on every Witt test
space."""

from __future__ import annotations

import numpy as np

from .quadratic_bivector_suite import QuadraticBivectorSuite
from .statistics import DataStatistics
from .witt_spaces import WittEvaluatorBase, run_family


class WittBivectorAccuracyEvaluator(WittEvaluatorBase):
    def __init__(self, space, space_name: str, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(space, space_name, trials, seed, verbose)
        self.suite = QuadraticBivectorSuite(space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [self.run_triangle_inequality_benchmark, self.suite.run_all]

    def run_triangle_inequality_benchmark(self):
        # B4: the metric distance is a genuine norm for every DEFINITE Witt space
        # (Euclidean and anti-Euclidean); null pairs (0 on the diagonal) excluded it.
        if not (self.space.is_euclidean or self.space.is_negative_definite):
            return
        s = DataStatistics()
        g = self._random.generator
        for _ in range(self.trials):
            a, b, c = (self.space.random_bivector(g) for _ in range(3))
            s.add(max(0.0, a.metric_distance_to(c) - a.metric_distance_to(b) - b.metric_distance_to(c)))
        self.print_results("Triangle Inequality", s)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    return run_family(WittBivectorAccuracyEvaluator, dimensions_list, trials, seed, verbose)


__all__ = ["WittBivectorAccuracyEvaluator", "run_full_benchmarks"]
