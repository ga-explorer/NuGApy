"""Port of ``Validations/Bivectors/EuclideanBivectorAccuracyEvaluator.cs``.

Triangle inequality, the generic :class:`QuadraticBivectorSuite`, then the Euclidean-only
closed-form exponential (with the Schur forward/inverse round trip) and the deterministic
simple-blade test with the ``new Pfaffian()`` override.
"""

from __future__ import annotations

import numpy as np

from ..bivectors.quadratic import QuadraticBivector
from ..spaces.euclidean import EuclideanQuadraticSpace
from . import quadratic_checks as chk
from .base import EvaluatorBase
from .quadratic_bivector_suite import QuadraticBivectorSuite, det_value, l2
from .quadratic_subspace_suite import guard
from .reference_metric import ReferenceMetricContext
from .statistics import DataStatistics


class EuclideanBivectorAccuracyEvaluator(EvaluatorBase):
    def __init__(self, dimensions: int, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(dimensions, trials, seed, verbose)
        self.space = EuclideanQuadraticSpace.euclidean(dimensions)
        self.reference = ReferenceMetricContext.from_diagonal_signs([1.0] * dimensions)
        self.suite = QuadraticBivectorSuite(self.space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [self.run_triangle_inequality_benchmark, self.suite.run_all,
                self.run_closed_form_exponential_benchmark, self.run_simple_blade_deterministic_and_pfaffian_benchmark]

    def run_closed_form_exponential_benchmark(self):
        n, rnd = self.dimensions, self._random
        s = DataStatistics()
        times = (-2.0, 0.5, 1.0)
        for trial in range(self.trials):
            scale = 0.3 if trial % 2 == 0 else 5.0
            biv = self.space.bivector_from_coefficients_matrix(chk.random_skew(rnd, n, scale))
            v = chk.random_vector(rnd, n)

            def fn():
                err = 0.0
                for t in times:
                    expected = chk.reference_exp(biv.coefficients_matrix * t) @ v
                    err += l2(biv.apply_exponential_closed_form(t, v) - expected) / l2(v)
                schur = biv.get_schur_reduction()
                round_trip = schur.apply_inverse_to_vector(schur.apply_forward_to_vector(v))
                err += l2(round_trip - v) / l2(v)
                return err

            s.add(guard(fn))
        self.print_results("ApplyExponentialClosedForm vs reference exp(tC)·v; Schur forward/inverse round trip", s)

    def run_simple_blade_deterministic_and_pfaffian_benchmark(self):
        n, rnd, sp = self.dimensions, self._random, self.space
        s = DataStatistics()
        for _ in range(self.trials):
            def fn():
                u = chk.random_vector(rnd, n)
                w = chk.random_vector(rnd, n)
                err = 0.0 if sp.bivector_from_outer_product(u, w).is_simple_blade_deterministic() else 1.0
                if n >= 4:
                    q = chk.random_orthonormal_columns(rnd, n, 4)
                    for ratio in (1.0, 1e-3):
                        c = (np.outer(q[:, 0], q[:, 1]) - np.outer(q[:, 1], q[:, 0])
                             + (np.outer(q[:, 2], q[:, 3]) - np.outer(q[:, 3], q[:, 2])) * ratio)
                        err += 1.0 if sp.bivector_from_coefficients_matrix(c).is_simple_blade_deterministic() else 0.0
                random = sp.bivector_from_coefficients_matrix(chk.random_skew(rnd, n, 1.0))
                derived = random.pfaffian()
                base_value = QuadraticBivector.pfaffian(random)
                same = det_value(derived) == det_value(base_value) and (derived[0] == 0) == (base_value[0] == 0)
                return err + (0.0 if same else 1.0)

            s.add(guard(fn))
        self.print_results("IsSimpleBladeDeterministic decisions and new Pfaffian() = base Pfaffian()", s)

    def run_triangle_inequality_benchmark(self):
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
        results.extend(EuclideanBivectorAccuracyEvaluator(n, trials, seed, verbose).run_full_benchmark())
    return results
