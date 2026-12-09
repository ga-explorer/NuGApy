"""Port of ``Validations/Bivectors/SylvesterBivectorAccuracyEvaluator.cs``: generator conversions,
base-space consistency through ``T``, triangle inequality, simple-blade projection and the generic
:class:`QuadraticBivectorSuite` on every Sylvester test space."""

from __future__ import annotations

import numpy as np

from .quadratic_bivector_suite import QuadraticBivectorSuite
from .statistics import DataStatistics
from .sylvester_spaces import SylvesterEvaluatorBase, run_family


def _fro(a) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)))


class SylvesterBivectorAccuracyEvaluator(SylvesterEvaluatorBase):
    def __init__(self, test_space, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(test_space, trials, seed, verbose)
        self.suite = QuadraticBivectorSuite(self.space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [
            self.run_generator_conversions_benchmark,
            self.run_base_space_consistency_benchmark,
            self.run_triangle_inequality_benchmark,
            self.run_project_vector_simple_blade_benchmark,
            self.suite.run_all,
        ]

    @staticmethod
    def _coefficients(b) -> float:
        return max(_fro(b.coefficients_matrix), 5e-324)

    def _scaled_random_bivector(self, scale: float):
        return self.space.random_bivector(self._random.generator) * (scale / self.metric_norm)

    def run_generator_conversions_benchmark(self):
        s = DataStatistics()
        m, mn, ts, sp = self.reference_metric, self.metric_norm, self.test_space, self.space
        for _ in range(self.trials):
            biv = sp.random_bivector(self._random.generator)
            c = biv.coefficients_matrix
            cn = self._coefficients(biv)
            expected_l = c @ m
            l = biv.get_isometry_generator_matrix()
            err = _fro(l - expected_l) / (cn * mn)
            err += _fro(sp.bivector_isometry_generator_from_coefficients_matrix(c) - expected_l) / (cn * mn)
            if not sp.is_degenerate:
                err += _fro(sp.bivector_coefficients_from_isometry_generator_matrix(l) - c) / cn / max(1.0, ts.metric_condition_number)
            ml = m @ l
            err += _fro(ml + ml.T) / (cn * mn * mn)
            err += 0.0 if sp.is_metric_skew_symmetric(l) else 1.0
            err += _fro(biv.get_2form_matrix() - m @ c @ m) / (cn * mn * mn)
            s.add(err)
        self.print_results("Generator ↔ Coefficients (L = CM, inverse map, metric-skew, 2-form MCM)", s)

    def run_base_space_consistency_benchmark(self):
        s = DataStatistics()
        sp = self.space
        conditioning = max(1.0, self.test_space.base_map_condition_squared)
        for _ in range(self.trials):
            try:
                biv = self._scaled_random_bivector(0.1)
                base = sp.base_metric_space.bivector_from_coefficients_matrix(sp.map_bivector_to_base_space(biv.coefficients_matrix))
                norm_scale = (self._coefficients(biv) * self.metric_norm) ** 2
                err = abs(biv.norm_squared() - base.norm_squared()) / (norm_scale * conditioning)
                if sp.is_pseudo_euclidean:
                    r = biv.exp_as_matrix()
                    from_base = sp.map_operator_from_base_space(base.exp_as_matrix())
                    err += _fro(r - from_base) / (max(1.0, _fro(r)) * conditioning)
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        self.print_results("Base-Space Consistency (norm and exponential through T)", s)

    def run_triangle_inequality_benchmark(self):
        if not self.space.is_positive_definite:
            return
        s = DataStatistics()
        g = self._random.generator
        for _ in range(self.trials):
            a, b, c = (self.space.random_bivector(g) for _ in range(3))
            dab, dbc, dac = a.metric_distance_to(b), b.metric_distance_to(c), a.metric_distance_to(c)
            s.add(max(0.0, dac - dab - dbc) / max(dac, 5e-324))
        self.print_results("Triangle Inequality (max(0, dAC - dAB - dBC), relative)", s)

    def run_project_vector_simple_blade_benchmark(self):
        s = DataStatistics()
        m, mn, n = self.reference_metric, self.metric_norm, self.n
        tested = 0
        for _ in range(self.trials):
            u, v, x = (self._random.real_vector(n) for _ in range(3))
            g11, g12, g22 = float(u @ m @ u), float(u @ m @ v), float(v @ m @ v)
            if abs(g11 * g22 - g12 * g12) <= 1e-3 * float(u @ u) * float(v @ v) * mn * mn:
                continue
            tested += 1
            try:
                p = self.space.bivector_from_outer_product(u, v).project_vector(x)
                span = np.column_stack([u, v])
                err = float(np.linalg.norm(p - span @ (np.linalg.pinv(span) @ p))) / float(np.linalg.norm(x))
                rejection = m @ (x - p)
                scale = mn * float(np.linalg.norm(x)) * max(float(np.linalg.norm(u)), float(np.linalg.norm(v)))
                err += (abs(float(rejection @ u)) + abs(float(rejection @ v))) / scale
                s.add(err)
            except Exception:  # noqa: BLE001
                s.add(10.0)
        if tested > 0:
            self.print_results("ProjectVector on a simple blade (in span + M-orthogonal rejection)", s)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    return run_family(SylvesterBivectorAccuracyEvaluator, dimensions_list, trials, seed, verbose)


__all__ = ["SylvesterBivectorAccuracyEvaluator", "run_full_benchmarks"]
