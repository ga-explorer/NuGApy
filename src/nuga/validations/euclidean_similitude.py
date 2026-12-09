"""Port of ``Validations/Similitudes/EuclideanSimilitudeAccuracyEvaluator.cs``.

Structural checks, the generic :class:`QuadraticSimilitudeSuite`, then the Euclidean-only
``GetPrimaryRotationAngle`` benchmark on constructed rotors.
"""

from __future__ import annotations

import math

import numpy as np

from ..spaces.euclidean import EuclideanQuadraticSpace
from . import quadratic_checks as chk
from .base import EvaluatorBase
from .quadratic_similitude_suite import QuadraticSimilitudeSuite
from .reference_metric import ReferenceMetricContext
from .statistics import DataStatistics


class EuclideanSimilitudeAccuracyEvaluator(EvaluatorBase):
    def __init__(self, dimensions: int, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(dimensions, trials, seed, verbose)
        self.space = EuclideanQuadraticSpace.euclidean(dimensions)
        self.reference = ReferenceMetricContext.from_diagonal_signs([1.0] * dimensions)
        self.suite = QuadraticSimilitudeSuite(self.space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [self.run_basic_properties_benchmark, self.run_operators_compose_benchmark,
                self.run_tolerances_valid_benchmark, self.suite.run_all, self.run_primary_rotation_angle_benchmark]

    def random_similitude(self):
        n = self.dimensions
        r = min(n, 2 + 2 * self._random.next_in(0, max(1, (n - 2) // 2)))
        scale = 1.0 + 0.5 * self._random.next_double()
        return self.space.random_similitude_with_log(self._random.generator, r, scale)

    def run_primary_rotation_angle_benchmark(self):
        n, rnd = self.dimensions, self._random
        angles = (1e-12, 1e-8, 1e-4, 0.5, 2.0, 3.0, math.pi - 1e-6) if n <= 3 else (1e-12, 1e-8, 1e-4, 0.5, 2.0, 3.0)
        trials = max(1, min(self.trials, 200))
        s = DataStatistics()
        for _ in range(trials):
            frame = chk.random_orthonormal_columns(rnd, n, min(n, 4))
            for theta in angles:
                try:
                    normals = []

                    def add_rotation(u, w, angle):
                        normals.append(u)
                        normals.append(math.cos(0.5 * angle) * u + math.sin(0.5 * angle) * w)

                    add_rotation(frame[:, 0], frame[:, 1], theta)
                    if n >= 4:
                        add_rotation(frame[:, 2], frame[:, 3], theta / 3.0)
                    rotor = self.space.similitude(np.column_stack(normals))
                    err = abs(rotor.get_primary_rotation_angle() - theta) / max(theta, 1e-8)
                    odd = self.space.similitude(frame[:, :1])
                    err += 0.0 if math.isnan(odd.get_primary_rotation_angle()) else 1.0
                    s.add(err if math.isfinite(err) else 10.0)
                except MemoryError:
                    raise
                except Exception:  # noqa: BLE001
                    s.add(10.0)
        self.print_results("GetPrimaryRotationAngle on constructed rotors, θ ∈ [1e-12, π) (relative, floor 1e-8)", s)

    def run_basic_properties_benchmark(self):
        n = self.dimensions
        s = DataStatistics()
        for _ in range(self.trials):
            sim = self.random_similitude()
            count = sim.count
            err = 0.0
            err += sim.space_dimensions != n
            err += sim.count != count
            err += sim.is_proper_rotation != (count % 2 == 0)
            vectors = list(sim)
            err += len(vectors) != count
            for i in range(count):
                v = np.asarray(sim[i])
                err += v.shape[0] != n
                err += float(np.linalg.norm(v - sim.get_reflection_vector(i)))
            matrix = sim.get_reflection_vectors_matrix()
            err += matrix.shape[0] != n
            err += matrix.shape[1] != count
            s.add(float(err))
        self.print_results("Basic Structural Properties", s)

    def run_operators_compose_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            a = self.random_similitude()
            b = self.random_similitude()
            c1 = a * b
            c2 = a.compose(b)
            err = float(c1.count != c2.count)
            err += abs(c1.scaling_factor - c2.scaling_factor)
            err += float(np.linalg.norm(c1.get_similarity_matrix() - c2.get_similarity_matrix()))
            div = a / b
            expected = a * b.get_inverse()
            err += float(np.linalg.norm(div.get_similarity_matrix() - expected.get_similarity_matrix()))
            s.add(err)
        self.print_results("Compose/Divide Operators vs Methods", s)

    def run_tolerances_valid_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            sim = self.random_similitude()
            tol = sim.tolerances
            err = 1.0 if tol is None else 0.0
            if tol is not None and not tol.is_valid():
                err += 1.0
            s.add(err)
        self.print_results("Tolerances Validity (mismatch rate)", s)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    results = []
    for n in dimensions_list:
        results.extend(EuclideanSimilitudeAccuracyEvaluator(n, trials, seed, verbose).run_full_benchmark())
    return results
