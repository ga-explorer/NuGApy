"""Port of ``Validations/Similitudes/QuadraticSimilitudesEuclideanAccuracyEvaluator.cs``.

Cross-representation accuracy evaluator for the Euclidean metric on the similitude classes: ``EuclideanSimilitude``
(the reference) against ``CanonicalSimilitude``, ``SylvesterSimilitude`` and ``WittSimilitude`` over the Euclidean
space of each representation, plus a check of the Euclidean-only ``GetPrimaryRotationAngle`` against an eigenvalue
reference. Failures (exceptions or non-finite errors) are counted per representation, as in the bivector evaluator.

Porting notes: the output-parameter overloads of ``MapVector`` and ``MapColumnVectors`` have no Python counterpart and
are skipped. ``new Random(seed)`` for ``RandomSimilitude`` becomes ``numpy.random.default_rng(seed)`` on both sides.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.sylvester import SylvesterQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from .cross_rep_common import CrossRepresentationEvaluatorBase, reference_exp, relative_deviation
from .oracle_common import rng
from .quadratic_bivectors_euclidean import (
    REPRESENTATION_NAMES,
    RepresentationStatistics,
    _random_frame,
    _random_matrix,
    _random_skew,
    _random_vector,
)
from .statistics import BenchmarkResult, DataStatistics

rd = relative_deviation


def _flag(agrees: bool) -> float:
    return 0.0 if agrees else 1.0


def _subspace_error(actual, expected) -> float:
    return _flag(actual.is_same_span(expected)) + rd(float(actual.weight), float(expected.weight))


def _reference_primary_rotation_angle(rotation) -> float:
    angle = 0.0
    for lam in np.linalg.eigvals(np.asarray(rotation, dtype=float)):
        if abs(lam.imag) <= 1e-12:
            continue
        angle = max(angle, math.atan2(abs(lam.imag), lam.real))
    return angle


@dataclass(frozen=True)
class SimilitudeInputs:
    normals: np.ndarray
    normals2: np.ndarray
    scale: float
    scale2: float
    skew: np.ndarray
    frame: np.ndarray
    rotation: np.ndarray
    probe: np.ndarray
    block: np.ndarray
    normal: np.ndarray
    seed: int


class QuadraticSimilitudesEuclideanAccuracyEvaluator(CrossRepresentationEvaluatorBase):
    """EuclideanSimilitude (reference) vs CanonicalSimilitude / SylvesterSimilitude / WittSimilitude."""

    def __init__(self, dimensions: int, trials: int = 1000, seed: int = 42):
        if dimensions < 2:
            raise ValueError("Similitude frames require at least two dimensions.")
        if trials <= 0:
            raise ValueError("The number of trials must be positive.")
        super().__init__("", dimensions, trials, seed)
        self.euclidean_space = EuclideanQuadraticSpace.euclidean(dimensions)
        self.canonical_space = CanonicalQuadraticSpace.euclidean(dimensions)
        self.sylvester_space = SylvesterQuadraticSpace.euclidean(dimensions)
        self.witt_space = WittQuadraticSpace.euclidean(dimensions)
        self.named_others = [("Canonical", self.canonical_space), ("Sylvester", self.sylvester_space),
                             ("Witt", self.witt_space)]

    @staticmethod
    def run_full_benchmarks(trials: int = 1000, seed: int = 42, min_dimensions: int = 2, max_dimensions: int = 13,
                            dimensions_list=None) -> list["QuadraticSimilitudesEuclideanAccuracyEvaluator"]:
        dims = list(dimensions_list) if dimensions_list else list(range(min_dimensions, max_dimensions + 1))
        evaluators = []
        for n in dims:
            e = QuadraticSimilitudesEuclideanAccuracyEvaluator(n, trials, seed)
            e.run_full_benchmark()
            evaluators.append(e)
        return evaluators

    def run_full_benchmark(self) -> None:
        self.out(f"--- Accuracy Benchmark: Euclidean Metric Cross-Representation, Similitudes (dim={self.dimensions}) "
                 f"over {self.trials} trials ---")
        self.out("    EuclideanSimilitude vs CanonicalSimilitude / SylvesterSimilitude / WittSimilitude")
        self.out("")
        self._run("Construction & Structural Accessors vs Euclidean (mismatches + deviations)",
                  self._construction_errors)
        self._run("Factories vs Euclidean (relative deviations of similarity matrices)", self._factory_errors)
        self._run("Vector, Block, Subspace & Bivector Mappings vs Euclidean (deviations + span mismatches)",
                  self._mapping_errors)
        self._run("Reflections & Hyperplanes vs Euclidean (deviations + mismatches)", self._reflection_errors)
        self._run("Composition, Inverse, Conjugation & Operators vs Euclidean (relative deviations)",
                  self._composition_errors)
        self._run("Rotation Predicates & Logarithms vs Euclidean (mismatches + deviations)", self._logarithm_errors)
        self._run("Invariant Subspaces vs Euclidean (count mismatches + invariance failures)",
                  self._invariant_subspace_errors)
        self.run_rotation_angle_benchmark()

    # -- driver --------------------------------------------------------------------------------------------------------

    def _run(self, test_name: str, errors: Callable) -> None:
        statistics = RepresentationStatistics()
        for _ in range(self.trials):
            inputs = self._draw_inputs()
            for name, space in self.named_others:
                statistics.record(name, lambda space=space: errors(space, inputs))
        self._print_results(test_name, statistics)

    def _print_line(self, test_name: str, name: str, stats: DataStatistics, successes: int, failures: int,
                    first_failure: str) -> None:
        if failures > 0:
            self.record_single(test_name, f"{name} failures", float(failures))
        if successes == 0:
            self.out(f"  {name:<9} | no successful trials, {failures} failed: {first_failure}")
            return
        max_error = stats.get_max()
        note = f"  [{failures} failed, first: {first_failure}]" if failures > 0 else ""
        self.out(f"  {name:<9} | min {stats.get_min():12.5E} | median {stats.get_median():12.5E} | "
                 f"max {max_error:12.5E} | outlier-ratio {stats.get_modified_z_score_outlier_ratio():9.5E}"
                 f"{self._flag(max_error)}{note}")
        self.results.append(BenchmarkResult(self.dimensions, f"{test_name} [{name}]", stats, self.display_tolerance,
                                            self.space_name))

    def _print_results(self, test_name: str, statistics: RepresentationStatistics) -> None:
        self.out(f"\nDimension: {self.dimensions}, [{test_name}]")
        for name in REPRESENTATION_NAMES:
            self._print_line(test_name, name, statistics.errors[name], statistics.successes[name],
                             statistics.failures[name], statistics.first_failure[name])
        self.out("")

    def _pair(self, space, normals, scale):
        return (space.similitude(np.array(normals), scale),
                self.euclidean_space.similitude(np.array(normals), scale))

    # -- 1. Construction ---------------------------------------------------------------------------------------------

    def _construction_errors(self, space, inputs: SimilitudeInputs) -> float:
        s, e = self._pair(space, inputs.normals, inputs.scale)
        err = 0.0
        err += _flag(s.count == e.count)
        err += _flag(s.space_dimensions == e.space_dimensions)
        err += _flag(s.is_proper_rotation == e.is_proper_rotation)
        err += rd(float(s.scaling_factor), float(e.scaling_factor))
        err += rd(s.get_reflection_vectors_matrix(), e.get_reflection_vectors_matrix())
        for i in range(min(s.count, e.count)):
            err += rd(s[i], e[i])
            err += rd(s.get_reflection_vector(i), e.get_reflection_vector(i))
        normals, expected_normals = list(s), list(e)
        err += _flag(len(normals) == len(expected_normals))
        for a, b in zip(normals, expected_normals):
            err += rd(a, b)
        err += rd(s.get_isometry_matrix(), e.get_isometry_matrix())
        err += rd(s.get_similarity_matrix(), e.get_similarity_matrix())
        return err

    # -- 2. Factories --------------------------------------------------------------------------------------------------

    def _factory_errors(self, space, inputs: SimilitudeInputs) -> float:
        e = self.euclidean_space
        bivector = space.bivector_from_coefficients_matrix(np.array(inputs.skew))
        expected_bivector = e.bivector_from_coefficients_matrix(np.array(inputs.skew))
        subspace = space.subspace(np.array(inputs.frame), inputs.scale)
        expected_subspace = e.subspace(np.array(inputs.frame), inputs.scale)
        k = min(3, self.dimensions)
        sc = inputs.scale
        rot = inputs.rotation

        def sm(x):
            return x.get_similarity_matrix()

        err = 0.0
        err += rd(sm(space.identity_similitude(sc)), sm(e.identity_similitude(sc)))
        err += rd(sm(space.similitude_from_isometry_matrix(np.array(rot), sc)),
                  sm(e.similitude_from_isometry_matrix(np.array(rot), sc)))
        err += rd(sm(space.similitude_from_similarity_matrix(rot * sc)), sm(e.similitude_from_similarity_matrix(rot * sc)))
        err += rd(sm(space.similitude_from_bivector_coefficients_matrix(np.array(inputs.skew))),
                  sm(e.similitude_from_bivector_coefficients_matrix(np.array(inputs.skew))))
        err += rd(sm(space.similitude_from_bivector_isometry_generator_matrix(np.array(inputs.skew))),
                  sm(e.similitude_from_bivector_isometry_generator_matrix(np.array(inputs.skew))))
        err += rd(sm(space.similitude_from_bivector(bivector)), sm(e.similitude_from_bivector(expected_bivector)))
        err += rd(sm(space.similitude_from_bivector(subspace, sc)), sm(e.similitude_from_bivector(expected_subspace, sc)))
        err += rd(sm(space.random_similitude(rng(inputs.seed), k, sc)), sm(e.random_similitude(rng(inputs.seed), k, sc)))
        return err

    # -- 3. Mappings -----------------------------------------------------------------------------------------------------

    def _mapping_errors(self, space, inputs: SimilitudeInputs) -> float:
        e = self.euclidean_space
        s, es = self._pair(space, inputs.normals, inputs.scale)
        bivector = space.bivector_from_coefficients_matrix(np.array(inputs.skew))
        expected_bivector = e.bivector_from_coefficients_matrix(np.array(inputs.skew))
        subspace = space.subspace(np.array(inputs.frame), 1.0)
        expected_subspace = e.subspace(np.array(inputs.frame), 1.0)
        err = 0.0
        err += rd(s.map_vector(inputs.probe), es.map_vector(inputs.probe))
        err += rd(s.map_column_vectors(np.array(inputs.block)), es.map_column_vectors(np.array(inputs.block)))
        # Skipped (no Python counterpart): the output-parameter overloads of MapVector and MapColumnVectors.
        err += _subspace_error(s.map_subspace(subspace), es.map_subspace(expected_subspace))
        err += rd(s.map_bivector(bivector).coefficients_matrix, es.map_bivector(expected_bivector).coefficients_matrix)
        err += rd(s.with_scaling_factor(inputs.scale2).get_similarity_matrix(),
                  es.with_scaling_factor(inputs.scale2).get_similarity_matrix())
        return err

    # -- 4. Reflections ----------------------------------------------------------------------------------------------------

    def _reflection_errors(self, space, inputs: SimilitudeInputs) -> float:
        e = self.euclidean_space
        s, es = self._pair(space, inputs.normals, inputs.scale)
        subspace = space.subspace(np.array(inputs.frame), 1.0)
        expected_subspace = e.subspace(np.array(inputs.frame), 1.0)
        err = 0.0
        err += rd(s.reflect_in_hyperplane(inputs.normal).get_similarity_matrix(),
                  es.reflect_in_hyperplane(inputs.normal).get_similarity_matrix())
        err += rd(s.reflect_in_subspace(subspace).get_similarity_matrix(),
                  es.reflect_in_subspace(expected_subspace).get_similarity_matrix())
        hyperplanes, expected_hyperplanes = list(s.get_reflection_hyperplanes()), list(es.get_reflection_hyperplanes())
        err += _flag(len(hyperplanes) == len(expected_hyperplanes))
        for k in range(min(len(hyperplanes), len(expected_hyperplanes))):
            err += _subspace_error(hyperplanes[k], expected_hyperplanes[k])
            err += _subspace_error(s.get_reflection_hyperplane(k), es.get_reflection_hyperplane(k))
        err += rd(s.normalize_reflections().get_similarity_matrix(), es.normalize_reflections().get_similarity_matrix())
        return err

    # -- 5. Composition ----------------------------------------------------------------------------------------------------

    def _composition_errors(self, space, inputs: SimilitudeInputs) -> float:
        s, es = self._pair(space, inputs.normals, inputs.scale)
        o, eo = self._pair(space, inputs.normals2, inputs.scale2)
        err = 0.0
        err += rd(s.compose(o).get_similarity_matrix(), es.compose(eo).get_similarity_matrix())
        err += rd((s * o).get_similarity_matrix(), es.compose(eo).get_similarity_matrix())
        err += rd((s / o).get_similarity_matrix(), es.compose(eo.get_inverse()).get_similarity_matrix())
        err += rd(s.get_inverse().get_similarity_matrix(), es.get_inverse().get_similarity_matrix())
        err += rd(s.compose(s.get_inverse()).get_similarity_matrix(), np.eye(self.dimensions))
        err += rd(s.map_similitude(o).get_similarity_matrix(), es.map_similitude(eo).get_similarity_matrix())
        return err

    # -- 6. Logarithms -----------------------------------------------------------------------------------------------------

    def _logarithm_errors(self, space, inputs: SimilitudeInputs) -> float:
        s = space.similitude_from_isometry_matrix(np.array(inputs.rotation), 1.0)
        es = self.euclidean_space.similitude_from_isometry_matrix(np.array(inputs.rotation), 1.0)
        err = 0.0
        for name in ("is_rotation", "is_scaled_rotation", "is_in_identity_component", "has_bivector_logarithm"):
            err += _flag(getattr(s, name)() == getattr(es, name)())
        if s.has_bivector_logarithm() and es.has_bivector_logarithm():
            logarithm = s.get_logarithm_matrix()
            err += rd(logarithm, es.get_logarithm_matrix())
            err += rd(s.get_logarithm_bivector().coefficients_matrix, es.get_logarithm_bivector().coefficients_matrix)
            rebuilt = space.similitude_from_bivector_isometry_generator_matrix(np.array(logarithm))
            err += rd(rebuilt.get_isometry_matrix(), s.get_isometry_matrix())
        return err

    # -- 7. Invariant subspaces -------------------------------------------------------------------------------------------

    def _invariant_subspace_errors(self, space, inputs: SimilitudeInputs) -> float:
        e = self.euclidean_space
        s, es = self._pair(space, inputs.normals, inputs.scale)
        subspace = space.subspace(np.array(inputs.frame), 1.0)
        expected_subspace = e.subspace(np.array(inputs.frame), 1.0)
        err = _flag(s.is_invariant_subspace(subspace) == es.is_invariant_subspace(expected_subspace))
        for name in ("get_invariant_vector_subspaces", "get_invariant_bivector_subspaces"):
            found, expected = list(getattr(s, name)()), list(getattr(es, name)())
            err += _flag(len(found) == len(expected))
            for invariant in found:
                err += 0.0 if s.is_invariant_subspace(invariant) else 1.0
        return err

    # -- 8. GetPrimaryRotationAngle ----------------------------------------------------------------------------------------

    def run_rotation_angle_benchmark(self) -> None:
        test_name = "GetPrimaryRotationAngle on Euclidean vs Eigenvalue Reference (mismatches + deviations)"
        statistics = DataStatistics()
        successes = failures = 0
        first_failure = ""
        for _ in range(self.trials):
            inputs = self._draw_inputs()
            try:
                error = self._rotation_angle_errors(inputs)
                if not math.isfinite(error):
                    raise RuntimeError("Non-finite error value.")
                statistics.add(error)
                successes += 1
            except Exception as ex:  # noqa: BLE001
                failures += 1
                if not first_failure:
                    first_failure = f"{type(ex).__name__}: {ex}"
        self.out(f"\nDimension: {self.dimensions}, [{test_name}]")
        self._print_line(test_name, "Euclidean", statistics, successes, failures, first_failure)
        self.out("")

    def _rotation_angle_errors(self, inputs: SimilitudeInputs) -> float:
        e = self.euclidean_space
        if inputs.normals.shape[1] % 2 != 0:
            odd = e.similitude(np.array(inputs.normals), inputs.scale)
            return _flag(math.isnan(odd.get_primary_rotation_angle()))
        rotation = e.similitude_from_isometry_matrix(np.array(inputs.rotation), 1.0)
        actual = rotation.get_primary_rotation_angle()
        expected = _reference_primary_rotation_angle(rotation.get_isometry_matrix())
        return _flag(math.isfinite(actual)) + rd(actual, expected)

    # -- inputs ------------------------------------------------------------------------------------------------------------

    def _draw_inputs(self) -> SimilitudeInputs:
        n = self.dimensions
        r = self._random
        k = 1 + r.next(4)
        k2 = 1 + r.next(4)
        normals = _random_matrix(r, n, k)
        normals2 = _random_matrix(r, n, k2)
        scale = 0.5 + 1.5 * r.next_double()
        scale2 = 0.5 + 1.5 * r.next_double()
        skew = _random_skew(r, n, 1.0)
        frame = _random_frame(r, n, 2)
        rotation = reference_exp(0.3 * _random_skew(r, n, 0.5))
        probe = _random_vector(r, n)
        block = _random_matrix(r, n, 3)
        normal = _random_vector(r, n)
        seed = r.next()
        return SimilitudeInputs(normals, normals2, scale, scale2, skew, frame, rotation, probe, block, normal, seed)
