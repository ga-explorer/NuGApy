"""Port of ``Validations/Bivectors/QuadraticBivectorsEuclideanAccuracyEvaluator.cs``.

Cross-representation accuracy evaluator for the Euclidean metric on the bivector classes: ``EuclideanBivector`` (the
reference) against ``CanonicalBivector``, ``SylvesterBivector`` and ``WittBivector`` over the Euclidean space of each
representation. Each trial builds the same coefficient matrices in all four spaces and compares every computation
against the Euclidean class.

Each measurement is recorded per representation; an exception or a non-finite error is counted as a failure of that
representation (C# ``RepresentationStatistics``) and reported next to its line. In the Python port a failure count above
zero is also recorded as a failing ``BenchmarkResult`` named "<test> [<representation> failures]".

Porting notes: rows without a Python counterpart are skipped, namely ``AsSparseSkewSymmetric``, the buffer and span
overloads (``Commutator``, ``MapUsing``, ``ApplyMatrix``, the contractions, ``SolveSupport``, ``ApplyExponential``) and
the ``BchWorkspace``, ``TaylorWorkspace``, ``KrylovWorkspace``, ``ProjectionWorkspace`` and ``SimpleBladeWorkspace``
overloads.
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
from .statistics import DataStatistics

REPRESENTATION_NAMES = ("Canonical", "Sylvester", "Witt")


class RepresentationStatistics:
    """Errors, success and failure counts, and the first failure message of each representation."""

    def __init__(self) -> None:
        self.errors = {name: DataStatistics() for name in REPRESENTATION_NAMES}
        self.successes = {name: 0 for name in REPRESENTATION_NAMES}
        self.failures = {name: 0 for name in REPRESENTATION_NAMES}
        self.first_failure = {name: "" for name in REPRESENTATION_NAMES}

    def record(self, name: str, measure: Callable[[], float]) -> None:
        try:
            error = float(measure())
            if not math.isfinite(error):
                raise RuntimeError("Non-finite error value.")
            self.errors[name].add(error)
            self.successes[name] += 1
        except Exception as e:  # noqa: BLE001
            self.failures[name] += 1
            if not self.first_failure[name]:
                self.first_failure[name] = f"{type(e).__name__}: {e}"


@dataclass(frozen=True)
class BivectorInputs:
    coefficients_a: np.ndarray
    coefficients_b: np.ndarray
    scale: float
    parameter: float
    vector_a: np.ndarray
    vector_b: np.ndarray
    probe: np.ndarray
    normal: np.ndarray
    frame: np.ndarray
    mapping: np.ndarray
    rotation: np.ndarray


def _random_vector(random, n: int) -> np.ndarray:
    return np.array([2.0 * random.next_double() - 1.0 for _ in range(n)])


def _random_matrix(random, rows: int, columns: int) -> np.ndarray:
    m = np.zeros((rows, columns))
    for j in range(columns):
        for i in range(rows):
            m[i, j] = 2.0 * random.next_double() - 1.0
    return m


def _random_skew(random, n: int, frobenius_norm: float) -> np.ndarray:
    c = np.zeros((n, n))
    for j in range(1, n):
        for i in range(j):
            x = 2.0 * random.next_double() - 1.0
            c[i, j] = x
            c[j, i] = -x
    norm = float(np.linalg.norm(c))
    return c * (frobenius_norm / norm) if norm > 0.0 else c


def _random_frame(random, rows: int, columns: int) -> np.ndarray:
    basis: list[np.ndarray] = []
    for _ in range(columns):
        v = _random_vector(random, rows)
        for u in basis:
            v = v - float(u @ v) * u
        basis.append(v / float(np.linalg.norm(v)))
    return np.column_stack(basis)


rd = relative_deviation


class QuadraticBivectorsEuclideanAccuracyEvaluator(CrossRepresentationEvaluatorBase):
    """EuclideanBivector (reference) vs CanonicalBivector / SylvesterBivector / WittBivector."""

    def __init__(self, dimensions: int, trials: int = 1000, seed: int = 42):
        if dimensions < 2:
            raise ValueError("Bivectors require at least two dimensions.")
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
                            dimensions_list=None) -> list["QuadraticBivectorsEuclideanAccuracyEvaluator"]:
        dims = list(dimensions_list) if dimensions_list else list(range(min_dimensions, max_dimensions + 1))
        evaluators = []
        for n in dims:
            e = QuadraticBivectorsEuclideanAccuracyEvaluator(n, trials, seed)
            e.run_full_benchmark()
            evaluators.append(e)
        return evaluators

    def run_full_benchmark(self) -> None:
        self.out(f"--- Accuracy Benchmark: Euclidean Metric Cross-Representation, Bivectors (dim={self.dimensions}) "
                 f"over {self.trials} trials ---")
        self.out("    EuclideanBivector vs CanonicalBivector / SylvesterBivector / WittBivector")
        self.out("")
        self._run("Construction, Factories & Exports vs Euclidean (relative deviations + mismatches)",
                  self._construction_errors)
        self._run("Norms, Inner Products & Distances vs Euclidean (relative deviations)", self._norm_errors)
        self._run("Operators & In-Place Mutators vs Euclidean (relative deviations)", self._algebra_errors)
        self._run("Commutator, Adjoint, BCH & Slerp vs Euclidean (relative deviations)", self._commutator_errors)
        self._run("Exponentials & Rotors vs Euclidean (relative deviations)", self._exponential_errors)
        self._run("Mappings & Reflections vs Euclidean (relative deviations)", self._mapping_errors)
        self._run("Contractions, Projections & Support vs Euclidean (relative deviations)", self._contraction_errors)
        self._run("Simple Blades & Decompositions vs Euclidean (mismatches + deviations)", self._decomposition_errors)

    # -- driver and reporting --------------------------------------------------------------------------------------------

    def _run(self, test_name: str, errors: Callable) -> None:
        statistics = RepresentationStatistics()
        for _ in range(self.trials):
            inputs = self._draw_inputs()
            for name, space in self.named_others:
                statistics.record(name, lambda space=space: errors(space, inputs))
        self._print_results(test_name, statistics)

    def _print_results(self, test_name: str, statistics: RepresentationStatistics) -> None:
        self.out(f"\nDimension: {self.dimensions}, [{test_name}]")
        for name in REPRESENTATION_NAMES:
            successes, failures = statistics.successes[name], statistics.failures[name]
            if failures > 0:
                self.record_single(test_name, f"{name} failures", float(failures))
            if successes == 0:
                self.out(f"  {name:<9} | no successful trials, {failures} failed: {statistics.first_failure[name]}")
                continue
            stats = statistics.errors[name]
            max_error = stats.get_max()
            note = f"  [{failures} failed, first: {statistics.first_failure[name]}]" if failures > 0 else ""
            self.out(f"  {name:<9} | min {stats.get_min():12.5E} | median {stats.get_median():12.5E} | "
                     f"max {max_error:12.5E} | outlier-ratio {stats.get_modified_z_score_outlier_ratio():9.5E}"
                     f"{self._flag(max_error)}{note}")
            from .statistics import BenchmarkResult
            self.results.append(BenchmarkResult(self.dimensions, f"{test_name} [{name}]", stats,
                                                self.display_tolerance, self.space_name))
        self.out("")

    def _pair(self, space, ca, cb=None):
        e = self.euclidean_space
        a = space.bivector_from_coefficients_matrix(np.array(ca))
        ea = e.bivector_from_coefficients_matrix(np.array(ca))
        if cb is None:
            return a, ea
        b = space.bivector_from_coefficients_matrix(np.array(cb))
        eb = e.bivector_from_coefficients_matrix(np.array(cb))
        return a, ea, b, eb

    # -- 1. Construction ----------------------------------------------------------------------------------------------------

    def _construction_errors(self, space, inputs: BivectorInputs) -> float:
        e = self.euclidean_space
        bivector, expected = self._pair(space, inputs.coefficients_a)
        subspace = space.subspace(np.array(inputs.frame), inputs.scale)
        expected_subspace = e.subspace(np.array(inputs.frame), inputs.scale)
        err = 0.0
        err += rd(bivector.coefficients_matrix, expected.coefficients_matrix)
        err += rd(space.zero_bivector().coefficients_matrix, e.zero_bivector().coefficients_matrix)
        err += rd(space.bivector_from_outer_product(inputs.vector_a, inputs.vector_b).coefficients_matrix,
                  e.bivector_from_outer_product(inputs.vector_a, inputs.vector_b).coefficients_matrix)
        err += rd(space.bivector_from_subspace(subspace).coefficients_matrix,
                  e.bivector_from_subspace(expected_subspace).coefficients_matrix)
        err += rd(space.bivector_from_rotor_matrix(np.array(inputs.rotation)).coefficients_matrix,
                  e.bivector_from_rotor_matrix(np.array(inputs.rotation)).coefficients_matrix)

        generator = bivector.get_isometry_generator_matrix()
        err += rd(generator, expected.get_isometry_generator_matrix())
        err += rd(space.bivector_from_isometry_generator_matrix(generator).coefficients_matrix,
                  bivector.coefficients_matrix)
        err += rd(bivector.get_2form_matrix(), expected.get_2form_matrix())

        entries, expected_entries = list(bivector.enumerate_indexed()), list(expected.enumerate_indexed())
        err += 0.0 if len(entries) == len(expected_entries) else 1.0
        for (i, j, value), (ei, ej, ev) in zip(entries, expected_entries):
            err += 0.0 if (i == ei and j == ej) else 1.0
            err += abs(value - ev)

        err += 0.0 if bivector.grade == 2 and expected.grade == 2 else 1.0
        err += 0.0 if tuple(bivector.determinant()) == tuple(expected.determinant()) else 1.0
        err += 0.0 if tuple(bivector.pfaffian()) == tuple(expected.pfaffian()) else 1.0
        # Skipped (no Python counterpart): AsSparseSkewSymmetric (default and cut tolerance).
        return err

    # -- 2. Norms --------------------------------------------------------------------------------------------------------------

    def _norm_errors(self, space, inputs: BivectorInputs) -> float:
        a, ea, b, eb = self._pair(space, inputs.coefficients_a, inputs.coefficients_b)
        err = 0.0
        for name in ("norm_squared", "magnitude", "quad_blade_norm_squared"):
            err += rd(getattr(a, name)(), getattr(ea, name)())
        for name in ("inner_product", "metric_distance_to", "get_distance_to", "euclidean_distance_to", "killing_form"):
            err += rd(getattr(a, name)(b), getattr(ea, name)(eb))
        return err

    # -- 3. Operators and in-place mutators ----------------------------------------------------------------------------------

    def _algebra_errors(self, space, inputs: BivectorInputs) -> float:
        a, ea, b, eb = self._pair(space, inputs.coefficients_a, inputs.coefficients_b)
        s = inputs.scale
        ca, cb = ea.coefficients_matrix, eb.coefficients_matrix
        err = 0.0
        err += rd((a + b).coefficients_matrix, ca + cb)
        err += rd((a - b).coefficients_matrix, ca - cb)
        err += rd((a * s).coefficients_matrix, ca * s)
        err += rd((s * a).coefficients_matrix, s * ca)
        err += rd((a / s).coefficients_matrix, ca / s)

        def in_place(action, expected_action):
            copy, expected_copy = self._pair(space, inputs.coefficients_a)
            action(copy)
            expected_action(expected_copy)
            return rd(copy.coefficients_matrix, expected_copy.coefficients_matrix)

        err += in_place(lambda x: x.add_in_place(b), lambda x: x.add_in_place(eb))
        err += in_place(lambda x: x.subtract_in_place(b), lambda x: x.subtract_in_place(eb))
        err += in_place(lambda x: x.scale_in_place(s), lambda x: x.scale_in_place(s))
        err += rd(a.normalize().coefficients_matrix, ea.normalize().coefficients_matrix)
        err += in_place(lambda x: x.normalize_in_place(), lambda x: x.normalize_in_place())
        return err

    # -- 4. Commutator, BCH, slerp ---------------------------------------------------------------------------------------------

    def _commutator_errors(self, space, inputs: BivectorInputs) -> float:
        a, ea, b, eb = self._pair(space, inputs.coefficients_a, inputs.coefficients_b)
        err = 0.0
        for name in ("commutator", "adjoint_action", "bch_combinator"):
            err += rd(getattr(a, name)(b).coefficients_matrix, getattr(ea, name)(eb).coefficients_matrix)
        err += rd(a.slerp(b, inputs.parameter).coefficients_matrix, ea.slerp(eb, inputs.parameter).coefficients_matrix)
        # Skipped (no Python counterpart): buffer Commutator, BchWorkspace overloads of BchCombinator and Slerp.
        return err

    # -- 5. Exponentials ------------------------------------------------------------------------------------------------------

    def _exponential_errors(self, space, inputs: BivectorInputs) -> float:
        a, ea = self._pair(space, inputs.coefficients_a)
        t, v = inputs.parameter, inputs.probe
        err = 0.0
        err += rd(a.exp_as_matrix(), ea.exp_as_matrix())
        err += rd(a.get_cayley_transform_rotor(), ea.get_cayley_transform_rotor())
        err += rd(a.apply_exponential(t, v), ea.apply_exponential(t, v))
        err += rd(a.apply_exponential_via_taylor(v), ea.apply_exponential_via_taylor(v))
        m = max(1, min(self.dimensions, 6))
        err += rd(a.apply_exponential_via_krylov(v, t, m), ea.apply_exponential_via_krylov(v, t, m))
        # Skipped (no Python counterpart): the TaylorWorkspace / KrylovWorkspace overloads.
        return err

    # -- 6. Mappings and reflections ---------------------------------------------------------------------------------------------

    def _mapping_errors(self, space, inputs: BivectorInputs) -> float:
        e = self.euclidean_space
        a, ea = self._pair(space, inputs.coefficients_a)
        subspace = space.subspace(np.array(inputs.frame), 1.0)
        expected_subspace = e.subspace(np.array(inputs.frame), 1.0)
        err = 0.0
        err += rd(a.map_using(np.array(inputs.mapping)).coefficients_matrix,
                  ea.map_using(np.array(inputs.mapping)).coefficients_matrix)
        err += rd(a.map_using(np.array(inputs.rotation)).coefficients_matrix,
                  ea.map_using(np.array(inputs.rotation)).coefficients_matrix)
        err += rd(a.map_using(a.exp()).coefficients_matrix, ea.map_using(ea.exp()).coefficients_matrix)
        err += rd(a.reflect_in_hyperplane(inputs.normal).coefficients_matrix,
                  ea.reflect_in_hyperplane(inputs.normal).coefficients_matrix)
        err += rd(a.reflect_in_subspace(subspace).coefficients_matrix,
                  ea.reflect_in_subspace(expected_subspace).coefficients_matrix)
        # Skipped (no Python counterpart): the buffer overload of MapUsing(similitude).
        return err

    # -- 7. Contractions and projections ------------------------------------------------------------------------------------------

    def _contraction_errors(self, space, inputs: BivectorInputs) -> float:
        a, ea = self._pair(space, inputs.coefficients_a)
        v = inputs.probe
        err = 0.0
        for name in ("apply_matrix", "left_contraction_with_vector", "right_contraction_with_vector",
                     "project_vector", "rejection_of_vector"):
            err += rd(getattr(a, name)(v), getattr(ea, name)(v))
        if self.dimensions % 2 == 0:
            err += rd(a.solve_support(v), ea.solve_support(v))
        # Skipped (no Python counterpart): buffer, span and ProjectionWorkspace overloads.
        return err

    # -- 8. Decompositions ------------------------------------------------------------------------------------------------------

    def _decomposition_errors(self, space, inputs: BivectorInputs) -> float:
        bivector, expected = self._pair(space, inputs.coefficients_a)
        err = 0.0 if bivector.is_simple_blade() == expected.is_simple_blade() else 1.0
        # Skipped (no Python counterpart): the SimpleBladeWorkspace overload.
        for name in ("decompose_to_blades", "get_invariant_subspaces", "get_commuting_subspaces",
                     "get_canonical_subspaces"):
            err += self._blade_set_errors(space, bivector, list(getattr(bivector, name)()),
                                          list(getattr(expected, name)()))
        return err

    def _blade_set_errors(self, space, bivector, blades: list, expected_blades: list) -> float:
        reconstruction = space.bivector_from_subspace_sum(blades).coefficients_matrix
        expected_reconstruction = self.euclidean_space.bivector_from_subspace_sum(expected_blades).coefficients_matrix
        err = 0.0 if len(blades) == len(expected_blades) else 1.0
        err += rd(reconstruction, expected_reconstruction)
        err += rd(reconstruction, bivector.coefficients_matrix)
        return err

    # -- inputs --------------------------------------------------------------------------------------------------------------------

    def _draw_inputs(self) -> BivectorInputs:
        n = self.dimensions
        r = self._random
        ca = _random_skew(r, n, 1.0)
        cb = _random_skew(r, n, 1.0)
        scale = 0.5 + 1.5 * r.next_double()
        parameter = 0.25 + 0.5 * r.next_double()
        va = _random_vector(r, n)
        vb = _random_vector(r, n)
        probe = _random_vector(r, n)
        normal = _random_vector(r, n)
        frame = _random_frame(r, n, 2)
        mapping = _random_matrix(r, n, n)
        rotation = reference_exp(0.3 * _random_skew(r, n, 0.5))
        return BivectorInputs(ca, cb, scale, parameter, va, vb, probe, normal, frame, mapping, rotation)
