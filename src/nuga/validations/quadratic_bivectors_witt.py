"""Port of ``Validations/Bivectors/QuadraticBivectorsWittAccuracyEvaluator.cs``.

Cross-representation accuracy evaluator for bivectors in Witt layout. ``WittBivector`` of ``WittQuadraticSpace(p, q)``
is the reference; ``CanonicalBivector`` and ``SylvesterBivector`` carry the same bivector in other coordinates. A
bivector is transported by mapping its coefficient matrix through the frame congruence (``Hᵀ·C·H`` for Canonical,
``C`` for Sylvester). Scalar invariants are compared directly; generators, 2-forms, exponentials and Cayley rotors after
transporting them back into Witt coordinates. The Pfaffian carries the orientation ``det(H)``. Blade families are
compared by reconstructing the coefficient matrix from the returned blades.

Porting notes:

* As in the subspace evaluator, the C# file defines its error helpers twice; the port uses the ``Guard``-based
  replacements with explicit labels and the ``RunRepresentation`` driver, including its "(direct comparisons)" entry.
* The C# ``GetSpaces`` has a stray second ``configs.Add(("Minkowski", ...))`` after the Minkowski loop (outside its
  body, so ``n`` is out of scope). The port keeps one Minkowski entry per dimension.
* Rows without a Python counterpart are skipped: ``AsSparseSkewSymmetric``, the ``SimpleBladeWorkspace``,
  ``BchWorkspace``, ``ProjectionWorkspace``, ``TaylorWorkspace`` and ``KrylovWorkspace`` overloads, the buffer, span and
  aliased-buffer forms of ``Commutator``, ``ApplyMatrix``, the contractions, ``SolveSupport``, ``MapUsing`` and
  ``ApplyExponential``, null-operand rejection (``null!``), and "Krylov workspace too small".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..spaces.witt import WittQuadraticSpace
from .cross_rep_common import (
    IDENTITY_FRAME,
    CheckRecorder,
    CoordinateFrame,
    CrossRepresentationEvaluatorBase,
    PerSpaceStatistics,
    bit_mismatches,
    print_flagged_checks,
    relative_deviation,
    sign_code,
)
from .quadratic_subspaces_witt import get_spaces
from .statistics import DataStatistics


@dataclass(frozen=True)
class BivectorInputs:
    """Random inputs drawn once per trial, in Witt coordinates. Kinds cycle through generic, simple, zero and
    small-norm bivectors."""

    a: object
    b: object
    scaled: object
    foreign: object
    vector: np.ndarray
    normal: np.ndarray
    support: np.ndarray
    map: np.ndarray
    subspace: object
    scalar: float
    interpolation: float
    exponent: float
    krylov_dimension: int


def _transport(space, c: CoordinateFrame, source):
    return space.bivector_from_coefficients_matrix(c.operator_from_witt(source.coefficients_matrix))


def _transport_subspace(space, c: CoordinateFrame, source):
    if source.subspace_dimensions == 0:
        return space.scalar(float(source.weight))
    return space.subspace(c.columns_from_witt(source.get_basis_matrix()), float(source.weight), True)


def _copy_witt(w):
    return w.base_space.bivector_from_coefficients_matrix(np.array(w.coefficients_matrix, dtype=float))


def _log_unit_scale(w) -> float:
    norm = float(np.linalg.norm(w.coefficients_matrix))
    return -math.inf if norm == 0.0 else math.log(norm / math.sqrt(w.dimensions))


def _scaled_invariant(value, log_scale: float) -> float:
    sign = sign_code(value[0])
    return 0.0 if sign == 0 else sign * math.exp(float(value[1]) - log_scale)


def _scaled_invariant_error(expected, actual, orientation: int, log_scale: float) -> float:
    if log_scale == -math.inf:
        return 0.0 if sign_code(expected[0]) == 0 and sign_code(actual[0]) == 0 else 1.0
    e = _scaled_invariant(expected, log_scale)
    a = orientation * _scaled_invariant(actual, log_scale)
    if e == a:
        return 0.0
    if not (math.isfinite(e) and math.isfinite(a)):
        return 1.0
    return abs(a - e)


def _skew_storage_bit_mismatches(coefficients) -> float:
    c = np.asarray(coefficients, dtype=float)
    n = c.shape[0]
    mismatches = float(np.count_nonzero(np.diag(c) != 0.0))
    for j in range(n):
        for i in range(j):
            if c[j, i] != -c[i, j]:
                mismatches += 1.0
    return mismatches


def _enumeration_bit_mismatches(bivector) -> float:
    n = bivector.dimensions
    reconstruction = np.zeros((n, n))
    for i, j, value in bivector.enumerate_indexed():
        reconstruction[i, j] = value
        reconstruction[j, i] = -value
    return bit_mismatches(reconstruction, bivector.coefficients_matrix)


def _blade_reconstruction_error(actual, blades, c: CoordinateFrame, expected) -> float:
    n = actual.dimensions
    reconstruction = np.zeros((n, n))
    grade_mismatches = 0.0
    for blade in blades:
        if blade.subspace_dimensions != 2:
            grade_mismatches += 1.0
            continue
        basis = blade.get_basis_matrix()
        u1, u2 = basis[:, 0], basis[:, 1]
        reconstruction += float(blade.weight) * (np.outer(u1, u2) - np.outer(u2, u1))
    return grade_mismatches + relative_deviation(c.operator_to_witt(reconstruction), expected.coefficients_matrix)


class QuadraticBivectorsWittAccuracyEvaluator(CrossRepresentationEvaluatorBase):

    @property
    def compared_names(self) -> list[str]:      # B12
        return ["Canonical", "Sylvester"]
    """WittBivector (reference) vs CanonicalBivector / SylvesterBivector."""

    def __init__(self, witt_space: WittQuadraticSpace, space_name: str = "", trials: int = 1000, seed: int = 42):
        if witt_space is None:
            raise ValueError("witt_space")
        p, q = witt_space.positive_dimensions, witt_space.negative_dimensions
        name = space_name if space_name and space_name.strip() else f"Witt({p},{q})"
        super().__init__(name, witt_space.dimensions, trials, seed)
        self.witt_space = witt_space
        self.canonical_space = witt_space.to_canonical_space()
        self.sylvester_space = witt_space.to_sylvester_space()
        self.canonical_frame = CoordinateFrame(np.asarray(witt_space.get_hadamard_matrix(), dtype=float))
        self.checks = CheckRecorder()

        # A bivector of the wrong dimension, used to check that dimension mismatches are rejected.
        n = self.dimensions
        foreign_space = WittQuadraticSpace.euclidean(n + 1)
        foreign = np.zeros((n + 1, n + 1))
        for i in range(n):
            foreign[i, i + 1] = 1.0
            foreign[i + 1, i] = -1.0
        self.foreign_bivector = foreign_space.bivector_from_coefficients_matrix(foreign)

    @classmethod
    def from_signature(cls, positive: int, negative: int, trials: int = 1000, seed: int = 42):
        return cls(WittQuadraticSpace.witt(positive, negative), f"Witt({positive},{negative})", trials, seed)

    @classmethod
    def from_dimensions(cls, dimensions: int, trials: int = 1000, seed: int = 42):
        return cls.from_signature((dimensions + 1) // 2, dimensions // 2, trials, seed)

    @staticmethod
    def run_full_benchmarks(trials: int = 1000, seed: int = 42, min_dimensions: int = 2, max_dimensions: int = 12,
                            dimensions_list=None) -> list["QuadraticBivectorsWittAccuracyEvaluator"]:
        evaluators = []
        ranges = [(n, n) for n in dimensions_list] if dimensions_list else [(min_dimensions, max_dimensions)]
        for lo, hi in ranges:
            for name, space in get_spaces(lo, hi):
                e = QuadraticBivectorsWittAccuracyEvaluator(space, name, trials, seed)
                e.run_full_benchmark()
                evaluators.append(e)
        return evaluators

    def run_full_benchmark(self) -> None:
        w = self.witt_space
        self.out(f"--- Accuracy Benchmark: Witt Bivector Cross-Representation [{self.space_name}] "
                 f"(dim={self.dimensions}, signature ({w.positive_dimensions}, {w.negative_dimensions}, 0)) "
                 f"over {self.trials} trials ---")
        self.out("    WittBivector (reference) vs CanonicalBivector / SylvesterBivector")
        self.out("")
        self.run_witt_layout_benchmark()
        self.run_data_benchmark()
        self.run_invariant_benchmark()
        self.run_algebra_benchmark()
        self.run_arithmetic_benchmark()
        self.run_transform_benchmark()
        self.run_exponential_benchmark()
        self.run_interpolation_benchmark()
        self.run_blade_benchmark()

    # -- 0. Witt factory, validation and skew storage --------------------------------------------------------------

    def run_witt_layout_benchmark(self) -> None:
        test_name = "Witt Bivector Factory & Validation (bit mismatches)"
        statistics = DataStatistics()
        n = self.dimensions
        ws = self.witt_space
        threw = lambda f: _threw(f)  # noqa: E731
        for trial in range(self.trials):
            try:
                inputs = self._draw_inputs(trial % 4)
                err = 0.0
                copy = ws.bivector_from_coefficients_matrix(inputs.a.coefficients_matrix)
                err += bit_mismatches(copy.coefficients_matrix, inputs.a.coefficients_matrix)

                err += 0.0 if threw(lambda: ws.bivector_from_coefficients_matrix(None)) else 1.0
                err += 0.0 if threw(lambda: ws.bivector_from_coefficients_matrix(np.zeros((n + 1, n)))) else 1.0
                err += 0.0 if threw(lambda: ws.bivector_from_coefficients_matrix(np.ones((n, n)))) else 1.0

                raw = np.array(inputs.a.coefficients_matrix, dtype=float)
                delta = 1e-13 * float(np.max(np.abs(raw))) if raw.size else 0.0
                if n >= 2 and delta > 0.0:
                    raw[0, 1] += delta
                    averaged = ws.bivector_from_coefficients_matrix(raw)
                    expected01 = 0.5 * (raw[0, 1] - raw[1, 0])
                    err += 0.0 if averaged.coefficients_matrix[0, 1] == expected01 else 1.0
                    err += 0.0 if averaged.coefficients_matrix[1, 0] == -expected01 else 1.0
                statistics.add(err)
            except Exception:  # noqa: BLE001
                statistics.add(10.0)
        self.out(f"\n[{self.space_name}] Dimension: {self.dimensions}, [{test_name}]")
        self.print_reference_line("Witt ref", statistics, test_name)

    # -- 1. Metric data ----------------------------------------------------------------------------------------------

    def run_data_benchmark(self) -> None:
        self._run_section("Bivector Metric Data & Flags vs Witt (deviations + mismatches)",
                          lambda i: self._data_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._data_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _data_errors(self, space, c: CoordinateFrame, inputs: BivectorInputs) -> float:
        k = self.checks
        w = inputs.a
        o = _transport(space, c, w)
        err = 0.0
        err += k.same("o.Dimensions == w.Dimensions", lambda: o.dimensions == w.dimensions)
        err += k.same("o.Grade == w.Grade", lambda: o.grade == w.grade)
        err += k.same("o.BaseSpace.Dimensions == w.BaseSpace.Dimensions",
                      lambda: o.base_space.dimensions == w.base_space.dimensions)
        for t in ("zero", "geometric", "equivalence", "rank"):
            err += k.same(f"o.Tolerances.{t} == w.Tolerances.{t}",
                          lambda t=t: getattr(o.tolerances, t) == getattr(w.tolerances, t))

        err += k.record("exact skew storage of CoefficientsMatrix (bit mismatches)",
                        _skew_storage_bit_mismatches(o.coefficients_matrix))
        if c.is_identity:
            err += k.guard("CoefficientsMatrix (bit mismatches, same coordinates)",
                           lambda: bit_mismatches(o.coefficients_matrix, w.coefficients_matrix))
        err += k.guard("EnumerateIndexed reconstruction (bit mismatches)", lambda: _enumeration_bit_mismatches(o))
        # Skipped (no Python counterpart): AsSparseSkewSymmetric and the SimpleBladeWorkspace overload.

        err += k.same("o.IsSimpleBlade() == w.IsSimpleBlade()", lambda: o.is_simple_blade() == w.is_simple_blade())
        err += k.scalar("w.NormSquared()", lambda: w.norm_squared(), lambda: o.norm_squared())
        err += k.scalar("w.Magnitude()", lambda: w.magnitude(), lambda: o.magnitude())
        err += k.scalar("w.QuadBladeNormSquared()", lambda: w.quad_blade_norm_squared(),
                        lambda: o.quad_blade_norm_squared())
        err += k.guard("Pfaffian (scaled by (‖C‖/√n)^(n/2))", lambda: _scaled_invariant_error(
            w.pfaffian(), o.pfaffian(), int(np.sign(c.orientation)), 0.5 * w.dimensions * _log_unit_scale(w)))
        err += k.guard("Determinant (scaled by (‖C‖/√n)^n)", lambda: _scaled_invariant_error(
            w.determinant(), o.determinant(), 1, w.dimensions * _log_unit_scale(w)))
        return err

    # -- 2. Invariants -------------------------------------------------------------------------------------------------

    def run_invariant_benchmark(self) -> None:
        self._run_section("Bivector Invariants & Distances vs Witt (relative deviations)",
                          lambda i: self._invariant_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._invariant_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _invariant_errors(self, space, c, inputs: BivectorInputs) -> float:
        k = self.checks
        w, o = inputs.a, _transport(space, c, inputs.a)
        b, ob = inputs.b, _transport(space, c, inputs.b)
        sc, osc = inputs.scaled, _transport(space, c, inputs.scaled)
        foreign = inputs.foreign
        err = 0.0
        err += k.scalar("w.InnerProduct(b)", lambda: w.inner_product(b), lambda: o.inner_product(ob))
        err += k.scalar("w.InnerProduct(sc)", lambda: w.inner_product(sc), lambda: o.inner_product(osc))
        for name in ("metric_distance_to", "euclidean_distance_to", "get_distance_to", "killing_form"):
            err += k.scalar(f"w.{name}(b)", lambda name=name: getattr(w, name)(b),
                            lambda name=name: getattr(o, name)(ob))
        err += k.throw_agreement("w.EuclideanDistanceTo(foreign)", lambda: w.euclidean_distance_to(foreign),
                                 lambda: o.euclidean_distance_to(foreign))
        return err

    # -- 3. Lie algebra -------------------------------------------------------------------------------------------------

    def run_algebra_benchmark(self) -> None:
        self._run_section("Bivector Generator, 2-Form & Lie Algebra vs Witt (coefficient deviations)",
                          lambda i: self._algebra_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._algebra_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _algebra_errors(self, space, c, inputs: BivectorInputs) -> float:
        k = self.checks
        w, o = inputs.a, _transport(space, c, inputs.a)
        b, ob = inputs.b, _transport(space, c, inputs.b)
        err = 0.0
        err += k.matrix("w.GetIsometryGeneratorMatrix()", lambda: w.get_isometry_generator_matrix(),
                        lambda: o.get_isometry_generator_matrix(), c, congruence=True)
        err += k.matrix("w.Get2FormMatrix()", lambda: w.get_2form_matrix(), lambda: o.get_2form_matrix(), c,
                        congruence=True)
        for name in ("commutator", "adjoint_action", "bch_combinator"):
            err += self._bivector(f"w.{name}(b)", lambda name=name: getattr(w, name)(b),
                                  lambda name=name: getattr(o, name)(ob), c)
        # Skipped (no Python counterpart): the BchWorkspace overload, the buffer form of Commutator, null operands.
        return err

    # -- 4. Arithmetic --------------------------------------------------------------------------------------------------

    def run_arithmetic_benchmark(self) -> None:
        self._run_section("Bivector Arithmetic & Operators vs Witt (coefficient deviations)",
                          lambda i: self._arithmetic_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._arithmetic_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _arithmetic_errors(self, space, c, inputs: BivectorInputs) -> float:
        k = self.checks
        w, o = inputs.a, _transport(space, c, inputs.a)
        b, ob = inputs.b, _transport(space, c, inputs.b)
        s = inputs.scalar
        bv = self._bivector
        err = 0.0
        err += bv("x + y", lambda: w + b, lambda: o + ob, c)
        err += bv("x - y", lambda: w - b, lambda: o - ob, c)
        err += bv("x * s", lambda: w * s, lambda: o * s, c)
        err += bv("s * x", lambda: s * w, lambda: s * o, c)
        err += bv("x / s", lambda: w / s, lambda: o / s, c)
        err += bv("w.Normalize()", lambda: w.normalize(), lambda: o.normalize(), c)

        # In-place arithmetic on fresh copies
        for label, aw, ao in (("AddInPlace(b)", lambda x: x.add_in_place(b), lambda x: x.add_in_place(ob)),
                              ("SubtractInPlace(b)", lambda x: x.subtract_in_place(b),
                               lambda x: x.subtract_in_place(ob)),
                              ("ScaleInPlace(s)", lambda x: x.scale_in_place(s), lambda x: x.scale_in_place(s)),
                              ("NormalizeInPlace()", lambda x: x.normalize_in_place(),
                               lambda x: x.normalize_in_place())):
            def ref(aw=aw):
                x = _copy_witt(w)
                aw(x)
                return x

            def oth(ao=ao):
                x = _transport(space, c, w)
                ao(x)
                return x
            err += bv(f"w.{label}", ref, oth, c)

        err += k.throw_agreement("CopyWitt(w).ScaleInPlace(NaN)", lambda: _copy_witt(w).scale_in_place(float("nan")),
                                 lambda: _transport(space, c, w).scale_in_place(float("nan")))
        # Skipped (no Python counterpart): null-operand rejection of AddInPlace / SubtractInPlace.
        return err

    # -- 5. Transforms ---------------------------------------------------------------------------------------------------

    def run_transform_benchmark(self) -> None:
        self._run_section("Bivector Contractions, Projections, Reflections & Maps vs Witt",
                          lambda i: self._transform_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._transform_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _transform_errors(self, space, c, inputs: BivectorInputs) -> float:
        k = self.checks
        w, o = inputs.a, _transport(space, c, inputs.a)
        b, ob = inputs.b, _transport(space, c, inputs.b)
        v, ov = inputs.vector, c.from_witt(inputs.vector)
        nrm, onrm = inputs.normal, c.from_witt(inputs.normal)
        y, oy = inputs.support, c.from_witt(inputs.support)
        mp, omp = inputs.map, c.operator_from_witt(inputs.map)
        sub, osub = inputs.subspace, _transport_subspace(space, c, inputs.subspace)
        n = w.dimensions
        w_rotor = w.exp()
        o_rotor = o.exp()
        bv = self._bivector
        err = 0.0

        for name in ("apply_matrix", "left_contraction_with_vector", "right_contraction_with_vector",
                     "project_vector", "rejection_of_vector"):
            err += k.vector(f"w.{name}(v)", lambda name=name: getattr(w, name)(v),
                            lambda name=name: getattr(o, name)(ov), c)
        err += k.vector("w.SolveSupport(y)", lambda: w.solve_support(y), lambda: o.solve_support(oy), c)

        err += bv("w.ReflectInHyperplane(nrm)", lambda: w.reflect_in_hyperplane(nrm),
                  lambda: o.reflect_in_hyperplane(onrm), c)
        err += bv("w.ReflectInSubspace(sub)", lambda: w.reflect_in_subspace(sub), lambda: o.reflect_in_subspace(osub), c)
        err += bv("w.MapUsing(map)", lambda: w.map_using(mp), lambda: o.map_using(omp), c)
        err += bv("b.MapUsing(wRotor)", lambda: b.map_using(w_rotor), lambda: ob.map_using(o_rotor), c)

        wrong = np.zeros(n + 1)
        err += k.throw_agreement("w.ApplyMatrix(wrongSize)", lambda: w.apply_matrix(wrong), lambda: o.apply_matrix(wrong))
        err += k.throw_agreement("w.ProjectVector(wrongSize)", lambda: w.project_vector(wrong),
                                 lambda: o.project_vector(wrong))
        err += k.throw_agreement("w.SolveSupport(wrongSize)", lambda: w.solve_support(wrong),
                                 lambda: o.solve_support(wrong))
        err += k.throw_agreement("w.ReflectInHyperplane(wrongSize)", lambda: w.reflect_in_hyperplane(wrong),
                                 lambda: o.reflect_in_hyperplane(wrong))
        # Skipped (no Python counterpart): buffer / span / workspace forms and aliased-buffer rejection.
        return err

    # -- 6. Exponentials ------------------------------------------------------------------------------------------------

    def run_exponential_benchmark(self) -> None:
        self._run_section("Bivector Exponential Actions & Rotors vs Witt",
                          lambda i: self._exponential_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._exponential_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _exponential_errors(self, space, c, inputs: BivectorInputs) -> float:
        k = self.checks
        w, o = inputs.a, _transport(space, c, inputs.a)
        v, ov = inputs.vector, c.from_witt(inputs.vector)
        t = inputs.exponent
        m = inputs.krylov_dimension
        err = 0.0
        err += k.vector("TaylorApply(w, t, v)", lambda: w.apply_exponential(t, v), lambda: o.apply_exponential(t, ov), c)
        err += k.vector("TaylorApply(w, 0, v)", lambda: w.apply_exponential(0.0, v),
                        lambda: o.apply_exponential(0.0, ov), c)
        err += k.vector("ViaTaylor(w, v)", lambda: w.apply_exponential_via_taylor(v),
                        lambda: o.apply_exponential_via_taylor(ov), c)
        err += k.vector("KrylovApply(w, t, v, m)", lambda: w.apply_exponential_via_krylov(v, t, m),
                        lambda: o.apply_exponential_via_krylov(ov, t, m), c)

        err += k.matrix("w.ExpAsMatrix()", lambda: w.exp_as_matrix(), lambda: o.exp_as_matrix(), c, congruence=True)
        err += k.matrix("w.Exp().GetSimilarityMatrix()", lambda: w.exp().get_similarity_matrix(),
                        lambda: o.exp().get_similarity_matrix(), c, congruence=True)
        err += k.matrix("w.GetCayleyTransformRotor()", lambda: w.get_cayley_transform_rotor(),
                        lambda: o.get_cayley_transform_rotor(), c, congruence=True)

        nan = float("nan")
        err += k.throw_agreement("w.ApplyExponential(NaN, v)", lambda: w.apply_exponential(nan, v),
                                 lambda: o.apply_exponential(nan, ov))
        err += k.throw_agreement("w.ApplyExponentialViaKrylov(v, NaN, m)",
                                 lambda: w.apply_exponential_via_krylov(v, nan, m),
                                 lambda: o.apply_exponential_via_krylov(ov, nan, m))
        err += k.throw_agreement("w.ApplyExponentialViaKrylov(v, t, 0)", lambda: w.apply_exponential_via_krylov(v, t, 0),
                                 lambda: o.apply_exponential_via_krylov(ov, t, 0))
        # Skipped (no Python counterpart): aliased ApplyExponential and the too-small KrylovWorkspace row.
        return err

    # -- 7. Interpolation -----------------------------------------------------------------------------------------------

    def run_interpolation_benchmark(self) -> None:
        self._run_section("Bivector Interpolation (Slerp) vs Witt (coefficient deviations)",
                          lambda i: self._interpolation_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._interpolation_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _interpolation_errors(self, space, c, inputs: BivectorInputs) -> float:
        k = self.checks
        w = inputs.a * 0.05
        b = inputs.b * 0.05
        o = _transport(space, c, w)
        ob = _transport(space, c, b)
        t = inputs.interpolation
        err = 0.0
        for label, tt in (("t", t), ("0", 0.0), ("1", 1.0), ("-0.5", -0.5), ("1.5", 1.5)):
            err += self._bivector(f"w.Slerp(b, {label})", lambda tt=tt: w.slerp(b, tt), lambda tt=tt: o.slerp(ob, tt), c)
        err += k.throw_agreement("w.Slerp(b, NaN)", lambda: w.slerp(b, float("nan")),
                                 lambda: o.slerp(ob, float("nan")))
        # Skipped (no Python counterpart): the BchWorkspace overload.
        return err

    # -- 8. Blades ---------------------------------------------------------------------------------------------------------

    def run_blade_benchmark(self) -> None:
        self._run_section("Bivector Blade Decompositions vs Witt (blade reconstructions)",
                          lambda i: self._blade_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._blade_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _blade_errors(self, space, c, inputs: BivectorInputs) -> float:
        k = self.checks
        w = inputs.a
        o = _transport(space, c, w)
        err = 0.0
        for name in ("decompose_to_blades", "get_invariant_subspaces", "get_commuting_subspaces",
                     "get_canonical_subspaces"):
            err += k.guard(f"o.{name}()", lambda name=name: _blade_reconstruction_error(
                o, list(getattr(o, name)()), c, w))
        blade_count = len(list(o.decompose_to_blades()))
        err += k.same("bladeCount == GetInvariantSubspaces().Count",
                      lambda: blade_count == len(list(o.get_invariant_subspaces())))
        err += k.same("bladeCount == GetCommutingSubspaces().Count",
                      lambda: blade_count == len(list(o.get_commuting_subspaces())))
        return err

    # -- shared driver, inputs --------------------------------------------------------------------------------------------

    def _bivector(self, check: str, ref: Callable, other: Callable, c: CoordinateFrame) -> float:
        """C# ``BivectorError``: coefficient matrices compared in Witt coordinates."""
        return self.checks._pair(check, ref, other, lambda e, a: relative_deviation(
            c.operator_to_witt(a.coefficients_matrix), e.coefficients_matrix))

    def _run_section(self, title: str, canonical: Callable, sylvester: Callable) -> None:
        names = ("Canonical", "Sylvester")
        statistics = PerSpaceStatistics(names)
        worst: dict[str, dict[str, float]] = {name: {} for name in names}
        for trial in range(self.trials):
            try:
                inputs = self._draw_inputs(trial % 4)
            except Exception:  # noqa: BLE001
                statistics.add_all(10.0)
                continue
            for name, errors in (("Canonical", canonical), ("Sylvester", sylvester)):
                statistics[name].add(self.checks.run_representation(errors, inputs, worst[name],
                                                                    self.display_tolerance))
        self.print_results(title, statistics)
        print_flagged_checks(self.out, worst, self.display_tolerance)

    def _draw_inputs(self, kind: int) -> BivectorInputs:
        n = self.dimensions
        r = self._random
        if kind == 1:
            a = self._simple_blade(self._random_scale())
            b = self._simple_blade(self._random_scale())
        elif kind == 2:
            a = self.witt_space.bivector_from_coefficients_matrix(np.zeros((n, n)))
            b = self._random_bivector(1.0)
        elif kind == 3:
            a = self._random_bivector(0.05)
            b = self._random_bivector(0.05)
        else:
            a = self._random_bivector(1.0)
            b = self._random_bivector(1.0)
        scaled = a * 0.25
        vector = r.real_vector(n)
        normal = r.real_vector(n)
        support = r.real_vector(n)
        mp = r.real_matrix(n, n)
        subspace = self._random_subspace()
        scalar = self._random_scale()
        interpolation = r.next_double()
        exponent = 2.0 * r.next_double() - 1.0
        krylov = 1 + r.next(n)
        return BivectorInputs(a, b, scaled, self.foreign_bivector, vector, normal, support, mp, subspace, scalar,
                              interpolation, exponent, krylov)

    def _random_bivector(self, scale: float):
        n = self.dimensions
        c = np.zeros((n, n))
        for j in range(1, n):
            for i in range(j):
                value = scale * (2.0 * self._random.next_double() - 1.0)
                c[i, j] = value
                c[j, i] = -value
        return self.witt_space.bivector_from_coefficients_matrix(c)

    def _simple_blade(self, scale: float):
        q = self._random.orthogonal_matrix(self.dimensions, 2)
        c = np.outer(q[:, 0], q[:, 1]) - np.outer(q[:, 1], q[:, 0])
        return self.witt_space.bivector_from_coefficients_matrix(scale * c)

    def _random_subspace(self):
        k = self._random.next(self.dimensions + 1)
        if k == 0:
            return self.witt_space.scalar(self._random_scale())
        basis = self._random.orthogonal_matrix(self.dimensions, k)
        return self.witt_space.subspace(basis, self._random_scale(), True)

    def _random_scale(self) -> float:
        sign = -1.0 if self._random.next(2) == 0 else 1.0
        return sign * (0.5 + 1.5 * self._random.next_double())


def _threw(fn: Callable) -> bool:
    try:
        fn()
        return False
    except Exception:  # noqa: BLE001
        return True
