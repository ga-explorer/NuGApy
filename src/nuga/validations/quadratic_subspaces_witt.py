"""Port of ``Validations/Subspaces/QuadraticSubspacesWittAccuracyEvaluator.cs``.

Cross-representation accuracy evaluator for subspaces (blades) in Witt layout. ``WittSubspace`` of
``WittQuadraticSpace(p, q)`` is the reference; ``CanonicalSubspace`` and ``SylvesterSubspace`` carry the same blades in
other coordinates. A blade is transported by mapping its orthonormal basis ``Q`` through the frame (``Hᵀ·Q`` for
Canonical, ``Q`` for Sylvester) and keeping its weight. Because the frame is orthogonal, Euclidean and metric invariants
agree exactly and are compared directly; geometric results are compared in Witt coordinates through Plücker
coordinates. Hodge-type results carry the pseudoscalar orientation ``det(H)``; join/meet-type results and reciprocal
subspaces are compared up to orientation; index-defined results are compared bit for bit on the same numbers.

Porting notes:

* The C# file defines its error helpers twice (the original versions and an appended block of ``Guard``-based
  replacements keyed by ``CallerArgumentExpression``). The port uses the replacements, with explicit labels, and runs
  each representation through ``RunRepresentation`` so that the worst value of every check is reported.
* Rows without a Python counterpart are skipped: ``ToVector2D/3D/4D``, ``ToVectorNd`` and the ``ToVGa*`` wrapper
  exports, and ``ToVectorCopyToArray1D`` (span copy).
* ``new Random(seed)`` for ``RandomizeBasis`` becomes ``numpy.random.default_rng(seed)``, used identically on both
  sides, so the bit-for-bit comparison keeps its meaning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..spaces.witt import WittQuadraticSpace
from ..subspaces.canonical import CanonicalSubspace
from ..subspaces.witt import WittSubspace
from .cross_rep_common import (
    IDENTITY_FRAME,
    CheckRecorder,
    CoordinateFrame,
    CrossRepresentationEvaluatorBase,
    PerSpaceStatistics,
    attempt,
    mismatch,
    print_flagged_checks,
    raw_subspace_bit_mismatches,
    sign_code,
    span_mismatch,
)
from .oracle_common import get, rng
from .statistics import DataStatistics


def get_spaces(min_dim: int, max_dim: int) -> list[tuple[str, WittQuadraticSpace]]:
    configs: list[tuple[str, WittQuadraticSpace]] = []
    for n in range(max(2, min_dim), max_dim + 1):
        configs.append(("Euclidean", WittQuadraticSpace.euclidean(n)))
    for n in range(max(2, min_dim), max_dim + 1):
        configs.append((f"AntiEuclidean Witt(0,{n})", WittQuadraticSpace.witt(0, n)))
    for n in range(max(2, min_dim), max_dim + 1):
        configs.append(("Minkowski", WittQuadraticSpace.minkowski(n)))
    for n in range(max(3, min_dim), max_dim + 1):
        configs.append((f"Lorentzian Witt(1,{n - 1})", WittQuadraticSpace.witt(1, n - 1)))
    for n in range(max(2, min_dim), max_dim + 1):
        if n % 2 == 0:
            configs.append((f"Split Witt({n // 2},{n // 2})", WittQuadraticSpace.witt(n // 2, n // 2)))
    for n in range(max(5, min_dim), max_dim + 1):
        configs.append((f"Witt({n - 2},2)", WittQuadraticSpace.witt(n - 2, 2)))
        configs.append((f"Witt(2,{n - 2})", WittQuadraticSpace.witt(2, n - 2)))
    for n in range(max(7, min_dim), max_dim + 1):
        configs.append((f"Witt({n - 3},3)", WittQuadraticSpace.witt(n - 3, 3)))
    return configs


@dataclass(frozen=True)
class SubspaceInputs:
    """Random inputs drawn once per trial, in Witt coordinates. Grades cycle through 0..n."""

    a: WittSubspace
    b: WittSubspace
    reversed: WittSubspace
    scaled: WittSubspace
    factor: WittSubspace
    isotropic: WittSubspace
    hyperplane: WittSubspace
    ambient: np.ndarray
    normal: np.ndarray
    local: np.ndarray
    in_span: np.ndarray
    map: np.ndarray
    columns: np.ndarray
    weight: float
    interpolation: float
    index: int
    seed: int


def _transport(space, c: CoordinateFrame, source):
    """A Witt blade in another representation: the basis through the frame, the weight unchanged."""
    if source.subspace_dimensions == 0:
        return space.scalar(float(source.weight))
    return space.subspace(c.columns_from_witt(source.get_basis_matrix()), float(source.weight), True)


def _dual_blade(space, data):
    weight, basis = data
    basis = np.asarray(basis, dtype=float)
    if basis.ndim < 2 or basis.shape[1] == 0:
        return space.scalar(float(weight))
    return space.subspace(basis, float(weight), True)


def _coordinate_selector(n: int, k: int, zero_first: bool) -> np.ndarray:
    m = np.zeros((n, n))
    for i in range(n):
        zeroed = i < k if zero_first else i >= n - k
        m[i, i] = 0.0 if zeroed else 1.0
    return m


def _cga_map_reference(s):
    space = s.base_space
    if get(space, "is_euclidean"):
        return s
    if not get(space, "is_minkowski"):
        raise RuntimeError("not Minkowski")
    n = s.space_dimensions
    m = np.eye(n)
    m[n - 2, n - 2] = 1.25
    m[n - 2, n - 1] = -0.75
    m[n - 1, n - 2] = 0.75
    m[n - 1, n - 1] = -1.25
    return s.map_using(m)


def _cga_eo_reference(s) -> float:
    if s.subspace_dimensions != 1:
        raise RuntimeError("not a vector")
    if get(s.base_space, "is_euclidean"):
        return 0.0
    if not get(s.base_space, "is_minkowski"):
        raise RuntimeError("not Minkowski")
    n = s.space_dimensions
    b = s.get_basis_matrix()
    return float(s.weight) * (b[n - 1, 0] - b[n - 2, 0])


def _cga_ei_reference(s) -> float:
    if s.subspace_dimensions != 1:
        raise RuntimeError("not a vector")
    if get(s.base_space, "is_euclidean"):
        return 0.0
    if not get(s.base_space, "is_minkowski"):
        raise RuntimeError("not Minkowski")
    n = s.space_dimensions
    b = s.get_basis_matrix()
    return float(s.weight) * (b[n - 1, 0] + b[n - 2, 0]) / 2.0


def _require_minkowski(s) -> None:
    if not get(s.base_space, "is_minkowski"):
        raise RuntimeError("not Minkowski")


def _off_diagonal_gram_residual(space, basis) -> float:
    gram = np.asarray(space.get_metric_gram_matrix(basis), dtype=float)
    scale = max(1.0, float(np.linalg.norm(gram)))
    off = gram - np.diag(np.diag(gram))
    return float(np.linalg.norm(off)) / scale


def _list_bits(x: list, y: list, each: Callable) -> float:
    if len(x) != len(y):
        return 1.0 + max(len(x), len(y))
    return float(sum(each(a, b) for a, b in zip(x, y)))


# Operator forms (C# SubspaceOperators<T>): Python dispatches on the runtime type, so one table serves every class.
_OPERATORS: dict[str, Callable] = {
    "+x": lambda x: +x,
    "-x": lambda x: -x,
    "x + y": lambda x, y: x + y,
    "x - y": lambda x, y: x - y,
    "x + s": lambda x, s: x + s,
    "s + x": lambda s, x: s + x,
    "x - s": lambda x, s: x - s,
    "s - x": lambda s, x: s - x,
    "x + v": lambda x, v: x + v,
    "v + x": lambda v, x: v + x,
    "x - v": lambda x, v: x - v,
    "v - x": lambda v, x: v - x,
    "s * x": lambda s, x: s * x,
    "x * s": lambda x, s: x * s,
    "x / s": lambda x, s: x / s,
}


class QuadraticSubspacesWittAccuracyEvaluator(CrossRepresentationEvaluatorBase):

    @property
    def compared_names(self) -> list[str]:      # B12
        return ["Canonical", "Sylvester"]
    """WittSubspace (reference) vs CanonicalSubspace / SylvesterSubspace."""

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

    @classmethod
    def from_signature(cls, positive: int, negative: int, trials: int = 1000, seed: int = 42):
        return cls(WittQuadraticSpace.witt(positive, negative), f"Witt({positive},{negative})", trials, seed)

    @classmethod
    def from_dimensions(cls, dimensions: int, trials: int = 1000, seed: int = 42):
        return cls.from_signature((dimensions + 1) // 2, dimensions // 2, trials, seed)

    @staticmethod
    def run_full_benchmarks(trials: int = 1000, seed: int = 42, min_dimensions: int = 2, max_dimensions: int = 12,
                            dimensions_list=None) -> list["QuadraticSubspacesWittAccuracyEvaluator"]:
        evaluators = []
        ranges = [(n, n) for n in dimensions_list] if dimensions_list else [(min_dimensions, max_dimensions)]
        for lo, hi in ranges:
            for name, space in get_spaces(lo, hi):
                e = QuadraticSubspacesWittAccuracyEvaluator(space, name, trials, seed)
                e.run_full_benchmark()
                evaluators.append(e)
        return evaluators

    # -----------------------------------------------------------------------------------------------------------------

    def run_full_benchmark(self) -> None:
        w = self.witt_space
        self.out(f"--- Accuracy Benchmark: Witt Subspace Cross-Representation [{self.space_name}] "
                 f"(dim={self.dimensions}, signature ({w.positive_dimensions}, {w.negative_dimensions}, 0)) "
                 f"over {self.trials} trials ---")
        self.out("    WittSubspace (reference) vs CanonicalSubspace / SylvesterSubspace")
        self.out("")
        self.run_witt_layout_benchmark()
        self.run_data_benchmark()
        self.run_predicate_benchmark()
        self.run_invariant_benchmark()
        self.run_product_benchmark()
        self.run_arithmetic_benchmark()
        self.run_transform_benchmark()
        self.run_coordinate_benchmark()
        self.run_interpolation_benchmark()
        self.run_index_benchmark()
        self.run_representation_benchmark()

    # -- 0. Witt factories and clones ---------------------------------------------------------------------------------

    def run_witt_layout_benchmark(self) -> None:
        test_name = "Witt Factories & Clones (bit mismatches)"
        statistics = DataStatistics()
        for trial in range(self.trials):
            try:
                inputs = self._draw_inputs(trial % (self.dimensions + 1))
                numbers = inputs.a.get_basis_matrix()
                weight = float(inputs.a.weight)
                err = 0.0
                if numbers.shape[1] > 0:
                    expected = self.witt_space.subspace(numbers, weight, True)
                    err += raw_subspace_bit_mismatches(
                        WittSubspace.from_column_vectors(self.witt_space, numbers, weight, True), expected)
                    err += raw_subspace_bit_mismatches(
                        WittSubspace.from_vectors(self.witt_space, list(numbers.T), weight, True), expected)
                err += raw_subspace_bit_mismatches(inputs.a.clone(), inputs.a)
                err += raw_subspace_bit_mismatches(inputs.a.with_weight(weight), inputs.a)
                statistics.add(err)
            except Exception:  # noqa: BLE001
                statistics.add(10.0)
        self.out(f"\n[{self.space_name}] Dimension: {self.dimensions}, [{test_name}]")
        self.print_reference_line("Witt ref", statistics, test_name)

    # -- 1. Metric data and flags -------------------------------------------------------------------------------------

    def run_data_benchmark(self) -> None:
        self._run_section("Subspace Metric Data & Flags vs Witt (deviations + mismatches)",
                          lambda i: self._data_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._data_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _data_errors(self, space, c, inputs: SubspaceInputs) -> float:
        k = self.checks
        w = inputs.a
        o = _transport(space, c, w)
        err = 0.0
        same = lambda label, f: k.guard(label, lambda: mismatch(f()))  # noqa: E731

        err += same("BaseSpace.Dimensions", lambda: o.base_space.dimensions == w.base_space.dimensions)
        err += same("BaseGrassmannSpace.Dimensions",
                    lambda: o.base_grassmann_space.dimensions == w.base_grassmann_space.dimensions)
        err += same("BaseGrassmannSubspace.Weight",
                    lambda: o.base_grassmann_subspace.weight == w.base_grassmann_subspace.weight)
        err += same("Weight", lambda: o.weight == w.weight)
        err += same("AbsWeight", lambda: o.abs_weight == w.abs_weight)
        err += same("SpaceDimensions", lambda: o.space_dimensions == w.space_dimensions)
        err += same("SubspaceDimensions", lambda: o.subspace_dimensions == w.subspace_dimensions)
        err += same("DualSubspaceDimensions", lambda: o.dual_subspace_dimensions == w.dual_subspace_dimensions)
        err += same("Grade", lambda: o.grade == w.grade)
        err += same("Count", lambda: len(o) == len(w))
        for t in ("zero", "geometric", "equivalence", "rank"):
            err += same(f"Tolerances.{t}", lambda t=t: getattr(o.tolerances, t) == getattr(w.tolerances, t))

        err += same("IsValid()", lambda: o.is_valid() == w.is_valid())
        err += same("IsValid(1e-6)", lambda: o.is_valid(1e-6) == w.is_valid(1e-6))
        err += same("IsZero()", lambda: o.is_zero() == w.is_zero())
        err += same("IsNearZero()", lambda: o.is_near_zero() == w.is_near_zero())
        err += same("IsNearZero(1e-9)", lambda: o.is_near_zero(1e-9) == w.is_near_zero(1e-9))
        err += same("IsNearUnitWeight()", lambda: o.is_near_unit_weight() == w.is_near_unit_weight())
        err += same("IsScalar()", lambda: o.is_scalar() == w.is_scalar())
        err += same("IsVector()", lambda: o.is_vector() == w.is_vector())
        err += same("IsBivector()", lambda: o.is_bivector() == w.is_bivector())
        err += same("IsTrivector()", lambda: o.is_trivector() == w.is_trivector())
        err += same("IsOfGrade(index)", lambda: o.is_of_grade(inputs.index) == w.is_of_grade(inputs.index))

        err += k.plain("WeightedMetricGramMatrix", lambda: w.weighted_metric_gram_matrix,
                       lambda: o.weighted_metric_gram_matrix)
        err += same("MetricGramRank", lambda: o.metric_gram_rank == w.metric_gram_rank)
        err += same("MetricGramMatrixDeterminant.Sign",
                    lambda: sign_code(o.metric_gram_matrix_determinant[0])
                    == sign_code(w.metric_gram_matrix_determinant[0]))
        err += k.scalar("MetricGramMatrixDeterminant.LogOfAbs", lambda: w.metric_gram_matrix_determinant[1],
                        lambda: o.metric_gram_matrix_determinant[1])
        err += k.scalar("MetricVolume", lambda: get(w, "metric_volume"), lambda: get(o, "metric_volume"))
        return err

    # -- 2. Predicates -------------------------------------------------------------------------------------------------

    def run_predicate_benchmark(self) -> None:
        self._run_section("Subspace Predicates vs Witt (disagreements)",
                          lambda i: self._predicate_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._predicate_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _predicate_errors(self, space, c, inputs: SubspaceInputs) -> float:
        k = self.checks
        t = lambda x: _transport(space, c, x)  # noqa: E731
        w, o = inputs.a, t(inputs.a)
        b, ob = inputs.b, t(inputs.b)
        rev, orev = inputs.reversed, t(inputs.reversed)
        sc, osc = inputs.scaled, t(inputs.scaled)
        f, of = inputs.factor, t(inputs.factor)
        iso, oiso = inputs.isotropic, t(inputs.isotropic)
        v, ov = inputs.in_span, c.from_witt(inputs.in_span)
        u, ou = inputs.ambient, c.from_witt(inputs.ambient)
        d = k.decision
        err = 0.0
        err += d("w.IsSameSpan(b)", lambda: w.is_same_span(b), lambda: o.is_same_span(ob))
        err += d("w.IsSameSpan(sc)", lambda: w.is_same_span(sc), lambda: o.is_same_span(osc))
        err += d("w.IsSameOrientedSpan(rev)", lambda: w.is_same_oriented_span(rev), lambda: o.is_same_oriented_span(orev))
        err += d("w.IsSameOrientedSpan(sc)", lambda: w.is_same_oriented_span(sc), lambda: o.is_same_oriented_span(osc))
        err += d("w.IsSameSubspace(sc)", lambda: w.is_same_subspace(sc), lambda: o.is_same_subspace(osc))
        err += d("w.IsSameSubspace(rev)", lambda: w.is_same_subspace(rev), lambda: o.is_same_subspace(orev))
        err += d("w.IsNegativeSubspace(rev)", lambda: w.is_negative_subspace(rev), lambda: o.is_negative_subspace(orev))
        err += d("w.IsNegativeSubspace(sc)", lambda: w.is_negative_subspace(sc), lambda: o.is_negative_subspace(osc))
        err += d("w.IsSameUnorientedSubspace(rev)", lambda: w.is_same_unoriented_subspace(rev),
                 lambda: o.is_same_unoriented_subspace(orev))
        err += d("w.IsSameUnorientedSubspace(b)", lambda: w.is_same_unoriented_subspace(b),
                 lambda: o.is_same_unoriented_subspace(ob))
        err += d("w.IsOrthogonalTo(b)", lambda: w.is_orthogonal_to(b), lambda: o.is_orthogonal_to(ob))
        err += d("w.IsIsoclinicTo(b)", lambda: w.is_isoclinic_to(b), lambda: o.is_isoclinic_to(ob))
        err += d("w.Contains(f)", lambda: w.contains(f), lambda: o.contains(of))
        err += d("w.Contains(b)", lambda: w.contains(b), lambda: o.contains(ob))
        err += d("w.IsNull()", lambda: w.is_null(), lambda: o.is_null())
        err += d("iso.IsNull()", lambda: iso.is_null(), lambda: oiso.is_null())
        err += d("w.ContainsVector(inSpan)", lambda: w.contains_vector(v), lambda: o.contains_vector(ov))
        err += d("w.ContainsVector(ambient)", lambda: w.contains_vector(u), lambda: o.contains_vector(ou))
        err += k.scalar("w.GetRelativeScale(b)", lambda: w.get_relative_scale(b), lambda: o.get_relative_scale(ob))
        err += k.scalar("w.GetRelativeScale(rev)", lambda: w.get_relative_scale(rev),
                        lambda: o.get_relative_scale(orev))
        return err

    # -- 3. Invariants --------------------------------------------------------------------------------------------------

    def run_invariant_benchmark(self) -> None:
        self._run_section("Subspace Invariants, Distances & Angles vs Witt (relative deviations)",
                          lambda i: self._invariant_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._invariant_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _invariant_errors(self, space, c, inputs: SubspaceInputs) -> float:
        k = self.checks
        t = lambda x: _transport(space, c, x)  # noqa: E731
        w, o = inputs.a, t(inputs.a)
        b, ob = inputs.b, t(inputs.b)
        sc, osc = inputs.scaled, t(inputs.scaled)
        s = k.scalar
        err = 0.0
        for name in ("magnitude", "magnitude_squared", "squared", "hermitian_norm", "hermitian_norm_squared",
                     "metric_volume"):
            err += s(f"w.{name}()", lambda name=name: get(w, name), lambda name=name: get(o, name))
        err += s("w.PseudoscalarScalingFactor()", lambda: w.pseudoscalar_scaling_factor(),
                 lambda: c.orientation * o.pseudoscalar_scaling_factor())
        err += s("SignCode(w.PseudoscalarOrientation())", lambda: float(sign_code(w.pseudoscalar_orientation())),
                 lambda: c.orientation * sign_code(o.pseudoscalar_orientation()))
        for name in ("inner_product", "get_volume_contraction_factor", "get_effective_volume_contraction_factor",
                     "get_volume_overlap", "get_blade_distance", "get_chordal_distance", "get_gap_distance",
                     "get_geodesic_distance"):
            err += s(f"w.{name}(b)", lambda name=name: getattr(w, name)(b), lambda name=name: getattr(o, name)(ob))
        err += k.array("w.GetPrincipalAngles(b)", lambda: np.asarray(list(w.get_principal_angles(b)), dtype=float),
                       lambda: np.asarray(list(o.get_principal_angles(ob)), dtype=float))
        err += s("w.GetFrechetVariance([b, sc])", lambda: w.get_frechet_variance([b, sc]),
                 lambda: o.get_frechet_variance([ob, osc]))
        return err

    # -- 4. Products, contractions, duals -------------------------------------------------------------------------------

    def run_product_benchmark(self) -> None:
        self._run_section("Subspace Products, Contractions & Duals vs Witt (oriented blades)",
                          lambda i: self._product_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._product_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _product_errors(self, space, c, inputs: SubspaceInputs) -> float:
        k = self.checks
        t = lambda x: _transport(space, c, x)  # noqa: E731
        w, o = inputs.a, t(inputs.a)
        b, ob = inputs.b, t(inputs.b)
        sc, osc = inputs.scaled, t(inputs.scaled)
        h, oh = inputs.hyperplane, t(inputs.hyperplane)
        v, ov = inputs.ambient, c.from_witt(inputs.ambient)
        s = inputs.weight
        d = c.orientation
        sub = k.subspace
        err = 0.0

        # Algebra without a pseudoscalar
        for name in ("ga_op", "direct_sum", "ga_sp", "ga_fdp", "symmetric_inner_product", "left_contraction",
                     "ga_lcp", "right_contraction", "ga_rcp"):
            err += sub(f"w.{name}(b)", lambda name=name: getattr(w, name)(b), lambda name=name: getattr(o, name)(ob), c)
        err += sub("w.DirectSum(b, sc)", lambda: w.direct_sum(b, sc), lambda: o.direct_sum(ob, osc), c)
        err += sub("w.VectorLeftContraction(v)", lambda: w.vector_left_contraction(v),
                   lambda: o.vector_left_contraction(ov), c)
        err += sub("w.VectorRightContraction(v)", lambda: w.vector_right_contraction(v),
                   lambda: o.vector_right_contraction(ov), c)
        for name in ("ga_reverse", "ga_grade_involution", "ga_clifford_conjugate", "ga_hermitian_conjugate",
                     "ga_inverse", "ga_hermitian_inverse"):
            err += sub(f"w.{name}(s)", lambda name=name: getattr(w, name)(s), lambda name=name: getattr(o, name)(s), c)
        err += k.scalar("w.GaExp().Scalar", lambda: w.ga_exp()[0], lambda: o.ga_exp()[0])
        err += sub("w.GaExp().Blade", lambda: w.ga_exp()[1], lambda: o.ga_exp()[1], c)

        # Single duals: the pseudoscalar factor det(H)
        for name in ("ga_undual", "ga_dual", "hodge_dual", "hodge_undual", "complement"):
            err += sub(f"w.{name}()", lambda name=name: getattr(w, name)(), lambda name=name: getattr(o, name)(),
                       c, d)
        err += sub("DualBlade(w.GetHodgeDualData())", lambda: _dual_blade(self.witt_space, w.get_hodge_dual_data()),
                   lambda: _dual_blade(space, o.get_hodge_dual_data()), c, d)
        err += k.vector("h.GetEuclideanOrientedHyperplaneNormal", lambda: h.get_euclidean_oriented_hyperplane_normal(),
                        lambda: oh.get_euclidean_oriented_hyperplane_normal(), c, d)

        # Join/meet family and reciprocal subspace: span and magnitude only
        for name in ("join", "union", "meet", "intersection", "symmetric_difference"):
            err += sub(f"w.{name}(b)", lambda name=name: getattr(w, name)(b), lambda name=name: getattr(o, name)(ob),
                       c, unoriented=True)
        err += sub("w.GetReciprocalSubspace", lambda: w.get_reciprocal_subspace(),
                   lambda: o.get_reciprocal_subspace(), c, unoriented=True)

        err += k.decision("sc.Negative().IsNegativeSubspace(sc)", lambda: sc.negative().is_negative_subspace(sc),
                          lambda: osc.negative().is_negative_subspace(osc))
        return err

    # -- 5. Arithmetic --------------------------------------------------------------------------------------------------

    def run_arithmetic_benchmark(self) -> None:
        self._run_section("Subspace Arithmetic & Operators vs Witt (oriented blades)",
                          lambda i: self._arithmetic_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._arithmetic_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _arithmetic_errors(self, space, c, inputs: SubspaceInputs) -> float:
        k = self.checks
        t = lambda x: _transport(space, c, x)  # noqa: E731
        w, o = inputs.a, t(inputs.a)
        b, ob = inputs.b, t(inputs.b)
        v, ov = inputs.ambient, c.from_witt(inputs.ambient)
        s = inputs.weight
        sub = k.subspace
        ops = _OPERATORS
        err = 0.0

        err += sub("+x", lambda: ops["+x"](w), lambda: ops["+x"](o), c)
        err += sub("-x", lambda: ops["-x"](w), lambda: ops["-x"](o), c)
        err += sub("x + y", lambda: ops["x + y"](w, b), lambda: ops["x + y"](o, ob), c)
        err += sub("x - y", lambda: ops["x - y"](w, b), lambda: ops["x - y"](o, ob), c)
        err += sub("x + s", lambda: ops["x + s"](w, s), lambda: ops["x + s"](o, s), c)
        err += sub("s + x", lambda: ops["s + x"](s, w), lambda: ops["s + x"](s, o), c)
        err += sub("x - s", lambda: ops["x - s"](w, s), lambda: ops["x - s"](o, s), c)
        err += sub("s - x", lambda: ops["s - x"](s, w), lambda: ops["s - x"](s, o), c)
        err += sub("x + v", lambda: ops["x + v"](w, v), lambda: ops["x + v"](o, ov), c)
        err += sub("v + x", lambda: ops["v + x"](v, w), lambda: ops["v + x"](ov, o), c)
        err += sub("x - v", lambda: ops["x - v"](w, v), lambda: ops["x - v"](o, ov), c)
        err += sub("v - x", lambda: ops["v - x"](v, w), lambda: ops["v - x"](ov, o), c)
        err += sub("s * x", lambda: ops["s * x"](s, w), lambda: ops["s * x"](s, o), c)
        err += sub("x * s", lambda: ops["x * s"](w, s), lambda: ops["x * s"](o, s), c)
        err += sub("x / s", lambda: ops["x / s"](w, s), lambda: ops["x / s"](o, s), c)

        err += sub("w.Negative()", lambda: w.negative(), lambda: o.negative(), c)
        for name in ("times", "divide", "with_weight", "with_scaled_weight"):
            err += sub(f"w.{name}(s)", lambda name=name: getattr(w, name)(s), lambda name=name: getattr(o, name)(s), c)
        for name in ("clone", "divide_by_magnitude", "divide_by_magnitude_squared"):
            err += sub(f"w.{name}()", lambda name=name: getattr(w, name)(), lambda name=name: getattr(o, name)(), c)
        err += sub("w.AddSubspace(b)", lambda: w.add_subspace(b), lambda: o.add_subspace(ob), c)
        err += sub("w.SubtractSubspace(b)", lambda: w.subtract_subspace(b), lambda: o.subtract_subspace(ob), c)
        err += sub("w.AddScalarSubspace(s)", lambda: w.add_scalar_subspace(s), lambda: o.add_scalar_subspace(s), c)
        err += sub("w.SubtractScalarSubspace(s)", lambda: w.subtract_scalar_subspace(s),
                   lambda: o.subtract_scalar_subspace(s), c)
        err += sub("w.AddVectorSubspace(v)", lambda: w.add_vector_subspace(v), lambda: o.add_vector_subspace(ov), c)
        err += sub("w.SubtractVectorSubspace(v)", lambda: w.subtract_vector_subspace(v),
                   lambda: o.subtract_vector_subspace(ov), c)

        # Invalid weights are rejected by both
        nan = float("nan")
        err += k.throw_agreement("w.WithWeight(NaN)", lambda: w.with_weight(nan), lambda: o.with_weight(nan))
        err += k.throw_agreement("w.AddScalarSubspace(NaN)", lambda: w.add_scalar_subspace(nan),
                                 lambda: o.add_scalar_subspace(nan))
        return err

    # -- 6. Projections, reflections, maps ------------------------------------------------------------------------------

    def run_transform_benchmark(self) -> None:
        self._run_section("Subspace Projections, Reflections & Maps vs Witt",
                          lambda i: self._transform_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._transform_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _transform_errors(self, space, c, inputs: SubspaceInputs) -> float:
        k = self.checks
        t = lambda x: _transport(space, c, x)  # noqa: E731
        w, o = inputs.a, t(inputs.a)
        b, ob = inputs.b, t(inputs.b)
        v, ov = inputs.ambient, c.from_witt(inputs.ambient)
        nrm, onrm = inputs.normal, c.from_witt(inputs.normal)
        x, ox = inputs.columns, c.columns_from_witt(inputs.columns)
        mp, omp = inputs.map, c.operator_from_witt(inputs.map)
        n = w.space_dimensions
        idx = inputs.index
        sub = k.subspace
        err = 0.0

        err += k.vector("w.ProjectVector(v)", lambda: w.project_vector(v), lambda: o.project_vector(ov), c)
        err += k.vector("w.RejectVector(v)", lambda: w.reject_vector(v), lambda: o.reject_vector(ov), c)
        err += k.matrix("w.ProjectColumnVectors(x)", lambda: w.project_column_vectors(x),
                        lambda: o.project_column_vectors(ox), c, congruence=False)
        err += k.matrix("w.GetProjectionMatrix()", lambda: w.get_projection_matrix(),
                        lambda: o.get_projection_matrix(), c, congruence=True)
        err += sub("w.ProjectSubspace(b)", lambda: w.project_subspace(b), lambda: o.project_subspace(ob), c)
        err += sub("w.RejectSubspace(b)", lambda: w.reject_subspace(b), lambda: o.reject_subspace(ob), c)

        err += k.vector("w.ReflectVector(v)", lambda: w.reflect_vector(v), lambda: o.reflect_vector(ov), c)
        err += k.matrix("w.ReflectColumnVectors(x)", lambda: w.reflect_column_vectors(x),
                        lambda: o.reflect_column_vectors(ox), c, congruence=False)
        err += k.matrix("w.GetReflectionMatrix()", lambda: w.get_reflection_matrix(),
                        lambda: o.get_reflection_matrix(), c, congruence=True)
        err += sub("w.ReflectSubspace(b)", lambda: w.reflect_subspace(b), lambda: o.reflect_subspace(ob), c)
        err += sub("w.ReflectInSubspace(b)", lambda: w.reflect_in_subspace(b), lambda: o.reflect_in_subspace(ob), c)
        err += sub("w.ReflectInHyperPlane(nrm)", lambda: w.reflect_in_hyper_plane(nrm),
                   lambda: o.reflect_in_hyper_plane(onrm), c)
        err += sub("w.ProjectOnHyperPlane(nrm)", lambda: w.project_on_hyper_plane(nrm),
                   lambda: o.project_on_hyper_plane(onrm), c)

        err += sub("w.OpnsReflectInOpnsSubspace(b)", lambda: w.opns_reflect_in_opns_subspace(b),
                   lambda: o.opns_reflect_in_opns_subspace(ob), c)
        err += sub("w.OpnsReflectInIpnsSubspace(b)", lambda: w.opns_reflect_in_ipns_subspace(b),
                   lambda: o.opns_reflect_in_ipns_subspace(ob), c, unoriented=True)
        err += sub("w.IpnsReflectInOpnsSubspace(b)", lambda: w.ipns_reflect_in_opns_subspace(b),
                   lambda: o.ipns_reflect_in_opns_subspace(ob), c, unoriented=True)
        err += sub("w.IpnsReflectInIpnsSubspace(b)", lambda: w.ipns_reflect_in_ipns_subspace(b),
                   lambda: o.ipns_reflect_in_ipns_subspace(ob), c, unoriented=True)

        err += sub("w.MapUsing(map)", lambda: w.map_using(mp), lambda: o.map_using(omp), c)
        err += sub("w.RotateUsing([])", lambda: w.rotate_using([]), lambda: o.rotate_using([]), c)

        # Coordinate selectors: compared with the matrix form on the same object
        err += sub("o.MapUsing(selector first) vs ZeroOutFirstRows",
                   lambda: o.map_using(_coordinate_selector(n, idx, True)), lambda: o.zero_out_first_rows(idx),
                   IDENTITY_FRAME)
        err += sub("o.MapUsing(selector last) vs ZeroOutLastRows",
                   lambda: o.map_using(_coordinate_selector(n, idx, False)), lambda: o.zero_out_last_rows(idx),
                   IDENTITY_FRAME)
        return err

    # -- 7. Coordinates, factorisation, decomposition, constrained solves -----------------------------------------------

    def run_coordinate_benchmark(self) -> None:
        self._run_section("Coordinates, Factorisation & Decomposition vs Witt",
                          lambda i: self._coordinate_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._coordinate_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _coordinate_errors(self, space, c, inputs: SubspaceInputs) -> float:
        """Local coordinates are the same numbers in every representation (no transport); the constrained solves are
        covariant under the orthogonal frame."""
        k = self.checks
        t = lambda x: _transport(space, c, x)  # noqa: E731
        w, o = inputs.a, t(inputs.a)
        b, ob = inputs.b, t(inputs.b)
        v, ov = inputs.ambient, c.from_witt(inputs.ambient)
        x, ox = inputs.columns, c.columns_from_witt(inputs.columns)
        sub = k.subspace
        err = 0.0

        err += k.plain("w.ToLocalCoordinates(v)", lambda: w.to_local_coordinates(v), lambda: o.to_local_coordinates(ov))
        err += k.vector("w.ToWorldCoordinates(local)", lambda: w.to_world_coordinates(inputs.local),
                        lambda: o.to_world_coordinates(inputs.local), c)
        err += k.matrix("w.GetReciprocalBasis()", lambda: w.get_reciprocal_basis(), lambda: o.get_reciprocal_basis(),
                        c, congruence=False)

        err += k.plain("w.GetMetricCrossMatrix(x)", lambda: w.get_metric_cross_matrix(x),
                       lambda: o.get_metric_cross_matrix(ox))
        err += k.plain("w.GetMetricCrossVector(v)", lambda: w.get_metric_cross_vector(v),
                       lambda: o.get_metric_cross_vector(ov))
        err += k.plain("w.GetCrossGramMatrix(b)", lambda: w.get_cross_gram_matrix(b), lambda: o.get_cross_gram_matrix(ob))

        err += sub("w.FactorOut(factor)", lambda: w.factor_out(inputs.factor),
                   lambda: o.factor_out(t(inputs.factor)), c)
        err += sub("w.FactorOutVector(inSpan)", lambda: w.factor_out_vector(inputs.in_span),
                   lambda: o.factor_out_vector(c.from_witt(inputs.in_span)), c)
        err += sub("w.FactorOutProjectionOfVector(v)", lambda: w.factor_out_projection_of_vector(v),
                   lambda: o.factor_out_projection_of_vector(ov), c)
        err += sub("w.InverseProjectionOfVector(v)", lambda: w.inverse_projection_of_vector(v),
                   lambda: o.inverse_projection_of_vector(ov), c)

        err += k.vector("w.Decompose(v, b).componentThis", lambda: w.decompose(v, b)[0],
                        lambda: o.decompose(ov, ob)[0], c)
        err += k.vector("w.Decompose(v, b).componentOther", lambda: w.decompose(v, b)[1],
                        lambda: o.decompose(ov, ob)[1], c)

        err += k.vector("w.SolveConstrainedLeastSquares(map, v)",
                        lambda: w.solve_constrained_least_squares(inputs.map, v),
                        lambda: o.solve_constrained_least_squares(c.operator_from_witt(inputs.map), ov), c)
        err += k.vector("w.SolveConstrainedTotalLeastSquares(map, v)",
                        lambda: w.solve_constrained_total_least_squares(inputs.map, v),
                        lambda: o.solve_constrained_total_least_squares(c.operator_from_witt(inputs.map), ov),
                        c, signless=True)
        return err

    # -- 8. Interpolation, means, alignment ---------------------------------------------------------------------------

    def run_interpolation_benchmark(self) -> None:
        self._run_section("Subspace Interpolation, Means & Alignment vs Witt",
                          lambda i: self._interpolation_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._interpolation_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _interpolation_errors(self, space, c, inputs: SubspaceInputs) -> float:
        k = self.checks
        t = lambda x: _transport(space, c, x)  # noqa: E731
        w, o = inputs.a, t(inputs.a)
        b, ob = inputs.b, t(inputs.b)
        sc, osc = inputs.scaled, t(inputs.scaled)
        tt = inputs.interpolation
        idx = inputs.index
        sub = k.subspace
        err = 0.0

        err += sub("w.Slerp(b, t)", lambda: w.slerp(b, tt), lambda: o.slerp(ob, tt), c)
        err += sub("w.GetKarcherMean([w, b, sc], 30)", lambda: w.get_karcher_mean([w, b, sc], 30),
                   lambda: o.get_karcher_mean([o, ob, osc], 30), c)

        # align_with_basis / align_with_subspace return (aligned subspace, similitude)
        err += k.throw_agreement("w.AlignWithBasis(k)", lambda: w.align_with_basis(idx), lambda: o.align_with_basis(idx))
        err += k.scalar("w.AlignWithBasis(k).similitude.ScalingFactor",
                        lambda: get(w.align_with_basis(idx)[1], "scaling_factor"),
                        lambda: get(o.align_with_basis(idx)[1], "scaling_factor"))
        threw_, value = attempt(lambda: o.align_with_basis(idx))
        if not threw_:
            aligned, similitude = value
            err += sub("o.MapUsing(AlignWithBasis.similitude) vs aligned",
                       lambda: o.map_using(similitude.get_similarity_matrix()), lambda: aligned, IDENTITY_FRAME)

        err += k.throw_agreement("w.AlignWithSubspace(b)", lambda: w.align_with_subspace(b),
                                 lambda: o.align_with_subspace(ob))
        err += k.scalar("w.AlignWithSubspace(b).similitude.ScalingFactor",
                        lambda: get(w.align_with_subspace(b)[1], "scaling_factor"),
                        lambda: get(o.align_with_subspace(ob)[1], "scaling_factor"))
        err += k.decision("w.AlignWithSubspace(b).alignedSubspace.IsSameSpan(b)",
                          lambda: w.align_with_subspace(b)[0].is_same_span(b),
                          lambda: o.align_with_subspace(ob)[0].is_same_span(ob))
        threw_, value = attempt(lambda: o.align_with_subspace(ob))
        if not threw_:
            aligned, similitude = value
            err += sub("o.MapUsing(AlignWithSubspace.similitude) vs aligned",
                       lambda: o.map_using(similitude.get_similarity_matrix()), lambda: aligned, IDENTITY_FRAME)
        return err

    # -- 9. Index-defined results ----------------------------------------------------------------------------------------

    def run_index_benchmark(self) -> None:
        self._run_section("Index-Defined Results vs Witt (bit mismatches, same numbers)",
                          lambda i: self._index_errors(self.canonical_space, i),
                          lambda i: self._index_errors(self.sylvester_space, i))

    def _index_errors(self, space, inputs: SubspaceInputs) -> float:
        k = self.checks
        w = inputs.a
        o = _transport(space, IDENTITY_FRAME, w)
        n = w.space_dimensions
        kk = w.subspace_dimensions
        err = 0.0

        err += k.guard("w[r, col]", lambda: float(sum(0.0 if o[r, col] == w[r, col] else 1.0
                                                      for r in range(n) for col in range(kk))))
        # B9: the w[r,col] scan above already compares every basis column; the
        # per-column w[i] / BasisVector(i) loop was the same data counted twice.

        from .cross_rep_common import bit_mismatches
        err += k.guard("BasisVectors()", lambda: _list_bits(list(o.basis_vectors()), list(w.basis_vectors()),
                                                            bit_mismatches))
        err += k.guard("SpanningVectors()", lambda: _list_bits(list(o.spanning_vectors()), list(w.spanning_vectors()),
                                                               bit_mismatches))
        err += k.guard("BasisVectorsAsSubspaces()", lambda: _list_bits(
            list(o.basis_vectors_as_subspaces()), list(w.basis_vectors_as_subspaces()), raw_subspace_bit_mismatches))
        err += k.guard("SpanningVectorsAsSubspaces()", lambda: _list_bits(
            list(o.spanning_vectors_as_subspaces()), list(w.spanning_vectors_as_subspaces()),
            raw_subspace_bit_mismatches))

        for name in ("get_basis_matrix", "get_weighted_basis_matrix", "get_bivector_matrix", "to_vector"):
            err += k.bits(f"w.{name}()", lambda name=name: getattr(w, name)(), lambda name=name: getattr(o, name)())
        err += k.array("w.ToVectorAsArray1D()", lambda: w.to_vector_as_array_1d(), lambda: o.to_vector_as_array_1d(),
                       exact=True)
        # Skipped (no Python counterpart): ToVectorCopyToArray1D, ToVector2D/3D/4D, ToVectorNd, ToVGa* exports.

        err += k.dictionary_bits("w.GetGaBasisScalarDictionary()", lambda: w.get_ga_basis_scalar_dictionary(),
                                 lambda: o.get_ga_basis_scalar_dictionary())
        err += k.dictionary_bits("w.GetGaBasisScalarDictionary(weight)",
                                 lambda: w.get_ga_basis_scalar_dictionary(inputs.weight),
                                 lambda: o.get_ga_basis_scalar_dictionary(inputs.weight))

        labels = [f"e{i}" for i in range(1, n + 1)]
        err += k.decision("w.ToGaText()", lambda: w.to_ga_text(), lambda: o.to_ga_text())
        err += k.decision("w.ToGaText(labels)", lambda: w.to_ga_text(labels), lambda: o.to_ga_text(labels))
        err += k.decision("w.ToGaLaTeX()", lambda: w.to_ga_latex(), lambda: o.to_ga_latex())
        err += k.decision("w.ToGaLaTeX(labels)", lambda: w.to_ga_latex(labels), lambda: o.to_ga_latex(labels))
        err += k.decision("w.ToString()", lambda: str(w), lambda: str(o))

        err += k.raw_subspace("w.FilterBasisVectors(v[0] > 0)", lambda: w.filter_basis_vectors(lambda v: v[0] > 0.0),
                              lambda: o.filter_basis_vectors(lambda v: v[0] > 0.0))
        for ignore in (False, True):
            err += k.raw_subspace(f"w.RandomizeBasis(seed, ignoreOrientation: {ignore})",
                                  lambda ignore=ignore: w.randomize_basis(rng(inputs.seed), ignore_orientation=ignore),
                                  lambda ignore=ignore: o.randomize_basis(rng(inputs.seed), ignore_orientation=ignore))

        for label, target in (("Witt", self.witt_space), ("Canonical", self.canonical_space),
                              ("Sylvester", self.sylvester_space)):
            err += k.raw_subspace(f"w.SetSpace({label}Space)", lambda target=target: w.set_space(target),
                                  lambda target=target: o.set_space(target))
            err += k.raw_subspace(f"w.SetSpace({label}Space, weight)",
                                  lambda target=target: w.set_space(target, inputs.weight),
                                  lambda target=target: o.set_space(target, inputs.weight))
        return err

    # -- 10. Representation-specific API -------------------------------------------------------------------------------

    def run_representation_benchmark(self) -> None:
        self._run_section("Representation-Specific API (definitions and self-consistency)",
                          self._canonical_errors, self._sylvester_errors)

    def _canonical_errors(self, inputs: SubspaceInputs) -> float:
        k = self.checks
        n = self.dimensions
        o = _transport(self.canonical_space, self.canonical_frame, inputs.a)
        labels = ["p" if i == n - 2 else "n" if i == n - 1 else str(i + 1) for i in range(n)]
        err = 0.0

        err += k.decision("o.ToGaText(labels) vs ToCGaEpnText()", lambda: o.to_ga_text(labels),
                          lambda: o.to_cga_epn_text())
        err += k.decision("o.ToGaLaTeX(labels) vs ToCGaEpnLaTeX()", lambda: o.to_ga_latex(labels),
                          lambda: o.to_cga_epn_latex())
        err += k.throw_agreement("RequireMinkowski vs ToCGaEoiText()", lambda: _require_minkowski(o),
                                 lambda: o.to_cga_eoi_text())
        err += k.throw_agreement("RequireMinkowski vs ToCGaEoiLaTeX()", lambda: _require_minkowski(o),
                                 lambda: o.to_cga_eoi_latex())
        err += k.scalar("CgaEoReference(o)", lambda: _cga_eo_reference(o), lambda: o.get_cga_vector_eo_scalar())
        err += k.scalar("CgaEiReference(o)", lambda: _cga_ei_reference(o), lambda: o.get_cga_vector_ei_scalar())
        err += k.subspace("CgaMapReference(o)", lambda: _cga_map_reference(o),
                          lambda: o.map_using_cga_musical_isomorphism(), IDENTITY_FRAME)

        numbers = inputs.a.get_basis_matrix()
        weight = float(inputs.a.weight)
        if numbers.shape[1] > 0:
            expected = self.canonical_space.subspace(numbers, weight, True)
            err += k.guard("CanonicalSubspace.FromColumnVectors", lambda: raw_subspace_bit_mismatches(
                CanonicalSubspace.from_column_vectors(self.canonical_space, numbers, weight, True), expected))
            err += k.guard("CanonicalSubspace.FromVectors", lambda: raw_subspace_bit_mismatches(
                CanonicalSubspace.from_vectors(self.canonical_space, list(numbers.T), weight, True), expected))
        return err

    def _sylvester_errors(self, inputs: SubspaceInputs) -> float:
        k = self.checks
        o = _transport(self.sylvester_space, IDENTITY_FRAME, inputs.a)
        if o.subspace_dimensions == 0:
            return 0.0
        basis = o.get_basis_matrix()
        err = 0.0
        spectral = o.get_metric_orthogonal_basis()
        err += k.guard("GetMetricOrthogonalBasis span", lambda: span_mismatch(spectral, basis))
        err += k.guard("GetMetricOrthogonalBasis Gram", lambda: _off_diagonal_gram_residual(self.sylvester_space,
                                                                                           spectral))
        mgs = o.get_metric_orthogonal_basis_via_mgs()
        err += k.guard("GetMetricOrthogonalBasisViaMgs span", lambda: span_mismatch(mgs, basis))
        err += k.guard("GetMetricOrthogonalBasisViaMgs Gram", lambda: _off_diagonal_gram_residual(self.sylvester_space,
                                                                                                 mgs))
        return err

    # -- shared driver, inputs ----------------------------------------------------------------------------------------

    def _run_section(self, title: str, canonical: Callable, sylvester: Callable) -> None:
        names = ("Canonical", "Sylvester")
        statistics = PerSpaceStatistics(names)
        worst: dict[str, dict[str, float]] = {name: {} for name in names}
        for trial in range(self.trials):
            try:
                inputs = self._draw_inputs(trial % (self.dimensions + 1))
            except Exception:  # noqa: BLE001
                statistics.add_all(10.0)
                continue
            statistics["Canonical"].add(self.checks.run_representation(canonical, inputs, worst["Canonical"]))
            statistics["Sylvester"].add(self.checks.run_representation(sylvester, inputs, worst["Sylvester"]))
        self.print_results(title, statistics)
        print_flagged_checks(self.out, worst, self.display_tolerance)

    def _draw_inputs(self, grade: int) -> SubspaceInputs:
        n = self.dimensions
        r = self._random
        a = self._random_blade(grade, self._random_weight())
        b = self._random_blade(grade, self._random_weight())
        local = np.array([2.0 * r.next_double() - 1.0 for _ in range(grade)])
        factor = (self.witt_space.subspace(a.get_basis_matrix()[:, :grade - 1], 1.0, True) if grade >= 2
                  else self.witt_space.scalar(1.0))
        isotropic = self.witt_space.scalar(1.0) if grade == 0 else self.witt_space.basis_subspace(*range(grade))
        reversed_ = self._reversed_orientation(a)
        scaled = a.times(-1.7)
        hyperplane = self.witt_space.hyperplane_from_euclidean_normal(r.real_vector(n), self._random_weight())
        ambient = r.real_vector(n)
        normal = r.real_vector(n)
        in_span = a.to_world_coordinates(local)
        mp = r.real_matrix(n, n)
        columns = r.real_matrix(n, min(n, 3))
        weight = self._random_weight()
        interpolation = r.next_double()
        index = r.next(n + 1)
        seed = r.next()
        return SubspaceInputs(a, b, reversed_, scaled, factor, isotropic, hyperplane, ambient, normal, local, in_span,
                              mp, columns, weight, interpolation, index, seed)

    def _random_blade(self, grade: int, weight: float) -> WittSubspace:
        if grade == 0:
            return self.witt_space.scalar(weight)
        return self.witt_space.subspace(self._random.orthogonal_matrix(self.dimensions, grade), weight, True)

    def _random_weight(self) -> float:
        sign = -1.0 if self._random.next(2) == 0 else 1.0
        return sign * (0.5 + 1.5 * self._random.next_double())

    def _reversed_orientation(self, x: WittSubspace) -> WittSubspace:
        if x.subspace_dimensions == 0:
            return x.negative()
        basis = np.array(x.get_basis_matrix(), dtype=float)
        basis[:, 0] = -basis[:, 0]
        return self.witt_space.subspace(basis, float(x.weight), True)
