"""Port of ``Validations/Similitudes/QuadraticSimilitudesWittAccuracyEvaluator.cs``.

Cross-representation accuracy evaluator for similitudes (a scale times a product of reflections) in Witt layout.
``WittSimilitude`` of ``WittQuadraticSpace(p, q)`` is the reference; ``CanonicalSimilitude`` and ``SylvesterSimilitude``
carry the same maps in other coordinates. A similitude is transported by mapping its reflection normals through the
frame and keeping its scale. Data results are compared bit for bit on the same numbers, invariants directly, map
results in Witt coordinates (matrices by congruence), subspace results through Plücker coordinates (reflection
hyperplanes with the orientation ``det(H)``), and eigen-analysis results by matched eigenvalues, span residuals and
eigen-equation residuals against the Witt isometry.

Porting notes:

* As in the other Witt evaluators, the C# file defines its error helpers (and ``EigenErrors``) twice; the port uses
  the replacement versions with explicit labels and the ``RunRepresentation`` driver.
* The buffer and aliased overloads of ``MapVector`` / ``MapColumnVectors`` have no Python counterpart, so
  ``InPlaceVectorBits`` / ``InPlaceMatrixBits`` and the wrong-dimension rejection through those overloads are skipped;
  the wrong-dimension rejection is checked through the functional forms instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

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
    subspace_mismatch,
)
from .quadratic_subspaces_witt import get_spaces
from .statistics import DataStatistics

EIGEN_MATCH_TOLERANCE = 1e-6
MIN_NORM_RATIO = 0.1
MIN_GRAM_RATIO = 0.1


@dataclass(frozen=True)
class SimilitudeInputs:
    a: object
    b: object
    rotor: object
    zero_scale: object
    subspace: object
    invariant_subspace: object
    bivector: object
    ambient: np.ndarray
    normal: np.ndarray
    null_normal: Optional[np.ndarray]
    columns: np.ndarray
    same_numbers_normals: np.ndarray
    scale: float
    index: int


def _transport_similitude(space, c: CoordinateFrame, source):
    return space.similitude(c.columns_from_witt(source.get_reflection_vectors_matrix()),
                            float(source.scaling_factor))


def _transport_subspace(space, c: CoordinateFrame, source):
    if source.subspace_dimensions == 0:
        return space.scalar(float(source.weight))
    return space.subspace(c.columns_from_witt(source.get_basis_matrix()), float(source.weight), True)


def _column_matrix(v) -> np.ndarray:
    return np.asarray(v, dtype=float).reshape(-1, 1)


def _with_column(normals: np.ndarray, value: float) -> np.ndarray:
    result = np.zeros((normals.shape[0], 1)) if normals.shape[1] == 0 else np.array(normals, dtype=float)
    result[:, 0] = value
    return result


def _enumerated_columns(similitude) -> np.ndarray:
    columns = list(similitude)
    result = np.zeros((similitude.space_dimensions, len(columns)))
    for i, col in enumerate(columns):
        result[:, i] = col
    return result


def _similitude_mismatch(actual, expected, c: CoordinateFrame) -> float:
    if actual.count != expected.count:
        return 2.0
    err = abs(float(actual.scaling_factor) - float(expected.scaling_factor)) / max(1.0, abs(float(expected.scaling_factor)))
    return err + relative_deviation(c.columns_to_witt(actual.get_reflection_vectors_matrix()),
                                    expected.get_reflection_vectors_matrix())


def _pinv_residual(b: np.ndarray, x: np.ndarray) -> float:
    return float(np.linalg.norm(x - b @ (np.linalg.pinv(b) @ x))) / max(float(np.linalg.norm(x)), 5e-324)


def _span_residual(basis, expected) -> float:
    basis, expected = np.asarray(basis, dtype=float), np.asarray(expected, dtype=float)
    if basis.shape[1] != expected.shape[1]:
        return 1.0
    if expected.shape[1] == 0:
        return 0.0
    return _pinv_residual(basis, expected) + _pinv_residual(expected, basis)


def _invariance_residual(mp, basis) -> float:
    basis = np.asarray(basis, dtype=float)
    if basis.ndim < 2 or basis.shape[1] == 0:
        return 0.0
    image = np.asarray(mp, dtype=float) @ basis
    rejection = image - basis @ (np.linalg.pinv(basis) @ image)
    return float(np.linalg.norm(rejection)) / max(float(np.linalg.norm(image)), 5e-324)


def _stack_bases(bases) -> np.ndarray:
    bases = [np.asarray(b, dtype=float) for b in bases]
    return np.hstack(bases) if bases else np.zeros((0, 0))


def _eigenvalue_list_error(expected, actual) -> float:
    used = [False] * len(actual)
    err = 0.0
    for lam, _ in expected:
        best, best_index = math.inf, -1
        for i, (mu, _) in enumerate(actual):
            if used[i]:
                continue
            diff = abs(mu - lam)
            if diff < best:
                best, best_index = diff, i
        if best_index < 0 or best > EIGEN_MATCH_TOLERANCE * max(1.0, abs(lam)):
            err += 1.0
        else:
            used[best_index] = True
    return err + float(sum(1 for u in used if not u))


def _eigenpair_residual(isometry, pairs, c: CoordinateFrame, zero_tolerance: float) -> float:
    a = np.asarray(isometry, dtype=float)
    err = 0.0
    for i, (lam, v) in enumerate(pairs):
        lam = complex(lam)
        vw = c.to_witt(v)
        match_tolerance = EIGEN_MATCH_TOLERANCE * max(1.0, abs(lam))
        if abs(lam.imag) <= zero_tolerance * max(1.0, abs(lam)):
            residual = a @ vw - vw * lam.real
            err += float(np.linalg.norm(residual)) / max(1.0, float(np.linalg.norm(vw)))
            continue
        if lam.imag < 0.0:
            continue
        partner = None
        if i + 1 < len(pairs) and abs(complex(pairs[i + 1][0]) - lam.conjugate()) <= match_tolerance:
            partner = pairs[i + 1][1]
        else:
            best_gap = math.inf
            for j, (mu, vec) in enumerate(pairs):
                if j == i:
                    continue
                gap = abs(complex(mu) - lam.conjugate())
                if gap < best_gap:
                    best_gap, partner = gap, vec
            if best_gap > match_tolerance:
                partner = None
        if partner is None:
            err += 1.0
            continue
        ww = c.to_witt(partner)
        re, im = lam.real, lam.imag
        r1 = a @ vw - (vw * re - ww * im)
        r2 = a @ ww - (vw * im + ww * re)
        err += (float(np.linalg.norm(r1)) + float(np.linalg.norm(r2))) / max(
            1.0, float(np.linalg.norm(vw)) + float(np.linalg.norm(ww)))
    return err


class QuadraticSimilitudesWittAccuracyEvaluator(CrossRepresentationEvaluatorBase):

    @property
    def compared_names(self) -> list[str]:      # B12
        return ["Canonical", "Sylvester"]
    """WittSimilitude (reference) vs CanonicalSimilitude / SylvesterSimilitude."""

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
                            dimensions_list=None) -> list["QuadraticSimilitudesWittAccuracyEvaluator"]:
        evaluators = []
        ranges = [(n, n) for n in dimensions_list] if dimensions_list else [(min_dimensions, max_dimensions)]
        for lo, hi in ranges:
            for name, space in get_spaces(lo, hi):
                e = QuadraticSimilitudesWittAccuracyEvaluator(space, name, trials, seed)
                e.run_full_benchmark()
                evaluators.append(e)
        return evaluators

    def run_full_benchmark(self) -> None:
        w = self.witt_space
        self.out(f"--- Accuracy Benchmark: Witt Similitude Cross-Representation [{self.space_name}] "
                 f"(dim={self.dimensions}, signature ({w.positive_dimensions}, {w.negative_dimensions}, 0)) "
                 f"over {self.trials} trials ---")
        self.out("    WittSimilitude (reference) vs CanonicalSimilitude / SylvesterSimilitude")
        self.out("")
        self.run_witt_layout_benchmark()
        self.run_data_benchmark()
        self.run_map_benchmark()
        self.run_group_benchmark()
        self.run_blade_benchmark()
        self.run_eigen_benchmark()
        self.run_logarithm_benchmark()
        self.run_index_benchmark()

    # -- 0. Witt construction, storage and validation ------------------------------------------------------------------

    def run_witt_layout_benchmark(self) -> None:
        test_name = "Witt Similitude Construction & Validation (bit mismatches)"
        statistics = DataStatistics()
        ws = self.witt_space
        n = self.dimensions
        for trial in range(self.trials):
            try:
                inputs = self._draw_inputs(trial % (n + 2))
                a = inputs.a
                normals = a.get_reflection_vectors_matrix()
                scale = float(a.scaling_factor)
                err = 0.0
                err += bit_mismatches(a.get_reflection_vectors_matrix(), normals)
                for i in range(a.count):
                    err += bit_mismatches(a.get_reflection_vector(i), normals[:, i])
                    err += bit_mismatches(a[i], normals[:, i])
                err += 0.0 if a.scaling_factor == scale else 1.0
                err += 0.0 if a.count == normals.shape[1] else 1.0
                err += 0.0 if a.space_dimensions == normals.shape[0] else 1.0
                err += 0.0 if a.is_proper_rotation == (normals.shape[1] % 2 == 0) else 1.0

                err += 0.0 if _threw(lambda: ws.similitude(_with_column(normals, 0.0), scale)) else 1.0
                err += 0.0 if _threw(lambda: ws.similitude(_with_column(normals, math.nan), scale)) else 1.0
                err += 0.0 if _threw(lambda: ws.similitude(np.zeros((n + 1, normals.shape[1])), scale)) else 1.0
                err += 0.0 if _threw(lambda: ws.similitude(normals, math.nan)) else 1.0
                err += 0.0 if _threw(lambda: ws.similitude(normals, math.inf)) else 1.0
                if inputs.null_normal is not None:
                    err += 0.0 if _threw(lambda: ws.similitude(_column_matrix(inputs.null_normal), 1.0)) else 1.0
                statistics.add(err)
            except Exception:  # noqa: BLE001
                statistics.add(10.0)
        self.out(f"\n[{self.space_name}] Dimension: {self.dimensions}, [{test_name}]")
        self.print_reference_line("Witt ref", statistics, test_name)

    # -- 1. Data and flags ------------------------------------------------------------------------------------------------

    def run_data_benchmark(self) -> None:
        self._run_section("Similitude Data & Flags vs Witt (deviations + mismatches)",
                          lambda i: self._data_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._data_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _data_errors(self, space, c, inputs: SimilitudeInputs) -> float:
        k = self.checks
        w = inputs.a
        o = _transport_similitude(space, c, w)
        err = 0.0
        for attr in ("dimensions", "is_euclidean", "is_positive_definite", "is_negative_definite"):
            err += k.same(f"o.BaseSpace.{attr} == w.BaseSpace.{attr}",
                          lambda attr=attr: getattr(o.base_space, attr) == getattr(w.base_space, attr))
        for attr in ("space_dimensions", "count", "scaling_factor", "is_proper_rotation"):
            err += k.same(f"o.{attr} == w.{attr}", lambda attr=attr: getattr(o, attr) == getattr(w, attr))
        for t in ("zero", "geometric", "equivalence", "rank"):
            err += k.same(f"o.Tolerances.{t} == w.Tolerances.{t}",
                          lambda t=t: getattr(o.tolerances, t) == getattr(w.tolerances, t))

        err += k.matrix("w.GetReflectionVectorsMatrix()", lambda: w.get_reflection_vectors_matrix(),
                        lambda: o.get_reflection_vectors_matrix(), c, congruence=False)
        err += k.matrix("EnumeratedColumns(w)", lambda: _enumerated_columns(w), lambda: _enumerated_columns(o), c,
                        congruence=False)
        for i in range(w.count):
            err += k.vector(f"w.GetReflectionVector({i})", lambda i=i: w.get_reflection_vector(i),
                            lambda i=i: o.get_reflection_vector(i), c)
            err += k.vector(f"w[{i}]", lambda i=i: w[i], lambda i=i: o[i], c)

        for name in ("is_in_identity_component", "is_scaled_rotation", "is_rotation", "has_bivector_logarithm"):
            err += k.decision(f"w.{name}()", lambda name=name: getattr(w, name)(), lambda name=name: getattr(o, name)())
        return err

    # -- 2. Maps ------------------------------------------------------------------------------------------------------------

    def run_map_benchmark(self) -> None:
        self._run_section("Similitude Maps, Isometry & Similarity Matrices vs Witt (relative deviations)",
                          lambda i: self._map_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._map_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _map_errors(self, space, c, inputs: SimilitudeInputs) -> float:
        k = self.checks
        w = inputs.a
        o = _transport_similitude(space, c, w)
        v, ov = inputs.ambient, c.from_witt(inputs.ambient)
        x, ox = inputs.columns, c.columns_from_witt(inputs.columns)
        n = w.space_dimensions
        err = 0.0
        err += k.vector("w.MapVector(v)", lambda: w.map_vector(v), lambda: o.map_vector(ov), c)
        err += k.matrix("w.MapColumnVectors(x)", lambda: w.map_column_vectors(x), lambda: o.map_column_vectors(ox), c,
                        congruence=False)
        # Skipped (no Python counterpart): InPlaceVectorBits / InPlaceMatrixBits (buffer and aliased overloads).
        err += k.matrix("w.GetIsometryMatrix", lambda: w.get_isometry_matrix(), lambda: o.get_isometry_matrix(), c,
                        congruence=True)
        err += k.matrix("w.GetSimilarityMatrix", lambda: w.get_similarity_matrix(), lambda: o.get_similarity_matrix(),
                        c, congruence=True)

        err += k.guard("SimilaritySelfBits(w)", lambda: self._similarity_self_bits(w))
        err += k.guard("SimilaritySelfBits(o)", lambda: self._similarity_self_bits(o))

        wrong_vector = np.zeros(n + 1)
        wrong_matrix = np.zeros((n + 1, 2))
        err += k.throw_agreement("w.MapVector(wrongVector)", lambda: w.map_vector(wrong_vector),
                                 lambda: o.map_vector(wrong_vector))
        err += k.throw_agreement("w.MapColumnVectors(wrongMatrix)", lambda: w.map_column_vectors(wrong_matrix),
                                 lambda: o.map_column_vectors(wrong_matrix))
        return err

    @staticmethod
    def _similarity_self_bits(similitude) -> float:
        identity = np.eye(similitude.space_dimensions)
        return (bit_mismatches(similitude.get_similarity_matrix(), similitude.map_column_vectors(identity))
                + bit_mismatches(similitude.get_isometry_matrix(),
                                 similitude.with_scaling_factor(1.0).map_column_vectors(identity)))

    # -- 3. Group operations ----------------------------------------------------------------------------------------------

    def run_group_benchmark(self) -> None:
        self._run_section("Similitude Group Operations vs Witt (normals + scale)",
                          lambda i: self._group_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._group_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _group_errors(self, space, c, inputs: SimilitudeInputs) -> float:
        k = self.checks
        w, o = inputs.a, _transport_similitude(space, c, inputs.a)
        b, ob = inputs.b, _transport_similitude(space, c, inputs.b)
        zero, ozero = inputs.zero_scale, _transport_similitude(space, c, inputs.zero_scale)
        sub, osub = inputs.subspace, _transport_subspace(space, c, inputs.subspace)
        m, om = inputs.normal, c.from_witt(inputs.normal)
        s = inputs.scale
        n = w.space_dimensions
        sim = self._similitude
        err = 0.0

        err += sim("w.Compose(b)", lambda: w.compose(b), lambda: o.compose(ob), c)
        err += sim("x * y", lambda: w * b, lambda: o * ob, c)
        err += sim("x / y", lambda: w / b, lambda: o / ob, c)
        err += sim("w.GetInverse", lambda: w.get_inverse(), lambda: o.get_inverse(), c)
        err += sim("w.WithScalingFactor(s)", lambda: w.with_scaling_factor(s), lambda: o.with_scaling_factor(s), c)
        err += sim("w.NormalizeReflections", lambda: w.normalize_reflections(), lambda: o.normalize_reflections(), c)

        err += self._identity_map("w.Compose(w.GetInverse()).GetIsometryMatrix()",
                                  lambda: w.compose(w.get_inverse()).get_isometry_matrix())
        err += self._identity_map("o.Compose(o.GetInverse()).GetIsometryMatrix()",
                                  lambda: o.compose(o.get_inverse()).get_isometry_matrix())

        err += sim("w.ReflectInHyperplane(m)", lambda: w.reflect_in_hyperplane(m), lambda: o.reflect_in_hyperplane(om), c)
        err += sim("w.ReflectInSubspace(sub)", lambda: w.reflect_in_subspace(sub), lambda: o.reflect_in_subspace(osub), c)
        err += sim("w.MapSimilitude(b)", lambda: w.map_similitude(b), lambda: o.map_similitude(ob), c)

        whole = self.witt_space.subspace(np.eye(n), 1.0, True)
        owhole = space.subspace(np.eye(n), 1.0, True)
        err += sim("w.ReflectInSubspace(Scalar(1))", lambda: w.reflect_in_subspace(self.witt_space.scalar(1.0)),
                   lambda: o.reflect_in_subspace(space.scalar(1.0)), c)
        err += sim("w.ReflectInSubspace(whole)", lambda: w.reflect_in_subspace(whole),
                   lambda: o.reflect_in_subspace(owhole), c)

        err += k.throw_agreement("zero.GetInverse()", lambda: zero.get_inverse(), lambda: ozero.get_inverse())
        err += k.throw_agreement("x / zero", lambda: w / zero, lambda: o / ozero)
        err += k.throw_agreement("zero.MapSimilitude(b)", lambda: zero.map_similitude(b),
                                 lambda: ozero.map_similitude(ob))
        if inputs.null_normal is not None:
            nn = inputs.null_normal
            err += k.throw_agreement("w.ReflectInHyperplane(nullNormal)", lambda: w.reflect_in_hyperplane(nn),
                                     lambda: o.reflect_in_hyperplane(c.from_witt(nn)))
        return err

    # -- 4. Blades -----------------------------------------------------------------------------------------------------------

    def run_blade_benchmark(self) -> None:
        self._run_section("Subspace & Bivector Images, Hyperplanes, Invariance vs Witt",
                          lambda i: self._blade_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._blade_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _blade_errors(self, space, c, inputs: SimilitudeInputs) -> float:
        k = self.checks
        w, o = inputs.a, _transport_similitude(space, c, inputs.a)
        zero, ozero = inputs.zero_scale, _transport_similitude(space, c, inputs.zero_scale)
        sub, osub = inputs.subspace, _transport_subspace(space, c, inputs.subspace)
        inv, oinv = inputs.invariant_subspace, _transport_subspace(space, c, inputs.invariant_subspace)
        bw = inputs.bivector
        bo = space.bivector_from_coefficients_matrix(c.operator_from_witt(bw.coefficients_matrix))
        n = w.space_dimensions
        d = c.orientation
        err = 0.0

        err += k.subspace("w.MapSubspace(sub)", lambda: w.map_subspace(sub), lambda: o.map_subspace(osub), c)
        err += k.subspace("zero.MapSubspace(sub)", lambda: zero.map_subspace(sub), lambda: ozero.map_subspace(osub), c)
        err += k.matrix("w.MapBivector(bw).CoefficientsMatrix", lambda: w.map_bivector(bw).coefficients_matrix,
                        lambda: o.map_bivector(bo).coefficients_matrix, c, congruence=True)

        if w.count > 0:
            i = min(inputs.index, w.count - 1)
            err += k.subspace("w.GetReflectionHyperplane(i)", lambda: w.get_reflection_hyperplane(i),
                              lambda: o.get_reflection_hyperplane(i), c, d)
            err += k._pair("w.GetReflectionHyperplanes()", lambda: list(w.get_reflection_hyperplanes()),
                           lambda: list(o.get_reflection_hyperplanes()),
                           lambda e, a: (1.0 + max(len(e), len(a))) if len(e) != len(a)
                           else float(sum(subspace_mismatch(x, y, c, d) for x, y in zip(a, e))))

        whole = self.witt_space.subspace(np.eye(n), 1.0, True)
        owhole = space.subspace(np.eye(n), 1.0, True)
        err += k.decision("w.IsInvariantSubspace(sub)", lambda: w.is_invariant_subspace(sub),
                          lambda: o.is_invariant_subspace(osub))
        err += k.decision("w.IsInvariantSubspace(inv)", lambda: w.is_invariant_subspace(inv),
                          lambda: o.is_invariant_subspace(oinv))
        err += k.decision("w.IsInvariantSubspace(whole)", lambda: w.is_invariant_subspace(whole),
                          lambda: o.is_invariant_subspace(owhole))
        err += k.decision("w.IsInvariantSubspace(Scalar(1))",
                          lambda: w.is_invariant_subspace(self.witt_space.scalar(1.0)),
                          lambda: o.is_invariant_subspace(space.scalar(1.0)))
        return err

    # -- 5. Eigen-analysis --------------------------------------------------------------------------------------------------

    def run_eigen_benchmark(self) -> None:
        self._run_section("Eigen-Analysis of the Isometry Part vs Witt",
                          lambda i: self._eigen_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._eigen_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _eigen_errors(self, space, c, inputs: SimilitudeInputs) -> float:
        k = self.checks
        w = inputs.a
        o = _transport_similitude(space, c, w)
        isometry = w.get_isometry_matrix()
        err = 0.0
        err += k._pair("w.GetStandardEigenspaces", lambda: w.get_standard_eigenspaces(),
                       lambda: o.get_standard_eigenspaces(), lambda e, a: self._eigenspace_errors(e, a, c))
        err += k._pair("w.GetGeneralizedEigenspaces", lambda: w.get_generalized_eigenspaces(),
                       lambda: o.get_generalized_eigenspaces(), lambda e, a: self._eigenspace_errors(e, a, c))
        err += k._pair("w.GetInvariantVectorSubspaces", lambda: list(w.get_invariant_vector_subspaces()),
                       lambda: list(o.get_invariant_vector_subspaces()),
                       lambda e, a: self._invariant_list_errors(e, a, isometry, c))
        err += k._pair("w.GetInvariantBivectorSubspaces", lambda: list(w.get_invariant_bivector_subspaces()),
                       lambda: list(o.get_invariant_bivector_subspaces()),
                       lambda e, a: self._invariant_list_errors(e, a, isometry, c))
        err += self._invariance_self_check("o.GetInvariantVectorSubspaces", o.get_invariant_vector_subspaces, o)
        err += self._invariance_self_check("o.GetInvariantBivectorSubspaces", o.get_invariant_bivector_subspaces, o)
        zero_tolerance = float(w.tolerances.zero)
        err += k._pair("w.GetEigenvectors", lambda: list(w.get_eigenvectors()), lambda: list(o.get_eigenvectors()),
                       lambda e, a: _eigenvalue_list_error(e, a)
                       + _eigenpair_residual(isometry, e, IDENTITY_FRAME, zero_tolerance)
                       + _eigenpair_residual(isometry, a, c, zero_tolerance))
        return err

    @staticmethod
    def _eigenspace_errors(expected: dict, actual: dict, c: CoordinateFrame) -> float:
        err = 0.0
        used: set = set()
        for lam, subspace in expected.items():
            best_key, best_diff = None, math.inf
            for mu in actual:
                if mu in used:
                    continue
                diff = abs(complex(mu) - complex(lam))
                if diff < best_diff:
                    best_diff, best_key = diff, mu
            if best_key is None or best_diff > EIGEN_MATCH_TOLERANCE * max(1.0, abs(complex(lam))):
                err += 1.0
                continue
            used.add(best_key)
            err += _span_residual(c.columns_to_witt(actual[best_key].get_basis_matrix()), subspace.get_basis_matrix())
        return err + float(len(actual) - len(used))

    @staticmethod
    def _invariant_list_errors(expected: list, actual: list, isometry, c: CoordinateFrame) -> float:
        if len(expected) != len(actual):
            return float(abs(len(expected) - len(actual)))
        if not expected:
            return 0.0
        actual_bases = [c.columns_to_witt(s.get_basis_matrix()) for s in actual]
        err = _span_residual(_stack_bases(actual_bases), _stack_bases([s.get_basis_matrix() for s in expected]))
        for basis in actual_bases:
            err += _invariance_residual(isometry, basis)
        return err

    def _invariance_self_check(self, label: str, factory: Callable, similitude) -> float:
        try:
            subspaces = list(factory())
        except Exception:  # noqa: BLE001
            return self.checks.guard(f"self-invariance of {label}", lambda: 0.0)
        return self.checks.guard(f"self-invariance of {label}", lambda: float(
            sum(0 if similitude.is_invariant_subspace(s) else 1 for s in subspaces)))

    # -- 6. Logarithm -------------------------------------------------------------------------------------------------------

    def run_logarithm_benchmark(self) -> None:
        self._run_section("Logarithm of the Isometry Part vs Witt",
                          lambda i: self._logarithm_errors(self.canonical_space, self.canonical_frame, i),
                          lambda i: self._logarithm_errors(self.sylvester_space, IDENTITY_FRAME, i))

    def _logarithm_errors(self, space, c, inputs: SimilitudeInputs) -> float:
        k = self.checks
        w, o = inputs.a, _transport_similitude(space, c, inputs.a)
        rotor, orotor = inputs.rotor, _transport_similitude(space, c, inputs.rotor)
        err = 0.0
        err += k.decision("w.IsScaledRotation()", lambda: w.is_scaled_rotation(), lambda: o.is_scaled_rotation())
        err += k.decision("w.HasBivectorLogarithm()", lambda: w.has_bivector_logarithm(),
                          lambda: o.has_bivector_logarithm())
        err += k.throw_agreement("w.GetLogarithmMatrix()", lambda: w.get_logarithm_matrix(),
                                 lambda: o.get_logarithm_matrix())
        err += k.throw_agreement("w.GetLogarithmBivector()", lambda: w.get_logarithm_bivector(),
                                 lambda: o.get_logarithm_bivector())
        err += k.matrix("rotor.GetLogarithmMatrix", lambda: rotor.get_logarithm_matrix(),
                        lambda: orotor.get_logarithm_matrix(), c, congruence=True)
        err += k.matrix("rotor.GetLogarithmBivector().CoefficientsMatrix",
                        lambda: rotor.get_logarithm_bivector().coefficients_matrix,
                        lambda: orotor.get_logarithm_bivector().coefficients_matrix, c, congruence=True)
        err += self._exp_back("rotor", rotor.base_space, rotor)
        err += self._exp_back("orotor", space, orotor)
        return err

    def _exp_back(self, label: str, space, similitude) -> float:
        try:
            logarithm = similitude.get_logarithm_matrix()
        except Exception:  # noqa: BLE001
            return self.checks.guard(f"exp(log) round trip of {label}", lambda: 0.0)
        return self.checks.guard(f"exp(log) round trip of {label}", lambda: relative_deviation(
            space.exp_of_isometry_generator_core(logarithm), similitude.get_isometry_matrix()))

    # -- 7. Index-defined results ---------------------------------------------------------------------------------------------

    def run_index_benchmark(self) -> None:
        self._run_section("Index-Defined Results vs Witt (bit mismatches, same numbers)",
                          lambda i: self._index_errors(self.canonical_space, i),
                          lambda i: self._index_errors(self.sylvester_space, i))

    def _index_errors(self, space, inputs: SimilitudeInputs) -> float:
        k = self.checks
        numbers = inputs.same_numbers_normals
        scale = float(inputs.a.scaling_factor)
        w = self.witt_space.similitude(numbers, scale)
        o = space.similitude(numbers, scale)
        err = 0.0
        err += bit_mismatches(o.get_reflection_vectors_matrix(), w.get_reflection_vectors_matrix())
        if o.count != w.count:
            err += 1.0 + max(o.count, w.count)
        # B9: the matrix comparison above already covers every o[i] vs w[i]
        # (get_reflection_vector(i) and __getitem__(i) return the same column, so
        # counting them again triple-counted the same data).
        err += k.same("o.Count == w.Count", lambda: o.count == w.count)
        err += k.same("o.SpaceDimensions == w.SpaceDimensions", lambda: o.space_dimensions == w.space_dimensions)
        err += k.same("o.ScalingFactor == w.ScalingFactor", lambda: o.scaling_factor == w.scaling_factor)
        err += k.same("o.IsProperRotation == w.IsProperRotation", lambda: o.is_proper_rotation == w.is_proper_rotation)
        return err

    # -- shared driver, inputs ----------------------------------------------------------------------------------------------

    def _similitude(self, check: str, ref: Callable, other: Callable, c: CoordinateFrame) -> float:
        return self.checks._pair(check, ref, other, lambda e, a: _similitude_mismatch(a, e, c))

    def _identity_map(self, check: str, factory: Callable) -> float:
        try:
            matrix = np.asarray(factory(), dtype=float)
        except Exception:  # noqa: BLE001
            return self.checks.guard(check, lambda: 1.0)
        return self.checks.guard(check, lambda: relative_deviation(matrix, np.eye(matrix.shape[0])))

    def _run_section(self, title: str, canonical: Callable, sylvester: Callable) -> None:
        names = ("Canonical", "Sylvester")
        statistics = PerSpaceStatistics(names)
        worst: dict[str, dict[str, float]] = {name: {} for name in names}
        for trial in range(self.trials):
            try:
                inputs = self._draw_inputs(trial % (self.dimensions + 2))
            except Exception:  # noqa: BLE001
                statistics.add_all(10.0)
                continue
            for name, errors in (("Canonical", canonical), ("Sylvester", sylvester)):
                statistics[name].add(self.checks.run_representation(errors, inputs, worst[name],
                                                                    self.display_tolerance))
        self.print_results(title, statistics)
        print_flagged_checks(self.out, worst, self.display_tolerance)

    def _draw_inputs(self, reflections_count: int) -> SimilitudeInputs:
        n = self.dimensions
        r = self._random
        a = self._random_similitude(reflections_count, self._random_scale())
        b = self._random_similitude(r.next(n + 2), self._random_scale())
        rotor_count = 2 * r.next(n // 2 + 1)
        rotor = self._random_rotor(rotor_count, 0.5 + 1.5 * r.next_double())
        zero_scale = self.witt_space.similitude(a.get_reflection_vectors_matrix(), 0.0)
        subspace = self._random_blade(r.next(n + 1), self._random_scale())
        invariant = self._invariant_subspace_of(a)
        bivector = self.witt_space.bivector_from_coefficients_matrix(self._random_skew_matrix())
        ambient = r.real_vector(n)
        normal = self._non_null_column()[0]
        null_normal = self._null_normal_vector()
        columns = r.real_matrix(n, min(n, 3))
        same_numbers = self._same_numbers_normals(r.next(n + 2))
        scale = self._random_scale()
        index = r.next(max(1, a.count))
        return SimilitudeInputs(a, b, rotor, zero_scale, subspace, invariant, bivector, ambient, normal, null_normal,
                                columns, same_numbers, scale, index)

    def _random_similitude(self, count: int, scale: float):
        normals = np.zeros((self.dimensions, count))
        for i in range(count):
            normals[:, i] = self._non_null_column()[0]
        return self.witt_space.similitude(normals, scale)

    def _random_rotor(self, count: int, scale: float):
        normals = np.zeros((self.dimensions, count))
        column = 0
        for _ in range(count // 2):
            negative = self._random.next(2) == 1
            normals[:, column] = self._non_null_column_of_sign(negative)[0]
            column += 1
            normals[:, column] = self._non_null_column_of_sign(negative)[0]
            column += 1
        return self.witt_space.similitude(normals, scale)

    def _random_scale(self) -> float:
        sign = -1.0 if self._random.next(2) == 0 else 1.0
        return sign * (0.5 + 1.5 * self._random.next_double())

    def _random_skew_matrix(self) -> np.ndarray:
        m = self._random.real_matrix(self.dimensions, self.dimensions)
        return m - m.T

    def _non_null_column_of_sign(self, negative: bool):
        if self.witt_space.null_pair_count == 0:
            # B8: definite Witt metric: every non-null vector has the same norm
            # sign (positive for Euclidean, negative for anti-Euclidean), so an
            # opposite-sign draw cannot exist. Return one column immediately
            # instead of burning 1000 draws per call.
            return self._non_null_column()
        for _ in range(1000):
            column = self._non_null_column()
            if negative == (column[1] < 0.0):
                return column
        return self._non_null_column()

    def _norm_sq(self, space, vector) -> float:
        try:
            return float(space.subspace(_column_matrix(vector), 1.0, False).weighted_metric_gram_matrix[0, 0])
        except Exception:  # noqa: BLE001
            return math.nan

    def _witt_norm_sq(self, vector) -> float:
        return self._norm_sq(self.witt_space, vector)

    def _canonical_norm_sq(self, vector) -> float:
        return self._norm_sq(self.canonical_space, vector)

    def _non_null_column(self):
        n = self.dimensions
        for _ in range(1000):
            v = self._random.real_vector(n)
            q = self._witt_norm_sq(v)
            euclidean = float(np.dot(v, v))
            if math.isfinite(q) and abs(q) >= MIN_NORM_RATIO * euclidean:
                return v, q
        fallback = self._random.real_vector(n)
        return fallback, self._witt_norm_sq(fallback)

    def _null_normal_vector(self) -> Optional[np.ndarray]:
        if self.witt_space.null_pair_count == 0:
            return None          # B8: definite metrics have no non-zero null vectors
        v1, q1 = self._non_null_column_of_sign(False)
        v2, q2 = self._non_null_column_of_sign(True)
        if q1 * q2 >= 0.0:
            return None
        c = 0.5 * (self._witt_norm_sq(v1 + v2) - q1 - q2)
        discriminant = c * c - q1 * q2
        if not discriminant > 0.0:
            return None
        root = math.sqrt(discriminant)
        u1 = v1 + ((-c + root) / q2) * v2
        u2 = v1 + ((-c - root) / q2) * v2
        u = u1 if abs(self._witt_norm_sq(u1)) <= abs(self._witt_norm_sq(u2)) else u2
        norm_sq = self._witt_norm_sq(u)
        euclidean = float(np.dot(u, u))
        return u if math.isfinite(norm_sq) and abs(norm_sq) <= 1e-8 * euclidean else None

    def _same_numbers_normals(self, count: int) -> np.ndarray:
        n = self.dimensions
        normals = np.zeros((n, count))
        i = 0
        while i < count:
            column = self._random.real_vector(n)
            euclidean = float(np.dot(column, column))
            if (abs(self._witt_norm_sq(column)) < 1e-6 * euclidean
                    or abs(self._canonical_norm_sq(column)) < 1e-6 * euclidean):
                continue
            normals[:, i] = column
            i += 1
        return normals

    def _invariant_subspace_of(self, similitude):
        try:
            for subspace in similitude.get_standard_eigenspaces().values():
                if subspace.subspace_dimensions > 0:
                    return subspace
        except Exception:  # noqa: BLE001
            pass
        return self.witt_space.subspace(np.eye(self.dimensions), 1.0, True)

    def _random_blade(self, grade: int, weight: float):
        ws = self.witt_space
        if grade == 0:
            return ws.scalar(weight)
        q = self._random.orthogonal_matrix(self.dimensions, grade)
        if grade == self.dimensions:
            return ws.subspace(q, weight, True)
        for _ in range(1000):
            gram = q.T @ np.asarray(ws.get_metric_weighted_column_vectors(q), dtype=float)
            if np.linalg.svd(gram, compute_uv=False)[-1] >= MIN_GRAM_RATIO:
                break
            q = self._random.orthogonal_matrix(self.dimensions, grade)
        return ws.subspace(q, weight, True)


def _threw(fn: Callable) -> bool:
    try:
        fn()
        return False
    except Exception:  # noqa: BLE001
        return True
