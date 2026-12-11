"""Oracle accuracy evaluator for the shared space API (port of ``Spaces/SpacesAccuracyEvaluator.cs``).

WittQuadraticSpace, SylvesterQuadraticSpace and CanonicalQuadraticSpace are contestants on equal terms;
EuclideanQuadraticSpace joins them for the Euclidean metric only. Each contestant is scored against a double-double
oracle that evaluates the defining formula of every operation. Each trial defines its exact problem in a home frame that
alternates between Witt and canonical coordinates; every contestant receives the problem rounded once into its own
coordinates. Strata: generic, near-threshold and wide-range inputs.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.quadratic import QuadraticSpace
from ..spaces.quadratic_base import QuadraticSpaceBase
from ..spaces.sylvester import SylvesterQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from .dd import DDMatrix, ONE, ZERO, ctx, dd, from_complex, hi
from .evaluator_base import EPS, AccuracyEvaluatorBase
from .harness import (
    BladeValue, Contestant, DecisionValue, EigenEntry, EigenOracle, EigenSetValue, EigenTruth, LogarithmValue,
    MatrixValue, Operation, OperationKind, OracleFrame, OracleKernels, OracleValue, ResidualValue, ScalarValue,
    Score, SpanValue, StorageValue, TextValue, UndefinedValue,
)
from .oracle_common import (
    COLUMNS, FIXED, MAP, PLUCKER, SCALAR, SKEW, ProblemRecord, basis_of, blade, blade_list, column_dd,
    condition_number, configuration_name_of, decision, dot, exact_hadamard, flags, get, get_witt_configurations, mat,
    norm_sq, num, outer_product, property_truth, reflect, rng, skew_real, unit_columns, vec, versor,
)
from .random import CsRandom

_KINDS = {
    "stratum": FIXED, "u": COLUMNS, "v": COLUMNS, "nullish": COLUMNS, "columns": COLUMNS, "frame_a": COLUMNS,
    "frame_b": COLUMNS, "frame_weights": FIXED, "sub_a": COLUMNS, "sub_b": COLUMNS, "sub_weights": FIXED,
    "coefficients": SKEW, "generator": MAP, "rotor": MAP, "reflections": MAP, "reflection_count": FIXED,
    "dense": MAP, "test_isometry": MAP, "test_skew": MAP, "test_basis": COLUMNS, "test_basis_strict": FIXED,
    "test_euclidean_basis": COLUMNS, "similarity": MAP, "orthogonal": MAP, "scale": SCALAR, "weight": SCALAR,
    "plucker": PLUCKER, "plucker_grade": FIXED, "euclidean_normal": COLUMNS, "plane_u": COLUMNS, "plane_v": COLUMNS,
    "simple_bivector": SKEW, "seed": FIXED, "index": FIXED, "index2": FIXED, "random_grade": FIXED,
    "random_reflections": FIXED,
}
_VECTORS = ("u", "v", "nullish", "euclidean_normal", "plane_u", "plane_v")

GENERIC_NORM_RATIO = 0.1


class SpaceTolerances:
    def __init__(self, zero, geometric, equivalence, rank, metric_check, positive, negative):
        self.zero = zero
        self.geometric = geometric
        self.equivalence = equivalence
        self.rank = rank
        self.metric_check = metric_check
        self.positive = positive
        self.negative = negative


# ---------------------------------------------------------------------------------------------------------------------
# Oracle kernels: the library's decisive quantities, evaluated in double-double
# ---------------------------------------------------------------------------------------------------------------------


def gram_quantity(metric: DDMatrix, mu: float, a: DDMatrix, sign: float) -> float:
    """GramMatchesMetric(A, sign): max over j ≤ i of |(AᵀMA)_ij − sign·M_ij| / max(|sign·M_ij|, μ‖a_i‖‖a_j‖)."""
    gram = a.transpose() * (metric * a)
    norms = [a.column(j).norm for j in range(a.columns)]
    s = dd(sign)
    q = 0.0
    for i in range(a.columns):
        for j in range(i + 1):
            target = sign * float(metric[i, j])
            difference = float(abs(gram[i, j] - s * metric[i, j]))
            scale = max(abs(target), mu * norms[i] * norms[j])
            q = max(q, difference / scale if scale > 0.0 else (math.inf if difference > 0.0 else 0.0))
    return q


def column_gram_quantity(metric: DDMatrix, mu: float, b: DDMatrix, pseudo: bool) -> float:
    """CheckColumnGram (pseudo or strict)."""
    gram = b.transpose() * (metric * b)
    norms = [b.column(j).norm for j in range(b.columns)]
    q = 0.0
    for i in range(b.columns):
        g = gram[i, i]
        size_sq = mu * norms[i] * norms[i]
        unit = float(abs(abs(g) - ONE)) / max(1.0, size_sq)
        if pseudo:
            null_ratio = float(abs(g)) / size_sq if size_sq > 0.0 else 0.0
            diagonal = min(null_ratio, unit)
        else:
            diagonal = float(abs(g - ONE)) / max(1.0, size_sq)
        q = max(q, diagonal)
        for j in range(i):
            scale = mu * norms[i] * norms[j]
            off = float(abs(gram[i, j]))
            q = max(q, off / scale if scale > 0.0 else (math.inf if off > 0.0 else 0.0))
    return q


def skew_quantity(metric: DDMatrix, l: DDMatrix) -> float:
    """IsMetricSkewSymmetric: K = M·L, max over i ≤ j of |K_ij + K_ji| / max|K|."""
    k = metric * l
    scale = k.max_abs()
    if scale == 0.0:
        return 0.0
    q = 0.0
    for j in range(k.columns):
        for i in range(j + 1):
            q = max(q, float(abs(k[i, j] + k[j, i])) / scale)
    return q


def similarity_fit(metric: DDMatrix, a: DDMatrix):
    """σ = ⟨AᵀMA, M⟩_F/‖M‖²_F and the residual ‖AᵀMA − σM‖_F."""
    g = a.transpose() * (metric * a)
    inner = ZERO
    metric_sq = ZERO
    for j in range(g.columns):
        for i in range(g.rows):
            inner += g[i, j] * metric[i, j]
            metric_sq += metric[i, j] * metric[i, j]
    sigma = ONE if metric_sq == 0 else inner / metric_sq
    return sigma, (g - metric.scale(sigma)).frobenius_norm()


def similarity_quantity(metric: DDMatrix, mu: float, a: DDMatrix) -> float:
    sigma, residual = similarity_fit(metric, a)
    norm_a = a.norm
    scale = max(abs(float(sigma)) * metric.norm, mu * norm_a * norm_a)
    return float(residual) / scale if scale > 0.0 else math.inf


def scale_squared(p, a: DDMatrix):
    """EstimateSimilarityScaleSquared: tr(M⁻¹·AᵀMA)/n."""
    product = p.frame.metric_inverse * (a.transpose() * (p.m * a))
    trace = ZERO
    for i in range(p.n):
        trace += product[i, i]
    return trace / dd(p.n)


def real_logarithm_exists(eigen: list[EigenTruth]):
    """Culver's criterion: every negative real eigenvalue needs an even multiplicity (semisimple)."""
    exists, ambiguous = True, False
    for e in eigen:
        if float(e.lam.real) >= 0.0:
            continue
        if e.ambiguous:
            ambiguous = True
            continue
        if e.is_real:
            if e.algebraic != e.geometric:
                ambiguous = True
            elif e.algebraic % 2 != 0:
                exists = False
        elif abs(float(e.lam.imag)) <= 1e-8 * float(abs(e.lam)):
            ambiguous = True
    return exists, ambiguous


def rotor_log_truth(p, coefficients: bool) -> OracleValue:
    eigen = p.eigen_rotor
    exists, ambiguous = real_logarithm_exists(eigen)
    if not exists:
        return UndefinedValue("no real logarithm (Culver)", ambiguous)
    target = None
    if not any(e.is_real and hi(e.lam.real) < 0.0 for e in eigen):
        log = DDMatrix.principal_log(p.rotor)
        target = log * p.frame.metric_inverse if coefficients else log
    return LogarithmValue(p.rotor, target, p.m if coefficients else None).with_domain_ambiguous(ambiguous)


def euclidean_hyperplane(normal: DDMatrix, weight) -> BladeValue:
    n = normal.rows
    q = normal.append(DDMatrix.identity(n)).orthonormalize()
    basis = q.sub_columns(1, n - 1)
    return BladeValue.from_basis(basis, weight * ctx.sqrt(dot(normal, normal)), unoriented=True)


def blade_of_simple_bivector(c: DDMatrix) -> BladeValue:
    n = c.rows
    plucker = []
    for mask in OracleKernels.subsets(n, 2):
        idx = OracleKernels.mask_indices(mask)
        plucker.append(c[idx[0], idx[1]])
    return BladeValue(n, 2, plucker)


def k_vector_count(n: int, k: int) -> int:
    return math.comb(n, k)


def unresolved(e: EigenTruth, matrix_norm: float) -> bool:
    return 100.0 * EPS * matrix_norm > EigenSetValue.MATCH_TOLERANCE * max(1.0, float(abs(e.lam)))


def standard_set(eigen: list[EigenTruth], matrix: DDMatrix) -> EigenSetValue:
    norm = matrix.norm
    return EigenSetValue([EigenEntry(e.lam, e.standard, e.ambiguous or unresolved(e, norm)) for e in eigen])


def generalized_set(eigen: list[EigenTruth], matrix: DDMatrix) -> EigenSetValue:
    norm = matrix.norm
    return EigenSetValue([EigenEntry(e.lam, e.generalized, e.ambiguous or unresolved(e, norm)) for e in eigen])


def full_rank_by_library_rule(p, columns: DDMatrix) -> bool:
    """The library's orthonormalisation rule for Subspace(basis, w, false), with a factor-100 margin."""
    k = columns.columns
    if k == 0:
        return True
    if k == 1:
        return columns.norm > 100.0 * p.tol.zero
    diagonal = []
    q: list[DDMatrix] = []
    for j in range(k):
        v = columns.column(j)
        for _ in range(2):
            for qi in q:
                v = v - qi.scale((qi.transpose() * v)[0, 0])
        norm = v.frobenius_norm()
        diagonal.append(float(norm))
        if norm == 0:
            return False
        q.append(v.map(lambda z, norm=norm: z / norm))
    threshold = max(p.tol.rank * max(diagonal), p.tol.rank)
    return all(d > 100.0 * threshold for d in diagonal)


def map_residual(p, actual: OracleValue, a: DDMatrix, b: DDMatrix, proper: bool, span_only: bool) -> Score:
    if not isinstance(actual, MatrixValue):
        return Score(math.inf, f"unexpected output type {type(actual).__name__}")
    r = actual.matrix
    if r.rows != p.n or r.columns != p.n:
        return Score(math.inf, f"shape {r.rows}×{r.columns}")
    if not r.is_finite():
        return Score(math.inf, "non-finite result")
    if proper and hi(r.determinant()) < 0.0:
        return Score(math.inf, "improper (det < 0) where a rotation is required")
    norm_r = r.norm
    isometry = (r.transpose() * (p.m * r) - p.m).norm / (p.mu * max(1.0, norm_r * norm_r))
    image = r * a
    fit = DDMatrix.span_distance(image, b) if span_only else (image - b).norm / max(b.norm, 1e-300)
    return Score(max(isometry, fit))


# ---------------------------------------------------------------------------------------------------------------------
# The evaluator
# ---------------------------------------------------------------------------------------------------------------------


class SpacesAccuracyEvaluator(AccuracyEvaluatorBase):
    STRATA = ("generic", "near-threshold", "wide-range")

    @staticmethod
    def get_spaces(min_dim: int, max_dim: int):
        return get_witt_configurations(min_dim, max_dim)

    @classmethod
    def run_full_benchmarks(cls, trials: int = 200, seed: int = 42, min_dimensions: int = 2, max_dimensions: int = 7,
                            csv_path: Optional[str] = None, out=print) -> list["SpacesAccuracyEvaluator"]:
        evaluators = []
        first = True
        for name, space in cls.get_spaces(min_dimensions, max_dimensions):
            e = cls(space, name, trials, seed)
            e.csv_path = csv_path
            e.out = out
            if first:
                e.print_coverage()
                first = False
            e.run()
            evaluators.append(e)
        return evaluators

    def __init__(self, witt_space: WittQuadraticSpace, space_name: str = "", trials: int = 200, seed: int = 42):
        super().__init__("Spaces", configuration_name_of(witt_space, space_name), witt_space.dimensions, trials, seed)
        self.witt_space = witt_space
        self.canonical_space = witt_space.to_canonical_space()
        self.sylvester_space = witt_space.to_sylvester_space()

        n = self.dimensions
        identity = np.eye(n)
        witt_metric_d = np.asarray(witt_space.get_metric_weighted_column_vectors(identity), dtype=float)
        canonical_metric_d = np.asarray(self.canonical_space.get_metric_weighted_column_vectors(identity), dtype=float)
        witt_metric = DDMatrix.from_real(witt_metric_d)
        canonical_metric = DDMatrix.from_real(canonical_metric_d)
        hadamard = exact_hadamard(np.asarray(witt_space.get_hadamard_matrix(), dtype=float))

        self.witt_frame = OracleFrame("Witt", witt_metric, DDMatrix.identity(n))
        self.canonical_frame = OracleFrame("canonical", canonical_metric, hadamard)

        self.startup_notes: list[str] = []
        frame_defect = DDMatrix.relative_distance(hadamard.transpose() * witt_metric * hadamard, canonical_metric)
        if frame_defect > 1e-28:
            self.startup_notes.append(f"[{self.configuration_name}] warning: Hᵀ·M_W·H differs from M_C by "
                                      f"{frame_defect:.3E} (relative).")
        sylvester_metric = DDMatrix.from_real(self.sylvester_space.get_metric_weighted_column_vectors(identity))
        sylvester_defect = DDMatrix.relative_distance(sylvester_metric, witt_metric)
        if sylvester_defect > 0.0:
            self.startup_notes.append(f"[{self.configuration_name}] note: the Sylvester metric differs from the Witt "
                                      f"metric by {sylvester_defect:.3E} (relative); this rounding is charged to "
                                      "Sylvester's algorithmic error.")

        self._canonical_diagonal = [float(canonical_metric_d[i, i]) for i in range(n)]
        positive = sum(1 for d in self._canonical_diagonal if d > 0.0)
        negative = sum(1 for d in self._canonical_diagonal if d < 0.0)
        t = witt_space.tolerances
        self._tol = SpaceTolerances(t.zero, t.geometric, t.equivalence, t.rank, witt_space.metric_check_tolerance,
                                    positive, negative)

        self._contestants = [
            Contestant("Witt", "W", self.witt_frame, witt_space),
            Contestant("Sylvester", "S", self.witt_frame, self.sylvester_space),
            Contestant("Canonical", "C", self.canonical_frame, self.canonical_space),
        ]
        self.euclidean_space = None
        if self.is_euclidean_signature:
            self.euclidean_space = EuclideanQuadraticSpace.euclidean(n, witt_space.tolerances)
            euclidean_metric = DDMatrix.from_real(self.euclidean_space.get_metric_weighted_column_vectors(identity))
            d = DDMatrix.relative_distance(euclidean_metric, witt_metric)
            if d > 1e-28:
                self.startup_notes.append(f"[{self.configuration_name}] warning: the Euclidean metric differs from "
                                          f"the Witt metric by {d:.3E} (relative).")
            self._contestants.append(Contestant("Euclidean", "E", self.witt_frame, self.euclidean_space))
        self._catalog = self._build_catalog()

    # -- configuration ----------------------------------------------------------------------------------------------

    @property
    def has_positive(self) -> bool:
        return self._tol.positive > 0

    @property
    def is_indefinite(self) -> bool:
        return self._tol.positive > 0 and self._tol.negative > 0

    @property
    def is_euclidean_signature(self) -> bool:
        return self._tol.negative == 0

    @property
    def contestants(self):
        return self._contestants

    @property
    def home_frames(self):
        return [self.witt_frame, self.canonical_frame]

    @property
    def strata(self):
        return self.STRATA

    @property
    def catalog(self):
        return self._catalog

    @property
    def covered_api_types(self):
        return [QuadraticSpaceBase, QuadraticSpace]

    def run(self) -> None:
        for note in self.startup_notes:
            self.out(note)
        super().run()

    # -- null decision ------------------------------------------------------------------------------------------------

    def null_decision(self, p, v: DDMatrix) -> DecisionValue:
        size_sq = float(dot(v, v))
        zero_sq = p.tol.zero * p.tol.zero
        if self.is_euclidean_signature:
            return DecisionValue(size_sq <= zero_sq, size_sq, zero_sq)
        if size_sq <= zero_sq:
            return DecisionValue(True, size_sq, zero_sq)
        ratio = float(abs(norm_sq(p.m, v))) / (p.mu * size_sq)
        decision_ = ratio <= p.tol.equivalence
        ambiguous = (not decision_) and size_sq <= 100.0 * zero_sq
        return DecisionValue(decision_, ratio, p.tol.equivalence, ambiguous)

    # -- generation ---------------------------------------------------------------------------------------------------

    def _uniform(self, random: CsRandom) -> np.ndarray:
        return np.array([2.0 * random.next_double() - 1.0 for _ in range(self.dimensions)])

    def _uniform_matrix(self, random: CsRandom, columns: int) -> np.ndarray:
        m = np.zeros((self.dimensions, columns))
        for j in range(columns):
            m[:, j] = self._uniform(random)
        return m

    @staticmethod
    def _power_of_ten(random: CsRandom, max_exponent: float) -> float:
        return 10.0 ** (max_exponent * (2.0 * random.next_double() - 1.0))

    @staticmethod
    def _weight(random: CsRandom) -> float:
        return 0.5 + 1.5 * random.next_double()

    def _scale(self, random: CsRandom, stratum: int) -> float:
        magnitude = self._power_of_ten(random, 20.0) if stratum == 2 else self._weight(random)
        return magnitude if random.next(2) == 0 else -magnitude

    @staticmethod
    def _wide_scale(random: CsRandom, max_exponent: float) -> float:
        return 10.0 ** (-6.0 + (max_exponent + 6.0) * random.next_double())

    @staticmethod
    def _norm_ratio(frame: OracleFrame, vector: np.ndarray) -> float:
        v = DDMatrix.from_vector(vector)
        e = dot(v, v)
        return 0.0 if e == 0 else float(norm_sq(frame.metric, v) / e)

    def _generic_normal(self, random: CsRandom, frame: OracleFrame, sign: int) -> np.ndarray:
        for _ in range(5000):
            v = self._uniform(random)
            ratio = self._norm_ratio(frame, v)
            if sign != 0 and np.sign(ratio) != sign:
                continue
            if abs(ratio) >= GENERIC_NORM_RATIO:
                return v
        raise RuntimeError("Could not draw a generic normal.")

    def _null_direction(self, random: CsRandom, frame: OracleFrame) -> DDMatrix:
        a = DDMatrix.from_vector(self._generic_normal(random, frame, +1))
        b = DDMatrix.from_vector(self._generic_normal(random, frame, -1))
        qa = norm_sq(frame.metric, a)
        qb = norm_sq(frame.metric, b)
        c = (a.transpose() * (frame.metric * b))[0, 0]
        t = (-c + ctx.sqrt(c * c - qa * qb)) / qb
        return a + b.scale(t)

    @staticmethod
    def _tune(x0: DDMatrix, e: DDMatrix, quantity: Callable[[DDMatrix], float], target: float) -> DDMatrix:
        delta = target
        x = x0 + e.scale(dd(delta))
        for _ in range(8):
            value = quantity(x)
            if not (value > 0.0) or not math.isfinite(value):
                break
            ratio = target / value
            delta *= ratio
            x = x0 + e.scale(dd(delta))
            if abs(ratio - 1.0) < 1e-3:
                break
        return x

    def _normal(self, random: CsRandom, frame: OracleFrame, stratum: int) -> np.ndarray:
        if stratum == 1 and self.is_indefinite:
            x = self._null_direction(random, frame)
            e = DDMatrix.from_vector(self._uniform(random))
            target = 10.0 ** (-6.0 + 3.0 * random.next_double())
            f = dd(x.norm / e.norm)
            v = self._tune(x, e.map(lambda z: z * f),
                           lambda m: abs(self._norm_ratio(frame, m.to_real_vector())), target)
            return v.to_real_vector()
        return self._generic_normal(random, frame, 0)

    def _direction(self, random: CsRandom, reference: DDMatrix) -> DDMatrix:
        e = DDMatrix.from_real(self._uniform_matrix(random, reference.columns))
        f = dd(reference.norm / e.norm)
        return e.map(lambda z: z * f)

    def _near_target(self, random: CsRandom, threshold: float) -> float:
        return threshold * self._power_of_ten(random, 1.5)

    @staticmethod
    def _orthonormal(columns: np.ndarray) -> np.ndarray:
        result = np.array(columns, dtype=float, copy=True)
        for j in range(result.shape[1]):
            v = result[:, j].copy()
            for _ in range(2):
                for i in range(j):
                    q = result[:, i]
                    v = v - float(q @ v) * q
            result[:, j] = v / np.linalg.norm(v)
        return result

    def generate(self, random: CsRandom, home: OracleFrame, stratum: int):
        n = self.dimensions
        m = home.metric
        mu = home.metric_entry_scale
        tol = self._tol

        u = self._uniform(random)
        v = self._uniform(random)
        columns = self._uniform_matrix(random, min(n, 3))
        if stratum == 2:
            vector_scale = self._wide_scale(random, 60.0)
            u = u * vector_scale
            v = v * vector_scale
            columns = columns * self._wide_scale(random, 50.0)

        if self.is_indefinite:
            if stratum == 0:
                nullish = (self._null_direction(random, home) if random.next(2) == 0
                           else DDMatrix.from_vector(self._generic_normal(random, home, 0)))
            elif stratum == 1:
                nullish = self._tune_null(random, home)
            else:
                base = (self._null_direction(random, home) if random.next(2) == 0
                        else DDMatrix.from_vector(self._generic_normal(random, home, 0)))
                f = dd(self._power_of_ten(random, 100.0))
                nullish = base.map(lambda z: z * f)
        else:
            g = DDMatrix.from_vector(self._uniform(random))
            size = 1.0 if stratum == 0 else (self._near_target(random, tol.zero) if stratum == 1
                                             else self._power_of_ten(random, 100.0))
            f = dd(size / g.norm)
            nullish = g.map(lambda z: z * f)

        coefficient_scale = 1.0 / math.sqrt(n) * (10.0 ** (-8.0 * random.next_double()) if stratum == 2 else 1.0)
        coefficients = skew_real(self._uniform_matrix(random, n) * coefficient_scale)
        coefficients_dd = DDMatrix.from_real(coefficients)
        generator = coefficients_dd * m
        rotor = DDMatrix.exp(generator)

        frame_a = self._uniform_matrix(random, n)
        if stratum == 2:
            frame_a = frame_a * self._wide_scale(random, 50.0)
        frame_b = rotor * DDMatrix.from_real(frame_a)
        sub_grade = 1 + random.next(max(1, n - 1))
        sub_a = self._uniform_matrix(random, sub_grade)
        if stratum == 2:
            sub_a = sub_a * self._wide_scale(random, 50.0)
        sub_b = rotor * DDMatrix.from_real(sub_a)
        frame_weights = [self._weight(random) for _ in range(n)]
        sub_weights = [self._weight(random) for _ in range(sub_grade)]

        reflection_count = 1 + random.next(n + 1)
        normals = np.zeros((n, reflection_count))
        for j in range(reflection_count):
            normals[:, j] = self._normal(random, home, stratum)
        reflections = versor(m, DDMatrix.from_real(normals), DDMatrix.identity(n))

        dense = DDMatrix.from_real(self._uniform_matrix(random, n))

        if stratum == 0:
            test_isometry = reflections if random.next(2) == 0 else dense
        elif stratum == 1:
            test_isometry = self._tune(reflections, self._direction(random, reflections),
                                       lambda x: gram_quantity(m, mu, x, +1.0),
                                       self._near_target(random, tol.metric_check))
        else:
            test_isometry = reflections.scale(dd(self._power_of_ten(random, 20.0)))

        if stratum == 0:
            test_skew = generator if random.next(2) == 0 else dense
        elif stratum == 1:
            test_skew = self._tune(generator, self._direction(random, generator), lambda x: skew_quantity(m, x),
                                   self._near_target(random, tol.zero))
        else:
            test_skew = generator.scale(dd(self._power_of_ten(random, 100.0)))

        strict = self.has_positive and random.next(2) == 0
        candidates = [i for i in range(n) if not strict or self._canonical_diagonal[i] > 0.0]
        basis_grade = 1 + random.next(len(candidates))
        keyed = sorted(((random.next(), i) for i in candidates), key=lambda t: t[0])
        chosen = sorted(i for _, i in keyed[:basis_grade])
        canonical_to_home = self.canonical_frame.transport_to(home)
        basis_columns = DDMatrix(n, basis_grade)
        for j in range(basis_grade):
            for i in range(n):
                basis_columns.a[i, j] = canonical_to_home[i, chosen[j]]
        test_basis = reflections * basis_columns
        if stratum == 1:
            test_basis = self._tune(test_basis, self._direction(random, test_basis),
                                    lambda x: column_gram_quantity(m, mu, x, not strict),
                                    self._near_target(random, tol.metric_check))
        elif stratum == 2:
            test_basis = test_basis.scale(dd(self._power_of_ten(random, 20.0)))

        euclidean_grade = n if random.next(2) == 0 else 1 + random.next(n)
        euclidean_basis = DDMatrix.from_real(self._orthonormal(self._uniform_matrix(random, euclidean_grade)))
        if stratum == 1:
            ident = DDMatrix.identity(n)
            euclidean_basis = self._tune(euclidean_basis, self._direction(random, euclidean_basis),
                                         lambda x: column_gram_quantity(ident, 1.0, x, False),
                                         self._near_target(random, tol.metric_check))
        elif stratum == 2:
            euclidean_basis = euclidean_basis.scale(dd(self._power_of_ten(random, 20.0)))

        scale = self._scale(random, stratum)
        if stratum == 1:
            similarity = self._tune(reflections, self._direction(random, reflections),
                                    lambda x: similarity_quantity(m, mu, x),
                                    self._near_target(random, tol.metric_check)).scale(dd(scale))
        else:
            similarity = reflections.scale(dd(scale))

        blade_grade = random.next(n + 1)
        weight = self._scale(random, 0)
        blade_basis = DDMatrix.from_real(self._uniform_matrix(random, blade_grade))
        plucker = [float(z) for z in OracleKernels.plucker_coordinates(blade_basis, dd(weight))]

        euclidean_normal = self._uniform(random)
        if stratum == 2:
            euclidean_normal = euclidean_normal * self._wide_scale(random, 60.0)

        plane_u = self._uniform(random)
        plane_v = self._uniform(random)
        simple = outer_product(DDMatrix.from_vector(plane_u), DDMatrix.from_vector(plane_v))

        index = random.next(n)
        index2 = (index + 1 + random.next(n - 1)) % n

        values = dict(
            stratum=stratum, u=u, v=v, nullish=nullish.to_real_vector(), columns=columns, frame_a=frame_a,
            frame_b=frame_b.to_real(), frame_weights=frame_weights, sub_a=sub_a, sub_b=sub_b.to_real(),
            sub_weights=sub_weights, coefficients=coefficients, generator=generator.to_real(),
            rotor=rotor.to_real(), reflections=reflections.to_real(), reflection_count=reflection_count,
            dense=dense.to_real(), test_isometry=test_isometry.to_real(), test_skew=test_skew.to_real(),
            test_basis=test_basis.to_real(), test_basis_strict=strict,
            test_euclidean_basis=euclidean_basis.to_real(), similarity=similarity.to_real(),
            orthogonal=self._orthonormal(self._uniform_matrix(random, n)), scale=scale, weight=weight,
            plucker=np.array(plucker), plucker_grade=blade_grade, euclidean_normal=euclidean_normal,
            plane_u=plane_u, plane_v=plane_v, simple_bivector=skew_real(simple.to_real()), seed=random.next(),
            index=index, index2=index2, random_grade=random.next(n + 1), random_reflections=1 + random.next(n),
        )
        return ProblemRecord(_KINDS, values, vector_fields=_VECTORS)

    def _tune_null(self, r: CsRandom, frame: OracleFrame) -> DDMatrix:
        x = self._null_direction(r, frame)
        e = DDMatrix.from_vector(self._uniform(r))
        f = dd(x.norm / e.norm)
        e = e.map(lambda z: z * f)
        return self._tune(x, e, lambda y: float(abs(norm_sq(frame.metric, y))) / (frame.metric_entry_scale
                                                                                    * float(dot(y, y))),
                          self._near_target(r, self._tol.equivalence))

    def to_problem(self, x, frame):
        p = x.to_problem(frame, self._tol)
        return self._attach_eigen(p)

    @staticmethod
    def _attach_eigen(p):
        return p

    def transport(self, p, source, target):
        return p.transport(source, target, p.plucker_grade)

    def round(self, p):
        return p.round()

    def perturb(self, p, random, delta):
        return p.perturb(random, delta)

    # -- invocation helpers -------------------------------------------------------------------------------------------

    def _blade(self, s, unoriented=False):
        return blade(s, self.dimensions, unoriented)

    def _span(self, m) -> SpanValue:
        return SpanValue(DDMatrix.from_real(np.asarray(m, dtype=float)), False)

    @staticmethod
    def _bivector(b) -> MatrixValue:
        return mat(b.coefficients_matrix)

    @staticmethod
    def _similitude_map(k: Contestant, s) -> MatrixValue:
        normals = DDMatrix.from_real(np.asarray(s.get_reflection_vectors_matrix(), dtype=float))
        n = k.frame.metric.rows
        return MatrixValue(versor(k.frame.metric, normals, DDMatrix.identity(n)).scale(dd(float(s.scaling_factor))))

    def _eigen_dictionary(self, dictionary) -> EigenSetValue:
        return EigenSetValue([EigenEntry(from_complex(complex(key)), basis_of(value, self.dimensions), False)
                              for key, value in dictionary.items()])

    def _subspace_draw(self, s, grade: int) -> ScalarValue:
        if s.subspace_dimensions != grade or not math.isfinite(float(s.weight)):
            return ScalarValue(dd(math.inf))
        q = basis_of(s, self.dimensions)
        return ScalarValue(dd((q.transpose() * q - DDMatrix.identity(grade)).norm))

    @staticmethod
    def _isometry_defect(k: Contestant, q: DDMatrix) -> float:
        m = k.frame.metric
        norm = q.norm
        return (q.transpose() * (m * q) - m).norm / (k.frame.metric_entry_scale * max(1.0, norm * norm))

    def _plucker_terms(self, plucker, grade: int) -> dict:
        masks = OracleKernels.subsets(self.dimensions, grade)
        return {tuple(OracleKernels.mask_indices(mask)): float(plucker[i]) for i, mask in enumerate(masks)}

    # -- catalog -------------------------------------------------------------------------------------------------------

    def _build_catalog(self) -> list[Operation]:
        n = self.dimensions
        catalog: list[Operation] = []
        applies = TextValue("")

        def add(group, name, covers, invoke, oracle, kind=OperationKind.VALUE, across=False):
            catalog.append(Operation(name, group, list(covers), invoke, oracle, kind, across))

        def diagonal(m: DDMatrix) -> DDMatrix:
            d = DDMatrix(m.rows, 1)
            for i in range(m.rows):
                d.a[i, 0] = m[i, i]
            return d

        def is_diagonal_metric(m: DDMatrix) -> bool:
            for j in range(m.columns):
                for i in range(m.rows):
                    if i != j and m[i, j] != 0:
                        return False
            return True

        # ---- Metric data --------------------------------------------------------------------------------------------
        add("Metric data", "GetMetricMatrix", ["GetMetricMatrix"],
            lambda k, _: mat(k.space.get_metric_matrix()), lambda p: MatrixValue(p.m))
        add("Metric data", "GetMetricMatrixInverse", ["GetMetricMatrixInverse"],
            lambda k, _: mat(k.space.get_metric_matrix_inverse()), lambda p: MatrixValue(p.frame.metric_inverse))
        add("Metric data", "GetMetricMatrixDiagonal", ["GetMetricMatrixDiagonal"],
            lambda k, _: vec(k.space.get_metric_matrix_diagonal()), lambda p: MatrixValue(diagonal(p.m)))

        def metric_items(k, _):
            result = DDMatrix(n, n + 1)
            for j in range(n):
                for i in range(n):
                    result.a[i, j] = dd(float(k.space.metric_matrix_item(i, j)))
                result.a[j, n] = dd(float(k.space.metric_matrix_diagonal_item(j)))
            return MatrixValue(result)

        add("Metric data", "MetricMatrixItem and MetricMatrixDiagonalItem",
            ["MetricMatrixItem", "MetricMatrixDiagonalItem"], metric_items,
            lambda p: MatrixValue(p.m.append(diagonal(p.m))))

        add("Metric data", "Entry scale, rank, validity and dimensions",
            ["MetricEntryScale", "MetricRank", "IsValid", "Dimensions", "BaseGrassmannSpace"],
            lambda k, _: flags(get(k.space, "metric_entry_scale"), get(k.space, "metric_rank"),
                               get(k.space, "is_valid"), k.space.dimensions,
                               get(k.space, "base_grassmann_space").dimensions),
            lambda p: flags(p.mu, p.n, True, p.n, p.n), OperationKind.CONSISTENCY)

        def tolerances_flags(k, _):
            t = k.space.tolerances
            return flags(t.zero, t.geometric, t.equivalence, t.rank, get(k.space, "metric_check_tolerance"))

        add("Metric data", "Tolerances and MetricCheckTolerance", ["Tolerances", "MetricCheckTolerance"],
            tolerances_flags,
            lambda p: flags(p.tol.zero, p.tol.geometric, p.tol.equivalence, p.tol.rank, p.tol.metric_check),
            OperationKind.CONSISTENCY)

        def inverse_pseudoscalar_truth(p):
            weight = ONE / p.m.determinant()
            return ScalarValue(-weight if p.n % 4 in (2, 3) else weight)

        add("Metric data", "InversePseudoscalarWeight", ["InversePseudoscalarWeight"],
            lambda k, _: num(k.space.inverse_pseudoscalar_weight()), inverse_pseudoscalar_truth)

        def determinant_value(k, _):
            sign, log_abs, _value = get(k.space, "metric_matrix_determinant")
            return ScalarValue(dd(0.0 if sign == 0 else (1.0 if sign > 0 else -1.0) * math.exp(log_abs)))

        add("Metric data", "MetricMatrixDeterminant", ["MetricMatrixDeterminant"], determinant_value,
            lambda p: ScalarValue(p.m.determinant()))

        def determinant_inverse(k, _):
            _sign, _log_abs, value = get(k.space, "metric_matrix_determinant")
            return num(1.0 / value)

        add("Metric data", "MetricMatrixDeterminant (inverse value)", ["MetricMatrixDeterminant"],
            determinant_inverse, lambda p: ScalarValue(ONE / p.m.determinant()))

        def signature_truth(p):
            positive, negative = p.tol.positive, p.tol.negative
            degenerate = positive + negative < p.n            # B23: radical directions exist
            galilean = degenerate and negative == 0 and all(d > 0 for d in p.canonical_diagonal[:positive])
            return flags(degenerate, negative == 0, positive == 0, negative == 0 or positive == 0, negative == 0,
                         negative > 0, galilean, not degenerate)   # B23: pseudo-Euclidean == non-degenerate

        add("Metric data", "Signature flags",
            ["IsDegenerate", "IsPositiveDefinite", "IsNegativeDefinite", "IsDefinite", "IsEuclidean",
             "IsNonEuclidean", "IsGalilean", "IsPseudoEuclidean"],
            lambda k, _: flags(*(get(k.space, a) for a in (
                "is_degenerate", "is_positive_definite", "is_negative_definite", "is_definite", "is_euclidean",
                "is_non_euclidean", "is_galilean", "is_pseudo_euclidean"))),
            signature_truth, OperationKind.CONSISTENCY)

        def representation_truth(p):
            diag = is_diagonal_metric(p.m)
            minkowski = (diag and p.n > 0 and float(p.m[p.n - 1, p.n - 1]) == -1.0
                         and all(float(p.m[i, i]) == 1.0 for i in range(p.n - 1)))
            return flags(diag, not diag, diag and p.tol.negative > 0, minkowski)

        add("Metric data", "Representation flags",
            ["IsDiagonal", "IsNonDiagonal", "IsNonEuclideanDiagonal", "IsMinkowski"],
            lambda k, _: flags(*(get(k.space, a) for a in (
                "is_diagonal", "is_non_diagonal", "is_non_euclidean_diagonal", "is_minkowski"))),
            representation_truth, OperationKind.CONSISTENCY)

        def representation_tags(k, _):
            from ..spaces.quadratic_base import QuadraticSpaceMetricMatrixKind
            kind = get(k.space, "metric_matrix_kind")          # B24: use the computed values
            canonical = bool(get(k.space, "is_canonical"))
            return flags(kind is QuadraticSpaceMetricMatrixKind.DIAGONAL
                         or kind is QuadraticSpaceMetricMatrixKind.EUCLIDEAN, canonical)

        add("Metric data", "Representation tags (evaluated only)", ["MetricMatrixKind", "IsCanonical"],
            representation_tags, lambda _: flags(True, True), OperationKind.CONSISTENCY)

        add("Metric data", "IsSameMetric (itself)", ["IsSameMetric"],
            lambda k, _: flags(k.space.is_same_metric(k.space)), lambda _: flags(True), OperationKind.CONSISTENCY)

        def sylvester_spectrum(sylvester):
            metric = np.asarray(sylvester.get_metric_matrix(), dtype=float)
            values = np.sort(np.linalg.eigvalsh(metric))
            return MatrixValue(column_dd(values))

        canonical_spectrum = MatrixValue(column_dd(sorted(self._canonical_diagonal)))

        add("Metric data", "ToSylvesterSpace (metric spectrum)", ["ToSylvesterSpace"],
            lambda k, _: sylvester_spectrum(k.space.to_sylvester_space()), lambda _: canonical_spectrum)
        add("Metric data", "ToSylvesterSpace (orthogonal frame, metric spectrum)", ["ToSylvesterSpace"],
            lambda k, x: sylvester_spectrum(k.space.to_sylvester_space(x.orthogonal)), lambda _: canonical_spectrum)

        # ---- Kernels ------------------------------------------------------------------------------------------------
        add("Kernels", "InnerProduct", ["InnerProduct"],
            lambda k, x: num(k.space.inner_product(x.u, x.v)),
            lambda p: ScalarValue(dot(p.u, p.m * p.v), p.mu * p.u.norm * p.v.norm))
        add("Kernels", "NormSquared", ["NormSquared"],
            lambda k, x: num(k.space.norm_squared(x.u)),
            lambda p: ScalarValue(norm_sq(p.m, p.u), p.mu * p.u.norm * p.u.norm))
        add("Kernels", "NormSquared (null-test vector)", ["NormSquared"],
            lambda k, x: num(k.space.norm_squared(x.nullish)),
            lambda p: ScalarValue(norm_sq(p.m, p.nullish), p.mu * p.nullish.norm * p.nullish.norm))

        def distance_squared_truth(p):
            d = p.u - p.v
            return ScalarValue(norm_sq(p.m, d), p.mu * d.norm * d.norm)

        add("Kernels", "DistanceSquared", ["DistanceSquared"],
            lambda k, x: num(k.space.distance_squared(x.u, x.v)), distance_squared_truth)
        add("Kernels", "Norm", ["Norm"], lambda k, x: num(k.space.norm(x.u)),
            lambda p: ScalarValue(ctx.sqrt(abs(norm_sq(p.m, p.u)))))
        add("Kernels", "Distance", ["Distance"], lambda k, x: num(k.space.distance(x.u, x.v)),
            lambda p: ScalarValue(ctx.sqrt(abs(norm_sq(p.m, p.u - p.v)))))
        add("Kernels", "GetMetricWeightedVector", ["GetMetricWeightedVector"],
            lambda k, x: vec(k.space.get_metric_weighted_vector(x.u)),
            lambda p: MatrixValue(p.m * p.u, p.mu * p.u.norm))
        add("Kernels", "GetMetricWeightedColumnVectors", ["GetMetricWeightedColumnVectors"],
            lambda k, x: mat(k.space.get_metric_weighted_column_vectors(x.columns)),
            lambda p: MatrixValue(p.m * p.columns, p.mu * p.columns.norm))
        add("Kernels", "GetMetricGramMatrix", ["GetMetricGramMatrix"],
            lambda k, x: mat(k.space.get_metric_gram_matrix(x.columns)),
            lambda p: MatrixValue(p.columns.transpose() * (p.m * p.columns), p.mu * p.columns.norm ** 2))

        # ---- Bases and frames ---------------------------------------------------------------------------------------
        add("Bases", "BasisVector", ["BasisVector"],
            lambda k, x: StorageValue(np.asarray(k.space.basis_vector(x.index), dtype=float)),
            lambda p: StorageValue(unit_columns(p.n, p.index).to_column_major_array()), OperationKind.CONSISTENCY)

        def basis_column_vectors(k, x):
            a = np.asarray(k.space.basis_column_vectors(x.index, x.index2), dtype=float).ravel(order="F")
            b = np.asarray(k.space.basis_column_vectors(*[x.index2, x.index]), dtype=float).ravel(order="F")
            return StorageValue(np.concatenate([a, b]))

        add("Bases", "BasisColumnVectors (pair and list)", ["BasisColumnVectors"], basis_column_vectors,
            lambda p: StorageValue(np.concatenate([unit_columns(p.n, p.index, p.index2).to_column_major_array(),
                                                   unit_columns(p.n, p.index2, p.index).to_column_major_array()])),
            OperationKind.CONSISTENCY)

        def reciprocal_truth(p, frame: DDMatrix):
            gram = frame.transpose() * (p.m * frame)
            singular = np.linalg.svd(gram.to_real(), compute_uv=False)
            ratio = singular[-1] / singular[0] if singular[0] > 0.0 else 0.0
            if not (ratio > 100.0 * p.tol.rank):
                return None
            return MatrixValue(gram.solve(frame.transpose()).transpose())

        add("Bases", "GetReciprocalFrame (square frame)", ["GetReciprocalFrame"],
            lambda k, x: mat(k.space.get_reciprocal_frame(x.frame_a)), lambda p: reciprocal_truth(p, p.frame_a))
        add("Bases", "GetReciprocalFrame (columns)", ["GetReciprocalFrame"],
            lambda k, x: mat(k.space.get_reciprocal_frame(x.columns)), lambda p: reciprocal_truth(p, p.columns))

        def concatenate_truth(p):
            parts = []
            for v in (p.u, p.v):
                norm = v.norm
                if 1e-2 * p.tol.zero <= norm <= 1e2 * p.tol.zero:
                    return None
                if norm > p.tol.zero:
                    parts.append(v)
            basis = DDMatrix(p.n, 0)
            for part in parts:
                basis = basis.append(part)
            return SpanValue(basis, False)

        add("Bases", "ConcatenateBases", ["ConcatenateBases"],
            lambda k, x: self._span(k.space.concatenate_bases([k.space.vector(x.u, weight=1.0),
                                                               k.space.vector(x.v, weight=1.0)])),
            concatenate_truth)

        # ---- Decisions ----------------------------------------------------------------------------------------------
        add("Decisions", "IsNullVector", ["IsNullVector"],
            lambda k, x: decision(k.space.is_null_vector(x.nullish)), lambda p: self.null_decision(p, p.nullish),
            OperationKind.DECISION)

        def gram_decision(p, a, sign, euclidean=False):
            q = (gram_quantity(DDMatrix.identity(p.n), 1.0, a, sign) if euclidean
                 else gram_quantity(p.m, p.mu, a, sign))
            return DecisionValue(q <= p.tol.metric_check, q, p.tol.metric_check)

        add("Decisions", "IsMetricIsometry", ["IsMetricIsometry"],
            lambda k, x: decision(k.space.is_metric_isometry(x.test_isometry)),
            lambda p: gram_decision(p, p.test_isometry, +1.0), OperationKind.DECISION)
        add("Decisions", "IsIsometryMap", ["IsIsometryMap"],
            lambda k, x: decision(k.space.is_isometry_map(x.test_isometry)),
            lambda p: gram_decision(p, p.test_isometry, +1.0), OperationKind.DECISION)
        add("Decisions", "IsAntiIsometryMap", ["IsAntiIsometryMap"],
            lambda k, x: decision(k.space.is_anti_isometry_map(x.test_isometry)),
            lambda p: gram_decision(p, p.test_isometry, -1.0), OperationKind.DECISION)
        add("Decisions", "GramMatchesEuclidean", ["GramMatchesEuclidean"],
            lambda k, x: decision(k.space.gram_matches_euclidean(x.test_euclidean_basis, 1.0)),
            lambda p: (gram_decision(p, p.test_euclidean_basis, +1.0, True)
                       if p.test_euclidean_basis.columns == p.n else None), OperationKind.DECISION)
        add("Decisions", "GramMatchesEuclidean (anti-isometry test)", ["GramMatchesEuclidean"],
            lambda k, x: decision(k.space.gram_matches_euclidean(x.test_euclidean_basis, -1.0)),
            lambda p: (gram_decision(p, p.test_euclidean_basis, -1.0, True)
                       if p.test_euclidean_basis.columns == p.n else None), OperationKind.DECISION)

        def column_decision(p, b, pseudo, euclidean):
            q = (column_gram_quantity(DDMatrix.identity(p.n), 1.0, b, pseudo) if euclidean
                 else column_gram_quantity(p.m, p.mu, b, pseudo))
            return DecisionValue(q <= p.tol.metric_check, q, p.tol.metric_check)

        add("Decisions", "CheckColumnEuclideanGram (strict)", ["CheckColumnEuclideanGram"],
            lambda k, x: decision(k.space.check_column_euclidean_gram(x.test_euclidean_basis, False)),
            lambda p: column_decision(p, p.test_euclidean_basis, False, True), OperationKind.DECISION)
        add("Decisions", "CheckColumnEuclideanGram (pseudo)", ["CheckColumnEuclideanGram"],
            lambda k, x: decision(k.space.check_column_euclidean_gram(x.test_euclidean_basis, True)),
            lambda p: column_decision(p, p.test_euclidean_basis, True, True), OperationKind.DECISION)
        add("Decisions", "IsMetricOrthonormal", ["IsMetricOrthonormal"],
            lambda k, x: decision(k.space.is_metric_orthonormal(x.test_basis)),
            lambda p: column_decision(p, p.test_basis, False, False), OperationKind.DECISION)
        add("Decisions", "IsMetricPseudoOrthonormal", ["IsMetricPseudoOrthonormal"],
            lambda k, x: decision(k.space.is_metric_pseudo_orthonormal(x.test_basis)),
            lambda p: column_decision(p, p.test_basis, True, False), OperationKind.DECISION)

        def skew_decision(p):
            q = skew_quantity(p.m, p.test_skew)
            return DecisionValue(q <= p.tol.zero, q, p.tol.zero)

        add("Decisions", "IsMetricSkewSymmetric", ["IsMetricSkewSymmetric"],
            lambda k, x: decision(k.space.is_metric_skew_symmetric(x.test_skew)), skew_decision,
            OperationKind.DECISION)

        def similarity_decision(p):
            q = similarity_quantity(p.m, p.mu, p.similarity)
            return DecisionValue(q <= p.tol.metric_check, q, p.tol.metric_check)

        add("Decisions", "IsSimilarityMap", ["IsSimilarityMap"],
            lambda k, x: decision(k.space.is_similarity_map(x.similarity)[0]), similarity_decision,
            OperationKind.DECISION)
        add("Decisions", "IsBivectorExp (rotor exp(L))", ["IsBivectorExp"],
            lambda k, x: decision(k.space.is_bivector_exp(x.rotor)), lambda p: gram_decision(p, p.rotor, +1.0),
            OperationKind.DECISION)
        add("Decisions", "IsBivectorExp (odd reflection product)", ["IsBivectorExp"],
            lambda k, x: decision(k.space.is_bivector_exp(x.reflections)),
            lambda p: (DecisionValue(False, math.inf, 0.0)
                       if p.reflection_count % 2 == 1 and p.stratum != 1 else None), OperationKind.DECISION)
        add("Decisions", "IsBivectorExp (dense map)", ["IsBivectorExp"],
            lambda k, x: decision(k.space.is_bivector_exp(x.dense)), lambda p: gram_decision(p, p.dense, +1.0),
            OperationKind.DECISION)

        # ---- Similarity fits ----------------------------------------------------------------------------------------
        add("Similarity", "GetSimilarityMapRatio (residual)", ["GetSimilarityMapRatio"],
            lambda k, x: num(k.space.get_similarity_map_ratio(x.similarity)[0]),
            lambda p: ScalarValue(similarity_fit(p.m, p.similarity)[1], p.mu * p.similarity.norm ** 2))
        add("Similarity", "GetSimilarityMapRatio (σ)", ["GetSimilarityMapRatio"],
            lambda k, x: num(k.space.get_similarity_map_ratio(x.similarity)[1]),
            lambda p: ScalarValue(similarity_fit(p.m, p.similarity)[0]))

        def euclidean_fit(a: DDMatrix):
            g = a.transpose() * a
            sigma = a.frobenius_norm_squared() / dd(a.columns)
            return sigma, (g - DDMatrix.identity(a.columns).scale(sigma)).frobenius_norm()

        add("Similarity", "GetEuclideanSimilarityMapRatio (residual)", ["GetEuclideanSimilarityMapRatio"],
            lambda k, x: num(k.space.get_euclidean_similarity_map_ratio(x.similarity)[0]),
            lambda p: ScalarValue(euclidean_fit(p.similarity)[1], p.similarity.norm ** 2))
        add("Similarity", "GetEuclideanSimilarityMapRatio (σ)", ["GetEuclideanSimilarityMapRatio"],
            lambda k, x: num(k.space.get_euclidean_similarity_map_ratio(x.similarity)[1]),
            lambda p: ScalarValue(euclidean_fit(p.similarity)[0]))
        add("Similarity", "EstimateSimilarityScaleSquared (similarity)", ["EstimateSimilarityScaleSquared"],
            lambda k, x: num(k.space.estimate_similarity_scale_squared(x.similarity)),
            lambda p: ScalarValue(scale_squared(p, p.similarity)))
        add("Similarity", "EstimateSimilarityScaleSquared (dense map)", ["EstimateSimilarityScaleSquared"],
            lambda k, x: num(k.space.estimate_similarity_scale_squared(x.dense)),
            lambda p: ScalarValue(scale_squared(p, p.dense), p.mu * p.dense.norm ** 2 / p.n))

        def scale_truth(p, a):
            s2 = scale_squared(p, a)
            if hi(s2) > 0.0:
                return ScalarValue(ctx.sqrt(s2))

            def residual(actual):
                if isinstance(actual, ScalarValue) and math.isnan(float(actual.value)):
                    return Score(0.0)
                return Score(math.inf, "expected NaN (s² ≤ 0)")

            return ResidualValue(residual, "NaN (s² ≤ 0)")

        add("Similarity", "EstimateSimilarityScale (similarity)", ["EstimateSimilarityScale"],
            lambda k, x: num(k.space.estimate_similarity_scale(x.similarity)), lambda p: scale_truth(p, p.similarity))
        add("Similarity", "EstimateSimilarityScale (dense map)", ["EstimateSimilarityScale"],
            lambda k, x: num(k.space.estimate_similarity_scale(x.dense)), lambda p: scale_truth(p, p.dense))

        # ---- Optimal maps --------------------------------------------------------------------------------------------
        def map_truth(p, a, b, proper, span_only, what):
            return ResidualValue(lambda actual: map_residual(p, actual, a, b, proper, span_only), what,
                                 condition_number(a))

        add("Optimal maps", "GetOptimalFrameRotationMatrix", ["GetOptimalFrameRotationMatrix"],
            lambda k, x: mat(k.space.get_optimal_frame_rotation_matrix(x.frame_a, x.frame_b, None)),
            lambda p: map_truth(p, p.frame_a, p.frame_b, True, False, "rotation fit"))
        add("Optimal maps", "GetOptimalFrameRotationMatrix (weighted)", ["GetOptimalFrameRotationMatrix"],
            lambda k, x: mat(k.space.get_optimal_frame_rotation_matrix(x.frame_a, x.frame_b, x.frame_weights)),
            lambda p: map_truth(p, p.frame_a, p.frame_b, True, False, "weighted rotation fit"))
        add("Optimal maps", "GetOptimalFrameIsometryMatrix", ["GetOptimalFrameIsometryMatrix"],
            lambda k, x: mat(k.space.get_optimal_frame_isometry_matrix(x.frame_a, x.frame_b, None)),
            lambda p: map_truth(p, p.frame_a, p.frame_b, False, False, "isometry fit"))
        add("Optimal maps", "GetOptimalFrameIsometryMatrix (weighted)", ["GetOptimalFrameIsometryMatrix"],
            lambda k, x: mat(k.space.get_optimal_frame_isometry_matrix(x.frame_a, x.frame_b, x.frame_weights)),
            lambda p: map_truth(p, p.frame_a, p.frame_b, False, False, "weighted isometry fit"))
        add("Optimal maps", "GetOptimalSubspaceRotationMatrix", ["GetOptimalSubspaceRotationMatrix"],
            lambda k, x: mat(k.space.get_optimal_subspace_rotation_matrix(x.sub_a, x.sub_b, None)),
            lambda p: map_truth(p, p.sub_a, p.sub_b, True, True, "subspace rotation fit"))
        add("Optimal maps", "GetOptimalSubspaceRotationMatrix (weighted)", ["GetOptimalSubspaceRotationMatrix"],
            lambda k, x: mat(k.space.get_optimal_subspace_rotation_matrix(x.sub_a, x.sub_b, x.sub_weights)),
            lambda p: map_truth(p, p.sub_a, p.sub_b, True, True, "weighted subspace rotation fit"))
        add("Optimal maps", "GetOptimalFrameRotationMatrixViaNewton", ["GetOptimalFrameRotationMatrixViaNewton"],
            lambda k, x: mat(k.space.get_optimal_frame_rotation_matrix_via_newton(x.frame_a, x.frame_b)),
            lambda p: map_truth(p, p.frame_a, p.frame_b, True, False, "Newton rotation fit"))
        add("Optimal maps", "GetOptimalFrameIsometryMatrixViaNewton", ["GetOptimalFrameIsometryMatrixViaNewton"],
            lambda k, x: mat(k.space.get_optimal_frame_isometry_matrix_via_newton(x.frame_a, x.frame_b)),
            lambda p: map_truth(p, p.frame_a, p.frame_b, False, False, "Newton isometry fit"))

        def align_invoke(k, x):
            aligned, mp = k.space.align_bases(x.orthogonal, x.rotor @ x.orthogonal)
            aligned = np.asarray(aligned, dtype=float)
            mp = np.asarray(mp, dtype=float)
            if mp.shape != (n, n) or aligned.shape != (n, n):
                return TextValue(f"aligned basis {aligned.shape[0]}×{aligned.shape[1]}, map {mp.shape[0]}×"
                                 f"{mp.shape[1]}")
            return MatrixValue(DDMatrix.from_real(mp).append(DDMatrix.from_real(aligned)))

        def align_truth(p):
            target = DDMatrix.from_real(p.rotor.to_real() @ p.orthogonal.to_real())

            def residual(actual):
                if isinstance(actual, TextValue):
                    return Score(math.inf, f"unexpected shapes: {actual.text}")
                if not isinstance(actual, MatrixValue) or actual.matrix.columns != 2 * p.n:
                    return Score(math.inf, "unexpected output")
                m = actual.matrix
                mp = m.sub_columns(0, p.n)
                aligned = m.sub_columns(p.n, p.n)
                fit = map_residual(p, MatrixValue(mp), p.orthogonal, target, False, False)
                consistency = DDMatrix.relative_distance(aligned, mp * p.orthogonal)
                return fit if fit.structural is not None else Score(max(fit.error, consistency))

            return ResidualValue(residual, "alignment fit")

        add("Optimal maps", "AlignBases", ["AlignBases"], align_invoke, align_truth)

        def validate_valid(k, x):
            k.space.validate_frame_pair(x.sub_a, x.sub_b)
            return flags(True)

        def validate_mismatch(k, x):
            k.space.validate_frame_pair(x.frame_a, x.sub_b)
            return flags(True)

        add("Optimal maps", "ValidateFramePair (valid pair)", ["ValidateFramePair"], validate_valid,
            lambda _: flags(True), OperationKind.CONSISTENCY)
        add("Optimal maps", "ValidateFramePair (column mismatch)", ["ValidateFramePair"], validate_mismatch,
            lambda p: UndefinedValue("column counts differ") if p.sub_b.columns != p.frame_a.columns else None,
            OperationKind.CONSISTENCY)

        # ---- Subspace builders ---------------------------------------------------------------------------------------
        add("Subspace builders", "Scalar", ["Scalar"], lambda k, x: self._blade(k.space.scalar(x.weight)),
            lambda p: BladeValue.from_basis(DDMatrix(p.n, 0), p.weight))
        add("Subspace builders", "ScalarZero", ["ScalarZero"], lambda k, _: self._blade(k.space.scalar_zero()),
            lambda p: BladeValue.from_basis(DDMatrix(p.n, 0), ZERO))
        add("Subspace builders", "Pseudoscalar", ["Pseudoscalar"],
            lambda k, x: self._blade(k.space.pseudoscalar(x.weight)),
            lambda p: BladeValue.from_basis(DDMatrix.identity(p.n), p.weight))

        def zero_vector_blade(dimensions):
            return BladeValue(dimensions, 0, [ZERO])

        def vector_truth(p, weight):
            norm = p.u.norm
            if 1e-2 * p.tol.zero <= norm <= 1e2 * p.tol.zero:
                return None
            return zero_vector_blade(p.n) if norm <= p.tol.zero else BladeValue.from_basis(p.u, weight)

        add("Subspace builders", "Vector (vector, weight)", ["Vector"],
            lambda k, x: self._blade(k.space.vector(x.u, weight=x.weight)), lambda p: vector_truth(p, p.weight))
        add("Subspace builders", "Vector (coordinates)", ["Vector"],
            lambda k, x: self._blade(k.space.vector(*[float(z) for z in x.u])), lambda p: vector_truth(p, ONE))
        add("Subspace builders", "VectorZero", ["VectorZero"], lambda k, _: self._blade(k.space.vector_zero()),
            lambda p: zero_vector_blade(p.n))
        add("Subspace builders", "BasisSubspace (one index)", ["BasisSubspace"],
            lambda k, x: self._blade(k.space.basis_subspace(x.index, weight=x.weight)),
            lambda p: BladeValue.from_basis(unit_columns(p.n, p.index), p.weight))
        add("Subspace builders", "BasisSubspace (two indices)", ["BasisSubspace"],
            lambda k, x: self._blade(k.space.basis_subspace(x.index, x.index2, weight=x.weight)),
            lambda p: BladeValue.from_basis(unit_columns(p.n, p.index, p.index2), p.weight))
        add("Subspace builders", "BasisSubspace (index list)", ["BasisSubspace"],
            lambda k, x: self._blade(k.space.basis_subspace(*[x.index2, x.index])),
            lambda p: BladeValue.from_basis(unit_columns(p.n, p.index2, p.index), ONE))

        def coordinate_blades(dimensions, grades):
            from .harness import BladeListValue
            return BladeListValue([BladeValue.from_basis(unit_columns(dimensions, *OracleKernels.mask_indices(mask)),
                                                         ONE, unoriented=True)
                                   for g in grades for mask in OracleKernels.subsets(dimensions, g)])

        add("Subspace builders", "BasisSubspaces (all grades)", ["BasisSubspaces"],
            lambda k, _: blade_list(k.space.basis_subspaces(), n),
            lambda p: coordinate_blades(p.n, range(p.n + 1)))
        add("Subspace builders", "BasisSubspaces (one grade)", ["BasisSubspaces"],
            lambda k, x: blade_list(k.space.basis_subspaces(x.random_grade), n),
            lambda p: coordinate_blades(p.n, [p.random_grade]))

        def built_blade(p, basis, weight):
            return BladeValue.from_basis(basis, weight) if full_rank_by_library_rule(p, basis) else None

        add("Subspace builders", "BivectorSubspace (vectors)", ["BivectorSubspace"],
            lambda k, x: self._blade(k.space.bivector_subspace(x.u, x.v, x.weight)),
            lambda p: built_blade(p, p.u.append(p.v), p.weight))
        add("Subspace builders", "BivectorSubspace (arrays)", ["BivectorSubspace"],
            lambda k, x: self._blade(k.space.bivector_subspace(list(x.u), list(x.v), x.weight)),
            lambda p: built_blade(p, p.u.append(p.v), p.weight))

        if n == 2:
            add("Subspace builders", "BivectorSubspace2D", ["BivectorSubspace2D"],
                lambda k, x: self._blade(k.space.bivector_subspace_2d(float(x.coefficients[0, 1]))),
                lambda p: BladeValue.from_basis(DDMatrix.identity(2), p.coefficients[0, 1]))
        if n == 3:
            def bivector_3d_truth(p):
                c = p.coefficients
                normal = DDMatrix(3, 1)
                normal.a[0, 0] = c[1, 2]
                normal.a[1, 0] = -c[0, 2]
                normal.a[2, 0] = c[0, 1]
                return euclidean_hyperplane(normal, ONE)

            add("Subspace builders", "BivectorSubspace3D (unoriented)", ["BivectorSubspace3D"],
                lambda k, x: self._blade(k.space.bivector_subspace_3d(float(x.coefficients[0, 1]),
                                                                      float(x.coefficients[0, 2]),
                                                                      float(x.coefficients[1, 2])), True),
                bivector_3d_truth)

        add("Subspace builders", "BivectorSubspaceFromMatrix (simple)", ["BivectorSubspaceFromMatrix"],
            lambda k, x: self._blade(k.space.bivector_subspace_from_matrix(x.simple_bivector)),
            lambda p: blade_of_simple_bivector(p.simple_bivector))
        add("Subspace builders", "BivectorSubspaceFromMatrix (general skew)", ["BivectorSubspaceFromMatrix"],
            lambda k, x: self._blade(k.space.bivector_subspace_from_matrix(x.coefficients)),
            lambda p: (blade_of_simple_bivector(p.coefficients) if p.n <= 3
                       else UndefinedValue("not a simple bivector")))
        add("Subspace builders", "Subspace (matrix)", ["Subspace"],
            lambda k, x: self._blade(k.space.subspace(x.columns, x.weight, False)),
            lambda p: built_blade(p, p.columns, p.weight))
        add("Subspace builders", "Subspace (matrix, assumed orthonormal)", ["Subspace"],
            lambda k, x: self._blade(k.space.subspace(x.test_euclidean_basis, x.weight, True)),
            lambda p: BladeValue.from_basis(p.test_euclidean_basis, p.weight) if p.stratum == 0 else None)
        add("Subspace builders", "Subspace (vector list)", ["Subspace"],
            lambda k, x: self._blade(k.space.subspace([x.columns[:, j].copy() for j in range(x.columns.shape[1])],
                                                      x.weight, False)),
            lambda p: built_blade(p, p.columns, p.weight))
        add("Subspace builders", "SubspaceFromRows", ["SubspaceFromRows"],
            lambda k, x: self._blade(k.space.subspace_from_rows(x.columns.T.copy(), x.weight, False)),
            lambda p: built_blade(p, p.columns, p.weight))
        add("Subspace builders", "SubspaceFromColumns", ["SubspaceFromColumns"],
            lambda k, x: self._blade(k.space.subspace_from_columns(x.columns.copy(), x.weight, False)),
            lambda p: built_blade(p, p.columns, p.weight))
        add("Subspace builders", "Subspace (Plücker dictionary)", ["Subspace"],
            lambda k, x: self._blade(k.space.subspace(self._plucker_terms(x.plucker, x.plucker_grade))),
            lambda p: BladeValue(p.n, p.plucker_grade, [p.plucker[i, 0] for i in range(p.plucker.rows)]))

        def hyperplane_truth(p):
            norm = p.euclidean_normal.norm
            if 1e-2 * p.tol.zero <= norm <= 1e2 * p.tol.zero:
                return None
            if norm < p.tol.zero:
                return BladeValue(p.n, p.n - 1, [ZERO] * k_vector_count(p.n, p.n - 1))
            return euclidean_hyperplane(p.euclidean_normal, p.weight)

        add("Subspace builders", "HyperplaneFromEuclideanNormal (unoriented)", ["HyperplaneFromEuclideanNormal"],
            lambda k, x: self._blade(k.space.hyperplane_from_euclidean_normal(x.euclidean_normal, x.weight), True),
            hyperplane_truth)

        # ---- Bivector builders ---------------------------------------------------------------------------------------
        add("Bivector builders", "BivectorFromCoefficientsMatrix", ["BivectorFromCoefficientsMatrix"],
            lambda k, x: self._bivector(k.space.bivector_from_coefficients_matrix(x.coefficients)),
            lambda p: MatrixValue(p.coefficients))
        add("Bivector builders", "BivectorFromIsometryGeneratorMatrix", ["BivectorFromIsometryGeneratorMatrix"],
            lambda k, x: self._bivector(k.space.bivector_from_isometry_generator_matrix(x.generator)),
            lambda p: MatrixValue(p.generator * p.frame.metric_inverse))
        add("Bivector builders", "BivectorFromRotorMatrix", ["BivectorFromRotorMatrix"],
            lambda k, x: self._bivector(k.space.bivector_from_rotor_matrix(x.rotor)),
            lambda p: rotor_log_truth(p, True))
        add("Bivector builders", "BivectorFromRotorSimilitude", ["BivectorFromRotorSimilitude"],
            lambda k, x: self._bivector(k.space.bivector_from_rotor_similitude(
                k.space.similitude_from_isometry_matrix(x.rotor, 1.0))),
            lambda p: rotor_log_truth(p, True))

        def zero_bivector(k, _):
            c = np.asarray(k.space.zero_bivector().coefficients_matrix, dtype=float).ravel(order="F")
            return StorageValue(np.where(c == 0.0, 0.0, c))

        add("Bivector builders", "ZeroBivector", ["ZeroBivector"], zero_bivector,
            lambda p: StorageValue(np.zeros(p.n * p.n)), OperationKind.CONSISTENCY)
        add("Bivector builders", "BivectorFromOuterProduct", ["BivectorFromOuterProduct"],
            lambda k, x: self._bivector(k.space.bivector_from_outer_product(x.u, x.v)),
            lambda p: MatrixValue(outer_product(p.u, p.v), p.u.norm * p.v.norm))
        add("Bivector builders", "BivectorFromSubspace", ["BivectorFromSubspace"],
            lambda k, x: self._bivector(k.space.bivector_from_subspace(k.space.bivector_subspace(x.u, x.v, 1.0))),
            lambda p: (MatrixValue(outer_product(p.u, p.v), p.u.norm * p.v.norm)
                       if full_rank_by_library_rule(p, p.u.append(p.v)) else None))

        def subspace_sum_invoke(k, x):
            first = k.space.bivector_subspace(x.u, x.v, 1.0)
            second = k.space.bivector_subspace(x.plane_u, x.plane_v, 1.0)
            return self._bivector(k.space.bivector_from_subspace_sum([first, second]))

        add("Bivector builders", "BivectorFromSubspaceSum", ["BivectorFromSubspaceSum"], subspace_sum_invoke,
            lambda p: (MatrixValue(outer_product(p.u, p.v) + outer_product(p.plane_u, p.plane_v),
                                   p.u.norm * p.v.norm + p.plane_u.norm * p.plane_v.norm)
                       if full_rank_by_library_rule(p, p.u.append(p.v))
                       and full_rank_by_library_rule(p, p.plane_u.append(p.plane_v)) else None))

        # ---- Similitude builders --------------------------------------------------------------------------------------
        def similitude_truth(p, normals, scale):
            threshold = p.tol.zero * p.mu
            ambiguous = False
            for j in range(normals.columns):
                c = normals.column(j)
                e = dot(c, c)
                ratio = 0.0 if e == 0 else abs(float(norm_sq(p.m, c) / e))
                if 1e-2 * threshold <= ratio <= 1e2 * threshold:
                    ambiguous = True
                if not (ratio > threshold):
                    return UndefinedValue("a normal is zero or null", ambiguous)
            return MatrixValue(versor(p.m, normals, DDMatrix.identity(p.n)).scale(scale)).with_domain_ambiguous(
                ambiguous)

        add("Similitude builders", "Similitude", ["Similitude"],
            lambda k, x: self._similitude_map(k, k.space.similitude(x.columns, x.scale)),
            lambda p: similitude_truth(p, p.columns, p.scale))

        def from_isometry_truth(p):
            quantity = (gram_quantity(DDMatrix.identity(p.n), 1.0, p.reflections, +1.0) if p.tol.negative == 0
                        else gram_quantity(p.m, p.mu, p.reflections, +1.0))
            if quantity > 1e2 * p.tol.metric_check:
                return UndefinedValue("not a metric isometry of this space")
            return MatrixValue(p.reflections.scale(p.scale)).with_domain_ambiguous(
                quantity >= 1e-2 * p.tol.metric_check)

        add("Similitude builders", "SimilitudeFromIsometryMatrix", ["SimilitudeFromIsometryMatrix"],
            lambda k, x: self._similitude_map(k, k.space.similitude_from_isometry_matrix(x.reflections, x.scale)),
            from_isometry_truth)
        add("Similitude builders", "SimilitudeFromSimilarityMatrix", ["SimilitudeFromSimilarityMatrix"],
            lambda k, x: self._similitude_map(k, k.space.similitude_from_similarity_matrix(x.similarity)),
            lambda p: None if p.stratum == 1 else MatrixValue(p.similarity))
        add("Similitude builders", "SimilitudeFromBivectorCoefficientsMatrix",
            ["SimilitudeFromBivectorCoefficientsMatrix"],
            lambda k, x: self._similitude_map(k, k.space.similitude_from_bivector_coefficients_matrix(x.coefficients)),
            lambda p: MatrixValue(DDMatrix.exp(p.coefficients * p.m)))
        add("Similitude builders", "SimilitudeFromBivectorIsometryGeneratorMatrix",
            ["SimilitudeFromBivectorIsometryGeneratorMatrix"],
            lambda k, x: self._similitude_map(
                k, k.space.similitude_from_bivector_isometry_generator_matrix(x.generator)),
            lambda p: MatrixValue(DDMatrix.exp(p.generator)))
        add("Similitude builders", "SimilitudeFromBivector (2-blade, scale)", ["SimilitudeFromBivector"],
            lambda k, x: self._similitude_map(k, k.space.similitude_from_bivector(
                k.space.bivector_subspace(x.plane_u, x.plane_v, 1.0), x.scale)),
            lambda p: MatrixValue(DDMatrix.exp(outer_product(p.plane_u, p.plane_v) * p.m).scale(p.scale)))
        add("Similitude builders", "SimilitudeFromBivector (bivector)", ["SimilitudeFromBivector"],
            lambda k, x: self._similitude_map(k, k.space.similitude_from_bivector(
                k.space.bivector_from_coefficients_matrix(x.coefficients))),
            lambda p: MatrixValue(DDMatrix.exp(p.coefficients * p.m)))
        add("Similitude builders", "IdentitySimilitude", ["IdentitySimilitude"],
            lambda k, x: self._similitude_map(k, k.space.identity_similitude(x.scale)),
            lambda p: MatrixValue(DDMatrix.identity(p.n).scale(p.scale)))

        # ---- Generators --------------------------------------------------------------------------------------------
        add("Generators", "BivectorIsometryGeneratorFromCoefficientsMatrix",
            ["BivectorIsometryGeneratorFromCoefficientsMatrix"],
            lambda k, x: mat(k.space.bivector_isometry_generator_from_coefficients_matrix(x.coefficients)),
            lambda p: MatrixValue(p.coefficients * p.m))
        add("Generators", "BivectorCoefficientsFromIsometryGeneratorMatrix",
            ["BivectorCoefficientsFromIsometryGeneratorMatrix"],
            lambda k, x: mat(k.space.bivector_coefficients_from_isometry_generator_matrix(x.generator)),
            lambda p: MatrixValue(p.generator * p.frame.metric_inverse))
        add("Generators", "BivectorCoefficientsMatrixFromRotorMatrix", ["BivectorCoefficientsMatrixFromRotorMatrix"],
            lambda k, x: mat(k.space.bivector_coefficients_matrix_from_rotor_matrix(x.rotor)),
            lambda p: rotor_log_truth(p, True))
        add("Generators", "BivectorIsometryGeneratorMatrixFromRotorMatrix",
            ["BivectorIsometryGeneratorMatrixFromRotorMatrix"],
            lambda k, x: mat(k.space.bivector_isometry_generator_matrix_from_rotor_matrix(x.rotor)),
            lambda p: rotor_log_truth(p, False))

        # ---- Eigenspaces --------------------------------------------------------------------------------------------
        add("Eigenspaces", "GetStandardEigenspaces (reflection product)", ["GetStandardEigenspaces"],
            lambda k, x: self._eigen_dictionary(k.space.get_standard_eigenspaces(x.reflections)),
            lambda p: standard_set(p.eigen_reflections, p.reflections))
        add("Eigenspaces", "GetGeneralizedEigenspaces (reflection product)", ["GetGeneralizedEigenspaces"],
            lambda k, x: self._eigen_dictionary(k.space.get_generalized_eigenspaces(x.reflections)),
            lambda p: generalized_set(p.eigen_reflections, p.reflections))
        add("Eigenspaces", "GetInvariantEigenspaces (reflection product)", ["GetInvariantEigenspaces"],
            lambda k, x: self._eigen_dictionary(k.space.get_invariant_eigenspaces(x.reflections)),
            lambda p: generalized_set(p.eigen_reflections, p.reflections))
        add("Eigenspaces", "GetStandardEigenspaces (dense map)", ["GetStandardEigenspaces"],
            lambda k, x: self._eigen_dictionary(k.space.get_standard_eigenspaces(x.dense)),
            lambda p: standard_set(p.eigen_dense, p.dense))
        add("Eigenspaces", "GetInvariantEigenspaces (dense map)", ["GetInvariantEigenspaces"],
            lambda k, x: self._eigen_dictionary(k.space.get_invariant_eigenspaces(x.dense)),
            lambda p: generalized_set(p.eigen_dense, p.dense))

        # ---- Random draws -------------------------------------------------------------------------------------------
        def random_scalar(k, x):
            s = k.space.random_scalar(rng(x.seed), -1.0, 1.0)
            return ScalarValue(dd(0.0 if s.subspace_dimensions == 0 and abs(s.weight) <= 1.0 else math.inf))

        add("Random draws", "RandomScalar", ["RandomScalar"], random_scalar,
            lambda _: property_truth("grade 0, weight in [−1, 1]"))
        add("Random draws", "RandomVector", ["RandomVector"],
            lambda k, x: self._subspace_draw(k.space.random_vector(rng(x.seed), -1.0, 1.0), 1),
            lambda _: property_truth("grade 1, orthonormal basis"))
        add("Random draws", "RandomBivectorSubspace", ["RandomBivectorSubspace"],
            lambda k, x: self._subspace_draw(k.space.random_bivector_subspace(rng(x.seed), -1.0, 1.0), 2),
            lambda _: property_truth("grade 2, orthonormal basis"))
        add("Random draws", "RandomHyperplane", ["RandomHyperplane"],
            lambda k, x: self._subspace_draw(k.space.random_hyperplane(rng(x.seed), -1.0, 1.0), n - 1),
            lambda _: property_truth("grade n − 1, orthonormal basis"))
        add("Random draws", "RandomSubspace", ["RandomSubspace"],
            lambda k, x: self._subspace_draw(k.space.random_subspace(x.random_grade, rng(x.seed), -1.0, 1.0),
                                             x.random_grade),
            lambda _: property_truth("requested grade, orthonormal basis"))

        def random_bivector(k, x):
            c = DDMatrix.from_real(k.space.random_bivector(rng(x.seed), -1.0, 1.0).coefficients_matrix)
            norm = c.norm
            return ScalarValue(dd((c + c.transpose()).norm / norm if norm > 0.0 else 0.0))

        add("Random draws", "RandomBivector", ["RandomBivector"], random_bivector,
            lambda _: property_truth("skew-symmetric coefficients"))

        def random_generator(k, x):
            l = DDMatrix.from_real(k.space.random_bivector_isometry_generator_matrix(rng(x.seed), -1.0, 1.0))
            m = k.frame.metric
            norm = l.norm
            return ScalarValue(dd((m * l + l.transpose() * m).norm / (k.frame.metric_entry_scale * norm)
                                  if norm > 0.0 else 0.0))

        add("Random draws", "RandomBivectorIsometryGeneratorMatrix", ["RandomBivectorIsometryGeneratorMatrix"],
            random_generator, lambda _: property_truth("metric-skew generator"))
        add("Random draws", "RandomOrthonormalMatrix (seeded)", ["RandomOrthonormalMatrix"],
            lambda k, x: ScalarValue(dd(self._isometry_defect(
                k, DDMatrix.from_real(k.space.random_orthonormal_matrix(rng(x.seed), -1.0, 1.0))))),
            lambda _: property_truth("isometry of the metric"))
        add("Random draws", "RandomOrthonormalMatrix (default source)", ["RandomOrthonormalMatrix"],
            lambda k, _: ScalarValue(dd(self._isometry_defect(
                k, DDMatrix.from_real(k.space.random_orthonormal_matrix())))),
            lambda _: property_truth("isometry of the metric"))

        def random_similitude(k, x):
            s = k.space.random_similitude(rng(x.seed), x.random_reflections, x.scale)
            normals = DDMatrix.from_real(np.asarray(s.get_reflection_vectors_matrix(), dtype=float))
            if normals.columns != x.random_reflections:
                return ScalarValue(dd(math.inf))
            m = k.frame.metric
            isometry = versor(m, normals, DDMatrix.identity(n))
            scale = dd(float(s.scaling_factor))
            target = dd(x.scale)
            defect = self._isometry_defect(k, isometry) + float(abs((scale - target) / target))
            for j in range(normals.columns):
                for i in range(j):
                    a = normals.column(i)
                    b = normals.column(j)
                    size = math.sqrt(abs(float(norm_sq(m, a)) * float(norm_sq(m, b))))
                    defect = max(defect, float(abs(dot(a, m * b))) / max(size, 1e-300))
            return ScalarValue(dd(defect))

        add("Random draws", "RandomSimilitude", ["RandomSimilitude"], random_similitude,
            lambda _: property_truth("isometry of mutually orthogonal non-null normals, requested scale"))

        # ---- Text ----------------------------------------------------------------------------------------------------
        subscripts = [f"b{i}" for i in range(n)]
        add("Text", "ToGaText", ["ToGaText"], lambda k, x: TextValue(str(k.space.to_ga_text(x.u, None))),
            lambda _: applies, OperationKind.CONSENSUS)
        add("Text", "ToGaText (subscripts)", ["ToGaText"],
            lambda k, x: TextValue(str(k.space.to_ga_text(x.u, subscripts))), lambda _: applies,
            OperationKind.CONSENSUS)
        add("Text", "ToGaLaTeX", ["ToGaLaTeX"], lambda k, x: TextValue(str(k.space.to_ga_latex(x.u, None))),
            lambda _: applies, OperationKind.CONSENSUS)
        add("Text", "ToGaLaTeX (subscripts)", ["ToGaLaTeX"],
            lambda k, x: TextValue(str(k.space.to_ga_latex(x.u, subscripts))), lambda _: applies,
            OperationKind.CONSENSUS)
        return catalog


def _eigen_property(field: str, key: str):
    def getter(self):
        return self.cached(key, lambda: EigenOracle.analyze(self._values[field]))
    return property(getter)


# Cached eigen-structures of a problem (computed on first use).
ProblemRecord.eigen_reflections = _eigen_property("reflections", "eigen_reflections")  # type: ignore[attr-defined]
ProblemRecord.eigen_dense = _eigen_property("dense", "eigen_dense")  # type: ignore[attr-defined]
ProblemRecord.eigen_rotor = _eigen_property("rotor", "eigen_rotor")  # type: ignore[attr-defined]
