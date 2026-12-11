"""Oracle accuracy evaluator for the shared similitude API (port of ``Similitudes/SimilitudesAccuracyEvaluator.cs``).

WittSimilitude, SylvesterSimilitude and CanonicalSimilitude are contestants on equal terms, each scored against a
double-double oracle that evaluates the defining formula of every operation (reflection chains, conjugations,
outermorphisms, spans, decisions, eigen-structure and logarithms). For the Euclidean metric EuclideanSimilitude joins
them and shares the canonical frame (the identity metric of its space is the canonical metric of that configuration).

Strata: generic inputs (normals with |⟨v,v⟩| ≥ 0.1·‖v‖², blades with a well-conditioned metric Gram matrix), near-null
inputs (normals with |⟨v,v⟩|/‖v‖² between 1e-9 and 1e-3; indefinite metrics only), and wide-range inputs.

Not ported, because the Python API has no counterpart: the output-buffer and aliased overloads of ``MapVector`` and
``MapColumnVectors`` (the Python methods allocate their results).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional

import numpy as np

from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from .dd import DDMatrix, ONE, ZERO, ctx, dd, from_complex
from .evaluator_base import EPS, AccuracyEvaluatorBase
from .harness import (
    Contestant, DecisionValue, EigenEntry, EigenOracle, EigenpairListValue, EigenpairTruthValue, EigenSetValue,
    EigenTruth, InvariantListValue, LogarithmValue, MatrixValue, Operation, OperationKind, OracleFrame, OracleValue,
    SimilitudeValue, SpanListValue, SpanValue, StorageValue, SubspaceListValue, UndefinedValue,
)
from .oracle_common import (
    COLUMNS, FIXED, SCALAR, SKEW, ProblemRecord, basis_of, configuration_name_of, decision, exact_hadamard, get,
    get_witt_configurations, mat, norm_sq, reflect, vec, versor,
)
from .random import CsRandom

_KINDS = {
    "normals_a": COLUMNS, "scale_a": SCALAR, "normals_b": COLUMNS, "scale_b": SCALAR, "normals_rotor": COLUMNS,
    "scale_rotor": SCALAR, "vector": COLUMNS, "columns": COLUMNS, "hyperplane_normal": COLUMNS,
    "subspace_basis": COLUMNS, "subspace_weight": SCALAR, "invariant_basis": COLUMNS, "bivector": SKEW,
    "new_scale": SCALAR, "index": FIXED,
}
_VECTORS = ("vector", "hyperplane_normal")

GENERIC_NORM_RATIO = 0.1


ORACLE_MIN_NORM_RATIO = 1e-6          # B32: reject near-null similitude inputs
GENERIC_GRAM_RATIO = 0.1


class SimilitudeTolerances:
    def __init__(self, zero, geometric, equivalence, rank):
        self.zero = zero
        self.geometric = geometric
        self.equivalence = equivalence
        self.rank = rank


# ---------------------------------------------------------------------------------------------------------------------
# Oracle kernels
# ---------------------------------------------------------------------------------------------------------------------


def normals_valid(p, normals: DDMatrix):
    """The library's construction test |⟨u,u⟩|/‖u‖² > Zero·μ; ambiguous within a factor 100 of the threshold."""
    threshold = p.tol.zero * p.frame.metric_entry_scale
    valid, ambiguous = True, False
    for j in range(normals.columns):
        n = normals.column(j)
        e = (n.transpose() * n)[0, 0]
        if e == 0:
            valid = False
            continue
        ratio = abs(float(norm_sq(p.m, n) / e))
        if not ratio > threshold:
            valid = False
        if 1e-2 * threshold <= ratio <= 1e2 * threshold:
            ambiguous = True
    return valid, ambiguous


def invalid_normals(validity) -> UndefinedValue:
    return UndefinedValue("a normal is zero, null or light-like", validity[1])


def identity_component(p, normals: DDMatrix) -> DecisionValue:
    if normals.columns % 2 != 0:
        return DecisionValue(False, math.inf, 0.0)
    negatives = 0
    margin = math.inf
    for j in range(normals.columns):
        n = normals.column(j)
        ratio = float(norm_sq(p.m, n) / (n.transpose() * n)[0, 0])
        if ratio < 0.0:
            negatives += 1
        margin = min(margin, abs(ratio))
    return DecisionValue(negatives % 2 == 0, margin, 0.0)


def scaled_rotation(p, normals: DDMatrix, scale) -> DecisionValue:
    return identity_component(p, normals) if float(scale) > 0.0 else DecisionValue(False, math.inf, 0.0)


def real_logarithm_exists(eigen: list[EigenTruth]):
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


def logarithm_truth(p, normals, scale, rotor, eigen, coefficients: bool, validity) -> OracleValue:
    if not validity[0]:
        return invalid_normals(validity)
    if not scaled_rotation(p, normals, scale).value:
        return UndefinedValue("not a scaled rotation")
    exists, ambiguous = real_logarithm_exists(eigen)
    if not exists:
        return UndefinedValue("no real logarithm (Culver)", ambiguous)
    target = None
    if not any(e.is_real and float(e.lam.real) < 0.0 for e in eigen):
        # B30/B31/B32: near-null inputs are outside the double-double oracle envelope
        # (mpmath logm NoConvergence / intermittent non-finite results). Retry at a
        # higher precision once; on persistent failure the row is recorded as an
        # oracle limitation rather than a library failure.
        try:
            log = DDMatrix.principal_log(rotor)
        except Exception:  # noqa: BLE001 - NoConvergence from mpmath
            from .dd import ctx as _dd_ctx
            with _dd_ctx.workdps(_dd_ctx.dps + 30):          # B30: retry at higher precision
                try:
                    log = DDMatrix.principal_log(rotor)
                except Exception:  # noqa: BLE001
                    log = None
            if log is None:
                return UndefinedValue("oracle limitation: reference logm did not converge", True)
        target = log * p.frame.metric_inverse if coefficients else log
    return LogarithmValue(rotor, target, p.m if coefficients else None).with_domain_ambiguous(
        ambiguous or validity[1])


def invariance(p, basis: DDMatrix) -> DecisionValue:
    q = basis.orthonormalize()
    if q.columns == 0 or q.columns == p.n:
        return DecisionValue(True, 0.0, p.tol.geometric)
    image = isometry_a(p) * q
    rejection = image - q * (q.transpose() * image)
    rho = rejection.norm / image.norm
    return DecisionValue(rho <= p.tol.geometric, rho, p.tol.geometric)


def hyperplane(p, normal: DDMatrix) -> SpanValue:
    covector = p.m * normal
    q = covector.append(DDMatrix.identity(p.n)).orthonormalize()
    return SpanValue(q.sub_columns(1, q.columns - 1), False)


def normalized_normals(p, normals: DDMatrix) -> DDMatrix:
    out = DDMatrix(normals.rows, normals.columns)
    for j in range(normals.columns):
        n = normals.column(j)
        factor = ONE / ctx.sqrt(abs(norm_sq(p.m, n)))
        for i in range(normals.rows):
            out.a[i, j] = n.a[i, 0] * factor
    return out


def reverse_columns(m: DDMatrix) -> DDMatrix:
    return DDMatrix(m.a[:, ::-1].copy())


def append(a: DDMatrix, b: DDMatrix) -> DDMatrix:
    if a.columns == 0:
        return b.copy()
    if b.columns == 0:
        return a.copy()
    return a.append(b)


def mark_unresolved(eigen: list[EigenTruth], matrix: DDMatrix) -> list[EigenTruth]:
    norm = matrix.norm
    return [dataclasses.replace(e, ambiguous=True)
            if 100.0 * EPS * norm > EigenSetValue.MATCH_TOLERANCE * max(1.0, float(abs(e.lam))) and not e.ambiguous
            else e for e in eigen]


def standard_set(eigen) -> EigenSetValue:
    return EigenSetValue([EigenEntry(e.lam, e.standard, e.ambiguous) for e in eigen])


def generalized_set(eigen) -> EigenSetValue:
    return EigenSetValue([EigenEntry(e.lam, e.generalized, e.ambiguous) for e in eigen])


def invariant_lines(eigen) -> InvariantListValue:
    real = [e for e in eigen if e.is_real]
    return InvariantListValue(standard_set(eigen), [e.standard for e in real], 1, sum(e.geometric for e in real),
                              any(e.ambiguous for e in eigen))


def invariant_planes(eigen) -> InvariantListValue:
    cplx = [e for e in eigen if not e.is_real]
    return InvariantListValue(standard_set(eigen), [e.standard for e in cplx], 2, sum(e.geometric for e in cplx),
                              any(e.ambiguous for e in eigen))


# Cached derived quantities of a problem record.

def isometry_a(p) -> DDMatrix:
    return p.cached("isometry_a", lambda: versor(p.m, p.normals_a, DDMatrix.identity(p.n)))


def isometry_rotor(p) -> DDMatrix:
    return p.cached("isometry_rotor", lambda: versor(p.m, p.normals_rotor, DDMatrix.identity(p.n)))


def eigen_a(p):
    return p.cached("eigen_a", lambda: mark_unresolved(EigenOracle.analyze(isometry_a(p)), isometry_a(p)))


def eigen_rotor(p):
    return p.cached("eigen_rotor",
                    lambda: mark_unresolved(EigenOracle.analyze(isometry_rotor(p)), isometry_rotor(p)))


def valid_a(p):
    return p.cached("valid_a", lambda: normals_valid(p, p.normals_a))


def valid_b(p):
    return p.cached("valid_b", lambda: normals_valid(p, p.normals_b))


def valid_rotor(p):
    return p.cached("valid_rotor", lambda: normals_valid(p, p.normals_rotor))


def _bit_mismatches(a: np.ndarray, b: np.ndarray) -> int:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return a.size + 1
    return int(np.sum(a.view(np.int64) != b.view(np.int64)))


def _orthonormal(columns: np.ndarray) -> np.ndarray:
    result = np.array(columns, dtype=float, copy=True)
    for j in range(result.shape[1]):
        v = result[:, j].copy()
        for _ in range(2):
            for i in range(j):
                q = result[:, i]
                v = v - float(np.dot(q, v)) * q
        result[:, j] = v / float(np.linalg.norm(v))
    return result


class SimilitudesAccuracyEvaluator(AccuracyEvaluatorBase):
    STRATA = ("generic", "near-null", "wide-range")

    @staticmethod
    def get_spaces(min_dim: int, max_dim: int):
        return get_witt_configurations(min_dim, max_dim)

    @classmethod
    def run_full_benchmarks(cls, trials=200, seed=42, min_dimensions=2, max_dimensions=7, csv_path=None, out=print):
        evaluators = []
        for name, space in cls.get_spaces(min_dimensions, max_dimensions):
            e = cls(space, name, trials, seed)
            e.run()
            evaluators.append(e)
            if out:
                out(f"{cls.__name__} {name}: failures={len(e.failures())}")
        return evaluators

    def __init__(self, witt_space: WittQuadraticSpace, space_name: str = "", trials: int = 200, seed: int = 42):
        super().__init__("Similitudes", configuration_name_of(witt_space, space_name), witt_space.dimensions, trials,
                         seed)
        self.witt_space = witt_space
        self.canonical_space = witt_space.to_canonical_space()
        self.sylvester_space = witt_space.to_sylvester_space()
        n = self.dimensions
        identity = np.eye(n)
        witt_d = np.asarray(witt_space.get_metric_weighted_column_vectors(identity), dtype=float)
        canonical_d = np.asarray(self.canonical_space.get_metric_weighted_column_vectors(identity), dtype=float)
        witt_metric = DDMatrix.from_real(witt_d)
        canonical_metric = DDMatrix.from_real(canonical_d)
        hadamard = exact_hadamard(np.asarray(witt_space.get_hadamard_matrix(), dtype=float))
        self.witt_frame = OracleFrame("Witt", witt_metric, DDMatrix.identity(n))
        self.canonical_frame = OracleFrame("canonical", canonical_metric, hadamard)
        self.startup_notes: list[str] = []
        d = DDMatrix.relative_distance(hadamard.transpose() * witt_metric * hadamard, canonical_metric)
        if d > 1e-28:
            self.startup_notes.append(f"[{self.configuration_name}] warning: Hᵀ·M_W·H differs from M_C by {d:.3E}.")
        sylvester_metric = DDMatrix.from_real(self.sylvester_space.get_metric_weighted_column_vectors(identity))
        d = DDMatrix.relative_distance(sylvester_metric, witt_metric)
        if d > 0.0:
            self.startup_notes.append(
                f"[{self.configuration_name}] note: the Sylvester metric differs from the Witt metric by {d:.3E} "
                "(relative); this rounding is charged to Sylvester's algorithmic error.")
        self.is_euclidean_metric = bool(np.array_equal(canonical_d, identity))
        self.euclidean_space = EuclideanQuadraticSpace.euclidean(n) if self.is_euclidean_metric else None
        t = witt_space.tolerances
        self._tol = SimilitudeTolerances(t.zero, t.geometric, t.equivalence, t.rank)
        diag = np.diag(canonical_d)
        self.has_positive = bool(np.any(diag > 0.0))
        self.has_negative = bool(np.any(diag < 0.0))
        self._contestants = [
            Contestant("Witt", "W", self.witt_frame, witt_space),
            Contestant("Sylvester", "S", self.witt_frame, self.sylvester_space),
            Contestant("Canonical", "C", self.canonical_frame, self.canonical_space),
        ]
        if self.euclidean_space is not None:
            self._contestants.append(Contestant("Euclidean", "E", self.canonical_frame, self.euclidean_space))
        self._catalog = self._build_catalog()

    @property
    def is_indefinite(self) -> bool:
        return self.has_positive and self.has_negative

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
        from ..similitudes.quadratic import QuadraticSimilitude
        return [QuadraticSimilitude]

    def run(self) -> None:
        for note in self.startup_notes:
            self.out(note)
        super().run()

    # -- generation ---------------------------------------------------------------------------------------------------

    def _uniform(self, random: CsRandom) -> np.ndarray:
        return np.array([2.0 * random.next_double() - 1.0 for _ in range(self.dimensions)])

    @staticmethod
    def _wide_scale(random: CsRandom, max_exponent: float) -> float:
        return 10.0 ** (-6.0 + (max_exponent + 6.0) * random.next_double())

    @staticmethod
    def _norm_ratio(frame: OracleFrame, vector: np.ndarray) -> float:
        v = DDMatrix.from_vector(vector)
        q = norm_sq(frame.metric, v)
        e = (v.transpose() * v)[0, 0]
        return 0.0 if e == 0 else float(q / e)

    def _generic_normal(self, random: CsRandom, frame: OracleFrame, sign: int) -> np.ndarray:
        for _ in range(5000):
            v = self._uniform(random)
            ratio = self._norm_ratio(frame, v)
            if sign != 0 and np.sign(ratio) != sign:
                continue
            # B32: |⟨v,v⟩_M|/‖v‖² must clear the oracle envelope floor, not only the
            # display floor: near-null reflections are where the reference itself
            # loses digits (Lorentzian(1,2) trial 1; condition ~1e13 reflections).
            if abs(ratio) >= max(GENERIC_NORM_RATIO, ORACLE_MIN_NORM_RATIO):
                return v
        raise RuntimeError("Could not draw a generic normal.")

    def _null_direction(self, random: CsRandom, frame: OracleFrame) -> np.ndarray:
        a = DDMatrix.from_vector(self._generic_normal(random, frame, +1))
        b = DDMatrix.from_vector(self._generic_normal(random, frame, -1))
        qa = norm_sq(frame.metric, a)
        qb = norm_sq(frame.metric, b)
        c = (a.transpose() * (frame.metric * b))[0, 0]
        t = (-c + ctx.sqrt(c * c - qa * qb)) / qb
        return (a + b.scale(t)).to_real_vector()

    def _normal(self, random: CsRandom, frame: OracleFrame, stratum: int, sign: int = 0) -> np.ndarray:
        if stratum == 1 and self.is_indefinite:
            for _ in range(500):
                x = self._null_direction(random, frame)
                perturbation = self._uniform(random)
                size = 10.0 ** (-8.0 + 4.0 * random.next_double()) * np.linalg.norm(x) / np.linalg.norm(perturbation)
                v = x + size * perturbation
                ratio = self._norm_ratio(frame, v)
                if sign != 0 and np.sign(ratio) != sign:
                    continue
                if 1e-9 <= abs(ratio) <= 1e-3:
                    return v
        normal = self._generic_normal(random, frame, sign)
        return normal * self._wide_scale(random, 60.0) if stratum == 2 else normal

    def _normals_matrix(self, random: CsRandom, frame: OracleFrame, stratum: int, count: int) -> np.ndarray:
        out = np.zeros((self.dimensions, count))
        for j in range(count):
            out[:, j] = self._normal(random, frame, stratum)
        return out

    def _rotor_normals(self, random: CsRandom, frame: OracleFrame, stratum: int, pairs: int) -> np.ndarray:
        out = np.zeros((self.dimensions, 2 * pairs))
        for p in range(pairs):
            sign = (1 if random.next(2) == 0 else -1) if self.is_indefinite else (1 if self.has_positive else -1)
            out[:, 2 * p] = self._normal(random, frame, stratum, sign)
            out[:, 2 * p + 1] = self._normal(random, frame, stratum, sign)
        return out

    def _scale(self, random: CsRandom, stratum: int, positive: bool = False) -> float:
        magnitude = self._wide_scale(random, 20.0) if stratum == 2 else 0.5 + 1.5 * random.next_double()
        return magnitude if positive or random.next(2) == 0 else -magnitude

    def _subspace_basis(self, random: CsRandom, frame: OracleFrame, stratum: int) -> np.ndarray:
        n = self.dimensions
        k = random.next(n + 1)
        if k == 0:
            return np.zeros((n, 0))
        metric = frame.metric.to_real()
        q = np.zeros((n, k))
        for _ in range(1000):
            raw = np.zeros((n, k))
            for j in range(k):
                raw[:, j] = self._uniform(random)
            q = _orthonormal(raw)
            if stratum != 0 or k == n:
                break
            gram = q.T @ (metric @ q)
            singular = np.linalg.svd(gram, compute_uv=False)
            if singular[-1] >= GENERIC_GRAM_RATIO:
                break
        if stratum == 2:
            q = q * self._wide_scale(random, 50.0)
        return q

    def _invariant_basis(self, frame: OracleFrame, normals_a: np.ndarray) -> np.ndarray:
        n = self.dimensions
        try:
            iso = versor(frame.metric, DDMatrix.from_real(normals_a), DDMatrix.identity(n))
            for e in EigenOracle.analyze(iso):
                if e.is_real and not e.ambiguous and 0 < e.standard.columns < n:
                    return e.standard.to_real()
        except Exception:  # noqa: BLE001 - fall back to the whole space, which is always invariant
            pass
        return np.eye(n)

    def generate(self, random: CsRandom, home: OracleFrame, stratum: int):
        n = self.dimensions
        normals_a = self._normals_matrix(random, home, stratum, random.next(n + 2))
        normals_b = self._normals_matrix(random, home, stratum, random.next(n + 2))
        normals_rotor = self._rotor_normals(random, home, stratum, random.next(n // 2 + 1))
        vector = self._uniform(random)
        columns = np.zeros((n, min(n, 3)))
        for j in range(columns.shape[1]):
            columns[:, j] = self._uniform(random)
        if stratum == 2:
            vector = vector * self._wide_scale(random, 60.0)
            columns = columns * self._wide_scale(random, 50.0)
        bivector = np.zeros((n, n))
        bivector_scale = self._wide_scale(random, 50.0) if stratum == 2 else 1.0
        for j in range(1, n):
            for i in range(j):
                value = bivector_scale * (2.0 * random.next_double() - 1.0)
                bivector[i, j] = value
                bivector[j, i] = -value
        values = dict(
            normals_a=normals_a, scale_a=self._scale(random, stratum), normals_b=normals_b,
            scale_b=self._scale(random, stratum), normals_rotor=normals_rotor,
            scale_rotor=self._scale(random, stratum, positive=True), vector=vector, columns=columns,
            hyperplane_normal=self._normal(random, home, stratum),
        )
        null_normal = self._null_direction(random, home) if self.is_indefinite else None
        values.update(
            subspace_basis=self._subspace_basis(random, home, stratum), subspace_weight=self._scale(random, 0),
            invariant_basis=self._invariant_basis(home, normals_a), bivector=bivector,
            new_scale=self._scale(random, stratum), index=random.next(max(1, normals_a.shape[1])),
        )
        record = ProblemRecord(_KINDS, values, vector_fields=_VECTORS)
        object.__setattr__(record, "null_normal", null_normal)
        return record

    # The optional null normal is kept outside the kind table: it transports with the frame but is not perturbed.

    def to_problem(self, x, frame):
        p = x.to_problem(frame, self._tol)
        object.__setattr__(p, "null_normal",
                           None if x.null_normal is None else DDMatrix.from_vector(np.asarray(x.null_normal)))
        return p

    def transport(self, p, source, target):
        q = p.transport(source, target)
        object.__setattr__(q, "null_normal",
                           None if p.null_normal is None else source.transport_to(target) * p.null_normal)
        return q

    def round(self, p):
        r = p.round()
        object.__setattr__(r, "null_normal", None if p.null_normal is None else p.null_normal.to_real_vector())
        return r

    def perturb(self, p, random, delta):
        q = p.perturb(random, delta)
        object.__setattr__(q, "null_normal", p.null_normal)
        return q

    # -- invocation helpers -------------------------------------------------------------------------------------------

    @staticmethod
    def _a(k, x):
        return k.space.similitude(x.normals_a, x.scale_a)

    @staticmethod
    def _b(k, x):
        return k.space.similitude(x.normals_b, x.scale_b)

    @staticmethod
    def _rotor(k, x):
        return k.space.similitude(x.normals_rotor, x.scale_rotor)

    @staticmethod
    def _blade(k, basis: np.ndarray, weight: float):
        return k.space.scalar(weight) if basis.shape[1] == 0 else k.space.subspace(basis, weight, False)

    @staticmethod
    def _sim(s) -> SimilitudeValue:
        return SimilitudeValue(DDMatrix.from_real(np.asarray(s.get_reflection_vectors_matrix(), dtype=float)),
                               dd(float(get(s, "scaling_factor"))))

    def _span(self, s) -> SpanValue:
        return SpanValue(basis_of(s, self.dimensions), s.subspace_dimensions == 0 and float(s.weight) == 0.0)

    def _span_list(self, subspaces) -> SpanListValue:
        return SpanListValue([self._span(s) for s in subspaces])

    def _subspace_list(self, subspaces) -> SubspaceListValue:
        return SubspaceListValue([basis_of(s, self.dimensions) for s in subspaces])

    def _eigen_dictionary(self, dictionary) -> EigenSetValue:
        return EigenSetValue([EigenEntry(from_complex(complex(key)), basis_of(value, self.dimensions), False)
                              for key, value in dictionary.items()])

    @staticmethod
    def _eigenpairs(pairs) -> EigenpairListValue:
        out = []
        for eigenvalue, vector in pairs:
            z = complex(eigenvalue)
            lam = complex(z.real, 0.0) if abs(z.imag) <= 1e-8 * max(1.0, abs(z)) else z
            out.append((from_complex(lam), DDMatrix.from_vector(np.real(np.asarray(vector)).astype(float))))
        return EigenpairListValue(out)

    @staticmethod
    def _storage(s) -> StorageValue:
        data: list[float] = []
        normals = np.asarray(s.get_reflection_vectors_matrix(), dtype=float)
        data.extend(normals.ravel(order="F"))
        count = int(get(s, "count"))
        for j in range(count):
            data.extend(np.asarray(s.get_reflection_vector(j), dtype=float))
        for j in range(count):
            data.extend(np.asarray(s[j], dtype=float))
        for v in s:
            data.extend(np.asarray(v, dtype=float))
        data.append(float(get(s, "scaling_factor")))
        data.append(count)
        data.append(int(get(s, "space_dimensions")))
        data.append(1.0 if get(s, "is_proper_rotation") else 0.0)
        return StorageValue(np.array(data, dtype=float))

    @staticmethod
    def _storage_truth(p) -> StorageValue:
        data: list[float] = []
        normals = p.normals_a
        for _ in range(4):
            for j in range(normals.columns):
                for i in range(normals.rows):
                    data.append(float(normals.a[i, j]))
        data.append(float(p.scale_a))
        data.append(normals.columns)
        data.append(p.n)
        data.append(1.0 if normals.columns % 2 == 0 else 0.0)
        return StorageValue(np.array(data, dtype=float))

    # -- catalog -------------------------------------------------------------------------------------------------------

    def _build_catalog(self) -> list[Operation]:  # noqa: C901 - a port of one long C# method
        n = self.dimensions
        catalog: list[Operation] = []
        A, B, R, blade = self._a, self._b, self._rotor, self._blade
        sim = self._sim

        def add(group, name, covers, invoke, oracle, kind=OperationKind.VALUE):
            catalog.append(Operation(name, group, list(covers), invoke, oracle, kind))

        def if_a(p, factory):
            va = valid_a(p)
            return factory() if va[0] else invalid_normals(va)

        def if_ab(p, factory):
            va, vb = valid_a(p), valid_b(p)
            if not va[0]:
                return invalid_normals(va)
            if not vb[0]:
                return invalid_normals(vb)
            return factory()

        # ---- Storage and metadata --------------------------------------------------------------------------------

        add("Storage", "Stored normals, scale and counts",
            ["get_reflection_vectors_matrix", "get_reflection_vector", "__getitem__", "__iter__", "count",
             "space_dimensions", "scaling_factor", "is_proper_rotation"],
            lambda k, x: self._storage(A(k, x)), lambda p: if_a(p, lambda: self._storage_truth(p)),
            OperationKind.CONSISTENCY)

        def tolerances_actual(k, x):
            s = A(k, x)
            t = s.tolerances
            return StorageValue(np.array([t.zero, t.geometric, t.equivalence, t.rank,
                                          float(s.base_space.dimensions)]))

        add("Storage", "Tolerances and base space", ["tolerances", "base_space"], tolerances_actual,
            lambda p: if_a(p, lambda: StorageValue(np.array([p.tol.zero, p.tol.geometric, p.tol.equivalence,
                                                             p.tol.rank, float(p.n)]))),
            OperationKind.CONSISTENCY)

        # ---- Maps ------------------------------------------------------------------------------------------------

        def map_truth(p, x):
            return if_a(p, lambda: MatrixValue(versor(p.m, p.normals_a, x).scale(p.scale_a)))

        add("Maps", "MapVector", ["map_vector"], lambda k, x: vec(A(k, x).map_vector(x.vector)),
            lambda p: map_truth(p, p.vector))
        add("Maps", "MapColumnVectors", ["map_column_vectors"],
            lambda k, x: mat(A(k, x).map_column_vectors(x.columns)), lambda p: map_truth(p, p.columns))
        add("Maps", "GetIsometryMatrix", ["get_isometry_matrix"], lambda k, x: mat(A(k, x).get_isometry_matrix()),
            lambda p: if_a(p, lambda: MatrixValue(isometry_a(p))))
        add("Maps", "GetSimilarityMatrix", ["get_similarity_matrix"],
            lambda k, x: mat(A(k, x).get_similarity_matrix()),
            lambda p: if_a(p, lambda: MatrixValue(isometry_a(p).scale(p.scale_a))))

        def matrix_forms(k, x):
            s = A(k, x)
            identity = np.eye(n)
            mismatches = (_bit_mismatches(s.get_similarity_matrix(), s.map_column_vectors(identity))
                          + _bit_mismatches(s.get_isometry_matrix(),
                                            s.with_scaling_factor(1.0).map_column_vectors(identity)))
            return StorageValue(np.array([float(mismatches)]))

        add("Maps", "Matrix forms = maps of the identity (bits)", ["get_similarity_matrix", "get_isometry_matrix"],
            matrix_forms, lambda p: if_a(p, lambda: StorageValue(np.array([0.0]))), OperationKind.CONSISTENCY)

        add("Maps", "MapVector (wrong dimension)", ["map_vector"],
            lambda k, x: vec(A(k, x).map_vector(np.zeros(n + 1))),
            lambda p: UndefinedValue("vector of the wrong dimension"))

        # ---- Group operations ------------------------------------------------------------------------------------

        def product_truth(p):
            return if_ab(p, lambda: SimilitudeValue(append(p.normals_a, p.normals_b), p.scale_a * p.scale_b))

        add("Group", "Compose", ["compose"], lambda k, x: sim(A(k, x).compose(B(k, x))), product_truth)
        add("Group", "operator *", ["__mul__"], lambda k, x: sim(A(k, x) * B(k, x)), product_truth)

        def quotient_truth(p):
            if p.scale_b == 0 and valid_a(p)[0] and valid_b(p)[0]:
                return UndefinedValue("zero scale")
            return if_ab(p, lambda: SimilitudeValue(append(p.normals_a, reverse_columns(p.normals_b)),
                                                    p.scale_a / p.scale_b))

        add("Group", "operator /", ["__truediv__"], lambda k, x: sim(A(k, x) / B(k, x)), quotient_truth)

        def inverse_truth(p):
            if valid_a(p)[0] and p.scale_a == 0:
                return UndefinedValue("zero scale")
            return if_a(p, lambda: SimilitudeValue(reverse_columns(p.normals_a), ONE / p.scale_a))

        add("Group", "GetInverse", ["get_inverse"], lambda k, x: sim(A(k, x).get_inverse()), inverse_truth)
        add("Group", "GetInverse (zero scale)", ["get_inverse"],
            lambda k, x: sim(k.space.similitude(x.normals_a, 0.0).get_inverse()),
            lambda p: if_a(p, lambda: UndefinedValue("zero scale")))
        add("Group", "WithScalingFactor", ["with_scaling_factor"],
            lambda k, x: sim(A(k, x).with_scaling_factor(x.new_scale)),
            lambda p: if_a(p, lambda: SimilitudeValue(p.normals_a, p.new_scale)))
        add("Group", "NormalizeReflections", ["normalize_reflections"],
            lambda k, x: sim(A(k, x).normalize_reflections()),
            lambda p: if_a(p, lambda: SimilitudeValue(normalized_normals(p, p.normals_a), p.scale_a)))

        def reflect_truth(p, normal: Optional[DDMatrix]):
            if normal is None:
                return None
            va = valid_a(p)
            if not va[0]:
                return invalid_normals(va)
            validity = normals_valid(p, normal)
            if not validity[0]:
                return invalid_normals(validity)
            return SimilitudeValue(reflect(p.m, normal, p.normals_a), p.scale_a).with_domain_ambiguous(validity[1])

        add("Group", "ReflectInHyperplane", ["reflect_in_hyperplane"],
            lambda k, x: sim(A(k, x).reflect_in_hyperplane(x.hyperplane_normal)),
            lambda p: reflect_truth(p, p.hyperplane_normal))
        add("Group", "ReflectInHyperplane (null normal)", ["reflect_in_hyperplane"],
            lambda k, x: sim(A(k, x).reflect_in_hyperplane(x.null_normal)),
            lambda p: reflect_truth(p, p.null_normal))

        def reflect_subspace_truth(p):
            va = valid_a(p)
            if not va[0]:
                return invalid_normals(va)
            basis = p.subspace_basis
            k = basis.columns
            if k == 0 or k == p.n:
                return SimilitudeValue(p.normals_a, p.scale_a)
            gram = basis.transpose() * (p.m * basis)
            singular = np.linalg.svd(gram.to_real(), compute_uv=False)
            ratio = singular[-1] / singular[0] if singular[0] > 0.0 else 0.0
            ambiguous = 1e-2 * p.tol.zero <= ratio <= 1e2 * p.tol.zero
            if not ratio > p.tol.zero:
                return UndefinedValue("null (degenerate) subspace", ambiguous)
            projector = basis * gram.solve(basis.transpose() * p.m)
            reflected = (projector * p.normals_a).scale(dd(2.0)) - p.normals_a
            return SimilitudeValue(reflected, p.scale_a).with_domain_ambiguous(ambiguous)

        add("Group", "ReflectInSubspace", ["reflect_in_subspace"],
            lambda k, x: sim(A(k, x).reflect_in_subspace(blade(k, x.subspace_basis, x.subspace_weight))),
            reflect_subspace_truth)

        def map_similitude_truth(p):
            if valid_a(p)[0] and valid_b(p)[0] and p.scale_a == 0:
                return UndefinedValue("zero scale")
            return if_ab(p, lambda: SimilitudeValue(versor(p.m, p.normals_a, p.normals_b), p.scale_b))

        add("Group", "MapSimilitude", ["map_similitude"], lambda k, x: sim(A(k, x).map_similitude(B(k, x))),
            map_similitude_truth)

        # ---- Blades ----------------------------------------------------------------------------------------------

        def map_subspace_truth(p):
            va = valid_a(p)
            if not va[0]:
                return invalid_normals(va)
            basis = p.subspace_basis
            if basis.columns > 0 and p.scale_a == 0:
                return SpanValue(DDMatrix(p.n, 0), True)
            return SpanValue(versor(p.m, p.normals_a, basis), False)

        add("Blades", "MapSubspace", ["map_subspace"],
            lambda k, x: self._span(A(k, x).map_subspace(blade(k, x.subspace_basis, x.subspace_weight))),
            map_subspace_truth)

        add("Blades", "MapBivector", ["map_bivector"],
            lambda k, x: mat(A(k, x).map_bivector(
                k.space.bivector_from_coefficients_matrix(x.bivector)).coefficients_matrix),
            lambda p: if_a(p, lambda: MatrixValue(
                (isometry_a(p) * p.bivector * isometry_a(p).transpose()).scale(p.scale_a * p.scale_a))))

        def hyperplane_truth(p):
            if p.normals_a.columns == 0:
                return None
            return if_a(p, lambda: hyperplane(p, p.normals_a.column(min(p.index, p.normals_a.columns - 1))))

        add("Blades", "GetReflectionHyperplane", ["get_reflection_hyperplane"],
            lambda k, x: self._span(A(k, x).get_reflection_hyperplane(min(x.index, x.normals_a.shape[1] - 1))),
            hyperplane_truth)
        add("Blades", "GetReflectionHyperplanes", ["get_reflection_hyperplanes"],
            lambda k, x: self._span_list(A(k, x).get_reflection_hyperplanes()),
            lambda p: if_a(p, lambda: SpanListValue([hyperplane(p, p.normals_a.column(j))
                                                     for j in range(p.normals_a.columns)])))
        add("Blades", "IsInvariantSubspace (random blade)", ["is_invariant_subspace"],
            lambda k, x: decision(A(k, x).is_invariant_subspace(blade(k, x.subspace_basis, x.subspace_weight))),
            lambda p: if_a(p, lambda: invariance(p, p.subspace_basis)), OperationKind.DECISION)
        add("Blades", "IsInvariantSubspace (eigenspace)", ["is_invariant_subspace"],
            lambda k, x: decision(A(k, x).is_invariant_subspace(blade(k, x.invariant_basis, 1.0))),
            lambda p: if_a(p, lambda: invariance(p, p.invariant_basis)), OperationKind.DECISION)

        # ---- Classification --------------------------------------------------------------------------------------

        add("Classification", "IsInIdentityComponent", ["is_in_identity_component"],
            lambda k, x: decision(get(A(k, x), "is_in_identity_component")),
            lambda p: if_a(p, lambda: identity_component(p, p.normals_a)), OperationKind.DECISION)
        add("Classification", "IsScaledRotation", ["is_scaled_rotation"],
            lambda k, x: decision(get(A(k, x), "is_scaled_rotation")),
            lambda p: if_a(p, lambda: scaled_rotation(p, p.normals_a, p.scale_a)), OperationKind.DECISION)

        def is_rotation_truth(p):
            def truth():
                sr = scaled_rotation(p, p.normals_a, p.scale_a)
                distance = abs(float(p.scale_a - ONE))
                near_one = distance <= p.tol.zero
                if not near_one and not sr.value:
                    return DecisionValue(False, math.inf, 0.0)
                if not near_one:
                    return DecisionValue(False, distance, p.tol.zero)
                if not sr.value:
                    return sr
                return DecisionValue(True, distance, p.tol.zero)
            return if_a(p, truth)

        add("Classification", "IsRotation", ["is_rotation"], lambda k, x: decision(get(A(k, x), "is_rotation")),
            is_rotation_truth, OperationKind.DECISION)

        def has_log_truth(p):
            def truth():
                sr = scaled_rotation(p, p.normals_a, p.scale_a)
                if not sr.value:
                    return sr
                exists, ambiguous = real_logarithm_exists(eigen_a(p))
                return DecisionValue(exists, sr.quantity, sr.threshold, ambiguous)
            return if_a(p, truth)

        add("Classification", "HasBivectorLogarithm", ["has_bivector_logarithm"],
            lambda k, x: decision(get(A(k, x), "has_bivector_logarithm")), has_log_truth, OperationKind.DECISION)

        # ---- Logarithm -------------------------------------------------------------------------------------------

        add("Logarithm", "GetLogarithmMatrix (rotor)", ["get_logarithm_matrix"],
            lambda k, x: mat(R(k, x).get_logarithm_matrix()),
            lambda p: logarithm_truth(p, p.normals_rotor, p.scale_rotor, isometry_rotor(p), eigen_rotor(p), False,
                                      valid_rotor(p)))
        add("Logarithm", "GetLogarithmBivector (rotor)", ["get_logarithm_bivector"],
            lambda k, x: mat(R(k, x).get_logarithm_bivector().coefficients_matrix),
            lambda p: logarithm_truth(p, p.normals_rotor, p.scale_rotor, isometry_rotor(p), eigen_rotor(p), True,
                                      valid_rotor(p)))
        add("Logarithm", "GetLogarithmMatrix (arbitrary similitude)", ["get_logarithm_matrix"],
            lambda k, x: mat(A(k, x).get_logarithm_matrix()),
            lambda p: logarithm_truth(p, p.normals_a, p.scale_a, isometry_a(p), eigen_a(p), False, valid_a(p)))

        # ---- Eigen-analysis --------------------------------------------------------------------------------------

        add("Eigen-analysis", "GetStandardEigenspaces", ["get_standard_eigenspaces"],
            lambda k, x: self._eigen_dictionary(A(k, x).get_standard_eigenspaces()),
            lambda p: if_a(p, lambda: standard_set(eigen_a(p))))
        add("Eigen-analysis", "GetGeneralizedEigenspaces", ["get_generalized_eigenspaces"],
            lambda k, x: self._eigen_dictionary(A(k, x).get_generalized_eigenspaces()),
            lambda p: if_a(p, lambda: generalized_set(eigen_a(p))))
        add("Eigen-analysis", "GetInvariantVectorSubspaces", ["get_invariant_vector_subspaces"],
            lambda k, x: self._subspace_list(A(k, x).get_invariant_vector_subspaces()),
            lambda p: if_a(p, lambda: invariant_lines(eigen_a(p))))
        add("Eigen-analysis", "GetInvariantBivectorSubspaces", ["get_invariant_bivector_subspaces"],
            lambda k, x: self._subspace_list(A(k, x).get_invariant_bivector_subspaces()),
            lambda p: if_a(p, lambda: invariant_planes(eigen_a(p))))
        add("Eigen-analysis", "GetEigenvectors", ["get_eigenvectors"],
            lambda k, x: self._eigenpairs(A(k, x).get_eigenvectors()),
            lambda p: if_a(p, lambda: EigenpairTruthValue(isometry_a(p), standard_set(eigen_a(p)), eigen_a(p))))

        return catalog
