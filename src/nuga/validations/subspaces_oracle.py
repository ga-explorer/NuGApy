"""Oracle accuracy evaluator for the shared subspace (blade) API (port of ``Subspaces/SubspacesAccuracyEvaluator.cs``).

WittSubspace, SylvesterSubspace and CanonicalSubspace are contestants on equal terms (EuclideanSubspace joins for the
Euclidean metric), each scored against a double-double oracle that works on blades as k-vectors (Plücker coordinates):
products are evaluated by their algebraic definitions, projections, reflections, factorisations and constrained solves
by their defining linear algebra, and the Euclidean-geometry members by double-double trigonometry obtained from the
matrix exponential and logarithm.

Not ported (the Python port has no counterpart): ``ToVectorCopyToArray1D`` and the LinFloat64/XGa exports
(``ToVector2D/3D/4D/Nd``, ``ToVGa*``).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import numpy as np

from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from ..subspaces.quadratic import QuadraticSubspace
from .dd import DDMatrix, ONE, ZERO, ctx, dd, hi
from .evaluator_base import AccuracyEvaluatorBase
from .harness import (
    BladeListValue, BladeValue, Contestant, DecisionValue, MatrixValue, Operation, OperationKind, OracleFrame,
    OracleKernels, OracleValue, ResidualValue, ScalarValue, Score, SpanValue, StorageValue, TextValue, UndefinedValue,
)
from .oracle_common import (
    COLUMNS, FIXED, LOCAL, MAP, SCALAR, ProblemRecord, basis_of, configuration_name_of, decision, exact_hadamard, flags,
    get, get_witt_configurations, mat, num, rng, vec,
)
from .random import CsRandom

_KINDS = {
    "stratum": FIXED, "qa": COLUMNS, "wa": SCALAR, "qb": COLUMNS, "wb": SCALAR, "qc": COLUMNS, "wc": SCALAR,
    "qn": COLUMNS, "wn": SCALAR, "qh": COLUMNS, "wh": SCALAR, "v": COLUMNS, "normal": COLUMNS, "local": LOCAL,
    "in_span": COLUMNS, "map": MAP, "x": COLUMNS, "s": SCALAR, "t": FIXED, "index": FIXED, "seed": FIXED,
}
_VECTORS = ("v", "normal", "local", "in_span")


class SubspaceTolerances:
    def __init__(self, zero, geometric, equivalence, rank, positive, negative):
        self.zero = zero
        self.geometric = geometric
        self.equivalence = equivalence
        self.rank = rank
        self.positive = positive
        self.negative = negative

    @property
    def definite(self) -> bool:
        return self.positive == 0 or self.negative == 0

    @property
    def euclidean(self) -> bool:
        return self.negative == 0


# ---------------------------------------------------------------------------------------------------------------------
# k-vectors (Plücker coordinates) and their algebra, in double-double
# ---------------------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _layout(n: int, k: int):
    masks = OracleKernels.subsets(n, k)
    return masks, {m: i for i, m in enumerate(masks)}


class KVector:
    """A k-vector by its coefficients on the coordinate k-blades, in ascending mask order."""

    def __init__(self, dimensions: int, grade: int, coefficients: list):
        self.dimensions = dimensions
        self.grade = grade
        self.coefficients = coefficients

    @staticmethod
    def layout(n: int, k: int):
        return _layout(n, k)

    @staticmethod
    def of(basis: DDMatrix, weight) -> "KVector":
        return KVector(basis.rows, basis.columns, OracleKernels.plucker_coordinates(basis, dd_(weight)))

    @staticmethod
    def zero(n: int, k: int) -> "KVector":
        return KVector(n, k, [ZERO] * len(_layout(n, k)[0]))

    @staticmethod
    def scalar(n: int, value) -> "KVector":
        return KVector(n, 0, [dd_(value)])

    def scale(self, factor) -> "KVector":
        f = dd_(factor)
        return KVector(self.dimensions, self.grade, [c * f for c in self.coefficients])

    def add(self, other: "KVector", sign: int = 1) -> "KVector":
        return KVector(self.dimensions, self.grade,
                       [a + b if sign > 0 else a - b for a, b in zip(self.coefficients, other.coefficients)])

    @property
    def norm(self) -> float:
        return math.sqrt(sum(float(c) * float(c) for c in self.coefficients))

    def contract(self, covector: DDMatrix) -> "KVector":
        """a⌋X given the covector M·a."""
        n = self.dimensions
        if self.grade == 0:
            return KVector.zero(n, 0)
        masks, _ = _layout(n, self.grade - 1)
        _, source_index = _layout(n, self.grade)
        result = []
        for mask in masks:
            total = ZERO
            for i in range(n):
                if mask & (1 << i):
                    continue
                position = bin(mask & ((1 << i) - 1)).count("1")
                term = covector[i, 0] * self.coefficients[source_index[mask | (1 << i)]]
                total = total + term if position % 2 == 0 else total - term
            result.append(total)
        return KVector(n, self.grade - 1, result)


def dd_(x):
    return dd(float(x)) if isinstance(x, (int, float, np.floating, np.integer)) else x


FULL, EXACT_LOSS, UNDECIDED = "Full", "ExactLoss", "Undecided"


def image_rank(columns: DDMatrix, rank_tolerance: float) -> str:
    k = columns.columns
    if k == 0:
        return FULL
    diagonal = []
    q: list[DDMatrix] = []
    largest = 0.0
    for j in range(k):
        v = columns.column(j)
        original = max(v.norm, 1e-300)
        for _ in range(2):
            for qi in q:
                v = v - qi.scale((qi.transpose() * v)[0, 0])
        norm = v.frobenius_norm()
        d = float(norm)
        diagonal.append(d)
        largest = max(largest, d)
        if d <= 1e-24 * original:
            return EXACT_LOSS
        q.append(v.map(lambda z, norm=norm: z / norm))
    if k == 1:
        return FULL if diagonal[0] > 0.0 else EXACT_LOSS
    threshold = max(rank_tolerance * largest, rank_tolerance)
    return FULL if all(d > 100.0 * threshold for d in diagonal) else UNDECIDED


def reverse_sign(grade: int) -> int:
    return 1 if grade * (grade - 1) // 2 % 2 == 0 else -1


def left_contraction(metric: DDMatrix, q: DDMatrix, weight, x: KVector) -> KVector:
    if q.columns > x.grade:
        return KVector.scalar(x.dimensions, ZERO)
    result = x
    for j in range(q.columns - 1, -1, -1):
        result = result.contract(metric * q.column(j))
    return result.scale(weight)


def right_contraction(metric: DDMatrix, qa: DDMatrix, wa, qb: DDMatrix, wb) -> KVector:
    r, s = qa.columns, qb.columns
    n = metric.rows
    if s > r:
        return KVector.scalar(n, ZERO)
    reversed_a = KVector.of(qa, wa).scale(reverse_sign(r))
    inner = left_contraction(metric, qb, dd_(wb) * reverse_sign(s), reversed_a)
    return inner.scale(reverse_sign(r - s))


# -- double-double scalar functions ------------------------------------------------------------------------------------


def dd_exp(x):
    return ctx.exp(x)


def dd_log(x):
    return ctx.log(x)


def cos_sin(x):
    return ctx.cos(x), ctx.sin(x)


def atan2(y, x):
    if y == 0:
        return ZERO if float(x) >= 0.0 else ctx.pi
    return ctx.atan2(y, x)


# -- double-double linear algebra ----------------------------------------------------------------------------------------


def jacobi_svd(d: DDMatrix):
    """Thin SVD D = U·diag(σ)·Vᵀ by one-sided (Hestenes) Jacobi in double-double, σ descending."""
    m, k = d.rows, d.columns
    u = d.a.copy()
    v = DDMatrix.identity(k).a.copy()
    two = dd(2.0)
    for _ in range(80):
        rotated = False
        for p in range(k - 1):
            for q in range(p + 1, k):
                alpha = beta = gamma = ZERO
                for i in range(m):
                    alpha += u[i, p] * u[i, p]
                    beta += u[i, q] * u[i, q]
                    gamma += u[i, p] * u[i, q]
                if gamma == 0 or float(abs(gamma)) <= 1e-33 * math.sqrt(float(alpha) * float(beta)):
                    continue
                rotated = True
                zeta = (beta - alpha) / (two * gamma)
                t = (ONE if float(zeta) >= 0.0 else -ONE) / (abs(zeta) + ctx.sqrt(ONE + zeta * zeta))
                c = ONE / ctx.sqrt(ONE + t * t)
                s = c * t
                for i in range(m):
                    a, b = u[i, p], u[i, q]
                    u[i, p] = c * a - s * b
                    u[i, q] = s * a + c * b
                for i in range(k):
                    a, b = v[i, p], v[i, q]
                    v[i, p] = c * a - s * b
                    v[i, q] = s * a + c * b
        if not rotated:
            break
    sigma = []
    for j in range(k):
        norm = ZERO
        for i in range(m):
            norm += u[i, j] * u[i, j]
        sj = ctx.sqrt(norm)
        sigma.append(sj)
        for i in range(m):
            u[i, j] = ZERO if sj == 0 else u[i, j] / sj
    order = sorted(range(k), key=lambda j: -float(sigma[j]))
    su = DDMatrix(m, k)
    sv = DDMatrix(k, k)
    for j, o in enumerate(order):
        su.a[:, j] = u[:, o]
        sv.a[:, j] = v[:, o]
    return su, [sigma[o] for o in order], sv


def principal_angles(qa: DDMatrix, qb: DDMatrix) -> list:
    _, cos, _ = jacobi_svd(qa.transpose() * qb)
    rejected = qb - qa * (qa.transpose() * qb)
    _, sin, _ = jacobi_svd(rejected)
    k = len(cos)
    return [atan2(sin[k - 1 - i], cos[i]) for i in range(k)]


def gram_eigenvalues(metric: DDMatrix, q: DDMatrix) -> np.ndarray:
    if q.columns == 0:
        return np.zeros(0)
    return np.linalg.eigvalsh((q.transpose() * (metric * q)).to_real())


def gram_rank(p, q: DDMatrix):
    eigenvalues = gram_eigenvalues(p.m, q)
    if eigenvalues.size == 0:
        return 0, False, math.inf, 0.0
    largest = float(np.max(np.abs(eigenvalues)))
    tau = p.tol.rank * max(p.mu, largest)
    smallest = float(np.min(np.abs(eigenvalues)))
    rank = int(np.sum(np.abs(eigenvalues) > tau))
    ambiguous = bool(np.any((np.abs(eigenvalues) >= 1e-2 * tau) & (np.abs(eigenvalues) <= 1e2 * tau)))
    return rank, ambiguous, smallest, tau


def projector(p, q: DDMatrix) -> Optional[DDMatrix]:
    n = p.n
    if q.columns == 0:
        return DDMatrix(n, n)
    if q.columns == n:
        return DDMatrix.identity(n)
    rank, ambiguous, _, _ = gram_rank(p, q)
    if rank < q.columns or ambiguous:
        return None
    gram = q.transpose() * (p.m * q)
    return q * gram.solve(q.transpose() * p.m)


def gram_determinant(p, q: DDMatrix):
    return ONE if q.columns == 0 else (q.transpose() * (p.m * q)).determinant()


def factor_truth(qa: DDMatrix, wa, qc: DDMatrix, wc) -> Optional[KVector]:
    k, j = qa.columns, qc.columns
    if j > k:
        return None
    if j == 0:
        return KVector.of(qa, dd_(wa) / dd_(wc))
    qc_orthonormal = qc.orthonormalize()
    if qc_orthonormal.columns != j:
        return None
    rest = qa - qc_orthonormal * (qc_orthonormal.transpose() * qa)
    u, sigma, _ = jacobi_svd(rest)
    basis = u.sub_columns(0, k - j)
    for i in range(k - j):
        if not (float(sigma[i]) > 1e-8):
            return None
    product = KVector.of(basis.append(qc), wc)
    a = KVector.of(qa, wa)
    dot_ = ZERO
    norm_sq = ZERO
    for ac, pc in zip(a.coefficients, product.coefficients):
        dot_ += ac * pc
        norm_sq += pc * pc
    if norm_sq == ZERO:                              # B29: oracle limitation, not a crash
        return None
    return KVector.of(basis, dot_ / norm_sq)


def zero_blade_truth(scale: float) -> ResidualValue:
    def residual(actual):
        if isinstance(actual, BladeValue):
            return Score(math.sqrt(sum(float(c) ** 2 for c in actual.plucker)) / max(scale, 1e-300))
        return Score(math.inf, f"unexpected output type {type(actual).__name__}")

    return ResidualValue(residual, "zero blade")


def blade_truth(x: KVector, scale: float, unoriented: bool = False) -> OracleValue:
    if not (x.norm > 1e-20 * max(scale, 1e-300)):
        return zero_blade_truth(scale)
    return BladeValue(x.dimensions, x.grade, x.coefficients, unoriented)


def decide(value: bool, *parts) -> DecisionValue:
    if not parts:
        return DecisionValue(value, math.inf, 0.0)
    decisive = min(parts, key=lambda t: abs(math.log(max(t[0], 1e-300) / max(t[1], 1e-300))))
    ratio = decisive[0] / max(decisive[1], 1e-300)
    return DecisionValue(value, decisive[0], decisive[1], 1e-2 <= ratio <= 1e2)


def contract_onto_pseudoscalar(metric: DDMatrix, q: DDMatrix, w) -> KVector:
    return left_contraction(metric, q, w, KVector.of(DDMatrix.identity(metric.rows), ONE))


def hodge_dual(q: DDMatrix, w) -> KVector:
    return contract_onto_pseudoscalar(DDMatrix.identity(q.rows), q, w).scale(reverse_sign(q.columns))


def join_basis(q1: DDMatrix, q2: DDMatrix) -> Optional[DDMatrix]:
    all_ = q1.append(q2)
    if all_.columns == 0:
        return all_
    u, sigma, _ = jacobi_svd(all_)
    largest = float(sigma[0])
    if not (largest > 0.0):
        return DDMatrix(q1.rows, 0)
    rank = 0
    for s in sigma:
        ratio = float(s) / largest
        if 1e-14 <= ratio <= 1e-7:
            return None
        if ratio > 1e-10:
            rank += 1
    return u.sub_columns(0, rank)


def meet_basis(qa: DDMatrix, qb: DDMatrix) -> Optional[DDMatrix]:
    if qa.columns == 0 or qb.columns == 0:
        return DDMatrix(qa.rows, 0)
    u, sigma, _ = jacobi_svd(qa.transpose() * qb)
    count = 0
    for s in sigma:
        gap = 1.0 - float(s)
        if 1e-12 < gap <= 1e-4:
            return None
        if gap <= 1e-12:
            count += 1
    return (qa * u).sub_columns(0, count)


def karcher_span(subspaces: list[DDMatrix]) -> Optional[DDMatrix]:
    q = subspaces[0]
    k, n = q.columns, q.rows
    for _ in range(300):
        delta = DDMatrix(n, k)
        for s in subspaces:
            cross = q.transpose() * s
            d = s * cross.inverse() - q
            u, sigma, v = jacobi_svd(d)
            at = DDMatrix(k, k)
            for j in range(k):
                at.a[j, j] = atan2(sigma[j], ONE)
            delta = delta + u * at * v.transpose()
        delta = delta.scale(ONE / dd(len(subspaces)))
        step = delta.norm
        u, sigma, v = jacobi_svd(delta)
        cos = DDMatrix(k, k)
        sin = DDMatrix(k, k)
        for j in range(k):
            c, s_ = cos_sin(sigma[j])
            cos.a[j, j] = c
            sin.a[j, j] = s_
        q = ((q * v * cos + u * sin) * v.transpose()).orthonormalize()
        if q.columns != k:
            return None
        if step < 1e-30:
            break
    return q


# ---------------------------------------------------------------------------------------------------------------------
# The evaluator
# ---------------------------------------------------------------------------------------------------------------------


class SubspacesAccuracyEvaluator(AccuracyEvaluatorBase):
    STRATA = ("generic", "structured", "wide-range")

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
        super().__init__("Subspaces", configuration_name_of(witt_space, space_name), witt_space.dimensions, trials,
                         seed)
        self.witt_space = witt_space
        self.canonical_space = witt_space.to_canonical_space()
        self.sylvester_space = witt_space.to_sylvester_space()
        n = self.dimensions
        identity = np.eye(n)
        witt_metric = DDMatrix.from_real(witt_space.get_metric_weighted_column_vectors(identity))
        canonical_d = np.asarray(self.canonical_space.get_metric_weighted_column_vectors(identity), dtype=float)
        canonical_metric = DDMatrix.from_real(canonical_d)
        hadamard = exact_hadamard(np.asarray(witt_space.get_hadamard_matrix(), dtype=float))
        self.witt_frame = OracleFrame("Witt", witt_metric, DDMatrix.identity(n))
        self.canonical_frame = OracleFrame("canonical", canonical_metric, hadamard)
        self.startup_notes: list[str] = []
        d = DDMatrix.relative_distance(hadamard.transpose() * witt_metric * hadamard, canonical_metric)
        if d > 1e-28:
            self.startup_notes.append(f"[{self.configuration_name}] warning: Hᵀ·M_W·H differs from M_C by {d:.3E}.")
        positive = int(np.sum(np.diag(canonical_d) > 0.0))
        negative = int(np.sum(np.diag(canonical_d) < 0.0))
        t = witt_space.tolerances
        self._tol = SubspaceTolerances(t.zero, t.geometric, t.equivalence, t.rank, positive, negative)
        self.euclidean_space = (witt_space.to_euclidean_space()
                                if get(witt_space, "is_euclidean") and self._tol.euclidean else None)
        self._contestants = [
            Contestant("Witt", "W", self.witt_frame, witt_space),
            Contestant("Sylvester", "S", self.witt_frame, self.sylvester_space),
            Contestant("Canonical", "C", self.canonical_frame, self.canonical_space),
        ]
        if self.euclidean_space is not None:
            self._contestants.append(Contestant("Euclidean", "E", self.witt_frame, self.euclidean_space))
        self._catalog = self._build_catalog()

    @property
    def is_indefinite(self) -> bool:
        return self._tol.positive > 0 and self._tol.negative > 0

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
        return [QuadraticSubspace]

    def run(self) -> None:
        for note in self.startup_notes:
            self.out(note)
        super().run()

    # -- generation ---------------------------------------------------------------------------------------------------

    def _uniform_matrix(self, random: CsRandom, columns: int) -> DDMatrix:
        n = self.dimensions
        out = DDMatrix(n, columns)
        for j in range(columns):
            for i in range(n):
                out.a[i, j] = dd(2.0 * random.next_double() - 1.0)
        return out

    @staticmethod
    def _wide_scale(random: CsRandom, max_exponent: float) -> float:
        return 10.0 ** (-6.0 + (max_exponent + 6.0) * random.next_double())

    def _signed_wide_scale(self, random: CsRandom, max_exponent: float) -> float:
        return (-1.0 if random.next(2) == 0 else 1.0) * self._wide_scale(random, max_exponent)

    @staticmethod
    def _signed_weight(random: CsRandom) -> float:
        return (-1.0 if random.next(2) == 0 else 1.0) * (0.5 + 1.5 * random.next_double())

    def _weight(self, random: CsRandom, stratum: int) -> float:
        return self._signed_wide_scale(random, 20.0) if stratum == 2 else self._signed_weight(random)

    def _random_basis(self, random: CsRandom, k: int) -> DDMatrix:
        for _ in range(100):
            q = self._uniform_matrix(random, k).orthonormalize()
            if q.columns == k:
                return q
        raise RuntimeError("Could not draw a basis.")

    @staticmethod
    def _norm_ratio(frame: OracleFrame, v: DDMatrix) -> float:
        e = (v.transpose() * v)[0, 0]
        return 0.0 if e == 0 else float((v.transpose() * (frame.metric * v))[0, 0] / e)

    def _generic_vector(self, random: CsRandom, frame: OracleFrame, sign: int) -> DDMatrix:
        for _ in range(5000):
            v = self._uniform_matrix(random, 1)
            ratio = self._norm_ratio(frame, v)
            if sign != 0 and np.sign(ratio) != sign:
                continue
            if abs(ratio) >= 0.1:
                return v
        raise RuntimeError("Could not draw a generic vector.")

    def _null_basis(self, random: CsRandom, frame: OracleFrame, k: int) -> DDMatrix:
        m = frame.metric
        a = self._generic_vector(random, frame, +1)
        b = self._generic_vector(random, frame, -1)
        qa = (a.transpose() * (m * a))[0, 0]
        qb = (b.transpose() * (m * b))[0, 0]
        c = (a.transpose() * (m * b))[0, 0]
        t = (-c + ctx.sqrt(c * c - qa * qb)) / qb
        u = a + b.scale(t)
        mu = m * u
        s = self._uniform_matrix(random, 1)
        basis = u
        for _ in range(1, k):
            r = self._uniform_matrix(random, 1)
            basis = basis.append(r - s.scale((mu.transpose() * r)[0, 0] / (mu.transpose() * s)[0, 0]))
        return basis.orthonormalize()

    def _near_basis(self, random: CsRandom, q: DDMatrix) -> DDMatrix:
        if q.columns == 0:
            return q
        size = 10.0 ** (-9.0 + 6.0 * random.next_double())
        return (q + self._uniform_matrix(random, q.columns).scale(dd(size))).orthonormalize()

    @staticmethod
    def _random_coefficients(random: CsRandom, rows: int, columns: int) -> DDMatrix:
        out = DDMatrix(rows, columns)
        for j in range(columns):
            for i in range(rows):
                out.a[i, j] = dd(2.0 * random.next_double() - 1.0)
        return out

    def generate(self, random: CsRandom, home: OracleFrame, stratum: int):
        n = self.dimensions
        k = random.next(n + 1)
        qa = DDMatrix(n, 0) if k == 0 else self._random_basis(random, k)
        qb = DDMatrix(n, 0) if k == 0 else self._random_basis(random, k)
        j = random.next(n + 1)
        qc = DDMatrix(n, 0) if j == 0 else self._random_basis(random, j)
        if stratum == 1:
            case = random.next(3)
            if case == 0:
                qb = self._near_basis(random, qa)
            elif case == 1:
                if self.is_indefinite and 0 < k < n:          # B28: full null basis impossible
                    qa = self._null_basis(random, home, k)
            elif k > 0:
                inner = random.next_in(1, k + 1)
                qc = (qa * self._random_coefficients(random, k, inner)).orthonormalize()
        kn = max(k, 1)
        qn = self._null_basis(random, home, kn) if self.is_indefinite else self._random_basis(random, kn)
        normal_h = self._uniform_matrix(random, 1)
        qh = normal_h.append(DDMatrix.identity(n)).orthonormalize().sub_columns(1, n - 1)
        v = self._uniform_matrix(random, 1)
        local = DDMatrix(k, 1)
        for i in range(k):
            local.a[i, 0] = dd(2.0 * random.next_double() - 1.0)
        if stratum == 2:
            v = v.scale(dd(self._wide_scale(random, 60.0)))
            local = local.scale(dd(self._wide_scale(random, 60.0)))
        in_span = qa * local
        values = dict(
            stratum=stratum, qa=qa.to_real(), wa=self._weight(random, stratum), qb=qb.to_real(),
            wb=self._weight(random, stratum), qc=qc.to_real(), wc=self._weight(random, stratum), qn=qn.to_real(),
            wn=self._signed_weight(random), qh=qh.to_real(), wh=self._signed_weight(random), v=v.to_real_vector(),
            normal=self._generic_vector(random, home, 0).to_real_vector(),
            local=np.zeros(0) if k == 0 else local.to_real_vector(),
            in_span=np.zeros(n) if k == 0 else in_span.to_real_vector(),
            map=self._uniform_matrix(random, n).to_real(), x=self._uniform_matrix(random, min(n, 3)).to_real(),
            s=self._signed_weight(random), t=0.05 + 0.9 * random.next_double(), index=random.next(n + 1),
            seed=random.next(),
        )
        return ProblemRecord(_KINDS, values, vector_fields=_VECTORS)

    def to_problem(self, x, frame):
        return x.to_problem(frame, self._tol)

    def transport(self, p, source, target):
        return p.transport(source, target)

    def round(self, p):
        return p.round()

    def perturb(self, p, random, delta):
        return p.perturb(random, delta)

    # -- invocation helpers -------------------------------------------------------------------------------------------

    @staticmethod
    def _sub(k: Contestant, q: np.ndarray, w: float):
        return k.space.scalar(w) if q.shape[1] == 0 else k.space.subspace(q, w, True)

    def _a(self, k, x):
        return self._sub(k, x.qa, x.wa)

    def _b(self, k, x):
        return self._sub(k, x.qb, x.wb)

    def _c(self, k, x):
        return self._sub(k, x.qc, x.wc)

    def _null(self, k, x):
        return self._sub(k, x.qn, x.wn)

    def _hyperplane(self, k, x):
        return self._sub(k, x.qh, x.wh)

    def _factor(self, k, x):
        return self._sub(k, x.qa[:, :max(x.qa.shape[1] - 1, 0)].copy(), 1.0)

    def _scaled(self, k, x, factor):
        return self._sub(k, x.qa, factor * x.wa)

    def _reversed(self, k, x):
        if x.qa.shape[1] == 0:
            return k.space.scalar(-x.wa)
        q = x.qa.copy()
        q[:, 0] = -q[:, 0]
        return k.space.subspace(q, x.wa, True)

    def _blade(self, s, unoriented=False) -> BladeValue:
        return BladeValue.from_basis(basis_of(s, self.dimensions), dd(float(s.weight)), unoriented)

    def _span_of(self, s) -> SpanValue:
        return SpanValue(basis_of(s, self.dimensions), False)

    def _blade_list(self, subspaces) -> BladeListValue:
        return BladeListValue([self._blade(s, True) for s in subspaces])

    @staticmethod
    def _raw(s) -> list:
        data = [float(s.subspace_dimensions), float(s.weight)]
        if s.subspace_dimensions > 0:
            data.extend(np.asarray(s.get_basis_matrix(), dtype=float).ravel(order="F"))
        return data

    @staticmethod
    def _raw_truth(q: DDMatrix, w: float) -> list:
        data = [float(q.columns), float(w)]
        if q.columns > 0:
            data.extend(q.to_column_major_array())
        return data

    @staticmethod
    def _determinant_value(data) -> ScalarValue:
        sign, log_abs = data[0], data[1]  # (sign, log|det|) or (sign, log|det|, value)
        return ScalarValue(dd(0.0 if sign == 0 else (1.0 if sign > 0 else -1.0) * math.exp(log_abs)))

    # -- catalog -------------------------------------------------------------------------------------------------------

    def _build_catalog(self) -> list[Operation]:  # noqa: C901 - a port of one long C# method
        n = self.dimensions
        catalog: list[Operation] = []
        applies = TextValue("")
        A, B, C = self._a, self._b, self._c

        def add(group, name, covers, invoke, oracle, kind=OperationKind.VALUE, across=False):
            catalog.append(Operation(name, group, list(covers), invoke, oracle, kind, across))

        def absf(w) -> float:
            return abs(float(w))

        def K(p) -> int:
            return p.qa.columns

        def KA(p) -> KVector:
            return KVector.of(p.qa, p.wa)

        def KB(p) -> KVector:
            return KVector.of(p.qb, p.wb)

        def KC(p) -> KVector:
            return KVector.of(p.qc, p.wc)

        def q_factor(p) -> DDMatrix:
            return p.qa.sub_columns(0, max(p.qa.columns - 1, 0))

        def q_reversed(p) -> DDMatrix:
            q = p.qa.copy()
            if q.columns > 0:
                q.a[:, 0] = -q.a[:, 0]
            return q

        def w_reversed(p):
            return -p.wa if p.qa.columns == 0 else p.wa

        def degenerate(p, q) -> bool:
            if q.columns == 0:
                return False
            rank, ambiguous, _, _ = gram_rank(p, q)
            return rank < q.columns or ambiguous

        def magnitude_squared(p):
            return p.wa * p.wa * gram_determinant(p, p.qa)

        def gram_scale(p, k) -> float:
            return p.mu ** k

        # ---- Data ------------------------------------------------------------------------------------------------
        def shape_invoke(k, x):
            a = A(k, x)
            return flags(a.space_dimensions, a.subspace_dimensions, a.dual_subspace_dimensions, a.grade, len(a),
                         get(a, "base_space").dimensions, get(a, "base_grassmann_space").dimensions)

        add("Data", "Shape and counts", ["SpaceDimensions", "SubspaceDimensions", "DualSubspaceDimensions", "Grade",
                                         "Count", "BaseSpace", "BaseGrassmannSpace"], shape_invoke,
            lambda p: flags(p.n, K(p), p.n - K(p), K(p), K(p), p.n, p.n), OperationKind.CONSISTENCY)

        def tol_invoke(k, x):
            t = A(k, x).tolerances
            return flags(t.zero, t.geometric, t.equivalence, t.rank)

        add("Data", "Tolerances", ["Tolerances"], tol_invoke,
            lambda p: flags(p.tol.zero, p.tol.geometric, p.tol.equivalence, p.tol.rank), OperationKind.CONSISTENCY)

        def weights_invoke(k, x):
            a = A(k, x)
            return flags(a.weight, get(a, "abs_weight"), get(a, "base_grassmann_subspace").weight)

        add("Data", "Weights", ["Weight", "AbsWeight", "BaseGrassmannSubspace"], weights_invoke,
            lambda p: flags(hi(p.wa), abs(hi(p.wa)), hi(p.wa)), OperationKind.CONSISTENCY)

        def grade_flags_invoke(k, x):
            a = A(k, x)
            return flags(get(a, "is_scalar"), get(a, "is_vector"), get(a, "is_bivector"), get(a, "is_trivector"),
                         a.is_of_grade(x.index), get(a, "is_zero"), a.is_near_zero(), a.is_near_zero(1e-9),
                         get(a, "is_near_unit_weight"))

        def grade_flags_truth(p):
            w = abs(hi(p.wa))
            return flags(K(p) == 0, K(p) == 1, K(p) == 2, K(p) == 3, K(p) == p.index, w == 0.0, w <= p.tol.zero,
                         w <= 1e-9, abs(w - 1.0) <= p.tol.equivalence)

        add("Data", "Grade and weight flags", ["IsScalar", "IsVector", "IsBivector", "IsTrivector", "IsOfGrade",
                                               "IsZero", "IsNearZero", "IsNearUnitWeight"],
            grade_flags_invoke, grade_flags_truth, OperationKind.CONSISTENCY)
        add("Data", "IsValid", ["IsValid"], lambda k, x: flags(A(k, x).is_valid(), A(k, x).is_valid(1e-6)),
            lambda _: flags(True, True), OperationKind.CONSISTENCY)

        def weighted_gram_truth(p):
            if K(p) == 0:
                return None
            gram = p.qa.transpose() * (p.m * p.qa)
            c2 = dd_exp(dd_log(abs(p.wa)) * dd(2.0 / K(p)))
            weighted = gram.scale(c2)
            if hi(p.wa) < 0.0:
                kk = K(p)
                for i in range(kk):
                    weighted.a[kk - 1, i] = -weighted.a[kk - 1, i]
                    weighted.a[i, kk - 1] = -weighted.a[i, kk - 1]
            return MatrixValue(weighted)

        add("Data", "WeightedMetricGramMatrix", ["WeightedMetricGramMatrix"],
            lambda k, x: mat(get(A(k, x), "weighted_metric_gram_matrix")), weighted_gram_truth)
        add("Data", "MetricGramMatrixDeterminant", ["MetricGramMatrixDeterminant"],
            lambda k, x: self._determinant_value(get(A(k, x), "metric_gram_matrix_determinant")),
            lambda p: ScalarValue(gram_determinant(p, p.qa), gram_scale(p, K(p))))

        def gram_rank_truth(p):
            rank, ambiguous, _, _ = gram_rank(p, p.qa)
            return None if ambiguous else flags(rank)

        add("Data", "MetricGramRank", ["MetricGramRank"], lambda k, x: flags(get(A(k, x), "metric_gram_rank")),
            gram_rank_truth, OperationKind.CONSISTENCY)

        def null_decision(p, q):
            if q.columns == 0:
                return DecisionValue(False, math.inf, 0.0)
            rank, _, smallest, tau = gram_rank(p, q)
            return decide(rank < q.columns, (smallest, tau))

        add("Data", "IsNull", ["IsNull"], lambda k, x: decision(get(A(k, x), "is_null")),
            lambda p: null_decision(p, p.qa), OperationKind.DECISION)
        add("Data", "IsNull (null blade)", ["IsNull"], lambda k, x: decision(get(self._null(k, x), "is_null")),
            lambda p: null_decision(p, p.qn), OperationKind.DECISION)
        add("Data", "MetricVolume", ["MetricVolume"], lambda k, x: num(get(A(k, x), "metric_volume")),
            lambda p: None if degenerate(p, p.qa) else ScalarValue(ctx.sqrt(abs(gram_determinant(p, p.qa)))))

        # ---- Index-defined data ----------------------------------------------------------------------------------
        def indexers_invoke(k, x):
            a = A(k, x)
            data = []
            for i in range(x.qa.shape[1]):
                data.extend(np.asarray(a[i], dtype=float))
            for c in range(x.qa.shape[1]):
                for r in range(n):
                    data.append(float(a[r, c]))
            return StorageValue(np.array(data))

        def qa_twice(p, times=2):
            q = list(p.qa.to_column_major_array())
            return StorageValue(np.array(q * times))

        add("Index-defined", "Indexers", ["Item"], indexers_invoke, lambda p: qa_twice(p, 2),
            OperationKind.CONSISTENCY)

        def basis_vectors_invoke(k, x):
            a = A(k, x)
            data = []
            for i in range(x.qa.shape[1]):
                data.extend(np.asarray(a.basis_vector(i), dtype=float))
            for v in get(a, "basis_vectors"):
                data.extend(np.asarray(v, dtype=float))
            for v in a:
                data.extend(np.asarray(v, dtype=float))
            return StorageValue(np.array(data))

        add("Index-defined", "BasisVector, BasisVectors and GetEnumerator",
            ["BasisVector", "BasisVectors", "GetEnumerator"], basis_vectors_invoke, lambda p: qa_twice(p, 3),
            OperationKind.CONSISTENCY)

        def basis_matrix_invoke(k, x):
            a = A(k, x)
            return StorageValue(np.concatenate([np.asarray(a.get_basis_matrix(), dtype=float).ravel(order="F"),
                                                np.asarray(a.get_weighted_basis_matrix(), dtype=float).ravel(
                                                    order="F")]))

        def basis_matrix_truth(p):
            q = p.qa.to_column_major_array()
            return StorageValue(np.concatenate([q, q * hi(p.wa)]))

        add("Index-defined", "GetBasisMatrix and GetWeightedBasisMatrix",
            ["GetBasisMatrix", "GetWeightedBasisMatrix"], basis_matrix_invoke, basis_matrix_truth,
            OperationKind.CONSISTENCY)
        add("Index-defined", "Clone and WithWeight", ["Clone", "WithWeight"],
            lambda k, x: StorageValue(np.array(self._raw(A(k, x).clone()) + self._raw(A(k, x).with_weight(x.s)))),
            lambda p: StorageValue(np.array(self._raw_truth(p.qa, hi(p.wa)) + self._raw_truth(p.qa, hi(p.s)))),
            OperationKind.CONSISTENCY)

        def set_space_invoke(k, x):
            a = A(k, x)
            data = []
            for sp in (self.witt_space, self.canonical_space, self.sylvester_space):
                data += self._raw(a.set_space(sp)) + self._raw(a.set_space(sp, x.s))
            return StorageValue(np.array(data))

        def set_space_truth(p, times=3):
            plain = self._raw_truth(p.qa, hi(p.wa))
            weighted = self._raw_truth(p.qa, hi(p.s))
            return StorageValue(np.array((plain + weighted) * times))

        add("Index-defined", "SetSpace (all representations, with and without weight)", ["SetSpace"],
            set_space_invoke, set_space_truth, OperationKind.CONSISTENCY)
        if self.euclidean_space is not None:
            es = self.euclidean_space
            add("Index-defined", "SetSpace (Euclidean, with and without weight)", ["SetSpace"],
                lambda k, x: StorageValue(np.array(self._raw(A(k, x).set_space(es))
                                                   + self._raw(A(k, x).set_space(es, x.s)))),
                lambda p: set_space_truth(p, 1), OperationKind.CONSISTENCY)

        def vector_truth(p):
            return MatrixValue(p.qa.column(0).scale(p.wa)) if K(p) == 1 else UndefinedValue("not a vector")

        add("Index-defined", "ToVector", ["ToVector"], lambda k, x: vec(A(k, x).to_vector()), vector_truth)
        add("Index-defined", "ToVectorAsArray1D", ["ToVectorAsArray1D"],
            lambda k, x: vec(np.asarray(A(k, x).to_vector_as_array_1d(), dtype=float)), vector_truth)

        def bivector_matrix_truth(p):
            if K(p) != 2:
                return UndefinedValue("not a bivector")
            u, v = p.qa.column(0), p.qa.column(1)
            return MatrixValue((u * v.transpose() - v * u.transpose()).scale(p.wa))

        add("Index-defined", "GetBivectorMatrix", ["GetBivectorMatrix"],
            lambda k, x: mat(A(k, x).get_bivector_matrix()), bivector_matrix_truth)

        def spanning_invoke(k, x):
            vectors = list(A(k, x).spanning_vectors())
            m = DDMatrix(n, len(vectors))
            for j, v in enumerate(vectors):
                for i in range(n):
                    m.a[i, j] = dd(float(v[i]))
            return MatrixValue(m)

        def spanning_truth(p):
            if K(p) == 0:
                return None
            c = dd_exp(dd_log(abs(p.wa)) / dd(K(p)))
            m = p.qa.scale(c)
            if hi(p.wa) < 0.0:
                m.a[:, K(p) - 1] = -m.a[:, K(p) - 1]
            return MatrixValue(m)

        add("Index-defined", "SpanningVectors", ["SpanningVectors"], spanning_invoke, spanning_truth)
        add("Index-defined", "BasisVectorsAsSubspaces", ["BasisVectorsAsSubspaces"],
            lambda k, x: self._blade_list(A(k, x).basis_vectors_as_subspaces()),
            lambda p: BladeListValue([BladeValue.from_basis(p.qa.column(j), ONE, True) for j in range(K(p))]))

        def spanning_subspaces_truth(p):
            if K(p) == 0:
                return BladeListValue([])
            c = dd_exp(dd_log(abs(p.wa)) / dd(K(p)))
            return BladeListValue([BladeValue.from_basis(p.qa.column(j), c, True) for j in range(K(p))])

        add("Index-defined", "SpanningVectorsAsSubspaces", ["SpanningVectorsAsSubspaces"],
            lambda k, x: self._blade_list(A(k, x).spanning_vectors_as_subspaces()), spanning_subspaces_truth)

        def dictionary_value(dictionary, grade):
            masks, _ = KVector.layout(n, grade)
            result = DDMatrix(len(masks), 1)
            found = 0
            keyed = {tuple(sorted(int(i) for i in key)): float(v) for key, v in dictionary.items()}
            for i, mask in enumerate(masks):
                key = tuple(OracleKernels.mask_indices(mask))
                if key in keyed:
                    result.a[i, 0] = dd(keyed[key])
                    found += 1
            if found == len(keyed):
                return MatrixValue(result)
            return MatrixValue(result.map(lambda _: dd(math.nan)))

        def dictionary_truth(p, scale):
            coefficients = KA(p).scale(scale).coefficients
            threshold = p.tol.zero * max(abs(float(c)) for c in coefficients)
            result = DDMatrix(len(coefficients), 1)
            for i, c in enumerate(coefficients):
                result.a[i, 0] = c if abs(float(c)) > threshold else ZERO
            return MatrixValue(result, absf(p.wa) * absf(scale))

        add("Index-defined", "GetGaBasisScalarDictionary", ["GetGaBasisScalarDictionary"],
            lambda k, x: dictionary_value(A(k, x).get_ga_basis_scalar_dictionary(1.0), x.qa.shape[1]),
            lambda p: dictionary_truth(p, ONE))
        add("Index-defined", "GetGaBasisScalarDictionary (scaled)", ["GetGaBasisScalarDictionary"],
            lambda k, x: dictionary_value(A(k, x).get_ga_basis_scalar_dictionary(x.s), x.qa.shape[1]),
            lambda p: dictionary_truth(p, p.s))

        labels = [f"b{i}" for i in range(1, n + 1)]
        add("Index-defined", "ToGaText", ["ToGaText", "ToString"],
            lambda k, x: TextValue(str(A(k, x).to_ga_text(None)) + "|" + str(A(k, x))), lambda _: applies,
            OperationKind.CONSENSUS)
        add("Index-defined", "ToGaText (labels)", ["ToGaText"],
            lambda k, x: TextValue(str(A(k, x).to_ga_text(labels))), lambda _: applies, OperationKind.CONSENSUS)
        add("Index-defined", "ToGaLaTeX", ["ToGaLaTeX"],
            lambda k, x: TextValue(str(A(k, x).to_ga_latex(None))), lambda _: applies, OperationKind.CONSENSUS)
        add("Index-defined", "ToGaLaTeX (labels)", ["ToGaLaTeX"],
            lambda k, x: TextValue(str(A(k, x).to_ga_latex(labels))), lambda _: applies, OperationKind.CONSENSUS)
        add("Index-defined", "RandomizeBasis", ["RandomizeBasis"],
            lambda k, x: self._blade(A(k, x).randomize_basis(rng(x.seed), False)),
            lambda p: blade_truth(KA(p), absf(p.wa)))
        add("Index-defined", "RandomizeBasis (orientation ignored)", ["RandomizeBasis"],
            lambda k, x: self._blade(A(k, x).randomize_basis(rng(x.seed), True), True),
            lambda p: blade_truth(KA(p), absf(p.wa), True))

        def filter_truth(p):
            kept = [j for j in range(K(p)) if float(p.qa[0, j]) > 0.0]
            q = DDMatrix(p.n, len(kept))
            for jj, j in enumerate(kept):
                q.a[:, jj] = p.qa.a[:, j]
            return blade_truth(KVector.of(q, p.wa), absf(p.wa))

        add("Index-defined", "FilterBasisVectors", ["FilterBasisVectors"],
            lambda k, x: self._blade(A(k, x).filter_basis_vectors(lambda v: v[0] > 0.0)), filter_truth)

        # ---- Invariants ------------------------------------------------------------------------------------------
        add("Invariants", "MagnitudeSquared", ["MagnitudeSquared"], lambda k, x: num(A(k, x).magnitude_squared()),
            lambda p: ScalarValue(magnitude_squared(p), absf(p.wa) ** 2 * gram_scale(p, K(p))))
        add("Invariants", "Magnitude", ["Magnitude"], lambda k, x: num(A(k, x).magnitude()),
            lambda p: ScalarValue(ctx.sqrt(abs(magnitude_squared(p)))))
        add("Invariants", "Squared", ["Squared"], lambda k, x: num(A(k, x).squared()),
            lambda p: ScalarValue(magnitude_squared(p) * reverse_sign(K(p)), absf(p.wa) ** 2 * gram_scale(p, K(p))))
        add("Invariants", "HermitianNormSquared", ["HermitianNormSquared"],
            lambda k, x: num(A(k, x).hermitian_norm_squared()),
            lambda p: ScalarValue(abs(magnitude_squared(p)), absf(p.wa) ** 2 * gram_scale(p, K(p))))
        add("Invariants", "HermitianNorm", ["HermitianNorm"], lambda k, x: num(A(k, x).hermitian_norm()),
            lambda p: ScalarValue(ctx.sqrt(abs(magnitude_squared(p)))))
        add("Invariants", "PseudoscalarScalingFactor", ["PseudoscalarScalingFactor"],
            lambda k, x: num(A(k, x).pseudoscalar_scaling_factor()),
            lambda p: None if K(p) != p.n else ScalarValue(
                dd(float(np.sign(hi(p.qa.determinant())))) * p.wa * ctx.sqrt(abs(gram_determinant(p, p.qa)))))
        add("Invariants", "PseudoscalarOrientation", ["PseudoscalarOrientation"],
            lambda k, x: ScalarValue(dd(float(np.sign(A(k, x).pseudoscalar_orientation())))),
            lambda p: UndefinedValue("not a full-grade subspace") if K(p) != p.n
            else ScalarValue(dd(float(np.sign(hi(p.qa.determinant())))), 1.0))

        def cross_det(p, q):
            return ONE if K(p) == 0 else (p.qa.transpose() * (p.m * q)).determinant()

        add("Invariants", "InnerProduct (same grade)", ["InnerProduct"],
            lambda k, x: num(A(k, x).inner_product(B(k, x))),
            lambda p: ScalarValue(dd(reverse_sign(K(p))) * p.wa * p.wb * cross_det(p, p.qb),
                                  absf(p.wa) * absf(p.wb) * gram_scale(p, K(p))))
        add("Invariants", "InnerProduct (other grade)", ["InnerProduct"],
            lambda k, x: num(A(k, x).inner_product(C(k, x))),
            lambda p: ScalarValue(ZERO if p.qc.columns != K(p)
                                  else dd(reverse_sign(K(p))) * p.wa * p.wc * cross_det(p, p.qc),
                                  absf(p.wa) * absf(p.wc) * gram_scale(p, K(p))))

        def volume_factor(p):
            if degenerate(p, p.qa) or degenerate(p, p.qb):
                return None
            return ctx.sqrt(abs(gram_determinant(p, p.qb)) / abs(gram_determinant(p, p.qa)))

        add("Invariants", "GetVolumeContractionFactor", ["GetVolumeContractionFactor"],
            lambda k, x: num(A(k, x).get_volume_contraction_factor(B(k, x))),
            lambda p: (lambda f: ScalarValue(f) if f is not None else None)(volume_factor(p)))
        add("Invariants", "GetEffectiveVolumeContractionFactor", ["GetEffectiveVolumeContractionFactor"],
            lambda k, x: num(A(k, x).get_effective_volume_contraction_factor(B(k, x))),
            lambda p: (lambda f: ScalarValue(abs(p.wb / p.wa) * f) if f is not None else None)(volume_factor(p)))
        add("Invariants", "GetVolumeOverlap", ["GetVolumeOverlap"],
            lambda k, x: num(A(k, x).get_volume_overlap(B(k, x))),
            lambda p: ScalarValue(ONE if K(p) == 0 else abs((p.qa.transpose() * p.qb).determinant()), 1.0))

        def blade_distance_truth(p):
            det = ONE if K(p) == 0 else (p.qa.transpose() * p.qb).determinant()
            d = p.wa - p.wb
            squared = d * d + dd(2.0) * p.wa * p.wb * (ONE - det)
            return ScalarValue(ctx.sqrt(abs(squared)), absf(p.wa) + absf(p.wb))

        add("Invariants", "GetBladeDistance (same grade)", ["GetBladeDistance"],
            lambda k, x: num(A(k, x).get_blade_distance(B(k, x))), blade_distance_truth)
        add("Invariants", "GetBladeDistance (other grade)", ["GetBladeDistance"],
            lambda k, x: num(A(k, x).get_blade_distance(C(k, x))),
            lambda p: None if p.qc.columns == K(p) else ScalarValue(ctx.sqrt(p.wa * p.wa + p.wc * p.wc)))

        def relative_scale_truth(p, q, w):
            if K(p) == 0:
                return ScalarValue(p.wa / w)
            det = (p.qa.transpose() * q).determinant()
            if not (abs(float(det)) > 1e-8):
                return None
            return ScalarValue(dd(float(np.sign(hi(det)))) * p.wa / w)

        add("Invariants", "GetRelativeScale (reversed)", ["GetRelativeScale"],
            lambda k, x: num(A(k, x).get_relative_scale(self._reversed(k, x))),
            lambda p: relative_scale_truth(p, q_reversed(p), w_reversed(p)))
        add("Invariants", "GetRelativeScale (scaled by −2)", ["GetRelativeScale"],
            lambda k, x: num(A(k, x).get_relative_scale(self._scaled(k, x, -2.0))),
            lambda p: relative_scale_truth(p, p.qa, dd(-2.0) * p.wa))
        add("Invariants", "GetRelativeScale (other blade)", ["GetRelativeScale"],
            lambda k, x: num(A(k, x).get_relative_scale(B(k, x))),
            lambda p: relative_scale_truth(p, p.qb, p.wb))

        def angles(p):
            return None if not p.tol.definite or K(p) == 0 else principal_angles(p.qa, p.qb)

        def column(values) -> DDMatrix:
            m = DDMatrix(len(values), 1)
            for i, v in enumerate(values):
                m.a[i, 0] = v
            return m

        add("Angles", "GetPrincipalAngles", ["GetPrincipalAngles"],
            lambda k, x: vec(np.asarray(list(A(k, x).get_principal_angles(B(k, x))), dtype=float)),
            lambda p: (lambda a: MatrixValue(column(a), 1.0) if a is not None else None)(angles(p)))

        def chordal_sq(a):
            s = ZERO
            for t in a:
                s += ctx.sin(t) ** 2
            return s

        add("Angles", "GetChordalDistance", ["GetChordalDistance"],
            lambda k, x: num(A(k, x).get_chordal_distance(B(k, x))),
            lambda p: (lambda a: ScalarValue(ctx.sqrt(chordal_sq(a)), 1.0) if a is not None else None)(angles(p)))
        add("Angles", "GetGapDistance", ["GetGapDistance"],
            lambda k, x: num(A(k, x).get_gap_distance(B(k, x))),
            lambda p: (lambda a: ScalarValue(ctx.sin(a[-1]), 1.0) if a is not None else None)(angles(p)))
        add("Angles", "GetGeodesicDistance", ["GetGeodesicDistance"],
            lambda k, x: num(A(k, x).get_geodesic_distance(B(k, x))),
            lambda p: (lambda a: ScalarValue(ctx.sqrt(sum((t * t for t in a), ZERO) / dd(len(a))), 1.0)
                       if a is not None else None)(angles(p)))
        add("Angles", "GetFrechetVariance", ["GetFrechetVariance"],
            lambda k, x: num(A(k, x).get_frechet_variance([B(k, x), self._scaled(k, x, -2.0)])),
            lambda p: (lambda a: ScalarValue(chordal_sq(a) / dd(2.0), 1.0) if a is not None else None)(angles(p)))

        # ---- Predicates ------------------------------------------------------------------------------------------
        def span_test(p, q):
            if K(p) != q.columns:
                return False, math.inf
            if K(p) == 0 or K(p) == p.n:
                return True, 0.0
            cross = p.qa.transpose() * q
            quantity = abs(float(dd(K(p)) - cross.frobenius_norm_squared())) / K(p)
            return quantity <= p.tol.geometric, quantity

        def orientation_sign(p, q, w) -> float:
            if K(p) == 0:
                return float(np.sign(hi(p.wa)) * np.sign(hi(w)))
            return float(np.sign(hi(p.wa)) * np.sign(hi(w)) * np.sign(hi((p.qa.transpose() * q).determinant())))

        def same_oriented(p, q, w):
            same, quantity = span_test(p, q)
            if K(p) == 0 or K(p) == p.n:
                return decide(orientation_sign(p, q, w) > 0.0)
            return decide(same and orientation_sign(p, q, w) > 0.0, (quantity, p.tol.geometric))

        def same_subspace(p, q, w):
            oriented = same_oriented(p, q, w)
            difference = abs(absf(p.wa) - absf(w))
            tolerance = p.tol.geometric * max(1.0, absf(p.wa), absf(w))
            return decide(oriented.value and difference <= tolerance, (oriented.quantity, oriented.threshold),
                          (difference, tolerance))

        def relative_scale_decision(p, q, w, negative):
            same, quantity = span_test(p, q)
            if not same:
                return decide(False, (quantity, p.tol.geometric))
            lam = dd(orientation_sign(p, q, w)) * abs(p.wa / w)
            deviation = abs(float(lam + ONE)) if negative else abs(abs(float(lam)) - 1.0)
            return decide(deviation <= p.tol.geometric, (quantity, p.tol.geometric), (deviation, p.tol.geometric))

        D = OperationKind.DECISION
        add("Predicates", "IsSameSpan (other blade)", ["IsSameSpan"],
            lambda k, x: decision(A(k, x).is_same_span(B(k, x))),
            lambda p: (lambda r: decide(r[0], (r[1], p.tol.geometric)))(span_test(p, p.qb)), D)
        add("Predicates", "IsSameSpan (scaled)", ["IsSameSpan"],
            lambda k, x: decision(A(k, x).is_same_span(self._scaled(k, x, -2.0))),
            lambda p: (lambda r: decide(r[0], (r[1], p.tol.geometric)))(span_test(p, p.qa)), D)
        add("Predicates", "IsSameOrientedSpan (reversed)", ["IsSameOrientedSpan"],
            lambda k, x: decision(A(k, x).is_same_oriented_span(self._reversed(k, x))),
            lambda p: same_oriented(p, q_reversed(p), w_reversed(p)), D)
        add("Predicates", "IsSameOrientedSpan (scaled by 3)", ["IsSameOrientedSpan"],
            lambda k, x: decision(A(k, x).is_same_oriented_span(self._scaled(k, x, 3.0))),
            lambda p: same_oriented(p, p.qa, dd(3.0) * p.wa), D)
        add("Predicates", "IsSameOrientedSpan (other blade)", ["IsSameOrientedSpan"],
            lambda k, x: decision(A(k, x).is_same_oriented_span(B(k, x))),
            lambda p: same_oriented(p, p.qb, p.wb), D)
        add("Predicates", "IsSameSubspace (clone)", ["IsSameSubspace"],
            lambda k, x: decision(A(k, x).is_same_subspace(self._scaled(k, x, 1.0))),
            lambda p: same_subspace(p, p.qa, p.wa), D)
        add("Predicates", "IsSameSubspace (scaled by −2)", ["IsSameSubspace"],
            lambda k, x: decision(A(k, x).is_same_subspace(self._scaled(k, x, -2.0))),
            lambda p: same_subspace(p, p.qa, dd(-2.0) * p.wa), D)
        add("Predicates", "IsNegativeSubspace (reversed)", ["IsNegativeSubspace"],
            lambda k, x: decision(A(k, x).is_negative_subspace(self._reversed(k, x))),
            lambda p: relative_scale_decision(p, q_reversed(p), w_reversed(p), True), D)
        add("Predicates", "IsNegativeSubspace (scaled by −2)", ["IsNegativeSubspace"],
            lambda k, x: decision(A(k, x).is_negative_subspace(self._scaled(k, x, -2.0))),
            lambda p: relative_scale_decision(p, p.qa, dd(-2.0) * p.wa, True), D)
        add("Predicates", "IsSameUnorientedSubspace (reversed)", ["IsSameUnorientedSubspace"],
            lambda k, x: decision(A(k, x).is_same_unoriented_subspace(self._reversed(k, x))),
            lambda p: relative_scale_decision(p, q_reversed(p), w_reversed(p), False), D)
        add("Predicates", "IsSameUnorientedSubspace (other blade)", ["IsSameUnorientedSubspace"],
            lambda k, x: decision(A(k, x).is_same_unoriented_subspace(B(k, x))),
            lambda p: relative_scale_decision(p, p.qb, p.wb, False), D)

        def orthogonal_truth(p):
            quantity = 0.0 if K(p) == 0 or p.qc.columns == 0 else (p.qa.transpose() * (p.m * p.qc)).norm
            threshold = p.tol.geometric * p.mu
            return decide(quantity < threshold, (quantity, threshold))

        add("Predicates", "IsOrthogonalTo", ["IsOrthogonalTo"],
            lambda k, x: decision(A(k, x).is_orthogonal_to(C(k, x))), orthogonal_truth, D)

        def isoclinic_truth(p):
            if K(p) == 0:
                return decide(True)
            _, sigma, _ = jacobi_svd(p.qa.transpose() * p.qb)
            quantity = float(sigma[0] - sigma[-1])
            return decide(quantity < p.tol.geometric, (quantity, p.tol.geometric))

        add("Predicates", "IsIsoclinicTo", ["IsIsoclinicTo"],
            lambda k, x: decision(A(k, x).is_isoclinic_to(B(k, x))), isoclinic_truth, D)

        def contains_decision(p, q):
            residual = (q - p.qa * (p.qa.transpose() * q)).norm
            return decide(residual < p.tol.geometric, (residual, p.tol.geometric))

        add("Predicates", "Contains (factor of A)", ["Contains"],
            lambda k, x: decision(A(k, x).contains(self._factor(k, x))),
            lambda p: contains_decision(p, q_factor(p)), D)
        add("Predicates", "Contains (other blade)", ["Contains"],
            lambda k, x: decision(A(k, x).contains(C(k, x))), lambda p: contains_decision(p, p.qc), D)

        def contains_vector_decision(p, v):
            norm = v.norm
            if norm == 0.0:
                return decide(True)
            if K(p) == 0:
                return decide(False)
            residual = (v - p.qa * (p.qa.transpose() * v)).norm
            return decide(residual <= p.tol.geometric * norm, (residual / norm, p.tol.geometric))

        add("Predicates", "ContainsVector (in the span)", ["ContainsVector"],
            lambda k, x: decision(A(k, x).contains_vector(x.in_span)),
            lambda p: contains_vector_decision(p, p.in_span), D)
        add("Predicates", "ContainsVector (ambient)", ["ContainsVector"],
            lambda k, x: decision(A(k, x).contains_vector(x.v)), lambda p: contains_vector_decision(p, p.v), D)

        # ---- Products ----------------------------------------------------------------------------------------------
        def product_scale(p):
            return absf(p.wa) * absf(p.wc) * max(p.mu, 1.0) ** min(K(p), p.qc.columns)

        def wedge(p):
            return blade_truth(KVector.of(p.qa.append(p.qc), p.wa * p.wc), absf(p.wa) * absf(p.wc))

        add("Products", "GaOp", ["GaOp"], lambda k, x: self._blade(A(k, x).ga_op(C(k, x))), wedge)
        add("Products", "DirectSum", ["DirectSum"], lambda k, x: self._blade(A(k, x).direct_sum(C(k, x))), wedge)
        add("Products", "DirectSum (two operands)", ["DirectSum"],
            lambda k, x: self._blade(A(k, x).direct_sum(C(k, x), B(k, x))),
            lambda p: blade_truth(KVector.of(p.qa.append(p.qc).append(p.qb), p.wa * p.wc * p.wb),
                                  absf(p.wa) * absf(p.wc) * absf(p.wb)))
        add("Products", "GaSp", ["GaSp"], lambda k, x: self._blade(A(k, x).ga_sp(B(k, x))),
            lambda p: blade_truth(KVector.scalar(p.n, dd(reverse_sign(K(p))) * p.wa * p.wb * cross_det(p, p.qb)),
                                  absf(p.wa) * absf(p.wb) * gram_scale(p, K(p))))

        def left_truth(p):
            return blade_truth(left_contraction(p.m, p.qa, p.wa, KC(p)), product_scale(p))

        def right_truth(p):
            return blade_truth(right_contraction(p.m, p.qa, p.wa, p.qc, p.wc), product_scale(p))

        add("Products", "LeftContraction", ["LeftContraction"],
            lambda k, x: self._blade(A(k, x).left_contraction(C(k, x))), left_truth)
        add("Products", "GaLcp", ["GaLcp"], lambda k, x: self._blade(A(k, x).ga_lcp(C(k, x))), left_truth)
        add("Products", "LeftContraction (same grade)", ["LeftContraction"],
            lambda k, x: self._blade(A(k, x).left_contraction(B(k, x))),
            lambda p: blade_truth(left_contraction(p.m, p.qa, p.wa, KB(p)),
                                  absf(p.wa) * absf(p.wb) * gram_scale(p, K(p))))
        add("Products", "RightContraction", ["RightContraction"],
            lambda k, x: self._blade(A(k, x).right_contraction(C(k, x))), right_truth)
        add("Products", "GaRcp", ["GaRcp"], lambda k, x: self._blade(A(k, x).ga_rcp(C(k, x))), right_truth)
        add("Products", "SymmetricInnerProduct", ["SymmetricInnerProduct"],
            lambda k, x: self._blade(A(k, x).symmetric_inner_product(C(k, x))),
            lambda p: left_truth(p) if K(p) <= p.qc.columns else right_truth(p))
        add("Products", "GaFdp", ["GaFdp"], lambda k, x: self._blade(A(k, x).ga_fdp(C(k, x))),
            lambda p: left_truth(p) if K(p) <= p.qc.columns else right_truth(p))
        add("Products", "VectorLeftContraction", ["VectorLeftContraction"],
            lambda k, x: self._blade(A(k, x).vector_left_contraction(x.v)),
            lambda p: blade_truth(KA(p).contract(p.m * p.v), absf(p.wa) * p.mu * p.v.norm))
        add("Products", "VectorRightContraction", ["VectorRightContraction"],
            lambda k, x: self._blade(A(k, x).vector_right_contraction(x.v)),
            lambda p: blade_truth(KA(p).contract(p.m * p.v).scale(ONE if K(p) % 2 == 1 else -ONE),
                                  absf(p.wa) * p.mu * p.v.norm))

        def signed_a(p, factor):
            return blade_truth(KA(p).scale(factor), absf(p.wa) * absf(factor))

        add("Products", "GaReverse", ["GaReverse"], lambda k, x: self._blade(A(k, x).ga_reverse(x.s)),
            lambda p: signed_a(p, dd(reverse_sign(K(p))) * p.s))
        add("Products", "GaGradeInvolution", ["GaGradeInvolution"],
            lambda k, x: self._blade(A(k, x).ga_grade_involution(x.s)),
            lambda p: signed_a(p, dd(1.0 if K(p) % 2 == 0 else -1.0) * p.s))
        add("Products", "GaCliffordConjugate", ["GaCliffordConjugate"],
            lambda k, x: self._blade(A(k, x).ga_clifford_conjugate(x.s)),
            lambda p: signed_a(p, dd(1.0 if K(p) * (K(p) + 1) // 2 % 2 == 0 else -1.0) * p.s))
        add("Products", "GaHermitianConjugate", ["GaHermitianConjugate"],
            lambda k, x: self._blade(A(k, x).ga_hermitian_conjugate(x.s)),
            lambda p: None if degenerate(p, p.qa) else signed_a(
                p, dd(reverse_sign(K(p)) * float(np.sign(hi(gram_determinant(p, p.qa))))) * p.s))

        def inverse_truth(p, scale):
            return None if degenerate(p, p.qa) else signed_a(p, dd(reverse_sign(K(p))) * scale / magnitude_squared(p))

        add("Products", "GaInverse", ["GaInverse"], lambda k, x: self._blade(A(k, x).ga_inverse(x.s)),
            lambda p: inverse_truth(p, p.s))
        add("Products", "GetReciprocalSubspace", ["GetReciprocalSubspace"],
            lambda k, x: self._blade(A(k, x).get_reciprocal_subspace()), lambda p: inverse_truth(p, ONE))
        add("Products", "GaHermitianInverse", ["GaHermitianInverse"],
            lambda k, x: self._blade(A(k, x).ga_hermitian_inverse(x.s)),
            lambda p: None if degenerate(p, p.qa) else signed_a(
                p, dd(reverse_sign(K(p)) * float(np.sign(hi(gram_determinant(p, p.qa))))) * p.s
                / abs(magnitude_squared(p))))

        def exp_truth(p):
            if K(p) != 2:
                return None
            s = -magnitude_squared(p)
            w2 = absf(p.wa) ** 2
            if not (abs(float(s)) > 1e-10 * w2):
                return None
            alpha = ctx.sqrt(abs(s))
            if hi(s) < 0.0:
                c, si = cos_sin(alpha)
                return c, KA(p).scale(si / alpha)
            e = dd_exp(alpha)
            ei = ONE / e
            return (e + ei) / dd(2.0), KA(p).scale((e - ei) / (dd(2.0) * alpha))

        add("Products", "GaExp (scalar part)", ["GaExp"], lambda k, x: num(A(k, x).ga_exp()[0]),
            lambda p: UndefinedValue("not a bivector") if K(p) != 2
            else (lambda e: ScalarValue(e[0], 1.0) if e is not None else None)(exp_truth(p)))
        add("Products", "GaExp (bivector part)", ["GaExp"], lambda k, x: self._blade(A(k, x).ga_exp()[1]),
            lambda p: UndefinedValue("not a bivector") if K(p) != 2
            else (lambda e: blade_truth(e[1], absf(p.wa)) if e is not None else None)(exp_truth(p)))

        # ---- Duals -------------------------------------------------------------------------------------------------
        def dual_scale(p):
            return absf(p.wa) * absf(p.s) * max(p.mu, 1.0) ** K(p)

        add("Duals", "GaUndual", ["GaUndual"], lambda k, x: self._blade(A(k, x).ga_undual(x.s)),
            lambda p: blade_truth(contract_onto_pseudoscalar(p.m, p.qa, p.wa).scale(p.s), dual_scale(p)))
        add("Duals", "GaDual", ["GaDual"], lambda k, x: self._blade(A(k, x).ga_dual(x.s)),
            lambda p: blade_truth(contract_onto_pseudoscalar(p.m, p.qa, p.wa).scale(
                dd(reverse_sign(p.n)) * p.s / p.m.determinant()), dual_scale(p)))
        add("Duals", "HodgeDual", ["HodgeDual"], lambda k, x: self._blade(A(k, x).hodge_dual(x.s)),
            lambda p: blade_truth(hodge_dual(p.qa, p.wa).scale(p.s), dual_scale(p)))
        add("Duals", "HodgeUndual", ["HodgeUndual"], lambda k, x: self._blade(A(k, x).hodge_undual(x.s)),
            lambda p: blade_truth(hodge_dual(p.qa, p.wa).scale(
                (-ONE if K(p) % 2 == 1 and p.n % 2 == 0 else ONE) * p.s), dual_scale(p)))

        def hodge_data_invoke(k, x):
            weight, basis = A(k, x).get_hodge_dual_data()
            basis = np.asarray(basis, dtype=float)
            b = DDMatrix(n, 0) if basis.shape[1] == 0 else DDMatrix.from_real(basis)
            return BladeValue.from_basis(b, dd(float(weight)))

        add("Duals", "GetHodgeDualData", ["GetHodgeDualData"], hodge_data_invoke,
            lambda p: blade_truth(hodge_dual(p.qa, p.wa), absf(p.wa)))
        add("Duals", "GetEuclideanOrientedHyperplaneNormal", ["GetEuclideanOrientedHyperplaneNormal"],
            lambda k, x: vec(self._hyperplane(k, x).get_euclidean_oriented_hyperplane_normal()),
            lambda p: MatrixValue(column(hodge_dual(p.qh, p.wh).coefficients)))
        add("Duals", "GetEuclideanOrientedHyperplaneNormal (not a hyperplane)",
            ["GetEuclideanOrientedHyperplaneNormal"],
            lambda k, x: vec(A(k, x).get_euclidean_oriented_hyperplane_normal()),
            lambda p: None if K(p) == p.n - 1 else UndefinedValue("not a hyperplane"))

        def complement_truth(p):
            if degenerate(p, p.qa):
                return None
            mq = p.m * p.qa
            all_ = mq.append(DDMatrix.identity(p.n)).orthonormalize()
            complement = all_.sub_columns(K(p), all_.columns - K(p))
            if complement.columns != p.n - K(p):
                return None
            if K(p) > 0 and complement.columns > 0 and hi(p.qa.append(complement).determinant()) < 0.0:
                complement.a[:, 0] = -complement.a[:, 0]
            return blade_truth(KVector.of(complement, p.s), absf(p.s))

        def complement_actual(k, x):
            blade = A(k, x).complement(x.s)
            value = self._blade(blade)
            base_compare = value.compare

            def structural_compare(actual):
                score = base_compare(actual)
                if score.error >= 1.0 and not (score.structural or score.ambiguous):
                    # B26: a relative error >= 1 on Complement is structural (a sign
                    # flip at k = n), not accuracy noise; the harness counts it as a
                    # structural failure.
                    return Score(score.error, structural="complement sign flip")
                return score

            value.compare = structural_compare
            return value

        add("Duals", "Complement", ["Complement"], complement_actual, complement_truth)

        # ---- Join and meet -----------------------------------------------------------------------------------------
        def join_truth(p):
            q = join_basis(p.qa, p.qb)
            return blade_truth(KVector.of(q, ONE), 1.0, True) if q is not None else None

        add("Join and meet", "Join", ["Join", "Union"],
            lambda k, x: self._blade(A(k, x).join(B(k, x)), True), join_truth)
        add("Join and meet", "Union", ["Union"], lambda k, x: self._blade(A(k, x).union(B(k, x)), True), join_truth)

        def meet_truth(p):
            q = meet_basis(p.qa, p.qb)
            if q is None:
                return None
            return zero_blade_truth(1.0) if q.columns == 0 else blade_truth(KVector.of(q, ONE), 1.0, True)

        add("Join and meet", "Meet", ["Meet"], lambda k, x: self._blade(A(k, x).meet(B(k, x)), True), meet_truth)
        add("Join and meet", "Intersection", ["Intersection"],
            lambda k, x: self._blade(A(k, x).intersection(B(k, x)), True), meet_truth)

        def symmetric_difference_truth(p):
            join = join_basis(p.qa, p.qb)
            meet = meet_basis(p.qa, p.qb)
            if join is None or meet is None:
                return None
            if meet.columns == 0:
                return blade_truth(KVector.of(join, ONE), 1.0, True)
            if join.columns == meet.columns:
                return zero_blade_truth(1.0)
            rest = join - meet * (meet.transpose() * join)
            u, _, _ = jacobi_svd(rest)
            return blade_truth(KVector.of(u.sub_columns(0, join.columns - meet.columns), ONE), 1.0, True)

        add("Join and meet", "SymmetricDifference", ["SymmetricDifference"],
            lambda k, x: self._blade(A(k, x).symmetric_difference(B(k, x)), True), symmetric_difference_truth)

        # ---- Projections -------------------------------------------------------------------------------------------
        def with_projector(p, f):
            proj = projector(p, p.qa)
            return f(proj) if proj is not None else None

        add("Projections", "ProjectVector", ["ProjectVector"], lambda k, x: vec(A(k, x).project_vector(x.v)),
            lambda p: with_projector(p, lambda pr: MatrixValue(pr * p.v, p.v.norm)))

        def reject_truth(p):
            proj = projector(p, p.qa)
            if proj is None:
                return None
            rejection = p.v - proj * p.v
            if rejection.norm <= 1e-8 * p.v.norm:
                return None
            return MatrixValue(rejection, p.v.norm)

        add("Projections", "RejectVector", ["RejectVector"], lambda k, x: vec(A(k, x).reject_vector(x.v)),
            reject_truth)
        add("Projections", "ProjectColumnVectors", ["ProjectColumnVectors"],
            lambda k, x: mat(A(k, x).project_column_vectors(x.x)),
            lambda p: with_projector(p, lambda pr: MatrixValue(pr * p.x, p.x.norm)))
        add("Projections", "GetProjectionMatrix", ["GetProjectionMatrix"],
            lambda k, x: mat(A(k, x).get_projection_matrix()),
            lambda p: with_projector(p, lambda pr: MatrixValue(pr, math.sqrt(p.n))))
        add("Projections", "ReflectVector", ["ReflectVector"], lambda k, x: vec(A(k, x).reflect_vector(x.v)),
            lambda p: with_projector(p, lambda pr: MatrixValue((pr * p.v).scale(dd(2.0)) - p.v, p.v.norm)))
        add("Projections", "ReflectColumnVectors", ["ReflectColumnVectors"],
            lambda k, x: mat(A(k, x).reflect_column_vectors(x.x)),
            lambda p: with_projector(p, lambda pr: MatrixValue((pr * p.x).scale(dd(2.0)) - p.x, p.x.norm)))
        add("Projections", "GetReflectionMatrix", ["GetReflectionMatrix"],
            lambda k, x: mat(A(k, x).get_reflection_matrix()),
            lambda p: with_projector(p, lambda pr: MatrixValue(pr.scale(dd(2.0)) - DDMatrix.identity(p.n),
                                                               math.sqrt(p.n))))

        rank_tol = self._tol.rank

        def mapped_truth(mp, q, w, zero_on_rank_loss=False):
            if mp is None:
                return None
            image = mp * q
            scale = abs(float(w)) * max(mp.norm, 1.0) ** q.columns
            kind = image_rank(image, rank_tol)
            if kind == FULL:
                return blade_truth(KVector.of(image, w), scale)
            if kind == EXACT_LOSS:
                return zero_blade_truth(scale) if zero_on_rank_loss else None
            return None

        add("Projections", "ProjectSubspace", ["ProjectSubspace"],
            lambda k, x: self._blade(A(k, x).project_subspace(B(k, x))),
            lambda p: mapped_truth(projector(p, p.qa), p.qb, p.wb))
        add("Projections", "RejectSubspace", ["RejectSubspace"],
            lambda k, x: self._blade(A(k, x).reject_subspace(B(k, x))),
            lambda p: mapped_truth((lambda pr: DDMatrix.identity(p.n) - pr if pr is not None else None)(
                projector(p, p.qa)), p.qb, p.wb))

        def reflection(p, q):
            pr = projector(p, q)
            return pr.scale(dd(2.0)) - DDMatrix.identity(p.n) if pr is not None else None

        add("Projections", "ReflectSubspace", ["ReflectSubspace"],
            lambda k, x: self._blade(A(k, x).reflect_subspace(B(k, x))),
            lambda p: mapped_truth(reflection(p, p.qa), p.qb, p.wb))

        def mirror_truth(p, sign):
            return mapped_truth(reflection(p, p.qb), p.qa, dd(sign) * p.wa)

        add("Projections", "ReflectInSubspace", ["ReflectInSubspace"],
            lambda k, x: self._blade(A(k, x).reflect_in_subspace(B(k, x))), lambda p: mirror_truth(p, 1))
        add("Projections", "OpnsReflectInOpnsSubspace", ["OpnsReflectInOpnsSubspace"],
            lambda k, x: self._blade(A(k, x).opns_reflect_in_opns_subspace(B(k, x))), lambda p: mirror_truth(p, 1))
        add("Projections", "OpnsReflectInIpnsSubspace", ["OpnsReflectInIpnsSubspace"],
            lambda k, x: self._blade(A(k, x).opns_reflect_in_ipns_subspace(B(k, x))),
            lambda p: mirror_truth(p, -1 if K(p) % 2 == 1 else 1))
        add("Projections", "IpnsReflectInOpnsSubspace", ["IpnsReflectInOpnsSubspace"],
            lambda k, x: self._blade(A(k, x).ipns_reflect_in_opns_subspace(B(k, x))),
            lambda p: mirror_truth(p, -1 if (p.qb.columns + p.n) % 2 == 1 else 1))
        add("Projections", "IpnsReflectInIpnsSubspace", ["IpnsReflectInIpnsSubspace"],
            lambda k, x: self._blade(A(k, x).ipns_reflect_in_ipns_subspace(B(k, x))),
            lambda p: mirror_truth(p, -1 if (p.qb.columns + K(p)) % 2 == 1 else 1))

        def hyperplane_map(p, factor):
            mn = p.m * p.normal
            norm_sq = (p.normal.transpose() * mn)[0, 0]
            return DDMatrix.identity(p.n) - (p.normal * mn.transpose()).scale(factor / norm_sq)

        add("Projections", "ReflectInHyperPlane", ["ReflectInHyperPlane"],
            lambda k, x: self._blade(A(k, x).reflect_in_hyper_plane(x.normal)),
            lambda p: mapped_truth(hyperplane_map(p, dd(2.0)), p.qa, p.wa))
        add("Projections", "ProjectOnHyperPlane", ["ProjectOnHyperPlane"],
            lambda k, x: self._blade(A(k, x).project_on_hyper_plane(x.normal)),
            lambda p: mapped_truth(hyperplane_map(p, ONE), p.qa, p.wa))

        # ---- Maps --------------------------------------------------------------------------------------------------
        add("Maps", "MapUsing", ["MapUsing"], lambda k, x: self._blade(A(k, x).map_using(x.map)),
            lambda p: mapped_truth(p.map, p.qa, p.wa, True))
        add("Maps", "RotateUsing (empty sequence)", ["RotateUsing"],
            lambda k, x: self._blade(A(k, x).rotate_using([])), lambda p: blade_truth(KA(p), absf(p.wa)))

        def selector(size, count, first):
            d = DDMatrix(size, size)
            for i in range(size):
                d.a[i, i] = ZERO if (i < count if first else i >= size - count) else ONE
            return d

        add("Maps", "ZeroOutFirstRows", ["ZeroOutFirstRows"],
            lambda k, x: self._blade(A(k, x).zero_out_first_rows(x.index)),
            lambda p: mapped_truth(selector(p.n, p.index, True), p.qa, p.wa, True))
        add("Maps", "ZeroOutLastRows", ["ZeroOutLastRows"],
            lambda k, x: self._blade(A(k, x).zero_out_last_rows(x.index)),
            lambda p: mapped_truth(selector(p.n, p.index, False), p.qa, p.wa, True))

        # ---- Coordinates -------------------------------------------------------------------------------------------
        add("Coordinates", "ToLocalCoordinates", ["ToLocalCoordinates"],
            lambda k, x: vec(A(k, x).to_local_coordinates(x.v)),
            lambda p: None if K(p) == 0 else MatrixValue(p.qa.transpose() * p.v, p.v.norm))
        add("Coordinates", "ToWorldCoordinates", ["ToWorldCoordinates"],
            lambda k, x: vec(A(k, x).to_world_coordinates(x.local)),
            lambda p: None if K(p) == 0 else MatrixValue(p.qa * p.local, p.local.norm))
        add("Coordinates", "GetReciprocalBasis", ["GetReciprocalBasis"],
            lambda k, x: mat(A(k, x).get_reciprocal_basis()),
            lambda p: None if K(p) == 0 or degenerate(p, p.qa) else MatrixValue(
                (p.qa.transpose() * (p.m * p.qa)).solve(p.qa.transpose()).transpose()))
        add("Coordinates", "GetMetricCrossMatrix", ["GetMetricCrossMatrix"],
            lambda k, x: mat(A(k, x).get_metric_cross_matrix(x.x)),
            lambda p: None if K(p) == 0 else MatrixValue(p.qa.transpose() * (p.m * p.x), p.mu * p.x.norm))
        add("Coordinates", "GetMetricCrossVector", ["GetMetricCrossVector"],
            lambda k, x: vec(A(k, x).get_metric_cross_vector(x.v)),
            lambda p: None if K(p) == 0 else MatrixValue(p.qa.transpose() * (p.m * p.v), p.mu * p.v.norm))
        add("Coordinates", "GetCrossGramMatrix", ["GetCrossGramMatrix"],
            lambda k, x: mat(A(k, x).get_cross_gram_matrix(B(k, x))),
            lambda p: None if K(p) == 0 else MatrixValue(p.qa.transpose() * (p.m * p.qb), p.mu * math.sqrt(K(p))))

        # ---- Factorisation -----------------------------------------------------------------------------------------
        def factored(f, scale):
            return blade_truth(f, scale) if f is not None else None

        add("Factorisation", "FactorOut (factor of A)", ["FactorOut"],
            lambda k, x: self._blade(A(k, x).factor_out(self._factor(k, x))),
            lambda p: factored(factor_truth(p.qa, p.wa, q_factor(p), ONE), absf(p.wa)))

        def factor_other_truth(p):
            containment = contains_decision(p, p.qc)
            if containment.ambiguous:
                return None
            if not containment.value or p.qc.columns > K(p):
                return UndefinedValue("not contained")
            return factored(factor_truth(p.qa, p.wa, p.qc, p.wc), absf(p.wa / p.wc))

        add("Factorisation", "FactorOut (other blade)", ["FactorOut"],
            lambda k, x: self._blade(A(k, x).factor_out(C(k, x))), factor_other_truth)
        add("Factorisation", "FactorOutVector", ["FactorOutVector"],
            lambda k, x: self._blade(A(k, x).factor_out_vector(x.in_span)),
            lambda p: UndefinedValue("scalar subspace") if K(p) == 0
            else factored(factor_truth(p.qa, p.wa, p.in_span, ONE), absf(p.wa) / p.in_span.norm))

        def factor_outside_truth(p):
            if K(p) == p.n:
                return None
            d = contains_vector_decision(p, p.v)
            if d.value or d.ambiguous:
                return None
            return UndefinedValue("vector not in the subspace")

        add("Factorisation", "FactorOutVector (vector outside)", ["FactorOutVector"],
            lambda k, x: self._blade(A(k, x).factor_out_vector(x.v)), factor_outside_truth)

        def factor_projection_truth(p):
            if K(p) == 0:
                return UndefinedValue("scalar subspace")
            proj = projector(p, p.qa)
            if proj is None:
                return None
            projected = proj * p.v
            return factored(factor_truth(p.qa, p.wa, projected, ONE), absf(p.wa) / projected.norm)

        add("Factorisation", "FactorOutProjectionOfVector", ["FactorOutProjectionOfVector"],
            lambda k, x: self._blade(A(k, x).factor_out_projection_of_vector(x.v)), factor_projection_truth)

        def inverse_projection_truth(p):
            if K(p) == 0:
                return None
            proj = projector(p, p.qa)
            if proj is None:
                return None
            u = proj * p.v
            q = (u.transpose() * (p.m * u))[0, 0]
            if not (abs(float(q)) > 1e-8 * p.mu * u.norm * u.norm):
                return None
            return blade_truth(KVector.of(u, ONE / q), u.norm / abs(float(q)))

        add("Factorisation", "InverseProjectionOfVector", ["InverseProjectionOfVector"],
            lambda k, x: self._blade(A(k, x).inverse_projection_of_vector(x.v)), inverse_projection_truth)

        def decompose_truth(p):
            qa, qb = p.qa, p.qc
            ka, kb = qa.columns, qb.columns
            if ka == 0 or kb == 0 or ka + kb > p.n:
                return None
            all_ = qa.append(qb)
            system = all_.transpose() * (p.m * all_)
            singular = np.linalg.svd(system.to_real(), compute_uv=False)
            if not (singular[-1] > 1e-8 * singular[0]):
                return None
            coefficients = system.solve(all_.transpose() * (p.m * p.v))
            xa = DDMatrix(coefficients.a[:ka, :].copy())
            xb = DDMatrix(coefficients.a[ka:ka + kb, :].copy())
            return qa * xa, qb * xb

        def decompose_oracle(p, first):
            if K(p) > 0 and p.qc.columns > 0 and K(p) + p.qc.columns > p.n:
                return UndefinedValue("the subspaces intersect")
            d = decompose_truth(p)
            return MatrixValue(d[0] if first else d[1], p.v.norm) if d is not None else None

        add("Factorisation", "Decompose (component in A)", ["Decompose"],
            lambda k, x: vec(A(k, x).decompose(x.v, C(k, x))[0]), lambda p: decompose_oracle(p, True))
        add("Factorisation", "Decompose (component in C)", ["Decompose"],
            lambda k, x: vec(A(k, x).decompose(x.v, C(k, x))[1]), lambda p: decompose_oracle(p, False))

        def least_squares_truth(p):
            if K(p) == 0:
                return MatrixValue(DDMatrix(p.n, 1), p.v.norm)
            aq = p.map * p.qa
            z = (aq.transpose() * aq).solve(aq.transpose() * p.v)
            return MatrixValue(p.qa * z)

        add("Factorisation", "SolveConstrainedLeastSquares", ["SolveConstrainedLeastSquares"],
            lambda k, x: vec(A(k, x).solve_constrained_least_squares(x.map, x.v)), least_squares_truth)

        def total_least_squares_truth(p):
            if K(p) == 0:
                return None
            augmented = (p.map * p.qa).append(p.v)
            _, sigma, v = jacobi_svd(augmented)
            last = K(p)
            if len(sigma) > 1 and not (float(sigma[last - 1] - sigma[last]) > 1e-8 * float(sigma[0])):
                return None
            v_last = v[last, last]
            if not (abs(float(v_last)) > 1e-8):
                return UndefinedValue("v_last ≈ 0")
            z = DDMatrix(K(p), 1)
            for i in range(K(p)):
                z.a[i, 0] = -v[i, last] / v_last
            return MatrixValue(p.qa * z)

        add("Factorisation", "SolveConstrainedTotalLeastSquares", ["SolveConstrainedTotalLeastSquares"],
            lambda k, x: vec(A(k, x).solve_constrained_total_least_squares(x.map, x.v)), total_least_squares_truth)

        # ---- Interpolation -----------------------------------------------------------------------------------------
        def slerp_truth(p, t):
            k = K(p)
            if t <= p.tol.zero:
                return blade_truth(KA(p), absf(p.wa))
            if t >= 1.0 - p.tol.zero:
                return blade_truth(KB(p), absf(p.wb))
            magnitude = dd_exp(dd(1.0 - t) * dd_log(abs(p.wa)) + dd(t) * dd_log(abs(p.wb)))
            sign_a = int(np.sign(hi(p.wa)))
            sign_b = int(np.sign(hi(p.wb)))
            if k == 0:
                scalar_sign = sign_a if sign_a == sign_b else (sign_a if t < 0.5 else sign_b)
                return blade_truth(KVector.scalar(p.n, dd(scalar_sign) * magnitude), float(magnitude))
            u, sigma, v = jacobi_svd(p.qa.transpose() * p.qb)
            if any(not (float(s) > 1e-6) for s in sigma):
                return None
            ua = p.qa * u
            w = p.qb * v
            basis = DDMatrix(p.n, k)
            for j in range(k):
                wj = w.column(j) - ua.column(j).scale(sigma[j])
                sin_theta = ctx.sqrt((wj.transpose() * wj)[0, 0])
                if sin_theta == 0:
                    col = ua.column(j)
                else:
                    theta = atan2(sin_theta, sigma[j])
                    c, s = cos_sin(dd(t) * theta)
                    col = ua.column(j).scale(c) + wj.scale(s / sin_theta)
                basis.a[:, j] = col.a[:, 0]
            orientation_a = sign_a * int(np.sign(hi(u.determinant())))
            orientation_b = sign_b * int(np.sign(hi(v.determinant())))
            sign = orientation_a if orientation_a == orientation_b else (orientation_a if t < 0.5 else orientation_b)
            return blade_truth(KVector.of(basis, dd(sign) * magnitude), float(magnitude))

        add("Interpolation", "Slerp", ["Slerp"], lambda k, x: self._blade(A(k, x).slerp(B(k, x), x.t)),
            lambda p: slerp_truth(p, p.t))

        def karcher_truth(p):
            if K(p) == 0 or K(p) == p.n:
                return None
            _, sigma, _ = jacobi_svd(p.qa.transpose() * p.qb)
            if not (float(sigma[-1]) > 1e-3):
                return None
            q = karcher_span([p.qa, p.qb, p.qa])
            return SpanValue(q, False) if q is not None else None

        add("Interpolation", "GetKarcherMean (span)", ["GetKarcherMean"],
            lambda k, x: self._span_of(A(k, x).get_karcher_mean([A(k, x), B(k, x), self._scaled(k, x, -2.0)], 30)),
            karcher_truth)

        def align_basis_truth(p):
            if K(p) == 0:
                return None
            if not p.tol.euclidean:
                return UndefinedValue("Euclidean metrics only")
            return blade_truth(KVector.of(DDMatrix.identity(p.n).sub_columns(0, K(p)), abs(p.wa)), absf(p.wa), True)

        add("Interpolation", "AlignWithBasis (aligned blade)", ["AlignWithBasis"],
            lambda k, x: self._blade(A(k, x).align_with_basis(x.qa.shape[1])[0], True), align_basis_truth)

        def align_subspace_truth(p):
            if K(p) == 0:
                return None
            if not p.tol.euclidean:
                return UndefinedValue("Euclidean metrics only")
            return blade_truth(KVector.of(p.qb, abs(p.wa)), absf(p.wa), True)

        add("Interpolation", "AlignWithSubspace (aligned blade)", ["AlignWithSubspace"],
            lambda k, x: self._blade(A(k, x).align_with_subspace(B(k, x))[0], True), align_subspace_truth)

        def alignment_consistency(aligned, similitude, x):
            mp = np.asarray(similitude.get_similarity_matrix(), dtype=float)
            image = KVector.of(DDMatrix.from_real(mp) * DDMatrix.from_real(x.qa), x.wa)
            actual = self._blade(aligned)
            truth = BladeValue(image.dimensions, image.grade, image.coefficients)
            return ScalarValue(dd(truth.compare(actual).error))

        def consistency_truth(p):
            if K(p) == 0:
                return None
            if not p.tol.euclidean:
                return UndefinedValue("Euclidean metrics only")
            return ResidualValue(lambda actual: Score(float(actual.value)) if isinstance(actual, ScalarValue)
                                 else Score(math.inf, "unexpected output"), "aligned blade = S(A)")

        add("Interpolation", "AlignWithBasis (consistency with the similitude)", ["AlignWithBasis"],
            lambda k, x: alignment_consistency(*A(k, x).align_with_basis(x.qa.shape[1]), x), consistency_truth)
        add("Interpolation", "AlignWithSubspace (consistency with the similitude)", ["AlignWithSubspace"],
            lambda k, x: alignment_consistency(*A(k, x).align_with_subspace(B(k, x)), x), consistency_truth)

        # ---- Arithmetic --------------------------------------------------------------------------------------------
        def scaled_truth(p, factor):
            return blade_truth(KA(p).scale(factor), absf(p.wa) * absf(factor))

        add("Arithmetic", "operator + (unary)", ["op_UnaryPlus"], lambda k, x: self._blade(+A(k, x)),
            lambda p: scaled_truth(p, ONE))
        add("Arithmetic", "operator − (unary)", ["op_UnaryNegation"], lambda k, x: self._blade(-A(k, x)),
            lambda p: scaled_truth(p, -ONE))
        add("Arithmetic", "Negative", ["Negative"], lambda k, x: self._blade(A(k, x).negative()),
            lambda p: scaled_truth(p, -ONE))
        add("Arithmetic", "operator * (scalar, blade)", ["op_Multiply"], lambda k, x: self._blade(x.s * A(k, x)),
            lambda p: scaled_truth(p, p.s))
        add("Arithmetic", "operator * (blade, scalar)", ["op_Multiply"], lambda k, x: self._blade(A(k, x) * x.s),
            lambda p: scaled_truth(p, p.s))
        add("Arithmetic", "operator /", ["op_Division"], lambda k, x: self._blade(A(k, x) / x.s),
            lambda p: scaled_truth(p, ONE / p.s))
        add("Arithmetic", "Times", ["Times"], lambda k, x: self._blade(A(k, x).times(x.s)),
            lambda p: scaled_truth(p, p.s))
        add("Arithmetic", "Divide", ["Divide"], lambda k, x: self._blade(A(k, x).divide(x.s)),
            lambda p: scaled_truth(p, ONE / p.s))
        add("Arithmetic", "WithScaledWeight", ["WithScaledWeight"],
            lambda k, x: self._blade(A(k, x).with_scaled_weight(x.s)), lambda p: scaled_truth(p, p.s))
        add("Arithmetic", "WithWeight", ["WithWeight"], lambda k, x: self._blade(A(k, x).with_weight(x.s)),
            lambda p: blade_truth(KVector.of(p.qa, p.s), absf(p.s)))
        add("Arithmetic", "WithWeight (NaN)", ["WithWeight"],
            lambda k, x: self._blade(A(k, x).with_weight(math.nan)), lambda _: UndefinedValue("non-finite weight"))
        add("Arithmetic", "DivideByMagnitude", ["DivideByMagnitude"],
            lambda k, x: self._blade(A(k, x).divide_by_magnitude()),
            lambda p: None if degenerate(p, p.qa) else scaled_truth(p, ONE / ctx.sqrt(abs(magnitude_squared(p)))))
        add("Arithmetic", "DivideByMagnitudeSquared", ["DivideByMagnitudeSquared"],
            lambda k, x: self._blade(A(k, x).divide_by_magnitude_squared()),
            lambda p: None if degenerate(p, p.qa) else scaled_truth(p, ONE / magnitude_squared(p)))

        def sum_truth(p, other, parallel, sign):
            allowed = K(p) in (0, 1, p.n - 1, p.n) or parallel
            if not allowed:
                return UndefinedValue("non-parallel blades of an intermediate grade")
            return blade_truth(KA(p).add(other, sign), other.norm + KA(p).norm)

        def near_span_threshold(p):
            q = span_test(p, p.qb)[1]
            return 1e-2 * p.tol.geometric <= q <= 1e2 * p.tol.geometric

        def other_sum(sign):
            return lambda p: None if near_span_threshold(p) else sum_truth(p, KB(p), span_test(p, p.qb)[0], sign)

        add("Arithmetic", "AddSubspace (other blade)", ["AddSubspace"],
            lambda k, x: self._blade(A(k, x).add_subspace(B(k, x))), other_sum(1))
        add("Arithmetic", "operator + (blades)", ["op_Addition"],
            lambda k, x: self._blade(A(k, x) + B(k, x)), other_sum(1))
        add("Arithmetic", "SubtractSubspace (other blade)", ["SubtractSubspace"],
            lambda k, x: self._blade(A(k, x).subtract_subspace(B(k, x))), other_sum(-1))
        add("Arithmetic", "operator − (blades)", ["op_Subtraction"],
            lambda k, x: self._blade(A(k, x) - B(k, x)), other_sum(-1))
        add("Arithmetic", "AddSubspace (parallel blade)", ["AddSubspace"],
            lambda k, x: self._blade(A(k, x).add_subspace(self._scaled(k, x, 3.0))),
            lambda p: sum_truth(p, KA(p).scale(dd(3.0)), True, 1))
        add("Arithmetic", "SubtractSubspace (parallel blade)", ["SubtractSubspace"],
            lambda k, x: self._blade(A(k, x).subtract_subspace(self._scaled(k, x, 3.0))),
            lambda p: sum_truth(p, KA(p).scale(dd(3.0)), True, -1))

        def scalar_sum(p, value):
            return (blade_truth(KVector.scalar(p.n, value), absf(p.wa) + absf(p.s)) if K(p) == 0
                    else UndefinedValue("a scalar added to a blade of positive grade"))

        add("Arithmetic", "AddScalarSubspace", ["AddScalarSubspace"],
            lambda k, x: self._blade(A(k, x).add_scalar_subspace(x.s)), lambda p: scalar_sum(p, p.wa + p.s))
        add("Arithmetic", "operator + (blade, scalar)", ["op_Addition"],
            lambda k, x: self._blade(A(k, x) + x.s), lambda p: scalar_sum(p, p.wa + p.s))
        add("Arithmetic", "operator + (scalar, blade)", ["op_Addition"],
            lambda k, x: self._blade(x.s + A(k, x)), lambda p: scalar_sum(p, p.wa + p.s))
        add("Arithmetic", "SubtractScalarSubspace", ["SubtractScalarSubspace"],
            lambda k, x: self._blade(A(k, x).subtract_scalar_subspace(x.s)), lambda p: scalar_sum(p, p.wa - p.s))
        add("Arithmetic", "operator − (blade, scalar)", ["op_Subtraction"],
            lambda k, x: self._blade(A(k, x) - x.s), lambda p: scalar_sum(p, p.wa - p.s))
        add("Arithmetic", "operator − (scalar, blade)", ["op_Subtraction"],
            lambda k, x: self._blade(x.s - A(k, x)), lambda p: scalar_sum(p, p.s - p.wa))
        add("Arithmetic", "AddScalarSubspace (NaN)", ["AddScalarSubspace"],
            lambda k, x: self._blade(A(k, x).add_scalar_subspace(math.nan)),
            lambda _: UndefinedValue("non-finite scalar"))

        def vector_sum(p, sign_a, sign_v):
            if K(p) != 1:
                return UndefinedValue("a vector added to a blade that is not a vector")
            return blade_truth(KVector.of(p.qa.column(0).scale(dd(sign_a) * p.wa) + p.v.scale(dd(sign_v)), ONE),
                               absf(p.wa) + p.v.norm)

        add("Arithmetic", "AddVectorSubspace", ["AddVectorSubspace"],
            lambda k, x: self._blade(A(k, x).add_vector_subspace(x.v)), lambda p: vector_sum(p, 1, 1))
        add("Arithmetic", "operator + (blade, vector)", ["op_Addition"],
            lambda k, x: self._blade(A(k, x) + x.v), lambda p: vector_sum(p, 1, 1))
        add("Arithmetic", "operator + (vector, blade)", ["op_Addition"],
            lambda k, x: self._blade(_radd_vector(x.v, A(k, x))), lambda p: vector_sum(p, 1, 1))
        add("Arithmetic", "SubtractVectorSubspace", ["SubtractVectorSubspace"],
            lambda k, x: self._blade(A(k, x).subtract_vector_subspace(x.v)), lambda p: vector_sum(p, 1, -1))
        add("Arithmetic", "operator − (blade, vector)", ["op_Subtraction"],
            lambda k, x: self._blade(A(k, x) - x.v), lambda p: vector_sum(p, 1, -1))
        add("Arithmetic", "operator − (vector, blade)", ["op_Subtraction"],
            lambda k, x: self._blade(_rsub_vector(x.v, A(k, x))), lambda p: vector_sum(p, -1, 1))
        return catalog


def _radd_vector(v: np.ndarray, blade):
    """``v + blade`` (C# operator); NumPy would broadcast ``ndarray + object``, so the reflected operator is called."""
    return blade.__radd__(v)


def _rsub_vector(v: np.ndarray, blade):
    return blade.__rsub__(v)
