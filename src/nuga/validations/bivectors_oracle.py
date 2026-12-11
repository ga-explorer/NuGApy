"""Oracle accuracy evaluator for the shared bivector API (port of ``Bivectors/BivectorsAccuracyEvaluator.cs``).

WittBivector, SylvesterBivector and CanonicalBivector are contestants on equal terms, joined by EuclideanBivector
when the metric is Euclidean, each scored against a double-double oracle that evaluates the defining formula of
every operation: invariants (−½·tr(L₁L₂), the Pfaffian and determinant, the quad-blade norm), the generator
L = C·M and the 2-form M·C·M, the commutator and the fourth-order BCH formula, arithmetic, generator actions and
contractions, the M-orthogonal projector onto the support and the support solve, reflections and congruence maps
X·C·Xᵀ, exp(t·L)·v (Taylor/Padé and the Arnoldi approximation of the requested Krylov dimension), rotor matrices and
the Cayley transform, Slerp, and blade decompositions by the coefficient matrix they reconstruct.

Not ported, because the Python API has no counterpart: the caller-supplied workspace, output-buffer, aliased-buffer
and span overloads (``... (workspace)``, ``(output buffer)``, ``(aliased)``, ``(spans)`` rows; the Python methods
allocate their results), ``AsSparseSkewSymmetric``, and the "Krylov workspace too small" row.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..spaces.witt import WittQuadraticSpace
from ..bivectors.quadratic import QuadraticBivector
from .dd import DDMatrix, ONE, ZERO, ctx, dd
from .evaluator_base import AccuracyEvaluatorBase
from .harness import (
    Contestant, MatrixValue, Operation, OperationKind, OracleFrame, OracleValue, ScalarValue, StorageValue,
    UndefinedValue, DecisionValue,
)
from .oracle_common import (
    COLUMNS, FIXED, MAP, SCALAR, SKEW, ProblemRecord, configuration_name_of, decision, exact_hadamard, flags, get,
    get_witt_configurations, mat, norm_sq, num, skew_real, vec,
)
from .random import CsRandom

_KINDS = {
    "stratum": FIXED, "a": SKEW, "b": SKEW, "e": SKEW, "small_a": SKEW, "small_b": SKEW, "v": COLUMNS,
    "normal": COLUMNS, "support": COLUMNS, "map": MAP, "sub_basis": COLUMNS, "sub_weight": SCALAR, "scalar": SCALAR,
    "interpolation": FIXED, "exponent": SCALAR, "krylov": FIXED,
}
_VECTORS = ("v", "normal", "support")


class BivectorTolerances:
    def __init__(self, zero, geometric, equivalence, rank, pseudo_euclidean):
        self.zero = zero
        self.geometric = geometric
        self.equivalence = equivalence
        self.rank = rank
        self.pseudo_euclidean = pseudo_euclidean


class NumericalSupport:
    """The range of C (= range of L = C·M) at the relative threshold 1e-10, refined in double-double, with the
    M-orthogonal projector Q·G⁻¹·Qᵀ·M when the support is non-degenerate."""

    def __init__(self, q: DDMatrix, rank: int, ambiguous: bool, projector: Optional[DDMatrix]):
        self.q = q
        self.rank = rank
        self.ambiguous = ambiguous
        self.projector = projector

    @staticmethod
    def of(c: DDMatrix, metric: DDMatrix) -> "NumericalSupport":
        n = c.rows
        u, s, _ = np.linalg.svd(c.to_real())
        largest = float(s[0]) if s.size else 0.0
        if not largest > 0.0:
            return NumericalSupport(DDMatrix(n, 0), 0, False, DDMatrix(n, n))
        rank = 0
        ambiguous = False
        for x in s:
            ratio = float(x) / largest
            if ratio > 1e-10:
                rank += 1
            if 1e-14 <= ratio <= 1e-7:
                ambiguous = True
        q = DDMatrix.from_real(u[:, :rank]).orthonormalize()
        step = 0
        while step < 2 and q.columns == rank:
            q = (c * (c.transpose() * q)).orthonormalize()
            step += 1
        projector = None
        if q.columns == rank:
            gram = q.transpose() * (metric * q)
            singular = np.linalg.svd(gram.to_real(), compute_uv=False)
            if singular.size == 0 or (singular[0] > 0.0 and singular[-1] / singular[0] > 1e-8):
                projector = (q * gram.solve(q.transpose() * metric)) if q.columns else DDMatrix(n, n)
        return NumericalSupport(q, rank if q.columns == rank else -1, ambiguous, projector)


# ---------------------------------------------------------------------------------------------------------------------
# Oracle kernels (double-double, in the problem's frame)
# ---------------------------------------------------------------------------------------------------------------------


def trace(a: DDMatrix):
    t = ZERO
    for i in range(a.rows):
        t += a.a[i, i]
    return t


def inner(l1: DDMatrix, l2: DDMatrix):
    """⟨B₁, B₂⟩ = −½·tr(L₁·L₂)."""
    return dd(-0.5) * trace(l1 * l2)


def bracket(metric: DDMatrix, x: DDMatrix, y: DDMatrix) -> DDMatrix:
    """[X, Y] with coefficients L_X·C_Y − L_Y·C_X."""
    return x * metric * y - y * metric * x


def bch(metric: DDMatrix, x: DDMatrix, y: DDMatrix) -> DDMatrix:
    """X + Y + ½[X,Y] + 1/12[X,[X,Y]] − 1/12[Y,[X,Y]] − 1/24[Y,[X,[X,Y]]]."""
    xy = bracket(metric, x, y)
    xxy = bracket(metric, x, xy)
    yxy = bracket(metric, y, xy)
    yxxy = bracket(metric, y, xxy)
    twelfth = ONE / 12
    return x + y + xy.scale(dd(0.5)) + xxy.scale(twelfth) - yxy.scale(twelfth) - yxxy.scale(ONE / 24)


def pfaffian(c: DDMatrix):
    """The Pfaffian by expansion along the first remaining row, memoised over index subsets."""
    n = c.rows
    if n % 2 == 1:
        return ZERO
    memo: dict[int, object] = {}

    def pf(mask: int):
        if mask == 0:
            return ONE
        if mask in memo:
            return memo[mask]
        i = (mask & -mask).bit_length() - 1
        rest = mask & ~(1 << i)
        total = ZERO
        position = 0
        for j in range(i + 1, n):
            if not rest & (1 << j):
                continue
            term = c.a[i, j] * pf(rest & ~(1 << j))
            total = total + term if position % 2 == 0 else total - term
            position += 1
        memo[mask] = total
        return total

    return pf((1 << n) - 1)


def log_unit_scale(c: np.ndarray) -> float:
    """ln(‖C‖_F/√n); −∞ for C = 0."""
    norm = float(np.linalg.norm(c))
    return -math.inf if norm == 0.0 else math.log(norm / math.sqrt(c.shape[0]))


def scaled_invariant(data, log_scale: float) -> OracleValue:
    """A (sign, log|x|) invariant as sign·exp(log|x| − log_scale), or 0 for a zero value."""
    sign = int(np.sign(data[0]))
    if log_scale == -math.inf:
        return ScalarValue(dd(0.0 if sign == 0 else math.inf))
    return ScalarValue(dd(0.0 if sign == 0 else sign * math.exp(float(data[1]) - log_scale)))


def scaled_truth(value, log_scale: float) -> OracleValue:
    if log_scale == -math.inf:
        return ScalarValue(value, 1.0)
    return ScalarValue(value * dd(math.exp(-log_scale)), 1.0)


def arnoldi(l: DDMatrix, v: DDMatrix, t, m: int) -> DDMatrix:
    """‖v‖·V_m·exp(t·H_m)·e₁ with two-pass MGS; a breakdown (h ≤ 1e-13·‖L‖_F) ends the iteration early."""
    n = l.rows
    m = min(m, n)
    beta = ctx.sqrt((v.transpose() * v)[0, 0])
    if beta == 0:
        return DDMatrix(n, 1)
    basis = [v.scale(ONE / beta)]
    h = DDMatrix(m + 1, m)
    size = m
    scale = l.norm
    for j in range(m):
        w = l * basis[j]
        for _ in range(2):
            for i in range(j + 1):
                d = (basis[i].transpose() * w)[0, 0]
                h.a[i, j] += d
                w = w - basis[i].scale(d)
        norm = ctx.sqrt((w.transpose() * w)[0, 0])
        if j + 1 == m:
            break
        if not float(norm) > 1e-13 * scale:
            size = j + 1
            break
        h.a[j + 1, j] = norm
        basis.append(w.scale(ONE / norm))
    hm = DDMatrix(size, size)
    for jj in range(size):
        for ii in range(size):
            hm.a[ii, jj] = h.a[ii, jj]
    exp_h = DDMatrix.exp(hm.scale(t))
    result = DDMatrix(n, 1)
    for j in range(size):
        result = result + basis[j].scale(beta * exp_h.a[j, 0])
    return result


def reflect_hyperplane(metric: DDMatrix, c: DDMatrix, normal: DDMatrix) -> DDMatrix:
    """R·C·Rᵀ with R = I − 2·n·nᵀ·M/⟨n, n⟩."""
    n = metric.rows
    r = DDMatrix.identity(n) - (normal * (metric * normal).transpose()).scale(dd(2.0) / norm_sq(metric, normal))
    return r * c * r.transpose()


def wedge(u: DDMatrix, v: DDMatrix) -> DDMatrix:
    return u * v.transpose() - v * u.transpose()


def _orthonormal(columns: np.ndarray) -> np.ndarray:
    """Two-pass classical Gram–Schmidt in doubles (C# ``Orthonormal``)."""
    result = np.array(columns, dtype=float, copy=True)
    for j in range(result.shape[1]):
        v = result[:, j].copy()
        for _ in range(2):
            for i in range(j):
                q = result[:, i]
                v = v - float(np.dot(q, v)) * q
        result[:, j] = v / float(np.linalg.norm(v))
    return result


class BivectorsAccuracyEvaluator(AccuracyEvaluatorBase):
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
        super().__init__("Bivectors", configuration_name_of(witt_space, space_name), witt_space.dimensions, trials,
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
        sylvester_metric = DDMatrix.from_real(self.sylvester_space.get_metric_weighted_column_vectors(identity))
        d = DDMatrix.relative_distance(sylvester_metric, witt_metric)
        if d > 0.0:
            self.startup_notes.append(
                f"[{self.configuration_name}] note: the Sylvester metric differs from the Witt metric by {d:.3E} "
                "(relative); this rounding is charged to Sylvester's algorithmic error.")
        self._diag = np.diag(canonical_d).copy()
        t = witt_space.tolerances
        self._tol = BivectorTolerances(t.zero, t.geometric, t.equivalence, t.rank,
                                       bool(get(witt_space, "is_pseudo_euclidean")))
        foreign = np.zeros((n + 1, n + 1))
        for i in range(n):
            foreign[i, i + 1] = 1.0
            foreign[i + 1, i] = -1.0
        self.foreign_bivector = WittQuadraticSpace.euclidean(n + 1).bivector_from_coefficients_matrix(foreign)
        self.euclidean_space = witt_space.to_euclidean_space() if self.is_euclidean else None
        self._contestants = [
            Contestant("Witt", "W", self.witt_frame, witt_space),
            Contestant("Sylvester", "S", self.witt_frame, self.sylvester_space),
            Contestant("Canonical", "C", self.canonical_frame, self.canonical_space),
        ]
        if self.euclidean_space is not None:
            d = DDMatrix.relative_distance(witt_metric, DDMatrix.identity(n))
            frame = self.witt_frame
            if d > 1e-28:
                self.startup_notes.append(
                    f"[{self.configuration_name}] note: the Witt metric of the definite space differs from the identity "
                    f"by {d:.3E} (relative); the Euclidean contestant uses the canonical frame instead.")
                frame = self.canonical_frame
            self._contestants.append(Contestant("Euclidean", "E", frame, self.euclidean_space))
        self._catalog = self._build_catalog()

    @property
    def is_euclidean(self) -> bool:
        return bool(np.all(self._diag > 0.0))

    @property
    def is_indefinite(self) -> bool:
        return bool(np.any(self._diag > 0.0) and np.any(self._diag < 0.0))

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
        return [QuadraticBivector]

    def run(self) -> None:
        for note in self.startup_notes:
            self.out(note)
        super().run()

    # -- generation ---------------------------------------------------------------------------------------------------

    def _uniform(self, random: CsRandom) -> np.ndarray:
        return np.array([2.0 * random.next_double() - 1.0 for _ in range(self.dimensions)])

    def _uniform_matrix(self, random: CsRandom, columns: int) -> np.ndarray:
        m = np.zeros((self.dimensions, columns))
        for j in range(columns):
            m[:, j] = self._uniform(random)
        return m

    @staticmethod
    def _wide_scale(random: CsRandom, max_exponent: float) -> float:
        return 10.0 ** (-6.0 + (max_exponent + 6.0) * random.next_double())

    def _signed_wide_scale(self, random: CsRandom, max_exponent: float) -> float:
        return (-1.0 if random.next(2) == 0 else 1.0) * self._wide_scale(random, max_exponent)

    @staticmethod
    def _signed_weight(random: CsRandom) -> float:
        return (-1.0 if random.next(2) == 0 else 1.0) * (0.5 + 1.5 * random.next_double())

    def _random_skew(self, random: CsRandom, scale: float) -> DDMatrix:
        return DDMatrix.from_real(skew_real(self._uniform_matrix(random, self.dimensions) * scale))

    def _simple_blade(self, random: CsRandom, weight: float) -> DDMatrix:
        q = DDMatrix.from_real(_orthonormal(self._uniform_matrix(random, 2)))
        return wedge(q.column(0), q.column(1)).scale(dd(weight))

    @staticmethod
    def _norm_ratio(frame: OracleFrame, v: DDMatrix) -> float:
        e = (v.transpose() * v)[0, 0]
        return 0.0 if e == 0 else float(norm_sq(frame.metric, v) / e)

    def _generic_vector(self, random: CsRandom, frame: OracleFrame, sign: int) -> DDMatrix:
        for _ in range(5000):
            v = DDMatrix.from_vector(self._uniform(random))
            ratio = self._norm_ratio(frame, v)
            if sign != 0 and np.sign(ratio) != sign:
                continue
            if abs(ratio) >= 0.1:
                return v
        raise RuntimeError("Could not draw a generic vector.")

    def _null_blade(self, random: CsRandom, frame: OracleFrame) -> DDMatrix:
        m = frame.metric
        a = self._generic_vector(random, frame, +1)
        b = self._generic_vector(random, frame, -1)
        qa = norm_sq(m, a)
        qb = norm_sq(m, b)
        c = (a.transpose() * (m * b))[0, 0]
        t = (-c + ctx.sqrt(c * c - qa * qb)) / qb
        u = a + b.scale(t)
        r = DDMatrix.from_vector(self._uniform(random))
        s = DDMatrix.from_vector(self._uniform(random))
        mu = m * u
        v = r - s.scale((mu.transpose() * r)[0, 0] / (mu.transpose() * s)[0, 0])
        return wedge(u, v)

    def _rank_deficient(self, random: CsRandom) -> DDMatrix:
        n = self.dimensions
        planes = n // 2 - 1
        if planes < 1:
            return self._simple_blade(random, self._signed_weight(random))
        q = DDMatrix.from_real(_orthonormal(self._uniform_matrix(random, 2 * planes)))
        c = DDMatrix(n, n)
        for k in range(planes):
            c = c + wedge(q.column(2 * k), q.column(2 * k + 1)).scale(dd((k + 1) * self._signed_weight(random)))
        return c

    def generate(self, random: CsRandom, home: OracleFrame, stratum: int):
        n = self.dimensions
        m = home.metric
        wide = self._wide_scale(random, 20.0) if stratum == 2 else 1.0
        if stratum == 1:
            case = random.next(4)
            if case == 0:
                a = self._simple_blade(random, self._signed_weight(random))
            elif case == 1:
                a = DDMatrix(n, n)
            elif case == 2:
                a = (self._null_blade(random, home) if self.is_indefinite
                     else self._simple_blade(random, self._signed_weight(random)))
            else:
                a = self._rank_deficient(random)
            e = self._simple_blade(random, self._signed_weight(random))
        elif stratum == 2:
            a = self._random_skew(random, wide)
            e = self._random_skew(random, 10.0 ** (-8.0 * random.next_double()) / math.sqrt(n))
        else:
            a = self._random_skew(random, 1.0)
            e = self._random_skew(random, 1.0 / math.sqrt(n))
        b = self._random_skew(random, wide) if stratum == 2 else self._random_skew(random, 1.0)
        small_a = (self._simple_blade(random, 0.05 * self._signed_weight(random)) if stratum == 1
                   else self._random_skew(random, 0.05))
        small_b = self._random_skew(random, 0.05)
        v = DDMatrix.from_vector(self._uniform(random))
        if stratum == 2:
            v = v.scale(dd(self._wide_scale(random, 60.0)))
        support = a * (m * DDMatrix.from_vector(self._uniform(random)))
        sub_grade = random.next(n + 1)
        sub_basis = np.zeros((n, 0)) if sub_grade == 0 else _orthonormal(self._uniform_matrix(random, sub_grade))
        values = dict(
            stratum=stratum, a=skew_real(a.to_real()), b=skew_real(b.to_real()), e=skew_real(e.to_real()),
            small_a=skew_real(small_a.to_real()), small_b=skew_real(small_b.to_real()), v=v.to_real_vector(),
            normal=self._generic_vector(random, home, 0).to_real_vector(), support=support.to_real_vector(),
            map=self._uniform_matrix(random, n), sub_basis=sub_basis, sub_weight=self._signed_weight(random),
            scalar=self._signed_wide_scale(random, 20.0) if stratum == 2 else self._signed_weight(random),
            interpolation=random.next_double(), exponent=2.0 * random.next_double() - 1.0,
            krylov=1 + random.next(n),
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
    def _biv(k: Contestant, c: np.ndarray):
        return k.space.bivector_from_coefficients_matrix(c)

    @staticmethod
    def _coefficients(b) -> MatrixValue:
        return mat(b.coefficients_matrix)

    @staticmethod
    def _subspace_of(k: Contestant, x):
        if x.sub_basis.shape[1] == 0:
            return k.space.scalar(x.sub_weight)
        return k.space.subspace(x.sub_basis, x.sub_weight, True)

    def _reconstruction(self, blades) -> MatrixValue:
        n = self.dimensions
        total = DDMatrix(n, n)
        for b in blades:
            if b.subspace_dimensions != 2:
                return MatrixValue(total.map(lambda _: dd(math.nan)))
            q = DDMatrix.from_real(np.asarray(b.get_basis_matrix(), dtype=float))
            total = total + wedge(q.column(0), q.column(1)).scale(dd(float(b.weight)))
        return MatrixValue(total)

    @staticmethod
    def _support(p) -> NumericalSupport:
        return p.cached("support_a", lambda: NumericalSupport.of(p.a, p.m))

    @staticmethod
    def _la(p) -> DDMatrix:
        return p.cached("la", lambda: p.a * p.m)

    @staticmethod
    def _lb(p) -> DDMatrix:
        return p.cached("lb", lambda: p.b * p.m)

    @staticmethod
    def _le(p) -> DDMatrix:
        return p.cached("le", lambda: p.e * p.m)

    # -- catalog -------------------------------------------------------------------------------------------------------

    def _build_catalog(self) -> list[Operation]:  # noqa: C901 - a port of one long C# method
        n = self.dimensions
        catalog: list[Operation] = []
        B = self._biv
        coeffs = self._coefficients
        LA, LB, LE = self._la, self._lb, self._le

        def add(group, name, covers, invoke, oracle, kind=OperationKind.VALUE):
            catalog.append(Operation(name, group, list(covers), invoke, oracle, kind))

        def c_norm(c: DDMatrix) -> float:
            return c.norm

        def l_norm(p, c: DDMatrix) -> float:
            return p.mu * c.norm

        # ---- Data and storage ------------------------------------------------------------------------------------

        def data_flags(k, x):
            b = B(k, x.a)
            t = b.tolerances
            return flags(b.dimensions, 2, b.base_space.dimensions, t.zero, t.geometric, t.equivalence, t.rank)

        add("Data", "Dimensions, grade, base space and tolerances", ["dimensions", "base_space", "tolerances"],
            data_flags,
            lambda p: flags(p.n, 2, p.n, p.tol.zero, p.tol.geometric, p.tol.equivalence, p.tol.rank),
            OperationKind.CONSISTENCY)

        add("Data", "CoefficientsMatrix", ["coefficients_matrix"], lambda k, x: coeffs(B(k, x.a)),
            lambda p: MatrixValue(p.a))

        def skew_storage(k, x):
            c = np.asarray(B(k, x.a).coefficients_matrix, dtype=float)
            mismatches = 0
            for j in range(n):
                if c[j, j] != 0.0:
                    mismatches += 1
                for i in range(j):
                    if c[j, i] != -c[i, j]:
                        mismatches += 1
            return flags(mismatches)

        add("Data", "Exact skew storage of CoefficientsMatrix", ["coefficients_matrix"], skew_storage,
            lambda p: flags(0), OperationKind.CONSISTENCY)

        def enumerate_actual(k, x):
            entries = sorted(B(k, x.a).enumerate_indexed(), key=lambda e: (e[1], e[0]))
            data = []
            for i, j, v in entries:
                data.extend([i, j, 0.0 if v == 0.0 else v])
            return StorageValue(np.array(data, dtype=float))

        def enumerate_truth(p):
            data = []
            for j in range(1, p.n):
                for i in range(j):
                    h = float(p.a.a[i, j])
                    data.extend([i, j, 0.0 if h == 0.0 else h])
            return StorageValue(np.array(data, dtype=float))

        add("Data", "EnumerateIndexed", ["enumerate_indexed"], enumerate_actual, enumerate_truth,
            OperationKind.CONSISTENCY)

        def simple_decision(p):
            c = p.a
            norm = c.norm
            if norm == 0.0:
                return DecisionValue(True, 0.0, p.tol.equivalence)
            half = dd(0.5) * c.frobenius_norm_squared()
            residual = (c * c * c + c.scale(half)).norm
            q = residual / (0.5 * norm * norm * norm)
            return DecisionValue(q <= p.tol.equivalence, q, p.tol.equivalence)

        add("Data", "IsSimpleBlade", ["is_simple_blade"], lambda k, x: decision(B(k, x.a).is_simple_blade()),
            simple_decision, OperationKind.DECISION)

        # ---- Invariants ------------------------------------------------------------------------------------------

        add("Invariants", "NormSquared", ["norm_squared"], lambda k, x: num(B(k, x.a).norm_squared()),
            lambda p: ScalarValue(inner(LA(p), LA(p)), 0.5 * l_norm(p, p.a) ** 2))

        add("Invariants", "Magnitude", ["magnitude"], lambda k, x: num(B(k, x.a).magnitude()),
            lambda p: ScalarValue(ctx.sqrt(abs(inner(LA(p), LA(p))))))

        def quad_truth(p):
            ns = inner(LA(p), LA(p))
            l2 = LA(p) * LA(p)
            scale = l_norm(p, p.a)
            return ScalarValue(dd(2.0) * ns * ns - trace(l2 * l2), scale ** 4)

        add("Invariants", "QuadBladeNormSquared", ["quad_blade_norm_squared"],
            lambda k, x: num(B(k, x.a).quad_blade_norm_squared()), quad_truth)

        add("Invariants", "Pfaffian (scaled by (‖C‖/√n)^(n/2))", ["pfaffian"],
            lambda k, x: scaled_invariant(B(k, x.a).pfaffian(), 0.5 * n * log_unit_scale(x.a)),
            lambda p: scaled_truth(pfaffian(p.a), 0.5 * p.n * log_unit_scale(p.a.to_real())))

        add("Invariants", "Determinant (scaled by (‖C‖/√n)^n)", ["determinant"],
            lambda k, x: scaled_invariant(B(k, x.a).determinant(), n * log_unit_scale(x.a)),
            lambda p: scaled_truth(p.a.determinant(), p.n * log_unit_scale(p.a.to_real())))

        add("Invariants", "InnerProduct", ["inner_product"],
            lambda k, x: num(B(k, x.a).inner_product(B(k, x.b))),
            lambda p: ScalarValue(inner(LA(p), LB(p)), 0.5 * l_norm(p, p.a) * l_norm(p, p.b)))

        def metric_distance(p):
            d = LA(p) - LB(p)
            return ScalarValue(ctx.sqrt(abs(inner(d, d))))

        add("Invariants", "MetricDistanceTo", ["metric_distance_to"],
            lambda k, x: num(B(k, x.a).metric_distance_to(B(k, x.b))), metric_distance)

        def euclidean_distance(p):
            return ScalarValue(ctx.sqrt(dd(0.5) * (p.a - p.b).frobenius_norm_squared()))

        add("Invariants", "EuclideanDistanceTo", ["euclidean_distance_to"],
            lambda k, x: num(B(k, x.a).euclidean_distance_to(B(k, x.b))), euclidean_distance)

        add("Invariants", "GetDistanceTo", ["get_distance_to"],
            lambda k, x: num(B(k, x.a).get_distance_to(B(k, x.b))), euclidean_distance)

        add("Invariants", "EuclideanDistanceTo (wrong dimension)", ["euclidean_distance_to"],
            lambda k, x: num(B(k, x.a).euclidean_distance_to(self.foreign_bivector)),
            lambda p: UndefinedValue("dimension mismatch"))

        add("Invariants", "KillingForm", ["killing_form"],
            lambda k, x: num(B(k, x.a).killing_form(B(k, x.b))),
            lambda p: ScalarValue(ZERO if p.n <= 2 else dd(-2.0 * (p.n - 2)) * inner(LA(p), LB(p)),
                                  2.0 * max(p.n - 2, 0) * 0.5 * l_norm(p, p.a) * l_norm(p, p.b)))

        # ---- Lie algebra -----------------------------------------------------------------------------------------

        add("Algebra", "GetIsometryGeneratorMatrix", ["get_isometry_generator_matrix"],
            lambda k, x: mat(B(k, x.a).get_isometry_generator_matrix()),
            lambda p: MatrixValue(LA(p), l_norm(p, p.a)))

        add("Algebra", "Get2FormMatrix", ["get_2form_matrix"], lambda k, x: mat(B(k, x.a).get_2form_matrix()),
            lambda p: MatrixValue(p.m * LA(p), p.mu * l_norm(p, p.a)))

        def bracket_truth(p):
            return MatrixValue(bracket(p.m, p.a, p.b), 2.0 * l_norm(p, p.a) * c_norm(p.b))

        add("Algebra", "Commutator", ["commutator"], lambda k, x: coeffs(B(k, x.a).commutator(B(k, x.b))),
            bracket_truth)

        add("Algebra", "AdjointAction", ["adjoint_action"],
            lambda k, x: coeffs(B(k, x.a).adjoint_action(B(k, x.b))), bracket_truth)

        add("Algebra", "BchCombinator", ["bch_combinator"],
            lambda k, x: coeffs(B(k, x.a).bch_combinator(B(k, x.b))), lambda p: MatrixValue(bch(p.m, p.a, p.b)))

        add("Algebra", "Commutator (null operand)", ["commutator"],
            lambda k, x: coeffs(B(k, x.a).commutator(None)), lambda p: UndefinedValue("null operand"))

        add("Algebra", "BchCombinator (null operand)", ["bch_combinator"],
            lambda k, x: coeffs(B(k, x.a).bch_combinator(None)), lambda p: UndefinedValue("null operand"))

        # ---- Arithmetic ------------------------------------------------------------------------------------------

        def sum_scale(p) -> float:
            return c_norm(p.a) + c_norm(p.b)

        add("Arithmetic", "operator +", ["__add__"], lambda k, x: coeffs(B(k, x.a) + B(k, x.b)),
            lambda p: MatrixValue(p.a + p.b, sum_scale(p)))

        add("Arithmetic", "operator −", ["__sub__"], lambda k, x: coeffs(B(k, x.a) - B(k, x.b)),
            lambda p: MatrixValue(p.a - p.b, sum_scale(p)))

        add("Arithmetic", "operator * (bivector, scalar)", ["__mul__"], lambda k, x: coeffs(B(k, x.a) * x.scalar),
            lambda p: MatrixValue(p.a.scale(p.scalar)))

        add("Arithmetic", "operator * (scalar, bivector)", ["__rmul__"], lambda k, x: coeffs(x.scalar * B(k, x.a)),
            lambda p: MatrixValue(p.a.scale(p.scalar)))

        add("Arithmetic", "operator /", ["__truediv__"], lambda k, x: coeffs(B(k, x.a) / x.scalar),
            lambda p: MatrixValue(p.a.scale(ONE / p.scalar)))

        def normalize_truth(p):
            ns = inner(LA(p), LA(p))
            reference = p.tol.zero * p.mu * p.mu * 0.5 * float(p.a.frobenius_norm_squared())
            magnitude = abs(float(ns))
            if reference == 0.0 or magnitude <= 1e-2 * reference:
                return MatrixValue(p.a)
            if magnitude < 1e2 * reference:
                return None
            return MatrixValue(p.a.scale(ONE / ctx.sqrt(abs(ns))))

        add("Arithmetic", "Normalize", ["normalize"], lambda k, x: coeffs(B(k, x.a).normalize()), normalize_truth)

        def in_place(method, *args):
            def invoke(k, x):
                b = B(k, x.a)
                getattr(b, method)(*[f(k, x) for f in args])
                return coeffs(b)
            return invoke

        add("Arithmetic", "NormalizeInPlace", ["normalize_in_place"], in_place("normalize_in_place"),
            normalize_truth)
        add("Arithmetic", "AddInPlace", ["add_in_place"], in_place("add_in_place", lambda k, x: B(k, x.b)),
            lambda p: MatrixValue(p.a + p.b, sum_scale(p)))
        add("Arithmetic", "SubtractInPlace", ["subtract_in_place"],
            in_place("subtract_in_place", lambda k, x: B(k, x.b)), lambda p: MatrixValue(p.a - p.b, sum_scale(p)))
        add("Arithmetic", "ScaleInPlace", ["scale_in_place"], in_place("scale_in_place", lambda k, x: x.scalar),
            lambda p: MatrixValue(p.a.scale(p.scalar)))
        add("Arithmetic", "ScaleInPlace (NaN)", ["scale_in_place"],
            in_place("scale_in_place", lambda k, x: math.nan), lambda p: UndefinedValue("non-finite scale"))
        add("Arithmetic", "AddInPlace and SubtractInPlace (null operand)", ["add_in_place", "subtract_in_place"],
            in_place("add_in_place", lambda k, x: None), lambda p: UndefinedValue("null operand"))

        # ---- Generator actions, contractions and the support -----------------------------------------------------

        def action(p, sign: int):
            return MatrixValue((LA(p) * p.v).scale(dd(sign)), l_norm(p, p.a) * p.v.norm)

        add("Actions", "ApplyMatrix", ["apply_matrix"], lambda k, x: vec(B(k, x.a).apply_matrix(x.v)),
            lambda p: action(p, 1))
        add("Actions", "LeftContractionWithVector", ["left_contraction_with_vector"],
            lambda k, x: vec(B(k, x.a).left_contraction_with_vector(x.v)), lambda p: action(p, -1))
        add("Actions", "RightContractionWithVector", ["right_contraction_with_vector"],
            lambda k, x: vec(B(k, x.a).right_contraction_with_vector(x.v)), lambda p: action(p, 1))

        def projection_truth(p, rejection: bool):
            support = self._support(p)
            if support.rank < 0 or support.ambiguous or support.projector is None:
                return None
            projected = support.projector * p.v
            return MatrixValue(p.v - projected, p.v.norm) if rejection else MatrixValue(projected, p.v.norm)

        add("Support", "ProjectVector", ["project_vector"], lambda k, x: vec(B(k, x.a).project_vector(x.v)),
            lambda p: projection_truth(p, False))
        add("Support", "RejectionOfVector", ["rejection_of_vector"],
            lambda k, x: vec(B(k, x.a).rejection_of_vector(x.v)), lambda p: projection_truth(p, True))

        def solve_truth(p):
            support = self._support(p)
            if support.rank < 0 or support.ambiguous or support.projector is None:
                return None
            if support.rank == 0:
                return MatrixValue(DDMatrix(p.n, 1), p.support.norm)
            lq = LA(p) * support.q
            z = (lq.transpose() * lq).solve(lq.transpose() * p.support)
            return MatrixValue(support.q * z)

        add("Support", "SolveSupport", ["solve_support"], lambda k, x: vec(B(k, x.a).solve_support(x.support)),
            solve_truth)

        # ---- Reflections and maps --------------------------------------------------------------------------------

        add("Maps", "ReflectInHyperplane", ["reflect_in_hyperplane"],
            lambda k, x: coeffs(B(k, x.a).reflect_in_hyperplane(x.normal)),
            lambda p: MatrixValue(reflect_hyperplane(p.m, p.a, p.normal)))

        def reflect_subspace_truth(p):
            q = p.sub_basis
            if q.columns == 0 or q.columns == p.n:
                return MatrixValue(p.a)
            gram = q.transpose() * (p.m * q)
            singular = np.linalg.svd(gram.to_real(), compute_uv=False)
            if not singular[-1] > 1e-8 * singular[0]:
                return None
            projector = q * gram.solve(q.transpose() * p.m)
            r = projector.scale(dd(2.0)) - DDMatrix.identity(p.n)
            return MatrixValue(r * p.a * r.transpose())

        add("Maps", "ReflectInSubspace", ["reflect_in_subspace"],
            lambda k, x: coeffs(B(k, x.a).reflect_in_subspace(self._subspace_of(k, x))), reflect_subspace_truth)

        add("Maps", "MapUsing (matrix)", ["map_using"], lambda k, x: coeffs(B(k, x.a).map_using(x.map)),
            lambda p: MatrixValue(p.map * p.a * p.map.transpose()))

        def rotor_map_truth(p):
            rotor = DDMatrix.exp(LE(p))
            return MatrixValue(rotor * p.a * rotor.transpose())

        add("Maps", "MapUsing (similitude exp(E))", ["map_using"],
            lambda k, x: coeffs(B(k, x.a).map_using(B(k, x.e).exp())), rotor_map_truth)

        wrong = np.zeros(n + 1)
        add("Maps", "Wrong vector dimension (ApplyMatrix)", ["apply_matrix"],
            lambda k, x: vec(B(k, x.a).apply_matrix(wrong)), lambda p: UndefinedValue("dimension mismatch"))
        add("Maps", "Wrong vector dimension (ProjectVector)", ["project_vector"],
            lambda k, x: vec(B(k, x.a).project_vector(wrong)), lambda p: UndefinedValue("dimension mismatch"))
        add("Maps", "Wrong vector dimension (SolveSupport)", ["solve_support"],
            lambda k, x: vec(B(k, x.a).solve_support(wrong)), lambda p: UndefinedValue("dimension mismatch"))
        add("Maps", "Wrong vector dimension (ReflectInHyperplane)", ["reflect_in_hyperplane"],
            lambda k, x: coeffs(B(k, x.a).reflect_in_hyperplane(wrong)),
            lambda p: UndefinedValue("dimension mismatch"))

        # ---- Exponentials and rotors (on E) ----------------------------------------------------------------------

        def exp_action(p, t):
            return MatrixValue(DDMatrix.exp(LE(p).scale(t)) * p.v)

        add("Exponentials", "ApplyExponential", ["apply_exponential"],
            lambda k, x: vec(B(k, x.e).apply_exponential(x.exponent, x.v)), lambda p: exp_action(p, p.exponent))
        add("Exponentials", "ApplyExponential (t = 0)", ["apply_exponential"],
            lambda k, x: vec(B(k, x.e).apply_exponential(0.0, x.v)), lambda p: MatrixValue(p.v))
        add("Exponentials", "ApplyExponentialViaTaylor", ["apply_exponential_via_taylor"],
            lambda k, x: vec(B(k, x.e).apply_exponential_via_taylor(x.v)), lambda p: exp_action(p, ONE))
        add("Exponentials", "ApplyExponentialViaKrylov", ["apply_exponential_via_krylov"],
            lambda k, x: vec(B(k, x.e).apply_exponential_via_krylov(x.v, x.exponent, x.krylov)),
            lambda p: MatrixValue(arnoldi(LE(p), p.v, p.exponent, p.krylov)))
        add("Exponentials", "ExpAsMatrix", ["exp_as_matrix"], lambda k, x: mat(B(k, x.e).exp_as_matrix()),
            lambda p: MatrixValue(DDMatrix.exp(LE(p))))
        add("Exponentials", "Exp (similarity matrix)", ["exp"],
            lambda k, x: mat(B(k, x.e).exp().get_similarity_matrix()), lambda p: MatrixValue(DDMatrix.exp(LE(p))))

        def cayley_truth(p):
            identity = DDMatrix.identity(p.n)
            plus = identity + LE(p)
            singular = np.linalg.svd(plus.to_real(), compute_uv=False)
            if not singular[-1] > 1e-10 * singular[0]:
                return None
            return MatrixValue(plus.solve(identity - LE(p)))

        add("Exponentials", "GetCayleyTransformRotor", ["get_cayley_transform_rotor"],
            lambda k, x: mat(B(k, x.e).get_cayley_transform_rotor()), cayley_truth)

        def nan_exponent(k, x):
            B(k, x.e).apply_exponential(math.nan, x.v)
            return flags(True)

        add("Exponentials", "ApplyExponential (NaN exponent)", ["apply_exponential"], nan_exponent,
            lambda p: UndefinedValue("non-finite exponent"))
        add("Exponentials", "ApplyExponentialViaKrylov (NaN exponent)", ["apply_exponential_via_krylov"],
            lambda k, x: vec(B(k, x.e).apply_exponential_via_krylov(x.v, math.nan, x.krylov)),
            lambda p: UndefinedValue("non-finite exponent"))
        add("Exponentials", "ApplyExponentialViaKrylov (m = 0)", ["apply_exponential_via_krylov"],
            lambda k, x: vec(B(k, x.e).apply_exponential_via_krylov(x.v, x.exponent, 0)),
            lambda p: UndefinedValue("Krylov dimension 0"))

        # ---- Interpolation (on SmallA and SmallB) ----------------------------------------------------------------

        def slerp_truth(p, t: float):
            if t <= 0.0:
                return MatrixValue(p.small_a)
            if t >= 1.0:
                return MatrixValue(p.small_b)
            if p.tol.pseudo_euclidean:
                m_inv = p.frame.metric_inverse
                r0 = DDMatrix.exp(p.small_a * p.m)
                r1 = DDMatrix.exp(p.small_b * p.m)
                inverse = m_inv * r0.transpose() * p.m
                relative = DDMatrix.principal_log(inverse * r1)
                step = DDMatrix.exp(relative.scale(dd(t)))
                l = DDMatrix.principal_log(r0 * step)
                return MatrixValue(l * m_inv)
            z = bch(p.m, -p.small_a, p.small_b).scale(dd(t))
            return MatrixValue(bch(p.m, p.small_a, z))

        add("Interpolation", "Slerp", ["slerp"],
            lambda k, x: coeffs(B(k, x.small_a).slerp(B(k, x.small_b), x.interpolation)),
            lambda p: slerp_truth(p, p.interpolation))
        for t in (0.0, 1.0, -0.5, 1.5):
            add("Interpolation", f"Slerp (t = {t:g})", ["slerp"],
                lambda k, x, t=t: coeffs(B(k, x.small_a).slerp(B(k, x.small_b), t)),
                lambda p, t=t: slerp_truth(p, t))
        add("Interpolation", "Slerp (NaN parameter)", ["slerp"],
            lambda k, x: coeffs(B(k, x.small_a).slerp(B(k, x.small_b), math.nan)),
            lambda p: UndefinedValue("non-finite parameter"))

        # ---- Blade families --------------------------------------------------------------------------------------

        recon = self._reconstruction
        add("Blades", "DecomposeToBlades", ["decompose_to_blades"],
            lambda k, x: recon(B(k, x.a).decompose_to_blades()), lambda p: MatrixValue(p.a))
        add("Blades", "GetInvariantSubspaces", ["get_invariant_subspaces"],
            lambda k, x: recon(B(k, x.a).get_invariant_subspaces()), lambda p: MatrixValue(p.a))
        add("Blades", "GetCommutingSubspaces", ["get_commuting_subspaces"],
            lambda k, x: recon(B(k, x.a).get_commuting_subspaces()), lambda p: MatrixValue(p.a))

        def canonical_subspaces_truth(p):
            threshold = p.tol.zero * p.a.max_abs()
            return MatrixValue(p.a.map(lambda z: z if abs(float(z)) > threshold else ZERO))

        add("Blades", "GetCanonicalSubspaces", ["get_canonical_subspaces"],
            lambda k, x: recon(B(k, x.a).get_canonical_subspaces()), canonical_subspaces_truth)

        def counts(k, x):
            b = B(k, x.a)
            return flags(len(list(b.decompose_to_blades())), len(list(b.get_invariant_subspaces())),
                         len(list(b.get_commuting_subspaces())))

        def counts_truth(p):
            support = self._support(p)
            if support.rank < 0 or support.ambiguous:
                return None
            planes = support.rank // 2
            return flags(planes, planes, planes)

        add("Blades", "Blade counts (rank / 2)",
            ["decompose_to_blades", "get_invariant_subspaces", "get_commuting_subspaces"], counts, counts_truth,
            OperationKind.CONSISTENCY)

        return catalog
