"""Shared helpers of the cross-representation evaluators (``QuadraticSpaces{Witt,Euclidean}*AccuracyEvaluator``).

These evaluators compare the Canonical and Sylvester representations (and, for the Euclidean family, the Witt one)
against a reference representation of the same metric, transporting inputs and outputs through the coordinate frame
that relates them. Every helper is a direct port of the private helper of the same name in the C# evaluators.
"""

from __future__ import annotations

import itertools
import math
from typing import Callable, Iterable, Optional

import numpy as np

from .random import CsRandom
from .statistics import BenchmarkResult, DataStatistics

DISPLAY_TOLERANCE = 1e-7
MACHINE_EPSILON = 2.0 ** -52


# ---------------------------------------------------------------------------------------------------------------------
# Coordinate frames and per-representation statistics
# ---------------------------------------------------------------------------------------------------------------------


class CoordinateFrame:
    """ToWitt maps a representation's coordinates to the reference coordinates (``H`` or the identity); FromWitt is
    its inverse (``Hᵀ``). Operators and 2-tensors transport by the congruence ``H·A·Hᵀ``; vectors by ``H·x``."""

    def __init__(self, hadamard: Optional[np.ndarray]):
        self._to = None if hadamard is None else np.asarray(hadamard, dtype=float)
        self._from = None if hadamard is None else self._to.T.copy()
        # det(H) for a Hadamard frame, 1 for the identity frame: the factor relating the two pseudoscalars.
        self.orientation = 1.0 if hadamard is None else float(np.sign(np.linalg.det(self._to)))

    @property
    def is_identity(self) -> bool:
        return self._to is None

    def to_witt(self, x):
        return np.asarray(x, dtype=float) if self._to is None else self._to @ np.asarray(x, dtype=float)

    def from_witt(self, x):
        return np.asarray(x, dtype=float) if self._from is None else self._from @ np.asarray(x, dtype=float)

    columns_to_witt = to_witt
    columns_from_witt = from_witt

    def operator_to_witt(self, op):
        op = np.asarray(op, dtype=float)
        return op if self._to is None else self._to @ op @ self._from

    def operator_from_witt(self, op):
        op = np.asarray(op, dtype=float)
        return op if self._from is None else self._from @ op @ self._to


IDENTITY_FRAME = CoordinateFrame(None)


class PerSpaceStatistics:
    """One :class:`DataStatistics` per compared representation."""

    def __init__(self, names: Iterable[str]):
        self.items = {name: DataStatistics() for name in names}

    def __getitem__(self, name: str) -> DataStatistics:
        return self.items[name]

    def add_all(self, value: float) -> None:
        for stats in self.items.values():
            stats.add(value)


class CrossRepresentationEvaluatorBase:
    """Reporting plumbing shared by the cross-representation evaluators: C#-formatted console lines (through
    ``self.out``) and one :class:`BenchmarkResult` per representation and benchmark (``results``)."""

    display_tolerance = DISPLAY_TOLERANCE

    def __init__(self, space_name: str, dimensions: int, trials: int, seed: int):
        self.space_name = space_name
        self.dimensions = dimensions
        self.trials = trials
        self.seed = seed
        self._random = CsRandom(seed + dimensions)
        self.results: list[BenchmarkResult] = []
        self.out: Callable[[str], None] = print

    @property
    def compared_names(self) -> list[str]:  # pragma: no cover - overridden
        raise NotImplementedError

    def _flag(self, value: float) -> str:
        return "  [> display tolerance]" if value > self.display_tolerance or math.isnan(value) else ""

    def print_results(self, test_name: str, statistics: PerSpaceStatistics) -> None:
        prefix = f"[{self.space_name}] " if self.space_name else ""
        self.out(f"\n{prefix}Dimension: {self.dimensions}, [{test_name}]")
        for name in statistics.items:
            self.print_line(name, statistics[name], test_name)
        self.out("")

    def print_line(self, name: str, stats: DataStatistics, test_name: str, record: bool = True) -> None:
        max_error = stats.get_max()
        self.out(f"  {name:<9} | min {stats.get_min():12.5E} | median {stats.get_median():12.5E} | "
                 f"max {max_error:12.5E} | outlier-ratio {stats.get_modified_z_score_outlier_ratio():9.5E}"
                 f"{self._flag(max_error)}")
        if record:
            self.results.append(BenchmarkResult(self.dimensions, f"{test_name} [{name}]", stats,
                                                self.display_tolerance, self.space_name))

    def print_reference_line(self, label: str, stats: DataStatistics, test_name: str) -> None:
        max_error = stats.get_max()
        self.out(f"  {label:<9} | min {stats.get_min():12.5E} | median {stats.get_median():12.5E} | "
                 f"max {max_error:12.5E}{self._flag(max_error)}")
        self.results.append(BenchmarkResult(self.dimensions, f"{test_name} [{label}]", stats,
                                            self.display_tolerance, self.space_name))
        self.out("")

    def record_single(self, test_name: str, label: str, value: float) -> None:
        stats = DataStatistics()
        stats.add(value)
        self.results.append(BenchmarkResult(self.dimensions, f"{test_name} [{label}]", stats,
                                            self.display_tolerance, self.space_name))

    def print_breakdown(self, name: str, entries: list[tuple[str, float]]) -> None:
        self.out(f"  {name} draw breakdown (trial 0):")
        for check, error in entries:
            self.out(f"    {check:<32} {error:12.5E}")
        self.out("")

    def print_worst_per_check(self, name: str, worst: dict[str, float]) -> None:
        self.out(f"  {name} worst per check (all trials):")
        for check, error in worst.items():
            self.out(f"    {check:<44} {error:12.5E}{self._flag(error)}")
        self.out("")

    def failures(self) -> list[BenchmarkResult]:
        return [r for r in self.results if not r.passed]


# ---------------------------------------------------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------------------------------------------------


def relative_deviation(actual, expected) -> float:
    """‖actual − expected‖ / max(1, ‖expected‖) for matrices, vectors or scalars (0 exactly when identical)."""
    if np.isscalar(actual) or np.ndim(actual) == 0:
        a, e = float(actual), float(expected)
        return abs(a - e) / max(1.0, abs(e))
    a = np.asarray(actual, dtype=float)
    e = np.asarray(expected, dtype=float)
    if a.shape != e.shape:
        return math.inf
    return float(np.linalg.norm(a - e)) / max(1.0, float(np.linalg.norm(e)))


def bit_mismatches(a, b) -> float:
    """Number of entries that differ (``!=``, as the C# helper), plus the size difference."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return 1.0 + max(a.size, b.size)
    return float(np.sum(a != b))


def minor(basis: np.ndarray, rows: tuple[int, ...]) -> float:
    k = len(rows)
    if k == 0:
        return 1.0
    return float(np.linalg.det(basis[list(rows), :]))


def plucker_coordinates(basis, weight: float) -> np.ndarray:
    """w·det(B[mask, :]) for every index set of the grade of B, in ascending mask order (C# ulong order)."""
    basis = np.asarray(basis, dtype=float)
    grade = basis.shape[1]
    if grade == 0:
        return np.array([float(weight)])
    rows = basis.shape[0]
    masks = [m for m in range(1 << rows) if bin(m).count("1") == grade]
    out = []
    for mask in masks:
        idx = tuple(i for i in range(rows) if mask >> i & 1)
        out.append(weight * minor(basis, idx))
    return np.array(out)


def plucker_terms(basis, grade: int, weight: float, dimensions: int) -> dict:
    """{index tuple: w·det(B[rows, :])} for every index set of the grade (C# ``PluckerTerms``)."""
    basis = np.asarray(basis, dtype=float)
    terms = {}
    for mask in range(1 << dimensions):
        if bin(mask).count("1") != grade:
            continue
        idx = tuple(i for i in range(dimensions) if mask >> i & 1)
        terms[idx] = weight * minor(basis, idx)
    return terms


def oriented_weight(reference_basis, candidate_basis, candidate_weight: float) -> float:
    r = np.asarray(reference_basis, dtype=float)
    c = np.asarray(candidate_basis, dtype=float)
    if r.shape[1] == 0 or r.shape[1] != c.shape[1]:
        return candidate_weight
    return -candidate_weight if np.linalg.det(r.T @ c) < 0.0 else candidate_weight


def span_mismatch(basis, expected) -> float:
    """‖(I − P_B)X‖/‖X‖ + ‖(I − P_X)B‖/‖B‖, or 1 when the dimensions differ."""
    b = np.asarray(basis, dtype=float)
    x = np.asarray(expected, dtype=float)
    if b.shape[1] != x.shape[1]:
        return 1.0
    if x.shape[1] == 0:
        return 0.0

    def residual(bb, xx):
        return float(np.linalg.norm(xx - bb @ (np.linalg.pinv(bb) @ xx))) / max(float(np.linalg.norm(xx)),
                                                                              5e-324)

    return residual(b, x) + residual(x, b)


def basis_matrix(subspace) -> np.ndarray:
    return np.asarray(subspace.get_basis_matrix(), dtype=float)


def subspace_mismatch(actual, expected, c: CoordinateFrame, orientation: float = 1.0,
                      unoriented: bool = False) -> float:
    """Blade equality in reference coordinates through Plücker coordinates (+2 when the dimensions differ)."""
    if actual.subspace_dimensions != expected.subspace_dimensions:
        return 2.0
    actual_p = plucker_coordinates(c.columns_to_witt(basis_matrix(actual)), float(actual.weight)) * orientation
    expected_p = plucker_coordinates(basis_matrix(expected), float(expected.weight))
    if unoriented:
        return (min(float(np.linalg.norm(actual_p - expected_p)), float(np.linalg.norm(actual_p + expected_p)))
                / max(1.0, float(np.linalg.norm(expected_p))))
    return relative_deviation(actual_p, expected_p)


def raw_subspace_bit_mismatches(actual, expected) -> float:
    return ((0.0 if actual.subspace_dimensions == expected.subspace_dimensions else 1.0)
            + (0.0 if float(actual.weight) == float(expected.weight) else 1.0)
            + bit_mismatches(basis_matrix(actual), basis_matrix(expected)))


def eigenspace_mismatch(expected: dict, actual: dict, c: CoordinateFrame) -> float:
    """Greedy pairing of eigenvalues within 1e-6·max(1, |λ|); paired subspaces compared up to sign."""
    err = 0.0
    entries = list(actual.items())
    used = [False] * len(entries)
    for lam, expected_subspace in expected.items():
        tolerance = 1e-6 * max(1.0, abs(complex(lam)))
        index = -1
        for j, (key, _) in enumerate(entries):
            if not used[j] and abs(complex(key) - complex(lam)) <= tolerance:
                index = j
                break
        if index < 0:
            err += 1.0
            continue
        used[index] = True
        err += subspace_mismatch(entries[index][1], expected_subspace, c, unoriented=True)
    err += sum(1.0 for u in used if not u)
    return err


def has_eigenvalue_on_negative_axis(op, tolerance: float = 1e-8) -> bool:
    for lam in np.linalg.eigvals(np.asarray(op, dtype=float)):
        scale = max(1.0, abs(lam))
        if lam.real < 0.0 and abs(lam.imag) <= tolerance * scale:
            return True
    return False


def fit_residual(m, a, target) -> float:
    return float(np.linalg.norm(np.asarray(m) @ np.asarray(a) - np.asarray(target)))


def euclidean_orthonormal_basis(frame) -> np.ndarray:
    frame = np.asarray(frame, dtype=float)
    u, _, _ = np.linalg.svd(frame, full_matrices=True)
    return u[:, :frame.shape[1]]


def try_reference(compute: Callable[[], np.ndarray]) -> Optional[np.ndarray]:
    try:
        return np.asarray(compute(), dtype=float)
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - a throwing reference is recorded as None
        return None


# ---------------------------------------------------------------------------------------------------------------------
# Compensated (double-double) kernels
# ---------------------------------------------------------------------------------------------------------------------


def _fma(a: float, b: float, c: float) -> float:
    return math.fma(a, b, c) if hasattr(math, "fma") else float(
        (np.longdouble(a) * np.longdouble(b) + np.longdouble(c)))


def _two_prod_error(a: float, b: float, p: float) -> float:
    """The exact error a·b − p of a rounded product, by Dekker's splitting (no FMA needed)."""
    if hasattr(math, "fma"):
        return math.fma(a, b, -p)
    split = 134217729.0
    t = split * a
    ah = t - (t - a)
    al = a - ah
    t = split * b
    bh = t - (t - b)
    bl = b - bh
    return ((ah * bh - p) + ah * bl + al * bh) + al * bl


def accumulate_two_sum(hi: float, lo: float, term: float, term_error: float) -> tuple[float, float]:
    s = hi + term
    z = s - hi
    lo += (hi - (s - z)) + (term - z) + term_error
    return s, lo


def compensated_bilinear(metric, u, v) -> tuple[float, float]:
    """uᵀ·M·v in double-double: (Hi, Lo) with Hi = fl(Hi + Lo)."""
    m = np.asarray(metric, dtype=float)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    n = u.shape[0]
    hi = lo = 0.0
    for i in range(n):
        ui = float(u[i])
        if ui == 0.0:
            continue
        for j in range(n):
            mij = float(m[i, j])
            if mij == 0.0:
                continue
            vj = float(v[j])
            p = mij * vj
            p_error = _two_prod_error(mij, vj, p)
            t = ui * p
            t_error = _two_prod_error(ui, p, t) + ui * p_error
            hi, lo = accumulate_two_sum(hi, lo, t, t_error)
    value = hi + lo
    return value, lo - (value - hi)


def compensated_gram(metric, basis) -> np.ndarray:
    b = np.asarray(basis, dtype=float)
    k = b.shape[1]
    g = np.zeros((k, k))
    for j in range(k):
        for i in range(j + 1):
            value = compensated_bilinear(metric, b[:, i], b[:, j])[0]
            g[i, j] = value
            g[j, i] = value
    return g


def compensated_product(metric, columns) -> np.ndarray:
    m = np.asarray(metric, dtype=float)
    x = np.asarray(columns, dtype=float)
    n = m.shape[0]
    k = x.shape[1]
    out = np.zeros((n, k))
    for col in range(k):
        for i in range(n):
            hi = lo = 0.0
            for j in range(n):
                mij = float(m[i, j])
                if mij == 0.0:
                    continue
                xj = float(x[j, col])
                p = mij * xj
                hi, lo = accumulate_two_sum(hi, lo, p, _two_prod_error(mij, xj, p))
            out[i, col] = hi + lo
    return out


def double_double_sum(*terms: tuple[float, float]) -> float:
    hi = lo = 0.0
    for t_hi, t_lo in terms:
        hi, lo = accumulate_two_sum(hi, lo, t_hi, t_lo)
    return hi + lo


# ---------------------------------------------------------------------------------------------------------------------
# Random inputs and reference maps
# ---------------------------------------------------------------------------------------------------------------------


def random_skew(random: CsRandom, n: int, frobenius_norm: float) -> np.ndarray:
    c = np.zeros((n, n))
    for j in range(1, n):
        for i in range(j):
            x = 2.0 * random.next_double() - 1.0
            c[i, j] = x
            c[j, i] = -x
    norm = float(np.linalg.norm(c))
    if norm > 0.0:
        c = c * (frobenius_norm / norm)
    return c


def random_dense(random: CsRandom, rows: int, columns: int) -> np.ndarray:
    a = np.zeros((rows, columns))
    for j in range(columns):
        for i in range(rows):
            a[i, j] = 2.0 * random.next_double() - 1.0
    return a


def random_wide_range_array(random: CsRandom, n: int) -> np.ndarray:
    values = np.zeros(n)
    for i in range(n):
        sign = -1.0 if random.next(2) == 0 else 1.0
        values[i] = sign * (0.5 + random.next_double()) * 10.0 ** (16.0 * random.next_double() - 8.0)
    return values


def reference_exp(a) -> np.ndarray:
    """exp(A) by scaling and squaring a Taylor series (C# ``ReferenceExp``)."""
    a = np.asarray(a, dtype=float)
    n = a.shape[0]
    norm = float(np.max(np.sum(np.abs(a), axis=0))) if n else 0.0  # L1 norm (max column sum)
    squarings = int(math.ceil(math.log2(norm / 0.5))) if norm > 0.5 else 0
    scaled = a / 2.0 ** squarings
    result = np.eye(n)
    term = np.eye(n)
    for k in range(1, 41):
        term = term @ scaled / k
        result = result + term
        if np.linalg.norm(term) <= 1e-18 * np.linalg.norm(result):
            break
    for _ in range(squarings):
        result = result @ result
    return result


def safe_call(fn: Callable, *args, default=None):
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001
        return default


def combinations(n: int, k: int):
    return itertools.combinations(range(n), k)


# ---------------------------------------------------------------------------------------------------------------------
# Guarded, named checks (the CallerArgumentExpression-based helpers of the Witt cross-representation evaluators)
# ---------------------------------------------------------------------------------------------------------------------


def attempt(fn: Callable) -> tuple[bool, object]:
    """Runs ``fn`` and reports whether it threw (C# ``Attempt``)."""
    try:
        return False, fn()
    except Exception:  # noqa: BLE001
        return True, None


def threw(fn: Callable) -> bool:
    return attempt(fn)[0]


def mismatch(same: bool) -> float:
    return 0.0 if same else 1.0


def sign_code(value) -> int:
    v = float(value)
    return 0 if v == 0.0 else (1 if v > 0.0 else -1)


class CheckRecorder:
    """Worst value of each named check for the representation currently being evaluated.

    C# keys the checks by the source text of the reference-side lambda (``CallerArgumentExpression``); Python has no
    counterpart, so every check takes an explicit label. A comparison that throws or returns NaN scores 10 for that
    check only (``Guard``); an exception that escapes every check scores 10 for the representation (``RunRepresentation``).
    """

    def __init__(self) -> None:
        self.worst: Optional[dict[str, float]] = None
        self._trial_sum = 0.0

    # -- recording -------------------------------------------------------------------------------------------------

    def record(self, check: str, value: float) -> float:
        if self.worst is not None:
            self.worst[check] = max(self.worst.get(check, 0.0), value)
            self._trial_sum += value
        return value

    def guard(self, check: str, comparison: Callable[[], float]) -> float:
        try:
            value = float(comparison())
            if math.isnan(value):
                value = 10.0
        except Exception:  # noqa: BLE001
            value = 10.0
        return self.record(check, value)

    def run_representation(self, errors: Callable, inputs, worst: dict[str, float],
                           direct_tolerance: Optional[float] = None) -> float:
        """With ``direct_tolerance`` (bivector and similitude evaluators), error terms that no named check recorded
        are reported together as "(direct comparisons)" when they exceed it."""
        self.worst = worst
        self._trial_sum = 0.0
        try:
            total = float(errors(inputs))
            if direct_tolerance is not None and total - self._trial_sum > direct_tolerance:
                self.record("(direct comparisons)", total - self._trial_sum)
            return total
        except Exception as e:  # noqa: BLE001
            return self.record(f"(unguarded {type(e).__name__})", 10.0)
        finally:
            self.worst = None

    def _pair(self, check: str, ref: Callable, other: Callable, compare: Callable) -> float:
        def comparison():
            ref_threw, expected = attempt(ref)
            other_threw, actual = attempt(other)
            if ref_threw or other_threw:
                return 0.0 if ref_threw == other_threw else 1.0
            return compare(expected, actual)
        return self.guard(check, comparison)

    # -- check kinds -----------------------------------------------------------------------------------------------

    def same(self, check: str, condition: Callable[[], bool]) -> float:
        """C# ``Mismatch(bool)`` with a recorded label; a condition that throws scores 10."""
        return self.guard(check, lambda: mismatch(bool(condition())))

    def throw_agreement(self, check: str, ref: Callable, other: Callable) -> float:
        return self.guard(check, lambda: 0.0 if threw(ref) == threw(other) else 1.0)

    def decision(self, check: str, ref: Callable, other: Callable) -> float:
        return self._pair(check, ref, other, lambda e, a: _equal_values(e, a))

    def scalar(self, check: str, ref: Callable, other: Callable) -> float:
        def compare(expected, actual):
            expected, actual = float(expected), float(actual)
            if expected == actual:
                return 0.0
            if math.isnan(expected) or math.isnan(actual):
                return 1.0
            return abs(actual - expected) / max(1.0, abs(expected))
        return self._pair(check, ref, other, compare)

    def array(self, check: str, ref: Callable, other: Callable, exact: bool = False) -> float:
        def compare(expected, actual):
            expected = np.asarray(expected, dtype=float).ravel()
            actual = np.asarray(actual, dtype=float).ravel()
            if expected.size != actual.size:
                return 1.0 + max(expected.size, actual.size)
            if exact:
                return float(np.count_nonzero(expected != actual))
            scale = max(1.0, float(np.max(np.abs(expected)))) if expected.size else 1.0
            return float(np.sum(np.abs(actual - expected))) / scale
        return self._pair(check, ref, other, compare)

    def bits(self, check: str, ref: Callable, other: Callable) -> float:
        return self._pair(check, ref, other, lambda e, a: bit_mismatches(a, e))

    def dictionary_bits(self, check: str, ref: Callable, other: Callable) -> float:
        def compare(expected, actual):
            return float(sum(1 for key in set(expected) | set(actual)
                             if expected.get(key, 0.0) != actual.get(key, 0.0)))
        return self._pair(check, ref, other, compare)

    def subspace(self, check: str, ref: Callable, other: Callable, c: CoordinateFrame,
                 orientation: float = 1.0, unoriented: bool = False) -> float:
        return self._pair(check, ref, other, lambda e, a: subspace_mismatch(a, e, c, orientation, unoriented))

    def raw_subspace(self, check: str, ref: Callable, other: Callable) -> float:
        return self._pair(check, ref, other, lambda e, a: raw_subspace_bit_mismatches(a, e))

    def vector(self, check: str, ref: Callable, other: Callable, c: CoordinateFrame,
               orientation: float = 1.0, signless: bool = False) -> float:
        def compare(expected, actual):
            transported = c.to_witt(actual) * orientation
            if signless:
                return min(relative_deviation(transported, expected), relative_deviation(-transported, expected))
            return relative_deviation(transported, expected)
        return self._pair(check, ref, other, compare)

    def matrix(self, check: str, ref: Callable, other: Callable, c: CoordinateFrame, congruence: bool) -> float:
        def compare(expected, actual):
            transported = c.operator_to_witt(actual) if congruence else c.columns_to_witt(actual)
            return relative_deviation(transported, expected)
        return self._pair(check, ref, other, compare)

    def plain(self, check: str, ref: Callable, other: Callable) -> float:
        """Frame-invariant vectors and matrices (C# ``PlainVectorError`` / ``PlainMatrixError``)."""
        return self._pair(check, ref, other, lambda e, a: relative_deviation(a, e))


def _equal_values(expected, actual) -> float:
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
        e, a = np.asarray(expected), np.asarray(actual)
        return 0.0 if e.shape == a.shape and bool(np.all(e == a)) else 1.0
    return 0.0 if expected == actual else 1.0


def print_flagged_checks(out: Callable[[str], None], worst: dict[str, dict[str, float]], tolerance: float) -> None:
    """For each representation, the checks whose worst value exceeds the display tolerance (at most 8)."""
    for name, checks in worst.items():
        flagged = sorted(((v, k) for k, v in checks.items() if v > tolerance or math.isnan(v)), reverse=True)[:8]
        if not flagged:
            continue
        out(f"  {name} checks above display tolerance (worst over all trials):")
        for value, check in flagged:
            out(f"    {value:12.5E}  {check}")
        out("")
