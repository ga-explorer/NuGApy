"""Shared accuracy harness for the oracle evaluators (port of ``AccuracyHarness.cs``).

Every representation (Witt, Sylvester, Canonical, and Euclidean for the Euclidean metric) is a contestant scored
against an independent ground truth, the oracle, which evaluates the defining formula of each operation in double-double
arithmetic (:mod:`nuga.validations.dd`). Coordinate changes between frames are applied in double-double with the exact
Hadamard entries ±1/√2, so a transport adds no measurable error either.

For each trial and operation the harness records, per contestant, the algorithmic error (against the truth for the
input the contestant actually received), the end-to-end error (against the truth for the exact problem), the transport
floor, the condition number κ (estimated by perturbing the input in the oracle) and the κ-normalised error
alg/(κ·eps), about 1 for a backward-stable algorithm. See :mod:`nuga.validations.evaluator_base`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import combinations
from typing import Any, Callable, Generic, Optional, Sequence, TypeVar

import numpy as np

from .dd import (
    DDMatrix, ONE, ZERO, abs_double, abs_squared, conj, ctx, dd, describe, from_complex, hi, im, is_finite, re,
)

# ---------------------------------------------------------------------------------------------------------------------
# Complex double-double kernels used by the eigen oracle
# ---------------------------------------------------------------------------------------------------------------------


def _czeros(n: int, m: int) -> np.ndarray:
    out = np.empty((n, m), dtype=object)
    out.fill(ctx.mpc(0))
    return out


class ComplexDDAlgebra:
    """Products, powers, rank/nullspace and trace of inverse on complex double-double matrices (object arrays)."""

    @staticmethod
    def shifted(a: DDMatrix, shift) -> np.ndarray:
        n = a.rows
        out = np.empty((n, n), dtype=object)
        for i in range(n):
            for j in range(n):
                out[i, j] = ctx.mpc(a[i, j]) - shift if i == j else ctx.mpc(a[i, j])
        return out

    @staticmethod
    def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a.dot(b)

    @staticmethod
    def power(a: np.ndarray, m: int) -> np.ndarray:
        result = a
        for _ in range(1, m):
            result = result.dot(a)
        return result

    @staticmethod
    def _frobenius(a: np.ndarray) -> float:
        s = ZERO
        for z in a.ravel():
            s += abs_squared(z)
        return float(ctx.sqrt(s))

    @staticmethod
    def rank_and_nullspace(matrix: np.ndarray):
        """Rank and nullspace by complete-pivot Gaussian elimination. Pivots above 1e-20·‖A‖_F are kept; a pivot
        between 1e-26 and 1e-12 of ‖A‖_F marks the decision as ambiguous."""
        keep, ambiguous_low, ambiguous_high = 1e-20, 1e-26, 1e-12
        n, m = matrix.shape
        a = matrix.copy()
        columns = list(range(m))
        scale = ComplexDDAlgebra._frobenius(a)
        rank = 0
        ambiguous = False

        if scale > 0.0:
            for k in range(min(n, m)):
                pi, pj, best = k, k, -1.0
                for i in range(k, n):
                    for j in range(k, m):
                        v = float(abs_squared(a[i, j]))
                        if v > best:
                            pi, pj, best = i, j, v
                relative = math.sqrt(max(best, 0.0)) / scale
                if ambiguous_low < relative < ambiguous_high:
                    ambiguous = True
                if not (relative > keep):
                    break
                if pi != k:
                    a[[k, pi], :] = a[[pi, k], :]
                if pj != k:
                    a[:, [k, pj]] = a[:, [pj, k]]
                    columns[k], columns[pj] = columns[pj], columns[k]
                for i in range(k + 1, n):
                    f = a[i, k] / a[k, k]
                    if f == 0:
                        continue
                    for j in range(k, m):
                        a[i, j] -= f * a[k, j]
                rank += 1

        nullspace = []
        for f in range(rank, m):
            x = [ctx.mpc(0)] * m
            x[f] = ctx.mpc(1)
            for i in range(rank - 1, -1, -1):
                s = a[i, f]
                for j in range(i + 1, rank):
                    s += a[i, j] * x[j]
                x[i] = -(s / a[i, i])
            v = [None] * m
            for j in range(m):
                v[columns[j]] = x[j]
            nullspace.append(v)
        return rank, nullspace, ambiguous

    @staticmethod
    def trace_of_inverse(matrix: np.ndarray):
        """tr(A⁻¹) by LU with partial pivoting; (True, 0) when a pivot is exactly zero."""
        n = matrix.shape[0]
        a = matrix.copy()
        perm = list(range(n))
        for k in range(n):
            p = k
            best = float(abs_squared(a[k, k]))
            for i in range(k + 1, n):
                v = float(abs_squared(a[i, k]))
                if v > best:
                    best, p = v, i
            if a[p, k] == 0:
                return True, ctx.mpc(0)
            if p != k:
                a[[k, p], :] = a[[p, k], :]
                perm[k], perm[p] = perm[p], perm[k]
            for i in range(k + 1, n):
                l = a[i, k] / a[k, k]
                a[i, k] = l
                for j in range(k + 1, n):
                    a[i, j] -= l * a[k, j]

        trace = ctx.mpc(0)
        y = [ctx.mpc(0)] * n
        for c in range(n):
            for i in range(n):
                s = ctx.mpc(1) if perm[i] == c else ctx.mpc(0)
                for j in range(i):
                    s -= a[i, j] * y[j]
                y[i] = s
            for i in range(n - 1, -1, -1):
                s = y[i]
                for j in range(i + 1, n):
                    s -= a[i, j] * y[j]
                y[i] = s / a[i, i]
            trace += y[c]
        return False, trace


# ---------------------------------------------------------------------------------------------------------------------
# Eigen oracle
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class EigenTruth:
    """One eigenvalue with multiplicities and real bases of its standard and generalised eigenspaces."""

    lam: Any
    is_real: bool
    algebraic: int
    geometric: int
    standard: DDMatrix
    generalized: DDMatrix
    ambiguous: bool


class EigenOracle:
    """Eigenvalues seeded by LAPACK (independent of the library under test), clustered and refined in double-double.

    A cluster at exactly ±1 is snapped and verified by rank; other eigenvalues are refined by Newton's method on
    det(A − zI) with p'/p = −tr((A − zI)⁻¹); multiplicities and eigenspaces come from complete-pivot rank and
    nullspace computations in double-double."""

    CLUSTER_TOLERANCE = 1e-5
    REAL_TOLERANCE = 1e-6

    @staticmethod
    def analyze(a: DDMatrix) -> list[EigenTruth]:
        n = a.rows
        result: list[EigenTruth] = []
        if n == 0:
            return result

        seeds = np.linalg.eigvals(a.to_real())
        clusters: list[list[complex]] = []
        for z in sorted((complex(s) for s in seeds), key=lambda z: (z.real, z.imag)):
            found = None
            for c in clusters:
                if abs(_mean(c) - z) <= EigenOracle.CLUSTER_TOLERANCE * max(1.0, abs(z)):
                    found = c
                    break
            if found is None:
                clusters.append([z])
            else:
                found.append(z)

        for cluster in clusters:
            c = _mean(cluster)
            m = len(cluster)
            scale = max(1.0, abs(c))
            if c.imag < -EigenOracle.REAL_TOLERANCE * scale:
                continue

            is_real = abs(c.imag) <= EigenOracle.REAL_TOLERANCE * scale
            ambiguous = False
            if is_real:
                snapped = False
                lam = ctx.mpc(c.real)
                for candidate in (1.0, -1.0):
                    if abs(c.real - candidate) > EigenOracle.REAL_TOLERANCE:
                        continue
                    rank, _, _ = ComplexDDAlgebra.rank_and_nullspace(
                        ComplexDDAlgebra.power(ComplexDDAlgebra.shifted(a, ctx.mpc(candidate)), m))
                    if n - rank >= 1:
                        lam = ctx.mpc(candidate)
                        snapped = True
                if not snapped:
                    lam = EigenOracle.refine(a, ctx.mpc(c.real), m, real=True)
                    ambiguous = m > 1
            else:
                lam = EigenOracle.refine(a, from_complex(c), m, real=False)
                ambiguous = m > 1
                if not (float(lam.imag) > 0.0):
                    ambiguous = True
                    lam = ctx.mpc(lam.real, abs(lam.imag))

            shifted = ComplexDDAlgebra.shifted(a, lam)
            rank1, null1, amb1 = ComplexDDAlgebra.rank_and_nullspace(shifted)
            rank_m, null_m, amb_m = ComplexDDAlgebra.rank_and_nullspace(ComplexDDAlgebra.power(shifted, m))
            geometric = n - rank1
            algebraic = n - rank_m
            if algebraic != m or geometric < 1:
                ambiguous = True

            standard = EigenOracle._real_basis(null1, is_real, n)
            generalized = EigenOracle._real_basis(null_m, is_real, n)
            if (standard.columns != (geometric if is_real else 2 * geometric)
                    or generalized.columns != (algebraic if is_real else 2 * algebraic)):
                ambiguous = True

            result.append(EigenTruth(lam, is_real, algebraic, geometric, standard, generalized,
                                     ambiguous or amb1 or amb_m))
        return result

    @staticmethod
    def refine(a: DDMatrix, z0, multiplicity: int, real: bool):
        z = z0
        for _ in range(60):
            singular, trace = ComplexDDAlgebra.trace_of_inverse(ComplexDDAlgebra.shifted(a, z))
            if singular or trace == 0:
                break
            step = ctx.mpc(multiplicity, 0) / trace
            if real:
                step = ctx.mpc(step.real, 0)
            z = z + step
            if not is_finite(z.real) or not is_finite(z.imag):
                return z0
            if abs_double(step) <= 1e-31 * max(1.0, abs_double(z)):
                break
        return z

    @staticmethod
    def _real_basis(vectors, is_real: bool, n: int) -> DDMatrix:
        cols = []
        for v in vectors:
            cols.append([x.real for x in v])
            if not is_real:
                cols.append([x.imag for x in v])
        if not cols:
            return DDMatrix(n, 0)
        arr = np.empty((n, len(cols)), dtype=object)
        for j, c in enumerate(cols):
            for i in range(n):
                arr[i, j] = c[i]
        return DDMatrix(arr).orthonormalize()


def _mean(values: list[complex]) -> complex:
    return sum(values, 0j) / len(values)


# ---------------------------------------------------------------------------------------------------------------------
# Oracle values and their comparators
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Score:
    error: float
    structural: Optional[str] = None
    ambiguous: bool = False


class OracleKernels:
    @staticmethod
    def subsets(n: int, k: int) -> list[int]:
        return [mask for mask in range(1 << n) if bin(mask).count("1") == k]

    @staticmethod
    def mask_indices(mask: int) -> list[int]:
        out, i = [], 0
        while mask:
            if mask & 1:
                out.append(i)
            mask >>= 1
            i += 1
        return out

    @staticmethod
    def minor(a: DDMatrix, rows: Sequence[int], columns: Sequence[int]):
        k = len(rows)
        if k == 0:
            return ONE
        sub = DDMatrix(a.a[np.ix_(list(rows), list(columns))].copy())
        return sub.determinant()

    @staticmethod
    def plucker_coordinates(basis: DDMatrix, weight) -> list:
        n, k = basis.rows, basis.columns
        cols = list(range(k))
        return [weight * OracleKernels.minor(basis, OracleKernels.mask_indices(m), cols)
                for m in OracleKernels.subsets(n, k)]

    @staticmethod
    def compound(t: DDMatrix, k: int) -> DDMatrix:
        subsets = [OracleKernels.mask_indices(m) for m in OracleKernels.subsets(t.rows, k)]
        out = DDMatrix(len(subsets), len(subsets))
        for j, sj in enumerate(subsets):
            for i, si in enumerate(subsets):
                out.a[i, j] = OracleKernels.minor(t, si, sj)
        return out


class OracleValue:
    """A value produced by the oracle (truth) or converted from a contestant's output (actual)."""

    domain_ambiguous: bool = False

    def compare(self, actual: "OracleValue") -> Score:
        raise NotImplementedError

    def distance(self, perturbed_truth: "OracleValue") -> float:
        return self.compare(perturbed_truth).error

    def describe(self) -> str:
        return type(self).__name__

    def with_domain_ambiguous(self, value: bool = True) -> "OracleValue":
        self.domain_ambiguous = value
        return self


def _type_mismatch(actual: OracleValue) -> Score:
    return Score(math.inf, f"unexpected output type {type(actual).__name__}")


class UndefinedValue(OracleValue):
    def __init__(self, reason: str, ambiguous: bool = False):
        self.reason = reason
        self.ambiguous = ambiguous

    def compare(self, actual):
        return Score(math.inf, "returned where the oracle has no result")

    def distance(self, perturbed_truth):
        return math.nan

    def describe(self):
        return f"undefined ({self.reason}){', near the domain boundary' if self.ambiguous else ''}"


class MatrixValue(OracleValue):
    """A matrix or n×1 vector compared normwise: ‖A − T‖_F/‖T‖_F, or ‖A − T‖_F/natural_scale."""

    def __init__(self, matrix: DDMatrix, natural_scale: float = math.nan):
        self.matrix = matrix
        self.natural_scale = natural_scale

    def compare(self, actual):
        if not isinstance(actual, MatrixValue):
            return _type_mismatch(actual)
        a = actual.matrix
        if a.rows != self.matrix.rows or a.columns != self.matrix.columns:
            return Score(math.inf, f"shape {a.rows}×{a.columns}, expected {self.matrix.rows}×{self.matrix.columns}")
        if not a.is_finite():
            return Score(math.inf, "non-finite result")
        if math.isnan(self.natural_scale) or not (self.natural_scale > 0.0):
            return Score(DDMatrix.relative_distance(a, self.matrix))
        return Score((a - self.matrix).norm / self.natural_scale)

    def describe(self):
        return f"matrix {self.matrix}"


class ScalarValue(OracleValue):
    def __init__(self, value, natural_scale: float = math.nan):
        self.value = dd(value) if not hasattr(value, "context") else value
        self.natural_scale = natural_scale

    def compare(self, actual):
        if not isinstance(actual, ScalarValue):
            return _type_mismatch(actual)
        if not is_finite(actual.value):
            return Score(math.inf, "non-finite result") if is_finite(self.value) else Score(0.0)
        difference = float(abs(actual.value - self.value))
        scale = (abs(float(self.value)) if math.isnan(self.natural_scale) or not (self.natural_scale > 0.0)
                 else self.natural_scale)
        return Score(difference / scale if scale > 0.0 else difference)

    def describe(self):
        return f"scalar {describe(self.value)}"


class TextValue(OracleValue):
    def __init__(self, text: str):
        self.text = text

    def compare(self, actual):
        return Score(0.0) if isinstance(actual, TextValue) and actual.text == self.text else Score(1.0, "different text")

    def describe(self):
        t = self.text if len(self.text) <= 60 else self.text[:60] + "…"
        return f'text "{t}"'


class ResidualValue(OracleValue):
    """A truth scored by a residual of the actual result against the problem; ``kappa`` normalises it."""

    def __init__(self, residual: Callable[[OracleValue], Score], description: str, kappa: float = 1.0):
        self.residual = residual
        self.description = description
        self.kappa = kappa if math.isfinite(kappa) and kappa > 1.0 else 1.0

    def compare(self, actual):
        return self.residual(actual)

    def distance(self, perturbed_truth):
        return math.nan

    def describe(self):
        return f"{self.description} (κ = {self.kappa:.3g})" if self.kappa > 1.0 else self.description


class BladeValue(OracleValue):
    """A blade compared through its Plücker coordinates w·det(B[rows, :]); ``unoriented`` compares up to sign."""

    def __init__(self, dimensions: int, grade: int, plucker: list, unoriented: bool = False):
        self.dimensions = dimensions
        self.grade = grade
        self.plucker = plucker
        self.unoriented = unoriented

    @staticmethod
    def from_basis(basis: DDMatrix, weight, unoriented: bool = False) -> "BladeValue":
        return BladeValue(basis.rows, basis.columns, OracleKernels.plucker_coordinates(basis, dd(weight)), unoriented)

    def compare(self, actual):
        if not isinstance(actual, BladeValue):
            return _type_mismatch(actual)
        if actual.grade != self.grade:
            return Score(math.inf, f"grade {actual.grade}, expected {self.grade}")
        truth_norm = 0.0
        plus = ZERO
        minus = ZERO
        for t, a in zip(self.plucker, actual.plucker):
            truth_norm += float(t) * float(t)
            d1 = a - t
            d2 = a + t
            plus += d1 * d1
            minus += d2 * d2
        difference = math.sqrt(min(float(plus), float(minus)) if self.unoriented else float(plus))
        if not math.isfinite(difference):
            return Score(math.inf, "non-finite blade")
        truth_norm = math.sqrt(truth_norm)
        return Score(difference / truth_norm if truth_norm > 0.0 else difference)

    def describe(self):
        return f"blade of grade {self.grade}"


class BladeListValue(OracleValue):
    def __init__(self, items: list[BladeValue]):
        self.items = items

    def compare(self, actual):
        if not isinstance(actual, BladeListValue):
            return _type_mismatch(actual)
        if len(actual.items) != len(self.items):
            return Score(math.inf, f"{len(actual.items)} blades, expected {len(self.items)}")
        used = [False] * len(self.items)
        error = 0.0
        for blade in actual.items:
            best, best_error = -1, math.inf
            for t, item in enumerate(self.items):
                if used[t]:
                    continue
                e = item.compare(blade).error
                if e < best_error:
                    best, best_error = t, e
            if best < 0 or not math.isfinite(best_error):
                return Score(math.inf, "a blade has no counterpart")
            used[best] = True
            error = max(error, best_error)
        return Score(error)


class SimilitudeValue(OracleValue):
    """A similitude by its normals and scale; normals are compared as stored vectors."""

    def __init__(self, normals: DDMatrix, scale):
        self.normals = normals
        self.scale = dd(scale) if not hasattr(scale, "context") else scale

    def compare(self, actual):
        if not isinstance(actual, SimilitudeValue):
            return _type_mismatch(actual)
        if actual.normals.columns != self.normals.columns or actual.normals.rows != self.normals.rows:
            return Score(math.inf, f"{actual.normals.columns} reflections, expected {self.normals.columns}")
        scale_error = (abs(float(actual.scale)) if self.scale == 0
                       else float(abs((actual.scale - self.scale) / self.scale)))
        normals_error = 0.0 if self.normals.columns == 0 else DDMatrix.relative_distance(actual.normals, self.normals)
        return Score(max(scale_error, normals_error))

    def describe(self):
        return f"similitude k={self.normals.columns} s={describe(self.scale)}"


class SpanValue(OracleValue):
    """A subspace compared by its span."""

    def __init__(self, basis: DDMatrix, is_zero_blade: bool):
        self.basis = basis.orthonormalize()
        self.is_zero_blade = is_zero_blade

    def compare(self, actual):
        if not isinstance(actual, SpanValue):
            return _type_mismatch(actual)
        if actual.is_zero_blade != self.is_zero_blade:
            return Score(math.inf, "expected the zero blade" if self.is_zero_blade else "unexpected zero blade")
        if self.is_zero_blade:
            return Score(0.0)
        if actual.basis.columns != self.basis.columns:
            return Score(math.inf, f"grade {actual.basis.columns}, expected {self.basis.columns}")
        return Score(DDMatrix.span_distance(actual.basis, self.basis))

    def describe(self):
        return "zero blade" if self.is_zero_blade else f"span of grade {self.basis.columns}"


class SpanListValue(OracleValue):
    def __init__(self, items: list[SpanValue]):
        self.items = items

    def compare(self, actual):
        if not isinstance(actual, SpanListValue):
            return _type_mismatch(actual)
        if len(actual.items) != len(self.items):
            return Score(math.inf, f"{len(actual.items)} items, expected {len(self.items)}")
        error = 0.0
        for i, item in enumerate(self.items):
            s = item.compare(actual.items[i])
            if s.structural is not None:
                return replace(s, structural=f"item {i}: {s.structural}")
            error = max(error, s.error)
        return Score(error)


class DecisionValue(OracleValue):
    """A decision with its decisive quantity and threshold."""

    def __init__(self, value: bool, quantity: float, threshold: float, ambiguous: bool = False):
        self.value = bool(value)
        self.quantity = float(quantity)
        self.threshold = float(threshold)
        self.ambiguous = ambiguous

    @staticmethod
    def actual(value: bool) -> "DecisionValue":
        return DecisionValue(value, math.nan, math.nan)

    def compare(self, actual):
        if not isinstance(actual, DecisionValue):
            return _type_mismatch(actual)
        return Score(0.0) if actual.value == self.value else Score(1.0, f"decided {actual.value}, oracle {self.value}")

    def distance(self, perturbed_truth):
        if (not isinstance(perturbed_truth, DecisionValue) or not math.isfinite(self.quantity)
                or not math.isfinite(perturbed_truth.quantity)):
            return math.nan
        return abs(perturbed_truth.quantity - self.quantity) / max(abs(self.quantity), abs(self.threshold), 1e-300)

    def describe(self):
        return (f"{self.value} (quantity {self.quantity:.6g} vs threshold {self.threshold:.6g}"
                f"{', ambiguous' if self.ambiguous else ''})")


class StorageValue(OracleValue):
    """Index-defined data compared bit for bit; the error is the number of mismatching entries."""

    def __init__(self, data):
        self.data = np.asarray(data, dtype=float).ravel()

    def compare(self, actual):
        if not isinstance(actual, StorageValue):
            return _type_mismatch(actual)
        if actual.data.size != self.data.size:
            return Score(math.inf, f"{actual.data.size} entries, expected {self.data.size}")
        mismatches = int(np.count_nonzero(actual.data.view(np.int64) != self.data.view(np.int64)))
        return Score(float(mismatches))

    def distance(self, perturbed_truth):
        return math.nan


@dataclass
class EigenEntry:
    lam: Any
    basis: DDMatrix
    ambiguous: bool


class EigenSetValue(OracleValue):
    MATCH_TOLERANCE = 1e-6

    def __init__(self, entries: list[EigenEntry]):
        self.entries = entries

    @staticmethod
    def eigenvalue_distance(actual, truth) -> float:
        d1 = abs_double(actual - truth)
        d2 = abs_double(actual - conj(truth))
        return min(d1, d2) / max(1.0, abs_double(truth))

    def match(self, lam):
        best, distance = -1, math.inf
        for t, e in enumerate(self.entries):
            d = EigenSetValue.eigenvalue_distance(lam, e.lam)
            if d < distance:
                distance, best = d, t
        return (best if distance <= EigenSetValue.MATCH_TOLERANCE else -1), distance

    def compare(self, actual):
        if not isinstance(actual, EigenSetValue):
            return _type_mismatch(actual)
        error = 0.0
        hard = soft = None
        matched = [False] * len(self.entries)
        for entry in actual.entries:
            t, d = self.match(entry.lam)
            if t < 0:
                hard = hard or f"spurious eigenvalue {describe(entry.lam)}"
                continue
            matched[t] = True
            error = max(error, d)
            truth = self.entries[t]
            if entry.basis.orthonormalize().columns != truth.basis.columns:
                message = (f"eigenspace of {describe(truth.lam)} has dimension {entry.basis.columns}, "
                           f"expected {truth.basis.columns}")
                if truth.ambiguous:
                    soft = soft or message
                else:
                    hard = hard or message
                continue
            error = max(error, DDMatrix.span_distance(entry.basis, truth.basis))
        for t, e in enumerate(self.entries):
            if matched[t]:
                continue
            message = f"missing eigenvalue {describe(e.lam)}"
            if e.ambiguous:
                soft = soft or message
            else:
                hard = hard or message
        return Score(error, hard or soft, hard is None and soft is not None)


class SubspaceListValue(OracleValue):
    def __init__(self, bases: list[DDMatrix]):
        self.bases = bases

    def compare(self, actual):
        raise NotImplementedError("An actual list is not a truth.")


class InvariantListValue(OracleValue):
    """Truth for a list of invariant subspaces of fixed grade whose split of a multiple eigenspace is a choice."""

    def __init__(self, source: EigenSetValue, spaces: list[DDMatrix], grade: int, expected_count: int,
                 any_ambiguous: bool):
        self.source = source
        self.spaces = spaces
        self.grade = grade
        self.expected_count = expected_count
        self.any_ambiguous = any_ambiguous

    def compare(self, actual):
        if not isinstance(actual, SubspaceListValue):
            return _type_mismatch(actual)
        if len(actual.bases) != self.expected_count:
            return Score(math.inf, f"{len(actual.bases)} subspaces, expected {self.expected_count}", self.any_ambiguous)
        if self.expected_count == 0:
            return Score(0.0)
        error = 0.0
        union = None
        for basis in actual.bases:
            q = basis.orthonormalize()
            if q.columns != self.grade:
                return Score(math.inf, f"element of grade {q.columns}, expected {self.grade}", self.any_ambiguous)
            containment = 1.0 if not self.spaces else min(DDMatrix.containment_residual(s, q) for s in self.spaces)
            error = max(error, containment)
            union = q if union is None else union.append(q)
        truth_union = None
        for s in self.spaces:
            truth_union = s if truth_union is None else truth_union.append(s)
        union_distance = 1.0 if truth_union is None else DDMatrix.span_distance(union, truth_union)
        if math.isinf(union_distance):
            return Score(math.inf, "the union spans a space of the wrong dimension", self.any_ambiguous)
        return Score(max(error, union_distance))

    def distance(self, perturbed_truth):
        return (self.source.compare(perturbed_truth.source).error
                if isinstance(perturbed_truth, InvariantListValue) else math.nan)


class EigenpairListValue(OracleValue):
    def __init__(self, pairs: list[tuple[Any, DDMatrix]]):
        self.pairs = pairs

    def compare(self, actual):
        raise NotImplementedError("An actual list is not a truth.")


class EigenpairTruthValue(OracleValue):
    """Truth for eigenpairs: real entries A·v = λ·v, complex pairs as consecutive (a+ib, vRe), (a−ib, vIm)."""

    def __init__(self, matrix: DDMatrix, source: EigenSetValue, truths: list[EigenTruth]):
        self.matrix = matrix
        self.source = source
        self.truths = truths

    def compare(self, actual):
        if not isinstance(actual, EigenpairListValue):
            return _type_mismatch(actual)
        any_amb = any(t.ambiguous for t in self.truths)
        expected_real = sum(t.geometric for t in self.truths if t.is_real)
        expected_complex = sum(2 * t.geometric for t in self.truths if not t.is_real)
        real_count = sum(1 for mu, _ in actual.pairs if im(mu) == 0)
        complex_count = len(actual.pairs) - real_count
        if real_count != expected_real or complex_count != expected_complex:
            return Score(math.inf, f"{real_count} real and {complex_count} complex entries, expected "
                                   f"{expected_real} and {expected_complex}", any_amb)
        norm_a = float(self.matrix.frobenius_norm())
        error = 0.0
        pairs = actual.pairs
        for i, (mu, v) in enumerate(pairs):
            t, d = self.source.match(mu)
            if t < 0:
                return Score(math.inf, f"eigenvalue {describe(mu)} has no match", any_amb)
            error = max(error, d)
            lam = self.source.entries[t].lam
            if im(mu) == 0:
                r = self.matrix * v - v.scale(re(lam))
                error = max(error, r.norm / ((norm_a + abs_double(lam)) * max(v.norm, 1e-300)))
                continue
            if im(mu) < 0:
                continue
            if (i + 1 >= len(pairs)
                    or EigenSetValue.eigenvalue_distance(pairs[i + 1][0], conj(mu)) > EigenSetValue.MATCH_TOLERANCE):
                return Score(math.inf, f"complex eigenvalue {describe(mu)} is not followed by its conjugate", any_amb)
            x = v
            y = pairs[i + 1][1]
            lm = conj(lam) if im(lam) < 0 else lam
            r1 = self.matrix * x - (x.scale(re(lm)) - y.scale(im(lm)))
            r2 = self.matrix * y - (x.scale(im(lm)) + y.scale(re(lm)))
            scale = (norm_a + abs_double(lm)) * max(math.sqrt(x.norm ** 2 + y.norm ** 2), 1e-300)
            error = max(error, math.sqrt(r1.norm ** 2 + r2.norm ** 2) / scale)
        return Score(error)

    def distance(self, perturbed_truth):
        return (self.source.compare(perturbed_truth.source).error
                if isinstance(perturbed_truth, EigenpairTruthValue) else math.nan)


class LogarithmValue(OracleValue):
    """Truth for a rotor logarithm: the principal logarithm when it exists, otherwise the exponential residual."""

    def __init__(self, rotor: DDMatrix, target: Optional[DDMatrix], to_generator: Optional[DDMatrix]):
        self.rotor = rotor
        self.target = target
        self.to_generator = to_generator

    def compare(self, actual):
        if not isinstance(actual, MatrixValue):
            return _type_mismatch(actual)
        if self.target is not None:
            return Score(DDMatrix.relative_distance(actual.matrix, self.target))
        generator = actual.matrix if self.to_generator is None else actual.matrix * self.to_generator
        return Score(DDMatrix.relative_distance(DDMatrix.exp(generator), self.rotor))

    def distance(self, perturbed_truth):
        if isinstance(perturbed_truth, LogarithmValue) and perturbed_truth.target is not None and self.target is not None:
            return DDMatrix.relative_distance(perturbed_truth.target, self.target)
        return math.nan

    def describe(self):
        return "logarithm (exponential residual)" if self.target is None else f"principal logarithm {self.target}"


# ---------------------------------------------------------------------------------------------------------------------
# Frames, contestants and operation descriptors
# ---------------------------------------------------------------------------------------------------------------------


class OracleFrame:
    """A coordinate frame: its metric and the orthogonal map from its coordinates to the reference (Witt) ones."""

    def __init__(self, name: str, metric: DDMatrix, to_reference: DDMatrix):
        self.name = name
        self.metric = metric
        self.to_reference = to_reference
        self.from_reference = to_reference.transpose()
        self.metric_entry_scale = metric.max_abs()
        self._metric_inverse: Optional[DDMatrix] = None

    @property
    def metric_inverse(self) -> DDMatrix:
        if self._metric_inverse is None:
            self._metric_inverse = self.metric.inverse()
        return self._metric_inverse

    def transport_to(self, target: "OracleFrame") -> DDMatrix:
        if self is target:
            return DDMatrix.identity(self.metric.rows)
        return target.from_reference * self.to_reference


class Contestant:
    def __init__(self, name: str, short_name: str, frame: OracleFrame, space: Any):
        self.name = name
        self.short_name = short_name
        self.frame = frame
        self.space = space


class OperationKind(Enum):
    VALUE = "Value"
    DECISION = "Decision"
    CONSISTENCY = "Consistency"
    CONSENSUS = "Consensus"


@dataclass
class Operation:
    name: str
    group: str
    covers: list[str]
    invoke: Callable[[Contestant, Any], OracleValue]
    oracle: Callable[[Any], Optional[OracleValue]]
    kind: OperationKind = OperationKind.VALUE
    consensus_across_frames: bool = False


class Outcome(Enum):
    ACCURATE = "Accurate"
    AMBIGUOUS = "Ambiguous"
    WRONG_DECISION = "WrongDecision"
    STRUCTURAL = "Structural"
    MISSING_THROW = "MissingThrow"
    UNEXPECTED_THROW = "UnexpectedThrow"
    CORRECT_THROW = "CorrectThrow"
    ORACLE_FAILURE = "OracleFailure"


@dataclass(frozen=True)
class TrialRecord:
    trial: int
    stratum: int
    home: int
    outcome: Outcome
    algorithmic: float
    end_to_end: float
    floor: float
    kappa: float
    normalized: float
    detail: Optional[str]
