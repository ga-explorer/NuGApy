"""Helpers shared by the four oracle evaluators (Spaces, Subspaces, Bivectors, Similitudes).

* :class:`ProblemRecord` stores the inputs of a trial by field kind, so that the conversions between doubles and
  double-double (``ToProblem`` / ``Round``), the transports between frames and the perturbations are written once.
* The configuration list ``get_witt_configurations`` is the one every oracle evaluator uses.
* Invocation helpers turn a contestant's output (NumPy arrays, subspaces, bivectors, similitudes) into oracle values.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Optional

import numpy as np

from ..spaces.witt import WittQuadraticSpace
from .dd import DDMatrix, ONE, ZERO, ctx, dd, inv_sqrt
from .harness import (
    BladeListValue, BladeValue, DecisionValue, MatrixValue, OracleKernels, ScalarValue, Score, StorageValue,
)
from .random import CsRandom

INV_SQRT2_DD = inv_sqrt(dd(2.0))

# Field kinds of a problem record.
COLUMNS = "columns"      # vectors and bases: T·X
MAP = "map"              # linear maps: T·X·Tᵀ
SKEW = "skew"            # skew coefficient matrices: T·X·Tᵀ, rounded skew
PLUCKER = "plucker"      # Plücker coordinates: compound(T)·X
SCALAR = "scalar"        # scalars and weights: unchanged
LOCAL = "local"          # local coordinates: not transported, but rounded and perturbed
FIXED = "fixed"          # index-defined or discrete data: never transported, rounded or perturbed


def get_witt_configurations(min_dim: int, max_dim: int) -> list[tuple[str, WittQuadraticSpace]]:
    """The configuration list of the oracle evaluators (``GetSpaces`` in the C# evaluators)."""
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


def configuration_name_of(space: WittQuadraticSpace, name: str) -> str:
    p, q = space.positive_dimensions, space.negative_dimensions
    return f"Witt({p},{q})" if not name or not name.strip() else f"{name} ({p},{q})"


def exact_hadamard(h: np.ndarray) -> DDMatrix:
    """The Hadamard matrix with its ±1/√2 entries replaced by their double-double values."""
    out = DDMatrix(h.shape[0], h.shape[1])
    for j in range(h.shape[1]):
        for i in range(h.shape[0]):
            v = float(h[i, j])
            a = abs(v)
            if a != 0.0 and a != 1.0 and abs(a - 0.70710678118654752) <= 1e-15:
                out.a[i, j] = -INV_SQRT2_DD if v < 0.0 else INV_SQRT2_DD
            else:
                out.a[i, j] = dd(v)
    return out


def skew_real(m: np.ndarray) -> np.ndarray:
    """Upper triangle mirrored with a negative sign, zero diagonal (C# ``Skew``)."""
    r = np.array(m, dtype=float, copy=True)
    for j in range(r.shape[1]):
        r[j, j] = 0.0
        for i in range(j):
            r[j, i] = -r[i, j]
    return r


# ---------------------------------------------------------------------------------------------------------------------
# Problem records
# ---------------------------------------------------------------------------------------------------------------------


class ProblemRecord:
    """A trial's inputs in one representation (doubles or double-double), with a field-kind table.

    An *input* record holds NumPy arrays (vectors 1-D) and floats; a *problem* record holds :class:`DDMatrix`
    (vectors n×1) and mpf scalars plus ``frame`` and ``tol``. Attribute access is by C#-style snake_case names."""

    def __init__(self, kinds: dict[str, str], values: dict[str, Any], frame=None, tol=None, vector_fields=()):
        object.__setattr__(self, "_kinds", kinds)
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_vector_fields", frozenset(vector_fields))
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "tol", tol)
        object.__setattr__(self, "_cache", {})

    def __getattr__(self, name):
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self._values[name] = value

    def cached(self, key: str, factory: Callable[[], Any]):
        cache = self._cache
        if key not in cache:
            cache[key] = factory()
        return cache[key]

    # -- derived data ---------------------------------------------------------------------------------------------

    @property
    def n(self) -> int:
        return self.frame.metric.rows

    @property
    def m(self) -> DDMatrix:
        return self.frame.metric

    @property
    def mu(self) -> float:
        return self.frame.metric_entry_scale

    # -- conversions ----------------------------------------------------------------------------------------------

    def to_problem(self, frame, tol) -> "ProblemRecord":
        out = {}
        for name, kind in self._kinds.items():
            v = self._values[name]
            if kind == FIXED:
                out[name] = v
            elif kind == SCALAR:
                out[name] = dd(float(v))
            elif kind == PLUCKER:
                out[name] = DDMatrix.from_vector(np.asarray(v, dtype=float))
            else:
                out[name] = DDMatrix.from_real(np.asarray(v, dtype=float))
        return ProblemRecord(self._kinds, out, frame, tol, self._vector_fields)

    def round(self) -> "ProblemRecord":
        out = {}
        for name, kind in self._kinds.items():
            v = self._values[name]
            if kind == FIXED:
                out[name] = v
            elif kind == SCALAR:
                out[name] = float(v)
            elif kind == PLUCKER:
                out[name] = v.to_real_vector()
            elif kind == SKEW:
                out[name] = skew_real(v.to_real())
            elif name in self._vector_fields:
                out[name] = v.to_real_vector()
            else:
                out[name] = v.to_real()
        return ProblemRecord(self._kinds, out, None, None, self._vector_fields)

    def map_problem(self, frame, columns: Callable, linear: Callable, skew: Callable, plucker: Callable,
                    scalar: Callable, local: Optional[Callable] = None) -> "ProblemRecord":
        fns = {COLUMNS: columns, MAP: linear, SKEW: skew, PLUCKER: plucker, SCALAR: scalar,
               LOCAL: local if local is not None else (lambda x: x)}
        out = {}
        for name, kind in self._kinds.items():
            v = self._values[name]
            out[name] = v if kind == FIXED else fns[kind](v)
        return ProblemRecord(self._kinds, out, frame, self.tol, self._vector_fields)

    def transport(self, source, target, plucker_grade: Optional[int] = None) -> "ProblemRecord":
        t = source.transport_to(target)
        tt = t.transpose()
        compound = None
        if PLUCKER in self._kinds.values():
            compound = OracleKernels.compound(t, plucker_grade)
        return self.map_problem(target, lambda x: t * x, lambda x: t * x * tt, lambda x: t * x * tt,
                                (lambda x: compound * x) if compound is not None else (lambda x: x), lambda s: s)

    def perturb(self, random: CsRandom, delta: float) -> "ProblemRecord":
        def factor():
            return ONE + dd(delta * (2.0 * random.next_double() - 1.0))

        def entries(x: DDMatrix) -> DDMatrix:
            return x.map(lambda v: v * factor())

        def skew(c: DDMatrix) -> DDMatrix:
            out = DDMatrix(c.rows, c.columns)
            for j in range(1, c.columns):
                for i in range(j):
                    v = c.a[i, j] * factor()
                    out.a[i, j] = v
                    out.a[j, i] = -v
            return out

        return self.map_problem(self.frame, entries, entries, skew, entries, lambda s: s * factor(), entries)


# ---------------------------------------------------------------------------------------------------------------------
# Double-double kernels
# ---------------------------------------------------------------------------------------------------------------------


def norm_sq(metric: DDMatrix, v: DDMatrix):
    return (v.transpose() * (metric * v))[0, 0]


def dot(u: DDMatrix, v: DDMatrix):
    return (u.transpose() * v)[0, 0]


def outer_product(a: DDMatrix, b: DDMatrix) -> DDMatrix:
    return a * b.transpose() - b * a.transpose()


def reflect(metric: DDMatrix, normal: DDMatrix, x: DDMatrix) -> DDMatrix:
    """R_n·X = X − 2·n·(nᵀ·M·X)/⟨n, n⟩ for every column of X."""
    mn = metric * normal
    factor = dd(2.0) / (normal.transpose() * mn)[0, 0]
    coefficients = (mn.transpose() * x).map(lambda c: c * factor)
    return x - normal * coefficients


def versor(metric: DDMatrix, normals: DDMatrix, x: DDMatrix) -> DDMatrix:
    """R₀·R₁⋯R_{k−1}·X, with the last reflection applied first."""
    result = x
    for r in range(normals.columns - 1, -1, -1):
        result = reflect(metric, normals.column(r), result)
    return result


def unit_columns(n: int, *indices: int) -> DDMatrix:
    out = DDMatrix(n, len(indices))
    for j, i in enumerate(indices):
        out.a[i, j] = ONE
    return out


def condition_number(a: DDMatrix) -> float:
    """σ_max/σ_min of a frame (+∞ when rank deficient)."""
    if a.columns == 0:
        return 1.0
    s = np.linalg.svd(a.to_real(), compute_uv=False)
    smallest = s[min(a.rows, a.columns) - 1]
    return float(s[0] / smallest) if smallest > 0.0 else math.inf


def column_dd(values) -> DDMatrix:
    return DDMatrix.from_vector(np.asarray(values, dtype=float))


# ---------------------------------------------------------------------------------------------------------------------
# Invocation helpers
# ---------------------------------------------------------------------------------------------------------------------


def get(obj: Any, name: str):
    """Property or zero-argument method value (the Python port uses both for C# properties)."""
    v = getattr(obj, name)
    return v() if callable(v) else v


def mat(m) -> MatrixValue:
    return MatrixValue(DDMatrix.from_real(np.asarray(m, dtype=float)))


def vec(v) -> MatrixValue:
    return MatrixValue(DDMatrix.from_vector(np.asarray(v, dtype=float)))


def num(x) -> ScalarValue:
    return ScalarValue(dd(float(x)))


def decision(value) -> DecisionValue:
    return DecisionValue.actual(bool(value))


def flags(*values) -> StorageValue:
    out = []
    for v in values:
        if isinstance(v, (bool, np.bool_)):
            out.append(1.0 if v else 0.0)
        else:
            out.append(float(v))
    return StorageValue(np.array(out, dtype=float))


def basis_of(subspace, n: int) -> DDMatrix:
    if subspace.subspace_dimensions == 0:
        return DDMatrix(n, 0)
    return DDMatrix.from_real(np.asarray(subspace.get_basis_matrix(), dtype=float))


def blade(subspace, n: int, unoriented: bool = False) -> BladeValue:
    return BladeValue.from_basis(basis_of(subspace, n), dd(float(subspace.weight)), unoriented)


def blade_list(subspaces: Iterable, n: int) -> BladeListValue:
    return BladeListValue([blade(s, n, unoriented=True) for s in subspaces])


def property_truth(description: str):
    """A truth scored by the defect a contestant computed from its own output (+∞ marks a violated property)."""
    from .harness import ResidualValue

    def residual(actual):
        if isinstance(actual, ScalarValue):
            v = float(actual.value)
            if v == math.inf:
                return Score(math.inf, "property violated")
            return Score(v)
        return Score(math.inf, f"unexpected output type {type(actual).__name__}")

    return ResidualValue(residual, description)


def rng(seed: int) -> np.random.Generator:
    """The random source passed to a library draw (``new Random(seed)`` in C#)."""
    return CsRandom(seed).generator
