"""Port of ``Validations/SylvesterAccuracyTestSpaces.cs``: named Sylvester test spaces with their
exact eigen-data (frame ``Q`` and eigenvalues ``λ`` with ``M = Q·diag(λ)·Qᵀ``)."""

from __future__ import annotations

import math

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace as C
from ..spaces.sylvester import SylvesterQuadraticSpace as S
from ..tolerances import NumericalLinearAlgebraTolerances
from .random import CsRandom


def symmetric_congruence(frame, diagonal) -> np.ndarray:
    """``Q·diag(d)·Qᵀ`` symmetrised as ½(m + mᵀ) off the diagonal (the reference, not the library kernel)."""
    q = np.asarray(frame, dtype=np.float64)
    m = (q * np.asarray(diagonal, dtype=np.float64)[None, :]) @ q.T
    r = 0.5 * (m + m.T)
    np.fill_diagonal(r, np.diag(m))
    return r


class SylvesterTestSpace:
    def __init__(self, name: str, space: S, frame, eigenvalues, from_matrix: bool, exact_metric=None) -> None:
        self.name = name
        self.space = space
        self.frame = np.array(frame, dtype=np.float64)
        self.eigenvalues = [float(x) for x in eigenvalues]
        self.from_matrix = from_matrix
        ev = self.eigenvalues
        self.reference_metric = np.array(exact_metric, dtype=np.float64) if exact_metric is not None else symmetric_congruence(self.frame, ev)
        self.reference_metric_inverse = symmetric_congruence(self.frame, [0.0 if x == 0.0 else 1.0 / x for x in ev])
        self.positive_indices = [i for i, x in enumerate(ev) if x > 0.0]
        self.negative_indices = [i for i, x in enumerate(ev) if x < 0.0]
        self.null_indices = [i for i, x in enumerate(ev) if x == 0.0]
        self.positive_count = len(self.positive_indices)
        self.negative_count = len(self.negative_indices)
        self.null_count = len(self.null_indices)
        self.metric_norm = max((abs(x) for x in ev), default=0.0)
        self.min_non_zero_eigenvalue_magnitude = min((abs(x) for x in ev if x != 0.0), default=0.0)
        scalings = [1.0 if x == 0.0 else abs(x) for x in ev]
        self.base_map_condition_squared = max(scalings) / min(scalings) if scalings else 1.0

    @property
    def dimensions(self) -> int:
        return len(self.eigenvalues)

    @property
    def metric_condition_number(self) -> float:
        m = self.min_non_zero_eigenvalue_magnitude
        return self.metric_norm / m if m > 0.0 else 1.0

    def eigen_vector(self, index: int) -> np.ndarray:
        return self.frame[:, index].copy()

    def pseudo_orthonormal_frame(self) -> np.ndarray:
        scale = np.array([1.0 if x == 0.0 else 1.0 / math.sqrt(abs(x)) for x in self.eigenvalues])
        return self.frame * scale[None, :]

    def metric_square_root_factor(self) -> np.ndarray:
        scale = np.sqrt(np.abs(np.array(self.eigenvalues)))
        return scale[:, None] * self.frame.T

    def light_like_vector(self, negative_weight: float = 1.0):
        if self.positive_count == 0 or self.negative_count == 0:
            return None
        p, q = self.positive_indices[0], self.negative_indices[0]
        ev = self.eigenvalues
        return self.eigen_vector(p) / math.sqrt(ev[p]) + self.eigen_vector(q) * (negative_weight / math.sqrt(-ev[q]))

    def __str__(self) -> str:
        return f"{self.name} (n={self.dimensions}, signature=({self.positive_count},{self.negative_count},{self.null_count}))"


def _ones(n):
    return [1.0] * n


def _signature(p, q, r):
    return [1.0 if i < p else (-1.0 if i < p + q else 0.0) for i in range(p + q + r)]


def _random_signs(rnd: CsRandom, n: int):
    signs = [-1.0 if rnd.next(2) == 0 else 1.0 for _ in range(n)]
    if n >= 2:
        signs[0], signs[n - 1] = 1.0, -1.0
    return signs


def _random_scaling(rnd: CsRandom, n: int, lo: float, hi: float):
    a, b = math.log(lo), math.log(hi)
    return [math.exp(a + (b - a) * rnd.next_double()) for _ in range(n)]


def _log_spaced_scaling(rnd: CsRandom, n: int, kappa: float):
    half = 0.5 * math.log(kappa)
    values = [math.exp(0.0 if n == 1 else -half + 2.0 * half * i / (n - 1)) for i in range(n)]
    for i in range(n - 1, 0, -1):
        j = rnd.next(i + 1)
        values[i], values[j] = values[j], values[i]
    return values


def _cyclic_permutation_frame(n: int) -> np.ndarray:
    p = np.zeros((n, n))
    for k in range(n):
        p[(k + 1) % n, k] = 1.0
    return p


def _from_factory(name, space, eta):
    return SylvesterTestSpace(name, space, np.eye(len(eta)), eta, False)


def _from_base(name, base, scaling, frame):
    n = base.dimensions
    eta = list(base.get_metric_matrix_diagonal())
    s = [1.0 if eta[i] == 0.0 else scaling[i] for i in range(n)]
    space = S.sylvester(base, s, frame, NumericalLinearAlgebraTolerances.from_dimensions(n))
    return SylvesterTestSpace(name, space, frame, [e * x for e, x in zip(eta, s)], False)


def _from_matrix_eigen(name, frame, eigenvalues):
    metric = symmetric_congruence(frame, eigenvalues)
    return SylvesterTestSpace(name, S.sylvester(metric), frame, eigenvalues, True, metric)


def _witt_null_pairs(n: int):
    pairs = n // 2
    metric, frame, ev = np.zeros((n, n)), np.zeros((n, n)), [0.0] * n
    h = 1.0 / math.sqrt(2.0)
    for k in range(pairs):
        a, b = 2 * k, 2 * k + 1
        metric[a, b] = metric[b, a] = 1.0
        frame[a, a], frame[b, a], ev[a] = h, h, 1.0
        frame[a, b], frame[b, b], ev[b] = h, -h, -1.0
    for i in range(2 * pairs, n):
        metric[i, i] = frame[i, i] = ev[i] = 1.0
    return SylvesterTestSpace(f"Witt Null Pairs ({pairs} pairs, from matrix)", S.sylvester(metric), frame, ev, True, metric)


def _conformal_null_basis(n: int):
    metric, frame, ev = np.zeros((n, n)), np.zeros((n, n)), [0.0] * n
    h = 1.0 / math.sqrt(2.0)
    for i in range(n - 2):
        metric[i, i] = frame[i, i] = ev[i] = 1.0
    a, b = n - 2, n - 1
    metric[a, b] = metric[b, a] = -1.0
    frame[a, a], frame[b, a], ev[a] = h, h, -1.0
    frame[a, b], frame[b, b], ev[b] = h, -h, 1.0
    return SylvesterTestSpace("Conformal Null Basis (e0, einf; from matrix)", S.sylvester(metric), frame, ev, True, metric)


def get_spaces_for(n: int, seed: int = 42) -> list[SylvesterTestSpace]:
    rnd = CsRandom((seed * 7919 + n * 104729) & 0x7FFFFFFF)
    out: list[SylvesterTestSpace] = []
    ident = np.eye(n)
    out.append(_from_factory("Euclidean", S.euclidean(n), _ones(n)))
    out.append(_from_factory("Anti-Euclidean", S.diagonal([-1.0] * n), [-1.0] * n))
    if n >= 3:
        out.append(_from_factory("Minkowski", S.minkowski(n), _signature(n - 1, 1, 0)))
        out.append(_from_factory("Lorentzian", S.lorentzian(n), [1.0 if i == 0 else -1.0 for i in range(n)]))
        out.append(_from_factory("Galilean", S.galilean(n), _signature(n - 1, 0, 1)))
        signs = _random_signs(rnd, n)
        out.append(_from_factory("Random Signature (diagonal)", S.diagonal(signs), signs))
    out.append(_from_base("Scaled Diagonal (positive definite)", C.euclidean(n), _random_scaling(rnd, n, 0.25, 4.0), ident))
    if n >= 3:
        p = rnd.next_in(1, n)
        out.append(_from_base(f"Scaled Diagonal (indefinite {p},{n - p})", C.semi_euclidean(p, n - p), _random_scaling(rnd, n, 0.25, 4.0), ident))
    out.append(_from_base("Rotated Euclidean (M = I, dense frame)", C.euclidean(n), _ones(n), rnd.orthogonal_matrix(n)))
    out.append(_from_base("Dense Positive Definite", C.euclidean(n), _random_scaling(rnd, n, 0.25, 4.0), rnd.orthogonal_matrix(n)))
    out.append(_from_base("Dense Negative Definite", C.anti_euclidean(n), _random_scaling(rnd, n, 0.25, 4.0), rnd.orthogonal_matrix(n)))
    if n >= 3:
        out.append(_from_base("Dense Minkowski", C.minkowski(n), _random_scaling(rnd, n, 0.25, 4.0), rnd.orthogonal_matrix(n)))
        out.append(_from_base("Permuted Minkowski (diag(-1,+1,…,+1))", C.minkowski(n), _ones(n), _cyclic_permutation_frame(n)))
        out.append(_from_base("Dense Galilean", C.galilean(n), _random_scaling(rnd, n, 0.25, 4.0), rnd.orthogonal_matrix(n)))
    if n >= 4:
        p = rnd.next_in(2, n - 1)
        out.append(_from_base(f"Dense Indefinite ({p},{n - p})", C.semi_euclidean(p, n - p), _random_scaling(rnd, n, 0.25, 4.0), rnd.orthogonal_matrix(n)))
        q = rnd.next_in(1, n - 2)
        pp = n - 1 - q
        out.append(_from_base(f"Dense Degenerate Indefinite ({pp},{q},1)", C.from_signature(pp, q, 1), _random_scaling(rnd, n, 0.25, 4.0), rnd.orthogonal_matrix(n)))
    out.append(_witt_null_pairs(n))
    if n >= 4:
        out.append(_conformal_null_basis(n))
    out.append(_from_matrix_eigen("Dense Positive Definite (from matrix)", rnd.orthogonal_matrix(n), _random_scaling(rnd, n, 0.5, 2.0)))
    if n >= 3:
        values = _random_scaling(rnd, n, 0.5, 2.0)
        signs = _random_signs(rnd, n)
        out.append(_from_matrix_eigen("Dense Indefinite (from matrix)", rnd.orthogonal_matrix(n), [v * s for v, s in zip(values, signs)]))
        deg = _random_scaling(rnd, n, 0.5, 2.0)
        deg = [0.0 if i == n - 1 else (v if i == 0 else v * signs[i]) for i, v in enumerate(deg)]
        out.append(_from_matrix_eigen("Dense Degenerate (from matrix)", rnd.orthogonal_matrix(n), deg))
    out.append(_from_base("Ill-Conditioned Positive Definite (κ = 1e3)", C.euclidean(n), _log_spaced_scaling(rnd, n, 1e3), rnd.orthogonal_matrix(n)))
    if n >= 3:
        out.append(_from_base("Ill-Conditioned Minkowski (κ = 1e3)", C.minkowski(n), _log_spaced_scaling(rnd, n, 1e3), rnd.orthogonal_matrix(n)))
        out.append(_from_base("Small-Scale Minkowski (‖M‖ ~ 1e-2)", C.minkowski(n), _random_scaling(rnd, n, 0.5e-2, 2e-2), rnd.orthogonal_matrix(n)))
        out.append(_from_base("Large-Scale Minkowski (‖M‖ ~ 1e2)", C.minkowski(n), _random_scaling(rnd, n, 0.5e2, 2e2), rnd.orthogonal_matrix(n)))
    return out


def get_spaces(min_dim: int, max_dim: int, seed: int = 42) -> list[SylvesterTestSpace]:
    out: list[SylvesterTestSpace] = []
    for n in range(max(2, min_dim), max_dim + 1):
        out.extend(get_spaces_for(n, seed))
    return out


__all__ = ["SylvesterEvaluatorBase", "SylvesterTestSpace", "get_spaces", "get_spaces_for", "run_family", "symmetric_congruence"]


# -------------------------------------------------------------------------------------------------
#  Shared evaluator base (C# ``Reference => ReferenceMetricContext.FromEigenFrame(...)``)
# -------------------------------------------------------------------------------------------------
from .canonical_spaces import SpaceEvaluatorBase  # noqa: E402
from .reference_metric import ReferenceMetricContext  # noqa: E402


class SylvesterEvaluatorBase(SpaceEvaluatorBase):
    def __init__(self, test_space: SylvesterTestSpace, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(test_space.space, test_space.name, trials, seed, verbose)
        self.test_space = test_space
        self.reference = ReferenceMetricContext.from_eigen_frame(test_space.reference_metric, test_space.frame, list(test_space.eigenvalues))

    @property
    def reference_metric(self) -> np.ndarray:
        return self.test_space.reference_metric

    @property
    def metric_norm(self) -> float:
        return max(self.test_space.metric_norm, 5e-324)


def run_family(evaluator_type, dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    results = []
    for n in dimensions_list:
        for ts in get_spaces_for(n, seed):
            results.extend(evaluator_type(ts, trials, seed, verbose).run_full_benchmark())
    return results
