"""The canonical test-space list shared by the C# ``Canonical*AccuracyEvaluator`` classes
(``GetSpaces``), and the base class of the per-space evaluators."""

from __future__ import annotations

from ..spaces.canonical import CanonicalQuadraticSpace
from .base import EvaluatorBase
from .random import CsRandom
from .reference_metric import ReferenceMetricContext
from .statistics import BenchmarkResult, DataStatistics


def get_spaces(min_dim: int, max_dim: int, seed: int = 42) -> list[tuple[str, CanonicalQuadraticSpace]]:
    rnd = CsRandom(seed)
    C = CanonicalQuadraticSpace
    configs: list[tuple[str, CanonicalQuadraticSpace]] = []
    for n in range(max(2, min_dim), max_dim + 1):
        configs.append(("Euclidean", C.euclidean(n)))
    for n in range(max(2, min_dim), max_dim + 1):
        configs.append(("AntiEuclidean", C.anti_euclidean(n)))
    for n in range(max(3, min_dim), max_dim + 1):
        configs.append(("Minkowski", C.minkowski(n)))
    for n in range(max(3, min_dim), max_dim + 1):
        configs.append(("Lorentzian", C.lorentzian(n)))
    for n in range(max(4, min_dim), max_dim + 1):
        configs.append((f"Witt-ordered({n // 2},{n - n // 2})", C.witt(n // 2, n - n // 2, 0)))
    for n in range(max(4, min_dim), max_dim + 1):
        diagonal = [-1.0 if rnd.next(2) == 0 else 1.0 for _ in range(n)]
        positive_index = rnd.next(n)
        negative_index = (positive_index + 1 + rnd.next(n - 1)) % n
        diagonal[positive_index] = 1.0
        diagonal[negative_index] = -1.0
        configs.append(("Random Indefinite", C.canonical(diagonal)))
    for n in range(max(3, min_dim), max_dim + 1):
        configs.append(("Galilean", C.galilean(n)))
    for n in range(max(3, min_dim), max_dim + 1):
        configs.append(("PGA-like (radical first)", C.canonical([0.0 if i == 0 else 1.0 for i in range(n)])))
    for n in range(max(3, min_dim), max_dim + 1):
        k = rnd.next_in(0, n)
        configs.append(("Degenerate", C.canonical([0.0 if i == k else 1.0 for i in range(n)])))
    for n in range(max(4, min_dim), max_dim + 1):
        radical_count = 1 + rnd.next(2) if n >= 5 else 1
        diagonal = [0.0] * n
        keys = [(rnd.next(), i) for i in range(n)]
        order = [i for _, i in sorted(keys, key=lambda t: t[0])]
        for i in range(n):
            position = order[i]
            if i < radical_count:
                diagonal[position] = 0.0
            elif i == radical_count:
                diagonal[position] = 1.0
            elif i == radical_count + 1:
                diagonal[position] = -1.0
            else:
                diagonal[position] = -1.0 if rnd.next(2) == 0 else 1.0
        configs.append(("Degenerate Indefinite", C.canonical(diagonal)))
    for n in range(max(5, min_dim), max_dim + 1):
        p = (n - 1) // 2
        configs.append((f"Witt-ordered({p},{p},{n - 2 * p})", C.witt(p, p, n - 2 * p)))
    return configs


class SpaceEvaluatorBase(EvaluatorBase):
    """An evaluator bound to one named space; results carry the space name as their note."""

    def __init__(self, space, space_name: str, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(space.dimensions, trials, seed, verbose)
        self.space = space
        self.space_name = space_name

    @property
    def n(self) -> int:
        return self.dimensions

    def print_results(self, test_name: str, stats: DataStatistics, note: str = "") -> BenchmarkResult:
        return super().print_results(test_name, stats, note or self.space_name)


class CanonicalEvaluatorBase(SpaceEvaluatorBase):
    def __init__(self, space: CanonicalQuadraticSpace, space_name: str, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(space, space_name, trials, seed, verbose)
        self.reference = ReferenceMetricContext.from_diagonal_signs(list(space.metric_matrix_diagonal))
