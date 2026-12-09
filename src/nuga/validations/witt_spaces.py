"""The Witt test-space list shared by the C# ``Witt*AccuracyEvaluator`` classes (``GetSpaces``) and
the base class of the per-space Witt evaluators."""

from __future__ import annotations

from ..spaces.witt import WittQuadraticSpace
from .canonical_spaces import SpaceEvaluatorBase
from .reference_metric import ReferenceMetricContext


def get_spaces(min_dim: int, max_dim: int) -> list[tuple[str, WittQuadraticSpace]]:
    W = WittQuadraticSpace
    configs: list[tuple[str, WittQuadraticSpace]] = []
    for n in range(max(2, min_dim), max_dim + 1):
        configs.append(("Euclidean", W.euclidean(n)))
    for n in range(max(2, min_dim), max_dim + 1):
        configs.append((f"AntiEuclidean Witt(0,{n})", W.witt(0, n)))
    for n in range(max(2, min_dim), max_dim + 1):
        configs.append(("Minkowski", W.minkowski(n)))
    for n in range(max(3, min_dim), max_dim + 1):
        configs.append((f"Lorentzian Witt(1,{n - 1})", W.witt(1, n - 1)))
    for n in range(max(2, min_dim), max_dim + 1):
        if n % 2 == 0:
            configs.append((f"Split Witt({n // 2},{n // 2})", W.witt(n // 2, n // 2)))
    for n in range(max(5, min_dim), max_dim + 1):
        configs.append((f"Witt({n - 2},2)", W.witt(n - 2, 2)))
        configs.append((f"Witt(2,{n - 2})", W.witt(2, n - 2)))
    for n in range(max(7, min_dim), max_dim + 1):
        configs.append((f"Witt({n - 3},3)", W.witt(n - 3, 3)))
    return configs


class WittEvaluatorBase(SpaceEvaluatorBase):
    def __init__(self, space: WittQuadraticSpace, space_name: str, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(space, space_name, trials, seed, verbose)
        self.reference = ReferenceMetricContext.from_witt(space.positive_dimensions, space.negative_dimensions)


def run_family(evaluator_type, dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    results = []
    for n in dimensions_list:
        for name, space in get_spaces(n, n):
            results.extend(evaluator_type(space, name, trials, seed, verbose).run_full_benchmark())
    return results


__all__ = ["get_spaces", "WittEvaluatorBase", "run_family"]
