"""Shared plumbing of the ported evaluators: random source, result collection, reporting."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .random import CsRandom
from .statistics import BenchmarkResult, DataStatistics


class EvaluatorBase:
    """Holds ``dimensions``, ``trials``, the random source (seeded ``seed + dimensions`` as in C#)
    and the list of :class:`BenchmarkResult` produced by ``print_results``."""

    display_tolerance: float = 1e-7

    def __init__(self, dimensions: int, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        self.dimensions = int(dimensions)
        self.trials = int(trials)
        self.seed = int(seed)
        self.verbose = verbose
        self._random = CsRandom(seed + dimensions)
        self.results: list[BenchmarkResult] = []

    # ------------------------------------------------------------------------------------------
    def print_results(self, test_name: str, stats: DataStatistics, note: str = "") -> BenchmarkResult:
        result = BenchmarkResult(self.dimensions, test_name, stats, self.display_tolerance, note)
        self.results.append(result)
        if self.verbose and not result.passed:
            print(result.format())
        return result

    def benchmarks(self) -> list[Callable[[], None]]:  # pragma: no cover - overridden
        raise NotImplementedError

    def run_full_benchmark(self) -> list[BenchmarkResult]:
        if self.verbose:
            print(f"--- Accuracy Benchmark: {type(self).__name__} (dim={self.dimensions}) over {self.trials} trials ---")
        for benchmark in self.benchmarks():
            benchmark()
        return self.results

    def failures(self) -> list[BenchmarkResult]:
        return [r for r in self.results if not r.passed]

    # small numeric helpers ----------------------------------------------------------------------
    @staticmethod
    def frobenius(a) -> float:
        return float(np.linalg.norm(np.asarray(a, dtype=np.float64)))
