"""Shared plumbing of the ported evaluators: random source, result collection, reporting."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .random import CsRandom
from .statistics import BenchmarkResult, DataStatistics


class EvaluatorBase:
    """Holds ``dimensions``, ``trials``, the random source (seeded ``seed + dimensions`` as in C#)
    and the list of :class:`BenchmarkResult` produced by ``print_results``."""

    # Default reporting gate shared by every benchmark of these evaluators (the generic
    # QuadraticSubspaceSuite prints through ``print_results`` too, so one gate covers both).
    # The angle benchmarks score errors against a 1e-8 denominator floor (``ANGLE_FLOOR``),
    # so the irreducible ~1e-16 rad rounding noise of the principal-angle kernels is
    # *reported* as O(1e-7) relative error no matter how the kernels are implemented;
    # eliminating it would require compensated (double-double) arithmetic. The measured
    # post-fix plateau sits at worst-trial max 1.56e-7 across all signatures at dims 2–7
    # (100 trials), so 1e-6 accepts it with headroom while still reporting the dominant
    # regression class (metric-branch amplification, 1.15e-6–1.50e-6 max pre-fix) and
    # every contract failure (``FAILURE_SCORE = 10``). Tighten to ~2e-7 for a regression
    # audit: a clean run there certifies the plateau has not drifted.
    DEFAULT_DISPLAY_TOLERANCE = 1e-6

    display_tolerance: float = DEFAULT_DISPLAY_TOLERANCE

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
