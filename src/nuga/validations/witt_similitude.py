"""Port of ``Validations/Similitudes/WittSimilitudeAccuracyEvaluator.cs``: structural checks and the
generic :class:`QuadraticSimilitudeSuite` on every Witt test space. The structural benchmarks are
textually those of the canonical evaluator; only the random similitude differs
(``Space.RandomSimilitude`` with an identity fallback)."""

from __future__ import annotations

from .canonical_similitude import CanonicalSimilitudeAccuracyEvaluator as _Can
from .quadratic_similitude_suite import QuadraticSimilitudeSuite
from .witt_spaces import WittEvaluatorBase, run_family


class WittSimilitudeAccuracyEvaluator(WittEvaluatorBase):
    run_basic_properties_benchmark = _Can.run_basic_properties_benchmark
    run_map_subspace_zero_grade_benchmark = _Can.run_map_subspace_zero_grade_benchmark
    run_operators_compose_benchmark = _Can.run_operators_compose_benchmark
    run_tolerances_valid_benchmark = _Can.run_tolerances_valid_benchmark

    def __init__(self, space, space_name: str, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(space, space_name, trials, seed, verbose)
        self.suite = QuadraticSimilitudeSuite(space, self.reference, self._random, self.trials, self.print_results)

    def benchmarks(self):
        return [self.run_basic_properties_benchmark, self.run_map_subspace_zero_grade_benchmark,
                self.run_operators_compose_benchmark, self.run_tolerances_valid_benchmark, self.suite.run_all]

    def random_similitude(self):
        r = self._random.next_in(0, self.n + 1)
        scale = 1.0 + 0.5 * self._random.next_double()
        try:
            return self.space.random_similitude(self._random.generator, r, scale)
        except Exception:  # noqa: BLE001 - C# catch-all
            return self.space.identity_similitude(scale)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    return run_family(WittSimilitudeAccuracyEvaluator, dimensions_list, trials, seed, verbose)


__all__ = ["WittSimilitudeAccuracyEvaluator", "run_full_benchmarks"]
