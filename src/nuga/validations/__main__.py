"""Command line entry point.

    python -m nuga.validations witt-space --trials 1000 --min 2 --max 12
    python -m nuga.validations all --trials 50 --min 2 --max 6

Each name runs the Python port of the matching C# ``*AccuracyEvaluator`` over the C# test-space list
for every dimension in ``[--min, --max]``. A result line fails when its maximum error exceeds the
display tolerance (1e-7), the condition under which the C# ``PrintResults`` prints.

The other suites (``pseudo-euclidean``, ``witt-robustness``, ``rotor-tracer``, ``witt-converter``,
``euclidean-validations``, ``quadratic-space-validations``, ``witt-metric-quadratic``,
``euclidean-metric-quadratic``, ``{spaces,subspaces,bivectors,similitudes}-oracle`` and
``cross-{spaces,subspaces,bivectors,similitudes}-{witt,euclidean}``) run the matching C# validation
class and exit non-zero on failures that PORTING_NOTES.md does not explain.

Geometry suites (``--min``/``--max`` are Euclidean dimensions unless noted):

* ``cga-geometric-space-validations``: CGaGeometricSpaceValidations on the canonical and the Witt space;
* ``canonical-cga-validations``: CanonicalCGaValidations (``--min``/``--max`` are CGA dimensions n + 2,
  clamped to [4, 14] as in C#);
* ``canonical-cga-accuracy`` and ``witt-cga-accuracy``: the CGA accuracy benchmarks;
* ``cga-comparison``: CGaImplementationComparisonEvaluator (canonical vs Witt tables, cross agreement).

Suites added after the 0.5.0 review (no C# counterpart):

* ``api-coverage``: the public members no ported C# validation exercises, against independent
  NumPy/SciPy references (see :mod:`nuga.validations.api_coverage`);
* ``large-dimensions``: the core pipeline of every metric family for the dimensions 2, 3, 4, 5, 8, 16, …,
  256 that lie in ``[--min, --max]``, ``--trials`` random trials each (see
  :mod:`nuga.validations.large_dimensions`).
* ``calculus``: the derivatives of :mod:`nuga.calculus` against 60-digit references, the complex and bicomplex
  steps, finite differences and identities, for dimensions up to 256 (see :mod:`nuga.validations.calculus`).
* ``geometry-calculus``: rates in CGA and PGA, geodesics, sensitivity, fits and curved surfaces against 60-digit
  references (see :mod:`nuga.validations.geometry_calculus`).
* ``filtering``: the linear filter against 100-digit references, and the covariances of all filters against simulated errors (see
  :mod:`nuga.validations.filtering`).
* ``outermorphisms``: the images of blades and bivectors, adjoints and pull-backs against 60-digit references (see
  :mod:`nuga.validations.outermorphisms`).
"""

from __future__ import annotations

import argparse
import importlib
import warnings

# name -> (module, class, space list kind)
EVALUATORS = {
    "grassmann": ("grassmann_space", "GrassmannSpaceAccuracyEvaluator", "dim"),
    "euclidean-space": ("euclidean_space", "EuclideanSpaceAccuracyEvaluator", "dim"),
    "euclidean-subspace": ("euclidean_subspace", "EuclideanSubspaceAccuracyEvaluator", "dim"),
    "euclidean-bivector": ("euclidean_bivector", "EuclideanBivectorAccuracyEvaluator", "dim"),
    "euclidean-similitude": ("euclidean_similitude", "EuclideanSimilitudeAccuracyEvaluator", "dim"),
    "canonical-space": ("canonical_space", "CanonicalSpaceAccuracyEvaluator", "canonical"),
    "canonical-subspace": ("canonical_subspace", "CanonicalSubspaceAccuracyEvaluator", "canonical"),
    "canonical-bivector": ("canonical_bivector", "CanonicalBivectorAccuracyEvaluator", "canonical"),
    "canonical-similitude": ("canonical_similitude", "CanonicalSimilitudeAccuracyEvaluator", "canonical"),
    "sylvester-space": ("sylvester_space", "SylvesterSpaceAccuracyEvaluator", "sylvester"),
    "sylvester-subspace": ("sylvester_subspace", "SylvesterSubspaceAccuracyEvaluator", "sylvester"),
    "sylvester-bivector": ("sylvester_bivector", "SylvesterBivectorAccuracyEvaluator", "sylvester"),
    "sylvester-similitude": ("sylvester_similitude", "SylvesterSimilitudeAccuracyEvaluator", "sylvester"),
    "witt-space": ("witt_space", "WittSpaceAccuracyEvaluator", "witt"),
    "witt-subspace": ("witt_subspace", "WittSubspaceAccuracyEvaluator", "witt"),
    "witt-bivector": ("witt_bivector", "WittBivectorAccuracyEvaluator", "witt"),
    "witt-similitude": ("witt_similitude", "WittSimilitudeAccuracyEvaluator", "witt"),
}

# Validation suites that are not per-family evaluators: name -> (module, runner). Each runner takes the
# parsed arguments and returns the number of unexpected failures (see PORTING_NOTES.md).
def _run_pseudo_euclidean(a) -> int:
    from .pseudo_euclidean import PseudoEuclideanAccuracyEvaluator
    bad = 0
    for n in range(max(a.min_dimensions, 2), a.max_dimensions + 1):
        for q in range(0, n):
            e = PseudoEuclideanAccuracyEvaluator(n - q, q, a.trials, a.seed, print_all=a.all_lines)
            e.run_full_benchmark()
            bad += sum(1 for r in e.failures() if "BCH" not in r.name)
    return bad


def _run_witt_robustness(a) -> int:
    from .witt_space_robustness import WittSpaceRobustnessEvaluator
    bad = 0
    for n in range(max(a.min_dimensions, 2), a.max_dimensions + 1):
        for q in range(1, n // 2 + 1):
            e = WittSpaceRobustnessEvaluator(n - q, q, a.seed)
            print(e.run_full_evaluation())
            bad += len(e.errors)
    return bad


def _run_rotor_tracer(a) -> int:
    from .rotor_pipeline_tracer import trace
    errors = trace(5, 2, a.trials)
    return sum(1 for v in errors.values() if not v < 1e-10)


def _run_witt_converter(a) -> int:
    from .witt_metric_converter_validations import validate_all
    validate_all(a.max_dimensions, checks="all")
    return 0


def _run_euclidean_validations(a) -> int:
    from .euclidean_validations import validate_all
    validate_all(a.min_dimensions, a.max_dimensions, repeats=10)
    return 0


def _run_quadratic_space_validations(a) -> int:
    from .quadratic_space_validations import validate_all
    return sum(1 for *_, known in validate_all(a.max_dimensions, stop_on_failure=False) if known is None)


def _run_witt_metric_quadratic(a) -> int:
    from . import witt_metric_quadratic_validations as m
    reports = [m.validate_all_metric_spaces(a.max_dimensions), m.validate_all_quadratic_spaces(a.max_dimensions)]
    return sum(len(r.unexpected_failures) + len(r.exceptions) for r in reports)


def _run_euclidean_metric_quadratic(a) -> int:
    from .euclidean_metric_quadratic_validations import validate_all
    reports = validate_all(a.max_dimensions, raise_on_failure=False)
    return sum(len(r.unexpected_failures) + len(r.exceptions) for r in reports)


def _oracle(module: str, cls: str):
    def run(a) -> int:
        evaluator = getattr(importlib.import_module(f"nuga.validations.{module}"), cls)
        bad = 0
        for e in evaluator.run_full_benchmarks(trials=a.trials, seed=a.seed, min_dimensions=a.min_dimensions,
                                               max_dimensions=a.max_dimensions):
            bad += len(e.failures())
        return bad
    return run


def _run_cga_geometric_space_validations(a) -> int:
    from ..geometry import CanonicalCGaGeometricSpace, WittCGaGeometricSpace
    from .cga_geometric_space_validations import CGaGeometricSpaceValidations
    bad = 0
    for space_class in (CanonicalCGaGeometricSpace, WittCGaGeometricSpace):
        for n, check, err in CGaGeometricSpaceValidations(space_class).run(a.min_dimensions, a.max_dimensions):
            print(f"{space_class.__name__} n={n} {check}: {err}")
            bad += 1
    return bad


def _run_canonical_cga_validations(a) -> int:
    from .canonical_cga_validations import CanonicalCGaValidations
    failures = CanonicalCGaValidations().run(max(4, a.min_dimensions + 2), min(14, a.max_dimensions + 2))
    for n, check, err in failures:
        print(f"n={n} {check}: {err}")
    return len(failures)


def _run_cga_comparison(a) -> int:
    from .cga_implementation_comparison import CGaImplementationComparisonEvaluator
    bad = 0
    for e in CGaImplementationComparisonEvaluator.run_full_comparisons(
            trials=a.trials, seed=a.seed, min_dimensions=a.min_dimensions, max_dimensions=a.max_dimensions):
        for f in e.failures():
            print(f"n={e.euclidean_dimensions} {f}")
            bad += 1
    return bad


def _run_api_coverage(a) -> int:
    from .api_coverage import run
    return len(run(a.min_dimensions, a.max_dimensions, a.seed).failures)


def _run_large_dimensions(a) -> int:
    from .large_dimensions import run
    failures = run(a.min_dimensions, a.max_dimensions, trials=a.trials, seed=a.seed)
    for f in failures:
        print("FAIL", *f)
    return len(failures)


def _run_calculus(a) -> int:
    from .calculus import run
    failures = run(a.min_dimensions, a.max_dimensions, trials=a.trials, seed=a.seed)
    for f in failures:
        print("FAIL", *f)
    return len(failures)


def _run_geometry_calculus(a) -> int:
    from .geometry_calculus import run_geometry_accuracy
    failures = run_geometry_accuracy(a.trials, a.seed)
    for f in failures:
        print("FAIL", *f)
    return len(failures)


def _run_filtering(a) -> int:
    from .filtering import run
    failures = run(a.trials, a.seed)
    for f in failures:
        print("FAIL", *f)
    return len(failures)


def _run_outermorphisms(a) -> int:
    from .outermorphisms import run
    failures = run(a.min_dimensions, a.max_dimensions, a.trials, a.seed)
    for f in failures:
        print("FAIL", *f)
    return len(failures)


SUITES = {
    "calculus": _run_calculus,
    "geometry-calculus": _run_geometry_calculus,
    "filtering": _run_filtering,
    "outermorphisms": _run_outermorphisms,
    "api-coverage": _run_api_coverage,
    "large-dimensions": _run_large_dimensions,
    "cga-geometric-space-validations": _run_cga_geometric_space_validations,
    "canonical-cga-validations": _run_canonical_cga_validations,
    "canonical-cga-accuracy": None,
    "witt-cga-accuracy": None,
    "cga-comparison": _run_cga_comparison,
    "pseudo-euclidean": _run_pseudo_euclidean,
    "witt-robustness": _run_witt_robustness,
    "rotor-tracer": _run_rotor_tracer,
    "witt-converter": _run_witt_converter,
    "euclidean-validations": _run_euclidean_validations,
    "quadratic-space-validations": _run_quadratic_space_validations,
    "witt-metric-quadratic": _run_witt_metric_quadratic,
    "euclidean-metric-quadratic": _run_euclidean_metric_quadratic,
    "spaces-oracle": _oracle("spaces_oracle", "SpacesAccuracyEvaluator"),
    "subspaces-oracle": _oracle("subspaces_oracle", "SubspacesAccuracyEvaluator"),
    "bivectors-oracle": _oracle("bivectors_oracle", "BivectorsAccuracyEvaluator"),
    "similitudes-oracle": _oracle("similitudes_oracle", "SimilitudesAccuracyEvaluator"),
}
SUITES["canonical-cga-accuracy"] = _oracle("canonical_cga_accuracy", "CanonicalCGaAccuracyEvaluator")
SUITES["witt-cga-accuracy"] = _oracle("witt_cga_accuracy", "WittCGaAccuracyEvaluator")
for _k in ("spaces", "subspaces", "bivectors", "similitudes"):
    for _f in ("witt", "euclidean"):
        SUITES[f"cross-{_k}-{_f}"] = _oracle(f"quadratic_{_k}_{_f}", f"Quadratic{_k.capitalize()}{_f.capitalize()}AccuracyEvaluator")



def evaluators_for(name: str, n: int, trials: int, seed: int, verbose: bool):
    """The evaluator instances the C# ``RunFullBenchmarks(new[] { n }, …)`` would create."""
    module_name, class_name, kind = EVALUATORS[name]
    cls = getattr(importlib.import_module(f"nuga.validations.{module_name}"), class_name)
    if kind == "dim":
        return [cls(n, trials, seed, verbose=verbose)]
    if kind == "canonical":
        from .canonical_spaces import get_spaces

        return [cls(space, label, trials, seed, verbose) for label, space in get_spaces(n, n, seed)]
    if kind == "sylvester":
        from .sylvester_spaces import get_spaces_for

        return [cls(test_space, trials, seed, verbose) for test_space in get_spaces_for(n, seed)]
    from .witt_spaces import get_spaces

    return [cls(space, label, trials, seed, verbose) for label, space in get_spaces(n, n)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nuga.validations")
    parser.add_argument("evaluator", choices=sorted(EVALUATORS) + ["all"] + sorted(SUITES))
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min", dest="min_dimensions", type=int, default=2)
    parser.add_argument("--max", dest="max_dimensions", type=int, default=8)
    parser.add_argument("--all-lines", action="store_true", help="print every result line, not only failures")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if args.evaluator in SUITES:
        bad = SUITES[args.evaluator](args)
        print(f"{args.evaluator}: {bad} unexpected failures")
        return 1 if bad else 0

    names = list(EVALUATORS) if args.evaluator == "all" else [args.evaluator]
    total_failures = 0
    for name in names:
        for n in range(args.min_dimensions, args.max_dimensions + 1):
            lines = failures = 0
            for evaluator in evaluators_for(name, n, args.trials, args.seed, not args.all_lines):
                results = evaluator.run_full_benchmark()
                lines += len(results)
                failures += len(evaluator.failures())
                if args.all_lines:
                    for r in results:
                        print(f"{name} n={n:2d} {'PASS' if r.passed else 'FAIL'} max={r.max_error:10.3e}  {r.name}  [{r.note}]")
            total_failures += failures
            print(f"{name} n={n}: {lines} result lines, {failures} above tolerance", flush=True)
    return 1 if total_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
