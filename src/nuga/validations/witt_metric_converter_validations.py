"""Port of ``Validations/WittMetricConverterValidations.cs``: round-trip accuracy of
:class:`~nuga.converters.WittMetricConverter` on vectors, column matrices, subspaces,
bivectors, similitudes and bivector exponentials, plus similarity-matrix factorisation.

As in C#, :func:`validate_all` runs only the bivector-exponential check (the others are
commented out there); ``validate_all(checks="all")`` runs every check. Each check returns
its statistics so tests can assert on them.

``rand.GetMathNetRealVector(n, w)`` (GAFL extension) is reproduced as a uniform [-1, 1]
vector scaled by ``w``; ``DataStatistics.ToString`` as a min / median / max / outlier row.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..converters.witt_metric import WittMetricConverter
from ..spaces.euclidean import EuclideanQuadraticSpace
from .random import CsRandom
from .statistics import DataStatistics

TRIALS = 100


def _fro(m) -> float:
    return float(np.linalg.norm(np.asarray(m, dtype=float)))


def header_string(label: str) -> str:
    return f"{label:<40} | {'Min':>12} | {'Median':>12} | {'Max':>12} | {'Outliers':>12}"


def stats_string(stats: DataStatistics, label: str) -> str:
    return (f"{label:<40} | {stats.get_min():12.5E} | {stats.get_median():12.5E} | {stats.get_max():12.5E} | "
            f"{stats.get_modified_z_score_outlier_ratio():12.5E}")


class _Rand(CsRandom):
    def get_float64(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.next_double()

    def get_int32(self, lo: int, hi: int) -> int:
        return self.next_in(lo, hi)


def _rand(converter: WittMetricConverter) -> _Rand:
    return _Rand(converter.dimensions + 42)


def validate_vectors(converter: WittMetricConverter, out: Callable[[str], None] = print):
    n, rand = converter.dimensions, _rand(converter)
    wmw, mwm = DataStatistics(), DataStatistics()
    for _ in range(TRIALS):
        v1 = rand.real_vector(n) * rand.get_float64(-2, 2)
        v2 = rand.real_vector(n) * rand.get_float64(-2, 2)
        wmw.add(np.linalg.norm(converter.metric_to_witt_vector(converter.witt_to_metric_vector(v1)) - v1))
        mwm.add(np.linalg.norm(converter.witt_to_metric_vector(converter.metric_to_witt_vector(v2)) - v2))
    out(stats_string(wmw, "Witt-Diag-Witt Vectors"))
    out(stats_string(mwm, "Diag-Witt-Diag Vectors"))
    return wmw, mwm


def validate_column_vectors(converter: WittMetricConverter, out: Callable[[str], None] = print):
    n, rand = converter.dimensions, _rand(converter)
    wmw, mwm = DataStatistics(), DataStatistics()
    for _ in range(TRIALS):
        v1 = rand.generator.uniform(-2, 2, (n, rand.get_int32(2, 50)))
        v2 = rand.generator.uniform(-2, 2, (n, rand.get_int32(2, 50)))
        wmw.add(_fro(converter.metric_to_witt_column_vectors(converter.witt_to_metric_column_vectors(v1)) - v1))
        mwm.add(_fro(converter.witt_to_metric_column_vectors(converter.metric_to_witt_column_vectors(v2)) - v2))
    out(stats_string(wmw, "Witt-Diag-Witt Column Vectors"))
    out(stats_string(mwm, "Diag-Witt-Diag Column Vectors"))
    return wmw, mwm


def validate_subspaces(converter: WittMetricConverter, out: Callable[[str], None] = print):
    n, rand = converter.dimensions, _rand(converter)
    ws, ds = converter.base_witt_space, converter.base_metric_space
    wmw, mwm = DataStatistics(), DataStatistics()
    for _ in range(TRIALS):
        v1 = ws.random_subspace(rand.get_int32(0, n + 1), rand.generator, -2, 2)
        v2 = ds.random_subspace(rand.get_int32(0, n + 1), rand.generator, -2, 2)
        wmw.add(v1.get_blade_distance(converter.metric_to_witt_subspace(converter.witt_to_metric_subspace(v1))))
        mwm.add(v2.get_blade_distance(converter.witt_to_metric_subspace(converter.metric_to_witt_subspace(v2))))
    out(stats_string(wmw, "Witt-Diag-Witt Subspace"))
    out(stats_string(mwm, "Diag-Witt-Diag Subspace"))
    return wmw, mwm


def validate_bivectors(converter: WittMetricConverter, out: Callable[[str], None] = print):
    rand = _rand(converter)
    ws, ds = converter.base_witt_space, converter.base_metric_space
    wmw, mwm = DataStatistics(), DataStatistics()
    for _ in range(TRIALS):
        v1 = ws.random_bivector(rand.generator, -2, 2)
        v2 = ds.random_bivector(rand.generator, -2, 2)
        wmw.add(v1.get_distance_to(converter.metric_to_witt_bivector(converter.witt_to_metric_bivector(v1))))
        mwm.add(v2.get_distance_to(converter.witt_to_metric_bivector(converter.metric_to_witt_bivector(v2))))
    out(stats_string(wmw, "Witt-Diag-Witt Bivector"))
    out(stats_string(mwm, "Diag-Witt-Diag Bivector"))
    return wmw, mwm


def _random_similitude(space, rand: _Rand, n: int):
    return space.random_similitude(rand.generator, rand.get_int32(1, n + 1), rand.get_float64(0.25, 1.25))


def validate_similitudes(converter: WittMetricConverter, out: Callable[[str], None] = print):
    n, rand = converter.dimensions, _rand(converter)
    ws, ds = converter.base_witt_space, converter.base_metric_space
    wmw, mwm = DataStatistics(), DataStatistics()
    for _ in range(TRIALS):
        v1 = _random_similitude(ws, rand, n)
        v2 = _random_similitude(ds, rand, n)
        rt1 = converter.metric_to_witt_similitude(converter.witt_to_metric_similitude(v1))
        rt2 = converter.witt_to_metric_similitude(converter.metric_to_witt_similitude(v2))
        wmw.add(_fro(v1.get_similarity_matrix() - rt1.get_similarity_matrix()))
        mwm.add(_fro(v2.get_similarity_matrix() - rt2.get_similarity_matrix()))
    out(stats_string(wmw, "Witt-Diag-Witt Similitude"))
    out(stats_string(mwm, "Diag-Witt-Diag Similitude"))
    return wmw, mwm


def validate_similitude_matrices(converter: WittMetricConverter, out: Callable[[str], None] = print):
    n, rand = converter.dimensions, _rand(converter)
    ws, ds = converter.base_witt_space, converter.base_metric_space
    wmw, mwm = DataStatistics(), DataStatistics()
    for _ in range(TRIALS):
        v1 = _random_similitude(ws, rand, n).get_similarity_matrix()
        v2 = ws.similitude_from_similarity_matrix(v1).get_similarity_matrix()
        v3 = _random_similitude(ds, rand, n).get_similarity_matrix()
        v4 = ds.similitude_from_similarity_matrix(v3).get_similarity_matrix()
        wmw.add(_fro(v1 - v2))
        mwm.add(_fro(v3 - v4))
    out(stats_string(wmw, "Witt Mat-Sim-Mat Similitude"))
    out(stats_string(mwm, "Diag Mat-Sim-Mat Similitude"))
    return wmw, mwm


def validate_euclidean_similitude_matrices(converter: WittMetricConverter, out: Callable[[str], None] = print):
    if not converter.base_metric_space.is_euclidean:
        return None
    n, rand = converter.dimensions, _rand(converter)
    ws, ds = converter.base_witt_space, converter.base_metric_space
    es = EuclideanQuadraticSpace.euclidean(n, ws.tolerances)
    stats = [DataStatistics(), DataStatistics(), DataStatistics()]
    for _ in range(TRIALS):
        for space, s in zip((ws, ds, es), stats):
            m = _random_similitude(space, rand, n).get_similarity_matrix()
            s.add(_fro(m - space.similitude_from_similarity_matrix(m).get_similarity_matrix()))
    for label, s in zip(("Witt Similitude Matrix", "Diag Similitude Matrix", "Eucl Similitude Matrix"), stats):
        out(stats_string(s, label))
    return tuple(stats)


def validate_quadratic_space_matrices(converter: WittMetricConverter, out: Callable[[str], None] = print) -> float:
    diff = _fro(converter.base_witt_space.metric_matrix - converter.base_quadratic_space.metric_matrix)
    out(f"Witt-Quadratic metric matrix difference norm: {diff:.5G}")
    return diff


def validate_bivector_exp(converter: WittMetricConverter, out: Callable[[str], None] = print):
    rand = _rand(converter)
    ws = converter.base_witt_space
    wmw, mwm = DataStatistics(), DataStatistics()
    for _ in range(TRIALS):
        biv1 = ws.random_bivector(rand.generator, -2, 2).normalize() / 2
        biv2 = converter.witt_to_metric_bivector(biv1)
        exp1, exp2 = biv1.exp_as_matrix(), biv2.exp_as_matrix()
        wmw.add(_fro(exp1 - converter.metric_to_witt_matrix(exp2)))
        mwm.add(_fro(converter.witt_to_metric_matrix(exp1) - exp2))
    out(stats_string(wmw, "Witt Bivector Exp"))
    out(stats_string(mwm, "Diag Bivector Exp"))
    return wmw, mwm


ALL_CHECKS = (
    validate_quadratic_space_matrices,
    validate_vectors,
    validate_column_vectors,
    validate_subspaces,
    validate_bivectors,
    validate_similitudes,
    validate_similitude_matrices,
    validate_euclidean_similitude_matrices,
    validate_bivector_exp,
)


def get_spaces(max_dim: int = 12) -> list[tuple[str, WittMetricConverter]]:
    configs = [("Euclidean", WittMetricConverter.euclidean(n)) for n in range(2, max_dim + 1)]
    configs += [("Minkowski", WittMetricConverter.minkowski(n)) for n in range(4, max_dim + 1)]
    configs += [(f"Witt({n - 2},2)", WittMetricConverter.witt(n - 2, 2)) for n in range(4, max_dim + 1)]
    configs += [(f"Witt({n - 3},3)", WittMetricConverter.witt(n - 3, 3)) for n in range(6, max_dim + 1)]
    return configs


def validate_all(max_dim: int = 12, checks="default", out: Callable[[str], None] = print) -> dict:
    """``checks``: ``"default"`` (only the bivector exponential, as in C#), ``"all"`` or a list of check functions.
    Returns ``{(space name, p, q): {check name: result}}``."""
    if checks == "default":
        checks = (validate_bivector_exp,)
    elif checks == "all":
        checks = ALL_CHECKS
    out("Starting WittSpace validations...")
    results: dict = {}
    for name, converter in get_spaces(max_dim):
        space = converter.base_witt_space
        out(f"Validating {name} space (dim={space.dimensions}, p={space.positive_dimensions}, "
            f"q={space.negative_dimensions})")
        out("")
        out(header_string("Validation"))
        key = (name, space.positive_dimensions, space.negative_dimensions)
        results[key] = {}
        for check in checks:
            results[key][check.__name__] = check(converter, out)
        out(f"  {name} (p={space.positive_dimensions}, q={space.negative_dimensions}) validation passed.")
        out("")
    out("All WittSpace validations passed.")
    out("----------------------------------------------")
    out("")
    return results
