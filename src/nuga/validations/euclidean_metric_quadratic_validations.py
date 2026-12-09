"""Port of ``Validations/EuclideanMetricQuadraticValidations.cs``.

Checks that :class:`~nuga.spaces.canonical.CanonicalQuadraticSpace` ("metric" spaces),
:class:`~nuga.spaces.witt.WittQuadraticSpace` and
:class:`~nuga.spaces.sylvester.SylvesterQuadraticSpace` give the same results as
:class:`~nuga.spaces.euclidean.EuclideanQuadraticSpace` for Euclidean signatures, dimensions
2..maxDim. Every check runs 100 trials seeded with ``42 + n`` and uses the C# tolerance
(1e-12, except the gap and geodesic distances for Canonical and Sylvester at 1e-7, and the
bivector ``Exp`` for Canonical and Sylvester at 1e-11).

The C# file has one overload per space type with identical bodies apart from those
tolerances, so each check here is written once and takes the space type's tolerance
overrides. Reporting, Plücker-coordinate k-vector distances and the
absolute-vs-relative classification of misses are shared with
:mod:`~nuga.validations.witt_metric_quadratic_validations`.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.sylvester import SylvesterQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from .witt_metric_quadratic_validations import (
    TRIALS, Report, _dist, _Rand, _run, kvector_distance,
)

DEFAULT_TOLERANCE = 1e-12

# Per-space-type tolerance overrides, by check name (C# overload differences).
_LOOSE = {
    "Subspace: gap distance": 1e-7,
    "Subspace: geodesic distance": 1e-7,
    "Bivector: exp": 1e-11,
}
TOLERANCE_OVERRIDES = {
    "Witt": {},
    "Canonical": _LOOSE,
    "Sylvester": _LOOSE,
}


class _Checker:
    """Binds a report to the tolerance overrides of one space type."""

    def __init__(self, report: Report, overrides: dict):
        self.report = report
        self.overrides = overrides

    def __call__(self, name: str, trial: int, value: Callable[[], float]) -> None:
        self.report.check(name, trial, value, self.overrides.get(name, DEFAULT_TOLERANCE))


def _random_similitude(space, rand: _Rand, n: int):
    return space.random_similitude(rand.generator, rand.get_int32(1, n + 1), rand.get_float64(0.1, 3.1))


def _twin_subspace(space, sub):
    return space.subspace(sub.basis_matrix, sub.weight, True)


def _twin_similitude(space, sim):
    return space.similitude(sim.reflection_vectors_matrix, sim.scaling_factor)


# ------------------------------------------------------------------------------------------------
# Checks (space = Canonical / Witt / Sylvester, es = EuclideanQuadraticSpace)
# ------------------------------------------------------------------------------------------------
def validate_space_unary(space, es, check: _Checker) -> None:
    check("Space: metric matrix", 0, lambda: _dist(space.metric_matrix, es.metric_matrix))
    check("Space: metric matrix inverse", 0, lambda: _dist(space.metric_matrix_inverse, es.metric_matrix_inverse))


def validate_space_binary(space, es, check: _Checker) -> None:
    n = space.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        u = rand.real_vector(n); v = rand.real_vector(n)
        m = rand.real_matrix(n, rand.get_int32(1, n + 1))
        check("Space: metric weighted vector", i, lambda: _dist(
            es.get_metric_weighted_vector(v), space.get_metric_weighted_vector(v)))
        check("Space: metric weighted columns", i, lambda: _dist(
            es.get_metric_weighted_column_vectors(m), space.get_metric_weighted_column_vectors(m)))
        check("Space: metric Gram matrix", i, lambda: _dist(es.get_metric_gram_matrix(m),
                                                            space.get_metric_gram_matrix(m)))
        check("Space: norm squared", i, lambda: es.norm_squared(v) - space.norm_squared(v))
        check("Space: inner product", i, lambda: es.inner_product(u, v) - space.inner_product(u, v))
        check("Space: distance squared", i, lambda: es.distance_squared(u, v) - space.distance_squared(u, v))


def validate_subspace_unary(space, es, check: _Checker) -> None:
    n = space.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        sub1 = es.random_subspace(rand.get_int32(1, n + 1), rand.generator)
        sub2 = _twin_subspace(space, sub1)
        check("Subspace: weighted basis", i, lambda: _dist(sub1.get_weighted_basis_matrix(),
                                                           sub2.get_weighted_basis_matrix()))
        check("Subspace: metric Gram matrix", i, lambda: _dist(sub1.metric_gram_matrix, sub2.metric_gram_matrix))
        check("Subspace: projection matrix", i, lambda: _dist(sub1.get_projection_matrix(),
                                                              sub2.get_projection_matrix()))
        check("Subspace: reflection matrix", i, lambda: _dist(sub1.get_reflection_matrix(),
                                                              sub2.get_reflection_matrix()))
        check("Subspace: reciprocal subspace", i, lambda: kvector_distance(
            sub1.get_reciprocal_subspace(), sub2.get_reciprocal_subspace()))
        check("Subspace: complement", i, lambda: kvector_distance(sub1.complement(), sub2.complement()))


def validate_subspace_binary(space, es, check: _Checker) -> None:
    n = space.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        v = rand.real_vector(n)
        m = rand.real_matrix(n, rand.get_int32(1, n + 1))
        sub1 = es.random_subspace(rand.get_int32(1, n + 1), rand.generator); sub2 = _twin_subspace(space, sub1)
        sub3 = es.random_subspace(rand.get_int32(1, n + 1), rand.generator); sub4 = _twin_subspace(space, sub3)
        check("Subspace: project vector", i, lambda: _dist(sub1.project_vector(v), sub2.project_vector(v)))
        check("Subspace: reflect vector", i, lambda: _dist(sub1.reflect_vector(v), sub2.reflect_vector(v)))
        check("Subspace: inverse projection of vector", i, lambda: kvector_distance(
            sub1.inverse_projection_of_vector(v), sub2.inverse_projection_of_vector(v)))
        check("Subspace: factor out projection of vector", i, lambda: kvector_distance(
            sub1.factor_out_projection_of_vector(v), sub2.factor_out_projection_of_vector(v)))
        check("Subspace: reflect column vectors", i, lambda: _dist(sub1.reflect_column_vectors(m),
                                                                   sub2.reflect_column_vectors(m)))
        check("Subspace: project subspace", i, lambda: kvector_distance(
            sub1.project_subspace(sub3), sub2.project_subspace(sub4)))
        check("Subspace: reject subspace", i, lambda: kvector_distance(
            sub1.reject_subspace(sub3), sub2.reject_subspace(sub4)))
        check("Subspace: reflect subspace", i, lambda: kvector_distance(
            sub1.reflect_subspace(sub3), sub2.reflect_subspace(sub4)))
        check("Subspace: left contraction", i, lambda: kvector_distance(
            sub1.left_contraction(sub3), sub2.left_contraction(sub4)))
        check("Subspace: right contraction", i, lambda: kvector_distance(
            sub1.right_contraction(sub3), sub2.right_contraction(sub4)))
        check("Subspace: outer product", i, lambda: kvector_distance(sub1.ga_op(sub3), sub2.ga_op(sub4)))
        check("Subspace: cross Gram matrix", i, lambda: _dist(sub1.get_cross_gram_matrix(sub3),
                                                              sub2.get_cross_gram_matrix(sub4)))
        check("Subspace: project on hyperplane", i, lambda: kvector_distance(
            sub1.project_on_hyper_plane(v), sub2.project_on_hyper_plane(v)))
        check("Subspace: reflect in hyperplane", i, lambda: kvector_distance(
            sub1.reflect_in_hyper_plane(v), sub2.reflect_in_hyper_plane(v)))
        check("Subspace: reflect in subspace", i, lambda: kvector_distance(
            sub1.reflect_in_subspace(sub3), sub2.reflect_in_subspace(sub4)))
        check("Subspace: gap distance", i, lambda: sub1.get_gap_distance(sub3) - sub2.get_gap_distance(sub4))
        check("Subspace: geodesic distance", i, lambda: sub1.get_geodesic_distance(sub3)
              - sub2.get_geodesic_distance(sub4))


def validate_similitude_unary(space, es, check: _Checker) -> None:
    n = space.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        sim1 = _random_similitude(es, rand, n); sim2 = _twin_similitude(space, sim1)
        check("Similitude: similarity matrix", i, lambda: _dist(sim1.get_similarity_matrix(),
                                                                sim2.get_similarity_matrix()))
        check("Similitude: isometry matrix", i, lambda: _dist(sim1.get_isometry_matrix(),
                                                              sim2.get_isometry_matrix()))
        check("Similitude: inverse", i, lambda: _dist(sim1.get_inverse().get_isometry_matrix(),
                                                      sim2.get_inverse().get_isometry_matrix()))
        if sim1.is_proper_rotation:
            check("Similitude: logarithm", i, lambda: _dist(sim1.get_logarithm_matrix(),
                                                            sim2.get_logarithm_matrix()))


def validate_similitude_binary(space, es, check: _Checker) -> None:
    n = space.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        v = rand.real_vector(n)
        m = rand.orthogonal_matrix(n, rand.get_int32(1, n + 1))
        w = rand.get_float64(-3, 3)
        sub1 = es.subspace(m, w, True); sub2 = space.subspace(m, w, True)
        sim1 = _random_similitude(es, rand, n); sim2 = _twin_similitude(space, sim1)
        sim3 = _random_similitude(es, rand, n); sim4 = _twin_similitude(space, sim3)
        check("Similitude: reflect in hyperplane", i, lambda: _dist(
            sim1.reflect_in_hyperplane(v).get_similarity_matrix(), sim2.reflect_in_hyperplane(v).get_similarity_matrix()))
        check("Similitude: reflect in subspace", i, lambda: _dist(
            sim1.reflect_in_subspace(sub1).get_similarity_matrix(),
            sim2.reflect_in_subspace(sub2).get_similarity_matrix()))
        check("Similitude: compose", i, lambda: _dist(sim1.compose(sim3).get_similarity_matrix(),
                                                      sim2.compose(sim4).get_similarity_matrix()))


def validate_similitude_map(space, es, check: _Checker) -> None:
    n = space.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        v = rand.real_vector(n)
        m = rand.real_matrix(n, 20)
        b = rand.skew_matrix(n)
        sim1 = _random_similitude(es, rand, n)
        sub1 = es.random_subspace(rand.get_int32(0, n + 1), rand.generator)
        biv1 = es.bivector_from_coefficients_matrix(b)
        mapped1 = _random_similitude(es, rand, n)
        sim2 = _twin_similitude(space, sim1)
        sub2 = _twin_subspace(space, sub1)
        biv2 = space.bivector_from_coefficients_matrix(b)
        mapped2 = _twin_similitude(space, mapped1)
        check("Similitude map: vector", i, lambda: _dist(sim1.map_vector(v), sim2.map_vector(v)))
        check("Similitude map: column vectors", i, lambda: _dist(sim1.map_column_vectors(m),
                                                                 sim2.map_column_vectors(m)))
        check("Similitude map: subspace", i, lambda: _dist(sim1.map_subspace(sub1).get_weighted_basis_matrix(),
                                                           sim2.map_subspace(sub2).get_weighted_basis_matrix()))
        check("Similitude map: bivector", i, lambda: _dist(sim1.map_bivector(biv1).coefficients_matrix,
                                                           sim2.map_bivector(biv2).coefficients_matrix))
        check("Similitude map: similitude", i, lambda: _dist(
            sim1.map_similitude(mapped1).get_similarity_matrix(), sim2.map_similitude(mapped2).get_similarity_matrix()))
        check("Similitude map: reflect in hyperplane", i, lambda: _dist(
            sim1.reflect_in_hyperplane(v).get_similarity_matrix(), sim2.reflect_in_hyperplane(v).get_similarity_matrix()))
        check("Similitude map: reflect in subspace", i, lambda: _dist(
            sim1.reflect_in_subspace(sub1).get_similarity_matrix(),
            sim2.reflect_in_subspace(sub2).get_similarity_matrix()))


def validate_bivector_unary(space, es, check: _Checker) -> None:
    n = space.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        b = rand.skew_matrix(n) * 0.05
        biv1 = es.bivector_from_coefficients_matrix(b); biv2 = space.bivector_from_coefficients_matrix(b)
        check("Bivector: norm squared", i, lambda: biv1.norm_squared() - biv2.norm_squared())
        check("Bivector: isometry generator", i, lambda: _dist(biv1.get_isometry_generator_matrix(),
                                                               biv2.get_isometry_generator_matrix()))
        check("Bivector: 2-form matrix", i, lambda: _dist(biv1.get_2form_matrix(), biv2.get_2form_matrix()))
        check("Bivector: exp as matrix", i, lambda: _dist(biv1.exp_as_matrix(), biv2.exp_as_matrix()))
        check("Bivector: exp", i, lambda: _dist(biv1.exp().get_isometry_matrix(), biv2.exp().get_isometry_matrix()))


def validate_bivector_binary(space, es, check: _Checker) -> None:
    n = space.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        v = rand.real_vector(n)
        b1 = rand.skew_matrix(n) * 0.05; b2 = rand.skew_matrix(n) * 0.05
        biv1 = es.bivector_from_coefficients_matrix(b1); biv2 = es.bivector_from_coefficients_matrix(b2)
        biv3 = space.bivector_from_coefficients_matrix(b1); biv4 = space.bivector_from_coefficients_matrix(b2)
        check("Bivector: inner product", i, lambda: biv1.inner_product(biv2) - biv3.inner_product(biv4))
        check("Bivector: metric distance", i, lambda: biv1.metric_distance_to(biv2) - biv3.metric_distance_to(biv4))
        check("Bivector: commutator", i, lambda: _dist(biv1.commutator(biv2).coefficients_matrix,
                                                       biv3.commutator(biv4).coefficients_matrix))
        check("Bivector: apply matrix", i, lambda: _dist(biv1.apply_matrix(v), biv3.apply_matrix(v)))
        check("Bivector: left contraction with vector", i, lambda: _dist(
            biv1.left_contraction_with_vector(v), biv3.left_contraction_with_vector(v)))
        check("Bivector: right contraction with vector", i, lambda: _dist(
            biv1.right_contraction_with_vector(v), biv3.right_contraction_with_vector(v)))


def validate_bivector_map(space, es, check: _Checker) -> None:
    n = space.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        v = rand.real_vector(n)
        b = rand.skew_matrix(n) * 0.05
        map_matrix = rand.real_matrix(n, n)
        biv1 = es.bivector_from_coefficients_matrix(b); biv2 = space.bivector_from_coefficients_matrix(b)
        sim1 = _random_similitude(es, rand, n); sim2 = _twin_similitude(space, sim1)
        sub1 = es.random_subspace(rand.get_int32(0, n + 1), rand.generator); sub2 = _twin_subspace(space, sub1)
        check("Bivector map: matrix", i, lambda: _dist(biv1.map_using(map_matrix).coefficients_matrix,
                                                       biv2.map_using(map_matrix).coefficients_matrix))
        check("Bivector map: similitude", i, lambda: _dist(biv1.map_using(sim1).coefficients_matrix,
                                                           biv2.map_using(sim2).coefficients_matrix))
        check("Bivector map: reflect in hyperplane", i, lambda: _dist(
            biv1.reflect_in_hyperplane(v).coefficients_matrix, biv2.reflect_in_hyperplane(v).coefficients_matrix))
        check("Bivector map: reflect in subspace", i, lambda: _dist(
            biv1.reflect_in_subspace(sub1).coefficients_matrix, biv2.reflect_in_subspace(sub2).coefficients_matrix))


ALL_VALIDATIONS = [
    validate_space_unary,
    validate_space_binary,
    validate_subspace_unary,
    validate_subspace_binary,
    validate_similitude_unary,
    validate_similitude_binary,
    validate_similitude_map,
    validate_bivector_unary,
    validate_bivector_binary,
    validate_bivector_map,
]


# ------------------------------------------------------------------------------------------------
# Drivers
# ------------------------------------------------------------------------------------------------
_SPACE_TYPES = {
    "Canonical": ("Euclidean Metric Space", CanonicalQuadraticSpace.euclidean, "Euclidean MetricSpace"),
    "Witt": ("Euclidean WittSpace", WittQuadraticSpace.euclidean, "Euclidean WittSpace"),
    "Sylvester": ("Euclidean Quadratic Space", SylvesterQuadraticSpace.euclidean, "Euclidean Quadratic"),
}


def get_spaces(kind: str, max_dim: int = 12) -> list:
    name, factory, _ = _SPACE_TYPES[kind]
    return [(name, factory(n)) for n in range(2, max_dim + 1)]


def _validate_kind(kind: str, max_dim: int, out, validations) -> Report:
    validations = ALL_VALIDATIONS if validations is None else validations
    overrides = TOLERANCE_OVERRIDES[kind]

    def run_one(r, space):
        es = EuclideanQuadraticSpace.euclidean(space.dimensions, space.tolerances)
        check = _Checker(r, overrides)
        for v in validations:
            v(space, es, check)

    configs = [(f"{name} (n={space.dimensions})", space.dimensions, (space,))
               for name, space in get_spaces(kind, max_dim)]
    return _run(_SPACE_TYPES[kind][2], configs, run_one, out)


def validate_all_metric_spaces(max_dim: int = 12, out: Callable[[str], None] = print, validations=None) -> Report:
    return _validate_kind("Canonical", max_dim, out, validations)


def validate_all_witt_spaces(max_dim: int = 12, out: Callable[[str], None] = print, validations=None) -> Report:
    return _validate_kind("Witt", max_dim, out, validations)


def validate_all_quadratic_spaces(max_dim: int = 12, out: Callable[[str], None] = print,
                                  validations=None) -> Report:
    return _validate_kind("Sylvester", max_dim, out, validations)


def validate_all(max_dim: int = 12, raise_on_failure: bool = True,
                 out: Callable[[str], None] = print) -> list[Report]:
    """``ValidateAll``: metric (Canonical), Witt and quadratic (Sylvester) spaces, in that order."""
    reports = [validate_all_metric_spaces(max_dim, out),
               validate_all_witt_spaces(max_dim, out),
               validate_all_quadratic_spaces(max_dim, out)]
    failures = [f for r in reports for f in r.unexpected_failures]
    exceptions = [e for r in reports for e in r.exceptions]
    if raise_on_failure and (failures or exceptions):
        first = failures[0] if failures else exceptions[0]
        raise AssertionError(f"{len(failures)} failed comparisons, {len(exceptions)} exceptions; first: {first}")
    return reports


if __name__ == "__main__":  # pragma: no cover
    validate_all()
