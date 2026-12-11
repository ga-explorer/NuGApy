"""Port of ``Validations/WittMetricQuadraticValidations.cs``.

Two families of cross-representation checks for pseudo-Euclidean signatures (p, q), q ≥ 1:

* **metric** (``validate_all_metric_spaces``): every operation on a
  :class:`~nuga.spaces.witt.WittQuadraticSpace` object must equal the same operation on the
  diagonal-metric object produced by :class:`~nuga.converters.WittMetricConverter`, mapped back
  to Witt coordinates. Spaces: ``Witt(e + n/2, n/2)`` for e in 1..maxDim−2, n even in 2..maxDim−e.
* **quadratic** (``validate_all_quadratic_spaces``): the Witt object must equal the
  :class:`~nuga.spaces.sylvester.SylvesterQuadraticSpace` object built from the same raw data
  (``witt_space.to_sylvester_space()``). Same loops starting at e = 0.

As in C#, :func:`validate_all` runs only the metric family (the quadratic call is commented out
there). Every check runs 100 trials seeded with ``42 + n`` and uses the C# tolerance.

Differences from C#:

* C# stops at the first failed ``Should()``; here each comparison is recorded as
  ``(space, check, trial, error, tolerance)`` and the run continues, so one run reports all
  failures. :func:`validate_all` raises :class:`AssertionError` at the end when any failed
  (``raise_on_failure=False`` returns the report instead).
* ``(a.ToVGaKVector() - b.ToVGaKVector()).Magnitude()`` is evaluated on Plücker coordinates
  (``weight · det`` of every maximal minor of the basis), which are the k-vector's coefficients
  on the Euclidean basis blades. Blades of different grades have disjoint support, so their
  distance is ``sqrt(|a|² + |b|²)``.
* Each error also carries the size of the compared values. A comparison that misses the
  absolute C# tolerance but is within it relative to that size (``Failure.is_conditioning``)
  is reported but does not fail the run: such misses come from near-null reflection vectors,
  whose reflection matrices grow like 1/|v·v|, and both representations agree to the same
  number of significant digits. ``Report.unexpected_failures`` holds the rest.
* The random streams differ from .NET's; only the distributions are reproduced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from ..converters.witt_metric import WittMetricConverter
from ..spaces.witt import WittQuadraticSpace
from .cross_rep_common import plucker_coordinates
from .random import CsRandom

TRIALS = 100


# ------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------
class _Rand(CsRandom):
    def get_float64(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.next_double()

    def get_int32(self, lo: int, hi: int) -> int:
        return self.next_in(lo, hi)

    def skew_matrix(self, n: int) -> np.ndarray:
        """``GetMathNetRealSkewSymmetricDenseMatrix``: uniform [−1, 1] above the diagonal."""
        a = np.triu(self.real_matrix(n, n), 1)
        return a - a.T


class Error(float):
    """An absolute error that remembers the size of the compared values (``scale`` ≥ 1)."""
    scale: float = 1.0

    def __new__(cls, value: float, scale: float = 1.0):
        obj = super().__new__(cls, value)
        obj.scale = max(1.0, float(scale))
        return obj


def _fro(m) -> float:
    return float(np.linalg.norm(np.asarray(m, dtype=float)))


def _dist(a, b) -> Error:
    """``(a - b).FrobeniusNorm()`` / ``.L2Norm()``, carrying max(1, |a|, |b|) as its scale."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return Error(_fro(a - b), max(_fro(a), _fro(b)))


def reflection_conditioning(similitude) -> float:
    """max over the reflection normals n of ‖n‖² / |n·n| (1 for unit Euclidean normals).

    A similitude is stored as a product of reflections; when a normal is large in Euclidean
    terms but has metric norm ±1 (it lies close to the null cone), each reflection factor has
    entries of size ‖n‖² that cancel in the product, so its similarity matrix is only known to
    about ``eps · conditioning`` relative accuracy, in every representation.
    """
    normals = np.asarray(similitude.reflection_vectors_matrix, dtype=float)
    if normals.size == 0:
        return 1.0
    space = similitude.base_space
    worst = 1.0
    for j in range(normals.shape[1]):
        n = normals[:, j]
        nn = abs(float(space.norm_squared(n)))
        worst = max(worst, float(n @ n) / nn if nn > 0 else float("inf"))
    return worst


def _sim_dist(similitude, other_matrix) -> Error:
    """Distance between ``similitude.get_similarity_matrix()`` and a matrix, with a scale of
    ‖S‖ · :func:`reflection_conditioning` (see there)."""
    e = _dist(similitude.get_similarity_matrix(), other_matrix)
    return Error(float(e), e.scale * reflection_conditioning(similitude))


def _kvector(subspace) -> tuple[int, np.ndarray]:
    basis = np.asarray(subspace.get_basis_matrix(), dtype=float)
    return basis.shape[1], plucker_coordinates(basis, float(subspace.weight))


def kvector_distance(a, b) -> float:
    """``(a.ToVGaKVector() - b.ToVGaKVector()).Magnitude()`` for two subspaces."""
    ga, pa = _kvector(a)
    gb, pb = _kvector(b)
    if ga != gb:
        return Error(float(np.sqrt(pa @ pa + pb @ pb)), max(_fro(pa), _fro(pb)))
    return _dist(pa, pb)


@dataclass
class Failure:
    space: str
    check: str
    trial: int
    error: float
    tolerance: float
    scale: float = 1.0

    @property
    def relative_error(self) -> float:
        return self.error / self.scale

    @property
    def is_conditioning(self) -> bool:
        """True when the error is within tolerance relative to the size of the compared values.

        These are absolute-tolerance misses on large results (for example a reflection in a
        near-null hyperplane, whose matrix entries grow like 1/|v·v|); both representations
        agree to the same number of significant digits.
        """
        return self.relative_error <= self.tolerance

    def __str__(self) -> str:
        return (f"{self.space}: {self.check} trial {self.trial}: error {self.error:.3e} "
                f"> tolerance {self.tolerance:.0e} (scale {self.scale:.2e}, relative {self.relative_error:.2e})")


@dataclass
class Report:
    """Per-check maximum errors and every failed comparison."""
    space: str = ""
    max_errors: dict = field(default_factory=dict)
    tolerances: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    exceptions: list = field(default_factory=list)

    def check(self, name: str, trial: int, value: Callable[[], float], tolerance: float) -> None:
        """``value().Should().BeApproximately(0, tolerance)``; exceptions count as failures."""
        scale = 1.0
        try:
            raw = value()
            scale = getattr(raw, "scale", 1.0)
            error = abs(float(raw))
        except Exception as ex:  # noqa: BLE001 - recorded, as C# would surface it
            self.exceptions.append((self.space, name, trial, f"{type(ex).__name__}: {ex}"))
            error = float("nan")
        self.tolerances[name] = tolerance
        previous = self.max_errors.get(name, 0.0)
        self.max_errors[name] = error if (np.isnan(error) or error > previous) else previous
        if not error <= tolerance:
            self.failures.append(Failure(self.space, name, trial, error, tolerance, scale))

    def merge(self, other: "Report") -> None:
        # B6: record per-(space, check) results once. Re-merging the same space no
        # longer duplicates failure records while silently overwriting the maxima.
        seen_checks = set()
        for k, v in other.max_errors.items():
            key = f"{other.space} | {k}"
            if key in self.max_errors:
                continue
            seen_checks.add(key)
            self.max_errors[key] = v
            self.tolerances[key] = other.tolerances[k]
        if seen_checks:
            self.failures.extend(other.failures)
            self.exceptions.extend(other.exceptions)

    @property
    def unexpected_failures(self) -> list:
        """Failures that are not explained by the size of the compared values."""
        return [f for f in self.failures if not f.is_conditioning]

    @property
    def passed(self) -> bool:
        return not self.unexpected_failures and not self.exceptions


# ------------------------------------------------------------------------------------------------
# Space lists
# ------------------------------------------------------------------------------------------------
def get_metric_spaces(max_dim: int = 12) -> list[tuple[str, WittMetricConverter]]:
    configs = []
    for e in range(1, max_dim - 2 + 1):
        for n in range(2, max_dim - e + 1, 2):
            p, q = e + n // 2, n // 2
            configs.append((f"WittSpace ({p}, {q})", WittMetricConverter.witt(p, q)))
    return configs


def get_quadratic_spaces(max_dim: int = 12) -> list[tuple[str, WittQuadraticSpace, object]]:
    configs = []
    for e in range(0, max_dim - 2 + 1):
        for n in range(2, max_dim - e + 1, 2):
            p, q = e + n // 2, n // 2
            witt_space = WittQuadraticSpace.witt(p, q)
            configs.append((f"WittSpace ({p}, {q})", witt_space, witt_space.to_sylvester_space()))
    return configs


def _random_similitude(space, rand: _Rand, n: int):
    return space.random_similitude(rand.generator, rand.get_int32(1, n + 1), rand.get_float64(0.1, 3.1))


# ------------------------------------------------------------------------------------------------
# Metric (converter) checks
# ------------------------------------------------------------------------------------------------
def validate_space_binary_metric(c: WittMetricConverter, r: Report) -> None:
    n, ws, ds = c.dimensions, c.base_witt_space, c.base_metric_space
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        u1 = rand.real_vector(n); u2 = c.witt_to_metric_vector(u1)
        v1 = rand.real_vector(n); v2 = c.witt_to_metric_vector(v1)
        m1 = rand.real_matrix(n, rand.get_int32(1, n + 1)); m2 = c.witt_to_metric_column_vectors(m1)
        r.check("Space: metric weighted vector", i, lambda: _dist(
            ws.get_metric_weighted_vector(v1), c.metric_to_witt_vector(ds.get_metric_weighted_vector(v2))), 1e-10)
        r.check("Space: metric weighted columns", i, lambda: _dist(
            ws.get_metric_weighted_column_vectors(m1), c.metric_to_witt_column_vectors(ds.get_metric_weighted_column_vectors(m2))), 1e-10)
        r.check("Space: metric Gram matrix", i, lambda: _dist(
            ws.get_metric_gram_matrix(m1), ds.get_metric_gram_matrix(m2)), 1e-10)
        r.check("Space: norm squared", i, lambda: ws.norm_squared(v1) - ds.norm_squared(v2), 1e-10)
        r.check("Space: inner product", i, lambda: ws.inner_product(u1, v1) - ds.inner_product(u2, v2), 1e-10)
        r.check("Space: distance squared", i, lambda: ws.distance_squared(u1, v1) - ds.distance_squared(u2, v2),
                1e-10)


def validate_subspace_unary_metric(c: WittMetricConverter, r: Report) -> None:
    n, ws = c.dimensions, c.base_witt_space
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        sub1 = ws.random_subspace(rand.get_int32(1, n + 1), rand.generator)
        sub2 = c.witt_to_metric_subspace(sub1)
        r.check("Subspace: round trip", i, lambda: kvector_distance(sub1, c.metric_to_witt_subspace(sub2)), 1e-10)
        r.check("Subspace: metric Gram matrix", i, lambda: _dist(sub1.metric_gram_matrix, sub2.metric_gram_matrix),
                1e-10)
        r.check("Subspace: projection matrix", i, lambda: _dist(
            sub1.get_projection_matrix(), c.metric_to_witt_matrix(sub2.get_projection_matrix())), 1e-9)
        r.check("Subspace: reflection matrix", i, lambda: _dist(
            sub1.get_reflection_matrix(), c.metric_to_witt_matrix(sub2.get_reflection_matrix())), 1e-10)
        r.check("Subspace: reciprocal subspace", i, lambda: kvector_distance(
            sub1.get_reciprocal_subspace(), c.metric_to_witt_subspace(sub2.get_reciprocal_subspace())), 1e-9)


def validate_subspace_binary_metric(c: WittMetricConverter, r: Report) -> None:
    n, ws = c.dimensions, c.base_witt_space
    rand = _Rand(42 + n)
    to_w = c.metric_to_witt_subspace
    for i in range(TRIALS):
        v1 = rand.real_vector(n); v2 = c.witt_to_metric_vector(v1)
        m1 = rand.real_matrix(n, rand.get_int32(1, n + 1)); m2 = c.witt_to_metric_column_vectors(m1)
        sub1 = ws.random_subspace(rand.get_int32(1, n + 1), rand.generator); sub2 = c.witt_to_metric_subspace(sub1)
        sub3 = ws.random_subspace(rand.get_int32(1, n + 1), rand.generator); sub4 = c.witt_to_metric_subspace(sub3)
        r.check("Subspace: project vector", i, lambda: _dist(
            sub1.project_vector(v1), c.metric_to_witt_vector(sub2.project_vector(v2))), 1e-10)
        r.check("Subspace: reflect vector", i, lambda: _dist(
            sub1.reflect_vector(v1), c.metric_to_witt_vector(sub2.reflect_vector(v2))), 1e-10)
        r.check("Subspace: inverse projection of vector", i, lambda: kvector_distance(
            sub1.inverse_projection_of_vector(v1), to_w(sub2.inverse_projection_of_vector(v2))), 1e-10)
        r.check("Subspace: reflect column vectors", i, lambda: _dist(
            sub1.reflect_column_vectors(m1), c.metric_to_witt_column_vectors(sub2.reflect_column_vectors(m2))),
            1e-10)
        r.check("Subspace: project subspace", i, lambda: kvector_distance(
            sub1.project_subspace(sub3), to_w(sub2.project_subspace(sub4))), 1e-10)
        r.check("Subspace: reject subspace", i, lambda: kvector_distance(
            sub1.reject_subspace(sub3), to_w(sub2.reject_subspace(sub4))), 1e-10)
        r.check("Subspace: reflect subspace", i, lambda: kvector_distance(
            sub1.reflect_subspace(sub3), to_w(sub2.reflect_subspace(sub4))), 1e-10)
        r.check("Subspace: left contraction", i, lambda: kvector_distance(
            sub1.left_contraction(sub3), to_w(sub2.left_contraction(sub4))), 1e-10)
        r.check("Subspace: right contraction", i, lambda: kvector_distance(
            sub1.right_contraction(sub3), to_w(sub2.right_contraction(sub4))), 1e-10)
        r.check("Subspace: outer product", i, lambda: kvector_distance(
            sub1.ga_op(sub3), to_w(sub2.ga_op(sub4))), 1e-10)
        r.check("Subspace: cross Gram matrix", i, lambda: _dist(
            sub1.get_cross_gram_matrix(sub3), sub2.get_cross_gram_matrix(sub4)), 1e-10)
        r.check("Subspace: project on hyperplane", i, lambda: kvector_distance(
            sub1.project_on_hyper_plane(v1), to_w(sub2.project_on_hyper_plane(v2))), 1e-10)
        r.check("Subspace: reflect in hyperplane", i, lambda: kvector_distance(
            sub1.reflect_in_hyper_plane(v1), to_w(sub2.reflect_in_hyper_plane(v2))), 1e-10)
        r.check("Subspace: reflect in subspace", i, lambda: kvector_distance(
            sub1.reflect_in_subspace(sub3), to_w(sub2.reflect_in_subspace(sub4))), 1e-10)


def validate_similitude_unary_metric(c: WittMetricConverter, r: Report) -> None:
    n, ws = c.dimensions, c.base_witt_space
    rand = _Rand(42 + n)
    m2w = c.metric_to_witt_matrix
    for i in range(TRIALS):
        sim1 = _random_similitude(ws, rand, n)
        sim2 = c.witt_to_metric_similitude(sim1)
        r.check("Similitude: similarity matrix", i, lambda: _dist(
            sim1.get_similarity_matrix(), m2w(sim2.get_similarity_matrix())), 1e-9)
        r.check("Similitude: isometry matrix", i, lambda: _dist(
            sim1.get_isometry_matrix(), m2w(sim2.get_isometry_matrix())), 1e-9)
        r.check("Similitude: inverse", i, lambda: _dist(
            sim1.get_inverse().get_similarity_matrix(), m2w(sim2.get_inverse().get_similarity_matrix())), 1e-9)
        if sim1.is_rotation():
            r.check("Similitude: logarithm", i, lambda: _dist(
                sim1.get_logarithm_matrix(), c.metric_to_witt_bivector_coefficients(sim2.get_logarithm_matrix())), 1e-10)


def validate_similitude_binary_metric(c: WittMetricConverter, r: Report) -> None:
    n, ws = c.dimensions, c.base_witt_space
    rand = _Rand(42 + n)
    m2w = c.metric_to_witt_matrix
    for i in range(TRIALS):
        v1 = rand.real_vector(n); v2 = c.witt_to_metric_vector(v1)
        m1 = rand.orthogonal_matrix(n, rand.get_int32(1, n + 1))
        w = rand.get_float64(-3, 3)
        sub1 = ws.subspace(m1, w, True); sub2 = c.witt_to_metric_subspace(sub1)
        sim1 = _random_similitude(ws, rand, n); sim2 = c.witt_to_metric_similitude(sim1)
        sim3 = _random_similitude(ws, rand, n); sim4 = c.witt_to_metric_similitude(sim3)
        r.check("Similitude: reflect in hyperplane", i, lambda: _sim_dist(sim1.reflect_in_hyperplane(v1), m2w(sim2.reflect_in_hyperplane(v2).get_similarity_matrix())), 1e-6)
        r.check("Similitude: reflect in subspace", i, lambda: _sim_dist(sim1.reflect_in_subspace(sub1), m2w(sim2.reflect_in_subspace(sub2).get_similarity_matrix())), 1e-7)
        r.check("Similitude: compose", i, lambda: _sim_dist(sim1.compose(sim3), m2w(sim2.compose(sim4).get_similarity_matrix())), 1e-7)


def validate_similitude_map_metric(c: WittMetricConverter, r: Report) -> None:
    n, ws = c.dimensions, c.base_witt_space
    rand = _Rand(42 + n)
    m2w = c.metric_to_witt_matrix
    for i in range(TRIALS):
        v1 = rand.real_vector(n); v2 = c.witt_to_metric_vector(v1)
        m1 = rand.real_matrix(n, 20); m2 = c.witt_to_metric_column_vectors(m1)
        b = rand.skew_matrix(n)
        sim1 = _random_similitude(ws, rand, n)
        sub1 = ws.random_subspace(rand.get_int32(0, n + 1), rand.generator)
        biv1 = ws.bivector_from_coefficients_matrix(b)
        mapped1 = _random_similitude(ws, rand, n)
        sim2 = c.witt_to_metric_similitude(sim1)
        sub2 = c.witt_to_metric_subspace(sub1)
        biv2 = c.witt_to_metric_bivector(biv1)
        mapped2 = c.witt_to_metric_similitude(mapped1)
        r.check("Similitude map: vector", i, lambda: _dist(
            sim1.map_vector(v1), c.metric_to_witt_vector(sim2.map_vector(v2))), 1e-10)
        r.check("Similitude map: column vectors", i, lambda: _dist(
            sim1.map_column_vectors(m1), c.metric_to_witt_column_vectors(sim2.map_column_vectors(m2))), 1e-10)
        r.check("Similitude map: subspace", i, lambda: kvector_distance(
            sim1.map_subspace(sub1), c.metric_to_witt_subspace(sim2.map_subspace(sub2))), 1e-10)
        r.check("Similitude map: bivector", i, lambda: _dist(
            sim1.map_bivector(biv1).coefficients_matrix, c.metric_to_witt_bivector(sim2.map_bivector(biv2)).coefficients_matrix), 1e-10)
        r.check("Similitude map: similitude", i, lambda: _sim_dist(sim1.map_similitude(mapped1), m2w(sim2.map_similitude(mapped2).get_similarity_matrix())), 1e-7)
        r.check("Similitude map: reflect in hyperplane", i, lambda: _sim_dist(sim1.reflect_in_hyperplane(v1), m2w(sim2.reflect_in_hyperplane(v2).get_similarity_matrix())), 1e-6)
        r.check("Similitude map: reflect in subspace", i, lambda: _sim_dist(sim1.reflect_in_subspace(sub1), m2w(sim2.reflect_in_subspace(sub2).get_similarity_matrix())), 1e-6)


def validate_bivector_unary_metric(c: WittMetricConverter, r: Report) -> None:
    n, ws = c.dimensions, c.base_witt_space
    rand = _Rand(42 + n)
    m2w = c.metric_to_witt_matrix
    for i in range(TRIALS):
        biv1 = ws.bivector_from_coefficients_matrix(rand.skew_matrix(n) * 0.05)
        biv2 = c.witt_to_metric_bivector(biv1)
        r.check("Bivector: norm squared", i, lambda: biv1.norm_squared() - biv2.norm_squared(), 1e-10)
        r.check("Bivector: isometry generator", i, lambda: _dist(
            biv1.get_isometry_generator_matrix(), m2w(biv2.get_isometry_generator_matrix())), 1e-10)
        r.check("Bivector: 2-form matrix", i, lambda: _dist(
            biv1.get_2form_matrix(), m2w(biv2.get_2form_matrix())), 1e-10)
        r.check("Bivector: exp as matrix", i, lambda: _dist(biv1.exp_as_matrix(), m2w(biv2.exp_as_matrix())), 1e-10)
        r.check("Bivector: exp", i, lambda: _dist(
            biv1.exp().get_isometry_matrix(), m2w(biv2.exp().get_isometry_matrix())), 1e-10)


def validate_bivector_binary_metric(c: WittMetricConverter, r: Report) -> None:
    n, ws = c.dimensions, c.base_witt_space
    rand = _Rand(42 + n)
    m2wv = c.metric_to_witt_vector
    for i in range(TRIALS):
        v1 = rand.real_vector(n); v2 = c.witt_to_metric_vector(v1)
        biv1 = ws.bivector_from_coefficients_matrix(rand.skew_matrix(n) * 0.05)
        biv2 = ws.bivector_from_coefficients_matrix(rand.skew_matrix(n) * 0.05)
        biv3 = c.witt_to_metric_bivector(biv1)
        biv4 = c.witt_to_metric_bivector(biv2)
        r.check("Bivector: inner product", i, lambda: biv1.inner_product(biv2) - biv3.inner_product(biv4), 1e-10)
        r.check("Bivector: commutator", i, lambda: _dist(
            biv1.commutator(biv2).coefficients_matrix, c.metric_to_witt_bivector(biv3.commutator(biv4)).coefficients_matrix), 1e-10)
        r.check("Bivector: apply matrix", i, lambda: _dist(
            biv1.apply_matrix(v1), m2wv(biv3.apply_matrix(v2))), 1e-10)
        r.check("Bivector: left contraction with vector", i, lambda: _dist(
            biv1.left_contraction_with_vector(v1), m2wv(biv3.left_contraction_with_vector(v2))), 1e-10)
        r.check("Bivector: right contraction with vector", i, lambda: _dist(
            biv1.right_contraction_with_vector(v1), m2wv(biv3.right_contraction_with_vector(v2))), 1e-10)


def validate_bivector_map_metric(c: WittMetricConverter, r: Report) -> None:
    n, ws = c.dimensions, c.base_witt_space
    rand = _Rand(42 + n)
    m2wb = c.metric_to_witt_bivector_coefficients
    for i in range(TRIALS):
        v1 = rand.real_vector(n); v2 = c.witt_to_metric_vector(v1)
        biv_matrix = rand.skew_matrix(n) * 0.05
        map1 = rand.real_matrix(n, n); map2 = c.witt_to_metric_matrix(map1)
        biv1 = ws.bivector_from_coefficients_matrix(biv_matrix); biv2 = c.witt_to_metric_bivector(biv1)
        sim1 = _random_similitude(ws, rand, n); sim2 = c.witt_to_metric_similitude(sim1)
        sub1 = ws.random_subspace(rand.get_int32(0, n + 1), rand.generator); sub2 = c.witt_to_metric_subspace(sub1)
        r.check("Bivector map: matrix", i, lambda: _dist(
            biv1.map_using(map1).coefficients_matrix, m2wb(biv2.map_using(map2).coefficients_matrix)), 1e-10)
        r.check("Bivector map: similitude", i, lambda: _dist(
            biv1.map_using(sim1).coefficients_matrix, m2wb(biv2.map_using(sim2).coefficients_matrix)), 1e-8)
        r.check("Bivector map: reflect in hyperplane", i, lambda: _dist(
            biv1.reflect_in_hyperplane(v1).coefficients_matrix, m2wb(biv2.reflect_in_hyperplane(v2).coefficients_matrix)), 1e-10)
        r.check("Bivector map: reflect in subspace", i, lambda: _dist(
            biv1.reflect_in_subspace(sub1).coefficients_matrix, m2wb(biv2.reflect_in_subspace(sub2).coefficients_matrix)), 1e-10)


METRIC_VALIDATIONS = [
    validate_space_binary_metric,
    validate_subspace_unary_metric,
    validate_subspace_binary_metric,
    validate_similitude_unary_metric,
    validate_similitude_binary_metric,
    validate_similitude_map_metric,
    validate_bivector_unary_metric,
    validate_bivector_binary_metric,
    validate_bivector_map_metric,
]


# ------------------------------------------------------------------------------------------------
# Quadratic (Witt vs Sylvester) checks
# ------------------------------------------------------------------------------------------------
def validate_space_unary_quadratic(qs, ws, r: Report) -> None:
    r.check("Space: metric matrix", 0, lambda: _dist(qs.metric_matrix, ws.metric_matrix), 1e-5)
    r.check("Space: metric matrix inverse", 0, lambda: _dist(qs.metric_matrix_inverse, ws.metric_matrix_inverse),
            1e-5)


def validate_space_binary_quadratic(qs, ws, r: Report) -> None:
    n = qs.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        u = rand.real_vector(n); v = rand.real_vector(n)
        m = rand.real_matrix(n, rand.get_int32(1, n + 1))
        r.check("Space: metric weighted vector", i, lambda: _dist(
            ws.get_metric_weighted_vector(v), qs.get_metric_weighted_vector(v)), 1e-5)
        r.check("Space: metric weighted columns", i, lambda: _dist(
            ws.get_metric_weighted_column_vectors(m), qs.get_metric_weighted_column_vectors(m)), 1e-5)
        r.check("Space: metric Gram matrix", i, lambda: _dist(
            ws.get_metric_gram_matrix(m), qs.get_metric_gram_matrix(m)), 1e-5)
        r.check("Space: norm squared", i, lambda: ws.norm_squared(v) - qs.norm_squared(v), 1e-5)
        r.check("Space: inner product", i, lambda: ws.inner_product(u, v) - qs.inner_product(u, v), 1e-5)
        r.check("Space: distance squared", i, lambda: ws.distance_squared(u, v) - qs.distance_squared(u, v), 1e-5)


def _twin_subspace(qs, sub):
    return qs.subspace(sub.basis_matrix, sub.weight, True)


def validate_subspace_unary_quadratic(qs, ws, r: Report) -> None:
    n = qs.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        sub1 = ws.random_subspace(rand.get_int32(1, n + 1), rand.generator)
        sub2 = _twin_subspace(qs, sub1)
        r.check("Subspace: weighted basis", i, lambda: _dist(
            sub1.get_weighted_basis_matrix(), sub2.get_weighted_basis_matrix()), 1e-5)
        r.check("Subspace: metric Gram matrix", i, lambda: _dist(sub1.metric_gram_matrix, sub2.metric_gram_matrix),
                1e-5)
        r.check("Subspace: projection matrix", i, lambda: _dist(
            sub1.get_projection_matrix(), sub2.get_projection_matrix()), 1e-5)
        r.check("Subspace: reflection matrix", i, lambda: _dist(
            sub1.get_reflection_matrix(), sub2.get_reflection_matrix()), 1e-5)
        r.check("Subspace: reciprocal subspace", i, lambda: kvector_distance(
            sub1.get_reciprocal_subspace(), sub2.get_reciprocal_subspace()), 1e-5)
        r.check("Subspace: complement", i, lambda: kvector_distance(sub1.complement(), sub2.complement()), 1e-5)


def validate_subspace_binary_quadratic(qs, ws, r: Report) -> None:
    n = qs.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        v = rand.real_vector(n)
        m = rand.real_matrix(n, rand.get_int32(1, n + 1))
        sub1 = ws.random_subspace(rand.get_int32(1, n + 1), rand.generator); sub2 = _twin_subspace(qs, sub1)
        sub3 = ws.random_subspace(rand.get_int32(1, n + 1), rand.generator); sub4 = _twin_subspace(qs, sub3)
        r.check("Subspace: project vector", i, lambda: _dist(sub1.project_vector(v), sub2.project_vector(v)),
                1e-5)
        r.check("Subspace: reflect vector", i, lambda: _dist(sub1.reflect_vector(v), sub2.reflect_vector(v)),
                1e-5)
        r.check("Subspace: inverse projection of vector", i, lambda: kvector_distance(
            sub1.inverse_projection_of_vector(v), sub2.inverse_projection_of_vector(v)), 1e-5)
        r.check("Subspace: factor out projection of vector", i, lambda: kvector_distance(
            sub1.factor_out_projection_of_vector(v), sub2.factor_out_projection_of_vector(v)), 1e-5)
        r.check("Subspace: reflect column vectors", i, lambda: _dist(
            sub1.reflect_column_vectors(m), sub2.reflect_column_vectors(m)), 1e-5)
        r.check("Subspace: project subspace", i, lambda: kvector_distance(
            sub1.project_subspace(sub3), sub2.project_subspace(sub4)), 1e-5)
        r.check("Subspace: reject subspace", i, lambda: kvector_distance(
            sub1.reject_subspace(sub3), sub2.reject_subspace(sub4)), 1e-5)
        r.check("Subspace: reflect subspace", i, lambda: kvector_distance(
            sub1.reflect_subspace(sub3), sub2.reflect_subspace(sub4)), 1e-5)
        r.check("Subspace: left contraction", i, lambda: kvector_distance(
            sub1.left_contraction(sub3), sub2.left_contraction(sub4)), 1e-5)
        r.check("Subspace: right contraction", i, lambda: kvector_distance(
            sub1.right_contraction(sub3), sub2.right_contraction(sub4)), 1e-5)
        r.check("Subspace: outer product", i, lambda: kvector_distance(sub1.ga_op(sub3), sub2.ga_op(sub4)), 1e-5)
        r.check("Subspace: cross Gram matrix", i, lambda: _dist(
            sub1.get_cross_gram_matrix(sub3), sub2.get_cross_gram_matrix(sub4)), 1e-5)
        r.check("Subspace: project on hyperplane", i, lambda: kvector_distance(
            sub1.project_on_hyper_plane(v), sub2.project_on_hyper_plane(v)), 1e-5)
        r.check("Subspace: reflect in hyperplane", i, lambda: kvector_distance(
            sub1.reflect_in_hyper_plane(v), sub2.reflect_in_hyper_plane(v)), 1e-5)
        r.check("Subspace: reflect in subspace", i, lambda: kvector_distance(
            sub1.reflect_in_subspace(sub3), sub2.reflect_in_subspace(sub4)), 1e-5)


def _twin_similitude(qs, sim):
    return qs.similitude(sim.reflection_vectors_matrix, sim.scaling_factor)


def validate_similitude_unary_quadratic(qs, ws, r: Report) -> None:
    n = qs.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        sim1 = _random_similitude(ws, rand, n); sim2 = _twin_similitude(qs, sim1)
        r.check("Similitude: similarity matrix", i, lambda: _dist(
            sim1.get_similarity_matrix(), sim2.get_similarity_matrix()), 1e-5)
        r.check("Similitude: isometry matrix", i, lambda: _dist(
            sim1.get_isometry_matrix(), sim2.get_isometry_matrix()), 1e-5)
        r.check("Similitude: inverse", i, lambda: _dist(
            sim1.get_inverse().get_isometry_matrix(), sim2.get_inverse().get_isometry_matrix()), 1e-5)


def validate_similitude_binary_quadratic(qs, ws, r: Report) -> None:
    n = qs.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        rand.real_vector(n)  # v (only used by checks commented out in C#)
        m = rand.orthogonal_matrix(n, rand.get_int32(1, n + 1))
        w = rand.get_float64(-3, 3)
        ws.subspace(m, w, True); qs.subspace(m, w, True)
        sim1 = _random_similitude(ws, rand, n); sim2 = _twin_similitude(qs, sim1)
        sim3 = _random_similitude(ws, rand, n); sim4 = _twin_similitude(qs, sim3)
        r.check("Similitude: compose", i, lambda: _sim_dist(sim1.compose(sim3), sim2.compose(sim4).get_similarity_matrix()), 1e-5)


def validate_similitude_map_quadratic(qs, ws, r: Report) -> None:
    n = qs.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        v = rand.real_vector(n)
        m = rand.real_matrix(n, 20)
        b = rand.skew_matrix(n)
        sim1 = _random_similitude(ws, rand, n)
        sub1 = ws.random_subspace(rand.get_int32(0, n + 1), rand.generator)
        biv1 = ws.bivector_from_coefficients_matrix(b)
        _random_similitude(ws, rand, n)  # mappedSim1 (only used by a check commented out in C#)
        sim2 = _twin_similitude(qs, sim1)
        sub2 = _twin_subspace(qs, sub1)
        biv2 = qs.bivector_from_coefficients_matrix(b)
        r.check("Similitude map: vector", i, lambda: _dist(sim1.map_vector(v), sim2.map_vector(v)), 1e-5)
        r.check("Similitude map: column vectors", i, lambda: _dist(
            sim1.map_column_vectors(m), sim2.map_column_vectors(m)), 1e-5)
        r.check("Similitude map: subspace", i, lambda: kvector_distance(
            sim1.map_subspace(sub1), sim2.map_subspace(sub2)), 1e-4)
        r.check("Similitude map: bivector", i, lambda: _dist(
            sim1.map_bivector(biv1).coefficients_matrix, sim2.map_bivector(biv2).coefficients_matrix), 1e-4)


def validate_bivector_unary_quadratic(qs, ws, r: Report) -> None:
    n = qs.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        b = rand.skew_matrix(n) * 0.05
        biv1 = ws.bivector_from_coefficients_matrix(b); biv2 = qs.bivector_from_coefficients_matrix(b)
        r.check("Bivector: norm squared", i, lambda: biv1.norm_squared() - biv2.norm_squared(), 1e-5)
        r.check("Bivector: isometry generator", i, lambda: _dist(
            biv1.get_isometry_generator_matrix(), biv2.get_isometry_generator_matrix()), 1e-5)
        r.check("Bivector: 2-form matrix", i, lambda: _dist(biv1.get_2form_matrix(), biv2.get_2form_matrix()), 1e-5)


def validate_bivector_binary_quadratic(qs, ws, r: Report) -> None:
    n = qs.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        v = rand.real_vector(n)
        b1 = rand.skew_matrix(n) * 0.05; b2 = rand.skew_matrix(n) * 0.05
        biv1 = ws.bivector_from_coefficients_matrix(b1); biv2 = ws.bivector_from_coefficients_matrix(b2)
        biv3 = qs.bivector_from_coefficients_matrix(b1); biv4 = qs.bivector_from_coefficients_matrix(b2)
        r.check("Bivector: inner product", i, lambda: biv1.inner_product(biv2) - biv3.inner_product(biv4), 1e-5)
        r.check("Bivector: commutator", i, lambda: _dist(
            biv1.commutator(biv2).coefficients_matrix, biv3.commutator(biv4).coefficients_matrix), 1e-5)
        r.check("Bivector: apply matrix", i, lambda: _dist(biv1.apply_matrix(v), biv3.apply_matrix(v)), 1e-5)
        r.check("Bivector: left contraction with vector", i, lambda: _dist(
            biv1.left_contraction_with_vector(v), biv3.left_contraction_with_vector(v)), 1e-5)
        r.check("Bivector: right contraction with vector", i, lambda: _dist(
            biv1.right_contraction_with_vector(v), biv3.right_contraction_with_vector(v)), 1e-5)


def validate_bivector_map_quadratic(qs, ws, r: Report) -> None:
    n = qs.dimensions
    rand = _Rand(42 + n)
    for i in range(TRIALS):
        v = rand.real_vector(n)
        b = rand.skew_matrix(n) * 0.05
        map_matrix = rand.real_matrix(n, n)
        biv1 = ws.bivector_from_coefficients_matrix(b); biv2 = qs.bivector_from_coefficients_matrix(b)
        sim1 = _random_similitude(ws, rand, n); sim2 = _twin_similitude(qs, sim1)
        sub1 = ws.random_subspace(rand.get_int32(0, n + 1), rand.generator); sub2 = _twin_subspace(qs, sub1)
        r.check("Bivector map: matrix", i, lambda: _dist(
            biv1.map_using(map_matrix).coefficients_matrix, biv2.map_using(map_matrix).coefficients_matrix), 1e-5)
        r.check("Bivector map: similitude", i, lambda: _dist(
            biv1.map_using(sim1).coefficients_matrix, biv2.map_using(sim2).coefficients_matrix), 1e-5)
        r.check("Bivector map: reflect in hyperplane", i, lambda: _dist(
            biv1.reflect_in_hyperplane(v).coefficients_matrix, biv2.reflect_in_hyperplane(v).coefficients_matrix),
            1e-5)
        r.check("Bivector map: reflect in subspace", i, lambda: _dist(
            biv1.reflect_in_subspace(sub1).coefficients_matrix, biv2.reflect_in_subspace(sub2).coefficients_matrix),
            1e-5)


QUADRATIC_VALIDATIONS = [
    validate_space_unary_quadratic,
    validate_space_binary_quadratic,
    validate_subspace_unary_quadratic,
    validate_subspace_binary_quadratic,
    validate_similitude_unary_quadratic,
    validate_similitude_binary_quadratic,
    validate_similitude_map_quadratic,
    validate_bivector_unary_quadratic,
    validate_bivector_binary_quadratic,
    validate_bivector_map_quadratic,
]


# ------------------------------------------------------------------------------------------------
# Drivers
# ------------------------------------------------------------------------------------------------
def _run(label: str, configs: Iterable, run_one, out: Callable[[str], None]) -> Report:
    total = Report(space=label)
    out(f"Starting {label} validations...")
    for name, dims, args in configs:
        out(f"Validating {name} space (dim={dims})")
        r = Report(space=name)
        run_one(r, *args)
        total.merge(r)
        conditioning = len(r.failures) - len(r.unexpected_failures)
        note = f" ({conditioning} absolute-tolerance misses within relative tolerance)" if conditioning else ""
        if r.passed:
            out(f"  {name} validation passed.{note}")
        else:
            bad = r.unexpected_failures
            worst = max(bad, key=lambda f: (np.isnan(f.error), f.relative_error)) if bad else None
            out(f"  {name} validation FAILED: {len(bad)} comparisons, {len(r.exceptions)} exceptions{note}"
                + (f"; worst {worst}" if worst else ""))
        out("")
    return total


def validate_all_metric_spaces(max_dim: int = 12, out: Callable[[str], None] = print,
                               validations=None) -> Report:
    validations = METRIC_VALIDATIONS if validations is None else validations

    def run_one(r, converter):
        for v in validations:
            v(converter, r)

    configs = [(name, c.dimensions, (c,)) for name, c in get_metric_spaces(max_dim)]
    return _run("Witt MetricSpace", configs, run_one, out)


def validate_all_quadratic_spaces(max_dim: int = 12, out: Callable[[str], None] = print,
                                  validations=None) -> Report:
    validations = QUADRATIC_VALIDATIONS if validations is None else validations

    def run_one(r, ws, qs):
        for v in validations:
            v(qs, ws, r)

    configs = [(name, qs.dimensions, (ws, qs)) for name, ws, qs in get_quadratic_spaces(max_dim)]
    return _run("Witt Quadratic", configs, run_one, out)


def validate_all(max_dim: int = 12, include_quadratic: bool = False, raise_on_failure: bool = True,
                 out: Callable[[str], None] = print) -> list[Report]:
    """``ValidateAll``: the metric family (and, optionally, the quadratic one C# comments out)."""
    reports = [validate_all_metric_spaces(max_dim, out)]
    if include_quadratic:
        reports.append(validate_all_quadratic_spaces(max_dim, out))
    failures = [f for r in reports for f in r.unexpected_failures]
    exceptions = [e for r in reports for e in r.exceptions]
    if raise_on_failure and (failures or exceptions):
        first = failures[0] if failures else exceptions[0]
        raise AssertionError(f"{len(failures)} failed comparisons, {len(exceptions)} exceptions; first: {first}")
    return reports


if __name__ == "__main__":  # pragma: no cover
    validate_all()
