"""Port of ``GrassmannSpaceAccuracyChecks.cs``.

Shared, representation-independent reference data and contract checks. Every expected value is
computed from a :class:`ReferenceMetricContext` (the intended metric and a frame with
``FᵀMF = J``), never from the code under test.

C# exception types map to Python as: ``ArgumentException`` (and its subclasses
``ArgumentOutOfRangeException`` / ``ArgumentNullException``) → ``ValueError``;
``InvalidOperationException`` → ``RuntimeError``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .random import CsRandom
from .reference_metric import ReferenceMetricContext

MACHINE_EPSILON = 2.220446049250313e-16
FACTORIZATION_CASE_COUNT = 5

ARGUMENT_EXCEPTION = (ValueError,)
INVALID_OPERATION_EXCEPTION = (RuntimeError,)


# =================================================================================================
#  Reference implementations
# =================================================================================================


def reference_exp(a) -> np.ndarray:
    """exp(A) by scaling and squaring a Taylor series (‖A·2⁻ˢ‖₁ ≤ ½)."""
    a = np.asarray(a, dtype=np.float64)
    n = a.shape[0]
    norm = float(np.max(np.sum(np.abs(a), axis=0))) if n else 0.0
    squarings = int(math.ceil(math.log2(norm / 0.5))) if norm > 0.5 else 0
    scaled = a / 2.0**squarings
    result = np.eye(n)
    term = np.eye(n)
    for k in range(1, 41):
        term = term @ scaled / k
        result = result + term
        if np.linalg.norm(term) <= 1e-18 * np.linalg.norm(result):
            break
    for _ in range(squarings):
        result = result @ result
    return result


def frobenius(a) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)))


def isometry_error(reference: ReferenceMetricContext, r) -> float:
    """‖RᵀMR − M‖_F / (‖M‖₂·max(1, ‖R‖_F²))."""
    m = reference.metric
    r = np.asarray(r, dtype=np.float64)
    norm_sq = frobenius(r) ** 2
    return frobenius(r.T @ m @ r - m) / (reference.metric_scale * max(1.0, norm_sq))


def reference_reflection(reference: ReferenceMetricContext, w) -> np.ndarray:
    """H(w) = I − 2·w·(Mw)ᵀ/(wᵀMw)."""
    w = np.asarray(w, dtype=np.float64)
    mw = reference.metric @ w
    q = float(w @ mw)
    if q == 0.0:
        raise ValueError("Reflection normal is null.")
    return np.eye(reference.dimensions) - (2.0 / q) * np.outer(w, mw)


def random_skew(random: CsRandom, n: int, frobenius_norm: float) -> np.ndarray:
    c = np.zeros((n, n))
    for j in range(1, n):
        for i in range(j):
            x = 2.0 * random.next_double() - 1.0
            c[i, j] = x
            c[j, i] = -x
    norm = frobenius(c)
    if norm > 0.0:
        c *= frobenius_norm / norm
    return c


def random_dense(random: CsRandom, rows: int, columns: int) -> np.ndarray:
    a = np.zeros((rows, columns))
    for j in range(columns):
        for i in range(rows):
            a[i, j] = 2.0 * random.next_double() - 1.0
    return a


def random_vector(random: CsRandom, n: int) -> np.ndarray:
    return np.array([2.0 * random.next_double() - 1.0 for _ in range(n)])


def random_orthonormal_columns(random: CsRandom, n: int, k: int) -> np.ndarray:
    if k == 0:
        return np.zeros((n, 0))
    q, _ = np.linalg.qr(random_dense(random, n, k))
    return q[:, :k].copy()


def random_wide_range_array(random: CsRandom, n: int) -> np.ndarray:
    values = np.zeros(n)
    for i in range(n):
        sign = -1.0 if random.next(2) == 0 else 1.0
        values[i] = sign * (0.5 + random.next_double()) * 10.0 ** (16.0 * random.next_double() - 8.0)
    return values


def random_generator(reference: ReferenceMetricContext, random: CsRandom, target_norm: float):
    """(C, L = C·M) with C skew and ‖C‖_F = target_norm/‖M‖₂."""
    c = random_skew(random, reference.dimensions, target_norm / reference.metric_scale)
    return c, c @ reference.metric


def random_signed_normal(reference: ReferenceMetricContext, random: CsRandom, sign: int, ratio: float) -> np.ndarray:
    axes = reference.positive_axes if sign > 0 else reference.negative_axes
    if not axes:
        raise RuntimeError("The metric has no direction of the requested sign.")
    n = reference.dimensions
    y = np.zeros(n)
    for _ in range(200):
        for i in range(n):
            bias = 1.5 if reference.signs[i] == sign else 0.5
            y[i] = bias * (2.0 * random.next_double() - 1.0)
        w = reference.frame @ y
        mw = reference.metric @ w
        q = float(w @ mw)
        if np.sign(q) == sign and abs(q) >= ratio * np.linalg.norm(w) * np.linalg.norm(mw):
            return w
    return reference.axis(axes[random.next(len(axes))])


def random_non_null_normal(reference: ReferenceMetricContext, random: CsRandom, ratio: float) -> np.ndarray:
    if reference.rank == 0:
        raise RuntimeError("The metric has no non-null direction.")
    if reference.positive_count == 0:
        sign = -1
    elif reference.negative_count == 0:
        sign = 1
    else:
        sign = 1 if random.next(2) == 0 else -1
    return random_signed_normal(reference, random, sign, ratio)


def random_reflection_product(reference: ReferenceMetricContext, random: CsRandom, count: int, ratio: float) -> np.ndarray:
    result = np.eye(reference.dimensions)
    for _ in range(count):
        result = result @ reference_reflection(reference, random_non_null_normal(reference, random, ratio))
    return result


def signed_permutation_isometry(reference: ReferenceMetricContext, random: CsRandom) -> np.ndarray:
    n = reference.dimensions
    d = np.zeros((n, n))
    for axes in (reference.positive_axes, reference.negative_axes):
        permuted = random.shuffled(axes)
        for i, axis in enumerate(axes):
            d[permuted[i], axis] = -1.0 if random.next(2) == 0 else 1.0
    for z in reference.radical_axes:
        d[z, z] = 1.0
    return reference.from_canonical_operator(d)


def radical_scaling_isometry(reference: ReferenceMetricContext) -> np.ndarray:
    if reference.radical_count == 0:
        raise RuntimeError("The metric has no radical.")
    d = np.eye(reference.dimensions)
    z = reference.radical_axes[0]
    d[z, z] = 2.0
    return reference.from_canonical_operator(d)


def positive_negative_flip_isometry(reference: ReferenceMetricContext, random: CsRandom) -> np.ndarray:
    d = np.eye(reference.dimensions)
    a = reference.positive_axes[random.next(reference.positive_count)]
    b = reference.negative_axes[random.next(reference.negative_count)]
    d[a, a] = -1.0
    d[b, b] = -1.0
    return reference.from_canonical_operator(d)


def negated_boost_isometry(reference: ReferenceMetricContext, random: CsRandom, rapidity: float) -> np.ndarray:
    positive = random.shuffled(reference.positive_axes)[:2]
    negative = random.shuffled(reference.negative_axes)[:2]
    ch, sh = math.cosh(rapidity), math.sinh(rapidity)
    d = np.eye(reference.dimensions)
    d[positive[0], positive[0]] = -ch
    d[positive[0], negative[0]] = -sh
    d[negative[0], positive[0]] = -sh
    d[negative[0], negative[0]] = -ch
    d[positive[1], positive[1]] = -1.0
    d[negative[1], negative[1]] = -1.0
    return reference.from_canonical_operator(d)


def lane_dot(a, b) -> float:
    """Σ aᵢbᵢ in the documented kernel order, written as a plain loop (independent of the library)."""
    a = [float(x) for x in a]
    b = [float(x) for x in b]
    n = len(a)
    if len(b) != n:
        raise ValueError("Vector lengths differ.")
    l0 = l1 = l2 = l3 = 0.0
    i = 0
    while i <= n - 4:
        l0 += a[i] * b[i]
        l1 += a[i + 1] * b[i + 1]
        l2 += a[i + 2] * b[i + 2]
        l3 += a[i + 3] * b[i + 3]
        i += 4
    s = (l0 + l1) + (l2 + l3)
    while i < n:
        s += a[i] * b[i]
        i += 1
    return s


def expect_throws(exception_types, action: Callable[[], object]) -> float:
    """1 if the throw expectation is not met (no exception, or another type), else 0."""
    try:
        action()
        return 1.0
    except exception_types:
        return 0.0
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - another exception type is an unmet expectation
        return 1.0


def _decision(actual: bool, expected: bool) -> float:
    return 0.0 if bool(actual) == bool(expected) else 1.0


def _bit_differs(actual: float, expected: float) -> float:
    if actual == expected or (math.isnan(actual) and math.isnan(expected)):
        return 0.0
    return 1.0


# =================================================================================================
#  Exp image (is_bivector_exp)
# =================================================================================================


def exp_image_decision_errors(space, reference: ReferenceMetricContext, random: CsRandom) -> float:
    n = reference.dimensions
    p, q, r = reference.positive_count, reference.negative_count, reference.radical_count
    identity = np.eye(n)
    errors = 0.0

    errors += _decision(space.is_bivector_exp(identity), True)
    errors += _decision(space.is_bivector_exp(-identity), r == 0 and p % 2 == 0 and q % 2 == 0)

    if reference.rank > 0:
        _, generator = random_generator(reference, random, 0.5)
        errors += _decision(space.is_bivector_exp(reference_exp(generator)), True)
        w = random_non_null_normal(reference, random, 0.25)
        errors += _decision(space.is_bivector_exp(reference_reflection(reference, w)), False)

    if p >= 1:
        product = reference_reflection(reference, random_signed_normal(reference, random, 1, 0.25)) @ reference_reflection(
            reference, random_signed_normal(reference, random, 1, 0.25)
        )
        errors += _decision(space.is_bivector_exp(product), True)

    if q >= 1:
        product = reference_reflection(reference, random_signed_normal(reference, random, -1, 0.25)) @ reference_reflection(
            reference, random_signed_normal(reference, random, -1, 0.25)
        )
        errors += _decision(space.is_bivector_exp(product), True)

    if p >= 1 and q >= 1:
        mixed = reference_reflection(reference, random_signed_normal(reference, random, 1, 0.25)) @ reference_reflection(
            reference, random_signed_normal(reference, random, -1, 0.25)
        )
        errors += _decision(space.is_bivector_exp(mixed), False)
        errors += _decision(space.is_bivector_exp(positive_negative_flip_isometry(reference, random)), False)

    if p >= 2 and q >= 2:
        errors += _decision(space.is_bivector_exp(negated_boost_isometry(reference, random, 0.7)), False)

    if r >= 1:
        errors += _decision(space.is_bivector_exp(radical_scaling_isometry(reference)), False)

    return errors


# =================================================================================================
#  Isometry factorisation (similitude_from_isometry_matrix)
# =================================================================================================


def isometry_factorization_error(space, reference: ReferenceMetricContext, random: CsRandom, case_index: int) -> float:
    if reference.rank == 0:
        return 0.0
    n = reference.dimensions
    case = case_index % FACTORIZATION_CASE_COUNT
    non_radical = reference.positive_axes + reference.negative_axes

    if case == 0:
        isometry = random_reflection_product(reference, random, 1 + random.next(min(reference.rank, n)), 0.25)
    elif case == 1:
        isometry = signed_permutation_isometry(reference, random)
    elif case == 2:
        isometry = reference_exp(random_generator(reference, random, 3.0)[1])
    elif case == 3:
        if reference.is_non_degenerate:
            isometry = -np.eye(n)
        else:
            isometry = np.eye(n)
            for axis in non_radical:
                isometry = isometry @ reference_reflection(reference, reference.axis(axis))
    else:
        isometry = np.eye(n)
        for axis in non_radical:
            if random.next(2) == 0:
                isometry = isometry @ reference_reflection(reference, reference.axis(axis))
        isometry = isometry @ reference_reflection(reference, random_non_null_normal(reference, random, 0.25))

    scale = 0.5 + 1.5 * random.next_double()
    try:
        similitude = space.similitude_from_isometry_matrix(isometry, scale)
        s = similitude.get_similarity_matrix()
        err = frobenius(s - scale * isometry) / (scale * max(1.0, frobenius(isometry) ** 2))
        err += abs(similitude.scaling_factor - scale) / scale
        count = similitude.reflection_vectors_matrix.shape[1]
        parity = 1 if count % 2 == 0 else -1
        err += 0.0 if parity == np.sign(np.linalg.det(isometry)) else 1.0
        return err
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001
        return 10.0


def factorization_contract_errors(space, reference: ReferenceMetricContext) -> float:
    if reference.radical_count == 0:
        return 0.0
    errors = 0.0
    radical_scaling = radical_scaling_isometry(reference)
    minus_identity = -np.eye(reference.dimensions)
    errors += 0.0 if space.is_isometry(radical_scaling) else 1.0
    errors += expect_throws(INVALID_OPERATION_EXCEPTION, lambda: space.similitude_from_isometry_matrix(radical_scaling, 1.0))
    errors += expect_throws(INVALID_OPERATION_EXCEPTION, lambda: space.similitude_from_isometry_matrix(minus_identity, 1.0))
    return errors


# =================================================================================================
#  Input validation contracts
# =================================================================================================


def input_validation_errors(space, reference: ReferenceMetricContext, random: CsRandom) -> float:
    n = reference.dimensions
    rank = reference.rank
    identity = np.eye(n)
    wrong_size = np.eye(n + 1)
    dense = random_dense(random, n, n)
    errors = 0.0
    arg = ARGUMENT_EXCEPTION

    if rank > 0:
        errors += expect_throws(arg, lambda: space.similitude_from_isometry_matrix(dense, 1.0))
    errors += expect_throws(arg, lambda: space.similitude_from_isometry_matrix(wrong_size, 1.0))
    errors += expect_throws(arg, lambda: space.similitude_from_isometry_matrix(identity, math.nan))
    errors += expect_throws(arg, lambda: space.similitude_from_isometry_matrix(identity, math.inf))

    with_nan = np.eye(n)
    with_nan[0, 0] = math.nan
    errors += expect_throws(arg, lambda: space.similitude_from_isometry_matrix(with_nan, 1.0))

    if n >= 2:
        errors += expect_throws(arg, lambda: space.similitude_from_bivector_matrix(dense))
    errors += expect_throws(arg, lambda: space.similitude_from_bivector_matrix(np.zeros((n + 1, n + 1))))
    if rank > 0 and n >= 2:
        errors += expect_throws(arg, lambda: space.similitude_from_bivector_matrix(dense))
    errors += expect_throws(arg, lambda: space.similitude_from_bivector_matrix(np.zeros((n + 1, n + 1))))

    if rank > 0:
        errors += expect_throws(arg, lambda: space.similitude_from_similarity_matrix(dense))
    errors += expect_throws(arg, lambda: space.similitude_from_similarity_matrix(np.zeros((n, n))))
    errors += 0.0 if math.isnan(space.estimate_similarity_scale(np.zeros((n, n)))) else 1.0

    if n >= 2:
        errors += expect_throws(arg, lambda: space.bivector_subspace_from_matrix(dense))
        try:
            zero = space.bivector_subspace_from_matrix(np.zeros((n, n)))
            errors += 0.0 if zero.weight == 0.0 and zero.subspace_dimensions == 2 else 1.0
        except MemoryError:
            raise
        except Exception:  # noqa: BLE001
            errors += 1.0

    if n >= 4:
        non_simple = np.zeros((n, n))
        non_simple[0, 1], non_simple[1, 0] = 1.0, -1.0
        non_simple[2, 3], non_simple[3, 2] = 1.0, -1.0
        errors += expect_throws(arg, lambda: space.bivector_subspace_from_matrix(non_simple))

    errors += expect_throws(arg, lambda: space.random_similitude(random.generator, 0, 1.0))
    errors += expect_throws(arg, lambda: space.random_similitude(random.generator, n + 1, 1.0))
    if rank < n:
        errors += expect_throws(arg, lambda: space.random_similitude(random.generator, rank + 1, 1.0))

    if rank > 0:
        normal = random_non_null_normal(reference, random, 0.25).reshape(-1, 1)
        errors += expect_throws(arg, lambda: space.bivector_from_rotor_similitude(space.similitude(normal, 1.0)))

    u = random_vector(random, n)
    longer = random_vector(random, n + 1)
    errors += expect_throws(arg, lambda: space.inner_product(u, longer))
    errors += expect_throws(arg, lambda: space.distance_squared(longer, u))

    try:
        errors += 1.0 if space.is_isometry(wrong_size) else 0.0
        errors += 1.0 if space.is_skew_symmetric(wrong_size) else 0.0
        errors += 1.0 if space.is_anti_isometry(wrong_size) else 0.0
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001
        errors += 3.0

    if n >= 2:
        vector = space.vector(random_vector(random, n))
        errors += expect_throws(INVALID_OPERATION_EXCEPTION, lambda: space.similitude_from_bivector(vector, 1.0))
        plane = space.bivector_subspace(random_vector(random, n), random_vector(random, n), 0.5)
        errors += expect_throws(arg, lambda: space.similitude_from_bivector(plane, math.nan))

    non_square = random_dense(random, n, n + 1)
    errors += expect_throws(arg, lambda: space.get_generalized_eigenspaces(non_square))
    errors += expect_throws(arg, lambda: space.get_standard_eigenspaces(non_square))
    errors += expect_throws(arg, lambda: space.get_generalized_eigenspaces(with_nan))

    return errors


# =================================================================================================
#  PlaneExponential branches (similitude_from_bivector)
# =================================================================================================


@dataclass(frozen=True)
class PlaneCase:
    name: str
    u: np.ndarray
    v: np.ndarray
    parameter: float
    angle_weighted: bool


def build_plane_cases(reference: ReferenceMetricContext, random: CsRandom) -> list[PlaneCase]:
    cases: list[PlaneCase] = []
    positive = random.shuffled(reference.positive_axes)
    negative = random.shuffled(reference.negative_axes)
    radical = random.shuffled(reference.radical_axes)
    non_radical = random.shuffled(positive + negative)
    epsilon = (1e-2, 1e-5, 1e-9)[random.next(3)]

    f = reference.axis

    def uniform(lo: float, hi: float) -> float:
        return lo + (hi - lo) * random.next_double()

    if len(positive) >= 2:
        cases.append(PlaneCase("elliptic(+,+)", f(positive[0]), f(positive[1]), uniform(0.1, 3.1), True))
    if len(negative) >= 2:
        cases.append(PlaneCase("elliptic(-,-)", f(negative[0]), f(negative[1]), uniform(0.1, 3.1), True))
    if positive and negative:
        cases.append(PlaneCase("hyperbolic", f(positive[0]), f(negative[0]), uniform(0.1, 4.0), True))
    if len(positive) >= 2 and negative:
        cases.append(PlaneCase("parabolic", f(positive[0]), f(positive[1]) + f(negative[0]), uniform(0.1, 2.0), False))
        sign = -1.0 if random.next(2) == 0 else 1.0
        cases.append(
            PlaneCase("near-parabolic", f(positive[0]), f(positive[1]) + (1.0 + sign * epsilon) * f(negative[0]), uniform(0.1, 2.0), False)
        )
    if len(negative) >= 2 and positive:
        cases.append(PlaneCase("parabolic(-)", f(negative[0]), f(negative[1]) + f(positive[0]), uniform(0.1, 2.0), False))
    if len(positive) >= 2 and len(negative) >= 2:
        cases.append(PlaneCase("null", f(positive[0]) + f(negative[0]), f(positive[1]) + f(negative[1]), uniform(0.1, 2.0), False))
        cases.append(
            PlaneCase(
                "near-null",
                f(positive[0]) + (1.0 - epsilon) * f(negative[0]),
                f(positive[1]) + (1.0 + epsilon) * f(negative[1]),
                uniform(0.1, 2.0),
                False,
            )
        )
    if radical and non_radical:
        cases.append(PlaneCase("radical", f(non_radical[0]), f(radical[0]), uniform(0.1, 2.0), False))
    if radical and positive and negative:
        cases.append(
            PlaneCase("near-null(radical)", f(positive[0]) + (1.0 - epsilon) * f(negative[0]), f(radical[0]), uniform(0.1, 2.0), False)
        )
    if len(radical) >= 2:
        cases.append(PlaneCase("radical-radical", f(radical[0]), f(radical[1]), uniform(0.1, 2.0), False))
    return cases


def plane_exponential_branches_error(space, reference: ReferenceMetricContext, random: CsRandom) -> float:
    if reference.dimensions < 2:
        return 0.0
    scale = 1.25
    worst = 0.0
    for case in build_plane_cases(reference, random):
        try:
            initial = space.bivector_subspace(case.u, case.v, 1.0)
            basis = initial.basis_matrix
            a, b = basis[:, 0], basis[:, 1]
            ma, mb = reference.metric @ a, reference.metric @ b
            det = float(a @ ma) * float(b @ mb) - float(a @ mb) ** 2
            if case.angle_weighted and abs(det) > 1e-6 * reference.metric_scale**2:
                weight = case.parameter / math.sqrt(abs(det))
            else:
                weight = case.parameter / reference.metric_scale

            plane = space.subspace(basis, weight, assume_orthonormal=True)
            similitude = space.similitude_from_bivector(plane, scale)
            r = similitude.get_similarity_matrix()

            pa, pb = plane.basis_matrix[:, 0], plane.basis_matrix[:, 1]
            c = plane.weight * (np.outer(pa, pb) - np.outer(pb, pa))
            expected = reference_exp(c @ reference.metric)

            err = frobenius(r - scale * expected) / (scale * max(1.0, frobenius(expected)))
            err += abs(similitude.scaling_factor - scale) / scale
            worst = max(worst, err)
        except MemoryError:
            raise
        except Exception:  # noqa: BLE001
            worst = max(worst, 10.0)
    return worst


# =================================================================================================
#  Subspace from blade terms (Plücker coordinates)
# =================================================================================================


def _minor(basis: np.ndarray, rows: tuple[int, ...]) -> float:
    if not rows:
        return 1.0
    return float(np.linalg.det(basis[list(rows), :]))


def blade_terms_error(space, random: CsRandom, grade: int) -> float:
    n = space.dimensions
    if grade < 0 or grade > n:
        raise ValueError("grade")
    weight = (-1.0 if random.next(2) == 0 else 1.0) * (0.5 + 1.5 * random.next_double())
    basis = random_dense(random, n, grade)

    index_sets = list(itertools.combinations(range(n), grade))
    terms = {}
    expected = []
    for s in index_sets:
        value = weight * _minor(basis, s)
        terms[s] = value
        expected.append(value)
    max_expected = max((abs(x) for x in expected), default=0.0)

    try:
        subspace = space.subspace(terms)
        if subspace.subspace_dimensions != grade:
            return 1.0
        result_basis = subspace.basis_matrix
        worst = 0.0
        for s, e in zip(index_sets, expected):
            actual = subspace.weight * _minor(result_basis, s)
            worst = max(worst, abs(actual - e))
        return worst / max(max_expected, 5e-324)
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001
        return 10.0


# =================================================================================================
#  Deterministic kernels
# =================================================================================================


def kernel_determinism_mismatches(space, apply_metric_exactly: Callable[[np.ndarray], np.ndarray], random: CsRandom) -> float:
    n = space.dimensions
    u = random_wide_range_array(random, n)
    v = random_wide_range_array(random, n)

    mismatches = 0.0
    mismatches += _bit_differs(space.inner_product(u, v), lane_dot(u, apply_metric_exactly(v)))
    mismatches += _bit_differs(space.norm_squared(v), lane_dot(v, apply_metric_exactly(v)))
    w = u - v
    mismatches += _bit_differs(space.distance_squared(u, v), lane_dot(w, apply_metric_exactly(w)))

    k = min(n, 4)
    columns = [random_wide_range_array(random, n) for _ in range(k)]
    basis = np.column_stack(columns) if k else np.zeros((n, 0))
    gram = space.get_metric_gram_matrix(basis)
    for i in range(k):
        weighted = apply_metric_exactly(columns[i])
        for j in range(i + 1):
            e = lane_dot(weighted, columns[j])
            mismatches += _bit_differs(gram[i, j], e)
            mismatches += _bit_differs(gram[j, i], e)
    return mismatches


# =================================================================================================
#  Random generators and optimal frames
# =================================================================================================


def random_generators_error(space, reference: ReferenceMetricContext, random: CsRandom) -> float:
    try:
        err = 0.0
        l = space.random_bivector_matrix(random.generator)
        ml = reference.metric @ l
        err += frobenius(ml + ml.T) / (reference.metric_scale * max(frobenius(l), 5e-324))
        err += 0.0 if space.is_skew_symmetric(l) else 1.0

        r1 = space.random_orthonormal_matrix(random.generator)
        err += isometry_error(reference, r1) + (0.0 if space.is_isometry(r1) else 1.0)
        r0 = space.random_orthonormal_matrix()
        err += isometry_error(reference, r0) + (0.0 if space.is_isometry(r0) else 1.0)

        if reference.rank > 0:
            scale = 1.5
            k = 1 + random.next(reference.rank)
            similitude = space.random_similitude(random.generator, k, scale)
            err += isometry_error(reference, similitude.get_similarity_matrix() / scale)
            err += 0.0 if similitude.reflection_vectors_matrix.shape[1] == k else 1.0
            err += abs(similitude.scaling_factor - scale) / scale

        coefficients = space.random_bivector(random.generator).coefficients_matrix
        err += 0.0 if frobenius(coefficients + coefficients.T) == 0.0 else 1.0
        return err
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001
        return 10.0


def optimal_frame_maps_error(space, reference: ReferenceMetricContext, random: CsRandom, euclidean_rotation, euclidean_isometry):
    """``euclidean_rotation`` / ``euclidean_isometry``: the GAFL ``GetOptimalEuclideanFrame*Matrix`` extensions."""
    if not reference.is_non_degenerate or reference.dimensions < 2:
        return 0.0, 0.0
    n = reference.dimensions
    k = min(n, 4)
    try:
        a = random_dense(random, n, k)
        b = reference_exp(random_generator(reference, random, 0.3)[1]) @ a
        count = min(reference.rank, 1 if random.next(2) == 0 else 3) | 1
        reflections = random_reflection_product(reference, random, count, 0.5)
        b_improper = reflections @ a

        def fit(x, target):
            return isometry_error(reference, x) + frobenius(x @ a - target) / max(1.0, frobenius(target))

        rotation = euclidean_rotation(a, b)
        rotation_newton = space.get_optimal_frame_rotation_matrix(a, b)
        isometry = euclidean_isometry(a, b_improper)
        isometry_newton = space.get_optimal_frame_isometry_matrix(a, b_improper)

        err = fit(rotation, b) + fit(rotation_newton, b) + fit(isometry, b_improper) + fit(isometry_newton, b_improper)
        improper = (0.0 if np.linalg.det(rotation) > 0.0 else 0.5) + (0.0 if np.linalg.det(rotation_newton) > 0.0 else 0.5)
        return err, improper
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001
        return 10.0, 1.0


# =================================================================================================
#  Eigenspace checks (metric independent)
# =================================================================================================


def defective_map(random: CsRandom, n: int) -> np.ndarray:
    """Q·J·Qᵀ: a 2×2 Jordan block at 0.5, then the distinct eigenvalues 2, 3, …; Q random orthogonal."""
    j = np.zeros((n, n))
    j[0, 0] = 0.5
    if n >= 2:
        j[1, 1] = 0.5
        j[0, 1] = 1.0
    for i in range(2, n):
        j[i, i] = i
    q, _ = np.linalg.qr(random_dense(random, n, n))
    return q @ j @ q.T


def eigenspace_dimension_at(eigenspaces: dict, lam: float) -> int:
    return sum(s.subspace_dimensions for key, s in eigenspaces.items() if abs(complex(key) - lam) <= 1e-6)


def generalized_eigenspace_error(a, eigenspaces: dict) -> float:
    a = np.asarray(a, dtype=np.float64)
    n = a.shape[0]
    a_norm = max(frobenius(a), 5e-324)
    err = 1.0 if not eigenspaces else 0.0
    total = 0
    for subspace in eigenspaces.values():
        k = subspace.subspace_dimensions
        if k < 1:
            err += 1.0
            continue
        total += k
        basis = subspace.basis_matrix
        ab = a @ basis
        err += frobenius(ab - basis @ (np.linalg.pinv(basis) @ ab)) / (a_norm * frobenius(basis))
    return err + (0.0 if total == n else 1.0)


def standard_eigenspace_error(a, eigenspaces: dict) -> float:
    a = np.asarray(a, dtype=np.float64)
    n = a.shape[0]
    a_norm = max(frobenius(a), 5e-324)
    identity = np.eye(n)
    err = 1.0 if not eigenspaces else 0.0
    total = 0
    for lam, subspace in eigenspaces.items():
        lam = complex(lam)
        k = subspace.subspace_dimensions
        basis = subspace.basis_matrix
        if k < 1 or frobenius(basis) == 0.0:
            err += 1.0
            continue
        total += k
        shifted = a - lam.real * identity
        shifted_basis = shifted @ basis
        if lam.imag == 0.0:
            residual = frobenius(shifted_basis) / a_norm
        else:
            residual = frobenius(shifted @ shifted_basis + lam.imag**2 * basis) / (a_norm * a_norm)
        err += residual / frobenius(basis)
    return err + (0.0 if total <= n else 1.0)
