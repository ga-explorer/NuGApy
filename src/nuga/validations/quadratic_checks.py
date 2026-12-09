"""Port of ``QuadraticSpaceAccuracyChecks``: the representation-independent checks shared by the
Euclidean, canonical, Sylvester and Witt space evaluators.

Most checks are textually the Grassmann ones (``GrassmannSpaceAccuracyChecks``) and are re-exported
from :mod:`grassmann_checks`; the members below differ only in calling the metric-aware API names
(``is_metric_isometry``, ``similitude_from_bivector_coefficients_matrix``, …) or are new.
"""

from __future__ import annotations

import math

import numpy as np

from .grassmann_checks import (  # noqa: F401  (re-exported)
    ARGUMENT_EXCEPTION,
    FACTORIZATION_CASE_COUNT,
    INVALID_OPERATION_EXCEPTION,
    MACHINE_EPSILON,
    _bit_differs,
    blade_terms_error,
    build_plane_cases,
    defective_map,
    eigenspace_dimension_at,
    exp_image_decision_errors,
    expect_throws,
    frobenius,
    generalized_eigenspace_error,
    isometry_error,
    isometry_factorization_error,
    kernel_determinism_mismatches,
    lane_dot,
    negated_boost_isometry,
    plane_exponential_branches_error,
    positive_negative_flip_isometry,
    radical_scaling_isometry,
    random_dense,
    random_generator,
    random_non_null_normal,
    random_orthonormal_columns,
    random_reflection_product,
    random_signed_normal,
    random_skew,
    random_vector,
    random_wide_range_array,
    reference_exp,
    reference_reflection,
    signed_permutation_isometry,
    standard_eigenspace_error,
)
from .random import CsRandom
from .reference_metric import ReferenceMetricContext


def factorization_contract_errors(space, reference: ReferenceMetricContext) -> float:
    if reference.radical_count == 0:
        return 0.0
    errors = 0.0
    radical_scaling = radical_scaling_isometry(reference)
    minus_identity = -np.eye(reference.dimensions)
    errors += 0.0 if space.is_metric_isometry(radical_scaling) else 1.0
    errors += expect_throws(INVALID_OPERATION_EXCEPTION, lambda: space.similitude_from_isometry_matrix(radical_scaling, 1.0))
    errors += expect_throws(INVALID_OPERATION_EXCEPTION, lambda: space.similitude_from_isometry_matrix(minus_identity, 1.0))
    return errors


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
        errors += expect_throws(arg, lambda: space.similitude_from_bivector_coefficients_matrix(dense))
    errors += expect_throws(arg, lambda: space.similitude_from_bivector_coefficients_matrix(np.zeros((n + 1, n + 1))))
    if rank > 0 and n >= 2:
        errors += expect_throws(arg, lambda: space.similitude_from_bivector_isometry_generator_matrix(dense))
    errors += expect_throws(arg, lambda: space.similitude_from_bivector_isometry_generator_matrix(np.zeros((n + 1, n + 1))))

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
        errors += 1.0 if space.is_metric_isometry(wrong_size) else 0.0
        errors += 1.0 if space.is_metric_skew_symmetric(wrong_size) else 0.0
        errors += 1.0 if space.is_anti_isometry_map(wrong_size) else 0.0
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


def generator_conversion_error(space, reference: ReferenceMetricContext, random: CsRandom) -> float:
    """C ↔ L conversions: L = C·M, C = ½(LM⁺ − (LM⁺)ᵀ) restricted off the radical, rotor log."""
    if reference.rank == 0 or reference.dimensions < 2:
        return 0.0
    try:
        n = reference.dimensions
        p = reference.radical_projector
        c, l = random_generator(reference, random, 1.0)
        c_norm = max(frobenius(c), 5e-324)
        expected = c - p @ c @ p
        err = frobenius(space.bivector_isometry_generator_from_coefficients_matrix(c) - l) / (c_norm * reference.metric_scale)
        err += frobenius(space.bivector_coefficients_from_isometry_generator_matrix(l) - expected) / c_norm
        err += 0.0 if space.is_metric_skew_symmetric(l) else 1.0
        if reference.is_non_degenerate:
            s = random_dense(random, n, n)
            s = s + s.T
            e = reference.metric_pseudo_inverse @ s
            e = e * (frobenius(l) / max(frobenius(e), 5e-324))
            err += frobenius(space.bivector_coefficients_from_isometry_generator_matrix(l + e) - c) / c_norm
            err += 1.0 if space.is_metric_skew_symmetric(l + e) else 0.0
        c2, l2 = random_generator(reference, random, 0.2)
        c2_norm = max(frobenius(c2), 5e-324)
        from_rotor = space.bivector_coefficients_matrix_from_rotor_matrix(reference_exp(l2))
        err += frobenius(from_rotor - (c2 - p @ c2 @ p)) / c2_norm
        return err
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001
        return 10.0


def storage_path_consistency(space, random: CsRandom) -> tuple[float, float]:
    """Python analog of the C# dense-vs-sparse storage check.

    NumPy has a single dense storage type, so the alternative "storage paths" fed to the API are the
    ones a Python caller can produce: plain lists, Fortran-ordered copies and non-contiguous strided
    views. Every result must be bit-identical to the C-contiguous ndarray path.
    """
    n = space.dimensions

    def with_zeros() -> np.ndarray:
        x = random_vector(random, n)
        for i in range(n):
            if random.next(3) == 0:
                x[i] = 0.0
        return x

    def strided(v: np.ndarray) -> np.ndarray:
        buf = np.zeros(2 * v.shape[0])
        buf[::2] = v
        return buf[::2]

    ud, vd = with_zeros(), with_zeros()
    us, vs = ud.tolist(), strided(vd)
    mismatches = 0.0
    ip = space.inner_product(ud, vd)
    mismatches += _bit_differs(space.inner_product(us, vs), ip)
    mismatches += _bit_differs(space.inner_product(ud, vs), ip)
    mismatches += _bit_differs(space.norm_squared(us), space.norm_squared(ud))
    mismatches += _bit_differs(space.distance_squared(us, vs), space.distance_squared(ud, vd))
    mismatches += 0.0 if space.is_null_vector(us) == space.is_null_vector(ud) else 1.0
    wd = space.get_metric_weighted_vector(ud)
    ws = space.get_metric_weighted_vector(us)
    for i in range(n):
        mismatches += _bit_differs(ws[i], wd[i])

    k = min(n, 4)
    bd = random_dense(random, n, k)
    for j in range(k):
        for i in range(n):
            if random.next(3) == 0:
                bd[i, j] = 0.0
    bs = np.asfortranarray(bd)
    cd = space.get_metric_weighted_column_vectors(bd)
    cs = space.get_metric_weighted_column_vectors(bs)
    gd = space.get_metric_gram_matrix(bd)
    gs = space.get_metric_gram_matrix(bs.tolist())
    for j in range(k):
        for i in range(n):
            mismatches += _bit_differs(cs[i, j], cd[i, j])
        for i in range(k):
            mismatches += _bit_differs(gs[i, j], gd[i, j])

    square = random_dense(random, n, n)
    mismatches += 0.0 if space.is_metric_isometry(np.asfortranarray(square)) == space.is_metric_isometry(square) else 1.0
    c = random_skew(random, n, 1.0)
    for j in range(1, n):
        for i in range(j):
            if random.next(3) == 0:
                c[i, j] = 0.0
                c[j, i] = 0.0
    g_dense = space.bivector_isometry_generator_from_coefficients_matrix(c)
    g_other = space.bivector_isometry_generator_from_coefficients_matrix(np.asfortranarray(c))
    deviation = frobenius(g_other - g_dense) / max(frobenius(g_dense), 5e-324)
    return mismatches, deviation


def random_generators_error(space, reference: ReferenceMetricContext, random: CsRandom) -> float:
    try:
        err = 0.0
        l = space.random_bivector_isometry_generator_matrix(random.generator)
        ml = reference.metric @ l
        err += frobenius(ml + ml.T) / (reference.metric_scale * max(frobenius(l), 5e-324))
        err += 0.0 if space.is_metric_skew_symmetric(l) else 1.0

        r1 = space.random_orthonormal_matrix(random.generator)
        err += isometry_error(reference, r1) + (0.0 if space.is_isometry_map(r1) else 1.0)
        r0 = space.random_orthonormal_matrix()
        err += isometry_error(reference, r0) + (0.0 if space.is_isometry_map(r0) else 1.0)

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


def optimal_frame_maps_error(space, reference: ReferenceMetricContext, random: CsRandom):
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

        rotation = space.get_optimal_frame_rotation_matrix(a, b)
        rotation_newton = space.get_optimal_frame_rotation_matrix_via_newton(a, b)
        isometry = space.get_optimal_frame_isometry_matrix(a, b_improper)
        isometry_newton = space.get_optimal_frame_isometry_matrix_via_newton(a, b_improper)

        err = fit(rotation, b) + fit(rotation_newton, b) + fit(isometry, b_improper) + fit(isometry_newton, b_improper)
        improper = (0.0 if np.linalg.det(rotation) > 0.0 else 0.5) + (0.0 if np.linalg.det(rotation_newton) > 0.0 else 0.5)
        return err, improper
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001
        return 10.0, 1.0
