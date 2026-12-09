"""Port of ``Validations/QuadraticSpaceValidations.cs``: API-level property checks of
:class:`~nuga.spaces.sylvester.SylvesterQuadraticSpace` over Euclidean, Minkowski, Galilean,
random positive / indefinite, degenerate diagonal spaces and their dense (rotated) forms.

FluentAssertions become :func:`check` (raises :class:`AssertionError`). Each check seeds
its own ``Random(space.Dimensions)`` as in C#. ``Random.Shared`` in ``GetSpaces`` becomes
an explicit seeded source so a run is reproducible. Checks commented out of C#
``ValidateAll`` are ported but not run by :func:`validate_all`.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from ..spaces.quadratic_base import QuadraticSpaceMetricMatrixKind
from ..spaces.sylvester import SylvesterQuadraticSpace
from ..similitudes.sylvester import SylvesterSimilitude
from .euclidean_validations import check, check_equal
from .random import CsRandom


def lt(value, bound, message: str = "") -> None:
    v = float(value)
    if not v < bound:
        raise AssertionError(f"{message} (expected < {bound!r}, got {v!r})")


def _fro(m) -> float:
    return float(np.linalg.norm(np.asarray(m, dtype=float)))


def _rng(space) -> CsRandom:
    return CsRandom(space.dimensions)


def _spectral_diagonal(space) -> np.ndarray:
    """The eigenvalue diagonal of M in the space's own frame, s∘η. C# reads
    ``BaseMetricSpace.MetricMatrixDiagonal``, which equals s∘η only because C# ``Diagonal(d)``
    stores d itself in the canonical base (see :meth:`SylvesterQuadraticSpace.diagonal`)."""
    eta = np.asarray(space.base_metric_space.metric_matrix_diagonal, dtype=float)
    return np.asarray(space.squared_scaling_vector, dtype=float) * eta


# ------------------------------------------------------------- 1. properties and matrices
def quadratic_properties_consistent(space) -> None:
    dim, tol = space.dimensions, space.tolerances
    diag = _spectral_diagonal(space)
    check_equal(space.is_non_diagonal, not space.is_diagonal)
    check_equal(space.is_euclidean, bool(np.all(np.abs(diag - 1.0) <= tol.equivalence)))
    if dim >= 2:
        head_ones = bool(np.all(np.abs(diag[:-1] - 1.0) <= tol.equivalence))
        check_equal(space.is_minkowski, head_ones and abs(diag[-1] + 1.0) <= tol.equivalence)
        check_equal(space.is_galilean, head_ones and abs(diag[-1]) <= tol.equivalence)
    else:
        check(not space.is_minkowski)
        check(not space.is_galilean)
    check_equal(space.is_positive_definite, bool(np.all(diag > tol.zero)))
    check_equal(space.is_degenerate, bool(np.any(np.abs(diag) <= tol.rank)))
    check_equal(space.is_non_euclidean, not space.is_euclidean)
    check_equal(space.is_non_euclidean_diagonal, space.is_diagonal and not space.is_euclidean)


def metric_matrix_is_consistent(space) -> None:
    m, dim, tol = space.metric_matrix, space.dimensions, space.tolerances
    check_equal(m.shape, (dim, dim))
    lt(_fro(m - m.T), tol.equivalence)
    if space.is_diagonal:
        diag = space.get_metric_matrix_diagonal()
        for i in range(dim):
            for j in range(dim):
                lt(abs(m[i, j] - diag[i]) if i == j else abs(m[i, j]), tol.equivalence)
        return
    actual = np.sort(np.linalg.eigvalsh(m))
    expected = np.sort(_spectral_diagonal(space))
    for a, e in zip(actual, expected):
        lt(abs(a - e), tol.geometric)


def metric_matrix_inverse_correct(space) -> None:
    if not space.is_degenerate:
        lt(_fro(space.metric_matrix @ space.metric_matrix_inverse - np.eye(space.dimensions)), space.tolerances.geometric)
    else:
        _ = space.metric_matrix_inverse  # must not throw


def metric_matrix_determinant_correct(space) -> None:
    tol = space.tolerances
    # C# reads BaseMetricSpace.MetricMatrixDeterminant (equal to det M only under its Diagonal(d)).
    _sign, log_abs, value = space.metric_matrix_determinant
    expected = float(np.linalg.det(space.metric_matrix))
    lt(abs(value - expected), tol.equivalence)
    value_inverse = 1.0 / value if value != 0.0 else math.inf
    if abs(expected) > tol.zero:
        lt(abs(value_inverse - 1.0 / expected), 10000 * tol.equivalence)
    else:
        check(math.isinf(value_inverse))
    if expected > 0:
        lt(abs(log_abs - math.log(abs(expected))), tol.equivalence)


# ------------------------------------------------------------ 2. inner product, norm, distance
def inner_product_matches_formula(space) -> None:
    rng, m = _rng(space), space.metric_matrix
    for _ in range(10):
        u, v = rng.real_vector(space.dimensions), rng.real_vector(space.dimensions)
        lt(abs(space.inner_product(u, v) - float(u @ (m @ v))), space.tolerances.equivalence)


def norm_squared_matches_inner_product(space) -> None:
    rng = _rng(space)
    for _ in range(10):
        v = rng.real_vector(space.dimensions)
        lt(abs(space.norm_squared(v) - space.inner_product(v, v)), space.tolerances.equivalence)


def distance_squared_matches_formula(space) -> None:
    rng = _rng(space)
    for _ in range(10):
        u, v = rng.real_vector(space.dimensions), rng.real_vector(space.dimensions)
        d = u - v
        lt(abs(space.distance_squared(u, v) - space.inner_product(d, d)), space.tolerances.equivalence)


def distance_and_norm_relations(space) -> None:
    rng, eq = _rng(space), space.tolerances.equivalence
    for _ in range(10):
        u, v = rng.real_vector(space.dimensions), rng.real_vector(space.dimensions)
        lt(abs(space.distance(u, v) - math.sqrt(abs(space.distance_squared(u, v)))), eq)
        lt(abs(space.norm(u) - math.sqrt(abs(space.norm_squared(u)))), eq)


def is_null_vector_correct(space) -> None:
    rng, z = _rng(space), space.tolerances.zero
    for _ in range(10):
        v = rng.real_vector(space.dimensions)
        check_equal(space.is_null_vector(v), math.sqrt(abs(space.norm_squared(v))) <= z)
    for i in range(space.dimensions):
        e = space.basis_vector(i)
        if math.sqrt(abs(space.norm_squared(e))) <= z:
            check(space.is_null_vector(e))


# ------------------------------------------------------------------ 3. bases and subspaces
def basis_vector_correct(space) -> None:
    eq = space.tolerances.equivalence
    for i in range(space.dimensions):
        e = np.asarray(space.basis_vector(i))
        check_equal(e.shape[0], space.dimensions)
        for j in range(space.dimensions):
            lt(abs(e[j] - 1.0) if j == i else abs(e[j]), eq)


def basis_column_vectors_correct(space) -> None:
    eq = space.tolerances.equivalence
    indices = list(range(min(space.dimensions, 3)))
    mat = np.asarray(space.basis_column_vectors(indices))
    check_equal(mat.shape, (space.dimensions, len(indices)))
    for col, idx in enumerate(indices):
        for row in range(space.dimensions):
            lt(abs(mat[row, col] - 1.0) if row == idx else abs(mat[row, col]), eq)


def concatenate_bases_correct(space) -> None:
    rng, eq = _rng(space), space.tolerances.equivalence
    subspaces, total = [], 0
    for k in range(1, min(space.dimensions, 4) + 1):
        subspaces.append(space.subspace(rng.orthogonal_matrix(space.dimensions, k), 1.0, True))
        total += k
    combined = np.asarray(space.concatenate_bases(subspaces))
    check_equal(combined.shape, (space.dimensions, total))
    offset = 0
    for sub in subspaces:
        lt(np.max(np.abs(combined[:, offset:offset + sub.subspace_dimensions] - sub.basis_matrix)), eq)
        offset += sub.subspace_dimensions


# ------------------------------------------------------------------ 4. metric-weighted ops
def get_quadratic_weighted_vector_matches_multiplication(space) -> None:
    v = _rng(space).real_vector(space.dimensions)
    lt(np.linalg.norm(space.get_metric_weighted_vector(v) - space.metric_matrix @ v), space.tolerances.equivalence)


def get_quadratic_weighted_columns_matches_multiplication(space) -> None:
    b = _rng(space).real_matrix(space.dimensions, min(space.dimensions, 5))
    lt(_fro(space.get_metric_weighted_column_vectors(b) - space.metric_matrix @ b), space.tolerances.equivalence)


def get_quadratic_gram_matrix_matches_formula(space) -> None:
    b = _rng(space).real_matrix(space.dimensions, min(space.dimensions, 4))
    lt(_fro(space.get_metric_gram_matrix(b) - b.T @ space.metric_matrix @ b), space.tolerances.equivalence)


def get_reciprocal_frame_property(space) -> None:
    if space.is_degenerate:
        return
    cols = min(space.dimensions, 4)
    a = space.random_orthonormal_matrix()[:, :cols]
    a_rec = space.get_reciprocal_frame(a)
    lt(_fro(a.T @ space.metric_matrix @ a_rec - np.eye(cols)), space.tolerances.geometric)


# ---------------------------------------------------------------- 5. orthogonality, alignment
def is_metric_isometry_check(space) -> None:
    rng, z = _rng(space), space.tolerances.zero
    if space.is_positive_definite or not space.is_degenerate:
        k = min(space.dimensions, 3)
        ortho = rng.real_matrix(space.dimensions, k).copy()
        for j in range(k):
            for i in range(j):
                dot = space.inner_product(ortho[:, j], ortho[:, i])
                norm_i = space.norm_squared(ortho[:, i])
                if abs(norm_i) > z:
                    ortho[:, j] -= (dot / norm_i) * ortho[:, i]
            norm_j = space.norm_squared(ortho[:, j])
            if abs(norm_j) > z:
                ortho[:, j] *= 1.0 / math.sqrt(abs(norm_j))
        check(space.is_metric_isometry(ortho), "Metric Gram–Schmidt frame must be a metric isometry")
    else:
        space.is_metric_isometry(rng.real_matrix(space.dimensions, 2))  # must not throw


def align_bases_check(space) -> None:
    if not space.is_pseudo_euclidean:
        return
    rng, geo = _rng(space), space.tolerances.geometric
    k = min(space.dimensions, 3)
    source = (space.random_bivector(rng.generator) * 1.5).exp_as_matrix()[:, :k]
    r = (space.random_bivector(rng.generator) * 0.1).exp_as_matrix()
    target = r @ source
    aligned, normals = space.align_bases(source, target)
    check_equal(np.asarray(aligned).shape, (space.dimensions, k))
    check_equal(np.asarray(normals).shape[0], space.dimensions)
    lt(_fro(aligned - target), 10000 * geo, "aligned basis must reproduce the target")
    if not space.is_degenerate:
        t = SylvesterSimilitude(space, normals, 1.0).get_similarity_matrix()
        lt(_fro(t @ source - target), 1000 * geo, "composed reflections must send source onto target")
        for j in range(t.shape[1]):
            lt(abs(space.norm_squared(t[:, j]) - space.metric_matrix_diagonal_item(j)), 1000 * geo)
        for i in range(t.shape[1]):
            for j in range(i + 1, t.shape[1]):
                lt(abs(space.inner_product(t[:, i], t[:, j])), 1000 * geo)


# ------------------------------------------------------------------ 6. isometry, similarity
def is_isometry_map_check(space) -> None:
    if not space.is_pseudo_euclidean:
        return
    rng = _rng(space)
    r = (space.random_bivector(rng.generator) * 0.1).exp_as_matrix()
    check(space.is_isometry_map(r), "exp(B) must be an isometry")
    check(not space.is_isometry_map(rng.real_matrix(space.dimensions, space.dimensions)), "random matrix is not an isometry")


def is_anti_isometry_map_check(space) -> None:
    rng = _rng(space)
    if space.is_positive_definite:
        check(not space.is_anti_isometry_map(-np.eye(space.dimensions)), "-I is not an anti-isometry")
    space.is_anti_isometry_map(rng.real_matrix(space.dimensions, space.dimensions))  # must not throw


def get_similarity_map_ratio_check(space) -> None:
    scale = 2.0
    error, sigma = space.get_similarity_map_ratio(scale * np.eye(space.dimensions))
    lt(error, space.tolerances.geometric)
    lt(abs(sigma - scale * scale), space.tolerances.equivalence)
    _, sigma = space.get_similarity_map_ratio(_rng(space).real_matrix(space.dimensions, space.dimensions))
    check(math.isfinite(sigma))


def estimate_similarity_scale_check(space) -> None:
    scale = 1.5
    lt(abs(space.estimate_similarity_scale(scale * np.eye(space.dimensions)) - scale * scale), space.tolerances.geometric)


# ----------------------------------------------------------------------- 7. optimal rotations
def get_optimal_frame_rotation_matrix_check(space) -> None:
    rng, geo = _rng(space), space.tolerances.geometric
    k = min(space.dimensions, 5)
    a = rng.real_matrix(space.dimensions, k)
    if space.is_positive_definite:
        f1 = rng.real_matrix(space.dimensions, space.dimensions)
        f2 = rng.real_matrix(space.dimensions, space.dimensions)
        true_isometry = space.get_optimal_frame_rotation_matrix(f1, f2)
        b = true_isometry @ a
        r = space.get_optimal_frame_rotation_matrix(a, b)
        lt(_fro(r.T @ space.metric_matrix @ r - space.metric_matrix), geo)
        lt(_fro(r @ a - b), geo * _fro(b))


def get_optimal_subspace_rotation_matrix_check(space) -> None:
    if not space.is_pseudo_euclidean:
        return
    rng = _rng(space)
    k = min(space.dimensions, 3)
    a, b = rng.real_matrix(space.dimensions, k), rng.real_matrix(space.dimensions, k)
    if space.is_positive_definite:
        r = space.get_optimal_subspace_rotation_matrix(a, b)
        lt(_fro(r.T @ space.metric_matrix @ r - space.metric_matrix), space.tolerances.geometric)


def get_optimal_frame_rotation_matrix_via_newton_check(space) -> None:
    if not space.is_euclidean:
        return
    rng = _rng(space)
    k = min(space.dimensions, 4)
    a, b = rng.real_matrix(space.dimensions, k), rng.real_matrix(space.dimensions, k)
    r = space.get_optimal_frame_rotation_matrix_via_newton(a, b)
    lt(_fro(r.T @ space.metric_matrix @ r - space.metric_matrix), space.tolerances.geometric)


# ------------------------------------------------------------------- 8. subspace creation
def scalar_and_pseudoscalar_correct(space) -> None:
    eq = space.tolerances.equivalence
    s = space.scalar(2.5)
    check_equal(s.subspace_dimensions, 0)
    lt(abs(s.weight - 2.5), eq)
    ps = space.pseudoscalar(3.0)
    check_equal(ps.subspace_dimensions, space.dimensions)
    lt(abs(ps.weight - 3.0), eq)
    lt(_fro(ps.basis_matrix - np.eye(space.dimensions)), eq)


def subspace_and_vector_correct(space) -> None:
    rng, eq = _rng(space), space.tolerances.equivalence
    v = rng.real_vector(space.dimensions)
    vec_sub = space.vector(v, 2.0)
    check_equal(vec_sub.subspace_dimensions, 1)
    lt(abs(vec_sub.weight - 2.0 * np.linalg.norm(v)), eq)
    lt(abs(np.linalg.norm(vec_sub.basis_matrix[:, 0]) - 1.0), eq)
    k = min(space.dimensions, 3)
    sub = space.subspace(rng.real_matrix(space.dimensions, k), 1.5)
    check_equal(sub.subspace_dimensions, k)
    q = sub.basis_matrix
    lt(np.max(np.abs(q.T @ q - np.eye(k))), eq)


def hyperplane_from_euclidean_normal_correct(space) -> None:
    normal = _rng(space).real_vector(space.dimensions)
    hyper = space.hyperplane_from_euclidean_normal(normal, 2.0)
    check_equal(hyper.subspace_dimensions, space.dimensions - 1)
    for c in range(hyper.basis_matrix.shape[1]):
        lt(abs(float(normal @ hyper.basis_matrix[:, c])), space.tolerances.geometric)
    lt(abs(hyper.weight - 2.0 * np.linalg.norm(normal)), space.tolerances.equivalence)


def bivector_subspace_from_matrix_correct(space) -> None:
    biv = space.random_bivector_subspace(_rng(space).generator)
    if abs(biv.weight) <= space.tolerances.zero:
        return
    original = biv.get_bivector_matrix()
    sub = space.bivector_subspace_from_matrix(original)
    check_equal(sub.subspace_dimensions, 2)
    rec = sub.get_bivector_matrix()
    lt(min(_fro(rec - original), _fro(rec + original)), space.tolerances.geometric)
    lt(abs(abs(sub.weight) - abs(biv.weight)), space.tolerances.equivalence)


# ----------------------------------------------------------------- 9. similitudes, bivectors
def similitude_from_bivector_matrix_check(space) -> None:
    if not space.is_pseudo_euclidean:
        return
    biv = space.random_bivector(_rng(space).generator) * 0.1
    sim = space.similitude_from_bivector_isometry_generator_matrix(biv.get_isometry_generator_matrix())
    r, m = sim.get_similarity_matrix(), space.metric_matrix
    expected = m if abs(sim.scaling_factor - 1.0) < space.tolerances.equivalence else sim.scaling_factor ** 2 * m
    lt(_fro(r.T @ m @ r - expected), space.tolerances.geometric)


def similitude_from_isometry_matrix_check(space) -> None:
    if not space.is_pseudo_euclidean:
        return
    r = (space.random_bivector(_rng(space).generator) * 0.1).exp_as_matrix()
    sim = space.similitude_from_isometry_matrix(r, 1.0)
    lt(_fro(r - sim.get_similarity_matrix()), space.tolerances.geometric)


def similitude_from_similarity_matrix_check(space) -> None:
    if not space.is_pseudo_euclidean or space.is_degenerate:
        return
    r = (space.random_bivector(_rng(space).generator) * 0.1).exp_as_matrix()
    s = 1.5 * r
    sim = space.similitude_from_similarity_matrix(s)
    lt(_fro(s - sim.get_similarity_matrix()), 10 * space.tolerances.geometric)
    lt(abs(sim.scaling_factor - 1.5), space.tolerances.equivalence)


def similitude_from_bivector_check(space) -> None:
    rng = _rng(space)
    u = space.random_vector(rng.generator)
    v = space.random_vector(rng.generator)
    sub = space.bivector_subspace(u.basis_matrix[:, 0], v.basis_matrix[:, 0], 2.0)
    sim = space.similitude_from_bivector(sub, 1.5)
    r, m = sim.get_similarity_matrix(), space.metric_matrix
    lt(_fro(r.T @ m @ r - sim.scaling_factor ** 2 * m), 10 * space.tolerances.geometric)


def identity_similitude_check(space) -> None:
    f = 2.435
    sim = space.identity_similitude(f)
    lt(_fro(sim.get_similarity_matrix() - f * np.eye(space.dimensions)), space.tolerances.equivalence)
    lt(abs(sim.scaling_factor - f), space.tolerances.equivalence)


# ----------------------------------------------------------------------- 10. rotor logarithms
def bivector_subspace_from_rotor_matrix_roundtrip(space) -> None:
    if space.is_degenerate:
        return
    biv = space.bivector_from_subspace(space.random_bivector_subspace(_rng(space).generator)) * 0.05
    r = biv.exp_as_matrix()
    recovered = space.bivector_from_rotor_matrix(r)
    lt(_fro(r - recovered.exp_as_matrix()), space.tolerances.geometric)
    lt(_fro(biv.coefficients_matrix - recovered.coefficients_matrix), space.tolerances.geometric * 10)


def bivector_from_rotor_matrix_roundtrip(space) -> None:
    if not space.is_euclidean or space.is_degenerate:
        return
    biv = space.random_bivector(_rng(space).generator) * 0.05
    r = biv.exp_as_matrix()
    recovered = space.bivector_from_rotor_matrix(r)
    lt(_fro(r - recovered.exp_as_matrix()), space.tolerances.geometric)
    lt(_fro(biv.coefficients_matrix - recovered.coefficients_matrix), space.tolerances.geometric * 10)


def bivector_from_rotor_similitude_check(space) -> None:
    biv = space.random_bivector(_rng(space).generator) * 0.05
    recovered = space.bivector_from_rotor_similitude(biv.exp())
    lt(_fro(biv.coefficients_matrix - recovered.coefficients_matrix), space.tolerances.geometric * 10)


# --------------------------------------------------------------------------- 12. eigenspaces
def get_eigenspaces_check(space) -> None:
    a = _rng(space).real_matrix(space.dimensions, space.dimensions)
    eigenspaces = space.get_standard_eigenspaces(a)
    check(eigenspaces is not None)
    for value in eigenspaces.values():
        check(value is not None and value.subspace_dimensions >= 1)


def get_generalized_eigenspaces_check(space) -> None:
    a = _rng(space).real_matrix(space.dimensions, space.dimensions)
    spaces = space.get_generalized_eigenspaces(a)
    check(spaces is not None)
    for value in spaces.values():
        check(value.subspace_dimensions >= 1)


# ------------------------------------------------------------------- 13. coordinate transform
def get_quadratic_coordinate_transform_check(space) -> None:
    if not space.is_positive_definite:
        return
    t = space.get_metric_coordinate_transform()
    check(t is not None)
    eq = space.tolerances.equivalence
    lt(_fro(t.T @ t - space.metric_matrix), eq)
    if space.is_diagonal:
        diag = space.get_metric_matrix_diagonal()
        for i in range(space.dimensions):
            lt(abs(t[i, i] - math.sqrt(diag[i])), eq)
            for j in range(space.dimensions):
                if i != j:
                    lt(abs(t[i, j]), eq)


# ---------------------------------------------------------------------- 14-15. misc properties
def to_ga_text_and_latex_no_exception(space) -> None:
    v = _rng(space).real_vector(space.dimensions)
    space.to_ga_text(v)
    space.to_ga_latex(v)


def is_valid_and_matrix_items_check(space) -> None:
    check(space.is_valid())
    m, eq = space.metric_matrix, space.tolerances.equivalence
    for i in range(space.dimensions):
        lt(abs(space.metric_matrix_diagonal_item(i) - m[i, i]), eq)
        for j in range(space.dimensions):
            lt(abs(space.metric_matrix_item(i, j) - m[i, j]), eq)
    if space.is_diagonal:
        for i in range(space.dimensions):
            for j in range(space.dimensions):
                if i != j:
                    lt(abs(space.metric_matrix_item(i, j)), eq)


def get_metric_matrix_and_inverse_check(space) -> None:
    eq = space.tolerances.equivalence
    lt(_fro(space.get_metric_matrix() - space.metric_matrix), eq)
    if not space.is_degenerate:
        lt(_fro(space.get_metric_matrix_inverse() - space.metric_matrix_inverse), eq)


def inverse_pseudoscalar_weight_check(space) -> None:
    weight = space.inverse_pseudoscalar_weight()
    value = space.metric_matrix_determinant[2]
    det_inv = 1.0 / value if value != 0.0 else math.inf
    n = space.dimensions
    reverse_is_negative = (n * (n - 1) // 2) % 2 == 1
    expected = -det_inv if reverse_is_negative else det_inv
    if not math.isinf(expected):
        lt(abs(weight - expected), space.tolerances.equivalence)


def is_same_quadratic_check(space) -> None:
    check(space.is_same_metric(space))


def is_similarity_map_check(space) -> None:
    ok, sigma = space.is_similarity_map(2.0 * np.eye(space.dimensions))
    check(ok)
    check(math.isfinite(sigma))
    lt(abs(sigma - 4.0), space.tolerances.equivalence)


# ------------------------------------------------------------ 16. utility & basis subspaces
def scalar_zero_and_vector_zero_check(space) -> None:
    z = space.tolerances.zero
    sz = space.scalar_zero()
    check_equal(sz.subspace_dimensions, 0)
    lt(abs(sz.weight), z)
    vz = space.vector_zero()
    check_equal(vz.subspace_dimensions, 0)
    lt(abs(vz.weight), z)


def basis_subspaces_check(space) -> None:
    check_equal(space.basis_subspace(0).subspace_dimensions, 1)
    if space.dimensions >= 2:
        check_equal(space.basis_subspace(0, 1).subspace_dimensions, 2)
    check_equal(len(list(space.basis_subspaces())), 2 ** space.dimensions)
    if space.dimensions >= 2:
        for s in space.basis_subspaces(2):
            check_equal(s.subspace_dimensions, 2)


def subspace_from_rows_columns_enumerable_check(space) -> None:
    k = min(space.dimensions, 2)
    matrix = _rng(space).real_matrix(space.dimensions, k)
    check_equal(space.subspace_from_columns(matrix).subspace_dimensions, k)
    check_equal(space.subspace_from_rows(matrix.T).subspace_dimensions, k)
    check_equal(space.subspace([matrix[:, j] for j in range(k)]).subspace_dimensions, k)


def subspace_from_dictionary_check(space) -> None:
    sub = space.subspace_from_blade_terms({})
    check_equal(sub.subspace_dimensions, 0)
    lt(abs(sub.weight), space.tolerances.zero)


# --------------------------------------------------------------- 17. bivectors, multivectors
def bivector_and_multivector_check(space) -> None:
    check(space.zero_bivector() is not None)
    rng = _rng(space)
    u = space.random_vector(rng.generator).basis_matrix[:, 0]
    v = space.random_vector(rng.generator).basis_matrix[:, 0]
    check(space.bivector_from_outer_product(u, v) is not None)
    sub = space.bivector_subspace(u, v)
    check(space.bivector_from_subspace(sub) is not None)
    check(space.bivector_from_subspace_sum([sub, sub]) is not None)
    if space.dimensions == 2:
        check_equal(space.bivector_subspace_2d(2.0).subspace_dimensions, 2)
    if space.dimensions == 3:
        check_equal(space.bivector_subspace_3d(1.0, 2.0, 3.0).subspace_dimensions, 2)
        check_equal(space.trivector_3d(5.0).subspace_dimensions, 3)


# -------------------------------------------------------------------- 18. random generators
def random_generators_check(space) -> None:
    g = _rng(space).generator
    check_equal(space.random_scalar(g).subspace_dimensions, 0)
    check_equal(space.random_vector(g).subspace_dimensions, 1)
    if space.dimensions >= 2:
        check_equal(space.random_bivector_subspace(g).subspace_dimensions, 2)
    if space.dimensions >= 1:
        check_equal(space.random_hyperplane(g).subspace_dimensions, space.dimensions - 1)
    k = min(space.dimensions, 3)
    check_equal(space.random_subspace(k, g).subspace_dimensions, k)


def storage_kind_is_symmetric(space) -> None:
    check_equal(space.metric_matrix_kind, QuadraticSpaceMetricMatrixKind.SYMMETRIC)


def tolerances_is_valid(space) -> None:
    check(space.tolerances is not None and space.tolerances.is_valid())


def vector_from_double_array_works(space) -> None:
    rng, dim = _rng(space), space.dimensions
    array = np.array([rng.next_double() for _ in range(dim)])
    sub = space.vector(array)
    norm = math.sqrt(float(np.sum(array * array)))
    if norm > space.tolerances.zero:
        check_equal(sub.subspace_dimensions, 1)
        lt(abs(float(sub.basis_matrix[:, 0] @ (array / norm)) - 1.0), space.tolerances.equivalence)
    else:
        check_equal(sub.subspace_dimensions, 0)
    if dim >= 2:
        sub2 = space.vector(*array[: dim - 1])
        check_equal(sub2.subspace_dimensions, 1)
        lt(abs(sub2.basis_matrix[dim - 1, 0]), space.tolerances.zero)
    check_equal(space.vector().subspace_dimensions, 0)


def basis_subspace_params_works(space) -> None:
    indices = (0, 2, 3)
    if all(i < space.dimensions for i in indices):
        sub = space.basis_subspace(*indices)
        check_equal(sub.subspace_dimensions, len(indices))
        basis, eq = sub.basis_matrix, space.tolerances.equivalence
        for r in range(space.dimensions):
            for c, idx in enumerate(indices):
                lt(abs(basis[r, c] - 1.0) if r == idx else abs(basis[r, c]), eq)


def similitude_with_normals_works(space) -> None:
    if not space.is_pseudo_euclidean:
        return
    normals = _rng(space).real_matrix(space.dimensions, min(space.dimensions, 3))
    sim = space.similitude(normals, 1.5)
    r, m = sim.get_similarity_matrix(), space.metric_matrix
    lt(_fro(r.T @ m @ r - 2.25 * m), 100 * space.tolerances.geometric)


def derived_properties_are_correct(space) -> None:
    check_equal(space.is_non_euclidean, not space.is_euclidean)
    check_equal(space.is_non_euclidean_diagonal, space.is_diagonal and not space.is_euclidean)
    check_equal(space.is_non_diagonal, not space.is_diagonal)


ALL_VALIDATIONS = (
    quadratic_properties_consistent, metric_matrix_is_consistent, metric_matrix_inverse_correct,
    metric_matrix_determinant_correct, inner_product_matches_formula, norm_squared_matches_inner_product,
    distance_squared_matches_formula, distance_and_norm_relations, is_null_vector_correct, basis_vector_correct,
    basis_column_vectors_correct, concatenate_bases_correct, get_quadratic_weighted_vector_matches_multiplication,
    get_quadratic_weighted_columns_matches_multiplication, get_quadratic_gram_matrix_matches_formula,
    get_reciprocal_frame_property, is_metric_isometry_check, align_bases_check, is_isometry_map_check,
    is_anti_isometry_map_check, get_similarity_map_ratio_check, estimate_similarity_scale_check,
    get_optimal_frame_rotation_matrix_check, get_optimal_subspace_rotation_matrix_check,
    get_optimal_frame_rotation_matrix_via_newton_check, scalar_and_pseudoscalar_correct, subspace_and_vector_correct,
    hyperplane_from_euclidean_normal_correct, bivector_subspace_from_matrix_correct,
    similitude_from_bivector_matrix_check, similitude_from_isometry_matrix_check,
    similitude_from_similarity_matrix_check, similitude_from_bivector_check, identity_similitude_check,
    get_eigenspaces_check, get_generalized_eigenspaces_check, get_quadratic_coordinate_transform_check,
    to_ga_text_and_latex_no_exception, is_valid_and_matrix_items_check, get_metric_matrix_and_inverse_check,
    inverse_pseudoscalar_weight_check, is_same_quadratic_check, is_similarity_map_check,
    scalar_zero_and_vector_zero_check, basis_subspaces_check, subspace_from_rows_columns_enumerable_check,
    subspace_from_dictionary_check, bivector_and_multivector_check, random_generators_check,
    storage_kind_is_symmetric, tolerances_is_valid, vector_from_double_array_works, basis_subspace_params_works,
    similitude_with_normals_works, derived_properties_are_correct,
)

# Ported but commented out of the C# ValidateAll.
EXTRA_VALIDATIONS = (
    bivector_subspace_from_rotor_matrix_roundtrip,
    bivector_from_rotor_matrix_roundtrip,
    bivector_from_rotor_similitude_check,
)


def get_spaces(max_dim: int = 11, seed: int = 0) -> list[tuple[str, SylvesterQuadraticSpace]]:
    shared = CsRandom(seed)
    configs = [("Euclidean", SylvesterQuadraticSpace.euclidean(n)) for n in range(2, max_dim + 1)]
    configs += [("Minkowski", SylvesterQuadraticSpace.minkowski(n)) for n in range(4, max_dim + 1)]
    configs += [("Galilean", SylvesterQuadraticSpace.galilean(n)) for n in range(3, max_dim + 1)]
    configs += [("Random Positive", SylvesterQuadraticSpace.diagonal(
        [1.0 + 0.5 * shared.next_double() for _ in range(n)])) for n in range(2, max_dim + 1)]
    configs += [("Random Indefinite", SylvesterQuadraticSpace.diagonal(
        [shared.next_double() * 2 - 1 for _ in range(n)])) for n in range(4, max_dim + 1)]
    configs += [("Degenerate", SylvesterQuadraticSpace.diagonal(
        [0.0 if i == 0 else 1.0 for i in range(n)])) for n in range(3, max_dim + 1)]
    dense = [("Dense " + name, space.to_sylvester_space(shared.orthogonal_matrix(space.dimensions)))
             for name, space in configs]
    return configs + dense


# Checks whose C# assertions contradict the C# library itself; they fail in C# as well. Each entry maps a check
# to (space-name predicate, reason). validate_all reports these as known rather than unexpected failures.
# ------------------------------------------------------------------------------------------------
# Corrected versions of the six C# checks listed in KNOWN_CSHARP_DEFECTS. These are the Python
# twins of the C# replacements in CSharpUpdates.cs; ``validate_all(validations=CORRECTED_VALIDATIONS)``
# runs them, and they pass on every space.
# ------------------------------------------------------------------------------------------------
def corrected_quadratic_properties_consistent(space) -> None:
    """Minkowski / Galilean are read from the diagonal of M in user coordinates, as the library
    defines them; a non-diagonal M is neither. The other properties stay spectral."""
    dim, tol = space.dimensions, space.tolerances
    diag = _spectral_diagonal(space)
    check_equal(space.is_non_diagonal, not space.is_diagonal)
    check_equal(space.is_euclidean, bool(np.all(np.abs(diag - 1.0) <= tol.equivalence)))
    if dim >= 2 and space.is_diagonal:
        d = np.diag(np.asarray(space.metric_matrix, dtype=float))
        head_ones = bool(np.all(np.abs(d[:-1] - 1.0) <= tol.equivalence))
        check_equal(space.is_minkowski, head_ones and abs(d[-1] + 1.0) <= tol.equivalence)
        check_equal(space.is_galilean, head_ones and abs(d[-1]) <= tol.equivalence)
    else:
        check(not space.is_minkowski)
        check(not space.is_galilean)
    check_equal(space.is_positive_definite, bool(np.all(diag > tol.zero)))
    check_equal(space.is_degenerate, bool(np.any(np.abs(diag) <= tol.rank)))
    check_equal(space.is_non_euclidean, not space.is_euclidean)
    check_equal(space.is_non_euclidean_diagonal, space.is_diagonal and not space.is_euclidean)


def corrected_metric_matrix_determinant_correct(space) -> None:
    """The log|det| comparison is made only for a non-singular metric."""
    tol = space.tolerances
    _sign, log_abs, value = space.metric_matrix_determinant
    expected = float(np.linalg.det(space.metric_matrix))
    lt(abs(value - expected), tol.equivalence)
    value_inverse = 1.0 / value if value != 0.0 else math.inf
    if abs(expected) > tol.zero:
        lt(abs(value_inverse - 1.0 / expected), 10000 * tol.equivalence)
        lt(abs(log_abs - math.log(abs(expected))), tol.equivalence)
    else:
        check(math.isinf(value_inverse))


def corrected_is_metric_isometry_check(space) -> None:
    """IsMetricIsometry(A) tests AᵀMA = M for a square A. A rotor matrix exp(C·M) is such a map,
    a non-isometric multiple of it is not, and a rectangular frame is rejected."""
    rng = _rng(space)
    n = space.dimensions
    if space.is_degenerate:
        space.is_metric_isometry(rng.real_matrix(n, 2))  # must not throw
        return
    r = (space.random_bivector(rng.generator) * 0.1).exp_as_matrix()
    check(space.is_metric_isometry(r), "a rotor matrix must be a metric isometry")
    check(not space.is_metric_isometry(1.5 * r), "a scaled rotor matrix is not an isometry")
    check(not space.is_metric_isometry(r[:, :max(1, n - 1)]), "a rectangular frame is not an isometry")


def corrected_align_bases_check(space) -> None:
    """AlignBases returns (aligned, S) with aligned = S·source and S an n×n metric isometry."""
    if not space.is_pseudo_euclidean:
        return
    rng, geo = _rng(space), space.tolerances.geometric
    k = min(space.dimensions, 3)
    source = (space.random_bivector(rng.generator) * 1.5).exp_as_matrix()[:, :k]
    r = (space.random_bivector(rng.generator) * 0.1).exp_as_matrix()
    target = r @ source
    aligned, s_map = space.align_bases(source, target)
    n = space.dimensions
    check_equal(np.asarray(aligned).shape, (n, k))
    check_equal(np.asarray(s_map).shape, (n, n))
    lt(_fro(aligned - target), 10000 * geo, "aligned basis must reproduce the target")
    lt(_fro(s_map @ source - aligned), 1000 * geo, "aligned must equal S·source")
    m = np.asarray(space.metric_matrix, dtype=float)
    lt(_fro(s_map.T @ m @ s_map - m), 1000 * geo, "S must be a metric isometry")


def corrected_estimate_similarity_scale_check(space) -> None:
    """EstimateSimilarityScale returns s; EstimateSimilarityScaleSquared returns s²."""
    scale = 1.5
    sm = scale * np.eye(space.dimensions)
    if space.is_degenerate and np.allclose(space.metric_matrix, 0.0):
        return
    lt(abs(space.estimate_similarity_scale(sm) - scale), space.tolerances.geometric)
    lt(abs(space.estimate_similarity_scale_squared(sm) - scale * scale), space.tolerances.geometric)


def corrected_get_quadratic_coordinate_transform_check(space) -> None:
    """Only LᵀL = M is required; the diagonal-form check applies when M is diagonal *and* the
    transform is diagonal (a rotated identity metric has the rotation as its transform)."""
    if not space.is_positive_definite:
        return
    t = space.get_metric_coordinate_transform()
    check(t is not None)
    eq = space.tolerances.equivalence
    lt(_fro(t.T @ t - space.metric_matrix), eq)
    t = np.asarray(t, dtype=float)
    if space.is_diagonal and _fro(t - np.diag(np.diag(t))) <= eq:
        diag = space.get_metric_matrix_diagonal()
        for i in range(space.dimensions):
            lt(abs(abs(t[i, i]) - math.sqrt(diag[i])), eq)


_CORRECTIONS = {
    "quadratic_properties_consistent": corrected_quadratic_properties_consistent,
    "metric_matrix_determinant_correct": corrected_metric_matrix_determinant_correct,
    "is_metric_isometry_check": corrected_is_metric_isometry_check,
    "align_bases_check": corrected_align_bases_check,
    "estimate_similarity_scale_check": corrected_estimate_similarity_scale_check,
    "get_quadratic_coordinate_transform_check": corrected_get_quadratic_coordinate_transform_check,
}
CORRECTED_VALIDATIONS = tuple(_CORRECTIONS.get(v.__name__, v) for v in ALL_VALIDATIONS)


KNOWN_CSHARP_DEFECTS = {
    "estimate_similarity_scale_check": (
        lambda name: True,
        "the check expects s² but EstimateSimilarityScale returns s (EstimateSimilarityScaleSquared returns s²)"),
    "align_bases_check": (
        lambda name: True,
        "the check reads AlignBases' second result as reflection normals, but it is the similitude matrix S "
        "with aligned = S·source"),
    "is_metric_isometry_check": (
        lambda name: True,
        "the check passes an n×k frame with k < n, and IsMetricIsometry returns false for any non-square matrix"),
    "quadratic_properties_consistent": (
        lambda name: name in ("Dense Minkowski", "Dense Galilean"),
        "the check infers Minkowski/Galilean from the spectrum, while the library reads the diagonal pattern of M "
        "in user coordinates, which a dense frame does not have"),
    "get_quadratic_coordinate_transform_check": (
        lambda name: name == "Dense Euclidean",
        "the check assumes a diagonal M has a diagonal coordinate transform, but for a rotated identity metric "
        "the transform is the rotation Qᵀ"),
    "metric_matrix_determinant_correct": (
        lambda name: name in ("Dense Galilean", "Dense Degenerate"),
        "for a singular metric the check compares log|det| = −∞ with the log of a rounding-noise determinant "
        "whenever that noise happens to be positive"),
}


def known_defect(space_name: str, check_name: str) -> str | None:
    entry = KNOWN_CSHARP_DEFECTS.get(check_name)
    return entry[1] if entry and entry[0](space_name) else None


def validate_all(max_dim: int = 11, seed: int = 0, out: Callable[[str], None] = print, stop_on_failure: bool = True,
                 validations=ALL_VALIDATIONS) -> list[tuple[str, int, str, str, str | None]]:
    """Run every validation on every space. Returns ``(space, dim, check, error, known_reason)`` for each
    failure; ``known_reason`` is set for the C# check defects in :data:`KNOWN_CSHARP_DEFECTS`. With
    ``stop_on_failure`` the first *unexpected* failure is re-raised (C# stops at any failure)."""
    out("Starting QuadraticSpace validations...")
    failures = []
    for name, space in get_spaces(max_dim, seed):
        out(f"Validating {name} space (dim={space.dimensions})")
        unexpected = 0
        for validation in validations:
            try:
                validation(space)
            except Exception as exc:  # noqa: BLE001
                reason = known_defect(name, validation.__name__)
                failures.append((name, space.dimensions, validation.__name__, f"{type(exc).__name__}: {exc}", reason))
                if reason is None:
                    unexpected += 1
                    out(f"  {name} validation FAILED in {validation.__name__}: {exc}")
                    if stop_on_failure:
                        raise
        if not unexpected:
            out(f"  {name} validation passed (apart from known C# check defects).")
    n_unexpected = sum(1 for f in failures if f[4] is None)
    out("All DiagonalQuadraticSpace validations passed." if not n_unexpected
        else f"{n_unexpected} unexpected validation failures.")
    out("----------------------------------------------")
    out("")
    return failures
