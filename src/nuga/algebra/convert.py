"""Conversions between multivectors and the subspaces, bivectors and similitudes of the quadratic spaces.

A subspace of ``nuga.subspaces`` is a blade ``w · q_1 ∧ ... ∧ q_k``, a bivector of ``nuga.bivectors`` is a grade-2
multivector, and a similitude of ``nuga.similitudes`` is a scaling times a product of reflections, which is a versor.
The quadratic spaces work with n×k matrices, so they are the better choice for blades and orthogonal maps in
large dimensions. Multivectors represent sums of blades of any grade, which the matrices cannot.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from ..kernels.utils import real_array
from .algebra import GeometricAlgebra, as_algebra
from .multivector import Multivector


def blade_from_columns(space, basis, weight: float = 1.0) -> Multivector:
    """``weight · b_1 ∧ ... ∧ b_k`` for the columns of a matrix; the coefficients are its k×k minors."""
    algebra = as_algebra(space)
    b = real_array(basis)
    n, k = b.shape
    if k > n:
        return algebra.zero()
    # For few columns the minors by determinants are exact to a few ulp and cheap. In high dimensions the
    # incremental wedge visits only non-zero terms.
    if math.comb(n, k) <= 5000 and k > 3:
        idx = np.array(list(combinations(range(n), k)))
        minors = np.linalg.det(b[idx, :]) * weight
        blades = [sum(1 << i for i in c) for c in idx.tolist()]
        return algebra.multivector(dict(zip(blades, minors.tolist())))
    return algebra.outer_product(algebra.vectors(b)) * weight


def blade_factors(blade: Multivector, tolerance: float = 1e-10) -> tuple[float, np.ndarray]:
    """``(c, B)`` with ``blade = c · b_1 ∧ ... ∧ b_k`` for the columns of the n×k matrix B.

    B has a k×k identity block in the rows of the largest coefficient c, and no entry above 1 in magnitude.
    Raises ``ValueError`` if the multivector is not a blade to within ``tolerance`` (relative).
    """
    grades = blade.grades()
    if len(grades) > 1:
        raise ValueError("a blade has only one grade")
    n = blade._dense_size(None)
    if not grades:
        return 0.0, np.zeros((n, 0))
    k = grades[0]
    pivot = max(blade.terms, key=lambda b: abs(blade.terms[b]))
    c = blade.terms[pivot]
    rows = [i for i in range(n) if pivot >> i & 1]
    b = np.zeros((n, k))
    for j, i in enumerate(rows):
        # Replacing column j of the pivot minor by row m of the blade gives the coordinate m of b_j.
        rest = pivot ^ (1 << i)
        for m in range(n):
            bit = 1 << m
            if rest & bit:
                continue
            v = blade.terms.get(rest | bit, 0.0)
            if v:
                passed = (rest >> (m + 1)).bit_count() - (rest >> (i + 1)).bit_count()
                b[m, j] = (-v if passed & 1 else v) / c
    if k > 1:
        error = blade_from_columns(blade.algebra, b, c) - blade
        if error.enorm() > tolerance * blade.enorm():
            raise ValueError("the k-vector is not a blade (an outer product of vectors)")
    return c, b


def from_subspace(subspace, algebra: GeometricAlgebra | None = None) -> Multivector:
    """The blade of a subspace of ``nuga.subspaces``."""
    if algebra is None:
        algebra = GeometricAlgebra.from_space(subspace.base_space)
    return blade_from_columns(algebra, subspace.basis_matrix, subspace.weight)


def to_subspace(blade: Multivector, space):
    """The subspace of ``space`` for a blade given in the same coordinates."""
    _check_metric(blade, space)
    c, b = blade_factors(blade)
    n = space.dimensions
    if b.shape[0] < n:
        b = np.vstack([b, np.zeros((n - b.shape[0], b.shape[1]))])
    return space.subspace(b, c, assume_orthonormal=False) if b.shape[1] else space.scalar(c)


def from_bivector(bivector, algebra: GeometricAlgebra | None = None) -> Multivector:
    """The grade-2 multivector of a bivector of ``nuga.bivectors``."""
    if algebra is None:
        algebra = GeometricAlgebra.from_space(bivector.base_space)
    return algebra.bivector(bivector.coefficients_matrix)


def to_bivector(bivector: Multivector, space):
    """The bivector of ``space`` for a grade-2 multivector in the same coordinates."""
    _check_metric(bivector, space)
    if not bivector.is_k_vector(2):
        raise ValueError("the multivector has terms that are not of grade 2")
    c = bivector.to_skew_matrix(space.dimensions)
    make = getattr(space, "bivector_from_coefficients_matrix", None) or space.bivector
    return make(c)


def from_similitude(similitude, algebra: GeometricAlgebra | None = None) -> Multivector:
    """The versor ``n_0 n_1 ...`` of the reflection normals of a similitude. Its scaling factor is not part of a
    versor, so it is ignored; see :class:`nuga.algebra.ScalingRotor` for scaled rotors."""
    if algebra is None:
        algebra = GeometricAlgebra.from_space(similitude.base_space)
    return algebra.geometric_product(algebra.vectors(similitude.reflection_vectors_matrix))


def to_similitude(versor: Multivector, space, scaling_factor: float = 1.0):
    """The similitude ``x -> scaling_factor · V x̂ V⁻¹``."""
    from .maps import Versor

    _check_metric(versor, space)
    return space.similitude_from_isometry_matrix(Versor(versor).to_matrix(space.dimensions), scaling_factor)


def _check_metric(x: Multivector, space) -> None:
    n = space.dimensions
    if x.span_dimension > n:
        raise ValueError(f"the multivector uses basis vectors beyond the dimension {n} of the space")
    metric = getattr(space, "metric_matrix", None)
    metric = np.eye(n) if metric is None else np.asarray(metric)
    d = x.algebra.dimension
    if (d is not None and d != n) or not np.array_equal(x.algebra.metric_matrix(n), metric):
        raise ValueError("the algebra and the space have different metrics")


__all__ = ["blade_factors", "blade_from_columns", "from_bivector", "from_similitude", "from_subspace",
           "to_bivector", "to_similitude", "to_subspace"]
