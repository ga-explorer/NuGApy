"""Port of ``Validations/EuclideanValidations.cs``: geometric-algebra identities of blades
(subspaces) in Euclidean space, written as FluentAssertions checks in C#.

Every ``x.Should().BeTrue(msg)`` / ``BeApproximately(v, tol, msg)`` becomes :func:`check` /
:func:`check_approx`, which raise :class:`AssertionError` with the C# message. As in C#,
all checks draw from one shared random source (``RandomGenerator = new Random(10)``);
:func:`reset_random` restores it.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from ..spaces.euclidean import EuclideanQuadraticSpace
from .random import CsRandom

random_generator = CsRandom(10)


def reset_random(seed: int = 10) -> None:
    global random_generator
    random_generator = CsRandom(seed)


def _rng() -> np.random.Generator:
    return random_generator.generator


def check(condition, message: str = "") -> None:
    if not bool(condition):
        raise AssertionError(message or "Expected condition to be true.")


def check_approx(actual, expected, tolerance: float, message: str = "") -> None:
    a, e = float(actual), float(expected)
    if not abs(a - e) <= tolerance:
        raise AssertionError(f"{message} (expected {e!r} +/- {tolerance!r}, got {a!r})")


def check_equal(actual, expected, message: str = "") -> None:
    if actual != expected:
        raise AssertionError(f"{message} (expected {expected!r}, got {actual!r})")


def get_space(n: int) -> EuclideanQuadraticSpace:
    return EuclideanQuadraticSpace.euclidean(n)


def _is_isometry(m: np.ndarray, tol: float) -> bool:
    """Math.NET-extension ``IsIsometry``: orthonormal columns (QᵀQ = I) within ``tol``."""
    m = np.asarray(m, dtype=float)
    return bool(np.max(np.abs(m.T @ m - np.eye(m.shape[1])), initial=0.0) <= tol)


def _rand_sub(space, grade, lo, hi):
    return space.random_subspace(grade, _rng(), lo, hi)


# ---------------------------------------------------------------------------------- 1. outer product
def outer_product_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for grade in range(n + 1):
        for _ in range(10):
            blade = _rand_sub(space, grade, 2.5, 2.5)
            check_equal(blade.grade, grade)
            check_equal(blade.subspace_dimensions, grade)
            check_equal(blade.space_dimensions, n)
            check_approx(blade.weight, 2.5, 1e-8)
            check(_is_isometry(blade.get_basis_matrix(), 1e-8))
            check(blade.negative().is_negative_subspace(blade))

    for ga in range(n + 1):
        a = _rand_sub(space, ga, -2.5, 2.5)
        for gb in range(n - ga + 1):
            b = _rand_sub(space, gb, -2.5, 2.5)
            r1, r2 = a.ga_op(b), b.ga_op(a)
            expected_sign = 1 if (ga * gb) % 2 == 0 else -1
            check_equal(r1.grade, ga + gb)
            check_equal(r2.grade, ga + gb)
            check(r1.is_same_span(r2))
            check_approx(r1.get_relative_scale(r2), expected_sign, 1e-8)
            for gc in range(n - (ga + gb) + 1):
                c = _rand_sub(space, gc, -2.5, 2.5)
                check(a.ga_op(b).ga_op(c).is_same_subspace(a.ga_op(b.ga_op(c))))


def fundamental_duality_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for ga in range(n + 1):
        a = _rand_sub(space, ga, -2.5, 2.5)
        for gb in range(n + 1):
            b = _rand_sub(space, gb, -2.5, 2.5)
            for gc in range(n + 1):
                c = _rand_sub(space, gc, -2.5, 2.5)
                left = a.ga_op(b).ga_lcp(c)
                right = a.ga_lcp(b.ga_lcp(c))
                if ga + gb > gc:
                    check(left.is_near_zero(), "Expected zero when gA + gB > gC")
                    check(right.is_near_zero(), "Expected zero when gA + gB > gC")
                else:
                    check(left.is_same_subspace(right),
                          f"Fundamental duality (A ∧ B) ⌋ C = A ⌋ (B ⌋ C) failed for grades ({ga},{gb},{gc}) in {n}D")


# ------------------------------------------------------------------- 2. reversion / involution
def reversion_involution_conjugate_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for grade in range(n + 1):
        for _ in range(5):
            blade = _rand_sub(space, grade, -3.0, 3.0)
            check(blade.ga_reverse().ga_reverse().is_same_subspace(blade), "˜(˜A) = A")
            check(blade.ga_grade_involution().ga_grade_involution().is_same_subspace(blade), "ˆ(ˆA) = A")
            reverse_sign = 1.0 if (grade * (grade - 1) // 2) % 2 == 0 else -1.0
            check(blade.ga_reverse().is_same_subspace(blade.times(reverse_sign)),
                  f"˜A = (-1)^{{k(k-1)/2}} A must hold for grade-{grade} blades")
            involution_sign = 1.0 if grade % 2 == 0 else -1.0
            check(blade.ga_grade_involution().is_same_subspace(blade.times(involution_sign)),
                  f"ˆA = (-1)^k A must hold for grade-{grade} blades")
            conj1 = blade.ga_clifford_conjugate()
            conj2 = blade.ga_reverse().ga_grade_involution()
            conj3 = blade.ga_grade_involution().ga_reverse()
            check(conj1.is_same_subspace(conj2), "A† = ˆ(˜A)")
            check(conj1.is_same_subspace(conj3), "A† = ˜(ˆA)")
            clifford_sign = 1.0 if (grade * (grade + 1) // 2) % 2 == 0 else -1.0
            check(conj1.is_same_subspace(blade.times(clifford_sign)),
                  f"A† = (-1)^{{k(k+1)/2}} A must hold for grade-{grade} blades")


# --------------------------------------------------------------------------- 3. vector identities
def vector_geometric_product_identities_validations(space: EuclideanQuadraticSpace) -> None:
    for _ in range(20):
        a = _rand_sub(space, 1, -2.0, 2.0)
        b = _rand_sub(space, 1, -2.0, 2.0)
        c = _rand_sub(space, 1, -2.0, 2.0)
        dot_ab = a.inner_product(b)
        check_approx(a.ga_sp(b).weight, dot_ab, 1e-8, "⟨a ∗ b⟩₀ = a · b")
        check_approx(a.ga_lcp(b).weight, dot_ab, 1e-8, "a ⌋ b = a · b")
        check_approx(a.ga_rcp(b).weight, dot_ab, 1e-8, "a ⌊ b = a · b")
        check_approx(a.ga_fdp(b).weight, dot_ab, 1e-8, "a • b = a · b")
        check(a.ga_op(b).is_negative_subspace(b.ga_op(a)), "a ∧ b = -(b ∧ a)")
        check(a.ga_op(a).is_near_zero(), "a ∧ a = 0")
        lhs = a.ga_lcp(b.ga_op(c))
        expected = space.vector(c.to_vector() * dot_ab - b.to_vector() * a.inner_product(c))
        check(lhs.is_same_subspace(expected), "a ⌋ (b ∧ c) = (a·b)c - (a·c)b")
        check(a.ga_lcp(a).is_scalar(), "a ⌋ a must yield a scalar")
        check_approx(a.ga_lcp(a).weight, a.hermitian_norm_squared(), 1e-8, "a ⌋ a = ||a||²")


# ------------------------------------------------------------------- 4. inverse, norm, duality
def inverse_norm_duality_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for grade in range(n + 1):
        for _ in range(5):
            blade = _rand_sub(space, grade, 1.5, 3.0)
            inverse = blade.ga_inverse()
            check(inverse.is_same_subspace(blade.ga_reverse().divide(blade.magnitude_squared())), "A⁻¹ = ˜A / ||A||²")
            check_approx(blade.ga_sp(inverse).weight, 1.0, 1e-6, "⟨A ∗ A⁻¹⟩₀ = 1")
            mag_sq = blade.magnitude_squared()
            check_approx(blade.ga_sp(blade.ga_reverse()).weight, mag_sq, 1e-8, "||A||² = ⟨A ˜A⟩₀")
            check_approx(blade.hermitian_norm_squared(), abs(mag_sq), 1e-8, "||A||²_H = ||A||² in Euclidean space")
            dual = blade.hodge_dual()
            check_equal(dual.grade, n - grade, "grade(∗A) = n - grade(A)")
            double_dual = dual.hodge_dual()
            if grade in (0, n):
                check(double_dual.is_same_subspace(blade), "∗(∗A) = A for scalars and pseudoscalars")
            else:
                check_equal(double_dual.grade, grade, "∗(∗A) must restore the original grade")
                check(double_dual.is_same_span(blade), "∗(∗A) must span the same space as A")
            if 0 < grade < n:
                check(blade.is_orthogonal_to(dual), "A ⊥ ∗A")


# ------------------------------------------------------------ 5. projection, rejection, reflection
def projection_reflection_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for _ in range(15):
        blade = _rand_sub(space, random_generator.next_in(1, n + 1), -2.0, 2.0)
        vector = _rand_sub(space, 1, -2.0, 2.0).to_vector()
        proj1 = blade.project_vector(vector)
        proj2 = blade.project_vector(proj1)
        check_approx(np.linalg.norm(proj1 - proj2), 0.0, 1e-8, "P(P(v)) = P(v)")
        rej = blade.reject_vector(vector)
        check_approx(float(proj1 @ rej), 0.0, 1e-8, "P(v) · R(v) = 0")
        check_approx(np.linalg.norm(vector - (proj1 + rej)), 0.0, 1e-8, "v = P(v) + R(v)")
        refl1 = blade.reflect_vector(vector)
        refl2 = blade.reflect_vector(refl1)
        check_approx(np.linalg.norm(vector - refl2), 0.0, 1e-8, "Ref(Ref(v)) = v")
        check_approx(np.linalg.norm(refl1), np.linalg.norm(vector), 1e-8, "||Ref(v)|| = ||v||")


# ------------------------------------------------------------------------ 6. meet, join
def meet_join_grassmann_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for _ in range(30):
        ga = random_generator.next_in(0, n + 1)
        gb = random_generator.next_in(0, n + 1)
        a = _rand_sub(space, ga, -2.5, 2.5)
        b = _rand_sub(space, gb, -2.5, 2.5)
        meet, join = a.meet(b), a.join(b)
        check_equal(meet.grade + join.grade, ga + gb, "dim(A ∧ B) + dim(A ∨ B) = dim(A) + dim(B)")
        if meet.grade > 0:
            check(a.contains(meet), "A ∧ B ⊆ A")
            check(b.contains(meet), "A ∧ B ⊆ B")
        if join.grade > 0:
            check(join.contains(a), "A ⊆ A ∨ B")
            check(join.contains(b), "B ⊆ A ∨ B")
        check(meet.is_same_span(b.meet(a)), "A ∧ B = B ∧ A up to span")
        check(join.is_same_span(b.join(a)), "A ∨ B = B ∨ A up to span")


# ------------------------------------------------------------------ 7. nested subspaces
def nested_subspace_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for _ in range(10):
        ga = random_generator.next_in(1, n + 1)
        a = _rand_sub(space, ga, -2.0, 2.0)
        gb = random_generator.next_in(0, ga + 1)
        b = a.project_subspace(_rand_sub(space, gb, -2.0, 2.0))
        check(a.contains(b), "Proj_A(B) ⊆ A")
        check(a.meet(b).is_same_span(b), "If B ⊆ A, then A ∧ B = B")
        check(a.join(b).is_same_span(a), "If B ⊆ A, then A ∨ B = A")
        check(a.project_subspace(b).is_same_subspace(b), "Proj_A(Proj_A(B)) = Proj_A(B)")


# --------------------------------------------------------------- 8. scalar homogeneity
def scalar_multiplication_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for _ in range(10):
        ga = random_generator.next_in(0, n + 1)
        gb = random_generator.next_in(0, n - ga + 1)
        a = _rand_sub(space, ga, -2.0, 2.0)
        b = _rand_sub(space, gb, -2.0, 2.0)
        s = random_generator.next_double() * 4.0 - 2.0
        lhs = a.times(s).ga_op(b)
        check(lhs.is_same_subspace(a.ga_op(b.times(s))), "(sA) ∧ B = A ∧ (sB)")
        check(lhs.is_same_subspace(a.ga_op(b).times(s)), "(sA) ∧ B = s(A ∧ B)")
        if ga <= gb:
            check(a.times(s).ga_lcp(b).is_same_subspace(a.ga_lcp(b).times(s)), "(sA) ⌋ B = s(A ⌋ B)")


# --------------------------------------------------------------------- 9. fat dot
def fat_dot_symmetry_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for _ in range(15):
        ga = random_generator.next_in(0, n + 1)
        gb = random_generator.next_in(0, n + 1)
        a = _rand_sub(space, ga, -2.0, 2.0)
        b = _rand_sub(space, gb, -2.0, 2.0)
        fdp = a.ga_fdp(b)
        check_equal(fdp.grade, abs(ga - gb), "grade(A • B) = |grade(A) - grade(B)|")
        if ga == gb:
            check(fdp.is_same_subspace(a.ga_sp(b)), "A • B = A ∗ B for equal grades")


# ------------------------------------------------------------ 10. bivector exponential
def bivector_exponential_validations(space: EuclideanQuadraticSpace) -> None:
    if space.dimensions < 2:
        return
    for _ in range(10):
        bivector = _rand_sub(space, 2, -1.5, 1.5)
        bivector.squared()
        alpha = bivector.magnitude()
        scalar, blade = bivector.ga_exp()
        check_approx(scalar, math.cos(alpha), 1e-8, "exp(B) scalar part must equal cos(||B||)")
        check_equal(blade.grade, 2, "exp(B) blade part must retain bivector grade")
        if alpha < 0.00015:
            check_approx(scalar, 1.0, 0.02, "exp(B) ≈ 1 for infinitesimal bivectors")
            check(blade.is_same_subspace(bivector), "exp(B) ≈ 1 + B for infinitesimal bivectors")


# ----------------------------------------------------- 11. contraction with pseudoscalar
def contraction_with_pseudoscalar_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    i = space.pseudoscalar()
    for grade in range(n + 1):
        blade = _rand_sub(space, grade, -2.0, 2.0)
        dual = blade.ga_undual()
        lcp = blade.ga_lcp(i)
        check(lcp.is_same_span(dual), "A ⌋ I = ∗A")
        rcp = i.ga_rcp(blade)
        check(rcp.is_same_span(dual), "I ⌊ A = ∗A")
        if grade in (0, n):
            check(lcp.is_same_subspace(dual), "A ⌋ I = ∗A exactly for grade 0 and grade n")
            check(rcp.is_same_subspace(dual), "I ⌊ A = ∗A exactly for grade 0 and grade n")


# ------------------------------------------------------------------ 12. norm consistency
def norm_consistency_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for grade in range(n + 1):
        for _ in range(5):
            blade = _rand_sub(space, grade, -3.0, 3.0)
            check_approx(blade.magnitude(), math.sqrt(abs(blade.magnitude_squared())), 1e-8, "||A|| = √|⟨A ˜A⟩₀|")
            check(blade.hermitian_norm_squared() >= 0.0, "||A||²_H ≥ 0")
            check_approx(blade.hermitian_norm_squared(), blade.magnitude_squared(), 1e-8, "||A||²_H = ⟨A ˜A⟩₀")


# ----------------------------------------------------------------- 13. subspace reflection
def subspace_reflection_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for _ in range(10):
        g_mirror = random_generator.next_in(1, n + 1)
        g_target = random_generator.next_in(0, n + 1)
        mirror = _rand_sub(space, g_mirror, -2.0, 2.0)
        target = _rand_sub(space, g_target, -2.0, 2.0)
        refl2 = mirror.reflect_subspace(mirror.reflect_subspace(target))
        check(refl2.is_same_subspace(target), "Ref_M(Ref_M(A)) = A")


# ----------------------------------------------------------------- 14. symmetric difference
def symmetric_difference_validations(space: EuclideanQuadraticSpace) -> None:
    n = space.dimensions
    for _ in range(10):
        ga = random_generator.next_in(0, n + 1)
        gb = random_generator.next_in(0, n + 1)
        a = _rand_sub(space, ga, -2.0, 2.0)
        b = _rand_sub(space, gb, -2.0, 2.0)
        sym = a.symmetric_difference(b)
        meet, join = a.meet(b), a.join(b)
        check(sym.join(meet).is_same_span(join), "Δ(A,B) ∨ (A ∧ B) = A ∨ B")
        check(sym.meet(meet).is_near_zero(), "Δ(A,B) ∧ (A ∧ B) = 0")


ALL_VALIDATIONS = (
    outer_product_validations,
    fundamental_duality_validations,
    reversion_involution_conjugate_validations,
    vector_geometric_product_identities_validations,
    inverse_norm_duality_validations,
    projection_reflection_validations,
    meet_join_grassmann_validations,
    nested_subspace_validations,
    scalar_multiplication_validations,
    fat_dot_symmetry_validations,
    bivector_exponential_validations,
    contraction_with_pseudoscalar_validations,
    norm_consistency_validations,
    subspace_reflection_validations,
    symmetric_difference_validations,
)


def validate_all(min_dim: int = 2, max_dim: int = 12, repeats: int = 10, out: Callable[[str], None] = print) -> None:
    """C# ``ValidateAll``: n = 2..12, every validation 10 times per dimension. Raises on the first failure."""
    for n in range(min_dim, max_dim + 1):
        out(f"Validating {n}-dimensions")
        space = get_space(n)
        for _ in range(repeats):
            for validation in ALL_VALIDATIONS:
                validation(space)
        out("")
