import numpy as np
import pytest

from nuga.algebra import Multivector, QuadraticForm


def random_mv(space, rng):
    return Multivector(space, rng.normal(size=1 << space.dimension))


def random_vector(space, rng):
    return Multivector.vector(space, rng.normal(size=space.dimension))


# ---------------------------------------------------------------- algebra laws


def test_vector_squares_to_quadratic_form(space, rng):
    x = rng.normal(size=space.dimension)
    v = Multivector.vector(space, x)
    assert (v * v).isclose(Multivector.scalar(space, space.norm_squared(x)))


def test_anticommutator_is_bilinear_form(space, rng):
    x, y = rng.normal(size=(2, space.dimension))
    u, v = Multivector.vector(space, x), Multivector.vector(space, y)
    expected = Multivector.scalar(space, 2.0 * space.bilinear_form(x, y))
    assert (u * v + v * u).isclose(expected)


def test_geometric_product_is_associative(space, rng):
    a, b, c = (random_mv(space, rng) for _ in range(3))
    assert ((a * b) * c).isclose(a * (b * c), rtol=1e-9, atol=1e-9)


def test_geometric_product_is_distributive(space, rng):
    a, b, c = (random_mv(space, rng) for _ in range(3))
    assert (a * (b + c)).isclose(a * b + a * c, atol=1e-9)


def test_scalar_is_identity(space, rng):
    a = random_mv(space, rng)
    one = Multivector.scalar(space, 1.0)
    assert (one * a).isclose(a) and (a * one).isclose(a)


def test_vector_product_splits_into_contraction_and_outer(space, rng):
    v = random_vector(space, rng)
    a = random_mv(space, rng)
    assert (v * a).isclose((v | a) + (v ^ a), atol=1e-9)


def test_outer_product_matches_grade_projection(space, rng):
    a = random_mv(space, rng).grade(1)
    b = random_mv(space, rng).grade(2)
    assert (a ^ b).isclose((a * b).grade(3), atol=1e-9)


def test_outer_product_is_associative_and_metric_free(rng):
    e = QuadraticForm.euclidean(4)
    m = QuadraticForm.from_metric(np.diag([1.0, -1.0, 0.0, 2.0]))
    coeffs = rng.normal(size=(3, 16))
    for s in (e, m):
        a, b, c = (Multivector(s, x) for x in coeffs)
        assert ((a ^ b) ^ c).isclose(a ^ (b ^ c), atol=1e-9)
    np.testing.assert_allclose(
        (Multivector(e, coeffs[0]) ^ Multivector(e, coeffs[1])).coefficients,
        (Multivector(m, coeffs[0]) ^ Multivector(m, coeffs[1])).coefficients,
    )


def test_vectors_anticommute_under_outer_product(space, rng):
    u, v = random_vector(space, rng), random_vector(space, rng)
    assert (u ^ v).isclose(-(v ^ u))
    assert (u ^ u).isclose(Multivector.zero(space), atol=1e-12)


def test_reverse_of_product(space, rng):
    a, b = random_mv(space, rng), random_mv(space, rng)
    assert (~(a * b)).isclose(~b * ~a, atol=1e-9)


def test_grade_involution_is_automorphism(space, rng):
    a, b = random_mv(space, rng), random_mv(space, rng)
    assert (a * b).grade_involution().isclose(a.grade_involution() * b.grade_involution(), atol=1e-9)


def test_grades_sum_back_to_multivector(space, rng):
    a = random_mv(space, rng)
    total = sum((a.grade(k) for k in range(space.dimension + 1)), Multivector.zero(space))
    assert total.isclose(a)


# ------------------------------------------------------------ concrete values


def test_euclidean_3d_basis():
    s = QuadraticForm.euclidean(3)
    e0, e1, e2 = (Multivector.basis_blade(s, [i]) for i in range(3))
    e01 = Multivector.basis_blade(s, [0, 1])
    assert e0 * e1 == e01
    assert e1 * e0 == -e01
    assert e01 * e01 == -1
    i3 = Multivector.pseudoscalar(s)
    assert i3 * i3 == -1
    assert e0 * e1 * e2 == i3


def test_minkowski_basis_squares_and_pseudoscalar():
    s = QuadraticForm.minkowski(4)
    squares = [(Multivector.basis_blade(s, [i]) * Multivector.basis_blade(s, [i])).scalar_part for i in range(4)]
    assert squares == [1, 1, 1, -1]
    i4 = Multivector.pseudoscalar(s)
    assert i4 * i4 == -1  # (-1)^(4*3/2) * det(M) = 1 * -1


def test_degenerate_direction_squares_to_zero():
    s = QuadraticForm.galilean(3)
    e2 = Multivector.basis_blade(s, [2])
    assert e2 * e2 == 0
    assert Multivector.pseudoscalar(s) * Multivector.pseudoscalar(s) == 0


def test_non_diagonal_metric_matches_diagonalized_form(rng):
    """The outer-basis pseudoscalar squares to (-1)^(n(n-1)/2) det(M) for any metric."""
    m = rng.normal(size=(3, 3))
    m = m + m.T
    s = QuadraticForm.from_metric(m)
    i = Multivector.pseudoscalar(s)
    assert (i * i).scalar_part == pytest.approx(-np.linalg.det(m))


def test_basis_blade_order_sign_and_repeats():
    s = QuadraticForm.euclidean(3)
    assert Multivector.basis_blade(s, [1, 0]) == -Multivector.basis_blade(s, [0, 1])
    assert Multivector.basis_blade(s, [1, 1]) == Multivector.zero(s)


def test_rotor_rotates_vector_in_plane():
    s = QuadraticForm.euclidean(3)
    theta = 0.7
    b = Multivector.basis_blade(s, [0, 1])
    r = np.cos(theta / 2) - np.sin(theta / 2) * b
    v = Multivector.vector(s, [1.0, 0.0, 0.0])
    w = r * v * ~r
    np.testing.assert_allclose(w.vector_part, [np.cos(theta), np.sin(theta), 0.0], atol=1e-12)


def test_versor_inverse(space, rng):
    v = random_vector(space, rng)
    if abs(v.norm_squared()) < 1e-6:
        pytest.skip("random vector happens to be near-null")
    u = random_vector(space, rng)
    versor = u * v
    if abs(versor.norm_squared()) < 1e-6:
        pytest.skip("random versor happens to be near-null")
    assert (versor * versor.inverse()).isclose(Multivector.scalar(space, 1.0), atol=1e-9)


def test_inverse_rejects_null_vector():
    s = QuadraticForm.minkowski(4)
    with pytest.raises(ValueError):
        Multivector.vector(s, [1.0, 0.0, 0.0, 1.0]).inverse()


# ---------------------------------------------------------- API and validation


def test_repr():
    s = QuadraticForm.euclidean(3)
    assert repr(Multivector.zero(s)) == "Multivector(0)"
    assert repr(2.0 + Multivector.basis_blade(s, [0, 2], 3.0)) == "Multivector(2 + 3*e02)"


def test_grades_listing():
    s = QuadraticForm.euclidean(3)
    x = 1.0 + Multivector.basis_blade(s, [0, 1])
    assert x.grades() == [0, 2]


def test_coefficients_are_read_only():
    s = QuadraticForm.euclidean(2)
    x = Multivector.scalar(s, 1.0)
    with pytest.raises(ValueError):
        x.coefficients[0] = 2.0


def test_mixing_spaces_is_an_error():
    a = Multivector.scalar(QuadraticForm.euclidean(2), 1.0)
    b = Multivector.scalar(QuadraticForm.anti_euclidean(2), 1.0)
    with pytest.raises(ValueError):
        a * b


def test_no_dimension_cap():
    s = QuadraticForm.minkowski(100)
    v = Multivector.vector(s, np.arange(100.0))
    assert (v * v).scalar_part == pytest.approx(s.norm_squared(np.arange(100.0)))
    with pytest.raises(ValueError):
        v.coefficients


def test_old_module_name_still_works():
    with pytest.warns(DeprecationWarning):
        import importlib

        import nuga.clifford

        importlib.reload(nuga.clifford)
    assert nuga.clifford.Multivector is Multivector


def test_old_clifford_submodules_still_import():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from nuga.clifford.form import QuadraticForm as OldForm
        from nuga.clifford.multivector import Multivector as OldMultivector
        from nuga.clifford.multivector import vectors
    a, b = vectors(OldForm.euclidean(2), [[1.0, 2.0], [3.0, 4.0]])
    assert isinstance(a, OldMultivector)
    assert (a ^ b).isclose(-2.0 * (OldMultivector.basis_blade(OldForm.euclidean(2), [0, 1])))
