import numpy as np
import pytest

from nuga.clifford import QuadraticForm, Signature
from nuga._clifford_tolerances import Tolerances
from .conftest import random_symmetric_metric


@pytest.mark.parametrize(
    "factory, expected",
    [
        (lambda: QuadraticForm.euclidean(3), Signature(3, 0, 0)),
        (lambda: QuadraticForm.anti_euclidean(2), Signature(0, 2, 0)),
        (lambda: QuadraticForm.semi_euclidean(2, 3), Signature(2, 3, 0)),
        (lambda: QuadraticForm.minkowski(4), Signature(3, 1, 0)),
        (lambda: QuadraticForm.lorentzian(4), Signature(1, 3, 0)),
        (lambda: QuadraticForm.galilean(3), Signature(2, 0, 1)),
        (lambda: QuadraticForm.from_signature(1, 2, 1), Signature(1, 2, 1)),
    ],
)
def test_named_factories_have_expected_signature(factory, expected):
    s = factory()
    assert s.signature == expected
    assert s.dimension == expected.dimension
    assert s.is_diagonal


def test_signature_of_general_metric_matches_eigenvalues(rng):
    m = random_symmetric_metric(rng, 5)
    s = QuadraticForm.from_metric(m)
    eig = np.linalg.eigvalsh(m)
    assert s.signature == Signature(int((eig > 0).sum()), int((eig < 0).sum()), 0)
    assert not s.is_diagonal


def test_signature_is_invariant_under_congruence(rng):
    base = QuadraticForm.from_signature(2, 1, 1)
    p = rng.normal(size=(4, 4))
    s = QuadraticForm.from_metric(p.T @ base.metric @ p)
    assert s.signature == base.signature
    assert s.is_degenerate


def test_flags():
    assert QuadraticForm.euclidean(3).is_euclidean
    assert QuadraticForm.euclidean(3).is_positive_definite
    assert QuadraticForm.minkowski(4).is_minkowski
    assert QuadraticForm.lorentzian(4).signature.q == 3
    assert not QuadraticForm.lorentzian(4).is_minkowski
    assert QuadraticForm.galilean(3).is_degenerate


def test_bilinear_form_matches_matrix_formula(space, rng):
    u, v = rng.normal(size=(2, space.dimension))
    assert space.bilinear_form(u, v) == pytest.approx(u @ space.metric @ v)
    assert space.bilinear_form(u, v) == pytest.approx(space.bilinear_form(v, u))
    assert space.norm_squared(u) == pytest.approx(space.bilinear_form(u, u))


def test_polarization_identity(space, rng):
    u, v = rng.normal(size=(2, space.dimension))
    q = space.norm_squared
    assert space.bilinear_form(u, v) == pytest.approx(0.5 * (q(u + v) - q(u) - q(v)))


def test_api_guide_euclidean_example():
    g = QuadraticForm.euclidean(3)
    u, v = [1.0, 2.0, 2.0], [0.0, 1.0, -1.0]
    assert g.norm_squared(u) == 9
    assert g.inner_product(u, v) == 0
    assert g.distance_squared(u, v) == 11
    assert g.norm(u) == 3
    assert g.is_null_vector(np.zeros(3))
    np.testing.assert_array_equal(g.metric, np.eye(3))


def test_null_vectors_in_minkowski():
    m = QuadraticForm.minkowski(4)
    assert m.is_null_vector([1.0, 0.0, 0.0, 1.0])
    assert not m.is_null_vector([1.0, 0.0, 0.0, 0.0])
    assert m.norm_squared([0.0, 0.0, 0.0, 1.0]) == -1
    assert m.norm([0.0, 0.0, 0.0, 2.0]) == 2


def test_gram_matrix_is_symmetric_and_correct(space, rng):
    b = rng.normal(size=(space.dimension, 3))
    g = space.gram_matrix(b)
    np.testing.assert_array_equal(g, g.T)
    np.testing.assert_allclose(g, b.T @ space.metric @ b, atol=1e-12)


def test_reciprocal_frame_is_dual(rng):
    s = QuadraticForm.semi_euclidean(2, 2)
    f = rng.normal(size=(4, 4))
    r = s.reciprocal_frame(f)
    np.testing.assert_allclose(r.T @ s.metric @ f, np.eye(4), atol=1e-9)


def test_metric_is_read_only_and_copied():
    m = np.diag([1.0, -1.0])
    s = QuadraticForm.from_metric(m)
    m[0, 0] = 5.0
    assert s.metric[0, 0] == 1.0
    with pytest.raises(ValueError):
        s.metric[0, 0] = 2.0


@pytest.mark.parametrize("bad", [np.ones((2, 3)), np.array([[1.0, 2.0], [0.0, 1.0]]), np.ones(3)])
def test_rejects_invalid_metrics(bad):
    with pytest.raises(ValueError):
        QuadraticForm.from_metric(bad)


def test_rejects_wrong_vector_length():
    with pytest.raises(ValueError):
        QuadraticForm.euclidean(3).norm_squared([1.0, 2.0])


def test_equality_and_hash():
    a = QuadraticForm.minkowski(4)
    b = QuadraticForm.from_diagonal([1, 1, 1, -1])
    assert a == b and hash(a) == hash(b)
    assert a != QuadraticForm.lorentzian(4)


def test_tolerances_validation():
    with pytest.raises(ValueError):
        Tolerances(zero=0.0)
