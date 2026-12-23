"""Tests of ``nuga.algebra`` against an independent reference, algebraic laws and the quadratic spaces."""

import itertools
import math

import numpy as np
import pytest
import scipy.linalg as sla

import nuga.algebra as ga_module
from nuga import CanonicalQuadraticSpace, EuclideanQuadraticSpace, GrassmannSpace, SylvesterQuadraticSpace, WittQuadraticSpace
from nuga.algebra import (BladeSubspace, ConformalSpace, GeometricAlgebra, LinearMap, MapSequence, Multivector, Outermorphism,
                          Projector, Reflector, Rotor, ScalingRotor, VectorFrame, Versor, align_bivectors_4d, blade_factors,
                          clustering_index, exp_bivector_4d, from_bivector, from_similitude, from_subspace, householder_qr,
                          invariant_planes, is_near_tridiagonal, to_bivector, to_similitude, to_subspace, tridiagonalize)

SIGNATURES = [(3, 0, 0), (2, 1, 0), (2, 2, 0), (3, 0, 1), (1, 2, 1), (0, 3, 0)]


@pytest.fixture
def rng():
    return np.random.default_rng(7)


# --------------------------------------------------------------------------------- reference


def reference_blade_product(a, b, squares):
    """Multiply two basis blades by sorting the list of indices with adjacent swaps."""
    seq, sign = list(a) + list(b), 1.0
    changed = True
    while changed:
        changed = False
        for i in range(len(seq) - 1):
            if seq[i] == seq[i + 1]:
                sign *= squares[seq[i]]
                del seq[i:i + 2]
                changed = True
                break
            if seq[i] > seq[i + 1]:
                seq[i], seq[i + 1] = seq[i + 1], seq[i]
                sign = -sign
                changed = True
    return tuple(seq), sign


def reference_product(x, y, squares, keep):
    out = {}
    for a, va in x:
        for b, vb in y:
            k, s = reference_blade_product(a, b, squares)
            if s and keep(len(a), len(b), len(k)):
                out[k] = out.get(k, 0.0) + s * va * vb
    return out


KEEP = {
    "gp": lambda r, s, k: True,
    "op": lambda r, s, k: k == r + s,
    "lcp": lambda r, s, k: k == s - r,
    "rcp": lambda r, s, k: k == r - s,
    "fdp": lambda r, s, k: k == abs(r - s),
    "hip": lambda r, s, k: r > 0 and s > 0 and k == abs(r - s),
}


def assert_same_terms(actual, expected, tol=1e-13):
    actual = dict(actual)
    for k in actual.keys() | expected.keys():
        assert actual.get(k, 0.0) == pytest.approx(expected.get(k, 0.0), abs=tol)


@pytest.mark.parametrize("p,q,r", SIGNATURES)
@pytest.mark.parametrize("kind", list(KEEP))
def test_products_match_reference(p, q, r, kind, rng):
    ga = GeometricAlgebra.from_signature(p, q, r)
    squares = [ga.square(i) for i in range(p + q + r)]
    x, y = ga.random_multivector(rng), ga.random_multivector(rng)
    assert_same_terms(getattr(x, kind)(y), reference_product(x, y, squares, KEEP[kind]))
    if kind != "op":
        assert_same_terms(getattr(x, "e" + kind)(y), reference_product(x, y, [1.0] * len(squares), KEEP[kind]))
    # Few terms use the Python loop, many terms use NumPy.
    a, b = ga.random_vector(rng), ga.random_k_vector(rng, 2)
    assert_same_terms(getattr(a, kind)(b), reference_product(a, b, squares, KEEP[kind]))


def test_scaled_diagonal_and_general_metric_agree(rng):
    """A diagonal metric given in rotated coordinates: products must commute with the change of basis."""
    d = np.array([2.0, -0.5, 1.0, 0.0])
    q = np.linalg.qr(rng.standard_normal((4, 4)))[0]
    diagonal = GeometricAlgebra.from_diagonal(d)
    general = GeometricAlgebra.from_metric(q @ np.diag(d) @ q.T)
    assert diagonal.is_orthogonal and not general.is_orthogonal
    change = Outermorphism(general, q)
    for kind in [*KEEP, "cp", "acp"]:
        x, y = diagonal.random_multivector(rng), diagonal.random_multivector(rng)
        left = change(getattr(x, kind)(y).in_algebra(general))
        right = getattr(change(x.in_algebra(general)), kind)(change(y.in_algebra(general)))
        assert (left - right).enorm() < 1e-12


def test_general_metric_beyond_table_size(rng):
    a = rng.standard_normal((9, 9))
    ga = GeometricAlgebra.from_metric(a + a.T)
    u, v = ga.random_vector(rng), ga.random_vector(rng)
    b = ga.random_blade(rng, 3)
    assert ((u * v + v * u) - 2.0 * ga.form.bilinear_form(u.vector_part, v.vector_part)).enorm() < 1e-13
    assert ((u * v) * b - u * (v * b)).enorm() < 1e-11
    assert (u * b - (u | b) - (u ^ b)).enorm() < 1e-12


def test_unbounded_algebra_uses_csharp_signature_order():
    ga = GeometricAlgebra(2, 1)
    assert [ga.square(i) for i in range(5)] == [-1.0, -1.0, 0.0, 1.0, 1.0]
    x = ga.vector_term(1000, 2.0) * ga.vector_term(3)
    assert x[3, 1000] == -2.0 and x[1000, 3] == 2.0
    assert (x * ga.vector_term(1000)).terms == {1 << 3: -2.0}
    assert ga.projective().square(0) == 0.0 and ga.conformal().square(0) == -1.0
    with pytest.raises(ValueError):
        ga.pseudoscalar()


def test_commutator_products(rng):
    ga = GeometricAlgebra.from_signature(3, 1, 1)
    x, y = ga.random_multivector(rng), ga.random_multivector(rng)
    assert (x.cp(y) - (x * y - y * x) * 0.5).enorm() < 1e-13
    assert (x.acp(y) - (x * y + y * x) * 0.5).enorm() < 1e-13
    assert (x.ecp(y) + x.eacp(y) - x.egp(y)).enorm() < 1e-13


def test_involutions_and_norms(rng):
    ga = GeometricAlgebra.from_signature(3, 1)
    x, y = ga.random_multivector(rng), ga.random_multivector(rng)
    assert (~(x * y) - ~y * ~x).enorm() < 1e-13
    assert ((x * y).clifford_conjugate() - y.clifford_conjugate() * x.clifford_conjugate()).enorm() < 1e-13
    assert x.norm_squared() == pytest.approx((x * ~x).scalar_part)
    assert x.enorm() == pytest.approx(np.linalg.norm(x.coefficients))
    assert x.sp(y) == pytest.approx((x * y).scalar_part)


# ------------------------------------------------------------------ inverses, duals, functions


@pytest.mark.parametrize("p,q,r", SIGNATURES)
def test_inverse_of_general_multivector(p, q, r, rng):
    ga = GeometricAlgebra.from_signature(p, q, r)
    x = ga.random_multivector(rng) + 3.0
    y = x.inverse()
    assert (x * y - 1.0).enorm() < 1e-11 and (y * x - 1.0).enorm() < 1e-11


def test_inverse_errors_and_powers(rng):
    ga = GeometricAlgebra.from_signature(2, 1)
    with pytest.raises(ValueError):
        (ga.scalar(1.0) + ga.vector_term(0)).inverse()  # (1 + e0)(1 - e0) = 0
    with pytest.raises(ValueError):
        ga.zero().inverse()
    x = ga.random_multivector(rng) + 2.0
    assert (x**3 - x * x * x).enorm() < 1e-11
    assert (x**-2 * x * x - 1.0).enorm() < 1e-10
    assert x**0 == 1


def test_duals(rng):
    ga = GeometricAlgebra.from_signature(3, 1)
    x = ga.random_multivector(rng)
    assert (x.dual().undual() - x).enorm() < 1e-14
    assert (x.edual().eundual() - x).enorm() < 1e-14
    degenerate = GeometricAlgebra.from_signature(3, 0, 1)
    with pytest.raises(ValueError):
        degenerate.vector_term(0).dual()
    assert degenerate.vector_term(3).edual().grades() == [3]


@pytest.mark.parametrize("p,q,r", SIGNATURES)
def test_exponential_functions(p, q, r, rng):
    ga = GeometricAlgebra.from_signature(p, q, r)
    n = p + q + r
    x = ga.random_multivector(rng) * 1.5
    reference = sla.expm(x.left_product_matrix())[:, 0]
    assert np.linalg.norm(x.exp().to_array(n) - reference) < 1e-11 * np.linalg.norm(reference)
    assert ((x.cosh() + x.sinh()) - x.exp()).enorm() < 1e-10 * x.exp().enorm()
    y = x * 0.3
    assert (y.sin() ** 2 + y.cos() ** 2 - 1.0).enorm() < 1e-12


def test_closed_form_exponential_of_blades():
    ga = GeometricAlgebra.from_signature(2, 1, 1)
    e = [ga.vector_term(i) for i in range(4)]
    assert ((e[0] ^ e[1]) * 0.3).exp().isclose(math.cos(0.3) + (e[0] ^ e[1]) * math.sin(0.3))
    assert ((e[0] ^ e[2]) * 0.3).exp().isclose(math.cosh(0.3) + (e[0] ^ e[2]) * math.sinh(0.3))
    assert ((e[0] ^ e[3]) * 0.3).exp() == 1.0 + (e[0] ^ e[3]) * 0.3
    assert (ga.scalar(0.7)).exp() == math.exp(0.7)
    assert (((e[0] ^ e[1]) + (e[2] ^ e[3])) * 0.2).exp().isclose(((e[0] ^ e[1]) * 0.2).exp() * ((e[2] ^ e[3]) * 0.2).exp())


def test_product_matrices(rng):
    ga = GeometricAlgebra.from_signature(2, 1)
    x, y = ga.random_multivector(rng), ga.random_multivector(rng)
    for kind in ("gp", "op", "lcp", "rcp", "fdp", "egp", "cp"):
        np.testing.assert_allclose(x.left_product_matrix(kind) @ y.to_array(), getattr(x, kind)(y).to_array(), atol=1e-14)
        np.testing.assert_allclose(x.right_product_matrix(kind) @ y.to_array(), getattr(y, kind)(x).to_array(), atol=1e-14)


# --------------------------------------------------------------------- blades and conversions


@pytest.mark.parametrize("k", range(6))
def test_blade_factors(k, rng):
    ga = GeometricAlgebra.euclidean(5)
    a = ga.random_blade(rng, k)
    c, b = blade_factors(a)
    assert b.shape == (5, k) and (k == 0 or np.max(np.abs(b)) <= 1.0 + 1e-12)
    assert (ga_module.blade_from_columns(ga, b, c) - a).enorm() < 1e-13 * a.enorm()
    assert a.is_blade()


def test_is_blade_and_is_versor(rng):
    ga = GeometricAlgebra.euclidean(4)
    e = [ga.vector_term(i) for i in range(4)]
    assert not ((e[0] ^ e[1]) + (e[2] ^ e[3])).is_blade()
    assert (ga.random_vector(rng) * ga.random_vector(rng) * ga.random_vector(rng)).is_versor()
    assert not ga.random_multivector(rng).is_versor()
    assert not (1.0 + ga.pseudoscalar() * 0.5).is_versor()  # X ~X is not a scalar


SPACES = [
    EuclideanQuadraticSpace.euclidean(4),
    CanonicalQuadraticSpace.minkowski(4),
    CanonicalQuadraticSpace.from_signature(2, 2, 0),
    WittQuadraticSpace.minkowski(4),
    SylvesterQuadraticSpace.sylvester(np.array([[2.0, 0.3, 0, 0], [0.3, -1, 0.2, 0], [0, 0.2, 1, 0.5], [0, 0, 0.5, 3]])),
]


@pytest.mark.parametrize("space", SPACES, ids=lambda s: type(s).__name__)
def test_blade_operations_match_quadratic_spaces(space, rng):
    ga = GeometricAlgebra.from_space(space)
    for a, b in itertools.product(range(5), repeat=2):
        x, y = space.random_subspace(a, rng), space.random_subspace(b, rng)
        mx, my = from_subspace(x, ga), from_subspace(y, ga)
        assert (from_subspace(x.ga_op(y), ga) - (mx ^ my)).enorm() < 1e-11
        assert (from_subspace(x.left_contraction(y), ga) - (mx | my)).enorm() < 1e-11
        assert (from_subspace(x.right_contraction(y), ga) - mx.rcp(my)).enorm() < 1e-11
        assert x.ga_sp(y).weight == pytest.approx(mx.sp(my), abs=1e-11)
        assert (from_subspace(x.ga_dual(), ga) - mx.dual()).enorm() < 1e-11
        assert (from_subspace(x.ga_undual(), ga) - mx.undual()).enorm() < 1e-11
        back = to_subspace(mx, space)
        assert back.is_same_subspace(x)
        if a and not x.is_null():
            s = BladeSubspace(mx)
            assert (from_subspace(x.project_subspace(y), ga) - s.project(my)).enorm() < 1e-9 * (1.0 + s.project(my).enorm())
            assert (from_subspace(x.reflect_subspace(y), ga) - s.reflect(my)).enorm() < 1e-9 * (1.0 + s.reflect(my).enorm())


@pytest.mark.parametrize("space", SPACES, ids=lambda s: type(s).__name__)
def test_rotors_match_similitudes(space, rng):
    ga = GeometricAlgebra.from_space(space)
    b = space.random_bivector(rng, -0.5, 0.5)
    mb = from_bivector(b, ga)
    assert np.allclose(to_bivector(mb, space).coefficients_matrix, b.coefficients_matrix)
    rotor = Rotor.from_bivector(mb)
    assert rotor.is_valid()
    s = space.similitude_from_bivector(b)
    np.testing.assert_allclose(rotor.to_matrix(4), s.map_column_vectors(np.eye(4)), atol=1e-10)
    v = Versor(from_similitude(s, ga))
    np.testing.assert_allclose(v.to_matrix(4), rotor.to_matrix(4), atol=1e-10)
    np.testing.assert_allclose(to_similitude(rotor.multivector, space).map_column_vectors(np.eye(4)), rotor.to_matrix(4), atol=1e-9)


def test_grassmann_space_conversion(rng):
    space = GrassmannSpace.grassmann(3)
    x = space.random_subspace(2, rng)
    assert to_subspace(from_subspace(x), space).is_same_subspace(x)


def test_conversion_rejects_other_metric(rng):
    x = GeometricAlgebra.euclidean(4).random_blade(rng, 2)
    with pytest.raises(ValueError):
        to_subspace(x, CanonicalQuadraticSpace.minkowski(4))


# ------------------------------------------------------------------------------------- maps


def test_outermorphism(rng):
    ga = GeometricAlgebra.euclidean(4)
    m, k = rng.standard_normal((2, 4, 4))
    f, g = Outermorphism(ga, m), Outermorphism(ga, k)
    x, y = ga.random_multivector(rng), ga.random_multivector(rng)
    assert (f(x ^ y) - (f(x) ^ f(y))).enorm() < 1e-11
    assert (f @ g)(x).isclose(Outermorphism(ga, m @ k)(x), atol=1e-11)
    assert f(ga.pseudoscalar()).isclose(ga.pseudoscalar() * f.determinant(), atol=1e-12)
    np.testing.assert_allclose(f.compound_matrix(4), [[np.linalg.det(m)]])
    np.testing.assert_allclose(f.compound_matrix(1), m)
    # adjoint: f^T(x) ∗ y = x ∗ f(y)
    assert f.transpose()(x).esp(y.reverse()) == pytest.approx(x.esp(f(y).reverse()))
    assert f.is_grade_preserving()
    assert Outermorphism(ga, lambda i: ga.vector_term((i + 1) % 4)).determinant() == pytest.approx(-1.0)


def test_general_linear_maps(rng):
    ga = GeometricAlgebra.euclidean(3)
    x = ga.random_multivector(rng)
    assert LinearMap.identity(ga)(x) == x
    reverse = LinearMap.diagonal(ga, lambda idx: (-1.0) ** (len(idx) * (len(idx) - 1) // 2))
    assert reverse(x) == ~x
    stored = LinearMap.from_images(ga, {(0,): ga.vector_term(1)})
    assert stored(ga.vector(2.0, 5.0)) == ga.vector_term(1, 2.0)
    np.testing.assert_allclose(reverse.to_multivector_matrix() @ x.to_array(), (~x).to_array())


def test_versors_and_reflectors(rng):
    ga = GeometricAlgebra.from_signature(3, 1)
    v = ga.vector(1.0, 0.2, -0.4, 0.3)
    n = v.vector_part
    m = ga.metric_matrix()
    h = np.eye(4) - 2.0 * np.outer(n, n @ m) / (n @ m @ n)
    np.testing.assert_allclose(Versor(v).to_matrix(), h, atol=1e-13)
    np.testing.assert_allclose(Reflector(v).to_matrix(), -h, atol=1e-13)
    w = Versor.from_vectors([v, ga.random_vector(rng), ga.random_vector(rng)])
    x = ga.random_multivector(rng)
    assert (w.inverse()(w(x)) - x).enorm() < 1e-10
    assert (w(x) - Outermorphism(ga, w.to_matrix())(x)).enorm() < 1e-10
    back = Versor.from_matrix(ga, w.to_matrix())
    np.testing.assert_allclose(back.to_matrix(), w.to_matrix(), atol=1e-10)
    seq = MapSequence([Versor(v), w])
    np.testing.assert_allclose(seq.to_versor().to_matrix(), w.to_matrix() @ h, atol=1e-10)
    assert len(seq.intermediate(x)) == 3


@pytest.mark.parametrize("angle", [0.0, 1e-9, 0.4, 2.0, math.pi - 1e-9, math.pi])
def test_rotor_from_two_vectors(angle, rng):
    ga = GeometricAlgebra.euclidean()
    q = np.linalg.qr(rng.standard_normal((5, 5)))[0]
    u, v = 3.0 * q[:, 0], 0.5 * (math.cos(angle) * q[:, 0] + math.sin(angle) * q[:, 1])
    r = Rotor.from_two_vectors(ga.vector(u), ga.vector(v))
    assert r.is_valid()
    np.testing.assert_allclose(r(ga.vector(u)).to_vector(5), 6.0 * v, atol=1e-14 * 30)
    assert r.angle_and_plane()[0] == pytest.approx(angle, abs=1e-12)
    s = ScalingRotor.from_vectors_pair(ga.vector(u), ga.vector(v))
    np.testing.assert_allclose(s(ga.vector(u)).to_vector(5), v, atol=1e-14)
    assert s.scaling_factor == pytest.approx(1.0 / 6.0)
    assert s.rotor().is_valid() and s.is_valid()


def test_givens_rotor_and_frames(rng):
    ga = GeometricAlgebra.euclidean(4)
    r = Rotor.givens(ga, 1, 3, 0.6)
    np.testing.assert_allclose(r(ga.vector_term(1)).vector_part, [0, math.cos(0.6), 0, -math.sin(0.6)], atol=1e-15)
    a = np.linalg.qr(rng.standard_normal((4, 4)))[0]
    b = np.linalg.qr(rng.standard_normal((4, 4)))[0]
    b[:, 3] *= np.sign(np.linalg.det(a) * np.linalg.det(b))
    fa, fb = VectorFrame.from_matrix(ga, a), VectorFrame.from_matrix(ga, b)
    assert fa.is_orthonormal() and fa.has_same_handedness(fb)
    seq = fa.rotors_to(fb)
    np.testing.assert_allclose(seq.to_matrix() @ a, b, atol=1e-13)
    assert isinstance(seq.to_versor(), Rotor)


def test_projector_and_blade_subspace(rng):
    ga = GeometricAlgebra.from_signature(3, 1)
    b = ga.vector(1, 2, 0, 0.1) ^ ga.vector(0, 1, 1, 0.2)
    s = BladeSubspace(b)
    x = ga.random_multivector(rng)
    assert Projector(b)(x).isclose(s.project(x), atol=1e-14)
    assert s.project(s.project(x)).isclose(s.project(x), atol=1e-12)
    assert s.contains(ga.vector(1, 3, 1, 0.3)) and not s.contains(ga.vector_term(2))
    assert s.reflect(ga.vector(1, 3, 1, 0.3)).isclose(ga.vector(1, 3, 1, 0.3), atol=1e-12)
    with pytest.raises(ValueError):
        BladeSubspace(ga.vector(1, 0, 0, 1))


def test_householder_qr(rng):
    ga = GeometricAlgebra.euclidean(4)
    m = rng.standard_normal((4, 4))
    q, r = householder_qr(Outermorphism(ga, m))
    np.testing.assert_allclose(q.to_matrix() @ r.to_matrix(), m, atol=1e-13)
    assert np.all(np.diag(r.to_matrix()) >= 0.0) and np.allclose(np.tril(r.to_matrix(), -1), 0.0)


def test_vector_frame(rng):
    ga = GeometricAlgebra.from_signature(3, 1)
    f = VectorFrame.from_matrix(ga, rng.standard_normal((4, 3)))
    g = f.reciprocal()
    np.testing.assert_allclose(g.to_matrix().T @ ga.metric_matrix() @ f.to_matrix(), np.eye(3), atol=1e-11)
    gs = f.gram_schmidt()
    assert gs.unit_directions.to_matrix().shape == (4, 3)
    np.testing.assert_allclose(gs.unit_directions.to_matrix().T @ gs.unit_directions.to_matrix(), np.eye(3), atol=1e-14)
    assert gs.directions()[0].isclose(f[0], atol=1e-13)
    assert len(gs.darboux_blades()) == 2
    np.testing.assert_allclose(np.diag(f.euclidean_angles()), 0.0)


# ------------------------------------------------------------------------- bivectors, conformal


def test_bivector_algorithms(rng):
    ga = GeometricAlgebra.euclidean(4)
    b = ga.random_k_vector(rng, 2)
    assert (exp_bivector_4d(b) - b.exp()).enorm() < 1e-14 * 10
    planes = invariant_planes(b)
    total = sum(((ga.vector(u) ^ ga.vector(v)) * w for u, v, w in planes), ga.zero())
    assert (total - b).enorm() < 1e-14
    product = ga.geometric_product([((ga.vector(u) ^ ga.vector(v)) * w).exp() for u, v, w in planes])
    assert (product - b.exp()).enorm() < 1e-13
    t, q = tridiagonalize(b)
    assert is_near_tridiagonal(t) and (Outermorphism(ga, q)(t) - b).enorm() < 1e-14
    w = sorted(p.weight for p in planes)
    assert clustering_index(b) == pytest.approx(min(2 * w[0], w[1] - w[0]))
    assert clustering_index(ga.random_k_vector(rng, 2, 3)) > 0.0


@pytest.mark.parametrize("case", ["random", "equal", "opposite"])
def test_align_bivectors(case, rng):
    ga = GeometricAlgebra.euclidean(4)
    b1 = ga.random_k_vector(rng, 2)
    b2 = {"random": Outermorphism(ga, np.linalg.qr(rng.standard_normal((4, 4)))[0])(b1), "equal": b1, "opposite": -b1}[case]
    if (b1 ^ b1).coefficients[15] * (b2 ^ b2).coefficients[15] < 0.0:  # a reflection was drawn, not a rotation
        b2 = Outermorphism(ga, np.diag([-1.0, 1, 1, 1]))(b2)
    r = align_bivectors_4d(b1, b2)
    assert (r(b1) - b2).enorm() < 1e-13
    assert all(x.is_valid() for x in r.maps)
    with pytest.raises(ValueError):
        align_bivectors_4d(ga.blade_term([0, 1]), ga.blade_term([0, 1]) + ga.blade_term([2, 3]))


def test_conformal_space(rng):
    c = ConformalSpace(3)
    p, q = rng.standard_normal((2, 3))
    P, Q = c.point(p), c.point(q) * 2.5
    assert c.origin.sp(c.infinity) == -1.0
    assert abs(P.sp(P)) < 1e-14
    assert c.squared_distance(P, Q) == pytest.approx(np.sum((p - q) ** 2))
    np.testing.assert_allclose(c.position(Q), q, atol=1e-15)
    s = c.sphere(p, 4.0) * -3.0
    np.testing.assert_allclose(c.center(s), p, atol=1e-15)
    assert c.squared_radius(s) == pytest.approx(4.0) and c.radius(s) == pytest.approx(2.0)
    points = [p + 2.0 * d for d in np.vstack([np.eye(3), [-1.0, 0, 0]])]
    sphere = c.to_ipns(c.round_through(*points))
    np.testing.assert_allclose(c.center(sphere), p, atol=1e-13)
    assert c.squared_radius(sphere) == pytest.approx(4.0)
    assert c.to_opns(sphere).isclose(c.round_through(*points), atol=1e-12)
    plane = c.to_ipns(c.flat_through([1, 0, 0], [0, 1, 0], [0, 0, 1]))
    np.testing.assert_allclose(np.abs(c.normal(plane)) / np.linalg.norm(c.normal(plane)), 1 / math.sqrt(3.0))
    assert abs(c.distance_from_origin(plane)) == pytest.approx(1 / math.sqrt(3.0))
    line = c.flat(p, GeometricAlgebra.euclidean().vector(0, 0, 1))
    assert (line ^ c.point(p + [0, 0, 7.0])).enorm() < 1e-12
    assert (c.round_through(c.position(P)) - P).is_zero
    h = c.hyperplane([0, 0, 1], 2.0)
    assert h.sp(c.point([5, 6, 2])) == pytest.approx(0.0)


# --------------------------------------------------------------------------------- API details


def test_access_text_and_errors():
    ga = GeometricAlgebra.euclidean()
    x = 2.0 + ga.blade_term([2, 0], 3.0) + ga.vector_term(12)
    assert x[0, 2] == -3.0 and x[2, 0] == 3.0 and x[()] == 2.0 and x[12] == 1.0
    assert repr(x) == "Multivector(2 + 1*e(12) + -3*e02)"
    assert x.to_latex() == r"2 + 1 \boldsymbol{e}_{12} - 3 \boldsymbol{e}_{0,2}"
    assert len(x) == 3 and [i for i, _ in x] == [(), (12,), (0, 2)]
    assert x.even_part() + x.odd_part() == x
    assert x.part(lambda idx, v: v < 0).grades() == [2]
    assert (x * 1e-15).drop_small_terms().is_zero
    with pytest.raises(TypeError):
        x + "a"
    with pytest.raises(ValueError):
        x * GeometricAlgebra(1, 0).scalar(1.0)
    with pytest.raises(IndexError):
        GeometricAlgebra.euclidean(3).vector_term(3)
    with pytest.raises(ValueError):
        GeometricAlgebra.euclidean(3).bivector(np.eye(3))


def test_every_public_name_is_exported():
    for name in ga_module.__all__:
        assert getattr(ga_module, name) is not None
    assert Multivector.zero(GeometricAlgebra.euclidean(2)).is_zero
