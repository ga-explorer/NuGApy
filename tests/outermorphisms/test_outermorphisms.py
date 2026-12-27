"""Outermorphisms against algebraic identities and against the older maps of the library."""

import numpy as np
import pytest

import nuga
from nuga.algebra import Outermorphism as MultivectorOutermorphism
from nuga.algebra.convert import from_bivector, from_subspace
from nuga.calculus.spaces.tangents import SubspaceTangent, VectorTangent
from nuga.outermorphisms import OperatorOutermorphism, Outermorphism

E, C, S, W = (nuga.EuclideanQuadraticSpace, nuga.CanonicalQuadraticSpace, nuga.SylvesterQuadraticSpace,
              nuga.WittQuadraticSpace)


def _sylvester(n):
    r = np.random.default_rng(100 + n)
    q = np.linalg.qr(r.normal(size=(n, n)))[0]
    d = np.linspace(0.5, 2.0, n) * np.where(np.arange(n) % 3 == 1, -1.0, 1.0)
    m = q @ np.diag(d) @ q.T
    return S.sylvester((m + m.T) / 2)


SPACES = {
    "euclidean": E.euclidean,
    "indefinite": lambda n: C.semi_euclidean(n - 2, 2),
    "degenerate": C.galilean,
    "witt": W.minkowski,
    "sylvester": _sylvester,
}
REGULAR = [k for k in SPACES if k != "degenerate"]
SIZES = [(4, 4), (4, 6), (6, 4)]


def near(a, b, tolerance=1e-10):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    size = max(np.linalg.norm(a), np.linalg.norm(b))
    assert np.linalg.norm(a - b) <= tolerance * max(size, 1e-300), (a, b)


def same_blade(a, b, tolerance=1e-10):
    x, y = from_subspace(a), from_subspace(b)
    assert (x - y).enorm() <= tolerance * max(x.enorm(), y.enorm()), (x, y)


def blade(space, k, r):
    return space.subspace(r.normal(size=(space.dimensions, k)), 1.7, assume_orthonormal=False)


@pytest.fixture
def r():
    return np.random.default_rng(7)


@pytest.mark.parametrize("m,n", SIZES)
@pytest.mark.parametrize("a_in", SPACES)
@pytest.mark.parametrize("a_out", SPACES)
def test_the_image_of_an_outer_product(a_in, a_out, m, n, r):
    x, y = SPACES[a_in](n), SPACES[a_out](m)
    f = Outermorphism.from_matrix(x, r.normal(size=(m, n)), y)
    for j, k in [(0, 2), (1, 1), (1, 2), (2, 2)]:
        a, b = blade(x, j, r), blade(x, k, r)
        same_blade(f(a.ga_op(b)), f(a).ga_op(f(b)))


@pytest.mark.parametrize("m,n", SIZES)
@pytest.mark.parametrize("kind", SPACES)
def test_blades_bivectors_and_multivectors_agree(kind, m, n, r):
    x, y = SPACES[kind](n), SPACES[kind](m)
    f = Outermorphism.from_matrix(x, r.normal(size=(m, n)), y)
    for k in range(min(m, n) + 1):
        a = blade(x, k, r)
        g = from_subspace(a)
        image = f(g)
        assert (from_subspace(f(a)) - image).enorm() <= 1e-10 * image.enorm()
        masks = [sorted(b for b in range(1 << d) if b.bit_count() == k) for d in (n, m)]
        near(f.compound_matrix(k) @ [g.terms.get(b, 0.0) for b in masks[0]], [image.terms.get(b, 0.0) for b in masks[1]])
    c = r.normal(size=(n, n))
    b = x.bivector_from_coefficients_matrix(c - c.T)
    image = f(b)
    assert np.array_equal(image.coefficients_matrix, -image.coefficients_matrix.T)
    assert (from_bivector(image) - f(from_bivector(b))).enorm() <= 1e-10 * from_bivector(image).enorm()


def test_a_blade_that_collapses_maps_to_zero(r):
    x, y = E.euclidean(5), E.euclidean(3)
    f = Outermorphism.from_matrix(x, r.normal(size=(3, 5)), y)
    assert f.rank == 3 and not f.is_injective
    assert f(blade(x, 4, r)).is_zero()
    kernel = f.kernel()
    assert kernel.subspace_dimensions == 2
    near(f.matrix @ kernel.basis_matrix + 1.0, np.ones((3, 2)))
    assert f(kernel.ga_op(blade(x, 1, r))).is_zero()
    assert f.image().subspace_dimensions == 3


def test_a_short_image_is_not_zero_if_the_map_is_injective():
    x = E.euclidean(3)
    f = Outermorphism.from_matrix(x, np.diag([1.0, 1e-7, 1e-7]))
    near(f(x.subspace(np.eye(3)[:, 1:], 1.0)).weight, 1e-14)
    g = Outermorphism.scaling(x, 1e-120)
    assert g.is_invertible and not g(x.subspace(np.eye(3)[:, 1:], 1.0)).is_zero()


@pytest.mark.parametrize("m,n", SIZES)
@pytest.mark.parametrize("kind", SPACES)
def test_composition(kind, m, n, r):
    x, y, z = SPACES[kind](n), SPACES["euclidean"](m), SPACES["witt"](5)
    f = Outermorphism.from_matrix(x, r.normal(size=(m, n)), y)
    g = Outermorphism.from_matrix(y, r.normal(size=(5, m)), z)
    a = blade(x, 2, r)
    same_blade((g @ f)(a), g(f(a)))
    with pytest.raises(ValueError):
        f @ g


@pytest.mark.parametrize("m,n", SIZES)
@pytest.mark.parametrize("a_in", REGULAR)
@pytest.mark.parametrize("a_out", SPACES)
def test_the_adjoint(a_in, a_out, m, n, r):
    x, y = SPACES[a_in](n), SPACES[a_out](m)
    f = Outermorphism.from_matrix(x, r.normal(size=(m, n)), y)
    g = f.adjoint()
    for k in range(1, 4):
        a, b = blade(x, k, r), blade(y, k, r)
        size = np.linalg.norm(f.compound_matrix(k)) * abs(a.weight * b.weight) * y.metric_entry_scale ** k
        assert abs(f(a).inner_product(b) - a.inner_product(g(b))) <= 1e-10 * size


def test_the_adjoint_needs_a_regular_input_metric(r):
    p = C.galilean(4)
    f = Outermorphism.from_matrix(p, r.normal(size=(4, 4)))
    with pytest.raises(ValueError, match="degenerate"):
        f.adjoint()
    near(f.transpose().matrix, f.matrix.T)
    near(f.inverse_transpose().matrix, np.linalg.inv(f.matrix).T)


@pytest.mark.parametrize("kind", SPACES)
def test_operators(kind, r):
    x = SPACES[kind](4)
    f = Outermorphism.from_matrix(x, r.normal(size=(4, 4)))
    assert isinstance(f, OperatorOutermorphism)
    same_blade(f(x.pseudoscalar(1.0)), x.pseudoscalar(1.0) * f.determinant())
    near(f.power(3).matrix, np.linalg.matrix_power(f.matrix, 3))
    near((f.power(-2) @ f.power(2)).matrix, np.eye(4))
    a = blade(x, 2, r)
    same_blade(f.inverse()(f(a)), a)
    same_blade(f(a), a.map_using(f.matrix))
    c = r.normal(size=(4, 4))
    b = x.bivector_from_coefficients_matrix(c - c.T)
    near(f(b).coefficients_matrix, b.map_using(f.matrix).coefficients_matrix)
    g = f.to_multivector_outermorphism()
    assert isinstance(g, MultivectorOutermorphism)
    assert (g(from_subspace(a)) - from_subspace(f(a))).enorm() <= 1e-10 * from_subspace(f(a)).enorm()
    near(OperatorOutermorphism.from_multivector_outermorphism(g, x).matrix, f.matrix)


@pytest.mark.parametrize("kind", SPACES)
def test_similitudes(kind, r):
    x = SPACES[kind](5)
    s = x.similitude(np.column_stack([_regular(x, r) for _ in range(3)]), 1.3)
    f = Outermorphism.from_similitude(s)
    for k in range(6):
        a = blade(x, k, r)
        same_blade(f(a), s.map_subspace(a))
    c = r.normal(size=(5, 5))
    b = x.bivector_from_coefficients_matrix(c - c.T)
    near(f(b).coefficients_matrix, s.map_bivector(b).coefficients_matrix)
    assert f.is_similarity() and not f.is_isometry()
    near(f.get_similarity_factor(), 1.3)
    near(f.inverse().matrix, np.linalg.inv(f.matrix))
    t = f.try_to_similitude()
    if t is not None:
        near(t.get_similarity_matrix(), f.matrix, 1e-8)
    else:
        assert x.is_degenerate
    assert Outermorphism.from_matrix(x, r.normal(size=(5, 5))).try_to_similitude() is None


def _regular(space, r):
    while True:
        v = r.normal(size=space.dimensions)
        if abs(space.norm_squared(v)) > 0.3 * (v @ v):
            return v


@pytest.mark.parametrize("kind", SPACES)
def test_reflections_and_projections(kind, r):
    x = SPACES[kind](5)
    n = _regular(x, r)
    f, p = Outermorphism.hyperplane_reflection(x, n), Outermorphism.hyperplane_projection(x, n)
    a = blade(x, 2, r)
    same_blade(f(a), a.map_using(f.matrix))
    near(f(n), -n)
    assert f.is_involution() and f.is_isometry() and f.is_self_adjoint() and f.is_invertible
    assert np.linalg.norm(p(n)) <= 1e-12 * np.linalg.norm(n)
    assert p.is_projection() and p.is_self_adjoint() and p.rank == 4
    b = x.subspace(np.column_stack([n, _regular(x, r)]), 1.0, assume_orthonormal=False)
    q, j, m = (Outermorphism.subspace_projection(b), Outermorphism.subspace_rejection(b),
               Outermorphism.subspace_reflection(b))
    near(q.matrix + j.matrix, np.eye(5))
    near(q.matrix, b.get_projection_matrix())
    near(m.matrix, b.get_reflection_matrix())
    assert m.is_involution() and q.is_projection() and q.rank == 2 and j.rank == 3
    same_blade(m(b), b)
    assert j(b).is_zero()


def test_null_vectors_and_subspaces_are_rejected():
    x = C.minkowski(4)
    n = np.array([0.0, 0.0, 1.0, 1.0])
    for make in (Outermorphism.hyperplane_reflection, Outermorphism.hyperplane_projection):
        with pytest.raises(RuntimeError, match="null"):
            make(x, n)
        with pytest.raises(ValueError):
            make(x, np.zeros(4))
    b = x.subspace(n[:, None], 1.0, assume_orthonormal=False)
    for make in (Outermorphism.subspace_reflection, Outermorphism.subspace_projection, Outermorphism.subspace_rejection):
        with pytest.raises(RuntimeError, match="null"):
            make(b)


def test_two_spaces_need_the_same_metric(r):
    x, y = E.euclidean(4), C.euclidean(4)
    n = r.normal(size=4)
    f = Outermorphism.hyperplane_reflection(x, n, y)
    assert not isinstance(f, OperatorOutermorphism)
    assert isinstance(f(blade(x, 2, r)), nuga.CanonicalSubspace)
    near(f.matrix, Outermorphism.hyperplane_reflection(x, n).matrix)
    s = x.similitude(n[:, None], 2.0)
    assert Outermorphism.from_similitude(s, y).output_space is y
    b = blade(x, 2, r)
    for make in (Outermorphism.subspace_projection, Outermorphism.subspace_reflection, Outermorphism.subspace_rejection):
        assert make(b, y).output_space is y
    for z in (E.euclidean(5), C.minkowski(4)):
        for call in (lambda: Outermorphism.hyperplane_reflection(x, n, z), lambda: Outermorphism.from_similitude(s, z),
                     lambda: Outermorphism.subspace_projection(b, z), lambda: Outermorphism.identity(x, z)):
            with pytest.raises(ValueError):
                call()


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_change_of_coordinates(n, r):
    c, w = C.minkowski(n), W.minkowski(n)
    f = Outermorphism.change_of_coordinates(c, w)
    near(f.matrix, w.map_column_vectors_from_canonical(np.eye(n)))
    assert f.is_isometry()
    a, b = blade(c, 2, r), blade(c, 2, r)
    near(f(a).inner_product(f(b)), a.inner_product(b))
    same_blade(f.inverse()(f(a)), a)
    s = _sylvester(n)
    p, q, _ = s.signature
    g = Outermorphism.change_of_coordinates(s, C.semi_euclidean(p, q) if q else C.euclidean(n))
    assert g.is_isometry() and g.inverse().is_isometry()
    with pytest.raises(ValueError):
        Outermorphism.change_of_coordinates(c, E.euclidean(n))


@pytest.mark.parametrize("n", [3, 5])
def test_the_change_of_coordinates_agrees_with_the_converter(n, r):
    from nuga.converters.witt_metric import WittMetricConverter

    converter = WittMetricConverter.minkowski(n)
    f = Outermorphism.change_of_coordinates(C.minkowski(n), W.minkowski(n))
    vectors = r.normal(size=(n, 3))
    near(f(vectors), converter.metric_to_witt_column_vectors(vectors))
    near(f.inverse()(vectors), converter.witt_to_metric_column_vectors(vectors))


@pytest.mark.parametrize("kind", REGULAR)
def test_normals_and_dual_blades(kind, r):
    x, y = SPACES[kind](5), SPACES["indefinite"](5)
    f = Outermorphism.from_matrix(x, r.normal(size=(5, 5)), y)
    plane = blade(x, 4, r)
    n = plane.ga_dual()
    image = f(plane).ga_dual()
    near(np.abs(f.map_dual_subspace(n).get_projection_matrix()), np.abs(image.get_projection_matrix()), 1e-8)
    v = f.map_hyperplane_normal(n.basis_matrix[:, 0])
    assert np.linalg.norm(f(plane).basis_matrix.T @ y.get_metric_weighted_vector(v)) <= 1e-9 * np.linalg.norm(v)
    s = x.similitude(np.column_stack([_regular(x, r), _regular(x, r)]), 1.0)
    g = Outermorphism.from_similitude(s)
    near(g.inverse_adjoint().matrix, g.matrix)


@pytest.mark.parametrize("a_in", SPACES)
@pytest.mark.parametrize("a_out", SPACES)
def test_pull_back(a_in, a_out, r):
    x, y = SPACES[a_in](5), SPACES[a_out](4)
    f = Outermorphism.from_matrix(x, r.normal(size=(4, 5)), y)
    b = blade(y, 2, r)
    p = f.pull_back(b)
    assert p.subspace_dimensions == 3
    mapped = f.matrix @ p.basis_matrix
    q = b.basis_matrix
    assert np.linalg.norm(mapped - q @ (q.T @ mapped)) <= 1e-10 * np.linalg.norm(mapped)
    assert np.linalg.norm(p.basis_matrix.T @ f.kernel().basis_matrix) >= 1 - 1e-10
    z = SPACES[a_out](5)
    g = Outermorphism.from_matrix(x, r.normal(size=(5, 5)), z)
    c = blade(z, 3, r)
    same_blade(g.pull_back(c), g.inverse()(c) * np.linalg.det(g.matrix))
    # The image of a rank-1 map and a line do not span the output space.
    h = Outermorphism.from_matrix(x, np.outer(np.arange(1.0, 6.0), np.ones(5)), z)
    assert h.pull_back(blade(z, 1, r)).is_zero()


def test_matrix_factories(r):
    x, y = E.euclidean(5), E.euclidean(3)
    a = r.normal(size=(3, 5))
    near(Outermorphism.from_images(x, a.T, y).matrix, a)
    frame = r.normal(size=(5, 8))
    near(Outermorphism.from_frames(x, frame, a @ frame, y).matrix, a)
    partial = r.normal(size=(5, 2))
    near(Outermorphism.from_frames(x, partial, a @ partial, y)(partial), a @ partial)
    f = Outermorphism.coordinate_selection(x, [4, 0, 2], y)
    near(f([1.0, 2.0, 3.0, 4.0, 5.0]), [5.0, 1.0, 3.0])
    g = Outermorphism.coordinate_embedding(y, [4, 0, 2], x)
    near((f @ g).matrix, np.eye(3))
    near(Outermorphism.identity(x).matrix, np.eye(5))
    for bad in (np.zeros((4, 5)), np.full((3, 5), np.nan)):
        with pytest.raises(ValueError):
            Outermorphism.from_matrix(x, bad, y)
    with pytest.raises(ValueError):
        f(y.subspace(np.eye(3)[:, :1], 1.0))
    with pytest.raises(ValueError):
        f.inverse()
    with pytest.raises(ValueError):
        f.matrix[0, 0] = 1.0


def test_properties(r):
    x, y = E.euclidean(3), E.euclidean(5)
    q = np.linalg.qr(r.normal(size=(5, 3)))[0]
    f = Outermorphism.from_matrix(x, q, y)
    assert f.is_isometry() and Outermorphism.from_matrix(x, 2.5 * q, y).is_similarity()
    near(Outermorphism.from_matrix(x, 2.5 * q, y).get_similarity_factor(), 2.5)
    assert not Outermorphism.from_matrix(x, q + 1e-3, y).is_similarity()
    zero = Outermorphism.from_matrix(x, np.zeros((5, 3)), y)
    assert zero.rank == 0 and zero.image().subspace_dimensions == 0 and zero.kernel().subspace_dimensions == 3
    spaces = Outermorphism.from_matrix(x, np.diag([2.0, 2.0, 3.0])).get_invariant_eigenspaces()
    assert sorted(s.subspace_dimensions for s in spaces.values()) == [1, 2]


@pytest.mark.parametrize("kind", SPACES)
def test_rates(kind, r):
    x, y = SPACES[kind](5), SPACES["indefinite"](4)
    f = Outermorphism.from_matrix(x, r.normal(size=(4, 5)), y)
    v, dv = r.normal(size=(2, 5)), r.normal(size=(2, 3, 5))
    vectors = [VectorTangent(x, v[i], dv[i]) for i in range(2)]
    mapped = [f(t) for t in vectors]
    near(mapped[0].rates, dv[0] @ f.matrix.T)
    direct = SubspaceTangent.from_vectors(mapped)
    t = f(SubspaceTangent.from_vectors(vectors))
    same_blade(t.value, direct.value)
    sign = np.linalg.det(t.value.basis_matrix.T @ direct.value.basis_matrix)
    assert abs(abs(sign) - 1.0) <= 1e-10
    near(t.weight_rates, direct.weight_rates, 1e-9)
    near(t.basis_rates @ t.value.basis_matrix.T, direct.basis_rates @ direct.value.basis_matrix.T, 1e-9)
    b = f(SubspaceTangent.from_vectors(vectors).to_bivector())
    near(b.rates, direct.to_bivector().rates, 1e-9)
