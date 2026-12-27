"""Decompositions, functions, classification and generators of outermorphisms."""

import math

import numpy as np
import pytest

from nuga.algebra import GeometricAlgebra
from nuga.kernels.linalg import matrix_exponential
from nuga.outermorphisms import OuterDerivation, Outermorphism, OutermorphismKind

from .test_outermorphisms import REGULAR, SIZES, SPACES, C, E, S, W, blade, near, same_blade

K = OutermorphismKind


@pytest.fixture
def r():
    return np.random.default_rng(11)


def definite(n, r):
    a = r.normal(size=(n, n))
    return S.sylvester(a @ a.T + np.eye(n))


def derivation(space, r, size=0.3):
    return OuterDerivation(space, size * r.normal(size=(space.dimensions,) * 2))


# ------------------------------------------------------------------------------------------------------ decompositions


@pytest.mark.parametrize("m,n", SIZES)
def test_singular_values(m, n, r):
    x, y = definite(n, r), definite(m, r)
    f = Outermorphism.from_matrix(x, r.normal(size=(m, n)), y)
    d = f.singular_value_decomposition()
    k = min(m, n)
    near(f.map_column_vectors(d.input_vectors), d.output_vectors * d.singular_values)
    near(d.input_vectors.T @ x.metric_matrix @ d.input_vectors, np.eye(k))
    near(d.output_vectors.T @ y.metric_matrix @ d.output_vectors, np.eye(k))
    assert np.all(np.diff(d.singular_values) <= 0.0)
    assert f.norm() == d.singular_values[0]
    assert f.condition_number() == (math.inf if n > m else pytest.approx(d.singular_values[0] / d.singular_values[-1]))
    # No other plane grows more than the one of the two largest stretches.
    assert f.volume_factor(d.input_subspace(2)) == pytest.approx(d.largest_gain(2))
    assert max(f.volume_factor(blade(x, 2, r)) for _ in range(50)) <= d.largest_gain(2)
    assert d.output_subspace(2).is_same_span(f(d.input_subspace(2)))
    assert d.largest_gain(n) == pytest.approx(0.0 if n > m else f.volume_factor())


def test_low_rank_approximation(r):
    x, y = definite(5, r), definite(4, r)
    f = Outermorphism.from_matrix(x, r.normal(size=(4, 5)), y)
    s = f.singular_value_decomposition().singular_values
    g = f.low_rank_approximation(2)
    assert g.rank == 2
    assert Outermorphism.from_matrix(x, f.matrix - g.matrix, y).norm() == pytest.approx(s[2])
    with pytest.raises(ValueError):
        f.low_rank_approximation(5)


@pytest.mark.parametrize("m,n", SIZES)
@pytest.mark.parametrize("rank", [2, 4])
def test_pseudoinverse(m, n, rank, r):
    f = Outermorphism.from_matrix(definite(n, r), r.normal(size=(m, rank)) @ r.normal(size=(rank, n)), definite(m, r))
    g = f.pseudoinverse()
    near((f @ g @ f).matrix, f.matrix)
    near((g @ f @ g).matrix, g.matrix)
    assert (f @ g).is_orthogonal_projection() and (g @ f).is_orthogonal_projection()


def test_the_metric_holds_the_weights_of_measurements(r):
    a, y, weights = r.normal(size=(6, 2)), r.normal(size=6), r.uniform(0.1, 10.0, 6)
    f = Outermorphism.from_matrix(E.euclidean(2), a, C.euclidean(6))
    g = Outermorphism.from_matrix(E.euclidean(2), a, S.sylvester(np.diag(weights)))
    near(f.pseudoinverse()(y), np.linalg.lstsq(a, y)[0])
    root = np.sqrt(weights)
    near(g.pseudoinverse()(y), np.linalg.lstsq(root[:, None] * a, root * y)[0])


@pytest.mark.parametrize("m,n", SIZES)
def test_polar_decomposition(m, n, r):
    f = Outermorphism.from_matrix(definite(n, r), r.normal(size=(m, n)), definite(m, r))
    p = f.polar_decomposition()
    near((p.isometry @ p.stretch).matrix, f.matrix)
    near((p.output_stretch() @ p.isometry).matrix, f.matrix)
    assert p.stretch.is_self_adjoint() and p.output_stretch().is_self_adjoint()
    assert p.isometry.is_isometry() == (m >= n)


@pytest.mark.parametrize("name", REGULAR)
def test_polar_decomposition_in_any_metric(name, r):
    x = SPACES[name](4)
    d = derivation(x, r)
    rotation, stretch = OuterDerivation.from_bivector(d.skew_bivector()).exp(), d.symmetric_part().exp()
    p = (rotation @ stretch).polar_decomposition()
    near(p.isometry.matrix, rotation.matrix)
    near(p.stretch.matrix, stretch.matrix)
    near(p.isometry.to_similitude().get_similarity_matrix(), rotation.matrix)


def test_a_polar_decomposition_that_does_not_exist():
    x = C.minkowski(2)
    with pytest.raises(ValueError, match="no polar decomposition"):
        Outermorphism.from_matrix(x, [[0.0, 1.0], [1.0, 0.0]]).polar_decomposition()
    with pytest.raises(ValueError, match="degenerate"):
        Outermorphism.identity(C.galilean(3)).polar_decomposition()
    with pytest.raises(ValueError, match="positive definite"):
        Outermorphism.identity(x).singular_value_decomposition()


# ------------------------------------------------------------------------------------------------------ classification


@pytest.mark.parametrize("name", REGULAR)
def test_rotations_and_reflections(name, r):
    x = SPACES[name](4)
    rotation = OuterDerivation.from_bivector(derivation(x, r).skew_bivector()).exp()
    assert rotation.classify() == (K.INJECTIVE | K.SURJECTIVE | K.INVERTIBLE | K.AUTOMORPHISM | K.ORIENTATION_PRESERVING | K.SIMILARITY
                                   | K.ISOMETRY | K.SIMILITUDE | K.ROTATION | K.NORMAL)
    normal = r.normal(size=4)
    reflection = Outermorphism.hyperplane_reflection(x, normal)
    kind = reflection.classify()
    assert K.ISOMETRY | K.INVOLUTION | K.SELF_ADJOINT | K.SIMILITUDE in kind
    assert not kind & (K.ROTATION | K.ORIENTATION_PRESERVING | K.PROJECTION)
    double = Outermorphism.scaling(x, 2.0) @ reflection
    assert double.is_similitude() and not double.is_isometry()
    near(double.to_similitude().get_similarity_matrix(), double.matrix)
    projection = Outermorphism.hyperplane_projection(x, normal)
    assert projection.classify() == K.PROJECTION | K.ORTHOGONAL_PROJECTION | K.SELF_ADJOINT | K.NORMAL


@pytest.mark.parametrize("name", SPACES)
def test_simple_maps(name):
    x = SPACES[name](4)
    one = Outermorphism.identity(x).classify()
    assert K.IDENTITY | K.SCALING | K.ISOMETRY | K.ROTATION | K.PROJECTION | K.INVOLUTION | K.SELF_ADJOINT in one
    three = Outermorphism.scaling(x, 3.0).classify()
    assert K.SCALING | K.SIMILITUDE in three and not three & (K.IDENTITY | K.ISOMETRY)
    zero = Outermorphism.scaling(x, 0.0).classify()
    assert K.ZERO | K.SELF_ADJOINT | K.SKEW_ADJOINT in zero and not zero & (K.INJECTIVE | K.SIMILARITY | K.AUTOMORPHISM)


def test_shears_and_oblique_projections():
    x = E.euclidean(2)
    shear = Outermorphism.from_matrix(x, [[1.0, 1.0], [0.0, 1.0]])
    assert shear.classify() == (K.INJECTIVE | K.SURJECTIVE | K.INVERTIBLE | K.AUTOMORPHISM | K.ORIENTATION_PRESERVING)
    assert shear.try_to_similitude() is None
    with pytest.raises(ValueError, match="nearest_similitude"):
        shear.to_similitude()
    oblique = Outermorphism.from_matrix(x, [[1.0, 1.0], [0.0, 0.0]])
    assert oblique.classify() == K.PROJECTION


def test_maps_between_two_spaces(r):
    x, y = C.minkowski(4), W.minkowski(4)
    f = Outermorphism.change_of_coordinates(x, y)
    # The metric matrices differ, so this is an isometry but not a similitude of one space.
    assert f.is_isometry() and not (f.is_automorphism() or f.is_similitude() or f.is_rotation())
    a = 2.0 * np.linalg.qr(r.normal(size=(3, 3)))[0]
    g = Outermorphism.from_matrix(E.euclidean(3), a, C.euclidean(3))
    assert g.is_automorphism() and g.is_similitude()
    s = g.to_similitude()
    assert s.base_space is g.input_space and s.scaling_factor == pytest.approx(2.0)
    near(s.get_similarity_matrix(), a)
    embedding = Outermorphism.coordinate_embedding(E.euclidean(2), [2, 0], E.euclidean(3))
    assert embedding.classify() == K.INJECTIVE | K.SIMILARITY | K.ISOMETRY


def test_nearest_similitude(r):
    x = definite(3, r)
    f = Outermorphism.from_matrix(x, r.normal(size=(3, 3)))
    root = np.linalg.cholesky(np.asarray(x.metric_matrix)).T

    def error(m):
        return np.linalg.norm(root @ (f.matrix - m) @ np.linalg.inv(root))

    s = f.nearest_similitude()
    best = error(s.get_similarity_matrix())
    for _ in range(40):
        step = OuterDerivation.from_bivector(1e-3 * derivation(x, r).skew_bivector()).exp().matrix * (1.0 + 1e-3 * r.normal())
        assert error(s.get_similarity_matrix() @ step) >= best


# -------------------------------------------------------------------------------------------------- numbers of a map


@pytest.mark.parametrize("name", SPACES)
def test_determinants_and_characteristic_coefficients(name, r):
    x = SPACES[name](4)
    f = Outermorphism.from_matrix(x, r.normal(size=(4, 4)))
    c = f.characteristic_coefficients()
    near(c, [np.trace(f.compound_matrix(k)) for k in range(5)])
    assert c[1] == pytest.approx(f.trace()) and c[4] == f.determinant()
    sign, log = f.sign_and_log_determinant()
    assert sign * math.exp(log) == pytest.approx(f.determinant())
    near((f.adjugate() @ f).matrix, f.determinant() * np.eye(4))
    singular = Outermorphism.from_matrix(x, r.normal(size=(4, 3)) @ r.normal(size=(3, 4)))
    # The adjugate of a singular map is a map onto its kernel.
    assert singular.adjugate().rank == 1
    near((singular @ singular.adjugate()).matrix + np.eye(4), np.eye(4))


def test_a_determinant_that_overflows():
    f = Outermorphism.scaling(E.euclidean(3), -1e200)
    assert f.sign_and_log_determinant() == (-1.0, pytest.approx(3.0 * math.log(1e200)))
    assert f.determinant() == -math.inf
    with pytest.raises(ValueError, match="same dimension"):
        Outermorphism.coordinate_embedding(E.euclidean(2), [0, 1], E.euclidean(3)).determinant()


def test_volume_factors(r):
    x, y = C.minkowski(4), definite(5, r)
    f = Outermorphism.from_matrix(x, r.normal(size=(5, 4)), y)
    b = blade(x, 2, r)
    assert f.volume_factor(b) == pytest.approx(f(b).magnitude() / b.magnitude())
    g = Outermorphism.from_matrix(x, r.normal(size=(4, 4)))
    assert g.volume_factor() == pytest.approx(abs(g.determinant()))
    with pytest.raises(ValueError, match="null"):
        f.volume_factor(x.subspace([[1.0, 0.0, 0.0, 1.0]]))


# ----------------------------------------------------------------------------------------------- parts of the spaces


@pytest.mark.parametrize("name", REGULAR)
def test_subspace_embedding_and_restriction(name, r):
    x = SPACES[name](4)
    b, c = blade(x, 2, r), blade(x, 3, r)
    f = Outermorphism.subspace_embedding(b)
    assert f.is_isometry()
    same_blade(f(f.input_space.pseudoscalar(b.magnitude())), b)
    g = Outermorphism.from_matrix(x, r.normal(size=(4, 4)))
    assert abs(g.restrict(b, g(b)).determinant()) == pytest.approx(g.volume_factor(b))
    near(g.restrict(b).matrix, g.matrix @ f.matrix)
    assert g.restrict(b, c).matrix.shape == (3, 2)
    assert g.restrict() is g


def test_the_embedding_of_a_null_plane():
    x = C.minkowski(4)
    b = x.subspace([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]])
    f = Outermorphism.subspace_embedding(b)
    assert f.input_space.signature == (1, 0, 1) and f.is_isometry()
    with pytest.raises(ValueError, match="null"):
        Outermorphism.identity(x).restrict(None, b)


def test_direct_sum(r):
    f = Outermorphism.from_matrix(E.euclidean(2), r.normal(size=(3, 2)), E.euclidean(3))
    g = Outermorphism.from_matrix(E.euclidean(2), r.normal(size=(2, 2)))
    h = Outermorphism.direct_sum([f, g])
    assert h.matrix.shape == (5, 4)
    x, y = r.normal(size=2), r.normal(size=2)
    near(h(np.append(x, y)), np.append(f(x), g(y)))
    p, q = (Outermorphism.identity(s) for s in (C.minkowski(2), E.euclidean(1)))
    with pytest.raises(ValueError, match="needs the two spaces"):
        Outermorphism.direct_sum([p, q])
    z = S.sylvester(np.diag([1.0, -1.0, 1.0]))
    assert Outermorphism.direct_sum([p, q], z, z).is_identity()
    with pytest.raises(ValueError, match="consist of the metrics"):
        Outermorphism.direct_sum([p, q], z, E.euclidean(3))


# ------------------------------------------------------------------------------------------------------- generators


@pytest.mark.parametrize("name", REGULAR)
def test_symmetric_part_and_bivector(name, r):
    x = SPACES[name](4)
    f = Outermorphism.from_matrix(x, r.normal(size=(4, 4)))
    b = f.skew_bivector()
    assert f.symmetric_part().is_self_adjoint() and f.skew_part().is_skew_adjoint()
    near(f.symmetric_part().matrix + Outermorphism.from_bivector(b).matrix, f.matrix)
    flow = OuterDerivation.from_bivector(0.2 * b)
    assert flow.generates_isometries()
    near(flow.exp().matrix, x.similitude_from_bivector(0.2 * b).get_similarity_matrix())


@pytest.mark.parametrize("name", SPACES)
def test_a_derivation_is_the_rate_of_its_flow(name, r):
    x = SPACES[name](4)
    d, h = derivation(x, r), 1e-5
    forward, back = d.exp(h), d.exp(-h)
    v, b = r.normal(size=4), blade(x, 2, r)
    near(d.map_vector(v), (forward(v) - back(v)) / (2 * h), 1e-8)
    c = r.normal(size=(4, 4))
    bivector = x.bivector_from_coefficients_matrix(c - c.T)
    near(d.map_bivector(bivector).coefficients_matrix,
         (forward(bivector).coefficients_matrix - back(bivector).coefficients_matrix) / (2 * h), 1e-8)
    for k in range(5):
        near(d.compound_matrix(k) + np.eye(math.comb(4, k)),
             (forward.compound_matrix(k) - back.compound_matrix(k)) / (2 * h) + np.eye(math.comb(4, k)), 1e-8)
    algebra = GeometricAlgebra.from_space(x)
    m, n = (algebra.multivector(dict(enumerate(r.normal(size=16)))) for _ in range(2))
    assert (d.map_multivector(m.op(n)) - d.map_multivector(m).op(n) - m.op(d.map_multivector(n))).enorm() <= 1e-11 * m.enorm() * n.enorm()
    from nuga.algebra.convert import from_subspace

    # The rate of a blade as a tangent and as a multivector
    rate, value = d.rate_of(b).derivative(), from_subspace(b)
    exact = d.map_multivector(value)
    moved = [x.subspace(b.basis_matrix + t * rate.basis_rate, b.weight * (1.0 + t * rate.relative_weight_rate)) for t in (h, -h)]
    assert ((from_subspace(moved[0]) - from_subspace(moved[1])) / (2 * h) - exact).enorm() <= 1e-8 * exact.enorm()


@pytest.mark.parametrize("name", SPACES)
def test_logarithm_powers_and_interpolation(name, r):
    x = SPACES[name](4)
    d, e = derivation(x, r), derivation(x, r)
    f, g = d.exp(), e.exp()
    near(f.log().matrix, d.matrix)
    near((f.fractional_power(0.5) @ f.fractional_power(0.5)).matrix, f.matrix)
    near(f.fractional_power(-1.0).matrix, f.inverse().matrix)
    near(f.interpolate(g, 0.0).matrix, f.matrix)
    near(f.interpolate(g, 1.0).matrix, g.matrix)
    near((f.interpolate(g, 0.5) @ g.inverse() @ f.interpolate(g, 0.5)).matrix, f.matrix)
    near((d + e).commutator(d - 2.0 * e).matrix, (-3.0 * d.commutator(e)).matrix)
    assert d.exp().determinant() == pytest.approx(math.exp(d.trace()))


def test_logarithms_of_half_turns():
    x = E.euclidean(3)
    f = Outermorphism.from_matrix(x, np.diag([-3.0, -3.0, 3.0]))
    near(f.log().exp().matrix, f.matrix)
    for diagonal in ([-1.0, -2.0, 1.0], [-1.0, 1.0, 1.0]):
        with pytest.raises(ValueError, match="negative eigenvalue"):
            Outermorphism.from_matrix(x, np.diag(diagonal)).log()
    with pytest.raises(ValueError, match="singular"):
        Outermorphism.from_matrix(x, np.diag([1.0, 1.0, 0.0])).log()


def test_the_exponential_of_a_large_nilpotent_matrix():
    a = np.array([[0.0, 1e6, 1.0], [0.0, 0.0, 1e3], [0.0, 0.0, 0.0]])
    near(matrix_exponential(a), [[1.0, 1e6, 1.0 + 0.5e9], [0.0, 1.0, 1e3], [0.0, 0.0, 1.0]], 1e-13)
