"""Derivatives of vectors, bivectors, blades and similitudes against differences and against multivectors."""

import math

import numpy as np
import pytest

import nuga.calculus as gc
from nuga.algebra.algebra import GeometricAlgebra
from nuga.algebra.convert import from_bivector, from_subspace
from nuga.calculus import spaces as qc
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.grassmann import GrassmannSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace


def _general_metric(n, signs):
    rng = np.random.default_rng(5)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    m = q @ np.diag(np.array(signs) * np.linspace(0.6, 1.7, n)) @ q.T
    return 0.5 * (m + m.T)


SPACES = {
    "grassmann": lambda: GrassmannSpace.grassmann(5),
    "euclidean": lambda: EuclideanQuadraticSpace.euclidean(5),
    "minkowski": lambda: CanonicalQuadraticSpace.minkowski(5),
    "pga": lambda: CanonicalQuadraticSpace.galilean(5),
    "definite": lambda: SylvesterQuadraticSpace.sylvester(_general_metric(5, [1, 1, 1, 1, 1])),
    "sylvester": lambda: SylvesterQuadraticSpace.sylvester(_general_metric(5, [1, 1, -1, 1, -1])),
    "witt": lambda: WittQuadraticSpace.witt(4, 1),
}


@pytest.fixture(params=SPACES)
def space(request):
    return SPACES[request.param]()


@pytest.fixture
def rng():
    return np.random.default_rng(11)


def degenerate(space):
    return getattr(space, "is_degenerate", False)


def blade(space, rng, k, w=None):
    return space.subspace(rng.normal(size=(5, k)), rng.uniform(0.5, 1.5) if w is None else w) if k \
        else space.scalar(1.3 if w is None else w)


def blade_rate(x, rng):
    return qc.QuadraticSubspaceRate(x, rng.normal(), rng.normal(size=x.basis_matrix.shape))


def skew(rng, size=0.4):
    c = rng.normal(size=(5, 5)) * size
    return c - c.T


def similitude(space, rng):
    b = space.similitude_from_bivector(space.bivector(skew(rng, 0.2)), 1.0)
    return b.with_scaling_factor(1.4)


def similitude_rate(s, rng):
    return qc.QuadraticSimilitudeRate(s, rng.normal(), skew(rng))


def flat(rate):
    if isinstance(rate, qc.QuadraticSubspaceRate):
        return np.concatenate([[rate.relative_weight_rate], (rate.basis_rate @ rate.subspace.basis_matrix.T).ravel()])
    if isinstance(rate, (tuple, list)):
        return np.concatenate([flat(r) for r in rate])
    return qc.rate_coordinates(rate)


def oriented(f, x):
    """f with the orientation of its result at x. The library chooses the orientation of a meet freely."""
    start = f(*x) if isinstance(x, tuple) else f(x)
    if not hasattr(start, "basis_matrix"):
        return f

    def g(*y):
        r = f(*y)
        return -r if abs(r.weight) == abs(start.weight) and np.linalg.det(r.basis_matrix.T @ start.basis_matrix) < 0 else r

    return g


def check(f, x, rate, space=None, tol=1e-7, step=0.002):
    exact = flat(qc.differential(f, x, rate, space=space))
    r = qc.finite_difference(oriented(f, x), x, rate, step=step)
    numeric = flat(r.value)
    gap, size = np.max(np.abs(exact - numeric)), max(1.0, np.max(np.abs(numeric)))
    assert gap <= tol * size, (gap, r.error, size)


# -------------------------------------------------------------------------------------- one blade


UNARY = {
    "times": lambda a: a.times(-2.5),
    "negative": lambda a: -a,
    "reverse": lambda a: a.ga_reverse(),
    "grade_involution": lambda a: a.ga_grade_involution(2.0),
    "clifford": lambda a: a.ga_clifford_conjugate(),
    "undual": lambda a: a.ga_undual(1.5),
    "hodge": lambda a: a.hodge_dual(),
    "unhodge": lambda a: a.hodge_undual(),
    "complement": lambda a: a.complement(2.0),
    "map": lambda a: a.map_using(np.arange(25.0).reshape(5, 5) % 7 + np.eye(5)),
}


@pytest.mark.parametrize("k", range(6))
@pytest.mark.parametrize("name", UNARY)
def test_unary(space, rng, name, k):
    if degenerate(space) and k == 5 and name in ("undual", "complement"):
        pytest.skip("the image under the metric is zero")
    a = blade(space, rng, k)
    check(UNARY[name], a, blade_rate(a, rng))


@pytest.mark.parametrize("k", range(6))
def test_metric_unary(space, rng, k):
    a = blade(space, rng, k)
    r = blade_rate(a, rng)
    check(lambda x: x.inner_product(x), a, r)
    check(lambda x: x.magnitude_squared(), a, r)
    check(lambda x: x.squared(), a, r)
    if degenerate(space):
        with pytest.raises(RuntimeError):
            qc.differential(lambda x: x.ga_dual(), a, r)
        if k == 5:
            return
    else:
        check(lambda x: x.ga_dual(), a, r)
    check(lambda x: x.ga_inverse(), a, r)
    check(lambda x: x.magnitude(), a, r)
    check(lambda x: x.divide_by_magnitude(), a, r)


# ------------------------------------------------------------------------------------- two objects


BINARY = {
    "op": (lambda a, b: a.ga_op(b), [(0, 2), (2, 0), (1, 1), (1, 2), (2, 3), (1, 4)]),
    "ip": (lambda a, b: a.inner_product(b), [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (1, 2)]),
    "lcp": (lambda a, b: a.left_contraction(b), [(0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (1, 5), (2, 2)]),
    "rcp": (lambda a, b: a.right_contraction(b), [(2, 0), (2, 1), (3, 1), (3, 2), (4, 2), (4, 3), (5, 2), (3, 3)]),
    "project": (lambda a, b: a.project_subspace(b), [(3, 1), (3, 2), (4, 3), (2, 2), (5, 2)]),
    "reject": (lambda a, b: a.reject_subspace(b), [(1, 2), (2, 2), (2, 3), (3, 2), (0, 2)]),
    "reflect": (lambda a, b: a.reflect_subspace(b), [(1, 2), (2, 2), (2, 3), (3, 2), (4, 4)]),
    "oo": (lambda a, b: a.opns_reflect_in_opns_subspace(b), [(3, 2)]),
    "oi": (lambda a, b: a.opns_reflect_in_ipns_subspace(b), [(3, 2)]),
    "io": (lambda a, b: a.ipns_reflect_in_opns_subspace(b), [(3, 2)]),
    "ii": (lambda a, b: a.ipns_reflect_in_ipns_subspace(b), [(3, 2)]),
    "add": (lambda a, b: a.add_subspace(b), [(0, 0), (1, 1), (4, 4), (5, 5)]),
    "sub": (lambda a, b: a.subtract_subspace(b), [(0, 0), (1, 1), (4, 4), (5, 5)]),
    "join": (lambda a, b: a.join(b), [(1, 1), (1, 2), (0, 2), (2, 2), (3, 4)]),
    "meet": (lambda a, b: a.meet(b), [(4, 4), (3, 3), (4, 2), (5, 2)]),
}


@pytest.mark.parametrize("name", BINARY)
def test_binary(space, rng, name):
    f, grades = BINARY[name]
    for ka, kb in grades:
        if degenerate(space) and 5 in (ka, kb) and name in ("lcp", "rcp"):
            continue
        a, b = blade(space, rng, ka), blade(space, rng, kb, 0.31)
        ra, rb = blade_rate(a, rng), blade_rate(b, rng)
        check(f, (a, b), (ra, rb), tol=2e-7)
        check(lambda x: f(x, b), a, ra, tol=2e-7)


def test_vectors(space, rng):
    x, y, dx, dy = rng.normal(size=(4, 5))
    m = space.get_metric_matrix()
    ip = lambda u, v: u.inner_product(v) if hasattr(u, "inner_product") else u @ m @ v  # noqa: E731
    d = qc.differential(ip, (x, y), (dx, dy), space=space)
    assert d == pytest.approx(dx @ m @ y + x @ m @ dy, rel=1e-13)
    assert qc.differential(lambda v: v.norm_squared(), x, dx, space=space) == pytest.approx(2 * x @ m @ dx, rel=1e-12)
    f = lambda v: (3.0 * v - y) * v[2] + v / (v[0] + 9.0)  # noqa: E731
    numeric = qc.finite_difference(f, x, dx).value
    np.testing.assert_allclose(qc.differential(f, x, dx, space=space), numeric, rtol=1e-7)
    a = rng.normal(size=(5, 5))
    np.testing.assert_allclose(qc.differential(lambda v: a @ v, x, dx, space=space), a @ dx, rtol=1e-12)


def test_vector_and_blade(space, rng):
    x, dx = rng.normal(size=(2, 5))
    for k in range(6):
        a = blade(space, rng, k)
        ra = blade_rate(a, rng)
        for f in (lambda b, v: b.project_vector(v), lambda b, v: b.reject_vector(v), lambda b, v: b.reflect_vector(v)):
            check(f, (a, x), (ra, dx), space=space)
        if 0 < k and not (degenerate(space) and k == 5):
            check(lambda b, v: b.reflect_in_hyper_plane(v), (a, x), (ra, dx), space=space)
        if 0 < k < 5:
            check(lambda b, v: b.project_on_hyper_plane(v), (a, x), (ra, dx), space=space, tol=1e-6)
        if k and not (degenerate(space) and k == 5):
            check(lambda b, v: b.vector_left_contraction(v), (a, x), (ra, dx), space=space)
            check(lambda b, v: b.vector_right_contraction(v), (a, x), (ra, dx), space=space)


def test_blade_from_vectors(space, rng):
    vs, ds = rng.normal(size=(3, 5)), rng.normal(size=(3, 5))
    tangent = qc.differential(lambda *v: qc.SubspaceTangent.from_vectors(v, weight=v[0][0]), tuple(vs), tuple(ds), space=space)
    numeric = qc.finite_difference(lambda *v: space.subspace(np.array(v).T, v[0][0]), tuple(vs), tuple(ds)).value
    np.testing.assert_allclose(flat(tangent), flat(numeric), atol=1e-7 * np.abs(flat(numeric)).max())


def test_blade_conversions(space, rng):
    a = blade(space, rng, 1)
    check(lambda x: x.to_vector(), a, blade_rate(a, rng))
    b = blade(space, rng, 2)
    rate = blade_rate(b, rng)
    exact = qc.differential(lambda x: x.to_bivector(), b, rate).coefficients_matrix
    numeric = qc.finite_difference(lambda x: space.bivector_from_subspace(x), b, rate).value.coefficients_matrix
    np.testing.assert_allclose(exact, numeric, atol=1e-7)
    x, y, dx, dy = rng.normal(size=(4, 5))
    exact = qc.differential(lambda u, v: u.outer_product(v), (x, y), (dx, dy), space=space).coefficients_matrix
    numeric = qc.finite_difference(lambda u, v: space.bivector_from_outer_product(u, v), (x, y), (dx, dy)).value
    np.testing.assert_allclose(exact, numeric.coefficients_matrix, atol=1e-8)


# -------------------------------------------------------------------------------------- bivectors


def test_bivectors(space, rng):
    b, c = space.bivector(skew(rng, 0.2)), space.bivector(skew(rng, 0.2))
    db, dc = space.bivector(skew(rng)), space.bivector(skew(rng))
    x, dx = rng.normal(size=(2, 5))
    a = rng.normal(size=(5, 5))
    check(lambda u: 2.0 * u - u / 3.0, b, db)
    check(lambda u, v: u + v, (b, c), (db, dc))
    check(lambda u, v: u.commutator(v), (b, c), (db, dc))
    check(lambda u, v: u.inner_product(v), (b, c), (db, dc))
    check(lambda u: u.norm_squared(), b, db)
    check(lambda u: u.magnitude(), b, db)
    check(lambda u: u.map_using(a), b, db)
    check(lambda u, v: u.apply_matrix(v), (b, x), (db, dx), space=space)
    check(lambda u, v: u.left_contraction_with_vector(v), (b, x), (db, dx), space=space)
    check(lambda u, v: u.right_contraction_with_vector(v), (b, x), (db, dx), space=space)
    check(lambda u: u.exp(), b, db)
    exact = qc.differential(lambda u: u.cayley(), b, db)
    numeric = qc.finite_difference(lambda u: space.similitude_from_isometry_matrix(u.get_cayley_transform_rotor(), 1.0),
                                   b, db).value
    np.testing.assert_allclose(flat(exact), flat(numeric), atol=1e-7)


def test_invariant_planes(rng):
    for n in (4, 5, 6):
        for space in (EuclideanQuadraticSpace.euclidean(n), GrassmannSpace.grassmann(n)):
            c, d = rng.normal(size=(2, n, n))
            b, db = space.bivector(c - c.T), space.bivector(d - d.T)
            planes = qc.differential(lambda u: u.get_invariant_subspaces(), b, db)
            rebuilt = sum(from_multivector.to_multivector() for from_multivector in planes)
            np.testing.assert_allclose((rebuilt - from_bivector(db)).enorm(), 0.0, atol=1e-11)
    j = np.zeros((4, 4))
    j[0, 1] = j[2, 3] = 1.0
    with pytest.raises(ValueError, match="coincide"):
        b = EuclideanQuadraticSpace.euclidean(4).bivector(j - j.T)
        qc.differential(lambda u: u.get_invariant_subspaces(), b, b)


# ------------------------------------------------------------------------------------ similitudes


def test_similitudes(space, rng):
    s, t = similitude(space, rng), similitude(space, rng)
    ds, dt = similitude_rate(s, rng), similitude_rate(t, rng)
    x, dx = rng.normal(size=(2, 5))
    b, db = space.bivector(skew(rng)), space.bivector(skew(rng))
    check(lambda u, v: u.compose(v), (s, t), (ds, dt))
    check(lambda u: u.compose(t), s, ds)
    check(lambda v: s * v, t, dt)
    check(lambda u: u.get_inverse(), s, ds)
    check(lambda u: u.with_scaling_factor(3.0), s, ds)
    check(lambda u, v: u.map_similitude(v), (s, t), (ds, dt))
    check(lambda u, v: u.map_vector(v), (s, x), (ds, dx), space=space)
    check(lambda u, v: u.map_bivector(v), (s, b), (ds, db))
    for k in range(6):
        a = blade(space, rng, k)
        check(lambda u, v: u.map_subspace(v), (s, a), (ds, blade_rate(a, rng)))
    check(lambda u: u.get_logarithm_bivector(), s, ds, tol=1e-7)


def test_similitude_from_normals(space, rng):
    vs, ds = rng.normal(size=(3, 5)), rng.normal(size=(3, 5))
    exact = qc.differential(lambda *v: qc.SimilitudeTangent.from_normals(v, v[0][0]), tuple(vs), tuple(ds), space=space)
    numeric = qc.finite_difference(lambda *v: space.similitude(np.array(v).T, v[0][0]), tuple(vs), tuple(ds), step=0.002).value
    if degenerate(space):  # W is unique only up to a change that the metric ignores
        np.testing.assert_allclose(exact.similarity_matrix_rate(), numeric.similarity_matrix_rate(), atol=1e-6)
    else:
        np.testing.assert_allclose(flat(exact), flat(numeric), atol=1e-6 * np.abs(flat(numeric)).max())


def test_logarithm_inverts_exponential(space, rng):
    b, db = space.bivector(skew(rng, 0.5)), space.bivector(skew(rng))
    if not getattr(space, "is_euclidean", True) and not getattr(space, "is_positive_definite", False):
        b = b * 0.4
    r = b.exp()
    if not np.allclose(r.get_logarithm_bivector().coefficients_matrix, b.coefficients_matrix, atol=1e-8):
        pytest.skip("the bivector is outside the principal branch")
    back = qc.differential(lambda u: u.exp().get_logarithm_bivector(), b, db)
    np.testing.assert_allclose(back.coefficients_matrix, db.coefficients_matrix, atol=1e-11)


# ----------------------------------------------------------------------------------- multivectors


def lift_blade(tangent):
    """The multivector jet of a blade tangent with one direction."""
    return gc.MultivectorJet.variable(from_subspace(tangent.value), tangent.derivative().to_multivector())


def test_blade_rules_match_multivectors(space, rng):
    def same(tangent, jet, tol=1e-12):
        want = jet.derivative(1)
        got = tangent.derivative().to_multivector()
        assert (got - want).enorm() <= tol * max(1.0, want.enorm())

    if isinstance(space, GrassmannSpace) and type(space) is GrassmannSpace:
        pytest.skip("covered by the Euclidean space")
    for ka, kb in [(1, 1), (1, 2), (2, 3), (2, 2), (1, 4), (3, 4)]:
        a, b = blade(space, rng, ka), blade(space, rng, kb)
        ta, tb = (qc.tangent(x, [blade_rate(x, rng)]) for x in (a, b))
        ja, jb = lift_blade(ta), lift_blade(tb)
        if ka + kb <= 5:
            same(ta.ga_op(tb), ja.op(jb))
        same(ta.left_contraction(tb), ja.lcp(jb), 1e-11)
        same(tb.right_contraction(ta), jb.rcp(ja), 1e-11)
        same(ta.ga_inverse(), ja.inverse(), 1e-10)
        if not degenerate(space):
            same(ta.ga_dual(), ja.dual(), 1e-11)


def test_exponential_matches_multivectors(space, rng):
    if type(space) is GrassmannSpace:
        pytest.skip("covered by the Euclidean space")
    b, db = space.bivector(skew(rng)), space.bivector(skew(rng))
    x = rng.normal(size=5)
    algebra = GeometricAlgebra.from_space(space)
    exact = qc.differential(lambda u: u.exp().map_vector(x), b, db)
    v = algebra.vector(x)

    def by_versor(u):
        r = (0.5 * u).exp()
        return r * v * r.reverse()

    want = gc.differential(by_versor, from_bivector(b), from_bivector(db))
    np.testing.assert_allclose((algebra.vector(exact) - want).enorm(), 0.0, atol=1e-11 * want.enorm())


# ------------------------------------------------------------------------------ operators on fields


def test_vector_fields(space, rng):
    x = rng.normal(size=5)
    a = rng.normal(size=(5, 5))
    m = space.get_metric_matrix()
    f = lambda v: (a @ v) * v.norm_squared()  # noqa: E731
    j = a * (x @ m @ x) + np.outer(a @ x, 2 * m @ x)
    np.testing.assert_allclose(qc.jacobian(f, x, space=space), j, rtol=1e-11, atol=1e-11)
    assert qc.divergence(f, x, space=space) == pytest.approx(np.trace(j), rel=1e-11)
    if degenerate(space):
        with pytest.raises(ValueError, match="reciprocal"):
            qc.gradient(lambda v: v.norm_squared(), x, space=space)
        return
    np.testing.assert_allclose(qc.gradient(lambda v: v.norm_squared(), x, space=space), 2 * x, rtol=1e-11)
    if type(space) is GrassmannSpace:
        return
    algebra = GeometricAlgebra.from_space(space)
    columns = [algebra.vector(c) for c in a.T]

    def g(v):
        y = sum((v * algebra.vector(np.linalg.inv(m)[i])).scalar_part * columns[i] for i in range(5))
        return y * (v * v).scalar_part

    want = gc.curl(g, algebra.vector(x))
    assert (from_bivector(qc.curl(f, x, space=space)) - want).enorm() <= 1e-10 * want.enorm()
    b, c = space.bivector(skew(rng)), space.bivector(skew(rng))
    got = qc.gradient(lambda u: u.inner_product(c) * u.norm_squared(), b)
    mc = from_bivector(c)
    sign = np.sign(b.inner_product(c) * (from_bivector(b) * mc).scalar_part)
    want = gc.derivative(lambda u: (sign * (u * mc).scalar_part) * (sign * (u * u).scalar_part), from_bivector(b), grades=2)
    assert (from_bivector(got) - want).enorm() <= 1e-10 * want.enorm()


def test_gradient_of_blades_and_similitudes(space, rng):
    a, b = blade(space, rng, 3), blade(space, rng, 3)
    f = lambda x: x.inner_product(b)  # noqa: E731
    g = qc.gradient(f, a)
    r = blade_rate(a, rng)
    assert g.inner_product(r) == pytest.approx(qc.differential(f, a, r), rel=1e-11)
    s = similitude(space, rng)
    x, y = rng.normal(size=(2, 5))
    h = lambda u: u.map_vector(x).inner_product(y)  # noqa: E731
    g = qc.gradient(h, s)
    r = similitude_rate(s, rng)
    assert g.inner_product(r) == pytest.approx(qc.differential(h, s, r), rel=1e-11)


def test_principal_angles(rng):
    for name in ("euclidean", "definite", "grassmann"):
        space = SPACES[name]()
        for ka, kb in ((1, 1), (2, 2), (2, 3), (3, 2), (3, 4), (1, 4)):
            a, b = blade(space, rng, ka), blade(space, rng, kb)
            r = (blade_rate(a, rng), blade_rate(b, rng))
            check(lambda u, v: u.get_principal_angles(v), (a, b), r, tol=1e-6)


def test_second_differential(space, rng):
    x, dx = rng.normal(size=(2, 5))
    m = space.get_metric_matrix()
    r = qc.second_differential(lambda v: v.norm_squared() ** 2, x, dx, space=space)
    q, l, s = x @ m @ x, x @ m @ dx, dx @ m @ dx
    assert r.value == pytest.approx(8 * l * l + 4 * q * s, rel=1e-9)
    # On the blade A(t) = move(t) a weight e^{ρt} alone gives ρ² times the value.
    a = blade(space, rng, 2)
    c = blade(space, rng, 2)
    rate = qc.QuadraticSubspaceRate(a, 0.7)
    r = qc.second_differential(lambda u: u.inner_product(c), a, rate)
    assert r.value == pytest.approx(0.49 * a.inner_product(c), rel=1e-9)
    s = similitude(space, rng)
    rate = similitude_rate(s, rng)
    h = rate.relative_scale_rate * np.eye(5) + rate.bivector_rate @ m
    r = qc.second_differential(lambda u: u.map_vector(x), s, rate)
    want = h @ h @ s.map_vector(x)
    np.testing.assert_allclose(r.value, want, atol=1e-9 * np.abs(want).max())
    p = rng.normal(size=5)
    mixed = qc.second_differential(lambda v: v.norm_squared(), x, dx, p, space=space)
    assert mixed.value == pytest.approx(2 * dx @ m @ p, rel=1e-9)


# ---------------------------------------------------------------------------------------- errors


def test_errors(rng):
    space = EuclideanQuadraticSpace.euclidean(4)
    e = np.eye(4)
    a = space.subspace(e[:, :2])
    leave = qc.QuadraticSubspaceRate(a, 0.0, np.outer(e[2], [1.0, 0.0]) + np.outer(e[3], [0.0, 1.0]))
    with pytest.raises(ValueError, match="zero blade"):
        qc.differential(lambda x: x.ga_op(space.subspace(e[:, 1:3])), a, leave)
    with pytest.raises(ValueError, match="dimension of the join"):
        qc.differential(lambda x: x.meet(space.subspace(e[:, [0, 2]])), a, 
                        qc.QuadraticSubspaceRate(a, 0.0, np.outer(e[3], [1.0, 0.0])))
    with pytest.raises(ValueError, match="stay a blade"):
        qc.differential(lambda x: x.add_subspace(a), a, leave)
    half_turn = space.similitude(e[:, :2])
    with pytest.raises(ValueError, match="half turn"):
        qc.differential(lambda s: s.get_logarithm_bivector(), half_turn, qc.QuadraticSimilitudeRate(half_turn, 1.0))
    with pytest.raises(ValueError, match="principal angle"):
        qc.differential(lambda x: x.get_principal_angles(a)[0], a, leave)
    mink = CanonicalQuadraticSpace.minkowski(4)
    null = np.zeros(4)
    i, j = np.argmax(np.diag(mink.get_metric_matrix())), np.argmin(np.diag(mink.get_metric_matrix()))
    null[i] = null[j] = 1.0
    with pytest.raises(RuntimeError, match="null"):
        qc.differential(lambda v: mink_reflect(mink, v), null, e[0], space=mink)
    with pytest.raises(ValueError, match="space"):
        qc.differential(lambda v: v, null, e[0])
    with pytest.raises(ValueError, match="different blade"):
        qc.differential(lambda x: x, space.scalar(2.0), leave)


def mink_reflect(space, v):
    return qc.SimilitudeTangent.from_normals([v])


def test_null_blades_in_pga(rng):
    space = CanonicalQuadraticSpace.galilean(4)
    k = int(np.argmin(np.abs(np.diag(space.get_metric_matrix()))))
    x = rng.normal(size=(4, 1))
    null = np.eye(4)[:, [k]]
    plane = space.subspace(np.hstack([null, x]))
    y = rng.normal(size=4)
    # A curve of planes that all contain the null direction.
    curve = lambda v: qc.SubspaceTangent.from_vectors([null[:, 0], v]).project_vector(y)  # noqa: E731
    dx = rng.normal(size=4)
    exact = qc.differential(curve, x[:, 0], dx, space=space)
    numeric = qc.finite_difference(lambda v: space.subspace(np.column_stack([null, v])).project_vector(y), x[:, 0], dx)
    np.testing.assert_allclose(exact, numeric.value, atol=1e-8)
    away = qc.QuadraticSubspaceRate(plane, 0.0, rng.normal(size=(4, 2)))
    with pytest.raises(ValueError, match="null blade"):
        qc.differential(lambda p: p.project_vector(y), plane, away)


@pytest.mark.parametrize("n", [32, 256])
def test_large_dimensions(n):
    rng = np.random.default_rng(3)
    space = EuclideanQuadraticSpace.euclidean(n)
    c, d = rng.normal(size=(2, n, n)) / math.sqrt(n)
    b, db = space.bivector(c - c.T), space.bivector(d - d.T)
    back = qc.differential(lambda u: (0.5 * u).exp().get_logarithm_bivector(), b, db)
    np.testing.assert_allclose(back.coefficients_matrix, 0.5 * db.coefficients_matrix, atol=1e-11)
    a = space.subspace(rng.normal(size=(n, n // 4)))
    x = rng.normal(size=n)
    r = qc.QuadraticSubspaceRate(a, 0.0, rng.normal(size=(n, n // 4)))
    q, m = a.basis_matrix, r.basis_rate
    want = m @ (q.T @ x) + q @ (m.T @ x)
    np.testing.assert_allclose(qc.differential(lambda u: u.project_vector(x), a, r), want, atol=1e-11)


def test_operators_with_constants_on_the_left(space, rng):
    """A library object to the left of a tangent, and constant()."""
    a, b = blade(space, rng, 1), blade(space, rng, 2)
    rb = blade_rate(b, rng)
    check(lambda x: a ^ x, b, rb)
    r1 = blade_rate(a, rng)
    check(lambda x: a.times(2.0) + x, a, r1)
    check(lambda x: a.times(3.0) - x, a, r1)
    s, t = similitude(space, rng), similitude(space, rng)
    check(lambda x: s / x, t, similitude_rate(t, rng))
    u, v = space.bivector(skew(rng)), space.bivector(skew(rng))
    check(lambda x: u - x, v, u)
    check(lambda x: u + x, v, u)
    exact = qc.differential(lambda x: qc.constant(b, x).reflect_subspace(x), a, r1)
    want = qc.differential(lambda x: x.reflect_in_subspace(b), a, r1)
    np.testing.assert_allclose(flat(exact), flat(want))


def test_rate_objects(space, rng):
    for x, r in ((blade(space, rng, 2), blade_rate), (similitude(space, rng), similitude_rate)):
        p, q = r(x, rng), r(x, rng)
        total = 2.0 * p - q / 4.0 + (-p)
        np.testing.assert_allclose(total.coordinates(), p.coordinates() - 0.25 * q.coordinates(), atol=1e-14)
        assert p.inner_product(q) == pytest.approx(p.coordinates() @ q.coordinates(), rel=1e-12)
        assert p.norm() == pytest.approx(np.linalg.norm(p.coordinates()), rel=1e-12)
        back = type(p).from_coordinates(x, p.coordinates())
        np.testing.assert_allclose(flat(back), flat(p), atol=1e-14)
        assert p.coordinates().size == qc.rate_dimension(x)
        with pytest.raises(ValueError):
            p + r(blade(space, rng, 2) if isinstance(p, qc.QuadraticSubspaceRate) else similitude(space, rng), rng)
