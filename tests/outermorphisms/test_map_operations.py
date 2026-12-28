"""Equations, means, distances, observers and time-dependent flows of outermorphisms."""

import math

import mpmath
import numpy as np
import pytest
import scipy.integrate

from nuga.outermorphisms import OuterDerivation, Outermorphism

from .test_functions import definite, derivation
from .test_outermorphisms import SPACES, C, E, W, blade, near


@pytest.fixture
def r():
    return np.random.default_rng(23)


# --------------------------------------------------------------------------------------------------- linear equations


@pytest.mark.parametrize("condition", [1e2, 1e8])
def test_solve_is_accurate(condition, r):
    f = Outermorphism.random_with_singular_values(r, E.euclidean(5), np.geomspace(1.0, 1.0 / condition, 5))
    units = np.ldexp(1.0, [4, 0, -4, 2, 0])
    f = Outermorphism.from_matrix(f.space, units[:, None] * f.matrix)
    y = units * r.normal(size=5)
    with mpmath.workdps(50):
        exact = np.array([float(v) for v in mpmath.lu_solve(mpmath.matrix(f.matrix.tolist()), mpmath.matrix(y.tolist()))])
    x = f.solve(y)
    assert np.linalg.norm(x - exact) <= 20 * 2.3e-16 * condition * np.linalg.norm(exact)
    # The residual is small for every condition number.
    assert np.all(np.abs(f(x) - y) <= 50 * 2.3e-16 * (np.abs(f.matrix) @ np.abs(x)))
    near(f.solve_many(np.column_stack([y, 2.0 * y]))[:, 1], 2.0 * x)


def test_solve_uses_a_known_inverse_and_checks_the_map():
    space = E.euclidean(3)
    near(Outermorphism.scaling(space, 4.0).solve([1.0, 2.0, 3.0]), [0.25, 0.5, 0.75])
    with pytest.raises(ValueError, match="not invertible"):
        Outermorphism.from_matrix(space, np.diag([1.0, 1.0, 0.0])).solve([1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        Outermorphism.identity(space).solve([1.0, 2.0])


@pytest.mark.parametrize("m,n,rank", [(6, 3, 3), (3, 6, 3), (5, 5, 3)])
def test_least_squares_uses_both_metrics(m, n, rank, r):
    x, y = definite(n, r), definite(m, r)
    f = Outermorphism.from_matrix(x, r.normal(size=(m, rank)) @ r.normal(size=(rank, n)), y)
    b = r.normal(size=m)
    v = f.solve_least_squares(b)
    near(v, f.pseudoinverse()(b))
    # The error is orthogonal to all images, and the solution to the kernel.
    assert np.max(np.abs(f.matrix.T @ y.metric_matrix @ (f(v) - b))) < 1e-11
    if f.rank < n:
        assert np.max(np.abs(f.kernel().basis_matrix.T @ x.metric_matrix @ v)) < 1e-11
    near(f.solve_least_squares(np.column_stack([b, -b]))[:, 1], -v)


# --------------------------------------------------------------------------------------------- gains, distances, parts


def test_gains_of_each_grade(r):
    x, y = definite(4, r), definite(6, r)
    f = Outermorphism.random_with_singular_values(r, x, [5.0, 3.0, 2.0, 0.5], y)
    d = f.singular_value_decomposition()
    near(d.singular_values, [5.0, 3.0, 2.0, 0.5])
    assert [d.smallest_gain(k) for k in range(5)] == pytest.approx([1.0, 0.5, 1.0, 3.0, 15.0])
    assert [f.condition_number(k) for k in range(5)] == pytest.approx([1.0, 10.0, 15.0, 10.0, 1.0])
    assert min(f.volume_factor(blade(x, 2, r)) for _ in range(200)) >= 1.0
    g = Outermorphism.from_matrix(y, f.adjoint().matrix, x)
    assert g.singular_value_decomposition().smallest_gain() == 0.0 and g.condition_number(2) == math.inf
    with pytest.raises(ValueError):
        f.condition_number(5)
    with pytest.raises(ValueError):
        Outermorphism.random_with_singular_values(r, x, [1.0, 2.0], y)


def test_distance_to_isometry(r):
    x = definite(4, r)
    f = Outermorphism.random_with_singular_values(r, x, [4.0, 2.0, 1.0, 0.25])
    expected = math.log(2.0) * 3.0
    assert f.distance_to_isometry() == pytest.approx(expected)
    assert f.inverse().distance_to_isometry() == pytest.approx(expected)
    rotation = Outermorphism.random_with_singular_values(r, x, np.ones(4))
    assert rotation.is_isometry() and rotation.distance_to_isometry() < 1e-12
    assert (rotation @ f @ rotation).distance_to_isometry() == pytest.approx(expected)
    assert Outermorphism.from_matrix(x, np.diag([1.0, 1.0, 1.0, 0.0])).distance_to_isometry() == math.inf


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_volume_preserving_part(sign, r):
    f = derivation(SPACES["witt"](4), r).exp() @ Outermorphism.from_matrix(SPACES["witt"](4), np.diag([sign, 2.0, 1.0, 1.0]))
    g = f.volume_preserving_part()
    assert g.determinant() == pytest.approx(sign)
    near(g.matrix * abs(f.determinant()) ** 0.25, f.matrix)
    with pytest.raises(ValueError, match="singular"):
        Outermorphism.from_matrix(E.euclidean(2), [[1.0, 0.0], [0.0, 0.0]]).volume_preserving_part()


def test_order(r):
    space = E.euclidean(4)
    shift = Outermorphism.from_matrix(space, np.roll(np.eye(4), 1, 0))
    assert shift.get_order() == 4 and shift.power(2).get_order() == 2 and Outermorphism.identity(space).get_order() == 1
    assert shift.conjugate_by(Outermorphism.from_matrix(space, r.normal(size=(4, 4)))).get_order() == 4
    turn = OuterDerivation(space, np.kron(np.diag([1.0, 2.0]), [[0.0, -1.0], [1.0, 0.0]]))
    assert turn.exp(2.0 * math.pi / 7.0).get_order() == 7 and turn.exp(1.0).get_order() is None
    assert turn.exp(2.0 * math.pi / 7.0).get_order(6) is None
    # The only eigenvalue of a shear is 1.
    assert not Outermorphism.from_matrix(E.euclidean(2), [[1.0, 1.0], [0.0, 1.0]]).is_finite_order()
    assert not Outermorphism.scaling(space, 1.0 + 1e-6).is_finite_order()


def test_conjugation(r):
    x, y = SPACES["indefinite"](4), SPACES["witt"](4)
    f, g = derivation(x, r).exp(), Outermorphism.from_matrix(x, r.normal(size=(4, 4)), y)
    h, v = f.conjugate_by(g), r.normal(size=4)
    assert h.space is y
    near(h(g(v)), g(f(v)))
    near(h.inverse().matrix @ h.matrix, np.eye(4))
    assert h.trace() == pytest.approx(f.trace())


# --------------------------------------------------------------------------------------------------------------- means


@pytest.mark.parametrize("name", SPACES)
@pytest.mark.parametrize("are_similitudes", [False, True])
def test_mean(name, are_similitudes, r):
    space, w = SPACES[name](4), [1.0, 2.0, 0.5, 1.5]

    def make(size):
        if not are_similitudes:
            return derivation(space, r, size).exp()
        c = size * r.normal(size=(4, 4))
        turn = OuterDerivation.from_bivector(space.bivector_from_coefficients_matrix(c - c.T)).exp()
        return Outermorphism.scaling(space, r.uniform(0.7, 1.5)) @ turn

    maps, change = [make(0.15) for _ in w], make(0.4)
    m = Outermorphism.mean(maps, w)
    assert np.linalg.norm(sum(k * (m.inverse() @ f).log().matrix for k, f in zip(w, maps))) < 1e-10
    assert m.is_similitude() == are_similitudes
    near(Outermorphism.mean(maps[::-1], w[::-1]).matrix, m.matrix)
    near(Outermorphism.mean([change @ f for f in maps], w).matrix, (change @ m).matrix)
    near(Outermorphism.mean([f @ change for f in maps], w).matrix, (m @ change).matrix)
    near(Outermorphism.mean([f.inverse() for f in maps], w).matrix, m.inverse().matrix)


def test_mean_of_simple_maps(r):
    space = E.euclidean(2)
    turns = [OuterDerivation(space, [[0.0, -a], [a, 0.0]]).exp() for a in (0.1, 0.5, 0.9)]
    near(Outermorphism.mean(turns).matrix, turns[1].matrix)
    near(Outermorphism.mean([Outermorphism.from_matrix(space, np.diag(d)) for d in ([1.0, 4.0], [4.0, 9.0])]).matrix, np.diag([2.0, 6.0]))
    near(Outermorphism.mean([Outermorphism.scaling(space, k) for k in (1.0, 8.0)], [2.0, 1.0]).matrix, 2.0 * np.eye(2))
    f = Outermorphism.from_matrix(definite(3, r), r.normal(size=(3, 3)), definite(3, r))
    near(Outermorphism.mean([f]).matrix, f.matrix)
    near(Outermorphism.mean([f, Outermorphism.from_matrix(f.input_space, 4.0 * f.matrix, f.output_space)]).matrix, 2.0 * f.matrix)
    with pytest.raises(ValueError):
        Outermorphism.mean([Outermorphism.identity(space), Outermorphism.from_matrix(space, np.diag([1.0, -1.0]))])
    with pytest.raises(ValueError):
        Outermorphism.mean(turns, [1.0, 1.0])
    with pytest.raises(ValueError):
        Outermorphism.mean([])


# ----------------------------------------------------------------------------------------------------------- observers


@pytest.mark.parametrize("time_sign", [1.0, -1.0])
def test_boost_and_rotation(time_sign, r):
    space = C.from_signature(3, 1, 0) if time_sign < 0 else C.from_signature(1, 3, 0)
    time = 3 if time_sign < 0 else 0
    f = OuterDerivation.from_bivector(derivation(space, r).skew_bivector()).exp()
    for observer in (np.eye(4)[time], 2.0 * np.eye(4)[time] + 0.3 * r.normal(size=4)):
        p = f.boost_and_rotation(observer)
        u = p.observer
        near((p.boost @ p.rotation).matrix, f.matrix)
        near(p.rotation(u), u)
        near(p.boost(u), f(u))
        near(OuterDerivation.from_bivector(p.bivector).exp().matrix, p.boost.matrix)
        assert p.boost.is_rotation() and p.rotation.is_isometry()
        assert space.inner_product(u, f(u)) == pytest.approx(time_sign * math.cosh(p.rapidity))
        assert abs(space.inner_product(p.velocity, u)) < 1e-12
        assert -time_sign * space.inner_product(p.velocity, p.velocity) == pytest.approx(math.tanh(p.rapidity) ** 2)
        # Vectors orthogonal to the plane of the boost do not change.
        across = np.linalg.svd(np.stack([u, p.velocity]) @ space.metric_matrix)[2][2:]
        near(p.boost.map_column_vectors(across.T), across.T)


def test_a_known_boost():
    space = C.from_signature(3, 1, 0)
    c, s = math.cosh(0.8), math.sinh(0.8)
    boost = np.eye(4)
    boost[np.ix_([0, 3], [0, 3])] = [[c, s], [s, c]]
    turn = np.eye(4)
    turn[:2, :2] = [[0.6, -0.8], [0.8, 0.6]]
    p = Outermorphism.from_matrix(space, boost @ turn).boost_and_rotation([0.0, 0.0, 0.0, 3.0])
    assert p.rapidity == pytest.approx(0.8)
    near(p.velocity, [math.tanh(0.8), 0.0, 0.0, 0.0])
    near(p.rotation.matrix, turn)
    small = np.eye(4)
    small[np.ix_([0, 3], [0, 3])] = [[1.0, 1e-9], [1e-9, 1.0]]
    assert Outermorphism.from_matrix(space, small).boost_and_rotation([0.0, 0.0, 0.0, 1.0]).rapidity == pytest.approx(1e-9)
    identity = Outermorphism.identity(space)
    with pytest.raises(ValueError, match="timelike"):
        identity.boost_and_rotation([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="time direction"):
        Outermorphism.scaling(space, -1.0).boost_and_rotation([0.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="isometry"):
        Outermorphism.scaling(space, 2.0).boost_and_rotation([0.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="timelike"):
        Outermorphism.identity(E.euclidean(3)).boost_and_rotation([0.0, 0.0, 1.0])


# ------------------------------------------------------------------------------------------------ time-dependent flows


@pytest.mark.parametrize("name", ["euclidean", "degenerate", "witt"])
def test_magnus_expansion(name, r):
    space = SPACES[name](3)
    a, b, c = (r.normal(size=(3, 3)) for _ in range(3))

    def generator(t):
        return a * math.sin(2.0 * t) + b * math.cos(t) + c * t * t

    flow = scipy.integrate.solve_ivp(lambda t, x: (generator(t) @ x.reshape(3, 3)).ravel(), (0.0, 1.0), np.eye(3).ravel(),
                                     method="DOP853", rtol=1e-13, atol=1e-13).y[:, -1].reshape(3, 3)

    def errors(f):
        return np.array([np.linalg.norm(f(k).matrix - flow) for k in (16, 32, 64)])

    def by_samples(k):
        t = np.linspace(0.0, 1.0, k + 1)
        return OuterDerivation.magnus_exp_of_samples(t, [OuterDerivation(space, generator(s)) for s in t])

    e = errors(lambda k: OuterDerivation.magnus_exp(lambda t: OuterDerivation(space, generator(t)), 0.0, 1.0, k))
    assert e[-1] < 1e-5 and np.all(e[:-1] / e[1:] > 13.0)
    e = errors(by_samples)
    assert e[-1] < 1e-4 and np.all(e[:-1] / e[1:] > 10.0)
    f = by_samples(16)
    near(f.inverse().matrix @ f.matrix, np.eye(3))


def test_magnus_expansion_keeps_the_kind_of_the_flow(r):
    space = W.witt(3, 1)
    a, b = (OuterDerivation.from_bivector(derivation(space, r).skew_bivector()) for _ in range(2))
    f = OuterDerivation.magnus_exp(lambda t: a + math.sin(9.0 * t) * b, 0.0, 2.0, 3)
    assert f.is_rotation()
    near(OuterDerivation.magnus_exp(lambda t: a, 1.0, 3.0).matrix, a.exp(2.0).matrix)
    near(OuterDerivation.magnus_exp_of_samples([0.0, 0.5], [a, a]).matrix, a.exp(0.5).matrix)
    with pytest.raises(ValueError):
        OuterDerivation.magnus_exp(lambda t: a, 0.0, 1.0, 0)
    with pytest.raises(ValueError):
        OuterDerivation.magnus_exp_of_samples([0.0, 0.0], [a, b])
