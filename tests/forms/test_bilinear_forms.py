"""Bilinear forms in regular and degenerate metrics."""

import numpy as np
import pytest
import scipy.linalg as sla

from nuga.forms import BilinearForm
from nuga.geometry import PGaGeometricSpace
from nuga.outermorphisms import Outermorphism

from ..outermorphisms.test_outermorphisms import REGULAR, SPACES, C, E, S, blade, near


@pytest.fixture
def r():
    return np.random.default_rng(3)


def definite(n, r):
    a = r.normal(size=(n, n))
    return a @ a.T + 0.1 * np.eye(n)


@pytest.mark.parametrize("name", SPACES)
def test_values(name, r):
    space = SPACES[name](4)
    a, b = (BilinearForm.from_matrix(space, r.normal(size=(4, 4))) for _ in range(2))
    x, y = r.normal(size=4), r.normal(size=4)
    assert a(x, y) == pytest.approx(x @ a.matrix @ y)
    assert a.transpose()(x, y) == pytest.approx(a(y, x))
    assert a.symmetric_part()(x, y) + a.skew_part()(x, y) == pytest.approx(a(x, y))
    assert a.quadratic(x) == pytest.approx(a.symmetric_part()(x, x))
    assert (2.0 * a - b / 4.0 + -a)(x, y) == pytest.approx(a(x, y) - 0.25 * b(x, y))
    near(a.evaluate_many(np.eye(4)[:, :2], np.eye(4)), a.matrix[:2])
    near(BilinearForm.from_metric(space).matrix, space.metric_matrix)
    assert a.symmetric_part().is_symmetric() and a.skew_part().is_skew() and not a.is_symmetric()


@pytest.mark.parametrize("name", SPACES)
def test_blades(name, r):
    space = SPACES[name](4)
    metric, form = BilinearForm.from_metric(space), BilinearForm.from_matrix(space, r.normal(size=(4, 4)))
    for k in range(5):
        x, y = blade(space, k, r), blade(space, k, r)
        # The metric gives the scalar product with the reverse of one blade.
        sign = -1.0 if k % 4 >= 2 else 1.0
        assert metric.evaluate_blades(x, y) == pytest.approx(sign * x.inner_product(y), abs=1e-9)
        assert form.evaluate_blades(x, 2.0 * y) == pytest.approx(2.0 * form.evaluate_blades(x, y))
        assert form.compound_matrix(k).shape[0] == [1, 4, 6, 4, 1][k]
    assert form.evaluate_blades(blade(space, 1, r), blade(space, 2, r)) == 0.0
    u, v = np.eye(4)[:, :2], np.eye(4)[:, 1:3]
    assert form.evaluate_blades(space.subspace(u), space.subspace(v)) == pytest.approx(form.compound_matrix(2)[0, 2])


@pytest.mark.parametrize("name", SPACES)
def test_pull_back(name, r):
    space, small = SPACES[name](4), E.euclidean(3)
    form = BilinearForm.from_matrix(space, r.normal(size=(4, 4)))
    f = Outermorphism.from_matrix(small, r.normal(size=(4, 3)), space)
    g = Outermorphism.from_matrix(small, r.normal(size=(3, 3)))
    x, y = r.normal(size=3), r.normal(size=3)
    assert form.pull_back(f)(x, y) == pytest.approx(form(f(x), f(y)))
    near(form.pull_back(f @ g).matrix, form.pull_back(f).pull_back(g).matrix)
    a, b = blade(small, 2, r), blade(small, 2, r)
    assert form.pull_back(f).evaluate_blades(a, b) == pytest.approx(form.evaluate_blades(f(a), f(b)))
    with pytest.raises(ValueError):
        form.pull_back(g)


@pytest.mark.parametrize("name", REGULAR)
def test_operators_and_bivectors(name, r):
    space = SPACES[name](4)
    form = BilinearForm.from_matrix(space, r.normal(size=(4, 4)))
    f, x, y = form.to_operator(), r.normal(size=4), r.normal(size=4)
    assert space.inner_product(x, f(y)) == pytest.approx(form(x, y))
    near(BilinearForm.from_operator(f).matrix, form.matrix)
    near(BilinearForm.from_bivector(form.to_bivector()).matrix, form.skew_part().matrix)
    assert form.symmetric_part().to_operator().is_self_adjoint() and form.skew_part().to_operator().is_skew_adjoint()


def test_a_bivector_of_a_degenerate_metric_has_a_form(r):
    space, c = C.from_signature(3, 0, 1), r.normal(size=(4, 4))
    form = BilinearForm.from_bivector(space.bivector_from_coefficients_matrix(c - c.T))
    assert form.is_skew()
    with pytest.raises(ValueError, match="degenerate"):
        form.to_operator()


@pytest.mark.parametrize("scale", [1.0, 1e6])
def test_rank_and_signature(scale, r):
    space, units = E.euclidean(5), np.diag([1.0, scale, 1.0 / scale, 1.0, scale])
    p = r.normal(size=(5, 5))
    s = BilinearForm.from_matrix(space, units @ p @ np.diag([2.0, 1.0, -3.0, 0.0, 0.0]) @ p.T @ units)
    assert s.signature == (2, 1, 2) and s.rank == 3 and s.is_degenerate and s.is_indefinite()
    n = s.radical()
    assert n.subspace_dimensions == 2 and n.weight == pytest.approx(1.0)
    image = units @ s.matrix @ n.basis_matrix
    assert np.linalg.norm(image) < 1e-8 * np.linalg.norm(units @ s.matrix)
    k = BilinearForm.from_matrix(space, r.normal(size=(5, 5))).skew_part()
    assert k.rank == 4 and k.radical().subspace_dimensions == 1
    d = BilinearForm.from_matrix(space, units @ definite(5, r) @ units)
    assert d.is_positive_definite() and d.is_positive_semidefinite() and not d.is_degenerate and d.radical().subspace_dimensions == 0
    assert not (-d).is_positive_semidefinite()
    assert BilinearForm.from_matrix(space, np.zeros((5, 5))).signature == (0, 0, 5)


def test_the_two_radicals_of_a_general_form():
    form = BilinearForm.from_matrix(E.euclidean(2), [[0.0, 1.0], [0.0, 0.0]])
    near(np.abs(form.radical().basis_matrix[:, 0]), [1.0, 0.0])
    near(np.abs(form.transpose().radical().basis_matrix[:, 0]), [0.0, 1.0])


@pytest.mark.parametrize("name", SPACES)
def test_orthogonal_complement(name, r):
    space = SPACES[name](4)
    form, x = BilinearForm.from_matrix(space, r.normal(size=(4, 4))), blade(space, 2, r)
    y = form.orthogonal_complement(x)
    assert y.subspace_dimensions == 2
    assert np.max(np.abs(form.evaluate_many(x.basis_matrix, y.basis_matrix))) < 1e-12


def test_to_quadratic_space(r):
    matrix = r.normal(size=(4, 4))
    form = BilinearForm.from_matrix(E.euclidean(4), matrix)
    space, x, y = form.to_quadratic_space(), r.normal(size=4), r.normal(size=4)
    assert space.inner_product(x, y) == pytest.approx(form.symmetric_part()(x, y))
    assert space.signature == form.signature


def test_principal_axes_in_a_metric(r):
    space = S.sylvester(definite(4, r))
    form = BilinearForm.from_matrix(space, r.normal(size=(4, 4))).symmetric_part()
    axes = form.principal_axes()
    near(space.metric_matrix @ axes.vectors * axes.values, form.matrix @ axes.vectors)
    near(axes.vectors.T @ space.metric_matrix @ axes.vectors, np.eye(4))
    near(axes.values, np.sort(np.linalg.eigvals(form.to_operator().matrix).real))
    near(axes.to_form().matrix, form.matrix)
    near(axes.subspace(1, 2).inner_product(axes.subspace(1, 2)), -1.0)
    with pytest.raises(ValueError, match="symmetric"):
        BilinearForm.from_matrix(space, r.normal(size=(4, 4))).principal_axes()
    with pytest.raises(ValueError, match="positive definite"):
        BilinearForm.from_metric(C.minkowski(3)).principal_axes()


@pytest.mark.parametrize("scale", [1.0, 1e5])
def test_vibration_modes(scale, r):
    units = np.diag([1.0, scale, 1.0, 1.0 / scale])
    k, m = (units @ definite(4, r) @ units for _ in range(2))
    space = C.minkowski(4)  # The metric plays no role with two forms.
    axes = BilinearForm.from_matrix(space, k).principal_axes(BilinearForm.from_matrix(space, m))
    near(axes.values, sla.eigh(k, m, eigvals_only=True))
    near(axes.vectors.T @ m @ axes.vectors, np.eye(4))
    near(axes.vectors.T @ k @ axes.vectors, np.diag(axes.values))
    with pytest.raises(ValueError, match="positive definite"):
        BilinearForm.from_matrix(space, k).principal_axes(BilinearForm.from_matrix(space, -m))


def test_nearest_positive(r):
    space = S.sylvester(definite(4, r))
    form = BilinearForm.from_matrix(space, r.normal(size=(4, 4)))
    root = np.linalg.inv(np.linalg.cholesky(space.metric_matrix))

    def distance(b):
        return np.linalg.norm(root @ (b.matrix - form.matrix) @ root.T)

    near_form = form.nearest_positive()
    assert near_form.is_positive_semidefinite()
    for _ in range(200):
        a = r.normal(size=(4, 4)) * r.uniform(0.0, 0.3)
        other = BilinearForm.from_matrix(space, near_form.matrix + a + a.T).nearest_positive()
        assert distance(other) >= distance(near_form) - 1e-12
    limited = form.nearest_positive(0.5)
    assert np.min(limited.principal_axes().values) == pytest.approx(0.5)
    positive = BilinearForm.from_matrix(space, definite(4, r))
    near(positive.nearest_positive().matrix, positive.matrix)


def test_conics_of_projective_geometry(r):
    """A conic is a symmetric form on homogeneous points, so the inverse of a homography pulls it back to its image."""
    p = PGaGeometricSpace.create(2)
    space = E.euclidean(3)
    circle = BilinearForm.from_matrix(space, np.diag([1.0, 1.0, -4.0]))
    h = p.homography([[1.0, 0.2, 0.3], [0.1, 0.9, -0.2], [0.05, 0.02, 1.0]])
    image = circle.pull_back(Outermorphism.from_matrix(space, h.matrix).inverse())
    for t in np.linspace(0.0, 6.0, 7):
        x = h.map_points([[2.0 * np.cos(t), 2.0 * np.sin(t)]])[0]
        assert image.quadratic([*x, 1.0]) == pytest.approx(0.0, abs=1e-12)
    # The pole of a line is the complement of the line in the form.
    line = space.subspace(np.column_stack([[3.0, 0.0, 1.0], [3.0, 1.0, 1.0]]))
    pole = circle.orthogonal_complement(line).basis_matrix[:, 0]
    near(pole / pole[2], [4.0 / 3.0, 0.0, 1.0])
