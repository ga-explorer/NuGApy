"""Complex numbers are an error everywhere. They used to lose their imaginary part with only a warning."""

import numpy as np
import pytest

from nuga.algebra.algebra import GeometricAlgebra
from nuga.algebra.form import QuadraticForm
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.grassmann import GrassmannSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace

Z = np.array([1.0, 2.0, 3.0]) + 1e-20j
M = np.eye(3) + 1e-20j


@pytest.mark.parametrize("make", [
    lambda s: s.vector(Z),
    lambda s: s.subspace(M[:, :2]),
    lambda s: s.subspace([Z, Z.real[::-1] + 0j]),
    lambda s: s.bivector(np.array([[0, 1j, 0], [-1j, 0, 0], [0, 0, 0]])),
    lambda s: s.similitude(M[:, :2]),
    lambda s: s.inner_product(Z, Z),
    lambda s: s.subspace(np.eye(3)[:, :2]).map_using(M),
    lambda s: s.subspace(np.eye(3)[:, :2]).project_vector(Z),
    lambda s: s.similitude(np.eye(3)[:, :2]).map_vector(Z),
])
@pytest.mark.parametrize("space", [EuclideanQuadraticSpace.euclidean(3), GrassmannSpace.grassmann(3),
                                   CanonicalQuadraticSpace.minkowski(3)])
def test_quadratic_spaces(space, make):
    with pytest.raises(TypeError, match="complex"):
        make(space)


@pytest.mark.parametrize("make", [
    lambda a: a.vector(Z),
    lambda a: a.multivector(np.ones(8) + 0j),
    lambda a: a.multivector({1: np.complex128(1 + 1j)}),
    lambda a: a.multivector({1: 1 + 1j}),
    lambda a: a.bivector(np.array([[0, 1j, 0], [-1j, 0, 0], [0, 0, 0]])),
    lambda a: a.vectors(M),
])
def test_multivectors(make):
    with pytest.raises(TypeError, match="complex"):
        make(GeometricAlgebra.euclidean(3))


def test_metrics():
    for make in (lambda: SylvesterQuadraticSpace.sylvester(M), lambda: SylvesterQuadraticSpace.diagonal(Z),
                 lambda: CanonicalQuadraticSpace.canonical(np.ones(3) + 0j), lambda: QuadraticForm(M)):
        with pytest.raises(TypeError, match="complex"):
            make()
