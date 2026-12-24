"""Number and accuracy of the reflections of a similitude that is built from an isometry matrix.

The smallest number is ``rank(A - I)`` for a non-degenerate metric (Scherk's theorem), two more if the span of the
normals is totally isotropic, and one more for each dimension of ``im(A - I)`` in the radical. The C# test class
``ReflectionCountTests`` checks the same cases.
"""

import math

import numpy as np
import pytest

from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.grassmann import GrassmannSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace

EPSILON = np.finfo(float).eps
SIGNATURES = [(3, 0, 0), (0, 4, 0), (6, 0, 0), (1, 1, 0), (2, 1, 0), (4, 1, 0), (2, 2, 0), (3, 3, 0), (5, 2, 0)]
DEGENERATE_SIGNATURES = [(2, 0, 1), (3, 0, 1), (1, 1, 1), (2, 1, 1), (2, 0, 2), (3, 1, 2)]


def random_reflection_product(rng, metric, count):
    n = len(metric)
    product = np.eye(n)
    while count > 0:
        normal = rng.standard_normal(n)
        covector = metric @ normal
        if abs(covector @ normal) < 0.25 * np.linalg.norm(normal) * np.linalg.norm(covector):
            continue
        product = product @ (np.eye(n) - 2 * np.outer(normal, covector) / (covector @ normal))
        count -= 1
    return product


def check(space, isometry, count, limit=200.0):
    """The similitude has ``count`` reflections and reproduces the matrix up to its condition number."""
    similitude = space.similitude_from_isometry_matrix(isometry, 1.0)
    norm = max(1.0, np.linalg.norm(isometry, 2))
    assert similitude.count == count
    assert np.linalg.norm(similitude.get_isometry_matrix() - isometry) <= limit * EPSILON * len(isometry) * norm**2


@pytest.mark.parametrize("signature", SIGNATURES)
def test_products_of_reflections_are_recovered_with_the_same_count(signature):
    rng = np.random.default_rng(11)
    space = CanonicalQuadraticSpace.from_signature(*signature)
    n = space.dimensions
    for count in range(n + 1):
        for _ in range(5):
            check(space, random_reflection_product(rng, space.metric_matrix, count), count)
    # More than n reflections are reduced to at most n, with the same parity.
    for count in (n + 1, n + 4):
        isometry = random_reflection_product(rng, space.metric_matrix, count)
        check(space, isometry, n if (count - n) % 2 == 0 else n - 1, 2000.0)


@pytest.mark.parametrize("signature", DEGENERATE_SIGNATURES)
def test_degenerate_metrics_need_at_most_n_reflections(signature):
    rng = np.random.default_rng(12)
    space = CanonicalQuadraticSpace.from_signature(*signature)
    n = space.dimensions
    for count in range(n + 3):
        for _ in range(5):
            isometry = random_reflection_product(rng, space.metric_matrix, count)
            similitude = space.similitude_from_isometry_matrix(isometry, 1.0)
            assert similitude.count <= min(n, count)
            assert (similitude.count - count) % 2 == 0
            check(space, isometry, similitude.count, 2000.0)


def test_every_space_class_gives_the_smallest_count():
    rng = np.random.default_rng(13)
    frame = rng.standard_normal((5, 5)) + 3 * np.eye(5)
    spaces = [
        GrassmannSpace.grassmann(5),
        EuclideanQuadraticSpace.euclidean(5),
        CanonicalQuadraticSpace.from_signature(3, 2),
        WittQuadraticSpace.witt(3, 2),
        WittQuadraticSpace.witt(4, 1),
        SylvesterQuadraticSpace.sylvester(frame.T @ np.diag([1.0, 1.0, 1.0, -1.0, -1.0]) @ frame),
    ]
    for space in spaces:
        metric = np.eye(5) if isinstance(space, GrassmannSpace) else space.metric_matrix
        for count in range(6):
            check(space, random_reflection_product(rng, metric, count), count, 2000.0)


def test_motors_of_projective_geometric_algebra():
    space = CanonicalQuadraticSpace.from_signature(3, 0, 1)
    translation = np.eye(4)
    translation[3, :3] = 0.5, -2.0, 1.0
    check(space, translation, 2)
    for angle in (1.0, 1e-4, 1e-8, 1e-12):
        cosine, sine = math.cos(angle), math.sin(angle)
        rotation = np.eye(4)
        rotation[:2, :2] = [[cosine, -sine], [sine, cosine]]
        # A translation in the plane of the rotation only moves the axis. A translation along the axis gives a screw.
        turn = rotation.copy()
        turn[3, :2] = 0.3, -1.0
        check(space, turn, 2)
        screw = turn.copy()
        screw[3, 2] = 2.0
        check(space, screw, 4)


@pytest.mark.parametrize("rapidity", [1e-8, 1.0, 10.0])
def test_boosts_keep_their_accuracy(rapidity):
    rng = np.random.default_rng(14)
    space = CanonicalQuadraticSpace.from_signature(4, 1)
    boost = np.eye(5)
    boost[0, 0] = boost[4, 4] = math.cosh(rapidity)
    boost[0, 4] = boost[4, 0] = math.sinh(rapidity)
    check(space, boost, 2)
    for _ in range(10):
        rotation = np.eye(5)
        rotation[:4, :4] = np.linalg.qr(rng.standard_normal((4, 4)))[0]
        isometry = boost @ rotation
        similitude = space.similitude_from_isometry_matrix(isometry, 1.0)
        assert similitude.count <= 5
        check(space, isometry, similitude.count)


def test_two_more_reflections_for_an_isotropic_image():
    # exp(u ∧ v) with orthogonal null vectors u and v: rank(A - I) = 2, but every vector of the image is null.
    space = CanonicalQuadraticSpace.from_signature(2, 2)
    u, v = np.array([1.0, 0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0, 1.0])
    generator = (np.outer(u, v) - np.outer(v, u)) @ space.metric_matrix
    check(space, np.eye(4) + 0.7 * generator, 4)


def test_null_translation_in_three_dimensions_needs_four_reflections():
    # The only isometries that need more than n reflections.
    space = CanonicalQuadraticSpace.from_signature(1, 1, 1)
    translation = np.eye(3)
    translation[2, :2] = 1.0, 1.0
    check(space, translation, 4)


@pytest.mark.parametrize("n", [30, 100])
def test_large_orthogonal_matrices(n):
    rng = np.random.default_rng(15)
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    improper = np.linalg.det(q) < 0
    check(EuclideanQuadraticSpace.euclidean(n), q, n if improper == (n % 2 == 1) else n - 1, 1.0)


def test_matrices_without_a_factorisation_are_rejected():
    degenerate = CanonicalQuadraticSpace.from_signature(2, 0, 1)
    with pytest.raises((RuntimeError, ValueError)):
        degenerate.similitude_from_isometry_matrix(np.diag([1.0, 1.0, 2.0]), 1.0)

    # The rounding errors of this matrix are larger than its small eigenvalue, so no factorisation can reproduce it.
    space = CanonicalQuadraticSpace.from_signature(2, 1)
    product = np.eye(3)
    for a, b in ((1.0, 0.0), (0.6, 0.8)):
        normal = np.array([a, b, 1.0 - 1e-9])
        covector = space.metric_matrix @ normal
        product = product @ (np.eye(3) - 2 * np.outer(normal, covector) / (covector @ normal))
    with pytest.raises((RuntimeError, ValueError)):
        space.similitude_from_isometry_matrix(product, 1.0)
