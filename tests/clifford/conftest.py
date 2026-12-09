import numpy as np
import pytest

from nuga.clifford import QuadraticForm


def random_symmetric_metric(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.uniform(-1.0, 1.0, size=(n, n))
    return a + a.T


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20261207)


@pytest.fixture(
    params=["euclidean3", "minkowski4", "galilean3", "semi_euclidean_2_2", "general4"],
)
def space(request, rng) -> QuadraticForm:
    name = request.param
    if name == "euclidean3":
        return QuadraticForm.euclidean(3)
    if name == "minkowski4":
        return QuadraticForm.minkowski(4)
    if name == "galilean3":
        return QuadraticForm.galilean(3)
    if name == "semi_euclidean_2_2":
        return QuadraticForm.semi_euclidean(2, 2)
    return QuadraticForm.from_metric(random_symmetric_metric(rng, 4))
