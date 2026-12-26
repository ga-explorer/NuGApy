"""Short runs of the validation suite of the calculus."""

import pytest

from nuga.validations import calculus, geometry_calculus

# The limit of the suite is 10 κ·ε for the 95th percentile. With so few trials the percentile is the largest error.
SHORT_RUN_LIMIT = 30.0


@pytest.mark.parametrize("n, trials", [(3, 6), (4, 3)])
@pytest.mark.parametrize("metric", calculus.METRICS)
def test_spaces_match_60_digit_references(metric, n, trials):
    assert calculus.run_space_accuracy([n], trials, metrics=[metric], limit=SHORT_RUN_LIMIT) == []


@pytest.mark.parametrize("signature", [(3, 0, 0), (2, 1, 0), (2, 0, 1)])
def test_multivectors_match_60_digit_references(signature):
    assert calculus.run_multivector_accuracy([signature], trials=3) == []


@pytest.mark.parametrize("n", [3, 4, 5])
def test_independent_methods(n):
    assert calculus.independent_methods(n) == []


def test_identities():
    assert calculus.identities(3) == []


@pytest.mark.parametrize("n", [3, 8, 64])
def test_large_dimensions(n):
    assert calculus.large_dimensions(n) == []


def test_geometry_matches_60_digit_references():
    assert geometry_calculus.run_geometry_accuracy(5, limit=SHORT_RUN_LIMIT) == []


def test_a_wrong_derivative_is_found(monkeypatch):
    """The accuracy check must see a relative error of 1e-13 in a rule."""
    rule = calculus.T.VectorTangent.inner_product
    monkeypatch.setattr(calculus.T.VectorTangent, "inner_product", lambda self, other: rule(self, other) * (1.0 + 1e-13))
    found = {f[3].split(" / ")[0] for f in calculus.run_space_accuracy([3], 3, metrics=["witt"])}
    assert found == {"metric product"}
