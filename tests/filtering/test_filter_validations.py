"""Short runs of the validation suite of the filters."""

import numpy as np

from nuga.validations import filtering


def test_linear_filters_match_100_digit_references():
    for name, values in filtering.linear_accuracy(10).items():
        assert max(y for _, y in values) <= 1e-9, name
    assert max(filtering.steady_state_accuracy(6)["steady state"]) <= 30.0


def test_margins_match_100_digit_references():
    errors = filtering.margin_accuracy(8)
    assert set(errors) == {"passivity margin", "stability margin"} and max(map(max, errors.values())) <= 30.0


def test_the_tracker_has_the_estimated_errors():
    for is_known in (True, False):
        result = filtering.simulate(filtering._tracker_run(is_known), 60)
        assert all(result.at(k, 0.9999).is_consistent for k in range(3)), is_known


def test_a_wrong_gain_is_found(monkeypatch):
    rule = filtering.LinearKalmanFilter.predict
    monkeypatch.setattr(filtering.LinearKalmanFilter, "predict",
                        lambda self, f, q, c: rule(self, f * (1.0 + 1e-12), q, c))
    monkeypatch.setattr(filtering, "consistency", lambda *_: [])
    assert any("generic" in f[1] for f in filtering.run(10))


def test_consistency_finds_a_wrong_covariance():
    result = filtering.simulate(filtering._pose_run("iterated", 0.02), 10)
    assert np.all(result.means < 2.0)
    assert not filtering.simulate(filtering._pose_run("single step", 0.9), 10).at(0, 0.9999).is_consistent
