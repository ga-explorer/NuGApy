"""Short runs of the validation suite of the outermorphisms."""

from nuga.validations import outermorphisms


def test_the_results_match_60_digit_references():
    assert outermorphisms.run(3, 4, 6) == []


def test_a_wrong_image_is_found(monkeypatch):
    rule = outermorphisms.Outermorphism.map_subspace
    monkeypatch.setattr(outermorphisms.Outermorphism, "map_subspace", lambda self, x: rule(self, x) * (1.0 + 1e-11))
    assert any("blade" in f[1] for f in outermorphisms.run(3, 3, 6))
