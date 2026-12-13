"""Post-review validations: the API members not covered by the ported C# validations, and the core
pipeline at larger dimensions (the full 2..256 range runs from the command line, see
``python -m nuga.validations large-dimensions --max 256 --trials 1``)."""

from __future__ import annotations

import pytest

from nuga.validations import api_coverage, large_dimensions


@pytest.mark.parametrize("section", sorted(api_coverage.SECTIONS))
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_api_coverage(section, n):
    report = api_coverage.run(n, n, seed=42, sections=[section], verbose=False)
    assert report.checks > 0 or (section == "cga-decode" and n > 6)
    assert not report.failures, "\n".join(f"{s} n={d}: {label}: {detail}" for s, d, label, detail in report.failures)


@pytest.mark.parametrize("configuration", large_dimensions.CONFIGURATIONS)
def test_large_dimensions(configuration):
    failures = large_dimensions.run(2, 32, trials=2, seed=7, configurations=[configuration], verbose=False)
    assert not failures, "\n".join(map(str, failures))
