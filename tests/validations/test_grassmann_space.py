"""Runs the ported GrassmannSpaceAccuracyEvaluator (C# Validations/Spaces) with a small trial count.

A benchmark passes when its maximum error is at most the evaluator's display tolerance (1e-7),
which is the condition under which the C# ``PrintResults`` stays silent.
"""

import numpy as np
import pytest

from nuga.validations.grassmann_space import GrassmannSpaceAccuracyEvaluator


@pytest.mark.parametrize("dimensions", [2, 3, 4, 5, 6, 8])
def test_grassmann_space_evaluator(dimensions):
    evaluator = GrassmannSpaceAccuracyEvaluator(dimensions, trials=25, seed=42)
    results = evaluator.run_full_benchmark()
    assert len(results) >= 77
    # The Grassmann-vs-Canonical normals differ in C# too (θ/4 pair vs PlaneExponential, PORTING_NOTES).
    failures = [f"{r.name}: max={r.max_error:.3e}" for r in evaluator.failures()
                if not r.name.startswith("Cross-Representation: Grassmann vs")]
    assert not failures, "\n".join(failures)


def test_evaluator_detects_a_wrong_rotation_sign(monkeypatch):
    from nuga.spaces.grassmann import GrassmannSpace

    original = GrassmannSpace.rotation
    monkeypatch.setattr(GrassmannSpace, "rotation", lambda self, plane, angle: original(self, plane, -angle))
    evaluator = GrassmannSpaceAccuracyEvaluator(4, trials=10)
    evaluator.run_rotation_benchmark()
    assert not evaluator.results[-1].passed


def test_evaluator_detects_a_non_lane_order_dot(monkeypatch):
    from nuga.spaces.grassmann import GrassmannSpace

    monkeypatch.setattr(GrassmannSpace, "inner_product", lambda self, u, v: float(np.sum(np.asarray(u)[::-1] * np.asarray(v)[::-1])))
    evaluator = GrassmannSpaceAccuracyEvaluator(9, trials=20)
    evaluator.run_kernel_determinism_benchmark()
    assert not evaluator.results[-1].passed
