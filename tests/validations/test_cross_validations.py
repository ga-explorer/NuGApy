"""Small, fast runs of the ported cross-representation validations (C# ``Validations``):
the converters, ``PseudoEuclideanAccuracyEvaluator``, ``WittSpaceRobustnessEvaluator``,
``RotorPipelineTracer``, ``WittMetricConverterValidations``, ``EuclideanValidations``,
``QuadraticSpaceValidations`` and ``{Witt,Euclidean}MetricQuadraticValidations``.

Each test fails on any result that PORTING_NOTES.md does not explain.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ------------------------------------------------------------------------------ converters
@pytest.mark.parametrize("p,q", [(3, 0), (2, 1), (3, 2), (1, 3), (2, 2)])
def test_witt_metric_converter_matches_hadamard_frame(p, q):
    from nuga.converters import WittMetricConverter

    c = WittMetricConverter.witt(p, q)
    n = p + q
    s = np.asarray(c.base_witt_space.get_hadamard_matrix(), dtype=float).T
    rng = np.random.default_rng(1)
    v = rng.standard_normal(n)
    m = rng.standard_normal((n, n))
    assert np.allclose(c.witt_to_metric_vector(v), s @ v, atol=1e-14)
    assert np.allclose(c.metric_to_witt_vector(c.witt_to_metric_vector(v)), v, atol=1e-14)
    assert np.allclose(c.metric_to_witt_matrix(c.witt_to_metric_matrix(m)), m, atol=1e-13)
    sub = c.base_witt_space.random_subspace(2, rng)
    back = c.metric_to_witt_subspace(c.witt_to_metric_subspace(sub))
    assert sub.get_blade_distance(back) < 1e-12


def test_symmetric_to_euclidean_converter_preserves_inner_products():
    from nuga.converters import SymmetricToEuclideanConverter
    from nuga.spaces.sylvester import SylvesterQuadraticSpace

    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    space = SylvesterQuadraticSpace.sylvester(q @ q.T)  # Euclidean metric in a rotated frame
    c = SymmetricToEuclideanConverter(space)
    u, v = rng.standard_normal(4), rng.standard_normal(4)
    assert np.isclose(space.inner_product(u, v),
                      c.euclidean_space_base.inner_product(c.to_euclidean(u), c.to_euclidean(v)))
    assert np.allclose(c.to_symmetric(c.to_euclidean(v)), v, atol=1e-13)


def test_sylvester_diagonal_metric_is_exact():
    from nuga.spaces.sylvester import SylvesterQuadraticSpace

    d = np.array([2.0, -0.5, 3.0, 0.0])
    s = SylvesterQuadraticSpace.diagonal(d)
    assert np.allclose(s.metric_matrix, np.diag(d), atol=1e-15)
    assert set(np.diag(s.base_metric_space.metric_matrix)) <= {-1.0, 0.0, 1.0}


# ------------------------------------------------------------------------------ evaluators
@pytest.mark.parametrize("p,q", [(4, 0), (3, 1), (2, 2)])
def test_pseudo_euclidean(p, q):
    from nuga.validations.pseudo_euclidean import PseudoEuclideanAccuracyEvaluator

    e = PseudoEuclideanAccuracyEvaluator(p, q, trials=20, seed=42)
    e.run_full_benchmark()
    # BCH is a 4th-order truncation (~1e-6 by design); see PORTING_NOTES.md.
    unexpected = [r.name for r in e.failures() if "BCH" not in r.name]
    assert not unexpected, unexpected
    assert not [k for k in e.exceptions if "[inputs]" not in k]


def test_witt_space_robustness():
    from nuga.validations.witt_space_robustness import WittSpaceRobustnessEvaluator

    e = WittSpaceRobustnessEvaluator(3, 2, seed=42)
    e.run_full_evaluation()
    assert not e.errors
    assert max(max(d, w) for d, w in e.results.values()) < 1e-8


def test_rotor_pipeline_tracer():
    from nuga.validations.rotor_pipeline_tracer import trace

    errors = trace(3, 2, iterations=10, out=lambda s: None)
    assert max(errors.values()) < 1e-10


def test_witt_metric_converter_validations():
    from nuga.validations import witt_metric_converter_validations as w

    w.TRIALS, old = 10, w.TRIALS
    try:
        w.validate_all(max_dim=5, checks="all", out=lambda s: None)
    finally:
        w.TRIALS = old


def test_euclidean_validations():
    from nuga.validations.euclidean_validations import validate_all

    validate_all(min_dim=2, max_dim=4, repeats=2)


def test_quadratic_space_validations_only_known_defects():
    from nuga.validations.quadratic_space_validations import validate_all

    results = validate_all(max_dim=5, out=lambda s: None, stop_on_failure=False)
    assert all(known is not None for *_, known in results), [r for r in results if r[4] is None][:3]


@pytest.mark.parametrize("module", ["witt_metric_quadratic_validations", "euclidean_metric_quadratic_validations"])
def test_metric_quadratic_validations(module, monkeypatch):
    import importlib

    m = importlib.import_module(f"nuga.validations.{module}")
    monkeypatch.setattr(m, "TRIALS", 10)
    if module.startswith("witt"):
        import nuga.validations.witt_metric_quadratic_validations as w
        monkeypatch.setattr(w, "TRIALS", 10)
        reports = [m.validate_all_metric_spaces(6, out=lambda s: None),
                   m.validate_all_quadratic_spaces(6, out=lambda s: None)]
    else:
        reports = m.validate_all(5, raise_on_failure=False, out=lambda s: None)
    for r in reports:
        assert not r.exceptions, r.exceptions[:3]
        assert not r.unexpected_failures, [str(f) for f in r.unexpected_failures[:5]]


def test_corrected_quadratic_space_checks():
    from nuga.validations.quadratic_space_validations import CORRECTED_VALIDATIONS, validate_all

    failures = validate_all(max_dim=6, out=lambda s: None, stop_on_failure=False, validations=CORRECTED_VALIDATIONS)
    # Only the GetOptimalFrameIsometryMatrix limitation on dense indefinite metrics may remain.
    assert all(f[2] == "corrected_align_bases_check" and f[0] == "Dense Random Indefinite" for f in failures), failures


@pytest.mark.parametrize("kind", ["euclidean", "witt"])
def test_inverse_projection_of_long_vector(kind):
    from nuga.spaces.euclidean import EuclideanQuadraticSpace
    from nuga.spaces.witt import WittQuadraticSpace

    space = EuclideanQuadraticSpace.euclidean(3) if kind == "euclidean" else WittQuadraticSpace.witt(2, 1)
    sub = space.subspace(np.eye(3)[:, :2])
    short = sub.inverse_projection_of_vector(np.array([3.0, 4.0, 1.0]))
    long = sub.inverse_projection_of_vector(np.array([3e13, 4e13, 1.0]))
    assert long.subspace_dimensions == 1
    assert np.isclose(long.weight, short.weight * 1e-13, rtol=1e-12)
    assert np.allclose(np.abs(long.basis_matrix), np.abs(short.basis_matrix))
