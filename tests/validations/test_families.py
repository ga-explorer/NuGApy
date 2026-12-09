"""Runs every ported per-family accuracy evaluator (C# ``Validations/{Spaces,Subspaces,Bivectors,
Similitudes}``) on its C# test-space list with a small trial count.

A result line passes when its maximum error is at most the display tolerance (1e-7), the condition
under which the C# ``PrintResults`` stays silent. Lines listed in ``INHERITED`` fail in the C#
library for the same reason (the C# test and the C# library disagree, or the C# algorithm has a
documented limit); each is explained in PORTING_NOTES.md. Any other failing line fails the test.
"""

from __future__ import annotations

import warnings

import pytest

from nuga.validations.__main__ import EVALUATORS, evaluators_for

INHERITED = (
    "Complement: M-orthogonal",                     # k = n: test expects w, library returns w·sign(det)
    "BchCombinator convergence order",              # n = 2 (commuting) or residuals at round-off
    "Kernel Determinism",                           # compensated DiagonalDot2 / M = I shortcut vs plain lane dot
    "Representation Consistency vs Sylvester",      # same root cause: DiagonalDot2 vs SymmetricMultiply+Dot
    "Cross-Representation: Grassmann vs",           # Grassmann θ/4 normals vs PlaneExponential normals
    "Optimal Frame Rotation",                       # Newton polar stalls (κ = 1e3) -> Euclidean fallback
    "Optimal Subspace Rotation",                    # start map outside the metric-polar domain -> fallback
    "Metric principal angles",                      # κ(G)·ε above the 1e-8 floor on κ = 1e3 spaces
    "Commuting frame bivectors",                    # degenerate metric: radical remainder adds a blade
)

CASES = [(name, n) for name in sorted(EVALUATORS) for n in (3, 4)]


@pytest.mark.parametrize("name,n", CASES)
def test_family_evaluator(name, n):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    unexpected = []
    lines = 0
    for evaluator in evaluators_for(name, n, trials=4, seed=42, verbose=False):
        lines += len(evaluator.run_full_benchmark())
        for r in evaluator.failures():
            if not r.name.startswith(INHERITED):
                unexpected.append(f"{r.note}: {r.name}: max={r.max_error:.3e}")
    assert lines > 0
    assert not unexpected, "\n".join(unexpected)


def test_witt_maps_match_hadamard():
    import numpy as np

    from nuga.spaces.witt import WittQuadraticSpace

    rng = np.random.default_rng(0)
    for p, q in [(3, 0), (2, 1), (1, 3), (2, 2), (0, 2)]:
        sp = WittQuadraticSpace.witt(p, q)
        h = sp.get_hadamard_matrix()
        a = rng.standard_normal((p + q, p + q))
        assert np.allclose(sp.map_matrix_to_canonical(a), h.T @ a @ h, atol=1e-14)
        assert np.allclose(h.T @ sp.metric_matrix @ h, sp.canonical_space.metric_matrix, atol=1e-15)
        c = rng.standard_normal((p + q, p + q))
        c = c - c.T
        generator = sp.bivector_isometry_generator_from_coefficients_matrix(c)
        assert np.array_equal(sp.bivector_coefficients_from_isometry_generator_matrix(generator), c)
        rotor = sp.exp_of_isometry_generator_core(0.3 * generator)
        assert np.allclose(rotor.T @ sp.metric_matrix @ rotor, sp.metric_matrix, atol=1e-14)
        assert np.allclose(sp.bivector_isometry_generator_matrix_from_rotor_matrix(rotor), 0.3 * generator, atol=1e-13)


def test_euclidean_and_canonical_factorisation_agree_bitwise():
    """C# GrassmannSpace and CanonicalQuadraticSpace share one sequential reflection kernel."""
    import numpy as np

    from nuga.spaces.canonical import CanonicalQuadraticSpace
    from nuga.spaces.euclidean import EuclideanQuadraticSpace
    from nuga.validations import quadratic_checks as chk
    from nuga.validations.random import CsRandom

    rnd = CsRandom(11)
    for n in (3, 5, 8):
        skew = chk.random_skew(rnd, n, 1.0)
        e = EuclideanQuadraticSpace.euclidean(n) if hasattr(EuclideanQuadraticSpace, "euclidean") else EuclideanQuadraticSpace(n)
        c = CanonicalQuadraticSpace.euclidean(n)
        a = e.similitude_from_bivector_isometry_generator_matrix(skew).reflection_vectors_matrix
        b = c.similitude_from_bivector_isometry_generator_matrix(skew).reflection_vectors_matrix
        assert np.array_equal(a, b)
