"""Port of ``Validations/RotorPipelineTracer.cs``: traces the accuracy of each stage of the
Witt rotor pipeline exp -> reflection decomposition -> log on random small bivectors.

Stand-ins for the GAFL matrix functions used by the C# script:

* ``ExpOfWittMetricSkewSymmetric(p, q, tol)`` -> ``WittQuadraticSpace.exp_of_isometry_generator_core``
  (the library's own Witt exponential, which is what the C# extension wraps).
* ``ExpViaScalingAndSquaring`` -> :func:`~nuga.validations.cross_rep_common.reference_exp`
  (scaling and squaring of a Taylor series, as in the commented-out C# helper).
* ``LogOfMatrix`` -> :func:`scipy.linalg.logm` (real part).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.linalg import logm

from ..spaces.witt import WittQuadraticSpace
from .cross_rep_common import reference_exp
from .random import CsRandom


def _l2(m) -> float:
    m = np.asarray(m, dtype=float)
    return float(np.linalg.norm(m, 2)) if m.ndim == 2 else float(np.linalg.norm(m))


def trace(p: int = 5, q: int = 2, iterations: int = 100, out: Callable[[str], None] = print) -> dict[str, float]:
    space = WittQuadraticSpace.witt(p, q)
    rng = CsRandom(42).generator
    dim = p + q

    # Witt metric M (null-pair swap), built locally as in C# (assumes q <= p).
    m = np.zeros((dim, dim))
    for i in range(q):
        m[2 * i, 2 * i + 1] = 1.0
        m[2 * i + 1, 2 * i] = 1.0
    for i in range(2 * q, dim):
        m[i, i] = 1.0

    e_exp = e_decomp = e_log = e_end = 0.0
    worst_l = worst_r = None
    for _ in range(iterations):
        c = space.random_bivector(rng, -0.5, 0.5).coefficients_matrix
        l = space.bivector_isometry_generator_from_coefficients_matrix(c)
        r = space.exp_of_isometry_generator_core(l)

        e1 = _l2(r - reference_exp(l))  # [1] exp fidelity
        if e1 > e_exp:
            e_exp, worst_l, worst_r = e1, l, r
        r2 = space.similitude_from_isometry_matrix(r, 1).get_isometry_matrix()  # [2] decomposition
        e_decomp = max(e_decomp, _l2(r - r2))
        e_log = max(e_log, _l2(np.real(logm(r)) - l))  # [3] log fidelity
        e_end = max(e_end, _l2(c - space.bivector_from_rotor_matrix(r).coefficients_matrix))  # [4] end to end

    out(f"[1] exp fidelity     ||R - exp(L)||           : {e_exp:.3E}")
    out(f"[2] decomp fidelity  ||R - reconstruction||   : {e_decomp:.3E}")
    out(f"[3] log fidelity     ||LogOfMatrix(R) - L||   : {e_log:.3E}")
    out(f"[4] end-to-end       ||C - Log(exp(C*M))*M||  : {e_end:.3E}")

    if e_exp > 1e-9 and worst_r is not None:
        i = np.eye(dim)
        out(f"\nFingerprints of worst exp failure (||L||_F = {_l2(worst_l):.3f}):")
        out(f"    exp(L)  [correct] : {_l2(worst_r - reference_exp(worst_l)):.3E}")
        out(f"    exp(L^T)          : {_l2(worst_r - reference_exp(worst_l.T)):.3E}")
        out(f"    exp(-L)           : {_l2(worst_r - reference_exp(-worst_l)):.3E}")
        out(f"    M*exp(L)*M        : {_l2(worst_r - m @ reference_exp(worst_l) @ m):.3E}")
        out(f"    cayley(L)         : {_l2(worst_r - np.linalg.inv(i - worst_l * 0.5) @ (i + worst_l * 0.5)):.3E}")
    return {"exp": e_exp, "decomposition": e_decomp, "log": e_log, "end_to_end": e_end}
