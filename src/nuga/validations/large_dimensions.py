"""Large-dimension validation: the core pipeline for n up to 256 in every metric family.

For each metric configuration and dimension the suite runs the operations below on random data and
compares them with dense NumPy/SciPy references. Each check has a relative tolerance ``TOLERANCES[name]``
(the measured errors at n = 256 are 1e-16..3e-13, so the tolerances leave a margin of 10³ or more while
still catching an O(√ε) loss of accuracy):

* inner product against ``uᵀ M v``;
* random subspace: the projection is idempotent and fixes the blade;
* ``ga_op`` of complementary blades has full grade; ``intersection`` has the generic dimension;
* the complement is M-orthogonal to the blade;
* bivector ``exp_as_matrix`` is a metric isometry and equals ``scipy.linalg.expm(L)``;
* ``bivector_from_rotor_matrix`` inverts the exponential;
* ``decompose_to_blades`` reconstructs the bivector and the blades commute (or the documented
  :class:`NumericalAccuracyWarning` is issued, see the API Guide);
* ``similitude_from_isometry_matrix`` rebuilds the isometry with at most n reflections for a definite
  metric and at most 2n otherwise (the factorisation uses two reflections for a column when the single
  one would be badly conditioned, an accuracy trade-off documented in PORTING_NOTES.md); ``map_vector``/``map_column_vectors``; ``compose(get_inverse())`` is the identity;
  the similitude logarithm;
* ``get_optimal_frame_isometry_matrix`` maps a frame onto its image under a known isometry.

Command line: ``python -m nuga.validations large-dimensions --min 2 --max 256`` runs the dimensions in
``DIMENSIONS`` that lie in ``[--min, --max]``; ``--trials`` is the number of random trials per dimension.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.linalg import expm

from ..tolerances import NumericalAccuracyWarning

DIMENSIONS = (2, 3, 4, 5, 8, 16, 32, 64, 128, 256)

CONFIGURATIONS = ("euclidean", "canonical-minkowski", "canonical-split", "canonical-degenerate",
                  "sylvester-rotated", "sylvester-minkowski", "witt-minkowski", "witt-split")

TOLERANCES = {
    "inner_product": 1e-12,
    "projection": 1e-10,
    "complement": 1e-10,
    "exp_isometry": 1e-10,
    "exp_vs_expm": 1e-9,
    "log": 1e-8,
    "decompose_reconstruct": 1e-9,
    "decompose_commute": 1e-8,
    "similitude_rebuild": 1e-10,
    "similitude_map": 1e-10,
    "compose_inverse": 1e-10,
    "similitude_log": 1e-8,
    "optimal_isometry": 1e-8,
}



def make_space(name: str, n: int, rng):
    from ..spaces.canonical import CanonicalQuadraticSpace as C
    from ..spaces.euclidean import EuclideanQuadraticSpace as E
    from ..spaces.sylvester import SylvesterQuadraticSpace as S
    from ..spaces.witt import WittQuadraticSpace as W

    q = n // 2
    if name == "euclidean":
        return E.euclidean(n)
    if name == "canonical-minkowski":
        return C.minkowski(n)
    if name == "canonical-split":
        return C.from_signature(n - q, q)
    if name == "canonical-degenerate":
        return C.from_signature(n - 1 - n // 4, n // 4, 1) if n >= 2 else None
    if name == "sylvester-rotated":
        u, r = np.linalg.qr(rng.standard_normal((n, n)))
        return S.sylvester(C.minkowski(n), u * np.sign(np.diag(r)))
    if name == "sylvester-minkowski":
        return S.minkowski(n)
    if name == "witt-minkowski":
        return W.minkowski(n)
    if name == "witt-split":
        return W.witt(n - q, q)
    raise KeyError(name)


def _rel(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.linalg.norm(a - b)) / max(float(np.linalg.norm(b)), 1.0)


def study(name: str, n: int, rng) -> dict[str, float]:
    """The relative errors of one trial (``inf`` for a failed structural check)."""
    sp = make_space(name, n, rng)
    m = sp.get_metric_matrix()
    m_norm = max(float(np.linalg.norm(m)), 1.0)
    err: dict[str, float] = {}

    u, v = rng.standard_normal(n), rng.standard_normal(n)
    err["inner_product"] = abs(sp.inner_product(u, v) - u @ m @ v) / (np.linalg.norm(u) * np.linalg.norm(v) * m_norm)

    k = max(1, n // 2)
    a = sp.random_subspace(k, rng)
    p = a.get_projection_matrix()
    err["projection"] = max(_rel(p @ p, p), _rel(p @ a.basis_matrix, a.basis_matrix))
    b = sp.random_subspace(n - k, rng) if n - k > 0 else None
    if b is not None:
        err["ga_op_grade"] = 0.0 if a.ga_op(b).subspace_dimensions == n else np.inf
    kk = max(1, (3 * n) // 4)
    i1, i2 = sp.random_subspace(kk, rng), sp.random_subspace(kk, rng)
    err["intersection_dim"] = 0.0 if i1.intersection(i2).subspace_dimensions == max(0, 2 * kk - n) else np.inf
    c = a.complement()
    err["complement"] = float(np.abs(a.basis_matrix.T @ m @ c.basis_matrix).max()) / m_norm if c.subspace_dimensions else 0.0

    biv = sp.random_bivector(rng)
    cm = biv.coefficients_matrix
    biv = sp.bivector_from_coefficients_matrix(cm * (0.5 / max(np.linalg.norm(cm, 2), 1e-300)))
    lgen = biv.get_isometry_generator_matrix()
    rot = biv.exp_as_matrix()
    err["exp_isometry"] = _rel(rot.T @ m @ rot, m)
    err["exp_vs_expm"] = _rel(rot, expm(lgen))
    err["log"] = _rel(sp.bivector_from_rotor_matrix(rot).coefficients_matrix, biv.coefficients_matrix)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", NumericalAccuracyWarning)
        blades = biv.decompose_to_blades()
    warned = any(issubclass(w.category, NumericalAccuracyWarning) for w in caught)
    bivs = [sp.bivector_from_subspace(x) for x in blades]
    rec = sum((x.coefficients_matrix for x in bivs), np.zeros((n, n)))
    err["decompose_reconstruct"] = _rel(rec, biv.coefficients_matrix)
    gens = [x.get_isometry_generator_matrix() for x in bivs]
    lnorm2 = max(float(np.linalg.norm(lgen)) ** 2, 1e-300)
    comm = 0.0
    for i in range(len(gens)):
        for j in range(i + 1, len(gens)):
            comm = max(comm, float(np.linalg.norm(gens[i] @ gens[j] - gens[j] @ gens[i])) / lnorm2)
    err["decompose_commute"] = 0.0 if warned else comm

    sim = sp.similitude_from_isometry_matrix(rot, 1.0)
    bound = n if sp.is_definite else 2 * n
    err["similitude_count"] = 0.0 if sim.count <= bound else np.inf
    err["similitude_rebuild"] = _rel(sim.get_isometry_matrix(), rot)
    x = rng.standard_normal((n, min(n, 8)))
    err["similitude_map"] = max(_rel(sim.map_vector(x[:, 0]), rot @ x[:, 0]), _rel(sim.map_column_vectors(x), rot @ x))
    err["compose_inverse"] = _rel(sim.compose(sim.get_inverse()).get_similarity_matrix(), np.eye(n))
    err["similitude_log"] = _rel(sim.get_logarithm_bivector().coefficients_matrix, biv.coefficients_matrix)

    frame = sp.random_subspace(k, rng).basis_matrix
    q = sp.get_optimal_frame_isometry_matrix(frame, rot @ frame)
    err["optimal_isometry"] = max(_rel(q @ frame, rot @ frame), 0.0 if sp.is_metric_isometry(q) else np.inf)
    return err


def run(min_dimensions: int = 2, max_dimensions: int = 256, trials: int = 1, seed: int = 42,
        configurations=CONFIGURATIONS, dimensions=DIMENSIONS, verbose: bool = True) -> list[tuple]:
    """Returns the failures ``(configuration, n, check, error, tolerance)``."""
    failures = []
    for n in dimensions:
        if not min_dimensions <= n <= max_dimensions:
            continue
        for name in configurations:
            if name == "canonical-degenerate" and n < 3:
                continue
            rng = np.random.default_rng([seed, n, sum(map(ord, name))])
            t0 = time.perf_counter()
            worst: dict[str, float] = {}
            for _ in range(trials):
                try:
                    errors = study(name, n, rng)
                except Exception as e:  # noqa: BLE001 - an exception is a failure
                    failures.append((name, n, "exception", f"{type(e).__name__}: {e}", 0.0))
                    errors = {}
                for key, value in errors.items():
                    worst[key] = max(worst.get(key, 0.0), float(value))
            bad = [(key, e) for key, e in worst.items() if not e <= TOLERANCES.get(key, 0.0)]
            failures += [(name, n, key, e, TOLERANCES.get(key, 0.0)) for key, e in bad]
            if verbose:
                top = max((e for key, e in worst.items() if key in TOLERANCES), default=0.0)
                status = "ok" if not bad else "FAIL " + ", ".join(f"{key}={e:.2e}" for key, e in bad)
                print(f"large-dimensions {name:22s} n={n:3d}: worst relative error {top:.2e}  "
                      f"{time.perf_counter() - t0:6.1f}s  {status}", flush=True)
    return failures


__all__ = ["CONFIGURATIONS", "DIMENSIONS", "TOLERANCES", "make_space", "run", "study"]
