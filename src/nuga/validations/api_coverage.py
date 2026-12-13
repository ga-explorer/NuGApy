"""API-coverage validations: checks for the public members that no ported C# validation exercises.

Each check compares a library result with an independent reference (NumPy/SciPy linear algebra or a
closed-form formula), not with another library routine, unless the member is documented as an alias.
The checks are grouped in sections; :func:`run` runs every section for each dimension in a range and
returns the failures as ``(section, dimensions, label, detail)`` tuples.

Sections
--------
* ``spaces``: signature/factory consistency across the Euclidean, canonical, Sylvester and Witt
  families; the Grassmann-style predicates (``is_isometry``, ``is_anti_isometry``, ``is_similarity``,
  ``is_skew_symmetric``, ``is_orthonormal``); ``bivector()``, ``similitude_from_bivector`` and
  ``similitude_from_bivector_matrix``; ``to_canonical_space`` / ``to_sylvester_space`` /
  ``to_euclidean_space`` and the coordinate maps to the canonical (diagonal) space; type closure.
* ``subspaces``: ``get_min/max_principal_angle``, ``align_with_subspace`` / ``align_with_basis``,
  ``get_euclidean_rejection_basis`` and the orientation of the complement of a full-grade blade.
* ``bivectors``: exp overflow, commuting decomposition (or the documented warning), degenerate metrics.
* ``regressions``: the defects fixed after the 0.5.0 review (see PORTING_NOTES.md, "Post-review fixes").
* ``converters``: ``SymmetricToInertiaConverter``, ``SymmetricToDiagonalConverter``,
  ``BilinearSpaceConverter`` and the ``WittMetricConverter`` quadratic/metric maps.
* ``grassmann-bivector``: every public :class:`GrassmannBivector` member.
* ``affine``: every public :class:`AffineSubspace` member.
* ``pga``: the :class:`PGaGeometricSpace` elements and versors against Euclidean rigid motions.
* ``cga-decode``: every CGA ``decode_*``, ``normalize_*`` and ``is_same_*`` member on both CGA spaces.

Command line: ``python -m nuga.validations api-coverage --min 2 --max 8``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from ..tolerances import NumericalAccuracyWarning

TOL = 1e-9  # relative tolerance of the comparisons (errors are O(n·ε) in practice)


@dataclass
class Report:
    """Collects the outcome of every check."""

    section: str = ""
    dimensions: int = 0
    checks: int = 0
    failures: list = field(default_factory=list)

    def fail(self, label: str, detail: str) -> None:
        self.failures.append((self.section, self.dimensions, label, detail))

    def true(self, label: str, condition, detail: str = "") -> bool:
        self.checks += 1
        ok = bool(condition)
        if not ok:
            self.fail(label, detail or "condition is false")
        return ok

    def close(self, label: str, actual, expected, tol: float = TOL, scale=None) -> bool:
        """``‖actual − expected‖ ≤ tol · max(1, ‖expected‖)`` (or ``tol · scale``)."""
        self.checks += 1
        a = np.asarray(actual, dtype=float)
        e = np.asarray(expected, dtype=float)
        if a.shape != e.shape:
            self.fail(label, f"shape {a.shape} != {e.shape}")
            return False
        err = float(np.linalg.norm(a - e)) if a.size else 0.0
        s = max(1.0, float(np.linalg.norm(e))) if scale is None else scale
        if not err <= tol * s:
            self.fail(label, f"error {err:.3e} > {tol:.1e} x {s:.3g}")
            return False
        return True

    def close_projective(self, label: str, actual, expected, tol: float = TOL, signed: bool = False) -> bool:
        """``actual = c · expected`` for some ``c ≠ 0`` (``c > 0`` when ``signed``)."""
        self.checks += 1
        a = np.asarray(actual, dtype=float).reshape(-1)
        e = np.asarray(expected, dtype=float).reshape(-1)
        ee = float(e @ e)
        if ee == 0.0 or a.shape != e.shape:
            self.fail(label, "zero or mismatched reference")
            return False
        c = float(a @ e) / ee
        err = float(np.linalg.norm(a - c * e))
        if not (err <= tol * max(1.0, float(np.linalg.norm(a))) and abs(c) > tol and (c > 0 or not signed)):
            self.fail(label, f"not proportional: residual {err:.3e}, factor {c:.3g}")
            return False
        return True

    def raises(self, label: str, exception, fn: Callable[[], object]) -> bool:
        self.checks += 1
        try:
            fn()
        except exception:
            return True
        except Exception as e:  # noqa: BLE001 - report the unexpected type
            self.fail(label, f"raised {type(e).__name__} instead of {exception.__name__}: {e}")
            return False
        self.fail(label, f"did not raise {exception.__name__}")
        return False

    def runs(self, label: str, fn: Callable[[], object]):
        """Run ``fn`` and record an exception as a failure; returns the result or ``None``."""
        self.checks += 1
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            self.fail(label, f"{type(e).__name__}: {e}")
            return None


# ---------------------------------------------------------------------------------------- helpers
def _families():
    from ..spaces.canonical import CanonicalQuadraticSpace
    from ..spaces.euclidean import EuclideanQuadraticSpace
    from ..spaces.sylvester import SylvesterQuadraticSpace
    from ..spaces.witt import WittQuadraticSpace

    return EuclideanQuadraticSpace, CanonicalQuadraticSpace, SylvesterQuadraticSpace, WittQuadraticSpace


def _random_orthogonal(n: int, rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def test_spaces(n: int, rng) -> list[tuple[str, object]]:
    """Representative spaces of every family: (label, space)."""
    E, C, S, W = _families()
    q = n // 2
    out = [("euclidean", E.euclidean(n)), ("canonical-split", C.from_signature(n - q, q)),
           ("canonical-minkowski", C.minkowski(n)),
           ("sylvester-rotated", S.sylvester(C.from_signature(n - q, q), _random_orthogonal(n, rng))),
           ("witt-split", W.witt(n - q, q)), ("witt-minkowski", W.minkowski(n))]
    if n >= 3:
        out.append(("canonical-degenerate", C.from_signature(n - 1 - (n - 1) // 2, (n - 1) // 2, 1)))
    return out


def _signature_reference(m: np.ndarray) -> tuple[int, int, int]:
    d = np.linalg.eigvalsh(m)
    tol = 1e-10 * max(1.0, float(np.max(np.abs(d))))
    return int(np.sum(d > tol)), int(np.sum(d < -tol)), int(np.sum(np.abs(d) <= tol))


def _metric_frame(m: np.ndarray):
    """Columns that are M-orthonormal up to sign: (all non-null columns, their signs, positive ones)."""
    d, v = np.linalg.eigh(m)
    tol = 1e-10 * max(1.0, float(np.max(np.abs(d))))
    keep = np.abs(d) > tol
    f = v[:, keep] / np.sqrt(np.abs(d[keep]))
    s = np.sign(d[keep])
    return f, s, f[:, s > 0]


def _small_bivector(space, rng, norm: float = 0.7):
    b = space.random_bivector(rng)
    c = b.coefficients_matrix
    return space.bivector_from_coefficients_matrix(c * (norm / max(np.linalg.norm(c, 2), 1e-300)))


# ---------------------------------------------------------------------------------------- spaces
def check_spaces(rep: Report, n: int, rng) -> None:
    E, C, S, W = _families()
    for label, sp in test_spaces(n, rng):
        m = sp.get_metric_matrix()
        sig = tuple(sp.signature)
        rep.true(f"{label}: signature", sig == _signature_reference(m), f"{sig} != {_signature_reference(m)}")
        p, q, r = sig
        rep.true(f"{label}: has_minkowski_signature", sp.has_minkowski_signature == (q == 1 and r == 0 and p >= 1))
        rep.true(f"{label}: has_galilean_signature", sp.has_galilean_signature == (q == 0 and r == 1 and p >= 1))

        # Grassmann-style predicates against the metric definitions.
        b = _small_bivector(sp, rng)
        rot = b.exp_as_matrix()
        lgen = b.get_isometry_generator_matrix()
        rep.close(f"{label}: generator is C·M", lgen, b.coefficients_matrix @ m)
        rep.true(f"{label}: is_isometry(exp)", sp.is_isometry(rot))
        rep.true(f"{label}: is_isometry agrees with is_metric_isometry", sp.is_isometry(rot) == sp.is_metric_isometry(rot))
        a = rng.standard_normal((n, n))
        rep.true(f"{label}: is_isometry(random) is false", not sp.is_isometry(a))
        rep.true(f"{label}: is_anti_isometry(isometry) is false", not sp.is_anti_isometry(rot) or not np.any(m))
        ok, sigma = sp.is_similarity(2.0 * rot)
        rep.true(f"{label}: is_similarity(2·R)", ok)
        rep.close(f"{label}: is_similarity ratio", sigma, 4.0)
        rep.true(f"{label}: is_similarity(random) is false", not sp.is_similarity(a)[0])
        rep.true(f"{label}: is_skew_symmetric(generator)", sp.is_skew_symmetric(lgen))
        rep.true(f"{label}: is_skew_symmetric(random) is false", not sp.is_skew_symmetric(a))
        f, s, fpos = _metric_frame(m)
        if fpos.shape[1]:
            rep.true(f"{label}: is_orthonormal(M-orthonormal frame)", sp.is_orthonormal(fpos))
        rep.true(f"{label}: is_metric_pseudo_orthonormal(frame)", sp.is_metric_pseudo_orthonormal(f))
        rep.true(f"{label}: is_orthonormal(random) is false", not sp.is_orthonormal(a))
        if p == q and r == 0 and n >= 2:
            # An anti-isometry exists exactly for split signatures: swap the ± eigenvectors.
            d, v = np.linalg.eigh(m)
            pos, neg = v[:, d > 0] * np.sqrt(d[d > 0]) ** -1, v[:, d < 0] * np.sqrt(-d[d < 0]) ** -1
            anti = np.hstack([neg, pos]) @ np.linalg.inv(np.hstack([pos, neg]))
            rep.true(f"{label}: is_anti_isometry(swap)", sp.is_anti_isometry(anti))

        # bivector() alias and the similitude factories.
        c = b.coefficients_matrix
        rep.close(f"{label}: bivector() == bivector_from_coefficients_matrix", sp.bivector(c).coefficients_matrix, c)
        sim = rep.runs(f"{label}: similitude_from_bivector(b, 2)", lambda: sp.similitude_from_bivector(b, 2.0))
        if sim is not None:
            rep.close(f"{label}: similitude_from_bivector isometry", sim.get_isometry_matrix(), expm(lgen))
            rep.close(f"{label}: similitude_from_bivector scale", sim.scaling_factor, 2.0)
        sim = rep.runs(f"{label}: similitude_from_bivector_matrix(L)", lambda: sp.similitude_from_bivector_matrix(lgen))
        if sim is not None:
            rep.close(f"{label}: similitude_from_bivector_matrix = exp(L)", sim.get_isometry_matrix(), expm(lgen))
        other = E.euclidean(n) if label != "euclidean" else C.minkowski(n)
        if n >= 2 and not sp.is_same_metric(other):
            rep.raises(f"{label}: similitude_from_bivector rejects a foreign metric", ValueError,
                       lambda: sp.similitude_from_bivector(other.random_bivector(rng)))

        # Conversions.
        can = sp.to_canonical_space()
        rep.true(f"{label}: to_canonical_space is canonical", isinstance(can, C) and can.is_canonical)
        rep.true(f"{label}: to_canonical_space signature", tuple(can.signature) == sig)
        if hasattr(sp, "map_vector_to_canonical"):
            x, y = rng.standard_normal(n), rng.standard_normal(n)
            xc, yc = sp.map_vector_to_canonical(x), sp.map_vector_to_canonical(y)
            rep.close(f"{label}: map_vector_to_canonical preserves the inner product",
                      can.inner_product(xc, yc), sp.inner_product(x, y))
            rep.close(f"{label}: map_vector_from_canonical round trip", sp.map_vector_from_canonical(xc), x)
            xs = rng.standard_normal((n, 3))
            xsc = sp.map_column_vectors_to_canonical(xs)
            rep.close(f"{label}: map_column_vectors_to_canonical", xsc,
                      np.column_stack([sp.map_vector_to_canonical(xs[:, j]) for j in range(3)]))
            rep.close(f"{label}: map_column_vectors_from_canonical round trip", sp.map_column_vectors_from_canonical(xsc), xs)
            rep.close(f"{label}: map_vector_to_base_space alias", sp.map_vector_to_base_space(x), xc)
            rep.close(f"{label}: map_column_vectors_from_base_space alias", sp.map_column_vectors_from_base_space(xsc), xs)
            rep.true(f"{label}: base_metric_space alias", sp.base_metric_space.is_same_metric(sp.canonical_space))
        syl = sp.to_sylvester_space()
        rep.true(f"{label}: to_sylvester_space type", isinstance(syl, S))
        rep.close(f"{label}: to_sylvester_space() keeps the metric", syl.get_metric_matrix(), m)
        u = _random_orthogonal(n, rng)
        if not isinstance(sp, W):
            rep.close(f"{label}: to_sylvester_space(U) metric is U·M·Uᵀ", sp.to_sylvester_space(u).get_metric_matrix(), u @ m @ u.T)
        rep.true(f"{label}: to_sylvester_space(U) signature", tuple(sp.to_sylvester_space(u).signature) == sig)
        if sig == (n, 0, 0):
            rep.true(f"{label}: to_euclidean_space", isinstance(sp.to_euclidean_space(), E))
        else:
            rep.raises(f"{label}: to_euclidean_space rejects a non-Euclidean metric", RuntimeError, sp.to_euclidean_space)

        # Type closure of the main operations.
        fam = type(sp).__name__.replace("QuadraticSpace", "")
        sub = sp.random_subspace(max(1, n // 2), rng)
        objs = {"random_subspace": sub, "random_bivector": b, "bivector_from_subspace": None,
                "similitude_from_bivector": sp.similitude_from_bivector(b), "exp": b.exp(),
                "map_subspace": b.exp().map_subspace(sub), "compose": b.exp().compose(b.exp()),
                "get_logarithm_bivector": b.exp().get_logarithm_bivector(), "complement": sub.complement(),
                "ga_op": sub.ga_op(sp.random_subspace(1, rng))}
        for name, obj in objs.items():
            if obj is not None:
                rep.true(f"{label}: {name} returns a {fam} object", type(obj).__name__.startswith(fam),
                         f"got {type(obj).__name__}")

    # Factories agree across the families.
    q = n // 2
    for fname, args, expected in [("euclidean", (n,), (n, 0, 0)), ("anti_euclidean", (n,), (0, n, 0)),
                                  ("minkowski", (n,), (n - 1, 1, 0)), ("lorentzian", (n,), (1, n - 1, 0)),
                                  ("from_signature", (n - q, q), (n - q, q, 0))]:
        for cls in (C, S, W):
            sp = rep.runs(f"{cls.__name__}.{fname}{args}", lambda cls=cls: getattr(cls, fname)(*args))
            if sp is not None:
                rep.true(f"{cls.__name__}.{fname}{args} signature", tuple(sp.signature) == expected,
                         f"{tuple(sp.signature)} != {expected}")
    if q >= 1 and n - q >= 1:
        for cls in (C, S, W):
            sp = rep.runs(f"{cls.__name__}.semi_euclidean", lambda cls=cls: cls.semi_euclidean(n - q, q))
            if sp is not None:
                rep.true(f"{cls.__name__}.semi_euclidean signature", tuple(sp.signature) == (n - q, q, 0))
    rep.true("EuclideanQuadraticSpace.signature", tuple(E.euclidean(n).signature) == (n, 0, 0))
    rep.true("Witt.minkowski has_minkowski_signature", W.minkowski(n).has_minkowski_signature)
    rep.true("Canonical.minkowski is_minkowski", C.minkowski(n).is_minkowski)
    if n >= 2:
        rep.true("Canonical.galilean has_galilean_signature", C.galilean(n).has_galilean_signature)
        rep.raises("Witt.from_signature rejects r > 0", ValueError, lambda: W.from_signature(n - 1, 0, 1))
    rep.raises("Canonical rejects η outside {-1, 0, 1}", ValueError, lambda: C.canonical([2.0] + [1.0] * (n - 1)))


# ---------------------------------------------------------------------------------------- subspaces
def _euclidean_principal_angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    qa, _ = np.linalg.qr(a)
    qb, _ = np.linalg.qr(b)
    s = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), -1.0, 1.0)
    return np.sort(np.arccos(s))


def check_subspaces(rep: Report, n: int, rng) -> None:
    for label, sp in test_spaces(n, rng):
        k1, k2 = max(1, n // 2), max(1, (n + 1) // 2)
        a, b = sp.random_subspace(k1, rng), sp.random_subspace(k2, rng)
        angles = rep.runs(f"{label}: get_principal_angles", lambda: a.get_principal_angles(b))
        if angles:
            rep.close(f"{label}: get_min_principal_angle", a.get_min_principal_angle(b), min(angles))
            rep.close(f"{label}: get_max_principal_angle", a.get_max_principal_angle(b), max(angles))
            if sp.is_euclidean:
                ref = _euclidean_principal_angles(a.basis_matrix, b.basis_matrix)
                rep.close(f"{label}: principal angles vs SVD", np.sort(angles), ref, tol=1e-7)

        # Rejection basis: t − P Pᵀ t for an orthonormal P.
        p_basis, _ = np.linalg.qr(rng.standard_normal((n, k1)))
        t = rng.standard_normal((n, 2))
        rej = a.get_euclidean_rejection_basis(t, p_basis)
        rep.close(f"{label}: get_euclidean_rejection_basis", rej, t - p_basis @ (p_basis.T @ t))
        rep.close(f"{label}: rejection is orthogonal to P", p_basis.T @ rej, np.zeros((k1, 2)))

        # Alignment uses Euclidean reflections: defined only for a Euclidean metric.
        target = sp.random_subspace(k1, rng)
        if sp.is_euclidean:
            res = rep.runs(f"{label}: align_with_subspace", lambda: a.align_with_subspace(target))
            if res is not None:
                aligned, sim = res
                rep.true(f"{label}: align_with_subspace spans the target", aligned.is_same_span(target))
                rep.close(f"{label}: align_with_subspace similitude maps the blade",
                          sim.map_column_vectors(a.basis_matrix), aligned.basis_matrix, tol=1e-8)
            res = rep.runs(f"{label}: align_with_basis", lambda: a.align_with_basis(k1))
            if res is not None:
                aligned, _ = res
                rep.close(f"{label}: align_with_basis is upper triangular",
                          np.tril(aligned.basis_matrix[:k1, :k1], -1), np.zeros((k1, k1)), tol=1e-8)
                rep.close(f"{label}: align_with_basis keeps the span",
                          aligned.basis_matrix[k1:, :], np.zeros((n - k1, k1)), tol=1e-8)
        else:
            rep.raises(f"{label}: align_with_subspace is Euclidean-only", NotImplementedError,
                       lambda: a.align_with_subspace(target))
            rep.raises(f"{label}: align_with_basis is Euclidean-only", NotImplementedError, lambda: a.align_with_basis(k1))

        # The complement of a full-grade blade keeps its orientation.
        full = rng.standard_normal((n, n))
        swapped = full[:, [1, 0] + list(range(2, n))] if n >= 2 else -full
        c1 = sp.subspace(full).complement()
        c2 = sp.subspace(swapped).complement()
        rep.true(f"{label}: complement of a full blade is a scalar", c1.subspace_dimensions == 0)
        rep.true(f"{label}: complement orientation follows the blade",
                 np.sign(c1.weight) == np.sign(np.linalg.det(full)) and np.sign(c2.weight) == -np.sign(c1.weight),
                 f"weights {c1.weight:+.3g}, {c2.weight:+.3g}, det {np.linalg.det(full):+.3g}")


# ---------------------------------------------------------------------------------------- bivectors
def _commutator_error(space, blades, c_norm: float) -> float:
    gens = [space.bivector_from_subspace(x).get_isometry_generator_matrix() for x in blades]
    worst = 0.0
    for i in range(len(gens)):
        for j in range(i + 1, len(gens)):
            worst = max(worst, float(np.linalg.norm(gens[i] @ gens[j] - gens[j] @ gens[i])))
    return worst / max(c_norm * c_norm, 1e-300)


def check_bivectors(rep: Report, n: int, rng) -> None:
    for label, sp in test_spaces(n, rng):
        if n < 2:
            continue
        b = sp.random_bivector(rng)
        c = b.coefficients_matrix
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", NumericalAccuracyWarning)
            blades = rep.runs(f"{label}: decompose_to_blades", b.decompose_to_blades)
        if blades is None:
            continue
        warned = any(issubclass(w.category, NumericalAccuracyWarning) for w in caught)
        rec = sum((sp.bivector_from_subspace(x).coefficients_matrix for x in blades), np.zeros((n, n)))
        rep.close(f"{label}: decomposition reconstructs the bivector", rec, c, tol=1e-8, scale=max(1.0, np.linalg.norm(c)))
        rep.true(f"{label}: at most n/2 blades", len(blades) <= n // 2, f"{len(blades)} blades")
        lnorm = float(np.linalg.norm(b.get_isometry_generator_matrix()))
        err = _commutator_error(sp, blades, lnorm)
        rep.true(f"{label}: blades commute or a NumericalAccuracyWarning is issued", warned or err <= 1e-8,
                 f"commutator {err:.2e} without a warning")
        if tuple(sp.signature)[1] <= 1 and tuple(sp.signature)[2] == 0:
            rep.true(f"{label}: Lorentzian decompositions commute", err <= 1e-8 and not warned,
                     f"commutator {err:.2e}, warned={warned}")


def check_regressions(rep: Report, n: int, rng) -> None:
    E, C, S, W = _families()
    if n >= 2:
        # Boost of rapidity 1000: cosh overflows; exp must raise rather than return inf/nan.
        sp = C.minkowski(n)
        cm = np.zeros((n, n))
        cm[0, n - 1], cm[n - 1, 0] = 1000.0, -1000.0
        rep.raises("exp_as_matrix overflow raises", OverflowError, lambda: sp.bivector_from_coefficients_matrix(cm).exp_as_matrix())
    if n >= 3:
        # Optimal frame isometry on a degenerate metric returns a metric isometry.
        sp = C.from_signature(n - 2, 1, 1)
        b = _small_bivector(sp, rng)
        rot = b.exp_as_matrix()
        frame = rng.standard_normal((n, max(1, n // 2)))
        for name in ("get_optimal_frame_isometry_matrix", "get_optimal_frame_rotation_matrix"):
            q = rep.runs(f"degenerate {name}", lambda name=name: getattr(sp, name)(frame, rot @ frame))
            if q is not None:
                rep.true(f"degenerate {name} is a metric isometry", sp.is_metric_isometry(q))
                rep.close(f"degenerate {name} maps the frame", q @ frame, rot @ frame, tol=1e-7)
    if n >= 2:
        # similitude_from_bivector with a scaling factor, in every family.
        for cls in (C, S, W):
            sp = cls.minkowski(n)
            b = _small_bivector(sp, rng)
            sim = rep.runs(f"{cls.__name__}.similitude_from_bivector(b, 3)", lambda: sp.similitude_from_bivector(b, 3.0))
            if sim is not None:
                rep.close(f"{cls.__name__}: similarity matrix = 3·exp(L)", sim.get_similarity_matrix(),
                          3.0 * expm(b.get_isometry_generator_matrix()))
    if n >= 3:
        # CGA flat centre: ipns_flat_from_normal(d, n) is the hyperplane n·x = d.
        from ..geometry import CanonicalCGaGeometricSpace, WittCGaGeometricSpace

        for cls in (CanonicalCGaGeometricSpace, WittCGaGeometricSpace):
            cga = cls.create(n - 2) if n - 2 >= 2 else None
            if cga is None:
                continue
            m = n - 2
            normal = rng.standard_normal(m)
            normal /= np.linalg.norm(normal)
            d = float(rng.standard_normal())
            blade = cga.ipns_flat_from_normal(d, cga.euclidean_space_base.vector(normal))
            rep.close(f"{cls.__name__}: ipns_flat_from_normal centre", cga.decode_ipns_flat_center(blade), d * normal, tol=1e-8)


# ---------------------------------------------------------------------------------------- converters
def check_converters(rep: Report, n: int, rng) -> None:
    from ..converters import (BilinearSpaceConverter, SymmetricToDiagonalConverter, SymmetricToInertiaConverter,
                              WittMetricConverter)

    E, C, S, W = _families()
    q = n // 2
    base = C.from_signature(n - q, q)
    u = _random_orthogonal(n, rng)
    syl = S.sylvester(base, u)
    # A non-unit metric: M = Q diag(s ⊙ η) Qᵀ with random positive scales.
    scales = rng.uniform(0.5, 2.0, n)
    m_scaled = u @ np.diag(scales * np.diag(base.get_metric_matrix())) @ u.T
    syl_scaled = rep.runs("Sylvester space from a scaled metric", lambda: S.from_metric_matrix(m_scaled)
                          if hasattr(S, "from_metric_matrix") else S.sylvester(m_scaled))
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    for label, sp in (("unit", syl), ("scaled", syl_scaled)):
        if sp is None:
            continue
        conv = rep.runs(f"SymmetricToInertiaConverter({label})", lambda sp=sp: SymmetricToInertiaConverter(sp))
        if conv is None:
            continue
        inert = conv.inertia_space_base
        rep.true(f"inertia({label}) signature", tuple(inert.signature) == tuple(sp.signature))
        rep.close(f"inertia({label}): inner product preserved", inert.inner_product(conv.to_inertia(x), conv.to_inertia(y)),
                  sp.inner_product(x, y))
        rep.close(f"inertia({label}): vector round trip", conv.to_symmetric(conv.to_inertia(x)), x)
        sub = sp.random_subspace(max(1, q), rng)
        si = conv.to_inertia(sub)
        rep.true(f"inertia({label}): subspace type", type(si).__name__ == "CanonicalSubspace")
        rep.true(f"inertia({label}): subspace round trip", conv.to_symmetric(si).is_same_span(sub))
        b = _small_bivector(sp, rng)
        sim = sp.similitude_from_bivector(b, 1.5)
        simi = conv.to_inertia(sim)
        rep.close(f"inertia({label}): similitude conjugation", simi.map_vector(conv.to_inertia(x)),
                  conv.to_inertia(sim.map_vector(x)))
        rep.close(f"inertia({label}): similitude round trip", conv.to_symmetric(simi).get_similarity_matrix(),
                  sim.get_similarity_matrix())
    conv = SymmetricToDiagonalConverter(syl)
    diag = conv.diagonal_space_base
    rep.true("diagonal: signature", tuple(diag.signature) == tuple(syl.signature))
    rep.close("diagonal: inner product preserved", diag.inner_product(conv.to_diagonal(x), conv.to_diagonal(y)),
              syl.inner_product(x, y))
    rep.close("diagonal: vector round trip", conv.to_symmetric(conv.to_diagonal(x)), x)
    sub = syl.random_subspace(max(1, q), rng)
    rep.true("diagonal: subspace round trip", conv.to_symmetric(conv.to_diagonal(sub)).is_same_span(sub))
    sim = syl.similitude_from_bivector(_small_bivector(syl, rng), 0.5)
    rep.close("diagonal: similitude conjugation", conv.to_diagonal(sim).map_vector(conv.to_diagonal(x)),
              conv.to_diagonal(sim.map_vector(x)))
    rep.close("diagonal: similitude round trip", conv.to_symmetric(conv.to_diagonal(sim)).get_similarity_matrix(),
              sim.get_similarity_matrix())
    if syl_scaled is not None and not np.allclose(scales, 1.0):
        rep.raises("diagonal: rejects non-unit eigenvalues", RuntimeError, lambda: SymmetricToDiagonalConverter(syl_scaled))

    # Bilinear converter: an arbitrary invertible map A from (Sylvester) M1 to M2 = A⁻ᵀ M1 A⁻¹.
    a = rng.standard_normal((n, n)) + n * np.eye(n)
    ainv = np.linalg.inv(a)
    m2 = ainv.T @ syl.get_metric_matrix() @ ainv
    target = rep.runs("Sylvester space from a general metric", lambda: S.sylvester(m2))
    if target is not None:
        bil = BilinearSpaceConverter(syl, target, a)
        rep.true("bilinear: isometry flag", bil.is_isometry)
        rep.close("bilinear: inner product preserved", target.inner_product(bil.to_target(x), bil.to_target(y)),
                  syl.inner_product(x, y))
        rep.close("bilinear: vector round trip", bil.to_source(bil.to_target(x)), x)
        sub = syl.random_subspace(max(1, q), rng)
        rep.true("bilinear: subspace round trip", bil.to_source(bil.to_target(sub)).is_same_span(sub))
        rep.close("bilinear: to_target subspace basis span",
                  np.linalg.matrix_rank(np.hstack([bil.to_target(sub).basis_matrix, a @ sub.basis_matrix]), 1e-8),
                  sub.subspace_dimensions)
        t = rng.standard_normal((n, n))
        rep.close("bilinear: map_transformation round trip", bil.map_transformation_to_source(bil.map_transformation_to_target(t)), t)
        rep.close("bilinear: map_transformation_to_target", bil.map_transformation_to_target(t), a @ t @ ainv)
        sim = syl.similitude_from_bivector(_small_bivector(syl, rng), 2.0)
        ts = rep.runs("bilinear: to_target_symmetric_similarity", lambda: bil.to_target_symmetric_similarity(sim))
        if ts is not None:
            rep.close("bilinear: to_target_symmetric_similarity", ts.get_similarity_matrix(),
                      a @ sim.get_similarity_matrix() @ ainv, tol=1e-8)
        rep.raises("bilinear: rejects a singular map", ValueError, lambda: BilinearSpaceConverter(syl, target, np.zeros((n, n))))
        bil2 = BilinearSpaceConverter(syl, target, 2.0 * a)
        rep.true("bilinear: non-isometric map flagged", not bil2.is_isometry)

    # Witt metric converter: quadratic (Witt layout) <-> metric (diagonal) <-> witt.
    if q >= 1:
        wc = WittMetricConverter.witt(n - q, q)
        wsp = wc.base_witt_space
        xs = rng.standard_normal((n, 3))
        mat = rng.standard_normal((n, n))
        for src, dst in (("quadratic", "metric"), ("quadratic", "witt"), ("metric", "witt"),
                         ("metric", "quadratic"), ("witt", "quadratic"), ("witt", "metric")):
            fv = getattr(wc, f"{src}_to_{dst}_vector", None)
            bv = getattr(wc, f"{dst}_to_{src}_vector", None)
            if fv is None or bv is None:
                rep.true(f"WittMetricConverter.{src}_to_{dst}_vector exists", False)
                continue
            rep.close(f"witt-converter {src}->{dst} vector round trip", bv(fv(x)), x)
            rep.close(f"witt-converter {src}->{dst} columns", getattr(wc, f"{src}_to_{dst}_column_vectors")(xs),
                      np.column_stack([fv(xs[:, j]) for j in range(3)]))
            fm = getattr(wc, f"{src}_to_{dst}_matrix")
            bm = getattr(wc, f"{dst}_to_{src}_matrix")
            rep.close(f"witt-converter {src}->{dst} matrix round trip", bm(fm(mat)), mat)
            rep.close(f"witt-converter {src}->{dst} matrix is a similarity", fm(mat) @ fv(x), fv(mat @ x))
        # The quadratic layout is the Witt space's own; the metric layout is its canonical space.
        can = wsp.canonical_space
        quad = wc.base_quadratic_space
        rep.close("witt-converter quadratic->metric preserves the form",
                  can.inner_product(wc.quadratic_to_metric_vector(x), wc.quadratic_to_metric_vector(y)), quad.inner_product(x, y))
        rep.close("witt-converter witt->metric preserves the form",
                  can.inner_product(wc.witt_to_metric_vector(x), wc.witt_to_metric_vector(y)), wsp.inner_product(x, y))
        b = _small_bivector(wsp, rng)
        mb = rep.runs("witt-converter witt_to_metric_bivector", lambda: wc.witt_to_metric_bivector(b))
        if mb is not None:
            rep.close("witt-converter bivector round trip", wc.metric_to_witt_bivector(mb).coefficients_matrix, b.coefficients_matrix)
            qb = rep.runs("witt-converter witt_to_quadratic_bivector", lambda: wc.witt_to_quadratic_bivector(b))
            if qb is not None:
                rep.close("witt-converter quadratic bivector round trip", wc.quadratic_to_witt_bivector(qb).coefficients_matrix,
                          b.coefficients_matrix)
            rep.close("witt-converter bivector coefficients", wc.witt_to_metric_bivector_coefficients(b.coefficients_matrix),
                      mb.coefficients_matrix)


# ---------------------------------------------------------------------------------------- Grassmann bivector
def check_grassmann_bivector(rep: Report, n: int, rng) -> None:
    from ..spaces.grassmann import GrassmannSpace

    if n < 2:
        return
    sp = GrassmannSpace.grassmann(n)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    simple = sp.bivector_from_outer_product(a, b)
    rep.close("outer product coefficients a bᵀ − b aᵀ", simple.coefficients_matrix, np.outer(a, b) - np.outer(b, a))
    x, y = sp.random_bivector(rng), sp.random_bivector(rng)
    cx, cy = x.coefficients_matrix, y.coefficients_matrix
    v = rng.standard_normal(n)
    rep.true("grade / dimensions", x.grade == 2 and x.dimensions == n)
    rep.true("base_space", x.base_space is sp)
    rep.close("generator_matrix", x.generator_matrix, cx)
    rep.close("get_isometry_generator_matrix", x.get_isometry_generator_matrix(), cx)
    rep.close("get_2form_matrix", x.get_2form_matrix(), cx)
    rep.close("add", x.add(y).coefficients_matrix, cx + cy)
    rep.close("subtract", x.subtract(y).coefficients_matrix, cx - cy)
    rep.close("scale", x.scale(-1.5).coefficients_matrix, -1.5 * cx)
    rep.close("commutator", x.commutator(y).coefficients_matrix, cx @ cy - cy @ cx)
    rep.close("adjoint_action (ad_x y)", x.adjoint_action(y).coefficients_matrix, cx @ cy - cy @ cx)
    rep.close("inner_product = ½⟨Cx, Cy⟩_F", x.inner_product(y), 0.5 * float(np.sum(cx * cy)))
    rep.close("norm_squared", x.norm_squared(), 0.5 * float(np.sum(cx * cx)))
    rep.close("magnitude", x.magnitude(), math.sqrt(0.5 * float(np.sum(cx * cx))))
    rep.close("normalize", x.normalize().magnitude(), 1.0)
    rep.close("killing_form = (n−2) tr(Cx Cy)", x.killing_form(y), (n - 2) * float(np.trace(cx @ cy)))
    dist = math.sqrt(0.5) * float(np.linalg.norm(cx - cy))
    rep.close("get_distance_to", x.get_distance_to(y), dist)
    rep.close("grassmann_distance_to", x.grassmann_distance_to(y), dist)
    rep.close("metric_distance_to", x.metric_distance_to(y), dist)
    rep.close("apply_matrix", x.apply_matrix(v), cx @ v)
    rep.close("left_contraction_with_vector = Cᵀ v", x.left_contraction_with_vector(v), cx.T @ v)
    rep.close("right_contraction_with_vector = C v", x.right_contraction_with_vector(v), cx @ v)
    ex = expm(cx)
    rep.close("exp_as_matrix", x.exp_as_matrix(), ex)
    rep.close("exp", x.exp().get_isometry_matrix(), ex)
    rep.close("apply_exponential", x.apply_exponential(0.3, v), expm(0.3 * cx) @ v)
    rep.close("apply_exponential_closed_form", x.apply_exponential_closed_form(0.3, v), expm(0.3 * cx) @ v)
    rep.close("apply_exponential_via_krylov", x.apply_exponential_via_krylov(v, 0.3, n), expm(0.3 * cx) @ v)
    rep.close("apply_exponential_via_taylor", x.apply_exponential_via_taylor(v), ex @ v)
    eye = np.eye(n)
    rep.close("get_cayley_transform_rotor = (I + C)⁻¹(I − C)", x.get_cayley_transform_rotor(), np.linalg.solve(eye + cx, eye - cx))
    d = x.determinant()
    if n % 2 == 1:
        rep.true("determinant of an odd skew matrix is zero", d[0] == 0 and x.pfaffian_value() == 0.0, f"{d}")
    else:
        sign, logdet = np.linalg.slogdet(cx)
        rep.true("determinant sign", d[0] == int(sign), f"{d} vs {sign}")
        rep.close("determinant log", d[1], logdet)
        rep.close("pfaffian² = det", x.pfaffian_value() ** 2, np.linalg.det(cx), tol=1e-8)
        pf = x.pfaffian()
        rep.close("pfaffian() = (sign, log|pf|)", pf[0] * math.exp(pf[1]), x.pfaffian_value(), tol=1e-8)
    if n == 4:
        ref = cx[0, 1] * cx[2, 3] - cx[0, 2] * cx[1, 3] + cx[0, 3] * cx[1, 2]
        rep.close("pfaffian_value 4x4 formula", x.pfaffian_value(), ref)
    rep.close("quad_blade_norm_squared of a simple blade", simple.quad_blade_norm_squared(), 0.0)
    rep.true("is_simple_blade(simple)", simple.is_simple_blade() and simple.is_simple_blade_deterministic())
    if n >= 4:
        rep.true("is_simple_blade(random) is false", not x.is_simple_blade() and not x.is_simple_blade_deterministic())
        rep.true("quad_blade_norm_squared(random) > 0", x.quad_blade_norm_squared() > 0.0)
    qab, _ = np.linalg.qr(np.column_stack([a, b]))
    rep.close("project_vector (simple)", simple.project_vector(v), qab @ (qab.T @ v))
    rep.close("rejection_of_vector (simple)", simple.rejection_of_vector(v), v - qab @ (qab.T @ v))
    h = eye - 2.0 * np.outer(v, v) / float(v @ v)
    rep.close("reflect_in_hyperplane", x.reflect_in_hyperplane(v).coefficients_matrix, h @ cx @ h)
    sub = sp.random_subspace(max(1, n // 2), rng)
    pq, _ = np.linalg.qr(sub.basis_matrix)
    r_sub = 2.0 * pq @ pq.T - eye
    rref = x.reflect_in_subspace(sub).coefficients_matrix
    rep.close_projective("reflect_in_subspace = ±R C Rᵀ", rref, r_sub @ cx @ r_sub)
    o = _random_orthogonal(n, rng)
    rep.close("map_using", x.map_using(o).coefficients_matrix, o @ cx @ o.T)
    rep.close("slerp(0)", x.slerp(y, 0.0).coefficients_matrix, cx)
    rep.close("slerp(1)", x.slerp(y, 1.0).coefficients_matrix, cy)
    rhs = cx @ rng.standard_normal(n)
    rep.close("solve_support", cx @ x.solve_support(rhs), rhs)
    xs, ys = x.scale(0.01), y.scale(0.01)
    z = xs.bch_combinator(ys).coefficients_matrix
    rep.close("bch_combinator", expm(z), expm(0.01 * cx) @ expm(0.01 * cy), tol=1e-8)
    planes = x.canonical_plane_list
    rep.close("canonical_plane_list reconstructs C", sum((t * (np.outer(p1, p2) - np.outer(p2, p1)) for p1, p2, t in planes),
                                                     np.zeros((n, n))), cx)
    coord = x.get_canonical_subspaces()
    rep.close("get_canonical_subspaces: coordinate planes reconstruct C",
              sum((sp.bivector_from_subspace(s).coefficients_matrix for s in coord), np.zeros((n, n))), cx)
    for name in ("decompose_to_blades", "get_commuting_subspaces", "get_invariant_subspaces"):
        subs = rep.runs(name, getattr(x, name))
        if subs is None:
            continue
        for s in subs:
            bm = s.basis_matrix
            proj = bm @ np.linalg.pinv(bm)
            rep.close(f"{name}: invariant under C", proj @ cx @ bm, cx @ bm)
    blades = x.decompose_to_blades()
    rec = sum((sp.bivector_from_subspace(s).coefficients_matrix for s in blades), np.zeros((n, n)))
    rep.close("decompose_to_blades reconstructs", rec, cx)
    entries = {(i, j): c for i, j, c in x.enumerate_indexed()}
    rep.true("enumerate_indexed covers the upper triangle", all(abs(entries.get((i, j), 0.0) - cx[i, j]) <= 1e-12
                                                                 for i in range(n) for j in range(i + 1, n)))
    gd = x.get_ga_basis_scalar_dictionary()
    rep.true("get_ga_basis_scalar_dictionary", all(abs(gd.get((i, j), 0.0) - cx[i, j]) <= 1e-12
                                                   for i in range(n) for j in range(i + 1, n)))


# ---------------------------------------------------------------------------------------- affine subspaces
def check_affine(rep: Report, n: int, rng) -> None:
    from ..geometry import AffineSubspace
    from ..spaces.euclidean import EuclideanQuadraticSpace

    if n < 2:
        return
    sp = EuclideanQuadraticSpace.euclidean(n)
    k = max(1, n // 2)
    origin = rng.standard_normal(n)
    basis, _ = np.linalg.qr(rng.standard_normal((n, k)))
    aff = AffineSubspace(origin, sp.subspace(basis))
    proj = basis @ basis.T
    rep.true("ambient_dimension / subspace_dimension", aff.ambient_dimension == n and aff.subspace_dimension == k)
    rep.true("base_space_base", aff.base_space_base is sp)
    p = rng.standard_normal(n)
    pr = origin + proj @ (p - origin)
    rep.close("project", aff.project(p), pr)
    rep.close("distance_to(point)", aff.distance_to(p), float(np.linalg.norm(p - pr)))
    rep.true("contains(projection)", aff.contains(pr))
    rep.true("contains(off point) is false", not aff.contains(pr + (np.eye(n) - proj) @ rng.standard_normal(n)) or k == n)
    loc = aff.to_local_coordinates(p)
    rep.close("to_global_coordinates(to_local_coordinates)", aff.to_global_coordinates(loc), pr)
    lo, hi = loc - 0.1, loc + 0.1
    rep.close("project_clamped inside the box", aff.project_clamped(p, lo, hi), pr)
    clamped = aff.project_clamped(p, loc + 1.0, loc + 2.0)
    rep.close("project_clamped on the box corner", aff.to_local_coordinates(clamped), loc + 1.0)
    t = rng.standard_normal(n)
    rep.close("translate", aff.translate(t).origin, origin + t)
    r = _random_orthogonal(n, rng)
    tr = aff.transform(r, t)
    rep.true("transform maps points", tr.contains(r @ pr + t))
    rep.true("transform maps directions", tr.linear_subspace_base.is_same_span(sp.subspace(r @ basis)))
    if k < n:
        dual = aff.hodge_dual()
        rep.true("hodge_dual: complementary dimension", dual.subspace_dimension == n - k)
        rep.close("hodge_dual: orthogonal directions", basis.T @ dual.linear_subspace_base.basis_matrix,
                  np.zeros((k, n - k)), tol=1e-10)
        rep.true("is_orthogonal_to(hodge_dual)", aff.is_orthogonal_to(dual))
        rep.true("is_parallel_to(translate)", aff.is_parallel_to(aff.translate(t)))
        rep.true("is_parallel_to(dual) is false", not aff.is_parallel_to(dual))
        x = aff.intersection(dual)
        rep.true("intersection with the dual is the origin", x is not None and x.subspace_dimension == 0 and
                 np.allclose(x.origin, origin, atol=1e-9))
        # Parallel distinct flats do not intersect; their distance is the offset normal component.
        off = (np.eye(n) - proj) @ rng.standard_normal(n)
        par = aff.translate(off)
        rep.true("intersection of parallel flats is None", aff.intersection(par) is None)
        rep.close("distance_to(parallel flat)", aff.distance_to(par), float(np.linalg.norm(off)))
        j = aff.join(par)
        rep.true("join dimension", j.subspace_dimension == k + 1)
        rep.true("join contains both", j.contains(origin) and j.contains(origin + off))
    else:
        rep.raises("hodge_dual of a full flat raises", RuntimeError, aff.hodge_dual)
    pts = [origin + basis @ rng.standard_normal(k) for _ in range(k + 3)]
    fit = AffineSubspace.create_from_points(sp, pts, k)
    rep.close("create_from_points origin is the centroid", fit.origin, np.mean(pts, axis=0))
    rep.true("create_from_points contains the points", all(fit.contains(q) for q in pts))
    rep.raises("create_from_points rejects no points", ValueError, lambda: AffineSubspace.create_from_points(sp, [], 1))


# ---------------------------------------------------------------------------------------- PGA
def _plane_contains(blade, point) -> np.ndarray:
    """``Bᵀ (p, 1)``: zero when every hyperplane of the dual (IPNS) blade passes through ``point``."""
    return blade.basis_matrix.T @ np.append(point, 1.0)


def _moved_plane(normal, delta, rot, t):
    """Image of the plane ``n·x + δ = 0`` under ``x ↦ R x + t``."""
    rn = rot @ normal
    return np.append(rn, delta - rn @ t)


def _check_motion(rep: Report, label: str, motor, rot, t, rng, n: int) -> None:
    for _ in range(3):
        normal = rng.standard_normal(n)
        normal /= np.linalg.norm(normal)
        delta = float(rng.standard_normal())
        img = motor.map_vector(np.append(normal, delta))
        rep.close_projective(f"{label}: maps planes", img, _moved_plane(normal, delta, rot, t), tol=1e-9)


def _check_fixes(rep: Report, label: str, motor, points, rng, n: int) -> None:
    """Planes through a fixed point are mapped to planes through it."""
    for q in points:
        normal = rng.standard_normal(n)
        img = motor.map_vector(np.append(normal, -normal @ q))
        rep.close(f"{label}", img @ np.append(q, 1.0), 0.0, tol=1e-9, scale=max(1.0, float(np.linalg.norm(img))))


def _rodrigues(axis, theta) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(axis) / np.linalg.norm(axis) * theta).as_matrix()


def check_pga(rep: Report, n: int, rng) -> None:
    from ..geometry import DualQuaternion, PGaGeometricSpace
    from ..spaces.euclidean import EuclideanQuadraticSpace

    if n < 2:
        return
    pga = PGaGeometricSpace.create(n)
    esp = pga.euclidean_space_base
    eye = np.eye(n)
    rep.true("create(n) spaces", pga.galilean_space_base.dimensions == n + 1 and esp.dimensions == n)
    rep.true("create(euclidean)", PGaGeometricSpace.create(EuclideanQuadraticSpace.euclidean(n)).galilean_space_base.is_galilean)
    rep.close("e0", pga.e0().basis_matrix[:, 0] * np.sign(pga.e0().basis_matrix[-1, 0]), np.eye(n + 1)[:, -1])
    p = rng.standard_normal(n)
    pt = pga.point(p)
    rep.close("point contains its position", _plane_contains(pt, p), np.zeros(n))
    rep.true("point grade", pt.subspace_dimensions == n)
    normal = rng.standard_normal(n)
    normal /= np.linalg.norm(normal)
    delta = float(rng.standard_normal())
    hp = pga.hyper_plane(normal, delta)
    rep.close_projective("hyper_plane vector", hp.basis_matrix[:, 0], np.append(normal, delta))
    d = rng.standard_normal(n)
    ln = pga.line(p, d)
    rep.close("line contains its points", np.concatenate([_plane_contains(ln, p), _plane_contains(ln, p + 2.0 * d)]),
              np.zeros(2 * (n - 1)), tol=1e-9)
    if n == 3:
        rep.true("line_from_plucker", pga.line_from_plucker(d, np.cross(p, d)).is_same_span(ln))
    dirn = pga.direction(d)
    dm = dirn.basis_matrix
    rep.close("direction: planes parallel to d", (dm[:n, :].T @ d), np.zeros(dm.shape[1]), tol=1e-9)
    rep.true("ideal_line", pga.ideal_line(normal).is_same_span(pga.galilean_space_base.subspace(
        np.column_stack([np.append(normal, 0.0), np.eye(n + 1)[:, -1]]))))
    attitude = esp.subspace(rng.standard_normal((n, max(1, n - 1))))
    fl = pga.flat(p, attitude)
    rep.close("flat contains its centre", _plane_contains(fl, p), np.zeros(fl.subspace_dimensions))
    rep.close("flat contains centre + attitude", _plane_contains(fl, p + attitude.basis_matrix[:, 0]),
              np.zeros(fl.subspace_dimensions), tol=1e-9)
    pts = [rng.standard_normal(n) for _ in range(min(n, 3))]
    ffp = pga.flat_from_points(esp, *pts)
    rep.close("flat_from_points contains the points", np.concatenate([_plane_contains(ffp, q) for q in pts]),
              np.zeros(ffp.subspace_dimensions * len(pts)), tol=1e-8)
    # Primal (dual-of-dual) elements: Euclidean orthogonal complements.
    rep.close_projective("dual_point ∝ (p, 1)", pga.dual_point(p).basis_matrix[:, 0], np.append(p, 1.0))
    rep.close_projective("dual_direction ∝ (d, 0)", pga.dual_direction(d).basis_matrix[:, 0], np.append(d, 0.0))
    dhp = pga.dual_hyper_plane(normal, delta)
    rep.close("dual_hyper_plane ⟂ (n, δ)", dhp.basis_matrix.T @ np.append(normal, delta), np.zeros(n))
    dln = pga.dual_line(p, d)
    rep.true("dual_line spans (p,1), (d,0)", dln.is_same_span(pga.galilean_space_base.subspace(
        np.column_stack([np.append(p, 1.0), np.append(d, 0.0)]))))
    rep.true("dual_flat grade", pga.dual_flat(p, attitude).subspace_dimensions == attitude.subspace_dimensions + 1)

    # Versors against Euclidean rigid motions.
    t = rng.standard_normal(n)
    _check_motion(rep, "translation", pga.translation(t), eye, t, rng, n)
    q2 = rng.standard_normal(n)
    _check_motion(rep, "translation_from_points", pga.translation_from_points(p, q2), eye, q2 - p, rng, n)
    href = eye - 2.0 * np.outer(normal, normal)
    _check_motion(rep, "hyper_plane_reflection", pga.hyper_plane_reflection(normal, delta), href, -2.0 * delta * normal, rng, n)
    rep.close("reflection(hyper_plane) = hyper_plane_reflection", pga.reflection(hp).get_isometry_matrix(),
              pga.hyper_plane_reflection(normal, delta).get_isometry_matrix())
    _check_motion(rep, "point_reflection", pga.point_reflection(p), -eye, 2.0 * p, rng, n)
    o = _random_orthogonal(n, rng)
    if np.linalg.det(o) < 0:
        o[:, 0] *= -1
    _check_motion(rep, "euclidean_rotation", pga.euclidean_rotation(o), o, np.zeros(n), rng, n)
    tg = t - (t @ normal) * normal
    _check_motion(rep, "glide_reflection", pga.glide_reflection(normal, delta, tg), href, -2.0 * delta * normal + tg, rng, n)
    rep.raises("glide_reflection rejects a non-parallel translation", ValueError,
               lambda: pga.glide_reflection(normal, delta, normal + tg))
    nb = rng.standard_normal(n)
    nb /= np.linalg.norm(nb)
    db = float(rng.standard_normal())
    for lbl, nbv in (("generic", nb), ("anti-parallel", -normal)):
        mot = pga.motor_to_align_planes(normal, delta, nbv, db)
        rep.close_projective(f"motor_to_align_planes ({lbl})", mot.map_vector(np.append(normal, delta)), np.append(nbv, db))
        rep.true(f"motor_to_align_planes ({lbl}) is proper", np.linalg.det(mot.get_isometry_matrix()) > 0)
    m_a, m_b = pga.translation(t), pga.translation(2.0 * t)
    rep.close("motor_interpolate(½) of translations", pga.motor_interpolate(m_a, m_b, 0.5).get_isometry_matrix(),
              pga.translation(1.5 * t).get_isometry_matrix())
    rep.true("motor_interpolate endpoints", pga.motor_interpolate(m_a, m_b, 0.0) is m_a and pga.motor_interpolate(m_a, m_b, 1.0) is m_b)
    if n in (2, 3):
        # A 2-blade of the (n+1)-dimensional algebra: a point in 2D, a line in 3D (rotation about it).
        blade = (pga.point(p) if n == 2 else pga.line(p, d)).with_scaled_weight(0.3)
        mb = pga.motor_from_bivector(blade)
        rep.true("motor_from_bivector is a proper isometry", pga.galilean_space_base.is_metric_isometry(mb.get_isometry_matrix()))
        _check_fixes(rep, "motor_from_bivector fixes its axis", mb, [p] if n == 2 else [p, p + d], rng, n)
        back = rep.runs("bivector_from_motor", lambda: pga.bivector_from_motor(mb))
    else:
        rep.raises("motor_from_bivector rejects a non-2-blade", ValueError, lambda: pga.motor_from_bivector(pga.point(p)))
        back = None
    if back is not None:
        rep.close("motor_from_bivector(bivector_from_motor(M)) = M", pga.motor_from_bivector(back).get_isometry_matrix(),
                  mb.get_isometry_matrix(), tol=1e-8)
    if n == 2:
        th = float(rng.uniform(-3, 3))
        rot2 = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        _check_motion(rep, "euclidean_rotation_around_point_2d", pga.euclidean_rotation_around_point_2d(p, th), rot2,
                      p - rot2 @ p, rng, n)
        rep.raises("3D-only member rejects 2D", RuntimeError, lambda: pga.euclidean_rotation_around_axis_3d(p, d, 0.3))
    if n == 3:
        th = float(rng.uniform(-3, 3))
        rr = _rodrigues(d, th)
        _check_motion(rep, "euclidean_rotation_around_axis_3d", pga.euclidean_rotation_around_axis_3d(p, d, th), rr,
                      p - rr @ p, rng, n)
        dist = float(rng.standard_normal())
        _check_motion(rep, "screw_motion_3d", pga.screw_motion_3d(p, d, th, dist), rr,
                      p - rr @ p + dist * d / np.linalg.norm(d), rng, n)
        u = d / np.linalg.norm(d)
        rl = 2.0 * np.outer(u, u) - eye
        _check_motion(rep, "line_reflection_3d", pga.line_reflection_3d(p, d), rl, p - rl @ p, rng, n)
        quat = rng.standard_normal(4)
        rq = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        _check_motion(rep, "euclidean_rotation_from_quaternion_3d", pga.euclidean_rotation_from_quaternion_3d(quat), rq,
                      np.zeros(3), rng, n)
        dq = DualQuaternion.from_rotation_translation(quat, t)
        _check_motion(rep, "motor_from_dual_quaternion_3d", pga.motor_from_dual_quaternion_3d(dq), rq, t, rng, n)
        target = rng.standard_normal(3)
        up = rng.standard_normal(3)
        f = (target - p) / np.linalg.norm(target - p)
        r_ = np.cross(f, up)
        r_ /= np.linalg.norm(r_)
        u_ = np.cross(r_, f)
        _check_motion(rep, "motor_look_at_3d", pga.motor_look_at_3d(p, target, up), np.column_stack([r_, u_, -f]), p, rng, n)
        rep.raises("motor_look_at_3d rejects up ∥ forward", ValueError, lambda: pga.motor_look_at_3d(p, target, target - p))
    elif n != 3:
        rep.raises("line_from_plucker is 3D-only", RuntimeError, lambda: pga.line_from_plucker(d, d))


# ---------------------------------------------------------------------------------------- CGA decoding
_KINDS = ("direction", "flat", "tangent", "round")
_PARTS = ("weight", "center", "squared_radius", "vga_attitude", "vga_normal", "cga_attitude", "cga_normal")


def _component(comps, part: str):
    if part == "weight":
        return comps.get_weight()
    if part == "center":
        return comps.center
    if part == "squared_radius":
        return comps.squared_radius
    return getattr(comps, f"get_{part}")()


def _same(rep: Report, label: str, actual, expected) -> None:
    if hasattr(expected, "basis_matrix"):
        rep.true(label, actual.is_same_subspace(expected) or actual.is_same_span(expected) and
                 abs(abs(actual.weight) - abs(expected.weight)) <= 1e-9 * max(1.0, abs(expected.weight)) and
                 np.sign(actual.weight) == np.sign(expected.weight),
                 f"{actual} vs {expected}")
    else:
        rep.close(label, actual, expected, tol=1e-8)


def _cga_blades(cga, enc: str, m: int, rng):
    """(kind, blade, center, squared radius) samples for one encoding."""
    esp = cga.euclidean_space_base
    k = max(1, m - 1)
    att = esp.subspace(rng.standard_normal((m, k)))
    c = rng.standard_normal(m)
    r2 = float(rng.uniform(0.5, 2.0))
    w = float(rng.uniform(0.5, 2.0))
    out = [("direction", getattr(cga, f"{enc}_direction")(att, w), None, None),
           ("flat", getattr(cga, f"{enc}_flat")(c, att, w), c, None),
           ("tangent", getattr(cga, f"{enc}_tangent")(c, att, w), c, 0.0),
           ("round", getattr(cga, f"{enc}_round")(c, att, r2, w), c, r2),
           ("round", getattr(cga, f"{enc}_round")(c, att, -r2, w), c, -r2)]
    return out


def check_cga_decode(rep: Report, n: int, rng) -> None:
    from ..geometry import CanonicalCGaGeometricSpace, WittCGaGeometricSpace

    m = n
    if m < 2 or m > 6:
        return
    for cls in (CanonicalCGaGeometricSpace, WittCGaGeometricSpace):
        cga = cls.create(m)
        tag = cls.__name__.replace("GeometricSpace", "")
        for enc in ("ipns", "opns"):
            for kind, blade, center, r2 in _cga_blades(cga, enc, m, rng):
                lbl = f"{tag} {enc}_{kind}"
                comps = rep.runs(f"{lbl}: decode", lambda: getattr(cga, f"decode_{enc}_{kind}")(blade))
                if comps is None:
                    continue
                rep.true(f"{lbl}: kind", getattr(comps, f"is_{kind}"))
                rep.true(f"{lbl}: get_{enc}_blade_kind", getattr(cga, f"get_{enc}_blade_kind")(blade) == comps.kind)
                rep.true(f"{lbl}: is_{enc}_{kind}", getattr(cga, f"is_{enc}_{kind}")(blade))
                if center is not None and kind != "flat":
                    rep.close(f"{lbl}: decoded centre", comps.center, center, tol=1e-8)
                if center is not None and kind == "flat":
                    rep.true(f"{lbl}: contains its centre", getattr(cga, f"{enc}_flat_contains_point")(blade, center))
                if r2 is not None:
                    rep.close(f"{lbl}: decoded squared radius", comps.squared_radius, r2, tol=1e-8)
                full = rep.runs(f"{lbl}: decode_{enc}_blade", lambda: getattr(cga, f"decode_{enc}_blade")(blade))
                if full is not None:
                    rep.true(f"{lbl}: decode_{enc}_blade agrees", full.is_same_as(comps))
                for part in _PARTS:
                    for name in (f"decode_{enc}_{kind}_{part}", f"decode_{enc}_blade_{part}"):
                        fn = getattr(cga, name, None)
                        if fn is None:
                            continue
                        val = rep.runs(f"{lbl}: {name}", lambda fn=fn: fn(blade))
                        if val is not None:
                            _same(rep, f"{lbl}: {name}", val, _component(comps, part))
                if hasattr(cga, f"decode_{kind}_weight"):
                    rep.close(f"{lbl}: decode_{kind}_weight", getattr(cga, f"decode_{kind}_weight")(blade), comps.get_weight(),
                              tol=1e-8)
                rep.close(f"{lbl}: decode_blade_weight", cga.decode_blade_weight(blade), comps.get_weight(), tol=1e-8)
                for name in (f"normalize_{enc}_{kind}", f"normalize_{kind}", f"normalize_{enc}_blade", "normalize_blade"):
                    nb = rep.runs(f"{lbl}: {name}", lambda name=name: getattr(cga, name)(blade))
                    if nb is None:
                        continue
                    nc = getattr(cga, f"decode_{enc}_{kind}")(nb)
                    rep.close(f"{lbl}: {name} has unit weight", abs(nc.get_weight()), 1.0, tol=1e-8)
                    rep.true(f"{lbl}: {name} is the same {kind}",
                             getattr(cga, f"is_same_{enc}_{kind}")(nb, blade, normalize_attitudes=True, tolerance=1e-8))
                for name in (f"is_same_{enc}_{kind}", f"is_same_{enc}_blade"):
                    fn = getattr(cga, name)
                    rep.true(f"{lbl}: {name}(b, b)", fn(blade, blade))
                    rep.true(f"{lbl}: {name}(b, 2b) with normalization",
                             fn(blade, blade.with_scaled_weight(2.0), normalize_attitudes=True, tolerance=1e-8))
                    rep.true(f"{lbl}: {name}(b, 2b) without normalization is false",
                             not fn(blade, blade.with_scaled_weight(2.0), tolerance=1e-8))
                if center is not None:
                    shift = rng.standard_normal(m)
                    moved = cga.translation(shift).map_subspace(blade)
                    rep.true(f"{lbl}: is_same_{enc}_{kind} detects a translation",
                             not getattr(cga, f"is_same_{enc}_{kind}")(blade, moved, normalize_attitudes=True, tolerance=1e-8))
                if kind in ("flat", "round") and hasattr(cga, f"decode_{enc}_{kind}_simplex_points"):
                    sp_pts = rep.runs(f"{lbl}: simplex points", lambda: getattr(cga, f"decode_{enc}_{kind}_simplex_points")(blade))
                    if sp_pts is not None and (kind == "flat" or r2 > 0):
                        dist = getattr(cga, f"{enc}_{kind}_distance_to_point")
                        rep.close(f"{lbl}: simplex points lie on the blade",
                                  [dist(blade, q) for q in sp_pts], np.zeros(len(sp_pts)), tol=1e-8)
            # Hyperspheres and hyperplanes.
            c = rng.standard_normal(m)
            r2 = float(rng.uniform(0.5, 2.0))
            nrm = rng.standard_normal(m)
            nrm /= np.linalg.norm(nrm)
            dist = float(rng.standard_normal())
            if enc == "ipns":
                hs = cga.ipns_hyper_sphere(c, r2)
                hp = cga.ipns_hyper_plane(nrm, dist)
            else:
                hs = cga.opns_round(c, cga.euclidean_space_base.pseudoscalar(), r2)
                hp = cga.opns_flat(dist * nrm, cga.euclidean_space_base.vector(nrm).ga_dual())
            rep.true(f"{tag} {enc}_hyper_sphere predicate", getattr(cga, f"is_{enc}_hyper_sphere")(hs))
            rep.true(f"{tag} {enc}_hyper_plane predicate", getattr(cga, f"is_{enc}_hyper_plane")(hp))
            hc = getattr(cga, f"decode_{enc}_hyper_sphere")(hs)
            rep.close(f"{tag} decode_{enc}_hyper_sphere centre", hc.center, c, tol=1e-8)
            rep.close(f"{tag} decode_{enc}_hyper_sphere squared radius", hc.squared_radius, r2, tol=1e-8)
            for part in _PARTS:
                fn = getattr(cga, f"decode_{enc}_hyper_sphere_{part}", None)
                if fn is not None:
                    _same(rep, f"{tag} decode_{enc}_hyper_sphere_{part}", fn(hs), _component(hc, part))
            cs = getattr(cga, f"decode_{enc}_hyper_sphere_center_and_squared_radius")(hs)
            rep.close(f"{tag} decode_{enc}_hyper_sphere_center_and_squared_radius", np.append(cs[0], cs[1]), np.append(c, r2), tol=1e-8)
            wc = getattr(cga, f"decode_{enc}_hyper_sphere_weight_and_center")(hs)
            rep.close(f"{tag} decode_{enc}_hyper_sphere_weight_and_center", np.append(wc[0], wc[1]),
                      np.append(hc.get_weight(), c), tol=1e-8)
            rc = getattr(cga, f"decode_{enc}_round_center_and_squared_radius")(hs)
            rep.close(f"{tag} decode_{enc}_round_center_and_squared_radius", np.append(rc[0], rc[1]), np.append(c, r2), tol=1e-8)
            pc = getattr(cga, f"decode_{enc}_hyper_plane")(hp)
            rep.close(f"{tag} decode_{enc}_hyper_plane centre", pc.center, dist * nrm, tol=1e-8)
            for part in _PARTS:
                fn = getattr(cga, f"decode_{enc}_hyper_plane_{part}", None)
                if fn is not None:
                    _same(rep, f"{tag} decode_{enc}_hyper_plane_{part}", fn(hp), _component(pc, part))
        ev = cga.euclidean_space_base.vector(nrm)
        vd = rep.runs(f"{tag} decode_vga_direction", lambda: cga.decode_vga_direction(cga.euclidean_subspace(ev)))
        if vd is not None:
            rep.true(f"{tag} decode_vga_direction", vd.is_direction and vd.get_vga_attitude().is_same_subspace(ev))


SECTIONS: dict[str, Callable[[Report, int, object], None]] = {
    "spaces": check_spaces,
    "subspaces": check_subspaces,
    "bivectors": check_bivectors,
    "regressions": check_regressions,
    "converters": check_converters,
    "grassmann-bivector": check_grassmann_bivector,
    "affine": check_affine,
    "pga": check_pga,
    "cga-decode": check_cga_decode,
}


def run(min_dimensions: int = 2, max_dimensions: int = 8, seed: int = 42, sections=None, verbose: bool = True) -> Report:
    """Run the sections for every dimension; returns the :class:`Report` (``report.failures``)."""
    rep = Report()
    for n in range(max(2, min_dimensions), max_dimensions + 1):
        for name, fn in SECTIONS.items():
            if sections and name not in sections:
                continue
            rep.section, rep.dimensions = name, n
            before = len(rep.failures)
            rng = np.random.default_rng([seed, n, sum(map(ord, name))])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                try:
                    fn(rep, n, rng)
                except Exception as e:  # noqa: BLE001 - a crash is a failure of the section
                    rep.fail("section crashed", f"{type(e).__name__}: {e}")
            if verbose:
                for f in rep.failures[before:]:
                    print(f"{f[0]} n={f[1]}: {f[2]}: {f[3]}")
    if verbose:
        print(f"api-coverage: {rep.checks} checks, {len(rep.failures)} failures")
    return rep


__all__ = ["Report", "SECTIONS", "run", "test_spaces"]
