"""Port of the shared ``FactorizeIsometryIntoReflections`` kernel (C# ``GrassmannSpace`` and
``CanonicalQuadraticSpace`` carry the same sequential loop; with η = 1 they agree bit for bit).

The loops are kept sequential on purpose: the summation order is part of the C# contract that the
cross-representation benchmarks check bit for bit.
"""

from __future__ import annotations

import math

import numpy as np

MACHINE_EPSILON = 2.220446049250313e-16


def factorize_isometry_into_reflections(a: np.ndarray, eta: np.ndarray, dim: int) -> list[np.ndarray]:
    """Port of ``FactorizeIsometryIntoReflections``: Householder-style reduction of a ``diag(η)``
    isometry to the identity, returning the unit normals (in application order). ``a`` is modified."""
    if not np.all(np.isfinite(a)):
        raise ValueError("Matrix contains NaN or infinity.")
    order = [i for i in range(dim) if eta[i] != 0.0]
    non_radical_count = len(order)
    order += [i for i in range(dim) if eta[i] == 0.0]
    reflections: list[np.ndarray] = []
    align_tolerance = 8.0 * MACHINE_EPSILON * dim
    null_tolerance = 64.0 * MACHINE_EPSILON * dim

    def build_unit_normal(t: int, head_value: float, metric_norm_sq: float) -> np.ndarray:
        j = order[t]
        inv = 1.0 / math.sqrt(abs(metric_norm_sq))
        normal = np.zeros(dim)
        normal[j] = head_value * inv
        for r in range(t + 1, dim):
            i = order[r]
            normal[i] = a[i, j] * inv
        return normal

    def apply_reflection(t: int, normal: np.ndarray, normal_metric_sq: float) -> None:
        # Vectorised across the columns; each column still accumulates its overlap row by row in
        # the C# order and is updated with the same products, so the result is bit-identical to the
        # former triple loop (O(n³) interpreted steps per factorisation, now O(n²)).
        factor = -2.0 / normal_metric_sq
        rows = order[t:]
        cols = np.asarray(order[t:])
        overlap = np.zeros(cols.shape[0])
        for i in rows:
            d = eta[i]
            if d == 0.0:
                continue
            p = normal[i] * a[i, cols]
            overlap = overlap + p if d > 0.0 else overlap + (-p)
        active = overlap != 0.0
        if not np.any(active):
            return
        cols = cols[active]
        tau = factor * overlap[active]
        for i in rows:
            a[i, cols] = a[i, cols] + tau * normal[i]

    def snap_column_to_unit(t: int) -> None:
        j = order[t]
        a[:, j] = 0.0
        a[j, j] = 1.0
        for rc in range(t + 1, dim):
            a[j, order[rc]] = 0.0

    for t in range(non_radical_count):
        j = order[t]
        vj = a[j, j]
        eta_j = eta[j]
        tail_metric = 0.0
        tail_euclid = 0.0
        for r in range(t + 1, dim):
            i = order[r]
            vi = a[i, j]
            vi2 = vi * vi
            tail_euclid += vi2
            d = eta[i]
            if d > 0.0:
                tail_metric += vi2
            elif d < 0.0:
                tail_metric -= vi2
        dj = -eta_j * tail_metric / (vj + 1.0) if vj > 0.0 else vj - 1.0
        diff_euclid_sq = dj * dj + tail_euclid
        v_norm = math.sqrt(vj * vj + tail_euclid)
        if math.sqrt(diff_euclid_sq) <= align_tolerance * max(1.0, v_norm):
            snap_column_to_unit(t)
            continue
        diff_metric = eta_j * dj * dj + tail_metric
        sj = -eta_j * tail_metric / (vj - 1.0) if vj < 0.0 else vj + 1.0
        sum_euclid_sq = sj * sj + tail_euclid
        sum_metric = eta_j * sj * sj + tail_metric
        difference_usable = abs(diff_metric) > null_tolerance * diff_euclid_sq
        sum_usable = abs(sum_metric) > null_tolerance * sum_euclid_sq
        if not difference_usable and not sum_usable:
            scale = float(np.max(np.abs(a)))
            if scale * scale * MACHINE_EPSILON > 1.0:
                raise RuntimeError(
                    f"Cannot decompose isometry: its condition number (about {scale * scale:.1e}) exceeds "
                    "1/ε, so it cannot be factorized into reflections in double precision."
                )
            raise RuntimeError(
                "Cannot decompose isometry: a column is mapped (numerically) onto a null direction; input is not a metric isometry."
            )
        use_difference = difference_usable and (
            not sum_usable or abs(diff_metric) >= 0.5 * diff_euclid_sq or abs(diff_metric) >= abs(sum_metric)
        )
        if use_difference:
            normal = build_unit_normal(t, dj, diff_metric)
            apply_reflection(t, normal, float(np.sign(diff_metric)))
            reflections.append(normal)
        else:
            normal1 = build_unit_normal(t, sj, sum_metric)
            apply_reflection(t, normal1, float(np.sign(sum_metric)))
            reflections.append(normal1)
            normal2 = np.zeros(dim)
            normal2[j] = 1.0
            apply_reflection(t, normal2, eta_j)
            reflections.append(normal2)
        snap_column_to_unit(t)

    radical_tolerance = math.sqrt(MACHINE_EPSILON)
    for t in range(non_radical_count, dim):
        j = order[t]
        col = a[:, j]
        norm_sq = float(np.sum(col * col))
        delta = col.copy()
        delta[j] -= 1.0
        if math.sqrt(float(np.sum(delta * delta))) > radical_tolerance * max(1.0, math.sqrt(norm_sq)):
            raise RuntimeError(
                "Cannot decompose isometry: it does not fix the radical (null) subspace pointwise; such maps are not products of reflections."
            )
    return reflections
