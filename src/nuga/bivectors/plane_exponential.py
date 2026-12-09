"""Port of ``Bivectors/PlaneExponential.cs``: the exponential of a 2-blade generator in any metric.

For a plane span(u, v) with metric Gram entries g11, g12, g22 and blade weight w, ``analyze``
classifies exp(L) as the identity, a product of two reflections (normals given as (u, v)
coefficients) or the closed form ``I + F1·L + F2·L²`` for (nearly) null planes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from ..kernels import utils as U

NEAR_NULL_PLANE_RATIO = 1.0 / 32.0


class PlaneExponentialKind(Enum):
    IDENTITY = 0
    REFLECTION_PAIR = 1
    CLOSED_FORM = 2


@dataclass(frozen=True)
class PlaneExponential:
    kind: PlaneExponentialKind
    n1u: float = 0.0
    n1v: float = 0.0
    n2u: float = 0.0
    n2v: float = 0.0
    f1: float = 0.0
    f2: float = 0.0

    @staticmethod
    def analyze(g11: float, g12: float, g22: float, euclidean_scale: float, metric_entry_scale: float, weight: float) -> "PlaneExponential":
        if not all(math.isfinite(x) for x in (g11, g12, g22, weight)):
            raise ValueError("Bivector basis or weight is not finite.")
        if weight == 0.0 or not euclidean_scale > 0.0:
            return PlaneExponential(PlaneExponentialKind.IDENTITY)

        det = U.determinant_2x2_symmetric(g11, g22, g12)
        elliptic = det > 0.0
        mean = 0.5 * (g11 + g22)
        radius = math.hypot(0.5 * (g11 - g22), g12)
        pivot_first = mean >= 0.0
        lambda_p = mean + radius if pivot_first else mean - radius

        if not abs(lambda_p) > NEAR_NULL_PLANE_RATIO * metric_entry_scale * euclidean_scale:
            phi = abs(weight) * math.sqrt(abs(det))
            f1 = U.sinc(phi) if elliptic else U.sinhc(phi)
            half = U.sinc(0.5 * phi) if elliptic else U.sinhc(0.5 * phi)
            f2 = 0.5 * half * half
            if not math.isfinite(f1) or not math.isfinite(f2):
                raise ValueError("exp of the bivector overflows double precision.")
            return PlaneExponential(PlaneExponentialKind.CLOSED_FORM, f1=f1, f2=f2)

        theta = 0.5 * math.atan2(2.0 * g12, g11 - g22)
        s, c = math.sin(theta), math.cos(theta)
        if pivot_first:
            pu, pv, qu, qv, orientation = c, s, -s, c, 1.0
        else:
            pu, pv, qu, qv, orientation = -s, c, c, s, -1.0

        r_p = math.sqrt(abs(lambda_p))
        sigma_p = 1.0 if lambda_p > 0.0 else -1.0
        half_angle = 0.25 * orientation * weight * math.sqrt(abs(det))
        if elliptic:
            ch = math.cos(half_angle)
            sc = U.sinc(half_angle)
        else:
            try:
                ch = U.cs_cosh(half_angle)
            except OverflowError:
                ch = math.inf
            sc = U.sinhc(half_angle)

        kappa = sigma_p * 0.25 * orientation * weight * r_p * sc
        head_u = ch * pu / r_p
        head_v = ch * pv / r_p
        n1u = head_u - kappa * qu
        n1v = head_v - kappa * qv
        n2u = head_u + kappa * qu
        n2v = head_v + kappa * qv
        if not all(math.isfinite(x) for x in (n1u, n1v, n2u, n2v)):
            raise ValueError("exp of the bivector overflows double precision.")
        return PlaneExponential(PlaneExponentialKind.REFLECTION_PAIR, n1u, n1v, n2u, n2v)
