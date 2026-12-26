"""Port of ``CanonicalCGaGeometricSpace``: CGA over a diagonal Minkowski space ``(e_1..e_n, e_+, e_-)``.

Encodes and decodes CGA blades (OPNS and IPNS) and builds CGA versors. Decoding follows
Table 14.1 of Dorst, Fontijne and Mann, using the invariants ``∞ ∧ X`` and ``∞ ⌋ X``.
The basis layout is ``e_o = ½(e_- - e_+)`` and ``e_∞ = e_+ + e_-``.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ..similitudes.canonical import CanonicalSimilitude
from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..subspaces.canonical import CanonicalSubspace
from . import _rates, _rounds
from ._vectors import (DualQuaternion, angle as _angle, quaternion as as_quaternion, quaternion_rotation_matrix,
                       rotation_translation, vec)
from .cga_components import CanonicalCGaBladeComponents
from ._rates import has_rates, plain, weighted, with_rates
from .enums import CGaBladeEncoding, CGaBladeKind
from .motions import RigidVelocity
from .pga import EuclideanMotion

from ..kernels.utils import INV_SQRT2 as _INV_SQRT2   # A28: single kernel constant
DEFAULT_TOLERANCE = 1e-12  # Float64Utils.DefaultTolerance


class CenterAndSquaredRadius(NamedTuple):
    """C# ``(Center, SquaredRadius)`` tuple."""

    center: np.ndarray
    squared_radius: float


class WeightAndCenter(NamedTuple):
    """C# ``(Weight, Center)`` tuple."""

    weight: float
    center: np.ndarray


def _array(v):
    """A vector as an array. A vector with rates stays as it is."""
    return v if has_rates(v) else np.asarray(v, dtype=float)


def _is_even(k: int) -> bool:
    return k % 2 == 0


@with_rates("cga")
class _CGaGeometricSpaceCore:
    """Shared CGA encoder/decoder logic; subclasses fix the coordinate layout.

    The defaults implement the canonical layout ``(e_1..e_n, e_+, e_-)``. ``WittCGaGeometricSpace``
    overrides the layout hooks (``_eo_coefficient``, ``_euclidean_coordinates``, the column writers and
    the encoders that write coordinates directly).
    """

    _components = CanonicalCGaBladeComponents

    # ------------------------------------------------------------------ construction
    @classmethod
    def create(cls, base=None, euclidean_space_base=None) -> "CanonicalCGaGeometricSpace":
        """``create(n)``, ``create(euclidean_space)``, ``create(minkowski_space)`` or ``create(minkowski, euclidean)``."""
        if isinstance(base, (int, np.integer)):
            return cls(CanonicalQuadraticSpace.minkowski(int(base) + 2), EuclideanQuadraticSpace.euclidean(int(base)))
        if isinstance(base, EuclideanQuadraticSpace):
            return cls(CanonicalQuadraticSpace.minkowski(base.dimensions + 2), base)
        if euclidean_space_base is None:
            euclidean_space_base = EuclideanQuadraticSpace.euclidean(base.dimensions - 2)
        return cls(base, euclidean_space_base)

    def __init__(self, minkowski_space_base: CanonicalQuadraticSpace, euclidean_space_base: EuclideanQuadraticSpace) -> None:
        if not minkowski_space_base.is_minkowski:
            raise RuntimeError("Quadratic space has a non-Minkowski signature.")
        if minkowski_space_base.dimensions - 2 != euclidean_space_base.dimensions:
            raise RuntimeError("Minkowski space dimensions must be Euclidean dimensions + 2.")
        self.minkowski_space_base = minkowski_space_base
        self.euclidean_space_base = euclidean_space_base
        dim = minkowski_space_base.dimensions
        self._e_plus_index = dim - 2
        self._e_minus_index = dim - 1
        ei = np.zeros(dim)
        ei[dim - 2] = ei[dim - 1] = 1.0
        self._cga_ei_neg_vector = -ei
        eo = np.zeros(dim)
        eo[dim - 2], eo[dim - 1] = -0.5, 0.5
        self._cga_eo_vector = eo
        self._cga_eo_neg_vector = -eo
        self._cga_ei = minkowski_space_base.vector(ei)

    @property
    def tolerances(self):
        return self.minkowski_space_base.tolerances

    @property
    def _dim(self) -> int:
        return self.minkowski_space_base.dimensions

    @property
    def _space(self) -> CanonicalQuadraticSpace:
        return self.minkowski_space_base

    # ------------------------------------------------------------------ layout hooks
    def _eo_coefficient(self, v) -> float:
        """The ``e_o`` coefficient of a CGA vector: ``v₋ - v₊``."""
        return v[self._e_minus_index] - v[self._e_plus_index]

    def _euclidean_rows(self) -> slice:
        """The rows of the Euclidean coordinates."""
        return slice(0, self.euclidean_space_base.dimensions)

    def _euclidean_coordinates(self, v) -> np.ndarray:
        return np.asarray(v, dtype=float)[: self.euclidean_space_base.dimensions]

    # ------------------------------------------------------------------ basic blades
    def get_cga_euclidean_part(self, cga_blade: CanonicalSubspace):
        """The first ``n`` rows of the basis, re-orthonormalized in the Euclidean metric."""
        if cga_blade.subspace_dimensions == 0:
            return self.euclidean_space_base.scalar(cga_blade.weight)
        n = self.euclidean_space_base.dimensions
        basis = np.array(cga_blade.basis_matrix[:n, :], copy=True)
        return self.euclidean_space_base.subspace(basis, cga_blade.weight, assume_orthonormal=False)

    def eo(self, weight: float = 1.0) -> CanonicalSubspace:
        v = np.zeros(self._dim)
        v[-2], v[-1] = -0.5, 0.5
        return self._space.vector(v, weight=weight)

    def ei(self, weight: float = 1.0) -> CanonicalSubspace:
        v = np.zeros(self._dim)
        v[-2] = v[-1] = 1.0
        return self._space.vector(v, weight=weight)

    def euclidean_pseudoscalar(self, weight: float = 1.0) -> CanonicalSubspace:
        dim = self._dim
        basis = np.zeros((dim, dim - 2))
        basis[: dim - 2, :] = np.eye(dim - 2)
        return CanonicalSubspace(self._space, basis, weight, True)

    def euclidean_subspace(self, euclidean_direction, set_unit_weight: bool = False) -> CanonicalSubspace:
        """Embeds a Euclidean blade: its basis goes into the first ``n`` rows."""
        basis_e = euclidean_direction.basis_matrix
        k = basis_e.shape[1]
        weight = 1.0 if set_unit_weight else euclidean_direction.weight
        if k == 0:
            return self._space.scalar(weight)
        m = np.zeros((self._dim, k))
        m[: basis_e.shape[0], :] = basis_e
        return self._space.subspace(m, weight, assume_orthonormal=True)

    def point(self, vga_point, weight: float = 1.0) -> CanonicalSubspace:
        """The null vector ``p + e_o + ½|p|² e_∞``."""
        dim = self._dim
        n_euclid = dim - 2
        p = vec(vga_point)
        if p.shape[0] != n_euclid:
            raise ValueError(f"Point dimension must be {n_euclid} to match the Euclidean subspace of this Minkowski space.")
        q = np.zeros(dim)
        q[:n_euclid] = p
        norm_sq = 0.0
        for i in range(n_euclid):
            norm_sq += p[i] * p[i]
        q[dim - 2] = -0.5 + 0.5 * norm_sq
        q[dim - 1] = 0.5 + 0.5 * norm_sq
        return self._space.vector(q, weight=weight)

    def ipns_hyper_plane(self, normal, distance: float, weight: float = 1.0) -> CanonicalSubspace:
        """``π = n + δ e_∞``: the points with ``n·x = δ``."""
        if normal is None:
            raise ValueError("normal")
        dim = self._dim
        n_euc = dim - 2
        nv = vec(normal)
        if nv.shape[0] != n_euc:
            raise ValueError(f"Normal dimension must be {n_euc}.")
        if not math.isfinite(distance):
            raise ValueError("Distance must be finite.")
        v = np.zeros(dim)
        v[:n_euc] = nv
        v[n_euc] = distance
        v[n_euc + 1] = distance
        return self._space.vector(v, weight=weight)

    def opns_round_seed(self, p, squared_radius: float, weight: float = 1.0) -> CanonicalSubspace:
        """``S = p + e_o + ½(|p|² + ρ²) e_∞``."""
        dim = self._dim
        n_euclid = dim - 2
        pv = vec(p)
        if pv.shape[0] != n_euclid:
            raise ValueError(f"Point dimension must be {n_euclid} to match the Euclidean subspace of this Minkowski space.")
        v = np.zeros(dim)
        v[:n_euclid] = pv
        p_sq = 0.0
        for i in range(n_euclid):
            p_sq += pv[i] * pv[i]
        v[dim - 2] = 0.5 * (p_sq - 1.0) + 0.5 * squared_radius
        v[dim - 1] = 0.5 * (p_sq + 1.0) + 0.5 * squared_radius
        return self._space.vector(v, weight=weight)

    # ------------------------------------------------------------------ OPNS encoders
    def opns_direction(self, attitude, weight: float = 1.0) -> CanonicalSubspace:
        """``E ∧ e_∞`` (Table 14.1: ``∞∧X = 0``, ``∞⌋X = 0``)."""
        dim = self._dim
        n_euc = dim - 2
        k = attitude.subspace_dimensions
        m = np.zeros((dim, k + 1))
        m[:n_euc, :k] = attitude.basis_matrix[:n_euc, :]
        m[dim - 2, k] = _INV_SQRT2
        m[dim - 1, k] = _INV_SQRT2
        return self._space.subspace(m, weight * attitude.weight * math.sqrt(2.0), assume_orthonormal=True)

    def opns_flat_from_points(self, euclidean_space_base: EuclideanQuadraticSpace, *points) -> CanonicalSubspace:
        attitude, center = euclidean_space_base.get_affine_flat_attitude_center([vec(p) for p in points])
        return self.opns_flat(center, attitude)

    def _center_column(self, center, extra: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Column ``c + ½(|c|² - 1 + extra) e_+ + ½(|c|² + 1 + extra) e_-`` and the centre array."""
        dim = self._dim
        n_euc = dim - 2
        c = vec(center)
        col = np.zeros(dim)
        sq = 0.0
        for i in range(n_euc):
            col[i] = c[i]
            sq += c[i] * c[i]
        col[dim - 2] = 0.5 * (sq - 1.0) + 0.5 * extra  # adding 0.0 leaves the value bit-identical
        col[dim - 1] = 0.5 * (sq + 1.0) + 0.5 * extra
        return col, c

    def _translated_columns(self, c: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Columns ``a_i + (c·a_i) e_∞`` (``T_c[a_i]`` and IPNS hyperplanes through ``c``)."""
        dim = self._dim
        n_euc = dim - 2
        k = a.shape[1]
        m = np.zeros((dim, k))
        for col in range(k):
            dist = 0.0
            for row in range(n_euc):
                ai = a[row, col]
                m[row, col] = ai
                dist += c[row] * ai
            m[dim - 2, col] = dist
            m[dim - 1, col] = dist
        return m

    def opns_flat(self, center, attitude, weight: float = 1.0) -> CanonicalSubspace:
        """``p ∧ E ∧ e_∞`` (Table 14.1: ``∞∧X = 0``, ``∞⌋X ≠ 0``)."""
        dim = self._dim
        n_euc = dim - 2
        k = attitude.subspace_dimensions
        m = np.zeros((dim, k + 2))
        m[:, 0], _ = self._center_column(center)
        m[:n_euc, 1 : k + 1] = attitude.basis_matrix[:n_euc, :]
        m[dim - 2, k + 1] = 1.0
        m[dim - 1, k + 1] = 1.0
        return self._space.subspace(m, attitude.weight * weight, assume_orthonormal=False)

    def opns_tangent(self, center, attitude, weight: float = 1.0) -> CanonicalSubspace:
        """``p ∧ T_p[E]`` (Table 14.1: ``∞∧X ≠ 0``, ``∞⌋X ≠ 0``, ``X² = 0``)."""
        return self.opns_round(center, attitude, 0.0, weight)

    def opns_real_round(self, euclidean_space_base: EuclideanQuadraticSpace, *points) -> CanonicalSubspace:
        attitude, center, radius = euclidean_space_base.get_subspace_sphere([vec(p) for p in points])
        return self.opns_round(center, attitude, radius * radius)

    def opns_imaginary_round(self, euclidean_space_base: EuclideanQuadraticSpace, *points) -> CanonicalSubspace:
        attitude, center, radius = euclidean_space_base.get_subspace_sphere([vec(p) for p in points])
        return self.opns_round(center, attitude, -radius * radius)

    def opns_round(self, center, attitude, squared_radius: float, weight: float = 1.0) -> CanonicalSubspace:
        """``S ∧ T_c[E]`` with ``S = e_o + c + ½(|c|² + ρ²) e_∞``."""
        if center is None or attitude is None:
            raise ValueError("center/attitude")
        c = vec(center)
        if c.shape[0] != self._dim - 2:
            raise ValueError(f"Center dimension must be {self._dim - 2}.")
        euclidean, weights, infinities, factor = _rounds.create_basis(
            c, attitude.basis_matrix, squared_radius, *self._null_squared_norms)
        m = self._from_null_coordinates(euclidean, weights, infinities)
        return self._space.subspace(m, factor * attitude.weight * weight, assume_orthonormal=True)

    #: Euclidean squared norms of the coordinates of ``e_o`` and ``e_∞``.
    _null_squared_norms = (0.5, 2.0)

    def _from_null_coordinates(self, euclidean, weights, infinities) -> np.ndarray:
        """Columns ``v + w·e_o + s·e_∞ = v + (s - w/2)·e₊ + (s + w/2)·e₋``."""
        return np.vstack([euclidean, infinities - 0.5 * weights, infinities + 0.5 * weights])

    def _to_null_coordinates(self, basis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The Euclidean parts and the coefficients of ``e_o`` and ``e_∞`` of the columns."""
        n = self._dim - 2
        ep, em = basis[n, :], basis[n + 1, :]
        return basis[:n, :], em - ep, 0.5 * (em + ep)

    # ------------------------------------------------------------------ IPNS encoders
    def ipns_direction(self, attitude, weight: float = 1.0) -> CanonicalSubspace:
        n = attitude.space_dimensions
        sign = -1.0 if n % 2 == 1 else 1.0
        return self.opns_direction(attitude.ga_dual(sign), weight)

    def ipns_flat_from_points(self, euclidean_space_base: EuclideanQuadraticSpace, *points) -> CanonicalSubspace:
        attitude, center = euclidean_space_base.get_affine_flat_attitude_center([vec(p) for p in points])
        return self.ipns_flat(center, attitude)

    def ipns_flat(self, center, attitude, weight: float = 1.0) -> CanonicalSubspace:
        """Wedge of the IPNS hyperplanes ``a_i + (c·a_i) e_∞`` over the dual attitude ``E*``."""
        k = attitude.subspace_dimensions
        parity = -1.0 if _is_even(k) else 1.0
        star = attitude.ga_dual(parity)
        if star.subspace_dimensions == 0:
            return self._space.scalar(weight * star.weight)
        m = self._translated_columns(vec(center), star.basis_matrix)
        return self._space.subspace(m, star.weight * weight, assume_orthonormal=False)

    def ipns_flat_from_normal(self, signed_distance: float, normal, weight: float = 1.0) -> CanonicalSubspace:
        """C# ``IpnsFlat(double signedDistance, EuclideanSubspace normal, double weight)``.

        Only the first normal hyperplane is offset: the flat is ``{x : x·n_1 = δ, x·n_j = 0 (j > 1)}``,
        so ``δ`` is its signed distance from the origin along ``n_1`` (API and Math Guide). An earlier
        edit (A19) offset every hyperplane, which put the centre at ``δ·Σ n_j``.
        """
        dim = self._dim
        n_euclid = dim - 2
        k = normal.subspace_dimensions
        if k == 0:
            return self._space.scalar(weight * normal.weight)
        m = np.zeros((dim, k))
        m[:n_euclid, :] = normal.basis_matrix[:n_euclid, :]
        m[dim - 2, 0] = signed_distance
        m[dim - 1, 0] = signed_distance
        return self._space.subspace(m, normal.weight * weight, assume_orthonormal=False)

    def ipns_tangent(self, point, attitude, weight: float = 1.0) -> CanonicalSubspace:
        return self.opns_tangent(point, attitude.ga_dual(-1.0), weight)

    def ipns_real_round(self, euclidean_space_base: EuclideanQuadraticSpace, *points) -> CanonicalSubspace:
        attitude, center, radius = euclidean_space_base.get_subspace_sphere([vec(p) for p in points])
        return self.ipns_round(center, attitude, radius * radius)

    def ipns_imaginary_round(self, euclidean_space_base: EuclideanQuadraticSpace, *points) -> CanonicalSubspace:
        attitude, center, radius = euclidean_space_base.get_subspace_sphere([vec(p) for p in points])
        return self.ipns_round(center, attitude, -radius * radius)

    def ipns_round(self, center, attitude, squared_radius: float, weight: float = 1.0) -> CanonicalSubspace:
        return self.opns_round(center, attitude.ga_dual(-1.0), -squared_radius, weight)

    # ------------------------------------------------------------------ musical isomorphism
    def musical_isomorphism_matrix(self) -> np.ndarray:
        """``e_o → -e_∞``, ``e_∞ → -e_o`` written in the ``{e_+, e_-}`` basis."""
        dim = self._dim
        n = dim - 2
        m = np.zeros((dim, dim))
        for i in range(n):
            m[i, i] = 1.0
        ep, em = n, n + 1
        m[ep, ep] = 1.25
        m[em, ep] = 0.75
        m[ep, em] = -0.75
        m[em, em] = -1.25
        return m

    def musical_isomorphism(self) -> CanonicalSimilitude:
        """A single metric reflection in ``e_+ + 3 e_-``."""
        if self._space.is_euclidean:
            return self._identity()
        dim = self._dim
        normals = np.zeros((dim, 1))
        normals[dim - 2, 0] = 1.0
        normals[dim - 1, 0] = 3.0
        return self._space.similitude(normals)

    def _identity(self) -> CanonicalSimilitude:
        return self._space.similitude(np.zeros((self._dim, 0)))

    # ------------------------------------------------------------------ span writers (column helpers)
    @staticmethod
    def _write_ipns_sphere(col: np.ndarray, center, radius_squared: float, dim: int) -> None:
        """``WriteIpnsSphereToSpan(ReadOnlySpan<double>)``: ``c + (½(|c|²-ρ²) ∓ ½)`` in ``e_±``; empty centre = origin."""
        c_sq = 0.0
        for i in range(len(center)):
            col[i] = center[i]
            c_sq += center[i] * center[i]
        e_inf = 0.5 * (c_sq - radius_squared)
        col[dim - 2] = e_inf - 0.5
        col[dim - 1] = e_inf + 0.5

    @staticmethod
    def _write_ipns_plane(col: np.ndarray, normal, distance: float, dim: int) -> None:
        for i in range(len(normal)):
            col[i] = normal[i]
        col[dim - 2] = distance
        col[dim - 1] = distance

    @staticmethod
    def _write_rotation_pair(m: np.ndarray, j: int, dim: int, u, v, cos_half: float, sin_half: float, pivot=()) -> None:
        """Columns ``j`` = ``cos(θ/2)u + sin(θ/2)v`` and ``j+1`` = ``u`` (applied first), as planes through ``pivot``."""
        n = len(u)
        has_pivot = len(pivot) > 0
        m_dot = u_dot = 0.0
        for i in range(n):
            ui = u[i]
            mi = cos_half * ui + sin_half * v[i]
            m[i, j] = mi
            m[i, j + 1] = ui
            if has_pivot:
                m_dot += mi * pivot[i]
                u_dot += ui * pivot[i]
        m[dim - 2, j] = m_dot
        m[dim - 1, j] = m_dot
        m[dim - 2, j + 1] = u_dot
        m[dim - 1, j + 1] = u_dot

    @staticmethod
    def _write_rotation_pair_3d(m: np.ndarray, j: int, dim: int, u, v, cos_half: float, sin_half: float,
                                u_dot_pivot: float, v_dot_pivot: float) -> None:
        for i in range(3):
            m[i, j] = cos_half * u[i] + sin_half * v[i]
            m[i, j + 1] = u[i]
        m_dot = cos_half * u_dot_pivot + sin_half * v_dot_pivot
        m[dim - 2, j] = m_dot
        m[dim - 1, j] = m_dot
        m[dim - 2, j + 1] = u_dot_pivot
        m[dim - 1, j + 1] = u_dot_pivot

    @staticmethod
    def _write_translation_pair(m: np.ndarray, j: int, dim: int, unit_direction, distance: float) -> None:
        for i in range(len(unit_direction)):
            m[i, j] = unit_direction[i]
            m[i, j + 1] = unit_direction[i]
        m[dim - 2, j] = 0.0
        m[dim - 1, j] = 0.0
        m[dim - 2, j + 1] = -0.5 * distance
        m[dim - 1, j + 1] = -0.5 * distance

    @classmethod
    def _write_dilation_pair(cls, m: np.ndarray, j: int, dim: int, center, scale: float) -> None:
        """Two concentric spheres of squared radius ``scale·ρ²`` and ``ρ²`` (applied first), with ``ρ² = 1 + |c|²``.

        Every ρ gives the same versor. A small sphere far from the origin is nearly a null vector and loses digits, and
        this ρ keeps the Euclidean size of the normals close to their metric size.
        """
        rho_sq = 1.0 + sum(float(x) * float(x) for x in center)
        col0 = np.zeros(dim)
        col1 = np.zeros(dim)
        cls._write_ipns_sphere(col0, center, scale * rho_sq, dim)
        cls._write_ipns_sphere(col1, center, rho_sq, dim)
        m[:, j] = col0
        m[:, j + 1] = col1

    @staticmethod
    def _write_origin_reflection_pair(m: np.ndarray, j: int, dim: int) -> None:
        """Reflections in ``e_+`` and ``e_-``: together the versor ``o ∧ ∞`` (``x ↦ -x``)."""
        m[dim - 2, j] = 1.0
        m[dim - 1, j + 1] = 1.0

    @staticmethod
    def _minkowski_inner(x: np.ndarray, y: np.ndarray, dim: int) -> float:
        s = 0.0
        for i in range(dim - 1):
            s += x[i] * y[i]
        return s - x[dim - 1] * y[dim - 1]

    def _get_axis_frame_3d(self, axis_direction):
        a = vec(axis_direction, 3)
        axis_norm = math.sqrt(float(a @ a))
        if not axis_norm > self.tolerances.zero:
            raise ValueError("Axis direction cannot be zero.")
        d = a / axis_norm
        if abs(d[0]) < abs(d[1]):
            u = np.array([0.0, -d[2], d[1]]) if abs(d[0]) < abs(d[2]) else np.array([-d[1], d[0], 0.0])
        else:
            u = np.array([d[2], 0.0, -d[0]]) if abs(d[1]) < abs(d[2]) else np.array([-d[1], d[0], 0.0])
        u = u / math.sqrt(float(u @ u))
        v = np.array([d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]])
        return d, u, v

    def _sim(self, normals: np.ndarray) -> CanonicalSimilitude:
        return CanonicalSimilitude(self._space, normals, 1.0)

    def _check_dim(self, n_required: int, message: str) -> None:
        if self._dim - 2 != n_required:
            raise RuntimeError(message)

    # ------------------------------------------------------------------ motions
    def decode_motion(self, similitude) -> EuclideanMotion:
        """The map ``x ↦ s R x + t`` of a versor that keeps ``e_∞`` up to a factor."""
        n = self.euclidean_space_base.dimensions
        s = np.asarray(similitude.get_similarity_matrix(), dtype=np.float64)
        eye = self._from_null_coordinates(np.eye(n), np.zeros(n), np.zeros(n))
        v, w, _ = self._to_null_coordinates(s @ np.column_stack([self._cga_eo_vector, -self._cga_ei_neg_vector, eye]))
        if float(np.linalg.norm(v[:, 1])) > self.tolerances.geometric * float(np.linalg.norm(s)):
            raise ValueError("the versor does not map planes to planes, so it is not a Euclidean similarity")
        return EuclideanMotion(v[:, 2:] * float(np.sign(w[0])), v[:, 0] / w[0], 1.0 / abs(float(w[0])))

    def get_velocity(self, similitude, direction: int = 1, in_body: bool = False) -> RigidVelocity:
        """The velocity of a moving body along a direction, from a versor with rates that is a Euclidean similarity.

        The result is in the fixed frame, or in the frame of the body if ``in_body`` is true.
        """
        field = _rates.cga_velocity_field(self, similitude)
        k = direction - 1
        size = max(float(np.max(np.abs(x[k]), initial=0.0)) for x in field)
        if float(np.max(np.abs(field.special[k]))) > self.tolerances.geometric * size:
            raise ValueError("the map does not stay a Euclidean similarity in this direction")
        velocity = RigidVelocity(field.linear[k], field.angular[k], field.scale[k])
        return velocity.in_body(*self.decode_motion(similitude.value)) if in_body else velocity

    # ------------------------------------------------------------------ versors
    def translation(self, vga_translation_vector) -> CanonicalSimilitude:
        a = vec(vga_translation_vector)                    # A15: length checked here
        if a.shape[0] != self._dim - 2:
            raise ValueError(f"Translation vector must have dimension {self._dim - 2}.")
        a_norm = float(np.linalg.norm(a))
        if a_norm < self.tolerances.geometric:
            return self._identity()
        dim = self._dim
        n = dim - 2
        normals = np.zeros((dim, 2))
        for k in range(n):
            u = a[k] / a_norm
            normals[k, 0] = u
            normals[k, 1] = u
        normals[n, 1] = -0.5 * a_norm
        normals[n + 1, 1] = -0.5 * a_norm
        return self._space.similitude(normals)

    def transversion(self, vga_transversion_vector) -> CanonicalSimilitude:
        """Special conformal transformation ``K_v = 1 - v e_o``."""
        a = vec(vga_transversion_vector)                   # A15
        if a.shape[0] != self._dim - 2:
            raise ValueError(f"Transversion vector must have dimension {self._dim - 2}.")
        v_norm = float(np.linalg.norm(a))
        if v_norm < self.tolerances.geometric:
            return self._identity()
        dim = self._dim
        n = dim - 2
        normals = np.zeros((dim, 2))
        for k in range(n):
            u = a[k] / v_norm
            normals[k, 0] = u
            normals[k, 1] = u
        normals[n, 1] = 0.5 * v_norm
        normals[n + 1, 1] = -0.5 * v_norm
        return self._space.similitude(normals)

    def scaling(self, center_or_factor, scaling_factor: float | None = None) -> CanonicalSimilitude:
        """``scaling(s)`` about the origin or ``scaling(center, s)``: reflections in two concentric spheres."""
        dim = self._dim
        n = dim - 2
        if scaling_factor is None:
            s = float(center_or_factor)
            if not (s > 0.0) or not math.isfinite(s):       # A14: same rule and message as Witt
                raise ValueError("Scale must be positive and finite.")
            if abs(s - 1.0) < self.tolerances.geometric:
                return self._identity()
            normals = np.zeros((dim, 2))
            e1 = -0.5
            normals[n, 1], normals[n + 1, 1] = e1 - 0.5, e1 + 0.5
            e2 = -0.5 * s
            normals[n, 0], normals[n + 1, 0] = e2 - 0.5, e2 + 0.5
            return self._space.similitude(normals)
        s = float(scaling_factor)
        if not (s > 0.0) or not math.isfinite(s):           # A14
            raise ValueError("Scale must be positive and finite.")
        if center_or_factor is None:
            raise ValueError("center")                      # A21: clean error instead of len(None)
        c = vec(center_or_factor)
        if c.shape[0] != n:                                 # A15-style length check
            raise ValueError(f"Center dimension must match the Euclidean base space ({n}).")
        if abs(s - 1.0) < self.tolerances.geometric:
            return self._identity()
        normals = np.zeros((dim, 2))
        self._write_dilation_pair(normals, 0, dim, c, s)
        return self._space.similitude(normals)

    def euclidean_similitude(self, euclidean_versor) -> CanonicalSimilitude:
        """Embeds ``x ↦ s R x``: the reflections of ``R``, a dilation about the origin, and ``-I`` when ``s < 0``."""
        if euclidean_versor is None:
            raise ValueError("euclidean_versor")
        dim = self._dim
        normals_e = np.asarray(euclidean_versor.reflection_vectors_matrix, dtype=float)
        n_euclid, k = normals_e.shape
        if n_euclid != dim - 2:
            raise ValueError(f"Euclidean versor dimensions ({n_euclid}) do not match the Euclidean subspace dimensions of this CGA space ({dim - 2}).")
        scale = euclidean_versor.scaling_factor
        if scale == 0.0:
            raise ValueError("A similitude with zero scale has no conformal embedding.")
        abs_scale = abs(scale)
        needs_dilation = abs(abs_scale - 1.0) > self.tolerances.geometric
        needs_inversion = scale < 0.0
        col_count = k + (2 if needs_dilation else 0) + (2 if needs_inversion else 0)
        if col_count == 0:
            return self._identity()
        m = np.zeros((dim, col_count))
        m[:n_euclid, :k] = normals_e
        j = k
        if needs_dilation:
            self._write_dilation_pair(m, j, dim, (), abs_scale)
            j += 2
        if needs_inversion:
            self._write_origin_reflection_pair(m, j, dim)
        return self._sim(m)

    def euclidean_rotation(self, euclidean_rotation) -> CanonicalSimilitude:
        dim = self._dim
        n = dim - 2
        r = np.asarray(euclidean_rotation, dtype=float)
        if r.shape != (n, n):
            raise ValueError("Rotation matrix must match Euclidean dimensions.")
        m = np.zeros((dim, dim))
        m[:n, :n] = r
        m[n, n] = 1.0
        m[n + 1, n + 1] = 1.0
        return self._space.similitude_from_isometry_matrix(m, 1.0)

    def origin_hyper_plane_reflection(self, euclidean_normal) -> CanonicalSimilitude:
        if euclidean_normal is None:
            raise ValueError("euclidean_normal")
        dim = self._dim
        n = dim - 2
        nv = vec(euclidean_normal)
        if nv.shape[0] != n:
            raise ValueError(f"Normal dimension must be {n}.")
        m = np.zeros((dim, 1))
        m[:n, 0] = nv
        return self._sim(m)

    def spherical_inversion(self, euclidean_center, squared_radius: float) -> CanonicalSimilitude:
        return self._sim(self.ipns_hyper_sphere(euclidean_center, squared_radius).basis_matrix)

    def origin_reflection(self) -> CanonicalSimilitude:
        """Reflections in ``e_+`` and ``e_-`` (versor ``o ∧ ∞``)."""
        dim = self._dim
        m = np.zeros((dim, 2))
        self._write_origin_reflection_pair(m, 0, dim)
        return self._sim(m)

    def circle_reflection(self, sphere_euclidean_center, sphere_squared_radius: float, plane_bivector,
                          plane_origin_distance: float) -> CanonicalSimilitude:
        if sphere_euclidean_center is None:
            raise ValueError("sphere_euclidean_center")
        dim = self._dim
        n = dim - 2
        c = vec(sphere_euclidean_center)
        if c.shape[0] != n:
            raise ValueError(f"Center dimension must be {n}.")
        unit_normal = self._get_plane_unit_normal(plane_bivector)
        m = np.zeros((dim, 2))
        col0, col1 = np.zeros(dim), np.zeros(dim)
        self._write_ipns_sphere(col0, c, sphere_squared_radius, dim)
        self._write_ipns_plane(col1, unit_normal, plane_origin_distance, dim)
        m[:, 0], m[:, 1] = col0, col1
        return self._sim(m)

    def scaled_rigid_body_motion(self, scaling_factor: float, euclidean_translation_vector, rotation_plane_bivector,
                                 rotation_plane_origin_distance: float, rotation_angle) -> CanonicalSimilitude:
        """``x ↦ s R(x) + t``; ``R`` rotates in the plane of the 2-blade about the flat through ``δ u``."""
        if euclidean_translation_vector is None:
            raise ValueError("euclidean_translation_vector")
        if rotation_plane_bivector is None:
            raise ValueError("rotation_plane_bivector")
        ang = _angle(rotation_angle)
        dim = self._dim
        n = dim - 2
        if not (scaling_factor > 0.0) or not math.isfinite(scaling_factor):
            raise ValueError("Scaling factor must be positive and finite.")
        t = vec(euclidean_translation_vector)
        if t.shape[0] != n:
            raise ValueError(f"Translation dimension must be {n}.")
        if not math.isfinite(rotation_plane_origin_distance):
            raise ValueError("Rotation center distance must be finite.")
        t_norm = float(np.linalg.norm(t))
        needs_scale = abs(scaling_factor - 1.0) > self.tolerances.geometric
        needs_translation = t_norm > self.tolerances.geometric
        needs_rotation = abs(ang.radians_value) > self.tolerances.geometric and rotation_plane_bivector.weight != 0.0
        if needs_rotation:
            if rotation_plane_bivector.subspace_dimensions != 2:
                raise ValueError("The rotation plane must be a grade-2 subspace.")
            if rotation_plane_bivector.space_dimensions != n:
                raise ValueError(f"Rotation plane ambient dimension must be {n}.")
        col_count = (2 if needs_translation else 0) + (2 if needs_scale else 0) + (2 if needs_rotation else 0)
        if col_count == 0:
            return self._identity()
        m = np.zeros((dim, col_count))
        j = 0
        if needs_translation:
            self._write_translation_pair(m, j, dim, t / t_norm, t_norm)
            j += 2
        if needs_scale:
            self._write_dilation_pair(m, j, dim, (), scaling_factor)
            j += 2
        if needs_rotation:
            u = np.array(rotation_plane_bivector.basis_vector(0), dtype=float)
            v = np.array(rotation_plane_bivector.basis_vector(1), dtype=float)
            c, s = ang.half_polar_angle()
            s *= float(np.sign(rotation_plane_bivector.weight))
            pivot = rotation_plane_origin_distance * u
            self._write_rotation_pair(m, j, dim, u, v, c, s, pivot)
        return self._sim(m)

    def loxodromic_transformation(self, a, b, factor: float) -> CanonicalSimilitude:
        """Two C# overloads.

        * ``(source_point, sink_point, dilation_rotation_factor)``: hyperbolic map with fixed points ``a`` and ``b``.
        * ``(translation_dir, translation_dist, scaling_factor)``: ``x ↦ s x + d ŵ``.
        """
        if a is None or b is None:                          # A21: guard BEFORE ndim/float
            raise ValueError("arguments")
        if np.ndim(b) == 0:
            return self._loxodromic_dilation_translation(a, float(b), factor)
        dim = self._dim
        n = dim - 2
        av, bv = vec(a), vec(b)
        if av.shape[0] != n or bv.shape[0] != n:
            raise ValueError(f"Points must have dimension {n}.")
        if not math.isfinite(factor):
            raise ValueError("Factor must be finite.")
        a_sq = b_sq = ab_sq = 0.0
        for i in range(n):
            a_sq += av[i] * av[i]
            b_sq += bv[i] * bv[i]
            d = av[i] - bv[i]
            ab_sq += d * d
        if not (math.sqrt(ab_sq) > self.tolerances.geometric * max(1.0, math.sqrt(max(a_sq, b_sq)))):
            raise ValueError("Source and sink points must be distinct.")
        if abs(factor) <= self.tolerances.geometric:
            return self._identity()
        alpha = math.exp(-0.5 * factor)
        beta = math.exp(0.5 * factor)
        m = np.zeros((dim, 2))
        for i in range(n):
            m[i, 0] = alpha * av[i] - beta * bv[i]
            m[i, 1] = av[i] - bv[i]
        m[dim - 2, 0] = alpha * (-0.5 + 0.5 * a_sq) - beta * (-0.5 + 0.5 * b_sq)
        m[dim - 1, 0] = alpha * (0.5 + 0.5 * a_sq) - beta * (0.5 + 0.5 * b_sq)
        m[dim - 2, 1] = 0.5 * (a_sq - b_sq)
        m[dim - 1, 1] = 0.5 * (a_sq - b_sq)
        return self._sim(m)

    def _loxodromic_dilation_translation(self, translation_dir, translation_dist: float, scaling_factor: float) -> CanonicalSimilitude:
        if translation_dir is None:
            raise ValueError("translation_dir")
        dim = self._dim
        n = dim - 2
        w = vec(translation_dir)
        if w.shape[0] != n:
            raise ValueError(f"Direction dimension must be {n}.")
        if not (scaling_factor > 0.0) or not math.isfinite(scaling_factor):
            raise ValueError("Scaling factor must be positive and finite.")
        if not math.isfinite(translation_dist):
            raise ValueError("Translation distance must be finite.")
        needs_translation = abs(translation_dist) > self.tolerances.geometric
        needs_scale = abs(scaling_factor - 1.0) > self.tolerances.geometric
        direction = np.zeros(n)
        if needs_translation:
            dir_norm = float(np.linalg.norm(w))
            if not dir_norm > self.tolerances.zero:
                raise ValueError("Translation direction cannot be zero.")
            direction = w / dir_norm
        col_count = (2 if needs_translation else 0) + (2 if needs_scale else 0)
        if col_count == 0:
            return self._identity()
        m = np.zeros((dim, col_count))
        j = 0
        if needs_translation:
            self._write_translation_pair(m, j, dim, direction, translation_dist)
            j += 2
        if needs_scale:
            self._write_dilation_pair(m, j, dim, (), scaling_factor)
        return self._sim(m)

    def circular_rotation(self, *args) -> CanonicalSimilitude:
        """Two C# overloads.

        * ``(sphere_center, sphere_squared_radius, plane_blade, plane_origin_distance, angle)``
        * ``(center, radius, rotation_plane_normal, angle)``: the circle in the plane through the centre.
        """
        dim = self._dim
        n = dim - 2
        if len(args) == 5:
            center, sq_radius, plane_blade, plane_distance, ang = args
            if center is None:
                raise ValueError("sphere_euclidean_center")
            c = vec(center)
            if c.shape[0] != n:
                raise ValueError(f"Center dimension must be {n}.")
            sphere = np.zeros(dim)
            self._write_ipns_sphere(sphere, c, sq_radius, dim)
            plane = np.zeros(dim)
            self._write_ipns_plane(plane, self._get_plane_unit_normal(plane_blade), plane_distance, dim)
            return self._circular_rotation_core(sphere, plane, ang)
        center, radius, normal, ang = args
        if center is None or normal is None:
            raise ValueError("center/normal")
        c, nv = vec(center), vec(normal)
        if c.shape[0] != n or nv.shape[0] != n:
            raise ValueError(f"Center and normal must have dimension {n}.")
        if not (abs(radius) > self.tolerances.zero) or not math.isfinite(radius):
            raise ValueError("Radius must be non-zero and finite.")
        norm_norm = float(np.linalg.norm(nv))
        if not norm_norm > self.tolerances.zero:
            raise ValueError("Plane normal cannot be zero.")
        unit = np.zeros(n)
        distance = 0.0
        for i in range(n):
            unit[i] = nv[i] / norm_norm
            distance += unit[i] * c[i]
        sphere = np.zeros(dim)
        self._write_ipns_sphere(sphere, c, radius * radius, dim)
        plane = np.zeros(dim)
        self._write_ipns_plane(plane, unit, distance, dim)
        return self._circular_rotation_core(sphere, plane, ang)

    def _circular_rotation_core(self, sphere: np.ndarray, plane: np.ndarray, angle) -> CanonicalSimilitude:
        ang = _angle(angle)
        dim = self._dim
        sphere_sq = self._minkowski_inner(sphere, sphere, dim)
        if not sphere_sq > self.tolerances.zero:
            raise ValueError("Circular rotation requires a real sphere (positive squared radius).")
        sphere = sphere * (1.0 / math.sqrt(sphere_sq))
        overlap = self._minkowski_inner(plane, sphere, dim)
        plane = plane - overlap * sphere
        plane_sq = self._minkowski_inner(plane, plane, dim)
        if not plane_sq > self.tolerances.geometric:
            raise ValueError("The plane does not intersect the sphere in a real circle.")
        plane = plane * (1.0 / math.sqrt(plane_sq))
        if abs(ang.radians_value) < self.tolerances.geometric:
            return self._identity()
        c, s = ang.half_polar_angle()
        m = np.zeros((dim, 2))
        m[:, 0] = c * sphere + s * plane
        m[:, 1] = sphere
        return self._sim(m)

    # general reflections
    def hyper_plane_reflection(self, euclidean_normal, origin_distance: float) -> CanonicalSimilitude:
        dim = self._dim
        n = dim - 2
        nv = vec(euclidean_normal)
        if nv.shape[0] != n:
            raise ValueError(f"Normal dimension must be {n}.")
        m = np.zeros((dim, 1))
        m[:n, 0] = nv
        m[dim - 2, 0] = origin_distance
        m[dim - 1, 0] = origin_distance
        return self._sim(m)

    def point_reflection(self, euclidean_point) -> CanonicalSimilitude:
        dim = self._dim
        n = dim - 2
        p = vec(euclidean_point)
        if p.shape[0] != n:
            raise ValueError(f"Point dimension must be {n}.")
        m = np.zeros((dim, n))
        for i in range(n):
            m[i, i] = 1.0
            m[dim - 2, i] = p[i]
            m[dim - 1, i] = p[i]
        return self._sim(m)

    def translation_from_points(self, from_point, to_point) -> CanonicalSimilitude:
        n = self._dim - 2
        a, b = vec(from_point), vec(to_point)
        if a.shape[0] != n or b.shape[0] != n:
            raise ValueError(f"Points must have dimension {n}.")
        return self.translation(b - a)

    # rotations
    def euclidean_rotation_from_plane_angle(self, *args) -> CanonicalSimilitude:
        """``(plane_2_blade, angle)`` or ``(u, v, angle)`` (u turns towards v)."""
        dim = self._dim
        n = dim - 2
        if len(args) == 2:
            plane, ang = args[0], _angle(args[1])
            if plane is None:
                raise ValueError("plane_bivector")
            if plane.subspace_dimensions != 2:
                raise ValueError("The subspace must be a 2D plane (grade 2).")
            if plane.space_dimensions != n:
                raise ValueError(f"Plane ambient dimension must be {n}.")
            sign = float(np.sign(plane.weight))
            if sign == 0 or abs(ang.radians_value) < self.tolerances.geometric:
                return self._identity()
            u = np.array(plane.basis_vector(0), dtype=float)
            v = np.array(plane.basis_vector(1), dtype=float)
            c, s = ang.half_polar_angle()
            s *= sign
            m = np.zeros((dim, 2))
            self._write_rotation_pair(m, 0, dim, u, v, c, s)
            return self._sim(m)
        u_in, v_in, ang = args[0], args[1], _angle(args[2])
        if u_in is None or v_in is None:
            raise ValueError("u/v")
        u, v = vec(u_in), vec(v_in)
        if u.shape[0] != n or v.shape[0] != n:
            raise ValueError(f"Vectors must have dimension {n}.")
        if abs(ang.radians_value) < self.tolerances.geometric:
            return self._identity()
        u_norm = float(np.linalg.norm(u))
        if not u_norm > self.tolerances.zero:
            raise ValueError("Vectors must span a 2D plane.")
        uh = np.zeros(n)
        vh = np.zeros(n)
        dot = 0.0
        for i in range(n):
            uh[i] = u[i] / u_norm
            dot += uh[i] * v[i]
        v_sq = 0.0
        for i in range(n):
            vh[i] = v[i] - dot * uh[i]
            v_sq += vh[i] * vh[i]
        v_norm = math.sqrt(v_sq)
        if not v_norm > self.tolerances.geometric * max(1.0, float(np.linalg.norm(v))):
            raise ValueError("Vectors must span a 2D plane.")
        vh = vh / v_norm
        c, s = ang.half_polar_angle()
        m = np.zeros((dim, 2))
        self._write_rotation_pair(m, 0, dim, uh, vh, c, s)
        return self._sim(m)

    def euclidean_rotation_2d(self, angle) -> CanonicalSimilitude:
        ang = _angle(angle)
        self._check_dim(2, "This method is only valid for 2D Euclidean spaces.")
        if abs(ang.radians_value) < self.tolerances.geometric:
            return self._identity()
        c, s = ang.half_polar_angle()
        m = np.zeros((self._dim, 2))
        self._write_rotation_pair(m, 0, self._dim, [1.0, 0.0], [0.0, 1.0], c, s)
        return self._sim(m)

    def euclidean_rotation_around_point_2d(self, euclidean_point, angle) -> CanonicalSimilitude:
        ang = _angle(angle)
        self._check_dim(2, "This method is only valid for 2D Euclidean spaces.")
        if abs(ang.radians_value) < self.tolerances.geometric:
            return self._identity()
        c, s = ang.half_polar_angle()
        p = vec(euclidean_point, 2)
        m = np.zeros((self._dim, 2))
        self._write_rotation_pair(m, 0, self._dim, [1.0, 0.0], [0.0, 1.0], c, s, [p[0], p[1]])
        return self._sim(m)

    def euclidean_rotation_3d(self, axis_direction, angle) -> CanonicalSimilitude:
        ang = _angle(angle)
        self._check_dim(3, "This method is only valid for 3D Euclidean spaces.")
        if abs(ang.radians_value) < self.tolerances.geometric:
            return self._identity()
        _, u, v = self._get_axis_frame_3d(axis_direction)
        c, s = ang.half_polar_angle()
        m = np.zeros((self._dim, 2))
        self._write_rotation_pair_3d(m, 0, self._dim, u, v, c, s, 0.0, 0.0)
        return self._sim(m)

    def euclidean_rotation_around_axis_3d(self, euclidean_point, axis_direction, angle) -> CanonicalSimilitude:
        ang = _angle(angle)
        self._check_dim(3, "This method is only valid for 3D Euclidean spaces.")
        if abs(ang.radians_value) < self.tolerances.geometric:
            return self._identity()
        _, u, v = self._get_axis_frame_3d(axis_direction)
        c, s = ang.half_polar_angle()
        p = vec(euclidean_point, 3)
        m = np.zeros((self._dim, 2))
        self._write_rotation_pair_3d(m, 0, self._dim, u, v, c, s, float(p @ u), float(p @ v))
        return self._sim(m)

    def euclidean_rotation_from_axis_angle_3d(self, axis, angle) -> CanonicalSimilitude:
        return self.euclidean_rotation_3d(axis, angle)

    def screw_motion_3d(self, euclidean_axis_point, axis_direction, rotation_angle, translation_distance: float) -> CanonicalSimilitude:
        ang = _angle(rotation_angle)
        self._check_dim(3, "Screw motion is only valid for 3D Euclidean spaces.")
        dim = self._dim
        needs_rot = abs(ang.radians_value) > self.tolerances.geometric
        needs_tr = abs(translation_distance) > self.tolerances.geometric
        if not needs_rot and not needs_tr:
            return self._identity()
        d, u, v = self._get_axis_frame_3d(axis_direction)
        m = np.zeros((dim, (2 if needs_rot else 0) + (2 if needs_tr else 0)))
        j = 0
        if needs_rot:
            c, s = ang.half_polar_angle()
            p = vec(euclidean_axis_point, 3)
            self._write_rotation_pair_3d(m, j, dim, u, v, c, s, float(p @ u), float(p @ v))
            j += 2
        if needs_tr:
            self._write_translation_pair(m, j, dim, [d[0], d[1], d[2]], translation_distance)
        return self._sim(m)

    def motor_from_dual_quaternion_3d(self, dual_quaternion: DualQuaternion) -> CanonicalSimilitude:
        self._check_dim(3, "This method is only valid for 3D Euclidean spaces.")
        r, t = rotation_translation(dual_quaternion)
        return self.translation(np.array([t[0], t[1], t[2]])).compose(self.euclidean_rotation_from_quaternion_3d(r))

    # PGA (CGA_0 subalgebra) versors
    def pga_translation(self, pga_translation_vector) -> CanonicalSimilitude:
        return self.translation(pga_translation_vector)

    def pga_hyper_plane_reflection(self, euclidean_normal, origin_distance: float) -> CanonicalSimilitude:
        return self.hyper_plane_reflection(euclidean_normal, origin_distance)

    def pga_euclidean_rotation_around_point_2d(self, euclidean_point, angle) -> CanonicalSimilitude:
        return self.euclidean_rotation_around_point_2d(euclidean_point, angle)

    def pga_euclidean_rotation_around_axis_3d(self, euclidean_point, axis_direction, angle) -> CanonicalSimilitude:
        return self.euclidean_rotation_around_axis_3d(euclidean_point, axis_direction, angle)

    def pga_screw_motion_3d(self, euclidean_axis_point, axis_direction, rotation_angle, translation_distance: float) -> CanonicalSimilitude:
        return self.screw_motion_3d(euclidean_axis_point, axis_direction, rotation_angle, translation_distance)

    def pga_euclidean_rotation(self, euclidean_rotation) -> CanonicalSimilitude:
        return self.euclidean_rotation(euclidean_rotation)

    def pga_motor_from_dual_quaternion_3d(self, dual_quaternion: DualQuaternion) -> CanonicalSimilitude:
        self._check_dim(3, "This method is only valid for 3D Euclidean spaces.")   # A16
        r, t = rotation_translation(dual_quaternion)
        return self.pga_translation(t).compose(self.pga_euclidean_rotation_from_quaternion_3d(r))

    def pga_point_reflection(self, euclidean_point) -> CanonicalSimilitude:
        return self.point_reflection(euclidean_point)

    def pga_line_reflection_3d(self, point_on_line, line_direction) -> CanonicalSimilitude:
        """Half-turn about a line: rotation pair with ``cos(π/2) = 0``, ``sin(π/2) = 1`` written exactly."""
        self._check_dim(3, "Line reflection is only valid for 3D Euclidean spaces.")
        _, u, v = self._get_axis_frame_3d(line_direction)
        p = vec(point_on_line, 3)
        m = np.zeros((self._dim, 2))
        self._write_rotation_pair_3d(m, 0, self._dim, u, v, 0.0, 1.0, float(p @ u), float(p @ v))
        return self._sim(m)

    def pga_glide_reflection(self, euclidean_normal, origin_distance: float, translation_vector) -> CanonicalSimilitude:
        if euclidean_normal is None or translation_vector is None:
            raise ValueError("euclidean_normal/translation_vector")
        dim = self._dim
        n = dim - 2
        nv, t = vec(euclidean_normal), vec(translation_vector)
        if nv.shape[0] != n or t.shape[0] != n:
            raise ValueError(f"Vectors must have dimension {n}.")
        n_norm = float(np.linalg.norm(nv))
        if not n_norm > self.tolerances.zero:
            raise ValueError("Plane normal cannot be zero.")
        t_norm = float(np.linalg.norm(t))
        if t_norm <= self.tolerances.geometric:
            return self.hyper_plane_reflection(nv, origin_distance)
        if abs(float(nv @ t)) > self.tolerances.geometric * n_norm * t_norm:
            raise ValueError("Translation vector must be orthogonal to the plane normal for a glide reflection.")
        m = np.zeros((dim, 3))
        m[:n, 0] = nv
        m[dim - 2, 0] = origin_distance
        m[dim - 1, 0] = origin_distance
        self._write_translation_pair(m, 1, dim, t / t_norm, t_norm)
        return self._sim(m)

    def pga_motor_to_align_planes(self, normal_a, dist_a: float, normal_b, dist_b: float) -> CanonicalSimilitude:
        """Maps the oriented plane ``A`` onto ``B``: reflect in ``A``, then in the bisector (half-turn if antiparallel)."""
        if normal_a is None or normal_b is None:
            raise ValueError("normals")
        dim = self._dim
        n = dim - 2
        a, b = vec(normal_a), vec(normal_b)
        if a.shape[0] != n or b.shape[0] != n:
            raise ValueError(f"Normals must have dimension {n}.")
        norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if not (norm_a > self.tolerances.zero) or not (norm_b > self.tolerances.zero):
            raise ValueError("Plane normals cannot be zero.")
        na = np.zeros(n)
        nb = np.zeros(n)
        bis = np.zeros(n)
        bis_sq = 0.0
        for i in range(n):
            na[i] = a[i] / norm_a
            nb[i] = b[i] / norm_b
            bis[i] = na[i] + nb[i]
            bis_sq += bis[i] * bis[i]
        delta_a = dist_a / norm_a
        delta_b = dist_b / norm_b
        bis_norm = math.sqrt(bis_sq)
        m = np.zeros((dim, 2))
        c0, c1 = np.zeros(dim), np.zeros(dim)
        if bis_norm > self.tolerances.geometric:
            bis = bis / bis_norm
            self._write_ipns_plane(c0, bis, (delta_a + delta_b) / bis_norm, dim)
            self._write_ipns_plane(c1, na, delta_a, dim)
        else:
            mid = 0.5 * (delta_a - delta_b)
            if n == 1:
                self._write_ipns_plane(c0, na, mid, dim)
                self._write_ipns_plane(c1, na, delta_a, dim)
            else:
                tangent = np.zeros(n)
                max_index = 0
                for i in range(1, n):
                    if abs(na[i]) > abs(na[max_index]):
                        max_index = i
                tangent[(max_index + 1) % n] = 1.0
                proj = na[(max_index + 1) % n]
                t_sq = 0.0
                for i in range(n):
                    tangent[i] -= proj * na[i]
                    t_sq += tangent[i] * tangent[i]
                tangent = tangent / math.sqrt(t_sq)
                self._write_ipns_plane(c0, na, mid, dim)
                self._write_ipns_plane(c1, tangent, 0.0, dim)
        m[:, 0], m[:, 1] = c0, c1
        return self._sim(m)

    def pga_euclidean_rotation_from_axis_angle_3d(self, axis, angle) -> CanonicalSimilitude:
        return self.euclidean_rotation_from_axis_angle_3d(axis, angle)

    def pga_rigid_body_motion(self, euclidean_translation_vector, rotation_plane_bivector,
                              rotation_plane_origin_distance: float, rotation_angle) -> CanonicalSimilitude:
        return self.scaled_rigid_body_motion(1.0, euclidean_translation_vector, rotation_plane_bivector,
                                             rotation_plane_origin_distance, rotation_angle)

    def pga_translation_from_points(self, from_point, to_point) -> CanonicalSimilitude:
        n = self._dim - 2
        a, b = vec(from_point), vec(to_point)
        if a.shape[0] != n or b.shape[0] != n:
            raise ValueError(f"Points must have dimension {n}.")
        return self.pga_translation(b - a)

    def pga_euclidean_rotation_from_plane_angle(self, *args) -> CanonicalSimilitude:
        return self.euclidean_rotation_from_plane_angle(*args)

    def pga_euclidean_rotation_2d(self, angle) -> CanonicalSimilitude:
        return self.euclidean_rotation_2d(angle)

    def pga_euclidean_rotation_3d(self, axis_direction, angle) -> CanonicalSimilitude:
        return self.euclidean_rotation_3d(axis_direction, angle)

    def pga_origin_hyper_plane_reflection(self, euclidean_normal) -> CanonicalSimilitude:
        return self.origin_hyper_plane_reflection(euclidean_normal)

    def ipns_hyper_sphere(self, p, squared_radius: float, weight: float = 1.0) -> CanonicalSubspace:
        """``σ = c + e_o + ½(|c|² - ρ²) e_∞``."""
        if p is None:
            raise ValueError("p")
        dim = self._dim
        n_euclid = dim - 2
        pv = vec(p)
        if pv.shape[0] != n_euclid:
            raise ValueError(f"Point dimension must be {n_euclid} to match the Euclidean subspace of this Minkowski space.")
        if not math.isfinite(squared_radius):
            raise ValueError("Squared radius must be finite.")
        v = np.zeros(dim)
        self._write_ipns_sphere(v, pv, squared_radius, dim)
        return self._space.vector(v, weight=weight)

    def dilation(self, alpha: float, euclidean_center) -> CanonicalSimilitude:
        """``x ↦ c + α(x - c)``: reflections in two concentric spheres, as in :meth:`scaling`."""
        if euclidean_center is None:
            raise ValueError("euclidean_center")
        if not (alpha > 0.0) or not math.isfinite(alpha):
            raise ValueError("Scale must be positive and finite.")
        dim = self._dim
        n = dim - 2
        c = vec(euclidean_center)
        if c.shape[0] != n:
            raise ValueError(f"Center dimension must be {n}.")
        if abs(alpha - 1.0) < self.tolerances.geometric:
            return self._identity()
        m = np.zeros((dim, 2))
        self._write_dilation_pair(m, 0, dim, c, alpha)
        return self._sim(m)

    def euclidean_rotation_from_quaternion_3d(self, quaternion) -> CanonicalSimilitude:
        """Axis and angle read from ``q`` (``θ = 2 atan2(|v|, w)``), then :meth:`euclidean_rotation_3d`."""
        self._check_dim(3, "This method is only valid for 3D Euclidean spaces.")
        w, x, y, z = (float(t) for t in as_quaternion(quaternion))
        if not all(math.isfinite(t) for t in (w, x, y, z)):
            raise ValueError("Quaternion components must be finite.")
        v_norm = math.sqrt(x * x + y * y + z * z)
        q_norm = math.sqrt(w * w + v_norm * v_norm)
        if not q_norm > self.tolerances.zero:
            raise ValueError("Quaternion cannot be zero.")
        if v_norm == 0.0:
            return self._identity()
        radians = 2.0 * math.atan2(v_norm, w)
        return self.euclidean_rotation_3d([x / v_norm, y / v_norm, z / v_norm], radians)

    def pga_euclidean_rotation_from_quaternion_3d(self, quaternion) -> CanonicalSimilitude:
        return self.euclidean_rotation_from_quaternion_3d(quaternion)

    # ------------------------------------------------------------------ classification
    def _is_null_blade(self, cga_blade) -> bool:
        """``X² = 0`` test that separates tangents from rounds, for a blade with ``∞⌋X ≠ 0``.

        True if ``|ρ²|`` is zero within rounding for the size ``N = 1 + |c|²`` of the blade:
        ``|ρ²| <= min(zero·N², geometric·N)``. The rank of the metric Gram matrix is not enough, because its smallest
        eigenvalue is about ``ρ²/N²``, below the rank tolerance for a round far from the origin.
        """
        center, squared_radius = self._decode_round(cga_blade)
        size = 1.0 + float(center @ center)
        return not abs(squared_radius) > size * min(self.tolerances.zero * size, self.tolerances.geometric)

    def is_direction(self, b) -> bool:
        return self._is_ei_wedge_zero(b) and self._is_ei_contraction_zero(b)

    def is_flat(self, b) -> bool:
        return self._is_ei_wedge_zero(b) != self._is_ei_contraction_zero(b)

    def is_tangent(self, b) -> bool:
        return not self._is_ei_wedge_zero(b) and not self._is_ei_contraction_zero(b) and self._is_null_blade(b)

    def is_point_or_hyper_sphere(self, b) -> bool:
        k = b.subspace_dimensions
        return (k == 1 and not self._is_ei_contraction_zero(b)) or (k == self._dim - 1 and not self._is_ei_wedge_zero(b))

    def is_round(self, b) -> bool:
        return not self._is_ei_wedge_zero(b) and not self._is_ei_contraction_zero(b) and not self._is_null_blade(b)

    def is_round_or_tangent(self, b) -> bool:
        return not self._is_ei_wedge_zero(b) and not self._is_ei_contraction_zero(b)

    def is_opns_direction(self, b) -> bool:
        return self._is_ei_wedge_zero(b) and self._is_ei_contraction_zero(b)

    def is_opns_hyper_plane(self, b) -> bool:
        return b.subspace_dimensions == self._dim - 1 and self._is_ei_wedge_zero(b) and not self._is_ei_contraction_zero(b)

    def is_opns_flat(self, b) -> bool:
        return self._is_ei_wedge_zero(b) and not self._is_ei_contraction_zero(b)

    def is_opns_tangent(self, b) -> bool:
        return self.is_tangent(b)

    def is_opns_hyper_sphere(self, b) -> bool:
        return b.subspace_dimensions == self._dim - 1 and self.is_round(b)

    def is_opns_point_or_hyper_sphere(self, b) -> bool:
        return b.subspace_dimensions == self._dim - 1 and not self._is_ei_wedge_zero(b) and not self._is_ei_contraction_zero(b)

    def is_opns_round(self, b) -> bool:
        return self.is_round(b)

    def is_opns_round_or_tangent(self, b) -> bool:
        return not self._is_ei_wedge_zero(b) and not self._is_ei_contraction_zero(b)

    def is_ipns_direction(self, b) -> bool:
        return self._is_ei_wedge_zero(b) and self._is_ei_contraction_zero(b)

    def is_ipns_hyper_plane(self, b) -> bool:
        return b.subspace_dimensions == 1 and self._is_ei_contraction_zero(b) and not self._is_ei_wedge_zero(b)

    def is_ipns_flat(self, b) -> bool:
        return self._is_ei_contraction_zero(b) and not self._is_ei_wedge_zero(b)

    def is_ipns_tangent(self, b) -> bool:
        return self.is_tangent(b)

    def is_ipns_hyper_sphere(self, b) -> bool:
        return b.subspace_dimensions == 1 and self.is_round(b)

    def is_ipns_point_or_hyper_sphere(self, b) -> bool:
        return b.subspace_dimensions == 1 and not self._is_ei_wedge_zero(b) and not self._is_ei_contraction_zero(b)

    def is_ipns_round(self, b) -> bool:
        return self.is_round(b)

    def is_ipns_round_or_tangent(self, b) -> bool:
        return not self._is_ei_wedge_zero(b) and not self._is_ei_contraction_zero(b)

    def is_hyper_plane(self, b) -> bool:
        """IPNS hyperplane (grade 1, ``∞⌋X = 0``, ``∞∧X ≠ 0``) or OPNS hyperplane (grade N-1, the reverse)."""
        k = b.subspace_dimensions
        if k == 1:
            return self._is_ei_contraction_zero(b) and not self._is_ei_wedge_zero(b)
        if k == self._dim - 1:
            return self._is_ei_wedge_zero(b) and not self._is_ei_contraction_zero(b)
        return False

    def get_opns_blade_kind(self, b) -> CGaBladeKind:
        wz = self._is_ei_wedge_zero(b)
        cz = self._is_ei_contraction_zero(b)
        if wz and cz:
            return CGaBladeKind.DIRECTION
        if wz:
            return CGaBladeKind.FLAT
        if cz:
            raise RuntimeError("Unknown OPNS blade kind: ∞⌋X = 0 but ∞∧X ≠ 0 (this is an IPNS flat).")
        return CGaBladeKind.TANGENT if self._is_null_blade(b) else CGaBladeKind.ROUND

    def get_ipns_blade_kind(self, b) -> CGaBladeKind:
        wz = self._is_ei_wedge_zero(b)
        cz = self._is_ei_contraction_zero(b)
        if wz and cz:
            return CGaBladeKind.DIRECTION
        if cz:
            return CGaBladeKind.FLAT
        if wz:
            raise RuntimeError("Unknown IPNS blade kind: ∞∧X = 0 but ∞⌋X ≠ 0 (this is an OPNS flat).")
        return CGaBladeKind.TANGENT if self._is_null_blade(b) else CGaBladeKind.ROUND

    def get_blade_kind(self, b) -> CGaBladeKind:
        wz = self._is_ei_wedge_zero(b)
        cz = self._is_ei_contraction_zero(b)
        if wz and cz:
            return CGaBladeKind.DIRECTION
        if wz != cz:
            return CGaBladeKind.FLAT
        return CGaBladeKind.TANGENT if self._is_null_blade(b) else CGaBladeKind.ROUND

    # ------------------------------------------------------------------ is-same
    def _is_same(self, decoder, b1, b2, normalize_attitudes: bool, tolerance: float) -> bool:
        return decoder(b1).is_same_as(decoder(b2), normalize_attitudes, tolerance)

    def is_same_opns_direction(self, b1, b2, normalize_attitudes=False, tolerance=DEFAULT_TOLERANCE) -> bool:
        return self._is_same(self.decode_opns_direction, b1, b2, normalize_attitudes, tolerance)

    def is_same_opns_flat(self, b1, b2, normalize_attitudes=False, tolerance=DEFAULT_TOLERANCE) -> bool:
        return self._is_same(self.decode_opns_flat, b1, b2, normalize_attitudes, tolerance)

    def is_same_opns_tangent(self, b1, b2, normalize_attitudes=False, tolerance=DEFAULT_TOLERANCE) -> bool:
        return self._is_same(self.decode_opns_tangent, b1, b2, normalize_attitudes, tolerance)

    def is_same_opns_round(self, b1, b2, normalize_attitudes=False, tolerance=DEFAULT_TOLERANCE) -> bool:
        return self._is_same(self.decode_opns_round, b1, b2, normalize_attitudes, tolerance)

    def is_same_opns_blade(self, b1, b2, normalize_attitudes=False, tolerance=DEFAULT_TOLERANCE) -> bool:
        return self._is_same(self.decode_opns_blade, b1, b2, normalize_attitudes, tolerance)

    def is_same_ipns_direction(self, b1, b2, normalize_attitudes=False, tolerance=DEFAULT_TOLERANCE) -> bool:
        return self._is_same(self.decode_ipns_direction, b1, b2, normalize_attitudes, tolerance)

    def is_same_ipns_flat(self, b1, b2, normalize_attitudes=False, tolerance=DEFAULT_TOLERANCE) -> bool:
        return self._is_same(self.decode_ipns_flat, b1, b2, normalize_attitudes, tolerance)

    def is_same_ipns_tangent(self, b1, b2, normalize_attitudes=False, tolerance=DEFAULT_TOLERANCE) -> bool:
        return self._is_same(self.decode_ipns_tangent, b1, b2, normalize_attitudes, tolerance)

    def is_same_ipns_round(self, b1, b2, normalize_attitudes=False, tolerance=DEFAULT_TOLERANCE) -> bool:
        return self._is_same(self.decode_ipns_round, b1, b2, normalize_attitudes, tolerance)

    def is_same_ipns_blade(self, b1, b2, normalize_attitudes=False, tolerance=DEFAULT_TOLERANCE) -> bool:
        return self._is_same(self.decode_ipns_blade, b1, b2, normalize_attitudes, tolerance)

    # ------------------------------------------------------------------ helpers shared by the decoders
    def _contract_ei(self, b):
        return b.vector_left_contraction(self._cga_ei_neg_vector)

    def _contract_eo(self, b):
        return b.vector_left_contraction(self._cga_eo_neg_vector)

    def _point_vector(self, point) -> np.ndarray:
        """``ToCGaPointVector``: the unit-weight conformal point ``p + e_o + ½|p|² e_∞`` in the ``{e_±}`` basis."""
        p = vec(point)
        n = self.euclidean_space_base.dimensions
        if p.shape[0] != n:
            raise ValueError(f"Point dimension must be {n}.")
        q = np.zeros(self._dim)
        q[:n] = p
        sq = float(p @ p)
        q[-2] = -0.5 + 0.5 * sq
        q[-1] = 0.5 + 0.5 * sq
        return q

    def _ipw(self) -> float:
        return self._space.inverse_pseudoscalar_weight()

    # ------------------------------------------------------------------ blade decoders
    def decode_opns_direction(self, b) -> CanonicalCGaBladeComponents:
        att = self.get_cga_euclidean_part(self._contract_eo(b))
        if att.subspace_dimensions % 2 == 1:
            att = att.negative()
        return self._components.direction_from_attitude(self, att)

    def decode_vga_direction(self, b) -> CanonicalCGaBladeComponents:
        return self._components.direction_from_attitude(self, self.get_cga_euclidean_part(b))

    def decode_opns_hyper_plane(self, b, probe_point=None) -> CanonicalCGaBladeComponents:
        return self.decode_ipns_hyper_plane(b.ga_dual(), probe_point)

    def decode_opns_flat(self, b, probe_point=None) -> CanonicalCGaBladeComponents:
        cga_att = self._contract_eo(self._contract_ei(b))
        att = self.get_cga_euclidean_part(cga_att)
        if cga_att.grade % 2 == 1:
            att = att.negative()
        q = self._cga_eo_vector if probe_point is None else self._point_vector(probe_point)
        v = _array(b.project_vector(q))
        w = self._eo_coefficient(v)
        center = self._extract_euclidean_point(v, w)
        return self._components.flat_from_attitude(self, att, center)

    def decode_opns_tangent(self, b) -> CanonicalCGaBladeComponents:
        c = self._contract_ei(b)
        att = self.get_cga_euclidean_part(c)
        center = self._decode_round(b, is_tangent=True)[0]
        return self._components.tangent_from_attitude(self, att, center)

    def decode_opns_hyper_sphere(self, b) -> CanonicalCGaBladeComponents:
        return self.decode_ipns_hyper_sphere(b.ga_dual())

    def decode_opns_round(self, b) -> CanonicalCGaBladeComponents:
        c = self._contract_ei(b)
        return self._components.round_from_attitude(self, self.get_cga_euclidean_part(c), *self._decode_round(b))

    def decode_opns_blade(self, b, probe_point=None) -> CanonicalCGaBladeComponents:
        kind = self.get_opns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_opns_round(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_opns_tangent(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_opns_flat(b, probe_point)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_opns_direction(b)
        raise ValueError("Invalid OPNS subspace kind.")

    def decode_ipns_direction(self, b) -> CanonicalCGaBladeComponents:
        normal = self.get_cga_euclidean_part(self._contract_eo(b))
        k = self.euclidean_space_base.dimensions - normal.subspace_dimensions
        if k % 2 == 1:
            normal = normal.negative()
        return self._components.direction_from_normal(self, normal)

    def decode_ipns_hyper_plane(self, b, probe_point=None) -> CanonicalCGaBladeComponents:
        s = _array(b.to_vector())
        return self._components.flat_from_normal(
            self, self._ipns_hyper_plane_vga_normal_core(s), self._ipns_hyper_plane_center_core(s, probe_point))

    def decode_ipns_flat(self, b, probe_point=None) -> CanonicalCGaBladeComponents:
        if b.subspace_dimensions == 1:
            return self.decode_ipns_hyper_plane(b, probe_point)
        normal = self.get_cga_euclidean_part(b)
        k = self.euclidean_space_base.dimensions - normal.subspace_dimensions
        if k % 2 == 0:
            normal = normal.negative()
        center = self.decode_ipns_flat_center(b, probe_point)
        return self._components.flat_from_normal(self, normal, center)

    def decode_ipns_tangent(self, b) -> CanonicalCGaBladeComponents:
        c = self._contract_ei(b)
        n = self.euclidean_space_base.dimensions
        sign = -1.0 if (n & 2) == 0 else 1.0
        normal = self.get_cga_euclidean_part(c.times(sign * self._ipw()))
        center = self._decode_round(b, is_tangent=True)[0]
        return self._components.tangent_from_normal(self, normal, center)

    def decode_ipns_round(self, b) -> CanonicalCGaBladeComponents:
        c = self._contract_ei(b)
        n = self.euclidean_space_base.dimensions
        sign = float((n & 2) - 1)
        normal = self.get_cga_euclidean_part(c.times(sign * self._ipw()))
        return self._components.round_from_normal(
            self, normal, *self._decode_round(b, is_ipns=True))

    def decode_ipns_blade(self, b, probe_point=None) -> CanonicalCGaBladeComponents:
        kind = self.get_ipns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_ipns_round(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_ipns_tangent(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_ipns_flat(b, probe_point)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_ipns_direction(b)
        raise ValueError("Invalid IPNS subspace kind.")

    # ------------------------------------------------------------------ CGA-embedded attitudes
    def decode_opns_direction_cga_attitude(self, b):
        a = self._contract_eo(b)
        return a.negative() if a.subspace_dimensions % 2 == 1 else a

    def decode_opns_hyper_plane_cga_attitude(self, b):
        return self.decode_ipns_hyper_plane_cga_attitude(b.ga_dual())

    def decode_opns_flat_cga_attitude(self, b):
        a = self._contract_eo(self._contract_ei(b))
        return a.negative() if a.grade % 2 == 1 else a

    def decode_opns_tangent_cga_attitude(self, b):
        return self.euclidean_subspace(self.decode_opns_tangent_vga_attitude(b))

    def decode_opns_hyper_sphere_cga_attitude(self, b):
        return self.euclidean_subspace(self.decode_opns_hyper_sphere_vga_attitude(b))

    def decode_opns_round_cga_attitude(self, b):
        return self.euclidean_subspace(self.decode_opns_round_vga_attitude(b))

    def decode_opns_blade_cga_attitude(self, b):
        """Dispatches to the per-kind decoder, as :meth:`decode_ipns_blade_cga_attitude` does.

        The C#-ported body returned the raw ``e_∞``/``e_o`` contractions instead: without the sign
        correction of odd-grade attitudes, and with the non-Euclidean (``e_o``) part left in for rounds
        and tangents, so it disagreed with ``decode_opns_<kind>_cga_attitude``.
        """
        kind = self.get_opns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_opns_round_cga_attitude(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_opns_tangent_cga_attitude(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_opns_flat_cga_attitude(b)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_opns_direction_cga_attitude(b)
        raise ValueError("Invalid or undefined OPNS subspace kind.")

    def decode_ipns_direction_cga_attitude(self, b):
        return self.euclidean_subspace(self.decode_ipns_direction_vga_attitude(b))

    def decode_ipns_hyper_plane_cga_attitude(self, b):
        return self.euclidean_subspace(self.decode_ipns_hyper_plane_vga_attitude(b))

    def decode_ipns_flat_cga_attitude(self, b):
        return self.euclidean_subspace(self.decode_ipns_flat_vga_attitude(b))

    def decode_ipns_tangent_cga_attitude(self, b):
        if b.subspace_dimensions == 1:
            s = _array(b.to_vector())
            return weighted(self.euclidean_pseudoscalar, -(self._eo_coefficient(s)))
        normal = self.get_cga_euclidean_part(self._contract_ei(b).times(self._ipw()))
        if (self.euclidean_space_base.dimensions & 2) == 0:
            normal = normal.negative()
        return self.euclidean_subspace(normal.ga_undual())

    def decode_ipns_hyper_sphere_cga_attitude(self, b):
        w = self._space.inner_product(self._cga_ei_neg_vector, b.to_vector())
        return weighted(self.euclidean_pseudoscalar, -w)

    def decode_ipns_round_cga_attitude(self, b):
        return self.euclidean_subspace(self.decode_ipns_round_vga_attitude(b))

    def decode_ipns_blade_cga_attitude(self, b):
        kind = self.get_ipns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_ipns_round_cga_attitude(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_ipns_tangent_cga_attitude(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_ipns_flat_cga_attitude(b)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_ipns_direction_cga_attitude(b)
        raise ValueError("Invalid or undefined IPNS subspace kind.")

    # ------------------------------------------------------------------ VGA attitudes
    def decode_opns_direction_vga_attitude(self, b):
        att = self.get_cga_euclidean_part(self._contract_eo(b))
        return att.negative() if att.subspace_dimensions % 2 == 1 else att

    def decode_opns_hyper_plane_vga_attitude(self, b):
        return self.decode_ipns_hyper_plane_vga_attitude(b.ga_dual())

    def decode_opns_flat_vga_attitude(self, b):
        cga_att = self._contract_eo(self._contract_ei(b))
        att = self.get_cga_euclidean_part(cga_att)
        return att.negative() if cga_att.grade % 2 == 1 else att

    def decode_opns_tangent_vga_attitude(self, b):
        if b.subspace_dimensions == self._dim - 1:
            s = _array(b.ga_undual().to_vector())
            w = self._eo_coefficient(s)
            sign = float((self.euclidean_space_base.dimensions & 2) - 1)
            return weighted(self.euclidean_space_base.pseudoscalar, sign * w)
        return self.get_cga_euclidean_part(self._contract_ei(b))

    def decode_opns_hyper_sphere_vga_attitude(self, b):
        return self.get_cga_euclidean_part(self._contract_ei(b))

    def decode_opns_round_vga_attitude(self, b):
        return self.get_cga_euclidean_part(self._contract_ei(b))

    def decode_opns_blade_vga_attitude(self, b):
        kind = self.get_opns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_opns_round_vga_attitude(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_opns_tangent_vga_attitude(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_opns_flat_vga_attitude(b)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_opns_direction_vga_attitude(b)
        raise ValueError("Invalid or undefined OPNS subspace kind.")

    def decode_ipns_direction_vga_attitude(self, b):
        return self.decode_ipns_direction_vga_normal(b).ga_undual()

    def decode_ipns_hyper_plane_vga_attitude(self, b):
        """The (n-1)-blade dual to the normal."""
        return self._ipns_hyper_plane_vga_normal_core(_array(b.to_vector())).ga_undual()

    def decode_ipns_flat_vga_attitude(self, b):
        return self.decode_ipns_flat_vga_normal(b).ga_undual()

    def decode_ipns_tangent_vga_attitude(self, b):
        if b.subspace_dimensions == 1:
            s = _array(b.to_vector())
            return weighted(self.euclidean_space_base.pseudoscalar, -(self._eo_coefficient(s)))
        normal = self.get_cga_euclidean_part(self._contract_ei(b).times(self._ipw()))
        if (self.euclidean_space_base.dimensions & 2) == 0:
            normal = normal.negative()
        return normal.ga_undual()

    def decode_ipns_hyper_sphere_vga_attitude(self, b):
        w = self._space.inner_product(self._cga_ei_neg_vector, b.to_vector())
        return weighted(self.euclidean_space_base.pseudoscalar, -w)

    def decode_ipns_round_vga_attitude(self, b):
        return self.decode_ipns_round_vga_normal(b).ga_undual()

    def decode_ipns_blade_vga_attitude(self, b):
        kind = self.get_ipns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_ipns_round_vga_attitude(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_ipns_tangent_vga_attitude(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_ipns_flat_vga_attitude(b)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_ipns_direction_vga_attitude(b)
        raise ValueError("Invalid or undefined IPNS subspace kind.")

    # ------------------------------------------------------------------ CGA-embedded normals
    def decode_opns_direction_cga_normal(self, b):
        return self.euclidean_subspace(self.decode_opns_direction_vga_normal(b))

    def decode_opns_hyper_plane_cga_normal(self, b):
        return self.euclidean_subspace(self.decode_opns_hyper_plane_vga_normal(b))

    def decode_opns_flat_cga_normal(self, b):
        return self.euclidean_subspace(self.decode_opns_flat_vga_normal(b))

    def decode_opns_tangent_cga_normal(self, b):
        if b.subspace_dimensions == self._dim - 1:
            s = _array(b.ga_undual().to_vector())
            w = self._eo_coefficient(s)
            sign = float((self.euclidean_space_base.dimensions & 2) - 1)
            return weighted(self._space.scalar, sign * w)
        return self.euclidean_subspace(self.get_cga_euclidean_part(self._contract_ei(b)).ga_dual())

    def decode_opns_hyper_sphere_cga_normal(self, b):
        return self.euclidean_subspace(self.decode_opns_hyper_sphere_vga_normal(b))

    def decode_opns_round_cga_normal(self, b):
        return self.euclidean_subspace(self.decode_opns_round_vga_normal(b))

    def decode_opns_blade_cga_normal(self, b):
        kind = self.get_opns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_opns_round_cga_normal(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_opns_tangent_cga_normal(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_opns_flat_cga_normal(b)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_opns_direction_cga_normal(b)
        raise ValueError("Invalid or undefined OPNS subspace kind.")

    def decode_ipns_direction_cga_normal(self, b):
        a = self._contract_eo(b)
        k = self.euclidean_space_base.dimensions - a.subspace_dimensions
        return a.negative() if k % 2 == 1 else a

    def decode_ipns_hyper_plane_cga_normal(self, b):
        return self.euclidean_subspace(self.decode_ipns_hyper_plane_vga_normal(b))

    def decode_ipns_flat_cga_normal(self, b):
        return self.euclidean_subspace(self.decode_ipns_flat_vga_normal(b))

    def decode_ipns_tangent_cga_normal(self, b):
        if b.subspace_dimensions == 1:
            s = _array(b.to_vector())
            return weighted(self._space.scalar, -(self._eo_coefficient(s)))
        normal = self.get_cga_euclidean_part(self._contract_ei(b).times(self._ipw()))
        if (self.euclidean_space_base.dimensions & 2) == 0:
            normal = normal.negative()
        return self.euclidean_subspace(normal)

    def decode_ipns_hyper_sphere_cga_normal(self, b):
        w = self._space.inner_product(self._cga_ei_neg_vector, b.to_vector())
        return weighted(self._space.scalar, -w)

    def decode_ipns_round_cga_normal(self, b):
        return self.euclidean_subspace(self.decode_ipns_round_vga_normal(b))

    def decode_ipns_blade_cga_normal(self, b):
        kind = self.get_ipns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_ipns_round_cga_normal(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_ipns_tangent_cga_normal(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_ipns_flat_cga_normal(b)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_ipns_direction_cga_normal(b)
        raise ValueError("Invalid or undefined IPNS subspace kind.")

    # ------------------------------------------------------------------ VGA normals
    def decode_opns_direction_vga_normal(self, b):
        return self.decode_opns_direction_vga_attitude(b).ga_dual()

    def decode_opns_hyper_plane_vga_normal(self, b):
        return self.decode_ipns_hyper_plane_vga_normal(b.ga_dual())

    def decode_opns_flat_vga_normal(self, b):
        return self.decode_opns_flat_vga_attitude(b).ga_dual()

    def decode_opns_tangent_vga_normal(self, b):
        if b.subspace_dimensions == self._dim - 1:
            s = _array(b.ga_undual().to_vector())
            w = self._eo_coefficient(s)
            sign = float((self.euclidean_space_base.dimensions & 2) - 1)
            return weighted(self.euclidean_space_base.scalar, sign * w)
        return self.get_cga_euclidean_part(self._contract_ei(b)).ga_dual()

    def decode_opns_hyper_sphere_vga_normal(self, b):
        return self.decode_ipns_hyper_sphere_vga_normal(b.ga_dual())

    def decode_opns_round_vga_normal(self, b):
        return self.decode_opns_round_vga_attitude(b).ga_dual()

    def decode_opns_blade_vga_normal(self, b):
        kind = self.get_opns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_opns_round_vga_normal(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_opns_tangent_vga_normal(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_opns_flat_vga_normal(b)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_opns_direction_vga_normal(b)
        raise ValueError("Invalid or undefined OPNS subspace kind.")

    def decode_ipns_direction_vga_normal(self, b):
        normal = self.get_cga_euclidean_part(self._contract_eo(b))
        k = self.euclidean_space_base.dimensions - normal.subspace_dimensions
        return normal.negative() if k % 2 == 1 else normal

    def decode_ipns_hyper_plane_vga_normal(self, b):
        return self._ipns_hyper_plane_vga_normal_core(_array(b.to_vector()))

    def decode_ipns_flat_vga_normal(self, b):
        normal = self.get_cga_euclidean_part(b)
        k = self.euclidean_space_base.dimensions - normal.subspace_dimensions
        return normal.negative() if k % 2 == 0 else normal

    def decode_ipns_tangent_vga_normal(self, b):
        if b.subspace_dimensions == 1:
            s = _array(b.to_vector())
            return weighted(self.euclidean_space_base.scalar, -(self._eo_coefficient(s)))
        normal = self.get_cga_euclidean_part(self._contract_ei(b).times(self._ipw()))
        if (self.euclidean_space_base.dimensions & 2) == 0:
            normal = normal.negative()
        return normal

    def decode_ipns_hyper_sphere_vga_normal(self, b):
        w = self._space.inner_product(self._cga_ei_neg_vector, b.to_vector())
        return weighted(self.euclidean_space_base.scalar, -w)

    def decode_ipns_round_vga_normal(self, b):
        sign = float((self.euclidean_space_base.dimensions & 2) - 1)
        return self.get_cga_euclidean_part(self._contract_ei(b).times(sign * self._ipw()))

    def decode_ipns_blade_vga_normal(self, b):
        kind = self.get_ipns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_ipns_round_vga_normal(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_ipns_tangent_vga_normal(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_ipns_flat_vga_normal(b)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_ipns_direction_vga_normal(b)
        raise ValueError("Invalid or undefined IPNS subspace kind.")

    # ------------------------------------------------------------------ weights
    def _euclidean_norm_of_vector(self, b) -> float:
        s = _array(b.to_vector())
        sq = 0.0
        for i in range(self.euclidean_space_base.dimensions):
            sq += s[i] * s[i]
        return math.sqrt(sq)

    def decode_opns_direction_weight(self, b) -> float:
        return self._contract_eo(b).magnitude()

    def decode_opns_hyper_plane_weight(self, b) -> float:
        return self.decode_ipns_hyper_plane_weight(b.ga_dual())

    def decode_opns_flat_weight(self, b) -> float:
        return self._contract_eo(self._contract_ei(b)).magnitude()

    def decode_opns_tangent_weight(self, b) -> float:
        return self._contract_ei(b).magnitude()

    def decode_opns_hyper_sphere_weight(self, b) -> float:
        return self._contract_ei(b).magnitude()

    def decode_opns_round_weight(self, b) -> float:
        return self._contract_ei(b).magnitude()

    def decode_opns_blade_weight(self, b) -> float:
        kind = self.get_opns_blade_kind(b)
        if kind in (CGaBladeKind.ROUND, CGaBladeKind.TANGENT):
            return self._contract_ei(b).magnitude()
        if kind == CGaBladeKind.FLAT:
            return self._contract_eo(self._contract_ei(b)).magnitude()
        if kind == CGaBladeKind.DIRECTION:
            return self._contract_eo(b).magnitude()
        raise ValueError()

    def decode_ipns_direction_weight(self, b) -> float:
        return self._contract_eo(b).magnitude()

    def decode_ipns_hyper_plane_weight(self, b) -> float:
        """``|n|`` of ``π = n + δ e_∞``."""
        return self._euclidean_norm_of_vector(b)

    def decode_ipns_flat_weight(self, b) -> float:
        if b.subspace_dimensions == 1:
            return self._euclidean_norm_of_vector(b)
        return self.get_cga_euclidean_part(b).magnitude()

    def decode_ipns_tangent_weight(self, b) -> float:
        return self._contract_ei(b).magnitude()

    def decode_ipns_hyper_sphere_weight(self, b) -> float:
        return abs(self._eo_coefficient(b.to_vector()) if has_rates(b) else b.get_cga_vector_eo_scalar())

    def decode_ipns_round_weight(self, b) -> float:
        return self._contract_ei(b).magnitude()

    def decode_ipns_blade_weight(self, b) -> float:
        kind = self.get_ipns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_ipns_round_weight(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_ipns_tangent_weight(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_ipns_flat_weight(b)
        if kind == CGaBladeKind.DIRECTION:
            return self.decode_ipns_direction_weight(b)
        raise ValueError("Invalid or undefined IPNS subspace kind.")

    def decode_direction_weight(self, b) -> float:
        return self._contract_eo(b).magnitude()

    def decode_flat_weight(self, b) -> float:
        wz = self._is_ei_wedge_zero(b)
        cz = self._is_ei_contraction_zero(b)
        if wz and not cz:
            return self.decode_opns_flat_weight(b)
        if not wz and cz:
            return self.decode_ipns_flat_weight(b)
        raise RuntimeError("The CGA blade is not a flat!")

    def decode_tangent_weight(self, b) -> float:
        return self._contract_ei(b).magnitude()

    def decode_round_weight(self, b) -> float:
        return self._contract_ei(b).magnitude()

    def decode_blade_weight(self, b) -> float:
        wz = self._is_ei_wedge_zero(b)
        cz = self._is_ei_contraction_zero(b)
        if wz and cz:
            return self._contract_eo(b).magnitude()
        if wz and not cz:
            return self._contract_eo(self._contract_ei(b)).magnitude()
        if not wz and cz:
            return self.get_cga_euclidean_part(b).magnitude()
        return self._contract_ei(b).magnitude()

    # ------------------------------------------------------------------ centers
    def decode_opns_hyper_plane_center(self, b, probe_point=None) -> np.ndarray:
        return self.decode_ipns_hyper_plane_center(b.ga_dual(), probe_point)

    def decode_opns_flat_center(self, b, probe_point=None) -> np.ndarray:
        q = self._cga_eo_vector if probe_point is None else self._point_vector(probe_point)
        v = _array(b.project_vector(q))
        return self._extract_euclidean_point(v, self._eo_coefficient(v))

    def decode_opns_tangent_center(self, b) -> np.ndarray:
        return self._decode_round(b, is_tangent=True)[0]

    def decode_opns_hyper_sphere_center(self, b) -> np.ndarray:
        return self.decode_ipns_hyper_sphere_center(b.ga_dual())

    def decode_opns_round_center(self, b) -> np.ndarray:
        return self._decode_round(b)[0]

    def decode_opns_blade_center(self, b, probe_point=None) -> np.ndarray:
        kind = self.get_opns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_opns_round_center(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_opns_tangent_center(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_opns_flat_center(b, probe_point)
        if kind == CGaBladeKind.DIRECTION:
            return np.zeros(self.euclidean_space_base.dimensions)
        raise ValueError("Invalid or undefined OPNS subspace kind.")

    def decode_ipns_hyper_plane_center(self, b, probe_point=None) -> np.ndarray:
        return self._ipns_hyper_plane_center_core(_array(b.to_vector()), probe_point)

    def decode_ipns_flat_center(self, b, probe_point=None) -> np.ndarray:
        if b.subspace_dimensions == 1:
            return self._ipns_hyper_plane_center_core(_array(b.to_vector()), probe_point)
        q = self._cga_eo_vector if probe_point is None else self._point_vector(probe_point)
        v = _array(b.reject_vector(q))
        return self._extract_euclidean_point(v, self._eo_coefficient(v))

    def decode_ipns_tangent_center(self, b) -> np.ndarray:
        return self._decode_round(b, is_tangent=True)[0]

    def decode_ipns_round_center(self, b) -> np.ndarray:
        return self._decode_round(b)[0]

    def decode_ipns_blade_center(self, b, probe_point=None) -> np.ndarray:
        kind = self.get_ipns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_ipns_round_center(b)
        if kind == CGaBladeKind.TANGENT:
            return self.decode_ipns_tangent_center(b)
        if kind == CGaBladeKind.FLAT:
            return self.decode_ipns_flat_center(b, probe_point)
        if kind == CGaBladeKind.DIRECTION:
            return np.zeros(self.euclidean_space_base.dimensions)
        raise ValueError("Invalid or undefined IPNS subspace kind.")

    def decode_opns_hyper_sphere_weight_and_center(self, b):
        return self.decode_ipns_hyper_sphere_weight_and_center(b.ga_dual())

    def decode_opns_hyper_sphere_center_and_squared_radius(self, b):
        return self.decode_ipns_hyper_sphere_center_and_squared_radius(b.ga_dual())

    def decode_opns_round_center_and_squared_radius(self, b):
        return CenterAndSquaredRadius(*self._decode_round(b))

    def decode_ipns_round_center_and_squared_radius(self, b):
        return CenterAndSquaredRadius(*self._decode_round(b, is_ipns=True))

    # ------------------------------------------------------------------ radii
    def decode_opns_hyper_sphere_squared_radius(self, b) -> float:
        return self.decode_ipns_hyper_sphere_squared_radius(b.ga_dual())

    def decode_opns_round_squared_radius(self, b) -> float:
        return self._decode_round(b)[1]

    def decode_opns_blade_squared_radius(self, b) -> float:
        kind = self.get_opns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_opns_round_squared_radius(b)
        if kind in (CGaBladeKind.TANGENT, CGaBladeKind.FLAT, CGaBladeKind.DIRECTION):
            return 0.0
        raise ValueError("Invalid or undefined OPNS subspace kind.")

    def decode_ipns_round_squared_radius(self, b) -> float:
        return self._decode_round(b, is_ipns=True)[1]

    def decode_ipns_blade_squared_radius(self, b) -> float:
        kind = self.get_ipns_blade_kind(b)
        if kind == CGaBladeKind.ROUND:
            return self.decode_ipns_round_squared_radius(b)
        if kind in (CGaBladeKind.TANGENT, CGaBladeKind.FLAT, CGaBladeKind.DIRECTION):
            return 0.0
        raise ValueError("Invalid or undefined IPNS subspace kind.")

    # ------------------------------------------------------------------ distances and containment
    def opns_flat_contains_point(self, b, point) -> bool:
        return abs(self.opns_flat_distance_to_point(b, point)) <= self.tolerances.geometric

    def opns_round_contains_point(self, b, point) -> bool:
        radius = math.sqrt(abs(self.decode_opns_round_squared_radius(b)))
        return abs(self.opns_round_distance_to_point(b, point)) <= self.tolerances.geometric * max(1.0, radius)

    def ipns_flat_contains_point(self, b, point) -> bool:
        return self._is_point_metric_orthogonal_to(b, point)

    def ipns_round_contains_point(self, b, point) -> bool:
        return self._is_point_metric_orthogonal_to(b, point)

    def opns_flat_distance_to_point(self, b, point) -> float:
        p = vec(point)
        return float(np.linalg.norm(p - self.decode_opns_flat_center(b, p)))

    def opns_tangent_distance_to_point(self, b, point) -> float:
        p = vec(point)
        return float(np.linalg.norm(p - self.decode_opns_tangent_center(b)))

    def opns_round_distance_to_point(self, b, point) -> float:
        center, sq_r = self.decode_opns_round_center_and_squared_radius(b)
        radius = math.sqrt(sq_r) if sq_r > 0.0 else 0.0
        att = self.decode_opns_round_vga_attitude(b)
        v = vec(point) - center
        v_par = np.asarray(att.project_vector(v), dtype=float)
        v_perp_sq = 0.0
        for i in range(v.shape[0]):
            d = v[i] - v_par[i]
            v_perp_sq += d * d
        to_boundary = float(np.linalg.norm(v_par)) - radius
        return math.sqrt(v_perp_sq + to_boundary * to_boundary)

    def ipns_flat_distance_to_point(self, b, point) -> float:
        p = vec(point)
        return float(np.linalg.norm(p - self.decode_ipns_flat_center(b, p)))

    def ipns_tangent_distance_to_point(self, b, point) -> float:
        p = vec(point)
        return float(np.linalg.norm(p - self.decode_ipns_tangent_center(b)))

    def ipns_round_distance_to_point(self, b, point) -> float:
        center, sq_r = self.decode_ipns_round_center_and_squared_radius(b)
        radius = math.sqrt(sq_r) if sq_r > 0.0 else 0.0
        normal = self.decode_ipns_round_vga_normal(b)
        v = vec(point) - center
        v_perp = np.asarray(normal.project_vector(v), dtype=float)
        v_par_sq = 0.0
        for i in range(v.shape[0]):
            d = v[i] - v_perp[i]
            v_par_sq += d * d
        to_boundary = math.sqrt(v_par_sq) - radius
        return math.sqrt(float(v_perp @ v_perp) + to_boundary * to_boundary)

    # ------------------------------------------------------------------ supporting simplex
    def decode_opns_flat_simplex_points(self, b):
        return self.decode_opns_flat(b).get_supporting_simplex_points()

    def decode_opns_round_simplex_points(self, b):
        return self.decode_opns_round(b).get_supporting_simplex_points()

    def decode_ipns_flat_simplex_points(self, b):
        return self.decode_ipns_flat(b).get_supporting_simplex_points()

    def decode_ipns_round_simplex_points(self, b):
        return self.decode_ipns_round(b).get_supporting_simplex_points()

    # ------------------------------------------------------------------ blade conversion
    def opns_direction_to_flat(self, b, center):
        return self.opns_flat(center, self.decode_opns_direction(b).get_vga_attitude())

    def opns_direction_to_tangent(self, b, center):
        return self.opns_tangent(center, self.decode_opns_direction(b).get_vga_attitude())

    def opns_direction_to_round(self, b, center, squared_radius: float):
        return self.opns_round(center, self.decode_opns_direction(b).get_vga_attitude(), squared_radius)

    def opns_flat_to_direction(self, b):
        return self.opns_direction(self.decode_opns_flat_vga_attitude(b))

    def opns_flat_to_tangent(self, b, probe_point=None):
        return self.decode_opns_flat(b, probe_point).get_opns_tangent_blade()

    def opns_flat_to_round(self, b, squared_radius: float, probe_point=None):
        c = self.decode_opns_flat(b, probe_point)
        return self.opns_round(c.center, c.get_vga_attitude(), squared_radius)

    def opns_tangent_to_direction(self, b):
        return self.opns_direction(self.decode_opns_tangent_vga_attitude(b))

    def opns_tangent_to_flat(self, b):
        return self.decode_opns_tangent(b).get_opns_flat_blade()

    def opns_tangent_to_round(self, b, squared_radius: float):
        c = self.decode_opns_tangent(b)
        return self.opns_round(c.center, c.get_vga_attitude(), squared_radius)

    def opns_round_to_direction(self, b):
        return self.opns_direction(self.decode_opns_round_vga_attitude(b))

    def opns_round_to_flat(self, b):
        c = self._contract_ei(b)
        return self.opns_flat(self._decode_round(b)[0], self.get_cga_euclidean_part(c))

    def opns_round_to_tangent(self, b):
        c = self._contract_ei(b)
        return self.opns_tangent(self._decode_round(b)[0], self.get_cga_euclidean_part(c))

    def ipns_direction_to_flat(self, b, center):
        return self.ipns_flat(center, self.decode_ipns_direction(b).get_vga_attitude())

    def ipns_direction_to_tangent(self, b, center):
        return self.ipns_tangent(center, self.decode_ipns_direction(b).get_vga_attitude())

    def ipns_direction_to_round(self, b, center, squared_radius: float):
        return self.ipns_round(center, self.decode_ipns_direction(b).get_vga_attitude(), squared_radius)

    def ipns_flat_to_direction(self, b):
        return self.ipns_direction(self.decode_ipns_flat_vga_attitude(b))

    def ipns_flat_to_tangent(self, b, probe_point=None):
        return self.decode_ipns_flat(b, probe_point).get_ipns_tangent_blade()

    def ipns_flat_to_round(self, b, squared_radius: float, probe_point=None):
        c = self.decode_ipns_flat(b, probe_point)
        return self.ipns_round(c.center, c.get_vga_attitude(), squared_radius)

    def ipns_tangent_to_direction(self, b):
        return self.ipns_direction(self.decode_ipns_tangent_vga_attitude(b))

    def ipns_tangent_to_flat(self, b):
        return self.decode_ipns_tangent(b).get_ipns_flat_blade()

    def ipns_tangent_to_round(self, b, squared_radius: float):
        c = self.decode_ipns_tangent(b)
        return self.ipns_round(c.center, c.get_vga_attitude(), squared_radius)

    def ipns_round_to_direction(self, b):
        return self.ipns_direction(self.decode_ipns_round_vga_attitude(b))

    def ipns_round_to_flat(self, b):
        c = self._contract_ei(b)
        return self.ipns_flat(self._decode_round(b)[0], self._ipns_round_attitude_from_contraction(c))

    def ipns_round_to_tangent(self, b):
        c = self._contract_ei(b)
        return self.ipns_tangent(self._decode_round(b)[0], self._ipns_round_attitude_from_contraction(c))

    # ------------------------------------------------------------------ normalization
    def _normalized(self, b, weight: float):
        return b if abs(weight) <= self.tolerances.zero else b.divide(weight)

    def normalize_opns_direction(self, b):
        return self._normalized(b, self.decode_opns_direction_weight(b))

    def normalize_opns_flat(self, b):
        return self._normalized(b, self.decode_opns_flat_weight(b))

    def normalize_opns_tangent(self, b):
        return self._normalized(b, self.decode_opns_tangent_weight(b))

    def normalize_opns_round(self, b):
        return self._normalized(b, self.decode_opns_round_weight(b))

    def normalize_opns_blade(self, b):
        return self._normalized(b, self.decode_opns_blade_weight(b))

    def normalize_ipns_direction(self, b):
        return self._normalized(b, self.decode_ipns_direction_weight(b))

    def normalize_ipns_flat(self, b):
        return self._normalized(b, self.decode_ipns_flat_weight(b))

    def normalize_ipns_tangent(self, b):
        return self._normalized(b, self.decode_ipns_tangent_weight(b))

    def normalize_ipns_round(self, b):
        return self._normalized(b, self.decode_ipns_round_weight(b))

    def normalize_ipns_blade(self, b):
        return self._normalized(b, self.decode_ipns_blade_weight(b))

    def normalize_direction(self, b):
        return self._normalized(b, self.decode_direction_weight(b))

    def normalize_flat(self, b):
        return self._normalized(b, self.decode_flat_weight(b))

    def normalize_tangent(self, b):
        return self._normalized(b, self.decode_tangent_weight(b))

    def normalize_round(self, b):
        return self._normalized(b, self.decode_round_weight(b))

    def normalize_blade(self, b):
        return self._normalized(b, self.decode_blade_weight(b))

    # ------------------------------------------------------------------ internal helpers
    def _is_ei_wedge_zero(self, b) -> bool:
        """``∞ ∧ X = 0``: the relative residual ``‖ê_∞ - QQᵀê_∞‖`` of the orthonormal basis ``Q``."""
        dim = self._dim
        k = b.subspace_dimensions
        if k >= dim or b.weight == 0.0:
            return True
        if k == 0:
            return False
        q = b.basis_matrix
        ep, em = self._e_plus_index, self._e_minus_index
        r = np.zeros(dim)
        r[ep] = r[em] = 1.0
        for j in range(k):
            c = q[ep, j] + q[em, j]
            if c == 0.0:
                continue
            r -= c * q[:, j]
        res_sq = 0.0
        for i in range(dim):
            res_sq += r[i] * r[i]
        return math.sqrt(res_sq) <= self.tolerances.geometric * math.sqrt(2.0)

    def _is_ei_contraction_zero(self, b) -> bool:
        """``∞ ⌋ X = 0``: ``‖QᵀM e_∞‖`` with ``⟨q_j, e_∞⟩ = q_j₊ - q_j₋``."""
        k = b.subspace_dimensions
        if k == 0 or b.weight == 0.0:
            return True
        q = b.basis_matrix
        ep, em = self._e_plus_index, self._e_minus_index
        s = 0.0
        for j in range(k):
            c = q[ep, j] - q[em, j]
            s += c * c
        return math.sqrt(s) <= self.tolerances.geometric * math.sqrt(2.0)

    def _ipns_hyper_plane_vga_normal_core(self, s: np.ndarray):
        n = self.euclidean_space_base.dimensions
        d = np.array(s[:n], dtype=float)
        sign = -1.0 if (n - 1) % 2 == 0 else 1.0
        normal = self.euclidean_space_base.vector(d, weight=sign)
        if normal.subspace_dimensions != 1:
            raise RuntimeError("Degenerate hyperplane: zero Euclidean normal component.")
        return normal

    def _ipns_hyper_plane_center_core(self, s: np.ndarray, probe_point) -> np.ndarray:
        """Foot point ``q - ((n·q - δ)/|n|²) n`` of ``π = n + δ e_∞`` (``q`` = origin when no probe)."""
        n = self.euclidean_space_base.dimensions
        n_sq = 0.0
        for i in range(n):
            n_sq += s[i] * s[i]
        delta = 0.5 * (s[self._e_plus_index] + s[self._e_minus_index])
        if not (math.sqrt(n_sq) > self.tolerances.zero * max(1.0, abs(delta))):
            raise RuntimeError("Degenerate hyperplane: zero Euclidean normal component.")
        if probe_point is None:
            f = delta / n_sq
            return np.array([f * s[i] for i in range(n)])
        q = vec(probe_point)
        if q.shape[0] != n:
            raise ValueError(f"Probe point dimension must be {n}.")
        n_dot_q = 0.0
        for i in range(n):
            n_dot_q += s[i] * q[i]
        g = (n_dot_q - delta) / n_sq
        return np.array([q[i] - g * s[i] for i in range(n)])

    def _ipns_round_attitude_from_contraction(self, c):
        sign = float((self.euclidean_space_base.dimensions & 2) - 1)
        return self.get_cga_euclidean_part(c.times(sign * self._ipw())).ga_undual()

    def _is_point_metric_orthogonal_to(self, b, point) -> bool:
        if point is None:
            raise ValueError("point")
        if b.subspace_dimensions == 0:
            # x ⌋ s = 0 for every vector x and scalar s: the IPNS of a scalar is the whole space
            # (C# returns ``Weight == 0``; see PORTING_NOTES.md, Geometry findings).
            vec(point)
            return True
        p = np.asarray(self.point(point).to_vector(), dtype=float)
        cross = np.asarray(b.get_metric_cross_vector(p), dtype=float)
        return float(np.linalg.norm(cross)) <= self.tolerances.geometric * float(np.linalg.norm(p))

    _ORIGIN_WEIGHT_RELATIVE_TOLERANCE = 64.0 * 2.220446049250313e-16

    @classmethod
    def _is_origin_weight_significant(cls, w: float, v) -> bool:
        return math.isfinite(w) and abs(w) > cls._ORIGIN_WEIGHT_RELATIVE_TOLERANCE * float(np.max(np.abs(v)) if len(v) else 0.0)

    def _try_decode_ipns_hyper_sphere_core(self, s: np.ndarray):
        """``σ = w(c + e_o + β e_∞)``: ``w = σ₋ - σ₊``, ``c = σ_E / w``, ``ρ² = |c|² - (σ₊ + σ₋)/w``.

        Returns ``(ok, w, center, squared_radius)``; ``ok`` is false when ``w`` is not significant.
        """
        n = self.euclidean_space_base.dimensions
        s_plus = s[self._e_plus_index]
        s_minus = s[self._e_minus_index]
        w = s_minus - s_plus
        center = np.zeros(n)
        if not self._is_origin_weight_significant(w, s):
            return False, w, center, 0.0
        scale = 1.0 / w
        c_sq = 0.0
        for i in range(n):
            ci = s[i] * scale
            center[i] = ci
            c_sq += ci * ci
        r_sq = c_sq - (s_plus + s_minus) * scale
        sq_r = 0.0 if abs(r_sq) <= self.tolerances.zero * max(1.0, c_sq) else r_sq
        return True, w, center, sq_r

    def decode_ipns_hyper_sphere(self, b) -> CanonicalCGaBladeComponents:
        ok, w, center, sq_r = self._try_decode_ipns_hyper_sphere_core(_array(b.to_vector()))
        if not ok:
            raise RuntimeError("Degenerate hypersphere: its e_o coefficient is zero.")
        att = weighted(self.euclidean_space_base.pseudoscalar, -w)
        if plain(sq_r) == 0.0:
            return self._components.tangent_from_attitude(self, att, center)
        return self._components.round_from_attitude(self, att, center, sq_r)

    def decode_ipns_hyper_sphere_center(self, b) -> np.ndarray:
        ok, _, center, _ = self._try_decode_ipns_hyper_sphere_core(_array(b.to_vector()))
        if not ok:
            raise RuntimeError("Degenerate hypersphere: cannot extract center from zero weight.")
        return center

    def decode_ipns_hyper_sphere_weight_and_center(self, b):
        ok, w, center, _ = self._try_decode_ipns_hyper_sphere_core(_array(b.to_vector()))
        if not ok:
            raise RuntimeError("Degenerate hypersphere: weight is zero.")
        return WeightAndCenter(abs(w), center)

    def decode_ipns_hyper_sphere_center_and_squared_radius(self, b):
        ok, _, center, sq_r = self._try_decode_ipns_hyper_sphere_core(_array(b.to_vector()))
        if not ok:
            raise RuntimeError("Degenerate hypersphere: weight is zero.")
        return CenterAndSquaredRadius(center, sq_r)

    def decode_ipns_hyper_sphere_squared_radius(self, b) -> float:
        ok, _, _, sq_r = self._try_decode_ipns_hyper_sphere_core(_array(b.to_vector()))
        return sq_r if ok else 0.0

    def _decode_round(self, b, is_ipns: bool = False, is_tangent: bool = False) -> tuple[np.ndarray, float]:
        """Centre and squared radius of a round or tangent, both independent of the weight of the blade.

        ``is_ipns`` changes only the sign of the squared radius. See :mod:`nuga.geometry._rounds`.
        """
        center, squared_radius = _rounds.decode(*self._to_null_coordinates(b.basis_matrix), is_tangent)
        return center, -squared_radius if is_ipns else squared_radius

    def _extract_euclidean_point(self, v: np.ndarray, w: float) -> np.ndarray:
        if not self._is_origin_weight_significant(w, v):
            raise RuntimeError("CGA element is a pure direction with no center.")
        n = self.euclidean_space_base.dimensions
        scale = 1.0 / w
        e = self._euclidean_coordinates(v)
        return np.array([e[i] * scale for i in range(n)])

    def _get_plane_unit_normal(self, plane) -> np.ndarray:
        """Unit normal of a grade-1 blade (the normal) or of a grade n-1 blade (the plane)."""
        if plane is None:
            raise ValueError("plane")
        n = self.euclidean_space_base.dimensions
        if plane.space_dimensions != n:
            raise ValueError(f"Plane ambient dimension must be {n}.")
        if plane.weight == 0.0:
            raise ValueError("Plane blade has zero weight.")
        # A20: grade 1 first, so at n = 2 the normal vector is not mistaken for the line.
        if plane.subspace_dimensions == 1:
            normal = np.asarray(plane.to_vector(), dtype=float)
        elif plane.subspace_dimensions == n - 1:
            normal = np.asarray(plane.ga_dual().to_vector(), dtype=float)
        else:
            raise ValueError("Expected a hyperplane (grade n−1) or its normal (grade 1).")
        norm = float(np.linalg.norm(normal))
        if not norm > self.tolerances.zero:
            raise ValueError("Plane normal is degenerate.")
        return normal / norm



class CanonicalCGaGeometricSpace(_CGaGeometricSpaceCore):
    """CGA encoder/decoder over ``CanonicalQuadraticSpace.minkowski(n + 2)``."""

    def __repr__(self) -> str:
        return f"CanonicalCGaGeometricSpace(n={self.euclidean_space_base.dimensions})"


__all__ = ["CanonicalCGaGeometricSpace"]
