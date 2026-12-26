"""Port of ``WittCGaGeometricSpace``: CGA over the Witt Minkowski space ``(e_0, e_1, e_2..e_{n+1})``.

The basis holds one null pair followed by the Euclidean directions:

* ``e_0 = e_o`` (index 0) and ``e_1 = -e_∞`` (index 1), with ``e_0·e_1 = 1``;
* the Euclidean directions start at index 2.

The public API is the same as :class:`CanonicalCGaGeometricSpace`, method for method. Only the
coordinate layout differs, so this class reuses the shared core and overrides the layout hooks,
the encoders and the versor builders that write coordinates directly.
"""

from __future__ import annotations

import math

import numpy as np

from ..similitudes.witt import WittSimilitude
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from ..subspaces.witt import WittSubspace
from ._rates import with_rates
from ._vectors import vec
from .canonical_cga import _array, _CGaGeometricSpaceCore
from .cga_components import WittCGaBladeComponents

EO_INDEX = 0
NEG_EI_INDEX = 1
EUCLIDEAN_OFFSET = 2


@with_rates("cga")
class WittCGaGeometricSpace(_CGaGeometricSpaceCore):
    """CGA encoder/decoder over ``WittQuadraticSpace.minkowski(n + 2)``."""

    _components = WittCGaBladeComponents

    # ------------------------------------------------------------------ construction
    @classmethod
    def create(cls, base=None, euclidean_space_base=None) -> "WittCGaGeometricSpace":
        """``create(n)``, ``create(euclidean_space)``, ``create(witt_space)`` or ``create(witt, euclidean)``."""
        if isinstance(base, (int, np.integer)):
            return cls(WittQuadraticSpace.minkowski(int(base) + 2), EuclideanQuadraticSpace.euclidean(int(base)))
        if isinstance(base, EuclideanQuadraticSpace):
            return cls(WittQuadraticSpace.minkowski(base.dimensions + 2), base)
        if euclidean_space_base is None:
            euclidean_space_base = EuclideanQuadraticSpace.euclidean(base.dimensions - 2)
        return cls(base, euclidean_space_base)

    def __init__(self, minkowski_space_base: WittQuadraticSpace, euclidean_space_base: EuclideanQuadraticSpace) -> None:
        if minkowski_space_base is None or euclidean_space_base is None:
            raise ValueError("Spaces cannot be None.")
        if minkowski_space_base.negative_dimensions != 1 or minkowski_space_base.positive_dimensions < 2:
            raise RuntimeError("The Witt space must have signature (n + 1, 1) with n ≥ 1.")
        if minkowski_space_base.dimensions - 2 != euclidean_space_base.dimensions:
            raise RuntimeError("Minkowski space dimensions must be Euclidean dimensions + 2.")
        self.minkowski_space_base = minkowski_space_base
        self.euclidean_space_base = euclidean_space_base
        dim = minkowski_space_base.dimensions
        eo = np.zeros(dim)
        eo[EO_INDEX] = 1.0
        self._cga_eo_vector = eo
        self._cga_eo_neg_vector = -eo
        ei_neg = np.zeros(dim)
        ei_neg[NEG_EI_INDEX] = 1.0
        self._cga_ei_neg_vector = ei_neg
        self._cga_ei = minkowski_space_base.vector(-ei_neg)

    def __repr__(self) -> str:
        return f"WittCGaGeometricSpace(n={self.euclidean_space_base.dimensions})"

    # ------------------------------------------------------------------ layout hooks
    def _eo_coefficient(self, v) -> float:
        return v[EO_INDEX]

    def _euclidean_rows(self) -> slice:
        return slice(EUCLIDEAN_OFFSET, EUCLIDEAN_OFFSET + self.euclidean_space_base.dimensions)

    def _euclidean_coordinates(self, v) -> np.ndarray:
        n = self.euclidean_space_base.dimensions
        return np.asarray(v, dtype=float)[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n]

    def _conformal_vector(self, center, squared_radius: float) -> np.ndarray:
        v = np.zeros(self._dim)
        self._write_conformal(v, center, squared_radius)
        return v

    @staticmethod
    def _write_conformal(col: np.ndarray, center, squared_radius: float) -> None:
        """``WriteConformalToSpan``: ``[1, -½(|c|² - ρ²), c]`` (point for ``ρ² = 0``, IPNS sphere otherwise)."""
        c_sq = 0.0
        for i in range(len(center)):
            ci = center[i]
            col[EUCLIDEAN_OFFSET + i] = ci
            c_sq += ci * ci
        col[EO_INDEX] = 1.0
        col[NEG_EI_INDEX] = -0.5 * (c_sq - squared_radius)

    def _check_point(self, p, name: str = "Point") -> np.ndarray:
        n_euclid = self._dim - 2
        pv = vec(p)
        if pv.shape[0] != n_euclid:
            raise ValueError(f"{name} dimension must be {n_euclid} to match the Euclidean subspace of this Minkowski space.")
        return pv

    # ------------------------------------------------------------------ basic blades
    def get_cga_euclidean_part(self, cga_blade: WittSubspace):
        """Rows ``2..n+1`` of the basis, re-orthonormalized in the Euclidean metric."""
        if cga_blade.subspace_dimensions == 0:
            return self.euclidean_space_base.scalar(cga_blade.weight)
        n = self.euclidean_space_base.dimensions
        basis = np.array(cga_blade.basis_matrix[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n, :], copy=True)
        return self.euclidean_space_base.subspace(basis, cga_blade.weight, assume_orthonormal=False)

    def eo(self, weight: float = 1.0) -> WittSubspace:
        v = np.zeros(self._dim)
        v[EO_INDEX] = 1.0
        return self._space.vector(v, weight=weight)

    def ei(self, weight: float = 1.0) -> WittSubspace:
        v = np.zeros(self._dim)
        v[NEG_EI_INDEX] = -1.0
        return self._space.vector(v, weight=weight)

    def euclidean_pseudoscalar(self, weight: float = 1.0) -> WittSubspace:
        dim = self._dim
        n = dim - 2
        basis = np.zeros((dim, n))
        for i in range(n):
            basis[EUCLIDEAN_OFFSET + i, i] = 1.0
        return self._space.subspace(basis, weight, assume_orthonormal=True)

    def euclidean_subspace(self, euclidean_direction, set_unit_weight: bool = False) -> WittSubspace:
        if euclidean_direction is None:
            raise ValueError("euclidean_direction")
        basis_e = euclidean_direction.basis_matrix
        k = euclidean_direction.subspace_dimensions
        weight = 1.0 if set_unit_weight else euclidean_direction.weight
        if k == 0:
            return self._space.scalar(weight)
        n = basis_e.shape[0]
        m = np.zeros((self._dim, k))
        m[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n, :] = basis_e
        return self._space.subspace(m, weight, assume_orthonormal=True)

    def point(self, vga_point, weight: float = 1.0) -> WittSubspace:
        """The null vector ``e_o + p + ½|p|² e_∞`` = ``[1, -½|p|², p]``."""
        return self._space.vector(self._conformal_vector(self._check_point(vga_point), 0.0), weight=weight)

    def ipns_hyper_sphere(self, p, squared_radius: float, weight: float = 1.0) -> WittSubspace:
        """``σ = e_o + c + ½(|c|² - ρ²) e_∞``."""
        if p is None:
            raise ValueError("p")
        pv = self._check_point(p)
        if not math.isfinite(squared_radius):
            raise ValueError("Squared radius must be finite.")
        return self._space.vector(self._conformal_vector(pv, squared_radius), weight=weight)

    def ipns_hyper_plane(self, normal, distance: float, weight: float = 1.0) -> WittSubspace:
        """``π = n + δ e_∞`` = ``[0, -δ, n]``."""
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
        self._write_ipns_plane(v, nv, distance, dim)
        return self._space.vector(v, weight=weight)

    def opns_round_seed(self, p, squared_radius: float, weight: float = 1.0) -> WittSubspace:
        """``S = e_o + p + ½(|p|² + ρ²) e_∞``."""
        if p is None:
            raise ValueError("p")
        return self._space.vector(self._conformal_vector(self._check_point(p), -squared_radius), weight=weight)

    # ------------------------------------------------------------------ OPNS / IPNS encoders
    def opns_direction(self, attitude, weight: float = 1.0) -> WittSubspace:
        """``E ∧ e_∞``: the last column is ``e_1 = -e_∞``, so the weight is negated."""
        dim = self._dim
        n = dim - 2
        k = attitude.subspace_dimensions
        m = np.zeros((dim, k + 1))
        m[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n, :k] = attitude.basis_matrix[:n, :]
        m[NEG_EI_INDEX, k] = 1.0
        return self._space.subspace(m, -weight * attitude.weight, assume_orthonormal=True)

    def _center_column(self, center, extra: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Column ``e_o + c + ½(|c|² + extra) e_∞`` (``conformal(c, -extra)``) and the centre array."""
        c = vec(center)
        return self._conformal_vector(c, -extra), c

    def _translated_columns(self, c: np.ndarray, a: np.ndarray) -> np.ndarray:
        """``WriteTranslatedBasisToSpan``: columns ``[0, -(c·a_i), a_i]``."""
        dim = self._dim
        n = dim - 2
        k = a.shape[1]
        m = np.zeros((dim, k))
        for col in range(k):
            dot = 0.0
            for i in range(n):
                ai = a[i, col]
                m[EUCLIDEAN_OFFSET + i, col] = ai
                dot += c[i] * ai
            m[EO_INDEX, col] = 0.0
            m[NEG_EI_INDEX, col] = -dot
        return m

    def opns_flat(self, center, attitude, weight: float = 1.0) -> WittSubspace:
        """``p ∧ E ∧ e_∞``: the last column is ``-e_1 = e_∞``."""
        if center is None or attitude is None:
            raise ValueError("center/attitude")
        dim = self._dim
        n = dim - 2
        k = attitude.subspace_dimensions
        m = np.zeros((dim, k + 2))
        m[:, 0] = self._conformal_vector(vec(center), 0.0)
        m[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n, 1 : k + 1] = attitude.basis_matrix[:n, :]
        m[NEG_EI_INDEX, k + 1] = -1.0
        return self._space.subspace(m, attitude.weight * weight, assume_orthonormal=False)

    def ipns_flat_from_normal(self, signed_distance: float, normal, weight: float = 1.0) -> WittSubspace:
        """C# ``IpnsFlat(double signedDistance, EuclideanSubspace normal, double weight)``."""
        if normal is None:
            raise ValueError("normal")
        dim = self._dim
        n = dim - 2
        k = normal.subspace_dimensions
        if k == 0:
            return self._space.scalar(weight * normal.weight)
        m = np.zeros((dim, k))
        m[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n, :] = normal.basis_matrix[:n, :]
        # Only the first normal hyperplane is offset: the flat is {x : x·n_1 = δ, x·n_j = 0 (j > 1)},
        # so δ is its signed distance from the origin along n_1 (API and Math Guide; reverts A19).
        m[NEG_EI_INDEX, 0] = -signed_distance
        return self._space.subspace(m, normal.weight * weight, assume_orthonormal=False)

    # ------------------------------------------------------------------ musical isomorphism
    def musical_isomorphism_matrix(self) -> np.ndarray:
        """Swaps ``e_0`` and ``e_1`` (``e_o → -e_∞``, ``e_∞ → -e_o``); identity on the Euclidean block."""
        dim = self._dim
        m = np.zeros((dim, dim))
        m[EO_INDEX, NEG_EI_INDEX] = 1.0
        m[NEG_EI_INDEX, EO_INDEX] = 1.0
        for i in range(EUCLIDEAN_OFFSET, dim):
            m[i, i] = 1.0
        return m

    def musical_isomorphism(self) -> WittSimilitude:
        """A single metric reflection in ``e_0 - e_1``."""
        dim = self._dim
        normals = np.zeros((dim, 1))
        normals[EO_INDEX, 0] = 1.0
        normals[NEG_EI_INDEX, 0] = -1.0
        return self._space.similitude(normals)

    # ------------------------------------------------------------------ column writers
    @classmethod
    def _write_ipns_sphere(cls, col: np.ndarray, center, radius_squared: float, dim: int) -> None:
        cls._write_conformal(col, center, radius_squared)

    @staticmethod
    def _write_ipns_plane(col: np.ndarray, normal, distance: float, dim: int) -> None:
        col[EO_INDEX] = 0.0
        col[NEG_EI_INDEX] = -distance
        for i in range(len(normal)):
            col[EUCLIDEAN_OFFSET + i] = normal[i]

    @staticmethod
    def _write_rotation_pair(m: np.ndarray, j: int, dim: int, u, v, cos_half: float, sin_half: float, pivot=()) -> None:
        n = len(u)
        has_pivot = len(pivot) > 0
        m_dot = u_dot = 0.0
        for i in range(n):
            ui = u[i]
            mi = cos_half * ui + sin_half * v[i]
            m[EUCLIDEAN_OFFSET + i, j] = mi
            m[EUCLIDEAN_OFFSET + i, j + 1] = ui
            if has_pivot:
                m_dot += mi * pivot[i]
                u_dot += ui * pivot[i]
        m[EO_INDEX, j] = 0.0
        m[NEG_EI_INDEX, j] = -m_dot
        m[EO_INDEX, j + 1] = 0.0
        m[NEG_EI_INDEX, j + 1] = -u_dot

    @staticmethod
    def _write_rotation_pair_3d(m: np.ndarray, j: int, dim: int, u, v, cos_half: float, sin_half: float,
                                u_dot_pivot: float, v_dot_pivot: float) -> None:
        for i in range(3):
            m[EUCLIDEAN_OFFSET + i, j] = cos_half * u[i] + sin_half * v[i]
            m[EUCLIDEAN_OFFSET + i, j + 1] = u[i]
        m_dot = cos_half * u_dot_pivot + sin_half * v_dot_pivot
        m[EO_INDEX, j] = 0.0
        m[NEG_EI_INDEX, j] = -m_dot
        m[EO_INDEX, j + 1] = 0.0
        m[NEG_EI_INDEX, j + 1] = -u_dot_pivot

    @classmethod
    def _write_translation_pair(cls, m: np.ndarray, j: int, dim: int, unit_direction, distance: float) -> None:
        col0 = np.zeros(dim)
        col1 = np.zeros(dim)
        cls._write_ipns_plane(col0, unit_direction, 0.0, dim)
        cls._write_ipns_plane(col1, unit_direction, -0.5 * distance, dim)
        m[:, j] = col0
        m[:, j + 1] = col1

    @staticmethod
    def _write_origin_reflection_pair(m: np.ndarray, j: int, dim: int) -> None:
        """Reflections in ``e_0 + e_1`` and ``e_0 - e_1``: together ``x ↦ -x``."""
        m[EO_INDEX, j] = 1.0
        m[NEG_EI_INDEX, j] = 1.0
        m[EO_INDEX, j + 1] = 1.0
        m[NEG_EI_INDEX, j + 1] = -1.0

    @staticmethod
    def _minkowski_inner(x: np.ndarray, y: np.ndarray, dim: int) -> float:
        s = x[EO_INDEX] * y[NEG_EI_INDEX] + x[NEG_EI_INDEX] * y[EO_INDEX]
        for i in range(EUCLIDEAN_OFFSET, dim):
            s += x[i] * y[i]
        return s

    def _sim(self, normals: np.ndarray) -> WittSimilitude:
        return WittSimilitude(self._space, normals, 1.0)

    # ------------------------------------------------------------------ versors with their own layout
    def translation(self, vga_translation_vector) -> WittSimilitude:
        if vga_translation_vector is None:
            raise ValueError("vga_translation_vector")
        a = vec(vga_translation_vector)
        n = self._dim - 2
        if a.shape[0] != n:                                 # A15
            raise ValueError(f"Translation vector must have dimension {n}.")
        dim = self._dim
        a_norm = float(np.linalg.norm(a))
        if a_norm < self.tolerances.geometric:
            return self._identity()
        direction = np.array([a[i] / a_norm for i in range(n)])
        normals = np.zeros((dim, 2))
        self._write_translation_pair(normals, 0, dim, direction, a_norm)
        return self._space.similitude(normals)

    def transversion(self, vga_transversion_vector) -> WittSimilitude:
        """``K_v``: the plane ``v̂`` (applied second) and the sphere ``v̂ - |v| e_o`` (applied first)."""
        if vga_transversion_vector is None:
            raise ValueError("vga_transversion_vector")
        a = vec(vga_transversion_vector)
        n = self._dim - 2
        if a.shape[0] != n:                                 # A15
            raise ValueError(f"Transversion vector must have dimension {n}.")
        dim = self._dim
        v_norm = float(np.linalg.norm(a))
        if v_norm < self.tolerances.geometric:
            return self._identity()
        normals = np.zeros((dim, 2))
        for k in range(n):
            u = a[k] / v_norm
            normals[EUCLIDEAN_OFFSET + k, 0] = u
            normals[EUCLIDEAN_OFFSET + k, 1] = u
        normals[EO_INDEX, 1] = -v_norm
        return self._space.similitude(normals)

    def scaling(self, center_or_factor, scaling_factor: float | None = None) -> WittSimilitude:
        """``scaling(s)`` about the origin or ``scaling(center, s)``: reflections in two concentric spheres."""
        dim = self._dim
        n = dim - 2
        if scaling_factor is None:
            s = float(center_or_factor)
            center = ()
        else:
            if center_or_factor is None:
                raise ValueError("center")
            s = float(scaling_factor)
        if not (s > 0.0) or not math.isfinite(s):
            raise ValueError("Scale must be positive and finite.")
        if scaling_factor is not None:
            center = vec(center_or_factor)
            if center.shape[0] != n:
                raise ValueError(f"Center dimension must match the Euclidean base space ({n}).")
        if abs(s - 1.0) < self.tolerances.geometric:
            return self._identity()
        normals = np.zeros((dim, 2))
        self._write_dilation_pair(normals, 0, dim, center, s)
        return self._space.similitude(normals)

    def euclidean_similitude(self, euclidean_versor) -> WittSimilitude:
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
        m[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n_euclid, :k] = normals_e
        j = k
        if needs_dilation:
            self._write_dilation_pair(m, j, dim, (), abs_scale)
            j += 2
        if needs_inversion:
            self._write_origin_reflection_pair(m, j, dim)
        return self._space.similitude(m)

    def euclidean_rotation(self, euclidean_rotation) -> WittSimilitude:
        if euclidean_rotation is None:
            raise ValueError("euclidean_rotation")
        dim = self._dim
        n = dim - 2
        r = np.asarray(euclidean_rotation, dtype=float)
        if r.shape != (n, n):
            raise ValueError("Rotation matrix must match Euclidean dimensions.")
        m = np.zeros((dim, dim))
        m[EO_INDEX, EO_INDEX] = 1.0
        m[NEG_EI_INDEX, NEG_EI_INDEX] = 1.0
        m[EUCLIDEAN_OFFSET:, EUCLIDEAN_OFFSET:] = r
        return self._space.similitude_from_isometry_matrix(m, 1.0)

    def origin_hyper_plane_reflection(self, euclidean_normal) -> WittSimilitude:
        if euclidean_normal is None:
            raise ValueError("euclidean_normal")
        dim = self._dim
        n = dim - 2
        nv = vec(euclidean_normal)
        if nv.shape[0] != n:
            raise ValueError(f"Normal dimension must be {n}.")
        m = np.zeros((dim, 1))
        self._write_ipns_plane(m[:, 0], nv, 0.0, dim)
        return self._space.similitude(m)

    def origin_reflection(self) -> WittSimilitude:
        dim = self._dim
        m = np.zeros((dim, 2))
        self._write_origin_reflection_pair(m, 0, dim)
        return self._space.similitude(m)

    def loxodromic_transformation(self, a, b, factor: float) -> WittSimilitude:
        """Same two overloads as the canonical space (see there)."""
        if np.ndim(b) == 0:
            return self._loxodromic_dilation_translation(a, float(b), factor)
        if a is None or b is None:
            raise ValueError("points")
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
        m[EO_INDEX, 0] = alpha - beta
        m[NEG_EI_INDEX, 0] = -0.5 * (alpha * a_sq - beta * b_sq)
        m[EO_INDEX, 1] = 0.0
        m[NEG_EI_INDEX, 1] = -0.5 * (a_sq - b_sq)
        for i in range(n):
            m[EUCLIDEAN_OFFSET + i, 0] = alpha * av[i] - beta * bv[i]
            m[EUCLIDEAN_OFFSET + i, 1] = av[i] - bv[i]
        return self._space.similitude(m)

    def hyper_plane_reflection(self, euclidean_normal, origin_distance: float) -> WittSimilitude:
        if euclidean_normal is None:
            raise ValueError("euclidean_normal")
        dim = self._dim
        n = dim - 2
        nv = vec(euclidean_normal)
        if nv.shape[0] != n:
            raise ValueError(f"Normal dimension must be {n}.")
        m = np.zeros((dim, 1))
        self._write_ipns_plane(m[:, 0], nv, origin_distance, dim)
        return self._space.similitude(m)

    def point_reflection(self, euclidean_point) -> WittSimilitude:
        if euclidean_point is None:
            raise ValueError("euclidean_point")
        dim = self._dim
        n = dim - 2
        p = vec(euclidean_point)
        if p.shape[0] != n:
            raise ValueError(f"Point dimension must be {n}.")
        m = np.zeros((dim, n))
        for i in range(n):
            m[EUCLIDEAN_OFFSET + i, i] = 1.0
            m[NEG_EI_INDEX, i] = -p[i]
        return self._space.similitude(m)

    def pga_glide_reflection(self, euclidean_normal, origin_distance: float, translation_vector) -> WittSimilitude:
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
        self._write_ipns_plane(m[:, 0], nv, origin_distance, dim)
        direction = np.array([t[i] / t_norm for i in range(n)])
        self._write_translation_pair(m, 1, dim, direction, t_norm)
        return self._space.similitude(m)

    # ------------------------------------------------------------------ decoder helpers
    def _point_vector(self, point) -> np.ndarray:
        """``PointVector``: the unit-weight conformal point ``[1, -½|p|², p]``."""
        p = vec(point)
        n = self.euclidean_space_base.dimensions
        if p.shape[0] != n:
            raise ValueError(f"Point dimension must be {n}.")
        return self._conformal_vector(p, 0.0)

    _null_squared_norms = (1.0, 1.0)

    def _from_null_coordinates(self, euclidean, weights, infinities) -> np.ndarray:
        """Columns ``w·e_o + v + s·e_∞`` in the coordinates ``[e_o, -e_∞, v]``."""
        n = self._dim - 2
        m = np.zeros((self._dim, len(weights)))
        m[EO_INDEX, :] = weights
        m[NEG_EI_INDEX, :] = -infinities
        m[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n, :] = euclidean
        return m

    def _to_null_coordinates(self, basis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self._dim - 2
        return basis[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n, :], basis[EO_INDEX, :], -basis[NEG_EI_INDEX, :]

    def _euclidean_norm_of_vector(self, b) -> float:
        s = np.asarray(b.to_vector(), dtype=float)
        sq = 0.0
        for i in range(self.euclidean_space_base.dimensions):
            vi = s[EUCLIDEAN_OFFSET + i]
            sq += vi * vi
        return math.sqrt(sq)

    def decode_ipns_hyper_sphere_weight(self, b) -> float:
        return abs(_array(b.to_vector())[EO_INDEX])

    def _is_ei_wedge_zero(self, b) -> bool:
        """``∞ ∧ X = 0``: the residual ``‖e_1 - QQᵀe_1‖`` of the orthonormal basis ``Q``."""
        dim = self._dim
        k = b.subspace_dimensions
        if k >= dim or b.weight == 0.0:
            return True
        if k == 0:
            return False
        q = b.basis_matrix
        r = np.zeros(dim)
        r[NEG_EI_INDEX] = 1.0
        for j in range(k):
            c = q[NEG_EI_INDEX, j]
            if c == 0.0:
                continue
            r -= c * q[:, j]
        res_sq = 0.0
        for i in range(dim):
            res_sq += r[i] * r[i]
        return math.sqrt(res_sq) <= self.tolerances.geometric

    def _is_ei_contraction_zero(self, b) -> bool:
        """``∞ ⌋ X = 0``: ``⟨q_j, e_1⟩ = q_j0`` for every basis column."""
        k = b.subspace_dimensions
        if k == 0 or b.weight == 0.0:
            return True
        q = b.basis_matrix
        s = 0.0
        for j in range(k):
            c = q[EO_INDEX, j]
            s += c * c
        return math.sqrt(s) <= self.tolerances.geometric

    def _ipns_hyper_plane_vga_normal_core(self, s: np.ndarray):
        n = self.euclidean_space_base.dimensions
        d = np.array(s[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n], dtype=float)
        sign = -1.0 if (n - 1) % 2 == 0 else 1.0
        normal = self.euclidean_space_base.vector(d, weight=sign)
        if normal.subspace_dimensions != 1:
            raise RuntimeError("Degenerate hyperplane: zero Euclidean normal component.")
        return normal

    def _ipns_hyper_plane_center_core(self, s: np.ndarray, probe_point) -> np.ndarray:
        """Foot point of ``π = [0, -δ, n]`` (``q`` = origin when no probe)."""
        n = self.euclidean_space_base.dimensions
        e = s[EUCLIDEAN_OFFSET : EUCLIDEAN_OFFSET + n]
        n_sq = 0.0
        for i in range(n):
            n_sq += e[i] * e[i]
        delta = -s[NEG_EI_INDEX]
        if not (math.sqrt(n_sq) > self.tolerances.zero * max(1.0, abs(delta))):
            raise RuntimeError("Degenerate hyperplane: zero Euclidean normal component.")
        if probe_point is None:
            f = delta / n_sq
            return np.array([f * e[i] for i in range(n)])
        q = vec(probe_point)
        if q.shape[0] != n:
            raise ValueError(f"Probe point dimension must be {n}.")
        n_dot_q = 0.0
        for i in range(n):
            n_dot_q += e[i] * q[i]
        g = (n_dot_q - delta) / n_sq
        return np.array([q[i] - g * e[i] for i in range(n)])

    def _try_decode_ipns_hyper_sphere_core(self, s: np.ndarray):
        """``σ = w(e_o + c - ½(|c|² - ρ²) e_1)``: ``w = σ_0``, ``c = σ_E / w``, ``ρ² = |c|² + 2σ_1/w``."""
        n = self.euclidean_space_base.dimensions
        w = s[EO_INDEX]
        center = np.zeros(n)
        if not self._is_origin_weight_significant(w, s):
            return False, w, center, 0.0
        scale = 1.0 / w
        c_sq = 0.0
        for i in range(n):
            ci = s[EUCLIDEAN_OFFSET + i] * scale
            center[i] = ci
            c_sq += ci * ci
        r_sq = c_sq + 2.0 * s[NEG_EI_INDEX] * scale
        sq_r = 0.0 if abs(r_sq) <= self.tolerances.zero * max(1.0, c_sq) else r_sq
        return True, w, center, sq_r


__all__ = ["WittCGaGeometricSpace"]
