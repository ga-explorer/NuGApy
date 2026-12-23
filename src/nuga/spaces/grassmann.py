"""Port of ``GrassmannSpace``: the identity-metric (M = I) numerical engine.

Every other space owns one ``GrassmannSpace`` of the same dimension and reads its
dimension and tolerances from it. Because M = I, every metric construction
collapses to its Euclidean form and M is never formed in the algorithms.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import numpy as np

from ..kernels import linalg as la
from ..kernels import utils as U
from ..tolerances import NumericalLinearAlgebraTolerances
from ._factories import BladeFactoryMixin, EigenspaceMixin

if TYPE_CHECKING:  # pragma: no cover
    from ..bivectors.grassmann import GrassmannBivector
    from ..similitudes.grassmann import GrassmannSimilitude
    from ..subspaces.grassmann import GrassmannSubspace

RANDOM_NORMAL_MAX_DRAWS = 100
RANDOM_NORMAL_RETAINED_FRACTION = 1e-2


# ======================================================================== helpers
# Static helpers shared with the other spaces (the C# ``internal static`` members).


def generalized_eigenspace_basis(a: np.ndarray, re: float, im: float, multiplicity: int) -> np.ndarray:
    """Orthonormal basis of the real generalized eigenspace of ``a`` for ``re + i im``."""
    n = a.shape[0]
    if multiplicity >= n:
        return np.eye(n)
    shifted = a - re * np.eye(n)
    if im == 0.0:
        p = shifted
        max_power = multiplicity
    else:
        p = shifted @ shifted + (im * im) * np.eye(n)
        max_power = max(1, multiplicity // 2)
    power = p
    exponent = 1
    while True:
        _, s, vt = np.linalg.svd(power)
        largest = max(s[0], 5e-324)
        converged = s[n - multiplicity] <= 1e-8 * largest
        if converged or exponent >= max_power:
            return vt[n - multiplicity :].T.copy()
        power = power @ p
        norm = float(np.max(np.sum(np.abs(power), axis=1)))
        if norm > 0.0 and math.isfinite(norm):
            power = power / norm
        exponent += 1


def invariance_residual(a: np.ndarray, basis: np.ndarray) -> float:
    ab = a @ basis
    coords = basis.T @ ab
    return float(np.linalg.norm(ab - basis @ coords) / max(1.0, np.linalg.norm(a)))


def small_null_space_basis(p: np.ndarray, threshold: float) -> np.ndarray:
    m = p.shape[1]
    _, s, vt = np.linalg.svd(p)
    rank = int(np.sum(s > threshold)) if s.size else 0
    # singular values are descending, so the count above the threshold is the leading run
    rank = 0
    while rank < s.size and s[rank] > threshold:
        rank += 1
    return vt[rank:m].T.copy()


def factorize_isometry_into_reflections(a: np.ndarray, metric_diagonal: np.ndarray | None = None) -> list[np.ndarray]:
    """Factor an isometry into reflections ``A = H(n0) H(n1) ...`` (C# ``FactorizeIsometryIntoReflections``).

    ``a`` is copied. ``metric_diagonal`` is the diagonal η of a canonical metric (None for the
    identity). Delegates to the shared sequential kernel so the summation order matches C#.
    """
    from ..kernels.reflections import factorize_isometry_into_reflections as _kernel

    a = np.array(a, dtype=np.float64)
    dim = a.shape[0]
    eta = np.ones(dim) if metric_diagonal is None else np.asarray(metric_diagonal, dtype=np.float64)
    return _kernel(a, eta, dim)



def project_generator(values: np.ndarray) -> np.ndarray:
    """Skew part of a generator (diagonal zeroed, pairs replaced by their skew part)."""
    return la.enforce_skew_symmetry(values)


def exp_of_projected_generator(projected: np.ndarray, tolerance: float) -> np.ndarray:
    return la.exp_of_skew_symmetric(la.enforce_skew_symmetry(projected), tolerance)


def factorize_isometry_to_normals(isometry: np.ndarray, metric_diagonal: np.ndarray | None = None) -> np.ndarray | None:
    """Normals as columns (``A = H(col 0) H(col 1) ...``), or None for the identity."""
    refl = factorize_isometry_into_reflections(isometry, metric_diagonal)
    if not refl:
        return None
    return np.column_stack(refl)


# ================================================================ spectral analysis


@dataclass(frozen=True)
class SpectralEntry:
    start: int
    size: int
    re: float
    im: float
    block_index: int


@dataclass(frozen=True)
class SpectralCluster:
    multiplicity: int
    re: float
    im: float
    reorderable: bool
    entries: list[int] = field(default_factory=list)


@dataclass
class SpectralAnalysis:
    a: np.ndarray
    a_norm: float
    t: np.ndarray
    q: np.ndarray
    t_scale: float
    entries: list[SpectralEntry]
    cluster: list[int]
    cluster_count: int
    is_block_diagonal: bool
    base_tolerance: float


def analyze_spectrum(linear_map: np.ndarray, tolerances: NumericalLinearAlgebraTolerances) -> SpectralAnalysis:
    a = np.array(linear_map, dtype=np.float64)
    n = a.shape[0]
    a_norm = float(np.linalg.norm(a))
    if not math.isfinite(a_norm):
        raise ValueError("Matrix contains NaN or infinity.")
    if a_norm == 0.0:
        return SpectralAnalysis(a, 0.0, a, np.eye(n), 0.0, [], [], 0, True, 0.0)
    t, q = la.real_schur(a)
    t_scale = float(np.max(np.abs(t)))
    sizes = la.elementary_block_sizes(t)
    starts = list(itertools.accumulate([0] + sizes[:-1]))
    nb = len(sizes)
    row_coupling = np.zeros(nb)
    col_coupling = np.zeros(nb)
    off_block_sq = 0.0
    for b in range(nb):
        s0 = starts[b]
        end = s0 + sizes[b]
        row_sq = float(np.sum(t[s0:end, end:] ** 2))
        col_sq = float(np.sum(t[:s0, s0:end] ** 2))
        row_coupling[b] = math.sqrt(row_sq)
        col_coupling[b] = math.sqrt(col_sq)
        off_block_sq += row_sq

    eps = U.MACHINE_EPSILON
    entries: list[SpectralEntry] = []
    requires_general = False
    within_nonnormal_sq = 0.0
    for b in range(nb):
        k = starts[b]
        if sizes[b] == 1:
            entries.append(SpectralEntry(k, 1, float(t[k, k]), 0.0, b))
            continue
        ta, tb, tc, td = t[k, k], t[k, k + 1], t[k + 1, k], t[k + 1, k + 1]
        mid = 0.5 * (ta + td)
        half = 0.5 * (ta - td)
        disc = half * half + tb * tc
        if disc < 0.0:
            skew_dep = tb + tc
            within_nonnormal_sq += skew_dep * skew_dep + (ta - td) * (ta - td)
            im = math.sqrt(-disc)
            coupling = abs(tb) + abs(tc)
            defect = 4.0 * np.cbrt(eps * a_norm * coupling * coupling)
            entries.append(SpectralEntry(k, 2, float(mid), 0.0 if 2.0 * im <= defect else float(im), b))
        else:
            root = math.sqrt(disc)
            entries.append(SpectralEntry(-1, 1, float(mid + root), 0.0, b))
            entries.append(SpectralEntry(-1, 1, float(mid - root), 0.0, b))
            requires_general = True

    rho = max((math.hypot(e.re, e.im) for e in entries), default=0.0)
    base_tol = tolerances.equivalence * max(1.0, rho)

    def linked(e1: SpectralEntry, e2: SpectralEntry) -> bool:
        distance = max(abs(e1.re - e2.re), abs(e1.im - e2.im))
        if distance <= base_tol:
            return True
        if e1.block_index == e2.block_index:
            k = starts[e1.block_index]
            coupling = abs(t[k, k + 1]) + abs(t[k + 1, k])
        else:
            first, second = sorted((e1.block_index, e2.block_index))
            coupling = max(row_coupling[first], col_coupling[second])
        return distance <= 4.0 * np.cbrt(eps * a_norm * coupling * coupling)

    cluster = [-1] * len(entries)
    count = 0
    for s in range(len(entries)):
        if cluster[s] >= 0:
            continue
        cluster[s] = count
        stack = [s]
        while stack:
            cur = stack.pop()
            for c in range(len(entries)):
                if cluster[c] >= 0 or not linked(entries[cur], entries[c]):
                    continue
                cluster[c] = count
                stack.append(c)
        count += 1

    is_block_diag = False
    if not requires_general:
        normal_tol = max(1e3 * eps * n, tolerances.equivalence) * max(a_norm, 1.0)
        is_block_diag = math.sqrt(off_block_sq + within_nonnormal_sq) <= normal_tol
    return SpectralAnalysis(a, a_norm, t, q, t_scale, entries, cluster, count, is_block_diag, base_tol)


def cluster_spread(spectrum: SpectralAnalysis, cluster: SpectralCluster) -> float:
    spread = 0.0
    for s in cluster.entries:
        e = spectrum.entries[s]
        spread = max(spread, abs(e.re - cluster.re), abs(e.im - cluster.im))
    return spread


def summarize_cluster(spectrum: SpectralAnalysis, index: int) -> SpectralCluster:
    members: list[int] = []
    mult = 0
    w_re = 0.0
    w_im = 0.0
    complex_dim = 0
    has_real = False
    reorderable = True
    for s, e in enumerate(spectrum.entries):
        if spectrum.cluster[s] != index:
            continue
        members.append(s)
        mult += e.size
        w_re += e.re * e.size
        if e.im == 0.0:
            has_real = True
        else:
            w_im += e.im * e.size
            complex_dim += e.size
        if e.start < 0:
            reorderable = False
    re = w_re / mult
    im = 0.0 if (has_real or complex_dim == 0) else w_im / complex_dim
    if im <= spectrum.base_tolerance:
        im = 0.0
    return SpectralCluster(mult, re, im, reorderable, members)


def schur_columns(spectrum: SpectralAnalysis, cluster: SpectralCluster) -> np.ndarray:
    cols = []
    for s in cluster.entries:
        e = spectrum.entries[s]
        cols.extend(range(e.start, e.start + e.size))
    return spectrum.q[:, cols].copy()


def try_leading_invariant_subspace(spectrum: SpectralAnalysis, cluster: SpectralCluster):
    n = spectrum.t.shape[0]
    m = cluster.multiplicity
    select = np.zeros(n, dtype=bool)
    for s in cluster.entries:
        select[spectrum.entries[s].start] = True
    try:
        qs, ts = la.order_real_schur(spectrum.t, spectrum.q, select)
    except RuntimeError:
        return None
    return qs[:, :m].copy(), ts[:m, :m].copy()


# ====================================================================== the space


class GrassmannSpace(BladeFactoryMixin, EigenspaceMixin):
    """A Grassmann quadratic space of dimension n: metric M = I."""

    __slots__ = ("_dimensions", "_tolerances", "_metric_check_tolerance", "__weakref__")

    # ------------------------------------------------------------------ factories

    @classmethod
    def grassmann(cls, dimensions: int, tolerances: float | NumericalLinearAlgebraTolerances | None = None) -> "GrassmannSpace":
        if tolerances is None:
            tol = NumericalLinearAlgebraTolerances.from_dimensions(dimensions)
        elif isinstance(tolerances, NumericalLinearAlgebraTolerances):
            tol = tolerances.set_dimensions(dimensions)
        else:
            tol = NumericalLinearAlgebraTolerances.from_dimensions(dimensions, float(tolerances))
        return cls(dimensions, tol)

    def __init__(self, dimensions: int, tolerances: NumericalLinearAlgebraTolerances) -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be at least 1")
        if not tolerances.is_valid():
            raise ValueError("tolerances are not valid")
        self._dimensions = int(dimensions)
        self._tolerances = tolerances
        self._metric_check_tolerance = tolerances.metric_check_tolerance(dimensions)

    # ----------------------------------------------------------------- properties

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def tolerances(self) -> NumericalLinearAlgebraTolerances:
        return self._tolerances

    @property
    def metric_check_tolerance(self) -> float:
        return self._metric_check_tolerance

    # constant metric description, kept for API compatibility
    metric_entry_scale = 1.0
    is_degenerate = False
    is_positive_definite = True
    is_negative_definite = False
    is_definite = True
    is_euclidean = True
    is_non_euclidean = False
    is_minkowski = False
    is_galilean = False
    is_pseudo_euclidean = True  # A9: same metric as EuclideanQuadraticSpace; C# answers true
    is_diagonal = True
    is_canonical = True

    @property
    def metric_rank(self) -> int:
        return self._dimensions

    def is_valid(self) -> bool:
        return True

    def is_same_metric(self, other: "GrassmannSpace") -> bool:
        return isinstance(other, GrassmannSpace) and self._dimensions == other._dimensions

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GrassmannSpace) and self._dimensions == other._dimensions

    def __hash__(self) -> int:
        return hash(("GrassmannSpace", self._dimensions))

    def __repr__(self) -> str:
        return f"GrassmannSpace.grassmann({self._dimensions})"

    # ------------------------------------------------------------- metric queries

    def get_metric_matrix(self) -> np.ndarray:
        return np.eye(self._dimensions)

    def get_metric_matrix_inverse(self) -> np.ndarray:
        return np.eye(self._dimensions)

    def get_metric_matrix_diagonal(self) -> np.ndarray:
        return np.ones(self._dimensions)

    def get_metric_weighted_vector(self, v) -> np.ndarray:
        return U.as_vector(v, self._dimensions).copy()

    def get_metric_weighted_column_vectors(self, m) -> np.ndarray:
        return U.as_matrix(m, self._dimensions).copy()

    def metric_matrix_item(self, i: int, j: int) -> float:
        return 1.0 if i == j else 0.0

    def inverse_pseudoscalar_weight(self) -> float:
        return -1.0 if U.reverse_is_negative_of_grade(self._dimensions) else 1.0

    def inner_product(self, u, v) -> float:
        return U.dot(U.as_vector(u, self._dimensions), U.as_vector(v, self._dimensions))

    def norm_squared(self, v) -> float:
        return self.inner_product(v, v)

    def distance_squared(self, u, v) -> float:
        w = U.as_vector(u, self._dimensions) - U.as_vector(v, self._dimensions)
        return U.dot(w, w)

    def distance(self, u, v) -> float:
        return math.sqrt(abs(self.distance_squared(u, v)))

    def norm(self, v) -> float:
        return math.sqrt(abs(self.norm_squared(v)))

    def is_null_vector(self, v) -> bool:
        return U.safe_norm(U.as_vector(v, self._dimensions)) <= self._tolerances.zero

    def basis_vector(self, i: int) -> np.ndarray:
        if not 0 <= i < self._dimensions:
            raise IndexError(i)
        e = np.zeros(self._dimensions)
        e[i] = 1.0
        return e

    def basis_column_vectors(self, *indices: int) -> np.ndarray:
        if len(indices) == 1 and not isinstance(indices[0], (int, np.integer)):
            indices = tuple(indices[0])
        if any(i < 0 or i >= self._dimensions for i in indices):
            raise IndexError(indices)
        m = np.zeros((self._dimensions, len(indices)))
        for c, r in enumerate(indices):
            m[r, c] = 1.0
        return m

    def concatenate_bases(self, *subspaces: "GrassmannSubspace") -> np.ndarray:
        if not subspaces:
            raise ValueError("At least one subspace is required.")
        for s in subspaces:
            if s.space_dimensions != self._dimensions:
                raise ValueError("All subspaces must belong to the same ambient space.")
        return np.hstack([s.basis_matrix for s in subspaces]) if subspaces else np.zeros((self._dimensions, 0))

    # ------------------------------------------------------------ subspace makers

    @staticmethod
    def _subspace_cls():
        from ..subspaces.grassmann import GrassmannSubspace

        return GrassmannSubspace


    def _create_subspace(self, basis, weight: float, assume_orthonormal: bool):
        return self._subspace_cls()(self, basis, weight, assume_orthonormal)

    def scalar(self, weight: float = 1.0) -> "GrassmannSubspace":
        return self._subspace_cls()(self, np.zeros((self._dimensions, 0)), weight, True)

    def pseudoscalar(self, weight: float = 1.0) -> "GrassmannSubspace":
        return self._subspace_cls()(self, np.eye(self._dimensions), weight, True)

    # --------------------------------------------------------- bivectors/similitudes

    def validate_bivector_matrix(self, coefficient_matrix) -> np.ndarray:
        n = self._dimensions
        c = U.as_matrix(coefficient_matrix)
        if c.shape != (n, n):
            raise ValueError(f"Bivector coefficient matrix must be {n}x{n}.")
        if not U.is_near_skew_symmetric(c, self._tolerances.equivalence):
            raise ValueError("Bivector coefficient matrix must be finite and skew-symmetric.")
        return c

    def bivector(self, coefficient_matrix) -> "GrassmannBivector":
        from ..bivectors.grassmann import GrassmannBivector

        return GrassmannBivector(self, coefficient_matrix)

    def similitude(self, normal_vectors, scaling_factor: float = 1.0) -> "GrassmannSimilitude":
        from ..similitudes.grassmann import GrassmannSimilitude

        return GrassmannSimilitude(self, normal_vectors, scaling_factor)

    def identity_similitude(self, scaling_factor: float = 1.0) -> "GrassmannSimilitude":
        return self.similitude(np.zeros((self._dimensions, 0)), scaling_factor)

    def _compose_applied_in_order(self, factors: Sequence["GrassmannSimilitude"]) -> "GrassmannSimilitude":
        scale = 1.0
        blocks = []
        for f in factors:
            scale *= f.scaling_factor
            if f.reflection_vectors_matrix.shape[1]:
                blocks.append(f.reflection_vectors_matrix)
        if not blocks:
            return self.similitude(np.zeros((self._dimensions, 0)), scale)
        # the first factor's normals end up last
        return self.similitude(np.hstack(blocks[::-1]), scale)

    # --------------------------------------------------------------- point fitting

    def subspace_from_points(self, points, subspace_dimension: int, weight: float = 1.0) -> "GrassmannSubspace":
        data = np.column_stack([U.as_vector(p) for p in points])
        u, _, _ = np.linalg.svd(data, full_matrices=True)
        if subspace_dimension > u.shape[1]:
            raise ValueError("Requested dimension exceeds data rank/dimension.")
        return self.subspace(u[:, :subspace_dimension], weight, assume_orthonormal=True)

    def get_affine_flat_attitude_center(self, points):
        pts = [U.as_vector(p) for p in points]
        if not pts:
            raise ValueError("Point set cannot be empty.")
        if len(pts) == 1:
            return self.scalar(), pts[0].copy()
        center = np.sum(pts, axis=0) / len(pts)
        centered = [p - center for p in pts]
        sub = self._subspace_cls().from_vectors(self, centered)
        return sub, center

    def get_affine_flat_normal_distance(self, points):
        sub, center = self.get_affine_flat_attitude_center(points)
        normal = sub.ga_dual()
        dv = normal.project_vector(center)
        dist = float(np.linalg.norm(dv))
        if dist > self._tolerances.zero and normal.subspace_dimensions > 0:
            if np.dot(dv, normal.basis_vector(0)) < 0:
                dist = -dist
        return normal, dist

    def get_subspace_sphere(self, points):
        pts = [U.as_vector(p) for p in points]
        if not pts:
            raise ValueError("Point set cannot be empty.")
        m = len(pts) - 1
        if m == 0:
            return self.scalar(), pts[0].copy(), 0.0
        p0 = pts[0]
        xs = [p - p0 for p in pts[1:]]
        a = 2.0 * np.vstack(xs)
        b = np.array([np.dot(x, x) for x in xs])
        c_local = np.linalg.pinv(a) @ b
        return self._subspace_cls().from_vectors(self, xs), c_local + p0, float(np.linalg.norm(c_local))

    # ------------------------------------------------------- rotations/reflections

    def rotation(self, plane: "GrassmannSubspace", angle: float) -> "GrassmannSimilitude":
        if plane.subspace_dimensions != 2:
            raise ValueError(f"Rotation requires a grade-2 subspace (a plane). Received grade-{plane.subspace_dimensions}.")
        if plane.space_dimensions != self._dimensions:
            raise ValueError("Plane space dimension must match ambient space dimension.")
        biv = self.subspace(plane.basis_matrix, -float(angle), assume_orthonormal=True)
        return self.similitude_from_bivector(biv, 1.0)

    def composite_rotation(self, *plane_angle_pairs) -> "GrassmannSimilitude":
        pairs = list(plane_angle_pairs[0]) if len(plane_angle_pairs) == 1 and not isinstance(plane_angle_pairs[0], tuple) else list(plane_angle_pairs)
        if not pairs:
            raise ValueError("At least one (plane, angle) pair is required to construct a composite rotation.")
        factors = []
        for i, (plane, angle) in enumerate(pairs):
            if plane.subspace_dimensions != 2:
                raise ValueError(f"Plane at index {i} requires grade 2.")
            if plane.space_dimensions != self._dimensions:
                raise ValueError(f"Plane at index {i} dimension mismatch.")
            factors.append(self.rotation(plane, angle))
        return self._compose_applied_in_order(factors)

    def reflection(self, subspace: "GrassmannSubspace") -> "GrassmannSimilitude":
        if subspace.space_dimensions != self._dimensions:
            raise ValueError("Subspace dimension must match ambient space dimension.")
        k = subspace.subspace_dimensions
        if k == self._dimensions:
            return self.similitude(np.zeros((self._dimensions, 0)), 1.0)
        if k == 0:
            return self.similitude(np.eye(self._dimensions), 1.0)
        return self.similitude(subspace.ga_dual().basis_matrix)

    def composite_reflection(self, *subspaces) -> "GrassmannSimilitude":
        subs = list(subspaces[0]) if len(subspaces) == 1 and not hasattr(subspaces[0], "subspace_dimensions") else list(subspaces)
        if not subs:
            raise ValueError("At least one subspace is required to construct a composite reflection.")
        for i, s in enumerate(subs):
            if s.space_dimensions != self._dimensions:
                raise ValueError(f"Subspace at index {i} dimension mismatch.")
        return self._compose_applied_in_order([self.reflection(s) for s in subs])

    def similitude_from_bivector_matrix(self, bivector) -> "GrassmannSimilitude":
        n = self._dimensions
        b = U.as_matrix(bivector)
        if b.shape != (n, n):
            raise ValueError("Bivector matrix must match the space dimensions.")
        if not U.is_near_skew_symmetric(b, self._tolerances.zero):
            raise ValueError("Not a valid skew-symmetric matrix.")
        rotor = exp_of_projected_generator(project_generator(b), self._tolerances.zero)
        normals = factorize_isometry_to_normals(rotor)
        return self.identity_similitude(1.0) if normals is None else self.similitude(normals, 1.0)

    def similitude_from_isometry_matrix(self, matrix, scale: float) -> "GrassmannSimilitude":
        n = self._dimensions
        a = U.as_matrix(matrix)
        if a.shape != (n, n):
            raise ValueError("Matrix must be square and match the space dimensions.")
        if not math.isfinite(scale):
            raise ValueError("Scaling factor must be finite.")
        if not self.is_isometry(a):
            raise ValueError("Matrix must be orthogonal to decompose into Grassmann reflections.")
        normals = factorize_isometry_to_normals(a)
        return self.identity_similitude(scale) if normals is None else self.similitude(normals, scale)

    def similitude_from_similarity_matrix(self, matrix) -> "GrassmannSimilitude":
        a = U.as_matrix(matrix)
        s2 = self.estimate_similarity_scale_squared(a)
        if not math.isfinite(s2) or not s2 > 0.0:
            raise ValueError("Matrix is not a similarity of this metric (s² is not positive).")
        s = math.sqrt(s2)
        iso = a if s == 1.0 else a / s
        return self.similitude_from_isometry_matrix(iso, s)

    def similitude_from_bivector(self, bivector, scaling_factor: float = 1.0) -> "GrassmannSimilitude":
        """From a grade-2 subspace (``exp`` of the blade) or from a ``GrassmannBivector``."""
        from ..bivectors.grassmann import GrassmannBivector

        if isinstance(bivector, GrassmannBivector):
            if not self.is_same_metric(bivector.base_space):
                raise ValueError("Bivector must belong to the same metric space.")
            # A1: honor the caller's scaling factor.
            return self.similitude_from_skew_planes(bivector.canonical_plane_list, scaling_factor)
        if bivector.subspace_dimensions != 2:
            raise RuntimeError("Bivector must have exactly grade 2.")
        if not math.isfinite(scaling_factor):
            raise ValueError("Scaling factor must be finite.")
        w = bivector.weight
        if not math.isfinite(w):
            raise ValueError("Bivector weight must be finite.")
        if w == 0.0:
            return self.identity_similitude(scaling_factor)
        basis = bivector.basis_matrix
        e1 = basis[:, 0].copy()
        e2 = basis[:, 1].copy()
        un = U.safe_norm(e1)
        if not un > 0.0:
            return self.identity_similitude(scaling_factor)
        e1 /= un
        for _ in range(2):
            e2 -= U.dot(e1, e2) * e1
        vn = U.safe_norm(e2)
        if not vn > 0.0:
            return self.identity_similitude(scaling_factor)
        e2 /= vn
        angle = w * un * vn
        if not math.isfinite(angle):
            raise OverflowError("exp of the bivector overflows double precision.")
        s, c = math.sin(0.25 * angle), math.cos(0.25 * angle)
        normals = np.column_stack([c * e1 - s * e2, c * e1 + s * e2])
        return self.similitude(normals, scaling_factor)

    def similitude_from_skew_planes(self, planes, scale: float) -> "GrassmannSimilitude":
        cols = []
        for u1, u2, w in planes:
            if not math.isfinite(w):
                raise ValueError("Plane weight must be finite.")
            s, c = math.sin(0.25 * w), math.cos(0.25 * w)
            cols.append(c * u1 - s * u2)
            cols.append(c * u1 + s * u2)
        normals = np.column_stack(cols) if cols else np.zeros((self._dimensions, 0))
        return self.similitude(normals, scale)

    def is_isometry_in_exp_image(self, isometry) -> bool:
        a = U.as_matrix(isometry)
        if a.shape != (self._dimensions, self._dimensions):
            return False
        return float(np.linalg.det(a)) > 0.0

    # ----------------------------------------------------------- Gram-based tests

    def get_metric_gram_matrix(self, basis) -> np.ndarray:
        b = U.as_matrix(basis, self._dimensions)
        if b.shape[1] == 0:
            return np.zeros((0, 0))
        return U.symmetric_gram(b, b)

    def get_reciprocal_frame(self, frame) -> np.ndarray:
        f = U.as_matrix(frame, self._dimensions)
        x = la.reciprocal_frame(f, self._tolerances.rank)
        if x is not None:
            return x
        return f @ la.symmetric_pseudo_inverse(self.get_metric_gram_matrix(f), self._tolerances.rank)

    def check_column_grassmann_gram(self, basis, pseudo: bool) -> bool:
        b = U.as_matrix(basis)
        tol = self._metric_check_tolerance
        norms = U.column_norms(b)
        g = b.T @ b
        k = b.shape[1]
        for i in range(k):
            scale = norms[i] * norms[i]
            gii = g[i, i]
            if pseudo:
                is_null = abs(gii) <= tol * scale
                is_unit = abs(abs(gii) - 1.0) <= tol * max(1.0, scale)
                if not is_null and not is_unit:
                    return False
            elif not abs(gii - 1.0) <= tol * max(1.0, scale):
                return False
            for j in range(i):
                if not abs(g[i, j]) <= tol * norms[i] * norms[j]:
                    return False
        return True

    def is_orthonormal(self, basis) -> bool:
        b = U.as_matrix(basis)
        return b.shape[0] == self._dimensions and self.check_column_grassmann_gram(b, False)

    def is_pseudo_orthonormal(self, basis) -> bool:
        b = U.as_matrix(basis)
        return b.shape[0] == self._dimensions and self.check_column_grassmann_gram(b, True)

    is_metric_orthonormal = is_orthonormal
    is_metric_pseudo_orthonormal = is_pseudo_orthonormal

    def gram_matches_grassmann(self, matrix, sign: float) -> bool:
        a = U.as_matrix(matrix)
        n = self._dimensions
        norms = U.column_norms(a)
        g = a.T @ a
        tol = self._metric_check_tolerance
        expected = sign * np.eye(n)
        bound = tol * np.maximum(np.abs(expected), np.outer(norms, norms))
        return bool(np.all(np.abs(g - expected) <= bound))

    def is_isometry(self, matrix) -> bool:
        a = U.as_matrix(matrix)
        return a.shape == (self._dimensions, self._dimensions) and self.gram_matches_grassmann(a, 1.0)

    def is_anti_isometry(self, matrix) -> bool:
        a = U.as_matrix(matrix)
        return a.shape == (self._dimensions, self._dimensions) and self.gram_matches_grassmann(a, -1.0)

    is_metric_isometry = is_isometry
    is_isometry_map = is_isometry
    is_anti_isometry_map = is_anti_isometry

    def get_similarity_map_ratio(self, matrix) -> tuple[float, float]:
        """Returns ``(residual, sigma)``: the least-squares sigma with ``A^T A ~ sigma I``."""
        n = self._dimensions
        a = U.as_matrix(matrix)
        if a.shape != (n, n):
            raise ValueError("Matrix must be square and match the space dimensions.")
        gram = U.symmetrize(a.T @ a)
        numerator = U.neumaier_sum(np.diag(gram))
        denominator = float(n)
        if not denominator > 0.0:
            return float(np.linalg.norm(gram)), 1.0
        sigma = numerator / denominator
        return float(np.linalg.norm(gram - sigma * np.eye(n))), sigma

    def is_similarity(self, matrix) -> tuple[bool, float]:
        error, sigma = self.get_similarity_map_ratio(matrix)
        a = U.as_matrix(matrix)
        fro_sq = float(np.sum(a * a))
        scale = max(abs(sigma) * math.sqrt(self._dimensions), fro_sq)
        return error <= self._metric_check_tolerance * max(scale, 5e-324), sigma

    is_similarity_map = is_similarity

    def estimate_similarity_scale_squared(self, matrix) -> float:
        n = self._dimensions
        a = U.as_matrix(matrix)
        if a.shape != (n, n):
            raise ValueError("Matrix must be square and match the space dimensions.")
        return U.neumaier_sum(np.einsum("ij,ij->j", a, a)) / n

    def estimate_similarity_scale(self, matrix) -> float:
        s2 = self.estimate_similarity_scale_squared(matrix)
        return math.sqrt(s2) if math.isfinite(s2) and s2 > 0.0 else math.nan

    def is_bivector_exp(self, matrix) -> bool:
        return self.is_isometry(matrix) and self.is_isometry_in_exp_image(matrix)

    def is_skew_symmetric(self, matrix) -> bool:
        a = U.as_matrix(matrix)
        if a.shape != (self._dimensions, self._dimensions):
            return False
        return U.is_near_skew_symmetric(a, self._tolerances.zero)

    is_metric_skew_symmetric = is_skew_symmetric

    # -------------------------------------------------------------- optimal frames

    def align_bases(self, source, target) -> tuple[np.ndarray, np.ndarray]:
        return la.align_orthonormal_frame(U.as_matrix(source), U.as_matrix(target), self._tolerances.zero)

    def _validate_frame_pair(self, a: np.ndarray, b: np.ndarray) -> None:
        if a.shape[0] != self._dimensions or b.shape[0] != self._dimensions:
            raise ValueError("Frame row count must match the space dimensions.")
        if a.shape[1] != b.shape[1]:
            raise ValueError("Frames must have the same column count.")

    validate_frame_pair = _validate_frame_pair

    def _frames_agree(self, a: np.ndarray, b: np.ndarray) -> bool:
        return float(np.linalg.norm(b - a)) <= self._tolerances.geometric * max(1.0, float(np.linalg.norm(a)))

    def get_optimal_frame_rotation_matrix(self, frame_a, frame_b) -> np.ndarray:
        a, b = U.as_matrix(frame_a), U.as_matrix(frame_b)
        self._validate_frame_pair(a, b)
        if self._frames_agree(a, b):
            return np.eye(self._dimensions)
        return la.optimal_euclidean_frame_rotation(a, b)

    def get_optimal_frame_isometry_matrix(self, frame_a, frame_b) -> np.ndarray:
        a, b = U.as_matrix(frame_a), U.as_matrix(frame_b)
        self._validate_frame_pair(a, b)
        if self._frames_agree(a, b):
            return np.eye(self._dimensions)
        return la.optimal_euclidean_frame_isometry(a, b)

    # ------------------------------------------------------- bivector conversions

    def bivector_matrix_from_rotor_matrix(self, rotor) -> np.ndarray:
        return la.log_of_orthogonal(U.as_matrix(rotor), self._tolerances.zero)

    def bivector_from_rotor_matrix(self, rotor) -> "GrassmannBivector":
        return self.bivector(self.bivector_matrix_from_rotor_matrix(rotor))

    def bivector_from_rotor_similitude(self, similitude: "GrassmannSimilitude") -> "GrassmannBivector":
        if not similitude.is_proper_rotation:
            raise ValueError("Similitude must be a proper rotation to be mapped to a bivector.")
        return self.bivector(similitude.get_logarithm_matrix())

    def zero_bivector(self) -> "GrassmannBivector":
        return self.bivector(np.zeros((self._dimensions, self._dimensions)))

    def bivector_from_outer_product(self, a, b) -> "GrassmannBivector":
        a = U.as_vector(a, self._dimensions)
        b = U.as_vector(b, self._dimensions)
        return self.bivector(np.outer(a, b) - np.outer(b, a))

    def bivector_from_subspace(self, subspace: "GrassmannSubspace") -> "GrassmannBivector":
        if subspace.subspace_dimensions != 2:
            raise ValueError("Subspace must be exactly grade 2 (a 2-blade) to be converted to a bivector.")
        u = subspace.basis_matrix[:, 0]
        v = subspace.basis_matrix[:, 1]
        return self.bivector((np.outer(u, v) - np.outer(v, u)) * subspace.weight)

    def bivector_from_subspace_sum(self, blades) -> "GrassmannBivector":
        total = np.zeros((self._dimensions, self._dimensions))
        for b in blades:
            total = total + self.bivector_from_subspace(b).coefficients_matrix
        return self.bivector(total)

    # ------------------------------------------------------------------ eigenspaces

    def get_invariant_eigenspaces(self, linear_map) -> dict[complex, "GrassmannSubspace"]:
        return self.get_generalized_eigenspaces(linear_map)

    # ---------------------------------------------------------------------- random

    def random_bivector_matrix(self, rng: np.random.Generator, lo: float = -1.0, hi: float = 1.0) -> np.ndarray:
        return la.random_skew_matrix(rng, self._dimensions, lo, hi)

    def random_orthonormal_matrix(self, rng: np.random.Generator | None = None, lo: float = -1.0, hi: float = 1.0) -> np.ndarray:
        # Same shared metric-orthogonal kernel as the canonical space (identity metric), so that the same seed gives
        # the same matrix in every representation. lo / hi are accepted for signature compatibility and not used.
        from .canonical import random_metric_orthogonal_matrix

        rng = np.random.default_rng() if rng is None else rng
        return random_metric_orthogonal_matrix(rng, np.ones(self._dimensions), self._tolerances.zero)

    def random_similitude_with_log(self, rng: np.random.Generator, reflection_count: int, scaling_factor: float) -> "GrassmannSimilitude":
        if reflection_count % 2:
            raise ValueError("Reflection count must be even to guarantee a proper rotation.")
        if scaling_factor <= 0:
            raise ValueError("Scaling factor must be strictly positive to ensure a real logarithm.")
        n = self._dimensions
        normals = np.zeros((n, reflection_count))
        for j in range(reflection_count):
            while True:
                v = rng.random(n) * 2.0 - 1.0
                nsq = float(np.dot(v, v))
                if nsq > self._tolerances.geometric:
                    normals[:, j] = v / math.sqrt(nsq)
                    break
        return self.similitude(normals, scaling_factor)

    def random_similitude(self, rng: np.random.Generator, k: int, scale: float = 1.0) -> "GrassmannSimilitude":
        n = self._dimensions
        if k < 1 or k > n:
            raise ValueError("k must be between 1 and the space dimensions.")
        normals = np.zeros((n, k))
        for i in range(k):
            accepted = False
            for _ in range(RANDOM_NORMAL_MAX_DRAWS):
                v = rng.random(n) * 2.0 - 1.0
                n0 = U.safe_norm(v)
                if not n0 > 0.0:
                    continue
                for _ in range(2):
                    for p in range(i):
                        v -= U.dot(v, normals[:, p]) * normals[:, p]
                nv = U.safe_norm(v)
                if not nv > RANDOM_NORMAL_RETAINED_FRACTION * n0:
                    continue
                normals[:, i] = v / nv
                accepted = True
                break
            if not accepted:
                raise RuntimeError("Failed to generate well-conditioned, mutually orthogonal normals.")
        return self.similitude(normals, scale)

    def random_scalar(self, rng: np.random.Generator, lo: float = -1.0, hi: float = 1.0) -> "GrassmannSubspace":
        return self.scalar(float(rng.uniform(lo, hi)))

    def random_vector(self, rng: np.random.Generator, lo: float = -1.0, hi: float = 1.0) -> "GrassmannSubspace":
        w = float(rng.uniform(lo, hi))
        return self.vector(la.random_vector(rng, self._dimensions, w))

    def random_bivector_subspace(self, rng: np.random.Generator, lo: float = -1.0, hi: float = 1.0) -> "GrassmannSubspace":
        w = float(rng.uniform(lo, hi))
        return self.subspace(la.random_orthogonal_matrix(rng, self._dimensions, 2), w, True)

    def random_hyperplane(self, rng: np.random.Generator, lo: float = -1.0, hi: float = 1.0) -> "GrassmannSubspace":
        w = float(rng.uniform(lo, hi))
        return self.hyperplane_from_normal(la.random_vector(rng, self._dimensions, 1.0), w)

    def random_subspace(self, grade: int, rng: np.random.Generator, lo: float = -1.0, hi: float = 1.0) -> "GrassmannSubspace":
        if grade < 0 or grade > self._dimensions:
            raise ValueError("grade out of range")
        w = float(rng.uniform(lo, hi))
        if grade == 0:
            return self.scalar(w)
        if grade == 1:
            return self.vector(la.random_vector(rng, self._dimensions, w))
        return self.subspace(la.random_orthogonal_matrix(rng, self._dimensions, grade), w, True)

    def random_bivector(self, rng: np.random.Generator, lo: float = -1.0, hi: float = 1.0) -> "GrassmannBivector":
        return self.bivector(la.random_skew_matrix(rng, self._dimensions, lo, hi))

    # ------------------------------------------------------------- conversions

    def to_euclidean_space(self):
        from .euclidean import EuclideanQuadraticSpace

        return EuclideanQuadraticSpace.euclidean(self._dimensions)

    def to_canonical_space(self):
        from .canonical import CanonicalQuadraticSpace

        return CanonicalQuadraticSpace.euclidean(self._dimensions)

    def to_sylvester_space(self, orthogonal_matrix=None):
        from .sylvester import SylvesterQuadraticSpace

        q = np.eye(self._dimensions) if orthogonal_matrix is None else U.as_matrix(orthogonal_matrix)
        return SylvesterQuadraticSpace.sylvester(self.to_canonical_space(), q)

    def to_ga_text(self, vector, basis_subscripts=None) -> str:
        return self.vector(vector).to_ga_text(basis_subscripts)

    def to_ga_latex(self, vector, basis_subscripts=None) -> str:
        return self.vector(vector).to_ga_latex(basis_subscripts)
