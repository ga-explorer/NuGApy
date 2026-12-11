"""Python port of CGaImplementationComparisonEvaluator.cs.

Runs the same randomized trials against the canonical (e+, e-) and the Witt (eo, -ei) CGA geometric
spaces through a common backend interface, and reports per-test median / max error, failure counts and
timings for each backend, followed by a direct cross-implementation agreement check (Witt results mapped
to canonical coordinates).

Each backend is a thin adapter over the geometric space; in Python both spaces share the same method
names, so the adapter only adds the coordinate conversions (to/from the canonical layout) and the
small renamings the C# abstract class uses (``scaling_about``, ``rotation_in_plane`` and so on).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from types import SimpleNamespace as _ns

import numpy as np

from ..geometry import CGaBladeKind, CanonicalCGaGeometricSpace, WittCGaGeometricSpace
from .cga_common import (
    CgaRandom, columns as _columns, det as _det, dot as _dot, fro as _fro, l2 as _l2, mdense as _mdense,
    rad as _rad, sign as _sign, sincos as _sincos, sub_vector as _sub_vector, vdense as _vdense, vec_of as _v,
)
from .statistics import DataStatistics

FAILURE_SCORE = 10.0
SIGNIFICANT_RATIO = 2.0
_EPSILON = 4.9406564584124654e-324  # double.Epsilon


# ----------------------------------------------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------------------------------------------

def _decoded(components):
    return _ns(kind=components.kind, attitude=components.get_vga_attitude(), center=components.center,
               squared_radius=components.squared_radius)


class _CGaBackend:
    """Common adapter: every call delegates to the wrapped geometric space."""

    name = ""

    def __init__(self, space):
        self.space = space

    # --- coordinates -----------------------------------------------------------------------------------
    def to_canonical_vector(self, v):
        raise NotImplementedError

    def from_canonical_vector(self, v):
        raise NotImplementedError

    def to_euclidean(self, conformal):
        raise NotImplementedError

    def to_canonical_blade(self, blade):
        raise NotImplementedError

    def canonical_similarity_matrix(self, versor):
        raise NotImplementedError

    # --- encoding ----------------------------------------------------------------------------------------
    def point(self, x):
        return self.space.point(x)

    def ipns_hyper_sphere(self, center, squared_radius):
        return self.space.ipns_hyper_sphere(center, squared_radius)

    def ipns_hyper_plane(self, normal, distance):
        return self.space.ipns_hyper_plane(normal, distance)

    def opns_direction(self, attitude):
        return self.space.opns_direction(attitude)

    def ipns_direction(self, attitude):
        return self.space.ipns_direction(attitude)

    def opns_flat(self, center, attitude):
        return self.space.opns_flat(center, attitude)

    def ipns_flat(self, center, attitude):
        return self.space.ipns_flat(center, attitude)

    def ipns_flat_from_normal(self, signed_distance, normal):
        return self.space.ipns_flat_from_normal(signed_distance, normal)

    def opns_tangent(self, center, attitude):
        return self.space.opns_tangent(center, attitude)

    def ipns_tangent(self, center, attitude):
        return self.space.ipns_tangent(center, attitude)

    def opns_round(self, center, attitude, squared_radius):
        return self.space.opns_round(center, attitude, squared_radius)

    def ipns_round(self, center, attitude, squared_radius):
        return self.space.ipns_round(center, attitude, squared_radius)

    def opns_flat_from_points(self, points):
        return self.space.opns_flat_from_points(self.space.euclidean_space_base, *points)

    def ipns_flat_from_points(self, points):
        return self.space.ipns_flat_from_points(self.space.euclidean_space_base, *points)

    def opns_real_round(self, points):
        return self.space.opns_real_round(self.space.euclidean_space_base, *points)

    def opns_imaginary_round(self, points):
        return self.space.opns_imaginary_round(self.space.euclidean_space_base, *points)

    def ipns_real_round(self, points):
        return self.space.ipns_real_round(self.space.euclidean_space_base, *points)

    def ipns_imaginary_round(self, points):
        return self.space.ipns_imaginary_round(self.space.euclidean_space_base, *points)

    # --- blade algebra / classification / decoding --------------------------------------------------------
    def dual(self, blade):
        return blade.ga_dual()

    def times(self, blade, scalar):
        return blade.times(scalar)

    def blade_vector(self, blade):
        return blade.to_vector()

    def get_blade_kind(self, blade):
        return self.space.get_blade_kind(blade)

    def is_opns_flat(self, blade):
        return self.space.is_opns_flat(blade)

    def is_ipns_flat(self, blade):
        return self.space.is_ipns_flat(blade)

    def decode_opns(self, blade):
        return _decoded(self.space.decode_opns_blade(blade))

    def decode_ipns(self, blade):
        return _decoded(self.space.decode_ipns_blade(blade))

    def decode_opns_weight(self, blade):
        return self.space.decode_opns_blade_weight(blade)

    def decode_ipns_weight(self, blade):
        return self.space.decode_ipns_blade_weight(blade)

    def normalize_opns(self, blade):
        return self.space.normalize_opns_blade(blade)

    def normalize_ipns(self, blade):
        return self.space.normalize_ipns_blade(blade)

    # --- conversions, containment, distances: same names on the space -------------------------------------
    _DELEGATED = tuple(
        f"{ns}_{a}_to_{b}" for ns in ("opns", "ipns")
        for a in ("direction", "flat", "tangent", "round")
        for b in ("direction", "flat", "tangent", "round") if a != b
    ) + (
        "opns_round_contains_point", "opns_flat_contains_point", "opns_round_distance_to_point",
        "opns_flat_distance_to_point", "opns_tangent_distance_to_point", "ipns_round_contains_point",
        "ipns_flat_contains_point", "ipns_round_distance_to_point", "ipns_flat_distance_to_point",
        "ipns_tangent_distance_to_point",
        # versors with identical names
        "translation", "translation_from_points", "transversion", "dilation", "hyper_plane_reflection",
        "origin_hyper_plane_reflection", "point_reflection", "origin_reflection", "spherical_inversion",
        "scaled_rigid_body_motion", "circle_reflection", "musical_isomorphism", "pga_glide_reflection",
        "pga_motor_to_align_planes", "pga_translation_from_points", "pga_rigid_body_motion", "screw_motion_3d",
        "pga_line_reflection_3d",
    )

    def __getattr__(self, name):
        if name in _CGaBackend._DELEGATED:
            return getattr(self.space, name)
        raise AttributeError(name)

    # --- versors with renamed / overloaded entry points ----------------------------------------------------
    def scaling(self, scale):
        return self.space.scaling(scale)

    def scaling_about(self, center, scale):
        return self.space.scaling(center, scale)

    def rotation(self, u, v, angle):
        return self.space.euclidean_rotation_from_plane_angle(u, v, angle)

    def rotation_in_plane(self, plane, angle):
        return self.space.euclidean_rotation_from_plane_angle(plane, angle)

    def rotation_from_matrix(self, rotation):
        return self.space.euclidean_rotation(rotation)

    def loxodromic(self, source, sink, factor):
        return self.space.loxodromic_transformation(source, sink, factor)

    def loxodromic_scale_shift(self, direction, distance, scale):
        return self.space.loxodromic_transformation(direction, distance, scale)

    def circular_rotation(self, center, radius, normal, angle):
        return self.space.circular_rotation(center, radius, normal, angle)

    def circular_rotation_from_plane(self, sphere_center, sphere_squared_radius, plane_blade, plane_distance, angle):
        return self.space.circular_rotation(sphere_center, sphere_squared_radius, plane_blade, plane_distance, angle)

    def embed_euclidean_similitude(self, similitude):
        return self.space.euclidean_similitude(similitude)

    def rotation_2d(self, angle):
        return self.space.euclidean_rotation_2d(angle)

    def rotation_around_point_2d(self, point, angle):
        return self.space.euclidean_rotation_around_point_2d(point, angle)

    def rotation_3d(self, axis, angle):
        return self.space.euclidean_rotation_3d(axis, angle)

    def rotation_around_axis_3d(self, point, axis, angle):
        return self.space.euclidean_rotation_around_axis_3d(point, axis, angle)

    # --- versor algebra -------------------------------------------------------------------------------------
    def compose(self, outer, inner):
        return outer.compose(inner)

    def inverse(self, versor):
        return versor.get_inverse()

    def reflection_count(self, versor):
        return versor.count

    def scaling_factor(self, versor):
        return versor.scaling_factor

    def map_vector(self, versor, x):
        return versor.map_vector(x)

    def map_subspace(self, versor, blade):
        return versor.map_subspace(blade)

    def inner_product(self, a, b):
        return self.space.minkowski_space_base.inner_product(a, b)


class _CanonicalBackend(_CGaBackend):
    name = "Canonical"

    def to_canonical_vector(self, v):
        return v

    def from_canonical_vector(self, v):
        return v

    def to_euclidean(self, conformal):
        dim = len(conformal)
        w = conformal[dim - 1] - conformal[dim - 2]
        return conformal[:dim - 2] / w

    def to_canonical_blade(self, blade):
        return blade

    def canonical_similarity_matrix(self, versor):
        return versor.get_similarity_matrix()


class _WittBackend(_CGaBackend):
    name = "Witt"
    EUCLIDEAN_OFFSET = 2

    def __init__(self, space, canonical_minkowski):
        super().__init__(space)
        self._canonical_minkowski = canonical_minkowski
        dim = space.minkowski_space_base.dimensions
        eye = np.eye(dim)
        self._to_canonical = np.column_stack([self.to_canonical_vector(eye[:, j]) for j in range(dim)])
        self._from_canonical = np.column_stack([self.from_canonical_vector(eye[:, j]) for j in range(dim)])

    def to_canonical_vector(self, v):
        n = len(v) - self.EUCLIDEAN_OFFSET
        result = np.zeros(n + 2)
        result[:n] = v[self.EUCLIDEAN_OFFSET:]
        a, b = v[0], v[1]
        result[n] = -0.5 * a - b
        result[n + 1] = 0.5 * a - b
        return result

    def from_canonical_vector(self, v):
        n = len(v) - 2
        result = np.zeros(n + 2)
        e_plus, e_minus = v[n], v[n + 1]
        result[0] = e_minus - e_plus
        result[1] = -0.5 * (e_plus + e_minus)
        result[self.EUCLIDEAN_OFFSET:] = v[:n]
        return result

    def to_euclidean(self, conformal):
        return conformal[self.EUCLIDEAN_OFFSET:] / conformal[0]

    def to_canonical_blade(self, blade):
        return self._canonical_minkowski.subspace(self._to_canonical @ blade.basis_matrix, blade.weight,
                                                  assume_orthonormal=False)

    def canonical_similarity_matrix(self, versor):
        return self._to_canonical @ versor.get_similarity_matrix() @ self._from_canonical


# ----------------------------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BackendSummary:
    median: float
    max: float
    failures: int
    elapsed_milliseconds: float


@dataclass(frozen=True)
class ComparisonResult:
    test_name: str
    canonical: BackendSummary
    witt: BackendSummary


class _BackendRun:
    def __init__(self, capacity: int):
        self._stats = DataStatistics(capacity)
        self._elapsed = 0.0
        self._failures = 0

    def run(self, backend, inp, trial) -> None:
        t0 = time.perf_counter()
        try:
            error = trial(backend, inp)
        except Exception:  # noqa: BLE001 - C#: any exception scores FAILURE_SCORE
            error = FAILURE_SCORE
        self._elapsed += time.perf_counter() - t0
        if error is None or not math.isfinite(error) or error >= FAILURE_SCORE:
            error = FAILURE_SCORE
            self._failures += 1
        self._stats.add(error)

    def summarize(self) -> BackendSummary:
        return BackendSummary(self._stats.get_median(), self._stats.get_max(), self._failures, self._elapsed * 1000.0)


# ----------------------------------------------------------------------------------------------------------
# Evaluator
# ----------------------------------------------------------------------------------------------------------

class CGaImplementationComparisonEvaluator:
    FAILURE_SCORE = FAILURE_SCORE
    SIGNIFICANT_RATIO = SIGNIFICANT_RATIO

    def __init__(self, euclidean_dimensions: int, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        if euclidean_dimensions < 2:
            raise ValueError("euclidean_dimensions must be at least 2")
        if trials < 1:
            raise ValueError("trials must be at least 1")
        self.euclidean_dimensions = int(euclidean_dimensions)
        self.trials = int(trials)
        self.verbose = verbose
        self.display_tolerance = 1e-12
        self._random = CgaRandom(seed + euclidean_dimensions)
        canonical_space = CanonicalCGaGeometricSpace.create(euclidean_dimensions)
        self._canonical = _CanonicalBackend(canonical_space)
        self._witt = _WittBackend(WittCGaGeometricSpace.create(euclidean_dimensions), canonical_space.minkowski_space_base)
        self._euclidean = canonical_space.euclidean_space_base
        self.results: list[ComparisonResult] = []
        self.agreement: dict[str, DataStatistics] = {}

    @property
    def canonical_space(self):
        return self._canonical.space

    @property
    def witt_space(self):
        return self._witt.space

    @classmethod
    def run_full_comparisons(cls, trials: int = 1000, seed: int = 42, min_dimensions: int = 2, max_dimensions: int = 12,
                             verbose: bool = True) -> list["CGaImplementationComparisonEvaluator"]:
        evaluators = []
        for n in range(max(2, min_dimensions), max_dimensions + 1):
            e = cls(n, trials, seed, verbose)
            e.run_full_comparison()
            evaluators.append(e)
        return evaluators

    def _print(self, *args) -> None:
        if self.verbose:
            print(*args)

    def compare(self, test_name, generate, trial, trial_count: int = 0) -> None:
        count = trial_count if trial_count > 0 else self.trials
        canonical = _BackendRun(count)
        witt = _BackendRun(count)
        for i in range(count):
            inp = generate()
            if (i & 1) == 0:
                canonical.run(self._canonical, inp, trial)
                witt.run(self._witt, inp, trial)
            else:
                witt.run(self._witt, inp, trial)
                canonical.run(self._canonical, inp, trial)
        self.results.append(ComparisonResult(test_name, canonical.summarize(), witt.summarize()))

    def format_error(self, value: float) -> str:
        return "≤ tol" if value <= self.display_tolerance else f"{value:.2E}"

    def print_results_table(self) -> None:
        name_width = 46
        self._print()
        self._print(f"{'Test':<{name_width}} | {'Canonical median':>16} {'max':>9} {'fail':>4} {'ms':>8} | "
                    f"{'Witt median':>11} {'max':>9} {'fail':>4} {'ms':>8} | {'more accurate':>13}")
        self._print("-" * (name_width + 104))
        canonical_wins = witt_wins = ties = 0
        canonical_time = witt_time = 0.0
        for r in self.results:
            c, w = r.canonical, r.witt
            canonical_time += c.elapsed_milliseconds
            witt_time += w.elapsed_milliseconds
            if c.failures != w.failures:
                verdict = "Canonical (f)" if c.failures < w.failures else "Witt (f)"
                if c.failures < w.failures:
                    canonical_wins += 1
                else:
                    witt_wins += 1
            elif c.max <= self.display_tolerance and w.max <= self.display_tolerance:
                verdict = "tie (≤ tol)"
                ties += 1
            else:
                ratio = max(w.max, _EPSILON) / max(c.max, _EPSILON)
                if ratio > SIGNIFICANT_RATIO:
                    verdict = f"Canonical ×{ratio:.2G}"
                    canonical_wins += 1
                elif ratio < 1.0 / SIGNIFICANT_RATIO:
                    verdict = f"Witt ×{1.0 / ratio:.2G}"
                    witt_wins += 1
                else:
                    verdict = "tie"
                    ties += 1
            name = r.test_name
            short = name if len(name) <= name_width else name[:name_width - 1] + "…"
            self._print(f"{short:<{name_width}} | {self.format_error(c.median):>16} {self.format_error(c.max):>9} "
                        f"{c.failures:>4} {c.elapsed_milliseconds:>8.1f} | {self.format_error(w.median):>11} "
                        f"{self.format_error(w.max):>9} {w.failures:>4} {w.elapsed_milliseconds:>8.1f} | {verdict:>13}")
        self._print("-" * (name_width + 104))
        self._print(f"Summary (dim {self.euclidean_dimensions}): Canonical more accurate in {canonical_wins}, Witt in "
                    f"{witt_wins}, tie in {ties} (factor > {SIGNIFICANT_RATIO} in max error, or fewer failures).  "
                    f"Total time: Canonical {canonical_time:.0f} ms, Witt {witt_time:.0f} ms.")

    def failures(self) -> list[str]:
        """Tests where a backend failed a trial, plus agreement checks above ``agreement_tolerance``.

        The two "Stress:" tests measure precision loss on purpose (radii down to 1e-5, centres up to 1e6,
        strict relative errors), so failed trials there are reported in the table but not counted here.
        """
        out = [f"{r.test_name}: canonical {r.canonical.failures}, witt {r.witt.failures} failed trials"
               for r in self.results
               if (r.canonical.failures or r.witt.failures) and not r.test_name.startswith("Stress:")]
        out += [f"agreement '{k}': max {s.get_max():.3E}" for k, s in self.agreement.items()
                if not s.get_max() <= self.agreement_tolerance]
        return out

    agreement_tolerance = 1e-7

    def run_full_comparison(self):
        self.results.clear()
        self._print()
        self._print(f"=== CGA implementation comparison: Canonical vs Witt (Euclidean dim = {self.euclidean_dimensions}, {self.trials} trials) ===")
        self._print(f"    geometric tolerance: Canonical {self.canonical_space.tolerances.geometric:.3E}, Witt {self.witt_space.tolerances.geometric:.3E}")
        self.warm_up()
        self.compare_encoding_primitives()
        self.compare_encode_decode_round_trip()
        self.compare_duality_consistency()
        self.compare_weight_covariance()
        self.compare_weights_and_normalization()
        self.compare_blade_conversions()
        self.compare_construction_from_points()
        self.compare_containment_and_distances()
        self.compare_rigid_motion_covariance()
        self.compare_similitude_covariance()
        self.compare_euclidean_motions()
        self.compare_conformal_maps()
        self.compare_plane_alignment()
        self.compare_versor_metric_consistency()
        self.compare_far_from_origin_stress()
        self.compare_small_radius_stress()
        self.print_results_table()
        self.run_cross_implementation_agreement()

    def warm_up(self):
        for backend in [ self._canonical, self._witt ]:
            try:
                x = self.random_point()
                attitude = self.random_attitude(1)
                backend.decode_opns(backend.opns_round(x, attitude, 1.0))
                backend.decode_ipns(backend.ipns_flat(x, attitude))
                backend.map_vector(backend.translation(x), backend.blade_vector(backend.point(x)))
            except Exception:  # noqa: BLE001 - warm-up only
                pass

    def random_vector(self, scale=1.0):
        return self._random.get_math_net_real_vector(self.euclidean_dimensions, scale)

    def random_point(self):
        return self._random.get_math_net_real_vector(self.euclidean_dimensions, 5.0)

    def random_unit_vector(self):
        while True:
            v = self.random_vector()
            norm = _l2(v)
            if norm > 1e-3:
                return v / norm

    def random_unit_vector_k(self, k):
        while True:
            y = self._random.get_math_net_real_vector(k, 1.0)
            norm = _l2(y)
            if norm > 1e-3:
                return y / norm

    def random_non_zero_vector(self, scale=1.0):
        while True:
            v = self.random_vector(scale)
            if _l2(v) > 1e-6:
                return v

    def random_squared_radius(self):
        return self._random.next_double() * 10.0 + 0.1

    def log_uniform(self, min_exponent, max_exponent):
        return math.pow(10.0, min_exponent + (max_exponent - min_exponent) * self._random.next_double())

    def random_flat_grade(self):
        return 1 + self._random.next(self.euclidean_dimensions - 1)

    def random_round_grade(self):
        return 1 + self._random.next(self.euclidean_dimensions)

    def random_attitude(self, k):
        return self._euclidean.subspace(_mdense(self.euclidean_dimensions, k, lambda *_: 2.0 * self._random.next_double() - 1.0))

    def random_orthonormal_basis(self, k):
        n = self.euclidean_dimensions
        while True:
            q = _mdense(n, k, lambda *_: 2.0 * self._random.next_double() - 1.0)
            ok = True
            for j in range(0, k):
                v = np.array(q[:, j], dtype=float)
                for i in range(0, j):
                    v -= _dot(v, np.array(q[:, i], dtype=float)) * np.array(q[:, i], dtype=float)
                norm = _l2(v)
                if norm < 1e-3:
                    ok = False
                    break
                q[:, j] = v / norm
            if ok:
                return q

    def random_unit_orthogonal_to(self, unit_normal):
        while True:
            t = self.random_vector()
            t -= _dot(t, unit_normal) * unit_normal
            norm = _l2(t)
            if norm > 1e-3:
                return t / norm

    def random_orthonormal_pair(self):
        u = self.random_unit_vector()
        return (u, self.random_unit_orthogonal_to(u))

    def affinely_independent_points(self, origin, basis):
        k = basis.shape[1]
        points = [None] * (k + 1)
        points[0] = np.array(origin, dtype=float)
        for i in range(1, k + 1):
            s = (1.0 + 4.0 * self._random.next_double()) * ((-1.0 if self._random.next_double() < 0.5 else 1.0))
            points[i] = origin + s * np.array(basis[:, i - 1], dtype=float)
        return points

    def unit_basis_vector(self, index):
        e = _vdense(self.euclidean_dimensions)
        e[index] = 1.0
        return e

    def flag(self, condition):
        return (0.0 if condition else 1.0)

    def relative_error(self, actual, expected):
        return _l2((actual - expected)) / max(1.0, _l2(expected))

    def scalar_error(self, actual, expected):
        return abs(actual - expected) / max(1.0, abs(expected))

    def strict_relative_error(self, actual, expected):
        return abs(actual - expected) / abs(expected)

    def attitude_error(self, actual, expected):
        k = expected.subspace_dimensions
        if actual.subspace_dimensions != k:
            return 1.0
        scale = max(1.0, abs(expected.weight))
        if k == 0:
            return abs(actual.weight - expected.weight) / scale
        qa = actual.basis_matrix
        qe = expected.basis_matrix
        cross = (qa.T @ qe)
        oriented_weight = actual.weight * _sign(_det(cross))
        return _fro((qe - qa @ cross)) + abs(oriented_weight - expected.weight) / scale

    def subspace_error(self, actual, expected_basis):
        if actual.subspace_dimensions != expected_basis.shape[1]:
            return 1.0
        if expected_basis.shape[1] == 0:
            return 0.0
        qa = actual.basis_matrix
        return _fro((expected_basis - qa @ (qa.T @ expected_basis)))

    def components_error(self, components, expected_kind, expected_attitude, expected_center, expected_squared_radius):
        err = self.flag(components.kind == expected_kind)
        err += self.attitude_error(components.attitude, expected_attitude)
        if expected_center is not None:
            err += self.relative_error(components.center, expected_center)
        err += self.scalar_error(components.squared_radius, expected_squared_radius)
        return err

    def project_onto(self, q, v):
        return q @ (q.T @ v)

    def foot_point(self, q, c):
        return c - self.project_onto(q, c)

    def distance_to_round(self, q, c, radius, x):
        v = x - c
        parallel = self.project_onto(q, v)
        perpendicular_sq = _dot((v - parallel), v - parallel)
        radial = _l2(parallel) - radius
        return math.sqrt(perpendicular_sq + radial * radial)

    def rotate_in_plane(self, x, u, v, angle):
        xu = _dot(x, u)
        xv = _dot(x, v)
        s, c = _sincos(angle)
        return x + ((c - 1.0) * xu - s * xv) * u + (s * xu + (c - 1.0) * xv) * v

    def rotate_attitude(self, attitude, u, v, angle):
        basis = attitude.basis_matrix
        rotated = _mdense(basis.shape[0], basis.shape[1])
        for j in range(0, basis.shape[1]):
            rotated[:, j] = self.rotate_in_plane(np.array(basis[:, j], dtype=float), u, v, angle)
        return self._euclidean.subspace(rotated, attitude.weight, assume_orthonormal=True)

    def map_point(self, b, versor, x):
        return b.to_euclidean(b.map_vector(versor, b.blade_vector(b.point(x))))

    def compare_encoding_primitives(self):
        def _gen():
            return _ns(x=self.random_point(), c=self.random_point(), r_sq=self.random_squared_radius(), weight=(0.5 + 2.0 * self._random.next_double()) * ((-1.0 if self._random.next_double() < 0.5 else 1.0)), normal=self.random_unit_vector(), delta=6.0 * self._random.next_double() - 3.0)
        def _trial(b, i):
            p = b.blade_vector(b.point(i.x))
            err = abs(b.inner_product(p, p)) / max(1.0, _dot(i.x, i.x))
            err += self.relative_error(b.to_euclidean(p), i.x)
            sphere = b.ipns_hyper_sphere(i.c, i.r_sq)
            if b.get_blade_kind(sphere) != CGaBladeKind.ROUND:
                return self.FAILURE_SCORE
            sphere_components = b.decode_ipns(sphere)
            err += self.relative_error(sphere_components.center, i.c)
            err += self.scalar_error(sphere_components.squared_radius, i.r_sq)
            err += self.flag(sphere_components.attitude.subspace_dimensions == self.euclidean_dimensions)
            err += self.scalar_error(b.decode_ipns_weight(b.times(sphere, i.weight)), abs(i.weight) * b.decode_ipns_weight(sphere))
            on_sphere = i.c + math.sqrt(i.r_sq) * i.normal
            err += self.flag(b.ipns_round_contains_point(sphere, on_sphere)) + self.flag(not b.ipns_round_contains_point(sphere, i.c))
            plane = b.ipns_hyper_plane(i.normal, i.delta)
            if not b.is_ipns_flat(plane):
                return self.FAILURE_SCORE
            plane_components = b.decode_ipns(plane)
            err += self.relative_error(plane_components.center, i.delta * i.normal)
            err += self.flag(plane_components.attitude.subspace_dimensions == self.euclidean_dimensions - 1)
            err += _l2((plane_components.attitude.basis_matrix.T @ i.normal))
            err += self.scalar_error(b.ipns_flat_distance_to_point(plane, i.x), abs(_dot(i.normal, i.x) - i.delta))
            return err
        self.compare('Primitives (point, hypersphere, hyperplane)', _gen, _trial)

    def compare_encode_decode_round_trip(self):
        def _gen():
            return _ns(c=self.random_point(), r_sq=self.random_squared_radius(), flat=self.random_attitude(self.random_flat_grade()), round=self.random_attitude(self.random_round_grade()))
        def _trial(b, i):
            foot = i.c - i.flat.project_vector(i.c)
            err = 0.0
            err += self.components_error(b.decode_opns(b.opns_direction(i.flat)), CGaBladeKind.DIRECTION, i.flat, None, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_direction(i.flat)), CGaBladeKind.DIRECTION, i.flat, None, 0.0)
            err += self.components_error(b.decode_opns(b.opns_flat(i.c, i.flat)), CGaBladeKind.FLAT, i.flat, foot, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_flat(i.c, i.flat)), CGaBladeKind.FLAT, i.flat, foot, 0.0)
            err += self.components_error(b.decode_opns(b.opns_tangent(i.c, i.round)), CGaBladeKind.TANGENT, i.round, i.c, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_tangent(i.c, i.round)), CGaBladeKind.TANGENT, i.round, i.c, 0.0)
            err += self.components_error(b.decode_opns(b.opns_round(i.c, i.round, i.r_sq)), CGaBladeKind.ROUND, i.round, i.c, i.r_sq)
            err += self.components_error(b.decode_ipns(b.ipns_round(i.c, i.round, i.r_sq)), CGaBladeKind.ROUND, i.round, i.c, i.r_sq)
            err += self.components_error(b.decode_opns(b.opns_round(i.c, i.round, -i.r_sq)), CGaBladeKind.ROUND, i.round, i.c, -i.r_sq)
            err += self.components_error(b.decode_ipns(b.ipns_round(i.c, i.round, -i.r_sq)), CGaBladeKind.ROUND, i.round, i.c, -i.r_sq)
            return err
        self.compare('Encode → decode round trip (all kinds, OPNS & IPNS)', _gen, _trial)

    def compare_duality_consistency(self):
        def _gen():
            return _ns(c=self.random_point(), r_sq=self.random_squared_radius(), flat=self.random_attitude(self.random_flat_grade()), round=self.random_attitude(self.random_round_grade()))
        def _trial(b, i):
            blades = [b.opns_direction(i.flat), b.opns_flat(i.c, i.flat), b.opns_tangent(i.c, i.round), b.opns_round(i.c, i.round, i.r_sq), b.opns_round(i.c, i.round, -i.r_sq)]
            err = 0.0
            for blade in blades:
                opns = b.decode_opns(blade)
                dual = b.dual(blade)
                if b.get_blade_kind(dual) != opns.kind:
                    err += 1.0
                    continue
                ipns = b.decode_ipns(dual)
                err += self.attitude_error(ipns.attitude, opns.attitude)
                err += self.scalar_error(ipns.squared_radius, opns.squared_radius)
                if opns.kind != CGaBladeKind.DIRECTION:
                    err += self.relative_error(ipns.center, opns.center)
            return err
        self.compare('OPNS / IPNS duality (Decode(X) = Decode(X*))', _gen, _trial)

    def compare_weight_covariance(self):
        def _gen():
            return _ns(c=self.random_point(), r_sq=self.random_squared_radius(), flat=self.random_attitude(self.random_flat_grade()), round=self.random_attitude(self.random_round_grade()), s=self.log_uniform(-3.0, 3.0) * ((-1.0 if self._random.next_double() < 0.5 else 1.0)))
        def _trial(b, i):
            s = i.s
            foot = i.c - i.flat.project_vector(i.c)
            flat = i.flat.times(s)
            round = i.round.times(s)
            err = 0.0
            err += self.components_error(b.decode_opns(b.times(b.opns_direction(i.flat), s)), CGaBladeKind.DIRECTION, flat, None, 0.0)
            err += self.components_error(b.decode_ipns(b.times(b.ipns_direction(i.flat), s)), CGaBladeKind.DIRECTION, flat, None, 0.0)
            err += self.components_error(b.decode_opns(b.times(b.opns_flat(i.c, i.flat), s)), CGaBladeKind.FLAT, flat, foot, 0.0)
            err += self.components_error(b.decode_ipns(b.times(b.ipns_flat(i.c, i.flat), s)), CGaBladeKind.FLAT, flat, foot, 0.0)
            err += self.components_error(b.decode_opns(b.times(b.opns_tangent(i.c, i.round), s)), CGaBladeKind.TANGENT, round, i.c, 0.0)
            err += self.components_error(b.decode_ipns(b.times(b.ipns_tangent(i.c, i.round), s)), CGaBladeKind.TANGENT, round, i.c, 0.0)
            err += self.components_error(b.decode_opns(b.times(b.opns_round(i.c, i.round, i.r_sq), s)), CGaBladeKind.ROUND, round, i.c, i.r_sq)
            err += self.components_error(b.decode_ipns(b.times(b.ipns_round(i.c, i.round, i.r_sq), s)), CGaBladeKind.ROUND, round, i.c, i.r_sq)
            return err
        self.compare('Weight covariance (Decode(sX), s = ±10^[−3, 3])', _gen, _trial)

    def compare_weights_and_normalization(self):
        def _gen():
            return _ns(c=self.random_point(), r_sq=self.random_squared_radius(), flat=self.random_attitude(self.random_flat_grade()), round=self.random_attitude(self.random_round_grade()))
        def _trial(b, i):
            flat_weight = i.flat.magnitude()
            round_weight = i.round.magnitude()
            err = 0.0
            for blade, weight, is_ipns in [(b.opns_direction(i.flat), flat_weight, False), (b.opns_flat(i.c, i.flat), flat_weight, False), (b.opns_tangent(i.c, i.round), round_weight, False), (b.opns_round(i.c, i.round, i.r_sq), round_weight, False), (b.ipns_direction(i.flat), flat_weight, True), (b.ipns_flat(i.c, i.flat), flat_weight, True), (b.ipns_tangent(i.c, i.round), round_weight, True), (b.ipns_round(i.c, i.round, i.r_sq), round_weight, True)]:
                normalized = (b.normalize_ipns(blade) if is_ipns else b.normalize_opns(blade))
                err += self.scalar_error((b.decode_ipns_weight(blade) if is_ipns else b.decode_opns_weight(blade)), weight)
                err += self.scalar_error((b.decode_ipns_weight(normalized) if is_ipns else b.decode_opns_weight(normalized)), 1.0)
                before = (b.decode_ipns(blade) if is_ipns else b.decode_opns(blade))
                after = (b.decode_ipns(normalized) if is_ipns else b.decode_opns(normalized))
                err += self.scalar_error(after.squared_radius, before.squared_radius)
                if before.kind != CGaBladeKind.DIRECTION:
                    err += self.relative_error(after.center, before.center)
            return err
        self.compare('Blade weights and Normalize*', _gen, _trial)

    def compare_blade_conversions(self):
        def _gen():
            return _ns(c=self.random_point(), r_sq=self.random_squared_radius(), e=self.random_attitude(self.random_flat_grade()))
        def _trial(b, i):
            c, r_sq, e = i.c, i.r_sq, i.e
            foot = c - e.project_vector(c)
            dir, flat = CGaBladeKind.DIRECTION, CGaBladeKind.FLAT
            tan, round = CGaBladeKind.TANGENT, CGaBladeKind.ROUND
            err = 0.0
            o_dir = b.opns_direction(e)
            o_flat = b.opns_flat(c, e)
            o_tan = b.opns_tangent(c, e)
            o_round = b.opns_round(c, e, r_sq)
            err += self.components_error(b.decode_opns(b.opns_direction_to_flat(o_dir, c)), flat, e, foot, 0.0)
            err += self.components_error(b.decode_opns(b.opns_direction_to_tangent(o_dir, c)), tan, e, c, 0.0)
            err += self.components_error(b.decode_opns(b.opns_direction_to_round(o_dir, c, r_sq)), round, e, c, r_sq)
            err += self.components_error(b.decode_opns(b.opns_flat_to_direction(o_flat)), dir, e, None, 0.0)
            err += self.components_error(b.decode_opns(b.opns_flat_to_tangent(o_flat)), tan, e, foot, 0.0)
            err += self.components_error(b.decode_opns(b.opns_flat_to_round(o_flat, r_sq)), round, e, foot, r_sq)
            err += self.components_error(b.decode_opns(b.opns_tangent_to_direction(o_tan)), dir, e, None, 0.0)
            err += self.components_error(b.decode_opns(b.opns_tangent_to_flat(o_tan)), flat, e, foot, 0.0)
            err += self.components_error(b.decode_opns(b.opns_tangent_to_round(o_tan, r_sq)), round, e, c, r_sq)
            err += self.components_error(b.decode_opns(b.opns_round_to_direction(o_round)), dir, e, None, 0.0)
            err += self.components_error(b.decode_opns(b.opns_round_to_flat(o_round)), flat, e, foot, 0.0)
            err += self.components_error(b.decode_opns(b.opns_round_to_tangent(o_round)), tan, e, c, 0.0)
            i_dir = b.ipns_direction(e)
            i_flat = b.ipns_flat(c, e)
            i_tan = b.ipns_tangent(c, e)
            i_round = b.ipns_round(c, e, r_sq)
            err += self.components_error(b.decode_ipns(b.ipns_direction_to_flat(i_dir, c)), flat, e, foot, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_direction_to_tangent(i_dir, c)), tan, e, c, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_direction_to_round(i_dir, c, r_sq)), round, e, c, r_sq)
            err += self.components_error(b.decode_ipns(b.ipns_flat_to_direction(i_flat)), dir, e, None, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_flat_to_tangent(i_flat)), tan, e, foot, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_flat_to_round(i_flat, r_sq)), round, e, foot, r_sq)
            err += self.components_error(b.decode_ipns(b.ipns_tangent_to_direction(i_tan)), dir, e, None, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_tangent_to_flat(i_tan)), flat, e, foot, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_tangent_to_round(i_tan, r_sq)), round, e, c, r_sq)
            err += self.components_error(b.decode_ipns(b.ipns_round_to_direction(i_round)), dir, e, None, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_round_to_flat(i_round)), flat, e, foot, 0.0)
            err += self.components_error(b.decode_ipns(b.ipns_round_to_tangent(i_round)), tan, e, c, 0.0)
            return err
        self.compare('Blade conversions (24, OPNS & IPNS)', _gen, _trial)

    def compare_construction_from_points(self):
        def _gen():
            k_round = self.random_round_grade()
            q_round = self.random_orthonormal_basis(k_round)
            c = self.random_point()
            radius = math.sqrt(self.random_squared_radius())
            round_points = [None] * (k_round + 1)
            for j in range(0, k_round + 1):
                y = (_vdense(1,(1.0 if j == 0 else -1.0)) if k_round == 1 else self.random_unit_vector_k(k_round))
                round_points[j] = c + radius * (q_round @ y)
            q_flat = self.random_orthonormal_basis(self.random_flat_grade())
            flat_point = self.random_point()
            flat_points = self.affinely_independent_points(flat_point, q_flat)
            q_normal = self.random_orthonormal_basis(1 + self._random.next(self.euclidean_dimensions - 1))
            delta = 6.0 * self._random.next_double() - 3.0
            return _ns(q_round=q_round, c=c, radius=radius, round_points=round_points, q_flat=q_flat, foot=self.foot_point(q_flat, flat_point), flat_points=flat_points, q_normal=q_normal, delta=delta)
        def _trial(b, i):
            r_sq = i.radius * i.radius
            err = 0.0
            for is_ipns in [ False, True ]:
                real = (b.ipns_real_round(i.round_points) if is_ipns else b.opns_real_round(i.round_points))
                if b.get_blade_kind(real) != CGaBladeKind.ROUND:
                    return self.FAILURE_SCORE
                components = (b.decode_ipns(real) if is_ipns else b.decode_opns(real))
                err += self.relative_error(components.center, i.c)
                err += self.scalar_error(components.squared_radius, r_sq)
                err += self.subspace_error(components.attitude, i.q_round)
                for p in i.round_points:
                    err += self.flag((b.ipns_round_contains_point(real, p) if is_ipns else b.opns_round_contains_point(real, p)))
                imaginary = (b.ipns_imaginary_round(i.round_points) if is_ipns else b.opns_imaginary_round(i.round_points))
                if b.get_blade_kind(imaginary) != CGaBladeKind.ROUND:
                    return self.FAILURE_SCORE
                imaginary_components = (b.decode_ipns(imaginary) if is_ipns else b.decode_opns(imaginary))
                err += self.relative_error(imaginary_components.center, i.c)
                err += self.scalar_error(imaginary_components.squared_radius, -r_sq)
            opns_flat = b.opns_flat_from_points(i.flat_points)
            if not b.is_opns_flat(opns_flat):
                return self.FAILURE_SCORE
            opns_flat_components = b.decode_opns(opns_flat)
            err += self.relative_error(opns_flat_components.center, i.foot)
            err += self.subspace_error(opns_flat_components.attitude, i.q_flat)
            for p in i.flat_points:
                err += self.flag(b.opns_flat_contains_point(opns_flat, p))
            ipns_flat = b.ipns_flat_from_points(i.flat_points)
            if not b.is_ipns_flat(ipns_flat):
                return self.FAILURE_SCORE
            ipns_flat_components = b.decode_ipns(ipns_flat)
            err += self.relative_error(ipns_flat_components.center, i.foot)
            err += self.subspace_error(ipns_flat_components.attitude, i.q_flat)
            for p in i.flat_points:
                err += self.flag(b.ipns_flat_contains_point(ipns_flat, p))
            normal = self._euclidean.subspace(i.q_normal, 1.0, assume_orthonormal=True)
            by_distance = b.ipns_flat_from_normal(i.delta, normal)
            if not b.is_ipns_flat(by_distance):
                return self.FAILURE_SCORE
            by_distance_components = b.decode_ipns(by_distance)
            err += self.relative_error(by_distance_components.center, i.delta * np.array(i.q_normal[:, 0], dtype=float))
            err += self.flag(by_distance_components.attitude.subspace_dimensions == self.euclidean_dimensions - i.q_normal.shape[1])
            if by_distance_components.attitude.subspace_dimensions > 0:
                err += _fro((i.q_normal.T @ by_distance_components.attitude.basis_matrix))
            return err
        self.compare('Construction from points (rounds, flats, IpnsFlat(δ, N))', _gen, _trial)

    def compare_containment_and_distances(self):
        def _gen():
            k_round = self.random_round_grade()
            q_round = self.random_orthonormal_basis(k_round)
            k_flat = self.random_flat_grade()
            q_flat = self.random_orthonormal_basis(k_flat)
            return _ns(c=self.random_point(), x=self.random_point(), q_round=q_round, radius=math.sqrt(self.random_squared_radius()), round_direction=self.random_unit_vector_k(k_round), q_flat=q_flat, flat_offset=self._random.get_math_net_real_vector(k_flat, 5.0), tangent=self.random_attitude(self.random_round_grade()))
        def _trial(b, i):
            err = 0.0
            round_attitude = self._euclidean.subspace(i.q_round, 1.0, assume_orthonormal=True)
            opns_round = b.opns_round(i.c, round_attitude, i.radius * i.radius)
            ipns_round = b.ipns_round(i.c, round_attitude, i.radius * i.radius)
            on_round = i.c + i.radius * (i.q_round @ i.round_direction)
            round_distance = self.distance_to_round(i.q_round, i.c, i.radius, i.x)
            err += self.flag(b.opns_round_contains_point(opns_round, on_round)) + self.flag(not b.opns_round_contains_point(opns_round, i.x))
            err += self.flag(b.ipns_round_contains_point(ipns_round, on_round)) + self.flag(not b.ipns_round_contains_point(ipns_round, i.x))
            err += self.scalar_error(b.opns_round_distance_to_point(opns_round, i.x), round_distance)
            err += self.scalar_error(b.ipns_round_distance_to_point(ipns_round, i.x), round_distance)
            err += b.opns_round_distance_to_point(opns_round, on_round) + b.ipns_round_distance_to_point(ipns_round, on_round)
            flat_attitude = self._euclidean.subspace(i.q_flat, 1.0, assume_orthonormal=True)
            opns_flat = b.opns_flat(i.c, flat_attitude)
            ipns_flat = b.ipns_flat(i.c, flat_attitude)
            on_flat = i.c + i.q_flat @ i.flat_offset
            offset = i.x - i.c
            flat_distance = _l2((offset - self.project_onto(i.q_flat, offset)))
            err += self.flag(b.opns_flat_contains_point(opns_flat, on_flat)) + self.flag(not b.opns_flat_contains_point(opns_flat, i.x))
            err += self.flag(b.ipns_flat_contains_point(ipns_flat, on_flat)) + self.flag(not b.ipns_flat_contains_point(ipns_flat, i.x))
            err += self.scalar_error(b.opns_flat_distance_to_point(opns_flat, i.x), flat_distance)
            err += self.scalar_error(b.ipns_flat_distance_to_point(ipns_flat, i.x), flat_distance)
            tangent_distance = _l2((i.x - i.c))
            err += self.scalar_error(b.opns_tangent_distance_to_point(b.opns_tangent(i.c, i.tangent), i.x), tangent_distance)
            err += self.scalar_error(b.ipns_tangent_distance_to_point(b.ipns_tangent(i.c, i.tangent), i.x), tangent_distance)
            return err
        self.compare('Containment and point distances', _gen, _trial)

    def random_motion(self, with_scale):
        scale = (self._random.next_double() * 2.0 + 0.5 if with_scale else 1.0)
        translation = self.random_vector(2.0)
        radians = self._random.next_double() * math.pi
        pivot_distance = (0.0 if with_scale else 2.0 * self._random.next_double() - 1.0)
        a, b = self.random_orthonormal_pair()
        plane = self._euclidean.subspace(_columns(a, b))
        return (scale, translation, plane, pivot_distance, radians)

    def compare_rigid_motion_covariance(self):
        def _gen():
            return _ns(motion=self.random_motion(False), c=self.random_point(), r_sq=self.random_squared_radius(), flat=self.random_attitude(self.random_flat_grade()), round=self.random_attitude(self.random_round_grade()))
        def _trial(b, i):
            _, t, plane, delta, radians = i.motion
            motion = b.scaled_rigid_body_motion(1.0, t, plane, delta, _rad(radians))
            u = plane.basis_vector(0)
            v = plane.basis_vector(1)
            signed_angle = _sign(plane.weight) * radians
            pivot = delta * u
            moved_flat = self.rotate_attitude(i.flat, u, v, signed_angle)
            moved_round = self.rotate_attitude(i.round, u, v, signed_angle)
            moved_center = pivot + self.rotate_in_plane(i.c - pivot, u, v, signed_angle) + t
            moved_foot = moved_center - moved_flat.project_vector(moved_center)
            err = 0.0
            err += self.components_error(b.decode_opns(b.map_subspace(motion, b.opns_direction(i.flat))), CGaBladeKind.DIRECTION, moved_flat, None, 0.0)
            err += self.components_error(b.decode_ipns(b.map_subspace(motion, b.ipns_direction(i.flat))), CGaBladeKind.DIRECTION, moved_flat, None, 0.0)
            err += self.components_error(b.decode_opns(b.map_subspace(motion, b.opns_flat(i.c, i.flat))), CGaBladeKind.FLAT, moved_flat, moved_foot, 0.0)
            err += self.components_error(b.decode_ipns(b.map_subspace(motion, b.ipns_flat(i.c, i.flat))), CGaBladeKind.FLAT, moved_flat, moved_foot, 0.0)
            err += self.components_error(b.decode_opns(b.map_subspace(motion, b.opns_tangent(i.c, i.round))), CGaBladeKind.TANGENT, moved_round, moved_center, 0.0)
            err += self.components_error(b.decode_ipns(b.map_subspace(motion, b.ipns_tangent(i.c, i.round))), CGaBladeKind.TANGENT, moved_round, moved_center, 0.0)
            err += self.components_error(b.decode_opns(b.map_subspace(motion, b.opns_round(i.c, i.round, i.r_sq))), CGaBladeKind.ROUND, moved_round, moved_center, i.r_sq)
            err += self.components_error(b.decode_ipns(b.map_subspace(motion, b.ipns_round(i.c, i.round, i.r_sq))), CGaBladeKind.ROUND, moved_round, moved_center, i.r_sq)
            return err
        self.compare('Rigid-motion covariance (Decode(MX) = M(Decode X))', _gen, _trial)

    def compare_similitude_covariance(self):
        def _gen():
            return _ns(motion=self.random_motion(True), c=self.random_point(), r_sq=self.random_squared_radius(), q_round=self.random_orthonormal_basis(self.random_round_grade()), q_flat=self.random_orthonormal_basis(self.random_flat_grade()))
        def _trial(b, i):
            s, t, plane, _, radians = i.motion
            map = b.scaled_rigid_body_motion(s, t, plane, 0.0, _rad(radians))
            u = plane.basis_vector(0)
            v = plane.basis_vector(1)
            signed_angle = _sign(plane.weight) * radians
            round_attitude = self._euclidean.subspace(i.q_round, 1.0, assume_orthonormal=True)
            flat_attitude = self._euclidean.subspace(i.q_flat, 1.0, assume_orthonormal=True)
            moved_round_basis = self.rotate_attitude(round_attitude, u, v, signed_angle).basis_matrix
            moved_flat_basis = self.rotate_attitude(flat_attitude, u, v, signed_angle).basis_matrix
            moved_center = s * self.rotate_in_plane(i.c, u, v, signed_angle) + t
            moved_foot = self.foot_point(moved_flat_basis, moved_center)
            err = 0.0
            for components in [b.decode_opns(b.map_subspace(map, b.opns_round(i.c, round_attitude, i.r_sq))), b.decode_ipns(b.map_subspace(map, b.ipns_round(i.c, round_attitude, i.r_sq)))]:
                err += self.flag(components.kind == CGaBladeKind.ROUND)
                err += self.relative_error(components.center, moved_center)
                err += self.scalar_error(components.squared_radius, s * s * i.r_sq)
                err += self.subspace_error(components.attitude, moved_round_basis)
            for components in [b.decode_opns(b.map_subspace(map, b.opns_flat(i.c, flat_attitude))), b.decode_ipns(b.map_subspace(map, b.ipns_flat(i.c, flat_attitude)))]:
                err += self.flag(components.kind == CGaBladeKind.FLAT)
                err += self.relative_error(components.center, moved_foot)
                err += self.subspace_error(components.attitude, moved_flat_basis)
            for components in [b.decode_opns(b.map_subspace(map, b.opns_tangent(i.c, round_attitude))), b.decode_ipns(b.map_subspace(map, b.ipns_tangent(i.c, round_attitude)))]:
                err += self.flag(components.kind == CGaBladeKind.TANGENT)
                err += self.relative_error(components.center, moved_center)
                err += self.subspace_error(components.attitude, moved_round_basis)
            return err
        self.compare('Similitude covariance (center sR(c)+t, radius² s²ρ²)', _gen, _trial)

    def compare_euclidean_motions(self):
        def _gen():
            u, v = self.random_orthonormal_pair()
            a, c = self.random_orthonormal_pair()
            isometry = np.eye(self.euclidean_dimensions)
            theta = self._random.next_double() * math.pi
            isometry[0, 0] = math.cos(theta); isometry[0, 1] = -math.sin(theta)
            isometry[1, 0] = math.sin(theta); isometry[1, 1] = math.cos(theta)
            return _ns(x=self.random_point(), t1=self.random_vector(2.0), t2=self.random_vector(2.0), u=u, v=v, radians=self._random.next_double() * math.pi * 2.0, plane=self._euclidean.subspace(_columns(a, c)), rotation=self._euclidean.random_orthonormal_matrix(self._random), scale=self._random.next_double() * 2.0 + 0.5, pivot=2.0 * self._random.next_double() - 1.0, isometry=isometry, similitude_scale=(self._random.next_double() * 2.0 + 0.5) * ((-1.0 if self._random.next_double() < 0.5 else 1.0)), from_=self.random_point(), to=self.random_point(), axis=self.random_unit_vector(), center=self.random_point(), screw_distance=4.0 * self._random.next_double() - 2.0)
        def _trial(b, i):
            x = i.x
            angle = _rad(i.radians)
            err = 0.0
            t_1 = b.translation(i.t1)
            t_2 = b.translation(i.t2)
            err += self.relative_error(self.map_point(b, t_1, x), x + i.t1)
            err += self.relative_error(self.map_point(b, b.compose(t_1, t_2), x), x + i.t1 + i.t2)
            err += self.relative_error(self.map_point(b, b.inverse(t_1), x), x - i.t1)
            err += self.relative_error(self.map_point(b, b.translation_from_points(i.from_, i.to), i.from_), i.to)
            err += self.relative_error(self.map_point(b, b.pga_translation_from_points(i.from_, i.to), i.from_), i.to)
            err += self.flag(b.reflection_count(t_1) % 2 == 0)
            err += self.relative_error(self.map_point(b, b.rotation(i.u, i.v, angle), x), self.rotate_in_plane(x, i.u, i.v, i.radians))
            p_0 = i.plane.basis_vector(0)
            p_1 = i.plane.basis_vector(1)
            signed_angle = _sign(i.plane.weight) * i.radians
            err += self.relative_error(self.map_point(b, b.rotation_in_plane(i.plane, angle), x), self.rotate_in_plane(x, p_0, p_1, signed_angle))
            err += self.relative_error(self.map_point(b, b.rotation_from_matrix(i.rotation), x), i.rotation @ x)
            pivot = i.pivot * p_0
            expected = i.scale * (pivot + self.rotate_in_plane(x - pivot, p_0, p_1, signed_angle)) + i.t1
            err += self.relative_error(self.map_point(b, b.scaled_rigid_body_motion(i.scale, i.t1, i.plane, i.pivot, angle), x), expected)
            err += self.relative_error(self.map_point(b, b.pga_rigid_body_motion(i.t1, i.plane, i.pivot, angle), x), pivot + self.rotate_in_plane(x - pivot, p_0, p_1, signed_angle) + i.t1)
            similitude = self._euclidean.similitude_from_isometry_matrix(i.isometry, i.similitude_scale)
            err += self.relative_error(self.map_point(b, b.embed_euclidean_similitude(similitude), x), i.similitude_scale * (i.isometry @ x))
            if self.euclidean_dimensions == 2:
                c_2 = _v(i.center[0], i.center[1])
                err += self.relative_error(self.map_point(b, b.rotation_2d(angle), x), self.rotate_in_plane(x, self.unit_basis_vector(0), self.unit_basis_vector(1), i.radians))
                err += self.relative_error(self.map_point(b, b.rotation_around_point_2d(c_2, angle), x), i.center + self.rotate_in_plane(x - i.center, self.unit_basis_vector(0), self.unit_basis_vector(1), i.radians))
            elif self.euclidean_dimensions == 3:
                axis = _v(i.axis[0], i.axis[1], i.axis[2])
                point = _v(i.center[0], i.center[1], i.center[2])
                e_1, e_2 = self.plane_orthogonal_to_3d(i.axis)
                rotated = self.rotate_in_plane(x, e_1, e_2, i.radians)
                err += self.relative_error(self.map_point(b, b.rotation_3d(axis, angle), x), rotated)
                around_axis = i.center + self.rotate_in_plane(x - i.center, e_1, e_2, i.radians)
                err += self.relative_error(self.map_point(b, b.rotation_around_axis_3d(point, axis, angle), x), around_axis)
                err += self.relative_error(self.map_point(b, b.screw_motion_3d(point, axis, angle, i.screw_distance), x), around_axis + i.screw_distance * i.axis)
                offset = x - i.center
                along = _dot(offset, i.axis) * i.axis
                err += self.relative_error(self.map_point(b, b.pga_line_reflection_3d(point, axis), x), i.center + 2.0 * along - offset)
            return err
        self.compare('Euclidean motions on points (T, R, sRx+t, PGA, 2D/3D)', _gen, _trial)

    def compare_conformal_maps(self):
        def _gen():
            source = self.random_point()
            sink = source + self.random_unit_vector() * (1.0 + 4.0 * self._random.next_double())
            unit_normal = self.random_unit_vector()
            x = self.random_point()
            center = self.random_point()
            while _l2((x - center)) < 1e-2 or _l2((x - sink)) < 1e-2:
                x = self.random_point()
            return _ns(x=x, center=center, r_sq=self.random_squared_radius(), scale=self._random.next_double() * 2.0 + 0.5, transversion=self.random_vector(0.2), near=self.random_vector(2.0), source=source, sink=sink, factor=2.0 * self._random.next_double() - 1.0, normal=self.random_non_zero_vector(2.0), unit_normal=unit_normal, distance=6.0 * self._random.next_double() - 3.0, glide=2.0 * self._random.next_double() * self.random_unit_orthogonal_to(unit_normal), radians=self._random.next_double() * math.pi, circle_direction=self.random_unit_orthogonal_to(unit_normal))
        def _trial(b, i):
            x = i.x
            err = 0.0
            err += self.relative_error(self.map_point(b, b.scaling(i.scale), x), i.scale * x)
            err += self.relative_error(self.map_point(b, b.scaling_about(i.center, i.scale), x), i.center + i.scale * (x - i.center))
            dilation = b.dilation(i.scale, i.center)
            err += self.relative_error(self.map_point(b, dilation, i.center), i.center)
            err += self.scalar_error(_l2((self.map_point(b, dilation, x) - i.center)), i.scale * _l2((x - i.center)))
            y = i.near
            y_sq = _dot(y, y)
            v = i.transversion
            transversion = b.transversion(v)
            err += self.relative_error(self.map_point(b, transversion, y), (y + y_sq * v) / (1.0 + 2.0 * _dot(v, y) + _dot(v, v) * y_sq))
            err += self.flag(b.reflection_count(transversion) % 2 == 0)
            offset = x - i.center
            err += self.relative_error(self.map_point(b, b.spherical_inversion(i.center, i.r_sq), x), i.center + i.r_sq / _dot(offset, offset) * offset)
            loxodromic = b.loxodromic(i.source, i.sink, i.factor)
            err += self.relative_error(self.map_point(b, loxodromic, i.source), i.source)
            err += self.relative_error(self.map_point(b, loxodromic, i.sink), i.sink)
            image = self.map_point(b, loxodromic, x)
            ratio_x = _l2((x - i.source)) / _l2((x - i.sink))
            ratio_y = _l2((image - i.source)) / _l2((image - i.sink))
            err += abs(ratio_y / ratio_x - math.exp(i.factor))
            err += self.relative_error(self.map_point(b, b.loxodromic_scale_shift(i.normal, i.distance, i.scale), x), i.scale * x + i.distance / _l2(i.normal) * i.normal)
            n = i.unit_normal
            err += self.relative_error(self.map_point(b, b.hyper_plane_reflection(n, i.distance), x), x - 2.0 * (_dot(n, x) - i.distance) * n)
            err += self.relative_error(self.map_point(b, b.origin_hyper_plane_reflection(i.normal), x), x - 2.0 * _dot(i.normal, x) / _dot(i.normal, i.normal) * i.normal)
            err += self.relative_error(self.map_point(b, b.point_reflection(i.center), x), 2.0 * i.center - x)
            err += self.relative_error(self.map_point(b, b.origin_reflection(), x), -x)
            err += self.relative_error(self.map_point(b, b.pga_glide_reflection(n, i.distance, i.glide), x), x - 2.0 * (_dot(n, x) - i.distance) * n + i.glide)
            if self.euclidean_dimensions >= 3:
                radius = math.sqrt(i.r_sq)
                circle_point = i.center + radius * i.circle_direction
                angle = _rad(i.radians)
                plane_blade = self._euclidean.vector(n).ga_undual()
                plane_distance = _dot(n, i.center)
                rotor = b.circular_rotation(i.center, radius, n, angle)
                rotor_2 = b.circular_rotation(i.center, radius, n, _rad(2.0 * i.radians))
                err += self.relative_error(self.map_point(b, rotor, circle_point), circle_point)
                err += self.relative_error(self.map_point(b, rotor, self.map_point(b, rotor, x)), self.map_point(b, rotor_2, x))
                err += self.relative_error(self.map_point(b, b.circular_rotation_from_plane(i.center, i.r_sq, plane_blade, plane_distance, angle), x), self.map_point(b, rotor, x))
                reflector = b.circle_reflection(i.center, i.r_sq, plane_blade, plane_distance)
                err += self.relative_error(self.map_point(b, reflector, circle_point), circle_point)
                err += self.relative_error(self.map_point(b, reflector, self.map_point(b, reflector, x)), x)
            return err
        self.compare('Conformal and reflection maps on points', _gen, _trial)

    def compare_plane_alignment(self):
        trial = [0]
        def _gen():
            normal_a = self.random_unit_vector()
            flip = trial[0] % 10 == 0
            trial[0] += 1
            normal_b = (-normal_a if flip else self.random_unit_vector())
            return _ns(na=normal_a, da=3.0 * self._random.next_double(), nb=normal_b, db=3.0 * self._random.next_double())
        def _trial(b, i):
            motor = b.pga_motor_to_align_planes(i.na, i.da, i.nb, i.db)
            err = self.flag(b.reflection_count(motor) % 2 == 0)
            image = b.to_canonical_vector(b.map_vector(motor, b.blade_vector(b.ipns_hyper_plane(i.na, i.da))))
            image /= _l2(_sub_vector(image, 0, self.euclidean_dimensions))
            err += self.relative_error(image, b.to_canonical_vector(b.blade_vector(b.ipns_hyper_plane(i.nb, i.db))))
            return err
        self.compare('PGA motor aligning planes (A ↦ B, oriented)', _gen, _trial)

    def compare_versor_metric_consistency(self):
        def _gen():
            u, v = self.random_orthonormal_pair()
            normal = self.random_unit_vector()
            source = self.random_point()
            count = 32
            p = [None] * (count)
            q = [None] * (count)
            for j in range(0, count):
                p[j] = self._random.get_math_net_real_vector(self.euclidean_dimensions + 2, 1.0)
                q[j] = self._random.get_math_net_real_vector(self.euclidean_dimensions + 2, 1.0)
            return _ns(u=u, v=v, radians=self._random.next_double() * math.pi * 2.0, plane=self._euclidean.subspace(_columns(u, v)), normal=normal, center=self.random_point(), source=source, sink=source + self.random_unit_vector() * (1.0 + self._random.next_double()), t=self.random_vector(2.0), w=self.random_vector(0.2), scale=self._random.next_double() * 2.0 + 0.5, r_sq=self.random_squared_radius(), factor=2.0 * self._random.next_double() - 1.0, rotation=self._euclidean.random_orthonormal_matrix(self._random), glide=2.0 * self.random_unit_orthogonal_to(normal), normal_b=self.random_unit_vector(), p=p, q=q)
        def _trial(b, i):
            angle = _rad(i.radians)
            versors = self.versor_zoo(b, i.u, i.v, angle, i.plane, i.normal, i.center, i.source, i.sink, i.t, i.w, i.scale, i.r_sq, i.factor, i.rotation, i.glide, i.normal_b)
            err = 0.0
            j = 0
            for versor in versors:
                pc = i.p[j]
                qc = i.q[j]
                j = (j + 1) % len(i.p)
                p = b.from_canonical_vector(pc)
                q = b.from_canonical_vector(qc)
                vp = b.map_vector(versor, p)
                vq = b.map_vector(versor, q)
                s = b.scaling_factor(versor)
                v_norm_sq = max(1.0, math.pow(_fro(b.canonical_similarity_matrix(versor)), 2))
                err += abs(b.inner_product(vp, vq) - s * s * b.inner_product(p, q)) / (v_norm_sq * max(1.0, _l2(pc) * _l2(qc)))
                err += _l2(b.to_canonical_vector(b.map_vector(b.inverse(versor), vp) - p)) / (v_norm_sq * max(1.0, _l2(pc)))
            return err
        self.compare('Versor metric consistency (⟨Va,Vb⟩ = s²⟨a,b⟩, V⁻¹V = 1)', _gen, _trial)

    def versor_zoo(self, b, u, v, angle, plane, normal, center, source, sink, t, w, scale, r_sq, factor, rotation, glide, normal_b):
        versors = [b.translation(t), b.translation_from_points(source, sink), b.transversion(w), b.scaling(scale), b.scaling_about(center, scale), b.dilation(scale, center), b.rotation(u, v, angle), b.rotation_in_plane(plane, angle), b.rotation_from_matrix(rotation), b.hyper_plane_reflection(normal, 1.5), b.origin_hyper_plane_reflection(normal), b.point_reflection(center), b.origin_reflection(), b.spherical_inversion(center, r_sq), b.loxodromic(source, sink, factor), b.loxodromic_scale_shift(normal, factor, scale), b.scaled_rigid_body_motion(scale, t, plane, 0.5, angle), b.musical_isomorphism(), b.pga_glide_reflection(normal, 1.0, glide), b.pga_motor_to_align_planes(normal, 1.0, normal_b, 2.0), b.pga_translation_from_points(source, sink), b.pga_rigid_body_motion(t, plane, 0.5, angle)]
        if self.euclidean_dimensions >= 3:
            plane_blade = self._euclidean.vector(normal).ga_undual()
            versors.append(b.circular_rotation(center, math.sqrt(r_sq), normal, angle))
            versors.append(b.circular_rotation_from_plane(center, r_sq, plane_blade, _dot(normal, center), angle))
            versors.append(b.circle_reflection(center, r_sq, plane_blade, _dot(normal, center)))
        if self.euclidean_dimensions == 2:
            versors.append(b.rotation_2d(angle))
            versors.append(b.rotation_around_point_2d(_v(center[0], center[1]), angle))
        if self.euclidean_dimensions == 3:
            point = _v(center[0], center[1], center[2])
            axis = _v(normal[0], normal[1], normal[2])
            versors.append(b.rotation_3d(axis, angle))
            versors.append(b.rotation_around_axis_3d(point, axis, angle))
            versors.append(b.screw_motion_3d(point, axis, angle, 1.5))
            versors.append(b.pga_line_reflection_3d(point, axis))
        return versors

    def compare_far_from_origin_stress(self):
        def _gen():
            return _ns(c=self.random_unit_vector() * self.log_uniform(1.0, 6.0), r_sq=self.random_squared_radius(), round=self.random_attitude(self.random_round_grade()), flat=self.random_attitude(self.random_flat_grade()), t=self.random_unit_vector() * self.log_uniform(1.0, 6.0))
        def _trial(b, i):
            c_norm = _l2(i.c)
            radius_scale = max(1.0, c_norm * c_norm)
            err = 0.0
            for is_ipns in [ False, True ]:
                round = (b.ipns_round(i.c, i.round, i.r_sq) if is_ipns else b.opns_round(i.c, i.round, i.r_sq))
                # B18: skip the kind check when the round is real (r_sq > 0): its Gram
                # eigenvalue is r_sq against a |c|^2-scale blade, so the null-rank test
                # misclassifies far-from-origin rounds as TANGENT and every trial scored 2.0.
                if i.r_sq > 0.0 and b.get_blade_kind(round) not in (CGaBladeKind.ROUND, CGaBladeKind.TANGENT):
                    err += 1.0
                    continue
                if i.r_sq <= 0.0 and b.get_blade_kind(round) != CGaBladeKind.ROUND:
                    err += 1.0
                    continue
                components = (b.decode_ipns(round) if is_ipns else b.decode_opns(round))
                err += _l2((components.center - i.c)) / c_norm
                err += abs(components.squared_radius - i.r_sq) / radius_scale
                err += self.attitude_error(components.attitude, i.round)
                flat = (b.ipns_flat(i.c, i.flat) if is_ipns else b.opns_flat(i.c, i.flat))
                if b.get_blade_kind(flat) != CGaBladeKind.FLAT:
                    err += 1.0
                    continue
                flat_components = (b.decode_ipns(flat) if is_ipns else b.decode_opns(flat))
                foot = i.c - i.flat.project_vector(i.c)
                err += _l2((flat_components.center - foot)) / c_norm
                err += self.attitude_error(flat_components.attitude, i.flat)
            image = self.map_point(b, b.translation(i.t), i.c)
            err += _l2((image - (i.c + i.t))) / max(c_norm, _l2(i.t))
            return err
        self.compare('Stress: far from origin (|c| = 10^[1, 6])', _gen, _trial)

    def compare_small_radius_stress(self):
        def _gen():
            return _ns(c=self.random_point(), r_sq=self.log_uniform(-10.0, 0.0), round=self.random_attitude(self.random_round_grade()), x=self.random_point(), offset=self.random_unit_vector() * self.log_uniform(-8.0, 0.0))
        def _trial(b, i):
            err = 0.0
            for is_ipns in [ False, True ]:
                round = (b.ipns_round(i.c, i.round, i.r_sq) if is_ipns else b.opns_round(i.c, i.round, i.r_sq))
                if b.get_blade_kind(round) != CGaBladeKind.ROUND:
                    err += 1.0
                    continue
                components = (b.decode_ipns(round) if is_ipns else b.decode_opns(round))
                err += self.strict_relative_error(components.squared_radius, i.r_sq)
                err += self.relative_error(components.center, i.c)
            y = i.x + i.offset
            p = b.blade_vector(b.point(i.x))
            q = b.blade_vector(b.point(y))
            d_sq = _dot(i.offset, i.offset)
            err += self.strict_relative_error(-2.0 * b.inner_product(p, q), d_sq)
            return err
        self.compare('Stress: small radii and nearby points (strict relative)', _gen, _trial)

    def run_cross_implementation_agreement(self):
        blade_stats = DataStatistics(self.trials)
        kind_stats = DataStatistics(self.trials)
        component_stats = DataStatistics(self.trials)
        versor_stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            center = self.random_point()
            r_sq = self.random_squared_radius()
            flat = self.random_attitude(self.random_flat_grade())
            round = self.random_attitude(self.random_round_grade())
            normal = self.random_non_zero_vector(2.0)
            distance = 6.0 * self._random.next_double() - 3.0
            constructors = [(lambda b: b.opns_direction(flat), False), (lambda b: b.ipns_direction(flat), True), (lambda b: b.opns_flat(center, flat), False), (lambda b: b.ipns_flat(center, flat), True), (lambda b: b.opns_tangent(center, round), False), (lambda b: b.ipns_tangent(center, round), True), (lambda b: b.opns_round(center, round, r_sq), False), (lambda b: b.ipns_round(center, round, r_sq), True), (lambda b: b.opns_round(center, round, -r_sq), False), (lambda b: b.ipns_round(center, round, -r_sq), True), (lambda b: b.ipns_hyper_sphere(center, r_sq), True), (lambda b: b.ipns_hyper_plane(normal, distance), True)]
            blade_err = kind_err = component_err = 0.0
            for build, is_ipns in constructors:
                try:
                    canonical_blade = build(self._canonical)
                    witt_blade = build(self._witt)
                except Exception:
                    blade_err += self.FAILURE_SCORE
                    continue
                blade_err += self.blade_error(self._witt.to_canonical_blade(witt_blade), self._canonical.to_canonical_blade(canonical_blade))
                kind = self._canonical.get_blade_kind(canonical_blade)
                if self._witt.get_blade_kind(witt_blade) != kind:
                    kind_err += 1.0
                    continue
                try:
                    c = (self._canonical.decode_ipns(canonical_blade) if is_ipns else self._canonical.decode_opns(canonical_blade))
                    w = (self._witt.decode_ipns(witt_blade) if is_ipns else self._witt.decode_opns(witt_blade))
                    component_err += self.flag(c.kind == w.kind)
                    component_err += self.attitude_error(w.attitude, c.attitude)
                    component_err += self.scalar_error(w.squared_radius, c.squared_radius)
                    if c.kind != CGaBladeKind.DIRECTION:
                        component_err += self.relative_error(w.center, c.center)
                except Exception:
                    component_err += self.FAILURE_SCORE
            blade_stats.add(blade_err)
            kind_stats.add(kind_err)
            component_stats.add(component_err)
            u, v = self.random_orthonormal_pair()
            angle = _rad(self._random.next_double() * math.pi * 2.0)
            plane = self._euclidean.subspace(_columns(u, v))
            unit_normal = self.random_unit_vector()
            source = self.random_point()
            sink = source + self.random_unit_vector() * (1.0 + self._random.next_double())
            t = self.random_vector(2.0)
            w_0 = self.random_vector(0.2)
            scale = self._random.next_double() * 2.0 + 0.5
            factor = 2.0 * self._random.next_double() - 1.0
            rotation = self._euclidean.random_orthonormal_matrix(self._random)
            glide = 2.0 * self.random_unit_orthogonal_to(unit_normal)
            normal_b = self.random_unit_vector()
            versor_err = None
            try:
                canonical_versors = self.versor_zoo(self._canonical, u, v, angle, plane, unit_normal, center, source, sink, t, w_0, scale, r_sq, factor, rotation, glide, normal_b)
                witt_versors = self.versor_zoo(self._witt, u, v, angle, plane, unit_normal, center, source, sink, t, w_0, scale, r_sq, factor, rotation, glide, normal_b)
                versor_err = 0.0
                for j in range(0, len(canonical_versors)):
                    mc = self._canonical.canonical_similarity_matrix(canonical_versors[j])
                    mw = self._witt.canonical_similarity_matrix(witt_versors[j])
                    versor_err += _fro((mw - mc)) / max(1.0, math.pow(_fro(mc), 2))
            except Exception:
                versor_err = self.FAILURE_SCORE
            versor_stats.add(versor_err)
        self._print()
        self._print(f"Cross-implementation agreement (Witt → canonical coordinates, dim {self.euclidean_dimensions}, {self.trials} trials):")
        self.print_agreement('Same blade multivector (12 constructors)', blade_stats)
        self.print_agreement('Same classification (mismatches)', kind_stats)
        self.print_agreement('Same decoded components', component_stats)
        self.print_agreement('Same versor matrix (all constructors, /‖V‖²)', versor_stats)

    def print_agreement(self, name, stats):
        self.agreement[name] = stats
        max = stats.get_max()
        status = ('OK' if max <= self.display_tolerance else 'DIFFERS')
        self._print(f"  {name:<48} median {self.format_error(stats.get_median()):>9}   max {self.format_error(max):>9}   {status}")

    def blade_error(self, actual, expected):
        k = expected.subspace_dimensions
        if actual.subspace_dimensions != k:
            return 1.0
        scale = max(1.0, abs(expected.weight))
        if k == 0:
            return abs(actual.weight - expected.weight) / scale
        qa = actual.basis_matrix
        qe = expected.basis_matrix
        cross = (qa.T @ qe)
        oriented_weight = actual.weight * _sign(_det(cross))
        return _fro((qe - qa @ cross)) + abs(oriented_weight - expected.weight) / scale

    def plane_orthogonal_to_3d(self, axis):
        helper = (np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0]))
        e_1 = helper - _dot(helper, axis) * axis
        e_1 /= _l2(e_1)
        e_2 = np.array([ axis[1] * e_1[2] - axis[2] * e_1[1], axis[2] * e_1[0] - axis[0] * e_1[2], axis[0] * e_1[1] - axis[1] * e_1[0] ])
        return (e_1, e_2)
