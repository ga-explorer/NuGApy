"""Python port of WittCGaAccuracyEvaluator.cs: accuracy benchmarks for the Witt-basis CGA geometric space, including agreement with the canonical layout."""

from __future__ import annotations

import math

import numpy as np

from ..geometry import CGaBladeKind, CGaBladeEncoding, CanonicalCGaGeometricSpace, WittCGaGeometricSpace, DualQuaternion
from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from ..tolerances import NumericalLinearAlgebraTolerances
from .cga_common import (
    DEFAULT_TOLERANCE, CgaRandom, PolarAngle, apply_conformal_transversion as _apply_conformal_transversion,
    apply_hyper_plane_reflection as _apply_hyper_plane_reflection, apply_linear_map as _apply_linear_map,
    apply_point_reflection as _apply_point_reflection, apply_translation as _apply_translation,
    apply_uniform_scaling as _apply_uniform_scaling, check, check_approx, check_be_one_of, check_equal, clamp as _clamp,
    columns as _columns, dense as _dense, vdense as _vdense, mdense as _mdense, det as _det, dot as _dot, fro as _fro, is_blank as _is_blank,
    is_near_equal as _near_eq, is_near_zero as _near0, l2 as _l2, linf as _linf, quaternion, rad as _rad,
    sign as _sign, sincos as _sincos, vec_of as _v, sub_vector as _sub_vector, trim_end as _trim_end,
    quat as _quat, normalized as _normalized,
)
from .statistics import DataStatistics
from .statistics import BenchmarkResult


SPACE_NAME = "Witt CGa {n}+2"


class WittCGaAccuracyEvaluator:
    FAILURE_SCORE = 10.0
    KIND_DIRECTION = CGaBladeKind.DIRECTION
    KIND_FLAT = CGaBladeKind.FLAT
    KIND_TANGENT = CGaBladeKind.TANGENT
    KIND_ROUND = CGaBladeKind.ROUND
    eo_index = 0
    euclidean_offset = 2

    def __init__(self, euclidean_dimensions: int, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        self.euclidean_dimensions = int(euclidean_dimensions)
        self.trials = int(trials)
        self.verbose = verbose
        self._random = CgaRandom(seed + euclidean_dimensions)
        self.space = WittCGaGeometricSpace.create(self.euclidean_dimensions)
        self.canonical_space = CanonicalCGaGeometricSpace.create(self.euclidean_dimensions)
        self.space_name = SPACE_NAME.format(n=self.euclidean_dimensions)
        self.display_tolerance = 1e-7
        self.results: list[BenchmarkResult] = []

    @classmethod
    def run_full_benchmarks(cls, trials: int = 1000, seed: int = 42, min_dimensions: int = 2, max_dimensions: int = 12,
                            verbose: bool = False) -> list["WittCGaAccuracyEvaluator"]:
        evaluators = []
        for n in range(max(2, min_dimensions), max_dimensions + 1):
            e = cls(n, trials, seed, verbose)
            e.run_full_benchmark()
            evaluators.append(e)
        return evaluators

    def _print(self, *args) -> None:
        if self.verbose:
            print(*args)

    def print_results(self, test_name: str, stats: DataStatistics) -> BenchmarkResult:
        """Records the result; prints it (verbose only) when the maximum error exceeds the display tolerance."""
        result = BenchmarkResult(self.euclidean_dimensions, test_name, stats, self.display_tolerance, self.space_name)
        self.results.append(result)
        if self.verbose and not result.passed:
            print(result.format())
        return result

    def failures(self) -> list[BenchmarkResult]:
        return [r for r in self.results if not r.passed]

    def run_full_benchmark(self):
        self._print(f"--- Accuracy Benchmark: Witt CGa [{self.space_name}] (Euclidean dim={self.euclidean_dimensions}) over {self.trials} trials, geometric tolerance {self.space.tolerances.geometric:.3E} ---")
        self.run_ipns_points_render_benchmark()
        self.run_cga_basis_vectors_benchmark()
        self.run_cga_point_construction_benchmark()
        self.run_cga_point_null_condition_benchmark()
        self.run_ipns_hyper_plane_construction_benchmark()
        self.run_opns_hyper_plane_construction_benchmark()
        self.run_hyper_plane_round_trip_benchmark()
        self.run_blade_classification_benchmark()
        self.run_direction_classification_benchmark()
        self.run_flat_classification_benchmark()
        self.run_tangent_classification_benchmark()
        self.run_attitude_extraction_benchmark()
        self.run_weight_extraction_benchmark()
        self.run_center_extraction_benchmark()
        self.run_radius_extraction_benchmark()
        self.run_translation_versor_benchmark()
        self.run_rotation_versor_benchmark()
        self.run_dilation_versor_benchmark()
        self.run_versor_composition_benchmark()
        self.run_versor_inverse_benchmark()
        self.run_bivector_similitude_benchmark()
        self.run_musical_isomorphism_benchmark()
        self.run_point_translation_benchmark()
        self.run_embed_euclidean_similitude_benchmark()
        self.run_translation_from_points_benchmark()
        self.run_sphere_dilation_benchmark()
        self.run_dilation_about_arbitrary_center_benchmark()
        self.run_plane_reflection_benchmark()
        self.run_point_reflection_benchmark()
        self.run_point_inversion_benchmark()
        self.run_origin_reflection_benchmark()
        self.run_circular_rotation_benchmark()
        self.run_scaled_rigid_body_motion_benchmark()
        self.run_circle_reflection_benchmark()
        self.run_rotation_around_point_2d_benchmark()
        self.run_rotation_around_axis_3d_benchmark()
        self.run_rotation_from_quaternion_benchmark()
        self.run_motor_from_dual_quaternion_benchmark()
        self.run_screw_motion_benchmark()
        self.run_loxodromic_transformation_benchmark()
        self.run_transversion_benchmark()
        self.run_projection_on_plane_benchmark()
        self.run_rejection_from_plane_benchmark()
        self.run_point_plane_distance_benchmark()
        self.run_contraction_consistency_benchmark()
        self.run_circle_construction_benchmark()
        self.run_point_pair_construction_benchmark()
        self.run_line_construction_benchmark()
        self.run_pga_translation_benchmark()
        self.run_pga_rotation_benchmark()
        self.run_pga_plane_reflection_benchmark()
        self.run_pga_point_reflection_benchmark()
        self.run_pga_line_reflection_benchmark()
        self.run_pga_glide_reflection_benchmark()
        self.run_pga_motor_to_align_planes_benchmark()
        self.run_pga_screw_motion_benchmark()
        self.run_pga_rotation_around_axis_3d_benchmark()
        self.run_pga_motor_from_dual_quaternion_benchmark()
        self.run_decoder_kind_consistency_benchmark()
        self.run_decode_encode_symmetry_benchmark()
        self.run_hyper_sphere_vs_round_decoder_benchmark()
        self.run_encode_decode_round_trip_benchmark()
        self.run_representation_classification_benchmark()
        self.run_duality_consistency_benchmark()
        self.run_scale_invariance_benchmark()
        self.run_weight_and_normalization_benchmark()
        self.run_blade_conversion_benchmark()
        self.run_construction_from_points_benchmark()
        self.run_containment_and_distance_benchmark()
        self.run_rigid_motion_covariance_benchmark()
        self.run_similitude_covariance_benchmark()
        self.run_blade_components_reencode_benchmark()
        self.run_point_pair_and_supporting_points_benchmark()
        self.run_versor_metric_consistency_benchmark()
        self.run_additional_versor_maps_benchmark()
        self.run_witt_canonical_agreement_benchmark()

    def flag(self, condition):
        return (0.0 if condition else 1.0)

    def guard(self, trial):
        try:
            return trial()
        except Exception:  # noqa: BLE001 - C# Guard: any exception scores FAILURE_SCORE
            return self.FAILURE_SCORE

    def coordinates(self, p):
        return np.array([p[0], p[1], p[2]])

    def random_vector(self, scale=1.0):
        return self._random.get_math_net_real_vector(self.euclidean_dimensions, scale)

    def random_point(self):
        return self._random.get_math_net_real_vector(self.euclidean_dimensions, 5.0)

    def random_unit_vector(self):
        v = self.random_vector(1.0)
        return v / _l2(v)

    def random_unit_vector_k(self, k):
        while True:
            y = self._random.get_math_net_real_vector(k, 1.0)
            norm = _l2(y)
            if norm > 1e-3:
                return y / norm

    def random_non_zero_vector(self, scale=1.0):
        vec = None
        while True:
            vec = self.random_vector(scale)
            if not (_l2(vec) < 1e-6):
                break
        return vec

    def random_squared_radius(self):
        return self._random.next_double() * 10.0 + 0.1

    def to_euclidean(self, conformal):
        return _sub_vector(conformal, self.euclidean_offset, len(conformal) - self.euclidean_offset) / conformal[self.eo_index]

    def map_point(self, versor, x):
        return self.to_euclidean(versor.map_vector(self.space.point(x).to_vector()))

    def relative_error(self, actual, expected):
        return _l2((actual - expected)) / max(1.0, _l2(expected))

    def rotate_in_plane(self, x, u, v, angle):
        xu = _dot(x, u)
        xv = _dot(x, v)
        s, c = _sincos(angle)
        return x + ((c - 1.0) * xu - s * xv) * u + (s * xu + (c - 1.0) * xv) * v

    def random_unit_orthogonal_to(self, n):
        t = None
        while True:
            t = self.random_vector()
            t -= _dot(t, n) * n
            if not (_l2(t) < 1e-3):
                break
        return t / _l2(t)

    def random_orthonormal_pair(self):
        u = self.random_unit_vector()
        return (u, self.random_unit_orthogonal_to(u))

    def unit_basis_vector(self, index):
        e = _vdense(self.euclidean_dimensions)
        e[index] = 1.0
        return e

    def run_ipns_points_render_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                pair = self.space.point(self.random_vector()).ga_op(self.space.point(self.random_vector()))
                return self.flag(not _is_blank(pair.to_ga_text())) + self.flag(not _is_blank(pair.to_ga_latex())) + self.flag(not _is_blank(pair.to_ga_text(self.witt_basis_subscripts(latex=False)))) + self.flag(not _is_blank(pair.to_ga_latex(self.witt_basis_subscripts(latex=True))))
            stats.add(self.guard(_trial))
        self.print_results('OPNS point pair rendering (empty output counts 1 per format)', stats)

    def run_cga_basis_vectors_benchmark(self):
        stats = DataStatistics(1)
        def _trial():
            eo = self.space.eo()
            ei = self.space.ei()
            metric = self.space.minkowski_space_base
            err = abs(metric.inner_product(eo.to_vector(), eo.to_vector()))
            err += abs(metric.inner_product(ei.to_vector(), ei.to_vector()))
            err += abs(metric.inner_product(eo.to_vector(), ei.to_vector()) + 1.0)
            return err
        stats.add(self.guard(_trial))
        self.print_results('e_o, e_∞ null and e_o · e_∞ = -1', stats)

    def run_cga_point_construction_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                p = self.random_point()
                cga_point = self.space.point(p)
                err = self.flag(cga_point.subspace_dimensions == 1)
                extracted = self.space.get_cga_euclidean_part(cga_point).to_vector()
                for i in range(0, self.euclidean_dimensions):
                    err += abs(extracted[i] - p[i])
                return err
            stats.add(self.guard(_trial))
        self.print_results('CGa point construction (grade 1, Euclidean part)', stats)

    def run_cga_point_null_condition_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                point_vector = self.space.point(self.random_point()).to_vector()
                return abs(self.space.minkowski_space_base.inner_product(point_vector, point_vector))
            stats.add(self.guard(_trial))
        self.print_results('CGa point null condition p · p = 0', stats)

    def run_ipns_hyper_plane_construction_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal = self._random.get_math_net_real_vector(self.euclidean_dimensions, 1.0)
                distance = self._random.next_double() * 5.0
                plane = self.space.hyper_plane_reflection(normal, distance)
                plane_blade = self.space.minkowski_space_base.vector(np.array(plane.reflection_vectors_matrix[:, 0], dtype=float))
                components = self.space.decode_ipns_hyper_plane(plane_blade)
                return self.flag(components.kind == CGaBladeKind.FLAT) + abs(components.squared_radius)
            stats.add(self.guard(_trial))
        self.print_results('IPNS hyperplane construction (Flat, zero radius)', stats)

    def run_opns_hyper_plane_construction_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal = self.random_unit_vector()
                distance = self._random.next_double() * 5.0
                opns_plane = self.space.ipns_hyper_plane(normal, distance).ga_undual()
                components = self.space.decode_opns_hyper_plane(opns_plane)
                err = self.flag(components.kind == CGaBladeKind.FLAT)
                err += self.relative_error(components.center, normal * distance)
                decoded_normal = components.get_vga_normal().to_vector()
                err += _l2((decoded_normal - _dot(decoded_normal, normal) * normal)) / _l2(decoded_normal)
                return err
            stats.add(self.guard(_trial))
        self.print_results('OPNS hyperplane (Flat, foot point, normal)', stats)

    def run_hyper_plane_round_trip_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal = self.random_non_zero_vector()
                distance = self._random.next_double() * 5.0
                ipns_blade = self.space.ipns_hyper_plane(normal, distance)
                opns_blade = ipns_blade.ga_undual()
                ipns_components = self.space.decode_ipns_hyper_plane(ipns_blade)
                opns_components = self.space.decode_opns_hyper_plane(opns_blade)
                return self.flag(ipns_components.kind == opns_components.kind) + abs(ipns_components.get_weight() - opns_components.get_weight()) + self.relative_error(opns_components.center, ipns_components.center) + self.flag(ipns_components.is_same_as(opns_components, self.space.tolerances.geometric))
            stats.add(self.guard(_trial))
        self.print_results('IPNS / OPNS hyperplane round trip (kind, weight, center, attitude)', stats)

    def run_blade_classification_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                sphere = self.space.ipns_hyper_sphere(center, self.random_squared_radius())
                err = self.flag(self.space.is_round(sphere))
                err += self.flag(not self.space.is_flat(sphere))
                err += self.flag(not self.space.is_tangent(sphere))
                err += self.flag(not self.space.is_direction(sphere))
                point = self.space.ipns_hyper_sphere(center, 0.0)
                err += self.flag(self.space.get_ipns_blade_kind(point) == CGaBladeKind.TANGENT)
                err += self.flag(self.space.is_round(sphere.times(1e-9)))
                err += self.flag(self.space.is_round(sphere.times(1e9)))
                err += self.flag(self.space.is_tangent(point.times(1e-9)))
                err += self.flag(self.space.is_tangent(point.times(1e9)))
                dir_blade = self.space.ei().ga_op(self.space.euclidean_pseudoscalar())
                err += self.flag(self.space.is_direction(dir_blade))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Blade classification (sphere, point, direction, weight invariance)', stats)

    def run_direction_classification_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                euclidean_dir = EuclideanQuadraticSpace.euclidean(self.euclidean_dimensions).vector(self.random_vector(1.0))
                cga_dir = self.space.euclidean_subspace(euclidean_dir)
                direction = cga_dir.ga_op(self.space.ei())
                err = self.flag(self.space.is_direction(direction))
                err += self.flag(not self.space.is_flat(direction))
                err += self.flag(not self.space.is_round(direction))
                err += self.flag(not self.space.is_tangent(direction))
                inf_wedge_dir = self.space.ei().ga_op(direction)
                err += abs(inf_wedge_dir.magnitude_squared())
                err += self.flag(direction.contains(self.space.ei()))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Direction classification (E ∧ e_∞)', stats)

    def run_flat_classification_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal = self._random.get_math_net_real_vector(self.euclidean_dimensions, 1.0)
                distance = self._random.next_double() * 5.0
                plane = self.space.hyper_plane_reflection(normal, distance)
                plane_blade = self.space.minkowski_space_base.vector(np.array(plane.reflection_vectors_matrix[:, 0], dtype=float))
                err = self.flag(self.space.is_flat(plane_blade))
                err += self.flag(not self.space.is_direction(plane_blade))
                err += self.flag(not self.space.is_round(plane_blade))
                err += self.flag(not self.space.is_tangent(plane_blade))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Flat classification (hyperplane)', stats)

    def run_tangent_classification_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                k = 1 + self._random.next(self.euclidean_dimensions)
                attitude = self.space.euclidean_space_base.subspace(_mdense(self.euclidean_dimensions, k, lambda *_: 2.0 * self._random.next_double() - 1.0))
                opns_tangent = self.space.opns_tangent(center, attitude)
                err = self.flag(self.space.get_opns_blade_kind(opns_tangent) == CGaBladeKind.TANGENT)
                err += self.relative_error(self.space.decode_opns_tangent_center(opns_tangent), center)
                ipns_tangent = self.space.ipns_tangent(center, attitude)
                err += self.flag(self.space.get_ipns_blade_kind(ipns_tangent) == CGaBladeKind.TANGENT)
                opns_round = self.space.opns_round(center, attitude, self.random_squared_radius())
                err += self.flag(self.space.get_opns_blade_kind(opns_round) == CGaBladeKind.ROUND)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Tangent classification (exact tangents vs rounds)', stats)

    def run_attitude_extraction_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                sphere = self.space.ipns_hyper_sphere(self.random_point(), self.random_squared_radius())
                attitude = self.space.decode_ipns_hyper_sphere_vga_attitude(sphere)
                return self.flag(attitude.subspace_dimensions == self.euclidean_dimensions)
            stats.add(self.guard(_trial))
        self.print_results('Sphere attitude spans Euclidean space', stats)

    def run_weight_extraction_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                weight = self._random.next_double() * 2.0 + 0.5
                sphere = self.space.ipns_hyper_sphere(self.random_point(), self.random_squared_radius(), weight)
                decoded_weight = self.space.decode_ipns_hyper_sphere_weight(sphere)
                return abs(decoded_weight - weight)
            stats.add(self.guard(_trial))
        self.print_results('Sphere weight extraction', stats)

    def run_center_extraction_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                sphere = self.space.ipns_hyper_sphere(center, self.random_squared_radius())
                extracted_center = self.space.decode_ipns_hyper_sphere_center(sphere)
                err = 0.0
                for i in range(0, self.euclidean_dimensions):
                    err += abs(extracted_center[i] - center[i])
                return err
            stats.add(self.guard(_trial))
        self.print_results('Sphere center extraction', stats)

    def run_radius_extraction_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                r_sq = self.random_squared_radius()
                real_sphere = self.space.ipns_hyper_sphere(center, r_sq)
                err = abs(self.space.decode_ipns_hyper_sphere_squared_radius(real_sphere) - r_sq)
                imag_r_sq = -self.random_squared_radius()
                imag_sphere = self.space.ipns_hyper_sphere(center, imag_r_sq)
                err += abs(self.space.decode_ipns_hyper_sphere_squared_radius(imag_sphere) - imag_r_sq)
                point_sphere = self.space.ipns_hyper_sphere(center, 0.0)
                err += abs(self.space.decode_ipns_hyper_sphere_squared_radius(point_sphere))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Sphere squared radius extraction (real, imaginary, point)', stats)

    def run_translation_versor_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                translator = self.space.translation(self._random.get_math_net_real_vector(self.euclidean_dimensions, 3.0))
                err = self.flag(translator.count % 2 == 0)
                err += abs(translator.scaling_factor - 1.0)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Translation versor (even, unit scale)', stats)

    def run_rotation_versor_benchmark(self):
        if self.euclidean_dimensions < 2:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                radians = self._random.next_double() * math.pi * 2
                angle = _rad(radians)
                x = self.random_point()
                u, v = self.random_orthonormal_pair()
                rotor = self.space.euclidean_rotation_from_plane_angle(u, v, angle)
                err = self.flag(rotor.count % 2 == 0) + abs(rotor.scaling_factor - 1.0)
                err += self.relative_error(self.map_point(rotor, x), self.rotate_in_plane(x, u, v, radians))
                e_1 = self.unit_basis_vector(0)
                e_2 = self.unit_basis_vector(1)
                if self.euclidean_dimensions == 2:
                    rotor_2 = self.space.euclidean_rotation_2d(angle)
                    err += self.flag(rotor_2.count % 2 == 0)
                    err += self.relative_error(self.map_point(rotor_2, x), self.rotate_in_plane(x, e_1, e_2, radians))
                if self.euclidean_dimensions == 3:
                    rotor_3 = self.space.euclidean_rotation_3d(_v(0, 0, 1), angle)
                    err += self.flag(rotor_3.count % 2 == 0)
                    err += self.relative_error(self.map_point(rotor_3, x), self.rotate_in_plane(x, e_1, e_2, radians))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Rotation versor (even, unit scale, rotates u → v)', stats)

    def run_dilation_versor_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                scale = self._random.next_double() * 3.0 + 0.5
                dilator = self.space.scaling(scale)
                err = self.flag(dilator.count % 2 == 0)
                # B21: redraw until the point is far enough from the origin; never
                # silently skip the distance check.
                for _attempt in range(100):
                    point = self.random_point()
                    if _l2(point) > 1e-6:
                        break
                else:
                    point = _v(1.0, 1.0, 1.0) if self.euclidean_dimensions == 3 else None
                    if point is None:
                        return 1.0
                original_dist = _l2(point)
                cga_point = self.space.point(point)
                mapped = np.array(cga_point.to_vector(), dtype=float)
                mapped[:] = dilator.map_vector(cga_point.to_vector())
                conformal_dim = self.space.minkowski_space_base.dimensions
                eo_coeff = mapped[self.eo_index]                   # B21
                if abs(eo_coeff) <= self.space.tolerances.zero:
                    return 1.0                               # B21: no silent pass
                mapped_euclidean = _sub_vector(mapped, self.euclidean_offset, self.euclidean_dimensions) / eo_coeff
                err += abs(_l2(mapped_euclidean) - original_dist * scale)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Dilation versor (even; distances scale from origin)', stats)

    def run_versor_composition_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                t_1 = self.random_vector(2.0)
                t_2 = self.random_vector(2.0)
                composed = self.space.translation(t_1).compose(self.space.translation(t_2))
                x = self.random_point()
                return self.flag(composed.count % 2 == 0) + self.relative_error(self.map_point(composed, x), x + t_1 + t_2)
            stats.add(self.guard(_trial))
        self.print_results('Versor composition (T(t₁)∘T(t₂) = T(t₁ + t₂))', stats)

    def run_versor_inverse_benchmark(self):
        if self.euclidean_dimensions < 2:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                u, v = self.random_orthonormal_pair()
                angle = _rad(self._random.next_double() * math.pi * 2)
                versor = self.space.translation(self.random_vector(2.0)) .compose(self.space.euclidean_rotation_from_plane_angle(u, v, angle))
                identity = versor.compose(versor.get_inverse())
                x = self.random_point()
                return abs(identity.scaling_factor - 1.0) + self.relative_error(self.map_point(identity, x), x)
            stats.add(self.guard(_trial))
        self.print_results('Versor inverse (V·V⁻¹ = identity on points)', stats)

    def run_bivector_similitude_benchmark(self):
        if self.euclidean_dimensions < 2:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                conformal_dim = self.space.minkowski_space_base.dimensions
                bivector_basis = _mdense(conformal_dim, 2)
                bivector_basis[self.euclidean_offset, 0] = 1.0
                bivector_basis[self.euclidean_offset + 1, 1] = 1.0
                radians = self._random.next_double() * math.pi
                bivector = self.space.minkowski_space_base.subspace(bivector_basis, radians, assume_orthonormal=True)
                similitude = self.space.minkowski_space_base.similitude_from_bivector(bivector)
                err = abs(similitude.scaling_factor - 1.0)
                err += self.flag(similitude.count % 2 == 0)
                x = self.random_point()
                image = self.map_point(similitude, x)
                e_1 = self.unit_basis_vector(0)
                e_2 = self.unit_basis_vector(1)
                err += min(self.relative_error(image, self.rotate_in_plane(x, e_1, e_2, radians)), self.relative_error(image, self.rotate_in_plane(x, e_1, e_2, -radians)))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Bivector similitude (even, scale 1, rotation by θ in e₁e₂)', stats)

    def run_musical_isomorphism_benchmark(self):
        stats = DataStatistics(1)
        def _trial():
            musical_iso = self.space.musical_isomorphism()
            ei = self.space.ei()
            eo = self.space.eo()
            conformal_dim = self.space.minkowski_space_base.dimensions
            mapped_ei = np.array(ei.to_vector(), dtype=float)
            mapped_ei[:] = musical_iso.map_vector(ei.to_vector())
            expected_ei_map = (eo.to_vector() * -1.0)
            mapped_eo = np.array(eo.to_vector(), dtype=float)
            mapped_eo[:] = musical_iso.map_vector(eo.to_vector())
            expected_eo_map = (ei.to_vector() * -1.0)
            err = 0.0
            for i in range(0, conformal_dim):
                err += abs(mapped_ei[i] - expected_ei_map[i])
                err += abs(mapped_eo[i] - expected_eo_map[i])
            return err
        stats.add(self.guard(_trial))
        self.print_results('Musical isomorphism e_∞ ↦ -e_o, e_o ↦ -e_∞', stats)

    def run_point_translation_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                p = self._random.get_math_net_real_vector(self.euclidean_dimensions, 1.0) * self._random.get_float_64(-10, 10)
                t = self._random.get_math_net_real_vector(self.euclidean_dimensions, 1.0) * self._random.get_float_64(-10, 10)
                q = p + t
                cga_q = self.space.translation(t).map_subspace(self.space.point(p))
                cga_qeo_scalar = cga_q.to_vector()[self.eo_index]
                err = self.flag(cga_q.grade == 1)
                err += self.flag(cga_qeo_scalar > 1e-8)
                q_1 = _sub_vector(cga_q.to_vector(), self.euclidean_offset, self.euclidean_dimensions) / cga_qeo_scalar
                p_1 = q_1 - t
                err += _l2((q_1 - q))
                err += _l2((p_1 - p))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Point translation (grade 1, recovered positions)', stats)

    def run_embed_euclidean_similitude_benchmark(self):
        if self.euclidean_dimensions < 2:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                euclidean_space = EuclideanQuadraticSpace.euclidean(self.euclidean_dimensions)
                angle = _rad(self._random.next_double() * math.pi)
                rotation_matrix = np.eye(self.euclidean_dimensions)
                rotation_matrix[0, 0] = angle.cos_value
                rotation_matrix[0, 1] = -angle.sin_value
                rotation_matrix[1, 0] = angle.sin_value
                rotation_matrix[1, 1] = angle.cos_value
                scale = (self._random.next_double() * 2.0 + 0.5) * ((-1.0 if self._random.next_double() < 0.5 else 1.0))
                euclidean_similitude = euclidean_space.similitude_from_isometry_matrix(rotation_matrix, scale)
                cga_similitude = self.space.euclidean_similitude(euclidean_similitude)
                x = self.random_point()
                err = self.relative_error(self.map_point(cga_similitude, x), scale * (rotation_matrix @ x))
                origin = _vdense(self.euclidean_dimensions)
                mapped_origin = cga_similitude.map_vector(self.space.point(origin).to_vector())
                err += abs(self.space.minkowski_space_base.inner_product(mapped_origin, mapped_origin))
                err += _l2(self.to_euclidean(mapped_origin))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Embedded Euclidean similitude (x ↦ sRx, origin fixed)', stats)

    def run_translation_from_points_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                from_point = self.random_point()
                to_point = self.random_point()
                translator = self.space.translation_from_points(from_point, to_point)
                cga_from = self.space.point(from_point)
                mapped = np.array(cga_from.to_vector(), dtype=float)
                mapped[:] = translator.map_vector(cga_from.to_vector())
                mapped_euclidean = _sub_vector(mapped, self.euclidean_offset, self.euclidean_dimensions)
                err = 0.0
                for i in range(0, self.euclidean_dimensions):
                    err += abs(mapped_euclidean[i] - to_point[i])
                return err
            stats.add(self.guard(_trial))
        self.print_results('Translation from points (fromPoint ↦ toPoint)', stats)

    def run_sphere_dilation_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                r_sq = self.random_squared_radius()
                scale = self._random.next_double() * 2.0 + 0.5
                expected_r_sq = r_sq * scale * scale
                dilator = self.space.scaling(scale)
                origin_center = _vdense(self.euclidean_dimensions)
                origin_sphere = self.space.ipns_hyper_sphere(origin_center, r_sq)
                mapped_origin_sphere = dilator.map_subspace(origin_sphere)
                err = self.flag(mapped_origin_sphere.subspace_dimensions == origin_sphere.subspace_dimensions)
                origin_components = self.space.decode_ipns_hyper_sphere(mapped_origin_sphere)
                err += abs(origin_components.squared_radius - expected_r_sq)
                for i in range(0, self.euclidean_dimensions):
                    err += abs(origin_components.center[i])
                off_center = self.random_point()
                off_center_sphere = self.space.ipns_hyper_sphere(off_center, r_sq)
                mapped_off_center_sphere = dilator.map_subspace(off_center_sphere)
                off_center_components = self.space.decode_ipns_hyper_sphere(mapped_off_center_sphere)
                err += abs(off_center_components.squared_radius - expected_r_sq)
                expected_center = off_center * scale
                for i in range(0, self.euclidean_dimensions):
                    err += abs(off_center_components.center[i] - expected_center[i])
                return err
            stats.add(self.guard(_trial))
        self.print_results('Sphere dilation about origin (radius and center scale)', stats)

    def run_dilation_about_arbitrary_center_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                scale = self._random.next_double() * 2.0 + 0.5
                r_sq = self.random_squared_radius()
                sphere = self.space.ipns_hyper_sphere(center, r_sq)
                dilator = self.space.dilation(scale, center)
                mapped_sphere = dilator.map_subspace(sphere)
                components = self.space.decode_ipns_hyper_sphere(mapped_sphere)
                err = 0.0
                for i in range(0, self.euclidean_dimensions):
                    err += abs(components.center[i] - center[i])
                err += abs(components.squared_radius - r_sq * scale * scale)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Dilation about arbitrary center (center kept, radius scales)', stats)

    def run_plane_reflection_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal = self.random_unit_vector()
                distance = self._random.next_double() * 3.0
                point = self.random_point()
                reflector = self.space.hyper_plane_reflection(normal, distance)
                cga_point = self.space.point(point)
                reflected = np.array(cga_point.to_vector(), dtype=float)
                reflected[:] = reflector.map_vector(cga_point.to_vector())
                err = abs(self.space.minkowski_space_base.inner_product(reflected, reflected))
                reflected_euclidean = _sub_vector(reflected, self.euclidean_offset, self.euclidean_dimensions)
                midpoint = (point + reflected_euclidean) / 2.0
                err += abs(_dot(normal, midpoint) - distance)
                diff = reflected_euclidean - point
                diff_perp = diff - _dot(diff, normal) * normal
                err += _l2(diff_perp)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Hyperplane reflection (null kept, midpoint on plane)', stats)

    def run_point_reflection_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                target = self.random_point()
                reflector = self.space.point_reflection(center)
                cga_target = self.space.point(target)
                reflected = np.array(cga_target.to_vector(), dtype=float)
                reflected[:] = reflector.map_vector(cga_target.to_vector())
                err = abs(self.space.minkowski_space_base.inner_product(reflected, reflected))
                reflected_euclidean = _sub_vector(reflected, self.euclidean_offset, self.euclidean_dimensions)
                midpoint = (target + reflected_euclidean) / 2.0
                for i in range(0, self.euclidean_dimensions):
                    err += abs(midpoint[i] - center[i])
                return err
            stats.add(self.guard(_trial))
        self.print_results('Point reflection (center is midpoint)', stats)

    def run_point_inversion_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                r_sq = self.random_squared_radius()
                point = self.random_point()
                while _l2((point - center)) < 1e-3:
                    point = self.random_point()
                inversion = self.space.spherical_inversion(center, r_sq)
                inverted = inversion.map_vector(self.space.point(point).to_vector())
                err = abs(self.space.minkowski_space_base.inner_product(inverted, inverted)) / _dot(inverted, inverted)
                offset = point - center
                expected = center + r_sq / _dot(offset, offset) * offset
                err += self.relative_error(self.to_euclidean(inverted), expected)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Spherical inversion (p′ = c + r²(p − c)/|p − c|²)', stats)

    def run_origin_reflection_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                reflector = self.space.origin_reflection()
                point_1 = self.random_point()
                p = self.space.point(point_1)
                q = reflector.map_subspace(p)
                q /= q.to_vector()[self.eo_index]
                point_2 = self.space.get_cga_euclidean_part(q).to_vector()
                return _l2((point_1 + point_2))
            stats.add(self.guard(_trial))
        self.print_results('Origin reflection (x ↦ -x)', stats)

    def run_circular_rotation_benchmark(self):
        if self.euclidean_dimensions < 3:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                radius = math.sqrt(self.random_squared_radius())
                normal = self.random_non_zero_vector()
                radians = self._random.next_double() * math.pi
                rotor = self.space.circular_rotation(center, radius, normal, _rad(radians))
                rotor_2 = self.space.circular_rotation(center, radius, normal, _rad(2.0 * radians))
                err = self.flag(rotor.count % 2 == 0)
                circle_point = center + radius * self.random_unit_orthogonal_to(normal / _l2(normal))
                err += self.relative_error(self.map_point(rotor, circle_point), circle_point)
                x = self.space.point(self.random_point()).to_vector()
                twice = self.to_euclidean(rotor.map_vector(rotor.map_vector(x)))
                err += self.relative_error(twice, self.to_euclidean(rotor_2.map_vector(x)))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Circular rotation (circle fixed, R(θ)² = R(2θ))', stats)

    def run_scaled_rigid_body_motion_benchmark(self):
        if self.euclidean_dimensions < 2:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                scale = self._random.next_double() * 2.0 + 0.5
                translation = self.random_vector(2.0)
                radians = self._random.next_double() * math.pi
                pivot_distance = 2.0 * self._random.next_double() - 1.0
                a, b = self.random_orthonormal_pair()
                rotation_plane = EuclideanQuadraticSpace.euclidean(self.euclidean_dimensions) .subspace(_columns(a, b))
                trs = self.space.scaled_rigid_body_motion(scale, translation, rotation_plane, pivot_distance, _rad(radians))
                u = rotation_plane.basis_vector(0)
                v = rotation_plane.basis_vector(1)
                signed_angle = _sign(rotation_plane.weight) * radians
                pivot = pivot_distance * u
                x = self.random_point()
                expected = scale * (pivot + self.rotate_in_plane(x - pivot, u, v, signed_angle)) + translation
                return self.relative_error(self.map_point(trs, x), expected)
            stats.add(self.guard(_trial))
        self.print_results('Scaled rigid body motion (x ↦ sR(x) + t)', stats)

    def run_circle_reflection_benchmark(self):
        if self.euclidean_dimensions < 3:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                sphere_center = self.random_point()
                sphere_r_sq = self.random_squared_radius()
                plane_normal = self.random_unit_vector()
                plane_dist = _dot(sphere_center, plane_normal)
                plane_bivector = EuclideanQuadraticSpace .euclidean(self.euclidean_dimensions) .vector(plane_normal).ga_undual()
                reflector = self.space.circle_reflection(sphere_center, sphere_r_sq, plane_bivector, plane_dist)
                circle_point = sphere_center + math.sqrt(sphere_r_sq) * self.random_unit_orthogonal_to(plane_normal)
                err = self.relative_error(self.map_point(reflector, circle_point), circle_point)
                x = self.space.point(self.random_point()).to_vector()
                twice = reflector.map_vector(reflector.map_vector(x))
                err += self.relative_error(self.to_euclidean(twice), self.to_euclidean(x))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Circle reflection (involution, circle fixed)', stats)

    def run_rotation_around_point_2d_benchmark(self):
        if self.euclidean_dimensions != 2:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                px = self._random.next_double() * 5.0
                py = self._random.next_double() * 5.0
                radians = self._random.next_double() * math.pi * 2
                rotor = self.space.euclidean_rotation_around_point_2d(_v(px, py), _rad(radians))
                err = self.flag(rotor.count % 2 == 0)
                p = np.array([px, py])
                err += self.relative_error(self.map_point(rotor, p), p)
                s, c = _sincos(radians)
                err += self.relative_error(self.map_point(rotor, p + self.unit_basis_vector(0)), p + np.array([c, s]))
                return err
            stats.add(self.guard(_trial))
        self.print_results('2D rotation around point (point fixed, counter-clockwise)', stats)

    def run_rotation_around_axis_3d_benchmark(self):
        if self.euclidean_dimensions != 3:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                axis_point = _v(self._random.next_double() * 5.0, self._random.next_double() * 5.0, self._random.next_double() * 5.0)
                axis_dir = _v(0, 0, 1)
                radians = self._random.next_double() * math.pi * 2
                rotor = self.space.euclidean_rotation_around_axis_3d(axis_point, axis_dir, _rad(radians))
                err = self.flag(rotor.count % 2 == 0)
                p = self.coordinates(axis_point)
                on_axis = p + 2.0 * self.unit_basis_vector(2)
                err += self.relative_error(self.map_point(rotor, on_axis), on_axis)
                s, c = _sincos(radians)
                err += self.relative_error(self.map_point(rotor, p + self.unit_basis_vector(0)), p + np.array([c, s, 0.0]))
                return err
            stats.add(self.guard(_trial))
        self.print_results('3D rotation around axis (axis fixed, right-handed)', stats)

    def run_rotation_from_quaternion_benchmark(self):
        if self.euclidean_dimensions != 3:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                axis = self.random_unit_vector()
                radians = self._random.next_double() * math.pi * 2
                sin_half, cos_half = _sincos(0.5 * radians)
                quaternion = _quat(cos_half, sin_half * axis[0], sin_half * axis[1], sin_half * axis[2])
                from_quaternion = self.space.euclidean_rotation_from_quaternion_3d(quaternion)
                from_axis_angle = self.space.euclidean_rotation_from_axis_angle_3d(_v(axis[0], axis[1], axis[2]), _rad(radians))
                x = self.random_point()
                return self.relative_error(self.map_point(from_quaternion, x), self.map_point(from_axis_angle, x))
            stats.add(self.guard(_trial))
        self.print_results('Rotation from quaternion vs axis–angle (same map)', stats)

    def run_motor_from_dual_quaternion_benchmark(self):
        if self.euclidean_dimensions != 3:
            return
        stats = DataStatistics(1)
        def _trial():
            q = np.array([self._random.next_double() - 0.5 for _ in range(4)])
            q = q / np.linalg.norm(q)                     # B20: random unit rotation
            rotation = _normalized(_quat(*q))
            translation = _v(1, 2, 3)
            dual_quaternion = DualQuaternion.from_translation_rotation(translation, rotation)
            motor = self.space.motor_from_dual_quaternion_3d(dual_quaternion)
            point = np.array([0.0, 0.0, 0.0])
            cga_point = self.space.point(point)
            mapped = np.array(cga_point.to_vector(), dtype=float)
            mapped[:] = motor.map_vector(cga_point.to_vector())
            conformal_dim = self.space.minkowski_space_base.dimensions
            eo_scalar = mapped[self.eo_index]
            mapped_euclidean = _sub_vector(mapped, self.euclidean_offset, 3) / eo_scalar
            # B20: with p = origin the identity-rotation shortcut remains valid, but the
            # rotation is exercised by mapping a second, off-origin probe point.
            probe = _v(0.3, -0.7, 1.1)
            cga_probe = self.space.point(probe)
            mapped_p = np.array(cga_probe.to_vector(), dtype=float)
            mapped_p[:] = motor.map_vector(cga_probe.to_vector())
            eo_p = mapped_p[self.eo_index]
            mapped_probe = _sub_vector(mapped_p, self.euclidean_offset, 3) / eo_p
            # R·probe via the quaternion rotation matrix
            w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            r = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ])
            expected_probe = r @ probe + translation
            return (abs(mapped_euclidean[0] - 1.0) + abs(mapped_euclidean[1] - 2.0)
                    + abs(mapped_euclidean[2] - 3.0)
                    + float(np.linalg.norm(mapped_probe - expected_probe)))
        stats.add(self.guard(_trial))
        self.print_results('Motor from dual quaternion (rotation exercised)', stats)

    def run_screw_motion_benchmark(self):
        if self.euclidean_dimensions != 3:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                axis_point = _v(self._random.next_double(), self._random.next_double(), self._random.next_double())
                axis_dir = _v(0, 0, 1)
                angle = _rad(self._random.next_double() * math.pi)
                distance = self._random.next_double() * 2.0
                screw = self.space.screw_motion_3d(axis_point, axis_dir, angle, distance)
                err = self.flag(screw.count % 2 == 0)
                test_point = axis_point + 1.0 * axis_dir
                cga_point = self.space.point(self.coordinates(test_point))
                mapped = np.array(cga_point.to_vector(), dtype=float)
                mapped[:] = screw.map_vector(cga_point.to_vector())
                eo_scalar = mapped[self.eo_index]                   # B19
                mapped_euclidean = _sub_vector(mapped, self.euclidean_offset, 3) / eo_scalar
                expected_z = test_point[2] + distance
                err += abs(mapped_euclidean[0] - test_point[0])
                err += abs(mapped_euclidean[1] - test_point[1])
                err += abs(mapped_euclidean[2] - expected_z)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Screw motion (even; axis points translated)', stats)

    def run_loxodromic_transformation_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                source = self.random_point()
                sink = self.random_point()
                while _l2((source - sink)) < 1e-2:
                    sink = self.random_point()
                factor = 2.0 * self._random.next_double() - 1.0
                loxodromic = self.space.loxodromic_transformation(source, sink, factor)
                err = self.relative_error(self.map_point(loxodromic, source), source)
                err += self.relative_error(self.map_point(loxodromic, sink), sink)
                x = self.random_point()
                y = self.map_point(loxodromic, x)
                ratio_x = _l2((x - source)) / _l2((x - sink))
                ratio_y = _l2((y - source)) / _l2((y - sink))
                err += abs(ratio_y / ratio_x - math.exp(factor))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Loxodromic transformation (fixed points, multiplier e^f)', stats)

    def run_transversion_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                v = self.random_vector(0.2)
                transversor = self.space.transversion(v)
                x = self.random_vector(2.0)
                x_sq = _dot(x, x)
                expected = (x + x_sq * v) / (1.0 + 2.0 * _dot(v, x) + _dot(v, v) * x_sq)
                return self.flag(transversor.count % 2 == 0) + self.relative_error(self.map_point(transversor, x), expected)
            stats.add(self.guard(_trial))
        self.print_results('Transversion (even, special conformal map)', stats)

    def run_projection_on_plane_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal = self.random_unit_vector()
                distance = self._random.next_double() * 3.0
                x = self.random_point()
                opns_plane = self.space.ipns_hyper_plane(normal, distance).ga_undual()
                foot = self.to_euclidean(opns_plane.project_vector(self.space.point(x).to_vector()))
                expected = x - (_dot(normal, x) - distance) * normal
                return self.relative_error(foot, expected)
            stats.add(self.guard(_trial))
        self.print_results('Projection onto plane (foot point)', stats)

    def run_rejection_from_plane_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal = self.random_unit_vector()
                distance = self._random.next_double() * 3.0
                ipns_plane = self.space.ipns_hyper_plane(normal, distance)
                opns_plane = ipns_plane.ga_undual()
                rejected = opns_plane.reject_vector(self.space.point(self.random_point()).to_vector())
                return self.flag(ipns_plane.contains_vector(rejected))
            stats.add(self.guard(_trial))
        self.print_results("Rejection from plane (along the plane's dual vector)", stats)

    def run_point_plane_distance_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal = self.random_unit_vector()
                distance = self._random.next_double() * 3.0 + 1.0
                x = self.random_point()
                plane = self.space.ipns_hyper_plane(normal, distance).to_vector()
                signed_distance = self.space.minkowski_space_base.inner_product(self.space.point(x).to_vector(), plane)
                return abs(signed_distance - (_dot(normal, x) - distance))
            stats.add(self.guard(_trial))
        self.print_results('Point-to-plane signed distance (X·π)', stats)

    def run_contraction_consistency_benchmark(self):
        if self.euclidean_dimensions < 2:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                metric = self.space.minkowski_space_base
                p_1 = self.space.point(self.random_point())
                p_2 = self.space.point(self.random_point())
                p_3 = self.space.point(self.random_point())
                a = p_1.to_vector()
                b = p_2.to_vector()
                c = p_3.to_vector()
                left_contraction = p_1.left_contraction(p_2)
                inner_product = metric.inner_product(a, b)
                err = self.flag(left_contraction.subspace_dimensions == 0)
                err += abs(left_contraction.weight - inner_product) / max(1.0, abs(inner_product))
                contracted = p_3.left_contraction(p_1.ga_op(p_2))
                expected = metric.inner_product(c, a) * b - metric.inner_product(c, b) * a
                err += self.flag(contracted.subspace_dimensions == 1)
                err += _l2((contracted.to_vector() - expected)) / max(1.0, _l2(expected))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Contraction consistency (a⌋b, c⌋(a∧b))', stats)

    def run_circle_construction_benchmark(self):
        if self.euclidean_dimensions < 3:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                r_sq = self.random_squared_radius()
                normal = self.random_unit_vector()
                sphere = self.space.ipns_hyper_sphere(center, r_sq)
                plane = self.space.hyper_plane_reflection(normal, _dot(center, normal))
                plane_blade = self.space.minkowski_space_base.vector(np.array(plane.reflection_vectors_matrix[:, 0], dtype=float))
                circle = sphere.ga_op(plane_blade)
                err = self.flag(circle.subspace_dimensions == 2)
                components = self.space.decode_ipns_round(circle)
                err += self.flag(components.kind == CGaBladeKind.ROUND)
                err += abs(components.squared_radius - r_sq)
                for i in range(0, self.euclidean_dimensions):
                    err += abs(components.center[i] - center[i])
                return err
            stats.add(self.guard(_trial))
        self.print_results('Circle construction (sphere ∧ plane, Round)', stats)

    def run_point_pair_construction_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                p_1 = self.random_point()
                p_2 = self.random_point()
                while _l2((p_1 - p_2)) < 1e-3:
                    p_2 = self.random_point()
                cp_1 = self.space.point(p_1)
                cp_2 = self.space.point(p_2)
                opns_point_pair = cp_1.ga_op(cp_2)
                err = self.flag(opns_point_pair.subspace_dimensions == 2)
                components = self.space.decode_opns_round(opns_point_pair)
                err += self.flag(components.kind == CGaBladeKind.ROUND)
                expected_dist_sq = _dot((p_1 - p_2), p_1 - p_2)
                err += abs(components.squared_radius - expected_dist_sq / 4.0)
                endpoints = components.get_point_pair_endpoints()
                dist_1 = _l2((endpoints[0] - p_1)) + _l2((endpoints[1] - p_2))
                dist_2 = _l2((endpoints[0] - p_2)) + _l2((endpoints[1] - p_1))
                err += min(dist_1, dist_2)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Point pair construction (OPNS Round, endpoints)', stats)

    def run_line_construction_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                point = self.random_point()
                direction = self.random_unit_vector()
                cga_point = self.space.point(point)
                euclidean_dir = EuclideanQuadraticSpace.euclidean(self.euclidean_dimensions).vector(direction)
                cga_dir = self.space.euclidean_subspace(euclidean_dir)
                line = cga_point.ga_op(cga_dir).ga_op(self.space.ei())
                err = self.flag(line.subspace_dimensions == 3)
                components = self.space.decode_opns_flat(line)
                err += self.flag(components.kind == CGaBladeKind.FLAT)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Line construction (grade 3, Flat)', stats)

    def run_pga_translation_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                a = self.random_vector(2.0)
                translator = self.space.pga_translation(a)
                x = self.random_point()
                return self.flag(translator.count % 2 == 0) + self.relative_error(self.map_point(translator, x), x + a)
            stats.add(self.guard(_trial))
        self.print_results('PGA translation (even, x ↦ x + a)', stats)

    def run_pga_rotation_benchmark(self):
        if self.euclidean_dimensions != 2:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                radians = self._random.next_double() * math.pi * 2
                px = self._random.next_double() * 5.0
                py = self._random.next_double() * 5.0
                rotor = self.space.pga_euclidean_rotation_around_point_2d(_v(px, py), _rad(radians))
                err = self.flag(rotor.count % 2 == 0)
                p = np.array([px, py])
                err += self.relative_error(self.map_point(rotor, p), p)
                s, c = _sincos(radians)
                err += self.relative_error(self.map_point(rotor, p + self.unit_basis_vector(0)), p + np.array([c, s]))
                return err
            stats.add(self.guard(_trial))
        self.print_results('PGA 2D rotation around point (point fixed, counter-clockwise)', stats)

    def run_pga_plane_reflection_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal = self.random_non_zero_vector(2.0)
                distance = self._random.next_double() * 3.0
                reflector = self.space.pga_hyper_plane_reflection(normal, distance)
                x = self.random_point()
                n_sq = _dot(normal, normal)
                expected = x - 2.0 * (_dot(normal, x) - distance) / n_sq * normal
                return self.flag(reflector.count % 2 == 1) + self.relative_error(self.map_point(reflector, x), expected)
            stats.add(self.guard(_trial))
        self.print_results('PGA plane reflection (odd, x ↦ x − 2(n·x − δ)n/|n|²)', stats)

    def run_pga_point_reflection_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                point = self.random_point()
                reflector = self.space.pga_point_reflection(point)
                mapped_center = reflector.map_vector(self.space.point(point).to_vector())
                err = abs(self.space.minkowski_space_base.inner_product(mapped_center, mapped_center)) / _dot(mapped_center, mapped_center)
                err += self.relative_error(self.to_euclidean(mapped_center), point)
                x = point + self._random.get_math_net_real_vector(self.euclidean_dimensions, 1.0)
                err += self.relative_error(self.map_point(reflector, x), 2.0 * point - x)
                return err
            stats.add(self.guard(_trial))
        self.print_results('PGA point reflection (fixes center, x ↦ 2p − x)', stats)

    def run_pga_line_reflection_benchmark(self):
        if self.euclidean_dimensions != 3:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                point_on_line = _v(self._random.next_double() * 5.0, self._random.next_double() * 5.0, self._random.next_double() * 5.0)
                line_dir = _v(0, 0, 1)
                line_reflector = self.space.pga_line_reflection_3d(point_on_line, line_dir)
                test_point = point_on_line + 2.0 * line_dir
                cga_point = self.space.point(self.coordinates(test_point))
                mapped = np.array(cga_point.to_vector(), dtype=float)
                mapped[:] = line_reflector.map_vector(cga_point.to_vector())
                eo_scalar = mapped[self.eo_index]                   # B19
                mapped_euclidean = _sub_vector(mapped, self.euclidean_offset, 3) / eo_scalar
                return abs(mapped_euclidean[0] - test_point[0]) + abs(mapped_euclidean[1] - test_point[1]) + abs(mapped_euclidean[2] - test_point[2])
            stats.add(self.guard(_trial))
        self.print_results('PGA line reflection 3D (line points fixed)', stats)

    def run_pga_glide_reflection_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal = self.random_unit_vector()
                distance = self._random.next_double() * 3.0
                translation = 2.0 * self.random_unit_orthogonal_to(normal) * self._random.next_double()
                glide = self.space.pga_glide_reflection(normal, distance, translation)
                x = self.random_point()
                expected = x - 2.0 * (_dot(normal, x) - distance) * normal + translation
                return self.relative_error(self.map_point(glide, x), expected)
            stats.add(self.guard(_trial))
        self.print_results('PGA glide reflection (reflect + parallel translation)', stats)

    def run_pga_motor_to_align_planes_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                normal_a = self.random_unit_vector()
                dist_a = self._random.next_double() * 3.0
                normal_b = (-normal_a if trial % 10 == 0 else self.random_unit_vector())
                dist_b = self._random.next_double() * 3.0
                motor = self.space.pga_motor_to_align_planes(normal_a, dist_a, normal_b, dist_b)
                err = self.flag(motor.count % 2 == 0)
                image = motor.map_vector(self.space.ipns_hyper_plane(normal_a, dist_a).to_vector())
                image /= _l2(_sub_vector(image, self.euclidean_offset, self.euclidean_dimensions))
                err += self.relative_error(image, self.space.ipns_hyper_plane(normal_b, dist_b).to_vector())
                return err
            stats.add(self.guard(_trial))
        self.print_results('PGA motor aligning planes (A ↦ B, oriented)', stats)

    def run_pga_screw_motion_benchmark(self):
        if self.euclidean_dimensions != 3:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                axis_point = _v(self._random.next_double() * 5.0, self._random.next_double() * 5.0, self._random.next_double() * 5.0)
                axis_dir = _v(0, 0, 1)
                angle = _rad(self._random.next_double() * math.pi)
                distance = self._random.next_double() * 2.0
                screw = self.space.pga_screw_motion_3d(axis_point, axis_dir, angle, distance)
                err = self.flag(screw.count % 2 == 0)
                test_point = axis_point + 1.0 * axis_dir
                cga_point = self.space.point(self.coordinates(test_point))
                mapped = np.array(cga_point.to_vector(), dtype=float)
                mapped[:] = screw.map_vector(cga_point.to_vector())
                eo_scalar = mapped[self.eo_index]                   # B19
                mapped_euclidean = _sub_vector(mapped, self.euclidean_offset, 3) / eo_scalar
                expected_z = test_point[2] + distance
                err += abs(mapped_euclidean[0] - test_point[0])
                err += abs(mapped_euclidean[1] - test_point[1])
                err += abs(mapped_euclidean[2] - expected_z)
                return err
            stats.add(self.guard(_trial))
        self.print_results('PGA screw motion 3D (even; axis points translated)', stats)

    def run_pga_rotation_around_axis_3d_benchmark(self):
        if self.euclidean_dimensions != 3:
            return
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                axis_point = _v(self._random.next_double() * 5.0, self._random.next_double() * 5.0, self._random.next_double() * 5.0)
                axis_dir = _v(0, 0, 1)
                angle = _rad(self._random.next_double() * math.pi)
                rotor = self.space.pga_euclidean_rotation_around_axis_3d(axis_point, axis_dir, angle)
                err = self.flag(rotor.count % 2 == 0)
                test_point = axis_point + 2.0 * axis_dir
                cga_point = self.space.point(self.coordinates(test_point))
                mapped = np.array(cga_point.to_vector(), dtype=float)
                mapped[:] = rotor.map_vector(cga_point.to_vector())
                eo_scalar = mapped[self.eo_index]                   # B19
                mapped_euclidean = _sub_vector(mapped, self.euclidean_offset, 3) / eo_scalar
                err += abs(mapped_euclidean[0] - test_point[0])
                err += abs(mapped_euclidean[1] - test_point[1])
                err += abs(mapped_euclidean[2] - test_point[2])
                return err
            stats.add(self.guard(_trial))
        self.print_results('PGA rotation around axis 3D (even; axis points fixed)', stats)

    def run_pga_motor_from_dual_quaternion_benchmark(self):
        if self.euclidean_dimensions != 3:
            return
        stats = DataStatistics(1)
        def _trial():
            rotation = _normalized(_quat(1, 0, 0, 0))
            translation = _v(1, 2, 3)
            dual_quaternion = DualQuaternion.from_translation_rotation(translation, rotation)
            motor = self.space.pga_motor_from_dual_quaternion_3d(dual_quaternion)
            point = np.array([0.0, 0.0, 0.0])
            cga_point = self.space.point(point)
            mapped = np.array(cga_point.to_vector(), dtype=float)
            mapped[:] = motor.map_vector(cga_point.to_vector())
            conformal_dim = self.space.minkowski_space_base.dimensions
            eo_scalar = mapped[self.eo_index]
            mapped_euclidean = _sub_vector(mapped, self.euclidean_offset, 3) / eo_scalar
            return abs(mapped_euclidean[0] - 1.0) + abs(mapped_euclidean[1] - 2.0) + abs(mapped_euclidean[2] - 3.0)
        stats.add(self.guard(_trial))
        self.print_results('PGA motor from dual quaternion (origin ↦ (1, 2, 3))', stats)

    def run_decoder_kind_consistency_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                ipns_sphere = self.space.ipns_hyper_sphere(self.random_point(), self.random_squared_radius())
                kind = self.space.get_blade_kind(ipns_sphere)
                err = 0.0
                if kind == CGaBladeKind.ROUND:
                    err += self.flag(self.space.is_round(ipns_sphere))
                    err += self.flag(not self.space.is_flat(ipns_sphere))
                    err += self.flag(not self.space.is_direction(ipns_sphere))
                    err += self.flag(not self.space.is_tangent(ipns_sphere))
                opns_sphere = ipns_sphere.ga_undual()
                err += self.flag(self.space.get_ipns_blade_kind(ipns_sphere) == self.space.get_opns_blade_kind(opns_sphere))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Decoder kind consistency (predicates, IPNS vs OPNS)', stats)

    def run_decode_encode_symmetry_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                ipns_sphere = self.space.ipns_hyper_sphere(self.random_point(), self.random_squared_radius())
                components = self.space.decode_ipns_hyper_sphere(ipns_sphere)
                reconstructed = components.get_ipns_round_blade()
                re_components = self.space.decode_ipns_round(reconstructed)
                err = self.flag(re_components.kind == components.kind)
                err += abs(re_components.squared_radius - components.squared_radius)
                for i in range(0, self.euclidean_dimensions):
                    err += abs(re_components.center[i] - components.center[i])
                reconstructed_vector = reconstructed.to_vector()
                original_vector = ipns_sphere.to_vector()
                scale_ratio = 0.0
                for i in range(0, len(original_vector)):
                    if abs(original_vector[i]) > self.space.tolerances.zero:
                        scale_ratio = reconstructed_vector[i] / original_vector[i]
                        break
                for i in range(0, len(original_vector)):
                    if abs(original_vector[i]) > self.space.tolerances.zero:
                        ratio = reconstructed_vector[i] / original_vector[i]
                        err += abs(ratio - scale_ratio)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Decode / encode symmetry (kind, radius, center, proportionality)', stats)

    def run_hyper_sphere_vs_round_decoder_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                sphere = self.space.ipns_hyper_sphere(self.random_point(), self.random_squared_radius())
                hyper_sphere_components = self.space.decode_ipns_hyper_sphere(sphere)
                round_components = self.space.decode_ipns_round(sphere)
                err = self.flag(hyper_sphere_components.kind == round_components.kind)
                err += abs(hyper_sphere_components.squared_radius - round_components.squared_radius)
                err += self.relative_error(hyper_sphere_components.center, round_components.center)
                err += self.flag(hyper_sphere_components.get_vga_attitude().is_same_subspace(round_components.get_vga_attitude()))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Hypersphere decoder vs round decoder (agree, attitude included)', stats)

    def random_attitude(self, k):
        return self.space.euclidean_space_base.subspace(_mdense(self.euclidean_dimensions, k, lambda *_: 2.0 * self._random.next_double() - 1.0))

    def components_error(self, components, expected_kind, expected_attitude, expected_center, expected_squared_radius):
        err = self.flag(components.kind == expected_kind)
        err += self.attitude_error(components.get_vga_attitude(), expected_attitude)
        if expected_center is not None:
            err += self.relative_error(components.center, expected_center)
        err += abs(components.squared_radius - expected_squared_radius) / max(1.0, abs(expected_squared_radius))
        return err

    def run_encode_decode_round_trip_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                n = self.euclidean_dimensions
                center = self.random_point()
                r_sq = self.random_squared_radius()
                flat_attitude = self.random_attitude(1 + self._random.next(n - 1))
                round_attitude = self.random_attitude(1 + self._random.next(n))
                foot = center - flat_attitude.project_vector(center)
                direction = CGaBladeKind.DIRECTION
                flat = CGaBladeKind.FLAT
                tangent = CGaBladeKind.TANGENT
                round = CGaBladeKind.ROUND
                err = 0.0
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_direction(flat_attitude)), direction, flat_attitude, None, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_direction(flat_attitude)), direction, flat_attitude, None, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_flat(center, flat_attitude)), flat, flat_attitude, foot, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_flat(center, flat_attitude)), flat, flat_attitude, foot, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_tangent(center, round_attitude)), tangent, round_attitude, center, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_tangent(center, round_attitude)), tangent, round_attitude, center, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_round(center, round_attitude, r_sq)), round, round_attitude, center, r_sq)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_round(center, round_attitude, r_sq)), round, round_attitude, center, r_sq)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_round(center, round_attitude, -r_sq)), round, round_attitude, center, -r_sq)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Encode / decode round trip (all kinds, OPNS & IPNS, oriented attitude)', stats)

    def random_flat_grade(self):
        return 1 + self._random.next(self.euclidean_dimensions - 1)

    def random_round_grade(self):
        return 1 + self._random.next(self.euclidean_dimensions)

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

    def project_onto(self, q, v):
        return q @ (q.T @ v)

    def foot_point(self, q, c):
        return c - self.project_onto(q, c)

    def subspace_error(self, actual, expected_basis):
        if actual.subspace_dimensions != expected_basis.shape[1]:
            return 1.0
        if expected_basis.shape[1] == 0:
            return 0.0
        qa = actual.basis_matrix
        return _fro((expected_basis - qa @ (qa.T @ expected_basis)))

    def distance_to_round(self, q, c, radius, x):
        v = x - c
        parallel = self.project_onto(q, v)
        perpendicular_sq = _dot((v - parallel), v - parallel)
        radial = _l2(parallel) - radius
        return math.sqrt(perpendicular_sq + radial * radial)

    def rotate_attitude(self, attitude, u, v, angle):
        basis = attitude.basis_matrix
        rotated = _mdense(basis.shape[0], basis.shape[1])
        for j in range(0, basis.shape[1]):
            rotated[:, j] = self.rotate_in_plane(np.array(basis[:, j], dtype=float), u, v, angle)
        return self.space.euclidean_space_base.subspace(rotated, attitude.weight, assume_orthonormal=True)

    def scalar_error(self, actual, expected):
        return abs(actual - expected) / max(1.0, abs(expected))

    def run_representation_classification_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                r_sq = self.random_squared_radius()
                flat_attitude = self.random_attitude(self.random_flat_grade())
                round_attitude = self.random_attitude(self.random_round_grade())
                err = 0.0
                opns_flat = self.space.opns_flat(center, flat_attitude)
                err += self.flag(self.space.is_opns_flat(opns_flat)) + self.flag(not self.space.is_ipns_flat(opns_flat))
                err += self.flag(self.space.get_opns_blade_kind(opns_flat) == self.KIND_FLAT)
                ipns_flat = self.space.ipns_flat(center, flat_attitude)
                err += self.flag(self.space.is_ipns_flat(ipns_flat)) + self.flag(not self.space.is_opns_flat(ipns_flat))
                err += self.flag(self.space.get_ipns_blade_kind(ipns_flat) == self.KIND_FLAT)
                err += self.flag(self.space.is_opns_direction(self.space.opns_direction(flat_attitude)))
                err += self.flag(self.space.is_ipns_direction(self.space.ipns_direction(flat_attitude)))
                opns_tangent = self.space.opns_tangent(center, round_attitude)
                err += self.flag(self.space.is_opns_tangent(opns_tangent)) + self.flag(not self.space.is_round(opns_tangent))
                err += self.flag(self.space.get_opns_blade_kind(opns_tangent) == self.KIND_TANGENT)
                ipns_tangent = self.space.ipns_tangent(center, round_attitude)
                err += self.flag(self.space.is_ipns_tangent(ipns_tangent))
                err += self.flag(self.space.get_ipns_blade_kind(ipns_tangent) == self.KIND_TANGENT)
                opns_round = self.space.opns_round(center, round_attitude, r_sq)
                err += self.flag(self.space.is_opns_round(opns_round)) + self.flag(not self.space.is_tangent(opns_round))
                err += self.flag(self.space.get_opns_blade_kind(opns_round) == self.KIND_ROUND)
                ipns_round = self.space.ipns_round(center, round_attitude, -r_sq)
                err += self.flag(self.space.is_ipns_round(ipns_round))
                err += self.flag(self.space.get_ipns_blade_kind(ipns_round) == self.KIND_ROUND)
                ipns_plane = self.space.ipns_hyper_plane(self.random_unit_vector(), self._random.next_double() * 3.0)
                opns_plane = ipns_plane.ga_undual()
                err += self.flag(self.space.is_ipns_hyper_plane(ipns_plane)) + self.flag(self.space.is_hyper_plane(ipns_plane)) + self.flag(not self.space.is_opns_hyper_plane(ipns_plane))
                err += self.flag(self.space.is_opns_hyper_plane(opns_plane)) + self.flag(self.space.is_hyper_plane(opns_plane)) + self.flag(not self.space.is_ipns_hyper_plane(opns_plane))
                err += self.flag(not self.space.is_hyper_plane(self.space.ei()))
                ipns_sphere = self.space.ipns_hyper_sphere(center, r_sq)
                err += self.flag(self.space.is_ipns_hyper_sphere(ipns_sphere)) + self.flag(self.space.is_point_or_hyper_sphere(ipns_sphere))
                err += self.flag(self.space.is_opns_hyper_sphere(ipns_sphere.ga_undual()))
                ipns_point = self.space.ipns_hyper_sphere(center, 0.0)
                err += self.flag(self.space.is_ipns_point_or_hyper_sphere(ipns_point)) + self.flag(not self.space.is_ipns_hyper_sphere(ipns_point))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Representation-specific classification (OPNS vs IPNS predicates)', stats)

    def run_duality_consistency_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                r_sq = self.random_squared_radius()
                flat_attitude = self.random_attitude(self.random_flat_grade())
                round_attitude = self.random_attitude(self.random_round_grade())
                blades = [self.space.opns_direction(flat_attitude), self.space.opns_flat(center, flat_attitude), self.space.opns_tangent(center, round_attitude), self.space.opns_round(center, round_attitude, r_sq), self.space.opns_round(center, round_attitude, -r_sq)]
                err = 0.0
                for blade in blades:
                    opns = self.space.decode_opns_blade(blade)
                    ipns = self.space.decode_ipns_blade(blade.ga_dual())
                    err += self.flag(opns.kind == ipns.kind)
                    err += self.attitude_error(ipns.get_vga_attitude(), opns.get_vga_attitude())
                    err += self.scalar_error(ipns.squared_radius, opns.squared_radius)
                    if opns.kind != self.KIND_DIRECTION:
                        err += self.relative_error(ipns.center, opns.center)
                return err
            stats.add(self.guard(_trial))
        self.print_results('OPNS / IPNS duality (Decode(X) = Decode(X*))', stats)

    def run_scale_invariance_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                r_sq = self.random_squared_radius()
                flat_attitude = self.random_attitude(self.random_flat_grade())
                round_attitude = self.random_attitude(self.random_round_grade())
                s = math.pow(10.0, 6.0 * self._random.next_double() - 3.0) * ((-1.0 if self._random.next_double() < 0.5 else 1.0))
                flat_foot = center - flat_attitude.project_vector(center)
                err = 0.0
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_direction(flat_attitude).times(s)), self.KIND_DIRECTION, flat_attitude.times(s), None, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_direction(flat_attitude).times(s)), self.KIND_DIRECTION, flat_attitude.times(s), None, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_flat(center, flat_attitude).times(s)), self.KIND_FLAT, flat_attitude.times(s), flat_foot, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_flat(center, flat_attitude).times(s)), self.KIND_FLAT, flat_attitude.times(s), flat_foot, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_tangent(center, round_attitude).times(s)), self.KIND_TANGENT, round_attitude.times(s), center, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_tangent(center, round_attitude).times(s)), self.KIND_TANGENT, round_attitude.times(s), center, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_round(center, round_attitude, r_sq).times(s)), self.KIND_ROUND, round_attitude.times(s), center, r_sq)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_round(center, round_attitude, r_sq).times(s)), self.KIND_ROUND, round_attitude.times(s), center, r_sq)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Weight covariance (Decode(sX): same geometry, attitude × s)', stats)

    def run_weight_and_normalization_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                center = self.random_point()
                r_sq = self.random_squared_radius()
                flat_attitude = self.random_attitude(self.random_flat_grade())
                round_attitude = self.random_attitude(self.random_round_grade())
                opns_blades = [(self.space.opns_direction(flat_attitude), flat_attitude.magnitude()), (self.space.opns_flat(center, flat_attitude), flat_attitude.magnitude()), (self.space.opns_tangent(center, round_attitude), round_attitude.magnitude()), (self.space.opns_round(center, round_attitude, r_sq), round_attitude.magnitude())]
                ipns_blades = [(self.space.ipns_direction(flat_attitude), flat_attitude.magnitude()), (self.space.ipns_flat(center, flat_attitude), flat_attitude.magnitude()), (self.space.ipns_tangent(center, round_attitude), round_attitude.magnitude()), (self.space.ipns_round(center, round_attitude, r_sq), round_attitude.magnitude())]
                err = 0.0
                for blade, weight in opns_blades:
                    err += self.scalar_error(self.space.decode_opns_blade_weight(blade), weight)
                    err += self.scalar_error(self.space.decode_blade_weight(blade), weight)
                    normalized = self.space.normalize_opns_blade(blade)
                    err += self.scalar_error(self.space.decode_opns_blade_weight(normalized), 1.0)
                    err += self.scalar_error(self.space.decode_blade_weight(self.space.normalize_blade(blade)), 1.0)
                    before = self.space.decode_opns_blade(blade)
                    after = self.space.decode_opns_blade(normalized)
                    err += self.scalar_error(after.squared_radius, before.squared_radius)
                    if before.kind != self.KIND_DIRECTION:
                        err += self.relative_error(after.center, before.center)
                for blade, weight in ipns_blades:
                    err += self.scalar_error(self.space.decode_ipns_blade_weight(blade), weight)
                    normalized = self.space.normalize_ipns_blade(blade)
                    err += self.scalar_error(self.space.decode_ipns_blade_weight(normalized), 1.0)
                    before = self.space.decode_ipns_blade(blade)
                    after = self.space.decode_ipns_blade(normalized)
                    err += self.scalar_error(after.squared_radius, before.squared_radius)
                    if before.kind != self.KIND_DIRECTION:
                        err += self.relative_error(after.center, before.center)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Blade weights and Normalize* (weight |E|, then 1; geometry kept)', stats)

    def run_blade_conversion_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                c = self.random_point()
                r_sq = self.random_squared_radius()
                e = self.random_attitude(self.random_flat_grade())
                foot = c - e.project_vector(c)
                err = 0.0
                o_dir = self.space.opns_direction(e)
                o_flat = self.space.opns_flat(c, e)
                o_tan = self.space.opns_tangent(c, e)
                o_round = self.space.opns_round(c, e, r_sq)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_direction_to_flat(o_dir, c)), self.KIND_FLAT, e, foot, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_direction_to_tangent(o_dir, c)), self.KIND_TANGENT, e, c, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_direction_to_round(o_dir, c, r_sq)), self.KIND_ROUND, e, c, r_sq)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_flat_to_direction(o_flat)), self.KIND_DIRECTION, e, None, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_flat_to_tangent(o_flat)), self.KIND_TANGENT, e, foot, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_flat_to_round(o_flat, r_sq)), self.KIND_ROUND, e, foot, r_sq)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_tangent_to_direction(o_tan)), self.KIND_DIRECTION, e, None, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_tangent_to_flat(o_tan)), self.KIND_FLAT, e, foot, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_tangent_to_round(o_tan, r_sq)), self.KIND_ROUND, e, c, r_sq)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_round_to_direction(o_round)), self.KIND_DIRECTION, e, None, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_round_to_flat(o_round)), self.KIND_FLAT, e, foot, 0.0)
                err += self.components_error(self.space.decode_opns_blade(self.space.opns_round_to_tangent(o_round)), self.KIND_TANGENT, e, c, 0.0)
                i_dir = self.space.ipns_direction(e)
                i_flat = self.space.ipns_flat(c, e)
                i_tan = self.space.ipns_tangent(c, e)
                i_round = self.space.ipns_round(c, e, r_sq)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_direction_to_flat(i_dir, c)), self.KIND_FLAT, e, foot, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_direction_to_tangent(i_dir, c)), self.KIND_TANGENT, e, c, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_direction_to_round(i_dir, c, r_sq)), self.KIND_ROUND, e, c, r_sq)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_flat_to_direction(i_flat)), self.KIND_DIRECTION, e, None, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_flat_to_tangent(i_flat)), self.KIND_TANGENT, e, foot, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_flat_to_round(i_flat, r_sq)), self.KIND_ROUND, e, foot, r_sq)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_tangent_to_direction(i_tan)), self.KIND_DIRECTION, e, None, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_tangent_to_flat(i_tan)), self.KIND_FLAT, e, foot, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_tangent_to_round(i_tan, r_sq)), self.KIND_ROUND, e, c, r_sq)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_round_to_direction(i_round)), self.KIND_DIRECTION, e, None, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_round_to_flat(i_round)), self.KIND_FLAT, e, foot, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(self.space.ipns_round_to_tangent(i_round)), self.KIND_TANGENT, e, c, 0.0)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Blade conversions (direction / flat / tangent / round, OPNS & IPNS)', stats)

    def affinely_independent_points(self, origin, basis):
        k = basis.shape[1]
        points = [None] * (k + 1)
        points[0] = np.array(origin, dtype=float)
        for i in range(1, k + 1):
            s = (1.0 + 4.0 * self._random.next_double()) * ((-1.0 if self._random.next_double() < 0.5 else 1.0))
            points[i] = origin + s * np.array(basis[:, i - 1], dtype=float)
        return points

    def run_construction_from_points_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                n = self.euclidean_dimensions
                euclidean = self.space.euclidean_space_base
                err = 0.0
                k_round = self.random_round_grade()
                q_round = self.random_orthonormal_basis(k_round)
                c = self.random_point()
                radius = math.sqrt(self.random_squared_radius())
                round_points = [None] * (k_round + 1)
                for i in range(0, k_round + 1):
                    y = (_vdense(1,(1.0 if i == 0 else -1.0)) if k_round == 1 else self.random_unit_vector_k(k_round))
                    round_points[i] = c + radius * (q_round @ y)
                opns_real = self.space.opns_real_round(euclidean, *round_points)
                if self.space.get_blade_kind(opns_real) != self.KIND_ROUND:
                    return self.FAILURE_SCORE
                opns_real_components = self.space.decode_opns_blade(opns_real)
                err += self.relative_error(opns_real_components.center, c)
                err += self.scalar_error(opns_real_components.squared_radius, radius * radius)
                err += self.subspace_error(opns_real_components.get_vga_attitude(), q_round)
                for p in round_points:
                    err += self.flag(self.space.opns_round_contains_point(opns_real, p))
                opns_imaginary = self.space.opns_imaginary_round(euclidean, *round_points)
                if self.space.get_blade_kind(opns_imaginary) != self.KIND_ROUND:
                    return self.FAILURE_SCORE
                opns_imaginary_components = self.space.decode_opns_blade(opns_imaginary)
                err += self.relative_error(opns_imaginary_components.center, c)
                err += self.scalar_error(opns_imaginary_components.squared_radius, -radius * radius)
                ipns_real = self.space.ipns_real_round(euclidean, *round_points)
                if self.space.get_blade_kind(ipns_real) != self.KIND_ROUND:
                    return self.FAILURE_SCORE
                ipns_real_components = self.space.decode_ipns_blade(ipns_real)
                err += self.relative_error(ipns_real_components.center, c)
                err += self.scalar_error(ipns_real_components.squared_radius, radius * radius)
                err += self.subspace_error(ipns_real_components.get_vga_attitude(), q_round)
                for p in round_points:
                    err += self.flag(self.space.ipns_round_contains_point(ipns_real, p))
                ipns_imaginary = self.space.ipns_imaginary_round(euclidean, *round_points)
                if self.space.get_blade_kind(ipns_imaginary) != self.KIND_ROUND:
                    return self.FAILURE_SCORE
                ipns_imaginary_components = self.space.decode_ipns_blade(ipns_imaginary)
                err += self.relative_error(ipns_imaginary_components.center, c)
                err += self.scalar_error(ipns_imaginary_components.squared_radius, -radius * radius)
                k_flat = self.random_flat_grade()
                q_flat = self.random_orthonormal_basis(k_flat)
                flat_point = self.random_point()
                foot = self.foot_point(q_flat, flat_point)
                flat_points = self.affinely_independent_points(flat_point, q_flat)
                opns_flat = self.space.opns_flat_from_points(euclidean, *flat_points)
                if not self.space.is_opns_flat(opns_flat):
                    return self.FAILURE_SCORE
                opns_flat_components = self.space.decode_opns_blade(opns_flat)
                err += self.relative_error(opns_flat_components.center, foot)
                err += self.subspace_error(opns_flat_components.get_vga_attitude(), q_flat)
                for p in flat_points:
                    err += self.flag(self.space.opns_flat_contains_point(opns_flat, p))
                ipns_flat = self.space.ipns_flat_from_points(euclidean, *flat_points)
                if not self.space.is_ipns_flat(ipns_flat):
                    return self.FAILURE_SCORE
                ipns_flat_components = self.space.decode_ipns_blade(ipns_flat)
                err += self.relative_error(ipns_flat_components.center, foot)
                err += self.subspace_error(ipns_flat_components.get_vga_attitude(), q_flat)
                for p in flat_points:
                    err += self.flag(self.space.ipns_flat_contains_point(ipns_flat, p))
                m = 1 + self._random.next(n - 1)
                q_normal = self.random_orthonormal_basis(m)
                delta = 6.0 * self._random.next_double() - 3.0
                normal = euclidean.subspace(q_normal, 1.0, assume_orthonormal=True)
                by_distance_blade = self.space.ipns_flat_from_normal(delta, normal)
                if not self.space.is_ipns_flat(by_distance_blade):
                    return self.FAILURE_SCORE
                by_distance = self.space.decode_ipns_blade(by_distance_blade)
                err += self.relative_error(by_distance.center, delta * np.array(q_normal[:, 0], dtype=float))
                attitude = by_distance.get_vga_attitude()
                err += self.flag(attitude.subspace_dimensions == n - m)
                if attitude.subspace_dimensions > 0:
                    err += _fro((q_normal.T @ attitude.basis_matrix))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Construction from points (rounds, flats, IpnsFlat(δ, normal))', stats)

    def run_containment_and_distance_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                err = 0.0
                c = self.random_point()
                x = self.random_point()
                k_round = self.random_round_grade()
                q_round = self.random_orthonormal_basis(k_round)
                round_attitude = self.space.euclidean_space_base.subspace(q_round, 1.0, assume_orthonormal=True)
                radius = math.sqrt(self.random_squared_radius())
                opns_round = self.space.opns_round(c, round_attitude, radius * radius)
                ipns_round = self.space.ipns_round(c, round_attitude, radius * radius)
                on_round = c + radius * (q_round @ self.random_unit_vector_k(k_round))
                round_distance = self.distance_to_round(q_round, c, radius, x)
                err += self.flag(self.space.opns_round_contains_point(opns_round, on_round)) + self.flag(not self.space.opns_round_contains_point(opns_round, x))
                err += self.flag(self.space.ipns_round_contains_point(ipns_round, on_round)) + self.flag(not self.space.ipns_round_contains_point(ipns_round, x))
                err += self.scalar_error(self.space.opns_round_distance_to_point(opns_round, x), round_distance)
                err += self.scalar_error(self.space.ipns_round_distance_to_point(ipns_round, x), round_distance)
                err += self.space.opns_round_distance_to_point(opns_round, on_round) + self.space.ipns_round_distance_to_point(ipns_round, on_round)
                k_flat = self.random_flat_grade()
                q_flat = self.random_orthonormal_basis(k_flat)
                flat_attitude = self.space.euclidean_space_base.subspace(q_flat, 1.0, assume_orthonormal=True)
                opns_flat = self.space.opns_flat(c, flat_attitude)
                ipns_flat = self.space.ipns_flat(c, flat_attitude)
                on_flat = c + q_flat @ self._random.get_math_net_real_vector(k_flat, 5.0)
                offset = x - c
                flat_distance = _l2((offset - self.project_onto(q_flat, offset)))
                err += self.flag(self.space.opns_flat_contains_point(opns_flat, on_flat)) + self.flag(not self.space.opns_flat_contains_point(opns_flat, x))
                err += self.flag(self.space.ipns_flat_contains_point(ipns_flat, on_flat)) + self.flag(not self.space.ipns_flat_contains_point(ipns_flat, x))
                err += self.scalar_error(self.space.opns_flat_distance_to_point(opns_flat, x), flat_distance)
                err += self.scalar_error(self.space.ipns_flat_distance_to_point(ipns_flat, x), flat_distance)
                tangent_attitude = self.random_attitude(self.random_round_grade())
                tangent_distance = _l2((x - c))
                err += self.scalar_error(self.space.opns_tangent_distance_to_point(self.space.opns_tangent(c, tangent_attitude), x), tangent_distance)
                err += self.scalar_error(self.space.ipns_tangent_distance_to_point(self.space.ipns_tangent(c, tangent_attitude), x), tangent_distance)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Containment and point distances (rounds, flats, tangents)', stats)

    def run_rigid_motion_covariance_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                translation = self.random_vector(2.0)
                radians = self._random.next_double() * math.pi
                pivot_distance = 2.0 * self._random.next_double() - 1.0
                a, b = self.random_orthonormal_pair()
                plane = self.space.euclidean_space_base.subspace(_columns(a, b))
                motion = self.space.scaled_rigid_body_motion(1.0, translation, plane, pivot_distance, _rad(radians))
                u = plane.basis_vector(0)
                v = plane.basis_vector(1)
                signed_angle = _sign(plane.weight) * radians
                pivot = pivot_distance * u
                def move(p):
                    return pivot + self.rotate_in_plane(p - pivot, u, v, signed_angle) + translation
                c = self.random_point()
                r_sq = self.random_squared_radius()
                flat_attitude = self.random_attitude(self.random_flat_grade())
                round_attitude = self.random_attitude(self.random_round_grade())
                moved_flat_attitude = self.rotate_attitude(flat_attitude, u, v, signed_angle)
                moved_round_attitude = self.rotate_attitude(round_attitude, u, v, signed_angle)
                moved_center = move(c)
                moved_foot = moved_center - moved_flat_attitude.project_vector(moved_center)
                err = 0.0
                err += self.components_error(self.space.decode_opns_blade(motion.map_subspace(self.space.opns_direction(flat_attitude))), self.KIND_DIRECTION, moved_flat_attitude, None, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(motion.map_subspace(self.space.ipns_direction(flat_attitude))), self.KIND_DIRECTION, moved_flat_attitude, None, 0.0)
                err += self.components_error(self.space.decode_opns_blade(motion.map_subspace(self.space.opns_flat(c, flat_attitude))), self.KIND_FLAT, moved_flat_attitude, moved_foot, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(motion.map_subspace(self.space.ipns_flat(c, flat_attitude))), self.KIND_FLAT, moved_flat_attitude, moved_foot, 0.0)
                err += self.components_error(self.space.decode_opns_blade(motion.map_subspace(self.space.opns_tangent(c, round_attitude))), self.KIND_TANGENT, moved_round_attitude, moved_center, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(motion.map_subspace(self.space.ipns_tangent(c, round_attitude))), self.KIND_TANGENT, moved_round_attitude, moved_center, 0.0)
                err += self.components_error(self.space.decode_opns_blade(motion.map_subspace(self.space.opns_round(c, round_attitude, r_sq))), self.KIND_ROUND, moved_round_attitude, moved_center, r_sq)
                err += self.components_error(self.space.decode_ipns_blade(motion.map_subspace(self.space.ipns_round(c, round_attitude, r_sq))), self.KIND_ROUND, moved_round_attitude, moved_center, r_sq)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Rigid-motion covariance (Decode(M X) = M(Decode X), oriented)', stats)

    def run_similitude_covariance_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                scale = self._random.next_double() * 2.0 + 0.5
                translation = self.random_vector(2.0)
                radians = self._random.next_double() * math.pi
                a, b = self.random_orthonormal_pair()
                plane = self.space.euclidean_space_base.subspace(_columns(a, b))
                map = self.space.scaled_rigid_body_motion(scale, translation, plane, 0.0, _rad(radians))
                u = plane.basis_vector(0)
                v = plane.basis_vector(1)
                signed_angle = _sign(plane.weight) * radians
                def move(p):
                    return scale * self.rotate_in_plane(p, u, v, signed_angle) + translation
                c = self.random_point()
                r_sq = self.random_squared_radius()
                k_round = self.random_round_grade()
                k_flat = self.random_flat_grade()
                q_round = self.random_orthonormal_basis(k_round)
                q_flat = self.random_orthonormal_basis(k_flat)
                round_attitude = self.space.euclidean_space_base.subspace(q_round, 1.0, assume_orthonormal=True)
                flat_attitude = self.space.euclidean_space_base.subspace(q_flat, 1.0, assume_orthonormal=True)
                moved_round_basis = self.rotate_attitude(round_attitude, u, v, signed_angle).basis_matrix
                moved_flat_basis = self.rotate_attitude(flat_attitude, u, v, signed_angle).basis_matrix
                moved_center = move(c)
                moved_foot = self.foot_point(moved_flat_basis, moved_center)
                err = 0.0
                for components in [self.space.decode_opns_blade(map.map_subspace(self.space.opns_round(c, round_attitude, r_sq))), self.space.decode_ipns_blade(map.map_subspace(self.space.ipns_round(c, round_attitude, r_sq)))]:
                    err += self.flag(components.kind == self.KIND_ROUND)
                    err += self.relative_error(components.center, moved_center)
                    err += self.scalar_error(components.squared_radius, scale * scale * r_sq)
                    err += self.subspace_error(components.get_vga_attitude(), moved_round_basis)
                for components in [self.space.decode_opns_blade(map.map_subspace(self.space.opns_flat(c, flat_attitude))), self.space.decode_ipns_blade(map.map_subspace(self.space.ipns_flat(c, flat_attitude)))]:
                    err += self.flag(components.kind == self.KIND_FLAT)
                    err += self.relative_error(components.center, moved_foot)
                    err += self.subspace_error(components.get_vga_attitude(), moved_flat_basis)
                for components in [self.space.decode_opns_blade(map.map_subspace(self.space.opns_tangent(c, round_attitude))), self.space.decode_ipns_blade(map.map_subspace(self.space.ipns_tangent(c, round_attitude)))]:
                    err += self.flag(components.kind == self.KIND_TANGENT)
                    err += self.relative_error(components.center, moved_center)
                    err += self.subspace_error(components.get_vga_attitude(), moved_round_basis)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Similitude covariance (center sR(c)+t, radius² s²ρ², carrier R(E))', stats)

    def run_blade_components_reencode_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                c = self.random_point()
                r_sq = self.random_squared_radius()
                flat_attitude = self.random_attitude(self.random_flat_grade())
                round_attitude = self.random_attitude(self.random_round_grade())
                direction = self.space.decode_opns_blade(self.space.opns_direction(flat_attitude))
                flat = self.space.decode_opns_blade(self.space.opns_flat(c, flat_attitude))
                tangent = self.space.decode_opns_blade(self.space.opns_tangent(c, round_attitude))
                round = self.space.decode_opns_blade(self.space.opns_round(c, round_attitude, r_sq))
                err = 0.0
                err += self.components_error(self.space.decode_opns_blade(direction.get_opns_direction_blade()), self.KIND_DIRECTION, flat_attitude, None, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(direction.get_ipns_direction_blade()), self.KIND_DIRECTION, flat_attitude, None, 0.0)
                err += self.components_error(self.space.decode_opns_blade(flat.get_opns_flat_blade()), self.KIND_FLAT, flat_attitude, flat.center, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(flat.get_ipns_flat_blade()), self.KIND_FLAT, flat_attitude, flat.center, 0.0)
                err += self.components_error(self.space.decode_opns_blade(tangent.get_opns_tangent_blade()), self.KIND_TANGENT, round_attitude, c, 0.0)
                err += self.components_error(self.space.decode_ipns_blade(tangent.get_ipns_tangent_blade()), self.KIND_TANGENT, round_attitude, c, 0.0)
                err += self.components_error(self.space.decode_opns_blade(round.get_opns_round_blade()), self.KIND_ROUND, round_attitude, c, r_sq)
                err += self.components_error(self.space.decode_ipns_blade(round.get_ipns_round_blade()), self.KIND_ROUND, round_attitude, c, r_sq)
                err += self.components_error(self.space.decode_opns_blade(round.get_opns_round_blade(-r_sq)), self.KIND_ROUND, round_attitude, c, -r_sq)
                err += self.components_error(self.space.decode_ipns_blade(round.get_ipns_round_blade(-r_sq)), self.KIND_ROUND, round_attitude, c, -r_sq)
                for components in [ direction, flat, tangent, round ]:
                    err += self.attitude_error(components.get_vga_normal().ga_undual(), components.get_vga_attitude())
                    err += self.attitude_error(components.get_vga_attitude().ga_dual(), components.get_vga_normal())
                    normalized = _normalized(components)
                    err += self.scalar_error(normalized.get_weight(), 1.0)
                    err += self.scalar_error(normalized.squared_radius, components.squared_radius)
                    err += self.relative_error(normalized.center, components.center)
                    err += self.attitude_error(normalized.get_vga_attitude(), components.get_vga_attitude(normalize=True))
                    err += self.flag(components.is_attitude_same_as(components.get_vga_attitude()))
                round_again = self.space.decode_ipns_blade(round.get_ipns_round_blade())
                err += self.flag(round.is_same_as(round_again, 1e-8))
                err += self.flag(not round.is_same_as(self.space.decode_opns_blade(self.space.opns_round(c + self.random_unit_vector(), round_attitude, r_sq)), 1e-8))
                return err
            stats.add(self.guard(_trial))
        self.print_results('WittCGaBladeComponents (re-encode, normal/attitude duality, Normalize, IsSameAs)', stats)

    def run_point_pair_and_supporting_points_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                err = 0.0
                c = self.random_point()
                r_sq = self.random_squared_radius()
                radius = math.sqrt(r_sq)
                d = self.random_unit_vector()
                pair_attitude = self.space.euclidean_space_base.vector(d)
                for pair in [self.space.decode_opns_blade(self.space.opns_round(c, pair_attitude, r_sq)), self.space.decode_ipns_blade(self.space.ipns_round(c, pair_attitude, r_sq))]:
                    endpoints = pair.get_point_pair_endpoints()
                    err += self.relative_error(endpoints[0], c + radius * d)
                    err += self.relative_error(endpoints[1], c - radius * d)
                imaginary_pair = self.space.decode_opns_blade(self.space.opns_round(c, pair_attitude, -r_sq))
                threw = False
                try:
                    imaginary_pair.get_point_pair_endpoints()
                except RuntimeError:
                    threw = True
                err += self.flag(threw)
                k = self.random_round_grade()
                opns_round = self.space.opns_round(c, self.random_attitude(k), r_sq)
                round = self.space.decode_opns_blade(opns_round)
                simplex = round.get_supporting_simplex_points()
                err += self.flag(len(simplex) == k + 1)
                expected_edge = radius * math.sqrt(2.0 * (k + 1) / k)
                centroid = _vdense(self.euclidean_dimensions)
                for i in range(0, len(simplex)):
                    centroid += simplex[i] / len(simplex)
                    err += self.space.opns_round_distance_to_point(opns_round, simplex[i]) / radius
                    for j in range(i + 1, len(simplex)):
                        err += self.scalar_error(_l2((simplex[i] - simplex[j])), expected_edge)
                err += self.relative_error(centroid, c)
                points = round.get_supporting_points(k + 5)
                err += self.flag(len(points) == k + 5)
                for p in points:
                    err += self.space.opns_round_distance_to_point(opns_round, p) / radius
                opns_flat = self.space.opns_flat(c, self.random_attitude(self.random_flat_grade()))
                flat = self.space.decode_opns_blade(opns_flat)
                for p in flat.get_supporting_simplex_points():
                    err += self.space.opns_flat_distance_to_point(opns_flat, p)
                    err += self.scalar_error(_l2((p - flat.center)), 1.0)
                return err
            stats.add(self.guard(_trial))
        self.print_results('Point-pair endpoints and supporting points', stats)

    def run_versor_metric_consistency_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                n = self.euclidean_dimensions
                angle = _rad(self._random.next_double() * math.pi * 2)
                u, v = self.random_orthonormal_pair()
                plane = self.space.euclidean_space_base.subspace(_columns(u, v))
                normal = self.random_unit_vector()
                center = self.random_point()
                source = self.random_point()
                sink = source + self.random_unit_vector() * (1.0 + self._random.next_double())
                versors = [self.space.translation(self.random_vector(2.0)), self.space.transversion(self.random_vector(0.2)), self.space.scaling(self._random.next_double() * 2.0 + 0.5), self.space.scaling(center, self._random.next_double() * 2.0 + 0.5), self.space.dilation(self._random.next_double() * 2.0 + 0.5, center), self.space.euclidean_rotation_from_plane_angle(u, v, angle), self.space.euclidean_rotation_from_plane_angle(plane, angle), self.space.euclidean_rotation(self.space.euclidean_space_base.random_orthonormal_matrix(self._random)), self.space.hyper_plane_reflection(normal, self._random.next_double() * 3.0), self.space.origin_hyper_plane_reflection(normal), self.space.point_reflection(center), self.space.origin_reflection(), self.space.spherical_inversion(center, self.random_squared_radius()), self.space.loxodromic_transformation(source, sink, 2.0 * self._random.next_double() - 1.0), self.space.loxodromic_transformation(normal, 2.0 * self._random.next_double() - 1.0, self._random.next_double() * 2.0 + 0.5), self.space.scaled_rigid_body_motion(self._random.next_double() * 2.0 + 0.5, self.random_vector(2.0), plane, 0.5, angle), self.space.musical_isomorphism(), self.space.pga_glide_reflection(normal, 1.0, 2.0 * self.random_unit_orthogonal_to(normal)), self.space.pga_motor_to_align_planes(normal, 1.0, self.random_unit_vector(), 2.0), self.space.translation_from_points(source, sink)]
                if n >= 3:
                    versors.append(self.space.circular_rotation(center, math.sqrt(self.random_squared_radius()), normal, angle))
                    versors.append(self.space.circle_reflection(center, self.random_squared_radius(), self.space.euclidean_space_base.vector(normal).ga_undual(), _dot(normal, center)))
                if n == 2:
                    versors.append(self.space.euclidean_rotation_2d(angle))
                    versors.append(self.space.euclidean_rotation_around_point_2d(_v(center[0], center[1]), angle))
                if n == 3:
                    axis_point = _v(center[0], center[1], center[2])
                    axis = _v(normal[0], normal[1], normal[2])
                    versors.append(self.space.euclidean_rotation_3d(axis, angle))
                    versors.append(self.space.euclidean_rotation_around_axis_3d(axis_point, axis, angle))
                    versors.append(self.space.screw_motion_3d(axis_point, axis, angle, 1.5))
                    versors.append(self.space.pga_line_reflection_3d(axis_point, axis))
                metric = self.space.minkowski_space_base
                err = 0.0
                for versor in versors:
                    p = self._random.get_math_net_real_vector(metric.dimensions, 1.0)
                    q = self._random.get_math_net_real_vector(metric.dimensions, 1.0)
                    vp = versor.map_vector(p)
                    vq = versor.map_vector(q)
                    s_2 = versor.scaling_factor * versor.scaling_factor
                    v_norm_sq = max(1.0, math.pow(_fro(versor.get_similarity_matrix()), 2))
                    err += abs(metric.inner_product(vp, vq) - s_2 * metric.inner_product(p, q)) / (v_norm_sq * max(1.0, _l2(p) * _l2(q)))
                    err += _l2((versor.get_inverse().map_vector(vp) - p)) / (v_norm_sq * max(1.0, _l2(p)))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Versor metric consistency (⟨Va,Vb⟩ = s²⟨a,b⟩, V⁻¹V = 1) for all constructors', stats)

    def run_additional_versor_maps_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                x = self.random_point()
                err = 0.0
                normal = self.random_non_zero_vector(2.0)
                err += self.relative_error(self.map_point(self.space.origin_hyper_plane_reflection(normal), x), x - 2.0 * _dot(normal, x) / _dot(normal, normal) * normal)
                rotation = self.space.euclidean_space_base.random_orthonormal_matrix(self._random)
                err += self.relative_error(self.map_point(self.space.euclidean_rotation(rotation), x), rotation @ x)
                center = self.random_point()
                scale = self._random.next_double() * 2.0 + 0.5
                err += self.relative_error(self.map_point(self.space.scaling(center, scale), x), center + scale * (x - center))
                direction = self.random_non_zero_vector()
                distance = 4.0 * self._random.next_double() - 2.0
                err += self.relative_error(self.map_point(self.space.loxodromic_transformation(direction, distance, scale), x), scale * x + distance / _l2(direction) * direction)
                radians = self._random.next_double() * math.pi * 2
                angle = _rad(radians)
                a, b = self.random_orthonormal_pair()
                plane = self.space.euclidean_space_base.subspace(_columns(a, b))
                signed_angle = _sign(plane.weight) * radians
                err += self.relative_error(self.map_point(self.space.euclidean_rotation_from_plane_angle(plane, angle), x), self.rotate_in_plane(x, plane.basis_vector(0), plane.basis_vector(1), signed_angle))
                from_ = self.random_point()
                to = self.random_point()
                err += self.relative_error(self.map_point(self.space.pga_translation_from_points(from_, to), from_), to)
                translation = self.random_vector(2.0)
                rigid = self.space.pga_rigid_body_motion(translation, plane, 0.0, angle)
                err += self.relative_error(self.map_point(rigid, x), self.rotate_in_plane(x, plane.basis_vector(0), plane.basis_vector(1), signed_angle) + translation)
                if self.euclidean_dimensions >= 3:
                    unit_normal = self.random_unit_vector()
                    r = math.sqrt(self.random_squared_radius())
                    by_normal = self.space.circular_rotation(center, r, unit_normal, angle)
                    by_plane = self.space.circular_rotation(center, r * r, self.space.euclidean_space_base.vector(unit_normal).ga_undual(), _dot(unit_normal, center), angle)
                    err += self.relative_error(self.map_point(by_plane, x), self.map_point(by_normal, x))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Additional versor maps (origin plane, matrix, centred scaling, loxodromic, PGA aliases)', stats)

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
        subspace_error = _fro((qe - qa @ cross))
        oriented_weight = actual.weight * _sign(_det(cross))
        return subspace_error + abs(oriented_weight - expected.weight) / scale

    def witt_basis_subscripts(self, latex):
        labels = [""] * (self.euclidean_dimensions + 2)
        labels[0] = 'o'
        labels[1] = ('\\bar{\\infty}' if latex else '-∞')
        for i in range(0, self.euclidean_dimensions):
            labels[self.euclidean_offset + i] = str(i + 1)
        return labels

    def witt_to_canonical_vector(self, v):
        n = self.euclidean_dimensions
        result = _vdense(n + 2)
        for i in range(0, n):
            result[i] = v[self.euclidean_offset + i]
        a = v[0]
        b = v[1]
        result[n] = -0.5 * a - b
        result[n + 1] = 0.5 * a - b
        return result

    def witt_to_canonical_columns(self, columns):
        result = _mdense(self.euclidean_dimensions + 2, columns.shape[1])
        for j in range(0, columns.shape[1]):
            result[:, j] = self.witt_to_canonical_vector(np.array(columns[:, j], dtype=float))
        return result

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

    def run_witt_canonical_agreement_benchmark(self):
        stats = DataStatistics(self.trials)
        for trial in range(0, self.trials):
            def _trial():
                w = self.space
                c = self.canonical_space
                center = self.random_point()
                r_sq = self.random_squared_radius()
                flat_attitude = self.random_attitude(self.random_flat_grade())
                round_attitude = self.random_attitude(self.random_round_grade())
                normal = self.random_non_zero_vector(2.0)
                distance = 6.0 * self._random.next_double() - 3.0
                blades = [(w.opns_direction(flat_attitude), c.opns_direction(flat_attitude), False), (w.ipns_direction(flat_attitude), c.ipns_direction(flat_attitude), True), (w.opns_flat(center, flat_attitude), c.opns_flat(center, flat_attitude), False), (w.ipns_flat(center, flat_attitude), c.ipns_flat(center, flat_attitude), True), (w.opns_tangent(center, round_attitude), c.opns_tangent(center, round_attitude), False), (w.ipns_tangent(center, round_attitude), c.ipns_tangent(center, round_attitude), True), (w.opns_round(center, round_attitude, r_sq), c.opns_round(center, round_attitude, r_sq), False), (w.ipns_round(center, round_attitude, -r_sq), c.ipns_round(center, round_attitude, -r_sq), True), (w.ipns_hyper_sphere(center, r_sq), c.ipns_hyper_sphere(center, r_sq), True), (w.ipns_hyper_plane(normal, distance), c.ipns_hyper_plane(normal, distance), True), (w.point(center), c.point(center), True)]
                err = 0.0
                for witt_blade, canonical_blade, is_ipns in blades:
                    mapped = c.minkowski_space_base.subspace(self.witt_to_canonical_columns(witt_blade.basis_matrix), witt_blade.weight, assume_orthonormal=False)
                    err += self.blade_error(mapped, canonical_blade)
                    kind = w.get_blade_kind(witt_blade)
                    if kind != c.get_blade_kind(canonical_blade):
                        err += 1.0
                        continue
                    witt_components = (w.decode_ipns_blade(witt_blade) if is_ipns else w.decode_opns_blade(witt_blade))
                    canonical_components = (c.decode_ipns_blade(canonical_blade) if is_ipns else c.decode_opns_blade(canonical_blade))
                    err += self.flag(witt_components.kind == canonical_components.kind)
                    err += self.attitude_error(witt_components.get_vga_attitude(), canonical_components.get_vga_attitude())
                    err += self.scalar_error(witt_components.squared_radius, canonical_components.squared_radius)
                    if canonical_components.kind != CGaBladeKind.DIRECTION:
                        err += self.relative_error(witt_components.center, canonical_components.center)
                angle = _rad(self._random.next_double() * math.pi * 2)
                u, v = self.random_orthonormal_pair()
                plane = w.euclidean_space_base.subspace(_columns(u, v))
                unit_normal = self.random_unit_vector()
                translation = self.random_vector(2.0)
                transversion = self.random_vector(0.2)
                scale = self._random.next_double() * 2.0 + 0.5
                sink = center + self.random_unit_vector() * (1.0 + self._random.next_double())
                factor = 2.0 * self._random.next_double() - 1.0
                glide = 2.0 * self.random_unit_orthogonal_to(unit_normal)
                versors = [(w.translation(translation), c.translation(translation)), (w.transversion(transversion), c.transversion(transversion)), (w.scaling(scale), c.scaling(scale)), (w.scaling(center, scale), c.scaling(center, scale)), (w.dilation(scale, center), c.dilation(scale, center)), (w.euclidean_rotation_from_plane_angle(u, v, angle), c.euclidean_rotation_from_plane_angle(u, v, angle)), (w.euclidean_rotation_from_plane_angle(plane, angle), c.euclidean_rotation_from_plane_angle(plane, angle)), (w.hyper_plane_reflection(normal, distance), c.hyper_plane_reflection(normal, distance)), (w.origin_hyper_plane_reflection(normal), c.origin_hyper_plane_reflection(normal)), (w.point_reflection(center), c.point_reflection(center)), (w.origin_reflection(), c.origin_reflection()), (w.spherical_inversion(center, r_sq), c.spherical_inversion(center, r_sq)), (w.loxodromic_transformation(center, sink, factor), c.loxodromic_transformation(center, sink, factor)), (w.loxodromic_transformation(unit_normal, distance, scale), c.loxodromic_transformation(unit_normal, distance, scale)), (w.scaled_rigid_body_motion(scale, translation, plane, 0.5, angle), c.scaled_rigid_body_motion(scale, translation, plane, 0.5, angle)), (w.musical_isomorphism(), c.musical_isomorphism()), (w.pga_glide_reflection(unit_normal, distance, glide), c.pga_glide_reflection(unit_normal, distance, glide)), (w.pga_motor_to_align_planes(unit_normal, 1.0, normal, distance), c.pga_motor_to_align_planes(unit_normal, 1.0, normal, distance))]
                if self.euclidean_dimensions >= 3:
                    radius = math.sqrt(r_sq)
                    versors.append((w.circular_rotation(center, radius, unit_normal, angle), c.circular_rotation(center, radius, unit_normal, angle)))
                    versors.append((w.circle_reflection(center, r_sq, w.euclidean_space_base.vector(unit_normal).ga_undual(), _dot(unit_normal, center)), c.circle_reflection(center, r_sq, c.euclidean_space_base.vector(unit_normal).ga_undual(), _dot(unit_normal, center))))
                for witt_versor, canonical_versor in versors:
                    p = self._random.get_math_net_real_vector(self.euclidean_dimensions + 2, 1.0)
                    witt_image = self.witt_to_canonical_vector(witt_versor.map_vector(p))
                    canonical_image = canonical_versor.map_vector(self.witt_to_canonical_vector(p))
                    v_norm_sq = max(1.0, math.pow(_fro(canonical_versor.get_similarity_matrix()), 2))
                    err += _l2((witt_image - canonical_image)) / (v_norm_sq * max(1.0, _l2(p)))
                return err
            stats.add(self.guard(_trial))
        self.print_results('Witt ↔ canonical agreement (blades, decoded components, versor maps)', stats)
