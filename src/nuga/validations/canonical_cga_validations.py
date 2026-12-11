"""Port of ``Validations/Geometry/CanonicalCGaValidations.cs``.

FluentAssertions checks of the CGA encoders, decoders and versors, one Euclidean dimension at a time
(C# runs ``n = 4..14`` conformal dimensions, ten repetitions each). Every check takes the space and,
for the decoder checks, a second space used to decode; both are the same space here as in C#. The
class also runs on :class:`WittCGaGeometricSpace` (``space_class=``) since the API is identical.
"""

from __future__ import annotations

import traceback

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
    columns as _columns, dense as _dense, det as _det, dot as _dot, fro as _fro, is_blank as _is_blank,
    is_near_equal as _near_eq, is_near_zero as _near0, l2 as _l2, linf as _linf, quaternion, rad as _rad,
    sign as _sign, sincos as _sincos, vec_of as _v, sub_vector as _sub_vector, trim_end as _trim_end,
    quat as _quat, normalized as _normalized,
)
from .statistics import DataStatistics


class CanonicalCGaValidations:
    CHECKS = (
        ("validate_ipns_points", 1),
        ("validate_cga_basis_vectors", 1),
        ("validate_cga_point_construction", 1),
        ("validate_cga_point_null_condition", 1),
        ("validate_musical_isomorphism", 1),
        ("validate_translation_versor", 1),
        ("validate_dilation_versor", 1),
        ("validate_rotation_versor", 1),
        ("validate_versor_composition", 1),
        ("validate_versor_inverse", 1),
        ("validate_bivector_similitude", 1),
        ("validate_point_translation", 1),
        ("validate_sphere_dilation", 1),
        ("validate_plane_reflection", 1),
        ("validate_point_reflection", 1),
        ("validate_origin_reflection", 1),
        ("validate_point_inversion", 1),
        ("validate_circular_rotation", 1),
        ("validate_embed_euclidean_similitude", 1),
        ("validate_translation_from_points", 1),
        ("validate_dilation_about_arbitrary_center", 1),
        ("validate_scaled_rigid_body_motion", 1),
        ("validate_circle_reflection", 1),
        ("validate_rotation_around_point_2d", 1),
        ("validate_rotation_around_axis_3d", 1),
        ("validate_rotation_from_quaternion", 1),
        ("validate_motor_from_dual_quaternion", 1),
        ("validate_projection_on_plane", 1),
        ("validate_rejection_from_plane", 1),
        ("validate_point_plane_distance", 1),
        ("validate_contraction_consistency", 1),
        ("validate_circle_construction", 2),
        ("validate_point_pair_construction", 2),
        ("validate_line_construction", 2),
        ("validate_pga_translation", 1),
        ("validate_pga_rotation", 1),
        ("validate_pga_plane_reflection", 1),
        ("validate_pga_point_reflection", 1),
        ("validate_pga_line_reflection", 1),
        ("validate_pga_glide_reflection", 1),
        ("validate_pga_motor_to_align_planes", 1),
        ("validate_pga_screw_motion", 1),
        ("validate_pga_rotation_around_axis_3d", 1),
        ("validate_pga_motor_from_dual_quaternion", 1),
        ("validate_transversion", 1),
        ("validate_screw_motion", 1),
        ("validate_loxodromic_transformation", 1),
        ("validate_decoder_kind_consistency", 2),
        ("validate_decode_encode_symmetry", 2),
        ("validate_hyper_sphere_vs_round_decoder", 2),
    )

    def __init__(self, space_class=CanonicalCGaGeometricSpace, seed: int = 10, verbose: bool = False) -> None:
        self.space_class = space_class
        self.random_generator = CgaRandom(seed)
        self.verbose = verbose

    def _print(self, *args) -> None:
        if self.verbose:
            print(*args)

    def validate_all(self, min_n: int = 4, max_n: int = 14, repeats: int = 10) -> None:
        """C# ``ValidateAll`` (``n`` = conformal dimensions): stops at the first failed check."""
        for n in range(min_n, max_n + 1):
            space = self.get_geometric_space(n)
            for _ in range(repeats):
                for name, arity in self.CHECKS:
                    args = (space, n - 2) if arity == 1 else (space, space, n - 2)
                    getattr(self, name)(*args)

    def run(self, min_n: int = 4, max_n: int = 14, repeats: int = 10) -> list[tuple[int, str, str]]:
        """Runs every check and returns ``(n, check, error)`` for each failing check (first error only)."""
        failures = {}
        for n in range(min_n, max_n + 1):
            space = self.get_geometric_space(n)
            for _ in range(repeats):
                for name, arity in self.CHECKS:
                    if (n, name) in failures:
                        continue
                    args = (space, n - 2) if arity == 1 else (space, space, n - 2)
                    try:
                        getattr(self, name)(*args)
                    except Exception as ex:  # noqa: BLE001 - report every failure
                        frames = [f for f in traceback.extract_tb(ex.__traceback__) if f.name == name]
                        line = frames[-1].lineno if frames else -1
                        failures[(n, name)] = f"{type(ex).__name__} at line {line}: {ex}"
        return [(n, name, err) for (n, name), err in failures.items()]

    def get_geometric_space(self, n):
        return self.space_class.create(n - 2)

    def get_random_non_zero_vector(self, n, scale=1.0):
        vec = None
        while True:
            vec = self.random_generator.get_math_net_real_vector(n, scale)
            if not (_l2(vec) < 1e-6):
                break
        return vec

    def get_random_point(self, n):
        return self.random_generator.get_math_net_real_vector(n, 5.0)

    def get_random_squared_radius(self):
        return self.random_generator.next_double() * 10.0 + 0.1

    def validate_ipns_points(self, space, euclidean_dim):
        if not self.verbose:                        # B15: Witt blades have no *_text methods
            return
        vga_point_1 = self.random_generator.get_math_net_real_vector(euclidean_dim)
        ipns_point_1 = space.point(vga_point_1)
        vga_point_2 = self.random_generator.get_math_net_real_vector(euclidean_dim)
        ipns_point_2 = space.point(vga_point_2)
        self._print(ipns_point_1.ga_op(ipns_point_2).to_cga_epn_text())
        self._print()
        self._print(ipns_point_1.ga_op(ipns_point_2).to_cga_epn_latex())
        self._print()
        self._print(ipns_point_1.ga_op(ipns_point_2).to_cga_eoi_text())
        self._print()
        self._print(ipns_point_1.ga_op(ipns_point_2).to_cga_eoi_latex())
        self._print()

    def validate_cga_basis_vectors(self, space, euclidean_dim):
        eo = space.eo()
        ei = space.ei()
        eo_dot_eo = space.minkowski_space_base.inner_product(eo.to_vector(), eo.to_vector())
        check_approx(eo_dot_eo, 0.0, space.tolerances.geometric, 'e_o should be null')
        ei_dot_ei = space.minkowski_space_base.inner_product(ei.to_vector(), ei.to_vector())
        check_approx(ei_dot_ei, 0.0, space.tolerances.geometric, 'e_∞ should be null')
        eo_dot_ei = space.minkowski_space_base.inner_product(eo.to_vector(), ei.to_vector())
        check_approx(eo_dot_ei, -1.0, space.tolerances.geometric, 'e_o · e_∞ should be -1')

    def validate_cga_point_construction(self, space, euclidean_dim):
        p = self.get_random_point(euclidean_dim)
        cga_point = space.point(p)
        check_equal(cga_point.subspace_dimensions, 1, 'CGA point should be grade 1')
        euclidean_part = space.get_cga_euclidean_part(cga_point)
        extracted_point = euclidean_part.to_vector()
        for i in range(0, euclidean_dim):
            check_approx(extracted_point[i], p[i], space.tolerances.geometric, 'Euclidean part of CGA point should match original')

    def validate_cga_point_null_condition(self, space, euclidean_dim):
        p = self.get_random_point(euclidean_dim)
        cga_point = space.point(p)
        point_vector = cga_point.to_vector()
        norm_sq = space.minkowski_space_base.inner_product(point_vector, point_vector)
        check_approx(norm_sq, 0.0, space.tolerances.geometric * 10, 'CGA point should be a null vector')

    def validate_ipns_hyper_plane_construction(self, space, decoder, euclidean_dim):
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        distance = self.random_generator.next_double() * 5.0
        plane = space.hyper_plane_reflection(normal, distance)
        plane_blade = space.minkowski_space_base.vector(plane.reflection_vectors_matrix[:, 0])
        components = decoder.decode_ipns_hyper_plane(plane_blade)
        check_equal(components.kind, CGaBladeKind.FLAT, 'IPNS hyperplane should decode as Flat')
        check_approx(components.squared_radius, 0.0, space.tolerances.geometric, 'Flat should have zero radius')

    def validate_opns_hyper_plane_construction(self, space, decoder, euclidean_dim):
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        distance = self.random_generator.next_double() * 5.0
        ipns_plane = space.hyper_plane_reflection(normal, distance)
        ipns_blade = space.minkowski_space_base.vector(ipns_plane.reflection_vectors_matrix[:, 0])
        opns_plane = ipns_blade.ga_dual()
        components = decoder.decode_opns_hyper_plane(opns_plane)
        check_equal(components.kind, CGaBladeKind.FLAT, 'OPNS hyperplane should decode as Flat')

    def validate_hyper_plane_round_trip(self, space, decoder, euclidean_dim):
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        distance = self.random_generator.next_double() * 5.0
        ipns_plane = space.hyper_plane_reflection(normal, distance)
        ipns_blade = space.minkowski_space_base.vector(ipns_plane.reflection_vectors_matrix[:, 0])
        opns_plane = ipns_blade.ga_dual()
        ipns_components = decoder.decode_ipns_hyper_plane(ipns_blade)
        opns_components = decoder.decode_opns_hyper_plane(opns_plane)
        check_equal(ipns_components.kind, opns_components.kind)
        check_approx(ipns_components.get_weight(), opns_components.get_weight(), space.tolerances.geometric * 100)

    def validate_blade_classification(self, space, decoder, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        sphere = space.ipns_hyper_sphere(center, r_sq)
        check(decoder.is_round(sphere), 'Sphere should be Round')
        check(not (decoder.is_flat(sphere)), 'Sphere should not be Flat')
        check(not (decoder.is_tangent(sphere)), 'Sphere should not be Tangent')
        check(not (decoder.is_direction(sphere)), 'Sphere should not be Direction')
        point = space.ipns_hyper_sphere(center, 0.0)
        check(decoder.is_ipns_round(point), 'Point should be IPNS Round')
        direction = space.ei()
        dir_blade = direction.ga_op(space.euclidean_pseudoscalar())
        check(decoder.is_direction(dir_blade), 'Ei ∧ E should be Direction')

    def validate_direction_classification(self, space, euclidean_dim):
        decoder = space
        euclidean_dir = EuclideanQuadraticSpace.euclidean(euclidean_dim) .vector(self.random_generator.get_math_net_real_vector(euclidean_dim, 1))
        cga_dir = space.euclidean_subspace(euclidean_dir)
        direction = cga_dir.ga_op(space.ei())
        check(decoder.is_direction(direction), 'E ∧ e_∞ should be Direction')
        check(not (decoder.is_flat(direction)), 'Direction should not be Flat')
        check(not (decoder.is_round(direction)), 'Direction should not be Round')
        check(not (decoder.is_tangent(direction)), 'Direction should not be Tangent')
        inf_wedge_dir = space.ei().ga_op(direction)
        check_approx(inf_wedge_dir.magnitude_squared(), 0.0, space.tolerances.geometric * 100, '∞ ∧ (E ∧ ∞) should be zero')
        check(direction.contains(space.ei()), 'Direction should have non-zero e_∞ component')

    def validate_flat_classification(self, space, decoder, euclidean_dim):
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        distance = self.random_generator.next_double() * 5.0
        plane = space.hyper_plane_reflection(normal, distance)
        plane_blade = space.minkowski_space_base.vector(plane.reflection_vectors_matrix[:, 0])
        check(decoder.is_flat(plane_blade), 'Hyperplane should be Flat')
        check(not (decoder.is_direction(plane_blade)), 'Hyperplane should not be Direction')
        check(not (decoder.is_round(plane_blade)), 'Hyperplane should not be Round')
        check(not (decoder.is_tangent(plane_blade)), 'Hyperplane should not be Tangent')

    def validate_tangent_classification(self, space, decoder, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        point = space.point(center)
        euclidean_dir = EuclideanQuadraticSpace.euclidean(euclidean_dim).vector(self.random_generator.get_math_net_real_vector(euclidean_dim, 1))
        cga_dir = space.euclidean_subspace(euclidean_dir)
        tangent = point.ga_op(cga_dir)
        tangent.magnitude_squared()
        check_be_one_of(decoder.get_blade_kind(tangent), CGaBladeKind.TANGENT, CGaBladeKind.ROUND)

    def validate_attitude_extraction(self, space, decoder, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        sphere = space.ipns_hyper_sphere(center, r_sq)
        attitude = decoder.decode_ipns_hyper_sphere_vga_attitude(sphere)
        check_equal(attitude.subspace_dimensions, euclidean_dim, 'Sphere attitude should span full Euclidean space')

    def validate_weight_extraction(self, space, decoder, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        weight = self.random_generator.next_double() * 2.0 + 0.5
        sphere = space.ipns_hyper_sphere(center, r_sq, weight)
        decoded_weight = decoder.decode_ipns_hyper_sphere_weight(sphere)
        check_approx(decoded_weight, weight, space.tolerances.geometric * 10, 'Decoded weight should match input weight')

    def validate_center_extraction(self, space, decoder, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        sphere = space.ipns_hyper_sphere(center, r_sq)
        extracted_center = decoder.decode_ipns_hyper_sphere_center(sphere)
        for i in range(0, euclidean_dim):
            check_approx(extracted_center[i], center[i], space.tolerances.geometric * 10, 'Extracted center should match input center')

    def validate_radius_extraction(self, space, decoder, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        real_sphere = space.ipns_hyper_sphere(center, r_sq)
        decoded_r_sq = decoder.decode_ipns_hyper_sphere_squared_radius(real_sphere)
        check_approx(decoded_r_sq, r_sq, space.tolerances.geometric * 100, 'Real sphere radius should decode correctly')
        imag_r_sq = -self.get_random_squared_radius()
        imag_sphere = space.ipns_hyper_sphere(center, imag_r_sq)
        decoded_imag_r_sq = decoder.decode_ipns_hyper_sphere_squared_radius(imag_sphere)
        check_approx(decoded_imag_r_sq, imag_r_sq, space.tolerances.geometric * 100, 'Imaginary sphere radius should decode correctly')
        point_sphere = space.ipns_hyper_sphere(center, 0.0)
        decoded_point_r_sq = decoder.decode_ipns_hyper_sphere_squared_radius(point_sphere)
        check_approx(decoded_point_r_sq, 0.0, space.tolerances.geometric, 'Point sphere should have zero radius')

    def validate_translation_versor(self, space, euclidean_dim):
        translation = self.random_generator.get_math_net_real_vector(euclidean_dim, 3.0)
        translator = space.translation(translation)
        check_equal((translator.count % 2), 0, 'Translation should be even versor')
        check_approx(translator.scaling_factor, 1.0, space.tolerances.geometric, 'Translation should preserve scale')

    def validate_rotation_versor(self, space, euclidean_dim):
        if euclidean_dim < 2:
            return
        if euclidean_dim not in (2, 3):
            return                                  # B14: no draw consumed when nothing is checked
        angle = _rad(self.random_generator.next_double() * math.pi * 2)
        if euclidean_dim == 2:
            rotor = space.euclidean_rotation_2d(angle)
            check_equal((rotor.count % 2), 0, '2D rotation should be even versor')
            check_approx(rotor.scaling_factor, 1.0, space.tolerances.geometric, 'Rotation should preserve scale')
        elif euclidean_dim == 3:
            axis = _v(0, 0, 1)
            rotor = space.euclidean_rotation_3d(axis, angle)
            check_equal((rotor.count % 2), 0, '3D rotation should be even versor')
            check_approx(rotor.scaling_factor, 1.0, space.tolerances.geometric, 'Rotation should preserve scale')

    def validate_versor_composition(self, space, euclidean_dim):
        t_1 = self.random_generator.get_math_net_real_vector(euclidean_dim, 2.0)
        t_2 = self.random_generator.get_math_net_real_vector(euclidean_dim, 2.0)
        translator_1 = space.translation(t_1)
        translator_2 = space.translation(t_2)
        composed = translator_1.compose(translator_2)
        check((composed) is not None)
        check_equal((composed.count % 2), 0, 'Composed translation should be even versor')

    def validate_versor_inverse(self, space, euclidean_dim):
        translation = self.random_generator.get_math_net_real_vector(euclidean_dim, 2.0)
        translator = space.translation(translation)
        inverse = translator.get_inverse()
        check((inverse) is not None)
        identity = translator.compose(inverse)
        check_approx(identity.scaling_factor, 1.0, space.tolerances.geometric * 10, 'V * V^(-1) should have unit scale')

    def validate_musical_isomorphism(self, space, euclidean_dim):
        musical_iso = space.musical_isomorphism()
        check((musical_iso) is not None)
        ei = space.ei()
        eo = space.eo()
        mapped_ei = np.array(ei.to_vector(), dtype=float)
        mapped_ei[:] = musical_iso.map_vector(ei.to_vector())
        expected_ei_map = eo.to_vector() * -1.0
        for i in range(0, space.minkowski_space_base.dimensions):
            check_approx(mapped_ei[i], expected_ei_map[i], space.tolerances.geometric * 100, f"Musical isomorphism should map e_∞ to -e_o [{i}]")
        mapped_eo = np.array(eo.to_vector(), dtype=float)
        mapped_eo[:] = musical_iso.map_vector(eo.to_vector())
        expected_eo_map = ei.to_vector() * -1.0
        for i in range(0, space.minkowski_space_base.dimensions):
            check_approx(mapped_eo[i], expected_eo_map[i], space.tolerances.geometric * 100, f"Musical isomorphism should map e_o to -e_∞ [{i}]")

    def validate_embed_euclidean_similitude(self, space, euclidean_dim):
        if euclidean_dim < 2:
            return
        euclidean_space = EuclideanQuadraticSpace.euclidean(euclidean_dim)
        angle = _rad(self.random_generator.next_double() * math.pi)
        rotation_matrix = _dense(euclidean_dim, euclidean_dim)
        for i in range(0, euclidean_dim):
            rotation_matrix[i, i] = 1.0
        if euclidean_dim >= 2:
            rotation_matrix[0, 0] = angle.cos_value
            rotation_matrix[0, 1] = -angle.sin_value
            rotation_matrix[1, 0] = angle.sin_value
            rotation_matrix[1, 1] = angle.cos_value
        euclidean_similitude = euclidean_space.similitude_from_similarity_matrix(rotation_matrix)
        cga_similitude = space.euclidean_similitude(euclidean_similitude)
        check((cga_similitude) is not None)
        check_approx(cga_similitude.scaling_factor, euclidean_similitude.scaling_factor, space.tolerances.geometric, 'Scaling factor should be preserved')
        origin = _dense(euclidean_dim)
        cga_origin = space.point(origin)
        mapped_origin = np.array(cga_origin.to_vector(), dtype=float)
        mapped_origin[:] = cga_similitude.map_vector(cga_origin.to_vector())
        null_check = space.minkowski_space_base.inner_product(mapped_origin, mapped_origin)
        check_approx(null_check, 0.0, space.tolerances.geometric * 100, 'Embedded rotation should preserve null structure')
        mapped_origin_euclidean = _sub_vector(mapped_origin, 0, euclidean_dim)
        for i in range(0, euclidean_dim):
            check_approx(mapped_origin_euclidean[i], 0.0, space.tolerances.geometric * 100, f"Embedded rotation should fix origin [{i}]")

    def validate_translation_from_points(self, space, euclidean_dim):
        from_point = self.get_random_point(euclidean_dim)
        to_point = self.get_random_point(euclidean_dim)
        translator = space.translation_from_points(from_point, to_point)
        check((translator) is not None)
        cga_from = space.point(from_point)
        mapped = np.array(cga_from.to_vector(), dtype=float)
        mapped[:] = translator.map_vector(cga_from.to_vector())
        mapped_euclidean = _sub_vector(mapped, 0, euclidean_dim)
        for i in range(0, euclidean_dim):
            check_approx(mapped_euclidean[i], to_point[i], space.tolerances.geometric * 100, f"Translation should map fromPoint to toPoint [{i}]")

    def validate_dilation_about_arbitrary_center(self, space, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        scale = self.random_generator.next_double() * 2.0 + 0.5
        r_sq = self.get_random_squared_radius()
        sphere = space.ipns_hyper_sphere(center, r_sq)
        dilator = space.dilation(scale, center)
        mapped_sphere = dilator.map_subspace(sphere)
        check((mapped_sphere) is not None)
        decoder = space
        components = decoder.decode_ipns_hyper_sphere(mapped_sphere)
        for i in range(0, euclidean_dim):
            check_approx(components.center[i], center[i], space.tolerances.geometric * 100, f"Dilation center should be preserved [{i}]")
        expected_r_sq = r_sq * scale * scale
        check_approx(components.squared_radius, expected_r_sq, space.tolerances.geometric * 100, 'Radius should scale by factor squared about arbitrary center')

    def validate_contraction_consistency(self, space, euclidean_dim):
        if euclidean_dim < 2:
            return
        p_1 = space.point(self.get_random_point(euclidean_dim))
        p_2 = space.point(self.get_random_point(euclidean_dim))
        p_3 = space.point(self.get_random_point(euclidean_dim))
        left_contraction = p_1.left_contraction(p_2)
        right_contraction = p_1.right_contraction(p_2)
        inner_product = space.minkowski_space_base.inner_product(p_1.to_vector(), p_2.to_vector())
        check_equal(left_contraction.subspace_dimensions, 0, 'Left contraction of vectors should be scalar')
        check_equal(right_contraction.subspace_dimensions, 0, 'Right contraction of vectors should be scalar')
        check_approx(left_contraction.weight, inner_product, space.tolerances.geometric * 100, 'Left contraction of vectors should equal inner product')
        ab = p_1.ga_op(p_2)
        abc_left = ab.left_contraction(p_3)
        b_c = p_2.left_contraction(p_3)
        a_bc = p_1.left_contraction(b_c)
        check_equal(abc_left.subspace_dimensions, a_bc.subspace_dimensions, 'Contraction associativity should preserve grade')
        check_approx(abc_left.weight, a_bc.weight, space.tolerances.geometric * 100, 'Left contraction should be associative: (a∧b)⌋c = a⌋(b⌋c)')

    def validate_bivector_similitude(self, space, euclidean_dim):
        if euclidean_dim < 2:
            return
        bivector_basis = _dense(space.minkowski_space_base.dimensions, 2)
        bivector_basis[0, 0] = 1.0
        bivector_basis[1, 1] = 1.0
        bivector = space.minkowski_space_base.subspace(bivector_basis)
        angle = _rad(self.random_generator.next_double() * math.pi)
        scaled_bivector = bivector.times(angle.radians_value)
        similitude = space.minkowski_space_base.similitude_from_bivector(scaled_bivector)
        check((similitude) is not None)
        check_approx(similitude.scaling_factor, 1.0, space.tolerances.geometric, 'Bivector rotation should preserve scale')
        check_equal((similitude.count % 2), 0, 'Bivector rotation should be even versor')
        origin = _dense(euclidean_dim)
        cga_origin = space.point(origin)
        mapped_origin = np.array(cga_origin.to_vector(), dtype=float)
        mapped_origin[:] = similitude.map_vector(cga_origin.to_vector())
        null_check = space.minkowski_space_base.inner_product(mapped_origin, mapped_origin)
        check_approx(null_check, 0.0, space.tolerances.geometric * 100, 'Bivector rotation should preserve null structure')

    def validate_projection_on_plane(self, space, euclidean_dim):
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        distance = self.random_generator.next_double() * 3.0
        point = self.get_random_point(euclidean_dim)
        plane_versor = space.hyper_plane_reflection(normal, distance)
        plane_normal = plane_versor.reflection_vectors_matrix[:, 0]
        plane_blade = space.minkowski_space_base.vector(plane_normal)
        # C# projects the CGA point onto the 1-D span of π and subtracts an n-vector from the (n+2)-vector,
        # which throws in Math.NET. The foot point of `point` on the plane is the intended projection.
        projected = space.decode_ipns_flat_center(plane_blade, point)
        dot = _dot(normal, projected) - distance
        check_approx(dot, 0.0, space.tolerances.geometric * 100, 'Projected point should lie on plane')

    def validate_rejection_from_plane(self, space, euclidean_dim):
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        point = self.get_random_point(euclidean_dim)
        plane_blade = space.minkowski_space_base.vector(normal)
        cga_point = space.point(point)
        rejected = plane_blade.reject_vector(cga_point.to_vector())
        euclidean_rejected = _sub_vector(rejected, 0, euclidean_dim)
        dot = _dot(normal, euclidean_rejected)
        check_approx(dot, 0.0, space.tolerances.geometric * 100, 'Rejection should be orthogonal to plane normal')

    def validate_point_plane_distance(self, space, euclidean_dim):
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        normal = normal / _l2(normal)  # C# omits this; n·(δn) = δ needs a unit normal
        distance = self.random_generator.next_double() * 3.0 + 1.0
        point_on_plane = normal * distance
        plane_versor = space.hyper_plane_reflection(normal, distance)   # B17: unused point/expr dropped
        dist_check = _dot(normal, point_on_plane) - distance
        check_approx(dist_check, 0.0, space.tolerances.geometric * 10, 'Constructed point should lie on plane')

    def validate_circle_construction(self, space, decoder, euclidean_dim):
        if euclidean_dim < 3:
            return
        center = self.get_random_point(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        normal = normal / _l2(normal)
        sphere = space.ipns_hyper_sphere(center, r_sq)
        plane = space.hyper_plane_reflection(normal, _dot(center, normal))
        plane_blade = space.minkowski_space_base.vector(plane.reflection_vectors_matrix[:, 0])
        circle = sphere.ga_op(plane_blade)
        check((circle) is not None)
        check_equal(circle.subspace_dimensions, 2, 'Circle should have grade 2 in IPNS')
        components = decoder.decode_ipns_round(circle)
        check_equal(components.kind, CGaBladeKind.ROUND)
        check_approx(components.squared_radius, r_sq, space.tolerances.geometric * 100)
        for i in range(0, euclidean_dim):
            check_approx(components.center[i], center[i], space.tolerances.geometric * 100)

    def validate_point_pair_construction(self, space, decoder, euclidean_dim):
        p_1 = self.get_random_point(euclidean_dim)
        p_2 = self.get_random_point(euclidean_dim)
        while _l2((p_1 - p_2)) < 1e-3:
            p_2 = self.get_random_point(euclidean_dim)
        cp_1 = space.point(p_1)
        cp_2 = space.point(p_2)
        opns_point_pair = cp_1.ga_op(cp_2)
        check_equal(opns_point_pair.subspace_dimensions, 2, 'OPNS point pair should have grade 2')
        components = decoder.decode_opns_round(opns_point_pair)
        check_equal(components.kind, CGaBladeKind.ROUND, 'Point pair should decode as Round')
        expected_dist_sq = _dot((p_1 - p_2), p_1 - p_2)
        expected_radius_sq = expected_dist_sq / 4.0
        check_approx(components.squared_radius, expected_radius_sq, space.tolerances.geometric * 100, 'Point pair squared radius should equal (distance/2)^2')
        endpoints = components.get_point_pair_endpoints()
        check((endpoints[0]) is not None)
        check((endpoints[1]) is not None)
        dist_1 = _l2((endpoints[0] - p_1)) + _l2((endpoints[1] - p_2))
        dist_2 = _l2((endpoints[0] - p_2)) + _l2((endpoints[1] - p_1))
        check_approx(min(dist_1, dist_2), 0.0, space.tolerances.geometric * 100, 'Decoded endpoints should match input points')

    def validate_line_construction(self, space, decoder, euclidean_dim):
        point = self.get_random_point(euclidean_dim)
        direction = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        direction = direction / _l2(direction)
        cga_point = space.point(point)
        euclidean_dir = EuclideanQuadraticSpace.euclidean(euclidean_dim).vector(direction)
        cga_dir = space.euclidean_subspace(euclidean_dir)
        line = cga_point.ga_op(cga_dir).ga_op(space.ei())
        check((line) is not None)
        check_equal(line.subspace_dimensions, 3, 'Line should have grade 3')
        components = decoder.decode_opns_flat(line)
        check_equal(components.kind, CGaBladeKind.FLAT)

    def validate_pga_translation(self, space, euclidean_dim):
        translation = self.random_generator.get_math_net_real_vector(euclidean_dim, 2.0)
        pga_translator = space.pga_translation(translation)
        check((pga_translator) is not None)
        check_equal((pga_translator.count % 2), 0, 'PGA translation should be even versor')

    def validate_pga_rotation(self, space, euclidean_dim):
        if euclidean_dim < 2:
            return
        angle = _rad(self.random_generator.next_double() * math.pi)
        if euclidean_dim == 2:
            point = _v(self.random_generator.next_double(), self.random_generator.next_double())
            pga_rotor = space.pga_euclidean_rotation_around_point_2d(point, angle)
            check((pga_rotor) is not None)

    def validate_pga_plane_reflection(self, space, euclidean_dim):
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        distance = self.random_generator.next_double() * 3.0
        pga_reflector = space.pga_hyper_plane_reflection(normal, distance)
        check((pga_reflector) is not None)
        check_equal((pga_reflector.count % 2), 1, 'PGA plane reflection should be odd versor')

    def validate_transversion(self, space, euclidean_dim):
        transversion_vector = self.random_generator.get_math_net_real_vector(euclidean_dim, 2.0)
        transversor = space.transversion(transversion_vector)
        check((transversor) is not None)
        check_equal((transversor.count % 2), 0, 'Transversion should be even versor')

    def validate_decoder_kind_consistency(self, space, decoder, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        ipns_sphere = space.ipns_hyper_sphere(center, r_sq)
        kind = decoder.get_blade_kind(ipns_sphere)
        if kind == CGaBladeKind.ROUND:
            check(decoder.is_round(ipns_sphere))
            check(not (decoder.is_flat(ipns_sphere)))
            check(not (decoder.is_direction(ipns_sphere)))
            check(not (decoder.is_tangent(ipns_sphere)))
        opns_sphere = ipns_sphere.ga_undual()
        check_equal(decoder.get_ipns_blade_kind(ipns_sphere), decoder.get_opns_blade_kind(opns_sphere), 'IPNS and OPNS should have corresponding kinds')

    def validate_decode_encode_symmetry(self, space, decoder, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        ipns_sphere = space.ipns_hyper_sphere(center, r_sq)
        components = decoder.decode_ipns_hyper_sphere(ipns_sphere)
        reconstructed = components.get_ipns_round_blade()
        re_components = decoder.decode_ipns_round(reconstructed)
        check_equal(re_components.kind, components.kind, 'Kind should be preserved')
        check_approx(re_components.squared_radius, components.squared_radius, space.tolerances.geometric * 100, 'Radius should be preserved')
        for i in range(0, euclidean_dim):
            check_approx(re_components.center[i], components.center[i], space.tolerances.geometric * 100, 'Center should be preserved')
        reconstructed_vector = reconstructed.to_vector()
        original_vector = ipns_sphere.to_vector()
        scale_ratio = 0.0
        for i in range(0, len(original_vector)):
            if abs(original_vector[i]) > space.tolerances.zero:
                scale_ratio = reconstructed_vector[i] / original_vector[i]
                break
        for i in range(0, len(original_vector)):
            if abs(original_vector[i]) > space.tolerances.zero:
                ratio = reconstructed_vector[i] / original_vector[i]
                check_approx(ratio, scale_ratio, space.tolerances.geometric * 100, f"Reconstructed vector component [{i}] should be proportional to original")

    def validate_hyper_sphere_vs_round_decoder(self, space, decoder, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        sphere = space.ipns_hyper_sphere(center, r_sq)
        hyper_sphere_components = decoder.decode_ipns_hyper_sphere(sphere)
        round_components = decoder.decode_ipns_round(sphere)
        check_equal(hyper_sphere_components.kind, round_components.kind, 'Specialized and general decoder should agree on kind')
        check_approx(hyper_sphere_components.squared_radius, round_components.squared_radius, space.tolerances.geometric * 100, 'Decoders should agree on radius')
        for i in range(0, euclidean_dim):
            check_approx(hyper_sphere_components.center[i], round_components.center[i], space.tolerances.geometric * 100, 'Decoders should agree on center')

    def validate_point_translation(self, space, euclidean_dim):
        p = self.random_generator.get_math_net_real_vector(euclidean_dim, 1) * self.random_generator.get_float_64(-10, 10)
        t = self.random_generator.get_math_net_real_vector(euclidean_dim, 1) * self.random_generator.get_float_64(-10, 10)
        q = p + t
        cga_q = space.translation(t).map_subspace(space.point(p))
        cga_qeo_scalar = cga_q.get_cga_vector_eo_scalar()
        check_equal(cga_q.grade, 1, 'Expecting grade 1 blade')
        check((cga_qeo_scalar) > (1e-8))
        q_1 = _trim_end(cga_q.to_vector(), 2) / cga_qeo_scalar
        p_1 = q_1 - t
        check(_near0((q_1 - q), 1e-8), 'Translation result mismatch')
        check(_near0((p_1 - p), 1e-8), 'Translation result mismatch')

    def validate_sphere_dilation(self, space, euclidean_dim):
        origin_center = _dense(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        scale = self.random_generator.next_double() * 2.0 + 0.5
        origin_sphere = space.ipns_hyper_sphere(origin_center, r_sq)
        dilator = space.scaling(scale)
        mapped_origin_sphere = dilator.map_subspace(origin_sphere)
        check((mapped_origin_sphere) is not None)
        check_equal(mapped_origin_sphere.subspace_dimensions, origin_sphere.subspace_dimensions, 'Dilation should preserve grade')
        decoder = space
        origin_components = decoder.decode_ipns_hyper_sphere(mapped_origin_sphere)
        expected_r_sq = r_sq * scale * scale
        check_approx(origin_components.squared_radius, expected_r_sq, space.tolerances.geometric * 100, 'Dilated sphere radius should scale by factor squared')
        for i in range(0, euclidean_dim):
            check_approx(origin_components.center[i], 0.0, space.tolerances.geometric * 100, 'Origin-centered sphere should remain centered at origin after dilation')
        off_center = self.get_random_point(euclidean_dim)
        off_center_sphere = space.ipns_hyper_sphere(off_center, r_sq)
        mapped_off_center_sphere = dilator.map_subspace(off_center_sphere)
        off_center_components = decoder.decode_ipns_hyper_sphere(mapped_off_center_sphere)
        check_approx(off_center_components.squared_radius, expected_r_sq, space.tolerances.geometric * 100, 'Off-center dilated sphere radius should also scale by factor squared')
        expected_center = off_center * scale
        for i in range(0, euclidean_dim):
            check_approx(off_center_components.center[i], expected_center[i], space.tolerances.geometric * 100, 'Off-center sphere center should scale from origin')

    def validate_plane_reflection(self, space, euclidean_dim):
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        normal = normal / _l2(normal)
        distance = self.random_generator.next_double() * 3.0
        point = self.get_random_point(euclidean_dim)
        reflector = space.hyper_plane_reflection(normal, distance)
        cga_point = space.point(point)
        reflected = np.array(cga_point.to_vector(), dtype=float)
        reflected[:] = reflector.map_vector(cga_point.to_vector())
        null_check = space.minkowski_space_base.inner_product(reflected, reflected)
        check_approx(null_check, 0.0, space.tolerances.geometric * 100, 'Reflected point should remain null')
        reflected_euclidean = _sub_vector(reflected, 0, euclidean_dim)
        midpoint = (point + reflected_euclidean) / 2.0
        mid_plane_dist = _dot(normal, midpoint)
        check_approx(mid_plane_dist, distance, space.tolerances.geometric * 100, 'Midpoint of original and reflected point should lie on reflection plane')
        diff = reflected_euclidean - point
        diff_proj_normal = _dot(diff, normal) * normal
        diff_perp = diff - diff_proj_normal
        check_approx(_l2(diff_perp), 0.0, space.tolerances.geometric * 100, 'Reflection displacement should be parallel to plane normal')

    def validate_point_inversion(self, space, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        r_sq = self.get_random_squared_radius()
        point = self.get_random_point(euclidean_dim)
        while _l2((point - center)) < 1e-3:
            point = self.get_random_point(euclidean_dim)
        inversion = space.spherical_inversion(center, r_sq)
        cga_point = space.point(point)
        inverted = np.array(cga_point.to_vector(), dtype=float)
        inverted[:] = inversion.map_vector(cga_point.to_vector())
        # relative to |v|²: the inversion rescales the weight (C# uses an absolute tolerance)
        null_check = space.minkowski_space_base.inner_product(inverted, inverted) / max(1.0, _dot(inverted, inverted))
        check_approx(null_check, 0.0, space.tolerances.geometric * 100, 'Inverted point should remain null')
        # C# reads the Euclidean rows without dividing by the e_o weight, which the inversion rescales.
        inverted_euclidean = _sub_vector(inverted, 0, euclidean_dim) / (inverted[-1] - inverted[-2])
        original_dist = _l2((point - center))
        inverted_dist = _l2((inverted_euclidean - center))
        expected_inverted_dist = r_sq / original_dist
        check_approx(inverted_dist, expected_inverted_dist, space.tolerances.geometric * 100, 'Inverted point distance from center should follow inversion formula')

    def validate_point_reflection(self, space, euclidean_dim):
        center = self.get_random_point(euclidean_dim)
        target = self.get_random_point(euclidean_dim)
        reflector = space.point_reflection(center)
        cga_target = space.point(target)
        reflected = np.array(cga_target.to_vector(), dtype=float)
        reflected[:] = reflector.map_vector(cga_target.to_vector())
        null_check = space.minkowski_space_base.inner_product(reflected, reflected)
        check_approx(null_check, 0.0, space.tolerances.geometric * 100, 'Reflected point should remain null')
        reflected_euclidean = _sub_vector(reflected, 0, euclidean_dim)
        midpoint = (target + reflected_euclidean) / 2.0
        for i in range(0, euclidean_dim):
            check_approx(midpoint[i], center[i], space.tolerances.geometric * 100, f"Center should be midpoint of point and its point reflection [{i}]")

    def validate_origin_reflection(self, space, euclidean_dim):
        reflector = space.origin_reflection()
        point_1 = self.get_random_point(euclidean_dim)
        p = space.point(point_1)
        q = reflector.map_subspace(p)
        q /= q.get_cga_vector_eo_scalar()
        point_2 = space.get_cga_euclidean_part(q)
        # B16: ndarray + ndarray. The old `point_1 + point_2` hit NumPy's sequence
        # protocol on the subspace and only "passed" when the sum was the zero blade.
        point_2 = np.asarray(point_2.to_vector(), dtype=float)[:euclidean_dim]
        check(_near0(point_1 + point_2,))

    def validate_circular_rotation(self, space, euclidean_dim):
        if euclidean_dim < 3:
            return
        center = self.get_random_point(euclidean_dim)
        radius = math.sqrt(self.get_random_squared_radius())
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        angle = _rad(self.random_generator.next_double() * math.pi)
        rotor = space.circular_rotation(center, radius, normal, angle)
        check((rotor) is not None)
        check_equal((rotor.count % 2), 0, 'Circular rotation should be an even versor')
        # C# checks that the circle's centre is fixed, but the centre is not on the rotation axis. The
        # fixed set of the rotation is the circle itself (sphere ∩ plane), so a point on it is checked.
        unit = normal / _l2(normal)
        t = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        t = t - _dot(t, unit) * unit
        on_circle = center + radius * t / _l2(t)
        cga_center = space.point(on_circle)
        mapped_center = np.array(cga_center.to_vector(), dtype=float)
        mapped_center[:] = rotor.map_vector(cga_center.to_vector())
        mapped_center_euclidean = _sub_vector(mapped_center, 0, euclidean_dim) / (mapped_center[-1] - mapped_center[-2])
        for i in range(0, euclidean_dim):
            check_approx(mapped_center_euclidean[i], on_circle[i], space.tolerances.geometric * 100, f"Circular rotation should preserve points on its axis [{i}]")

    def validate_scaled_rigid_body_motion(self, space, euclidean_dim):
        if euclidean_dim < 2:
            return
        scale = self.random_generator.next_double() * 2.0 + 0.5
        translation = self.random_generator.get_math_net_real_vector(euclidean_dim, 2.0)
        angle = _rad(self.random_generator.next_double() * math.pi)
        plane_normal_1 = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        plane_normal_1 = plane_normal_1 / _l2(plane_normal_1)
        plane_normal_2 = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        plane_normal_2 = plane_normal_2 - _dot(plane_normal_2, plane_normal_1) * plane_normal_1
        plane_normal_2 = plane_normal_2 / _l2(plane_normal_2)
        rotation_plane = EuclideanQuadraticSpace.euclidean(euclidean_dim) .subspace(_columns(plane_normal_1, plane_normal_2))
        trs = space.scaled_rigid_body_motion(scale, translation, rotation_plane, 0.0, angle)
        check((trs) is not None)
        point = self.get_random_point(euclidean_dim)
        cga_point = space.point(point)
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = trs.map_vector(cga_point.to_vector())
        null_check = space.minkowski_space_base.inner_product(mapped, mapped)
        check_approx(null_check, 0.0, space.tolerances.geometric * 100, 'TRS should preserve null structure of CGA points')

    def validate_circle_reflection(self, space, euclidean_dim):
        if euclidean_dim < 3:
            return
        sphere_center = self.get_random_point(euclidean_dim)
        sphere_r_sq = self.get_random_squared_radius()
        plane_normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        plane_normal = plane_normal / _l2(plane_normal)
        plane_dist = _dot(sphere_center, plane_normal)
        plane_bivector = EuclideanQuadraticSpace .euclidean(euclidean_dim) .vector(plane_normal).ga_undual()
        circle_reflector = space.circle_reflection(sphere_center, sphere_r_sq, plane_bivector, plane_dist)
        check((circle_reflector) is not None)
        point = self.get_random_point(euclidean_dim)
        cga_point = space.point(point)
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = circle_reflector.map_vector(cga_point.to_vector())
        # relative to |v|²: the reflection rescales the weight (C# uses an absolute tolerance)
        null_check = space.minkowski_space_base.inner_product(mapped, mapped) / max(1.0, _dot(mapped, mapped))
        check_approx(null_check, 0.0, space.tolerances.geometric * 200, 'Circle reflection should preserve null structure')

    def validate_rotation_around_point_2d(self, space, euclidean_dim):
        if euclidean_dim != 2:
            return
        center = _v(self.random_generator.next_double() * 5.0, self.random_generator.next_double() * 5.0)
        angle = _rad(self.random_generator.next_double() * math.pi * 2)
        rotor = space.euclidean_rotation_around_point_2d(center, angle)
        check((rotor) is not None)
        check_equal((rotor.count % 2), 0, 'Should be even versor')
        cga_center = space.point(np.array([center[0], center[1]]))
        mapped = np.array(cga_center.to_vector(), dtype=float)
        mapped[:] = rotor.map_vector(cga_center.to_vector())
        mapped_euclidean = _sub_vector(mapped, 0, 2)
        check_approx(mapped_euclidean[0], center[0], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[1], center[1], space.tolerances.geometric * 100)

    def validate_rotation_around_axis_3d(self, space, euclidean_dim):
        if euclidean_dim != 3:
            return
        axis_point = _v(self.random_generator.next_double() * 5.0, self.random_generator.next_double() * 5.0, self.random_generator.next_double() * 5.0)
        axis_dir = _v(0, 0, 1)
        angle = _rad(self.random_generator.next_double() * math.pi * 2)
        rotor = space.euclidean_rotation_around_axis_3d(axis_point, axis_dir, angle)
        check((rotor) is not None)
        check_equal((rotor.count % 2), 0, 'Should be even versor')
        test_point = axis_point + 2.0 * axis_dir
        cga_point = space.point(np.array([test_point[0], test_point[1], test_point[2]]))
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = rotor.map_vector(cga_point.to_vector())
        mapped_euclidean = _sub_vector(mapped, 0, 3)
        check_approx(mapped_euclidean[0], test_point[0], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[1], test_point[1], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[2], test_point[2], space.tolerances.geometric * 100)

    def validate_rotation_from_quaternion(self, space, euclidean_dim):
        if euclidean_dim != 3:
            return
        quaternion = _normalized(_quat(self.random_generator.next_double(), self.random_generator.next_double(), self.random_generator.next_double(), self.random_generator.next_double()))
        rotor = space.euclidean_rotation_from_quaternion_3d(quaternion)
        check((rotor) is not None)
        check_equal((rotor.count % 2), 0, 'Should be even versor')
        origin = _dense(3)
        cga_origin = space.point(origin)
        mapped = np.array(cga_origin.to_vector(), dtype=float)
        mapped[:] = rotor.map_vector(cga_origin.to_vector())
        null_check = space.minkowski_space_base.inner_product(mapped, mapped)
        check_approx(null_check, 0.0, space.tolerances.geometric * 100)

    def validate_motor_from_dual_quaternion(self, space, euclidean_dim):
        if euclidean_dim != 3:
            return
        rotation = _normalized(_quat(1, 0, 0, 0))
        translation = _v(1, 2, 3)
        dual_quaternion = DualQuaternion.from_translation_rotation(translation, rotation)
        motor = space.motor_from_dual_quaternion_3d(dual_quaternion)
        check((motor) is not None)
        point = np.array([0.0, 0.0, 0.0])
        cga_point = space.point(point)
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = motor.map_vector(cga_point.to_vector())
        dim = space.minkowski_space_base.dimensions
        eo_scalar = mapped[dim - 1] - mapped[dim - 2]
        mapped_euclidean = _sub_vector(mapped, 0, 3) / eo_scalar
        check_approx(mapped_euclidean[0], 1.0, space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[1], 2.0, space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[2], 3.0, space.tolerances.geometric * 100)

    def validate_screw_motion(self, space, euclidean_dim):
        if euclidean_dim != 3:  # C#: `< 3`, but screw_motion_3d throws for n > 3
            return
        axis_point = _v(self.random_generator.next_double(), self.random_generator.next_double(), self.random_generator.next_double())
        axis_dir = _v(0, 0, 1)
        angle = _rad(self.random_generator.next_double() * math.pi)
        distance = self.random_generator.next_double() * 2.0
        screw = space.screw_motion_3d(axis_point, axis_dir, angle, distance)
        check((screw) is not None)
        check_equal((screw.count % 2), 0, 'Screw motion should be even versor')
        test_point = axis_point + 1.0 * axis_dir
        cga_point = space.point(np.array([test_point[0], test_point[1], test_point[2]]))
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = screw.map_vector(cga_point.to_vector())
        mapped_euclidean = _sub_vector(mapped, 0, 3)
        expected_z = test_point[2] + distance
        check_approx(mapped_euclidean[0], test_point[0], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[1], test_point[1], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[2], expected_z, space.tolerances.geometric * 100)

    def validate_loxodromic_transformation(self, space, euclidean_dim):
        source_point = self.get_random_point(euclidean_dim)
        sink_point = self.get_random_point(euclidean_dim)
        factor = self.random_generator.next_double() * 2.0
        loxodromic = space.loxodromic_transformation(source_point, sink_point, factor)
        check((loxodromic) is not None)
        test_point = self.get_random_point(euclidean_dim)
        cga_point = space.point(test_point)
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = loxodromic.map_vector(cga_point.to_vector())
        null_check = space.minkowski_space_base.inner_product(mapped, mapped)
        check_approx(null_check, 0.0, space.tolerances.geometric * 100, 'Loxodromic transformation should preserve null structure')

    def validate_dilation_versor(self, space, euclidean_dim):
        scale = self.random_generator.next_double() * 3.0 + 0.5
        dilator = space.scaling(scale)
        check_equal((dilator.count % 2), 0, 'Dilation should be even versor')
        point = self.get_random_point(euclidean_dim)
        original_dist = _l2(point)
        if original_dist > 1e-6:
            cga_point = space.point(point)
            mapped = np.array(cga_point.to_vector(), dtype=float)
            mapped[:] = dilator.map_vector(cga_point.to_vector())
            n = space.minkowski_space_base.dimensions
            eo_coeff = mapped[n - 1] - mapped[n - 2]
            if abs(eo_coeff) > space.tolerances.zero:
                mapped_euclidean = _sub_vector(mapped, 0, euclidean_dim) / eo_coeff
                mapped_dist = _l2(mapped_euclidean)
                expected_dist = original_dist * scale
                check_approx(mapped_dist, expected_dist, space.tolerances.geometric * 100, 'Dilation should scale distance from origin by the scale factor')

    def validate_pga_point_reflection(self, space, euclidean_dim):
        point = self.get_random_point(euclidean_dim)
        cga_point = space.point(point)
        reflector = space.pga_point_reflection(point)
        reflected = np.array(cga_point.to_vector(), dtype=float)
        reflected[:] = reflector.map_vector(cga_point.to_vector())
        null_check = space.minkowski_space_base.inner_product(reflected, reflected)
        check_approx(null_check, 0.0, space.tolerances.geometric * 100, 'PGA point reflection should preserve null structure')
        reflected_euclidean = _sub_vector(reflected, 0, euclidean_dim)
        for i in range(0, euclidean_dim):
            check_approx(reflected_euclidean[i], point[i], space.tolerances.geometric * 100, f"PGA point reflection should fix the center point [{i}]")
        offset = self.random_generator.get_math_net_real_vector(euclidean_dim, 1.0)
        nearby_point = point + offset
        cga_nearby = space.point(nearby_point)
        reflected_nearby = np.array(cga_nearby.to_vector(), dtype=float)
        reflected_nearby[:] = reflector.map_vector(cga_nearby.to_vector())
        reflected_nearby_euclidean = _sub_vector(reflected_nearby, 0, euclidean_dim)
        expected_nearby = point * 2.0 - nearby_point  # C#: point * 2 - offset (that is 2p - x + p)
        for i in range(0, euclidean_dim):
            check_approx(reflected_nearby_euclidean[i], expected_nearby[i], space.tolerances.geometric * 100, f"PGA point reflection should map x to 2p - x [{i}]")

    def validate_pga_line_reflection(self, space, euclidean_dim):
        if euclidean_dim != 3:
            return
        point_on_line = _v(self.random_generator.next_double() * 5.0, self.random_generator.next_double() * 5.0, self.random_generator.next_double() * 5.0)
        line_dir = _v(0, 0, 1)
        line_reflector = space.pga_line_reflection_3d(point_on_line, line_dir)
        check((line_reflector) is not None)
        test_point = point_on_line + 2.0 * line_dir
        cga_point = space.point(np.array([test_point[0], test_point[1], test_point[2]]))
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = line_reflector.map_vector(cga_point.to_vector())
        mapped_euclidean = _sub_vector(mapped, 0, 3)
        check_approx(mapped_euclidean[0], test_point[0], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[1], test_point[1], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[2], test_point[2], space.tolerances.geometric * 100)

    def validate_pga_glide_reflection(self, space, euclidean_dim):
        normal = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        normal = normal / _l2(normal)
        distance = self.random_generator.next_double() * 3.0
        translation = self.random_generator.get_math_net_real_vector(euclidean_dim, 2.0)
        translation = translation - _dot(translation, normal) * normal
        if _l2(translation) < 1e-3:
            translation = self.get_random_non_zero_vector(euclidean_dim) - normal * _dot(normal, self.get_random_non_zero_vector(euclidean_dim))
        glide = space.pga_glide_reflection(normal, distance, translation)
        check((glide) is not None)
        point = self.get_random_point(euclidean_dim)
        cga_point = space.point(point)
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = glide.map_vector(cga_point.to_vector())
        null_check = space.minkowski_space_base.inner_product(mapped, mapped)
        check_approx(null_check, 0.0, space.tolerances.geometric * 100, 'PGA glide reflection should preserve null structure')

    def validate_pga_motor_to_align_planes(self, space, euclidean_dim):
        normal_a = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        normal_a = normal_a / _l2(normal_a)
        dist_a = self.random_generator.next_double() * 3.0
        normal_b = self.random_generator.get_math_net_real_vector(euclidean_dim, 1)
        normal_b = normal_b / _l2(normal_b)
        dist_b = self.random_generator.next_double() * 3.0
        motor = space.pga_motor_to_align_planes(normal_a, dist_a, normal_b, dist_b)
        check((motor) is not None)
        point = self.get_random_point(euclidean_dim)
        cga_point = space.point(point)
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = motor.map_vector(cga_point.to_vector())
        null_check = space.minkowski_space_base.inner_product(mapped, mapped)
        check_approx(null_check, 0.0, space.tolerances.geometric * 100, 'PGA motor should preserve null structure')

    def validate_pga_screw_motion(self, space, euclidean_dim):
        if euclidean_dim != 3:
            return
        axis_point = _v(self.random_generator.next_double() * 5.0, self.random_generator.next_double() * 5.0, self.random_generator.next_double() * 5.0)
        axis_dir = _v(0, 0, 1)
        angle = _rad(self.random_generator.next_double() * math.pi)
        distance = self.random_generator.next_double() * 2.0
        screw = space.pga_screw_motion_3d(axis_point, axis_dir, angle, distance)
        check((screw) is not None)
        check_equal((screw.count % 2), 0, 'PGA screw motion should be even versor')
        test_point = axis_point + 1.0 * axis_dir
        cga_point = space.point(np.array([test_point[0], test_point[1], test_point[2]]))
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = screw.map_vector(cga_point.to_vector())
        mapped_euclidean = _sub_vector(mapped, 0, 3)
        expected_z = test_point[2] + distance
        check_approx(mapped_euclidean[0], test_point[0], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[1], test_point[1], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[2], expected_z, space.tolerances.geometric * 100)

    def validate_pga_rotation_around_axis_3d(self, space, euclidean_dim):
        if euclidean_dim != 3:
            return
        axis_point = _v(self.random_generator.next_double() * 5.0, self.random_generator.next_double() * 5.0, self.random_generator.next_double() * 5.0)
        axis_dir = _v(0, 0, 1)
        angle = _rad(self.random_generator.next_double() * math.pi)
        rotor = space.pga_euclidean_rotation_around_axis_3d(axis_point, axis_dir, angle)
        check((rotor) is not None)
        check_equal((rotor.count % 2), 0, 'Should be even versor')
        test_point = axis_point + 2.0 * axis_dir
        cga_point = space.point(np.array([test_point[0], test_point[1], test_point[2]]))
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = rotor.map_vector(cga_point.to_vector())
        mapped_euclidean = _sub_vector(mapped, 0, 3)
        check_approx(mapped_euclidean[0], test_point[0], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[1], test_point[1], space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[2], test_point[2], space.tolerances.geometric * 100)

    def validate_pga_motor_from_dual_quaternion(self, space, euclidean_dim):
        if euclidean_dim != 3:
            return
        rotation = _normalized(_quat(1, 0, 0, 0))
        translation = _v(1, 2, 3)
        dual_quaternion = DualQuaternion.from_translation_rotation(translation, rotation)
        motor = space.pga_motor_from_dual_quaternion_3d(dual_quaternion)
        check((motor) is not None)
        point = np.array([0.0, 0.0, 0.0])
        cga_point = space.point(point)
        mapped = np.array(cga_point.to_vector(), dtype=float)
        mapped[:] = motor.map_vector(cga_point.to_vector())
        dim = space.minkowski_space_base.dimensions
        eo_scalar = mapped[dim - 1] - mapped[dim - 2]
        mapped_euclidean = _sub_vector(mapped, 0, 3) / eo_scalar
        check_approx(mapped_euclidean[0], 1.0, space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[1], 2.0, space.tolerances.geometric * 100)
        check_approx(mapped_euclidean[2], 3.0, space.tolerances.geometric * 100)
