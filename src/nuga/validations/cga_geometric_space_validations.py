"""Port of ``Validations/Geometry/CGaGeometricSpaceValidations.cs``.

FluentAssertions checks on the canonical CGA space: Hodge and GA duals, encode/decode of every blade
kind (OPNS and IPNS), blade conversions, supporting simplices and the versors (translation, scaling,
rotation, reflections, spherical inversion, transversion). ``validate_all`` runs every check for
Euclidean dimensions ``2..15`` as in C#; :meth:`run` runs each check separately and collects failures.
"""

from __future__ import annotations

import math
import traceback

import numpy as np

from ..geometry import CGaBladeKind, CGaBladeEncoding, CanonicalCGaGeometricSpace, WittCGaGeometricSpace, DualQuaternion
from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.sylvester import SylvesterQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from ..tolerances import NumericalLinearAlgebraTolerances
from .cga_common import (
    DEFAULT_TOLERANCE, CgaRandom, PolarAngle, apply_conformal_transversion as _apply_conformal_transversion,
    apply_hyper_plane_reflection as _apply_hyper_plane_reflection, apply_linear_map as _apply_linear_map,
    apply_point_reflection as _apply_point_reflection, apply_translation as _apply_translation,
    apply_uniform_scaling as _apply_uniform_scaling, check, check_approx, check_equal, clamp as _clamp,
    columns as _columns, dense as _dense, det as _det, dot as _dot, fro as _fro, is_blank as _is_blank,
    is_near_equal as _near_eq, is_near_zero as _near0, l2 as _l2, linf as _linf, quaternion, rad as _rad,
    sign as _sign, sincos as _sincos, vec_of as _v,
)
from .statistics import DataStatistics


class CGaGeometricSpaceValidations:
    iterations = 10

    def __init__(self, space_class=CanonicalCGaGeometricSpace, seed: int = 10) -> None:
        self.space_class = space_class
        self.random_generator = CgaRandom(seed)
        self.geometric_space = None

    @property
    def v_space_dimensions(self) -> int:
        return self.geometric_space.euclidean_space_base.dimensions

    @property
    def minkowski_space_base(self):
        return self.geometric_space.minkowski_space_base

    @property
    def euclidean_space_base(self):
        return self.geometric_space.euclidean_space_base

    @property
    def tolerances(self):
        return self.geometric_space.tolerances

    def init_spaces(self, n, verbose: bool = False):
        if verbose:
            print(f"Validating {n} dimensions")
        tolerances = NumericalLinearAlgebraTolerances.from_dimensions(n, 1e-9)
        base = WittQuadraticSpace if self.space_class is WittCGaGeometricSpace else CanonicalQuadraticSpace
        minkowski_space = base.minkowski(n + 2, tolerances)
        euclidean_space = EuclideanQuadraticSpace.euclidean(n, tolerances)
        self.geometric_space = self.space_class.create(minkowski_space, euclidean_space)

    def validate_hodge_duals(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            for k in range(0, self.v_space_dimensions + 1):
                attitude_1 = self.euclidean_space_base.random_subspace(k, self.random_generator, -5, 5)
                normal_1 = attitude_1.ga_dual()
                attitude_2 = normal_1.ga_undual()
                scale = attitude_2.get_relative_scale(attitude_1)
                check_approx(scale, 1, self.tolerances.equivalence)
                double_hodge_scale = math.pow(-1, k * (n - k))
                check_approx(attitude_1.hodge_dual().hodge_dual().get_relative_scale(attitude_1), double_hodge_scale, 1e-12)

    def validate_euclidean_normals(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            for k in range(0, self.v_space_dimensions + 1):
                attitude_1 = self.euclidean_space_base.random_subspace(k, self.random_generator, -5, 5)
                normal_1 = attitude_1.ga_dual()
                attitude_2 = normal_1.ga_undual()
                scale = attitude_2.get_relative_scale(attitude_1)
                check_approx(scale, 1, self.tolerances.equivalence)
                double_ga_dual_scale = math.pow(-1, n * (n - 1) / 2)
                check_approx(attitude_1.ga_dual().ga_dual().get_relative_scale(attitude_1), double_ga_dual_scale, 1e-12)

    def validate_ipns_points(self):
        for i in range(0, self.iterations):
            vga_p = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
            w = self.random_generator.get_float_64(-3, 3)
            cga_p = self.geometric_space.point(vga_p, w)
            components = self.geometric_space.decode_ipns_tangent(cga_p)
            check_approx(cga_p.magnitude(), 0, self.tolerances.geometric)
            check(self.geometric_space.is_ipns_point_or_hyper_sphere(cga_p))
            w = abs(w)
            weight = self.geometric_space.decode_ipns_tangent_weight(cga_p)
            check_approx(weight, w, self.tolerances.equivalence)
            check_approx((components.get_weight() - w), 0, self.tolerances.equivalence)
            center = self.geometric_space.decode_ipns_tangent_center(cga_p)
            check_approx(_l2((center - vga_p)), 0, self.tolerances.equivalence)
            check_approx(_l2((components.center - vga_p)), 0, self.tolerances.equivalence)
            attitude = self.geometric_space.decode_ipns_tangent_vga_attitude(cga_p)
            check_equal(attitude.subspace_dimensions, self.v_space_dimensions)
            check_equal(components.get_vga_attitude().subspace_dimensions, self.v_space_dimensions)

    def validate_ipns_spheres(self):
        for i in range(0, self.iterations):
            vga_p = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
            w = self.random_generator.get_float_64(-3, 3)
            radius_2 = self.random_generator.get_float_64(-10, 10)
            cga_p = self.geometric_space.ipns_hyper_sphere(vga_p, radius_2, w)
            components = self.geometric_space.decode_ipns_round(cga_p)
            check(self.geometric_space.is_ipns_point_or_hyper_sphere(cga_p))
            w = abs(w)
            weight = self.geometric_space.decode_ipns_round_weight(cga_p)
            check_approx(weight, w, self.tolerances.equivalence)
            check_approx((components.get_weight() - w), 0, self.tolerances.equivalence)
            squared_radius = self.geometric_space.decode_ipns_round_squared_radius(cga_p)
            check_approx(squared_radius, radius_2, self.tolerances.equivalence)
            check_approx(components.squared_radius, radius_2, self.tolerances.equivalence)
            center = self.geometric_space.decode_ipns_round_center(cga_p)
            check_approx(_l2((center - vga_p)), 0, self.tolerances.equivalence)
            check_approx(_l2((components.center - vga_p)), 0, self.tolerances.equivalence)
            attitude = self.geometric_space.decode_ipns_round_vga_attitude(cga_p)
            check_equal(attitude.subspace_dimensions, self.v_space_dimensions)
            check_equal(components.get_vga_attitude().subspace_dimensions, self.v_space_dimensions)

    def validate_embed_euclidean_subspace(self):
        for i in range(0, self.iterations):
            for k in range(1, self.v_space_dimensions):
                vga_e = self.euclidean_space_base.random_subspace(k, self.random_generator, -5, 5)
                cga_e = self.geometric_space.euclidean_subspace(vga_e)
                check_equal(vga_e.to_ga_text(), cga_e.to_ga_text())

    def validate_opns_ipns_blade_duality(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            for k in range(0, self.v_space_dimensions + 1):
                center = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
                weight = self.random_generator.get_float_64(-3, 3)
                radius_squared = self.random_generator.get_float_64(-10, 10)
                attitude = self.euclidean_space_base.random_subspace(k, self.random_generator, 0.1, 10.1)
                opns_direction = self.geometric_space.opns_direction(attitude, weight)
                opns_tangent = self.geometric_space.opns_tangent(center, attitude, weight)
                opns_flat = self.geometric_space.opns_flat(center, attitude, weight)
                opns_round = self.geometric_space.opns_round(center, attitude, radius_squared, weight)
                ipns_direction = self.geometric_space.ipns_direction(attitude, weight)
                ipns_tangent = self.geometric_space.ipns_tangent(center, attitude, weight)
                ipns_flat = self.geometric_space.ipns_flat(center, attitude, weight)
                ipns_round = self.geometric_space.ipns_round(center, attitude, radius_squared, weight)
                check(opns_direction.ga_dual().is_same_subspace(ipns_direction))
                check(ipns_direction.ga_undual().is_same_subspace(opns_direction))
                check(opns_tangent.ga_dual().is_same_subspace(ipns_tangent))
                check(ipns_tangent.ga_undual().is_same_subspace(opns_tangent))
                check(opns_flat.ga_dual().is_same_subspace(ipns_flat))
                check(ipns_flat.ga_undual().is_same_subspace(opns_flat))
                check(opns_round.ga_dual().is_same_subspace(ipns_round))
                check(ipns_round.ga_undual().is_same_subspace(opns_round))

    def validate_opns_ipns_blade_kinds(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            for k in range(0, n + 1):
                center = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
                radius_squared = self.random_generator.get_float_64(-10, 10)
                attitude = self.euclidean_space_base.random_subspace(k, self.random_generator, 0.1, 10.1)
                weight = attitude.magnitude()
                opns_direction = self.geometric_space.opns_direction(attitude, weight)
                ipns_direction = self.geometric_space.ipns_direction(attitude, weight)
                opns_flat = self.geometric_space.opns_flat(center, attitude, weight)
                ipns_flat = self.geometric_space.ipns_flat(center, attitude, weight)
                opns_tangent = self.geometric_space.opns_tangent(center, attitude, weight)
                ipns_tangent = self.geometric_space.ipns_tangent(center, attitude, weight)
                opns_round = self.geometric_space.opns_round(center, attitude, radius_squared, weight)
                ipns_round = self.geometric_space.ipns_round(center, attitude, radius_squared, weight)
                check(self.geometric_space.is_opns_direction(opns_direction))
                check(self.geometric_space.is_ipns_direction(ipns_direction))
                check(self.geometric_space.is_direction(opns_direction))
                check(self.geometric_space.is_direction(ipns_direction))
                check_equal(self.geometric_space.get_opns_blade_kind(opns_direction), CGaBladeKind.DIRECTION)
                check_equal(self.geometric_space.get_ipns_blade_kind(ipns_direction), CGaBladeKind.DIRECTION)
                check_equal(self.geometric_space.get_blade_kind(opns_direction), CGaBladeKind.DIRECTION)
                check_equal(self.geometric_space.get_blade_kind(ipns_direction), CGaBladeKind.DIRECTION)
                check(self.geometric_space.is_opns_flat(opns_flat))
                check(self.geometric_space.is_ipns_flat(ipns_flat))
                check(self.geometric_space.is_flat(opns_flat))
                check(self.geometric_space.is_flat(ipns_flat))
                check_equal(self.geometric_space.get_opns_blade_kind(opns_flat), CGaBladeKind.FLAT)
                check_equal(self.geometric_space.get_ipns_blade_kind(ipns_flat), CGaBladeKind.FLAT)
                check_equal(self.geometric_space.get_blade_kind(opns_flat), CGaBladeKind.FLAT)
                check_equal(self.geometric_space.get_blade_kind(ipns_flat), CGaBladeKind.FLAT)
                check(self.geometric_space.is_opns_tangent(opns_tangent))
                check(self.geometric_space.is_ipns_tangent(ipns_tangent))
                check(self.geometric_space.is_tangent(opns_tangent))
                check(self.geometric_space.is_tangent(ipns_tangent))
                check_equal(self.geometric_space.get_opns_blade_kind(opns_tangent), CGaBladeKind.TANGENT)
                check_equal(self.geometric_space.get_ipns_blade_kind(ipns_tangent), CGaBladeKind.TANGENT)
                check_equal(self.geometric_space.get_blade_kind(opns_tangent), CGaBladeKind.TANGENT)
                check_equal(self.geometric_space.get_blade_kind(ipns_tangent), CGaBladeKind.TANGENT)
                check(self.geometric_space.is_opns_round(opns_round))
                check(self.geometric_space.is_ipns_round(ipns_round))
                check(self.geometric_space.is_round(opns_round))
                check(self.geometric_space.is_round(ipns_round))
                check_equal(self.geometric_space.get_opns_blade_kind(opns_round), CGaBladeKind.ROUND)
                check_equal(self.geometric_space.get_ipns_blade_kind(ipns_round), CGaBladeKind.ROUND)
                check_equal(self.geometric_space.get_blade_kind(opns_round), CGaBladeKind.ROUND)
                check_equal(self.geometric_space.get_blade_kind(ipns_round), CGaBladeKind.ROUND)
                if not self.geometric_space.is_opns_round(opns_round):
                    ei = self.geometric_space.ei()
                    print(opns_round.magnitude_squared())
                    print(ei.ga_op(opns_round).to_cga_epn_text())
                    print(ei.ga_lcp(opns_round).to_cga_epn_text())
                    check(False)

    def validate_opns_ipns_decoding(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            for k in range(0, self.v_space_dimensions + 1):
                center = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
                weight = self.random_generator.get_float_64(-3, 3)
                radius_squared = self.random_generator.get_float_64(-10, 10)
                attitude = self.euclidean_space_base.random_subspace(k, self.random_generator, 0.1, 10.1)
                attitude_magnitude = attitude.magnitude()
                attitude = attitude.divide(attitude_magnitude)
                weight *= attitude_magnitude
                opns_direction = self.geometric_space.opns_direction(attitude, weight)
                ipns_direction = self.geometric_space.ipns_direction(attitude, weight)
                opns_flat = self.geometric_space.opns_flat(center, attitude, weight)
                ipns_flat = self.geometric_space.ipns_flat(center, attitude, weight)
                opns_tangent = self.geometric_space.opns_tangent(center, attitude, weight)
                ipns_tangent = self.geometric_space.ipns_tangent(center, attitude, weight)
                opns_round = self.geometric_space.opns_round(center, attitude, radius_squared, weight)
                ipns_round = self.geometric_space.ipns_round(center, attitude, radius_squared, weight)
                opns_direction_components = self.geometric_space.decode_opns_direction(opns_direction)
                ipns_direction_components = self.geometric_space.decode_ipns_direction(ipns_direction)
                opns_flat_components = self.geometric_space.decode_opns_flat(opns_flat)
                ipns_flat_components = self.geometric_space.decode_ipns_flat(ipns_flat)
                opns_round_components = self.geometric_space.decode_opns_round(opns_round)
                ipns_round_components = self.geometric_space.decode_ipns_round(ipns_round)
                opns_tangent_components = self.geometric_space.decode_opns_tangent(opns_tangent)
                ipns_tangent_components = self.geometric_space.decode_ipns_tangent(ipns_tangent)
                check(opns_direction_components.is_same_as(ipns_direction_components, 1e-9))
                check(opns_flat_components.is_same_as(ipns_flat_components, 1e-9))
                check(opns_tangent_components.is_same_as(ipns_tangent_components, 1e-9))
                check(opns_round_components.is_same_as(ipns_round_components, 1e-9))
                check(self.geometric_space.is_direction(opns_direction))
                check(self.geometric_space.is_flat(opns_flat))
                check(self.geometric_space.is_tangent(opns_tangent))
                check(self.geometric_space.is_round(opns_round))
                check(self.geometric_space.is_direction(ipns_direction))
                check(self.geometric_space.is_flat(ipns_flat))
                check(self.geometric_space.is_tangent(ipns_tangent))
                check(self.geometric_space.is_round(ipns_round))
                check(self.geometric_space.is_opns_direction(opns_direction))
                check(self.geometric_space.is_opns_flat(opns_flat))
                check(self.geometric_space.is_opns_tangent(opns_tangent))
                check(self.geometric_space.is_opns_round(opns_round))
                check(self.geometric_space.is_ipns_direction(ipns_direction))
                check(self.geometric_space.is_ipns_flat(ipns_flat))
                check(self.geometric_space.is_ipns_tangent(ipns_tangent))
                check(self.geometric_space.is_ipns_round(ipns_round))

    def validate_opns_ipns_components_decoding(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            for k in range(0, self.v_space_dimensions + 1):
                center = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
                radius_squared = self.random_generator.get_float_64(-10, 10)
                vga_attitude = self.euclidean_space_base.random_subspace(k, self.random_generator, -5, 5)
                cga_attitude = self.geometric_space.euclidean_subspace(vga_attitude)
                vga_normal = vga_attitude.ga_dual()
                cga_normal = self.geometric_space.euclidean_subspace(vga_normal)
                weight = vga_attitude.magnitude()
                opns_direction = self.geometric_space.opns_direction(vga_attitude)
                ipns_direction = self.geometric_space.ipns_direction(vga_attitude)
                opns_flat = self.geometric_space.opns_flat(center, vga_attitude)
                ipns_flat = self.geometric_space.ipns_flat(center, vga_attitude)
                opns_tangent = self.geometric_space.opns_tangent(center, vga_attitude)
                ipns_tangent = self.geometric_space.ipns_tangent(center, vga_attitude)
                opns_round = self.geometric_space.opns_round(center, vga_attitude, radius_squared)
                ipns_round = self.geometric_space.ipns_round(center, vga_attitude, radius_squared)
                opns_direction_components = self.geometric_space.decode_opns_direction(opns_direction)
                ipns_direction_components = self.geometric_space.decode_ipns_direction(ipns_direction)
                opns_flat_components = self.geometric_space.decode_opns_flat(opns_flat)
                ipns_flat_components = self.geometric_space.decode_ipns_flat(ipns_flat)
                opns_tangent_components = self.geometric_space.decode_opns_tangent(opns_tangent)
                ipns_tangent_components = self.geometric_space.decode_ipns_tangent(ipns_tangent)
                opns_round_components = self.geometric_space.decode_opns_round(opns_round)
                ipns_round_components = self.geometric_space.decode_ipns_round(ipns_round)
                check(opns_direction_components.is_same_as(ipns_direction_components, 1e-9))
                check(opns_flat_components.is_same_as(ipns_flat_components, 1e-9))
                check(opns_tangent_components.is_same_as(ipns_tangent_components, 1e-9))
                check(opns_round_components.is_same_as(ipns_round_components, 1e-9))
                check(opns_direction_components.get_vga_attitude().is_same_subspace(vga_attitude))
                check(ipns_direction_components.get_vga_attitude().is_same_subspace(vga_attitude))
                check(opns_direction_components.get_vga_normal().is_same_subspace(vga_normal))
                check(ipns_direction_components.get_vga_normal().is_same_subspace(vga_normal))
                check(opns_direction_components.get_cga_attitude().is_same_subspace(cga_attitude))
                check(ipns_direction_components.get_cga_attitude().is_same_subspace(cga_attitude))
                check(opns_direction_components.get_cga_normal().is_same_subspace(cga_normal))
                check(ipns_direction_components.get_cga_normal().is_same_subspace(cga_normal))
                check(self.geometric_space.decode_opns_direction_vga_attitude(opns_direction).is_same_subspace(vga_attitude))
                check(self.geometric_space.decode_ipns_direction_vga_attitude(ipns_direction).is_same_subspace(vga_attitude))
                check(self.geometric_space.decode_opns_direction_vga_normal(opns_direction).is_same_subspace(vga_normal))
                check(self.geometric_space.decode_ipns_direction_vga_normal(ipns_direction).is_same_subspace(vga_normal))
                check(self.geometric_space.decode_opns_direction_cga_attitude(opns_direction).is_same_subspace(cga_attitude))
                check(self.geometric_space.decode_ipns_direction_cga_attitude(ipns_direction).is_same_subspace(cga_attitude))
                check(self.geometric_space.decode_opns_direction_cga_normal(opns_direction).is_same_subspace(cga_normal))
                check(self.geometric_space.decode_ipns_direction_cga_normal(ipns_direction).is_same_subspace(cga_normal))
                check(opns_flat_components.get_vga_attitude().is_same_subspace(vga_attitude))
                check(ipns_flat_components.get_vga_attitude().is_same_subspace(vga_attitude))
                check(opns_flat_components.get_vga_normal().is_same_subspace(vga_normal))
                check(ipns_flat_components.get_vga_normal().is_same_subspace(vga_normal))
                check(opns_flat_components.get_cga_attitude().is_same_subspace(cga_attitude))
                check(ipns_flat_components.get_cga_attitude().is_same_subspace(cga_attitude))
                check(opns_flat_components.get_cga_normal().is_same_subspace(cga_normal))
                check(ipns_flat_components.get_cga_normal().is_same_subspace(cga_normal))
                check(self.geometric_space.decode_opns_flat_vga_attitude(opns_flat).is_same_subspace(vga_attitude))
                check(self.geometric_space.decode_ipns_flat_vga_attitude(ipns_flat).is_same_subspace(vga_attitude))
                check(self.geometric_space.decode_opns_flat_vga_normal(opns_flat).is_same_subspace(vga_normal))
                check(self.geometric_space.decode_ipns_flat_vga_normal(ipns_flat).is_same_subspace(vga_normal))
                check(self.geometric_space.decode_opns_flat_cga_attitude(opns_flat).is_same_subspace(cga_attitude))
                check(self.geometric_space.decode_ipns_flat_cga_attitude(ipns_flat).is_same_subspace(cga_attitude))
                check(self.geometric_space.decode_opns_flat_cga_normal(opns_flat).is_same_subspace(cga_normal))
                check(self.geometric_space.decode_ipns_flat_cga_normal(ipns_flat).is_same_subspace(cga_normal))
                check(opns_tangent_components.get_vga_attitude().is_same_subspace(vga_attitude))
                check(ipns_tangent_components.get_vga_attitude().is_same_subspace(vga_attitude))
                check(opns_tangent_components.get_vga_normal().is_same_subspace(vga_normal))
                check(ipns_tangent_components.get_vga_normal().is_same_subspace(vga_normal))
                check(opns_tangent_components.get_cga_attitude().is_same_subspace(cga_attitude))
                check(ipns_tangent_components.get_cga_attitude().is_same_subspace(cga_attitude))
                check(opns_tangent_components.get_cga_normal().is_same_subspace(cga_normal))
                check(ipns_tangent_components.get_cga_normal().is_same_subspace(cga_normal))
                check(self.geometric_space.decode_opns_tangent_vga_attitude(opns_tangent).is_same_subspace(vga_attitude))
                check(self.geometric_space.decode_ipns_tangent_vga_attitude(ipns_tangent).is_same_subspace(vga_attitude))
                check(self.geometric_space.decode_opns_tangent_vga_normal(opns_tangent).is_same_subspace(vga_normal))
                check(self.geometric_space.decode_ipns_tangent_vga_normal(ipns_tangent).is_same_subspace(vga_normal))
                check(self.geometric_space.decode_opns_tangent_cga_attitude(opns_tangent).is_same_subspace(cga_attitude))
                check(self.geometric_space.decode_ipns_tangent_cga_attitude(ipns_tangent).is_same_subspace(cga_attitude))
                check(self.geometric_space.decode_opns_tangent_cga_normal(opns_tangent).is_same_subspace(cga_normal))
                check(self.geometric_space.decode_ipns_tangent_cga_normal(ipns_tangent).is_same_subspace(cga_normal))
                check(opns_round_components.get_vga_attitude().is_same_subspace(vga_attitude))
                check(ipns_round_components.get_vga_attitude().is_same_subspace(vga_attitude))
                check(opns_round_components.get_vga_normal().is_same_subspace(vga_normal))
                check(ipns_round_components.get_vga_normal().is_same_subspace(vga_normal))
                check(opns_round_components.get_cga_attitude().is_same_subspace(cga_attitude))
                check(ipns_round_components.get_cga_attitude().is_same_subspace(cga_attitude))
                check(opns_round_components.get_cga_normal().is_same_subspace(cga_normal))
                check(ipns_round_components.get_cga_normal().is_same_subspace(cga_normal))
                check(self.geometric_space.decode_opns_round_vga_attitude(opns_round).is_same_subspace(vga_attitude))
                check(self.geometric_space.decode_ipns_round_vga_attitude(ipns_round).is_same_subspace(vga_attitude))
                check(self.geometric_space.decode_opns_round_vga_normal(opns_round).is_same_subspace(vga_normal))
                check(self.geometric_space.decode_ipns_round_vga_normal(ipns_round).is_same_subspace(vga_normal))
                check(self.geometric_space.decode_opns_round_cga_attitude(opns_round).is_same_subspace(cga_attitude))
                check(self.geometric_space.decode_ipns_round_cga_attitude(ipns_round).is_same_subspace(cga_attitude))
                check(self.geometric_space.decode_opns_round_cga_normal(opns_round).is_same_subspace(cga_normal))
                check(self.geometric_space.decode_ipns_round_cga_normal(ipns_round).is_same_subspace(cga_normal))
                check(_near_eq(self.geometric_space.decode_opns_direction_weight(opns_direction), weight))
                check(_near_eq(self.geometric_space.decode_ipns_direction_weight(ipns_direction), weight))
                check(_near_eq(self.geometric_space.decode_opns_flat_weight(opns_flat), weight))
                check(_near_eq(self.geometric_space.decode_ipns_flat_weight(ipns_flat), weight))
                check(_near_eq(self.geometric_space.decode_opns_tangent_weight(opns_tangent), weight))
                check(_near_eq(self.geometric_space.decode_ipns_tangent_weight(ipns_tangent), weight))
                check(_near_eq(self.geometric_space.decode_opns_round_weight(opns_round), weight))
                check(_near_eq(self.geometric_space.decode_ipns_round_weight(ipns_round), weight))
                check(self.geometric_space.opns_flat_contains_point(opns_flat, self.geometric_space.decode_opns_flat_center(opns_flat)))
                check(self.geometric_space.ipns_flat_contains_point(ipns_flat, self.geometric_space.decode_ipns_flat_center(ipns_flat)))
                check_approx(self.geometric_space.opns_flat_distance_to_point(opns_flat, center), 0, 1e-10)
                check_approx(self.geometric_space.ipns_flat_distance_to_point(ipns_flat, center), 0, 1e-10)
                check(_near_eq(self.geometric_space.decode_opns_tangent_center(opns_tangent), center, 1e-10))
                check(_near_eq(self.geometric_space.decode_ipns_tangent_center(ipns_tangent), center, 1e-10))
                check(_near_eq(self.geometric_space.decode_opns_round_center(opns_round), center, 1e-10))
                check(_near_eq(self.geometric_space.decode_ipns_round_center(ipns_round), center, 1e-10))
                check(_near_eq(self.geometric_space.decode_opns_round_center_and_squared_radius(opns_round).center, center, 1e-10))
                check(_near_eq(self.geometric_space.decode_ipns_round_center_and_squared_radius(ipns_round).center, center, 1e-10))
                check(_near_eq(self.geometric_space.decode_opns_round_squared_radius(opns_round), radius_squared, 1e-10))
                check(_near_eq(self.geometric_space.decode_ipns_round_squared_radius(ipns_round), radius_squared, 1e-10))
                check(_near_eq(self.geometric_space.decode_opns_round_center_and_squared_radius(opns_round).squared_radius, radius_squared, 1e-10))
                check(_near_eq(self.geometric_space.decode_ipns_round_center_and_squared_radius(ipns_round).squared_radius, radius_squared, 1e-10))

    def validate_opns_ipns_hyper_sphere_components_decoding(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            center = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
            radius_squared = self.random_generator.get_float_64(-10, 10)
            vga_attitude = self.euclidean_space_base.random_subspace(n, self.random_generator, -5, 5)
            cga_attitude = self.geometric_space.euclidean_subspace(vga_attitude)
            vga_normal = vga_attitude.ga_dual()
            cga_normal = self.geometric_space.euclidean_subspace(vga_normal)
            weight = vga_attitude.magnitude()
            # C# passes vga_attitude.Weight. That drops the orientation of the random basis and has the
            # wrong sign: ipns_hyper_sphere(c, ρ², w) decodes to the attitude -w·I (it equals
            # -ipns_round(c, w·I, ρ²)). Passing -(oriented weight) makes the attitude checks meaningful.
            oriented_weight = vga_attitude.weight * _det(vga_attitude.basis_matrix)
            ipns_round = self.geometric_space.ipns_hyper_sphere(center, radius_squared, -oriented_weight)
            opns_round = ipns_round.ga_undual()
            opns_round_components = self.geometric_space.decode_opns_hyper_sphere(opns_round)
            ipns_round_components = self.geometric_space.decode_ipns_hyper_sphere(ipns_round)
            check(opns_round_components.is_same_as(ipns_round_components, 1e-9))
            check(self.geometric_space.decode_opns_hyper_sphere_vga_attitude(opns_round).is_same_subspace(vga_attitude))
            check(self.geometric_space.decode_ipns_hyper_sphere_vga_attitude(ipns_round).is_same_subspace(vga_attitude))
            check(self.geometric_space.decode_opns_hyper_sphere_vga_normal(opns_round).is_same_subspace(vga_normal))
            check(self.geometric_space.decode_ipns_hyper_sphere_vga_normal(ipns_round).is_same_subspace(vga_normal))
            check(self.geometric_space.decode_opns_hyper_sphere_cga_attitude(opns_round).is_same_subspace(cga_attitude))
            check(self.geometric_space.decode_ipns_hyper_sphere_cga_attitude(ipns_round).is_same_subspace(cga_attitude))
            check(self.geometric_space.decode_opns_hyper_sphere_cga_normal(opns_round).is_same_subspace(cga_normal))
            check(self.geometric_space.decode_ipns_hyper_sphere_cga_normal(ipns_round).is_same_subspace(cga_normal))
            check(_near_eq(self.geometric_space.decode_opns_hyper_sphere_weight(opns_round), weight))
            check(_near_eq(self.geometric_space.decode_ipns_hyper_sphere_weight(ipns_round), weight))
            check(_near_eq(self.geometric_space.decode_opns_hyper_sphere_center(opns_round), center, 1e-10))
            check(_near_eq(self.geometric_space.decode_ipns_hyper_sphere_center(ipns_round), center, 1e-10))
            check(_near_eq(self.geometric_space.decode_opns_hyper_sphere_center_and_squared_radius(opns_round).center, center, 1e-10))
            check(_near_eq(self.geometric_space.decode_ipns_hyper_sphere_center_and_squared_radius(ipns_round).center, center, 1e-10))
            check(_near_eq(self.geometric_space.decode_opns_hyper_sphere_squared_radius(opns_round), radius_squared, 1e-10))
            check(_near_eq(self.geometric_space.decode_ipns_hyper_sphere_squared_radius(ipns_round), radius_squared, 1e-10))
            check(_near_eq(self.geometric_space.decode_opns_hyper_sphere_center_and_squared_radius(opns_round).squared_radius, radius_squared, 1e-10))
            check(_near_eq(self.geometric_space.decode_ipns_hyper_sphere_center_and_squared_radius(ipns_round).squared_radius, radius_squared, 1e-10))

    def validate_opns_ipns_blade_conversion(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            for k in range(1, self.v_space_dimensions + 1):
                center = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
                radius_squared = self.random_generator.get_float_64(-10, 10)
                vga_attitude = self.euclidean_space_base.random_subspace(k, self.random_generator, -5, 5)
                opns_direction = self.geometric_space.opns_direction(vga_attitude)
                ipns_direction = self.geometric_space.ipns_direction(vga_attitude)
                opns_flat = self.geometric_space.opns_flat(center, vga_attitude)
                ipns_flat = self.geometric_space.ipns_flat(center, vga_attitude)
                opns_tangent = self.geometric_space.opns_tangent(center, vga_attitude)
                ipns_tangent = self.geometric_space.ipns_tangent(center, vga_attitude)
                opns_round = self.geometric_space.opns_round(center, vga_attitude, radius_squared)
                ipns_round = self.geometric_space.ipns_round(center, vga_attitude, radius_squared)
                check(self.geometric_space.decode_opns_direction(opns_direction).get_opns_direction_blade().is_same_subspace(opns_direction))
                check(self.geometric_space.decode_opns_direction(opns_direction).get_ipns_direction_blade().is_same_subspace(ipns_direction))
                check(self.geometric_space.decode_ipns_direction(ipns_direction).get_opns_direction_blade().is_same_subspace(opns_direction))
                check(self.geometric_space.decode_ipns_direction(ipns_direction).get_ipns_direction_blade().is_same_subspace(ipns_direction))
                check(self.geometric_space.decode_opns_flat(opns_flat).get_opns_flat_blade().is_same_subspace(opns_flat))
                check(self.geometric_space.decode_opns_flat(opns_flat).get_ipns_flat_blade().is_same_subspace(ipns_flat))
                check(self.geometric_space.decode_ipns_flat(ipns_flat).get_opns_flat_blade().is_same_subspace(opns_flat))
                check(self.geometric_space.decode_ipns_flat(ipns_flat).get_ipns_flat_blade().is_same_subspace(ipns_flat))
                check(self.geometric_space.decode_opns_tangent(opns_tangent).get_opns_tangent_blade().is_same_subspace(opns_tangent))
                check(self.geometric_space.decode_opns_tangent(opns_tangent).get_ipns_tangent_blade().is_same_subspace(ipns_tangent))
                check(self.geometric_space.decode_ipns_tangent(ipns_tangent).get_opns_tangent_blade().is_same_subspace(opns_tangent))
                check(self.geometric_space.decode_ipns_tangent(ipns_tangent).get_ipns_tangent_blade().is_same_subspace(ipns_tangent))
                check(self.geometric_space.decode_opns_round(opns_round).get_opns_round_blade().is_same_subspace(opns_round))
                check(self.geometric_space.decode_opns_round(opns_round).get_ipns_round_blade().is_same_subspace(ipns_round))
                check(self.geometric_space.decode_ipns_round(ipns_round).get_opns_round_blade().is_same_subspace(opns_round))
                check(self.geometric_space.decode_ipns_round(ipns_round).get_ipns_round_blade().is_same_subspace(ipns_round))
                check(self.geometric_space.opns_direction_to_flat(opns_direction, center).is_same_subspace(opns_flat))
                check(self.geometric_space.ipns_direction_to_flat(ipns_direction, center).is_same_subspace(ipns_flat))
                check(self.geometric_space.opns_direction_to_tangent(opns_direction, center).is_same_subspace(opns_tangent))
                check(self.geometric_space.ipns_direction_to_tangent(ipns_direction, center).is_same_subspace(ipns_tangent))
                check(self.geometric_space.opns_direction_to_round(opns_direction, center, radius_squared).is_same_subspace(opns_round))
                check(self.geometric_space.ipns_direction_to_round(ipns_direction, center, radius_squared).is_same_subspace(ipns_round))
                check(self.geometric_space.opns_flat_to_direction(opns_flat).is_same_subspace(opns_direction))
                check(self.geometric_space.ipns_flat_to_direction(ipns_flat).is_same_subspace(ipns_direction))
                check(self.geometric_space.opns_flat_to_tangent(opns_flat, center).is_same_subspace(opns_tangent))
                check(self.geometric_space.ipns_flat_to_tangent(ipns_flat, center).is_same_subspace(ipns_tangent))
                check(self.geometric_space.opns_flat_to_round(opns_flat, radius_squared, center).is_same_subspace(opns_round))
                check(self.geometric_space.ipns_flat_to_round(ipns_flat, radius_squared, center).is_same_subspace(ipns_round))
                check(self.geometric_space.opns_tangent_to_direction(opns_tangent).is_same_subspace(opns_direction))
                check(self.geometric_space.ipns_tangent_to_direction(ipns_tangent).is_same_subspace(ipns_direction))
                check(self.geometric_space.opns_tangent_to_flat(opns_tangent).is_same_subspace(opns_flat))
                check(self.geometric_space.ipns_tangent_to_flat(ipns_tangent).is_same_subspace(ipns_flat))
                check(self.geometric_space.opns_tangent_to_round(opns_tangent, radius_squared).is_same_subspace(opns_round))
                check(self.geometric_space.ipns_tangent_to_round(ipns_tangent, radius_squared).is_same_subspace(ipns_round))

    def validate_supporting_simplex(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            for k in range(1, self.v_space_dimensions + 1):
                center = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
                radius_squared = abs(self.random_generator.get_float_64(-10, 10))
                attitude = self.euclidean_space_base.random_subspace(k, self.random_generator, 0.1, 10.1)
                opns_flat = self.geometric_space.opns_flat(center, attitude)
                opns_round = self.geometric_space.opns_round(center, attitude, radius_squared)
                opns_flat_components = self.geometric_space.decode_opns_flat(opns_flat)
                opns_round_components = self.geometric_space.decode_opns_round(opns_round)
                opns_flat_simplex = opns_flat_components.get_supporting_simplex_points()
                opns_round_simplex = opns_round_components.get_supporting_simplex_points()
                check(all(map(lambda p: self.geometric_space.opns_flat_contains_point(opns_flat, p), opns_flat_simplex)))
                check(all(map(lambda p: self.geometric_space.opns_round_contains_point(opns_round, p), opns_round_simplex)))
                opns_flat_2 = self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *opns_flat_simplex)
                opns_round_2 = self.geometric_space.opns_real_round(self.euclidean_space_base, *opns_round_simplex)
                check(opns_flat.is_same_span(opns_flat_2))
                check(opns_round.is_same_span(opns_round_2))

    def validate_translation_versor(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            translation_vector = self.random_generator.get_math_net_real_vector(n, 10)
            versor = self.geometric_space.translation(translation_vector)
            center = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
            points_1 = list(list(map(lambda _: center + self.random_generator.get_math_net_real_vector(n) , range(n))))
            points_2 = list(list(map(lambda p: _apply_translation(p, translation_vector) , points_1)))
            for k in range(1, n):
                point_array_1 = list(list(points_1)[:k])
                point_array_2 = list(list(points_2)[:k])
                opns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_1))
                ipns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_1))
                opns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_1))
                ipns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_1))
                opns_flat_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_2))
                ipns_flat_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_2))
                opns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_2))
                ipns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_2))
                opns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_flat_1))
                ipns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_flat_1))
                opns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_round_1))
                ipns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_round_1))
                check(opns_flat_2.is_same_subspace(opns_flat_3))
                check(ipns_flat_2.is_same_subspace(ipns_flat_3))
                check(opns_round_2.is_same_subspace(opns_round_3))
                check(ipns_round_2.is_same_subspace(ipns_round_3))
                if not ipns_flat_2.is_same_subspace(ipns_flat_3):
                    print('Original Blade: ' + ipns_flat_2.to_cga_eoi_text())
                    print()
                    print(' Decoded Blade: ' + ipns_flat_3.to_cga_eoi_text())
                    print()
                    check(False)

    def validate_scaling_versor(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            scaling_factor = self.random_generator.get_float_64(self.v_space_dimensions, 10)
            scaling_center = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
            versor = self.geometric_space.scaling(scaling_center, scaling_factor)
            center = self.random_generator.get_math_net_real_vector(self.v_space_dimensions) * 3
            points_1 = list(list(map(lambda _: center + self.random_generator.get_math_net_real_vector(n) , range(n))))
            points_2 = list(list(map(lambda p: _apply_uniform_scaling(p, scaling_factor, scaling_center) , points_1)))
            for k in range(1, n):
                point_array_1 = list(list(points_1)[:k])
                point_array_2 = list(list(points_2)[:k])
                opns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_1))
                ipns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_1))
                opns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_1))
                ipns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_1))
                opns_flat_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_2))
                ipns_flat_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_2))
                opns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_2))
                ipns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_2))
                opns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_flat_1))
                ipns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_flat_1))
                opns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_round_1))
                ipns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_round_1))
                check(opns_flat_2.is_same_subspace(opns_flat_3))
                check(ipns_flat_2.is_same_subspace(ipns_flat_3))
                check(opns_round_2.is_same_subspace(opns_round_3))
                check(ipns_round_2.is_same_subspace(ipns_round_3))

    def validate_rotation_versor(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            rot_mat = self.random_generator.get_math_net_rotation_matrix(n)
            versor = self.geometric_space.euclidean_rotation(rot_mat)
            center = self.random_generator.get_math_net_real_vector(n) * 3
            points_1 = list(list(map(lambda _: center + self.random_generator.get_math_net_real_vector(n) , range(n))))
            points_2 = list(list(map(lambda p: _apply_linear_map(p, rot_mat) , points_1)))
            for k in range(1, n):
                point_array_1 = list(list(points_1)[:k])
                point_array_2 = list(list(points_2)[:k])
                opns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_1))
                ipns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_1))
                opns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_1))
                ipns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_1))
                opns_flat_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_2))
                ipns_flat_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_2))
                opns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_2))
                ipns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_2))
                opns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_flat_1))
                ipns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_flat_1))
                opns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_round_1))
                ipns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_round_1))
                check(opns_flat_2.is_same_subspace(opns_flat_3))
                check(ipns_flat_2.is_same_subspace(ipns_flat_3))
                check(opns_round_2.is_same_subspace(opns_round_3))
                check(ipns_round_2.is_same_subspace(ipns_round_3))

    def validate_hyper_plane_reflection_versor(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            normal = self.random_generator.get_math_net_real_vector(n, 1)
            dist = self.random_generator.get_float_64(-5, 5)
            mirror_point = dist * normal
            versor = self.geometric_space.hyper_plane_reflection(normal, dist)
            center = self.random_generator.get_math_net_real_vector(n) * 3
            points_1 = list(list(map(lambda _: center + self.random_generator.get_math_net_real_vector(n) , range(n))))
            points_2 = list(list(map(lambda p: _apply_hyper_plane_reflection(p, dist, normal) , points_1)))
            for k in range(1, n):
                point_array_1 = list(list(points_1)[:k])
                point_array_2 = list(list(points_2)[:k])
                opns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_1))
                ipns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_1))
                opns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_1))
                ipns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_1))
                opns_flat_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_2))
                ipns_flat_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_2))
                opns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_2))
                ipns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_2))
                opns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_flat_1))
                ipns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_flat_1))
                opns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_round_1))
                ipns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_round_1))
                check(opns_flat_2.is_same_subspace(opns_flat_3))
                check(ipns_flat_2.is_same_unoriented_subspace(ipns_flat_3))
                check(opns_round_2.is_same_subspace(opns_round_3))
                check(ipns_round_2.is_same_unoriented_subspace(ipns_round_3))

    def validate_point_reflection_versor(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            reflection_center = self.random_generator.get_math_net_real_vector(n, 5)
            versor = self.geometric_space.point_reflection(reflection_center)
            center = self.random_generator.get_math_net_real_vector(n) * 3
            points_1 = list(list(map(lambda _: center + self.random_generator.get_math_net_real_vector(n) , range(n))))
            points_2 = list(list(map(lambda p: _apply_point_reflection(p, reflection_center) , points_1)))
            for k in range(1, n):
                point_array_1 = list(list(points_1)[:k])
                point_array_2 = list(list(points_2)[:k])
                opns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_1))
                ipns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_1))
                opns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_1))
                ipns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_1))
                opns_flat_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_2))
                ipns_flat_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_2))
                opns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_2))
                ipns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_2))
                opns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_flat_1))
                ipns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_flat_1))
                opns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_round_1))
                ipns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_round_1))
                check(opns_flat_2.is_same_subspace(opns_flat_3))
                check(ipns_flat_2.is_same_unoriented_subspace(ipns_flat_3))
                check(opns_round_2.is_same_subspace(opns_round_3))
                check(ipns_round_2.is_same_unoriented_subspace(ipns_round_3))

    def validate_spherical_inversion_versor(self):
        n = self.v_space_dimensions
        for i in range(0, self.iterations):
            inv_center = self.random_generator.get_math_net_real_vector(n) * 2
            inv_radius_sq = self.random_generator.get_float_64(1, 5)
            versor = self.geometric_space.spherical_inversion(inv_center, inv_radius_sq)
            center = self.random_generator.get_math_net_real_vector(n) * 3
            points_1 = list(list(map(lambda _: center + self.random_generator.get_math_net_real_vector(n, 1) * self.random_generator.get_float_64(1, 3) , range(n))))
            for k in range(1, n):
                point_array_1 = list(list(points_1)[:k])
                opns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_flat_from_points(self.euclidean_space_base, *point_array_1))
                ipns_flat_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_flat_from_points(self.euclidean_space_base, *point_array_1))
                opns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_1))
                ipns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_1))
                opns_flat_2 = self.geometric_space.normalize_blade(versor.map_subspace(opns_flat_1))
                ipns_flat_2 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_flat_1))
                opns_round_2 = self.geometric_space.normalize_blade(versor.map_subspace(opns_round_1))
                ipns_round_2 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_round_1))
                opns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_flat_2))
                ipns_flat_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_flat_2))
                opns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_round_2))
                ipns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_round_2))
                check(self.geometric_space.is_round(opns_flat_2))
                check(self.geometric_space.is_round(ipns_flat_2))
                check(self.geometric_space.is_round_or_tangent(opns_round_2))
                check(self.geometric_space.is_round_or_tangent(ipns_round_2))
                check(opns_flat_3.is_same_subspace(opns_flat_1))
                check(ipns_flat_3.is_same_subspace(ipns_flat_1))
                check(opns_round_3.is_same_subspace(opns_round_1))
                check(ipns_round_3.is_same_subspace(ipns_round_1))

    def validate_transversion_versor(self):
        n = self.v_space_dimensions
        for i in range(0, 1):
            t_vec = self.random_generator.get_math_net_real_vector(n)
            versor = self.geometric_space.transversion(t_vec)
            center = self.random_generator.get_math_net_real_vector(n) * 3
            points_1 = list(list(map(lambda _: center + self.random_generator.get_math_net_real_vector(n) , range(n))))
            points_2 = list(list(map(lambda p: _apply_conformal_transversion(p, t_vec) , points_1)))
            for k in range(1, n):
                point_array_1 = list(list(points_1)[:k])
                point_array_2 = list(list(points_2)[:k])
                opns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_1))
                ipns_round_1 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_1))
                opns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.opns_real_round(self.euclidean_space_base, *point_array_2))
                ipns_round_2 = self.geometric_space.normalize_blade(self.geometric_space.ipns_real_round(self.euclidean_space_base, *point_array_2))
                opns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(opns_round_1))
                ipns_round_3 = self.geometric_space.normalize_blade(versor.map_subspace(ipns_round_1))
                if not opns_round_2.is_same_subspace(opns_round_3):
                    print(f"{n:02d}, {k:02d} => -1")

    def get_random_tangent(self, k):
        n = self.v_space_dimensions
        center = self.random_generator.get_math_net_real_vector(n)
        attitude = self.euclidean_space_base.random_subspace(k, self.random_generator, 0.1, 10.1)
        return self.geometric_space.ipns_tangent(center, attitude)

    def validate_factor_out_vector(self):
        n = self.v_space_dimensions
        space = SylvesterQuadraticSpace.sylvester(self.random_generator.get_math_net_real_symmetric_dense_matrix(self.v_space_dimensions))
        for i in range(0, self.iterations):
            for k in range(1, n + 1):
                center = self.random_generator.get_math_net_real_vector(n) * 5
                center_cga = self.geometric_space.point(center)
                radius_squared = self.random_generator.get_float_64(-3, 3)
                attitude = self.euclidean_space_base.random_subspace(k, self.random_generator, 0.1, 10.1)
                blade = space.random_subspace(k, self.random_generator, -5, 5)
                vector = space.random_vector(self.random_generator, -5, 5)
                result_1 = blade.ga_rcp(blade.vector_left_contraction(vector.to_vector()).ga_inverse())
                result_2 = blade.inverse_projection_of_vector(vector.to_vector())
                check(result_1.is_same_subspace(result_2))

    CHECKS = (
        "validate_hodge_duals", "validate_euclidean_normals", "validate_embed_euclidean_subspace",
        "validate_opns_ipns_blade_kinds", "validate_ipns_points", "validate_ipns_spheres",
        "validate_opns_ipns_blade_duality", "validate_opns_ipns_decoding", "validate_opns_ipns_components_decoding",
        "validate_opns_ipns_hyper_sphere_components_decoding", "validate_supporting_simplex",
        "validate_opns_ipns_blade_conversion", "validate_translation_versor", "validate_scaling_versor",
        "validate_rotation_versor", "validate_hyper_plane_reflection_versor", "validate_point_reflection_versor",
        "validate_spherical_inversion_versor", "validate_transversion_versor", "validate_factor_out_vector",
    )

    def validate_all(self, min_dimensions: int = 2, max_dimensions: int = 15) -> None:
        """C# ``ValidateAll``: stops at the first failed check."""
        for n in range(min_dimensions, max_dimensions + 1):
            self.init_spaces(n, verbose=True)
            for name in self.CHECKS:
                getattr(self, name)()

    def run(self, min_dimensions: int = 2, max_dimensions: int = 15) -> list[tuple[int, str, str]]:
        """Runs every check for every dimension and returns ``(n, check, error)`` for each failure."""
        failures = []
        for n in range(min_dimensions, max_dimensions + 1):
            self.init_spaces(n)
            for name in self.CHECKS:
                if name == "validate_embed_euclidean_subspace" and self.space_class is WittCGaGeometricSpace:
                    continue  # compares GA text, whose basis indices depend on the canonical layout
                try:
                    getattr(self, name)()
                except Exception as ex:  # noqa: BLE001 - report every failure
                    line = traceback.extract_tb(ex.__traceback__)[-1]
                    if line.name != name:
                        frames = [f for f in traceback.extract_tb(ex.__traceback__) if f.name == name]
                        line = frames[-1] if frames else line
                    failures.append((n, name, f"{type(ex).__name__} at line {line.lineno}: {ex}"))
        return failures
