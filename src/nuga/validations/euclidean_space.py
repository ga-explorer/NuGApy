"""Port of ``Validations/Spaces/EuclideanSpaceAccuracyEvaluator.cs``.

The C# evaluator is the Grassmann evaluator with the metric-aware API names, the
``QuadraticSpaceAccuracyChecks`` helpers and nine additional benchmarks (metric inverse and
determinant, generator conversion, coordinate transform, accessors, storage kind, derived
properties, storage paths). This class therefore extends :class:`GrassmannSpaceAccuracyEvaluator`
and overrides exactly the benchmarks whose C# text differs.
"""

from __future__ import annotations

import math

import numpy as np

from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.quadratic_base import QuadraticSpaceMetricMatrixKind
from . import quadratic_checks
from .grassmann_space import GrassmannSpaceAccuracyEvaluator, bit_mismatches
from .reference_metric import ReferenceMetricContext
from .statistics import DataStatistics


class EuclideanSpaceAccuracyEvaluator(GrassmannSpaceAccuracyEvaluator):
    chk = quadratic_checks

    def __init__(self, dimensions: int, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(dimensions, trials, seed, verbose)
        self.space = EuclideanQuadraticSpace.euclidean(dimensions)
        self.reference = ReferenceMetricContext.from_diagonal_signs([1.0] * dimensions)

    def benchmarks(self):
        g = super().benchmarks()

        def after(name, *extra):
            i = next(j for j, f in enumerate(g) if f.__name__ == name)
            g[i + 1 : i + 1] = list(extra)

        g[g.index(self.run_hyperplane_from_grassmann_normal_benchmark)] = self.run_hyperplane_from_euclidean_normal_benchmark
        after("run_metric_matrix_structure_benchmark", self.run_metric_matrix_inverse_benchmark, self.run_metric_matrix_determinant_benchmark)
        after("run_bivector_from_rotor_similitude_benchmark", self.run_bivector_generator_conversion_benchmark)
        after("run_generalized_eigenspaces_benchmark", self.run_metric_coordinate_transform_benchmark)
        after("run_ga_text_and_latex_benchmark", self.run_validity_and_matrix_items_benchmark, self.run_metric_matrix_accessor_consistency_benchmark)
        after("run_random_generator_contracts_benchmark", self.run_storage_kind_benchmark)
        after("run_similitude_with_normals_benchmark", self.run_derived_properties_benchmark)
        after("run_kernel_determinism_benchmark", self.run_storage_path_consistency_benchmark)
        return g

    # ---------------------------------------------------------------------- metric data
    def run_metric_matrix_structure_benchmark(self):
        s = DataStatistics()
        s.add(self.frobenius(self.space.metric_matrix - np.eye(self.n)))
        self.print_results("Metric Matrix Identity Structure (‖M - I‖_F)", s)

    def run_metric_matrix_inverse_benchmark(self):
        s = DataStatistics()
        s.add(self.frobenius(self.space.metric_matrix @ self.space.metric_matrix_inverse - np.eye(self.n)))
        self.print_results("Metric Matrix Inverse (‖M·M⁻¹ - I‖_F)", s)

    def run_metric_matrix_determinant_benchmark(self):
        s = DataStatistics()
        _, log_abs, value = self.space.metric_matrix_determinant
        expected = float(np.linalg.det(self.space.metric_matrix))
        err = abs(value - expected)
        if abs(expected) > self.space.tolerances.zero:
            err += abs(1.0 / value - 1.0 / expected)
        if expected > 0:
            err += abs(log_abs - math.log(expected))
        s.add(err)
        self.print_results("Metric Determinant Data (value / inverse / log)", s)

    # ------------------------------------------------------------------ optimal rotations
    def run_optimal_frame_rotation_matrix_benchmark(self):
        s, proper = DataStatistics(), DataStatistics()
        k = min(self.n, 5)
        m = self.space.get_metric_matrix()
        for _ in range(self.trials):
            a = self._rm(self.n, k)
            b = self._random_proper_rotation() @ a
            r = self.space.get_optimal_frame_rotation_matrix(a, b)
            s.add(self.frobenius(r.T @ m @ r - m) + self.frobenius(r @ a - b) / max(1.0, self.frobenius(b)))
            proper.add(0.0 if np.linalg.det(r) > 0.0 else 1.0)
        self.print_results("Optimal Frame Rotation (isometry + reconstruction error)", s)
        self.print_results("Optimal Frame Rotation (improper result rate, det ≤ 0)", proper)

    def run_optimal_subspace_rotation_matrix_benchmark(self):
        s, proper = DataStatistics(), DataStatistics()
        k = min(self.n, 3)
        m = self.space.get_metric_matrix()
        for _ in range(self.trials):
            a = self._rm(self.n, k)
            b = self._rm(self.n, k)
            r = self.space.get_optimal_subspace_rotation_matrix(a, b)
            ra = r @ a
            projected = b @ (np.linalg.pinv(b) @ ra)
            s.add(self.frobenius(r.T @ m @ r - m) + self.frobenius(ra - projected) / self.frobenius(a))
            proper.add(0.0 if np.linalg.det(r) > 0.0 else 1.0)
        self.print_results("Optimal Subspace Rotation (isometry + span-mapping error)", s)
        self.print_results("Optimal Subspace Rotation (improper result rate, det ≤ 0)", proper)

    def run_optimal_frame_rotation_matrix_via_newton_benchmark(self):
        s, proper = DataStatistics(), DataStatistics()
        k = min(self.n, 4)
        m = self.space.get_metric_matrix()
        for _ in range(self.trials):
            a1, b1 = self._rm(self.n, k), self._rm(self.n, k)
            r1 = self.space.get_optimal_frame_rotation_matrix_via_newton(a1, b1)
            a2 = self._rm(self.n, k)
            b2 = self._random_proper_rotation() @ a2
            r2 = self.space.get_optimal_frame_rotation_matrix_via_newton(a2, b2)
            err = self.frobenius(r1.T @ m @ r1 - m) + self.frobenius(r2.T @ m @ r2 - m)
            err += self.frobenius(r2 @ a2 - b2) / max(1.0, self.frobenius(b2))
            s.add(err)
            proper.add((0.0 if np.linalg.det(r1) > 0.0 else 0.5) + (0.0 if np.linalg.det(r2) > 0.0 else 0.5))
        self.print_results("Optimal Frame Rotation via Newton (isometry + reconstruction error)", s)
        self.print_results("Optimal Frame Rotation via Newton (improper result rate, det ≤ 0)", proper)

    def run_optimal_frame_maps_benchmark(self):
        s, improper = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            e, i = self.chk.optimal_frame_maps_error(self.space, self.reference, self._random)
            s.add(e)
            improper.add(i)
        self.print_results("Optimal Frame Rotation/Isometry (+ViaNewton) reconstruction (isometry variants were untested)", s)
        self.print_results("Optimal Frame Rotation/Isometry (improper rotation rate)", improper)

    # -------------------------------------------------------------- subspace creation
    def run_hyperplane_from_euclidean_normal_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            normal = self._rv()
            weight = 2.0
            hyper = self.space.hyperplane_from_euclidean_normal(normal, weight)
            err = 0.0 if hyper.subspace_dimensions == self.n - 1 else 1.0
            err += float(np.sum(np.abs(normal @ hyper.basis_matrix)))
            err += abs(hyper.weight - weight * np.linalg.norm(normal))
            s.add(err)
        self.print_results("Hyperplane From Euclidean Normal", s)

    def run_similitude_from_bivector_matrix_benchmark(self):
        s = DataStatistics()
        m = self.space.get_metric_matrix()
        sqrt_n = math.sqrt(self.n)
        for _ in range(self.trials):
            l = self.space.random_bivector(self._random.generator).get_isometry_generator_matrix()
            sim = self.space.similitude_from_bivector_isometry_generator_matrix(l)
            r = sim.get_similarity_matrix()
            err = self.frobenius(r - self.chk.reference_exp(l)) / sqrt_n
            err += self.frobenius(r.T @ m @ r - m) + abs(sim.scaling_factor - 1.0)
            s.add(err)
        self.print_results("Similitude From Bivector Isometry Generator Matrix (‖R - exp(L)‖)", s)

    # ------------------------------------------------------------------- new benchmarks
    def run_bivector_generator_conversion_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(self.chk.generator_conversion_error(self.space, self.reference, self._random))
        self.print_results("Bivector ↔ Generator Conversion (identity, symmetric part discarded, rotor log)", s)

    def run_metric_coordinate_transform_benchmark(self):
        s = DataStatistics()
        lt = self.space.get_metric_coordinate_transform()
        err = float(np.sum(np.abs(np.diag(lt) - 1.0)))
        err += self.frobenius(lt.T @ lt - self.space.metric_matrix)
        s.add(err)
        self.print_results("Metric Coordinate Transform (LᵀL = M)", s)

    def run_validity_and_matrix_items_benchmark(self):
        s = DataStatistics()
        err = 0.0 if self.space.is_valid() else 1.0
        for i in range(self.n):
            err += abs(self.space.metric_matrix_diagonal_item(i) - 1.0)
            for j in range(self.n):
                err += abs(self.space.metric_matrix_item(i, j) - (1.0 if i == j else 0.0))
        s.add(err)
        self.print_results("Validity & Metric Matrix Item Accessors", s)

    def run_metric_matrix_accessor_consistency_benchmark(self):
        s = DataStatistics()
        err = self.frobenius(self.space.get_metric_matrix() - self.space.metric_matrix)
        err += self.frobenius(self.space.get_metric_matrix_inverse() - self.space.metric_matrix_inverse)
        s.add(err)
        self.print_results("Metric Matrix Accessor Consistency", s)

    def run_storage_kind_benchmark(self):
        s = DataStatistics()
        s.add(0.0 if self.space.metric_matrix_kind == QuadraticSpaceMetricMatrixKind.EUCLIDEAN else 1.0)
        self.print_results("Storage Kind Is Euclidean", s)

    def run_derived_properties_benchmark(self):
        sp = self.space
        s = DataStatistics()
        err = 0.0
        err += 0.0 if sp.is_non_euclidean == (not sp.is_euclidean) else 1.0
        err += 0.0 if sp.is_non_euclidean_diagonal == (sp.is_diagonal and not sp.is_euclidean) else 1.0
        err += 0.0 if sp.is_non_diagonal == (not sp.is_diagonal) else 1.0
        err += 0.0 if sp.is_euclidean else 1.0
        err += 0.0 if sp.is_diagonal else 1.0
        err += 0.0 if sp.is_positive_definite else 1.0
        err += 0.0 if sp.is_definite else 1.0
        err += 1.0 if sp.is_negative_definite else 0.0
        err += 1.0 if sp.is_degenerate else 0.0
        err += 1.0 if sp.is_galilean else 0.0
        err += 1.0 if sp.is_minkowski else 0.0
        err += 0.0 if sp.metric_rank == self.n else 1.0
        if self.n > 0:
            err += abs(sp.metric_entry_scale - 1.0)
        s.add(err)
        self.print_results("Derived & Classification Properties Consistency", s)

    def run_storage_path_consistency_benchmark(self):
        mism, dev = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            try:
                m, d = self.chk.storage_path_consistency(self.space, self._random)
                mism.add(m)
                dev.add(d)
            except Exception:  # noqa: BLE001
                mism.add(10.0)
                dev.add(10.0)
        self.print_results("Storage Paths: dense vs sparse (bit mismatches)", mism)
        self.print_results("Storage Paths: generator dense vs sparse (relative deviation)", dev)

    # ------------------------------------------------------------ cross-representation
    def run_cross_representation_consistency_benchmark(self):
        """Euclidean vs Canonical/Sylvester/Witt: bit-identical metric products and decisions."""
        try:
            from ..spaces.canonical import CanonicalQuadraticSpace
            from ..spaces.sylvester import SylvesterQuadraticSpace
            from ..spaces.witt import WittQuadraticSpace
        except ImportError:
            return  # the other representations are not ported yet

        chk = self.chk
        n = self.n
        rnd = self._random
        canonical = CanonicalQuadraticSpace.euclidean(n)
        sylvester = SylvesterQuadraticSpace.euclidean(n)
        witt = WittQuadraticSpace.euclidean(n)
        others = [canonical, sylvester, witt]
        space = self.space
        bits_s, decisions_s, deviation_s = DataStatistics(), DataStatistics(), DataStatistics()
        iso_tol = max(space.tolerances.geometric, 64.0 * chk.MACHINE_EPSILON * max(1, n))
        for _ in range(self.trials):
            try:
                bits = 0.0
                decisions = 0.0
                u = chk.random_wide_range_array(rnd, n)
                v = chk.random_wide_range_array(rnd, n)
                b = self._rm(n, min(n, 4))
                r = chk.reference_exp(chk.random_skew(rnd, n, 1.0))
                near_isometry = (1.0 + 2.0 * rnd.next_double() * iso_tol) * r
                near_zero = v * (2.0 * rnd.next_double() * space.tolerances.zero / np.linalg.norm(v))
                skew = chk.random_skew(rnd, n, 1.0)
                symmetric = chk.random_dense(rnd, n, n)
                near_skew = skew + (rnd.next_double() * space.tolerances.zero) * (symmetric + symmetric.T)
                for other in others:
                    bits += 0.0 if space.inner_product(u, v) == other.inner_product(u, v) else 1.0
                    bits += 0.0 if space.norm_squared(v) == other.norm_squared(v) else 1.0
                    bits += 0.0 if space.distance_squared(u, v) == other.distance_squared(u, v) else 1.0
                    bits += bit_mismatches(space.get_metric_gram_matrix(b), other.get_metric_gram_matrix(b))
                    decisions += 0.0 if space.is_metric_isometry(near_isometry) == other.is_metric_isometry(near_isometry) else 1.0
                    decisions += 0.0 if space.is_null_vector(near_zero) == other.is_null_vector(near_zero) else 1.0
                    decisions += 0.0 if space.is_metric_skew_symmetric(near_skew) == other.is_metric_skew_symmetric(near_skew) else 1.0
                if n >= 2:
                    plane_basis = chk.random_orthonormal_columns(rnd, n, 2)
                    weight = 4.0 * rnd.next_double() - 2.0
                    normals = space.similitude_from_bivector(space.subspace(plane_basis, weight, True)).reflection_vectors_matrix
                    for other in others:
                        bits += bit_mismatches(
                            other.similitude_from_bivector(other.subspace(plane_basis, weight, True)).reflection_vectors_matrix, normals
                        )
                gen_normals = space.similitude_from_bivector_isometry_generator_matrix(skew).reflection_vectors_matrix
                bits += bit_mismatches(canonical.similitude_from_bivector_isometry_generator_matrix(skew).reflection_vectors_matrix, gen_normals)
                bits += bit_mismatches(witt.similitude_from_bivector_isometry_generator_matrix(skew).reflection_vectors_matrix, gen_normals)
                perturbed = skew + 1e-3 * symmetric
                coefficients = space.bivector_coefficients_from_isometry_generator_matrix(perturbed)
                bits += bit_mismatches(canonical.bivector_coefficients_from_isometry_generator_matrix(perturbed), coefficients)
                bits += bit_mismatches(witt.bivector_coefficients_from_isometry_generator_matrix(perturbed), coefficients)
                bits_s.add(bits)
                decisions_s.add(decisions)
                expected = space.similitude_from_bivector_isometry_generator_matrix(skew).get_similarity_matrix()
                deviation = self.frobenius(
                    sylvester.similitude_from_bivector_isometry_generator_matrix(skew).get_similarity_matrix() - expected
                ) / math.sqrt(n)
                log_e = space.bivector_isometry_generator_matrix_from_rotor_matrix(r)
                for other in others:
                    deviation += self.frobenius(other.bivector_isometry_generator_matrix_from_rotor_matrix(r) - log_e) / max(
                        1.0, self.frobenius(log_e)
                    )
                deviation_s.add(deviation)
            except Exception:  # noqa: BLE001
                bits_s.add(10.0)
                decisions_s.add(10.0)
                deviation_s.add(10.0)
        self.print_results("Cross-Representation: Euclidean vs Canonical/Sylvester/Witt (bit mismatches)", bits_s)
        self.print_results("Cross-Representation: decisions near thresholds (disagreements)", decisions_s)
        self.print_results("Cross-Representation: Sylvester exp and all logs (relative deviation)", deviation_s)


def run_full_benchmarks(dimensions_list=None, trials: int = 1000, seed: int = 42, verbose: bool = True, min_dimensions: int = 2, max_dimensions: int = 13):
    if dimensions_list is None:
        dimensions_list = range(min_dimensions, max_dimensions + 1)
    results = []
    for n in dimensions_list:
        results.extend(EuclideanSpaceAccuracyEvaluator(n, trials, seed, verbose).run_full_benchmark())
    return results
