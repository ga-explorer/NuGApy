"""Port of ``Spaces/QuadraticSpacesWittAccuracyEvaluator.cs``: cross-representation accuracy of the space API.

WittQuadraticSpace(p, q) is the reference. CanonicalQuadraticSpace (``to_canonical_space``) and
SylvesterQuadraticSpace (``to_sylvester_space``) carry the same signature in other coordinates. The Witt metric is
M_W = H·M_C·Hᵀ with H = ``get_hadamard_matrix()`` orthogonal; y_C = Hᵀ·x_W maps Witt coordinates to canonical ones.
The Sylvester space built from the Witt space has the same metric in the same coordinates (identity frame).

Geometric results are compared in Witt coordinates (inputs go in through FromWitt, outputs come back through ToWitt);
index-defined results (basis vectors and subspaces, pseudoscalar, coordinate constructors, seeded random draws, GA
text) are compared number for number. Each benchmark keeps one statistics object for Canonical and one for Sylvester;
a maximum error above the display tolerance (1e-7) is flagged.

Python differences: ``Subspace(IEnumerable<vector>)`` is exercised with the stacked column matrix (the Python
``subspace`` takes one matrix), the array and vector overloads of ``CanonicalQuadraticSpace.Canonical`` are one
Python factory, and the C# ``LinFloat64Trivector3D`` argument of ``Trivector3D`` is its scalar.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.sylvester import SylvesterQuadraticSpace
from ..spaces.witt import WittQuadraticSpace
from ..tolerances import NumericalLinearAlgebraTolerances
from .cross_rep_common import (
    IDENTITY_FRAME, MACHINE_EPSILON, CoordinateFrame, CrossRepresentationEvaluatorBase, PerSpaceStatistics,
    bit_mismatches, compensated_bilinear, compensated_gram, compensated_product, double_double_sum,
    eigenspace_mismatch, euclidean_orthonormal_basis, fit_residual, has_eigenvalue_on_negative_axis, plucker_terms,
    random_dense, random_skew, random_wide_range_array, raw_subspace_bit_mismatches, reference_exp,
    relative_deviation, span_mismatch, subspace_mismatch, try_reference,
)
from .oracle_common import get, get_witt_configurations, rng
from .random import CsRandom
from .statistics import DataStatistics


def _det_parts(data):
    """(value, value_inverse, log_abs) of a ``(sign, log|det|, value)`` tuple."""
    sign, log_abs, value = data
    return float(value), (math.inf if value == 0 else 1.0 / float(value)), float(log_abs)


class QuadraticSpacesWittAccuracyEvaluator(CrossRepresentationEvaluatorBase):

    @property
    def compared_names(self) -> list[str]:      # B12
        return ["Canonical", "Sylvester"]

    @staticmethod
    def get_spaces(min_dim: int, max_dim: int):
        return get_witt_configurations(min_dim, max_dim)

    @classmethod
    def run_full_benchmarks(cls, trials: int = 1000, seed: int = 42, min_dimensions: int = 2,
                            max_dimensions: int = 12):
        out = []
        for name, space in cls.get_spaces(min_dimensions, max_dimensions):
            e = cls(space, name, trials, seed)
            e.run_full_benchmark()
            out.append(e)
        return out

    def __init__(self, witt_space: WittQuadraticSpace, space_name: str = "", trials: int = 1000, seed: int = 42):
        p, q = witt_space.positive_dimensions, witt_space.negative_dimensions
        super().__init__(space_name if space_name and space_name.strip() else f"Witt({p},{q})",
                         witt_space.dimensions, trials, seed)
        self.witt_space = witt_space
        self.canonical_space = witt_space.to_canonical_space()
        self.sylvester_space = witt_space.to_sylvester_space()
        self.witt_metric = np.array(witt_space.get_metric_matrix(), dtype=float)
        self.witt_metric_inverse = np.array(witt_space.get_metric_matrix_inverse(), dtype=float)
        self.hadamard = np.array(witt_space.get_hadamard_matrix(), dtype=float)
        self.canonical_frame = CoordinateFrame(self.hadamard)
        self.identity_frame = IDENTITY_FRAME

    @property
    def named_others(self):
        return [("Canonical", self.canonical_space, self.canonical_frame),
                ("Sylvester", self.sylvester_space, self.identity_frame)]

    def _stats(self) -> PerSpaceStatistics:
        return PerSpaceStatistics(["Canonical", "Sylvester"])

    def benchmarks(self):
        return [
            self.run_metric_data_benchmark, self.run_kernel_arithmetic_benchmark,
            self.run_null_vector_decision_benchmark, self.run_basis_frame_benchmark,
            self.run_predicate_decision_benchmark, self.run_similarity_detection_benchmark,
            self.run_optimal_maps_benchmark, self.run_subspace_construction_benchmark,
            self.run_basis_subspaces_catalog_benchmark, self.run_subspace_from_dictionary_benchmark,
            self.run_bivector_construction_benchmark, self.run_similitude_construction_benchmark,
            self.run_generator_conversion_benchmark, self.run_eigenspaces_benchmark,
            self.run_random_generator_benchmark, self.run_coordinate_transform_text_benchmark,
            self.run_sylvester_conversion_benchmark, self.run_sylvester_base_space_map_benchmark,
        ]

    def run_full_benchmark(self):
        w = self.witt_space
        self.out(f"--- Accuracy Benchmark: Witt Metric Cross-Representation [{self.space_name}] (dim={self.dimensions}, "
                 f"signature ({w.positive_dimensions}, {w.negative_dimensions}, 0)) over {self.trials} trials ---")
        self.out("    WittQuadraticSpace (reference) vs CanonicalQuadraticSpace / SylvesterQuadraticSpace")
        self.out("")
        for b in self.benchmarks():
            b()
        return self.results

    # -- reference implementations ------------------------------------------------------------------------------------

    def random_metric_skew_generator(self, frobenius_norm: float) -> np.ndarray:
        return random_skew(self._random, self.dimensions, frobenius_norm) @ self.witt_metric

    def reference_metric_reflection(self, normal) -> np.ndarray:
        mn = self.witt_metric @ normal
        return np.eye(self.dimensions) - (2.0 / float(normal @ mn)) * np.outer(normal, mn)

    def reference_metric_reflection_product(self, normals) -> np.ndarray:
        result = np.eye(self.dimensions)
        for col in range(normals.shape[1]):
            normal = normals[:, col].copy()
            mn = self.witt_metric @ normal
            if abs(float(normal @ mn)) < 0.25 * float(normal @ normal):
                normal = normal + mn
            result = result @ self.reference_metric_reflection(normal)
        return result

    def metric_isometry_residual(self, m) -> float:
        m = np.asarray(m, dtype=float)
        norm = float(np.linalg.norm(m))
        return float(np.linalg.norm(m.T @ (self.witt_metric @ m) - self.witt_metric)) / max(1.0, norm * norm)

    def random_strict_orthonormal_frame(self, columns: int) -> np.ndarray:
        positive = self.witt_space.positive_dimensions
        block = self.hadamard[:, :positive]
        rotation = self._random.orthogonal_matrix(positive, columns)
        return block @ rotation

    def separated_real_map(self) -> np.ndarray:
        n = self.dimensions
        d = np.diag([i + 2.0 for i in range(n)])
        q = self._random.orthogonal_matrix(n)
        return q @ (d @ q.T)

    # -- 1. metric data -----------------------------------------------------------------------------------------------

    def run_metric_data_benchmark(self):
        stats = self._stats()
        w = self.witt_space
        det = _det_parts(w.metric_matrix_determinant)
        n = self.dimensions
        for name, other, c in self.named_others:
            err = 0.0
            expected_metric = c.operator_from_witt(self.witt_metric)
            expected_inverse = c.operator_from_witt(self.witt_metric_inverse)
            err += 0.0 if get(other, "is_euclidean") == get(w, "is_euclidean") else 10.0
            err += relative_deviation(other.get_metric_matrix(), expected_metric)
            err += relative_deviation(other.get_metric_matrix_inverse(), expected_inverse)
            err += relative_deviation(other.get_metric_matrix_diagonal(), np.diag(expected_metric))
            od = _det_parts(other.metric_matrix_determinant)
            err += abs(od[0] - det[0]) + abs(od[1] - det[1]) + abs(od[2] - det[2])
            for i in range(n):
                err += abs(other.metric_matrix_diagonal_item(i) - expected_metric[i, i])
                for j in range(n):
                    err += abs(other.metric_matrix_item(i, j) - expected_metric[i, j])
            err += 0.0 if get(other, "metric_rank") == get(w, "metric_rank") else 1.0
            err += abs(get(other, "metric_entry_scale") - get(w, "metric_entry_scale"))
            err += 0.0 if get(other, "is_valid") == get(w, "is_valid") else 1.0
            for flag in ("is_positive_definite", "is_negative_definite", "is_definite", "is_degenerate",
                         "is_pseudo_euclidean", "is_non_euclidean"):
                err += 0.0 if get(other, flag) == get(w, flag) else 1.0
            err += 0.0 if get(other, "metric_check_tolerance") == get(w, "metric_check_tolerance") else 1.0
            og, wg = get(other, "base_grassmann_space"), get(w, "base_grassmann_space")
            err += 0.0 if og.dimensions == wg.dimensions else 1.0
            err += 0.0 if og.tolerances.zero == wg.tolerances.zero else 1.0
            err += 0.0 if get(og, "metric_check_tolerance") == get(wg, "metric_check_tolerance") else 1.0
            err += abs(get(other, "inverse_pseudoscalar_weight") - get(w, "inverse_pseudoscalar_weight"))
            err += 0.0 if other.tolerances.zero == w.tolerances.zero else 1.0
            err += 0.0 if other.tolerances.geometric == w.tolerances.geometric else 1.0
            err += self._representation_metric_data_errors(name)
            stats[name].add(err)
        self.print_results("Metric Data & Classification Flags vs Witt (mismatches + deviations)", stats)
        self._print_witt_layout_errors()

    def _representation_metric_data_errors(self, name: str) -> float:
        cs, ss, w = self.canonical_space, self.sylvester_space, self.witt_space
        if name == "Canonical":
            diag = np.asarray(cs.get_metric_matrix_diagonal(), dtype=float)
            return (relative_deviation(cs.to_sylvester_space().get_metric_matrix(), cs.get_metric_matrix())
                    + bit_mismatches(CanonicalQuadraticSpace.canonical(list(diag)).get_metric_matrix(),
                                     cs.get_metric_matrix())
                    + bit_mismatches(CanonicalQuadraticSpace.canonical(diag).get_metric_matrix(),
                                     cs.get_metric_matrix()))
        if name == "Sylvester":
            m = self.witt_metric
            return (relative_deviation(ss.to_sylvester_space().get_metric_matrix(), ss.get_metric_matrix())
                    + relative_deviation(ss.get_metric_matrix(), m)
                    + (0.0 if get(ss, "is_unit_scaling") else 1.0)
                    + bit_mismatches(ss.base_metric_space.get_metric_matrix(), cs.get_metric_matrix())
                    + (0.0 if get(ss.base_metric_space, "is_euclidean") == get(cs, "is_euclidean") else 1.0)
                    + relative_deviation(SylvesterQuadraticSpace.sylvester(m).get_metric_matrix(), m)
                    + relative_deviation(SylvesterQuadraticSpace.sylvester(m, w.tolerances.zero).get_metric_matrix(), m)
                    + relative_deviation(SylvesterQuadraticSpace.sylvester(m, w.tolerances).get_metric_matrix(), m))
        raise ValueError(name)

    def _print_witt_layout_errors(self):
        n = self.dimensions
        w = self.witt_space
        p, q = w.positive_dimensions, w.negative_dimensions
        h = self.hadamard
        checks: list[tuple[str, float]] = []

        def flag(check, passed):
            checks.append((check, 0.0 if passed else 1.0))

        def value(check, error):
            checks.append((check, float(error)))

        flag("p + q = n", p + q == n)
        flag("NullPairCount = min(p, q)", w.null_pair_count == min(p, q))
        flag("TailDimensions = |p - q|", w.tail_dimensions == abs(p - q))
        flag("EuclideanDimensions = TailDimensions", w.euclidean_dimensions == w.tail_dimensions)
        flag("TailSign", w.tail_sign == (1.0 if p >= q else -1.0))
        value("H^T H - I", np.linalg.norm(h.T @ h - np.eye(n)))
        value("H M_C H^T - M_W", np.linalg.norm(h @ self.canonical_space.get_metric_matrix() @ h.T - self.witt_metric)
              / max(1.0, float(np.linalg.norm(self.witt_metric))))
        value("GetHadamardMatrixInverse = H^T (bits)", bit_mismatches(w.get_hadamard_matrix_inverse(), h.T))
        value("ToSylvesterSpace() metric",
              relative_deviation(w.to_sylvester_space().get_metric_matrix(), self.witt_metric))
        value("ToMetricSpace() metric (H·M_C·H^T vs M_W)",
              bit_mismatches(self.hadamard @ self.canonical_space.get_metric_matrix() @ self.hadamard.T,
                             self.witt_metric))
        factory_tolerance = 1e-9
        with_tol = WittQuadraticSpace.witt(p, q, factory_tolerance)
        with_set = WittQuadraticSpace.witt(p, q, w.tolerances)
        expected = NumericalLinearAlgebraTolerances.from_dimensions(n, factory_tolerance)
        value("Witt(p, q, tol) metric (bits)", bit_mismatches(with_tol.get_metric_matrix(), self.witt_metric))
        value("Witt(p, q, tolerances) metric (bits)", bit_mismatches(with_set.get_metric_matrix(), self.witt_metric))
        flag("Witt(p, q, tol).Tolerances.Zero", with_tol.tolerances.zero == expected.zero)
        flag("Witt(p, q, tolerances).Tolerances.Zero", with_set.tolerances.zero == w.tolerances.zero)
        if q == 0:
            value("Euclidean(n, tol) metric (bits)",
                  bit_mismatches(WittQuadraticSpace.euclidean(n, factory_tolerance).get_metric_matrix(),
                                 self.witt_metric))
        if p == n - 1 and q == 1:
            value("Minkowski(n, tol) metric (bits)",
                  bit_mismatches(WittQuadraticSpace.minkowski(n, factory_tolerance).get_metric_matrix(),
                                 self.witt_metric))
        err = sum(e for _, e in checks)
        self.out(f"  {'Witt ref':<9} | layout / Hadamard consistency error {err:12.5E}{self._flag(err)}")
        if err > self.display_tolerance:
            for check, e in checks:
                if e > self.display_tolerance:
                    self.out(f"    {check:<44} {e:12.5E}")
        self.out("")
        self.record_single("Witt Layout / Hadamard Consistency", "Witt ref", err)

    # -- 2. kernel arithmetic -----------------------------------------------------------------------------------------

    def run_kernel_arithmetic_benchmark(self):
        arithmetic, transport = self._stats(), self._stats()
        witt_stats = DataStatistics()
        n = self.dimensions
        columns = min(n, 4)
        metrics = {name: np.array(other.get_metric_matrix(), dtype=float) for name, other, _ in self.named_others}
        for _ in range(self.trials):
            try:
                u = random_wide_range_array(self._random, n)
                v = random_wide_range_array(self._random, n)
                b = random_dense(self._random, n, columns)
                witt_stats.add(self._kernel_arithmetic_error(self.witt_space, self.witt_metric, u, v, b))
                for name, other, c in self.named_others:
                    uo, vo, bo = c.from_witt(u), c.from_witt(v), c.columns_from_witt(b)
                    arithmetic[name].add(self._kernel_arithmetic_error(other, metrics[name], uo, vo, bo))
                    transport[name].add(self._kernel_transport_error(metrics[name], uo, vo, u, v))
            except Exception:  # noqa: BLE001
                arithmetic.add_all(10.0)
                transport.add_all(10.0)
                witt_stats.add(10.0)
        title = "Kernel Arithmetic vs Compensated Reference on Own Input (normwise relative errors)"
        self.print_results(title, arithmetic)
        self.print_reference_line("Witt ref", witt_stats, title)
        self.print_results("Kernel Input Transport: exact values on FromWitt(x) vs on x (normwise relative errors)",
                           transport)

    @staticmethod
    def _kernel_arithmetic_error(space, metric, u, v, b) -> float:
        un, vn = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        uu = compensated_bilinear(metric, u, u)
        uv = compensated_bilinear(metric, u, v)
        vv = compensated_bilinear(metric, v, v)
        ds = double_double_sum(uu, (-2.0 * uv[0], -2.0 * uv[1]), vv)
        e = 0.0
        e += abs(space.inner_product(u, v) - uv[0]) / (un * vn)
        e += abs(space.norm_squared(v) - vv[0]) / (vn * vn)
        e += abs(space.distance_squared(u, v) - ds) / (un * un + vn * vn)
        e += abs(space.norm(u) - math.sqrt(abs(uu[0]))) / un
        e += abs(space.distance(u, v) - math.sqrt(abs(ds))) / (un + vn)
        e += relative_deviation(space.get_metric_gram_matrix(b), compensated_gram(metric, b))
        e += relative_deviation(space.get_metric_weighted_vector(u), compensated_product(metric, u.reshape(-1, 1))[:, 0])
        e += relative_deviation(space.get_metric_weighted_column_vectors(b), compensated_product(metric, b))
        return e

    def _kernel_transport_error(self, metric_other, uo, vo, u, v) -> float:
        un, vn = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        uvo = compensated_bilinear(metric_other, uo, vo)[0]
        uvw = compensated_bilinear(self.witt_metric, u, v)[0]
        vvo = compensated_bilinear(metric_other, vo, vo)[0]
        vvw = compensated_bilinear(self.witt_metric, v, v)[0]
        return (abs(uvo - uvw) / (un * vn) + abs(vvo - vvw) / (vn * vn)
                + abs(math.sqrt(abs(vvo)) - math.sqrt(abs(vvw))) / vn)

    # -- 3. null-vector decisions -------------------------------------------------------------------------------------

    def run_null_vector_decision_benchmark(self):
        stats = self._stats()
        w = self.witt_space
        zero_tol = w.tolerances.zero
        zero = np.zeros(self.dimensions)
        for _ in range(self.trials):
            try:
                v = self._random.real_vector(self.dimensions)
                direction = v / np.linalg.norm(v)
                near_null = direction * (2.0 * self._random.next_double() * zero_tol)
                near_non_null = direction * ((2.0 + 2.0 * self._random.next_double()) * zero_tol)
                isotropic = np.asarray(w.basis_vector(0), dtype=float)
                for name, other, c in self.named_others:
                    errors = 0.0
                    for x in (zero, near_null, near_non_null, v, isotropic):
                        errors += 0.0 if w.is_null_vector(x) == other.is_null_vector(c.from_witt(x)) else 1.0
                    stats[name].add(errors)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Null Vector Decisions vs Witt (disagreements)", stats)

    # -- 4. basis frames ----------------------------------------------------------------------------------------------

    @staticmethod
    def _accepts(space, a, b) -> bool:
        try:
            space.validate_frame_pair(a, b)
            return True
        except ValueError:
            return False

    def run_basis_frame_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        w = self.witt_space
        columns = min(n, 4)
        indices = list(dict.fromkeys([0, n // 2, n - 1]))
        for _ in range(self.trials):
            try:
                frame = random_dense(self._random, n, columns)
                mismatched = random_dense(self._random, n, columns + 1)
                witt_accepts = self._accepts(w, frame, frame)
                witt_rejects = not self._accepts(w, frame, mismatched)
                for name, other, c in self.named_others:
                    err = 0.0
                    for i in range(n):
                        err += bit_mismatches(other.basis_vector(i), w.basis_vector(i))
                    if n >= 2:
                        err += bit_mismatches(other.basis_column_vectors(0, n - 1), w.basis_column_vectors(0, n - 1))
                    err += bit_mismatches(other.basis_column_vectors(*indices), w.basis_column_vectors(*indices))
                    err += relative_deviation(
                        c.columns_to_witt(other.get_reciprocal_frame(c.columns_from_witt(frame))),
                        w.get_reciprocal_frame(frame))
                    other_accepts = self._accepts(other, c.columns_from_witt(frame), c.columns_from_witt(frame))
                    other_rejects = not self._accepts(other, c.columns_from_witt(frame),
                                                      c.columns_from_witt(mismatched))
                    err += 0.0 if other_accepts == witt_accepts else 1.0
                    err += 0.0 if other_rejects == witt_rejects else 1.0
                    stats[name].add(err)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Basis Frames & Reciprocal Frames vs Witt (bit mismatches + deviations)", stats)

    # -- 5. predicate decisions ---------------------------------------------------------------------------------------

    def run_predicate_decision_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        w = self.witt_space
        columns = min(w.positive_dimensions, 3)
        neg_identity = -np.eye(n)
        isometry_tol = max(w.tolerances.geometric, 64.0 * MACHINE_EPSILON * max(1, n))
        zero_tol = w.tolerances.zero
        neg_on_cut = has_eigenvalue_on_negative_axis(neg_identity)
        for _ in range(self.trials):
            try:
                generator = self.random_metric_skew_generator(1.0)
                rotor = reference_exp(generator)
                reflection_count = 1 + self._random.next(max(1, n))
                improper = self.reference_metric_reflection_product(random_dense(self._random, n, reflection_count))
                rotor_on_cut = has_eigenvalue_on_negative_axis(rotor)
                improper_on_cut = has_eigenvalue_on_negative_axis(improper)
                margin = 0.25 if self._random.next(2) == 0 else 4.0
                near_isometry = (1.0 + margin * isometry_tol) * rotor
                dense = self._random.real_matrix(n, n)
                orthonormal = self.random_strict_orthonormal_frame(columns) if columns > 0 else np.zeros((n, 0))
                symmetric = random_dense(self._random, n, n) + random_dense(self._random, n, n).T
                symmetric = symmetric / np.linalg.norm(symmetric)
                skew_margin = 0.1 if self._random.next(2) == 0 else 10.0
                near_skew = generator + (skew_margin * zero_tol) * symmetric
                euclidean_skew = random_skew(self._random, n, 1.0)
                for name, other, c in self.named_others:
                    op = c.operator_from_witt
                    cols = c.columns_from_witt

                    def agree(f, x, g):
                        return 0.0 if f(w, x) == f(other, g(x)) else 1.0

                    e = 0.0
                    e += agree(lambda s, x: s.is_metric_isometry(x), near_isometry, op)
                    e += agree(lambda s, x: s.is_isometry_map(x), rotor, op)
                    e += agree(lambda s, x: s.is_isometry_map(x), improper, op)
                    e += agree(lambda s, x: s.is_isometry_map(x), dense, op)
                    e += agree(lambda s, x: s.is_anti_isometry_map(x), neg_identity, op)
                    e += agree(lambda s, x: s.is_anti_isometry_map(x), dense, op)
                    if columns > 0:
                        e += agree(lambda s, x: s.is_metric_orthonormal(x), orthonormal, cols)
                        e += agree(lambda s, x: s.is_metric_pseudo_orthonormal(x), orthonormal, cols)
                        e += agree(lambda s, x: s.check_column_euclidean_gram(x, False), orthonormal, cols)
                        e += agree(lambda s, x: s.check_column_euclidean_gram(x, True), orthonormal, cols)
                    e += agree(lambda s, x: s.is_metric_orthonormal(x), dense, cols)
                    e += agree(lambda s, x: s.gram_matches_euclidean(x, 1.0), rotor, op)
                    e += agree(lambda s, x: s.gram_matches_euclidean(x, 1.0), dense, op)
                    e += agree(lambda s, x: s.gram_matches_euclidean(x, -1.0), dense, op)
                    for x in (generator, symmetric, near_skew, euclidean_skew):
                        e += agree(lambda s, y: s.is_metric_skew_symmetric(y), x, op)
                    if not rotor_on_cut:
                        e += agree(lambda s, x: s.is_bivector_exp(x), rotor, op)
                    if not improper_on_cut:
                        e += agree(lambda s, x: s.is_bivector_exp(x), improper, op)
                    if not neg_on_cut:
                        e += agree(lambda s, x: s.is_bivector_exp(x), neg_identity, op)
                    stats[name].add(e)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Metric Predicate Decisions vs Witt (disagreements)", stats)

    # -- 6. similarity detection --------------------------------------------------------------------------------------

    def run_similarity_detection_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        w = self.witt_space
        for _ in range(self.trials):
            try:
                scale = 1.0 + self._random.next_double()
                scale_sq = scale * scale
                s = scale * reference_exp(self.random_metric_skew_generator(1.0))
                dense = self._random.real_matrix(n, n)
                ratio_res, ratio_sigma = w.get_similarity_map_ratio(s)
                eu_res, eu_sigma = w.get_euclidean_similarity_map_ratio(s)
                is_sim, sim_sigma = w.is_similarity_map(s)
                reject, _ = w.is_similarity_map(dense)
                scale_est = w.estimate_similarity_scale(s)
                scale_sq_est = w.estimate_similarity_scale_squared(s)
                for name, other, c in self.named_others:
                    so = c.operator_from_witt(s)
                    do = c.operator_from_witt(dense)
                    e = 0.0
                    r, sigma = other.get_similarity_map_ratio(so)
                    e += abs(r - ratio_res) / max(1.0, scale_sq) + abs(sigma - ratio_sigma) / ratio_sigma
                    r, sigma = other.get_euclidean_similarity_map_ratio(so)
                    e += abs(r - eu_res) / max(1.0, scale_sq) + abs(sigma - eu_sigma) / eu_sigma
                    ok, sigma = other.is_similarity_map(so)
                    e += (0.0 if ok == is_sim else 1.0) + abs(sigma - sim_sigma) / sim_sigma
                    e += 0.0 if other.is_similarity_map(do)[0] == reject else 1.0
                    e += abs(other.estimate_similarity_scale(so) - scale_est) / scale
                    e += abs(other.estimate_similarity_scale_squared(so) - scale_sq_est) / scale_sq
                    stats[name].add(e)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Similarity Detection vs Witt (deviations + decision disagreements)", stats)

    # -- 7. optimal maps ----------------------------------------------------------------------------------------------

    def run_optimal_maps_benchmark(self):
        stats = self._stats()
        worst = {name: {} for name, _, _ in self.named_others}
        n = self.dimensions
        w = self.witt_space
        columns = min(n, 4)
        for _ in range(self.trials):
            try:
                a = random_dense(self._random, n, columns)
                b = random_dense(self._random, n, columns)
                rotor = reference_exp(self.random_metric_skew_generator(0.3))
                a_rot = random_dense(self._random, n, columns)
                b_rot = rotor @ a_rot
                improper = self.reference_metric_reflection_product(
                    random_dense(self._random, n, 1 + self._random.next(max(1, n))))
                b_imp = improper @ a_rot
                weights = np.array([0.5 + self._random.next_double() for _ in range(columns)])
                rotation_scale = max(1.0, float(np.linalg.norm(b_rot)))
                isometry_scale = max(1.0, float(np.linalg.norm(b_imp)))
                basis_a = euclidean_orthonormal_basis(a)
                basis_b = euclidean_orthonormal_basis(b)

                def subspace_objective(r):
                    image = r @ basis_a
                    return float(np.linalg.norm(image - basis_b @ (basis_b.T @ image)))

                def exact_fit(r, target, scale):
                    return fit_residual(r, a_rot, target) / scale + self.metric_isometry_residual(r)

                def same_quality(r, reference):
                    obj, ref = subspace_objective(r), subspace_objective(reference)
                    return (abs(obj - ref) / max(1.0, ref)
                            + abs(self.metric_isometry_residual(r) - self.metric_isometry_residual(reference)))

                reference = {
                    "GetOptimalFrameRotationMatrix": try_reference(
                        lambda: w.get_optimal_frame_rotation_matrix(a_rot, b_rot)),
                    "GetOptimalFrameIsometryMatrix": try_reference(
                        lambda: w.get_optimal_frame_isometry_matrix(a_rot, b_imp)),
                    "GetOptimalFrameRotationMatrixViaNewton": try_reference(
                        lambda: w.get_optimal_frame_rotation_matrix_via_newton(a_rot, b_rot)),
                    "GetOptimalFrameIsometryMatrixViaNewton": try_reference(
                        lambda: w.get_optimal_frame_isometry_matrix_via_newton(a_rot, b_imp)),
                    "GetOptimalFrameRotationMatrix (weighted)": try_reference(
                        lambda: w.get_optimal_frame_rotation_matrix(a_rot, b_rot, weights)),
                    "GetOptimalFrameIsometryMatrix (weighted)": try_reference(
                        lambda: w.get_optimal_frame_isometry_matrix(a_rot, b_imp, weights)),
                    "GetOptimalSubspaceRotationMatrix": try_reference(
                        lambda: w.get_optimal_subspace_rotation_matrix(a, b)),
                    "GetOptimalSubspaceRotationMatrix (weighted)": try_reference(
                        lambda: w.get_optimal_subspace_rotation_matrix(a, b, weights)),
                    "AlignBases": try_reference(lambda: w.align_bases(a_rot, b_rot)[1]),
                }
                for name, other, c in self.named_others:
                    ao, bo = c.columns_from_witt(a), c.columns_from_witt(b)
                    aro, bro, bio = c.columns_from_witt(a_rot), c.columns_from_witt(b_rot), c.columns_from_witt(b_imp)
                    worst_other = worst[name]
                    state = {"aligned": None, "total": 0.0}

                    def score(check, solve, quality):
                        witt_result = reference[check]
                        try:
                            result = c.operator_to_witt(solve())
                        except MemoryError:
                            raise
                        except Exception:  # noqa: BLE001
                            result = None
                        if witt_result is None:
                            value = 0.0 if result is None else 1.0
                        elif result is None:
                            value = 10.0
                        else:
                            try:
                                value = quality(result, witt_result)
                            except Exception:  # noqa: BLE001
                                value = 10.0
                            if not math.isfinite(value):
                                value = 10.0
                        state["total"] += value
                        worst_other[check] = max(worst_other.get(check, 0.0), value)

                    def align():
                        aligned, sim = other.align_bases(aro, bro)
                        state["aligned"] = c.columns_to_witt(aligned)
                        return sim

                    score("GetOptimalFrameRotationMatrix", lambda: other.get_optimal_frame_rotation_matrix(aro, bro),
                          lambda r, _: exact_fit(r, b_rot, rotation_scale))
                    score("GetOptimalFrameIsometryMatrix", lambda: other.get_optimal_frame_isometry_matrix(aro, bio),
                          lambda r, _: exact_fit(r, b_imp, isometry_scale))
                    score("GetOptimalFrameRotationMatrixViaNewton",
                          lambda: other.get_optimal_frame_rotation_matrix_via_newton(aro, bro),
                          lambda r, _: exact_fit(r, b_rot, rotation_scale))
                    score("GetOptimalFrameIsometryMatrixViaNewton",
                          lambda: other.get_optimal_frame_isometry_matrix_via_newton(aro, bio),
                          lambda r, _: exact_fit(r, b_imp, isometry_scale))
                    score("GetOptimalFrameRotationMatrix (weighted)",
                          lambda: other.get_optimal_frame_rotation_matrix(aro, bro, weights),
                          lambda r, _: exact_fit(r, b_rot, rotation_scale))
                    score("GetOptimalFrameIsometryMatrix (weighted)",
                          lambda: other.get_optimal_frame_isometry_matrix(aro, bio, weights),
                          lambda r, _: exact_fit(r, b_imp, isometry_scale))
                    score("GetOptimalSubspaceRotationMatrix",
                          lambda: other.get_optimal_subspace_rotation_matrix(ao, bo), same_quality)
                    score("GetOptimalSubspaceRotationMatrix (weighted)",
                          lambda: other.get_optimal_subspace_rotation_matrix(ao, bo, weights), same_quality)
                    score("AlignBases", align,
                          lambda s, _: (relative_deviation(state["aligned"], s @ a_rot)
                                        + relative_deviation(state["aligned"], b_rot)
                                        + self.metric_isometry_residual(s)))
                    stats[name].add(state["total"])
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Optimal Maps & Alignment vs Exact Fit / Witt Quality (residuals + agreement)", stats)
        for name, _, _ in self.named_others:
            self.print_worst_per_check(name, worst[name])

    # -- 8. subspace construction -------------------------------------------------------------------------------------

    def run_subspace_construction_benchmark(self):
        mismatch_stats, bit_stats = self._stats(), self._stats()
        n = self.dimensions
        columns = min(n, 3)
        plane_columns = min(2, n)
        orthonormal_columns = min(2, self.witt_space.positive_dimensions)
        breakdown: list[tuple[str, float]] = []
        for trial in range(self.trials):
            try:
                plane_basis = self._random.orthogonal_matrix(n, plane_columns)
                if n >= 2:
                    a, b1 = plane_basis[:, 0], plane_basis[:, 1]
                    plane_skew = np.outer(a, b1) - np.outer(b1, a)
                else:
                    plane_skew = np.zeros((1, 1))
                metric_orthonormal = (self.random_strict_orthonormal_frame(orthonormal_columns)
                                      if orthonormal_columns > 0 else np.zeros((n, 0)))
                vector_array = np.array([2.0 * self._random.next_double() - 1.0 for _ in range(n)])
                inputs = dict(
                    weight=1.5 + self._random.next_double(), vector=self._random.real_vector(n),
                    second_vector=self._random.real_vector(n), normal=self._random.real_vector(n),
                    vector_array=vector_array, short_array=vector_array[:max(1, n - 1)].copy(),
                    basis=self._random.real_matrix(n, columns), orthonormal_basis=metric_orthonormal,
                    plane_skew=plane_skew)
                m, b = self._subspace_construction_errors(self.canonical_space, self.canonical_frame, inputs,
                                                          breakdown if trial == 0 else None)
                mismatch_stats["Canonical"].add(m)
                bit_stats["Canonical"].add(b)
                m, b = self._subspace_construction_errors(self.sylvester_space, self.identity_frame, inputs)
                mismatch_stats["Sylvester"].add(m)
                bit_stats["Sylvester"].add(b)
            except Exception:  # noqa: BLE001
                mismatch_stats.add_all(10.0)
                bit_stats.add_all(10.0)
        self.print_results("Subspace Construction vs Witt (dimensions / oriented weight / span)", mismatch_stats)
        self.print_results("Subspace Construction vs Witt (index-defined constructions, bit mismatches)", bit_stats)
        self.print_breakdown("Canonical (per construction, trial 0)", breakdown)

    def _subspace_construction_errors(self, space, c: CoordinateFrame, x: dict, breakdown=None):
        n = self.dimensions
        w = self.witt_space
        acc = {"mismatch": 0.0, "bits": 0.0}

        def geometric(check, actual, expected, orientation=1.0):
            e = subspace_mismatch(actual, expected, c, orientation)
            acc["mismatch"] += e
            if breakdown is not None:
                breakdown.append((check, e))

        def index_defined(check, actual, expected):
            e = raw_subspace_bit_mismatches(actual, expected)
            acc["bits"] += e
            if breakdown is not None:
                breakdown.append((check, e))

        orientation = 1.0 if c.is_identity else float(np.sign(np.linalg.det(self.hadamard)))
        wt = x["weight"]
        fv, fs, fn = c.from_witt(x["vector"]), c.from_witt(x["second_vector"]), c.from_witt(x["normal"])
        fb, fo = c.columns_from_witt(x["basis"]), c.columns_from_witt(x["orthonormal_basis"])
        fps = c.operator_from_witt(x["plane_skew"])
        fva = c.from_witt(x["vector_array"])
        fsa = c.from_witt(x["second_vector"])
        padded = np.zeros(n)
        padded[:len(x["short_array"])] = x["short_array"]
        fsh = c.from_witt(padded)

        geometric("Scalar", space.scalar(wt), w.scalar(wt))
        geometric("ScalarZero", space.scalar_zero(), w.scalar_zero())
        geometric("VectorZero", space.vector_zero(), w.vector_zero())
        geometric("Vector(v, w)", space.vector(fv, weight=wt), w.vector(x["vector"], weight=wt))
        geometric("Vector(array)", space.vector(fva), w.vector(x["vector_array"]))
        geometric("Vector(short array)", space.vector(fsh), w.vector(x["short_array"]))
        geometric("Vector()", space.vector(), w.vector())
        geometric("HyperplaneFromEuclideanNormal", space.hyperplane_from_euclidean_normal(fn, wt),
                  w.hyperplane_from_euclidean_normal(x["normal"], wt), orientation)
        geometric("Subspace(basis)", space.subspace(fb, wt), w.subspace(x["basis"], wt))
        geometric("Subspace(orthonormal)", space.subspace(fo, wt, True), w.subspace(x["orthonormal_basis"], wt, True))
        geometric("SubspaceFromColumns", space.subspace_from_columns(fb), w.subspace_from_columns(x["basis"]))
        geometric("SubspaceFromRows", space.subspace_from_rows(fb.T), w.subspace_from_rows(x["basis"].T))
        geometric("Subspace(IEnumerable)", space.subspace(np.column_stack(list(fb.T)) if fb.shape[1] else fb),
                  w.subspace(np.column_stack(list(x["basis"].T)) if x["basis"].shape[1] else x["basis"]))
        if n >= 2:
            geometric("BivectorSubspace(u, v, w)", space.bivector_subspace(fv, fs, wt),
                      w.bivector_subspace(x["vector"], x["second_vector"], wt))
            geometric("BivectorSubspace(double[], double[], w)", space.bivector_subspace(list(fva), list(fsa), wt),
                      w.bivector_subspace(list(x["vector_array"]), list(x["second_vector"]), wt))
            geometric("BivectorSubspaceFromMatrix", space.bivector_subspace_from_matrix(fps),
                      w.bivector_subspace_from_matrix(x["plane_skew"]))
        index_defined("Pseudoscalar", space.pseudoscalar(wt), w.pseudoscalar(wt))
        index_defined("BasisSubspace(0)", space.basis_subspace(0), w.basis_subspace(0))
        index_defined("BasisSubspace(1, w)", space.basis_subspace(1, weight=wt), w.basis_subspace(1, weight=wt))
        if n >= 2:
            index_defined("BasisSubspace(0, n−1)", space.basis_subspace(0, n - 1), w.basis_subspace(0, n - 1))
        indices = list(dict.fromkeys([0, n // 2, n - 1]))
        index_defined("BasisSubspace(indices)", space.basis_subspace(*indices), w.basis_subspace(*indices))
        if n == 2:
            index_defined("BivectorSubspace2D", space.bivector_subspace_2d(1.5), w.bivector_subspace_2d(1.5))
        if n == 3:
            index_defined("BivectorSubspace3D", space.bivector_subspace_3d(1.0, 2.0, 3.0),
                          w.bivector_subspace_3d(1.0, 2.0, 3.0))
            index_defined("Trivector3D", space.trivector_3d(5.0), w.trivector_3d(5.0))
        concatenation = space.concatenate_bases(space.subspace(fo, 1.0, True), space.vector(fv, weight=wt))
        expected = w.concatenate_bases(w.subspace(x["orthonormal_basis"], 1.0, True), w.vector(x["vector"], weight=wt))
        e = span_mismatch(c.columns_to_witt(concatenation), expected)
        acc["mismatch"] += e
        if breakdown is not None:
            breakdown.append(("ConcatenateBases (span)", e))
        return acc["mismatch"], acc["bits"]

    # -- 9. basis-subspace catalogues ---------------------------------------------------------------------------------

    def run_basis_subspaces_catalog_benchmark(self):
        stats = self._stats()
        stats["Canonical"].add(self._basis_subspaces_catalog_errors(self.canonical_space))
        stats["Sylvester"].add(self._basis_subspaces_catalog_errors(self.sylvester_space))
        self.print_results("Basis Subspace Catalogues vs Witt (bit mismatches)", stats)

    def _basis_subspaces_catalog_errors(self, space) -> float:
        w = self.witt_space
        err = 0.0
        expected_all, actual_all = list(w.basis_subspaces()), list(space.basis_subspaces())
        err += 0.0 if len(actual_all) == len(expected_all) else 1.0
        for a, e in zip(actual_all, expected_all):
            err += raw_subspace_bit_mismatches(a, e)
        for grade in range(self.dimensions + 1):
            expected_g, actual_g = list(w.basis_subspaces(grade)), list(space.basis_subspaces(grade))
            err += 0.0 if len(actual_g) == len(expected_g) else 1.0
            for a, e in zip(actual_g, expected_g):
                err += raw_subspace_bit_mismatches(a, e)
        return err

    # -- 10. subspace from blade terms --------------------------------------------------------------------------------

    def run_subspace_from_dictionary_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        trials = min(self.trials, 20 * (n + 1))
        for trial in range(trials):
            try:
                grade = trial % (n + 1)
                weight = (-1.0 if self._random.next(2) == 0 else 1.0) * (0.5 + 1.5 * self._random.next_double())
                basis = random_dense(self._random, n, grade)
                stats["Canonical"].add(self._subspace_from_dictionary_errors(
                    self.canonical_space, self.canonical_frame, basis, grade, weight))
                stats["Sylvester"].add(self._subspace_from_dictionary_errors(
                    self.sylvester_space, self.identity_frame, basis, grade, weight))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Subspace From Blade Terms vs Witt (dimensions / oriented weight / span)", stats)

    def _subspace_from_dictionary_errors(self, space, c, basis, grade, weight) -> float:
        n = self.dimensions
        w = self.witt_space
        expected = w.subspace_from_blade_terms(plucker_terms(basis, grade, weight, n))
        actual = space.subspace_from_blade_terms(plucker_terms(c.columns_from_witt(basis), grade, weight, n))
        return (subspace_mismatch(actual, expected, c)
                + subspace_mismatch(space.subspace_from_blade_terms({}), w.subspace_from_blade_terms({}), c))

    # -- 11. bivector construction ------------------------------------------------------------------------------------

    def run_bivector_construction_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        for _ in range(self.trials):
            try:
                # B10: draw a true generator once (skew coefficients are NOT generators
                # in a non-Euclidean Witt metric: the forward map is G = C·M; passing
                # raw C only round-trips when M = I).
                coefficients = random_skew(self._random, n, 1.0)
                inputs = dict(coefficients=coefficients,
                              rotor=reference_exp(0.5 * self.random_metric_skew_generator(1.0)),
                              generator=self.witt_space.bivector_isometry_generator_from_coefficients_matrix(coefficients),
                              u=self._random.real_vector(n), v=self._random.real_vector(n),
                              plane_weight=0.5 + 1.5 * self._random.next_double())
                stats["Canonical"].add(self._bivector_construction_errors(self.canonical_space, self.canonical_frame,
                                                                          inputs))
                stats["Sylvester"].add(self._bivector_construction_errors(self.sylvester_space, self.identity_frame,
                                                                          inputs))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Bivector Construction vs Witt (relative deviations)", stats)

    def _bivector_construction_errors(self, space, c, x) -> float:
        w = self.witt_space

        def compare(actual, expected):
            return relative_deviation(c.operator_to_witt(actual.coefficients_matrix), expected.coefficients_matrix)

        err = 0.0
        err += compare(space.zero_bivector(), w.zero_bivector())
        err += compare(space.bivector_from_coefficients_matrix(c.operator_from_witt(x["coefficients"])),
                       w.bivector_from_coefficients_matrix(x["coefficients"]))
        err += compare(space.bivector_from_isometry_generator_matrix(c.operator_from_witt(x["generator"])),
                       w.bivector_from_isometry_generator_matrix(x["generator"]))
        err += compare(space.bivector_from_outer_product(c.from_witt(x["u"]), c.from_witt(x["v"])),
                       w.bivector_from_outer_product(x["u"], x["v"]))
        if self.dimensions >= 2:
            plane = space.bivector_subspace(c.from_witt(x["u"]), c.from_witt(x["v"]), x["plane_weight"])
            expected_plane = w.bivector_subspace(x["u"], x["v"], x["plane_weight"])
            err += compare(space.bivector_from_subspace(plane), w.bivector_from_subspace(expected_plane))
            err += compare(space.bivector_from_subspace_sum([plane, plane]),
                           w.bivector_from_subspace_sum([expected_plane, expected_plane]))
        err += compare(space.bivector_from_rotor_matrix(c.operator_from_witt(x["rotor"])),
                       w.bivector_from_rotor_matrix(x["rotor"]))
        err += compare(space.bivector_from_rotor_similitude(
            space.similitude_from_isometry_matrix(c.operator_from_witt(x["rotor"]), 1.0)),
            w.bivector_from_rotor_similitude(w.similitude_from_isometry_matrix(x["rotor"], 1.0)))
        return err

    # -- 12. similitude construction ----------------------------------------------------------------------------------

    def run_similitude_construction_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        plane_columns = min(2, n)
        for _ in range(self.trials):
            try:
                plane_basis = self._random.orthogonal_matrix(n, plane_columns)
                if n >= 2:
                    a, b = plane_basis[:, 0], plane_basis[:, 1]
                    plane_skew = 0.4 * (np.outer(a, b) - np.outer(b, a))
                else:
                    plane_skew = np.zeros((1, 1))
                inputs = dict(
                    scale=0.5 + self._random.next_double(), plane_weight=0.5 + self._random.next_double(),
                    u=self._random.real_vector(n), v=self._random.real_vector(n),
                    generator=self.random_metric_skew_generator(0.5), plane_skew=plane_skew,
                    normals=self._random.real_matrix(n, min(n, 3)),
                    rotor=reference_exp(self.random_metric_skew_generator(0.5)),
                )
                inputs["improper"] = self.reference_metric_reflection_product(self._random.real_matrix(n, min(n, 3)))
                stats["Canonical"].add(self._similitude_construction_errors(self.canonical_space,
                                                                            self.canonical_frame, inputs))
                stats["Sylvester"].add(self._similitude_construction_errors(self.sylvester_space,
                                                                            self.identity_frame, inputs))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Similitude Construction vs Witt (relative deviations)", stats)

    def _similitude_construction_errors(self, space, c, x) -> float:
        w = self.witt_space

        def compare(actual, expected, with_normals):
            e = (relative_deviation(c.operator_to_witt(actual.get_similarity_matrix()), expected.get_similarity_matrix())
                 + relative_deviation(get(actual, "scaling_factor"), get(expected, "scaling_factor")))
            if with_normals:
                e += relative_deviation(c.columns_to_witt(get(actual, "reflection_vectors_matrix")),
                                        get(expected, "reflection_vectors_matrix"))
            return e

        s = x["scale"]
        err = 0.0
        err += compare(space.identity_similitude(s), w.identity_similitude(s), False)
        err += compare(space.similitude(c.columns_from_witt(x["normals"]), s), w.similitude(x["normals"], s), True)
        err += compare(space.similitude_from_bivector_coefficients_matrix(c.operator_from_witt(x["plane_skew"])),
                       w.similitude_from_bivector_coefficients_matrix(x["plane_skew"]), False)
        err += compare(space.similitude_from_bivector_isometry_generator_matrix(c.operator_from_witt(x["generator"])),
                       w.similitude_from_bivector_isometry_generator_matrix(x["generator"]), False)
        err += compare(space.similitude_from_isometry_matrix(c.operator_from_witt(x["rotor"]), s),
                       w.similitude_from_isometry_matrix(x["rotor"], s), False)
        err += compare(space.similitude_from_isometry_matrix(c.operator_from_witt(x["improper"]), s),
                       w.similitude_from_isometry_matrix(x["improper"], s), False)
        err += compare(space.similitude_from_similarity_matrix(c.operator_from_witt(s * x["rotor"])),
                       w.similitude_from_similarity_matrix(s * x["rotor"]), False)
        if self.dimensions >= 2:
            plane = space.bivector_subspace(c.from_witt(x["u"]), c.from_witt(x["v"]), x["plane_weight"])
            expected_plane = w.bivector_subspace(x["u"], x["v"], x["plane_weight"])
            err += compare(space.similitude_from_bivector(plane, s), w.similitude_from_bivector(expected_plane, s),
                           False)
            err += compare(space.similitude_from_bivector(
                space.bivector_from_coefficients_matrix(c.operator_from_witt(x["plane_skew"]))),
                w.similitude_from_bivector(w.bivector_from_coefficients_matrix(x["plane_skew"])), False)
        return err

    # -- 13. generator conversion -------------------------------------------------------------------------------------

    def run_generator_conversion_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        w = self.witt_space
        for _ in range(self.trials):
            try:
                coefficients = random_skew(self._random, n, 1.0)
                generator = self.random_metric_skew_generator(1.0)
                symmetric = random_dense(self._random, n, n) + random_dense(self._random, n, n).T
                perturbed = generator + 1e-3 * symmetric
                small_rotor = reference_exp(0.2 * generator)
                rotor = reference_exp(generator)
                for name, other, c in self.named_others:
                    to, fr = c.operator_to_witt, c.operator_from_witt
                    e = 0.0
                    e += relative_deviation(to(other.bivector_isometry_generator_from_coefficients_matrix(fr(coefficients))),
                                            w.bivector_isometry_generator_from_coefficients_matrix(coefficients))
                    e += relative_deviation(to(other.bivector_coefficients_from_isometry_generator_matrix(fr(generator))),
                                            w.bivector_coefficients_from_isometry_generator_matrix(generator))
                    e += relative_deviation(to(other.bivector_coefficients_from_isometry_generator_matrix(fr(perturbed))),
                                            w.bivector_coefficients_from_isometry_generator_matrix(perturbed))
                    e += relative_deviation(to(other.bivector_coefficients_matrix_from_rotor_matrix(fr(small_rotor))),
                                            w.bivector_coefficients_matrix_from_rotor_matrix(small_rotor))
                    e += relative_deviation(to(other.bivector_isometry_generator_matrix_from_rotor_matrix(fr(rotor))),
                                            w.bivector_isometry_generator_matrix_from_rotor_matrix(rotor))
                    stats[name].add(e)
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Generator Conversion & Rotor Logarithms vs Witt (relative deviations)", stats)

    # -- 14. eigenspaces ----------------------------------------------------------------------------------------------

    def run_eigenspaces_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        for _ in range(self.trials):
            try:
                m = self._random.real_matrix(n, n)
                separated = self.separated_real_map()
                for name, space, c in (("Canonical", self.canonical_space, self.canonical_frame),
                                       ("Sylvester", self.sylvester_space, self.identity_frame)):
                    stats[name].add(self._eigenspace_errors(space, c, m) + self._eigenspace_errors(space, c, separated))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Eigenspace Decompositions vs Witt (eigenvalue pairs + subspace mismatches)", stats)

    def _eigenspace_errors(self, space, c, linear_map) -> float:
        w = self.witt_space
        mo = c.operator_from_witt(linear_map)
        return (eigenspace_mismatch(w.get_standard_eigenspaces(linear_map), space.get_standard_eigenspaces(mo), c)
                + eigenspace_mismatch(w.get_invariant_eigenspaces(linear_map), space.get_invariant_eigenspaces(mo), c)
                + eigenspace_mismatch(w.get_generalized_eigenspaces(linear_map),
                                      space.get_generalized_eigenspaces(mo), c))

    # -- 15. random generators ----------------------------------------------------------------------------------------

    def run_random_generator_benchmark(self):
        stats = self._stats()
        n = self.dimensions
        grade = min(2, max(1, n - 1))
        cb: list = []
        sb: list = []
        for trial in range(self.trials):
            try:
                first = trial == 0
                stats["Canonical"].add(self._random_generator_errors(self.canonical_space, self.canonical_frame, trial,
                                                                     grade, cb if first else None))
                stats["Sylvester"].add(self._random_generator_errors(self.sylvester_space, self.identity_frame, trial,
                                                                     grade, sb if first else None))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Random Generators vs Witt (same seed: bit mismatches + deviations + residuals)", stats)
        self.print_breakdown("Canonical", cb)
        self.print_breakdown("Sylvester", sb)

    def _random_generator_errors(self, space, c, trial, grade, breakdown=None) -> float:
        n = self.dimensions
        w = self.witt_space
        seed = 7919 * (trial + 1) + n
        reflection_count = max(1, min(n, 1 + trial % 3))
        scale = 0.5 + CsRandom(seed + 1).next_double()
        acc = [0.0]

        def check(name, value):
            acc[0] += value
            if breakdown is not None:
                breakdown.append((name, value))

        check("RandomScalar", 0.0 if float(space.random_scalar(rng(seed), -2.0, 3.0).weight)
              == float(w.random_scalar(rng(seed), -2.0, 3.0).weight) else 1.0)
        check("RandomVector", raw_subspace_bit_mismatches(space.random_vector(rng(seed), -2.0, 3.0),
                                                          w.random_vector(rng(seed), -2.0, 3.0)))
        if n >= 2:
            check("RandomBivectorSubspace", raw_subspace_bit_mismatches(
                space.random_bivector_subspace(rng(seed), -2.0, 3.0), w.random_bivector_subspace(rng(seed), -2.0, 3.0)))
        check("RandomHyperplane", raw_subspace_bit_mismatches(space.random_hyperplane(rng(seed), -2.0, 3.0),
                                                              w.random_hyperplane(rng(seed), -2.0, 3.0)))
        check("RandomSubspace", raw_subspace_bit_mismatches(space.random_subspace(grade, rng(seed), -2.0, 3.0),
                                                            w.random_subspace(grade, rng(seed), -2.0, 3.0)))
        check("RandomBivector", bit_mismatches(space.random_bivector(rng(seed), -2.0, 3.0).coefficients_matrix,
                                               w.random_bivector(rng(seed), -2.0, 3.0).coefficients_matrix))
        gw = c.operator_to_witt(space.random_bivector_isometry_generator_matrix(rng(seed), -2.0, 3.0))
        check("RandomBivectorIsometryGenerator",
              float(np.linalg.norm(self.witt_metric @ gw + gw.T @ self.witt_metric)) / max(1.0, float(np.linalg.norm(gw))))
        check("RandomOrthonormalMatrix", relative_deviation(
            c.operator_to_witt(space.random_orthonormal_matrix(rng(seed), -2.0, 3.0)),
            w.random_orthonormal_matrix(rng(seed), -2.0, 3.0)))
        check("RandomOrthonormalMatrix()", self.metric_isometry_residual(
            c.operator_to_witt(space.random_orthonormal_matrix())))
        similitude = space.random_similitude(rng(seed), reflection_count, scale)
        sw = c.operator_to_witt(similitude.get_similarity_matrix())
        snorm = float(np.linalg.norm(sw))
        check("RandomSimilitude scale", abs(float(get(similitude, "scaling_factor")) - scale) / scale)
        check("RandomSimilitude residual", float(np.linalg.norm(sw.T @ self.witt_metric @ sw
                                                                - scale * scale * self.witt_metric))
              / max(1.0, snorm * snorm))
        return acc[0]

    # -- 16. coordinate transforms and text ---------------------------------------------------------------------------

    def run_coordinate_transform_text_benchmark(self):
        stats = self._stats()
        for _ in range(self.trials):
            try:
                v = self._random.real_vector(self.dimensions)
                stats["Canonical"].add(self._coordinate_transform_text_errors(self.canonical_space, v))
                stats["Sylvester"].add(self._coordinate_transform_text_errors(self.sylvester_space, v))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
        self.print_results("Coordinate Transform & GA Text vs Witt (deviations + text mismatches)", stats)

    def _coordinate_transform_text_errors(self, space, v) -> float:
        w = self.witt_space
        err = 0.0
        t, et = space.get_metric_coordinate_transform(), w.get_metric_coordinate_transform()
        err += 0.0 if (t is None) == (et is None) else 1.0
        if t is not None and et is not None:
            err += relative_deviation(t, et)
        err += 0.0 if space.to_ga_text(v) == w.to_ga_text(v) else 1.0
        err += 0.0 if space.to_ga_latex(v) == w.to_ga_latex(v) else 1.0
        subscripts = [f"{{{i}}}" for i in range(1, self.dimensions + 1)]
        err += 0.0 if space.to_ga_text(v, subscripts) == w.to_ga_text(v, subscripts) else 1.0
        err += 0.0 if space.to_ga_latex(v, subscripts) == w.to_ga_latex(v, subscripts) else 1.0
        return err

    # -- 17. Sylvester conversion -------------------------------------------------------------------------------------

    def run_sylvester_conversion_benchmark(self):
        stats = self._stats()
        witt_stats = DataStatistics()
        n = self.dimensions
        for _ in range(self.trials):
            try:
                u = self._random.orthogonal_matrix(n)
                expected = u @ self.witt_metric @ u.T
                witt_stats.add(relative_deviation(self.witt_space.to_sylvester_space(u).get_metric_matrix(), expected))
                for name, other, c in self.named_others:
                    if name == "Canonical":
                        converted = other.to_sylvester_space(c.operator_from_witt(u)).get_metric_matrix()
                    else:
                        converted = other.to_sylvester_space(u).get_metric_matrix()
                    stats[name].add(relative_deviation(c.operator_to_witt(converted), expected))
            except Exception:  # noqa: BLE001
                stats.add_all(10.0)
                witt_stats.add(10.0)
        title = "Sylvester Conversion with Explicit Frame vs Congruence (relative deviations)"
        self.print_results(title, stats)
        self.print_reference_line("Witt ref", witt_stats, title)

    # -- 18. Sylvester base-space maps --------------------------------------------------------------------------------

    def run_sylvester_base_space_map_benchmark(self):
        stats = DataStatistics()
        columns = min(3, self.dimensions)
        for _ in range(self.trials):
            try:
                stats.add(self._sylvester_base_space_map_errors(columns))
            except Exception:  # noqa: BLE001
                stats.add(10.0)
        title = "Sylvester Base-Space Maps & Metric Orthogonalisation vs Hadamard Transport"
        self.out(f"\n[{self.space_name}] Dimension: {self.dimensions}, [{title}]")
        self.print_line("Sylvester", stats, title)
        self.out("")

    def _sylvester_base_space_map_errors(self, columns: int) -> float:
        n = self.dimensions
        s = self.sylvester_space
        cf = self.canonical_frame
        rd = relative_deviation
        v = random_wide_range_array(self._random, n)
        frame = random_dense(self._random, n, columns)
        op = random_dense(self._random, n, n)
        symmetric = random_dense(self._random, n, n) + random_dense(self._random, n, n).T
        skew = random_skew(self._random, n, 1.0)
        err = 0.0
        err += rd(s.map_vector_to_base_space(v), cf.from_witt(v))
        err += rd(s.map_vector_from_base_space(cf.from_witt(v)), v)
        err += rd(s.map_column_vectors_to_base_space(frame), cf.columns_from_witt(frame))
        err += rd(s.map_column_vectors_from_base_space(cf.columns_from_witt(frame)), frame)
        err += rd(s.map_operator_to_base_space(op), cf.operator_from_witt(op))
        err += rd(s.map_operator_from_base_space(cf.operator_from_witt(op)), op)
        err += rd(s.map_bilinear_form_to_base_space(symmetric), cf.operator_from_witt(symmetric))
        err += rd(s.map_bilinear_form_from_base_space(cf.operator_from_witt(symmetric)), symmetric)
        err += rd(s.map_bivector_to_base_space(skew), cf.operator_from_witt(skew))
        err += rd(s.map_bivector_from_base_space(cf.operator_from_witt(skew)), skew)
        err += rd(s.map_to_diagonal(v), cf.from_witt(v))
        err += rd(s.map_from_diagonal(cf.from_witt(v)), v)
        err += rd(s.map_to_diagonal(frame), cf.columns_from_witt(frame))
        err += rd(s.map_from_diagonal(cf.columns_from_witt(frame)), frame)

        def off_diagonal_gram_residual(basis):
            g = np.asarray(s.get_metric_gram_matrix(basis), dtype=float)
            scale = max(1.0, float(np.linalg.norm(g)))
            off = g - np.diag(np.diag(g))
            return float(np.linalg.norm(off)) / scale

        dense = random_dense(self._random, n, columns)
        spectral = s.get_metric_orthogonal_basis(dense)
        err += span_mismatch(spectral, dense) + off_diagonal_gram_residual(spectral)
        p, q = self.witt_space.positive_dimensions, self.witt_space.negative_dimensions
        block_columns = min(columns, max(p, q))
        block_start = p if q > p else 0
        block = self.hadamard[:, block_start:block_start + block_columns]
        rotation = self._random.orthogonal_matrix(block_columns, block_columns)
        frame2 = block @ rotation
        upper = np.zeros((block_columns, block_columns))
        for i in range(block_columns):
            upper[i, i] = 0.5 + self._random.next_double()
            for j in range(i + 1, block_columns):
                upper[i, j] = 2.0 * self._random.next_double() - 1.0
        mgs_input = frame2 @ upper
        mgs = s.get_metric_orthogonal_basis_via_mgs(mgs_input)
        err += span_mismatch(mgs, mgs_input) + off_diagonal_gram_residual(mgs)
        return err
