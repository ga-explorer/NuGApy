"""Port of ``Validations/Subspaces/EuclideanSubspaceAccuracyEvaluator.cs``.

The wrapper's own structural benchmarks, then the generic :class:`QuadraticSubspaceSuite`, then
the Euclidean-only benchmarks (``FromPoints``, min/max principal angle, optimal rotations,
``AlignTo``, invariant eigenspaces) and the cross-representation fingerprint, which compares the
Euclidean, Canonical, Witt and Sylvester representations of the Euclidean metric bit for bit.
"""

from __future__ import annotations

import math

import numpy as np

from ..spaces.euclidean import EuclideanQuadraticSpace
from ..subspaces.euclidean import EuclideanSubspace
from . import quadratic_checks as chk
from .base import EvaluatorBase
from .quadratic_subspace_suite import CONSTRUCTED_ANGLES, QuadraticSubspaceSuite, angle_error, fro, guard, l2
from .reference_metric import ReferenceMetricContext
from .statistics import DataStatistics


def span_distance(q1, q2) -> float:
    q1 = np.asarray(q1)
    q2 = np.asarray(q2)
    return fro(q1 @ q1.T - q2 @ q2.T)


def mismatches(expected: list[float], actual: list[float]) -> float:
    count = float(abs(len(expected) - len(actual)))
    for e, a in zip(expected, actual):
        if e != a and not (math.isnan(e) and math.isnan(a)):
            count += 1
    return count


def fingerprint(space, basis, weight: float, basis2, v) -> list[float]:
    """The C# ``Fingerprint<…>``: a flat list of the results of a fixed set of operations."""
    values: list[float] = []

    def add_blade(s):
        values.append(float(s.subspace_dimensions))
        values.append(float(s.weight))
        values.extend(np.asarray(s.basis_matrix).ravel(order="F").tolist())

    a = space.subspace(basis, weight)
    b = space.subspace(basis2, 1.0)
    add_blade(a)
    values.append(a.magnitude_squared())
    values.append(a.squared())
    values.append(a.hermitian_norm_squared())
    values.append(a.metric_volume())
    values.extend(np.ravel(a.project_vector(v)).tolist())
    values.extend(np.asarray(a.get_projection_matrix()).ravel(order="F").tolist())
    values.append(a.inner_product(b))
    values.append(a.get_gap_distance(b))
    values.append(a.get_chordal_distance(b))
    values.append(a.get_geodesic_distance(b))
    values.extend(list(a.get_principal_angles(b)))
    add_blade(a.complement())
    add_blade(a.hodge_dual())
    add_blade(a.ga_undual())
    add_blade(space.vector(v).left_contraction(a))
    add_blade(a.join(b))
    add_blade(a.get_reciprocal_subspace())
    return values


def euclidean_representations(n: int) -> list:
    """The Canonical / Witt / Sylvester spaces of the Euclidean metric that exist in this port."""
    out = []
    for module, cls in (("canonical", "CanonicalQuadraticSpace"), ("witt", "WittQuadraticSpace"),
                        ("sylvester", "SylvesterQuadraticSpace")):
        try:
            mod = __import__(f"nuga.spaces.{module}", fromlist=[cls])
            out.append(getattr(mod, cls).euclidean(n))
        except (ImportError, AttributeError):
            continue
    return out


class EuclideanSubspaceAccuracyEvaluator(EvaluatorBase):
    def __init__(self, dimensions: int, trials: int = 1000, seed: int = 42, verbose: bool = False) -> None:
        super().__init__(dimensions, trials, seed, verbose)
        self.space = EuclideanQuadraticSpace.euclidean(dimensions)
        self.reference = ReferenceMetricContext.from_diagonal_signs([1.0] * dimensions)
        self.suite = QuadraticSubspaceSuite(self.space, self.reference, self._random, self.trials, self.print_results)

    @property
    def n(self) -> int:
        return self.dimensions

    @property
    def heavy_trials(self) -> int:
        return max(1, min(self.trials, 200))

    def benchmarks(self):
        return [
            self.run_constructor_benchmark, self.run_constructor_assume_orthonormal_benchmark,
            self.run_scalar_subspace_benchmark, self.run_vector_subspace_benchmark, self.run_zero_vector_benchmark,
            self.run_grade_queries_benchmark, self.run_dual_subspace_dimensions_benchmark, self.run_set_weight_benchmark,
            self.run_negative_benchmark, self.run_times_and_divide_benchmark, self.run_local_world_coordinate_roundtrip_benchmark,
            self.run_operators_match_methods_benchmark, self.run_map_using_isometry_preserves_weight_benchmark,
            self.run_get_bivector_matrix_skew_benchmark, self.run_to_ga_text_benchmark, self.run_pseudoscalar_benchmark,
            self.run_to_vector_benchmark, self.run_spanning_vectors_benchmark, self.run_enumeration_benchmark,
            self.run_euclidean_hyperplane_normal_benchmark, self.run_set_space_benchmark,
            self.suite.run_all,
            self.run_from_points_benchmark, self.run_min_max_principal_angle_benchmark,
            self.run_optimal_rotation_matrices_benchmark, self.run_align_to_benchmark,
            self.run_invariant_eigenspaces_benchmark, self.run_cross_representation_determinism_benchmark,
        ]

    # helpers --------------------------------------------------------------------------------------
    def random_subspace_at_grade(self, k: int):
        return self.space.random_subspace(k, self._random.generator)

    def random_rotation_matrix(self, k: int) -> np.ndarray:
        q = np.array(np.linalg.qr(chk.random_dense(self._random, k, k))[0])
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        return q

    def random_weight(self) -> float:
        return (-1.0 if self._random.next(2) == 0 else 1.0) * (0.5 + 1.5 * self._random.next_double())

    # structural benchmarks ----------------------------------------------------------------------
    def run_constructor_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        for _ in range(self.trials):
            sub = self.space.subspace(self._random.real_matrix(self.n, k), 2.0)
            err = 0.0
            err += sub.subspace_dimensions != k
            err += sub.space_dimensions != self.n
            err += not sub.is_valid()
            err += not math.isfinite(sub.weight)
            q = sub.basis_matrix
            err += fro(q.T @ q - np.eye(k))
            s.add(err)
        self.print_results("Constructor (QᵀQ = I + structural checks)", s)

    def run_constructor_assume_orthonormal_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 2)
        for _ in range(self.trials):
            q = np.linalg.qr(self._random.real_matrix(self.n, k))[0][:, :k]
            weight = 1.0 + 3.0 * self._random.next_double()
            sub = self.space.subspace(q, weight, True)
            s.add(abs(sub.weight - weight))
        self.print_results("Constructor With AssumeOrthonormal (|Δweight|)", s)

    def run_scalar_subspace_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            w = 1.0 + 5.0 * self._random.next_double()
            scalar = self.space.scalar(w)
            err = float(scalar.subspace_dimensions != 0) + float(scalar.space_dimensions != self.n) + float(not scalar.is_scalar())
            err += abs(scalar.weight - w)
            s.add(err)
        self.print_results("Scalar Subspace (grade 0 + weight consistency)", s)

    def run_vector_subspace_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._random.real_vector(self.n)
            w = 1.0 + 2.0 * self._random.next_double()
            sub = self.space.vector(v, weight=w)
            err = float(sub.subspace_dimensions != 1) + float(not sub.is_vector())
            err += abs(sub.weight - w * l2(v))
            err += abs(l2(sub.basis_matrix[:, 0]) - 1.0)
            s.add(err)
        self.print_results("Vector Subspace (|Δweight| + basis unit-norm)", s)

    def run_zero_vector_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            s.add(abs(self.space.vector(np.zeros(self.n)).weight))
        self.print_results("Zero Vector Subspace (residual weight)", s)

    def run_grade_queries_benchmark(self):
        s = DataStatistics()
        sp = self.space
        err = 0.0
        scalar = sp.scalar()
        err += (not scalar.is_scalar() or scalar.grade != 0) + bool(scalar.is_vector())
        if self.n >= 1:
            vec = sp.basis_subspace(0)
            err += (not vec.is_vector() or vec.grade != 1) + (vec.is_scalar() or vec.is_bivector())
        if self.n >= 2:
            biv = sp.basis_subspace(0, 1)
            err += not biv.is_bivector() or biv.grade != 2
        if self.n >= 3:
            tri = sp.basis_subspace(0, 1, 2)
            err += not tri.is_trivector() or tri.grade != 3
        s.add(float(err))
        self.print_results("Grade Queries", s)

    def run_dual_subspace_dimensions_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        sub = self.space.basis_subspace(*range(k))
        s.add(abs(sub.dual_subspace_dimensions - (self.n - k)))
        self.print_results("Dual Subspace Dimensions (|n - k - dual|)", s)

    def run_set_weight_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 2)
        for _ in range(self.trials):
            sub = self.random_subspace_at_grade(k)
            w = 1.0 + 10.0 * self._random.next_double()
            modified = sub.with_weight(w)
            s.add(abs(modified.weight - w) + float(not modified.is_same_span(sub)))
        self.print_results("WithWeight (|Δweight| + same-span)", s)

    def run_negative_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 2)
        for _ in range(self.trials):
            sub = self.random_subspace_at_grade(k)
            neg = sub.negative()
            s.add(abs(neg.weight + sub.weight) + float(not neg.is_same_span(sub)) + float(not neg.is_negative_subspace(sub)))
        self.print_results("Negative (weight sign + orientation flip)", s)

    def run_times_and_divide_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 2)
        for _ in range(self.trials):
            sub = self.random_subspace_at_grade(k)
            f = 0.5 + 3.0 * self._random.next_double()
            s.add(abs(sub.times(f).weight - sub.weight * f) + abs(sub.divide(f).weight - sub.weight / f))
        self.print_results("Times/Divide Weight Scaling", s)

    def run_local_world_coordinate_roundtrip_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        for _ in range(self.trials):
            sub = self.random_subspace_at_grade(k)
            local = self._random.real_vector(k)
            recovered = sub.to_local_coordinates(sub.to_world_coordinates(local))
            s.add(l2(np.ravel(recovered) - local))
        self.print_results("Local ↔ World Coordinates Roundtrip", s)

    def run_operators_match_methods_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 2)
        for _ in range(self.trials):
            sub = self.random_subspace_at_grade(k)
            f = 0.5 + 3.0 * self._random.next_double()
            err = abs((-sub).weight - sub.negative().weight)
            err += abs((sub * f).weight - sub.times(f).weight)
            err += abs((sub / f).weight - sub.divide(f).weight)
            err += abs((+sub).weight - sub.weight)
            s.add(err)
        self.print_results("Operator vs Method Equivalence", s)

    def run_map_using_isometry_preserves_weight_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 2)
        for _ in range(self.trials):
            sub = self.random_subspace_at_grade(k)
            biv = self.space.random_bivector(self._random.generator) * 0.1
            r = biv.exp_as_matrix()
            s.add(abs(sub.map_using(r).abs_weight - sub.abs_weight))
        self.print_results("MapUsing Isometry (|Δweight|)", s)

    def run_get_bivector_matrix_skew_benchmark(self):
        if self.n < 2:
            return
        s = DataStatistics()
        for _ in range(self.trials):
            m = np.asarray(self.space.random_bivector_subspace(self._random.generator).get_bivector_matrix())
            s.add(fro(m + m.T))
        self.print_results("GetBivectorMatrix Skew-Symmetry", s)

    def run_to_ga_text_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 2)
        for _ in range(self.trials):
            sub = self.random_subspace_at_grade(k)
            err = 0.0
            for check in (lambda: not sub.to_ga_text(), lambda: not sub.to_ga_latex(),
                          lambda: self.space.scalar_zero().to_ga_text() != "0"):
                try:
                    err += float(bool(check()))
                except Exception:  # noqa: BLE001
                    err += 1.0
            s.add(err)
        self.print_results("ToGaText / ToGaLaTeX Export", s)

    def run_pseudoscalar_benchmark(self):
        s = DataStatistics()
        err = 0.0
        orientation = self.space.pseudoscalar().pseudoscalar_orientation()
        err += orientation not in (-1, 0, 1)
        factor = self.space.pseudoscalar(2.0).pseudoscalar_scaling_factor()
        err += not math.isfinite(factor)
        s.add(float(err))
        self.print_results("Pseudoscalar (orientation + finite scaling factor)", s)

    def run_to_vector_benchmark(self):
        s = DataStatistics()
        for _ in range(self.trials):
            v = self._random.real_vector(self.n)
            sub = self.space.vector(v, weight=2.0)
            actual = np.ravel(sub.to_vector())
            err = l2(actual - 2.0 * v)
            arr = np.ravel(sub.to_vector_as_array_1d())
            err += float(np.sum(np.abs(arr[: self.n] - actual[: self.n])))
            if self.n >= 2:
                try:
                    self.space.basis_subspace(0, 1).to_vector()
                    err += 1.0
                except RuntimeError:
                    pass
            s.add(err)
        self.print_results("ToVector (weight scaling + array + non-vector throws)", s)

    def run_spanning_vectors_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        if k == 0:
            return
        for _ in range(self.trials):
            sub = self.random_subspace_at_grade(k)
            spanning = list(sub.spanning_vectors())
            err = float(abs(len(spanning) - k))
            reconstructed = self.space.subspace(np.column_stack(spanning))
            err += not reconstructed.is_same_span(sub)
            s.add(err)
        self.print_results("SpanningVectors Reconstruction", s)

    def run_enumeration_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 3)
        for _ in range(self.trials):
            sub = self.random_subspace_at_grade(k)
            err = float(abs(len(sub) - k))
            for i in range(k):
                err += l2(np.ravel(sub[i]) - sub.basis_matrix[:, i])
            s.add(err)
        self.print_results("IReadOnlyList Enumeration vs Basis Columns", s)

    def run_euclidean_hyperplane_normal_benchmark(self):
        if self.n < 2:
            return
        s = DataStatistics()
        hyperplane = self.space.basis_subspace(*range(self.n - 1))
        normal = np.ravel(hyperplane.get_euclidean_oriented_hyperplane_normal())
        err = sum(abs(float(normal @ hyperplane.basis_matrix[:, c])) for c in range(hyperplane.subspace_dimensions))
        if self.n >= 3:
            try:
                self.space.basis_subspace(0).get_euclidean_oriented_hyperplane_normal()
                err += 1.0
            except RuntimeError:
                pass
        s.add(err)
        self.print_results("Euclidean Hyperplane Normal (orthogonality + throw)", s)

    def run_set_space_benchmark(self):
        s = DataStatistics()
        k = min(self.n, 2)
        for _ in range(self.trials):
            sub = self.random_subspace_at_grade(k)
            moved = sub.set_space(EuclideanQuadraticSpace.euclidean(self.n))
            s.add(abs(moved.subspace_dimensions - sub.subspace_dimensions) + abs(moved.space_dimensions - sub.space_dimensions))
        self.print_results("SetSpace (dimension preservation)", s)

    # Euclidean-only benchmarks ------------------------------------------------------------------
    def run_from_points_benchmark(self):
        n, rnd = self.n, self._random
        s = DataStatistics()
        for _ in range(self.heavy_trials):
            r = rnd.next_in(0, n + 1)
            d = rnd.next_in(0, n + 1)
            w = chk.random_orthonormal_columns(rnd, n, r)
            scale = 10.0 ** (20.0 * rnd.next_double() - 14.0)
            weight = self.random_weight()
            points = [np.zeros(n) if r == 0 else w @ chk.random_vector(rnd, r) * scale for _ in range(r + 5)]

            def fn():
                sub = EuclideanSubspace.from_points(self.space, points, d, weight)
                err = float(abs(sub.subspace_dimensions - min(r, d)))
                err += abs(sub.weight - weight)
                if sub.subspace_dimensions > 0 and r > 0:
                    q = sub.basis_matrix
                    err += fro(q - w @ (w.T @ q))
                    if d >= r and sub.subspace_dimensions == r:
                        err += span_distance(q, w)
                return err

            s.add(guard(fn))
        self.print_results("EuclideanSubspace.FromPoints (dimension, span, weight; point scales 1e-14 … 1e6)", s)

    def run_min_max_principal_angle_benchmark(self):
        n, rnd = self.n, self._random
        if n < 4:
            return
        s = DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(2, n - 1)
            frame = chk.random_orthonormal_columns(rnd, n, k + 2)
            q = np.array(frame[:, :k])
            theta1 = CONSTRUCTED_ANGLES[rnd.next(len(CONSTRUCTED_ANGLES))]
            theta2 = CONSTRUCTED_ANGLES[rnd.next(len(CONSTRUCTED_ANGLES))]
            rotated = np.array(q)
            rotated[:, 0] = math.cos(theta1) * q[:, 0] + math.sin(theta1) * frame[:, k]
            rotated[:, 1] = math.cos(theta2) * q[:, 1] + math.sin(theta2) * frame[:, k + 1]
            expected_min = 0.0 if k > 2 else min(theta1, theta2)
            expected_max = max(theta1, theta2)

            def fn():
                a = self.space.subspace(q @ self.random_rotation_matrix(k), 1.0, True)
                b = self.space.subspace(rotated @ self.random_rotation_matrix(k), 1.0, True)
                return angle_error(a.get_min_principal_angle(b), expected_min) + angle_error(a.get_max_principal_angle(b), expected_max)

            s.add(guard(fn))
        self.print_results("GetMin/MaxPrincipalAngle on constructed angles 1e-12 … 1.3 (relative, floor 1e-8)", s)

    def run_optimal_rotation_matrices_benchmark(self):
        n, rnd = self.n, self._random
        s = DataStatistics()
        identity = np.eye(n)
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, n + 1)
            weight = self.random_weight()
            a = self.space.subspace(chk.random_orthonormal_columns(rnd, n, k), weight, True)
            b = self.space.subspace(self.random_rotation_matrix(n) @ a.basis_matrix, weight, True)

            def fn():
                x = np.asarray(a.get_optimal_basis_rotation_matrix(b))
                err = fro(x @ a.basis_matrix - b.basis_matrix)
                err += fro(x.T @ x - identity)
                err += 0.0 if np.linalg.det(x) > 0.0 else 1.0
                y = np.asarray(a.get_optimal_subspace_rotation_matrix(b))
                image = y @ a.basis_matrix
                err += fro(image - b.basis_matrix @ (b.basis_matrix.T @ image))
                err += fro(y.T @ y - identity)
                err += 0.0 if np.linalg.det(y) > 0.0 else 1.0
                return err

            s.add(guard(fn))
        self.print_results("GetOptimalBasisRotationMatrix / GetOptimalSubspaceRotationMatrix reconstruct B = R₀·A", s)

    def run_align_to_benchmark(self):
        n, rnd = self.n, self._random
        s = DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, n + 1)
            reflected = self.space.subspace(chk.random_dense(rnd, n, k), self.random_weight())
            target = self.space.subspace(chk.random_dense(rnd, n, k), self.random_weight())

            def fn():
                aligned = reflected.align_to(reflected, target)
                if aligned.subspace_dimensions != k:
                    return 1.0 + abs(aligned.subspace_dimensions - k)
                return span_distance(aligned.basis_matrix, target.basis_matrix) + abs(aligned.weight - reflected.weight)

            s.add(guard(fn))
        self.print_results("EuclideanSubspace.AlignTo (span of target, weight kept)", s)

    def run_invariant_eigenspaces_benchmark(self):
        trials = max(1, min(self.trials, 50))
        s = DataStatistics()
        for _ in range(trials):
            m = chk.defective_map(self._random, self.n)
            s.add(guard(lambda: chk.generalized_eigenspace_error(m, EuclideanSubspace.get_invariant_eigenspaces(self.space, m))))
        self.print_results("EuclideanSubspace.GetInvariantEigenspaces (defective map)", s)

    def run_cross_representation_determinism_benchmark(self):
        others = euclidean_representations(self.n)
        if not others:
            return  # the Canonical / Witt / Sylvester ports are not available yet
        n, rnd = self.n, self._random
        s = DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, n + 1)
            basis = chk.random_dense(rnd, n, k)
            basis2 = chk.random_dense(rnd, n, k)
            v = chk.random_vector(rnd, n)
            weight = self.random_weight()

            def fn():
                reference = fingerprint(self.space, basis, weight, basis2, v)
                return sum(mismatches(reference, fingerprint(o, basis, weight, basis2, v)) for o in others)

            s.add(guard(fn))
        self.print_results("Euclidean metric: bit identity across Euclidean / Canonical / Witt / Sylvester representations", s)


def run_full_benchmarks(dimensions_list, trials: int = 1000, seed: int = 42, verbose: bool = True):
    results = []
    for n in dimensions_list:
        results.extend(EuclideanSubspaceAccuracyEvaluator(n, trials, seed, verbose).run_full_benchmark())
    return results
