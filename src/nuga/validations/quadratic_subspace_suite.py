"""Port of ``Validations/Subspaces/QuadraticSubspaceAccuracyEvaluator.cs``.

The generic reference suite run by every ``*SubspaceAccuracyEvaluator`` wrapper (Euclidean,
Canonical, Sylvester, Witt). Every result is compared with an independent model: Plücker
coordinates (:mod:`reference_subspace`) and the reference metric ``M`` of
:class:`ReferenceMetricContext`. Result-line names and formulas follow the C# text.

C# → Python: ``InvalidOperationException`` → ``RuntimeError``, ``ArgumentException`` →
``ValueError``; ``MetricGramMatrixDeterminant.Value`` is rebuilt from the ``(sign, log|det|)``
pair; ``RandomizeBasis(random)`` takes the NumPy generator of the :class:`CsRandom`.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import quadratic_checks as chk
from . import reference_subspace as RS
from .random import CsRandom
from .reference_metric import ReferenceMetricContext
from .statistics import DataStatistics

FAILURE_SCORE = 10.0
MAX_REFERENCE_CONDITIONING = 1e4
CONSTRUCTED_ANGLES = (1e-12, 1e-9, 1e-6, 1e-3, 0.1, 0.7, 1.3)
ANGLE_FLOOR = 1e-8
_EPS = 5e-324


def guard(check: Callable[[], float]) -> float:
    try:
        e = float(check())
        return e if math.isfinite(e) else FAILURE_SCORE
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - any failure scores FailureScore, as in C#
        return FAILURE_SCORE


def decision(actual: bool, expected: bool) -> float:
    return 0.0 if bool(actual) == bool(expected) else 1.0


def angle_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), ANGLE_FLOOR)


def relative(actual: float, expected: float, scale: float) -> float:
    return abs(actual - expected) / max(abs(expected), scale, _EPS)


def fro(a) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)))


def l2(v) -> float:
    return float(np.linalg.norm(np.asarray(v, dtype=np.float64).ravel()))


def concat(n: int, *mats) -> np.ndarray:
    parts = [np.asarray(m, dtype=np.float64).reshape(n, -1) for m in mats]
    return np.hstack(parts) if parts else np.zeros((n, 0))


def column(v) -> np.ndarray:
    return np.asarray(v, dtype=np.float64).reshape(-1, 1)


def columns(m, start: int, count: int) -> np.ndarray:
    return np.array(np.asarray(m)[:, start : start + count], dtype=np.float64)


def det_value(det_data) -> float:
    sign, log_abs = det_data[0], det_data[1]
    return 0.0 if sign == 0 else float(sign) * math.exp(log_abs)


def span_error(actual, expected_dimensions: int, expected_projector) -> float:
    if actual.subspace_dimensions != expected_dimensions:
        return 1.0 + abs(actual.subspace_dimensions - expected_dimensions)
    q = actual.basis_matrix
    return fro(RS.span_projector(q) - expected_projector) + abs(actual.weight - 1.0)


def zero_blade_error(actual) -> float:
    return 0.0 if actual.subspace_dimensions == 0 and actual.weight == 0.0 else 1.0


def same_blade(actual, expected) -> float:
    return 0.0 if actual.weight == expected.weight and RS.same_values(actual.basis_matrix, expected.basis_matrix) else 1.0


class QuadraticSubspaceSuite:
    def __init__(self, space, reference: ReferenceMetricContext, random: CsRandom, trials: int,
                 print_results: Callable[[str, DataStatistics], object]) -> None:
        if reference.dimensions != space.dimensions:
            raise ValueError("The reference metric must have the dimensions of the space.")
        self._space = space
        self._reference = reference
        self._random = random
        self._trials = max(1, int(trials))
        self._print = print_results

    # ------------------------------------------------------------------------------------------
    @property
    def N(self) -> int:
        return self._space.dimensions

    @property
    def M(self) -> np.ndarray:
        return self._reference.metric

    @property
    def metric_norm(self) -> float:
        return max(self._reference.metric_norm, _EPS)

    @property
    def trials(self) -> int:
        return self._trials

    @property
    def heavy_trials(self) -> int:
        return max(1, min(self._trials, 200))

    def run_all(self) -> None:
        for f in (
            self.run_constructor_reference, self.run_plucker_dictionary_reference, self.run_metric_scalars_reference,
            self.run_signature_rules, self.run_cross_matrix_kernels, self.run_projector_reference,
            self.run_outermorphism_reference, self.run_involution_signs, self.run_outer_product_reference,
            self.run_contraction_reference, self.run_duality_reference, self.run_complement_reference,
            self.run_inverse_reference, self.run_ga_exp_reference, self.run_set_operations_reference,
            self.run_addition_reference, self.run_factorization_reference, self.run_orientation_and_incidence_reference,
            self.run_chordal_distance_reference, self.run_principal_angles_reference, self.run_slerp_reference,
            self.run_karcher_mean_reference, self.run_volume_contraction_reference, self.run_decompose_reference,
            self.run_least_squares_reference,
        ):
            f()

    # random draws ------------------------------------------------------------------------------
    def random_sign(self) -> float:
        return -1.0 if self._random.next(2) == 0 else 1.0

    def random_weight(self) -> float:
        return self.random_sign() * (0.5 + 1.5 * self._random.next_double())

    def random_matrix(self, rows: int, cols: int) -> np.ndarray:
        return chk.random_dense(self._random, rows, cols)

    def random_vector(self) -> np.ndarray:
        return chk.random_vector(self._random, self.N)

    def orthonormal_columns(self, k: int) -> np.ndarray:
        return chk.random_orthonormal_columns(self._random, self.N, k)

    def random_blade(self, k: int, weight: float | None = None):
        if weight is None:
            weight = self.random_weight()
        return self._space.scalar(weight) if k == 0 else self._space.subspace(self.random_matrix(self.N, k), weight)

    def unit_basis_blade(self, k: int, weight: float):
        if k == 0:
            return self._space.scalar(weight)
        return self._space.subspace(self.orthonormal_columns(k), weight, assume_orthonormal=True)

    def random_rotation(self, k: int) -> np.ndarray:
        if k == 0:
            return np.zeros((0, 0))
        q = np.array(np.linalg.qr(self.random_matrix(k, k))[0])
        if RS.determinant(q) < 0.0:
            q[:, 0] = -q[:, 0]
        return q

    def random_subset(self, pool, count: int) -> list[int]:
        keys = [(self._random.next(), x) for x in pool]
        keys.sort(key=lambda t: t[0])
        return [x for _, x in keys[:count]]

    def frame_columns(self, axes) -> np.ndarray:
        result = np.zeros((self.N, len(axes)))
        for c, axis in enumerate(axes):
            result[:, c] = self._reference.axis(axis)
        return result

    def orthogonal_unit_vector(self, q) -> np.ndarray:
        q = np.asarray(q)
        for _ in range(8):
            v = self.random_vector()
            if q.shape[1] > 0:
                v = v - q @ (q.T @ v)
                v = v - q @ (q.T @ v)
            norm = l2(v)
            if norm > 1e-3:
                return v / norm
        raise RuntimeError("No orthogonal direction found.")

    # references -----------------------------------------------------------------------------------
    def lowered_blade(self, s) -> RS.ReferenceBlade:
        return RS.blade(s) if s.subspace_dimensions == 0 else RS.blade(self.M @ s.basis_matrix, s.weight)

    def reference_gram(self, q) -> np.ndarray:
        q = np.asarray(q)
        return q.T @ self.M @ q

    def reference_gram_determinant(self, q) -> float:
        return 1.0 if np.asarray(q).shape[1] == 0 else RS.determinant(self.reference_gram(q))

    def gram_scale(self, k: int) -> float:
        return self.metric_norm ** k

    def reference_projector(self, q):
        """``(P or None, conditioning)``."""
        q = np.asarray(q)
        if q.shape[1] == 0:
            return np.zeros((self.N, self.N)), 1.0
        g = self.reference_gram(q)
        conditioning = RS.condition_number(g)
        if not conditioning <= MAX_REFERENCE_CONDITIONING:
            return None, conditioning
        return q @ np.linalg.inv(g) @ (q.T @ self.M), conditioning

    def null_vector_or_default(self):
        r = self._reference
        if r.positive_axes and r.negative_axes:
            return r.axis(r.positive_axes[0]) + r.axis(r.negative_axes[0])
        return r.axis(r.radical_axes[0]) if r.radical_axes else None

    def wedge(self, a, b) -> RS.ReferenceBlade:
        ga, gb = a.subspace_dimensions, b.subspace_dimensions
        if ga + gb > self.N:
            return RS.ZERO
        if ga == 0:
            return RS.blade(b).scale(a.weight)
        if gb == 0:
            return RS.blade(a).scale(b.weight)
        return RS.blade(concat(self.N, a.basis_matrix, b.basis_matrix), a.weight * b.weight)

    def wedge_with_columns(self, b, cols, columns_weight: float) -> RS.ReferenceBlade:
        cols = np.asarray(cols).reshape(self.N, -1)
        if b.subspace_dimensions == 0:
            if cols.shape[1] == 0:
                return RS.ReferenceBlade(0, np.array([b.weight * columns_weight]))
            return RS.blade(cols, b.weight * columns_weight)
        return RS.blade(concat(self.N, b.basis_matrix, cols), b.weight * columns_weight)

    # ============================================================================================
    def run_constructor_reference(self) -> None:
        N, rnd = self.N, self._random
        values, structure = DataStatistics(), DataStatistics()
        for trial in range(self.heavy_trials):
            k = rnd.next_in(1, N + 1)
            basis = self.random_matrix(N, k)
            if k >= 2 and trial % 4 == 0:
                for i in range(N):
                    basis[i, k - 1] = basis[i, 0] + 1e-4 * (2.0 * rnd.next_double() - 1.0)
            weight = self.random_sign() * 10.0 ** (6.0 * rnd.next_double() - 3.0)
            hadamard = abs(weight)
            for j in range(k):
                hadamard *= l2(basis[:, j])
            expected = RS.blade(basis, weight)
            values.add(guard(lambda: RS.error(RS.blade(self._space.subspace(basis, weight)), expected, hadamard)))

            def structure_error():
                sub = self._space.subspace(basis, weight)
                if sub.subspace_dimensions != k:
                    return 1.0
                q = sub.basis_matrix
                r = q.T @ basis
                err = fro(q.T @ q - np.eye(k))
                err += math.sqrt(float(np.sum(np.tril(r, -1) ** 2))) / fro(basis)
                for j in range(k):
                    if not r[j, j] > 0.0:
                        err += 1.0
                return err

            structure.add(guard(structure_error))
        self._print("Constructor: Plücker coordinates = w·det(B[S,:]) (relative to w·Π‖bⱼ‖, cond(B) up to ~1e4)", values)
        self._print("Constructor: B = Q·R with QᵀQ = I, R upper triangular, diag(R) > 0", structure)

        contracts = DataStatistics()
        errors = 0.0
        nan = self.random_matrix(N, 1)
        nan[0, 0] = math.nan
        errors += chk.expect_throws(ValueError, lambda: self._space.subspace(nan))
        inf = self.random_matrix(N, 1)
        inf[N - 1, 0] = math.inf
        errors += chk.expect_throws(ValueError, lambda: self._space.subspace(inf))
        errors += chk.expect_throws(ValueError, lambda: self._space.subspace(self.random_matrix(N + 1, 1)))
        errors += chk.expect_throws(ValueError, lambda: self._space.subspace(self.random_matrix(N, 1)).with_weight(math.nan))

        def zero_vector():
            zero = self._space.vector(np.zeros(N))
            return 0.0 if zero.subspace_dimensions == 0 and zero.weight == 0.0 else 1.0

        errors += guard(zero_vector)

        def assume_orthonormal():
            q = self.orthonormal_columns(min(2, N))
            w = self.random_weight()
            sub = self._space.subspace(q, w, assume_orthonormal=True)
            return 0.0 if sub.weight == w and RS.same_values(sub.basis_matrix, q) else 1.0

        errors += guard(assume_orthonormal)
        contracts.add(errors)
        self._print("Constructor contracts (non-finite / wrong size throw, zero vector, assumeOrthonormal)", contracts)

    # --------------------------------------------------------------------------------------------
    def dictionary_error(self, a) -> float:
        N = self.N
        k = a.subspace_dimensions
        dictionary = a.get_ga_basis_scalar_dictionary()
        expected = RS.blade(a)
        ms = RS.masks(N, k)
        diff = np.zeros(len(ms))
        found = 0
        for t, mask in enumerate(ms):
            key = RS.mask_to_indices(mask)
            actual = 0.0
            if key in dictionary:
                actual = dictionary[key]
                found += 1
            diff[t] = actual - expected.coordinates[t]
        return RS.norm(diff) / max(abs(a.weight), _EPS) + (len(dictionary) - found)

    def run_plucker_dictionary_reference(self) -> None:
        N, rnd = self.N, self._random
        normal, wide, round_trip = DataStatistics(), DataStatistics(), DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(0, N + 1)
            normal.add(guard(lambda: self.dictionary_error(self.unit_basis_blade(k, self.random_weight()))))
            tiny = self.random_sign() * 10.0 ** (20.0 * rnd.next_double() - 10.0)
            wide.add(guard(lambda: self.dictionary_error(self.unit_basis_blade(k, tiny))))

            def rt():
                a = self.random_blade(k)
                back = self._space.subspace(a.get_ga_basis_scalar_dictionary())
                return RS.error(RS.blade(back), RS.blade(a), abs(a.weight))

            round_trip.add(guard(rt))
        self._print("GetGaBasisScalarDictionary = Plücker minors (all grades)", normal)
        self._print("GetGaBasisScalarDictionary over |w| ∈ [1e-10, 1e10] (absolute Zero drop threshold)", wide)
        self._print("Subspace(GetGaBasisScalarDictionary(A)) = A", round_trip)

    # --------------------------------------------------------------------------------------------
    def run_metric_scalars_reference(self) -> None:
        N, rnd = self.N, self._random
        magnitude, hermitian, gram = DataStatistics(), DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            k = rnd.next_in(0, N + 1)
            a = self.random_blade(k, self.random_sign() * 10.0 ** (4.0 * rnd.next_double() - 2.0))
            q = a.basis_matrix
            w = a.weight
            det = self.reference_gram_determinant(q)
            gs = self.gram_scale(k)
            scale = max(w * w, _EPS) * gs
            s = RS.reverse_sign(k)
            magnitude.add(guard(lambda: abs(a.magnitude_squared() - w * w * det) / scale
                                + abs(a.squared() - s * w * w * det) / scale
                                + abs(a.magnitude() - math.sqrt(abs(w * w * det))) / math.sqrt(scale)
                                + decision(a.inner_product(a) == a.squared(), True)))
            hermitian.add(guard(lambda: abs(a.hermitian_norm_squared() - w * w * abs(det)) / scale
                                + abs(a.hermitian_norm() - abs(w) * math.sqrt(abs(det))) / math.sqrt(scale)
                                + abs(a.metric_volume() - math.sqrt(abs(det))) / math.sqrt(gs)))

            def gram_error():
                if k == 0:
                    return abs(det_value(a.metric_gram_matrix_determinant) - 1.0)
                g = a.metric_gram_matrix
                err = fro(g - self.reference_gram(q)) / self.metric_norm
                err += decision(RS.is_exactly_symmetric(g), True)
                err += abs(det_value(a.metric_gram_matrix_determinant) - det) / gs
                return err

            gram.add(guard(gram_error))
        self._print("MagnitudeSquared / Squared / Magnitude vs w²·det(QᵀM_refQ) (relative to w²‖M‖^k)", magnitude)
        self._print("HermitianNormSquared / HermitianNorm / MetricVolume vs |det G_ref| (relative)", hermitian)
        self._print("MetricGramMatrix (exact symmetry) and its determinant vs QᵀM_refQ (relative)", gram)

    # --------------------------------------------------------------------------------------------
    def run_signature_rules(self) -> None:
        N, rnd, ref, sp, MN = self.N, self._random, self._reference, self._space, self.metric_norm
        decisions, values = DataStatistics(), DataStatistics()
        signs = ref.signs
        positive, negative, radical = ref.positive_axes, ref.negative_axes, ref.radical_axes
        all_axes = list(range(N))
        for _ in range(self.trials):
            de = 0.0
            ve = 0.0
            w = self.random_weight()
            i = rnd.next(N)
            f = ref.axis(i)
            de += guard(lambda: decision(sp.vector(f, weight=w).is_null(), signs[i] == 0.0))
            ve += guard(lambda: abs(sp.vector(f, weight=w).magnitude_squared() - w * w * signs[i]) / (w * w * float(f @ f) * MN))
            k = rnd.next_in(1, N + 1)
            subset = self.random_subset(all_axes, k)
            basis = self.frame_columns(subset) @ self.random_rotation(k)
            product = 1.0
            for axis in subset:
                product *= signs[axis]
            hadamard = w * w * MN ** k
            for c in range(k):
                hadamard *= float(basis[:, c] @ basis[:, c])
            de += guard(lambda: decision(sp.subspace(basis, w).is_null(), product == 0.0))
            ve += guard(lambda: abs(sp.subspace(basis, w).magnitude_squared() - w * w * product) / hadamard)
            if positive and negative:
                p = positive[rnd.next(len(positive))]
                qn = negative[rnd.next(len(negative))]
                fp, fq = ref.axis(p), ref.axis(qn)
                u = fp + fq

                def null_decisions():
                    nv = sp.vector(u, weight=w)
                    return decision(nv.is_null(), True) + decision(nv.is_orthogonal_to(nv), True)

                de += guard(null_decisions)
                ve += guard(lambda: abs(sp.vector(u, weight=w).magnitude_squared()) / (w * w * float(u @ u) * MN))
                mixed = np.column_stack([fp, fq])
                de += guard(lambda: decision(sp.subspace(mixed, w).is_null(), False))
                ve += guard(lambda: abs(sp.subspace(mixed, w).squared() - w * w)
                            / (w * w * float(fp @ fp) * float(fq @ fq) * MN * MN))
                others = [x for x in positive if x != p]
                if others:
                    fo = ref.axis(others[rnd.next(len(others))])
                    de += guard(lambda: decision(sp.subspace(np.column_stack([u, fo]), w).is_null(), True))
            if radical and N >= 2:
                r = radical[rnd.next(len(radical))]
                other = [x for x in all_axes if x != r][rnd.next(N - 1)]
                plane = np.column_stack([ref.axis(r), ref.axis(other)])
                de += guard(lambda: decision(sp.subspace(plane, w).is_null(), True))
            decisions.add(de)
            values.add(ve)
        self._print("Signature rules: IsNull / IsOrthogonalTo decisions on frame constructions (wrong answers)", decisions)
        self._print("Signature rules: MagnitudeSquared = w²·Π J of frame blades (relative)", values)

    # --------------------------------------------------------------------------------------------
    def run_cross_matrix_kernels(self) -> None:
        N, rnd, M = self.N, self._random, self.M
        accuracy, bits = DataStatistics(), DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, N + 1)
            a = self.random_blade(k)
            b = self.random_blade(rnd.next_in(1, N + 1))
            m = rnd.next_in(1, 4)
            x = np.zeros((N, m))
            for c in range(m):
                x[:, c] = chk.random_wide_range_array(rnd, N)

            def acc():
                cross = a.get_metric_cross_matrix(x)
                err = fro(cross - a.basis_matrix.T @ M @ x) / (self.metric_norm * fro(x))
                err += fro(a.get_cross_gram_matrix(b) - a.basis_matrix.T @ M @ b.basis_matrix) / self.metric_norm
                return err

            def bit():
                cross = a.get_metric_cross_matrix(x)
                mq = np.asarray(self._space.get_metric_weighted_column_vectors(a.basis_matrix))
                mismatches = 0.0
                for i in range(k):
                    row = mq[:, i]
                    for j in range(m):
                        if cross[i, j] != chk.lane_dot(row, x[:, j]):
                            mismatches += 1
                cv = a.get_metric_cross_vector(x[:, 0])
                for i in range(k):
                    if cv[i] != cross[i, 0]:
                        mismatches += 1
                if not RS.same_values(a.get_cross_gram_matrix(b), a.get_metric_cross_matrix(b.basis_matrix)):
                    mismatches += 1
                if not RS.same_values(a.get_cross_gram_matrix(a), a.metric_gram_matrix):
                    mismatches += 1
                if not RS.is_exactly_symmetric(a.metric_gram_matrix):
                    mismatches += 1
                return mismatches

            accuracy.add(guard(acc))
            bits.add(guard(bit))
        self._print("Metric cross products vs Q_AᵀM_refX (relative, wide-range X)", accuracy)
        self._print("Metric cross products: bit identity with the 4-lane kernel (mismatching entries)", bits)

    # --------------------------------------------------------------------------------------------
    def run_projector_reference(self) -> None:
        N, rnd, M, MN = self.N, self._random, self.M, self.metric_norm
        stats, edges = DataStatistics(), DataStatistics()
        if N >= 2:
            for _ in range(self.trials):
                k = rnd.next_in(1, N)
                a = self.random_blade(k)
                q = a.basis_matrix
                p, _cond = self.reference_projector(q)
                if p is None:
                    stats.add(0.0)
                    continue
                identity = np.eye(N)
                reflection = 2.0 * p - identity
                scale = max(1.0, fro(p))
                v = self.random_vector()
                x = self.random_matrix(N, 3)
                v_scale = scale * l2(v)

                def err_fn():
                    err = fro(a.get_projection_matrix() - p) / scale
                    err += l2(a.project_vector(v) - p @ v) / v_scale
                    err += fro(a.project_column_vectors(x) - p @ x) / (scale * fro(x))
                    err += l2(a.reject_vector(v) - (v - p @ v)) / v_scale
                    err += l2(a.reflect_vector(v) - reflection @ v) / v_scale
                    err += fro(a.reflect_column_vectors(x) - reflection @ x) / (scale * fro(x))
                    err += fro(a.get_reflection_matrix() - reflection) / scale
                    reciprocal = q @ np.linalg.inv(self.reference_gram(q))
                    err += fro(a.get_reciprocal_basis() - reciprocal) / max(1.0, fro(reciprocal))
                    r = a.get_reflection_matrix()
                    err += fro(r.T @ M @ r - M) / (MN * max(1.0, fro(r) ** 2))
                    return err

                stats.add(guard(err_fn))

        def edge_fn():
            err = 0.0
            err += 0.0 if fro(self._space.scalar(self.random_weight()).get_projection_matrix()) == 0.0 else 1.0
            full = self.random_blade(N)
            err += 0.0 if RS.same_values(full.get_projection_matrix(), np.eye(N)) else 1.0
            v = self.random_vector()
            err += 0.0 if RS.same_values(column(full.project_vector(v)), column(v)) else 1.0
            return err

        edges.add(guard(edge_fn))
        self._print("Projector family vs Q·G⁻¹·QᵀM_ref (projection, rejection, reflection, reciprocal basis, M-isometry)", stats)
        self._print("Projector edge cases (k = 0 → 0, k = n → I exactly)", edges)

    # --------------------------------------------------------------------------------------------
    def run_outermorphism_reference(self) -> None:
        N, rnd, M, MN = self.N, self._random, self.M, self.metric_norm
        names = ["MapUsing", "ProjectSubspace", "RejectSubspace", "ReflectSubspace / ReflectInSubspace",
                 "ReflectInHyperPlane", "ProjectOnHyperPlane", "ZeroOutFirstRows / ZeroOutLastRows"]
        stats = {name: DataStatistics() for name in names}
        identity = np.eye(N)
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, N + 1)
            a = self.random_blade(k)
            qa = a.basis_matrix
            w = a.weight

            def image(lmap, actual_fn):
                expected = RS.blade(lmap @ qa, w)
                scale = abs(w) * max(1.0, fro(lmap)) ** k
                return RS.error(RS.blade(actual_fn()), expected, scale)

            lmat = self.random_matrix(N, N)
            stats["MapUsing"].add(guard(lambda: image(lmat, lambda: a.map_using(lmat))))
            if N >= 2:
                mirror = self.random_blade(rnd.next_in(1, N))
                p, _c = self.reference_projector(mirror.basis_matrix)
                if p is not None:
                    stats["ProjectSubspace"].add(guard(lambda: image(p, lambda: mirror.project_subspace(a))))
                    stats["RejectSubspace"].add(guard(lambda: image(identity - p, lambda: mirror.reject_subspace(a))))
                    stats["ReflectSubspace / ReflectInSubspace"].add(guard(
                        lambda: image(2.0 * p - identity, lambda: mirror.reflect_subspace(a))
                        + image(2.0 * p - identity, lambda: a.reflect_in_subspace(mirror))))
            normal = self.random_vector()
            metric_normal = M @ normal
            normal_sq = float(normal @ metric_normal)
            if abs(normal_sq) > 1e-3 * MN * float(normal @ normal):
                outer = np.outer(normal, metric_normal) / normal_sq
                stats["ReflectInHyperPlane"].add(guard(lambda: image(identity - 2.0 * outer, lambda: a.reflect_in_hyper_plane(normal))))
                stats["ProjectOnHyperPlane"].add(guard(lambda: image(identity - outer, lambda: a.project_on_hyper_plane(normal))))
            if N >= 2:
                rows = rnd.next_in(1, N)
                first = np.eye(N)
                last = np.eye(N)
                for i in range(rows):
                    first[i, i] = 0.0
                    last[N - 1 - i, N - 1 - i] = 0.0
                stats["ZeroOutFirstRows / ZeroOutLastRows"].add(guard(
                    lambda: image(first, lambda: a.zero_out_first_rows(rows)) + image(last, lambda: a.zero_out_last_rows(rows))))
        for name in names:
            if len(stats[name]) > 0:
                self._print(f"{name} = outermorphism of the reference map (Plücker, relative)", stats[name])

    # --------------------------------------------------------------------------------------------
    def run_involution_signs(self) -> None:
        N, rnd = self.N, self._random
        stats = DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(0, N + 1)
            a = self.random_blade(k)
            w = a.weight
            rev = RS.reverse_sign(k)
            inv = RS.grade_involution_sign(k)

            def same(actual, expected_weight):
                ok = actual.weight == expected_weight and actual.subspace_dimensions == k \
                    and RS.same_values(actual.basis_matrix, a.basis_matrix)
                return 0.0 if ok else 1.0

            stats.add(guard(lambda: same(a.ga_reverse(), rev * w)
                            + same(a.ga_grade_involution(), inv * w)
                            + same(a.ga_clifford_conjugate(), rev * inv * w)
                            + same(a.ga_reverse(2.0), rev * 2.0 * w)
                            + same(a.negative(), -w)
                            + same(a.times(3.0), 3.0 * w)
                            + same(a.divide(4.0), w / 4.0)
                            + same(a.clone(), w)
                            + same(a.with_weight(7.0), 7.0)))
        self._print("Involution and scaling sign rules (bit-exact weight, unchanged basis)", stats)

    # --------------------------------------------------------------------------------------------
    def run_outer_product_reference(self) -> None:
        N, rnd = self.N, self._random
        wedge, anti, dependent = DataStatistics(), DataStatistics(), DataStatistics()
        for _ in range(self.heavy_trials):
            ga = rnd.next_in(0, N + 1)
            gb = rnd.next_in(0, min(N, N - ga + 1) + 1)
            a = self.random_blade(ga)
            b = self.random_blade(gb)
            scale = abs(a.weight * b.weight)
            expected = self.wedge(a, b)
            wedge.add(guard(lambda: RS.error(RS.blade(a.ga_op(b)), expected, scale)
                            + RS.error(RS.blade(a.direct_sum(b)), expected, scale)))
            sign = 1.0 if (ga * gb) % 2 == 0 else -1.0
            anti.add(guard(lambda: RS.error(RS.blade(b.ga_op(a)), expected.scale(sign), scale)))
            gc = rnd.next_in(0, 3)
            if ga + gb + gc <= N:
                c = self.random_blade(gc)
                expected3 = RS.blade(concat(N, a.basis_matrix, b.basis_matrix, c.basis_matrix), a.weight * b.weight * c.weight)
                wedge.add(guard(lambda: RS.error(RS.blade(a.direct_sum(b, c)), expected3, scale * abs(c.weight))))
            if ga >= 1 and gb >= 1 and ga + gb <= N:
                basis = concat(N, columns(a.basis_matrix, 0, 1), self.random_matrix(N, gb - 1))
                shared = self._space.subspace(basis, self.random_weight())
                dependent.add(guard(lambda: RS.error(RS.blade(a.ga_op(shared)), RS.ZERO, abs(a.weight * shared.weight))))
        self._print("GaOp / DirectSum = w_A w_B·Q_A∧Q_B (Plücker, all grade pairs)", wedge)
        self._print("GaOp anticommutation B∧A = (−1)^(ab)·A∧B (Plücker)", anti)
        if len(dependent) > 0:
            self._print("GaOp of linearly dependent blades = 0", dependent)

    # --------------------------------------------------------------------------------------------
    def run_contraction_reference(self) -> None:
        N, rnd, M, MN = self.N, self._random, self.M, self.metric_norm
        left, right, scalar, vector = DataStatistics(), DataStatistics(), DataStatistics(), DataStatistics()
        max_grade = min(N, 7)
        for trial in range(self.heavy_trials):
            gb = rnd.next_in(0, max_grade + 1)
            ga = rnd.next_in(0, gb + 1)
            b = self.random_blade(gb)
            a = self.random_blade(ga)
            if ga >= 1 and gb >= 1 and trial % 4 == 0:
                pb, _c = self.reference_projector(b.basis_matrix)
                if pb is not None:
                    basis = np.array(a.basis_matrix, dtype=np.float64)
                    first = basis[:, 0].copy()
                    basis[:, 0] = first - pb @ first
                    if l2(basis[:, 0]) > 1e-3:
                        a = self._space.subspace(basis, a.weight)
            ga = a.subspace_dimensions
            blade_b = RS.blade(b)
            expected_left = RS.left_contraction(N, self.lowered_blade(a), blade_b)
            scale = abs(a.weight * b.weight) * self.gram_scale(ga)

            def left_fn():
                err = RS.error(RS.blade(a.left_contraction(b)), expected_left, scale)
                err += RS.error(RS.blade(a.ga_lcp(b)), expected_left, scale)
                err += RS.error(RS.blade(a.ga_fdp(b)), expected_left, scale)
                if ga < gb:
                    err += RS.error(RS.blade(b.left_contraction(a)), RS.ZERO, abs(a.weight * b.weight) * self.gram_scale(gb))
                return err

            left.add(guard(left_fn))
            right_sign = RS.reverse_sign(gb - ga) * RS.reverse_sign(ga) * RS.reverse_sign(gb)
            expected_right = expected_left.scale(right_sign)

            def right_fn():
                err = RS.error(RS.blade(b.right_contraction(a)), expected_right, scale)
                err += RS.error(RS.blade(b.ga_rcp(a)), expected_right, scale)
                if ga < gb:
                    err += RS.error(RS.blade(b.ga_fdp(a)), expected_right, scale)
                    err += RS.error(RS.blade(a.right_contraction(b)), RS.ZERO, scale)
                return err

            right.add(guard(right_fn))

            def scalar_fn():
                if ga != gb:
                    return abs(a.inner_product(b)) + abs(a.ga_sp(b).weight)
                expected = expected_left.coordinates[0]
                return (abs(a.inner_product(b) - expected) / scale
                        + abs(b.inner_product(a) - expected) / scale
                        + abs(a.ga_sp(b).weight - expected) / scale)

            scalar.add(guard(scalar_fn))
            gv = rnd.next_in(0, N + 1)
            target = self.random_blade(gv)
            v = self.random_vector()
            lowered = RS.blade(column(M @ v), 1.0)
            expected_vector = RS.left_contraction(N, lowered, RS.blade(target))
            vector_scale = abs(target.weight) * MN * l2(v)
            vector_sign = -1.0 if gv >= 1 and (gv - 1) % 2 != 0 else 1.0
            vector.add(guard(lambda: RS.error(RS.blade(target.vector_left_contraction(v)), expected_vector, vector_scale)
                             + RS.error(RS.blade(target.vector_right_contraction(v)), expected_vector.scale(vector_sign), vector_scale)))
        self._print("LeftContraction / GaLcp / GaFdp = (M̃A)⌋_E B (Plücker, grades ≤ 7)", left)
        self._print("RightContraction / GaRcp / GaFdp = (B̃⌋Ã)~ (Plücker)", right)
        self._print("InnerProduct / GaSp = scalar product (relative)", scalar)
        self._print("VectorLeftContraction / VectorRightContraction (Plücker)", vector)

    # --------------------------------------------------------------------------------------------
    def run_duality_reference(self) -> None:
        N, rnd, M, ref = self.N, self._random, self.M, self._reference
        undual, hodge, dual = DataStatistics(), DataStatistics(), DataStatistics()
        pseudoscalar = RS.pseudoscalar(N)
        determinant = RS.determinant(M)
        metric_conditioning = self.metric_norm * max(1.0, float(np.linalg.norm(ref.metric_pseudo_inverse, 2)))
        for _ in range(self.heavy_trials):
            k = rnd.next_in(0, N + 1)
            a = self.random_blade(k)
            w = a.weight
            blade = RS.blade(a)
            expected_undual = RS.left_contraction(N, self.lowered_blade(a), pseudoscalar)
            undual_scale = abs(w) * self.gram_scale(k)
            undual.add(guard(lambda: RS.error(RS.blade(a.ga_undual()), expected_undual, undual_scale)
                             + RS.error(RS.blade(a.ga_undual(2.5)), expected_undual.scale(2.5), 2.5 * undual_scale)))
            expected_hodge = RS.left_contraction(N, blade, pseudoscalar).scale(RS.reverse_sign(k))
            scale = abs(w)

            def hodge_fn():
                err = RS.error(RS.blade(a.hodge_dual()), expected_hodge, scale)
                err += RS.error(RS.blade(a.hodge_dual().hodge_undual()), blade, scale)
                err += RS.error(RS.blade(a.hodge_undual().hodge_dual()), blade, scale)
                if 0 < k < N:
                    dual_weight, dual_basis = a.get_hodge_dual_data()
                    err += RS.error(RS.blade(dual_basis, dual_weight), expected_hodge, scale)
                    err += fro(dual_basis.T @ dual_basis - np.eye(N - k))
                    err += fro(a.basis_matrix.T @ dual_basis)
                if k == N - 1 and N >= 2:
                    err += RS.error(RS.blade(column(a.get_euclidean_oriented_hyperplane_normal()), 1.0), expected_hodge, scale)
                return err

            hodge.add(guard(hodge_fn))
            if ref.is_non_degenerate:
                factor = RS.reverse_sign(N) / determinant
                dual.add(guard(lambda: RS.error(RS.blade(a.ga_dual()), expected_undual.scale(factor), undual_scale * abs(factor))
                               + RS.error(RS.blade(a.ga_dual().ga_undual()), blade, scale * metric_conditioning)))
            else:
                dual.add(chk.expect_throws(RuntimeError, lambda: a.ga_dual()))
        self._print("GaUndual = A⌋I = (M̃A)⌋_E I (Plücker, degenerate metrics included)", undual)
        self._print("HodgeDual = (−1)^(k(k−1)/2)·A⌋_E I, HodgeUndual inverse, GetHodgeDualData, hyperplane normal", hodge)
        self._print("GaDual = A⌋I⁻¹ and GaUndual(GaDual(A)) = A (Plücker)" if ref.is_non_degenerate
                    else "GaDual throws InvalidOperationException (degenerate metric)", dual)

    # --------------------------------------------------------------------------------------------
    def run_complement_reference(self) -> None:
        N, rnd, M, MN = self.N, self._random, self.M, self.metric_norm
        stats = DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(0, N + 1)
            a = self.random_blade(k)
            s = self.random_weight()

            def fn():
                c = a.complement(s)
                if k == 0:
                    return RS.error(RS.blade(c), RS.pseudoscalar(N).scale(s), abs(s))
                if k == N:
                    # orientation rule det[Q | C] > 0: the scalar complement is sign(det Q)·s
                    sign = 1.0 if RS.determinant(a.basis_matrix) > 0.0 else -1.0
                    return RS.error(RS.blade(c), RS.ReferenceBlade(0, np.array([sign * s])), abs(s))
                q = a.basis_matrix
                mq = M @ q
                sv = np.linalg.svd(mq, compute_uv=False)
                rank = int(np.sum(sv > 1e-9 * MN))
                err = float(abs(c.subspace_dimensions - (N - rank)))
                err += abs(c.weight - s) / abs(s)
                if c.subspace_dimensions > 0:
                    basis = c.basis_matrix
                    err += fro(mq.T @ basis) / MN
                    err += fro(basis.T @ basis - np.eye(c.subspace_dimensions))
                    if rank == k and c.subspace_dimensions == N - k:
                        err += 0.0 if RS.determinant(concat(N, q, basis)) > 0.0 else 1.0
                return err

            stats.add(guard(fn))
        self._print("Complement: M-orthogonal, dimension n − rank(MQ), weight, det[Q|C] > 0", stats)

    # --------------------------------------------------------------------------------------------
    def run_inverse_reference(self) -> None:
        N, rnd = self.N, self._random
        values = DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(0, N + 1)
            a = self.random_blade(k)
            q = a.basis_matrix
            w = a.weight
            det = self.reference_gram_determinant(q)
            if k > 0 and not abs(det) / self.gram_scale(k) > 1e-6:
                values.add(0.0)
                continue
            conditioning = 1.0 if k == 0 else RS.condition_number(self.reference_gram(q))
            blade = RS.blade(a)
            expected = blade.scale(RS.reverse_sign(k) / (w * w * det))
            scale = expected.norm
            conjugate = blade.scale(float(np.sign(det)) * RS.reverse_sign(k))

            def fn():
                err = RS.error(RS.blade(a.ga_inverse()), expected, scale)
                err += RS.error(RS.blade(a.get_reciprocal_subspace()), expected, scale)
                err += RS.error(RS.blade(a.ga_hermitian_inverse()), expected, scale)
                err += abs(a.left_contraction(a.ga_inverse()).weight - 1.0)
                err += RS.error(RS.blade(a.ga_hermitian_conjugate()), conjugate, abs(w))
                return err / conditioning

            values.add(guard(fn))
        self._print("GaInverse / GetReciprocalSubspace / GaHermitianInverse / GaHermitianConjugate (Plücker, relative to κ(G))", values)

        contracts = DataStatistics()
        errors = 0.0
        nv = self.null_vector_or_default()
        if nv is not None:
            n = self._space.vector(nv, weight=self.random_weight())
            errors += chk.expect_throws(RuntimeError, lambda: n.ga_inverse())
            errors += chk.expect_throws(RuntimeError, lambda: n.get_reciprocal_subspace())
            errors += guard(lambda: 0.0 if n.ga_hermitian_conjugate().weight == 0.0 else 1.0)
        zero = self.unit_basis_blade(min(2, N), 1.0).with_weight(0.0)
        errors += chk.expect_throws(RuntimeError, lambda: zero.get_reciprocal_subspace())
        errors += chk.expect_throws(RuntimeError, lambda: zero.ga_inverse())
        contracts.add(errors)
        self._print("Inverse contracts (null and zero-weight blades throw, conjugate of null is 0)", contracts)

    # --------------------------------------------------------------------------------------------
    def run_ga_exp_reference(self) -> None:
        N, rnd = self.N, self._random
        if N < 2:
            return
        stats = DataStatistics()
        for _ in range(self.trials):
            a = self.unit_basis_blade(2, self.random_sign() * 2.0 * rnd.next_double() / self.metric_norm)
            w = a.weight
            square = -w * w * self.reference_gram_determinant(a.basis_matrix)
            alpha = math.sqrt(abs(square))
            if alpha < 1e-8:
                expected_scalar, factor = 1.0, 1.0
            elif square < 0.0:
                expected_scalar, factor = math.cos(alpha), math.sin(alpha) / alpha
            else:
                expected_scalar, factor = math.cosh(alpha), math.sinh(alpha) / alpha
            expected_blade = RS.blade(a).scale(factor)

            def fn():
                s, b = a.ga_exp()
                return (abs(s - expected_scalar) / max(1.0, abs(expected_scalar))
                        + RS.error(RS.blade(b), expected_blade, max(abs(w * factor), _EPS)))

            stats.add(guard(fn))
        contract = DataStatistics()
        contract.add(chk.expect_throws(RuntimeError, lambda: self.random_blade(1).ga_exp()))
        self._print("GaExp = (cos/cosh α, A·sin/sinh α/α) with α² = |w²det G_ref| (relative)", stats)
        self._print("GaExp of a non-2-blade throws InvalidOperationException", contract)

    # --------------------------------------------------------------------------------------------
    def run_set_operations_reference(self) -> None:
        N, rnd = self.N, self._random
        if N < 2:
            return
        join, meet, symmetric = DataStatistics(), DataStatistics(), DataStatistics()
        for _ in range(self.heavy_trials):
            while True:
                r = rnd.next_in(0, N + 1)
                xa = rnd.next_in(0, N - r + 1)
                yb = rnd.next_in(0, N - r - xa + 1)
                if not (r + xa == 0 or r + yb == 0):
                    break
            total = r + xa + yb
            w = self.orthonormal_columns(total)
            c = columns(w, 0, r)
            x = columns(w, r, xa)
            y = columns(w, r + xa, yb)
            a = self._space.subspace(concat(N, c, x) @ self.random_matrix(r + xa, r + xa), self.random_weight())
            b = self._space.subspace(concat(N, c, y) @ self.random_matrix(r + yb, r + yb), self.random_weight())

            def join_fn():
                result = a.join(b)
                err = span_error(result, total, RS.span_projector(w))
                err += same_blade(a.union(b), result)
                if r >= 1:
                    err += RS.error(RS.blade(a.direct_sum(b)), RS.ZERO, abs(a.weight * b.weight))
                return err

            def meet_fn():
                result = a.meet(b)
                err = zero_blade_error(result) if r == 0 else span_error(result, r, RS.span_projector(c))
                err += same_blade(a.intersection(b), result)
                return err

            def sym_fn():
                result = a.symmetric_difference(b)
                if xa + yb == 0:
                    return zero_blade_error(result)
                return span_error(result, xa + yb, RS.span_projector(concat(N, x, y)))

            join.add(guard(join_fn))
            meet.add(guard(meet_fn))
            symmetric.add(guard(sym_fn))
        self._print("Join = span(A ∪ B) with unit weight (constructed intersections)", join)
        self._print("Meet = span(A ∩ B) with unit weight (constructed intersections)", meet)
        self._print("SymmetricDifference = join ⊖ meet with unit weight", symmetric)

    # --------------------------------------------------------------------------------------------
    def run_addition_reference(self) -> None:
        N, rnd = self.N, self._random
        values = DataStatistics()
        grades = [0, 1, N - 1, N]
        for trial in range(self.heavy_trials):
            if trial % 5 < 4:
                k = max(0, grades[trial % 5])
                a = self.random_blade(k)
                b = self.random_blade(k)
            else:
                k = rnd.next_in(1, N + 1)
                a = self.random_blade(k)
                b = a.randomize_basis(rnd.generator).with_scaled_weight(self.random_sign() * (0.5 + rnd.next_double()))
            blade_a = RS.blade(a)
            blade_b = RS.blade(b)
            scale = abs(a.weight) + abs(b.weight)
            values.add(guard(lambda: RS.error(RS.blade(a.add_subspace(b)), blade_a.add(blade_b), scale)
                             + RS.error(RS.blade(a.subtract_subspace(b)), blade_a.add(blade_b, -1.0), scale)))
        self._print("AddSubspace / SubtractSubspace = p(A) ± p(B) (Plücker; k ∈ {0, 1, n−1, n} and parallel blades)", values)
        contracts = DataStatistics()
        errors = 0.0
        for grade in range(2, N - 1):
            errors += chk.expect_throws(RuntimeError, lambda: self.random_blade(grade).add_subspace(self.random_blade(grade)))
            errors += chk.expect_throws(RuntimeError, lambda: self.random_blade(grade).subtract_subspace(self.random_blade(grade)))
        if N >= 2:
            errors += chk.expect_throws(RuntimeError, lambda: self.random_blade(1).add_subspace(self.random_blade(2)))
        contracts.add(errors)
        self._print("AddSubspace contracts (non-parallel and mixed grades throw)", contracts)

    # --------------------------------------------------------------------------------------------
    def run_factorization_reference(self) -> None:
        N, rnd, M, MN = self.N, self._random, self.M, self.metric_norm
        vector_stats, subspace_stats, projection_stats, contracts = (DataStatistics() for _ in range(4))
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, N + 1)
            a = self.random_blade(k)
            q = a.basis_matrix
            blade = RS.blade(a)
            scale = abs(a.weight)
            v = q @ chk.random_vector(rnd, k)

            def vec_fn():
                b = a.factor_out_vector(v)
                return decision(b.subspace_dimensions == k - 1, True) + RS.error(self.wedge_with_columns(b, column(v), 1.0), blade, scale)

            vector_stats.add(guard(vec_fn))
            m = rnd.next_in(0, k + 1)
            u = np.zeros((k, 0)) if m == 0 else np.array(chk.random_orthonormal_columns(rnd, k, m))
            wc = self.random_weight()

            def sub_fn():
                c = self._space.scalar(wc) if m == 0 else self._space.subspace(q @ u, wc, assume_orthonormal=True)
                b = a.factor_out(c)
                return RS.error(self.wedge_with_columns(b, c.basis_matrix, c.weight), blade, scale)

            subspace_stats.add(guard(sub_fn))
            x = self.random_vector()
            p, _c = self.reference_projector(q)
            if p is not None:
                px = p @ x
                if l2(px) > 1e-3 * l2(x):
                    def proj_fn():
                        err = RS.error(self.wedge_with_columns(a.factor_out_projection_of_vector(x), column(px), 1.0), blade, scale)
                        norm_sq = float(px @ (M @ px))
                        if abs(norm_sq) > 1e-3 * MN * float(px @ px):
                            expected = px / norm_sq
                            err += l2(np.ravel(a.inverse_projection_of_vector(x).to_vector()) - expected) / l2(expected)
                        return err

                    projection_stats.add(guard(proj_fn))
            if k < N:
                outside = v + self.orthogonal_unit_vector(q) * max(l2(v), 1.0)
                contracts.add(chk.expect_throws(RuntimeError, lambda: a.factor_out_vector(outside))
                              + chk.expect_throws(RuntimeError, lambda: a.factor_out(self._space.vector(outside)))
                              + chk.expect_throws(RuntimeError, lambda: self._space.scalar(2.0).factor_out_vector(v)))
        self._print("FactorOutVector: B∧v = A (Plücker)", vector_stats)
        self._print("FactorOut(C ⊆ A): B∧C = A (Plücker, m = 0 … k)", subspace_stats)
        if len(projection_stats) > 0:
            self._print("FactorOutProjectionOfVector: B∧(P v) = A; InverseProjectionOfVector = P v/⟨P v, P v⟩", projection_stats)
        if len(contracts) > 0:
            self._print("Factorization contracts (v ∉ A, C ⊄ A, scalar subspace throw)", contracts)

    # --------------------------------------------------------------------------------------------
    def run_orientation_and_incidence_reference(self) -> None:
        N, rnd, ref, sp = self.N, self._random, self._reference, self._space
        g = rnd.generator
        decisions, values = DataStatistics(), DataStatistics()
        non_null_axes = list(ref.positive_axes) + list(ref.negative_axes)
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, N + 1)
            a = self.random_blade(k)
            q = a.basis_matrix
            s = self.random_sign() * (1.5 + rnd.next_double())

            def values_fn():
                rebased = a.randomize_basis(g)
                err = RS.error(RS.blade(rebased), RS.blade(a), abs(a.weight))
                err += abs(a.get_relative_scale(rebased) - 1.0)
                err += abs(a.get_relative_scale(a.negative().randomize_basis(g)) + 1.0)
                err += abs(a.times(s).randomize_basis(g).get_relative_scale(a) - s) / abs(s)
                return err

            values.add(guard(values_fn))

            def decisions_fn():
                rebased = a.randomize_basis(g)
                negative = a.negative().randomize_basis(g)
                err = (decision(a.is_same_span(rebased), True)
                       + decision(a.is_same_oriented_span(rebased), True)
                       + decision(a.is_same_subspace(rebased), True)
                       + decision(a.is_negative_subspace(negative), True)
                       + decision(a.is_same_oriented_span(negative), False)
                       + decision(a.is_same_subspace(a.times(s).randomize_basis(g)), False))
                inside = q @ chk.random_vector(rnd, k)
                err += decision(a.contains_vector(inside), True)
                m = rnd.next_in(1, k + 1)
                sub = sp.subspace(q @ chk.random_orthonormal_columns(rnd, k, m), self.random_weight(), assume_orthonormal=True)
                err += decision(a.contains(sub), True)
                if k < N:
                    u = self.orthogonal_unit_vector(q)
                    perturbed = np.array(q, dtype=np.float64)
                    perturbed[:, 0] = math.cos(0.01) * q[:, 0] + math.sin(0.01) * u
                    b = sp.subspace(perturbed, a.weight)
                    err += decision(a.is_same_span(b), False) + decision(a.is_same_oriented_span(b), False)
                    err += decision(a.contains(b), False)
                    err += decision(a.contains_vector(inside + 0.01 * l2(inside) * u), False)
                return err

            decisions.add(guard(decisions_fn))
            if len(non_null_axes) >= 2:
                def orth_fn():
                    shuffled = self.random_subset(non_null_axes, len(non_null_axes))
                    k1 = rnd.next_in(1, len(shuffled))
                    k2 = rnd.next_in(1, len(shuffled) - k1 + 1)
                    first = sp.subspace(self.frame_columns(shuffled[:k1]) @ self.random_rotation(k1))
                    second = sp.subspace(self.frame_columns(shuffled[k1 : k1 + k2]) @ self.random_rotation(k2))
                    return decision(first.is_orthogonal_to(second), True) + decision(first.is_orthogonal_to(first), False)

                decisions.add(guard(orth_fn))
        self._print("Orientation relations on re-based copies: Plücker identity and GetRelativeScale", values)
        self._print("Span / orientation / incidence / M-orthogonality decisions (wrong answers)", decisions)

    # --------------------------------------------------------------------------------------------
    def run_chordal_distance_reference(self) -> None:
        N, rnd, sp = self.N, self._random, self._space
        if N < 2:
            return
        distances, isoclinic = DataStatistics(), DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, N)
            w = self.orthonormal_columns(k + 1)
            q = columns(w, 0, k)
            weight = abs(self.random_weight())
            for theta in CONSTRUCTED_ANGLES:
                rotated = np.array(q)
                rotated[:, 0] = math.cos(theta) * q[:, 0] + math.sin(theta) * w[:, k]

                def fn():
                    a = sp.subspace(q @ self.random_rotation(k), weight, assume_orthonormal=True)
                    b = sp.subspace(rotated @ self.random_rotation(k), weight, assume_orthonormal=True)
                    err = angle_error(a.get_chordal_distance(b), math.sin(theta))
                    err += angle_error(a.get_blade_distance(b) / weight, 2.0 * math.sin(0.5 * theta))
                    err += abs(a.get_volume_overlap(b) - math.cos(theta))
                    variance = 0.5 * math.sin(theta) ** 2
                    err += abs(a.get_frechet_variance([a, b]) - variance) / max(variance, ANGLE_FLOOR * ANGLE_FLOOR)
                    if sp.is_euclidean:
                        angles = sorted(a.get_principal_angles(b))
                        err += abs(len(angles) - k)
                        err += angle_error(angles[-1], theta)
                        for i in range(len(angles) - 1):
                            err += angles[i] / ANGLE_FLOOR
                        err += angle_error(a.get_gap_distance(b), math.sin(theta))
                        err += angle_error(a.get_geodesic_distance(b), theta / math.sqrt(k))
                    return err

                distances.add(guard(fn))

            def iso_fn():
                a = sp.subspace(q, weight, assume_orthonormal=True)
                err = decision(a.is_isoclinic_to(a.randomize_basis(rnd.generator)), True)
                if k >= 2:
                    rotated = np.array(q)
                    rotated[:, 0] = math.cos(0.3) * q[:, 0] + math.sin(0.3) * w[:, k]
                    err += decision(a.is_isoclinic_to(sp.subspace(rotated)), False)
                if 2 * k <= N:
                    frame = self.orthonormal_columns(2 * k)
                    first = columns(frame, 0, k)
                    second = columns(frame, k, k)
                    theta = 0.05 + 1.2 * rnd.next_double()
                    tilted = math.cos(theta) * first + math.sin(theta) * second
                    err += decision(sp.subspace(first).is_isoclinic_to(sp.subspace(tilted @ self.random_rotation(k))), True)
                return err

            isoclinic.add(guard(iso_fn))
        self._print("Chordal / blade distance / volume overlap / Fréchet variance at θ ∈ [1e-12, 1.3] (relative, floor 1e-8)", distances)
        self._print("IsIsoclinicTo decisions (one tilted column / equal tilts / re-based copy)", isoclinic)

    # --------------------------------------------------------------------------------------------
    def run_principal_angles_reference(self) -> None:
        rnd, ref, sp = self._random, self._reference, self._space
        positive, negative = list(ref.positive_axes), list(ref.negative_axes)
        block = positive if len(positive) >= len(negative) else negative
        if len(block) >= 2:
            stats = DataStatistics()
            for _ in range(self.heavy_trials):
                k = rnd.next_in(1, len(block))
                axes = self.random_subset(block, k + 1)
                frame = self.frame_columns(axes)
                basis = columns(frame, 0, k)
                for theta in CONSTRUCTED_ANGLES:
                    rotated = np.array(basis)
                    rotated[:, 0] = math.cos(theta) * frame[:, 0] + math.sin(theta) * frame[:, k]

                    def fn():
                        a = sp.subspace(basis @ self.random_rotation(k))
                        b = sp.subspace(rotated @ self.random_rotation(k))
                        angles = sorted(a.get_principal_angles(b))
                        err = float(abs(len(angles) - k))
                        err += angle_error(angles[-1], theta)
                        for i in range(len(angles) - 1):
                            err += angles[i] / ANGLE_FLOOR
                        err += angle_error(a.get_gap_distance(b), math.sin(theta))
                        err += angle_error(a.get_geodesic_distance(b), theta / math.sqrt(k))
                        return err

                    stats.add(guard(fn))
            self._print("Metric principal angles / gap / geodesic distance at θ ∈ [1e-12, 1.3] (relative, floor 1e-8)", stats)
        if positive and negative:
            hyperbolic = DataStatistics()
            for _ in range(self.heavy_trials):
                fp = ref.axis(positive[rnd.next(len(positive))])
                fq = ref.axis(negative[rnd.next(len(negative))])
                for phi in (0.5, 1.0, 2.0):
                    def fn():
                        a = sp.vector(fp, weight=self.random_weight())
                        b = sp.vector(math.cosh(phi) * fp + math.sinh(phi) * fq, weight=self.random_weight())
                        angles = list(a.get_principal_angles(b))
                        return abs(angles[0] - phi) / phi if len(angles) == 1 else 1.0

                    hyperbolic.add(guard(fn))
            self._print("Hyperbolic principal angle between space-like lines (acosh branch, relative)", hyperbolic)

    # --------------------------------------------------------------------------------------------
    def run_slerp_reference(self) -> None:
        N, rnd, sp = self.N, self._random, self._space
        if N < 2:
            return
        times = (0.0, 0.2, 0.5, 0.8, 1.0)
        stats = DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, N // 2 + 1)
            frame = self.orthonormal_columns(2 * k)
            q = columns(frame, 0, k)
            u = columns(frame, k, k)
            thetas = [0.05 + 1.2 * rnd.next_double() for _ in range(k)]

            def geodesic(t):
                g = np.zeros((N, k))
                for j in range(k):
                    g[:, j] = math.cos(t * thetas[j]) * q[:, j] + math.sin(t * thetas[j]) * u[:, j]
                return g

            wa = self.random_weight()
            wb = self.random_weight()
            a = sp.subspace(q @ self.random_rotation(k), wa, assume_orthonormal=True)
            b = sp.subspace(geodesic(1.0) @ self.random_rotation(k), wb, assume_orthonormal=True)
            for t in times:
                magnitude = math.exp((1.0 - t) * math.log(abs(wa)) + t * math.log(abs(wb)))
                sa, sb = math.copysign(1.0, wa), math.copysign(1.0, wb)
                sign = sa if sa == sb else (sa if t < 0.5 else sb)
                expected = RS.blade(geodesic(t), sign * magnitude)
                stats.add(guard(lambda: RS.error(RS.blade(a.slerp(b, t)), expected, magnitude)))
        self._print("Slerp = constructed Grassmann geodesic with log-linear weight (Plücker)", stats)

    # --------------------------------------------------------------------------------------------
    def run_karcher_mean_reference(self) -> None:
        N, rnd, sp = self.N, self._random, self._space
        if N < 2:
            return
        stats = DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, N // 2 + 1)
            frame = self.orthonormal_columns(2 * k)
            c = columns(frame, 0, k)
            u = columns(frame, k, k)
            v = self.random_rotation(k)
            sigma = [0.05 + 0.6 * rnd.next_double() for _ in range(k)]
            cv = c @ v

            def point(direction):
                p = np.zeros((N, k))
                for j in range(k):
                    p[:, j] = math.cos(sigma[j]) * cv[:, j] + direction * math.sin(sigma[j]) * u[:, j]
                return p @ v.T

            w1 = 0.5 + 1.5 * rnd.next_double()
            w2 = 0.5 + 1.5 * rnd.next_double()
            plus = sp.subspace(point(1.0), w1, assume_orthonormal=True)
            minus = sp.subspace(point(-1.0), w2, assume_orthonormal=True)
            expected = RS.blade(c, 0.5 * (w1 + w2))
            stats.add(guard(lambda: RS.error(RS.blade(plus.get_karcher_mean([plus, minus])), expected, 0.5 * (w1 + w2))))
        self._print("Karcher mean of Exp_C(±Δ) = C with the mean weight (Plücker)", stats)

    # --------------------------------------------------------------------------------------------
    def run_volume_contraction_reference(self) -> None:
        N, rnd = self.N, self._random
        stats = DataStatistics()
        for _ in range(self.trials):
            k = rnd.next_in(1, N + 1)
            a = self.random_blade(k)
            b = self.random_blade(rnd.next_in(1, N + 1))
            det_a = self.reference_gram_determinant(a.basis_matrix)
            det_b = self.reference_gram_determinant(b.basis_matrix)
            if not abs(det_a) / self.gram_scale(k) > 1e-6 or not abs(det_b) / self.gram_scale(b.subspace_dimensions) > 1e-6:
                stats.add(0.0)
                continue
            conditioning = max(RS.condition_number(self.reference_gram(a.basis_matrix)),
                               RS.condition_number(self.reference_gram(b.basis_matrix)))
            expected = math.sqrt(abs(det_b) / abs(det_a))
            expected_effective = abs(b.weight / a.weight) * expected
            stats.add(guard(lambda: (relative(a.get_volume_contraction_factor(b), expected, 0.0)
                                     + relative(a.get_effective_volume_contraction_factor(b), expected_effective, 0.0)) / conditioning))
        self._print("GetVolumeContractionFactor / Effective vs reference Gram determinants (relative to κ)", stats)
        zeros = DataStatistics()
        errors = 0.0
        any_blade = self.random_blade(min(2, N))
        errors += guard(lambda: 0.0 if any_blade.get_volume_contraction_factor(any_blade.with_weight(0.0)) == 0.0 else 1.0)
        nv = self.null_vector_or_default()
        if nv is not None:
            n = self._space.vector(nv)
            v = self.random_blade(1)
            errors += guard(lambda: 0.0 if v.get_volume_contraction_factor(n) == 0.0
                            and v.get_effective_volume_contraction_factor(n) == 0.0 else 1.0)
        zeros.add(errors)
        self._print("Volume contraction of null / zero-weight blades = 0", zeros)

    # --------------------------------------------------------------------------------------------
    def run_decompose_reference(self) -> None:
        N, rnd, M = self.N, self._random, self.M
        if N < 2 or not self._reference.is_non_degenerate:
            return
        stats = DataStatistics()
        for _ in range(self.heavy_trials):
            ka = rnd.next_in(1, N)
            a = self.random_blade(ka)
            b = self.random_blade(N - ka)
            v = self.random_vector()
            t = concat(N, a.basis_matrix, b.basis_matrix)
            conditioning = RS.condition_number(t.T @ M @ t)

            def fn():
                ca, cb = a.decompose(v, b)
                ca = np.ravel(ca)
                cb = np.ravel(cb)
                qa, qb = a.basis_matrix, b.basis_matrix
                denom = l2(v) * conditioning
                err = l2(ca + cb - v) / denom
                err += l2(ca - qa @ (qa.T @ ca)) / denom
                err += l2(cb - qb @ (qb.T @ cb)) / denom
                shared = self._space.subspace(concat(N, columns(qa, 0, 1), self.random_matrix(N, N - ka - 1)))
                err += chk.expect_throws(RuntimeError, lambda: a.decompose(v, shared))
                return err

            stats.add(guard(fn))
        self._print("Decompose: c_A + c_B = v, c_A ∈ A, c_B ∈ B (relative to κ); intersecting throw", stats)

    # --------------------------------------------------------------------------------------------
    def run_least_squares_reference(self) -> None:
        N, rnd = self.N, self._random
        stats = DataStatistics()
        for _ in range(self.heavy_trials):
            k = rnd.next_in(1, N + 1)
            sub = self.random_blade(k)
            q = sub.basis_matrix
            a = self.random_matrix(N + 3, N)
            aq = a @ q
            conditioning = RS.condition_number(aq)
            z = chk.random_vector(rnd, k)
            exact = q @ z
            b = a @ exact
            noisy = b + chk.random_vector(rnd, N + 3)

            def fn():
                err = l2(np.ravel(sub.solve_constrained_least_squares(a, b)) - exact) / (l2(exact) * conditioning)
                err += l2(np.ravel(sub.solve_constrained_total_least_squares(a, b)) - exact) / (l2(exact) * conditioning)
                x = np.ravel(sub.solve_constrained_least_squares(a, noisy))
                err += l2(aq.T @ (a @ x - noisy)) / (fro(aq) * l2(noisy) * conditioning)
                err += l2(x - q @ (q.T @ x)) / max(l2(x), _EPS)
                err += chk.expect_throws(ValueError, lambda: sub.solve_constrained_least_squares(self.random_matrix(N + 3, N + 1), b))
                return err

            stats.add(guard(fn))
        self._print("Constrained (total) least squares: exact recovery, normal equations, x ∈ span", stats)
