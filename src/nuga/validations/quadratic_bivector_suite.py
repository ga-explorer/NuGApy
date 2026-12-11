"""Port of ``Validations/Bivectors/QuadraticBivectorAccuracyEvaluator.cs``.

The generic bivector reference suite run by every ``*BivectorAccuracyEvaluator`` wrapper. The
references are the generator ``L = C·M_ref``, a Taylor/scaling-squaring ``exp`` and "frame
bivectors" built in the reference frame (sums of elliptic, hyperbolic and null planes) whose
exponential, norm and Pfaffian are known in closed form.

Python has no span/buffer overloads, so the C# aliasing variants of ``ApplyMatrix``,
``ApplyExponential``, ``Commutator`` and ``MapUsing(similitude, result, temp)`` are checked through
the single array-returning method (on copies of the input) and the aliasing-throws check is dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import quadratic_checks as chk
from . import reference_subspace as RS
from .quadratic_subspace_suite import decision, guard
from .random import CsRandom
from .reference_metric import ReferenceMetricContext
from .statistics import DataStatistics

_EPS = 5e-324


def fro(a) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)))


def l2(v) -> float:
    return float(np.linalg.norm(np.ravel(np.asarray(v, dtype=np.float64))))


def norm(a) -> float:
    return max(fro(a), _EPS)


def rel(actual, expected) -> float:
    return fro(np.asarray(actual) - np.asarray(expected)) / max(1.0, fro(expected))


def rel_to(actual, expected, scale: float) -> float:
    return fro(np.asarray(actual) - np.asarray(expected)) / max(scale, _EPS)


def same_bits(a, b) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    return 0.0 if a.shape == b.shape and np.array_equal(a.ravel(order="F"), b.ravel(order="F")) else 1.0


def det_value(data) -> float:
    sign, log_abs = data[0], data[1]
    return 0.0 if sign == 0 else float(sign) * math.exp(log_abs)


def blade_matrix(blade) -> np.ndarray:
    u = blade.basis_matrix[:, 0]
    v = blade.basis_matrix[:, 1]
    return (np.outer(u, v) - np.outer(v, u)) * blade.weight


def power(a, k: int) -> np.ndarray:
    result = np.eye(a.shape[0])
    for _ in range(k):
        result = result @ a
    return result


def permutation_sign(permutation) -> float:
    visited = [False] * len(permutation)
    sign = 1.0
    for i in range(len(permutation)):
        if visited[i]:
            continue
        length = 0
        j = i
        while not visited[j]:
            visited[j] = True
            length += 1
            j = permutation[j]
        if length % 2 == 0:
            sign = -sign
    return sign


def any_pair(ja: float, jb: float) -> bool:
    return True


def non_null_pair(ja: float, jb: float) -> bool:
    return ja * jb != 0.0


@dataclass(frozen=True)
class FramePlane:
    a: int
    b: int
    w: float
    s: float


@dataclass
class FrameBivector:
    bivector: object
    coefficients: np.ndarray
    frame: np.ndarray
    frame_inverse: np.ndarray
    planes: list


class QuadraticBivectorSuite:
    def __init__(self, space, reference: ReferenceMetricContext, random: CsRandom, trials: int,
                 print_results: Callable[[str, DataStatistics], object]) -> None:
        if reference.dimensions != space.dimensions:
            raise ValueError("The reference metric must have the dimensions of the space.")
        self._space = space
        self._reference = reference
        self._random = random
        self._trials = max(1, int(trials))
        self._print = print_results

    @property
    def N(self) -> int:
        return self._space.dimensions

    @property
    def M(self) -> np.ndarray:
        return self._reference.metric

    @property
    def metric_norm(self) -> float:
        return self._reference.metric_scale

    @property
    def trials(self) -> int:
        return self._trials

    @property
    def heavy_trials(self) -> int:
        return max(1, min(self._trials, 200))

    def run_all(self) -> None:
        for f in (
            self.run_storage_and_factories_reference, self.run_generator_reference, self.run_inner_product_reference,
            self.run_lie_algebra_reference, self.run_bch_order_reference, self.run_exponential_reference,
            self.run_apply_exponential_reference, self.run_slerp_reference, self.run_cayley_reference,
            self.run_pfaffian_determinant_reference, self.run_simple_blade_reference, self.run_decomposition_reference,
            self.run_projection_and_support_reference, self.run_map_reference, self.run_in_place_cache_invalidation,
        ):
            f()

    # helpers ------------------------------------------------------------------------------------
    def random_sign(self) -> float:
        return -1.0 if self._random.next(2) == 0 else 1.0

    def generator_scaled_bivector(self, target_norm: float):
        c, _ = chk.random_generator(self._reference, self._random, target_norm)
        return self._space.bivector_from_coefficients_matrix(c)

    def generator(self, b) -> np.ndarray:
        return b.coefficients_matrix @ self.M

    def random_isometry(self, nrm: float = 0.5):
        _, g = chk.random_generator(self._reference, self._random, nrm)
        return chk.reference_exp(g), chk.reference_exp(-g)

    def random_frame_bivector(self, plane_count: int, allow_pair, weight_scale: float = 1.0, scramble_frame: bool = True):
        N = self.N
        axes = list(range(N))
        keys = [self._random.next() for _ in axes]
        axes = [a for _, a in sorted(zip(keys, axes), key=lambda t: t[0])]
        signs = self._reference.signs
        pairs = []
        while len(pairs) < plane_count and len(axes) >= 2:
            found = False
            for i in range(len(axes)):
                for j in range(i + 1, len(axes)):
                    if allow_pair(signs[axes[i]], signs[axes[j]]):
                        ai, aj = axes[i], axes[j]
                        pairs.append((ai, aj))
                        axes.remove(ai)
                        axes.remove(aj)
                        found = True
                        break
                if found:
                    break
            if not found:
                break
        if len(pairs) < plane_count:
            return None
        planes = []
        d = np.zeros((N, N))
        for k, (a, b) in enumerate(pairs):
            w = self.random_sign() * (0.3 + 1.0 * (k + self._random.next_double()) / len(pairs)) * weight_scale
            planes.append(FramePlane(a, b, w, float(signs[a] * signs[b])))
            d[a, b] = w
            d[b, a] = -w
        if scramble_frame:
            r, r_inv = self.random_isometry()
            frame = r @ self._reference.frame
            frame_inverse = self._reference.frame_inverse @ r_inv
        else:
            frame = np.array(self._reference.frame)
            frame_inverse = np.array(self._reference.frame_inverse)
        c = frame @ d @ frame.T
        return FrameBivector(self._space.bivector_from_coefficients_matrix(c), c, frame, frame_inverse, planes)

    def frame_exponential(self, f: FrameBivector, t: float = 1.0) -> np.ndarray:
        e = np.eye(self.N)
        signs = self._reference.signs
        for p in f.planes:
            w = t * p.w
            if p.s > 0.0:
                c, s = math.cos(w), math.sin(w) / w
            elif p.s < 0.0:
                c, s = math.cosh(w), math.sinh(w) / w
            else:
                c, s = 1.0, 1.0
            e[p.a, p.a] = c
            e[p.b, p.b] = c
            e[p.a, p.b] = s * w * signs[p.b]
            e[p.b, p.a] = -s * w * signs[p.a]
        return f.frame @ e @ f.frame_inverse

    @staticmethod
    def frame_norm_squared(f: FrameBivector) -> float:
        return sum(p.w * p.w * p.s for p in f.planes)

    def frame_support_projector(self, f: FrameBivector) -> np.ndarray:
        axes = [x for p in f.planes for x in (p.a, p.b)]
        u = f.frame[:, axes]
        j = np.diag([self._reference.signs[a] for a in axes])
        return u @ j @ (u.T @ self.M)

    # ============================================================================================
    def enumeration_error(self, b) -> float:
        N = self.N
        c = b.coefficients_matrix
        rebuilt = np.zeros((N, N))
        duplicates = 0.0
        for i, j, value in b.enumerate_indexed():
            if i >= j or rebuilt[i, j] != 0.0:
                duplicates += 1
            rebuilt[i, j] = value
            rebuilt[j, i] = -value
        return fro(rebuilt - c) / norm(c) + duplicates

    def run_storage_and_factories_reference(self) -> None:
        N, rnd, sp = self.N, self._random, self._space
        stats, enumeration = DataStatistics(), DataStatistics()
        j1 = min(1, N - 1)
        for _ in range(self.heavy_trials):
            skew = chk.random_skew(rnd, N, 1.0)

            def fn():
                err = 0.0
                perturbed = np.array(skew)
                symmetric = chk.random_dense(rnd, N, N)
                perturbed += (symmetric + symmetric.T) * 1e-14
                b = sp.bivector_from_coefficients_matrix(perturbed)
                c = b.coefficients_matrix
                for j in range(N):
                    if c[j, j] != 0.0:
                        err += 1.0
                    for i in range(j):
                        if c[i, j] != -c[j, i]:
                            err += 1.0
                err += rel(c, 0.5 * (perturbed - perturbed.T))
                before = np.array(c, copy=True)
                perturbed[0, j1] += 1.0
                err += same_bits(b.coefficients_matrix, before)
                non_skew = np.array(skew)
                non_skew[0, j1] += 1e-3
                err += chk.expect_throws(ValueError, lambda: sp.bivector_from_coefficients_matrix(non_skew))
                err += chk.expect_throws(ValueError, lambda: sp.bivector_from_coefficients_matrix(chk.random_skew(rnd, N + 1, 1.0)))
                nan = np.array(skew)
                nan[0, j1] = math.nan
                nan[j1, 0] = math.nan
                err += chk.expect_throws(ValueError, lambda: sp.bivector_from_coefficients_matrix(nan))
                u = chk.random_vector(rnd, N)
                v = chk.random_vector(rnd, N)
                err += rel(sp.bivector_from_outer_product(u, v).coefficients_matrix, np.outer(u, v) - np.outer(v, u))
                err += chk.expect_throws(ValueError, lambda: sp.bivector_from_outer_product(chk.random_vector(rnd, N + 1), v))
                if N >= 2:
                    blade = sp.subspace(chk.random_dense(rnd, N, 2), 0.5 + rnd.next_double())
                    err += rel(sp.bivector_from_subspace(blade).coefficients_matrix, blade_matrix(blade))
                    err += chk.expect_throws(ValueError, lambda: sp.bivector_from_subspace(sp.subspace(chk.random_dense(rnd, N, 1))))
                err += rel_to(sp.bivector_from_subspace_sum(b.decompose_to_blades()).coefficients_matrix, c, norm(c))
                canonical = np.zeros((N, N))
                for s in b.get_canonical_subspaces():
                    canonical += blade_matrix(s)
                err += rel_to(canonical, c, norm(c))
                err += chk.expect_throws(ValueError, lambda: b.scale_in_place(math.nan))
                err += chk.expect_throws(ValueError, lambda: b.scale_in_place(math.inf))
                err += decision(fro(sp.zero_bivector().coefficients_matrix) == 0.0, True)
                return err

            stats.add(guard(fn))

            def enum_fn():
                tiny = sp.bivector_from_coefficients_matrix(skew * 1e-14)
                return self.enumeration_error(sp.bivector_from_coefficients_matrix(skew)) + self.enumeration_error(tiny)

            enumeration.add(guard(enum_fn))
        self._print("Storage (exact skew, copy), validation, OuterProduct / FromSubspace / SubspaceSum / canonical subspaces", stats)
        self._print("EnumerateIndexed lists every upper-triangle entry (‖C‖ = 1 and ‖C‖ = 1e-14; absolute Zero threshold)", enumeration)

    # --------------------------------------------------------------------------------------------
    def run_generator_reference(self) -> None:
        N, rnd, sp, M, MN = self.N, self._random, self._space, self.M, self.metric_norm
        stats = DataStatistics()
        conditioning = MN * max(1.0, float(np.linalg.norm(self._reference.metric_pseudo_inverse, 2)))
        for _ in range(self.trials):
            b = self.generator_scaled_bivector(1.0 + 4.0 * rnd.next_double())
            c = b.coefficients_matrix
            c_scale = norm(c) * MN
            v = chk.random_vector(rnd, N)
            expected_l = c @ M
            expected_lv = expected_l @ v
            v_scale = c_scale * l2(v)

            def fn():
                err = rel_to(b.get_isometry_generator_matrix(), expected_l, c_scale)
                err += l2(b.apply_matrix(v) - expected_lv) / v_scale
                # C# span and aliasing overloads → the array API on copies
                err += l2(b.apply_matrix(np.array(v)) - expected_lv) / v_scale
                err += l2(b.apply_matrix(list(v)) - expected_lv) / v_scale
                err += l2(b.right_contraction_with_vector(v) - expected_lv) / v_scale
                err += l2(b.left_contraction_with_vector(v) + expected_lv) / v_scale
                omega = b.get_2form_matrix()
                err += rel_to(omega, M @ c @ M, c_scale * MN)
                err += same_bits(omega, -omega.T)
                err += decision(sp.is_metric_skew_symmetric(expected_l), True)
                err += decision(sp.is_metric_skew_symmetric(expected_l + np.eye(N) * fro(expected_l)), False)
                if self._reference.is_non_degenerate:
                    err += rel_to(sp.bivector_coefficients_from_isometry_generator_matrix(expected_l), c, norm(c) * conditioning)
                    err += rel_to(sp.bivector_from_isometry_generator_matrix(expected_l).coefficients_matrix, c, norm(c) * conditioning)
                return err

            stats.add(guard(fn))
        self._print("Generator L = C·M_ref, ApplyMatrix (incl. aliasing), contractions, 2-form, generator ↔ coefficients", stats)

    # --------------------------------------------------------------------------------------------
    def run_inner_product_reference(self) -> None:
        N, rnd, sp = self.N, self._random, self._space
        stats, frame_stats, normalize = DataStatistics(), DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            a = self.generator_scaled_bivector(1.0)
            b = self.generator_scaled_bivector(1.0)
            la = self.generator(a)
            lb = self.generator(b)
            scale = norm(la) * norm(lb)
            diff = la - lb

            def fn():
                err = abs(a.norm_squared() + 0.5 * np.trace(la @ la)) / (norm(la) * norm(la))
                err += abs(a.inner_product(b) + 0.5 * np.trace(la @ lb)) / scale
                err += abs(a.inner_product(b) - b.inner_product(a)) / scale
                err += abs(a.magnitude() - math.sqrt(abs(0.5 * np.trace(la @ la)))) / norm(la)
                err += abs(a.metric_distance_to(b) - math.sqrt(abs(0.5 * np.trace(diff @ diff)))) / max(norm(la), norm(lb))
                coefficient_distance = fro(a.coefficients_matrix - b.coefficients_matrix) / math.sqrt(2.0)
                err += abs(a.euclidean_distance_to(b) - coefficient_distance) / norm(a.coefficients_matrix)
                err += abs(a.get_distance_to(b) - coefficient_distance) / norm(a.coefficients_matrix)
                killing = 0.0 if N <= 2 else (N - 2) * np.trace(la @ lb)
                err += abs(a.killing_form(b) - killing) / (max(1, N - 2) * scale)
                return err

            stats.add(guard(fn))
        for _ in range(self.heavy_trials):
            f = self.random_frame_bivector(rnd.next_in(1, max(1, N // 2) + 1), any_pair)
            if f is None:
                continue
            expected = self.frame_norm_squared(f)
            scale = sum(p.w * p.w for p in f.planes)
            frame_stats.add(guard(lambda: abs(f.bivector.norm_squared() - expected) / scale))

            def norm_fn():
                b = f.bivector
                if abs(expected) <= 1e-6 * scale:
                    copy = sp.bivector_from_coefficients_matrix(b.coefficients_matrix)
                    copy.normalize_in_place()
                    return same_bits(b.normalize().coefficients_matrix, b.coefficients_matrix) + same_bits(copy.coefficients_matrix, b.coefficients_matrix)
                n1 = b.normalize()
                n2 = sp.bivector_from_coefficients_matrix(b.coefficients_matrix)
                n2.normalize_in_place()
                return (abs(abs(n1.norm_squared()) - 1.0) + abs(abs(n2.norm_squared()) - 1.0)
                        + rel(n1.coefficients_matrix, b.coefficients_matrix / math.sqrt(abs(expected))))

            normalize.add(guard(norm_fn))
        self._print("NormSquared / InnerProduct / Magnitude / distances / KillingForm vs −½tr(L_A L_B) (relative)", stats)
        self._print("Frame bivectors: ⟨B, B⟩ = Σ w²·JₐJ_b (elliptic, hyperbolic, null planes)", frame_stats)
        self._print("Normalize / NormalizeInPlace (|⟨N,N⟩| = 1; null bivectors unchanged)", normalize)

    # --------------------------------------------------------------------------------------------
    def run_lie_algebra_reference(self) -> None:
        M = self.M
        bracket, adjoint = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            a = self.generator_scaled_bivector(1.0)
            b = self.generator_scaled_bivector(1.0)
            c = self.generator_scaled_bivector(1.0)
            la = self.generator(a)
            lb = self.generator(b)

            def fn():
                commutator = a.commutator(b)
                err = rel_to(self.generator(commutator), la @ lb - lb @ la, norm(la) * norm(lb))
                # C# buffer overload Commutator(b, result, temp) → a second call
                err += rel_to(a.commutator(b).coefficients_matrix, commutator.coefficients_matrix, norm(commutator.coefficients_matrix))
                jacobi = (a.commutator(b.commutator(c)).coefficients_matrix
                          + b.commutator(c.commutator(a)).coefficients_matrix
                          + c.commutator(a.commutator(b)).coefficients_matrix)
                err += fro(jacobi @ M) / (norm(la) * norm(lb) * norm(self.generator(c)))
                err += same_bits(a.adjoint_action(b).coefficients_matrix, commutator.coefficients_matrix)
                return err

            bracket.add(guard(fn))
        for _ in range(self.heavy_trials):
            a = self.generator_scaled_bivector(0.3)
            b = self.generator_scaled_bivector(1.0)

            def adj_fn():
                mapped = b.map_using(chk.reference_exp(self.generator(a))).coefficients_matrix
                series = np.array(b.coefficients_matrix)
                term = b
                factorial = 1.0
                for k in range(1, 26):
                    term = a.commutator(term)
                    factorial *= k
                    series = series + term.coefficients_matrix / factorial
                return rel_to(mapped, series, norm(series))

            adjoint.add(guard(adj_fn))
        self._print("Commutator = generator bracket L_A L_B − L_B L_A, buffer overload, Jacobi, AdjointAction", bracket)
        self._print("Group adjoint action: MapUsing(exp L_A)(B) = Σ ad_A^k(B)/k!", adjoint)

    # --------------------------------------------------------------------------------------------
    def run_bch_order_reference(self) -> None:
        sp = self._space
        trials = max(1, min(self.trials, 100))
        stats = DataStatistics()
        for _ in range(trials):
            cx, _ = chk.random_generator(self._reference, self._random, 1.0)
            cy, _ = chk.random_generator(self._reference, self._random, 1.0)

            def fn():
                def residual(eps):
                    x = sp.bivector_from_coefficients_matrix(cx * eps)
                    y = sp.bivector_from_coefficients_matrix(cy * eps)
                    z = x.bch_combinator(y)
                    product = chk.reference_exp(self.generator(x)) @ chk.reference_exp(self.generator(y))
                    return fro(chk.reference_exp(self.generator(z)) - product)

                a = sp.bivector_from_coefficients_matrix(cx * 0.1)
                doubled = sp.bivector_from_coefficients_matrix(a.coefficients_matrix * 2.0)
                commuting = rel_to(a.bch_combinator(doubled).coefficients_matrix, a.coefficients_matrix * 3.0, norm(a.coefficients_matrix) * 3.0)
                if sp.dimensions <= 2:
                    # B34: in 2-D all bivectors commute, so the residual at eps and
                    # eps/2 are both round-off; their ratio is meaningless noise
                    # (the review's 3.59). Report the commuting case only.
                    return commuting
                coarse = residual(0.04)
                fine = residual(0.02)
                order = math.log2(coarse / fine) if coarse > 0.0 and fine > 0.0 else 10.0
                return max(0.0, 4.5 - order) + commuting

            stats.add(guard(fn))
        self._print("BchCombinator convergence order ≥ 4.5 (ε = 0.04 → 0.02) and commuting case", stats)

    # --------------------------------------------------------------------------------------------
    def run_exponential_reference(self) -> None:
        N, rnd, sp, ref = self.N, self._random, self._space, self._reference
        random, frame, logarithm = DataStatistics(), DataStatistics(), DataStatistics()
        norms = (0.1, 1.0, 3.0, 10.0)
        for trial in range(self.heavy_trials):
            b = self.generator_scaled_bivector(norms[trial % len(norms)])
            l_mat = self.generator(b)
            expected = chk.reference_exp(l_mat)

            def fn():
                r = b.exp_as_matrix()
                err = rel(r, expected) + chk.isometry_error(ref, r)
                err += rel(b.exp().get_similarity_matrix(), r)
                return err

            random.add(guard(fn))
            elliptic = trial % 2 == 0
            filt = (lambda ja, jb: ja * jb > 0.0) if elliptic else any_pair
            f = self.random_frame_bivector(rnd.next_in(1, max(1, N // 2) + 1), filt, 15.0 if elliptic else 2.0)
            if f is not None:
                frame.add(guard(lambda: rel(f.bivector.exp_as_matrix(), self.frame_exponential(f))))
            if ref.is_non_degenerate:
                small = self.generator_scaled_bivector(0.1)
                small_l = self.generator(small)

                def log_fn():
                    err = rel_to(small.exp().get_logarithm_matrix(), small_l, norm(small_l))
                    err += rel_to(sp.bivector_from_rotor_matrix(small.exp_as_matrix()).coefficients_matrix,
                                  small.coefficients_matrix, norm(small.coefficients_matrix))
                    return err

                logarithm.add(guard(log_fn))
        self._print("ExpAsMatrix vs reference exp(C·M), ‖L‖ ∈ {0.1, 1, 3, 10}; Exp() similitude; isometry", random)
        self._print("ExpAsMatrix vs closed form of frame bivectors (angles ≤ 20 rad, rapidities ≤ 3, null planes)", frame)
        if ref.is_non_degenerate:
            self._print("GetLogarithmMatrix = L and BivectorFromRotorMatrix(exp B) = B (‖L‖ = 0.1)", logarithm)

    # --------------------------------------------------------------------------------------------
    def run_apply_exponential_reference(self) -> None:
        N, rnd = self.N, self._random
        stats, krylov = DataStatistics(), DataStatistics()
        times = (-0.7, 0.5, 1.0, 2.0)
        for trial in range(self.heavy_trials):
            target_norm = 0.3 if trial % 3 == 0 else (0.4 * N if trial % 3 == 1 else 3.0 * N)
            b = self.generator_scaled_bivector(min(target_norm, 12.0))
            l_mat = self.generator(b)
            v = chk.random_vector(rnd, N)

            def fn():
                err = 0.0
                for t in times:
                    e = chk.reference_exp(l_mat * t)
                    expected = e @ v
                    scale = max(1.0, fro(e)) * l2(v)
                    err += l2(b.apply_exponential(t, v) - expected) / scale
                    aliased = np.array(v)
                    err += l2(b.apply_exponential(t, aliased) - expected) / scale
                err += l2(b.apply_exponential(0.0, v) - v) / l2(v)
                taylor = b.apply_exponential_via_taylor(v)
                exp1 = chk.reference_exp(l_mat)
                err += l2(taylor - exp1 @ v) / (max(1.0, fro(exp1)) * l2(v))
                return err

            stats.add(guard(fn))

            def kry_fn():
                t = times[trial % len(times)]
                e = chk.reference_exp(l_mat * t)
                result = b.apply_exponential_via_krylov(v, t, N)
                err = l2(result - e @ v) / (max(1.0, fro(e)) * l2(v))
                err += l2(b.apply_exponential_via_krylov(np.zeros(N), t, N))
                return err

            krylov.add(guard(kry_fn))
        self._print("ApplyExponential (Taylor and Padé branches, t < 0, aliasing, t = 0) vs reference exp(tL)·v", stats)
        self._print("ApplyExponentialViaKrylov (m = n) vs reference exp(tL)·v", krylov)

    # --------------------------------------------------------------------------------------------
    def run_slerp_reference(self) -> None:
        stats = DataStatistics()
        fractions = ((1, 4), (1, 3), (1, 2), (2, 3), (3, 4))
        nrm = 0.3 if self._reference.is_non_degenerate else 0.02
        for _ in range(self.heavy_trials):
            a = self.generator_scaled_bivector(nrm)
            b = self.generator_scaled_bivector(nrm)

            def fn():
                la = self.generator(a)
                r0_inverse = chk.reference_exp(-la)
                relative = r0_inverse @ chk.reference_exp(self.generator(b))
                err = 0.0
                for p, q in fractions:
                    rt = chk.reference_exp(self.generator(a.slerp(b, p / q)))
                    step = r0_inverse @ rt
                    err += rel(power(step, q), power(relative, p))
                err += same_bits(a.slerp(b, 0.0).coefficients_matrix, a.coefficients_matrix)
                err += same_bits(a.slerp(b, -0.5).coefficients_matrix, a.coefficients_matrix)
                err += same_bits(a.slerp(b, 1.0).coefficients_matrix, b.coefficients_matrix)
                err += same_bits(a.slerp(b, 1.5).coefficients_matrix, b.coefficients_matrix)
                err += chk.expect_throws(ValueError, lambda: a.slerp(b, math.nan))
                return err

            stats.add(guard(fn))
        self._print("Slerp: (R₀⁻¹R_t)^q = (R₀⁻¹R₁)^p for t = p/q; exact endpoints; NaN throws", stats)

    # --------------------------------------------------------------------------------------------
    def run_cayley_reference(self) -> None:
        N, rnd = self.N, self._random
        stats = DataStatistics()
        identity = np.eye(N)
        for _ in range(self.trials):
            b = self.generator_scaled_bivector(0.1 + 1.9 * rnd.next_double())
            l_mat = self.generator(b)

            def fn():
                r = b.get_cayley_transform_rotor()
                return rel((identity + l_mat) @ r, identity - l_mat) + chk.isometry_error(self._reference, r)

            stats.add(guard(fn))
        self._print("Cayley rotor: (I + L)·R = I − L and isometry", stats)

    # --------------------------------------------------------------------------------------------
    def run_pfaffian_determinant_reference(self) -> None:
        N, rnd, sp = self.N, self._random, self._space
        stats = DataStatistics()
        for trial in range(self.heavy_trials):
            full = N % 2 == 0 and trial % 3 != 0
            plane_count = N // 2 if full else rnd.next_in(1, max(1, (N - 1) // 2) + 1)
            f = self.random_frame_bivector(plane_count, non_null_pair, 1.0, True) or self.random_frame_bivector(plane_count, any_pair)
            if f is None:
                continue

            def fn():
                pf = f.bivector.pfaffian()
                det = f.bivector.determinant()
                covers = 2 * len(f.planes) == N
                if not covers:
                    return ((0.0 if pf[0] == 0 else abs(det_value(pf)) / norm(f.coefficients) ** (0.5 * N))
                            + abs(det_value(det)) / norm(f.coefficients) ** N)
                permutation = [x for p in f.planes for x in (p.a, p.b)]
                expected_pf = RS.determinant(f.frame) * permutation_sign(permutation)
                for p in f.planes:
                    expected_pf *= p.w
                err = abs(det_value(pf) - expected_pf) / abs(expected_pf)
                err += abs(det_value(det) - expected_pf * expected_pf) / (expected_pf * expected_pf)
                random = sp.bivector_from_coefficients_matrix(chk.random_skew(rnd, N, 1.0))
                random_pf = det_value(random.pfaffian())
                random_det = det_value(random.determinant())
                err += abs(random_pf * random_pf - random_det) / max(abs(random_det), _EPS)
                return err

            stats.add(guard(fn))
        self._print("Pfaffian (sign and value) and Determinant() of frame bivectors; Pf² = det", stats)

    # --------------------------------------------------------------------------------------------
    def plane_matrix(self, p: FramePlane, weight_factor: float) -> np.ndarray:
        d = np.zeros((self.N, self.N))
        d[p.a, p.b] = p.w * weight_factor
        d[p.b, p.a] = -p.w * weight_factor
        return d

    def run_simple_blade_reference(self) -> None:
        N, sp = self.N, self._space
        stats = DataStatistics()
        for trial in range(self.heavy_trials):
            plane_count = 2 if N >= 4 and trial % 2 == 0 else 1
            f = self.random_frame_bivector(plane_count, any_pair)
            if f is None:
                continue

            def fn():
                err = decision(f.bivector.is_simple_blade(), plane_count == 1)
                s = [p.w * p.w * p.s for p in f.planes]
                expected = 0.0
                for k in range(len(s)):
                    for m in range(k + 1, len(s)):
                        expected += 4.0 * s[k] * s[m]
                scale = sum(p.w * p.w for p in f.planes) ** 2
                err += abs(f.bivector.quad_blade_norm_squared() - expected) / scale
                if plane_count == 2:
                    unbalanced = (f.frame @ self.plane_matrix(f.planes[0], 1.0) @ f.frame.T
                                  + f.frame @ self.plane_matrix(f.planes[1], 1e-3) @ f.frame.T)
                    err += decision(sp.bivector_from_coefficients_matrix(unbalanced).is_simple_blade(), False)
                return err

            stats.add(guard(fn))
        self._print("IsSimpleBlade decisions (1 plane / 2 planes, ratio 1e-3) and QuadBladeNormSquared = 4Σ s_k s_l", stats)

    # --------------------------------------------------------------------------------------------
    @staticmethod
    def reconstruction_error(blades, c) -> float:
        n = c.shape[0]
        total = np.zeros((n, n))
        err = 0.0
        for blade in blades:
            if blade.subspace_dimensions != 2:
                err += 1.0
                continue
            total += blade_matrix(blade)
        return err + fro(total - c) / norm(c)

    def commuting_decomposition_error(self, bivector, blades) -> float:
        c = bivector.coefficients_matrix
        l_mat = self.generator(bivector)
        l_norm = norm(l_mat)
        err = self.reconstruction_error(blades, c)
        if len(blades) > self.N // 2:
            err += 1.0
        generators = []
        for blade in blades:
            if blade.subspace_dimensions != 2:
                continue
            q = blade.basis_matrix
            lq = l_mat @ q
            err += fro(lq - q @ (q.T @ lq)) / l_norm
            generators.append(blade_matrix(blade) @ self.M)
        scale = l_norm * l_norm
        for i in range(len(generators)):
            for j in range(i + 1, len(generators)):
                gi, gj = generators[i], generators[j]
                err += fro(gi @ gj - gj @ gi) / scale
                err += abs(np.trace(gi @ gj)) / scale
        return err

    def screw_bivector(self):
        rnd, ref = self._random, self._reference
        keys = [(rnd.next(), a) for a in ref.positive_axes]
        positive = [a for _, a in sorted(keys, key=lambda t: t[0])]
        negative = ref.negative_axes
        if len(positive) < 4 or len(negative) < 1:
            return None
        r, _ = self.random_isometry()
        frame = r @ ref.frame
        fa, fb, fp, fc = (frame[:, positive[i]] for i in range(4))
        fq = frame[:, negative[rnd.next(len(negative))]]
        u = fp + fq
        w1 = self.random_sign() * (0.5 + rnd.next_double())
        w2 = self.random_sign() * (0.5 + rnd.next_double())
        c = (np.outer(fa, fb) - np.outer(fb, fa)) * w1 + (np.outer(u, fc) - np.outer(fc, u)) * w2
        return self._space.bivector_from_coefficients_matrix(c)

    def run_decomposition_reference(self) -> None:
        N, rnd = self.N, self._random
        random, commuting, screw = DataStatistics(), DataStatistics(), DataStatistics()
        for _ in range(self.heavy_trials):
            b = self.generator_scaled_bivector(1.0)

            def fn():
                c = b.coefficients_matrix
                return (self.reconstruction_error(b.decompose_to_blades(), c)
                        + self.reconstruction_error(b.get_invariant_subspaces(), c)
                        + self.reconstruction_error(b.get_commuting_subspaces(), c))

            random.add(guard(fn))
            f = self.random_frame_bivector(rnd.next_in(1, max(1, N // 2) + 1), any_pair)
            if f is not None:
                commuting.add(guard(lambda: self.commuting_decomposition_error(f.bivector, list(f.bivector.decompose_to_blades()))
                                    + self.commuting_decomposition_error(f.bivector, list(f.bivector.get_invariant_subspaces()))
                                    + self.commuting_decomposition_error(f.bivector, list(f.bivector.get_commuting_subspaces()))))
            sb = self.screw_bivector()
            if sb is not None:
                screw.add(guard(lambda: self.commuting_decomposition_error(sb, list(sb.decompose_to_blades()))))
        self._print("Decompositions of random bivectors reconstruct C (all metrics)", random)
        self._print("Commuting frame bivectors: reconstruction + L-invariance + commutation + M-orthogonality", commuting)
        if len(screw) > 0:
            self._print("Screw bivector (rotation + commuting null plane, nilpotent L-block): commuting decomposition", screw)

    # --------------------------------------------------------------------------------------------
    def run_projection_and_support_reference(self) -> None:
        N, rnd = self.N, self._random
        projection, support = DataStatistics(), DataStatistics()
        count = 0
        for _ in range(self.heavy_trials):
            f = self.random_frame_bivector(rnd.next_in(1, max(1, N // 2) + 1), non_null_pair)
            if f is None:
                continue
            count += 1
            p = self.frame_support_projector(f)
            p_scale = max(1.0, fro(p))
            v = chk.random_vector(rnd, N)
            b = f.bivector

            def proj_fn():
                projected = b.project_vector(v)
                err = l2(projected - p @ v) / (p_scale * l2(v))
                err += l2(b.project_vector(projected) - projected) / (p_scale * l2(v))
                err += l2(b.rejection_of_vector(v) - (v - projected)) / l2(v)
                return err

            projection.add(guard(proj_fn))

            def sup_fn():
                z = chk.random_vector(rnd, N)
                y = b.apply_matrix(b.apply_matrix(z))
                x = b.solve_support(y)
                err = l2(b.apply_matrix(x) - y) / max(l2(y), _EPS)
                err += l2(p @ x - x) / (p_scale * max(l2(x), _EPS))
                return err

            support.add(guard(sup_fn))
        if count == 0:
            return
        self._print("ProjectVector = M-orthogonal support projector U·J·UᵀM (simple and general paths), idempotent", projection)
        self._print("SolveSupport(L²z): L·x = y and x ∈ range(L)", support)

    # --------------------------------------------------------------------------------------------
    def run_map_reference(self) -> None:
        N, rnd, sp, M, ref = self.N, self._random, self._space, self.M, self._reference
        stats, reflections = DataStatistics(), DataStatistics()
        identity = np.eye(N)
        for _ in range(self.heavy_trials):
            b = self.generator_scaled_bivector(1.0)
            c = b.coefficients_matrix
            c_norm = norm(c)

            def fn():
                s = identity + chk.random_dense(rnd, N, N) * 0.3
                s_norm = max(1.0, fro(s))
                err = rel_to(b.map_using(s).coefficients_matrix, s @ c @ s.T, s_norm * s_norm * c_norm)
                r, r_inverse = self.random_isometry()
                mapped = b.map_using(r)
                expected_l = r @ self.generator(b) @ r_inverse
                err += rel_to(self.generator(mapped), expected_l, max(1.0, fro(r) ** 2) * norm(self.generator(b)))
                if not ref.is_non_degenerate:
                    return err
                similitude = sp.random_similitude(rnd.generator, rnd.next_in(1, N + 1))
                via_similitude = b.map_using(similitude)
                err += same_bits(via_similitude.coefficients_matrix, b.map_using(similitude.get_similarity_matrix()).coefficients_matrix)
                # C# buffer overload MapUsing(similitude, result, temp) → a second call
                err += same_bits(b.map_using(similitude).coefficients_matrix, via_similitude.coefficients_matrix)
                return err

            stats.add(guard(fn))
            if ref.rank == 0:
                continue

            def refl_fn():
                normal = chk.random_non_null_normal(ref, rnd, 0.3)
                h = chk.reference_reflection(ref, normal)
                h_norm = max(1.0, fro(h))
                err = rel_to(b.reflect_in_hyperplane(normal).coefficients_matrix, h @ c @ h.T, h_norm * h_norm * c_norm)
                if N >= 2:
                    k = rnd.next_in(1, N)
                    subspace = sp.subspace(chk.random_dense(rnd, N, k))
                    q = subspace.basis_matrix
                    gram = q.T @ M @ q
                    if RS.condition_number(gram) <= 1e4:
                        reflector = 2.0 * (q @ np.linalg.inv(gram) @ (q.T @ M)) - identity
                        r_norm = max(1.0, fro(reflector))
                        err += rel_to(b.reflect_in_subspace(subspace).coefficients_matrix, reflector @ c @ reflector.T, r_norm * r_norm * c_norm)
                err += same_bits(b.reflect_in_subspace(sp.scalar(1.0)).coefficients_matrix, c)
                err += same_bits(b.reflect_in_subspace(sp.pseudoscalar()).coefficients_matrix, c)
                return err

            reflections.add(guard(refl_fn))
        self._print("MapUsing = S·C·Sᵀ (any S), isometry ⇒ S·L·S⁻¹, similitude/buffer overloads, aliasing throws", stats)
        if ref.rank > 0:
            self._print("ReflectInHyperplane = H·C·Hᵀ and ReflectInSubspace = (2P − I)·C·(2P − I)ᵀ", reflections)

    # --------------------------------------------------------------------------------------------
    @staticmethod
    def touch(b, v) -> None:
        b.get_isometry_generator_matrix()
        b.norm_squared()
        b.project_vector(v)
        b.solve_support(v)
        b.exp_as_matrix()
        list(b.decompose_to_blades())

    @staticmethod
    def fingerprint(b, v) -> list[float]:
        values: list[float] = []
        values.extend(np.asarray(b.get_isometry_generator_matrix()).ravel(order="F").tolist())
        values.append(b.norm_squared())
        values.extend(np.ravel(b.project_vector(v)).tolist())
        values.extend(np.ravel(b.solve_support(v)).tolist())
        values.extend(np.asarray(b.exp_as_matrix()).ravel(order="F").tolist())
        values.extend(np.ravel(b.apply_matrix(v)).tolist())
        for blade in b.decompose_to_blades():
            values.append(blade.weight)
            values.extend(np.asarray(blade.basis_matrix).ravel(order="F").tolist())
        return values

    def run_in_place_cache_invalidation(self) -> None:
        N, rnd, sp = self.N, self._random, self._space
        if N < 4:
            return
        stats = DataStatistics()
        for _ in range(self.heavy_trials):
            u = chk.random_vector(rnd, N)
            w = chk.random_vector(rnd, N)
            other = self.generator_scaled_bivector(1.0)
            v = chk.random_vector(rnd, N)

            def op_scale(x):
                x.add_in_place(other)
                x.scale_in_place(-1.75)

            def op_normalize(x):
                x.add_in_place(other)
                x.normalize_in_place()

            operations = (lambda x: x.add_in_place(other), lambda x: x.subtract_in_place(other), op_scale, op_normalize)

            def fn():
                err = 0.0
                for operation in operations:
                    b = sp.bivector_from_outer_product(u, w)
                    self.touch(b, v)
                    operation(b)
                    fresh = sp.bivector_from_coefficients_matrix(np.array(b.coefficients_matrix, copy=True))
                    fb, ff = self.fingerprint(b, v), self.fingerprint(fresh, v)
                    err += sum(0.0 if x == y else 1.0 for x, y in zip(fb, ff))
                return err

            stats.add(guard(fn))
        self._print("Cache invalidation after Add/Subtract/Scale/NormalizeInPlace (differing results vs fresh bivector)", stats)
