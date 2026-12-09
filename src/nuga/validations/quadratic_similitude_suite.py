"""Port of ``Validations/Similitudes/QuadraticSimilitudeAccuracyEvaluator.cs``.

The generic similitude reference suite run by every ``*SimilitudeAccuracyEvaluator`` wrapper. The
reference matrix of a similitude is ``s·Π H(nᵢ)`` with ``H(n) = I − 2·n·nᵀM/⟨n,n⟩`` built from the
reference metric. The C# double-double (``Float128``) reference of ``MapVector`` is replaced here by
exact rational arithmetic (:class:`fractions.Fraction`), which is at least as accurate.
C# ``DivideByZeroException`` maps to ``ZeroDivisionError``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable

import numpy as np

from . import quadratic_checks as chk
from . import reference_subspace as RS
from .quadratic_subspace_suite import decision, guard
from .random import CsRandom
from .reference_metric import ReferenceMetricContext
from .statistics import DataStatistics

MACHINE_EPSILON = 2.220446049250313e-16
_EPS = 5e-324


def fro(a) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)))


def l2(v) -> float:
    return float(np.linalg.norm(np.ravel(np.asarray(v, dtype=np.float64))))


def spectral(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    return 0.0 if a.size == 0 else float(np.linalg.norm(a, 2))


def rel_to(actual, expected, scale: float) -> float:
    return fro(np.asarray(actual) - np.asarray(expected)) / max(scale, _EPS)


def same_bits(a, b) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    return 0.0 if a.shape == b.shape and np.array_equal(a.ravel(order="F"), b.ravel(order="F")) else 1.0


class QuadraticSimilitudeSuite:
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
        if self._reference.rank == 0:
            return
        for f in (self.run_construction_contracts, self.run_matrix_reference, self.run_compensated_kernel_accuracy,
                  self.run_group_operations_reference, self.run_outermorphism_reference,
                  self.run_reflection_hyperplanes_reference, self.run_orientation_and_logarithm_reference,
                  self.run_eigen_reference):
            f()

    # helpers ------------------------------------------------------------------------------------
    def random_normal(self) -> np.ndarray:
        return chk.random_non_null_normal(self._reference, self._random, 0.25)

    def random_similitude(self, count: int | None = None, scale: float | None = None):
        k = self._random.next_in(0, self.N + 1) if count is None else count
        s = 1.0 + 0.5 * self._random.next_double() if scale is None else scale
        normals = np.zeros((self.N, k))
        for c in range(k):
            normals[:, c] = self.random_normal()
        return self._space.similitude(normals, s)

    def reflection(self, n) -> np.ndarray:
        return chk.reference_reflection(self._reference, n)

    def reference_matrix(self, sim) -> np.ndarray:
        result = np.eye(self.N)
        for i in range(sim.count):
            result = result @ self.reflection(sim.get_reflection_vector(i))
        return result * sim.scaling_factor

    def reference_inverse(self, sim) -> np.ndarray:
        result = np.eye(self.N)
        for i in range(sim.count - 1, -1, -1):
            result = result @ self.reflection(sim.get_reflection_vector(i))
        return result / sim.scaling_factor

    def isometry_chain_norm(self, sim) -> float:
        chain = 1.0
        for i in range(sim.count):
            chain *= spectral(self.reflection(sim.get_reflection_vector(i)))
        return chain

    def chain_norm(self, sim) -> float:
        return max(abs(sim.scaling_factor) * self.isometry_chain_norm(sim), _EPS)

    def reference_negative_count(self, sim) -> int:
        count = 0
        for i in range(sim.count):
            n = sim.get_reflection_vector(i)
            if float(n @ (self.M @ n)) < 0.0:
                count += 1
        return count

    def null_subspace_or_default(self):
        ref = self._reference
        u = None
        if ref.radical_axes:
            u = ref.axis(ref.radical_axes[0])
        elif ref.positive_axes and ref.negative_axes:
            u = ref.axis(ref.positive_axes[0]) + ref.axis(ref.negative_axes[0])
        return None if u is None else self._space.subspace(u.reshape(-1, 1))

    # ============================================================================================
    def run_construction_contracts(self) -> None:
        N, sp, ref = self.N, self._space, self._reference
        contracts, scaled, extreme = DataStatistics(), DataStatistics(), DataStatistics()
        err = 0.0
        nan = self.random_normal().reshape(-1, 1)
        nan[0, 0] = math.nan
        err += chk.expect_throws(RuntimeError, lambda: sp.similitude(nan))
        inf = self.random_normal().reshape(-1, 1)
        inf[0, 0] = math.inf
        err += chk.expect_throws(RuntimeError, lambda: sp.similitude(inf))
        err += chk.expect_throws(RuntimeError, lambda: sp.similitude(np.zeros((N, 1))))
        err += chk.expect_throws(ValueError, lambda: sp.similitude(chk.random_dense(self._random, N + 1, 1)))
        err += chk.expect_throws(ValueError, lambda: sp.similitude(self.random_normal().reshape(-1, 1), math.nan))
        for r in ref.radical_axes:
            err += chk.expect_throws(RuntimeError, lambda: sp.similitude(ref.axis(r).reshape(-1, 1)))
        if ref.positive_axes and ref.negative_axes:
            light_like = ref.axis(ref.positive_axes[0]) + ref.axis(ref.negative_axes[0])
            err += chk.expect_throws(RuntimeError, lambda: sp.similitude(light_like.reshape(-1, 1)))
        contracts.add(err)
        for _ in range(self.heavy_trials):
            n = self.random_normal()
            reference = self.reflection(n)
            scale = max(1.0, fro(reference))

            def scaled_error(c):
                return guard(lambda: rel_to(sp.similitude((n * c).reshape(-1, 1)).get_similarity_matrix(), reference, scale))

            scaled.add(scaled_error(1e-150) + scaled_error(1e150))
            extreme.add(scaled_error(1e-170) + scaled_error(1e170))
        self._print("Similitude constructor contracts (NaN/∞/zero/null normals, wrong size, non-finite scale)", contracts)
        self._print("Reflection invariant under normal scaling c = 10^±150", scaled)
        self._print("Reflection invariant under normal scaling c = 10^±170 (⟨n,n⟩ under/overflows)", extreme)

    # --------------------------------------------------------------------------------------------
    def run_matrix_reference(self) -> None:
        N, rnd, sp, M, MN = self.N, self._random, self._space, self.M, self.metric_norm
        reference, bits = DataStatistics(), DataStatistics()
        for _ in range(self.trials):
            sim = self.random_similitude()
            chain = self.chain_norm(sim)

            def fn():
                s = sim.get_similarity_matrix()
                err = rel_to(s, self.reference_matrix(sim), chain * math.sqrt(N))
                err += rel_to(s.T @ M @ s, M * (sim.scaling_factor * sim.scaling_factor), chain * chain * MN * N)
                expected_det = sim.scaling_factor ** N * (1.0 if sim.count % 2 == 0 else -1.0)
                conditioning = max(1.0, RS.condition_number(s)) * max(1.0, chain / max(spectral(s), _EPS))
                err += abs(RS.determinant(s) - expected_det) / (abs(expected_det) * conditioning)
                return err

            reference.add(guard(fn))
        for _ in range(self.heavy_trials):
            sim = self.random_similitude()

            def bits_fn():
                s = sim.get_similarity_matrix()
                err = 0.0
                for j in range(N):
                    e = np.zeros(N)
                    e[j] = 1.0
                    err += same_bits(s[:, j], sim.map_vector(e))
                isometry = np.array(sim.get_isometry_matrix())
                if sim.scaling_factor != 1.0:
                    isometry = isometry * sim.scaling_factor
                err += same_bits(s, isometry)
                x = chk.random_dense(rnd, N, 3)
                mapped = sim.map_column_vectors(x)
                for j in range(3):
                    err += same_bits(mapped[:, j], sim.map_vector(x[:, j]))
                v = chk.random_vector(rnd, N)
                aliased = np.array(v)
                err += same_bits(sim.map_vector(aliased), sim.map_vector(v))
                scale = 0.5 + rnd.next_double()
                err += same_bits(sp.identity_similitude(scale).get_similarity_matrix(), np.eye(N) * scale)
                return err

            bits.add(guard(bits_fn))
        self._print("GetSimilarityMatrix vs s·ΠH(nᵢ)_ref, SᵀMS = s²M, det = sⁿ(−1)^k (relative to χ, κ)", reference)
        self._print("Documented bit identities (columns = MapVector(e_j), s·R, MapColumnVectors, aliasing, identity)", bits)

    # --------------------------------------------------------------------------------------------
    def reflection_sensitivity(self, sim) -> float:
        total = 0.0
        for i in range(sim.count):
            n = sim.get_reflection_vector(i)
            norm_sq = abs(float(n @ (self.M @ n)))
            total += self.metric_norm * float(n @ n) / max(norm_sq, _EPS)
        return max(1.0, total)

    def exact_map(self, sim, v) -> np.ndarray:
        """``MapVector`` in exact rational arithmetic (stand-in for the C# double-double reference)."""
        N = self.N
        m = [[Fraction(float(self.M[i, j])) for j in range(N)] for i in range(N)]
        x = [Fraction(float(d)) for d in v]
        for r in range(sim.count - 1, -1, -1):
            n = [Fraction(float(d)) for d in sim.get_reflection_vector(r)]
            mn = [sum((m[i][j] * n[j] for j in range(N)), Fraction(0)) for i in range(N)]
            norm_sq = sum((n[i] * mn[i] for i in range(N)), Fraction(0))
            dot = sum((x[i] * mn[i] for i in range(N)), Fraction(0))
            tau = -2 * dot / norm_sq
            x = [x[i] + tau * n[i] for i in range(N)]
        scale = Fraction(float(sim.scaling_factor))
        return np.array([float(e * scale) for e in x])

    def run_compensated_kernel_accuracy(self) -> None:
        N, rnd = self.N, self._random
        stats = DataStatistics()
        for _ in range(self.heavy_trials):
            sim = self.random_similitude(rnd.next_in(1, N + 1))
            v = chk.random_wide_range_array(rnd, N)

            def fn():
                expected = self.exact_map(sim, v)
                actual = sim.map_vector(v)
                expected_norm = l2(expected)
                if not expected_norm > 0.0:
                    return 0.0
                relative = l2(actual - expected) / expected_norm
                budget = (32.0 * (sim.count + 1) * N * MACHINE_EPSILON
                          * max(1.0, self.chain_norm(sim) * l2(v) / expected_norm)
                          * self.reflection_sensitivity(sim))
                return max(0.0, relative / budget - 1.0)

            stats.add(guard(fn))
        self._print("MapVector vs double-double reference (excess over the compensated-kernel error budget)", stats)

    # --------------------------------------------------------------------------------------------
    def run_group_operations_reference(self) -> None:
        N, rnd, sp, M = self.N, self._random, self._space, self.M
        stats, subspaces, normalization = DataStatistics(), DataStatistics(), DataStatistics()
        identity = np.eye(N)
        for _ in range(self.trials):
            a = self.random_similitude()
            b = self.random_similitude()

            def fn():
                sa = self.reference_matrix(a)
                sb = self.reference_matrix(b)
                chain_a = self.chain_norm(a)
                chain_b = self.chain_norm(b)
                inverse_chain = self.isometry_chain_norm(a) / abs(a.scaling_factor)
                err = rel_to(a.compose(b).get_similarity_matrix(), sa @ sb, chain_a * chain_b * N)
                err += rel_to(a.get_inverse().get_similarity_matrix(), self.reference_inverse(a), inverse_chain * N)
                err += rel_to(a.compose(a.get_inverse()).get_similarity_matrix(), identity, chain_a * inverse_chain * N)
                inverse_product_chain = self.isometry_chain_norm(a) * self.isometry_chain_norm(b) / abs(a.scaling_factor * b.scaling_factor)
                err += rel_to(a.compose(b).get_inverse().get_similarity_matrix(),
                              b.get_inverse().compose(a.get_inverse()).get_similarity_matrix(), inverse_product_chain * N)
                conjugated = a.map_similitude(b).get_similarity_matrix()
                err += rel_to(conjugated, sa @ sb @ self.reference_inverse(a),
                              chain_a * chain_b * inverse_chain * N * max(1.0, self.isometry_chain_norm(a)))
                m = self.random_normal()
                h = self.reflection(m)
                h_norm = spectral(h)
                err += rel_to(a.reflect_in_hyperplane(m).get_similarity_matrix(), h @ sa @ h,
                              chain_a * h_norm ** (2 * max(1, a.count)) * N)
                new_scale = 0.5 + rnd.next_double()
                rescaled = a.with_scaling_factor(new_scale)
                err += same_bits(rescaled.get_reflection_vectors_matrix(), a.get_reflection_vectors_matrix())
                err += rel_to(rescaled.get_similarity_matrix(), sa * (new_scale / a.scaling_factor), chain_a * new_scale / a.scaling_factor * N)
                zero = a.with_scaling_factor(0.0)
                err += chk.expect_throws(ZeroDivisionError, lambda: zero.get_inverse())
                err += chk.expect_throws(ZeroDivisionError, lambda: zero.map_similitude(b))
                return err

            stats.add(guard(fn))
        for _ in range(self.heavy_trials):
            sim = self.random_similitude()

            def sub_fn():
                err = 0.0
                if N >= 2:
                    k = rnd.next_in(1, N)
                    subspace = sp.subspace(chk.random_dense(rnd, N, k))
                    q = subspace.basis_matrix
                    gram = q.T @ M @ q
                    if RS.condition_number(gram) <= 1e4:
                        reflector = 2.0 * (q @ np.linalg.inv(gram) @ (q.T @ M)) - identity
                        r_norm = spectral(reflector)
                        err += rel_to(sim.reflect_in_subspace(subspace).get_similarity_matrix(),
                                      reflector @ self.reference_matrix(sim) @ reflector,
                                      self.chain_norm(sim) * r_norm ** (2 * max(1, sim.count)) * N)
                err += same_bits(sim.reflect_in_subspace(sp.scalar(1.0)).get_reflection_vectors_matrix(), sim.get_reflection_vectors_matrix())
                err += same_bits(sim.reflect_in_subspace(sp.pseudoscalar()).get_reflection_vectors_matrix(), sim.get_reflection_vectors_matrix())
                null_subspace = self.null_subspace_or_default()
                if null_subspace is not None and N >= 2:
                    err += chk.expect_throws(RuntimeError, lambda: sim.reflect_in_subspace(null_subspace))
                return err

            subspaces.add(guard(sub_fn))

            def norm_fn():
                normalized = sim.normalize_reflections()
                err = abs(normalized.scaling_factor - sim.scaling_factor)
                for i in range(sim.count):
                    n = normalized.get_reflection_vector(i)
                    original = sim.get_reflection_vector(i)
                    err += abs(abs(float(n @ (M @ n))) - 1.0)
                    err += l2(n - original * (float(n @ original) / float(original @ original))) / l2(n)
                err += rel_to(normalized.get_similarity_matrix(), sim.get_similarity_matrix(), self.chain_norm(sim) * N)
                return err

            normalization.add(guard(norm_fn))
        self._print("Compose / GetInverse / MapSimilitude / ReflectInHyperplane / WithScalingFactor vs reference matrices", stats)
        self._print("ReflectInSubspace = R_A·S·R_A (all metrics), k = 0 / n unchanged, null subspace throws", subspaces)
        self._print("NormalizeReflections (|⟨n,n⟩| = 1, parallel normals, same map)", normalization)

    # --------------------------------------------------------------------------------------------
    def run_outermorphism_reference(self) -> None:
        N, rnd, sp = self.N, self._random, self._space
        blades, bivectors = DataStatistics(), DataStatistics()
        for _ in range(self.heavy_trials):
            sim = self.random_similitude()
            k = rnd.next_in(0, N + 1)
            subspace = sp.scalar(0.5 + rnd.next_double()) if k == 0 else sp.subspace(chk.random_dense(rnd, N, k), 0.5 + rnd.next_double())

            def blade_fn():
                s = self.reference_matrix(sim)
                expected = (RS.ReferenceBlade(0, np.array([subspace.weight])) if k == 0
                            else RS.blade(s @ subspace.basis_matrix, subspace.weight))
                scale = abs(subspace.weight) * self.chain_norm(sim) ** k
                err = RS.error(RS.blade(sim.map_subspace(subspace)), expected, scale)
                if k >= 1:
                    zero = sim.with_scaling_factor(0.0).map_subspace(subspace)
                    err += 0.0 if zero.subspace_dimensions == 0 and zero.weight == 0.0 else 1.0
                return err

            blades.add(guard(blade_fn))
            bivector = sp.bivector_from_coefficients_matrix(chk.random_skew(rnd, N, 1.0))

            def biv_fn():
                s = self.reference_matrix(sim)
                c = bivector.coefficients_matrix
                scale = self.chain_norm(sim) ** 2 * fro(c)
                mapped = sim.map_bivector(bivector).coefficients_matrix
                err = rel_to(mapped, s @ c @ s.T, scale)
                err += same_bits(mapped, -mapped.T)
                err += rel_to(mapped, bivector.map_using(sim).coefficients_matrix, scale)
                return err

            bivectors.add(guard(biv_fn))
        self._print("MapSubspace = outermorphism of S_ref (Plücker, all grades; s = 0 → zero blade)", blades)
        self._print("MapBivector = S·C·Sᵀ, exactly skew, = Bivector.MapUsing(similitude)", bivectors)

    # --------------------------------------------------------------------------------------------
    def run_reflection_hyperplanes_reference(self) -> None:
        N, rnd, sp, M = self.N, self._random, self._space, self.M
        stats = DataStatistics()
        for _ in range(self.heavy_trials):
            sim = self.random_similitude(rnd.next_in(1, min(N, 4) + 1))

            def fn():
                planes = sim.get_reflection_hyperplanes()
                err = float(abs(len(planes) - sim.count))
                for i in range(min(len(planes), sim.count)):
                    plane = planes[i]
                    n = sim.get_reflection_vector(i)
                    mn = M @ n
                    basis = plane.basis_matrix
                    err += abs(plane.subspace_dimensions - (N - 1))
                    err += l2(mn @ basis) / l2(mn)
                    reflection = sp.similitude(n.reshape(-1, 1))
                    err += fro(reflection.map_column_vectors(basis) - basis) / (spectral(self.reflection(n)) * math.sqrt(N))
                    err += l2(reflection.map_vector(n) + n) / l2(n)
                    single = sim.get_reflection_hyperplane(i)
                    err += same_bits(single.basis_matrix, basis) + (0.0 if single.weight == plane.weight else 1.0)
                return err

            stats.add(guard(fn))
        self._print("Reflection hyperplanes: M-orthogonal to n, fixed pointwise by H(n), H(n)·n = −n", stats)

    # --------------------------------------------------------------------------------------------
    def run_orientation_and_logarithm_reference(self) -> None:
        N, rnd, sp, ref = self.N, self._random, self._space, self._reference
        decisions, known, contract = DataStatistics(), DataStatistics(), DataStatistics()
        for trial in range(self.trials):
            count = rnd.next_in(0, N + 1)
            scale = (-1.0 if trial % 4 == 0 else 1.0) * (1.0 if trial % 3 == 0 else 1.0 + 0.5 * rnd.next_double())
            sim = self.random_similitude(count, scale)

            def dec_fn():
                identity_component = count % 2 == 0 and self.reference_negative_count(sim) % 2 == 0
                scaled_rotation = identity_component and scale > 0.0
                err = decision(sim.is_proper_rotation, count % 2 == 0)
                err += decision(sim.is_in_identity_component(), identity_component)
                err += decision(sim.is_scaled_rotation(), scaled_rotation)
                err += decision(sim.is_rotation(), scaled_rotation and scale == 1.0)
                if not scaled_rotation:
                    err += chk.expect_throws(RuntimeError, lambda: sim.get_logarithm_matrix())
                return err

            decisions.add(guard(dec_fn))
        definite = not ref.negative_axes or not ref.positive_axes
        for trial in range(self.heavy_trials):
            nrm = 4.0 if definite and trial % 2 == 1 else 0.3
            c0, l0 = chk.random_generator(ref, rnd, nrm)
            scale = 0.5 + rnd.next_double()

            def known_fn():
                sim = sp.bivector_from_coefficients_matrix(c0).exp().with_scaling_factor(scale)
                if not sim.has_bivector_logarithm():
                    return 1.0
                log = sim.get_logarithm_matrix()
                l_scale = max(1.0, fro(l0))
                err = rel_to(log, l0, l_scale)
                if ref.is_non_degenerate:
                    err += rel_to(sim.get_logarithm_bivector().coefficients_matrix, c0, max(fro(c0), _EPS))
                s = self.reference_matrix(sim)
                err += rel_to(chk.reference_exp(log) * scale, s, max(1.0, fro(s)))
                return err

            known.add(guard(known_fn))

            def contract_fn():
                rotor = None
                for _attempt in range(20):
                    candidate = self.random_similitude(2 * rnd.next_in(1, max(1, N // 2) + 1), 1.0)
                    if self.reference_negative_count(candidate) % 2 == 0:
                        rotor = candidate
                        break
                if rotor is None:
                    return 0.0
                has = rotor.has_bivector_logarithm()
                succeeds = False
                try:
                    log = rotor.get_logarithm_matrix()
                    r = self.reference_matrix(rotor)
                    succeeds = rel_to(chk.reference_exp(log), r, max(1.0, fro(r))) <= rotor.tolerances.geometric
                except (RuntimeError, ValueError):
                    pass
                return decision(has, succeeds)

            contract.add(guard(contract_fn))
        self._print("Orientation decisions (proper, identity component, scaled rotation incl. s < 0, rotation) + log contract", decisions)
        self._print("Logarithm of s·exp(L₀) recovers L₀ / C₀ and exp(log)·s = S (‖L₀‖ = 0.3; 4 in definite metrics)", known)
        self._print("HasBivectorLogarithm ⇔ GetLogarithmMatrix succeeds (random identity-component rotors)", contract)

    # --------------------------------------------------------------------------------------------
    def run_eigen_reference(self) -> None:
        N, rnd, sp, ref = self.N, self._random, self._space, self._reference
        eigen, spaces = DataStatistics(), DataStatistics()
        definite = not ref.negative_axes or not ref.positive_axes
        for _ in range(self.heavy_trials):
            sim = self.random_similitude(2 * rnd.next_in(1, max(1, N // 2) + 1), 1.0)

            def eig_fn():
                a = sim.get_isometry_matrix()
                a_norm = max(1.0, fro(a))
                pairs = sim.get_eigenvectors()
                err = 1.0 if len(pairs) > N else 0.0
                i = 0
                while i < len(pairs):
                    lam, v = pairs[i]
                    lam = complex(lam)
                    v = np.real(np.asarray(v))
                    if definite:
                        err += abs(abs(lam) - 1.0)
                    if abs(lam.imag) <= sp.tolerances.zero * max(1.0, abs(lam)):
                        err += l2(a @ v - lam.real * v) / (a_norm * max(l2(v), _EPS))
                        i += 1
                        continue
                    if i + 1 >= len(pairs) or not lam.imag > 0.0 or complex(pairs[i + 1][0]) != lam.conjugate():
                        err += 1.0
                        i += 1
                        continue
                    vr = v
                    vi = np.real(np.asarray(pairs[i + 1][1]))
                    scale = a_norm * max(math.sqrt(float(vr @ vr + vi @ vi)), _EPS)
                    err += l2(a @ vr - (lam.real * vr - lam.imag * vi)) / scale
                    err += l2(a @ vi - (lam.imag * vr + lam.real * vi)) / scale
                    i += 2
                return err

            eigen.add(guard(eig_fn))

            def spaces_fn():
                a = sim.get_isometry_matrix()
                a_norm = max(1.0, fro(a))
                err = chk.standard_eigenspace_error(a, sim.get_standard_eigenspaces())
                err += chk.generalized_eigenspace_error(a, sim.get_generalized_eigenspaces())
                for subspace in list(sim.get_invariant_vector_subspaces()) + list(sim.get_invariant_bivector_subspaces()):
                    q = subspace.basis_matrix
                    aq = a @ q
                    err += fro(aq - q @ (q.T @ aq)) / a_norm
                    err += decision(sim.is_invariant_subspace(subspace), True)
                if N >= 3:
                    random = sp.subspace(chk.random_dense(rnd, N, 2))
                    q = random.basis_matrix
                    aq = a @ q
                    residual = fro(aq - q @ (q.T @ aq)) / max(fro(aq), _EPS)
                    if residual > 1e-3:
                        err += decision(sim.is_invariant_subspace(random), False)
                return err

            spaces.add(guard(spaces_fn))
        self._print("GetEigenvectors: relative residuals, conjugate-pair layout, |λ| = 1 (definite)", eigen)
        self._print("Eigenspaces and invariant subspaces (invariance residuals, IsInvariantSubspace decisions)", spaces)
