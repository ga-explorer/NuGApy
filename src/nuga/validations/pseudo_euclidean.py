"""Port of ``Validations/PseudoEuclideanAccuracyEvaluator.cs``.

Assesses the numerical accuracy of one pseudo-Euclidean signature (p, q) in its Witt,
canonical ("Diagonal") and Sylvester ("Quadratic") representations, plus the Euclidean
representation when q = 0. Inputs are drawn in Witt coordinates and moved to the other
representations with :class:`~nuga.converters.WittMetricConverter`, exactly as in C#.

Every benchmark measures an internal-consistency residual (library result against an
explicit matrix formula), not a cross-representation difference, so the four columns are
independent accuracy figures for the same abstract inputs.

Faithfulness notes (kept as in C#):

* ``RunOptimalFrameRotationBenchmark`` and ``RunAlignBasesMappingBenchmark`` are commented
  out of ``RunFullBenchmark`` in C#; they are ported and can be run individually.
* The contraction and project-vector benchmarks feed the *Witt* vector to the Diagonal
  bivector without converting it (as the C# code does); the residual is still a valid
  self-consistency check because both sides use the same vector.
* The commutator benchmark builds the Diagonal expectation from ``WittToMetricMatrix(C)``
  (equal to ``WittToMetricBivectorCoefficients(C)`` up to rounding).
* C# prints a table only when every representation's maximum exceeds ``DisplayTolerance``;
  ``print_all=True`` prints every table. One :class:`BenchmarkResult` per representation and
  benchmark is always recorded, so :meth:`failures` lists every column above tolerance.
* ``RandomSimilitude(rng, 4, ...)`` requires n >= 4, so in C# every signature with
  p + q < 4 aborts at the first similitude benchmark; here those benchmarks report NaN.
* C# lets an exception abort the run. Here an exception is recorded as NaN for that trial
  and counted, so the run continues and the failing column is reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..converters.witt_metric import WittMetricConverter
from ..spaces.euclidean import EuclideanQuadraticSpace
from .cross_rep_common import reference_exp

MIN_NORM_RATIO = 0.1          # B33: same constant family as the similitude suites
from .random import CsRandom
from .statistics import BenchmarkResult, DataStatistics

WITT, DIAG, QUAD, EUCL = "Witt", "Diagonal", "Quadratic", "Euclidean"


def _fro(m) -> float:
    return float(np.linalg.norm(np.asarray(m, dtype=float)))


def _l2(v) -> float:
    return float(np.linalg.norm(np.asarray(v, dtype=float)))


def relative_frobenius_error(actual, expected) -> float:
    scale = _fro(expected)
    error = _fro(np.asarray(actual, dtype=float) - np.asarray(expected, dtype=float))
    return error / scale if scale > 0 else error


@dataclass
class _Rep:
    name: str
    space: object
    vec: Callable[[np.ndarray], np.ndarray]
    cols: Callable[[np.ndarray], np.ndarray]
    mat: Callable[[np.ndarray], np.ndarray]
    coeffs: Callable[[np.ndarray], np.ndarray]


class PseudoEuclideanAccuracyEvaluator:
    def __init__(self, p: int, q: int, trials: int = 1000, seed: int = 42, print_all: bool = False):
        self.p, self.q = int(p), int(q)
        self.trials = int(trials)
        self.seed = int(seed)
        self.print_all = print_all
        self.display_tolerance = 1e-7
        self._random = CsRandom(seed + p + q)
        self.converter = WittMetricConverter.witt(p, q)
        self.euclidean_space = EuclideanQuadraticSpace.euclidean(p + q)
        self.results: list[BenchmarkResult] = []
        self.exceptions: dict[str, int] = {}
        self.out: Callable[[str], None] = print

        c = self.converter
        ident = lambda x: np.array(x, dtype=float)  # noqa: E731
        reps = [
            _Rep(WITT, self.witt_space, ident, ident, ident, ident),
            _Rep(DIAG, self.canonical_space, c.witt_to_metric_vector, c.witt_to_metric_column_vectors,
                 c.witt_to_metric_matrix, c.witt_to_metric_bivector_coefficients),
            _Rep(QUAD, self.sylvester_space, c.witt_to_quadratic_vector, c.witt_to_quadratic_column_vectors,
                 c.witt_to_quadratic_matrix, ident),
        ]
        if self.is_euclidean:
            reps.append(_Rep(EUCL, self.euclidean_space, ident, ident, ident, ident))
        self.reps = reps

    @classmethod
    def run_full_benchmarks(cls, sig_list, trials: int = 1000, seed: int = 42) -> list["PseudoEuclideanAccuracyEvaluator"]:
        evaluators = []
        for p, q in sig_list:
            e = cls(p, q, trials, seed)
            e.run_full_benchmark()
            evaluators.append(e)
        return evaluators

    # ----------------------------------------------------------------------------- properties
    @property
    def witt_space(self):
        return self.converter.base_witt_space

    @property
    def canonical_space(self):
        return self.converter.base_metric_space

    @property
    def sylvester_space(self):
        return self.converter.base_quadratic_space

    @property
    def positive_dimensions(self) -> int:
        return self.p

    @property
    def negative_dimensions(self) -> int:
        return self.q

    @property
    def dim(self) -> int:
        return self.p + self.q

    @property
    def is_euclidean(self) -> bool:
        return self.q == 0 and self.p > 0

    def failures(self) -> list[BenchmarkResult]:
        return [r for r in self.results if not r.passed]

    # ----------------------------------------------------------------------------- driver
    def run_full_benchmark(self) -> None:
        self.out(f"--- Accuracy Benchmark: (p={self.p}, q={self.q}) over {self.trials} trials ---")
        # Space operations
        self.run_orthogonality_benchmark()
        self.run_norm_preservation_benchmark()
        self.run_metric_skew_symmetry_benchmark()
        self.run_similarity_matrix_extraction_benchmark()
        self.run_space_level_exp_log_roundtrip_benchmark()
        self.run_bivector_subspace_reconstruction_benchmark()
        self.run_similarity_map_ratio_benchmark()
        self.run_random_similitude_validity_benchmark()
        self.run_generalized_eigenspace_invariance_benchmark()
        # Subspace operations
        self.run_projection_matrix_consistency_benchmark()
        self.run_reflection_matrix_consistency_benchmark()
        self.run_cross_gram_matrix_benchmark()
        self.run_complement_orthogonality_benchmark()
        self.run_reciprocal_subspace_benchmark()
        self.run_subspace_map_using_benchmark()
        self.run_project_subspace_idempotence_benchmark()
        self.run_reject_subspace_orthogonality_benchmark()
        self.run_hodge_dual_orthogonality_benchmark()
        # Bivector operations
        self.run_bivector_inner_product_benchmark()
        self.run_bivector_euclidean_distance_benchmark()
        self.run_bivector_commutator_benchmark()
        self.run_bivector_map_using_benchmark()
        self.run_bivector_exp_matrix_benchmark()
        self.run_bivector_cayley_transform_benchmark()
        self.run_bivector_left_right_contraction_benchmark()
        self.run_bivector_project_vector_benchmark()
        self.run_bivector_decompose_to_blades_benchmark()
        self.run_bivector_2form_matrix_benchmark()
        self.run_bivector_bch_combinator_benchmark()
        self.run_bivector_slerp_bounds_benchmark()
        # Similitude operations
        self.run_vector_mapping_consistency_benchmark()
        self.run_column_mapping_consistency_benchmark()
        self.run_inverse_correctness_benchmark()
        self.run_composition_associativity_benchmark()
        self.run_scaling_composition_benchmark()
        self.run_bivector_transformation_benchmark()
        self.run_bivector_skew_symmetry_benchmark()
        self.run_bivector_map_composition_benchmark()
        self.run_log_exp_roundtrip_benchmark()
        self.run_logarithm_skew_symmetry_benchmark()
        self.run_reflection_normalization_benchmark()
        self.run_cross_space_conversion_benchmark()
        self.run_determinant_preservation_benchmark()
        self.run_hyperplane_reflection_benchmark()
        self.run_conjugation_benchmark()
        self.run_subspace_mapping_benchmark()
        self.run_eigenspace_invariance_benchmark()

    # ----------------------------------------------------------------------------- engine
    def _run(self, title: str, make_inputs: Callable[[], object], per_rep: Callable[[_Rep, object], float | None],
             reps: list[_Rep] | None = None, zero_if_empty: bool = False) -> None:
        reps = self.reps if reps is None else reps
        stats = {r.name: DataStatistics(self.trials) for r in reps}
        for _ in range(self.trials):
            try:
                inputs = make_inputs()
            except Exception as exc:  # noqa: BLE001 - C# would abort the whole run here
                key = f"{title} [inputs]: {type(exc).__name__}: {exc}"
                self.exceptions[key] = self.exceptions.get(key, 0) + 1
                for r in reps:
                    stats[r.name].add(float("nan"))
                continue
            for r in reps:
                try:
                    value = per_rep(r, inputs)
                except Exception as exc:  # noqa: BLE001 - C# would abort; record and continue
                    key = f"{title} [{r.name}]: {type(exc).__name__}: {exc}"
                    self.exceptions[key] = self.exceptions.get(key, 0) + 1
                    value = float("nan")
                if value is not None:
                    stats[r.name].add(value)
        if zero_if_empty:
            for s in stats.values():
                if len(s) == 0:
                    s.add(0.0)
        self._print_results(title, stats)

    def _print_results(self, test_name: str, stats: dict[str, DataStatistics]) -> None:
        for name, s in stats.items():
            self.results.append(BenchmarkResult(self.dim, f"{test_name} [{name}]", s, self.display_tolerance,
                                                f"({self.p}, {self.q})"))
        maxima = {name: s.get_max() for name, s in stats.items()}
        near_zero = any(abs(m) <= self.display_tolerance for m in maxima.values() if not math.isnan(m))
        if near_zero and not self.print_all:
            return
        names = list(stats)
        self.out(f"\nSpace signature: ({self.p}, {self.q}), [{test_name}]")
        self.out(f"{'':<15} | " + " | ".join(f"{n:<12}" for n in names))
        self.out("-" * (18 + 15 * len(names)))
        for label, fn in (("Minimum Error", "get_min"), (" Median Error", "get_median"), ("Maximum Error", "get_max")):
            self.out(f"{label:<15} | " + " | ".join(f"{getattr(stats[n], fn)():12.5E}" for n in names))
        self.out("")
        labels = {WITT: "Witt Basis", DIAG: "Diagonal Basis", QUAD: "Quadratic Basis", EUCL: "Euclidean Basis"}
        best = names[0]
        for n in names[1:]:
            if maxima[n] < maxima[best]:
                best = n
        self.out(f"  > Winner (Maximum Error): {labels[best]} ({maxima[best]})")
        self.out("")

    # ----------------------------------------------------------------------------- inputs
    @property
    def _gen(self) -> np.random.Generator:
        return self._random.generator

    def _random_vector(self) -> np.ndarray:
        return self._random.real_vector(self.dim)

    def _random_column_matrix(self, rows: int, cols: int) -> np.ndarray:
        m = np.empty((rows, cols))
        for j in range(cols):
            m[:, j] = self._random.real_vector(rows)
        return m

    def _random_skew(self) -> np.ndarray:
        n = self.dim
        m = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                val = self._random.next_double() * 2 - 1
                m[i, j] = val
                m[j, i] = -val
        return m

    def _random_non_light_like_witt_vector(self) -> np.ndarray:
        tol = self.witt_space.tolerances.zero
        for _ in range(100):
            v = self._random_vector()
            euclidean = float(np.dot(v, v))
            # B33: relative bound (the old absolute tol*10 passed near-null draws in
            # well-scaled vectors), as the review suggests for the reflection normal.
            if abs(self.witt_space.norm_squared(v)) > max(tol * 10.0, MIN_NORM_RATIO * euclidean):
                return v
        fallback = np.zeros(self.dim)
        fallback[0] = 1.0
        return fallback

    def _random_non_light_like_basis(self, rows: int, cols: int) -> np.ndarray:
        m = np.empty((rows, cols))
        for j in range(cols):
            m[:, j] = self._random_non_light_like_witt_vector()
        return m

    def _random_witt_similitude(self, reflection_count: int, scale: float = 1.0):
        # Deviation from C#: the benchmarks ask for up to 4 reflections, which RandomSimilitude rejects
        # for n < 4, so those benchmarks aborted there. The count is capped at n (C# GetRandomWittSimilitude).
        return self.witt_space.random_similitude(self._gen, min(reflection_count, self.witt_space.dimensions), scale)

    def _similitudes_from_witt(self, witt_sim, metric_sim=None, quad_sim=None) -> dict:
        normals = witt_sim.get_reflection_vectors_matrix()
        sims = {
            WITT: witt_sim,
            DIAG: metric_sim if metric_sim is not None else self.converter.witt_to_metric_similitude(witt_sim),
            QUAD: quad_sim if quad_sim is not None else self.sylvester_space.similitude(normals, witt_sim.scaling_factor),
        }
        if self.is_euclidean:
            sims[EUCL] = self.euclidean_space.similitude(normals, witt_sim.scaling_factor)
        return sims

    def _similitude_triplet(self, reflection_count: int, scale: float = 1.0) -> dict:
        return self._similitudes_from_witt(self._random_witt_similitude(reflection_count, scale))

    def _rotation_similitude_triplet(self, scale: float = 1.0) -> dict:
        # B33: reject nearly-null draws. normalize() divides by the indefinite norm,
        # so a near-null bivector explodes into a huge rotor (the review's (5,5)
        # trial 987: ||C||_F = 37, rotor eigenvalues 3.2e5) and the roundtrip fails.
        while True:
            wb = self.witt_space.random_bivector(self._gen)
            euclidean = float(np.sum(np.asarray(wb.coefficients_matrix) ** 2))
            metric = abs(wb.norm_squared())
            if math.isfinite(metric) and metric >= MIN_NORM_RATIO * euclidean:
                break
        wb = wb.normalize() * scale
        mb = self.converter.witt_to_metric_bivector(wb)
        qb = self.converter.witt_to_quadratic_bivector(wb)
        ws = wb.exp()
        return self._similitudes_from_witt(ws, mb.exp(), qb.exp())

    def _bivector(self, rep: _Rep, c: np.ndarray):
        """The rep's bivector for Witt coefficients ``c`` (Diagonal goes through the converter)."""
        if rep.name == DIAG:
            return self.converter.witt_to_metric_bivector(self.witt_space.bivector_from_coefficients_matrix(c.copy()))
        return rep.space.bivector_from_coefficients_matrix(c.copy())

    def _sim_from_normals(self, rep: _Rep, witt_sim, scale=None):
        scale = witt_sim.scaling_factor if scale is None else scale
        if rep.name == WITT:
            return witt_sim
        if rep.name == DIAG:
            return self.converter.witt_to_metric_similitude(witt_sim)
        return rep.space.similitude(witt_sim.get_reflection_vectors_matrix(), scale)

    # ============================================================================ space operations
    def run_orthogonality_benchmark(self) -> None:
        mw = self.witt_space.metric_matrix

        def per(rep, r_w):
            r = rep.mat(r_w)
            m = rep.mat(mw) if rep.name == DIAG else rep.space.metric_matrix
            return _fro(r.T @ m @ r - m)

        self._run("Orthogonality Preservation (||R^T M R - M||)",
                  lambda: self.witt_space.random_orthonormal_matrix(self._gen), per)

    def run_norm_preservation_benchmark(self) -> None:
        def make():
            v = self._random_vector()
            return v, self.witt_space.random_orthonormal_matrix(self._gen)

        def per(rep, inp):
            v, r = rep.vec(inp[0]), rep.mat(inp[1])
            return abs(rep.space.norm_squared(v) - rep.space.norm_squared(r @ v))

        self._run("Vector Norm Preservation (| ||Rv||^2 - ||v||^2 |)", make, per)

    def run_metric_skew_symmetry_benchmark(self) -> None:
        mw = self.witt_space.metric_matrix

        def per(rep, l_w):
            l = rep.mat(l_w)
            m = rep.mat(mw) if rep.name == DIAG else rep.space.metric_matrix
            return _fro(l.T @ m + m @ l)

        self._run("Lie Algebra Skew-Symmetry (||L^T M + M L||)",
                  lambda: self.witt_space.random_bivector_isometry_generator_matrix(self._gen), per)

    def run_similarity_matrix_extraction_benchmark(self) -> None:
        def make():
            scale = 1.0 + self._random.next_double()
            return self._similitude_triplet(4, scale)

        def per(rep, sims):
            mat = sims[rep.name].get_similarity_matrix()
            extracted = rep.space.similitude_from_similarity_matrix(mat)
            return relative_frobenius_error(extracted.get_similarity_matrix(), mat)

        self._run("Similarity Matrix Extraction (||S' - S||_F / ||S||_F)", make, per)

    def run_optimal_frame_rotation_benchmark(self) -> None:
        frame_cols = 3

        def make():
            basis = self._random_column_matrix(self.dim, frame_cols)
            return basis, self._similitude_triplet(2, 1.0)

        def per(rep, inp):
            basis = rep.cols(inp[0])
            mapped = inp[1][rep.name].map_column_vectors(basis)
            r_opt = rep.space.get_optimal_frame_rotation_matrix(basis, mapped)
            return _fro(r_opt @ basis - mapped) / max(1.0, _fro(mapped))

        self._run("Optimal Frame Rotation Procrustes (||R_opt*A - B||_F / ||B||_F)", make, per)

    def run_align_bases_mapping_benchmark(self) -> None:
        def make():
            return self._random.orthogonal_matrix(self.dim), self._random.orthogonal_matrix(self.dim)

        def per(rep, inp):
            source, target = rep.cols(inp[0]), rep.cols(inp[1])
            aligned, _ = rep.space.align_bases(source, target)
            return _fro(aligned - target)

        self._run("Align Bases Mapping (||Aligned - Target||_F)", make, per)

    def run_space_level_exp_log_roundtrip_benchmark(self) -> None:
        def per(rep, l_w):
            s = rep.space
            r = s.similitude_from_bivector_isometry_generator_matrix(rep.mat(l_w)).get_isometry_matrix()
            l_prime = s.bivector_from_rotor_matrix(r).get_isometry_generator_matrix()
            r_prime = s.similitude_from_bivector_isometry_generator_matrix(l_prime).get_isometry_matrix()
            return _fro(r_prime - r)

        self._run("Space Exp-Log Roundtrip (||exp(log(R)) - R||_F)",
                  lambda: self.witt_space.random_bivector_isometry_generator_matrix(self._gen), per)

    def run_bivector_subspace_reconstruction_benchmark(self) -> None:
        def make():
            u = self._random_non_light_like_witt_vector()
            v = self._random_non_light_like_witt_vector()
            return np.outer(u, v) - np.outer(v, u)

        def per(rep, c):
            sub = rep.space.bivector_subspace_from_matrix(c.copy())
            return _fro(sub.get_bivector_matrix() - c)

        self._run("Bivector Subspace Reconstruction (||C' - C||_F)", make, per)

    def run_similarity_map_ratio_benchmark(self) -> None:
        def make():
            scale = 1.0 + self._random.next_double()
            return scale, self._similitude_triplet(2, scale)

        def per(rep, inp):
            scale, sims = inp
            _, sigma = rep.space.get_similarity_map_ratio(sims[rep.name].get_similarity_matrix())
            return abs(sigma - scale * scale)

        self._run("Similarity Map Ratio (|sigma - scale^2|)", make, per)

    def run_random_similitude_validity_benchmark(self) -> None:
        # C# draws each representation's similitude from the shared Random in turn.
        stats = {r.name: DataStatistics(self.trials) for r in self.reps}
        for _ in range(self.trials):
            scale = 1.0 + self._random.next_double()
            for rep in self.reps:
                try:
                    sim = rep.space.random_similitude(self._gen, min(4, rep.space.dimensions), scale)
                    r = sim.get_isometry_matrix()
                    m = rep.space.metric_matrix
                    stats[rep.name].add(_fro(r.T @ m @ r - m))
                except Exception as exc:  # noqa: BLE001
                    key = f"Random Similitude Isometry Validity [{rep.name}]: {type(exc).__name__}: {exc}"
                    self.exceptions[key] = self.exceptions.get(key, 0) + 1
                    stats[rep.name].add(float("nan"))
        self._print_results("Random Similitude Isometry Validity (||R^T M R - M||_F)", stats)

    @staticmethod
    def _invariance_error(eigenspaces, apply) -> float:
        if eigenspaces is None or len(eigenspaces) == 0:
            return -1.0
        max_err = 0.0
        for subspace in eigenspaces.values():
            q = getattr(subspace, "basis_matrix", None)
            if q is None:
                continue
            q = np.asarray(q, dtype=float)
            mapped = apply(q)
            coeffs = q.T @ mapped
            gram = q.T @ q
            try:
                proj_coeffs = np.linalg.solve(gram, coeffs)
            except np.linalg.LinAlgError:
                proj_coeffs = np.linalg.pinv(gram) @ coeffs
            rejection = mapped - q @ proj_coeffs
            rel = _fro(rejection) / max(1.0, _fro(mapped))
            max_err = max(max_err, rel)
        return max_err

    def _space_level_invariance_error(self, space, linear_map) -> float:
        try:
            return self._invariance_error(space.get_generalized_eigenspaces(linear_map), lambda q: linear_map @ q)
        except Exception:  # noqa: BLE001 - C# returns -1 on any failure
            return -1.0

    def _similitude_invariance_error(self, sim) -> float:
        try:
            return self._invariance_error(sim.get_generalized_eigenspaces(), sim.map_column_vectors)
        except Exception:  # noqa: BLE001
            return -1.0

    def run_generalized_eigenspace_invariance_benchmark(self) -> None:
        def per(rep, a):
            err = self._space_level_invariance_error(rep.space, a)
            return err if err >= 0 else None

        self._run("Generalized Eigenspace Invariance (max relative rejection)",
                  lambda: self._random_column_matrix(self.dim, self.dim), per, zero_if_empty=True)

    # ============================================================================ subspace operations
    def _two_basis_inputs(self, k1: int, k2: int):
        return lambda: (self._random_column_matrix(self.dim, k1), self._random_column_matrix(self.dim, k2))

    def run_projection_matrix_consistency_benchmark(self) -> None:
        def per(rep, inp):
            sub = rep.space.subspace(rep.cols(inp[0]))
            v = rep.vec(inp[1])
            return _l2(sub.get_projection_matrix() @ v - sub.project_vector(v))

        self._run("Projection Matrix Consistency (||P*v - Proj(v)||_2)",
                  lambda: (self._random_column_matrix(self.dim, 2), self._random_vector()), per)

    def run_reflection_matrix_consistency_benchmark(self) -> None:
        def per(rep, inp):
            sub = rep.space.subspace(rep.cols(inp[0]))
            v = rep.vec(inp[1])
            return _l2(sub.get_reflection_matrix() @ v - sub.reflect_vector(v))

        self._run("Reflection Matrix Consistency (||R*v - Refl(v)||_2)",
                  lambda: (self._random_column_matrix(self.dim, 2), self._random_vector()), per)

    def run_cross_gram_matrix_benchmark(self) -> None:
        def make():
            return self._random_non_light_like_basis(self.dim, 2), self._random_non_light_like_basis(self.dim, 3)

        def per(rep, inp):
            s1, s2 = rep.space.subspace(rep.cols(inp[0])), rep.space.subspace(rep.cols(inp[1]))
            expected = s1.basis_matrix.T @ rep.space.metric_matrix @ s2.basis_matrix
            return _fro(s1.get_cross_gram_matrix(s2) - expected)

        self._run("Cross Gram Matrix (||C - Q_A^T M Q_B||_F)", make, per)

    def run_complement_orthogonality_benchmark(self) -> None:
        def per(rep, basis):
            sub = rep.space.subspace(rep.cols(basis))
            comp = sub.complement()
            return _fro(sub.basis_matrix.T @ rep.space.metric_matrix @ comp.basis_matrix)

        self._run("Complement Orthogonality (||Q_A^T M Q_C||_F)",
                  lambda: self._random_column_matrix(self.dim, 2), per)

    def run_reciprocal_subspace_benchmark(self) -> None:
        def make():
            r = self.witt_space.random_orthonormal_matrix(self._gen)
            return np.column_stack([r[:, 0], r[:, 1]])

        def per(rep, basis):
            sub = rep.space.subspace(rep.cols(basis))
            return abs(sub.inner_product(sub.get_reciprocal_subspace()) - 1.0)

        self._run("Reciprocal Subspace (|A * A_recip - 1|)", make, per)

    def run_subspace_map_using_benchmark(self) -> None:
        def make():
            scale = 1.0 + self._random.next_double()
            return scale, self._random_column_matrix(self.dim, 2)

        def per(rep, inp):
            scale, basis = inp
            sub = rep.space.subspace(rep.cols(basis))
            mapped = sub.map_using(np.eye(self.dim) * scale)
            return abs(mapped.weight - sub.weight * scale ** 2)

        self._run("Subspace MapUsing (|Weight_Mapped - Weight * det(M)|)", make, per)

    def run_project_subspace_idempotence_benchmark(self) -> None:
        def per(rep, inp):
            s1, s2 = rep.space.subspace(rep.cols(inp[0])), rep.space.subspace(rep.cols(inp[1]))
            proj = s1.project_subspace(s2)
            return _fro(proj.get_projection_matrix() @ proj.basis_matrix - proj.basis_matrix)

        self._run("Project Subspace Idempotence (||Proj(Proj_B) - Proj_B||_F)", self._two_basis_inputs(2, 2), per)

    def run_reject_subspace_orthogonality_benchmark(self) -> None:
        def per(rep, inp):
            s1, s2 = rep.space.subspace(rep.cols(inp[0])), rep.space.subspace(rep.cols(inp[1]))
            rej = s1.reject_subspace(s2)
            return _fro(s1.basis_matrix.T @ rep.space.metric_matrix @ rej.basis_matrix)

        self._run("Reject Subspace Orthogonality (||Q_A^T M Rej_B||_F)", self._two_basis_inputs(2, 2), per)

    def run_hodge_dual_orthogonality_benchmark(self) -> None:
        def per(rep, basis):
            sub = rep.space.subspace(rep.cols(basis))
            return _fro(sub.basis_matrix.T @ sub.hodge_dual().basis_matrix)

        self._run("Hodge Dual Euclidean Orthogonality (||Q_A^T Q_Dual||_F)",
                  lambda: self._random_column_matrix(self.dim, 2), per)

    # ============================================================================ bivector operations
    def _two_skews(self, factor: float = 1.0):
        def make():
            c1 = self._random_skew()
            c2 = self._random_skew()
            return c1 * factor, c2 * factor

        return make

    def run_bivector_inner_product_benchmark(self) -> None:
        def per(rep, inp):
            b1, b2 = self._bivector(rep, inp[0]), self._bivector(rep, inp[1])
            expected = -0.5 * np.trace(b1.get_isometry_generator_matrix() @ b2.get_isometry_generator_matrix())
            return abs(b1.inner_product(b2) - expected)

        self._run("Bivector Inner Product (|B1.B2 - (-0.5*Tr(L1*L2))|)", self._two_skews(), per)

    def run_bivector_euclidean_distance_benchmark(self) -> None:
        inv_sqrt2 = 1.0 / math.sqrt(2.0)

        def per(rep, inp):
            b1, b2 = self._bivector(rep, inp[0]), self._bivector(rep, inp[1])
            c1, c2 = rep.coeffs(inp[0]), rep.coeffs(inp[1])
            return abs(b1.euclidean_distance_to(b2) - _fro((c1 - c2) * inv_sqrt2))

        self._run("Euclidean Distance (|Dist - ||C1-C2||_F|)", self._two_skews(), per)

    def run_bivector_commutator_benchmark(self) -> None:
        def per(rep, inp):
            b1, b2 = self._bivector(rep, inp[0]), self._bivector(rep, inp[1])
            c1, c2 = rep.mat(inp[0]), rep.mat(inp[1])  # C#: WittToMetricMatrix for Diagonal
            expected = b1.get_isometry_generator_matrix() @ c2 - b2.get_isometry_generator_matrix() @ c1
            return _fro(b1.commutator(b2).coefficients_matrix - expected)

        self._run("Bivector Commutator (||[X,Y]_C - (L1*C2 - L2*C1)||_F)", self._two_skews(), per)

    def run_bivector_map_using_benchmark(self) -> None:
        def make():
            c = self._random_skew()
            return c, self._similitude_triplet(2)

        def per(rep, inp):
            c, sims = inp
            b = self._bivector(rep, c)
            s = sims[rep.name].get_similarity_matrix()
            cc = rep.coeffs(c)
            return _fro(b.map_using(s).coefficients_matrix - s @ cc @ s.T)

        self._run("Bivector MapUsing (||MapUsing(S) - S*C*S^T||_F)", make, per)

    def run_bivector_exp_matrix_benchmark(self) -> None:
        def per(rep, c):
            b = self._bivector(rep, c)
            return _fro(b.exp_as_matrix() - reference_exp(b.get_isometry_generator_matrix()))

        self._run("Bivector Exp Matrix (||exp(L) - L.ExpOfMatrix()||_F)", self._random_skew, per)

    def run_bivector_cayley_transform_benchmark(self) -> None:
        def per(rep, c):
            b = self._bivector(rep, c)
            l = b.get_isometry_generator_matrix()
            i = np.eye(l.shape[0])
            return _fro(b.get_cayley_transform_rotor() - (i - l) @ np.linalg.inv(i + l))

        self._run("Cayley Transform Rotor (||R - (I-L)(I+L)^-1||_F)", self._random_skew, per)

    def run_bivector_left_right_contraction_benchmark(self) -> None:
        def per(rep, inp):
            c, v = inp
            b = self._bivector(rep, c)
            l = b.get_isometry_generator_matrix()
            return _l2(b.left_contraction_with_vector(v) + l @ v) + _l2(b.right_contraction_with_vector(v) - l @ v)

        self._run("Left/Right Contraction (||v⌋B + Lv|| + ||B⌊v - Lv||)",
                  lambda: (self._random_skew(), self._random_vector()), per)

    def run_bivector_project_vector_benchmark(self) -> None:
        def per(rep, inp):
            c, v = inp
            b = self._bivector(rep, c)
            return _l2(b.get_isometry_generator_matrix() @ (v - b.project_vector(v)))

        self._run("Project Vector (||L(v - proj)||_2)", lambda: (self._random_skew(), self._random_vector()), per)

    def run_bivector_decompose_to_blades_benchmark(self) -> None:
        def per(rep, c):
            b = self._bivector(rep, c)
            total = np.zeros((self.dim, self.dim))
            for blade in b.decompose_to_blades():
                w = blade.weight
                q = blade.basis_matrix
                v1, v2 = q[:, 0], q[:, 1]
                total = total + w * (np.outer(v1, v2) - np.outer(v2, v1))
            return _fro(total - rep.coeffs(c))

        self._run("Decompose To Blades (||Sum(w_k * v1_k ∧ v2_k) - C||_F)", self._random_skew, per)

    def run_bivector_2form_matrix_benchmark(self) -> None:
        def per(rep, c):
            b = self._bivector(rep, c)
            m = rep.space.metric_matrix
            return _fro(b.get_2form_matrix() - m @ rep.coeffs(c) @ m)

        self._run("2-Form Matrix (||Omega - M*C*M||_F)", self._random_skew, per)

    def run_bivector_bch_combinator_benchmark(self) -> None:
        def per(rep, inp):
            b1, b2 = self._bivector(rep, inp[0]), self._bivector(rep, inp[1])
            bch = b1.bch_combinator(b2)
            expected = reference_exp(b1.get_isometry_generator_matrix()) @ reference_exp(b2.get_isometry_generator_matrix())
            return _fro(reference_exp(bch.get_isometry_generator_matrix()) - expected)

        self._run("BCH Combinator (||exp(BCH(X,Y)) - exp(X)*exp(Y)||_F)", self._two_skews(0.1), per)

    def run_bivector_slerp_bounds_benchmark(self) -> None:
        def per(rep, inp):
            b1, b2 = self._bivector(rep, inp[0]), self._bivector(rep, inp[1])
            c1, c2 = rep.coeffs(inp[0]), rep.coeffs(inp[1])
            return (_fro(b1.slerp(b2, 0.0).coefficients_matrix - c1)
                    + _fro(b1.slerp(b2, 1.0).coefficients_matrix - c2))

        self._run("SLERP Bounds (||SLERP(0)-X|| + ||SLERP(1)-Y||)", self._two_skews(), per)

    # ============================================================================ similitude operations
    def run_vector_mapping_consistency_benchmark(self) -> None:
        def per(rep, inp):
            sims, v_w = inp
            sim, v = sims[rep.name], rep.vec(v_w)
            return _l2(sim.map_vector(v) - sim.get_similarity_matrix() @ v)

        self._run("Vector Mapping Consistency (||MapVector(v) - S·v||₂)",
                  lambda: (self._similitude_triplet(4), self._random_vector()), per)

    def run_column_mapping_consistency_benchmark(self) -> None:
        def per(rep, inp):
            sims, m_w = inp
            sim, m = sims[rep.name], rep.cols(m_w)
            return _fro(sim.map_column_vectors(m) - sim.get_similarity_matrix() @ m)

        self._run("Column Mapping Consistency (||MapCols(M) - S·M||_F)",
                  lambda: (self._similitude_triplet(4), self._random_column_matrix(self.dim, 8)), per)

    def run_inverse_correctness_benchmark(self) -> None:
        def make():
            sims = self._similitude_triplet(4, 1.0 + self._random.next_double())
            return sims, self._random_vector()

        def per(rep, inp):
            sims, v_w = inp
            sim, v = sims[rep.name], rep.vec(v_w)
            return _l2(sim.get_inverse().map_vector(sim.map_vector(v)) - v)

        self._run("Inverse Correctness (||S⁻¹(S·v) - v||₂)", make, per)

    def run_composition_associativity_benchmark(self) -> None:
        def make():
            a = self._random_witt_similitude(2)
            b = self._random_witt_similitude(2)
            c = self._random_witt_similitude(2)
            return a, b, c, self._random_vector()

        def per(rep, inp):
            a, b, c = (self._sim_from_normals(rep, s) for s in inp[:3])
            v = rep.vec(inp[3])
            left = a.compose(b).compose(c).map_vector(v)
            right = a.compose(b.compose(c)).map_vector(v)
            return _l2(left - right)

        self._run("Composition Associativity (||(A∘B)∘C·v - A∘(B∘C)·v||₂)", make, per)

    def run_scaling_composition_benchmark(self) -> None:
        def make():
            s_a = 1.0 + self._random.next_double()
            s_b = 0.5 + self._random.next_double()
            return s_a, s_b, self._random_witt_similitude(2, s_a), self._random_witt_similitude(3, s_b)

        def per(rep, inp):
            s_a, s_b, a_w, b_w = inp
            a, b = self._sim_from_normals(rep, a_w, s_a), self._sim_from_normals(rep, b_w, s_b)
            return abs(a.compose(b).scaling_factor - s_a * s_b)

        self._run("Scaling Composition (|scale(A∘B) - scale(A)·scale(B)|)", make, per)

    def run_bivector_transformation_benchmark(self) -> None:
        def make():
            scale = 1.0 + self._random.next_double()
            sims = self._similitude_triplet(2, scale)
            return scale, sims, self._random_skew()

        def per(rep, inp):
            scale, sims, c = inp
            sim = sims[rep.name]
            b = self._bivector(rep, c)
            r = sim.get_isometry_matrix()
            expected = scale * scale * r @ b.coefficients_matrix @ r.T
            return _fro(sim.map_bivector(b).coefficients_matrix - expected)

        self._run("Bivector Transformation (||MapBivector(B) - s²·R·C·Rᵀ||_F)", make, per)

    def run_bivector_skew_symmetry_benchmark(self) -> None:
        def per(rep, inp):
            sims, c = inp
            res = sims[rep.name].map_bivector(self._bivector(rep, c)).coefficients_matrix
            return _fro(res + res.T)

        self._run("Bivector Skew-Symmetry (||C' + C'ᵀ||_F)",
                  lambda: (self._similitude_triplet(4), self._random_skew()), per)

    def run_bivector_map_composition_benchmark(self) -> None:
        def make():
            a = self._random_witt_similitude(2)
            b = self._random_witt_similitude(2)
            return a, b, self._random_skew()

        def per(rep, inp):
            a, b = self._sim_from_normals(rep, inp[0]), self._sim_from_normals(rep, inp[1])
            biv = self._bivector(rep, inp[2])
            nested = a.map_bivector(b.map_bivector(biv))
            composed = a.compose(b).map_bivector(biv)
            return _fro(nested.coefficients_matrix - composed.coefficients_matrix)

        self._run("Bivector Map Composition (||A(B(Biv)) - (A∘B)(Biv)||_F)", make, per)

    def run_log_exp_roundtrip_benchmark(self) -> None:
        def per(rep, sims):
            sim = sims[rep.name]
            biv = rep.space.bivector_from_isometry_generator_matrix(sim.get_logarithm_matrix())
            return _fro(biv.exp_as_matrix() - sim.get_isometry_matrix())

        self._run("Log-Exp Roundtrip (||exp(log(R)·M) - R||_F)", lambda: self._rotation_similitude_triplet(0.1), per)

    def run_logarithm_skew_symmetry_benchmark(self) -> None:
        def per(rep, sims):
            c = rep.space.bivector_coefficients_from_isometry_generator_matrix(sims[rep.name].get_logarithm_matrix())
            return _fro(c + c.T)

        self._run("Logarithm Skew-Symmetry (||C + Cᵀ||_F)", lambda: self._rotation_similitude_triplet(0.1), per)

    def run_reflection_normalization_benchmark(self) -> None:
        def per(rep, sims):
            sim = sims[rep.name]
            return _fro(sim.get_similarity_matrix() - sim.normalize_reflections().get_similarity_matrix())

        self._run("Reflection Normalization Invariance (||S - S_norm||_F)",
                  lambda: self._similitude_triplet(4, 1.0 + self._random.next_double()), per)

    def run_cross_space_conversion_benchmark(self) -> None:
        c = self.converter

        def make():
            scale = 1.0 + self._random.next_double()
            witt_sim = self._random_witt_similitude(4, scale)
            metric_sim = c.witt_to_metric_similitude(witt_sim)
            witt_roundtrip = c.metric_to_witt_similitude(metric_sim)
            return scale, witt_sim, metric_sim, witt_roundtrip

        def per(rep, inp):
            scale, witt_sim, metric_sim, witt_rt = inp
            if rep.name == WITT:
                return _fro(witt_sim.get_similarity_matrix() - witt_rt.get_similarity_matrix())
            if rep.name == DIAG:
                metric_rt = c.witt_to_metric_similitude(c.metric_to_witt_similitude(metric_sim))
                return _fro(metric_sim.get_similarity_matrix() - metric_rt.get_similarity_matrix())
            a = rep.space.similitude(witt_sim.get_reflection_vectors_matrix(), scale)
            b = rep.space.similitude(witt_rt.get_reflection_vectors_matrix(), scale)
            return _fro(a.get_similarity_matrix() - b.get_similarity_matrix())

        self._run("Cross-Space Conversion Roundtrip (||S - S_roundtrip||_F)", make, per)

    def run_determinant_preservation_benchmark(self) -> None:
        def per(rep, sims):
            return abs(abs(np.linalg.det(sims[rep.name].get_isometry_matrix())) - 1.0)

        self._run("Determinant Preservation (||det(R)| - 1|)", lambda: self._similitude_triplet(4, 1.0), per)

    def run_hyperplane_reflection_benchmark(self) -> None:
        def make():
            sims = self._similitude_triplet(3, 1.0 + self._random.next_double())
            return sims, self._random_non_light_like_witt_vector()

        def per(rep, inp):
            sims, n_w = inp
            sim, n = sims[rep.name], rep.vec(n_w)
            reflected = sim.reflect_in_hyperplane(n)
            co_n = rep.space.metric_matrix @ n
            h = np.eye(self.dim) - (2.0 / float(n @ co_n)) * np.outer(n, co_n)
            expected = h @ sim.get_similarity_matrix() @ h
            return relative_frobenius_error(reflected.get_similarity_matrix(), expected)

        self._run("Hyperplane Reflection (||S' - H_n·S·H_n||_F / ||H_n·S·H_n||_F)", make, per)

    def run_conjugation_benchmark(self) -> None:
        def make():
            a = self._random_witt_similitude(2, 1.0 + self._random.next_double())
            b = self._random_witt_similitude(2, 1.0 + self._random.next_double())
            return a, b

        def per(rep, inp):
            a, b = self._sim_from_normals(rep, inp[0]), self._sim_from_normals(rep, inp[1])
            r = a.get_isometry_matrix()
            expected = r @ b.get_similarity_matrix() @ np.linalg.inv(r)
            return relative_frobenius_error(a.map_similitude(b).get_similarity_matrix(), expected)

        self._run("Conjugation MapSimilitude (||MapSim(B) - s·R·S_B·R⁻¹||_F / ||s·R·S_B·R⁻¹||_F)", make, per)

    def run_subspace_mapping_benchmark(self) -> None:
        def make():
            scale = 1.0 + self._random.next_double()
            sims = self._similitude_triplet(2, scale)
            return scale, sims, self._random_column_matrix(self.dim, 3)

        def per(rep, inp):
            scale, sims, basis_w = inp
            basis = rep.cols(basis_w)
            mapped = sims[rep.name].map_column_vectors(basis)
            s = rep.space
            gram = basis.T @ s.get_metric_weighted_column_vectors(basis)
            mapped_gram = mapped.T @ s.get_metric_weighted_column_vectors(mapped)
            return _fro(mapped_gram - scale * scale * gram)

        self._run("Subspace Gram Preservation (||Gram(S·V) - s²·Gram(V)||_F)", make, per)

    def run_eigenspace_invariance_benchmark(self) -> None:
        def per(rep, sims):
            err = self._similitude_invariance_error(sims[rep.name])
            return err if err >= 0 else None

        self._run("Eigenspace Invariance (max relative rejection)",
                  lambda: self._similitude_triplet(2, 1.0), per, zero_if_empty=True)
