# Porting notes (C# QuadraticSpaces -> nuga)

Status, decisions and open points for the port. Order requested by Ahmad:
Grassmann -> Euclidean -> Canonical -> Sylvester -> Witt, each with spaces, subspaces, bivectors
and similitudes, validated by Python ports of the C# accuracy evaluators in
`QuadraticSpaces/Validations`. The C# folder itself is never modified.

## Done

| Family | Library modules | Evaluators ported (C# `Validations/...`) |
|---|---|---|
| Grassmann | `spaces/subspaces/bivectors/similitudes.grassmann` | `Spaces/GrassmannSpaceAccuracyEvaluator` (+ `GrassmannSpaceAccuracyChecks`) |
| Euclidean | `*.euclidean` | `Euclidean{Space,Subspace,Bivector,Similitude}AccuracyEvaluator` |
| Canonical | `*.canonical` | `Canonical{Space,Subspace,Bivector,Similitude}AccuracyEvaluator` |
| Sylvester | `*.sylvester` | `Sylvester{Space,Subspace,Bivector,Similitude}AccuracyEvaluator` (+ `SylvesterAccuracyTestSpaces`) |
| Witt | `*.witt` | `Witt{Space,Subspace,Bivector,Similitude}AccuracyEvaluator` |
| shared | `spaces.quadratic_base`, `spaces.quadratic`, `bivectors.plane_exponential`, `kernels.*` | `QuadraticSpaceAccuracyChecks`, `Quadratic{Subspace,Bivector,Similitude}AccuracyEvaluator` (the generic suites), `ReferenceMetricContext`, `ReferenceSubspace` |

Run them with `python -m nuga.validations <name>|all` (17 names) or `pytest`. The converters
and the remaining validation classes are described in the sections below.

## Validation results

Final run: 50 trials, dimensions 2–8, all 17 evaluators, 59,174 result lines (C# test-space
lists). Pass criterion = the C# `PrintResults` stays silent: maximum error <= `DisplayTolerance` (1e-7).
Every result line that fails does so for a reason that is in the C# library or the C# test as
well; none is a porting error. They are listed here and allow-listed (by title prefix) in
`tests/validations/test_families.py`, so any new failure breaks the tests.

### Inherited from C# (test and library disagree, or a documented algorithmic limit)

1. **Complement, k = n** (all subspace evaluators). The test expects the complement of a full-rank
   blade to keep weight `w`; the library returns `w·sign(det)`.
2. **BCH convergence order** (all bivector evaluators). At n = 2 all bivectors commute, so the
   order estimate is undefined; elsewhere a few residuals sit at round-off (~1e-16) where the
   order fit is meaningless.
3. **Kernel Determinism** (Canonical on indefinite / degenerate metrics; Sylvester rotated
   Euclidean). Canonical deliberately uses the compensated `DiagonalDot2` for indefinite metrics,
   which the plain lane-order reference in the test cannot match bit for bit. Sylvester takes the
   `M = I` shortcut when the frame is Euclidean, but the stored `M` carries round-off.
4. **Representation Consistency vs Sylvester.Diagonal(η)** (Canonical space). Same root cause as 3:
   Canonical uses `DiagonalDot2`, Sylvester uses `SymmetricMultiply` + `Dot`, so inner products
   (and the reflection normals built from them) differ in the last bit on indefinite metrics.
   Positive-definite metrics agree exactly.
5. **Cross-Representation: Grassmann vs Canonical/Sylvester/Witt** (Grassmann evaluator only; the
   Euclidean evaluator's identical check passes). `GrassmannSpace.SimilitudeFromBivector` builds
   the normals as the ±θ/4 pair about e₁; `QuadraticSpace.SimilitudeFromBivector` uses
   `PlaneExponential`, whose `atan2(2·g12, g11 − g22)` acts on round-off for an orthonormal plane.
   Same rotation, different normals.
6. **Optimal frame / subspace rotation** (Sylvester κ = 1e3 spaces; rarely Witt). The metric-polar
   Newton iteration stalls at ~κ·ε above the 1e-13 convergence tolerance, or the cross-Gram start
   map lies outside its domain, and the library falls back to the Euclidean map, as in C#.
7. **Metric principal angles** (Sylvester κ = 1e3 spaces). Angles that should be 0 come out at
   ~2e-12 = κ·ε above the test's 1e-8 floor; the port of `GetPrincipalAngles` is line for line.
8. **Commuting frame bivectors** (Canonical, degenerate metric, rare). `NullBlockPlanes` splits the
   radical–radical remainder of C into its own plane, so a 3-plane bivector at n = 6 can come back
   as 4 blades and trips the test's "blade count <= n/2" check.

9. **Conditioning outliers seen only at 50+ trials** (Sylvester: 1 of 4,396 bivector lines and 1 of 3,432 similitude lines).
   *Decompositions of random bivectors* on the κ = 1e3 Minkowski space at n = 8: relative
   reconstruction 2.7e-7 (median 1.9e-13); blades come from the base canonical bivector and are
   mapped back through T⁻¹, which amplifies the base error by up to κ.
   *Eigenspaces and invariant subspaces* on the small-scale Minkowski space at n = 8: a boost with
   cond(A) ≈ 6e6 gives an eigenvector whose invariance residual is 1.3e-9 = κ·ε, just above the
   `geometric` tolerance (1e-9, an assumed default, see below), so `IsInvariantSubspace` rejects the
   library's own eigenvector. Both algorithms are line-for-line ports.

### Fixed during validation

- **Euclidean vs Canonical reflection normals were not bit-identical.** C# `GrassmannSpace` and
  `CanonicalQuadraticSpace` carry the same sequential `FactorizeIsometryIntoReflections` loop; the
  Python Grassmann port had vectorised it (`np.dot`, outer products), which changes the summation
  order. Both now call `kernels.reflections.factorize_isometry_into_reflections`.
- **Signed zeros in bivector coefficients.** Scaling by a negative factor produced `-0.0` on the
  diagonal and LAPACK then returned different SVD bits (cache-invalidation benchmark). Coefficient
  matrices are normalised with `+ 0.0` when stored.

## Deviations from the C# code

- **Align Bases** is scored with the returned n × n map S (aligned = S·source, the documented
  contract) rather than reading S's columns as reflection normals (Euclidean branch).
- **MetricWeightedVector/Columns** benchmarks call the library instead of comparing the input with
  itself.
- **Sparse storage paths.** NumPy has one dense storage type, so the C# "sparse" inputs are fed as
  plain lists, Fortran-ordered copies and strided views; results must be bit-identical to the
  C-contiguous path.
- **Spectral decompositions.** MathNet `Evd(Symmetric)` -> `numpy.linalg.eigh` (both ascending);
  MathNet `Svd` -> `numpy.linalg.svd`. Eigenvector signs and bases of repeated eigenvalues can
  differ, so results are compared through invariants (projectors, Plücker coordinates), as the C#
  tests do.
- **Float128 reference arithmetic** in the C# checks -> `fractions.Fraction` (exact) where the
  reference must be exact.
- **`EnforceWittMetricSkewSymmetryInPlace`** is a GAFL extension outside the QuadraticSpaces folder.
  It is implemented by its defining projection: `K = L·M`, `K <- ½(K − Kᵀ)`, `L = K·M`.
- **Random streams.** `CsRandom` reproduces the C# `System.Random` seeding scheme (`seed +
  dimensions`), but the draws come from NumPy, so individual random problems differ from C#. The
  test-space lists (including the seeded Sylvester spaces) follow the C# construction.
- `QuadraticSpaceMetricMatrixKind`: EUCLIDEAN = 0, DIAGONAL = 1, SYMMETRIC = 2, WITT = 3.
- `n = 1` is outside the C# range (2-13); three Grassmann lines fail there by construction.

## Conventions

- snake_case names; C# overloads become optional/keyword arguments.
- Matrices are float64 ndarrays; objects are immutable (C# `*InPlace` methods return new objects,
  except the internal Witt kernels, which mutate the array passed in, as in C#).
- `out double sigma` returns become tuples, e.g. `is_similarity_map(m) -> (bool, sigma)`.
- Determinants are `(sign, log_abs, value)` tuples (C# `DeterminantData`).
- Exceptions: `InvalidOperationException` -> `RuntimeError`; `ArgumentException` /
  `ArgumentOutOfRangeException` -> `ValueError`; `NotSupportedException` -> `NotImplementedError`;
  `IndexOutOfRangeException` -> `IndexError`.
- IndexSet keys are sorted tuples of ints; Complex keys are Python `complex`.
- Angles are float radians (C# `LinFloat64PolarAngle`).
- Random generators take `numpy.random.Generator`.
- Dot products and Gram kernels follow the C# fixed lane order bit for bit
  (`kernels.utils.lane_reduce`, `symmetric_congruence_lane`, `symmetric_multiply`).

## Converters

`nuga.converters` ports the five classes of `QuadraticSpaces/Converters`:

| C# | Python | Status |
|---|---|---|
| `WittMetricConverter` | `WittMetricConverter` | Faithful. S = Hᵀ (H = `get_hadamard_matrix()`); vectors map as S·v, matrices and bivector coefficients as S·X·Sᵀ, similitudes by their normals. Round trips are at 1e-16 (similitudes up to 5e-13). |
| `SymmetricToEuclideanConverter` | same name | Faithful. |
| `SymmetricToInertiaConverter` | same name | Faithful. |
| `BilinearSpaceConverter` | `BilinearSpaceConverter` | Faithful. |
| `SymmetricToDiagonalConverter` | same name | **Fixed** (see "Library changes" below). |

## Cross-representation, oracle and validation suites

Every class of `QuadraticSpaces/Validations` inside the requested scope is now ported. Each one
runs from the command line (`python -m nuga.validations <name>`) and a reduced configuration of
each runs under `pytest` (`tests/validations/test_cross_validations.py`).

| C# class | Python module (CLI name) | Result |
|---|---|---|
| `PseudoEuclideanAccuracyEvaluator` | `pseudo_euclidean` (`pseudo-euclidean`) | Clean on (4,0), (3,1), (2,2), (3,2), (1,4), (2,1), (1,2), (3,0), (2,0), (1,1). Only BCH lines miss: the BCH combinator is a 4th-order truncation, so ~1e-6 is its design accuracy. The evaluator asks `RandomSimilitude` for up to 4 reflections, which C# rejects for n < 4; the count is capped at n here (see `CSHARP_UPDATES.md`, item 6). |
| `WittSpaceRobustnessEvaluator` | `witt_space_robustness` (`witt-robustness`) | All eight tests at rounding level on (5,2) and (2,2). |
| `RotorPipelineTracer` | `rotor_pipeline_tracer` (`rotor-tracer`) | All stages ~5e-15. |
| `WittMetricConverterValidations` | `witt_metric_converter_validations` (`witt-converter`) | All maxima at rounding level. The bivector exp check reaches 5.6e-8 absolute on Minkowski(4), which is 1e-15 relative: `normalize()` in an indefinite metric gives entries near e¹⁶. |
| `EuclideanValidations` | `euclidean_validations` (`euclidean-validations`) | The full C# configuration (n = 2..12, 10 repeats) passes in 38 s. |
| `QuadraticSpaceValidations` | `quadratic_space_validations` (`quadratic-space-validations`) | 0 unexpected failures. 282 failing checks, all from six defects in the C# checks themselves (listed below). The three checks commented out in C# pass. Corrected versions of the six (`CORRECTED_VALIDATIONS`) pass on all 108 spaces but one, a real `GetOptimalFrameIsometryMatrix` limitation (inherited item 6). |
| `WittMetricQuadraticValidations` | `witt_metric_quadratic_validations` (`witt-metric-quadratic`) | Both families pass for every Witt(p, q) with n ≤ 12 (100 trials each). See the note on absolute tolerances below. |
| `EuclideanMetricQuadraticValidations` | `euclidean_metric_quadratic_validations` (`euclidean-metric-quadratic`) | Canonical, Witt and Sylvester all match Euclidean at the C# tolerances (1e-12) for n = 2..12. |
| `Spaces/Subspaces/Bivectors/SimilitudesAccuracyEvaluator` (double-double oracle) | `*_oracle` (`*-oracle`) | Bivectors: no failures (40 trials, n = 2..5; the spaces run stopped at its 50-minute limit before the last n = 5 configurations). Spaces, subspaces and similitudes: see "Oracle findings"; failing lines fail in every representation (with a few one-trial differences). |
| `Quadratic{Spaces,Subspaces,Bivectors,Similitudes}{Euclidean,Witt}AccuracyEvaluator` (8 classes) | `quadratic_{spaces,subspaces,bivectors,similitudes}_{euclidean,witt}` (`cross-*`) | No failing result line in any of the eight (20 trials, n = 2..5). |

Out of scope: the IndexSet storage validations (`GaIndexSet*`), the `Samples/` folder, and
`GrassmannMetricEuclideanEmbedding` (needs the XGa multivector engine). The `Geometry/` folder and the
CGA validations were ported later; see "Geometry" below.

### Metric/quadratic validations: absolute tolerances

The C# checks compare with absolute tolerances. Python records every comparison with the size of
the compared values, and a miss counts as "conditioning" when it is within the tolerance relative
to that size (`Failure.is_conditioning`). In the Witt metric family 362 of about 160,000
comparisons miss the absolute tolerance this way and none misses it relatively. All of them involve
large results in an indefinite metric: reflections in near-null hyperplanes or near-degenerate
subspaces, and maps by similitudes whose normals have metric norm ±1 but Euclidean norm up to
10⁴, so such a similitude is known only to about ε·max‖n‖²/|n·n| in every representation
(`reflection_conditioning`).
The Witt and the diagonal-metric objects agree to the same number of significant digits. The C#
tests pass only because their random draws happen to avoid such inputs.

### QuadraticSpaceValidations: defects in the C# checks

1. `EstimateSimilarityScale` check expects s², but the method returns s (by its contract).
2. `AlignBases` check reads the returned matrix S as reflection normals; S is the n × n map.
3. `IsMetricIsometry` check passes a rectangular frame; the method returns false for any
   non-square matrix.
4. Dense Minkowski/Galilean properties are inferred from the spectrum, but the library reads the
   pattern in user coordinates.
5. Dense Euclidean: the check expects a diagonal coordinate transform.
6. Dense singular metric: log(det) = −∞ is compared with the log of rounding noise.

### Oracle findings

- **`InverseProjectionOfVector` lost long vectors** (subspaces oracle, wide-range stratum, all
  four representations). The result Q·x/‖x‖² is passed to `Vector()`, whose zero test
  (‖v‖ ≤ Zero) turns a valid short result into the zero vector when the input is long (‖x‖ ≳ 10¹²).
  Fixed in Python (see "Library changes"); the 22 failing lines are gone.
- **`SolveConstrainedTotalLeastSquares`** (anti-Euclidean n = 4, 1 trial in 40, every representation
  alike): the oracle expects a throw because the last singular vector component is ≈ 0, and the
  library's threshold accepts it. A decision at the tolerance boundary.
- **`GaExp` of large hyperbolic blades** (Minkowski, Lorentzian; 1–3 trials in 40, every representation
  alike). For |α| ≳ 710, cosh α and sinh α overflow; C# then multiplies the blade by +∞ and
  `WithWeight` throws `ArgumentException`, and so does Python. The oracle scores the throw as
  unexpected. An overflow limit, not a defect. (Python's `math.cosh/sinh/exp` raise
  `OverflowError` where .NET returns ±∞; the library now uses `kernels.utils.cs_exp/cs_cosh/cs_sinh`
  with the .NET behaviour everywhere.)
- **`GaOp` / `DirectSum` in the structured stratum** (1–2 trials in 40, every representation alike).
  The problem has κ ≈ 10¹⁶, so the outer product is singular to working precision; the library
  returns the zero blade and the oracle expects grade 3. This is a scoring issue in the
  evaluator (a κ·ε ≥ rank tolerance problem should be scored as ambiguous), not a library defect.
- **`ReflectInHyperplane`, `ReflectInSubspace`, `MapSimilitude`, `MapSubspace`, near-null stratum, on every
  indefinite configuration (Minkowski, Lorentzian, split, Witt(p, q)), in every representation with a few one-trial differences.** The
  library throws "normal is null/light-like" for normals it has just produced itself: R·nⱼ keeps
  |n·n| = 1 exactly, but its Euclidean norm grows like κ, so the scale-invariant null test
  |n·n|/‖n‖² > Zero·μ rejects it. Replacing the mapped normals by the sandwich [m, n₁…n_k, m]
  avoids the throw but changes the reflection count, which the oracle (and the documented
  contract) require to be kept. This needs a design decision in C# and is left as is; see
  `CSHARP_UPDATES.md`.
- **`SimilitudeFromIsometryMatrix` on extreme boosts** (spaces oracle, indefinite configurations,
  near-threshold stratum). The oracle feeds isometries with entries up to 10²⁰, which cannot be verified as
  isometries in double precision (‖AᵀMA − M‖ ~ ε·‖A‖² ≫ 1); the library throws, consistently with
  its contract. An evaluator scoring issue, alike in every representation.
- **Eigenspaces, eigenvectors and invariant subspaces of near-null similitudes and reflection
  products** (spaces and similitudes oracles, indefinite configurations, κ ≈ 10⁷). Spurious or merged eigenvalues come from a nearly defective matrix (eigenvalue
  error ~ √(ε·κ)); every representation behaves alike. Conditioning, not a defect.
- **Rotor logarithm and `HasBivectorLogarithm`** (a few trials per indefinite configuration, near-null
  stratum): the decision sits on the boundary of the exponential image at κ ≈ 10⁷. Conditioning.

## Geometry

The C# `Geometry` folder is ported to `nuga.geometry`, and the five classes of `Validations/Geometry`
to `nuga.validations`.

| C# | Python | Notes |
|---|---|---|
| `AffineSubspace` | `geometry.affine.AffineSubspace` | origin + `EuclideanSubspace` |
| `CGaBladeKind`, `CGaBladeEncoding` | `geometry.enums` | Python `Enum`s, upper-case members |
| `CGaBladeComponents`, `CanonicalCGaBladeComponents`, `WittCGaBladeComponents` | `geometry.cga_components` | |
| `PGaGeometricSpace` | `geometry.pga.PGaGeometricSpace` | |
| `CanonicalCGaGeometricSpace` | `geometry.canonical_cga.CanonicalCGaGeometricSpace` | layout (e₁..eₙ, e+, e−) |
| `WittCGaGeometricSpace` | `geometry.witt_cga.WittCGaGeometricSpace` | layout (e_o, −e_∞, e₁..eₙ) |
| `LinFloat64Vector2D/3D`, `LinFloat64PolarAngle`, quaternions, `LinFloat64DualQuaternion` | arrays, `geometry.PolarAngle` (or a float in radians), `(w, x, y, z)` arrays, `geometry.DualQuaternion` | `geometry._vectors` |

**Shared core.** The two CGA spaces have the same 275 public members. In C# they are two
4,000-line classes with the same algorithms; in Python `WittCGaGeometricSpace` derives from the
canonical implementation (`_CGaGeometricSpaceCore`) and overrides only what depends on the
coordinate layout: where e_o and the Euclidean coordinates sit (`_eo_coefficient`,
`_euclidean_coordinates`), the conformal and plane vectors, the reflection-vector writers of the
versors, the musical isomorphism, and the IPNS hypersphere/hyperplane decoders. The smoke check
(every encoder, decoder, classifier and versor of both layouts agree for n = 2, 3, 4) and the Witt
accuracy evaluator's canonical-agreement benchmark confirm the two layouts give the same geometry.

**Overloads.** C# overloads that differ by argument types became separate names or `*args`
dispatch, for example `ipns_flat(center, attitude)` / `ipns_flat_from_normal(δ, normal)`,
`opns_flat(center, attitude)` / `opns_flat_from_points(euclidean_space, *points)`,
`scaling(factor)` / `scaling(center, factor)`, `loxodromic_transformation(source, sink, factor)` /
`(direction, distance, scale)`, `circular_rotation(...)` (centre-radius-normal or sphere-plane form).
`Decode*CenterAndSquaredRadius` return the named tuple `CenterAndSquaredRadius(center,
squared_radius)`, and `DecodeIpnsHyperSphereWeightAndCenter` returns `WeightAndCenter(weight, center)`.

### Geometry validation results

| C# class | Python (`python -m nuga.validations …`) | Result |
|---|---|---|
| `CGaGeometricSpaceValidations` | `cga_geometric_space_validations` (`cga-geometric-space-validations`) | 0 failures for n = 2..8, canonical and Witt. One check, `ValidateEmbedEuclideanSubspace`, is skipped for Witt: it compares GA text with canonical basis indices. |
| `CanonicalCGaValidations` | `canonical_cga_validations` (`canonical-cga-validations`) | 0 failures for n + 2 = 4..14, 10 repetitions, seeds 10 to 15. Canonical only: the checks index the canonical coordinates. |
| `CanonicalCGaAccuracyEvaluator` | `canonical_cga_accuracy` (`canonical-cga-accuracy`) | No result line above 1e-7 for n = 2..12 (100 trials; 64 to 73 result lines per n). |
| `WittCGaAccuracyEvaluator` | `witt_cga_accuracy` (`witt-cga-accuracy`) | No result line above 1e-7 for n = 2..12 (100 trials), including the Witt ↔ canonical agreement benchmark. |
| `CGaImplementationComparisonEvaluator` | `cga_implementation_comparison` (`cga-comparison`) | No failed trial outside the two stress tests for n = 2..12 (100 trials). Cross agreement: same blades and classifications to 1e-12, decoded components and versor matrices to 3e-9. |

The comparison suite's exit code ignores the two "Stress:" tests, which measure precision loss on
purpose: far from the origin (|c| up to 10⁶) both layouts classify some rounds as tangents (error 2
per trial, the same in both), and with ρ² down to 10⁻¹⁰ 1 to 10 trials in 100 exceed the failure
score in both layouts. Both are listed in CSHARP_UPDATES.md as findings that need a decision.

### Geometry findings (fixed in Python, C# replacements in `csharp-updates/`, items 8 to 11)

- **`IsPointMetricOrthogonalTo`, scalar blades** (library, both layouts): C# returns
  `Weight == 0`; the IPNS of a non-zero scalar is the whole space, so Python returns true. Without
  this, `ipns_flat_contains_point` is false for the full-dimensional IPNS flat and its own centre.
- **`CGaGeometricSpaceValidations`, hypersphere decoding**: C# passes `vgaAttitude.Weight`;
  `ipns_hyper_sphere(c, ρ², w)` has the attitude −w·I, so the test passes −(weight · det(basis)).
- **`CanonicalCGaValidations`**: projection on a plane (C# subtracts an n-vector from an
  (n+2)-vector), point–plane distance (non-unit normal), point inversion (e_o weight not divided
  out; absolute null check), circular rotation (checks the centre, which is not fixed), circle
  reflection (absolute null check), screw motion (guard `< 3`, but the method needs n = 3) and PGA
  point reflection (expected `2p − offset`).

- **`PGaGeometricSpace` versors** (library, item 11): `point_reflection` reflected in −p; the rotations about a
  point or an axis and the screw motion rotated by −θ (the normal meant to act first was in the column that acts
  last); `motor_to_align_planes` composed in the wrong order and its anti-parallel branch left plane A in place;
  `motor_look_at_3d` used the inverse rotation; `motor_from_bivector` / `bivector_from_motor` mixed bivector
  coefficients with isometry generators (the latter always failed). All fixed; `tests/geometry` checks each against
  its Euclidean map. No C# validation covers this class.

### Porting the evaluators

The accuracy and comparison evaluators were transpiled from C# with a script and then fixed by hand
where the transpiler could not know the types: matrix-vector products (`@`), `params` arrays
(`*points`), overloads with different names in Python, C# value tuples (`types.SimpleNamespace`), and
the backend classes of the comparison evaluator, which are hand-written adapters (the two spaces
share method names in Python, so only coordinate conversions differ). Each evaluator keeps the C#
benchmark names, inputs and scoring.

## Library changes made because of validation findings (deviations from C#)

Each one gives the C# result whenever C#'s own contract holds; the C# replacements are in
`CSHARP_UPDATES.md` and `CSharpUpdates.cs`.

- **`SylvesterQuadraticSpace.diagonal(d)`**: signs go to the canonical base and |d| (1 on zero
  entries) to the squared scaling vector, so M = diag(d) exactly. C# wraps
  `CanonicalQuadraticSpace.Canonical(d)`, which assumes entries in {−1, 0, +1} (checked only by
  `Debug.Assert`), so M⁺, weighting and validity are wrong for any other value.
- **`SymmetricToDiagonalConverter`**: the eigenvalues must be within the equivalence tolerance of
  −1, 0 or +1 and are stored as exact signs; other metrics raise and should use
  `SymmetricToInertiaConverter`. C# passes the raw eigenvalues to `Canonical`, so the diagonal
  space's metric, inverse and similitudes are wrong while vectors look right.
- **`InverseProjectionOfVector`** (Grassmann and quadratic subspaces): the direction is passed with
  unit length and the length goes to the weight, so a long input vector no longer gives the zero
  vector.
- **`PseudoEuclideanAccuracyEvaluator`** (evaluator, not library): similitude reflection counts are
  capped at n, so the similitude benchmarks run for n < 4.

## Assumptions to confirm

- Tolerance defaults (GAFL source not in the folder): zero 1e-12, geometric 1e-9,
  equivalence 1e-10, convergence 1e-13, rank 1e-10, metric check max(geometric, 64 n eps).
- GAFL helpers re-implemented, not ported: AlignOrthonormalFrame (Procrustes inside the span),
  GetOptimalEuclideanSubspaceRotationMatrix (direct rotation through principal planes),
  EuclideanPrincipalAngles (Björck–Golub cos/sin), LogOfOrthogonal (real Schur), ExpViaPade
  (scipy expm), the Witt skew projection above.
- XGa multivector conversions (ToVGa*, ToXGa*) are not ported. The LinFloat64Vector2D/3D/4D overloads of
  the geometry classes take plain arrays.
- GAFL `GetMathNetRealVector(n, scale)` is taken to draw each entry uniformly from [−scale, scale]
  (`cga_common.CgaRandom`); the geometry evaluators normalize such vectors themselves where it matters.
