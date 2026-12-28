# Porting notes (C# NuGA.NET -> nuga)

Status, decisions and open points for the port. Order requested by Ahmad:
Grassmann -> Euclidean -> Canonical -> Sylvester -> Witt, each with spaces, subspaces, bivectors
and similitudes, validated by Python ports of the C# accuracy evaluators in
`QuadraticSpaces/Validations`. The C# folder itself is never modified.

## Version 0.15.0

Integrals, alternating and differential forms, and nested derivatives, new in all five libraries at the same time.

| Python | C# |
|---|---|
| `nuga.calculus.integration.IntegrationDomain` | `XGaFloat64IntegrationDomain` |
| `from_parametrization`, `curve`, `simplex`, `polyline`, `box`, `mesh` | `FromParametrization`, `Curve`, `Simplex`, `Polyline`, `Box`, `Mesh`, with the processor and the number of dimensions as the first arguments |
| `boundary`, `cone`, `measure`, `directed_measure`, `moments` | `GetBoundary`, `GetCone`, `GetMeasure`, `GetDirectedMeasure`, `GetMoments` |
| `integrate`, `integrate_directed`, `integrate_adaptive` | `Integrate`, `IntegrateDirected`, `IntegrateAdaptive` with `AdaptiveIntegrationOptions` |
| `Moments.inertia(space)` | `XGaFloat64Moments.GetInertia()` |
| `nuga.forms.AlternatingForm`, `nuga.forms.DifferentialForm` | `XGaFloat64AlternatingForm`, `XGaFloat64DifferentialForm` |
| `interior`, `pullback`, `from_multivector`, `to_multivector` | `InteriorProduct`, `PullBack`, `FromKVector`, `ToKVector` |
| `form(x)`, `components(x)`, `potential` | `At(x)`, `GetComponents(x)`, `GetPotential` |

- The operators of `nuga.calculus` accept points with derivatives, so they can be nested. In C#, Rust and TypeScript a constant point inside such a function must
  be a jet too (`Jet.Constant`, `constant_like`, `constantLike`). If it is not, and the derivative would be lost, there is an error.
- The components of a form are its values for basis vectors, so evaluation, wedge product, pullback and exterior derivative need no metric. The pullback uses the
  transpose and not the adjoint of a map, so it also works in PGA.
- `laplacian` of a form is `-(dδ + δd)`, which has the sign of the Laplacian of functions.
- `boundary` puts the outward direction before the tangent vectors. With this orientation Stokes' theorem has no extra sign.
- The moments of flat meshes come from formulas. All other integrals use Gauss rules, equal distances for periodic coordinates, and optional subdivision with an
  error estimate.
- **Checks.** Stokes' theorem in dimensions 1 to 3 with its sign, `d(dω) = 0`, `d` with the pullback, known sizes and moments, and the theorem of Gauss and Bonnet
  with the curvature of `VectorManifold`. `tests/cross_language` compares both libraries.
- Not included: general multilinear forms, and differential operators on meshes (discrete exterior calculus, finite elements).

## Version 0.14.0

More operations of the linear maps, and bilinear forms, new in all five libraries at the same time.

| Python | C# |
|---|---|
| `nuga.BilinearForm`, `nuga.forms.PrincipalAxes` | `BilinearForm<TSpace>` with the factories of the static class `BilinearForm`, `PrincipalAxes<TSpace>` |
| `solve`, `solve_many`, `solve_least_squares` | `Solve`, `SolveMany`, `SolveLeastSquares` |
| `Outermorphism.mean`, `random_with_singular_values` | `Outermorphism.GetMean`, `RandomWithSingularValues` |
| `smallest_gain`, `condition_number(grade)`, `distance_to_isometry`, `volume_preserving_part` | `SmallestGain`, `ConditionNumber(grade)`, `DistanceToIsometry`, `VolumePreservingPart` |
| `get_order`, `is_finite_order`, `conjugate_by`, `boost_and_rotation` | `GetOrder`, `IsFiniteOrder`, `ConjugateBy`, `BoostAndRotation` |
| `OuterDerivation.magnus_exp`, `magnus_exp_of_samples` | `OuterDerivation.MagnusExp` |
| `MapFitResult.subspace_covariance` | `GetSubspaceCovariance` |
| `InertialFilter(coning_correction=True)`, `slopes` of `inertial_step` | `hasConingCorrection`, `slopes` |

- `mean` is the map with `Σ wᵢ log(m⁻¹ fᵢ) = 0`. It is not a point with the smallest sum of squared distances, because general maps have no distance that all
  compositions keep. For the same reason there is a distance to the isometries, but no distance between two maps.
- A Lorentz transformation has no polar decomposition into a boost and a rotation without an observer, so `boost_and_rotation` needs one.
- `volume_preserving_part` divides by a power of the determinant. This is not the nearest map with the determinant 1.
- `is_finite_order` tests the powers of the map. The eigenvalues alone are not enough: a shear has only the eigenvalue 1.
- **Checks.** The solvers agree with high-precision results, the error of `magnus_exp` falls with the fourth power of the step, and the covariances agree with
  2000 simulated fits. `tests/cross_language` compares both libraries to 1e-10. All camera and filter data are simulated.
- Not included: general multilinear forms. Integration and differential forms came with version 0.15.0.

## Version 0.13.0

More operations of the linear maps, new in both libraries at the same time. The Julia, MATLAB and Rust versions now have them too, together
with everything of 0.12.0.

| Python | C# |
|---|---|
| `singular_value_decomposition`, `polar_decomposition`, `pseudoinverse`, `low_rank_approximation` | `SingularValueDecomposition`, `PolarDecomposition`, `Pseudoinverse`, `LowRankApproximation` |
| `nuga.OuterDerivation`; `log`, `fractional_power`, `interpolate` | `OuterDerivation<TSpace>`; `Log`, `FractionalPower`, `Interpolate` |
| `classify` with `OutermorphismKind`, and `is_automorphism`, `is_isometry`, `is_similitude`, … | `Classify` with `OutermorphismKinds`, and `IsAutomorphism`, `IsIsometry`, `IsSimilitude`, … |
| `to_similitude`, `try_to_similitude`, `nearest_similitude` | `ToSimilitude`, `TryToSimilitude`, `NearestSimilitude` |
| `determinant`, `sign_and_log_determinant`, `adjugate`, `volume_factor`, `characteristic_coefficients` | `Determinant`, `SignAndLogDeterminant`, `Adjugate`, `VolumeFactor`, `CharacteristicCoefficients` |
| `nuga.estimation.ProjectiveMapFit`, `fit_outermorphism` | `ProjectiveMapFit`, `OutermorphismFit` |

- `kernels.linalg.matrix_exponential` is a new kernel, because `scipy.linalg.expm` lost digits for norms from about 3 to 20 in our tests.
- `to_similitude` accepts two spaces of different classes if their metric matrices are equal. A change between the canonical and the
  Witt layout is an isometry, but not a similitude of one space.
- In an indefinite metric some maps have no singular value decomposition or no polar decomposition, and not every map has a real
  logarithm. These cases raise an error. In PGA, whose metric is degenerate, use the linear part of an affine map.
- The uncertainty that a fit reports was compared with simulated errors. Without a loss they agree. With a robust loss and 30 % wrong
  measurements, the estimated deviation of the measurements is too large, by 16 to 30 % with `StudentTLoss` and by up to 70 % with `HuberLoss`.
- Not included: the Jordan form and general tensors.

## Version 0.12.0

Linear maps between two quadratic spaces are new in both libraries at the same time. The Julia, MATLAB and Rust versions have them
since version 0.13.0.

| Python | C# |
|---|---|
| `nuga.Outermorphism` | `Outermorphism<TInSpace, TOutSpace>`, and the static class `Outermorphism` with the factories |
| `nuga.OperatorOutermorphism` | `Outermorphism<TSpace>` |
| `to_multivector_outermorphism`, `from_multivector_outermorphism` | `ToXGaOutermorphism`, `Outermorphism.FromXGaOutermorphism` |
| `PGaProjectiveMap`; `affine_map`, `homography`, `pinhole_camera`, `motor_map` | `PGaProjectiveMap`; `AffineMap`, `Homography`, `PinholeCamera`, `MotorMap` |
| `MotorMeasurements.camera_points`, `camera_lines` | `CameraPoints`, `CameraLines` |
| `ClarkeTransform.get_plane_outermorphism` | `ClarkeTransform.GetPlaneOutermorphism` |

- `nuga.algebra.Outermorphism` is not changed. It maps full multivectors within one algebra, and its adjoint is the transpose. The
  new class has the adjoint for the metrics of both spaces.
- In C#, `MapSubspace` and `MapBivector` are extension methods, one set for each class of the output space, so the result has the
  right class.
- Rows or columns of very different sizes need care in the image of a blade: the library sorts the rows, and scales and pivots the
  columns. Without this, a validation with sizes from 1e-4 to 1e4 lost many digits.
- **Checks.** `python -m nuga.validations outermorphisms` compares all operations with 60-digit references, and the C# evaluator
  uses 128-bit arithmetic. `tests/cross_language` compares both libraries to 1e-10. All camera and filter data are simulated.
- Not included: `GrassmannSpace`, because `EuclideanQuadraticSpace` covers the same case, and lens distortion of cameras.

## Version 0.11.0

Robust updates and the estimation of the noise are new in both libraries at the same time.

| Python | C# |
|---|---|
| `HuberLoss`, `StudentTLoss`, `RobustLoss` | The same names |
| `loss=`, `group_size=`, `UpdateResult.weights` | `loss:`, `groupSize:`, `UpdateResult.Weights` |
| `NoiseEstimate`, `NoiseEstimate.through` | `NoiseEstimate`, `NoiseEstimate.Through` |
| `fit_noise`, `NoiseFit` | `NoiseFit.Find`, `NoiseFit<TFilter>` |

- **Fixed:** with a completely unknown start, a direction that no sensor had shown yet could get a wrong covariance, because rounding
  errors looked like a measurement of it. In one example, a deviation was 2.0 in place of 0.16.
- **Fixed:** if the noise of a step depends on the state, `KalmanFilter.smooth` stopped slightly beside the most probable path and
  used all of its iterations. This happens in `MotorFilter.predict_motion` for a motion of the other side, and for noise that a
  function maps. The difference was up to 0.03 in the test cases. Each linearisation now has its own weights.
- **Changed:** `KalmanFilter.smooth` has at most 50 iterations instead of 20.
- **Checks.** The densities of the losses integrate to 1, the scores agree with numerical derivatives, and `fit_noise` finds the
  largest likelihood. `tests/cross_language` compares both libraries to 1e-10. All data are simulated.
- Not included: noise estimates in `SymmetricKalmanFilter` and `RotatingFrameFilter`, and an automatic choice of the degrees of freedom.

## Version 0.10.1

- **Fixed:** the filters for rotations and poses (`VersorStates`, `MotorFilter`, `InertialFilter`) became slower with every step,
  because the product of two versors keeps the reflections of both. The states now replace a versor of more than 6n reflections by
  a few reflections for the same transformation. The estimates are the same to rounding. NuGA.NET has the same change.

## Version 0.10.0

The filters for symmetric systems are new in both libraries at the same time. The theorem numbers in the comments refer to version 6
of the paper on symmetry-indexed operators.

| Python | C# |
|---|---|
| `nuga.symmetry.ModeDecomposition`, `StateSpaceModel`, `StabilityMargin` | `SymmetryOperators.Symmetry`, `SymmetryOperators.Passivity` |
| `phase_permutations`, `dual_three_phase` | `SymmetryGroups.PhasePermutations`, `SymmetryGroups.DualThreePhase` |
| `symmetric_steady_state` | `SymmetricFiltering.GetSteadyState` |
| `PolyphaseTracker(rate, frequency, noise=..., ...)` | `new PolyphaseTracker(new PolyphaseModel(...))` |
| `symmetry_shares`, `circularity_coefficients`, `symmetry_test`, `estimate_symmetric_covariance`, `averaged_filter_report` | `CovarianceSymmetry` |
| `RotatingFrameFilter`, `frame_rotation`, `mirror_parts` | `RotatingFrameFilter` |
| `wiener_filter`, `state_space_spectrum`, `SteadyResponse` | `WienerFilter`, `SteadyResponse` |
| `UncertainEllipse` in `nuga.filtering` | `UncertainEllipse` in `SymmetryOperators.Polarization` |
| `PoseSymmetry`, `marker_symmetries` | `PoseSymmetry` |
| `Gaussian.best_linear_part`, mode `'quadrature'` | `Gaussian.GetBestLinearPart`, `UpdateMode.Quadrature` |

- **Changed:** `SymmetricKalmanFilter.filters` returns copies without a history, because all repetitions of a mode share one
  covariance. The results of the filter are the same. In Python, a step with 180 states took 8.5 ms in place of 11.8 ms. In C# it
  took 1.3 ms in place of 90 ms.
- The bases inside a mode are not unique, and the two libraries choose different ones. Compare projectors, gains or eigenvalues of
  blocks, not the blocks.
- The quadrature needs `order ** n` points. In Python it is practical for up to three or four coordinates.
- **Checks.** `python -m nuga.validations filtering` also compares the passivity and stability margins with 100-digit minima and
  tests the covariances of the tracker. `tests/cross_language` compares the new parts with C# to 1e-10. The
  worked examples of the paper that fit the library are in `tests/symmetry/test_paper_examples.py`.
- Not included: general equivariant filters, periodic systems with many sidebands, filters around the steered convolutions, an
  automatic number of tones, and margins for real perturbations only.

## Version 0.9.0

`nuga.filtering` is new in both libraries at the same time. No result of an existing method changed.

| Python | C# |
|---|---|
| `nuga.filtering` | `QuadraticSpaces.Filtering` |
| `SymmetricKalmanFilter`, `average_covariance`, `invariant_subspaces` | `SymmetryOperators.Filtering` |
| `covariance_blade`, `covariance_of_blade`, `covariance_distance`, `observability`, `reachability` | `CovarianceBlades` |
| `TransformationFit(..., prior=gaussian)` | `fit.WithPrior(gaussian)` |
| `nuga.validations.filtering` | `QuadraticSpaces.Validations.Filtering.FilterEvaluator` |

- Differences from C#:
  - An update mode is a string in Python and the enum `UpdateMode` in C#. A noise can be a number, a list or a matrix in Python.
    C# needs a `Covariance`, and a matrix converts to one.
  - `simulate` runs in one thread in Python and in several in C#. The two draw different random numbers.
  - `RoundStates` gets a conformal geometry in Python. In C# it gets the Euclidean space, and `Encode` and `Decode` get the geometry.
- A state space gives coordinates to small changes. Those of a subspace belong to the blade object, not to the subspace: another
  blade of the same subspace has other coordinates. `move_derivative_at` takes care of that.
- The invariant update does not move the covariance to the new estimate. After an exact move the two error sides give the same
  estimate, so there would be no difference from the single step.
- `SymmetricKalmanFilter` is slower than the full filter for small systems in Python, because each small filter has the same
  overhead. For 180 states both take the same time. In C# it is ten times faster at that size.
- Not included: particle filters, mixtures, H-infinity filters, sparse solvers for large maps, and filters in continuous time.

## Version 0.8.1

- **Scaling about a far centre.** `scaling(center, factor)` of the canonical conformal class, and `dilation` of both conformal
  classes, used two spheres of squared radius 1 and `factor`. Far from the origin such a sphere is nearly a null vector, so digits
  were lost, and at the distance 10,000 the versor could not be built. The spheres now have the squared radii `1 + |c|²` and
  `factor·(1 + |c|²)`. The versor is the same. The error is now as small as for a translation of the same length, in C# too.

## Version 0.8.0

All parts are new in both libraries at the same time. No result of an existing method changed, except that the reflection in
some PGA flats was wrong before and is now correct in both.

| Python | C# |
|---|---|
| `nuga.geometry` with rates, `EuclideanMotion`, `RigidVelocity`, PGA decoders | `QuadraticSpaces.Geometry` and `QuadraticSpaces.Geometry.Calculus` |
| `nuga.estimation` | `QuadraticSpaces.Estimation` |
| `nuga.calculus.spaces`: geodesics, sensitivity | `space.GetCalculus()`, `SubspaceTangent` |
| `nuga.calculus.VectorManifold` | `GeometricAlgebra.Calculus.XGaFloat64VectorManifold` |

- Differences from C#:
  - The fits have shorter names in Python: `points`, `points_to_planes`, `lines`, `planes`, `spheres` and `function` for `FitPoints`,
    `FitPointsToPlanes`, `FitLines`, `FitPlanes`, `FitSpheres` and `FitFunction`. The group is a string in Python and an enum in C#.
  - A field on a surface as a function of the coordinates needs `of_coordinates=True` in Python. C# has methods whose names end in
    `InCoordinates`. The covariant derivative is `covariant=True` in Python, and a method of its own in C#.
- **Checks.** `python -m nuga.validations geometry-calculus` compares the rates, geodesics, adjoints, fits and curvatures with
  60-digit references. `tests/cross_language` compares them with C# to 1e-10.

## Version 0.7.0

- **Geometric calculus.** `nuga.calculus` has the derivatives of functions of multivectors (C# `GeometricAlgebra.Calculus`),
  and `nuga.calculus.spaces` those of functions of vectors, bivectors, blades and similitudes (C# `QuadraticSpaces.Calculus`).
  Both libraries got them at the same time. The Math Guide derives the rules in the chapter "Geometric calculus".
- **Complex input is an error.** NumPy dropped the imaginary part of complex coordinates with a warning, so a complex step
  through the library returned the derivative zero. The constructors and operations now raise `TypeError`.
  All other results are the same as in version 0.6.2.
- Differences from C#:
  - In C# the operators for the spaces belong to `space.GetCalculus()` and to `Variable(x)`. In Python they are functions, and the space comes
    from the arguments. The argument `space` is needed only if all variables are vectors.
  - A function of several variables takes a tuple in Python and `Variable(x).And(Variable(y))` in C#.
  - In Python a multivector that is not a jet can be the left operand of an operator, as in `b ^ x`.
  - Where no derivative exists, C# throws `ArgumentException` or `InvalidOperationException`, and Python raises `ValueError` or `RuntimeError`.
- **Checks.** `python -m nuga.validations calculus` compares every rule with central differences of a 60-digit program, or with
  closed formulas. It also runs complex and multicomplex steps on formulas written for complex numbers, the identities of
  Hitzer's paper, a comparison of the two calculus layers, and dimensions up to 256.
  `tests/cross_language` compares the derivatives with those of C# to 1e-10.

## Version 0.6.2

- **Smallest number of reflections.** `similitude_from_isometry_matrix` used up to 2n reflections in indefinite and
  degenerate metrics. It now uses the smallest possible number, which is at most the dimension n. The only exception is a
  translation along a null direction in the signature (1, 1, 1), which needs four. In rare cases near a singular
  configuration the result has more than the smallest number, but at most n, because the shortest factorisation would be
  less accurate. The count exceeded n through rounding errors only for translations of a length near 1e6 (6 reflections in dimension 5 in
  two of 4,257 test matrices of the C# port).
- The new kernel (`kernels.reflections`, C# `IsometryReflectionFactorization`) is also more accurate for large boosts, and
  it accepts some isometries that the old one rejected. The Math Guide describes it in the section "Factorisation of
  isometries into reflections", and `tests/test_reflection_count.py` checks it.
- The normals differ from those of version 0.6.1, but their product is the same map. The normals of Python and C# can differ
  in the last digits, because the two use different Schur decompositions.
- `compose` still joins the lists of normals of its factors. To shorten a long product, call
  `similitude_from_isometry_matrix` with its matrix.

## Version 0.6.1

- `reflect_in_hyper_plane`, `project_on_hyper_plane` and `subtract_normal_component` failed
  with a `TypeError` for blades of a Grassmann space. They work again, and `tests/test_accuracy.py` checks them.
- NuGA.NET changed `EuclideanRotationFromQuaternion3D` of its geometry classes to the sign convention of
  `LinFloat64Quaternion`, `cos(θ/2) - sin(θ/2)·n`. In Python a plain `(w, x, y, z)` array keeps the common convention with
  `+sin(θ/2)·n`, and a `nuga.linalg.Quaternion` object is converted, so no Python call changes.

## Synchronisation with NuGA.NET (0.6.0)

This section describes the step from 0.5.0 to 0.6.0. NuGApy was compared member by member with NuGA.NET of
23 December 2026, and features were copied in both directions. The older sections below describe the first port; where
they differ from this section, this section is right.

### From C# to Python

- **Accuracy of the quadratic spaces.** `kernels.determinants.DeterminantData` (mantissa plus exponent) replaces sums of
  logarithms. Reciprocal frames, projections near the radical, `decompose`, frame isometries and `align_bases` no longer
  square the condition number. Logarithms of rotations come from the invariant planes (`kernels.orthogonal`), and those
  of small isometries and boosts have closed forms. Rounds and tangents far from the origin keep their centre and radius
  (`geometry._rounds`). `tests/test_accuracy.py` holds one test for each fix.
- **Weights of frame alignment.** The Euclidean members now minimise `Σ wᵢ |R aᵢ - bᵢ|²`, as in C#. Version 0.5.0 used
  `wᵢ²`, so weighted results change.
- **`nuga.algebra`** (C# `GeometricAlgebra`) replaces `nuga.clifford`, which was an independent dense toolkit. The old
  module is now an alias that issues a `DeprecationWarning`. All old names still exist.
- **`nuga.symmetry`** (C# `SymmetryOperators`).
- **`nuga.linalg`** (from C# `LinearAlgebra`): quaternions, dual quaternions, planar rotations, hyperplane reflections,
  directional scalings, and sequences of them. NumPy and SciPy already cover the vectors, matrices and SVD.
- **`nuga.spaces.basis_specs`** (C# `QuadraticSpaceBasisSpecs`): labels of display bases, text and LaTeX.

### From Python to C#

Full multivectors in a metric that is not diagonal, and the conversions between them and subspaces, bivectors and
similitudes; `Signature` and uniform signature factories; public coordinate maps of the Witt space; frame isometries of
degenerate metrics; the `O(n³)` spectral decomposition of a bivector into commuting blades; the accuracy warning; and
argument checks. `REVIEW_NOTES.md` of NuGA.NET has the list.

### Differences that remain on purpose

- The complement of a blade of full grade: C# returns a scalar with the weight that the caller gives, Python multiplies
  it by the sign of the determinant of the basis.
- `a.then(b)` applies `a` first. It is C# `b.Concatenate(a)`.
- `nuga.linalg.Quaternion` uses the C# convention with the vector part `-sin(θ/2)·n`. The geometry classes read a plain
  `(w, x, y, z)` array with `+sin(θ/2)·n`, as before, and convert `Quaternion` objects. The C# geometry classes take a
  `LinFloat64Quaternion`, in its own convention, since 23 December 2026.
- All signals have shape `(T, N)`, time first. The C# folders `TimeFrequency` and `Nonlinear` use `N × T`. The C# classes
  `PeriodicVectorSignal` and `PhasorVector` are plain arrays here.
- One `Multivector` class covers all grades. C# has separate classes for scalars, vectors, bivectors, higher grades and
  graded or uniform multivectors.

### Not ported

- `GeometricAlgebra`: `Combinations`, the legacy `Structures`, `GuidedBinaryTraversal`, `Ega2Multivector` and the
  experimental helpers of `Bivector4DGeodesicRotation`. They serve the C# code generators or repeat other members.
- `SymmetryOperators`: the console walkthroughs and the factories of the paper examples. The numbers of the paper are
  checked in `tests/symmetry`.
- `LinearAlgebra`: vector, matrix and tuple types, sparse maps and `SafeSvd`.

### How the two libraries are compared

`tests/cross_language/reference-values.json` holds inputs and the results of NuGA.NET for the five space families,
conformal rounds, multivectors, quaternions, dual quaternions and symmetry operators. The same file is in the test
project of NuGA.NET. Python must agree to 1e-10, C# to 1e-11. To renew it, run the C# test `ReferenceValueTests` with the
environment variable `NUGA_WRITE_REFERENCE=1` and copy the file.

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

1. ~~**Complement, k = n**~~ (resolved in the post-review fixes). The library now returns
   `w·sign(det B)` for a full-grade blade, which is what the test's reference expects, so the line
   passes and is no longer allow-listed.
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
   Post-review: a stalled iterate that already is a metric isometry (to the metric check tolerance) is
   now accepted, which removes the fallback for the κ = 1e3 spaces; the remaining fallback warns
   (`NumericalAccuracyWarning`) when its result is not a metric isometry. The line no longer occurs at
   n = 2..6 with 20 trials and is no longer allow-listed.
7. **Metric principal angles** (Sylvester κ = 1e3 spaces). Angles that should be 0 come out at
   ~2e-12 = κ·ε above the test's 1e-8 floor; the port of `GetPrincipalAngles` is line for line.
8. **Commuting frame bivectors** (Canonical, degenerate metric, rare). `NullBlockPlanes` splits the
   radical–radical remainder of C into its own plane, so a 3-plane bivector at n = 6 can come back
   as 4 blades and trips the test's "blade count <= n/2" check. Post-review: non-degenerate
   metrics use the spectral decomposition below and no longer fail; degenerate indefinite metrics
   (for example Witt-ordered (2, 2, 2) at n = 6) still can, and now issue `NumericalAccuracyWarning`.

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
- Determinants are `DeterminantData` objects that unpack as `(sign, log_abs, value)`.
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

## Post-review fixes (0.5.0 review, 2026-12-13)

The review (`reviews/nugapy-0.5.0/NuGApy_0.5.0_review.md`, item numbers below) found that a batch of
edits tagged `A1`..`A32` in code comments had been made after the recorded validation runs. They are
listed first; then the changes made in response to the review.

### Edits tagged A1..A32 in the source

| Tag | Where | Change |
|---|---|---|
| A1 | `spaces/quadratic.py`, `spaces/grassmann.py` | `similitude_from_bivector(b, s)` honours the scaling factor (the quadratic version raised `TypeError`; fixed below) |
| A2 | `subspaces/grassmann.py` | singular-matrix test uses the zero tolerance |
| A3 | `spaces/quadratic_base.py` | out-of-range basis indices raise `IndexError`, as in Grassmann |
| A4 | `spaces/euclidean.py`, `spaces/canonical.py` | vectors are dimension-checked, not broadcast |
| A5 | `spaces/sylvester.py` | `semi_euclidean` requires p, q ≥ 1, as Canonical does |
| A6 | `spaces/canonical.py` | `is_same_metric` compares the metric matrices numerically |
| A7 | `spaces/quadratic_base.py` | optimal-frame inputs are validated before the Newton work |
| A8 | `spaces/sylvester.py` | column signs of the orthogonal frame are normalised unconditionally |
| A9 | `spaces/grassmann.py` | `is_pseudo_euclidean` is true, as in C# |
| A11, A12 | `bivectors/*.py` | operands are checked first, against the metric and not only the dimension |
| A13 | `similitudes/quadratic.py` | a definite rotor must also lie in the identity component |
| A14, A15, A21 | `geometry/canonical_cga.py` | argument checks and error messages aligned with Witt |
| A19 | `geometry/canonical_cga.py`, `geometry/witt_cga.py` | `ipns_flat_from_normal` offset every hyperplane (regression; reverted below) |
| A16 | `geometry/canonical_cga.py` | 3D-only versors check the dimension first |
| A20 | `geometry/canonical_cga.py` | grade 1 is tested first in blade classification |
| A22, A27 | `subspaces/*.py` | complement of a full-grade blade (orientation dropped; fixed below) |
| A24 | `subspaces/grassmann.py` | residual-based principal sine |
| A26 | `bivectors/canonical.py` | no overflow of θ² for huge angles |
| A28 | `geometry/canonical_cga.py`, `converters/witt_metric.py` | one shared `INV_SQRT2` constant |
| A32 | `subspaces/quadratic.py` | metric principal angles are returned sorted |

Tags A10, A17, A18, A23, A25 and A29–A31 have no comment left in the source.

### Correctness fixes

- **`ipns_flat_from_normal`** (review item 1, regression A19): only the first normal hyperplane is
  offset again, so the signed distance is the distance along `n₁` (API and Math Guides). This fixes
  the four failing `test_cga_accuracy_evaluators` cases.
- **`similitude_from_bivector(bivector, s)`** (item 2): works in every family; it checks that the
  bivector belongs to a space with the same metric and that `s` is finite, then builds the rotor
  from the coefficient matrix and applies `s`. The docstring of `similitude_from_bivector_matrix`
  states that it takes the isometry generator `L = C·M` (item 10; the C# naming is kept).
- **Optimal frame isometry/rotation on degenerate metrics** (item 3): the metric is diagonalised as
  `T = [√|d_N| V_Nᵀ; V_Rᵀ]`; the non-degenerate block is solved in the canonical space of that
  signature, and the radical rows get the identity plus the minimum-norm correction that maps the
  frame. The result is a metric isometry (errors 1e-15..1e-14 for n = 3..64), where the old code
  returned a Euclidean rotation (isometry error O(1)). The Newton path accepts a stalled iterate that
  is already a metric isometry and warns when it falls back to a non-isometry (item 6 above).
- **Commuting bivector decomposition** (items 4 and 13): for non-degenerate metrics the canonical
  bivector now decomposes through the M-self-adjoint operator `S = L²`, `L = C·M`. An ordered real
  Schur form separates the generalised kernel; on its M-orthogonal complement the eigenvalues of S
  are grouped (real pairs and complex quadruples), and each real group is split into M-orthogonal
  invariant planes `[v, L·v]`. The blades commute exactly when such planes exist: always for
  Euclidean and Lorentzian signatures (checked to n = 128), not for split signatures whose L has
  complex eigenvalue quadruples. In that case no real commuting simple decomposition exists, and the
  library returns a non-commuting decomposition that still sums to the bivector and issues
  `NumericalAccuracyWarning`. The old power-iteration path normalises S by σ₁ (it overflowed at
  n = 256 on degenerate metrics) and remains the fallback for degenerate metrics; it also warns. The
  commutation check is O(n) per pair of blades. Decomposition at n = 256 takes 1.4–1.6 s (was 35 s).
- **`CanonicalQuadraticSpace.canonical(η)`** (item 5): raises `ValueError` unless every entry is −1,
  0 or +1 (the same contract as `SylvesterQuadraticSpace.diagonal`, which already rescales).
- **Complement of a full-grade blade** (item 6): returns `scalar(s·sign(det B))`, so the orientation is
  kept as for k < n. `quadratic_subspace_suite.run_complement_reference` expects the same.
- **Overflow** (item 8): `exp_as_matrix` raises `OverflowError` when the rotor is not finite
  (rapidity ≳ 710); the reflection factorisation raises a `RuntimeError` that names the condition
  number when neither reflection is usable and `max|a|²·ε > 1`, instead of a misleading "null
  direction" error.
- **`decode_opns_blade_cga_attitude`** (found by the new `api-coverage` suite): dispatches to the
  per-kind decoders, as `decode_ipns_blade_cga_attitude` does. It returned the raw contractions, with
  the wrong sign for odd grades and the `e_o` part left in for rounds and tangents.

### API consistency (item 9 and the API section of the review)

- `signature` = (p, q, r) on every space (Euclidean, Canonical, Sylvester, Witt), with the
  metric-invariant predicates `has_minkowski_signature` (q = 1, r = 0) and `has_galilean_signature`
  (q = 0, r = 1). `is_minkowski` keeps its C# meaning, which depends on the layout (false for
  `WittQuadraticSpace.minkowski(n)`).
- Factories on every indefinite family: `anti_euclidean`, `minkowski`, `lorentzian`,
  `semi_euclidean(p, q)` and `from_signature(p, q, r)` (Witt requires r = 0). They agree on the
  signature across families: `minkowski` is (n − 1, 1), `lorentzian` is (1, n − 1).
- Sylvester gained `to_canonical_space()`, `canonical_space` and `map_*_to/from_canonical`; Witt
  gained `base_metric_space` and `map_*_to/from_base_space`. Both names now exist on both families.
- New `NumericalAccuracyWarning` (a `RuntimeWarning`, exported from `nuga`) for results that are
  returned although they do not meet their contract to the usual tolerance.

### Efficiency (items 11, 12, 14, 15; results are bit-identical)

The kernels below keep the C# summation order exactly; 503 bit-identity checks of old against new
kernels (n = 2..64, all metric kinds) found no difference.

- `kernels/accuracy.py` `map_columns`: compensated sums vectorised across columns (one Python loop
  over rows per reflection instead of rows × columns). `get_isometry_matrix` at n = 256: 0.6–0.8 s
  (was 9–17 s). The dead duplicate update in `map_bivector` is removed.
- `kernels/reflections.py` `apply_reflection`: vectorised across columns; factorisation at n = 256
  0.2–0.3 s (was 3–13 s).
- `kernels/utils.py` `lane_dot_matrix`: the C# four-lane dot product for all pairs of columns,
  accumulated as k × k lane matrices (O(k²) memory instead of k × k × n). Used by `symmetric_gram`,
  `cross_product`, `symmetric_congruence_lane`, `symmetric_multiply` and the metric Gram checks;
  `get_metric_gram_matrix` at n = 256 takes 0.02 s (was 1 s).

### Accepted as documented trade-offs

- **Reflection count** (item 7): resolved in version 0.6.2, where a similitude from a matrix has at most n
  reflections. The `large-dimensions` suite checks this.
- `GrassmannBivector.norm_squared` keeps the compensated `dot2` over the n² coefficients.
- `CanonicalSubspace` keeps its CGA helper methods (C# API).

### New validation suites

- `api-coverage` (`validations/api_coverage.py`, `tests/validations/test_api_coverage.py`): about
  9,200 checks at n = 2..6 of the members that no ported C# validation runs: the Grassmann-style
  space predicates, `bivector()`, `similitude_from_bivector*`, the `to_*_space` conversions and
  coordinate maps, factory and signature agreement across families, type closure, principal-angle
  extremes, `align_with_*`, `get_euclidean_rejection_basis`, full-grade complements, the four
  converters, every `GrassmannBivector` and `AffineSubspace` member, the `PGaGeometricSpace`
  elements and versors (checked against Euclidean rigid motions), every CGA `decode_*`,
  `normalize_*` and `is_same_*` member, and regression checks for the fixes above. Each check
  compares with an independent NumPy/SciPy reference or a closed form.
- `large-dimensions` (`validations/large_dimensions.py`): the core pipeline (inner products,
  projections, products, intersections, complements, exp/log, decomposition, similitudes, optimal
  isometries) for eight metric configurations at n = 2, 3, 4, 5, 8, 16, 32, 64, 128, 256. All pass;
  the worst relative error at n = 256 is about 3e-13. `pytest` runs n ≤ 32; the full range is
  `python -m nuga.validations large-dimensions --max 256 --trials 1` (a few minutes).

## Assumptions to confirm

- Tolerance defaults (GAFL source not in the folder): zero 1e-12, geometric 1e-9,
  equivalence 1e-10, convergence 1e-13, rank 1e-10, metric check max(geometric, 64 n eps).
- GAFL helpers re-implemented, not ported: AlignOrthonormalFrame (Procrustes inside the span),
  GetOptimalEuclideanSubspaceRotationMatrix (direct rotation through principal planes),
  EuclideanPrincipalAngles (Björck–Golub cos/sin), LogOfOrthogonal (now ported, see `kernels.orthogonal`), ExpViaPade
  (scipy expm), the Witt skew projection above.
- XGa multivector conversions (ToVGa*, ToXGa*): see `nuga.algebra.from_subspace` and its relatives. The LinFloat64Vector2D/3D/4D overloads of
  the geometry classes take plain arrays.
- GAFL `GetMathNetRealVector(n, scale)` is taken to draw each entry uniformly from [−scale, scale]
  (`cga_common.CgaRandom`); the geometry evaluators normalize such vectors themselves where it matters.
