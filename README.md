# NuGApy (`nuga`)

**Numerical geometric algebra for Python — over real quadratic spaces of *any* signature.**

![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)
![NumPy + SciPy](https://img.shields.io/badge/built%20on-NumPy%20%2B%20SciPy-9C27B0)
![License](https://img.shields.io/badge/license-MIT-green)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25012349.svg)](https://doi.org/10.5281/zenodo.25012349)
![Last commit](https://img.shields.io/github/last-commit/ga-explorer/NuGApy)
![Repo size](https://img.shields.io/github/repo-size/ga-explorer/NuGApy)

NuGApy is a Python library for numerical geometric algebra over real quadratic
spaces — Euclidean and anti-Euclidean, but also Lorentzian, Galilean, and fully
degenerate metrics. On top of the quadratic spaces it builds projective
geometric algebra (PGA), conformal geometric algebra (CGA) in two coordinate
layouts, and affine subspaces. It also has full multivectors in any metric,
operators that commute with a symmetry group, quaternions and dual
quaternions, and exact derivatives of functions of all these objects. It is a faithful port of the C# library NuGA.NET ([GeometricAlgebraFulcrumLib](https://github.com/ga-explorer/GeometricAlgebraFulcrumLib))
to NumPy and SciPy, and every class family is validated by Python ports of the
original C# accuracy evaluators.

## What's new in v0.11.0

- **Robust updates.** A robust loss gives wrong measurements a small weight:
  pass `loss=HuberLoss()` (wrong values are rare) or `loss=StudentTLoss()`
  (they are common) to any filter update, optionally per group of measurements.
- **Unknown noise.** `NoiseEstimate` learns the process and measurement noise
  while the filter runs, and `fit_noise` finds the most likely noise for
  recorded data. See [Wrong measurements and unknown noise](#wrong-measurements-and-unknown-noise).
- **Fixes.** A direction that no sensor had shown yet could get a wrong
  covariance from an unknown start (a deviation of 2.0 in place of 0.16 in one
  example), and the smoother stopped beside the most probable path when the
  noise of a step depends on the state (up to 0.03 in the test cases).
- All of it is new in NuGApy and NuGA.NET at the same time, and
  `tests/cross_language` compares the two libraries to a relative error of
  1e-10.

See the [release notes](https://github.com/ga-explorer/NuGApy/releases) for the
full changelog since 0.5.0 — full multivectors (`nuga.algebra`, 0.6.0),
geometric calculus (0.7.0/0.8.0), estimation (0.8.0), Kalman filtering
(0.9.0), and symmetric systems (0.10.0).

## Why NuGApy?

- **Arbitrary signature, degeneracy included.** Work in the metric your problem
  actually lives in — Euclidean `R^n`, Minkowski `R^{3,1}`, the degenerate
  Galilean metric of PGA, or any symmetric, possibly singular metric matrix
  `M`. Null directions, semi-Euclidean and Galilean signatures are
  first-class citizens, not error cases.
- **Numerics first.** Every algorithm carries its numerical tolerance and its
  leading computational cost. The accuracy-critical kernels (dot products,
  sums, norms) are compensated and error-free, built on `math.fma`, and were
  benchmarked against double-double oracle implementations.
- **Two coordinate layouts for CGA.** Conformal geometry works both in the
  canonical layout (`e_1..e_n, e_+, e_-`) and the Witt layout
  (`e_o, -e_inf, e_1..e_n`), with validated conversions between them.
- **Factored and full representations.** Blades and versors are stored in factored
  form, which scales to hundreds of dimensions. When you need sums of different
  grades, `nuga.algebra` has sparse multivectors in the same metric and the same
  coordinates, and converts both ways.
- **Derivatives included.** `nuga.calculus` differentiates functions of multivectors, blades,
  bivectors and similitudes with exact rules, not with finite differences. The same rates pass
  through the CGA and PGA classes, and `nuga.estimation` fits motors, planes and spheres to data.
- **Uncertainty included.** `nuga.filtering` has Kalman filters whose state is a motor, an extended pose, a subspace,
  a circle or a vector, with square-root covariances and smoothers.
- **Validated, not just tested.** The `python -m nuga.validations` runner
  ports the complete C# validation suites: every space, blade, bivector, and
  similitude family, the converters, and all five geometry validators.
- **Checked against C#.** `tests/cross_language` compares the results with reference
  values that NuGA.NET computed, to a relative error of 1e-10.
- **Documented in depth.** A 68-page mathematical reference and a 153-page API
  guide ship with the library (AsciiDoc, HTML and PDF), plus an executable
  tutorial notebook.

## The space families

Five interlocking families cover every real quadratic space, each with its
space, subspace (blade), bivector and similitude classes:

| Family | Metric | Space class | Validated by (`nuga.validations.*`) |
|---|---|---|---|
| Grassmann | identity; the Euclidean engine behind the rest | `GrassmannSpace` | `grassmann` |
| Euclidean | identity | `EuclideanQuadraticSpace` | `euclidean_{space,subspace,bivector,similitude}` |
| Canonical | diagonal η ∈ {−1, 0, +1}ⁿ (degenerate allowed) | `CanonicalQuadraticSpace` | `canonical_{space,subspace,bivector,similitude}` |
| Sylvester | general symmetric M = Q·diag(s⊙η)·Qᵀ | `SylvesterQuadraticSpace` | `sylvester_{space,subspace,bivector,similitude}` |
| Witt | signature (p, q) as null pairs + definite tail | `WittQuadraticSpace` | `witt_{space,subspace,bivector,similitude}` |

The companion classes follow the same naming — `WittSubspace`, `WittBivector`,
`WittSimilitude`, … — and all twenty classes are importable from `nuga`
directly, with lazy imports so `import nuga` stays cheap.

## Quick example

A Minkowski space, a bivector exponential, and back again:

```python
import numpy as np
from nuga import WittQuadraticSpace, SylvesterQuadraticSpace

space = WittQuadraticSpace.minkowski(4)          # signature (3, 1): one null pair + 2 tail axes
rng = np.random.default_rng(1)

b = space.random_bivector(rng)
r = b.exp_as_matrix()                            # rotor matrix exp(C·M)
space.is_metric_isometry(r)                      # True
space.bivector_from_rotor_matrix(r)              # principal logarithm, back to b

rotor = space.similitude_from_bivector_coefficients_matrix(0.3 * b.coefficients_matrix)
rotor.get_reflection_vectors_matrix()            # its reflection normals

same_metric = space.to_sylvester_space()         # the same metric as a Sylvester space
np.allclose(same_metric.metric_matrix, space.metric_matrix)  # True
```

Conformal geometry in the Witt layout — encode a sphere, move it, decode it:

```python
from nuga.geometry import CanonicalCGaGeometricSpace, WittCGaGeometricSpace

cga = WittCGaGeometricSpace.create(3)            # or CanonicalCGaGeometricSpace.create(3)
sphere = cga.ipns_hyper_sphere([1.0, 2.0, 0.0], 4.0)
cga.decode_ipns_blade(sphere).center             # array([1., 2., 0.])
cga.ipns_round_contains_point(sphere, [3.0, 2.0, 0.0])   # True
moved = cga.translation([0.0, 0.0, 5.0]).map_subspace(sphere)
cga.decode_ipns_blade(moved).center              # array([1., 2., 5.])
```

## Geometry on top: PGA, CGA, and affine subspaces

The `nuga.geometry` package builds Euclidean geometry over the quadratic
spaces:

- **Affine subspaces** — points, lines, planes and their kin, with distances
  and containment.
- **Projective geometric algebra (PGA)** over the Galilean metric — motors,
  and the Euclidean subgroup of the versor group.
- **Conformal geometric algebra (CGA)** in both a canonical and a Witt layout
  — encoders for directions, flats, tangents and rounds (OPNS and IPNS),
  classification and decoding, blade conversions, containment and distances,
  and the full conformal versor set: translations, rotations, scalings,
  inversions, reflections, and loxodromic maps.

## Full multivectors, symmetry operators, and rigid motions

```python
import numpy as np
from nuga import GeometricAlgebra, Quaternion, DualQuaternion, WittQuadraticSpace, symmetry
from nuga.algebra import Rotor, from_subspace
from nuga.symmetry.groups import cyclic_channel_shift

ga = GeometricAlgebra.euclidean(3)
a, b = ga.vector(1, 2, 0), ga.vector(0, 1, 3)
a * b                                            # 2 + e01 + 3 e02 + 6 e12
(1 + ga.pseudoscalar()).inverse()                # 0.5 - 0.5 e012
Rotor.from_bivector(0.3 * (a ^ b))(a)            # exp(B/2) a exp(-B/2)

witt = WittQuadraticSpace.from_signature(2, 1)   # a metric that is not diagonal
alg = GeometricAlgebra.from_space(witt)
alg.vector_term(0) * alg.vector_term(1)          # 1 + e01
from_subspace(witt.random_subspace(2, np.random.default_rng(1)), alg)

z = np.array([[2.0, 0.5, 0.4], [0.4, 2.0, 0.5], [0.5, 0.4, 2.2]])
symmetry.rho(z, cyclic_channel_shift(3))         # distance from the balanced (circulant) operators

end = DualQuaternion.motion([0, 0, 2.0], Quaternion.from_axis_angle([0, 0, 1], np.pi / 2))
DualQuaternion.identity().sclerp(end, 0.5).transform_points([1.0, 0, 0])   # half of the screw motion
```

| Package | Contents | C# counterpart |
|---|---|---|
| `nuga.algebra` | sparse multivectors in any metric, products, rotors, versors, outermorphisms, frames, conversions to and from the space families | `NuGA.NET.GeometricAlgebra` |
| `nuga.symmetry` | operator classes, group averages, sequence and Fourier transforms, polarization, steered convolutions, passivity, modes of any group, stability margins | `NuGA.NET.SymmetryOperators` |
| `nuga.linalg` | quaternions, dual quaternions, maps stored by planes and directions | `NuGA.NET.LinearAlgebra` |

`nuga.algebra` replaces the module `nuga.clifford` of version 0.5.0. The old
imports still work and issue a `DeprecationWarning`.

## Geometric calculus

`nuga.calculus` differentiates functions of multivectors and k-vectors, to any order.
`nuga.calculus.spaces` differentiates functions of vectors, bivectors, blades and
similitudes, in all five families of spaces. You write the function with the usual methods.
The first derivatives are exact up to rounding, and there is no step size to choose.

```python
import numpy as np
from nuga import EuclideanQuadraticSpace, GeometricAlgebra
from nuga import calculus as gc
from nuga.calculus import spaces as qc

ga = GeometricAlgebra.euclidean(3)
x, a = ga.vector(1, 2, 3), ga.vector(0, 1, 0)
gc.differential(lambda y: y * y, x, a)               # 2 a·x = 4
gc.gradient(lambda y: gc.log(y.norm()), x)           # x / x²

space = EuclideanQuadraticSpace.euclidean(3)
p = np.array([1.0, 2.0, 3.0])
spin = space.bivector_from_outer_product([1, 0, 0], [0, 0, 1])
qc.differential(lambda b: b.exp().map_vector(p), 0.5 * spin, spin)   # velocity of a rotated point

plane = space.subspace(np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))
qc.gradient(lambda u: u.project_vector(p).norm_squared(), plane)     # rate of steepest ascent
```

The multivector derivative, divergence, curl, Laplacian, adjoint and Jacobian matrix are
included. Second derivatives in `nuga.calculus.spaces` are differences of exact first
derivatives, with about 10 correct digits. The Math Guide derives the rules, and
the validation suites `calculus` and `geometry-calculus` check them.

Version 0.8.0 builds on these derivatives:

| Task | Where |
|---|---|
| Rates of points, lines, planes, circles and spheres in CGA and PGA, and velocities of moving bodies | the methods of `nuga.geometry` accept arguments with rates; `decode_motion`, `get_velocity` |
| Fits of motors, similarities and conformal maps; best lines, planes and spheres, with derivatives by the data | `nuga.estimation` |
| Shortest paths between subspaces, parallel transport, and how many digits exp and log can lose | `nuga.calculus.spaces` |
| Curved surfaces: covariant derivatives, shape operator, curvature | `nuga.calculus.VectorManifold` |

```python
from nuga.calculus import ScalarJet
from nuga.estimation import TransformationFit
from nuga.geometry import PGaGeometricSpace

pga = PGaGeometricSpace.create(3)
# A body on a screw with the axis z. It turns at 2 rad/s and is now at the angle 0.8.
motor = pga.screw_motion_3d(np.zeros(3), np.array([0, 0, 1.0]), ScalarJet.from_rates(0.8, [2.0]), 0.3)
pga.get_velocity(motor).angular_velocity                                  # [0, 0, 2]

points = np.random.default_rng(1).normal(size=(10, 3))
moved = np.array([pga.decode_point(motor.value.map_subspace(pga.point(p))) for p in points])
fit = TransformationFit(pga, "rigid").points(points, moved)               # the motor again
pga.decode_motion(fit.transformation).rotation
```

## Kalman filters

`nuga.filtering` (new in 0.9.0) estimates moving objects from measurements with errors. The uncertainty of a motor is a
covariance of bivectors, so every estimate is again a motor.

| State | Class |
|---|---|
| Vector with linear functions; exact measurements and an unknown start are allowed | `LinearKalmanFilter` |
| Rotation, rigid motion or similarity, from points, directions, lines, planes, spheres or poses | `MotorFilter` |
| Rotation, velocity, position, landmarks and sensor errors of a body with an inertial sensor | `InertialFilter` |
| Subspace that turns; circle or sphere | `SubspaceMotionFilter`, `RoundFilter` |
| Large linear system with a symmetry | `SymmetricKalmanFilter` |
| Sequences, harmonics and frequency of a polyphase signal | `PolyphaseTracker` |
| System that is constant in a turning frame, such as a salient machine | `RotatingFrameFilter` |
| Your own state and functions | `KalmanFilter` |

```python
from nuga.filtering import Gaussian, MotorFilter, MotorStates

poses = MotorStates(PGaGeometricSpace.create(3))
start = poses.encode(np.eye(3), np.zeros(3))
f = MotorFilter(Gaussian(poses, start, poses.covariance_of(1.0, 0.7)))       # deviations: length 1, angles 0.7

marks = np.array([[4.0, 0, 0], [0, 5, 0], [0, 0, 3], [-3, 2, 1]])            # known points of the world
f.update(f.measurements.points(marks, marks - [1.0, 0, 0], 0.01))            # where the body sees them, variance 0.01
f.predict_velocity(poses.change_of([0.5, 0, 0], [0, 0, 0.3]), 1.0, poses.covariance_of(0.02, 0.02))
f.update(f.measurements.points(marks[:1], [[2.4, -0.8, 0.0]], 0.01), gate=0.999)       # ignored if it is an outlier
rotation, position, _ = poses.decode(f.mean)
f.covariance.deviations                                                      # of the position, then of the angles
f.smooth()                                                                   # the path, given all measurements
```

`FilterStep` computes the steady state of a linear filter, and `simulate` tests whether the errors of a filter have the
covariance that it estimates. `python -m nuga.validations filtering` runs this test for all filters.

### Wrong measurements and unknown noise

New in 0.11.0. A robust loss gives wrong measurements a small weight, and a `NoiseEstimate` replaces a noise covariance that
you do not know.

```python
from nuga.filtering import Covariance, LinearKalmanFilter, NoiseEstimate, StudentTLoss, fit_noise

rng = np.random.default_rng(1)
time = 0.1 * np.arange(400)
measured = np.column_stack([np.sin(time), np.sin(time)]) + 0.1 * rng.normal(size=(400, 2))     # two sensors
measured[rng.random((400, 2)) < 0.05] += 3.0                                 # 5% of the values are wrong
step, push = [[1, 0.1], [0, 1]], [[0.005], [0.1]]                            # position and velocity, random acceleration

def run():
    f = LinearKalmanFilter([0, 0], Covariance.unknown_in(2))
    for z in measured:
        f.predict(step, q, noise_matrix=push)
        f.update(z, [[1, 0], [1, 0]], r, loss=StudentTLoss(), group_size=1)  # each sensor has its own weight
    return f

q, r = NoiseEstimate(1.0), NoiseEstimate([1.0, 1.0], "diagonal")             # first guesses
run()                                                                        # the estimates learn while the filter runs
fit_noise(run, [q, r])                                                       # or: the most likely noise for recorded data
np.sqrt(np.diag(r.matrix))                                                   # 0.10 and 0.12; the true value is 0.10
```

With Student's t distribution, `r` is the scale matrix of the errors, not their covariance. Use
`HuberLoss()` if wrong values are rare, and `StudentTLoss()` if they are common.

## Symmetric systems and signals

New in 0.10.0. If a system does not change when its channels change places, its filters, covariances and stability tests
split into small independent parts, the modes of the symmetry group.

| Task | Use |
|---|---|
| Modes of any group, with type and multiplicity | `symmetry.ModeDecomposition` |
| Filter and steady state with one small problem for each mode | `SymmetricKalmanFilter`, `symmetric_steady_state` |
| Does a covariance have a symmetry? A better estimate from few samples | `symmetry_shares`, `symmetry_test`, `estimate_symmetric_covariance` |
| Axes, plane and direction of an ellipse with errors | `UncertainEllipse` |
| Wiener filters, and the frequency response of a Kalman filter | `wiener_filter`, `SteadyResponse` |
| Passivity and the safe unbalance, without a grid of frequencies | `symmetry.StateSpaceModel`, `symmetry.StabilityMargin` |
| Errors of a pose that the symmetry of the markers makes independent | `PoseSymmetry` |
| Best linear part of a function, with its distortion | `Gaussian.best_linear_part` |

```python
from nuga.filtering import PolyphaseTracker, UncertainEllipse

time = np.arange(400) / 2000                                                 # phase a falls to 40% at 0.1 s
size = np.where(time[:, None] >= 0.1, [0.4, 1.0, 1.0], 1.0)
volts = size * np.cos(2 * np.pi * (50 * time[:, None] - np.arange(3) / 3))
volts += 0.05 * np.random.default_rng(1).normal(size=volts.shape)

tracker = PolyphaseTracker(2000, 50, noise=0.0025, amplitude_noise=1.0)
live = tracker.track(volts)                                                  # after each sample
later = tracker.smooth()                                                     # with all samples
later[300].amplitudes                                                        # zero, negative and positive sequence: 0.2, 0.2, 0.8
live[300].amplitude_deviations[2]                                            # 0.045
UncertainEllipse(*later[300].phase_phasors())                                # semi-axes, plane and direction with errors

symmetry.StabilityMargin([[-1, 20], [0, -1]]).margin                         # 0.05, but the eigenvalues are at -1
```

## Comparison with related multiplicative implementations

NuGApy's core idea is a development of Chapter 5 of Daniel Fontijne's 2007 PhD
thesis, *Efficient Implementation of Geometric Algebra*
([pure.uva.nl](https://pure.uva.nl/ws/files/4375498/52687_fontijne.pdf)):
represent blades and versors by their factors — a scalar plus an `n × k`
matrix — so that storage is `O(n²)` and products cost `O(n³)`, with standard
linear algebra (QR, SVD, eigendecomposition) as the engine. Besides NuGApy,
only two other roughly similar implementations exist:
[TbGAL](https://github.com/Prograf-UFF/TbGAL) and
[GeometricAlgebra.jl](https://github.com/velexi-research/GeometricAlgebra.jl).
This section compares all four.

### At a glance

| | Fontijne Ch. 5 | TbGAL | GeometricAlgebra.jl | NuGApy |
|---|---|---|---|---|
| Origin | 2007 PhD thesis, ch. 5 | 2020, *Adv. Appl. Cliff. Algebras* ([DOI](https://doi.org/10.1007/s00006-020-1053-1)) | 2022, Velexi Research (v0.1.1) | 2026, v0.11.0 |
| Language | Java (Colt, a LAPACK port) | C++17 templates + optional Python front-end (Eigen) | Julia | Python (NumPy + SciPy) |
| License | research prototype | GPL-3.0 | Apache-2.0 | MIT |
| Metrics | products and duals in general metric `M`; versor simplification only in `R^{n,0}`, `R^{0,n}`, `R^{n−1,1}`, `R^{1,n−1}` | non-degenerate diagonal `(p, q)`; predefined Euclidean, projective, spacetime and conformal models | Euclidean only (no metric parameter exists in the package) | any symmetric `M`, possibly singular — five families, degenerate metrics included |
| Blades | scalar + orthonormal factor matrix | `FactoredMultivector`, outer-product factored | orthonormal basis + signed volume | orthonormal frame + weight |
| Versors | scalar + factor matrix + simplification admin | `FactoredMultivector`, geometric-product factored | none | similitude: scale + reflection-normal matrix |
| Geometry layer | conformal model (one layout) | Euclidean, projective, spacetime, conformal models | none | affine subspaces, PGA (degenerate Galilean), CGA (canonical and Witt layouts) |
| Numerics | LAPACK; error analysis left as future work | Eigen; one global tolerance | Julia `LinearAlgebra` | compensated, error-free kernels (`math.fma`); per-algorithm tolerances and costs |
| High dimensions | tipping point over additive at ≈ 10-D | targets `n > 256` | no claim made | core pipeline validated to `n = 256` |

### The foundation: Fontijne, Chapter 5 (2007)

Chapter 5, *Implementation of Geometric Algebra on a Multiplicative Basis*,
established the multiplicative method. A blade is a scalar magnitude plus an
`n × k` matrix whose columns form an orthonormal factorization (in a Euclidean
metric); a versor is a scalar plus a matrix of unit factors, carrying extra
administration (`O`, `W`, `M_F`) for simplification. On this basis the chapter
gave algorithms for the outer product, the join (via SVD) and the meet, the
Euclidean and general-metric duals, the metric products (the left contraction
through its adjoint relation with the outer product), blade-preserving
addition, inverses, and outermorphisms; for the blade→versor conversion (the
eigendecomposition of the metric Gram matrix `Fᵀ M F`); for factor-by-factor
versor application through reflections; and — its hardest piece — the versor
simplification algorithm implementing the geometric product, of proven cost
`O(n³)` for diagonal metrics and `O(n⁴)` in general. The chapter proved the
`O(n²)` storage and `O(n³)` time bounds that make the method scale, located
the tipping point over additive implementations at around 10-D, and shipped as
the Java prototype *Gallant*.

The chapter also left open problems, stated plainly in its closing sections.
Versor simplification works only in `R^{n,0}`, `R^{0,n}`, `R^{n−1,1}` and
`R^{1,n−1}`; it fails in metrics such as `R^{4,2}`, where a versor can need
more than `n` factors (the chapter's Eq. 5.19 example). Exponentials are
limited to 2-blades with a scalar square, because arbitrary bivectors would
require versor addition, "nor do we expect that there is an efficient
algorithm for doing so". And the simplification algorithm was never given an
error analysis.

NuGApy keeps the chapter's representation and cost discipline — blades are
orthonormal frames with weights, every algorithm carries its tolerance and its
leading cost — but rebuilds the transformation machinery around the isometry
group and its Lie algebra instead of versor factorization. A bivector is
stored as its exactly skew-symmetric coefficient matrix `C` and acts through
the isometry generator `L = C·M`; its exponential is the matrix exponential
(with structured kernels for the diagonal and Witt metrics, and an overflow
guard), and the principal logarithm is the inverse map. This route works in
every metric family, degenerate ones included, and closes the two gaps the
chapter could not: arbitrary bivectors are exponentiated, and their
logarithms recovered, without versor addition or simplification. Similitude
composition remains simple factor concatenation, with on-demand normalization
and, in the identity component, the exp/log round trip as the reduced form.
The numerics the chapter left unanalyzed are compensated and error-free, and
are validated against double-double oracles.

### The closest sibling: TbGAL (2020)

TbGAL (Eduardo Vera Sousa and Leandro A. F. Fernandes,
*Advances in Applied Clifford Algebras* 30(2):75, 2020,
[DOI](https://doi.org/10.1007/s00006-020-1053-1)) is the closest sibling: a
C++17 template library with an optional Boost.Python front-end that unifies
blades and versors in one `FactoredMultivector` type — a scalar plus a factor
matrix, tagged by the factoring product (outer for blades, geometric for
versors). It is the one implementation that carries the chapter's hardest
piece forward: its geometric product performs Fontijne-style versor
simplification on the fly, maintaining the `M_F = Fᵀ M F` administration and
the reciprocal frame, and its blade→versor conversion uses the same
eigendecomposition of the metric Gram matrix (the chapter's Eq. 5.14
machinery). It targets `n > 256` with worst-case `1 + n²` coefficients per
blade or versor and `O(n³)` operations, is described in a published paper,
and is benchmarked in the related ga-benchmark project.

Relative to NuGApy its limits are: non-degenerate diagonal metrics only —
arbitrary `(p, q)` signatures plus predefined models, of which its
"projective" model is `R^{d+1}` with a *non-null* extra axis rather than the
degenerate Galilean metric of PGA; no degenerate or general symmetric `M`; no
meet or join in its documented operation set; no bivector exponentials or
logarithms; general blade addition throws `NotSupportedError` (only scalar
cases are handled); and the numerics are standard Eigen routines under one
global tolerance. Development stopped in 2022.

### The Julia package: GeometricAlgebra.jl (2022)

GeometricAlgebra.jl (Velexi Research, v0.1.1, May 2022) is the only other
multiplicative-representation package and, by its own account, the only
multiplicative, numerically focused one in the Julia ecosystem. A `Blade` is
an orthonormal basis plus a signed volume — Chapter 5's blade representation,
restricted to the Euclidean metric: no metric parameter appears anywhere in
the package, so all contractions, duals and projections are Euclidean. It
provides the wedge product, the left contraction, duals with respect to a
containing blade or the pseudoscalar, project/reject, inverses, and a
geometric product of blades whose result is an additive blade-list
`Multivector`; several multivector-level operations (the multivector ×
multivector product, the general blade sum) remained unimplemented at v0.1.1.
There are no versors, no transformations beyond project/reject, no
exponentials or logarithms, and no meet or join. Development stopped in
November 2022.

### Capability matrix

| Capability | Fontijne Ch. 5 (Gallant) | TbGAL | GeometricAlgebra.jl | NuGApy |
|---|---|---|---|---|
| Arbitrary symmetric metric `M` | products and duals in any `M`; simplification limited to four signatures | no — diagonal `(p, q)` only | no — Euclidean only | yes — any symmetric `M`, possibly singular |
| Degenerate metrics | no (simplification fails for ≥ 2-dimensional null subspaces) | no | no | yes — canonical zeros, singular Sylvester, Galilean PGA |
| Outer product | yes | yes | yes | yes, plus slerp and Karcher mean |
| Metric products (contractions) | left contraction via dual of outer product; others derived | `lcont`, `rcont`, `hip`, `sp`, `dot` | left contraction (Euclidean) | metric contractions per family |
| Dual | Euclidean and general-metric duals | `dual` / `undual` | w.r.t. a containing blade or the pseudoscalar (Euclidean) | dual / undual, plus Hodge data |
| Join and meet | join by SVD; meet via the join relation | not in the documented operation set | not provided | join and meet, plus containment, distances, angles |
| Blade addition | blade-preserving: same grade, meet of grade `k` or `k−1`; otherwise a blade list | scalar cases only; general case raises `NotSupportedError` | grade-1 pairs and pseudoscalars; general blade sum unimplemented at v0.1.1 | blade-preserving: same grade, parallel frames |
| Versor representation | factor matrix + `O`, `W`, `M_F` admin | geometric-product factored | none | similitude: scale + reflection normals |
| Versor composition (geometric product) | simplification, four signatures only | simplification updates, diagonal metrics | — (no versors) | factor concatenation + on-demand normalization; exp/log round trip in the identity component |
| Versor application (sandwich) | factor-by-factor reflections | even/odd versors, rotors | — | `map_subspace` / `map_vector` / `map_bivector` / `map_similitude` |
| Bivector exponential | 2-blades with scalar square only | not provided | not provided | arbitrary bivectors, any family — matrix exponential of `L = C·M` (structured kernels, overflow guard) |
| Bivector / rotor logarithm | not provided (future work) | not provided | not provided | principal logarithm; Cayley transform |
| Bivector eigenstructure | — | — | — | invariant and commuting subspaces, blade decomposition (all five families) |
| Cross-metric infrastructure | — | predefined model spaces | — | Witt/Sylvester/bilinear converters; bit-for-bit cross-representation validation |
| Numerical kernels | LAPACK via Colt; no error analysis | Eigen; one global tolerance | Julia `LinearAlgebra` | compensated, error-free (`math.fma`); per-algorithm tolerances |
| Validation | benchmarks vs the additive MV implementation | unit tests (Google Test, GATL) | CI + Codecov | pytest + the full `nuga.validations` suite (ported C# evaluators, double-double oracles) |
| Storage / time | `O(n²)`; `O(n³)` ops (geometric product `O(n⁴)` general, `O(n³)` diagonal) | `1 + n²` coefficients worst case; `O(n³)` ops | `O(n²)`; `O(n³)` products | `O(n²)`; `O(n³)` kernels; per-algorithm costs in the Math Guide |
| Documentation | thesis chapter | README + AACA paper | Documenter docs | ≈68-page Math Guide + ≈153-page API Guide + tutorial notebook |

### Where NuGApy stands

Within this family, NuGApy is the only implementation that runs over
arbitrary symmetric, possibly degenerate metrics; the only one that
exponentiates arbitrary bivectors and recovers their principal logarithms;
and the only one whose numerics are compensated, error-free, and validated
against double-double oracles. Its limits, in the family's own terms: the
factored classes keep to blade-preserving operations, the boundary that
Chapter 5 argued for when it wrote that "only 'blade-preserving' addition
should be allowed". Sums of different grades need `nuga.algebra`, whose cost
grows with the number of stored terms, up to `2ⁿ`. Similitude composition concatenates factors rather than
simplifying them, relying on on-demand normalization and the exp/log round
trip for a reduced form in the identity component.

## Installation

NuGApy requires **Python 3.13 or later** (the error-free kernels use
`math.fma`), with NumPy ≥ 1.24 and SciPy ≥ 1.11.

### macOS and Linux

```bash
git clone https://github.com/ga-explorer/NuGApy.git
cd NuGApy
python -m venv .venv
.venv/bin/pip install -e '.[test]'
```

Run the unit tests and the full validation suite:

```bash
.venv/bin/pytest                                              # unit tests + every evaluator at 4 trials
.venv/bin/python -m nuga.validations witt-space --trials 1000 --min 2 --max 12
.venv/bin/python -m nuga.validations all --trials 50 --min 2 --max 8
```

### Windows

#### Command Prompt (`cmd.exe`)

```cmd
git clone https://github.com/ga-explorer/NuGApy.git
cd NuGApy
python -m venv .venv
.venv\Scripts\pip install -e ".[test]"
```

Run the unit tests (plus every evaluator at 4 trials) and the full validation suite:

```cmd
.venv\Scripts\pytest
.venv\Scripts\python -m nuga.validations witt-space --trials 1000 --min 2 --max 12
.venv\Scripts\python -m nuga.validations all --trials 50 --min 2 --max 8
```

#### PowerShell

```powershell
git clone https://github.com/ga-explorer/NuGApy.git
cd NuGApy
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[test]"
```

Run the unit tests and the full validation suite:

```powershell
pytest                                                        # unit tests + every evaluator at 4 trials
python -m nuga.validations witt-space --trials 1000 --min 2 --max 12
python -m nuga.validations all --trials 50 --min 2 --max 8
```

---

Each validation run mirrors the C# `RunFullBenchmarks` over the C# test-space
list: it prints the result lines whose maximum error is above the display
tolerance (1e-7), exactly as the C# `PrintResults` does, and exits non-zero if
there are any. Add `--all-lines` to list every line.

<details>
<summary>All evaluator and suite names</summary>

Evaluator names: `grassmann`, and
`{euclidean,canonical,sylvester,witt}-{space,subspace,bivector,similitude}`.

Suite names: `pseudo-euclidean`, `witt-robustness`, `rotor-tracer`,
`witt-converter`, `euclidean-validations`, `quadratic-space-validations`,
`witt-metric-quadratic`, `euclidean-metric-quadratic`,
`{spaces,subspaces,bivectors,similitudes}-oracle` and
`cross-{spaces,subspaces,bivectors,similitudes}-{witt,euclidean}`, and for the
geometry `cga-geometric-space-validations`, `canonical-cga-validations`,
`canonical-cga-accuracy`, `witt-cga-accuracy` and `cga-comparison`.

Post-review suites (no C# counterpart): `api-coverage` (the public members the
C# validations do not run, against independent NumPy/SciPy references), `calculus` (the
derivative rules, against 60-digit references), `geometry-calculus` (rates in CGA and PGA,
geodesics, fits and curved surfaces, in the same way), `filtering` (the linear filter
against 100-digit references, and the covariances of all filters against simulated
errors) and `large-dimensions` (the core pipeline of every metric family up to n = 256,
for example `python -m nuga.validations large-dimensions --max 256 --trials 1`).

</details>

## Running the tutorial notebook

An interactive tutorial is included at [`NuGApy_Complete_Tutorial.ipynb`](NuGApy_Complete_Tutorial.ipynb) (alongside a pre-rendered HTML version at [`NuGApy_Complete_Tutorial.html`](NuGApy_Complete_Tutorial.html)).

1. Install Jupyter into the virtual environment from the `NuGApy` root directory:

   - **macOS and Linux:**
     ```bash
     .venv/bin/pip install jupyterlab
     ```
   - **Windows (Command Prompt):**
     ```cmd
     .venv\Scripts\pip install jupyterlab
     ```
   - **Windows (PowerShell):**
     ```powershell
     .\.venv\Scripts\pip install jupyterlab
     ```

2. Launch JupyterLab and open `NuGApy_Complete_Tutorial.ipynb`:

   - **macOS and Linux:**
     ```bash
     .venv/bin/jupyter lab NuGApy_Complete_Tutorial.ipynb
     ```
   - **Windows (Command Prompt):**
     ```cmd
     .venv\Scripts\jupyter lab NuGApy_Complete_Tutorial.ipynb
     ```
   - **Windows (PowerShell):**
     ```powershell
     .\.venv\Scripts\jupyter lab NuGApy_Complete_Tutorial.ipynb
     ```

   *(Alternatively, if you open `NuGApy_Complete_Tutorial.ipynb` in **VS Code**, select the `.venv` Python interpreter as your notebook kernel—you may be prompted to install `ipykernel`, or can install it with `pip install ipykernel` inside `.venv`.)*

## Documentation

| Document | Contents |
|---|---|
| [NuGApy Math Guide](docs/NuGApy_Math_Guide.pdf) ([HTML](docs/NuGApy_Math_Guide.html), [AsciiDoc](docs/NuGApy_Math_Guide.adoc)) | The complete mathematical reference: metric classification by Sylvester and Witt reduction, the isometry group and its Lie algebra, blades and their geometric algebra, bivectors, similitudes, and every algorithm with its tolerances and costs (≈68 pages) |
| [NuGApy API Guide](docs/NuGApy_API_Guide.pdf) ([HTML](docs/NuGApy_API_Guide.html), [AsciiDoc](docs/NuGApy_API_Guide.adoc)) | The software reference: package layout, class hierarchy, conventions, the public API of every class family, and verified usage examples (≈153 pages) |
| [Complete Tutorial](NuGApy_Complete_Tutorial.ipynb) ([HTML rendering](NuGApy_Complete_Tutorial.html)) | An executable end-to-end tutorial notebook |
| [Porting notes](PORTING_NOTES.md) | Conventions, assumptions, and deviations from the C# original |

## Repository layout

```text
NuGApy/
├─ src/nuga/
│  ├─ spaces/         quadratic spaces: Grassmann, Euclidean, Canonical, Sylvester, Witt
│  ├─ subspaces/      blades — weighted subspaces with their geometric algebra
│  ├─ bivectors/      grade-2 elements, the Lie algebra, exponentials and logarithms
│  ├─ similitudes/    scaled versors — products of reflections
│  ├─ converters/     Witt / Sylvester / bilinear coordinate converters
│  ├─ geometry/       PGA, CGA (canonical and Witt layouts), affine subspaces
│  ├─ algebra/        sparse full multivectors, rotors, versors, frames, conversions
│  ├─ calculus/       derivatives of functions of multivectors and of the space objects,
│  │                  geodesics, sensitivity, curved surfaces
│  ├─ estimation/     fits of transformations and objects to measured data
│  ├─ filtering/      Kalman filters for vectors, motors, poses, subspaces and round objects
│  ├─ symmetry/       operators that commute with a symmetry group, and their transforms
│  ├─ linalg/         quaternions, dual quaternions, maps stored by planes and directions
│  ├─ signals/        batched kernels for vector-valued signals
│  ├─ kernels/        shared compensated and error-free numerical kernels
│  ├─ validations/    ports of the C# validation suites (python -m nuga.validations)
│  ├─ clifford/       old import path of nuga.algebra (deprecated)
│  └─ tolerances.py   NumericalLinearAlgebraTolerances
├─ tests/             unit tests run by pytest, with C# reference values in cross_language/
├─ validation-runs/   recorded validation output
├─ docs/              the Math Guide and the API Guide (AsciiDoc, HTML, PDF)
└─ NuGApy_Complete_Tutorial.ipynb
```

## Status and C# heritage

NuGApy is version **0.11.0**. It has the features of NuGA.NET as of December
2026; the section "Synchronisation with NuGA.NET (0.6.0)" of
[PORTING_NOTES.md](PORTING_NOTES.md) lists what was added and the few parts that
were left out. All five space families and the geometry
layer are ported, and each is validated by Python ports of the matching C#
accuracy evaluators. The per-family evaluators also compare the representations
of one metric bit for bit (Euclidean vs Canonical vs Sylvester vs Witt), and
the converters (`nuga.converters`) and every other class of the C#
`Validations` folder in scope are ported: the double-double oracle
evaluators, the cross-representation evaluators,
`PseudoEuclideanAccuracyEvaluator`, `WittSpaceRobustnessEvaluator`,
`RotorPipelineTracer`, `EuclideanValidations`, `QuadraticSpaceValidations` and
the `{Witt,Euclidean}MetricQuadraticValidations`.

The few evaluator results that fail do so for reasons that are present in the
C# code too; [PORTING_NOTES.md](PORTING_NOTES.md) documents each one. The
library originates in the C# NuGA `QuadraticSpaces` subsystem of
[GeometricAlgebraFulcrumLib](https://github.com/ga-explorer/GeometricAlgebraFulcrumLib),
and NuGApy follows the Python implementation wherever it differs.

## Citation

If you use NuGApy in academic or scientific work, please cite the Zenodo
archive, https://doi.org/10.5281/zenodo.25012349:

> Ahmad Hosny Eid. (2026). *NuGApy: Numerical geometric algebra for Python — over real quadratic spaces of any signature* (v0.11.0). Zenodo. https://doi.org/10.5281/zenodo.25012349

```bibtex
@software{nugapy_25012349,
  author       = {Hosny Eid, Ahmad},
  title        = {NuGApy: Numerical geometric algebra for Python — over real quadratic spaces of any signature},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v0.11.0},
  doi          = {10.5281/zenodo.25012349},
  url          = {https://doi.org/10.5281/zenodo.25012349}
}
```

## License

Released under the [MIT License](LICENSE).