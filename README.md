# NuGApy (`nuga`)

**Numerical geometric algebra for Python — over real quadratic spaces of *any* signature.**

![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)
![NumPy + SciPy](https://img.shields.io/badge/built%20on-NumPy%20%2B%20SciPy-9C27B0)
![License](https://img.shields.io/badge/license-MIT-green)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25012349.svg)](https://doi.org/10.5281/zenodo.25713038)
![Last commit](https://img.shields.io/github/last-commit/ga-explorer/NuGApy)
![Repo size](https://img.shields.io/github/repo-size/ga-explorer/NuGApy)

NuGApy is a Python library for numerical geometric algebra over real quadratic spaces: Euclidean and
anti-Euclidean, but also Lorentzian, Galilean and fully degenerate metrics. It computes with
**subspaces (blades)**, **bivectors** and **similitudes (scaled versors)** by means of numerical
linear algebra: every blade is a weighted orthonormal frame, every bivector is a skew-symmetric
coefficient matrix, and every transformation is a product of reflections.

On top of the quadratic spaces it has projective geometric algebra (PGA), conformal geometric
algebra (CGA) in two coordinate layouts, and affine subspaces. It also has full multivectors in any
metric, quaternions and dual quaternions, operators that commute with a symmetry group,
vector-valued signals, exact derivatives of functions of all these objects, fits of objects and
motions to data, and square-root Kalman filters.

NuGApy is a faithful port of the C# library [NuGA.NET](https://github.com/ga-explorer/NuGA.NET) to
NumPy and SciPy, and is now developed together with it. NuGA.NET grew out of the `QuadraticSpaces`
part of [GeometricAlgebraFulcrumLib](https://github.com/ga-explorer/GeometricAlgebraFulcrumLib).
NuGApy is also the reference for the Julia, MATLAB and Rust versions.

This is version **0.15.0**. NuGApy is one of five libraries with the same capabilities, in C#,
Python, Julia, MATLAB and Rust/TypeScript: see [The NuGA family](#the-nuga-family).

**Contents:** [The NuGA family](#the-nuga-family) · [What's new](#whats-new-in-v0150) · [Why NuGApy?](#why-nugapy) · [Space families](#the-space-families) · [Library map](#library-map) · [Installation](#installation) · [Quick start](#quick-start) · [Numerics](#numerics) · [Geometry](#geometry-on-top-pga-cga-and-affine-subspaces) · [Multivectors, symmetry, rigid motions](#full-multivectors-symmetry-operators-and-rigid-motions) · [Calculus and estimation](#geometric-calculus-and-estimation) · [Kalman filters](#kalman-filters) · [Symmetric systems and signals](#symmetric-systems-and-signals) · [Working in Python](#working-in-python) · [Conventions](#conventions) · [Tests and validations](#tests-and-validations) · [Documentation](#documentation) · [Repository layout](#repository-layout) · [Background](#background-and-related-work) · [Citation](#citation) · [License](#license)

## The NuGA family

NuGA exists for five programming environments. Choose the repository for your language:

| Library | Language | Role |
|---|---|---|
| [NuGA.NET](https://github.com/ga-explorer/NuGA.NET) | C# (.NET 10) | The original implementation. It also has extended-precision scalars, sample programs, and walkthroughs of the operator theory. |
| [NuGApy](https://github.com/ga-explorer/NuGApy) (`nuga`) **(this repository)** | Python (NumPy and SciPy) | The Python port of NuGA.NET, now developed together with it, and the reference for the three versions below. It also has a tutorial notebook. |
| [NuGA.jl](https://github.com/ga-explorer/NuGA.jl) | Julia (no dependencies) | The Julia version, with multiple dispatch and operators such as `a ∧ b`. |
| [NuGA-MATLAB](https://github.com/ga-explorer/NuGA-MATLAB) (`+nuga`) | MATLAB (no toolboxes) | The MATLAB version, with objects that hold many items at once, and tutorial scripts. |
| [NuGA-Rust](https://github.com/ga-explorer/NuGA-Rust) (`nuga`, `@nuga/core`) | Rust, WebAssembly and TypeScript | The version for native programs, browsers and Node.js, with an interactive website. |

The five libraries have the same version number, the same capabilities and similar names, and the
examples on this page give the same numbers in each of them. NuGA.NET computes a file of reference
values, and NuGApy records test cases for random inputs. The tests of the other libraries read both.

## What's new in v0.15.0

- **Integrals.** `IntegrationDomain` is an oriented curve, surface or solid, from a formula or from a
  mesh of flat pieces. It integrates numbers, multivectors and forms, and `integrate_adaptive` also
  gives an error estimate. `moments` has the mass, the centroid and the inertia. The `cone` of a
  closed surface is the solid inside, so the triangles of a surface are enough. See
  [Integrals and differential forms](#integrals-and-differential-forms).
- **Alternating forms.** `AlternatingForm` holds linear forms and forms of higher degree, with
  the wedge product, the pullback and the Hodge dual. The values and the pullback also work in PGA.
- **Differential forms.** `DifferentialForm` has an exact `exterior_derivative`, the
  Laplacian, the pullback along a map, integrals with the sign of Stokes' theorem, and the
  `potential` of a closed form.
- **Derivatives of derivatives.** The operators of the calculus can be nested, as in
  `curl(lambda y: curl(f, y), x)`.

Version 0.14.0 introduced [bilinear forms](#bilinear-forms), the solution of equations, means and the
uncertainty of [linear maps](#linear-maps-between-spaces).

See the [release notes](https://github.com/ga-explorer/NuGApy/releases) for all changes since 0.5.0:
full multivectors, symmetry operators and dual quaternions (0.6), geometric calculus (0.7 and 0.8),
estimation (0.8), Kalman filters (0.9), and symmetric systems (0.10),
and robust updates and unknown noise (0.11).

## Why NuGApy?

- **Arbitrary signature, degeneracy included.** Work in the metric your problem actually lives in:
  Euclidean `R^n`, Minkowski `R^{3,1}`, the degenerate Galilean metric of PGA, or any symmetric,
  possibly singular metric matrix `M`. Null directions and semi-Euclidean signatures are regular
  cases, not error cases.
- **Numerics first.** Every algorithm carries its numerical tolerance. The accuracy-critical kernels
  (dot products, sums, norms, determinants) are compensated, small angles do not cancel, and
  determinants do not overflow.
- **Factored and full representations.** Blades and versors are stored in factored form, so the
  storage grows with `n²` and hundreds of dimensions are possible. When you need sums of different
  grades, there are sparse full multivectors in the same metric and the same coordinates, with
  conversions both ways.
- **Two coordinate layouts for CGA.** Conformal geometry works both in the canonical layout
  (`e_1..e_n, e_+, e_-`) and in the Witt layout (`e_o, -e_inf, e_1..e_n`), with validated
  conversions between them.
- **Derivatives included.** Functions of multivectors, blades, bivectors and similitudes are
  differentiated with exact rules, not with finite differences.
- **Uncertainty included.** The state of a Kalman filter can be a vector, a motor, an extended pose,
  a subspace, a circle or a sphere, with square-root covariances and smoothers.
- **Checked against the other libraries.** `tests/cross_language` compares the results with
  reference values that NuGA.NET computed, to a relative error of 1e-10.
- **Validated, not just tested.** The `python -m nuga.validations` runner ports the complete C#
  validation suites: every space, blade, bivector and similitude family, the converters, and all
  five geometry validators.
- **Error-free kernels in pure Python.** The compensated kernels are built on `math.fma`, and are
  checked against double-double oracle implementations.
- **Documented in depth.** A mathematical reference and an API guide ship with the library
  (AsciiDoc, HTML and PDF), plus an executable tutorial notebook.

## The space families

Five families cover every real quadratic space, each with its space, subspace (blade), bivector and
similitude class:

| Family | Metric | Space class |
|---|---|---|
| Grassmann | identity; the Euclidean engine behind the rest | `GrassmannSpace` |
| Euclidean | identity | `EuclideanQuadraticSpace` |
| Canonical | diagonal η ∈ {−1, 0, +1}ⁿ (degenerate allowed) | `CanonicalQuadraticSpace` |
| Sylvester | general symmetric M = Q·diag(s⊙η)·Qᵀ, also singular | `SylvesterQuadraticSpace` |
| Witt | signature (p, q) as null pairs and a definite tail | `WittQuadraticSpace` |

The Grassmann family is the Euclidean engine behind the rest: every quadratic space has a Grassmann
space of the same dimension and tolerances, and leaves its Euclidean geometry to it. The companion
classes follow one naming pattern: `WittSubspace`, `WittBivector`, `WittSimilitude`, and so on. All
twenty classes can be imported from `nuga` directly, with lazy imports, so `import nuga` stays
cheap.

## Library map

| Part | Package | C# counterpart (`NuGA.NET.*`) |
|---|---|---|
| Spaces, blades, bivectors and similitudes of the five families | `nuga.spaces`, `nuga.subspaces`, `nuga.bivectors`, `nuga.similitudes` | `QuadraticSpaces` |
| Converters between metrics and coordinate layouts | `nuga.converters` | `QuadraticSpaces.Converters` |
| Linear maps between two spaces | `nuga.outermorphisms` | `QuadraticSpaces.Outermorphisms` |
| Bilinear forms: inertias, stiffnesses, weights; alternating and differential forms | `nuga.forms` | `QuadraticSpaces.Forms`, `GeometricAlgebra.Forms` |
| Integrals over curves, surfaces, solids and meshes | `nuga.calculus.integration` | `GeometricAlgebra.Calculus.Integration` |
| PGA, CGA, affine subspaces, cameras | `nuga.geometry` | `QuadraticSpaces.Geometry` |
| Sparse full multivectors in any metric, rotors, versors, outermorphisms, frames | `nuga.algebra` | `GeometricAlgebra` |
| Quaternions, dual quaternions, and linear maps stored by planes and directions | `nuga.linalg` | `LinearAlgebra` |
| Geometric calculus | `nuga.calculus`, `nuga.calculus.spaces` | `GeometricAlgebra.Calculus`, `QuadraticSpaces.Calculus` |
| Fits of objects and motions, least squares for versors | `nuga.estimation` | `QuadraticSpaces.Estimation` |
| Kalman filters, smoothers, steady states, consistency tests | `nuga.filtering` | `QuadraticSpaces.Filtering`, `SymmetryOperators.Filtering` |
| Operators that commute with a symmetry group, their transforms, polarization, steered convolutions, passivity and stability | `nuga.symmetry` | `SymmetryOperators` |
| Batched scale-rotations, vector-valued convolution and planar Fourier transforms | `nuga.signals` | `QuadraticSpaces.Signals` |
| Validations | `nuga.validations` | `QuadraticSpaces.Validations` |

`nuga.algebra` replaces the module `nuga.clifford` of version 0.5.0. The old imports still work and
issue a `DeprecationWarning`.

## Installation

NuGApy needs **Python 3.13 or later** (the error-free kernels use `math.fma`), with NumPy ≥ 1.24 and
SciPy ≥ 1.11. The extra `test` adds pytest and mpmath, for the tests and validations.

**macOS and Linux**

```bash
git clone https://github.com/ga-explorer/NuGApy.git
cd NuGApy
python -m venv .venv
.venv/bin/pip install -e '.[test]'
```

**Windows, Command Prompt (`cmd.exe`)**

```cmd
git clone https://github.com/ga-explorer/NuGApy.git
cd NuGApy
python -m venv .venv
.venv\Scripts\pip install -e ".[test]"
```

**Windows, PowerShell**

```powershell
git clone https://github.com/ga-explorer/NuGApy.git
cd NuGApy
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[test]"
```

## Quick start

The examples of this page form one program: each one uses the objects of the examples before it. A
comment `# →` states the result of a line.

### Blades, bivectors and rotors

A plane in space and its products, then a Minkowski space, a bivector exponential, and back again:

```python
import numpy as np
from nuga import EuclideanQuadraticSpace, WittQuadraticSpace

e3 = EuclideanQuadraticSpace.euclidean(3)
plane = e3.subspace(np.array([[1.0, 1], [0, 1], [0, 0]]))                # the span of two columns
volume = plane ^ e3.vector(0, 0, 2)                                      # outer product
volume.weight                                                            # → 2
plane.project_vector(np.array([1.0, 2, 3]))                              # → [1, 2, 0]

space = WittQuadraticSpace.minkowski(4)                                  # signature (3, 1): one null pair + 2 tail axes
b = 0.2 * space.bivector_from_outer_product([1, 2, 0.5, -1], [0, 1, 1, 2])
rotor = b.exp()                                                          # a similitude (scaled versor)
space.is_metric_isometry(b.exp_as_matrix())                              # → True
rotor.map_vector(np.array([1.0, 0, 0, 0]))                               # → [0.9747, -0.4994, -0.4614, -0.8721]
rotor.get_logarithm_bivector()                                           # principal logarithm, back to b
```

### Conformal geometry

Encode a sphere in the Witt layout, move it, and decode it. The canonical layout has the same
methods:

```python
from nuga.geometry import WittCGaGeometricSpace

cga = WittCGaGeometricSpace.create(3)                                    # or CanonicalCGaGeometricSpace.create(3)
ball = cga.ipns_hyper_sphere([1.0, 2.0, 0.0], 4.0)                       # centre (1, 2, 0), squared radius 4
cga.ipns_round_contains_point(ball, [3.0, 2.0, 0.0])                     # → True
moved = cga.translation([0.0, 0.0, 5.0]).map_subspace(ball)
cga.decode_ipns_blade(moved).center                                      # → [1, 2, 5]
```

## Numerics

- **Tolerances.** `NumericalLinearAlgebraTolerances` is a set of five tolerances: zero, geometric,
  equivalence, rank and convergence. Every space owns one, and you can choose it when you create the
  space.
- **Compensated kernels.** Dot products and sums carry their rounding errors along (error-free
  transforms), and determinants are stored as a sign and a logarithm.
- **Exponentials and logarithms.** The exponential of a bivector is the matrix exponential of
  `L = C·M`, with structured kernels for diagonal and Witt metrics. The principal logarithm is its
  inverse, in every metric family, degenerate ones included.
- **Few reflections.** The similitude of an isometry matrix has the smallest possible number of
  reflections.
- **`math.fma`.** The error-free transforms use the fused multiply-add of Python 3.13.
- **Double-double oracles.** The `*-oracle` validation suites recompute the results with higher
  precision. The core pipeline of every metric family is validated up to n = 256.

## Geometry on top: PGA, CGA, and affine subspaces

- **Affine subspaces**: points, lines, planes and their kin, with distances and containment
  (`AffineSubspace`).
- **PGA** over the Galilean metric (`PGaGeometricSpace`): points, lines and planes, reflections and
  motors. The last basis vector `e_0` is the null direction, with `e_0² = 0`.
- **CGA** in the canonical and the Witt layout (`CanonicalCGaGeometricSpace` and
  `WittCGaGeometricSpace`): encoders for directions, flats, tangents and rounds (OPNS and IPNS),
  classification and decoding, containment and distances, and the full conformal versor set:
  translations, rotations, scalings, inversions, reflections and loxodromic maps.
- **Converters** (`SymmetricToDiagonalConverter`, `SymmetricToInertiaConverter`,
  `SymmetricToEuclideanConverter`, `BilinearSpaceConverter`, `WittMetricConverter`) turn a
  computation in one metric into a computation in another: symmetric to diagonal, inertia or
  Euclidean coordinates, bilinear spaces, and Witt to canonical coordinates.

### Linear maps between spaces

An outermorphism extends a linear map to blades by `f(a ∧ b) = f(a) ∧ f(b)`. Use it for maps between two
spaces, and for maps that are not similitudes, such as projections and stretches.

```python
from nuga import CanonicalQuadraticSpace, EuclideanQuadraticSpace, Outermorphism

space, e3 = CanonicalQuadraticSpace.from_signature(3, 1, 0), EuclideanQuadraticSpace.euclidean(3)
f = Outermorphism.from_matrix(space, [[1, 0, 0, 1], [0, 2, 0, 0], [0, 0, 1, 1]], e3)
f.map_vector([1, 2, 3, 4])                                               # → [5, 4, 7]
f(space.subspace([[1, 0, 0, 0], [0, 1, 1, 0]]))                   # the image of a plane
f.rank, f.kernel()                                                       # → 3, and the line of (1, 0, 1, -1)
f.adjoint()                                                              # f(x)·y = x·f̄(y) for the metrics of both spaces

mirror = Outermorphism.hyperplane_reflection(space, [1, 1, 0, 0])
mirror.determinant()                                                     # → -1
```

A map has the decompositions of its matrix, for the metrics of its spaces, and tests for its kind:

```python
sheet = EuclideanQuadraticSpace.euclidean(2)
g = Outermorphism.from_matrix(sheet, [[1.2, 0.5], [0.0, 0.9]])           # the deformation of a sheet
g.singular_value_decomposition().singular_values                         # → [1.3709, 0.7878]
g.determinant()                                                          # → 1.08
parts = g.polar_decomposition()                                          # first the stretch, then the isometry
np.degrees(parts.isometry.to_similitude().get_primary_rotation_angle())  # → 13.3925
g.is_automorphism(), g.is_similitude(), parts.isometry.is_rotation()     # → True, False, True
half = g.log().exp(0.5)                                                  # the state after half of the time
```

For PGA, `affine_map`, `homography` and `pinhole_camera` create maps of points, lines and planes:

```python
import numpy as np
from nuga.geometry import PGaGeometricSpace

pga = PGaGeometricSpace.create(3)
camera = pga.pinhole_camera([[800, 0, 320], [0, 800, 240], [0, 0, 1]])
camera.map_points([1.0, 0.5, 4.0])                                       # → [520, 340]
line = camera.map_flat(pga.line(np.array([1.0, 0.5, 4.0]), np.array([0.0, 1, 1])))   # the image of a line
camera.pull_back_flat(line)                                              # the plane through the camera and the line
```

Maps can be found from measured data. Here a camera is found from the corners and the face centres of a
cube, seen with whole pixels (simulated data). One corner has a wrong match, which the robust loss
almost ignores:

```python
from nuga.estimation import ProjectiveMapFit
from nuga.filtering import StudentTLoss

image = PGaGeometricSpace.create(2)
original = pga.pinhole_camera([[800, 0, 320], [0, 800, 240], [0, 0, 1]], translation=[0.1, -0.2, 6])
corners = [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
cube = np.array(corners + [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
pixels = np.round(original.map_points(cube))
pixels[3] += [40, -25]                                                   # a wrong match

found = ProjectiveMapFit(pga, image, loss=StudentTLoss()).fit(cube, pixels)
found.map.camera_parameters().calibration[0, 0]                          # → 801.1 pixels
found.map.camera_parameters().translation                                # → [0.111, -0.190, 6.004]
found.weights[3]                                                         # → 0.00025
```

- In a space with an indefinite metric, some maps have no singular value decomposition or no polar
  decomposition. These methods then give an error. The metric of PGA is degenerate, so for an affine map
  use its linear part.
- Not every map has a real logarithm: a reflection has none.

The API Guide has the complete examples of the voltage-current bivector and of a camera pose from
points and lines.

### Bilinear forms

A bilinear form is a number `b(x, y)` that is linear in two vectors. Here the masses and the
stiffnesses of a building with three floors are two forms, and their common axes are the modes of its
vibration. The numbers are only an example, in tonnes and MN/m.

```python
from nuga import BilinearForm

floors = EuclideanQuadraticSpace.euclidean(3)
mass = BilinearForm.from_matrix(floors, np.diag([20.0, 20.0, 15.0]))
stiffness = BilinearForm.from_matrix(floors, [[40, -20, 0], [-20, 35, -15], [0, -15, 15]])
stiffness.quadratic([0.01, 0.02, 0.03]) / 2                              # → 0.00275 MJ of energy
modes = stiffness.principal_axes(mass)                                   # K v = λ M v
np.sqrt(1000 * modes.values) / (2 * np.pi)                               # → [2.375, 6.099, 8.802] Hz

# Correlations that were measured one by one do not belong together. The nearest covariance matrix:
measured = BilinearForm.from_matrix(floors, [[1, 0.9, 0.2], [0.9, 1, 0.9], [0.2, 0.9, 1]])
measured.signature                                                       # → (2, 1, 0)
measured.nearest_positive().matrix[0]                                    # → [1.0407, 0.8377, 0.2407]
```

- The values of a form do not depend on the metric, so it works in every space, including the one of PGA.
  The principal axes need a positive definite metric or second form.
- A bivector is a skew form. A symmetric form has no blade, which is why it has its own class.

## Full multivectors, symmetry operators, and rigid motions

Multivectors hold only their nonzero terms, in any metric, with rotors, versors, outermorphisms and
frames. The symmetry operators project a matrix on the class that commutes with a group and measure
the distance from it. Quaternions and dual quaternions describe rotations and rigid motions.

```python
from nuga import DualQuaternion, GeometricAlgebra, Quaternion, symmetry
from nuga.symmetry.groups import cyclic_channel_shift

ga = GeometricAlgebra.euclidean(3)
ga.vector(1, 2, 0) * ga.vector(0, 1, 3)                                  # → 2 + e01 + 3 e02 + 6 e12

turn = Quaternion.from_axis_angle([0, 0, 1], np.pi / 2)
end = DualQuaternion.motion([0, 0, 2.0], turn)
half = DualQuaternion.identity().sclerp(end, 0.5)                        # half of the screw motion
half.transform_points([1.0, 0, 0])                                       # → [0.7071, 0.7071, 1]

z = np.array([[2.0, 0.5, 0.4], [0.4, 2.0, 0.5], [0.5, 0.4, 2.2]])
symmetry.rho(z, cyclic_channel_shift(3))                                 # distance from the balanced operators, → 0.0435
```

## Geometric calculus and estimation

You write a function with the usual methods, and the library differentiates it. The first
derivatives are exact up to rounding, and there is no step size to choose.

| Task | Where |
|---|---|
| Differential, gradient, divergence, curl, Laplacian, adjoint and Jacobian matrix of functions of multivectors, to any order | `nuga.calculus` |
| Derivatives of functions of vectors, bivectors, blades and similitudes, in all five families; shortest paths between subspaces and parallel transport | `nuga.calculus.spaces` |
| Curved surfaces: covariant derivatives, shape operator, curvature | `nuga.calculus.VectorManifold` |
| Rates of points, lines, planes, circles, spheres and motions in PGA and CGA, and velocities of moving bodies | the methods of `nuga.geometry` accept arguments with rates; `decode_motion`, `get_velocity` |
| Integrals over curves, surfaces, solids and meshes; alternating and differential forms | `nuga.calculus.integration`, `nuga.forms` |
| Fits of flats, circles and spheres | `nuga.estimation` |
| Fits of motors, similarities and conformal maps | `nuga.estimation.TransformationFit` |
| Fits of linear maps, affine maps, homographies and cameras, from points and lines | `nuga.estimation.ProjectiveMapFit`, `fit_outermorphism` |

```python
from nuga import calculus as gc
from nuga.calculus import spaces as qc
from nuga.estimation import TransformationFit
from nuga.geometry import PGaGeometricSpace

gc.gradient(lambda y: y.norm(), ga.vector(1, 2, 2))                      # x / |x|, → (1/3, 2/3, 2/3)

# The velocity of a rotated point: the derivative by a bivector
p = np.array([1.0, 2.0, 3.0])
spin = e3.bivector_from_outer_product([1, 0, 0], [0, 0, 1])
qc.differential(lambda b: b.exp().map_vector(p), 0.5 * spin, spin)       # → [2.1533, 0, -2.3159]

# The rigid motion that fits measured points best
pga = PGaGeometricSpace.create(3)
points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]])
measured = np.array([[1.0, 0, 0], [1, 1, 0.01], [-1, 0, 0], [1, 0, 3]])
fit = TransformationFit(pga, "rigid").points(points, measured)
pga.decode_motion(fit.transformation).translation                        # → [1.0005, 0.0011, 0.0025]
```

Second derivatives in `nuga.calculus.spaces` are differences of exact first derivatives, with about
10 correct digits. The Math Guide derives the rules, and the validation suites `calculus` and
`geometry-calculus` check them.

### Integrals and differential forms

An integration domain is an oriented curve, surface or solid. A differential form is a function that
such a domain can integrate: a force along a path, a flux through a surface, or a density in a solid.
The numbers of these examples are not measured.

```python
from nuga.calculus import cos, sin
from nuga.calculus.integration import IntegrationDomain
from nuga.forms import DifferentialForm

u1, u2, u3 = ga.vectors(np.eye(3))
# Faraday's law for a ring of 10 cm, in a magnetic field along its axis that falls by 50π T/s
rate = 50 * np.pi
electric = DifferentialForm.from_components(ga, 1, {0: lambda x: -rate / 2 * x[1], 1: lambda x: rate / 2 * x[0]})
disk = IntegrationDomain.from_parametrization(
    lambda r, p: r * (cos(p) * u1 + sin(p) * u2), [(0, 0.1), (0, 2 * np.pi)], periodic=[False, True])
electric.integrate(disk.boundary())                                      # → 4.9348 V along the ring
electric.exterior_derivative().integrate(disk)                           # → 4.9348, the same through the disk

# The area that a three-phase voltage sweeps in one period. A drop in phase 2 tilts its plane.
voltage = lambda t: 325 * (cos(t) * u1 + 0.8 * cos(t - 2 * np.pi / 3) * u2 + cos(t + 2 * np.pi / 3) * u3)
period = IntegrationDomain.curve(voltage, 0, 2 * np.pi, periodic=True)
period.cone(0 * u1).directed_measure()                                   # → 229899 e01 − 287374 e02 + 229899 e12

# Mass and inertia of a steel body from the triangles of its surface
surface = IntegrationDomain.mesh(
    ga, [[0, 0, 0], [0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]], [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
body = surface.cone(0 * u1).moments(lambda x: 7850, signed=True)
body.mass                                                                # → 35.325 kg
body.inertia(EuclideanQuadraticSpace.euclidean(3)).matrix[0]             # → [0.2384, 0.0397, 0.0397] kg m²
```

- A fixed order has no error estimate. Use the adaptive integrals for functions with peaks or corners.
- The test for a closed form looks at some points and is not a proof.
- The number of components grows as 2ⁿ, so the forms are for small dimensions.

## Kalman filters

The filters estimate moving objects from measurements with errors. The uncertainty of a motor is a
covariance of bivectors, so every estimate is again a motor. Covariances are stored as square roots.

| State | Use |
|---|---|
| Vector with linear functions; exact measurements and an unknown start are allowed | `LinearKalmanFilter` |
| Rotation, rigid motion or similarity, from points, directions, lines, planes, spheres, poses, or images of points and lines | `MotorFilter` |
| Rotation, velocity, position, landmarks and sensor errors of a body with an inertial sensor | `InertialFilter` |
| Subspace that turns | `SubspaceMotionFilter` |
| Circle or sphere | `RoundFilter` |
| Large linear system with a symmetry | `SymmetricKalmanFilter` |
| Sequences, harmonics and frequency of a polyphase signal | `PolyphaseTracker` |
| System that is constant in a turning frame, such as a salient machine | `RotatingFrameFilter` |
| Your own state and functions | `KalmanFilter` |

```python
from nuga.filtering import Gaussian, MotorFilter, MotorStates

poses = MotorStates(pga)
start = poses.encode(np.eye(3), np.zeros(3))
f = MotorFilter(Gaussian(poses, start, poses.covariance_of(1.0, 0.7)))   # deviations: length 1, angles 0.7

marks = np.array([[4.0, 0, 0], [0, 5, 0], [0, 0, 3], [-3, 2, 1]])        # known points of the world
f.update(f.measurements.points(marks, marks - [1.0, 0, 0], 0.01))        # where the body sees them, variance 0.01
f.predict_velocity(poses.change_of([0.5, 0, 0], [0, 0, 0.3]), 1.0, poses.covariance_of(0.02, 0.02))
result = f.update(f.measurements.points(marks[:1], [[2.4, -0.8, 0.0]], 0.01), gate=0.999)
result.is_accepted                                                       # → True; an outlier is ignored
rotation, position, _ = poses.decode(f.mean)
position                                                                 # → [1.4829, 0.0694, 0.0002]
f.covariance.deviations                                                  # of the position, then of the angles
f.smooth()                                                               # the path, given all measurements
```

`FilterStep` computes the steady state of a linear filter, and `simulate` tests whether the errors
of a filter have the covariance that it estimates. `python -m nuga.validations filtering` runs this
test for all filters.

### Wrong measurements and unknown noise

New in 0.11.0. Two sensors measure the same constant value 5, and one of the 16 values is wrong. The
robust loss gives it a small weight, and the noise estimate takes the place of a noise covariance
that you do not know:

```python
from nuga.filtering import Covariance, LinearKalmanFilter, NoiseEstimate, StudentTLoss, fit_noise

values = np.array([[5.1, 4.9], [5.0, 5.1], [4.9, 5.0], [5.1, 9.0], [5.0, 4.9], [4.9, 5.1], [5.1, 5.0], [5.0, 4.9]])

def run():
    f = LinearKalmanFilter([0.0], Covariance.unknown_in(1))
    for z in values:
        f.update(z, [[1.0], [1.0]], noise, loss=StudentTLoss(), group_size=1)    # each sensor has its own weight
    return f

noise = NoiseEstimate(np.eye(2), "scale")                                # first guess: variance 1
fit_noise(run, [noise])                                                  # the most likely noise for recorded data
np.sqrt(noise.matrix[0, 0])                                              # → 0.1012
run().mean                                                               # → [5.0029], not 5.25
```

- With Student's t distribution, the noise is the scale matrix of the errors, not their covariance.
  Huber's loss has only one best state for a linear model.
- A first guess of the noise that is much too small needs many measurements to grow. Start with a
  value that is too large.
- `SymmetricKalmanFilter` and `RotatingFrameFilter` still need a noise that is known.

## Symmetric systems and signals

If a system does not change when its channels change places, its filters, covariances and stability
tests split into small independent parts, the modes of the symmetry group.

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

Phase a of a three-phase supply falls to 40% at 0.1 s:

```python
from nuga.filtering import PolyphaseTracker

time = np.arange(400) / 2000
size = np.where(time[:, None] >= 0.1, [0.4, 1.0, 1.0], 1.0)
volts = size * np.cos(2 * np.pi * (50 * time[:, None] - np.arange(3) / 3))
tracker = PolyphaseTracker(2000, 50, noise=0.0025, amplitude_noise=1.0)
live = tracker.track(volts)                                              # after each sample
later = tracker.smooth()                                                 # with all samples
later[300].amplitudes                                                    # zero, negative, positive sequence: → 0.2, 0.2, 0.8

symmetry.StabilityMargin([[-1, 20], [0, -1]]).margin                     # → 0.0499, but the eigenvalues are at -1
```

**Vector-valued signals.** `nuga.signals` has batched polar scale-rotations
`|x| X^{-1/2} v X^{1/2}`, the vector-valued (VV) convolution of Dalal and Sandoval (direct, or by
FFT for long signals), and planar Fourier transforms. Its results are the reference for the other
libraries.

## Working in Python

**Multivectors in any metric**, with conversions from the factored classes:

```python
from nuga.algebra import Rotor, from_subspace

(1 + ga.pseudoscalar()).inverse()                                        # → 0.5 - 0.5 e012
Rotor.from_bivector(0.3 * (ga.vector(1, 2, 0) ^ ga.vector(0, 1, 3)))(ga.vector(1, 2, 0))     # exp(B/2) a exp(-B/2)

witt = WittQuadraticSpace.from_signature(2, 1)                           # a metric that is not diagonal
alg = GeometricAlgebra.from_space(witt)
alg.vector_term(0) * alg.vector_term(1)                                  # → 1 + e01
from_subspace(witt.random_subspace(2, np.random.default_rng(1)), alg)
```

**The same metric in another family**, and a random bivector:

```python
random = space.random_bivector(np.random.default_rng(1))
rotor = space.similitude_from_bivector_coefficients_matrix(0.3 * random.coefficients_matrix)
rotor.get_reflection_vectors_matrix()                                    # its reflection normals
same_metric = space.to_sylvester_space()                                 # the same metric as a Sylvester space
np.allclose(same_metric.metric_matrix, space.metric_matrix)              # → True
```

**Rates in the geometry classes.** Arguments can be numbers with rates, and blades have gradients
too:

```python
from nuga.calculus import ScalarJet

gc.differential(lambda y: y * y, ga.vector(1, 2, 3), ga.vector(0, 1, 0))         # 2 a·x, → 4
qc.gradient(lambda u: u.project_vector(p).norm_squared(), plane)                 # rate of steepest ascent of a plane

# A body on a screw with the axis z. It turns at 2 rad/s and is now at the angle 0.8.
motor = pga.screw_motion_3d(np.zeros(3), np.array([0, 0, 1.0]), ScalarJet.from_rates(0.8, [2.0]), 0.3)
pga.get_velocity(motor).angular_velocity                                         # → [0, 0, 2]
```

**Estimates with errors**, for the voltage sag above:

```python
from nuga.filtering import UncertainEllipse

live[300].amplitude_deviations[2]                                        # deviation of the positive sequence, → 0.045
UncertainEllipse(*later[300].phase_phasors())                            # semi-axes, plane and direction with errors
```

**Tutorial notebook.** An interactive tutorial is included at
[`NuGApy_Complete_Tutorial.ipynb`](NuGApy_Complete_Tutorial.ipynb) (alongside a pre-rendered HTML
version at [`NuGApy_Complete_Tutorial.html`](NuGApy_Complete_Tutorial.html)).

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

## Conventions

| | NuGApy |
|---|---|
| Indices in code | from 0 |
| Basis names in text | from 0: `e01` |
| Vectors | NumPy arrays; a list of points is an array with one point per row |
| Frames of blades, reflection normals | columns of an array |
| Signals | T × n: rows are time samples, columns are channels |
| Composition | `f * g` applies `g` first |
| Outer product of blades | `a ^ b` or `a.ga_op(b)` |

**Sign of quaternions.** The quaternion types store the rotation by θ about the unit axis n as
`(cos θ/2, −sin θ/2 · n)`, the components of the rotor. This is the conjugate of the convention of
most graphics libraries. The geometry methods, such as `euclidean_rotation_from_quaternion_3d`, read
a plain array `[w, x, y, z]` with `+ sin θ/2 · n`, the common convention, and convert `Quaternion`
objects. The real part of a dual quaternion motion has `+ sin θ/2 · n`, the usual convention for
rigid motions.

## Tests and validations

Run the unit tests (plus every evaluator at 4 trials) and the validation suites. On Windows, use
`.venv\Scripts\pytest` and `.venv\Scripts\python`:

```bash
.venv/bin/pytest
.venv/bin/python -m nuga.validations witt-space --trials 1000 --min 2 --max 12
.venv/bin/python -m nuga.validations all --trials 50 --min 2 --max 8
```

Each validation run mirrors the C# `RunFullBenchmarks` over the C# test-space list. It prints the
result lines whose maximum error is above the display tolerance (1e-6 for the space, subspace,
bivector and similitude suites, 1e-7 for the others), and exits non-zero if there are any. Add
`--all-lines` to list every line. The few results that fail do so for reasons that are present in
the C# code too, and [PORTING_NOTES.md](PORTING_NOTES.md) documents each one.

<details>
<summary>All evaluator and suite names</summary>

Evaluator names: `grassmann`, and
`{euclidean,canonical,sylvester,witt}-{space,subspace,bivector,similitude}`.

Suite names: `pseudo-euclidean`, `witt-robustness`, `rotor-tracer`, `witt-converter`,
`euclidean-validations`, `quadratic-space-validations`, `witt-metric-quadratic`,
`euclidean-metric-quadratic`, `{spaces,subspaces,bivectors,similitudes}-oracle` and
`cross-{spaces,subspaces,bivectors,similitudes}-{witt,euclidean}`, and for the geometry
`cga-geometric-space-validations`, `canonical-cga-validations`, `canonical-cga-accuracy`,
`witt-cga-accuracy` and `cga-comparison`.

Post-review suites (no C# counterpart): `api-coverage` (the public members the C# validations do not
run, against independent NumPy/SciPy references), `calculus` (the derivative rules, against 60-digit
references), `geometry-calculus` (rates in CGA and PGA, geodesics, fits and curved surfaces, in the
same way), `outermorphisms` (linear maps between spaces, against 60-digit references), `filtering` (the linear filter against 100-digit references, and the covariances of all
filters against simulated errors) and `large-dimensions` (the core pipeline of every metric family
up to n = 256, for example `python -m nuga.validations large-dimensions --max 256 --trials 1`).

</details>

The evaluators of the families also compare the representations of one metric bit for bit:
Euclidean, Canonical, Sylvester and Witt.

## Documentation

| Document | Contents |
|---|---|
| Math Guide ([PDF](docs/NuGApy_Math_Guide.pdf), [HTML](docs/NuGApy_Math_Guide.html), [AsciiDoc](docs/NuGApy_Math_Guide.adoc)) | The complete mathematical reference: metric classification by Sylvester and Witt reduction, the isometry group and its Lie algebra, blades and their geometric algebra, bivectors, similitudes, and every algorithm with its tolerances and costs (≈75 pages) |
| API Guide ([PDF](docs/NuGApy_API_Guide.pdf), [HTML](docs/NuGApy_API_Guide.html), [AsciiDoc](docs/NuGApy_API_Guide.adoc)) | The software reference: package layout, class hierarchy, conventions, the public API of every class family, and verified usage examples (≈168 pages) |
| Complete Tutorial ([notebook](NuGApy_Complete_Tutorial.ipynb), [HTML rendering](NuGApy_Complete_Tutorial.html)) | An executable end-to-end tutorial notebook |
| [Porting notes](PORTING_NOTES.md) | Conventions, assumptions, and deviations from the C# original |

## Repository layout

```text
NuGApy/
├─ src/nuga/
│  ├─ spaces/         quadratic spaces: Grassmann, Euclidean, Canonical, Sylvester, Witt
│  ├─ subspaces/      blades: weighted subspaces with their geometric algebra
│  ├─ bivectors/      grade-2 elements, the Lie algebra, exponentials and logarithms
│  ├─ similitudes/    scaled versors: products of reflections
│  ├─ outermorphisms/ linear maps between two spaces
│  ├─ forms/          bilinear, alternating and differential forms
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
├─ PORTING_NOTES.md
└─ NuGApy_Complete_Tutorial.ipynb
```

## Background and related work

The approach is a development of Chapter 5 of Daniel Fontijne's 2007 PhD thesis *Efficient
Implementation of Geometric Algebra*
([pure.uva.nl](https://pure.uva.nl/ws/files/4375498/52687_fontijne.pdf)): the multiplicative,
factorised representation of blades and versors, with `O(n²)` storage and `O(n³)` operations. NuGA
extends it to arbitrary metrics, including degenerate ones, through the isometry group: bivector
exponentials and principal logarithms take the place of versor simplification.

**Status and C# heritage.** NuGApy has the features of NuGA.NET as of December 2026. The section
"Synchronisation with NuGA.NET (0.6.0)" of [PORTING_NOTES.md](PORTING_NOTES.md) lists what was added
and the few parts that were left out. All five space families, the converters and the geometry layer
are ported, and Python ports of the C# accuracy evaluators validate them. NuGApy follows the Python
implementation wherever the two differ.

### Comparison with related multiplicative implementations

Besides NuGApy, only two other roughly similar implementations exist:
[TbGAL](https://github.com/Prograf-UFF/TbGAL) and
[GeometricAlgebra.jl](https://github.com/velexi-research/GeometricAlgebra.jl). This section compares
all four.

#### At a glance

| | Fontijne Ch. 5 | TbGAL | GeometricAlgebra.jl | NuGApy |
|---|---|---|---|---|
| Origin | 2007 PhD thesis, ch. 5 | 2020, *Adv. Appl. Cliff. Algebras* ([DOI](https://doi.org/10.1007/s00006-020-1053-1)) | 2022, Velexi Research (v0.1.1) | 2026, v0.15.0 |
| Language | Java (Colt, a LAPACK port) | C++17 templates + optional Python front-end (Eigen) | Julia | Python (NumPy + SciPy) |
| License | research prototype | GPL-3.0 | Apache-2.0 | MIT |
| Metrics | products and duals in general metric `M`; versor simplification only in `R^{n,0}`, `R^{0,n}`, `R^{n−1,1}`, `R^{1,n−1}` | non-degenerate diagonal `(p, q)`; predefined Euclidean, projective, spacetime and conformal models | Euclidean only (no metric parameter exists in the package) | any symmetric `M`, possibly singular — five families, degenerate metrics included |
| Blades | scalar + orthonormal factor matrix | `FactoredMultivector`, outer-product factored | orthonormal basis + signed volume | orthonormal frame + weight |
| Versors | scalar + factor matrix + simplification admin | `FactoredMultivector`, geometric-product factored | none | similitude: scale + reflection-normal matrix |
| Geometry layer | conformal model (one layout) | Euclidean, projective, spacetime, conformal models | none | affine subspaces, PGA (degenerate Galilean), CGA (canonical and Witt layouts) |
| Numerics | LAPACK; error analysis left as future work | Eigen; one global tolerance | Julia `LinearAlgebra` | compensated, error-free kernels (`math.fma`); per-algorithm tolerances and costs |
| High dimensions | tipping point over additive at ≈ 10-D | targets `n > 256` | no claim made | core pipeline validated to `n = 256` |

#### The foundation: Fontijne, Chapter 5 (2007)

Chapter 5, *Implementation of Geometric Algebra on a Multiplicative Basis*, established the
multiplicative method. A blade is a scalar magnitude plus an `n × k` matrix whose columns form an
orthonormal factorization (in a Euclidean metric); a versor is a scalar plus a matrix of unit
factors, carrying extra administration (`O`, `W`, `M_F`) for simplification. On this basis the
chapter gave algorithms for the outer product, the join (via SVD) and the meet, the Euclidean and
general-metric duals, the metric products (the left contraction through its adjoint relation with
the outer product), blade-preserving addition, inverses, and outermorphisms; for the blade→versor
conversion (the eigendecomposition of the metric Gram matrix `Fᵀ M F`); for factor-by-factor versor
application through reflections; and — its hardest piece — the versor simplification algorithm
implementing the geometric product, of proven cost `O(n³)` for diagonal metrics and `O(n⁴)` in
general. The chapter proved the `O(n²)` storage and `O(n³)` time bounds that make the method scale,
located the tipping point over additive implementations at around 10-D, and shipped as the Java
prototype *Gallant*.

The chapter also left open problems, stated plainly in its closing sections. Versor simplification
works only in `R^{n,0}`, `R^{0,n}`, `R^{n−1,1}` and `R^{1,n−1}`; it fails in metrics such as
`R^{4,2}`, where a versor can need more than `n` factors (the chapter's Eq. 5.19 example).
Exponentials are limited to 2-blades with a scalar square, because arbitrary bivectors would require
versor addition, "nor do we expect that there is an efficient algorithm for doing so". And the
simplification algorithm was never given an error analysis.

NuGApy keeps the chapter's representation and cost discipline — blades are orthonormal frames with
weights, every algorithm carries its tolerance and its leading cost — but rebuilds the
transformation machinery around the isometry group and its Lie algebra instead of versor
factorization. A bivector is stored as its exactly skew-symmetric coefficient matrix `C` and acts
through the isometry generator `L = C·M`; its exponential is the matrix exponential (with structured
kernels for the diagonal and Witt metrics, and an overflow guard), and the principal logarithm is
the inverse map. This route works in every metric family, degenerate ones included, and closes the
two gaps the chapter could not: arbitrary bivectors are exponentiated, and their logarithms
recovered, without versor addition or simplification. Similitude composition remains simple factor
concatenation, with on-demand normalization and, in the identity component, the exp/log round trip
as the reduced form. The numerics the chapter left unanalyzed are compensated and error-free, and
are validated against double-double oracles.

#### The closest sibling: TbGAL (2020)

TbGAL (Eduardo Vera Sousa and Leandro A. F. Fernandes, *Advances in Applied Clifford Algebras*
30(2):75, 2020, [DOI](https://doi.org/10.1007/s00006-020-1053-1)) is the closest sibling: a C++17
template library with an optional Boost.Python front-end that unifies blades and versors in one
`FactoredMultivector` type — a scalar plus a factor matrix, tagged by the factoring product (outer
for blades, geometric for versors). It is the one implementation that carries the chapter's hardest
piece forward: its geometric product performs Fontijne-style versor simplification on the fly,
maintaining the `M_F = Fᵀ M F` administration and the reciprocal frame, and its blade→versor
conversion uses the same eigendecomposition of the metric Gram matrix (the chapter's Eq. 5.14
machinery). It targets `n > 256` with worst-case `1 + n²` coefficients per blade or versor and
`O(n³)` operations, is described in a published paper, and is benchmarked in the related
ga-benchmark project.

Relative to NuGApy its limits are: non-degenerate diagonal metrics only — arbitrary `(p, q)`
signatures plus predefined models, of which its "projective" model is `R^{d+1}` with a *non-null*
extra axis rather than the degenerate Galilean metric of PGA; no degenerate or general symmetric
`M`; no meet or join in its documented operation set; no bivector exponentials or logarithms;
general blade addition throws `NotSupportedError` (only scalar cases are handled); and the numerics
are standard Eigen routines under one global tolerance. Development stopped in 2022.

#### The Julia package: GeometricAlgebra.jl (2022)

GeometricAlgebra.jl (Velexi Research, v0.1.1, May 2022) is the only other
multiplicative-representation package and, by its own account, the only multiplicative, numerically
focused one in the Julia ecosystem. A `Blade` is an orthonormal basis plus a signed volume — Chapter
5's blade representation, restricted to the Euclidean metric: no metric parameter appears anywhere
in the package, so all contractions, duals and projections are Euclidean. It provides the wedge
product, the left contraction, duals with respect to a containing blade or the pseudoscalar,
project/reject, inverses, and a geometric product of blades whose result is an additive blade-list
`Multivector`; several multivector-level operations (the multivector × multivector product, the
general blade sum) remained unimplemented at v0.1.1. There are no versors, no transformations beyond
project/reject, no exponentials or logarithms, and no meet or join. Development stopped in November
2022.

#### Capability matrix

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
| Documentation | thesis chapter | README + AACA paper | Documenter docs | ≈72-page Math Guide + ≈163-page API Guide + tutorial notebook |

#### Where NuGApy stands

Within this family, NuGApy is the only implementation that runs over arbitrary symmetric, possibly
degenerate metrics; the only one that exponentiates arbitrary bivectors and recovers their principal
logarithms; and the only one whose numerics are compensated, error-free, and validated against
double-double oracles. Its limits, in the family's own terms: the factored classes keep to
blade-preserving operations, the boundary that Chapter 5 argued for when it wrote that "only
'blade-preserving' addition should be allowed". Sums of different grades need `nuga.algebra`, whose
cost grows with the number of stored terms, up to `2ⁿ`. Similitude composition concatenates factors
rather than simplifying them, relying on on-demand normalization and the exp/log round trip for a
reduced form in the identity component.

## Citation

If you use NuGApy in academic or scientific work, please cite its Zenodo archive,
https://doi.org/10.5281/zenodo.25012349:

> Ahmad Hosny Eid. (2026). *NuGApy: Numerical geometric algebra for Python — over real quadratic spaces of any signature* (v0.15.0). Zenodo. https://doi.org/10.5281/zenodo.25012349

```bibtex
@software{nugapy_25012349,
  author       = {Hosny Eid, Ahmad},
  title        = {NuGApy: Numerical geometric algebra for Python — over real quadratic spaces of any signature},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v0.15.0},
  doi          = {10.5281/zenodo.25012349},
  url          = {https://doi.org/10.5281/zenodo.25012349}
}
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Ahmad Hosny Eid.
