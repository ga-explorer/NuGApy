# NuGApy (`nuga`)

Numerical geometric algebra over real quadratic spaces: a Python port of the C# NuGA
`QuadraticSpaces` library (GeometricAlgebraFulcrumLib), built on NumPy and SciPy.

## Status (0.5.0.dev0)

All five families are ported, each with its space, subspace (blade), bivector and similitude
classes, and each is validated by Python ports of the matching C# accuracy evaluators.

| Family | Metric | Space | Validated by (`nuga.validations.*`) |
|---|---|---|---|
| Grassmann | identity; the Euclidean engine behind the rest | `GrassmannSpace` | `grassmann_space` |
| Euclidean | identity | `EuclideanQuadraticSpace` | `euclidean_{space,subspace,bivector,similitude}` |
| Canonical | diagonal η ∈ {−1, 0, +1}ⁿ (degenerate allowed) | `CanonicalQuadraticSpace` | `canonical_{space,subspace,bivector,similitude}` |
| Sylvester | general symmetric M = Q·diag(s⊙η)·Qᵀ | `SylvesterQuadraticSpace` | `sylvester_{space,subspace,bivector,similitude}` |
| Witt | signature (p, q) as null pairs + definite tail | `WittQuadraticSpace` | `witt_{space,subspace,bivector,similitude}` |

The subspace, bivector and similitude classes follow the same naming (`WittSubspace`,
`WittBivector`, `WittSimilitude`, …) and are importable from `nuga` directly.

The per-family evaluators also compare the representations of one metric bit for bit
(Euclidean vs Canonical vs Sylvester vs Witt). The converters (`nuga.converters`: Witt metric,
symmetric-to-Euclidean/inertia/diagonal, bilinear) and every other class of the C# `Validations`
folder in scope are ported too: the double-double oracle evaluators, the cross-representation
evaluators, `PseudoEuclideanAccuracyEvaluator`, `WittSpaceRobustnessEvaluator`,
`RotorPipelineTracer`, `EuclideanValidations`, `QuadraticSpaceValidations` and the
`{Witt,Euclidean}MetricQuadraticValidations`. The few results that fail do so for reasons that are
in the C# code too; `PORTING_NOTES.md` explains each one, together with conventions, assumptions
and deviations. `csharp-updates/` holds the C# methods that need changing because of these
findings (`CSharpUpdates.cs`, explained in `CSHARP_UPDATES.md`).

The `Geometry` folder is ported too (`nuga.geometry`): `AffineSubspace`, `PGaGeometricSpace`, and
conformal geometric algebra in two coordinate layouts, `CanonicalCGaGeometricSpace` (e₁..eₙ, e+, e−)
and `WittCGaGeometricSpace` (e_o, −e_∞, e₁..eₙ), with the same methods: encoders for directions,
flats, tangents and rounds (OPNS and IPNS), classification and decoding, blade conversions,
containment and distances, and versors (translations, rotations, scalings, inversions, reflections,
loxodromic maps, PGA motors). All five geometry validators of the C# `Validations/Geometry` folder are
ported and pass.

Guides: `docs/NuGApy_Math_Guide` and `docs/NuGApy_API_Guide` (AsciiDoc and PDF).

`nuga.clifford` keeps the first skeleton (a dense multivector toolkit over any symmetric form).

## Install and test

Requires Python 3.13 or later (the error-free kernels use `math.fma`), NumPy and SciPy.

```bash
python -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/pytest                                              # unit tests + every evaluator at 4 trials
.venv/bin/python -m nuga.validations witt-space --trials 1000 --min 2 --max 12
.venv/bin/python -m nuga.validations all --trials 50 --min 2 --max 8
```

Evaluator names: `grassmann`, and `{euclidean,canonical,sylvester,witt}-{space,subspace,bivector,similitude}`.
Suite names: `pseudo-euclidean`, `witt-robustness`, `rotor-tracer`, `witt-converter`,
`euclidean-validations`, `quadratic-space-validations`, `witt-metric-quadratic`,
`euclidean-metric-quadratic`, `{spaces,subspaces,bivectors,similitudes}-oracle` and
`cross-{spaces,subspaces,bivectors,similitudes}-{witt,euclidean}`, and for the geometry
`cga-geometric-space-validations`, `canonical-cga-validations`, `canonical-cga-accuracy`,
`witt-cga-accuracy` and `cga-comparison`.
Each run mirrors the C# `RunFullBenchmarks` over the C# test-space list: it prints the result lines
whose maximum error is above the display tolerance (1e-7), as the C# `PrintResults` does, and exits
non-zero if there are any. Add `--all-lines` to list every line.

## Example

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

```python
from nuga.geometry import CanonicalCGaGeometricSpace, WittCGaGeometricSpace

cga = WittCGaGeometricSpace.create(3)            # or CanonicalCGaGeometricSpace.create(3)
sphere = cga.ipns_hyper_sphere([1.0, 2.0, 0.0], 4.0)
cga.decode_ipns_blade(sphere).center             # array([1., 2., 0.])
cga.ipns_round_contains_point(sphere, [3.0, 2.0, 0.0])   # True
moved = cga.translation([0.0, 0.0, 5.0]).map_subspace(sphere)
cga.decode_ipns_blade(moved).center              # array([1., 2., 5.])
```

