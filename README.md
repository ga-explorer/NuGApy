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
layouts, and affine subspaces. It is a faithful port of the C# NuGA
`QuadraticSpaces` library ([GeometricAlgebraFulcrumLib](https://github.com/ga-explorer/GeometricAlgebraFulcrumLib))
to NumPy and SciPy, and every class family is validated by Python ports of the
original C# accuracy evaluators.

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
- **Validated, not just tested.** The `python -m nuga.validations` runner
  ports the complete C# validation suites: every space, blade, bivector, and
  similitude family, the converters, and all five geometry validators.
- **Documented in depth.** A 50-page mathematical reference and an 82-page API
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

## Installation

NuGApy requires **Python 3.13 or later** (the error-free kernels use
`math.fma`), with NumPy ≥ 1.24 and SciPy ≥ 1.11.

### macOS and Linux

```bash
git clone [https://github.com/ga-explorer/NuGApy.git](https://github.com/ga-explorer/NuGApy.git)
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
git clone [https://github.com/ga-explorer/NuGApy.git](https://github.com/ga-explorer/NuGApy.git)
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
git clone [https://github.com/ga-explorer/NuGApy.git](https://github.com/ga-explorer/NuGApy.git)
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
C# validations do not run, against independent NumPy/SciPy references) and
`large-dimensions` (the core pipeline of every metric family up to n = 256, for
example `python -m nuga.validations large-dimensions --max 256 --trials 1`).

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
| [NuGApy Math Guide](docs/NuGApy_Math_Guide.pdf) ([HTML](docs/NuGApy_Math_Guide.html), [AsciiDoc](docs/NuGApy_Math_Guide.adoc)) | The complete mathematical reference: metric classification by Sylvester and Witt reduction, the isometry group and its Lie algebra, blades and their geometric algebra, bivectors, similitudes, and every algorithm with its tolerances and costs (≈50 pages) |
| [NuGApy API Guide](docs/NuGApy_API_Guide.pdf) ([HTML](docs/NuGApy_API_Guide.html), [AsciiDoc](docs/NuGApy_API_Guide.adoc)) | The software reference: package layout, class hierarchy, conventions, the public API of every class family, and verified usage examples (≈82 pages) |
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
│  ├─ kernels/        shared compensated and error-free numerical kernels
│  ├─ validations/    ports of the C# validation suites (python -m nuga.validations)
│  ├─ clifford/       a small dense multivector toolkit (early skeleton)
│  └─ tolerances.py   NumericalLinearAlgebraTolerances
├─ tests/             unit tests run by pytest
├─ validation-runs/   recorded validation output
├─ docs/              the Math Guide and the API Guide (AsciiDoc, HTML, PDF)
└─ NuGApy_Complete_Tutorial.ipynb
```

## Status and C# heritage

NuGApy is version **0.5.0.dev0**. All five space families and the geometry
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
archive ([https://doi.org/10.5281/zenodo.25012349](https://doi.org/10.5281/zenodo.25012349)):

> Ahmad Hosny Eid. (2026). *NuGApy: Numerical geometric algebra for Python — over real quadratic spaces of any signature* (v0.5.0.dev0). Zenodo. https://doi.org/10.5281/zenodo.25012349

```bibtex
@software{nugapy_25012349,
  author       = {Hosny Eid, Ahmad},
  title        = {NuGApy: Numerical geometric algebra for Python — over real quadratic spaces of any signature},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v0.5.0.dev0},
  doi          = {10.5281/zenodo.25012349},
  url          = {[https://doi.org/10.5281/zenodo.25012349](https://doi.org/10.5281/zenodo.25012349)}
}
```

## License

Released under the [MIT License](LICENSE).