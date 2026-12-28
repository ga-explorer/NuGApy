"""NuGApy: numerical geometric algebra over real quadratic spaces (imported as ``nuga``).

Python port of the C# library NuGA.NET: its ``QuadraticSpaces``, ``GeometricAlgebra`` and ``SymmetryOperators``
folders, and the parts of ``LinearAlgebra`` that NumPy and SciPy do not cover. See docs/NuGApy_Math_Guide.adoc and docs/NuGApy_API_Guide.adoc.

Subpackages
-----------
``nuga.spaces``       quadratic spaces (Grassmann, Euclidean, Canonical, Sylvester, Witt)
``nuga.subspaces``    blades: weighted subspaces with their geometric algebra
``nuga.bivectors``    grade-2 elements, Lie algebra, exponentials
``nuga.similitudes``  scaled versors (products of reflections)
``nuga.outermorphisms``  linear maps between two quadratic spaces, on blades, bivectors and multivectors, and their generators
``nuga.forms``        bilinear forms (inertia, stiffness, weights, principal axes and modes), alternating and differential forms
``nuga.calculus``     exact derivatives of functions of multivectors and of the objects of a space; ``nuga.calculus.integration``: integrals
``nuga.converters``   coordinate converters between metric representations
``nuga.geometry``     PGA, CGA (canonical and Witt layouts) and affine subspaces
``nuga.kernels``      shared numerical kernels (dot products, compensated sums, linear algebra)
``nuga.validations``  ports of the C# validation suites (``python -m nuga.validations``)
``nuga.algebra``      full multivectors: sparse geometric algebra of any metric, outermorphisms, versors, frames, CGA
``nuga.symmetry``     symmetry operators of vector signals: Clarke/Park, Fourier modes, polarization, time-frequency
``nuga.linalg``       planar rotations, reflections, directional scalings, quaternions and dual quaternions
``nuga.signals``      vector-valued signals: batched polar scale-rotations, VV convolution, planar Fourier transforms

``nuga.clifford`` is the former name of ``nuga.algebra`` and only forwards to it, with a deprecation warning.
"""

from .tolerances import NumericalAccuracyWarning, NumericalLinearAlgebraTolerances, Tolerances

__all__ = ["NumericalAccuracyWarning", "NumericalLinearAlgebraTolerances", "Tolerances"]
__version__ = "0.15.0"


def __getattr__(name):  # lazy re-exports, so importing nuga stays cheap
    from importlib import import_module

    table = {"GeometricAlgebra": ".algebra", "Multivector": ".algebra", "Quaternion": ".linalg",
             "DualQuaternion": ".linalg", "QuadraticSpaceBasisSpecs": ".spaces.basis_specs",
             "Outermorphism": ".outermorphisms", "OperatorOutermorphism": ".outermorphisms",
             "OuterDerivation": ".outermorphisms", "BilinearForm": ".forms",
             "AlternatingForm": ".forms", "DifferentialForm": ".forms"}
    for family, space in (("grassmann", "GrassmannSpace"), ("euclidean", "EuclideanQuadraticSpace"),
                          ("canonical", "CanonicalQuadraticSpace"), ("sylvester", "SylvesterQuadraticSpace"),
                          ("witt", "WittQuadraticSpace")):
        prefix = space.replace("QuadraticSpace", "").replace("Space", "")
        table[space] = f".spaces.{family}"
        table[f"{prefix}Subspace"] = f".subspaces.{family}"
        table[f"{prefix}Bivector"] = f".bivectors.{family}"
        table[f"{prefix}Similitude"] = f".similitudes.{family}"
    if name in table:
        return getattr(import_module(table[name], __name__), name)
    raise AttributeError(name)
