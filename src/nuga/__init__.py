"""NuGApy: numerical geometric algebra over real quadratic spaces (imported as ``nuga``).

Python port of the C# NuGA ``QuadraticSpaces`` library (GeometricAlgebraFulcrumLib),
including its ``Geometry`` folder. See docs/NuGApy_Math_Guide.adoc and docs/NuGApy_API_Guide.adoc.

Subpackages
-----------
``nuga.spaces``       quadratic spaces (Grassmann, Euclidean, Canonical, Sylvester, Witt)
``nuga.subspaces``    blades: weighted subspaces with their geometric algebra
``nuga.bivectors``    grade-2 elements, Lie algebra, exponentials
``nuga.similitudes``  scaled versors (products of reflections)
``nuga.converters``   coordinate converters between metric representations
``nuga.geometry``     PGA, CGA (canonical and Witt layouts) and affine subspaces
``nuga.kernels``      shared numerical kernels (dot products, compensated sums, linear algebra)
``nuga.validations``  ports of the C# validation suites (``python -m nuga.validations``)
``nuga.clifford``     a small dense multivector toolkit (the first skeleton)
``nuga.signals``      vector-valued signals: batched polar scale-rotations, VV convolution, planar Fourier transforms
"""

from .tolerances import NumericalAccuracyWarning, NumericalLinearAlgebraTolerances, Tolerances

__all__ = ["NumericalAccuracyWarning", "NumericalLinearAlgebraTolerances", "Tolerances"]
__version__ = "0.5.0.dev0"


def __getattr__(name):  # lazy re-exports, so importing nuga stays cheap
    from importlib import import_module

    table = {}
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
