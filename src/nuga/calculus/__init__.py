"""Geometric calculus: derivatives of functions of multivectors and of the objects of the quadratic spaces.

The derivatives are exact up to rounding. No operation uses a step size or complex numbers. A function is evaluated on
objects that carry their derivatives, and every operation has its own derivative rule.

This package differentiates functions of multivectors of ``nuga.algebra``, to any order::

    from nuga.algebra import GeometricAlgebra
    from nuga import calculus as gc

    ga = GeometricAlgebra.euclidean(3)
    x, a = ga.vector(1, 2, 3), ga.vector(0, 1, 0)
    gc.differential(lambda x: x * x * x, x, a)      # the derivative along a
    gc.gradient(lambda x: (x * x).scalar_part, x)   # 2 x

``nuga.calculus.spaces`` has the same operators for vectors, bivectors, blades and similitudes of the quadratic spaces.
Its cost is polynomial in the dimension.
"""

from .manifolds import ManifoldPoint, PrincipalCurvatures, VectorManifold
from .multivector_jet import MultivectorJet, outermorphism, versor_map
from .operators import *  # noqa: F401,F403
from .operators import __all__ as _operators
from .scalar_jet import *  # noqa: F401,F403
from .scalar_jet import __all__ as _scalars
from .truncation import Truncation

__all__ = sorted(["ManifoldPoint", "MultivectorJet", "PrincipalCurvatures", "Truncation", "VectorManifold", "outermorphism", "versor_map", *_operators, *_scalars])
