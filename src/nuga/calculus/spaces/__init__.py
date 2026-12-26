"""Derivatives of functions of the vectors, bivectors, blades and similitudes of the quadratic spaces."""

from .geodesics import *  # noqa: F401,F403
from .geodesics import __all__ as _geodesics
from .operators import *  # noqa: F401,F403
from .operators import __all__ as _operators
from .rates import QuadraticSimilitudeRate, QuadraticSubspaceRate
from .sensitivity import *  # noqa: F401,F403
from .sensitivity import __all__ as _sensitivity
from .tangents import *  # noqa: F401,F403
from .tangents import __all__ as _tangents

__all__ = sorted([*_geodesics, *_operators, *_sensitivity, *_tangents, "QuadraticSimilitudeRate", "QuadraticSubspaceRate"])
