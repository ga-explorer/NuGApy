"""Linear maps between quadratic spaces, extended to blades, bivectors and multivectors.

:class:`Outermorphism` maps an n-dimensional space to an m-dimensional one, and :class:`OperatorOutermorphism` maps a space to
itself. Use a similitude where the map is one: it is more accurate, and it has an exact inverse and a logarithm.

:class:`OutermorphismSvd` and :class:`PolarDecomposition` split a map into stretches and an isometry. :class:`OuterDerivation` is the
velocity of a linear flow, and its exponential is an outermorphism.

:class:`nuga.algebra.Outermorphism` is a different class. It maps the multivectors of a single algebra, which need not have a
finite dimension.
"""

from .decompositions import BoostAndRotation, OutermorphismSvd, PolarDecomposition
from .derivation import OuterDerivation
from .outermorphism import OperatorOutermorphism, Outermorphism, OutermorphismKind

__all__ = ["BoostAndRotation", "OperatorOutermorphism", "OuterDerivation", "Outermorphism", "OutermorphismKind", "OutermorphismSvd", "PolarDecomposition"]
