"""Port of the C# ``Geometry`` folder: affine subspaces, PGA and CGA (canonical and Witt layouts)."""

from .affine import AffineSubspace
from .canonical_cga import CanonicalCGaGeometricSpace
from .cga_components import CanonicalCGaBladeComponents, CGaBladeComponents, WittCGaBladeComponents
from .enums import CGaBladeEncoding, CGaBladeKind
from .pga import PGaGeometricSpace
from .witt_cga import WittCGaGeometricSpace
from ._vectors import DualQuaternion, PolarAngle

__all__ = [
    "AffineSubspace", "CanonicalCGaGeometricSpace", "CGaBladeComponents", "CanonicalCGaBladeComponents",
    "WittCGaBladeComponents", "CGaBladeEncoding", "CGaBladeKind", "PGaGeometricSpace", "WittCGaGeometricSpace", "DualQuaternion", "PolarAngle",
]
