"""Sparse geometric algebra with full multivectors (the port of the C# ``NuGA.NET.GeometricAlgebra``).

:class:`GeometricAlgebra` is the entry point: a metric plus factories. :class:`Multivector` is the element type.

>>> from nuga.algebra import GeometricAlgebra
>>> ga = GeometricAlgebra.euclidean()
>>> a, b = ga.vector(1, 2, 3), ga.vector_term(70, 2.5)
>>> (a ^ b).grades()
[2]

The other modules build on it: ``maps`` (outermorphisms, rotors, versors, projectors), ``frames`` (vector frames,
Gram-Schmidt, blade subspaces), ``conformal`` (conformal space), ``bivectors`` (numerical algorithms), and ``convert``
(conversions to and from the subspaces, bivectors and similitudes of the quadratic spaces).
"""

from .algebra import GeometricAlgebra, as_algebra
from .basis import blade_name, blade_of, grade_of, indices_of
from .bivectors import (BivectorPlane, align_bivectors_4d, clustering_index, exp_bivector_4d, invariant_planes,
                        is_near_tridiagonal, tridiagonalize)
from .conformal import ConformalSpace
from .convert import (blade_factors, blade_from_columns, from_bivector, from_similitude, from_subspace, to_bivector,
                      to_similitude, to_subspace)
from .form import QuadraticForm, Signature, Tolerances
from .frames import BladeSubspace, GramSchmidtFrame, VectorFrame
from .maps import (LinearMap, MapSequence, Outermorphism, Projector, Reflector, Rotor, ScalingRotor, Versor,
                   euclidean_unit_normal, householder_qr, rotation_half_angle_and_plane)
from .multivector import Multivector

__all__ = [
    "GeometricAlgebra", "Multivector", "QuadraticForm", "Signature", "Tolerances", "as_algebra",
    "blade_name", "blade_of", "grade_of", "indices_of",
    "LinearMap", "MapSequence", "Outermorphism", "Projector", "Reflector", "Rotor", "ScalingRotor", "Versor",
    "euclidean_unit_normal", "householder_qr", "rotation_half_angle_and_plane",
    "BladeSubspace", "GramSchmidtFrame", "VectorFrame", "ConformalSpace",
    "BivectorPlane", "align_bivectors_4d", "clustering_index", "exp_bivector_4d", "invariant_planes",
    "is_near_tridiagonal", "tridiagonalize",
    "blade_factors", "blade_from_columns", "from_bivector", "from_similitude", "from_subspace",
    "to_bivector", "to_similitude", "to_subspace",
]
