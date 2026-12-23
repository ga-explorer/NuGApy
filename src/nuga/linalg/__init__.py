"""Rotations, reflections, scalings, quaternions and dual quaternions (from the C# ``LinearAlgebra`` folder).

Vectors and matrices are NumPy arrays; only the types that NumPy does not have are defined here.

``nuga.linalg.maps``         maps of ℝⁿ stored by planes and directions, and factorizations of matrices into them
``nuga.linalg.quaternions``  quaternions, dual quaternions, and points, lines and planes of 3-D space
"""

from ..kernels.orthogonal import OrthogonalMatrixDecomposition, RotationPlane, is_near_orthogonal
from .maps import (DirectedMap, DirectionalScaling, HyperplaneReflection, MapSequence, PlanarRotation, angle_between,
                   half_angle, interpolate_orthonormal_frames)
from .quaternions import DualNumber, DualQuaternion, Quaternion, ScrewParameters, blend

__all__ = ["DirectedMap", "DirectionalScaling", "DualNumber", "DualQuaternion", "HyperplaneReflection", "MapSequence",
           "OrthogonalMatrixDecomposition", "PlanarRotation", "Quaternion", "RotationPlane", "ScrewParameters",
           "angle_between", "blend", "half_angle", "interpolate_orthonormal_frames", "is_near_orthogonal"]
