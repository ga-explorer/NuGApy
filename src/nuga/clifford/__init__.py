"""Dense Clifford algebra over a symmetric bilinear form.

This is the first skeleton of NuGA-Python, kept as a small, self-contained
multivector toolkit. The port of the C# library lives in ``nuga.spaces``,
``nuga.subspaces``, ``nuga.bivectors`` and ``nuga.similitudes``.
"""

from .form import QuadraticForm, Signature
from .multivector import Multivector

__all__ = ["QuadraticForm", "Signature", "Multivector"]
