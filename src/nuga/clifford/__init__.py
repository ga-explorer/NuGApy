"""Old name of :mod:`nuga.algebra`, kept so that existing code runs.

``QuadraticForm``, ``Signature`` and ``Multivector`` work as before. Multivectors are now sparse, have no limit on the
dimension, and have the full set of products and functions of :mod:`nuga.algebra`.
"""

import warnings

from ..algebra import Multivector, QuadraticForm, Signature

warnings.warn("nuga.clifford is now nuga.algebra; import from there instead", DeprecationWarning, stacklevel=2)

__all__ = ["QuadraticForm", "Signature", "Multivector"]
