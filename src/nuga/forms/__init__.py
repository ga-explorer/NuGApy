"""Forms: functions of vectors that are linear in each argument.

* :class:`BilinearForm`: a number for two vectors, such as an inertia or a stiffness.
* :class:`AlternatingForm`: a number for the k edges of a small oriented piece. It changes its sign when two edges change places.
* :class:`DifferentialForm`: an alternating form at every point, which curves, surfaces and solids can integrate.
"""

from .alternating import AlternatingForm
from .bilinear import BilinearForm, PrincipalAxes
from .differential import DifferentialForm

__all__ = ["AlternatingForm", "BilinearForm", "DifferentialForm", "PrincipalAxes"]
