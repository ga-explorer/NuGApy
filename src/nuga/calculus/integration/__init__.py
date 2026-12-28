"""Integrals over curves, surfaces, solids and meshes.

An :class:`IntegrationDomain` is a sum of oriented pieces. It integrates numbers and multivectors with the size of the pieces, and
functions of the directed measure, for which the fundamental theorem of geometric calculus holds::

    from nuga.algebra import GeometricAlgebra
    from nuga.calculus import cos, sin
    from nuga.calculus.integration import IntegrationDomain

    ga = GeometricAlgebra.euclidean(3)
    e1, e2, e3 = ga.vectors(np.eye(3))
    sphere = IntegrationDomain.from_parametrization(
        lambda t, p: sin(t) * (cos(p) * e1 + sin(p) * e2) + cos(t) * e3, [(0, np.pi), (0, 2 * np.pi)], periodic=[False, True])
    sphere.measure()                                    # 4π
    sphere.integrate(lambda x: x[2] ** 2)               # 4π/3

``nuga.forms`` has differential forms, which use the same domains.
"""

from .domains import IntegralEstimate, IntegrationDomain, Moments
from .quadrature import QuadratureRule

__all__ = ["IntegralEstimate", "IntegrationDomain", "Moments", "QuadratureRule"]
