"""Tolerance set used by every NuGA space and the objects built from it.

Port of ``NumericalLinearAlgebraTolerances`` from GeometricAlgebraFulcrumLib.
That type is not part of the QuadraticSpaces folder, so its default values are
not known here. The members are the ones the QuadraticSpaces code reads
(zero, geometric, equivalence, rank, convergence, metric-check tolerance);
the defaults below are chosen for double precision and can be overridden.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

MACHINE_EPSILON = 2.220446049250313e-16


@dataclass(frozen=True)
class NumericalLinearAlgebraTolerances:
    """Tolerances for the numerical decisions of the library.

    zero:        exact-zero tests (zero vectors, zero weights, zero pivots).
    geometric:   frames that agree, span/containment/isoclinicity predicates.
    equivalence: eigenvalue clustering, relative skew-symmetry, isotropy, validity.
    convergence: stopping tests of Newton and Karcher iterations.
    rank:        pseudo-inverse and singular-value cut-offs.
    dimensions:  the dimension the set was built for.
    """

    dimensions: int = 1
    zero: float = 1e-12
    geometric: float = 1e-9
    equivalence: float = 1e-10
    convergence: float = 1e-13
    rank: float = 1e-10

    # C#-style aliases --------------------------------------------------------
    @property
    def Zero(self) -> float:  # noqa: N802
        return self.zero

    @property
    def Geometric(self) -> float:  # noqa: N802
        return self.geometric

    @property
    def Equivalence(self) -> float:  # noqa: N802
        return self.equivalence

    @property
    def Convergence(self) -> float:  # noqa: N802
        return self.convergence

    @property
    def Rank(self) -> float:  # noqa: N802
        return self.rank

    # factories ---------------------------------------------------------------
    @classmethod
    def from_dimensions(cls, dimensions: int, zero_tolerance: float | None = None) -> "NumericalLinearAlgebraTolerances":
        tol = cls(dimensions=int(dimensions))
        if zero_tolerance is not None:
            tol = replace(tol, zero=float(zero_tolerance))
        return tol

    def set_dimensions(self, dimensions: int) -> "NumericalLinearAlgebraTolerances":
        return replace(self, dimensions=int(dimensions))

    def is_valid(self) -> bool:
        values = (self.zero, self.geometric, self.equivalence, self.convergence, self.rank)
        return self.dimensions >= 0 and all(math.isfinite(v) and v > 0.0 for v in values)

    def metric_check_tolerance(self, n: int | None = None) -> float:
        """Relative tolerance of Gram-based tests: the larger of the geometric tolerance and
        a multiple of the rounding error of a length-n dot product."""
        n = self.dimensions if n is None else n
        return max(self.geometric, 64.0 * MACHINE_EPSILON * max(1, n))


Tolerances = NumericalLinearAlgebraTolerances


class NumericalAccuracyWarning(RuntimeWarning):
    """Issued when a routine returns a result that does not meet its documented contract to working
    precision, for example a Euclidean fallback where a metric isometry was asked for, or a bivector
    decomposition whose blades do not commute. The result is still returned so callers can decide."""
