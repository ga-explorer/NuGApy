"""Tolerance set shared by spaces and the objects they build.

Mirrors a subset of ``NumericalLinearAlgebraTolerances`` from the C# library.
Only the members this skeleton uses are present; more can be added as the
port grows (geometric, convergence, rank).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tolerances:
    """Absolute and relative tolerances.

    zero:
        Exact-zero tests, such as an eigenvalue of the metric counting as zero
        or a vector counting as the zero vector.
    equivalence:
        Relative tests, such as the symmetry check of the metric matrix and
        the isotropy (null) test of a non-zero vector.
    """

    zero: float = 1e-12
    equivalence: float = 1e-10

    def __post_init__(self) -> None:
        if not (self.zero > 0 and self.equivalence > 0):
            raise ValueError("tolerances must be positive")

    @classmethod
    def from_dimensions(cls, n: int) -> "Tolerances":
        """Defaults that scale mildly with the dimension ``n``."""
        if n < 0:
            raise ValueError("dimension must be non-negative")
        scale = max(1, n)
        return cls(zero=1e-12 * scale, equivalence=1e-10 * scale)
