"""Old name of :mod:`nuga.algebra.multivector`, with the function ``vectors``."""

from collections.abc import Sequence

from numpy.typing import ArrayLike

from ..algebra import Multivector, QuadraticForm

__all__ = ["Multivector", "vectors"]


def vectors(space: QuadraticForm, rows: Sequence[ArrayLike]) -> list[Multivector]:
    """One vector for each row of coordinates."""
    return [Multivector.vector(space, row) for row in rows]
