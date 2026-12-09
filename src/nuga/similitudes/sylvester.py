"""Port of ``SylvesterSimilitude``."""

from __future__ import annotations

from .quadratic import QuadraticSimilitude


class SylvesterSimilitude(QuadraticSimilitude):
    """A similitude of a :class:`SylvesterQuadraticSpace`."""


__all__ = ["SylvesterSimilitude"]
