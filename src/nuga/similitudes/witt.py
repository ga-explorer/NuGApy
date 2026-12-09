"""Port of ``WittSimilitude``."""

from __future__ import annotations

from .quadratic import QuadraticSimilitude


class WittSimilitude(QuadraticSimilitude):
    """A similitude of a :class:`WittQuadraticSpace`."""


__all__ = ["WittSimilitude"]
