"""Port of ``CanonicalSimilitude``."""

from __future__ import annotations

from .quadratic import QuadraticSimilitude


class CanonicalSimilitude(QuadraticSimilitude):
    """A similitude of a :class:`CanonicalQuadraticSpace`."""


__all__ = ["CanonicalSimilitude"]
