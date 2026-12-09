"""Port of ``EuclideanSimilitude``."""

from __future__ import annotations

from .quadratic import QuadraticSimilitude


class EuclideanSimilitude(QuadraticSimilitude):
    """A similitude of a Euclidean quadratic space; adds ``get_primary_rotation_angle`` (inherited)."""


__all__ = ["EuclideanSimilitude"]
