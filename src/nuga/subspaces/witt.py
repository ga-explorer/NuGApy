"""Port of ``WittSubspace``: a blade of a :class:`WittQuadraticSpace` (no overrides in C#)."""

from __future__ import annotations

from .quadratic import QuadraticSubspace


class WittSubspace(QuadraticSubspace):
    __slots__ = ()


__all__ = ["WittSubspace"]
