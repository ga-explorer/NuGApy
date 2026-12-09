"""Ports of ``CGaBladeEncoding`` and ``CGaBladeKind``."""

from __future__ import annotations

from enum import Enum


class CGaBladeEncoding(Enum):
    OPNS_OR_IPNS = 0
    VGA = 1
    HGA = 2
    PGA = 3
    OPNS = 4
    IPNS = 5


class CGaBladeKind(Enum):
    UNDEFINED = 0
    DIRECTION = 1
    TANGENT = 2
    FLAT = 3
    ROUND = 4


__all__ = ["CGaBladeEncoding", "CGaBladeKind"]
