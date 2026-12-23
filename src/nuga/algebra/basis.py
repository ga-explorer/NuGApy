"""Basis blades and the sign rules of their products.

A basis blade ``e_{i1} ∧ ... ∧ e_{ik}`` with ``i1 < ... < ik`` is identified by the integer whose bits
``i1, ..., ik`` are set. Python integers have no size limit, so there is no limit on the basis indices (the
C# library uses ``IndexSet`` for this).

All products are defined from the geometric product of basis blades A and B, by keeping one grade of the
result:

========  ======================  ==============================
product   meaning                 kept when
========  ======================  ==============================
``gp``    geometric product       always
``op``    outer product           A and B share no basis vector
``lcp``   left contraction        A is a subset of B
``rcp``   right contraction       B is a subset of A
``sp``    scalar product          A = B
``fdp``   fat-dot product         A ⊆ B or B ⊆ A
``hip``   Hestenes inner product  the same, and neither is a scalar
========  ======================  ==============================
"""

from __future__ import annotations

from typing import Iterable, Iterator

PRODUCTS = ("gp", "op", "lcp", "rcp", "sp", "fdp", "hip")


def grade_of(blade: int) -> int:
    """The number of basis vectors of a blade."""
    return blade.bit_count()


def indices_of(blade: int) -> tuple[int, ...]:
    """The basis vector indices of a blade, ascending."""
    return tuple(iterate_indices(blade))


def iterate_indices(blade: int) -> Iterator[int]:
    """The basis vector indices of a blade, in ascending order."""
    while blade:
        low = blade & -blade
        yield low.bit_length() - 1
        blade ^= low


def blade_of(indices: Iterable[int]) -> tuple[int, int]:
    """``(sign, blade)`` of the wedge of basis vectors in the given order; sign 0 for a repeated index."""
    blade, sign = 0, 1
    for i in indices:
        if i < 0:
            raise IndexError(f"basis index {i} must be non-negative")
        bit = 1 << i
        if blade & bit:
            return 0, 0
        if (blade >> (i + 1)).bit_count() & 1:
            sign = -sign
        blade |= bit
    return sign, blade


def swap_parity_mask(a: int) -> int:
    """``a>>1 ^ a>>2 ^ ...``. Sorting the indices of ``e_A e_B`` takes an odd number of swaps exactly when
    this mask and B share an odd number of bits."""
    s = a >> 1
    shift = 1
    n = s.bit_length()
    while shift < n:
        s ^= s >> shift
        shift <<= 1
    return s


def euclidean_gp_sign(a: int, b: int) -> int:
    """Sign of ``e_A e_B = ± e_{A Δ B}`` when all basis vectors square to +1."""
    return -1 if (swap_parity_mask(a) & b).bit_count() & 1 else 1


def op_sign(a: int, b: int) -> int:
    """Sign of the wedge of two blades, 0 if they share a basis vector."""
    return 0 if a & b else euclidean_gp_sign(a, b)


def reverse_sign(grade: int) -> int:
    """``(-1)^(k(k-1)/2)``."""
    return -1 if grade & 2 else 1


def grade_involution_sign(grade: int) -> int:
    """``(-1)^k``."""
    return -1 if grade & 1 else 1


def clifford_conjugate_sign(grade: int) -> int:
    """``(-1)^(k(k+1)/2)``."""
    return -1 if (grade + 1) & 2 else 1


def is_product_term(kind: str, a: int, b: int) -> bool:
    """True if the product ``kind`` keeps the term ``e_A e_B`` (for an orthogonal basis)."""
    common = a & b
    if kind == "gp":
        return True
    if kind == "op":
        return common == 0
    if kind == "lcp":
        return common == a
    if kind == "rcp":
        return common == b
    if kind == "sp":
        return a == b
    if kind == "fdp":
        return common == a or common == b
    if kind == "hip":
        return a != 0 and b != 0 and (common == a or common == b)
    raise ValueError(f"unknown product {kind!r}")


def product_grade(kind: str, r: int, s: int) -> int | None:
    """Grade that ``kind`` keeps for operands of grades r and s, or ``None`` if the product is zero."""
    if kind == "op":
        return r + s
    if kind == "lcp":
        return s - r if s >= r else None
    if kind == "rcp":
        return r - s if r >= s else None
    if kind == "sp":
        return 0 if r == s else None
    if kind == "fdp":
        return abs(r - s)
    if kind == "hip":
        return abs(r - s) if r and s else None
    raise ValueError(f"unknown product {kind!r}")


def blade_name(blade: int) -> str:
    """``e013``; with an index above 9, ``e(1,12)``."""
    idx = indices_of(blade)
    if idx and idx[-1] > 9:
        return "e(" + ",".join(map(str, idx)) + ")"
    return "e" + "".join(map(str, idx))
