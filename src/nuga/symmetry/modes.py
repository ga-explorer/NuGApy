"""The decomposition of a space into the modes of any symmetry group, computed numerically (Theorem 1).

A mode is one kind of irreducible piece of the space with all its copies. The bases of the copies are chosen so that the group
acts by the same matrix on each of them. An operator that commutes with the group is then one small matrix for each mode, with
real, complex or quaternion entries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .commutant import IrreducibleType, IsotypicComponent
from .groups import SymmetryGroup

# The matrices of the left products with 1, i, j and k on ℝ⁴ = ℍ.
_UNITS = np.zeros((4, 4, 4))
for _k, _rows in enumerate(([0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0])):
    for _i, _j in enumerate(_rows):
        _UNITS[_k, _i, _j] = 1.0
_UNITS[1, 0, 1] = _UNITS[1, 2, 3] = _UNITS[2, 0, 2] = _UNITS[2, 3, 1] = _UNITS[3, 0, 3] = _UNITS[3, 1, 2] = -1.0


@dataclass(frozen=True)
class Mode:
    """All copies of one irreducible piece."""

    type: IrreducibleType
    """The numbers that commute with the group on one piece."""
    basis: np.ndarray = field(repr=False)
    """``basis[:, a, i]`` is the vector i of the copy a. The vectors are orthonormal, and the group acts on i in the same way for
    every a. For complex and quaternion modes the vectors i come in groups v, Iv or v, Iv, Jv, Kv."""

    @property
    def multiplicity(self) -> int:
        """The number m of copies of the irreducible piece."""
        return self.basis.shape[1]

    @property
    def irrep_dimension(self) -> int:
        """The real dimension of the irreducible piece."""
        return self.basis.shape[2]

    @property
    def size(self) -> int:
        """The number of rows of :meth:`block`: m, or 2m for a quaternion mode."""
        return self.multiplicity * (2 if self.type == IrreducibleType.QUATERNIONIC else 1)

    @property
    def repetitions(self) -> int:
        """How often an operator of the class repeats its block."""
        return self.irrep_dimension // int(self.type)

    @property
    def component(self) -> IsotypicComponent:
        """The mode as a term of Theorem 1."""
        return IsotypicComponent(f"{self.type.name.lower()} mode", self.type, self.irrep_dimension, self.multiplicity)

    @property
    def analysis(self) -> np.ndarray:
        """The matrices Uᵢ of the coordinates zᵢ = Uᵢ x, with the shape (repetitions, size, D).

        An operator of the class maps every zᵢ to B zᵢ with the same block B. The coordinates are real for a real mode and complex
        otherwise.
        """
        e = self.basis.transpose(2, 1, 0)  # (i, a, D)
        if self.type == IrreducibleType.REAL:
            return e
        if self.type == IrreducibleType.COMPLEX:
            return e[0::2] + 1j * e[1::2]
        # A quaternion x₀ + x₁i + x₂j + x₃k is z₁ + j z₂ with z₁ = x₀ + x₁i and z₂ = x₂ − x₃i.
        return np.concatenate([e[0::4] + 1j * e[1::4], e[2::4] - 1j * e[3::4]], axis=1)

    def coordinates(self, x) -> np.ndarray:
        """The coordinates of a vector, one column for each repetition."""
        return (self.analysis @ np.asarray(x, dtype=np.float64)).T

    def vector(self, coordinates) -> np.ndarray:
        """The part of a vector in this mode, from its coordinates."""
        return np.einsum("iad,ai->d", self.analysis.conj(), np.asarray(coordinates)).real

    def coefficients(self, matrix) -> np.ndarray:
        """The matrix over ℝ, ℂ or ℍ of the nearest operator of the class. The last index counts the parts 1, i, j and k."""
        e, a = self.basis, np.asarray(matrix, dtype=np.float64)
        k = int(self.type)
        d, m = self.irrep_dimension, self.multiplicity
        image = np.tensordot(e, a @ e.reshape(len(e), -1), (0, 0)).reshape(m, d // k, k, m, d // k, k)
        return np.einsum("arsbrt,ust->abu", image, _UNITS[:k, :k, :k]) / d

    def block(self, matrix) -> np.ndarray:
        """The transfer block of the nearest operator of the class. It is real, complex, or complex with 2 × 2 quaternion parts."""
        return self.block_of(self.coefficients(matrix))

    def block_of(self, coefficients) -> np.ndarray:
        """The transfer block with the given matrix over ℝ, ℂ or ℍ."""
        c = np.asarray(coefficients, dtype=np.float64)
        if self.type == IrreducibleType.REAL:
            return c[..., 0]
        if self.type == IrreducibleType.COMPLEX:
            return c[..., 0] + 1j * c[..., 1]
        p, q = c[..., 0] + 1j * c[..., 1], c[..., 2] - 1j * c[..., 3]
        return np.block([[p, -q.conj()], [q, p.conj()]])

    def operator(self, block) -> np.ndarray:
        """The operator on the whole space with this block, and zero on the other modes."""
        u = self.analysis
        return np.einsum("iad,ab,ibe->de", u.conj(), np.asarray(block), u, optimize=True).real

    @property
    def projector(self) -> np.ndarray:
        """The orthogonal projection onto the mode."""
        e = self.basis.reshape(len(self.basis), -1)
        return e @ e.T

    @property
    def real_bases(self) -> list[np.ndarray]:
        """The real basis of each repetition. Operators of the class map its span to itself, and no smaller subspace exists."""
        u = self.analysis
        if self.type == IrreducibleType.REAL:
            return [v.T.copy() for v in u]
        return [np.hstack([v.real.T, v.imag.T]) for v in u]


class ModeDecomposition:
    """The modes of a symmetry group.

    It works for every :class:`~nuga.symmetry.groups.SymmetryGroup`, also for your own
    :class:`~nuga.symmetry.groups.FiniteMatrixGroup`. The order of the modes depends only on the group: small pieces first, and
    pieces on which the generators have large traces first. The bases inside a mode are not unique.
    """

    def __init__(self, group: SymmetryGroup) -> None:
        self.group = group
        rng, n = np.random.default_rng(1), group.dimension
        # The eigenspaces of a random symmetric operator of the class are irreducible, because equal eigenvalues are unlikely.
        best = None
        for _ in range(4):
            a = rng.uniform(-1.0, 1.0, (n, n))
            values, vectors = np.linalg.eigh(_symmetric(group.average(a + a.T)))
            limit = 1e-9 * max(1.0, float(np.max(np.abs(values))))
            steps = np.diff(values)
            cuts = np.flatnonzero(steps > limit) + 1
            gap = float(np.min(steps[cuts - 1], initial=np.inf))
            if best is None or (len(cuts), gap) > (len(best[0]), best[1]):
                best = cuts, gap, vectors
        cuts, _, vectors = best
        # The same operator with the eigenvalues 0, 1, 2, … has larger gaps, and so more accurate eigenspaces.
        labels = np.zeros(n)
        labels[cuts] = 1.0
        labels = np.cumsum(labels)
        _, vectors = np.linalg.eigh(_symmetric(group.average((vectors * labels) @ vectors.T)))
        pieces = np.split(vectors, cuts, axis=1)
        tests = [group.average(rng.uniform(-1.0, 1.0, (n, n))) for _ in range(3)]
        modes, left = [], pieces
        while left:
            first, rest = left[0], []
            copies = [first]
            for w in left[1:]:
                link = max((w.T @ t @ first for t in tests), key=np.linalg.norm) if w.shape == first.shape else np.zeros((1, 1))
                size = np.linalg.norm(link, 2)
                if size > 1e-6:
                    # A map between irreducible pieces that commutes with the group is a multiple of an orthogonal matrix.
                    u, _, vt = np.linalg.svd(link)
                    copies.append(w @ (u @ vt))
                else:
                    rest.append(w)
            left = rest
            modes.append(self._create(copies, tests))
        self.modes: list[Mode] = sorted(modes, key=self._order)
        links = [np.max(np.abs(tests[0] @ g - g @ tests[0])) for g in group.generators]
        if self.defect(tests[0]) > 1e-9 or max(links, default=0.0) > 1e-9:
            raise ValueError("the modes could not be separated. The average of the group does not fit its generators.")

    def _create(self, copies: list[np.ndarray], tests: list[np.ndarray]) -> Mode:
        first = copies[0]
        d = first.shape[1]
        skew = [first.T @ (t - t.T) @ first for t in tests]
        units = []
        for x in skew:
            for u in units:
                x = x - u * (np.sum(u * x) / d)
            size = np.linalg.norm(x) / np.sqrt(d)
            if size > 1e-6:
                units.append(x / size)
        kind = {0: IrreducibleType.REAL, 1: IrreducibleType.COMPLEX}.get(len(units), IrreducibleType.QUATERNIONIC)
        turn = np.eye(d)
        if units:
            i = units[0]
            if kind == IrreducibleType.COMPLEX:
                # The sign of i: the first generator that turns the piece turns it from v to Iv.
                angles = [float(np.sum(i * (first.T @ g @ first))) for g in self.group.generators]
                if next((a for a in angles if abs(a) > 1e-9 * d), 1.0) < 0.0:
                    i = -i
                family = [np.eye(d), i]
            else:
                family = [np.eye(d), i, units[1], i @ units[1]]
            columns = np.zeros((d, 0))
            while columns.shape[1] < d:
                left = np.eye(d) - columns @ columns.T
                v = left[:, int(np.argmax(np.diag(left)))]
                columns = np.column_stack([columns, *[f @ v / np.linalg.norm(v) for f in family]])
            turn = columns
        return Mode(kind, np.stack([w @ turn for w in copies], axis=1))

    def _order(self, mode: Mode) -> tuple:
        first = mode.basis[:, 0]
        traces = [round(-float(np.trace(first.T @ g @ first)), 6) for g in self.group.generators]
        turns = [round(-float(np.sum(first[:, 1::2] * (g @ first[:, 0::2]))), 6) if mode.irrep_dimension % 2 == 0 else 0.0
                 for g in self.group.generators] if mode.type == IrreducibleType.COMPLEX else []
        return mode.irrep_dimension, traces, turns

    @property
    def components(self) -> list[IsotypicComponent]:
        """The terms of Theorem 1, for :func:`~nuga.symmetry.commutant.schur_prediction`."""
        return [m.component for m in self.modes]

    @property
    def dimension(self) -> int:
        """The dimension of the operator class, Σ m² dim 𝔻."""
        return sum(c.transfer_dimension for c in self.components)

    def blocks(self, matrix) -> list[np.ndarray]:
        """The transfer block of each mode, for the nearest operator of the class."""
        return [m.block(matrix) for m in self.modes]

    def operator(self, blocks) -> np.ndarray:
        """The operator of the class with these transfer blocks."""
        return sum(m.operator(b) for m, b in zip(self.modes, blocks, strict=True))

    def defect(self, matrix) -> float:
        """The largest entry of a matrix minus its nearest operator of the class, relative to the largest entry of the matrix."""
        a = np.asarray(matrix, dtype=np.float64)
        size = float(np.max(np.abs(a), initial=0.0))
        return float(np.max(np.abs(a - self.operator(self.blocks(a))))) / size if size else 0.0

    def __iter__(self):
        return iter(self.modes)

    def __len__(self) -> int:
        return len(self.modes)

    def __getitem__(self, index: int) -> Mode:
        return self.modes[index]


def _symmetric(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


__all__ = ["Mode", "ModeDecomposition"]
