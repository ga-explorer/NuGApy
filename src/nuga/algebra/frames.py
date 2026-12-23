"""Vector frames and subspaces of blades."""

from __future__ import annotations

import math
from typing import Iterable, Iterator, Sequence

import numpy as np

from .algebra import GeometricAlgebra, as_algebra
from .maps import MapSequence, Outermorphism, Rotor
from .multivector import Multivector


class VectorFrame:
    """An ordered list of vectors."""

    def __init__(self, vectors: Iterable[Multivector]) -> None:
        self.vectors: tuple[Multivector, ...] = tuple(vectors)
        if not self.vectors:
            raise ValueError("a frame needs at least one vector")
        self.algebra: GeometricAlgebra = self.vectors[0].algebra
        for v in self.vectors:
            if v.algebra != self.algebra or not v.is_k_vector(1):
                raise ValueError("a frame consists of vectors of one algebra")

    @classmethod
    def from_matrix(cls, algebra, matrix) -> "VectorFrame":
        """One vector for each column."""
        return cls(as_algebra(algebra).vectors(matrix))

    @classmethod
    def basis(cls, algebra, n: int | None = None) -> "VectorFrame":
        """The frame of the first n basis vectors."""
        algebra = as_algebra(algebra)
        return cls(algebra.vector_term(i) for i in range(algebra._size(n)))

    def __len__(self) -> int:
        return len(self.vectors)

    def __getitem__(self, i: int) -> Multivector:
        return self.vectors[i]

    def __iter__(self) -> Iterator[Multivector]:
        return iter(self.vectors)

    def to_matrix(self, n: int | None = None) -> np.ndarray:
        """The vectors as columns."""
        if n is None:
            d = self.algebra.dimension
            n = d if d is not None else max(v.span_dimension for v in self.vectors)
        return np.column_stack([v.to_vector(n) for v in self.vectors])

    def gram_matrix(self) -> np.ndarray:
        """Inner products in the metric of the algebra."""
        f = self.to_matrix()
        g = f.T @ self.algebra.metric_matrix(f.shape[0]) @ f
        return 0.5 * (g + g.T)

    def euclidean_angles(self) -> np.ndarray:
        """Matrix of the Euclidean angles between the vectors, in radians."""
        q = self.to_matrix()
        q = q / np.linalg.norm(q, axis=0)
        # 2·atan2(|a - b|, |a + b|) keeps small angles accurate.
        d = np.linalg.norm(q[:, :, None] - q[:, None, :], axis=0)
        s = np.linalg.norm(q[:, :, None] + q[:, None, :], axis=0)
        return 2.0 * np.arctan2(d, s)

    def is_orthonormal(self, tolerance: float = 1e-10) -> bool:
        """True if the vectors are orthogonal and square to ±1 in the metric."""
        g = self.gram_matrix()
        return bool(np.all(np.abs(np.abs(g) - np.eye(len(self))) <= tolerance))

    def blade(self) -> Multivector:
        """The outer product of the vectors; zero if they are dependent."""
        return self.algebra.outer_product(self.vectors)

    def reciprocal(self) -> "VectorFrame":
        """Vectors ``f^i`` in the span of the frame with ``f^i · f_j = δ_ij``."""
        from ..kernels import linalg as la

        f = self.to_matrix()
        m = self.algebra.metric_matrix(f.shape[0])

        def inverse_gram_product(q: np.ndarray) -> np.ndarray | None:
            lam, v = np.linalg.eigh(q.T @ m @ q)
            size = max(float(np.max(np.abs(m))), float(np.max(np.abs(lam))))
            return ((q @ v) / lam) @ v.T if float(np.min(np.abs(lam))) > 1e-12 * size else None

        x = la.reciprocal_frame(f, 1e-12, inverse_gram_product)
        if x is None:
            raise ValueError("the frame is dependent or spans a degenerate subspace")
        return VectorFrame.from_matrix(self.algebra, x)

    def gram_schmidt(self) -> "GramSchmidtFrame":
        """The :class:`GramSchmidtFrame` of the vectors."""
        return GramSchmidtFrame(self)

    def rotors_to(self, target: "VectorFrame") -> MapSequence:
        """Rotors that take this orthonormal frame to another one, vector by vector."""
        return Rotor.from_frames(self.vectors, target.vectors)

    def has_same_handedness(self, other: "VectorFrame") -> bool:
        """True if the outer products of both frames have the same orientation."""
        return float(np.linalg.det(self.to_matrix())) * float(np.linalg.det(other.to_matrix())) > 0.0

    def outermorphism(self) -> Outermorphism:
        """The map that takes ``e_i`` to the i-th vector of the frame."""
        return Outermorphism(self.algebra, self.to_matrix())


class GramSchmidtFrame:
    """Euclidean orthonormal frame of a list of vectors, by a QR factorization with positive diagonal.

    ``direction_norms[i]`` is the length of the part of vector i that is orthogonal to the vectors before it. For
    the derivatives of a curve, the ratios of consecutive norms are the :meth:`curvatures`, which
    also scale the :meth:`darboux_blades`.
    """

    def __init__(self, vectors: VectorFrame | Sequence[Multivector]) -> None:
        frame = vectors if isinstance(vectors, VectorFrame) else VectorFrame(vectors)
        a = frame.to_matrix(max(len(frame), max(v.span_dimension for v in frame)))
        q, r = np.linalg.qr(a)
        signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
        self.direction_norms: np.ndarray = np.abs(np.diag(r))
        self.unit_directions = VectorFrame.from_matrix(frame.algebra, q * signs)

    def directions(self) -> list[Multivector]:
        """The orthonormal vectors ``u_i`` of the frame."""
        return [u * s for u, s in zip(self.unit_directions, self.direction_norms.tolist())]

    def curvatures(self) -> np.ndarray:
        """``|d_{i+1}| / |d_i|``."""
        d = self.direction_norms
        with np.errstate(divide="ignore", invalid="ignore"):
            return d[1:] / d[:-1]

    def darboux_blades(self) -> list[Multivector]:
        """``κ_i u_i ∧ u_{i+1}``."""
        u = self.unit_directions
        return [u[i].op(u[i + 1]) * k for i, k in enumerate(self.curvatures().tolist())]

    def darboux_bivector(self) -> Multivector:
        """The sum of the Darboux blades."""
        return sum(self.darboux_blades(), self.unit_directions.algebra.zero())


class BladeSubspace:
    """The subspace spanned by a non-null blade A, with the operations of the metric of the algebra."""

    def __init__(self, blade: Multivector) -> None:
        if not blade.is_k_vector() or blade.is_zero:
            raise ValueError("a subspace needs a non-zero blade")
        self.blade = blade
        self.algebra = blade.algebra
        self.grade = blade.grades()[0]
        s = blade.norm_squared()
        if not abs(s) > 1e-14 * blade.enorm_squared():
            raise ValueError("the blade is null, so it has no inverse and no orthogonal projection")
        self.blade_inverse = blade.versor_inverse()

    def project(self, x: Multivector) -> Multivector:
        """``(X ⌋ A⁻¹) ⌋ A``."""
        return x.lcp(self.blade_inverse).lcp(self.blade)

    def reject(self, x: Multivector) -> Multivector:
        """``X - project(X)``."""
        return x - self.project(x)

    def reflect(self, x: Multivector) -> Multivector:
        """``(-1)^(x(a+1)) A X A⁻¹`` for each grade x: the reflection *in* the subspace, which keeps its vectors."""
        if self.grade % 2 == 0:
            x = x.grade_involution()
        return self.blade.gp(x).gp(self.blade_inverse)

    def versor_product(self, x: Multivector) -> Multivector:
        """``A X̂ A⁻¹``."""
        return self.blade.gp(x.grade_involution()).gp(self.blade_inverse)

    def complement(self, x: Multivector) -> Multivector:
        """``X ⌋ A``."""
        return x.lcp(self.blade)

    def contains(self, x: Multivector, tolerance: float = 1e-10) -> bool:
        """True if X lies in the algebra of the subspace, to a tolerance relative to the size of X."""
        return self.reject(x).enorm() <= tolerance * x.enorm()


__all__ = ["BladeSubspace", "GramSchmidtFrame", "VectorFrame"]
