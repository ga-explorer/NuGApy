"""Rotations, reflections and directional scalings of ℝⁿ stored by their planes and directions.

Every map has ``apply(x)`` for vectors along the last axis, ``to_matrix()``, ``inverse()`` and ``then(next)``. Applying a
map costs O(n) per vector instead of the O(n²) of a matrix. Orthogonal matrices are factored through
:class:`~nuga.kernels.orthogonal.OrthogonalMatrixDecomposition`, any other square matrix through its SVD.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np

from ..kernels.orthogonal import OrthogonalMatrixDecomposition


def _unit(v, what: str = "direction") -> np.ndarray:
    v = np.array(v, dtype=float)
    if v.ndim != 1:
        raise ValueError(f"The {what} must be a vector.")
    scale = np.max(np.abs(v), initial=0.0)
    if scale == 0 or not np.isfinite(scale):
        raise ValueError(f"The {what} must be finite and not zero.")
    v /= scale
    return v / np.linalg.norm(v)


def _orthogonal_unit(u: np.ndarray, v: np.ndarray) -> np.ndarray | None:
    """The unit component of v orthogonal to the unit vector u, or None when it is lost in rounding errors."""
    r = v - (u @ v) * u
    norm = np.linalg.norm(r)
    if norm <= 4e-16 * np.linalg.norm(v):
        return None
    r /= norm
    r -= (u @ r) * u
    return r / np.linalg.norm(r)


def angle_between(u, v) -> float:
    """The angle in [0, π] of two vectors, accurate also near 0 and π (Kahan's formula)."""
    u, v = _unit(u, "vector"), _unit(v, "vector")
    return 2 * math.atan2(float(np.linalg.norm(u - v)), float(np.linalg.norm(u + v)))


def half_angle(cos: float, sin: float) -> tuple[float, float]:
    """(cos θ/2, sin θ/2) for θ ∈ [0, 2π) given by its cosine and sine, without cancellation."""
    if cos >= 0:
        c = math.sqrt(0.5 * (1 + cos))
        c = c if sin >= 0 else -c
        return c, sin / (2 * c)
    s = math.sqrt(0.5 * (1 - cos))
    return sin / (2 * s), s


class DirectedMap(ABC):
    """Base of the maps in this module."""

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def apply(self, x) -> np.ndarray:
        """Map vectors along the last axis."""

    @abstractmethod
    def inverse(self) -> "DirectedMap": ...

    @property
    @abstractmethod
    def swaps_handedness(self) -> bool:
        """True when the determinant is negative."""

    def to_matrix(self) -> np.ndarray:
        """The matrix of the map."""
        return self.apply(np.eye(self.dimension)).T

    def then(self, *others: "DirectedMap") -> "MapSequence":
        """This map followed by the others in order."""
        return MapSequence(self.dimension, [self, *others])


@dataclass(frozen=True, eq=False)
class PlanarRotation(DirectedMap):
    """The rotation in the oriented plane (u, v), u and v orthonormal, that turns u towards v by ``angle``."""

    u: np.ndarray
    v: np.ndarray
    angle: float

    @classmethod
    def from_spanning_vectors(cls, a, b, angle: float | None = None) -> "PlanarRotation":
        """In the plane of a and b, from a towards b; by default by the angle between them, so a turns into b.

        Opposite vectors turn by π in an arbitrary plane through a, and parallel vectors give the identity.
        """
        a = _unit(a, "source vector")
        b = _unit(b, "target vector")
        v = _orthogonal_unit(a, b)
        if v is None:
            v = _orthogonal_unit(a, np.eye(len(a))[np.argmin(np.abs(a))])
        return cls(a, v, angle_between(a, b) if angle is None else float(angle))

    @classmethod
    def from_axes(cls, n: int, i: int, j: int, angle: float) -> "PlanarRotation":
        """In the coordinate plane (eᵢ, eⱼ) of ℝⁿ (a Givens rotation)."""
        if i == j:
            raise ValueError("The axes must be different.")
        eye = np.eye(n)
        return cls(eye[i], eye[j], float(angle))

    @property
    def dimension(self) -> int:
        """The dimension n of the space."""
        return len(self.u)

    @property
    def swaps_handedness(self) -> bool:
        """True when the determinant is negative."""
        return False

    def apply(self, x) -> np.ndarray:
        """Rotate vectors along the last axis."""
        x = np.asarray(x, dtype=float)
        a, b = x @ self.u, x @ self.v
        s, versine = math.sin(self.angle), 2 * math.sin(self.angle / 2) ** 2
        return x + np.multiply.outer(-versine * a - s * b, self.u) + np.multiply.outer(s * a - versine * b, self.v)

    def inverse(self) -> "PlanarRotation":
        """The inverse map."""
        return PlanarRotation(self.u, self.v, -self.angle)

    def with_angle(self, angle: float) -> "PlanarRotation":
        """The rotation in the same plane by another angle."""
        return PlanarRotation(self.u, self.v, float(angle))

    def project(self, x) -> np.ndarray:
        """The orthogonal projection on the plane of rotation."""
        x = np.asarray(x, dtype=float)
        return np.multiply.outer(x @ self.u, self.u) + np.multiply.outer(x @ self.v, self.v)

    def reflections(self) -> "MapSequence":
        """The two hyperplane reflections whose product is this rotation."""
        c, s = math.cos(self.angle / 2), math.sin(self.angle / 2)
        return MapSequence(self.dimension, [HyperplaneReflection(self.u), HyperplaneReflection(c * self.u + s * self.v)])

    def interpolate_to(self, target: "PlanarRotation", t: float) -> "PlanarRotation":
        """Turn the plane and the angle of this rotation into those of ``target`` for t from 0 to 1."""
        first = PlanarRotation.from_spanning_vectors(self.u, target.u)
        second = PlanarRotation.from_spanning_vectors(first.apply(self.v), target.v)
        # `second` fixes target.u only if its plane is orthogonal to it (it matters for opposite vectors)
        if abs(second.v @ target.u) > 1e-12 and self.dimension > 2:
            normal = next(r for e in np.eye(self.dimension)[np.argsort(np.abs(target.u) + np.abs(target.v))]
                          if (r := _reject(e, target.u, second.u)) is not None)
            second = PlanarRotation(second.u, normal, second.angle)

        def move(x):
            return second.with_angle(t * second.angle).apply(first.with_angle(t * first.angle).apply(x))

        u = _unit(move(self.u))
        return PlanarRotation(u, _orthogonal_unit(u, move(self.v)), (1 - t) * self.angle + t * target.angle)


def _reject(e: np.ndarray, *basis: np.ndarray) -> np.ndarray | None:
    q = np.linalg.qr(np.column_stack(basis))[0]
    r = e - q @ (q.T @ e)
    if np.linalg.norm(r) < 1e-3:
        return None
    r -= q @ (q.T @ r)
    return r / np.linalg.norm(r)


@dataclass(frozen=True, eq=False)
class DirectionalScaling(DirectedMap):
    """Multiplies the component along a unit direction by ``factor`` and keeps the orthogonal complement."""

    direction: np.ndarray
    factor: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "direction", _unit(self.direction))
        object.__setattr__(self, "factor", float(self.factor))

    @property
    def dimension(self) -> int:
        """The dimension n of the space."""
        return len(self.direction)

    @property
    def swaps_handedness(self) -> bool:
        """True when the determinant is negative."""
        return self.factor < 0

    def apply(self, x) -> np.ndarray:
        """The image of ``x``; see the class description for the shape."""
        x = np.asarray(x, dtype=float)
        return x + np.multiply.outer((self.factor - 1) * (x @ self.direction), self.direction)

    def inverse(self) -> "DirectionalScaling":
        """The inverse map."""
        if self.factor == 0:
            raise ZeroDivisionError("A scaling by 0 has no inverse.")
        return DirectionalScaling(self.direction, 1 / self.factor)


class HyperplaneReflection(DirectionalScaling):
    """The reflection in the hyperplane orthogonal to ``normal``: a directional scaling by −1."""

    def __init__(self, normal) -> None:
        super().__init__(normal, -1.0)

    @property
    def normal(self) -> np.ndarray:
        """The unit normal of the hyperplane."""
        return self.direction

    def inverse(self) -> "HyperplaneReflection":
        """The inverse map."""
        return self


class MapSequence(DirectedMap):
    """Maps applied one after the other, in list order. Immutable: ``then`` returns a new sequence."""

    def __init__(self, dimension: int, maps: Iterable[DirectedMap] = ()) -> None:
        flat: list[DirectedMap] = []
        for m in maps:
            if m.dimension != dimension:
                raise ValueError("All maps must act on the same space.")
            flat.extend(m.maps if isinstance(m, MapSequence) else [m])
        self._dimension, self.maps = dimension, tuple(flat)

    # ---- factorizations

    @classmethod
    def rotations(cls, matrix, tolerance: float = 1e-10) -> "MapSequence":
        """A rotation matrix as rotations in mutually orthogonal planes."""
        d = cls._decompose(matrix, tolerance)
        if d.reflection_normal is not None:
            raise ValueError("The matrix has determinant −1, so it is not a rotation.")
        return cls(d.dimensions, [PlanarRotation(p.u, p.v, p.angle) for p in d.planes])

    @classmethod
    def orthogonal(cls, matrix, tolerance: float = 1e-10) -> "MapSequence":
        """An orthogonal matrix as rotations in orthogonal planes and at most one reflection."""
        d = cls._decompose(matrix, tolerance)
        maps: list[DirectedMap] = [PlanarRotation(p.u, p.v, p.angle) for p in d.planes]
        if d.reflection_normal is not None:
            maps.append(HyperplaneReflection(d.reflection_normal))
        return cls(d.dimensions, maps)

    @classmethod
    def reflections(cls, matrix, tolerance: float = 1e-10) -> "MapSequence":
        """An orthogonal matrix as the smallest number of hyperplane reflections (Cartan–Dieudonné)."""
        return cls.orthogonal(matrix, tolerance).to_reflections()

    @classmethod
    def scalings(cls, matrix) -> "MapSequence":
        """Any square matrix as directional scalings.

        A symmetric matrix gives its eigenvalues and eigenvectors. Any other matrix is R·P with P symmetric and R
        orthogonal; the scalings of P are followed by the reflections of R.
        """
        m = np.asarray(matrix, dtype=float)
        if m.ndim != 2 or m.shape[0] != m.shape[1]:
            raise ValueError("The matrix must be square.")
        if np.max(np.abs(m - m.T), initial=0.0) <= 1e-15 * np.linalg.norm(m):
            values, vectors = np.linalg.eigh(m)
            return cls(len(m), [DirectionalScaling(v, s) for s, v in zip(values, vectors.T) if s != 1])
        u, s, vt = np.linalg.svd(m)
        return cls(len(m), [DirectionalScaling(v, f) for f, v in zip(s, vt) if f != 1]).then(cls.reflections(u @ vt))

    @staticmethod
    def _decompose(matrix, tolerance: float) -> OrthogonalMatrixDecomposition:
        m = np.asarray(matrix, dtype=float)
        if (m.ndim != 2 or m.shape[0] != m.shape[1]
                or np.max(np.abs(m.T @ m - np.eye(len(m))), initial=0.0) > tolerance):
            raise ValueError("The matrix is not orthogonal.")
        return OrthogonalMatrixDecomposition(m)

    # ---- map interface

    @property
    def dimension(self) -> int:
        """The dimension n of the space."""
        return self._dimension

    def __len__(self) -> int:
        return len(self.maps)

    def __iter__(self) -> Iterator[DirectedMap]:
        return iter(self.maps)

    def __getitem__(self, index: int) -> DirectedMap:
        return self.maps[index]

    @property
    def swaps_handedness(self) -> bool:
        """True when the determinant is negative."""
        return sum(m.swaps_handedness for m in self.maps) % 2 == 1

    def apply(self, x) -> np.ndarray:
        """The image of ``x``; see the class description for the shape."""
        x = np.array(x, dtype=float)
        for m in self.maps:
            x = m.apply(x)
        return x

    def inverse(self) -> "MapSequence":
        """The inverse map."""
        return MapSequence(self.dimension, [m.inverse() for m in reversed(self.maps)])

    def to_reflections(self) -> "MapSequence":
        """Every rotation replaced by its two reflections."""
        maps: list[DirectedMap] = []
        for m in self.maps:
            if isinstance(m, PlanarRotation):
                maps.extend(m.reflections())
            elif isinstance(m, DirectionalScaling) and m.factor == -1:
                maps.append(m)
            else:
                raise ValueError("Only rotations and reflections can be written as reflections.")
        return MapSequence(self.dimension, maps)

    def reduced(self) -> "MapSequence":
        """An equal sequence with the fewest planes: at most n/2 rotations and one reflection (orthogonal maps only)."""
        return MapSequence.orthogonal(self.to_matrix())

    def __repr__(self) -> str:
        return f"<MapSequence of {len(self.maps)} maps on ℝ^{self.dimension}>"


def interpolate_orthonormal_frames(frame1, frame2, t: float) -> np.ndarray:
    """Turn an orthonormal frame (columns, n × k) into another one along the rotation planes between them.

    For k = n the frames must have the same handedness. t = 0 gives the first frame and t = 1 the second.
    """
    a, b = np.asarray(frame1, dtype=float), np.asarray(frame2, dtype=float)
    if a.shape != b.shape:
        raise ValueError("The frames must have the same shape.")
    n, k = a.shape
    if k < n:  # complete both frames so that the relative map is a rotation that moves as little as possible
        qa, qb = (np.linalg.qr(np.column_stack([f, np.eye(n)]))[0][:, k:] for f in (a, b))
        u, _, vt = np.linalg.svd(qb.T @ qa)
        qb = qb @ u @ vt
        if np.linalg.det(np.column_stack([b, qb]) @ np.column_stack([a, qa]).T) < 0:
            # flip the least aligned complement direction (last singular vector)
            w = qb @ vt[-1]
            qb = qb - 2 * np.outer(w, vt[-1])
        relative = np.column_stack([b, qb]) @ np.column_stack([a, qa]).T
    else:
        relative = b @ a.T
    rotations = MapSequence.rotations(relative)
    return MapSequence(n, [r.with_angle(t * r.angle) for r in rotations]).apply(a.T).T
