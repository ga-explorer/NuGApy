"""Linear maps on multivectors: outermorphisms, versors, rotors, reflectors and projectors.

All maps are immutable callables: ``f(X)`` maps a multivector, :meth:`LinearMap.to_matrix` gives the n×n matrix of
the map on vectors, and ``f @ g`` is the composition "first g, then f".
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import numpy as np

from . import basis as _b
from .algebra import GeometricAlgebra, as_algebra
from .multivector import Multivector


class LinearMap:
    """A linear map given by a function from basis blades (index tuples) to their images.

    The images are computed on first use and kept.
    """

    def __init__(self, algebra, image: Callable[[tuple[int, ...]], Multivector]) -> None:
        self.algebra: GeometricAlgebra = as_algebra(algebra)
        self._image = image
        self._cache: dict[int, Multivector] = {}

    @classmethod
    def from_images(cls, algebra, images: dict[tuple[int, ...], Multivector]) -> "LinearMap":
        """From stored images of basis blades; all other blades map to 0."""
        algebra = as_algebra(algebra)
        zero = algebra.zero()
        return cls(algebra, lambda idx: images.get(idx, zero))

    @classmethod
    def diagonal(cls, algebra, factor: Callable[[tuple[int, ...]], float]) -> "LinearMap":
        """Every basis blade is multiplied by ``factor(indices)``."""
        algebra = as_algebra(algebra)
        return cls(algebra, lambda idx: algebra.blade_term(idx, factor(idx)))

    @classmethod
    def identity(cls, algebra) -> "LinearMap":
        """The identity map."""
        return cls.diagonal(algebra, lambda idx: 1.0)

    def _blade_image(self, blade: int) -> Multivector:
        hit = self._cache.get(blade)
        if hit is None:
            hit = self._cache[blade] = self._image(_b.indices_of(blade))
        return hit

    def __call__(self, x: Multivector) -> Multivector:
        """The image of a multivector."""
        out: dict[int, float] = {}
        for k, v in x.terms.items():
            for t, w in self._blade_image(k).terms.items():
                out[t] = out.get(t, 0.0) + v * w
        return self.algebra.multivector(out)

    def __matmul__(self, other: "LinearMap") -> "LinearMap":
        return MapSequence([other, self])

    def map_vector(self, coordinates) -> np.ndarray:
        """Image of a vector given and returned as an array of the same length."""
        x = np.asarray(coordinates, dtype=np.float64)
        return self(self.algebra.vector(x)).to_vector(x.size)

    def to_matrix(self, n: int | None = None) -> np.ndarray:
        """Matrix of the map on vectors; column i is the image of ``e_i``."""
        n = self.algebra._size(n)
        return np.column_stack([self(self.algebra.vector_term(i)).to_vector(n) for i in range(n)]) if n else np.zeros((0, 0))

    def to_multivector_matrix(self, n: int | None = None) -> np.ndarray:
        """The ``2**n`` square matrix of the map on arrays of :meth:`Multivector.to_array`."""
        n = self.algebra._size(n)
        if n > 12:
            raise ValueError("multivector matrices are limited to 12 basis vectors")
        return np.column_stack([self(self.algebra.multivector({k: 1.0})).to_array(n) for k in range(1 << n)])

    def is_grade_preserving(self, n: int | None = None, tolerance: float = 1e-10) -> bool:
        """True if the image of every basis blade has the grade of the blade."""
        n = self.algebra._size(n)
        return all(
            (y - y.grade(k.bit_count())).is_near_zero(tolerance)
            for k in range(1 << n)
            for y in (self(self.algebra.multivector({k: 1.0})),)
        )


class Outermorphism(LinearMap):
    """The extension ``f(a ∧ b) = f(a) ∧ f(b)`` of a linear map on vectors.

    ``source`` is a matrix whose columns are the images of the basis vectors, or a function from a basis index to
    an image vector.
    """

    def __init__(self, algebra, source) -> None:
        super().__init__(algebra, self._wedge_of_images)
        if callable(source):
            self._matrix, self._vector_image = None, source
        else:
            m = np.array(source, dtype=np.float64)
            if m.ndim != 2:
                raise ValueError("the map of the vectors must be a matrix")
            m.setflags(write=False)
            self._matrix = m
            self._vector_image = lambda i: self.algebra.vector(m[:, i]) if i < m.shape[1] else self.algebra.zero()

    def _wedge_of_images(self, idx: tuple[int, ...]) -> Multivector:
        if not idx:
            return self.algebra.scalar(1.0)
        if len(idx) == 1:
            return self._vector_image(idx[0])
        head = self._blade_image(sum(1 << i for i in idx[:-1]))
        return head.op(self._blade_image(1 << idx[-1]))

    def to_matrix(self, n: int | None = None) -> np.ndarray:
        """The n×n matrix of the map on vectors."""
        if self._matrix is not None and n is None:
            return np.array(self._matrix)
        return super().to_matrix(n)

    def transpose(self) -> "Outermorphism":
        """The outermorphism of the transposed matrix (the adjoint in the Euclidean metric)."""
        return Outermorphism(self.algebra, self.to_matrix().T)

    def determinant(self, n: int | None = None) -> float:
        """``f(I) = det(f) I``. For a matrix the LU determinant is used."""
        m = self.to_matrix(n)
        if m.shape[0] != m.shape[1]:
            raise ValueError("the determinant needs a square matrix")
        return float(np.linalg.det(m)) if m.size else 1.0

    def compound_matrix(self, grade: int, n: int | None = None) -> np.ndarray:
        """Matrix of the map on k-vectors, with the basis blades in the order of ascending bit masks."""
        n = self.algebra._size(n)
        blades = [k for k in range(1 << n) if k.bit_count() == grade]
        images = [self._blade_image(k).terms for k in blades]
        return np.array([[im.get(k, 0.0) for im in images] for k in blades])


class MapSequence(LinearMap):
    """Maps applied one after the other; the first map in the list acts first."""

    def __init__(self, maps: Iterable[LinearMap]) -> None:
        self.maps: tuple[LinearMap, ...] = tuple(m for f in maps for m in (f.maps if isinstance(f, MapSequence) else (f,)))
        if not self.maps:
            raise ValueError("a map sequence needs at least one map")
        if any(m.algebra != self.maps[0].algebra for m in self.maps):
            raise ValueError("all maps must belong to the same algebra")
        super().__init__(self.maps[0].algebra, lambda idx: self(self.algebra.blade_term(idx)))

    def __call__(self, x: Multivector) -> Multivector:
        """The image of a multivector under all maps."""
        for m in self.maps:
            x = m(x)
        return x

    def intermediate(self, x: Multivector) -> list[Multivector]:
        """``x`` and its image after each map."""
        out = [x]
        for m in self.maps:
            out.append(m(out[-1]))
        return out

    def __len__(self) -> int:
        return len(self.maps)

    def __getitem__(self, i: int) -> LinearMap:
        return self.maps[i]

    def to_versor(self) -> "Versor":
        """The single versor of a sequence of versors or rotors."""
        if not all(isinstance(m, Versor) for m in self.maps):
            raise ValueError("the sequence has maps that are not versors")
        v = self.algebra.geometric_product([m.multivector for m in reversed(self.maps)])
        if all(isinstance(m, Rotor) for m in self.maps):
            return Rotor(v)
        return ScalingRotor(v) if all(isinstance(m, ScalingRotor) for m in self.maps) else Versor(v)


class _SandwichMap(LinearMap):
    """Shared code of the maps ``x -> ± A x B`` that keep grades."""

    def __init__(self, multivector: Multivector) -> None:
        super().__init__(multivector.algebra, lambda idx: self(self.algebra.blade_term(idx)))
        self.multivector = multivector

    def _sandwich(self, x: Multivector, right: Multivector, involute: bool) -> Multivector:
        if involute:
            x = x.grade_involution()
        y = self.multivector.gp(x).gp(right)
        # A versor maps grade k to grade k; other grades hold only rounding errors.
        g = set(x.grades())
        return y.part(lambda idx, _: len(idx) in g)


class Versor(_SandwichMap):
    """A product V of invertible vectors, acting by the twisted sandwich ``x -> V x̂ V⁻¹``.

    A single vector v gives ``-v x v⁻¹``, the reflection in the hyperplane orthogonal to v.
    """

    def __init__(self, multivector: Multivector) -> None:
        super().__init__(multivector)
        self._inverse = multivector.versor_inverse()

    @classmethod
    def from_vectors(cls, vectors: Sequence[Multivector]) -> "Versor":
        """``v_1 v_2 ... v_k``; the reflection of the last vector acts first."""
        if not vectors:
            raise ValueError("a versor needs at least one vector; use Rotor.identity for the identity")
        return cls(vectors[0].algebra.geometric_product(vectors))

    @classmethod
    def from_matrix(cls, algebra, matrix) -> "Versor":
        """A versor of an orthogonal map given by its matrix, for an orthonormal metric (diagonal 1, -1, 0)."""
        from ..spaces.canonical import CanonicalQuadraticSpace

        algebra = as_algebra(algebra)
        m = np.asarray(matrix, dtype=np.float64)
        g = algebra.metric_matrix(m.shape[0])
        if np.count_nonzero(g - np.diag(np.diag(g))):
            raise ValueError("the basis of the algebra is not orthonormal")
        s = CanonicalQuadraticSpace.canonical(np.diag(g)).similitude_from_isometry_matrix(m, 1.0)
        normals = s.reflection_vectors_matrix
        v = algebra.geometric_product(algebra.vectors(normals))
        return Rotor(v) if normals.shape[1] % 2 == 0 and v.norm_squared() > 0.0 else cls(v)

    def __call__(self, x: Multivector) -> Multivector:
        """``V X̂ V⁻¹``."""
        return self._sandwich(x, self._inverse, self.multivector.is_odd())

    def inverse(self) -> "Versor":
        """The versor of the inverse map."""
        return type(self)(self._inverse)

    def is_valid(self, tolerance: float = 1e-10) -> bool:
        """True if the multivector satisfies the defining property of the class."""
        return self.multivector.is_versor(tolerance)


class ScalingRotor(Versor):
    """An even versor S acting by ``x -> S x ~S``: a rotation times the scaling factor ``S ~S``."""

    @classmethod
    def identity(cls, algebra) -> "ScalingRotor":
        """The scaling rotor 1."""
        return cls(as_algebra(algebra).scalar(1.0))

    @classmethod
    def from_vectors_pair(cls, source: Multivector, target: Multivector, scaling_factor: float | None = None) -> "ScalingRotor":
        """Takes the direction of ``source`` to that of ``target`` in their plane (Euclidean angles). By default
        the scaling factor is ``|target| / |source|``, so that ``source`` maps to ``target``."""
        f = target.enorm() / source.enorm() if scaling_factor is None else float(scaling_factor)
        if not f > 0.0:
            raise ValueError("the scaling factor of a rotor must be positive")
        return cls(Rotor.from_two_vectors(source, target).multivector * math.sqrt(f))

    @property
    def scaling_factor(self) -> float:
        """``S ~S``."""
        return self.multivector.norm_squared()

    def __call__(self, x: Multivector) -> Multivector:
        """``S X ~S``."""
        return self._sandwich(x, self.multivector.reverse(), False)

    def rotor(self) -> "Rotor":
        """The rotor without the scaling."""
        f = self.scaling_factor
        if not f > 0.0:
            raise ValueError("S ~S is not positive")
        return Rotor(self.multivector / math.sqrt(f))

    def is_valid(self, tolerance: float = 1e-10) -> bool:
        """True if the multivector satisfies the defining property of the class."""
        return self.multivector.is_even() and self.multivector.is_versor(tolerance)


class Rotor(ScalingRotor):
    """An even versor R with ``R ~R = 1``, acting by ``x -> R x ~R``.

    The factories that take vectors or angles use Euclidean lengths and angles. :meth:`from_bivector` uses the metric
    of the algebra.
    """

    def __init__(self, multivector: Multivector) -> None:
        _SandwichMap.__init__(self, multivector)
        self._inverse = multivector.reverse()

    @classmethod
    def from_bivector(cls, bivector: Multivector) -> "Rotor":
        """``exp(B/2)``: the isometry generated by B, the same map as ``space.similitude_from_bivector(B)``."""
        if not bivector.is_k_vector(2):
            raise ValueError("a rotor is the exponential of a grade-2 multivector")
        return cls((bivector * 0.5).exp())

    @classmethod
    def from_angle(cls, angle: float, plane: Multivector) -> "Rotor":
        """``cos(θ/2) + sin(θ/2) P`` with the 2-blade ``plane`` scaled to a unit blade P. For ``P = v ∧ u`` it
        turns u towards v by θ."""
        return cls(plane.enormalized() * math.sin(0.5 * angle) + math.cos(0.5 * angle))

    @classmethod
    def givens(cls, algebra, i: int, j: int, angle: float) -> "Rotor":
        """``cos(θ/2) + sin(θ/2) e_i e_j``, which maps ``e_i`` to ``cos θ e_i - sin θ e_j``."""
        return cls.from_angle(angle, as_algebra(algebra).blade_term([i, j]))

    @classmethod
    def from_two_vectors(cls, source: Multivector, target: Multivector, *fixed: Multivector) -> "Rotor":
        """Takes the direction of ``source`` to that of ``target`` in their plane.

        For opposite vectors the plane is not determined. The normal is then chosen orthogonal to ``source`` and to
        the ``fixed`` vectors, which must be orthonormal and orthogonal to ``source``.
        """
        cos_half, sin_half, plane = rotation_half_angle_and_plane(source, target, *fixed)
        return cls(plane * sin_half + cos_half)

    @classmethod
    def from_frames(cls, source: Sequence[Multivector], target: Sequence[Multivector]) -> MapSequence:
        """One rotor per vector that together take an orthonormal frame to another one."""
        if len(source) != len(target) or not source:
            raise ValueError("the frames must have the same positive number of vectors")
        vectors, fixed, rotors = list(source), [], []
        for i, t in enumerate(target):
            r = cls.from_two_vectors(vectors[i], t, *fixed)
            fixed.append(t)
            vectors = [r(v) for v in vectors]
            rotors.append(r)
        return MapSequence(rotors)

    def angle_and_plane(self) -> tuple[float, Multivector]:
        """``(θ, P)`` of a simple rotor ``cos(θ/2) + sin(θ/2) P``, with θ in [0, 2π)."""
        p = self.multivector.grade(2)
        s = p.enorm()
        return 2.0 * math.atan2(s, self.multivector.scalar_part), (p / s if s else p)

    def with_scaling(self, factor: float) -> ScalingRotor:
        """The scaling rotor ``sqrt(factor) R``."""
        return ScalingRotor(self.multivector * math.sqrt(factor))

    def is_valid(self, tolerance: float = 1e-10) -> bool:
        """True if the multivector satisfies the defining property of the class."""
        m = self.multivector
        return m.is_even() and (m.gp(m.reverse()) - 1.0).is_near_zero(tolerance)


class Reflector(_SandwichMap):
    """``x -> v x v⁻¹``, the reflection in the line of a vector v. Note the sign difference with
    ``Versor(v)``, which reflects in the hyperplane orthogonal to v."""

    def __init__(self, vector: Multivector) -> None:
        if not vector.is_k_vector(1):
            raise ValueError("a reflector needs a vector")
        super().__init__(vector)
        self._inverse = vector.versor_inverse()

    def __call__(self, x: Multivector) -> Multivector:
        """The reflection of a multivector."""
        return self._sandwich(x, self._inverse, False)


class Projector(LinearMap):
    """The orthogonal projection ``x -> (x ⌋ A⁻¹) ⌋ A`` on a non-null blade A."""

    def __init__(self, blade: Multivector) -> None:
        super().__init__(blade.algebra, lambda idx: self(self.algebra.blade_term(idx)))
        self.blade = blade
        self._inverse = blade.versor_inverse()

    def __call__(self, x: Multivector) -> Multivector:
        """The projection of a multivector."""
        return x.lcp(self._inverse).lcp(self.blade)


def euclidean_unit_normal(vectors: Sequence[Multivector]) -> Multivector:
    """A unit vector orthogonal to the given orthonormal vectors (Euclidean metric)."""
    algebra = vectors[0].algebra
    n = max(v.span_dimension for v in vectors)
    size = n if algebra.dimension is None else algebra.dimension
    weights = [math.fsum(v[k] ** 2 for v in vectors) for k in range(size)]
    k = min(range(size), key=weights.__getitem__)
    if weights[k] > 1.0 - 1.0 / (2 * n + 2):
        if algebra.dimension is not None:
            raise ValueError("the vectors span the whole space, so they have no normal")
        k = n
    normal = algebra.vector_term(k)
    for _ in range(2):
        for v in vectors:
            normal = normal - v * normal.esp(v)
    return normal.enormalized()


def rotation_half_angle_and_plane(source: Multivector, target: Multivector, *fixed: Multivector) -> tuple[float, float, Multivector]:
    """``(cos θ/2, sin θ/2, P)`` of the rotation from the direction of ``source`` to that of ``target``.

    The angle comes from atan2, so it is accurate for nearly parallel and nearly opposite vectors.
    """
    a, b = source.enorm(), target.enorm()
    if not (a > 0.0 and b > 0.0 and math.isfinite(a) and math.isfinite(b)):
        raise ValueError("the source and target vectors must be finite and non-zero")
    u, v = source / a, target / b
    c = v.esp(u)
    normal = v + u if c < 0.0 else v - u
    for _ in range(2):
        normal = normal - u * normal.esp(u)
    size = normal.enorm()
    if size > 0.0:
        normal = normal / size
        normal = (normal - u * normal.esp(u)).enormalized()
    elif c > 0.0:
        return 1.0, 0.0, source.algebra.zero()
    else:
        normal = euclidean_unit_normal([u, *fixed])
    half = 0.5 * math.atan2(v.esp(normal), c)
    return math.cos(half), math.sin(half), normal.op(u)


def householder_qr(outermorphism: Outermorphism, n: int | None = None) -> tuple[Versor | None, Outermorphism]:
    """``f = Q ∘ R`` with a versor Q of reflections and an upper triangular R with a non-negative diagonal.

    Q is ``None`` when no reflection is needed. The reflections are Euclidean.
    """
    m = outermorphism.to_matrix(n)
    rows, cols = m.shape
    algebra = outermorphism.algebra
    normals = []
    r = m.copy()
    for i in range(min(rows, cols)):
        x = r[i:, i].copy()
        rest = float(np.linalg.norm(x[1:]))
        size = math.hypot(x[0], rest)
        # x[0] - |x| without cancellation
        x[0] = -rest * (rest / (x[0] + size)) if x[0] > 0.0 else x[0] - size
        length = float(np.linalg.norm(x))
        if length > 0.0:
            u = np.zeros(rows)
            u[i:] = x / length
            r -= 2.0 * np.outer(u, u @ r)
            normals.append(u)
        r[i, i], r[i + 1:, i] = size, 0.0
    versor = Versor.from_vectors([algebra.vector(u) for u in normals]) if normals else None
    return versor, Outermorphism(algebra, r)


__all__ = ["LinearMap", "MapSequence", "Outermorphism", "Projector", "Reflector", "Rotor", "ScalingRotor", "Versor",
           "euclidean_unit_normal", "householder_qr", "rotation_half_angle_and_plane"]
