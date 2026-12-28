"""Generators of linear flows, extended to blades and multivectors."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Callable

import numpy as np
from scipy.linalg import logm

from ..calculus.spaces.tangents import SubspaceTangent
from ..kernels import utils as U
from ..kernels.linalg import matrix_exponential
from .outermorphism import _MAX_COMPOUND_ENTRIES, OperatorOutermorphism, _same_metric


def _replacements(blade: int, matrix: np.ndarray):
    """The terms of the derivation of a basis blade: pairs of a basis blade and its coefficient."""
    n = matrix.shape[0]
    for j in range(n):
        if not blade >> j & 1:
            continue
        # The vector j is replaced by its image. The parts of the image along the other vectors of the blade vanish.
        rest = blade ^ (1 << j)
        for i in range(n):
            if rest >> i & 1 or matrix[i, j] == 0.0:
                continue
            between = rest & ((1 << max(i, j)) - 1) & ~((1 << min(i, j)) - 1)
            yield rest | (1 << i), (-1.0 if between.bit_count() % 2 else 1.0) * float(matrix[i, j])


class OuterDerivation[TSpace]:
    """The extension ``D(a ∧ b) = D(a) ∧ b + a ∧ D(b)`` of a linear operator ``x -> D x``.

    It is the velocity of a flow: if vectors move by ``x' = D x``, every blade, bivector and multivector X moves by ``X' = D(X)``, and
    ``exp(t)`` is the :class:`OperatorOutermorphism` that moves them by the time t. The object cannot be changed.
    """

    def __init__(self, space: TSpace, matrix) -> None:
        self._map = OperatorOutermorphism(space, matrix)

    @staticmethod
    def from_matrix(space, matrix) -> "OuterDerivation":
        """The derivation with a given matrix D."""
        return OuterDerivation(space, matrix)

    @staticmethod
    def from_bivector(bivector) -> "OuterDerivation":
        """The derivation ``x -> B·x`` of a bivector. Its flow is the rotation ``exp(t B)``."""
        return OuterDerivation(bivector.base_space, bivector.generator_matrix)

    @property
    def space(self) -> TSpace:
        return self._map.space

    @property
    def matrix(self) -> np.ndarray:
        """The read-only matrix D."""
        return self._map.matrix

    def to_outermorphism(self) -> OperatorOutermorphism:
        """The outermorphism of the same operator. It has the same effect on vectors but not on other objects."""
        return self._map

    # --------------------------------------------------------------------------------------------- maps of objects

    def _check(self, space) -> None:
        if not _same_metric(self.space, space):
            raise ValueError("The object must belong to the space of the derivation.")

    def map_vector(self, vector) -> np.ndarray:
        """``D x``."""
        return self.matrix @ U.as_vector(vector, self.matrix.shape[1])

    def map_bivector(self, bivector):
        """The bivector with the coefficients ``D C + C Dᵀ``."""
        self._check(bivector.base_space)
        x = self.matrix @ bivector.coefficients_matrix
        return self.space.bivector_from_coefficients_matrix(x - x.T)

    def map_multivector(self, multivector):
        """The derivation of a multivector of ``GeometricAlgebra.from_space(space)``."""
        from ..algebra.algebra import GeometricAlgebra
        from ..algebra.convert import _check_metric

        _check_metric(multivector, self.space)
        algebra = GeometricAlgebra.from_space(self.space)
        out: dict[int, float] = {}
        for blade, value in multivector.terms.items():
            for image, factor in _replacements(blade, self.matrix):
                out[image] = out.get(image, 0.0) + factor * value
        return algebra.multivector(out)

    def rate_of(self, subspace) -> SubspaceTangent:
        """A blade with its rate ``D(B)``, as a :class:`~nuga.calculus.spaces.SubspaceTangent` with one direction.

        The derivation of a blade is not a blade in general, so the rate consists of the relative rate of the weight and the motion of
        the basis."""
        self._check(subspace.base_space)
        q = subspace.basis_matrix
        x = self.matrix @ q
        inside = q.T @ x
        return SubspaceTangent(subspace, [float(np.trace(inside))], (x - q @ inside)[None])

    # ------------------------------------------------------------------------------------------------- operations

    def exp(self, time: float = 1.0) -> OperatorOutermorphism:
        """The flow ``exp(t D)``, which moves every object by the time t."""
        return OperatorOutermorphism(self.space, matrix_exponential(time * self.matrix), matrix_exponential(-time * self.matrix))

    @staticmethod
    def magnus_exp(derivation: Callable[[float], "OuterDerivation"], start: float, end: float, steps: int = 1) -> OperatorOutermorphism:
        """The flow from the time ``start`` to ``end`` of a derivation that depends on the time: the map Φ with ``X(end) = Φ(X(start))`` for
        ``X' = D(t)(X)``.

        Each step uses the Magnus expansion of fourth order: D at two times and one commutator. The error falls as ``steps⁻⁴``. If all D(t)
        generate isometries, the result is an isometry for any number of steps."""
        if steps < 1:
            raise ValueError("Expected at least one step.")
        return _magnus(derivation, np.linspace(start, end, steps + 1))

    @staticmethod
    def magnus_exp_of_samples(times, derivations) -> OperatorOutermorphism:
        """:meth:`magnus_exp` from the first to the last of the given times, for a derivation that is known at these times.

        Between the samples it is a cubic polynomial through the four nearest ones, so the error falls with the fourth power of their
        distance. The times must increase."""
        t = np.asarray(times, dtype=np.float64).reshape(-1)
        samples = list(derivations)
        if t.size < 2 or t.size != len(samples) or not np.all(np.diff(t) > 0.0):
            raise ValueError("Expected at least two samples with increasing times.")
        for d in samples:
            samples[0]._check(d.space)
        values = np.stack([d.matrix for d in samples])

        def interpolated(time: float) -> "OuterDerivation":
            count = min(4, t.size)
            interval = min(max(int(np.searchsorted(t, time)) - 1, 0), t.size - 2)
            first = min(max(interval - 1, 0), t.size - count)
            nodes = t[first:first + count]
            factors = [np.prod([(time - b) / (a - b) for j, b in enumerate(nodes) if j != i]) for i, a in enumerate(nodes)]
            return OuterDerivation(samples[0].space, np.tensordot(factors, values[first:first + count], 1))

        return _magnus(interpolated, t)

    def commutator(self, other: "OuterDerivation") -> "OuterDerivation":
        """The derivation ``D E - E D``."""
        self._check(other.space)
        return OuterDerivation(self.space, self.matrix @ other.matrix - other.matrix @ self.matrix)

    def __add__(self, other: "OuterDerivation") -> "OuterDerivation":
        self._check(other.space)
        return OuterDerivation(self.space, self.matrix + other.matrix)

    def __sub__(self, other: "OuterDerivation") -> "OuterDerivation":
        self._check(other.space)
        return OuterDerivation(self.space, self.matrix - other.matrix)

    def __neg__(self) -> "OuterDerivation":
        return OuterDerivation(self.space, -self.matrix)

    def __mul__(self, factor: float) -> "OuterDerivation":
        return OuterDerivation(self.space, float(factor) * self.matrix)

    __rmul__ = __mul__

    def __truediv__(self, factor: float) -> "OuterDerivation":
        return OuterDerivation(self.space, self.matrix / float(factor))

    # ------------------------------------------------------------------------------------------------ properties

    def trace(self) -> float:
        """The relative rate of the volume, ``D(I) = tr(D) I``."""
        return self._map.trace()

    def symmetric_part(self) -> "OuterDerivation":
        """The self-adjoint part, which changes lengths and angles (the rate of strain). The metric must not be degenerate."""
        return OuterDerivation(self.space, self._map.symmetric_part().matrix)

    def skew_bivector(self):
        """The bivector of the skew-adjoint part, which is the angular velocity. The metric must not be degenerate."""
        return self._map.skew_bivector()

    def generates_isometries(self) -> bool:
        """True if the flow keeps all inner products."""
        return self._map.is_skew_adjoint()

    def compound_matrix(self, grade: int) -> np.ndarray:
        """The matrix of the derivation on k-vectors. The basis blades are in the order of ascending bit masks."""
        n = self.matrix.shape[0]
        if grade < 0:
            raise ValueError("The grade must not be negative.")
        size = math.comb(n, grade)
        if size * size > _MAX_COMPOUND_ENTRIES:
            raise ValueError("The compound matrix is too large.")
        blades = sorted(sum(1 << i for i in c) for c in combinations(range(n), grade))
        position, result = {b: i for i, b in enumerate(blades)}, np.zeros((size, size))
        for column, blade in enumerate(blades):
            for image, factor in _replacements(blade, self.matrix):
                result[position[image], column] += factor
        return result

    def __repr__(self) -> str:
        return f"OuterDerivation({type(self.space).__name__}({self.matrix.shape[0]}))"


def _magnus(derivation: Callable[[float], OuterDerivation], times: np.ndarray) -> OperatorOutermorphism:
    result = inverse = space = None
    for start, end in zip(times[:-1], times[1:]):
        h, middle = float(end - start), 0.5 * float(start + end)
        first, second = (derivation(middle + s * h * math.sqrt(3.0) / 6.0) for s in (-1.0, 1.0))
        a, b = first.matrix, second.matrix
        exponent = 0.5 * h * (a + b) + math.sqrt(3.0) / 12.0 * h * h * (b @ a - a @ b)
        step, back = matrix_exponential(exponent), matrix_exponential(-exponent)
        space = first.space
        result, inverse = (step, back) if result is None else (step @ result, inverse @ back)
    return OperatorOutermorphism(space, result, inverse)


def principal_logarithm(f: OperatorOutermorphism) -> np.ndarray:
    a = f.matrix
    if not f.is_invertible:
        raise ValueError("The map is singular, so it has no logarithm.")
    values = np.linalg.eigvals(a)
    # Rounding errors split a double eigenvalue into a pair with a distance of about the root of the precision.
    if np.any((values.real <= 0.0) & (np.abs(values.imag) <= 1e-7 * np.abs(values))):
        similitude = f.try_to_similitude()
        if similitude is not None:
            try:
                return similitude.get_logarithm_matrix() + math.log(similitude.scaling_factor) * np.eye(a.shape[0])
            except (ValueError, RuntimeError, ArithmeticError):
                pass
        raise ValueError("The map has a negative eigenvalue, so it has no principal logarithm.")
    size = float(np.max(np.abs(a)))
    result = np.asarray(logm(a / size))
    if np.iscomplexobj(result):
        result = result.real
    result = result + math.log(size) * np.eye(a.shape[0])
    if not np.all(np.isfinite(result)) or float(np.linalg.norm(matrix_exponential(result) - a)) > 1e-6 * float(np.linalg.norm(a)):
        raise ValueError("The logarithm of the map is not accurate, because the map is nearly singular or has a nearly negative "
                         "eigenvalue.")
    return result


__all__ = ["OuterDerivation"]
