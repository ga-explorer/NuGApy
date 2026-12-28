"""Principal directions, stretches and rotations of a linear map between two spaces."""

from __future__ import annotations

import math

import numpy as np

from ..kernels import utils as U
from .outermorphism import OperatorOutermorphism, Outermorphism, _create, _orthonormal_coordinates


class OutermorphismSvd:
    """The singular value decomposition ``f(v_i) = s_i u_i`` of a map between two spaces with positive definite metrics.

    The vectors v_i are orthonormal in the metric of the input space and the u_i in the one of the output space. The stretches s_i are in
    descending order. The unit k-blades that grow most are the ones of the first k vectors, and their factor is ``s_1 ⋯ s_k``.
    """

    def __init__(self, outermorphism: Outermorphism) -> None:
        a = outermorphism.matrix
        to_in, from_in = _orthonormal_coordinates(outermorphism.input_space)
        to_out, from_out = _orthonormal_coordinates(outermorphism.output_space)
        u, s, vt = np.linalg.svd(to_out @ a @ from_in, full_matrices=False)
        v = from_in @ vt.T
        # The signs of a pair (u, v) are arbitrary. The largest number in each v is positive here.
        signs = np.where(v[np.argmax(np.abs(v), axis=0), np.arange(s.size)] < 0.0, -1.0, 1.0)
        self.outermorphism = outermorphism
        self.singular_values = s
        """The stretches s_i, from the largest to the smallest one."""
        self.input_vectors = v * signs
        """The matrix with the columns v_i."""
        self.output_vectors = (from_out @ u) * signs
        """The matrix with the columns u_i."""
        self._input_rows = (vt.T * signs).T @ to_in
        self._output_rows = (u * signs).T @ to_out

    @property
    def rank(self) -> int:
        """The number of stretches above the rank tolerance times the largest one."""
        s = self.singular_values
        return int(np.sum(s > self.outermorphism.input_space.tolerances.rank * s[0]))

    def condition_number(self, grade: int = 1) -> float:
        """The largest gain divided by the smallest one for k-blades. It is infinite if a k-blade maps to 0."""
        self._check_grade(grade)
        s = self.singular_values
        if grade > 0 and (s.size < self.input_vectors.shape[0] or s[-1] == 0.0):
            return math.inf
        # The common stretches cancel.
        k = min(grade, s.size - grade)
        return float(np.prod(s[:k] / s[s.size - k:]))

    def _check_grade(self, grade: int) -> None:
        if not 0 <= grade <= self.input_vectors.shape[0]:
            raise ValueError("The grade must be between 0 and the dimension of the input space.")

    def smallest_gain(self, grade: int = 1) -> float:
        """The smallest factor for the volume of a k-blade. It is 0 if a k-blade maps to 0."""
        self._check_grade(grade)
        s = self.singular_values
        if grade > 0 and s.size < self.input_vectors.shape[0]:
            return 0.0
        return float(np.prod(s[s.size - grade:]))

    def largest_gain(self, grade: int = 1) -> float:
        """The largest factor for the volume of a k-blade: a length for ``grade = 1``, an area for 2, and so on."""
        self._check_grade(grade)
        return float(np.prod(self.singular_values[:grade])) if grade <= self.singular_values.size else 0.0

    def _check_count(self, count: int) -> None:
        if not 0 < count <= self.singular_values.size:
            raise ValueError(f"The number of dimensions must be between 1 and {self.singular_values.size}.")

    def input_subspace(self, grade: int):
        """The unit k-blade of the input space that grows most."""
        self._check_count(grade)
        return self.outermorphism.input_space.subspace(self.input_vectors[:, :grade], 1.0, assume_orthonormal=False)

    def output_subspace(self, grade: int):
        """The direction of the image of :meth:`input_subspace`, as a unit blade."""
        self._check_count(grade)
        return self.outermorphism.output_space.subspace(self.output_vectors[:, :grade], 1.0, assume_orthonormal=False)

    def truncate(self, rank: int) -> Outermorphism:
        """The nearest map whose image has at most ``rank`` dimensions."""
        self._check_count(rank)
        matrix = (self.output_vectors[:, :rank] * self.singular_values[:rank]) @ self._input_rows[:rank]
        return _create(self.outermorphism.input_space, self.outermorphism.output_space, matrix)

    def pseudoinverse(self, rank: int | None = None) -> Outermorphism:
        """See :meth:`Outermorphism.pseudoinverse`."""
        if rank is not None:
            self._check_count(rank)
        k = self.rank if rank is None else min(rank, self.rank)
        matrix = (self.input_vectors[:, :k] / self.singular_values[:k]) @ self._output_rows[:k]
        return _create(self.outermorphism.output_space, self.outermorphism.input_space, matrix)

    def solve(self, y: np.ndarray) -> np.ndarray:
        """See :meth:`Outermorphism.solve_least_squares`. y has one vector in each column."""
        k = self.rank
        return self.input_vectors[:, :k] @ (self._output_rows[:k] @ y / self.singular_values[:k, None])


class PolarDecomposition:
    """The parts of a map ``f = isometry ∘ stretch``."""

    def __init__(self, outermorphism: Outermorphism, isometry: Outermorphism, stretch: OperatorOutermorphism) -> None:
        self.outermorphism = outermorphism
        self.isometry = isometry
        """The nearest map that keeps all inner products. If the output space is smaller, it keeps those of the vectors orthogonal to
        the kernel. It is a reflection or rotoreflection if the determinant is negative."""
        self.stretch = stretch
        """The self-adjoint operator of the input space that acts first."""

    def output_stretch(self) -> OperatorOutermorphism:
        """The self-adjoint operator P of the output space with ``f = P ∘ isometry``."""
        return self.outermorphism @ self.isometry.adjoint()


def polar_decomposition(f: Outermorphism) -> PolarDecomposition:
    x, y = f.input_space, f.output_space
    if x.is_positive_definite and y.is_positive_definite:
        d = f.singular_value_decomposition()
        inverse = None
        if len(set(f.matrix.shape)) == 1:
            inverse = d.input_vectors @ d._output_rows
        return PolarDecomposition(f, _create(x, y, d.output_vectors @ d._input_rows, inverse), OperatorOutermorphism(
            x, (d.input_vectors * d.singular_values) @ d._input_rows))
    if x.is_degenerate or y.is_degenerate or not f.is_invertible:
        raise ValueError("The polar decomposition needs positive definite metrics, or an invertible map and metrics that are not "
                         "degenerate.")
    n = x.dimensions
    metric_in, inverse_out = np.asarray(x.metric_matrix), np.asarray(y.metric_matrix_inverse)
    goal = 0.5 * (np.linalg.slogdet(metric_in)[1] + np.linalg.slogdet(inverse_out)[1])
    w = f.matrix
    scaled, last = True, math.inf
    for _ in range(100):
        # Newton's method. The average of W and its inverse adjoint converges to the isometry.
        size = np.linalg.slogdet(w)[1]
        if not math.isfinite(size):
            break
        factor = math.exp((goal - size) / n) if scaled else 1.0
        step = 0.5 * (factor * w + inverse_out @ np.linalg.inv(w).T @ metric_in / factor)
        change = float(np.linalg.norm(step - w)) / max(float(np.linalg.norm(step)), 1e-300)
        w = step
        if not math.isfinite(change):
            break
        if change <= 1e-15 * n or (change <= 1e-10 and change >= last):
            inverse = np.asarray(x.metric_matrix_inverse) @ w.T @ np.asarray(y.metric_matrix)
            isometry, stretch = _create(x, y, w, inverse), OperatorOutermorphism(x, inverse @ f.matrix)
            if isometry.is_isometry() and np.all(np.linalg.eigvals(stretch.matrix).real > 0.0):
                return PolarDecomposition(f, isometry, stretch)
            break
        # Near the solution the scaling only adds rounding errors.
        scaled, last = scaled and change > 1e-2, change
    raise ValueError("The map has no polar decomposition in this metric.")


class BoostAndRotation:
    """The parts ``f = boost ∘ rotation`` of an isometry of a Lorentzian space for one observer."""

    def __init__(self, observer: np.ndarray, boost: OperatorOutermorphism, rotation: OperatorOutermorphism, rapidity: float,
                 velocity: np.ndarray, bivector) -> None:
        self.observer = observer
        """The unit vector of the time axis of the observer."""
        self.boost = boost
        self.rotation = rotation
        """The rotation or rotoreflection of the space of the observer, which acts first."""
        self.rapidity = rapidity
        """The angle φ of the boost. It is not negative."""
        self.velocity = velocity
        """The velocity of the image of the observer in units of the speed of light. It is orthogonal to the observer and has the length
        ``tanh φ``."""
        self.bivector = bivector
        """The generator of the boost: ``exp(bivector)`` is the boost."""


def boost_and_rotation(f: OperatorOutermorphism, observer) -> BoostAndRotation:
    space = f.space
    u = U.as_vector(observer, space.dimensions)
    p, q, r = space.signature
    square = space.inner_product(u, u)
    if r > 0 or not ((q == 1 and square < 0.0) or (p == 1 and square > 0.0)):
        raise ValueError("The observer must be a timelike vector of a space with one time dimension.")
    if not f.is_isometry():
        raise ValueError("The map is not an isometry.")
    sign = math.copysign(1.0, square)
    u = u / math.sqrt(abs(square))
    v = f.map_vector(u)
    cosh = sign * space.inner_product(u, v)
    if cosh <= 0.0:
        raise ValueError("The map reverses the time direction of the observer.")
    d = v - u
    rapidity = 2.0 * math.asinh(0.5 * math.sqrt(max(-sign * space.inner_product(d, d), 0.0)))
    # Two reflections, first in the hyperplane of u and then in the one of u + v, take u to v and keep all vectors orthogonal to both.
    # The last column acts first.
    boost = space.similitude(np.column_stack([u + v, u]), 1.0)
    boost_map = Outermorphism.from_similitude(boost)
    return BoostAndRotation(u, boost_map, boost_map.inverse() @ f, rapidity, v / math.cosh(rapidity) - u, boost.get_logarithm_bivector())


__all__ = ["BoostAndRotation", "OutermorphismSvd", "PolarDecomposition"]
