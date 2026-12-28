"""Port of ``QuadraticSpaces/Outermorphisms``."""

from __future__ import annotations

import enum
import math
from functools import cached_property
from itertools import combinations

import numpy as np
import scipy.linalg as sla

from ..kernels import accuracy as A
from ..kernels import utils as U
from ..kernels.determinants import DeterminantData
from ..kernels.utils import real_array
from ..subspaces.grassmann import _orthonormalize_image, determinant_data

_MAX_COMPOUND_ENTRIES = 4_000_000


class OutermorphismKind(enum.Flag):
    """The properties of a map that :meth:`Outermorphism.classify` finds. The methods with the same names explain them."""

    NONE = 0
    ZERO = enum.auto()
    INJECTIVE = enum.auto()
    SURJECTIVE = enum.auto()
    INVERTIBLE = enum.auto()
    AUTOMORPHISM = enum.auto()
    ORIENTATION_PRESERVING = enum.auto()
    SIMILARITY = enum.auto()
    ISOMETRY = enum.auto()
    SIMILITUDE = enum.auto()
    ROTATION = enum.auto()
    SCALING = enum.auto()
    IDENTITY = enum.auto()
    PROJECTION = enum.auto()
    ORTHOGONAL_PROJECTION = enum.auto()
    INVOLUTION = enum.auto()
    SELF_ADJOINT = enum.auto()
    SKEW_ADJOINT = enum.auto()
    NORMAL = enum.auto()


def _same_metric(a, b) -> bool:
    """Whether two spaces, possibly of different classes, have the same dimension and metric matrix."""
    if a is b:
        return True
    if a.dimensions != b.dimensions or not (hasattr(a, "metric_matrix") and hasattr(b, "metric_matrix")):
        return False
    m, k = np.asarray(a.metric_matrix), np.asarray(b.metric_matrix)
    return bool(np.max(np.abs(m - k)) <= a.tolerances.equivalence * max(np.max(np.abs(m)), np.max(np.abs(k))))


def _require_same_metric(input_space, output_space) -> None:
    if not _same_metric(input_space, output_space):
        raise ValueError("The two spaces need the same dimension and the same metric matrix.")


def _sorted_image(mapped: np.ndarray, weight: float, floor: float):
    """The orthonormal basis and the weight of ``weight · a_1 ∧ … ∧ a_k``, or None if it counts as zero.

    The exact result does not depend on the order of the rows. With the largest rows first, the factorization stays accurate if the rows
    have very different sizes.
    """
    order = np.argsort(-np.max(np.abs(mapped), axis=1), kind="stable")
    image = _orthonormalize_image(mapped[order], weight, floor)
    if image is None:
        return None
    q = np.empty_like(mapped)
    q[order] = image[0]
    return q, image[1]


def _pivoted_columns(a: np.ndarray) -> np.ndarray:
    """The columns in the order of a factorization with column pivoting. A column is negated if this keeps the orientation."""
    rest, order = a / np.max(np.abs(a)), list(range(a.shape[1]))
    for i in range(len(order)):
        j = i + int(np.argmax(np.linalg.norm(rest[:, order[i:]], axis=0)))
        if j != i:
            order[i], order[j] = order[j], order[i]
            a = a.copy()
            a[:, order[j]] = -a[:, order[j]]
        size = np.linalg.norm(rest[:, order[i]])
        if size > 0.0:
            u = rest[:, order[i]] / size
            rest = rest - np.outer(u, u @ rest)
    return a[:, order]


def _blade_image(space, matrix: np.ndarray, basis: np.ndarray, weight: float, floor: float):
    """The blade ``weight · (A q_1) ∧ … ∧ (A q_k)`` of ``space`` for orthonormal columns q. Lengths up to ``floor`` count as zero."""
    k = basis.shape[1]
    if k == 0:
        return space.scalar(weight)
    if k > matrix.shape[0]:
        return space.scalar_zero()
    if floor == 0.0 and k > 1:
        sizes = np.max(np.abs(matrix), axis=0)
        if 0.0 < 100.0 * np.min(sizes) < np.max(sizes):
            # The columns of A have very different sizes, so the vectors A q can be nearly parallel to the largest one. A second basis
            # of the blade with the sizes in it keeps the small ones. Powers of 2 are exact.
            scale = np.ldexp(1.0, np.frexp(sizes)[1])
            scaled = _sorted_image(_pivoted_columns(scale[:, None] * basis), weight, 0.0)
            if scaled is not None and math.isfinite(scaled[1]) and scaled[1] != 0.0:
                (basis, weight), matrix = scaled, matrix / scale
    mapped = matrix @ basis
    if not np.all(np.isfinite(mapped)):
        raise ValueError("The image of the blade is not finite.")
    image = _sorted_image(mapped, weight, floor)
    if image is None:
        return space.scalar_zero()
    if math.isfinite(image[1]):
        return space.subspace(image[0], image[1], assume_orthonormal=True)
    return space.subspace(mapped, weight, assume_orthonormal=False)


def _equilibrated(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(B, r, c)`` with ``a = 2^r B 2^c`` for the integers r of the rows and c of the columns, so that B has entries up to 1."""
    r = np.frexp(np.max(np.abs(a), axis=1))[1]
    b = np.ldexp(a, -r[:, None])
    c = np.frexp(np.max(np.abs(b), axis=0))[1]
    return np.ldexp(b, -c), r, c


def _skew(x: np.ndarray) -> np.ndarray:
    return 0.5 * (x - np.swapaxes(x, -1, -2))


def _canonical_coordinates(space) -> tuple[np.ndarray, np.ndarray]:
    """``(T, T⁻¹)`` for coordinates in which the metric is diagonal with first the entries 1, then −1, then 0."""
    from ..spaces.canonical import CanonicalQuadraticSpace
    from ..spaces.euclidean import EuclideanQuadraticSpace
    from ..spaces.sylvester import SylvesterQuadraticSpace
    from ..spaces.witt import WittQuadraticSpace

    identity = np.eye(space.dimensions)
    if isinstance(space, EuclideanQuadraticSpace):
        return identity, identity
    if isinstance(space, CanonicalQuadraticSpace):
        canonical, to, back = space, identity, identity
    elif isinstance(space, WittQuadraticSpace):
        canonical, to, back = space.canonical_space, space.map_column_vectors_to_canonical(identity), \
            space.map_column_vectors_from_canonical(identity)
    elif isinstance(space, SylvesterQuadraticSpace):
        canonical, to, back = space.base_metric_space, space.map_column_vectors_to_base_space(identity), \
            space.map_column_vectors_from_base_space(identity)
    else:
        raise TypeError(f"Quadratic spaces of type {type(space).__name__} are not supported.")
    eta = np.diag(np.asarray(canonical.metric_matrix))
    order = np.argsort(np.where(eta > 0.0, 0, np.where(eta < 0.0, 1, 2)), kind="stable")
    return to[order], back[:, order]


def _orthonormal_coordinates(space) -> tuple[np.ndarray, np.ndarray]:
    """``(T, T⁻¹)`` for coordinates in which the metric is the identity."""
    if not space.is_positive_definite:
        raise ValueError("This needs positive definite metrics in both spaces. In PGA it exists for the linear part of an affine map.")
    return _canonical_coordinates(space)


def _create(input_space, output_space, matrix, inverse=None) -> "Outermorphism":
    """An :class:`OperatorOutermorphism` if both spaces are the same, else an :class:`Outermorphism`."""
    if output_space is None or output_space is input_space or (
            type(output_space) is type(input_space) and _same_metric(input_space, output_space)):
        return OperatorOutermorphism(input_space, matrix, inverse)
    return Outermorphism(input_space, output_space, matrix, inverse)


class Outermorphism[TInSpace, TOutSpace]:
    """The extension ``f(a ∧ b) = f(a) ∧ f(b)`` of the linear map ``x -> A x`` from ``input_space`` to ``output_space``.

    ``matrix`` is the m×n matrix A, where m is the dimension of the output space and n the one of the input space. The object cannot
    be changed. ``f(x)`` maps every kind of object, and ``g @ f`` is the map "first f, then g".

    A blade whose image has a smaller dimension maps to the zero blade. If A has full column rank, no blade maps to zero.

    ``inverse`` is the matrix A⁻¹ if it is known. The factories give it for reflections, similitudes and similar maps, so that these
    count as invertible however badly their matrix is scaled.
    """

    def __init__(self, input_space: TInSpace, output_space: TOutSpace, matrix, inverse=None) -> None:
        a = real_array(matrix, copy=True)
        if a.ndim != 2 or a.shape != (output_space.dimensions, input_space.dimensions):
            raise ValueError(f"The matrix needs the size {output_space.dimensions}×{input_space.dimensions}, "
                             "one row for each output dimension and one column for each input dimension.")
        if not np.all(np.isfinite(a)):
            raise ValueError("The matrix must be finite.")
        a.setflags(write=False)
        self._input = input_space
        self._output = output_space
        self._matrix = a
        self._inverse = None
        if inverse is not None:
            b = real_array(inverse, copy=True)
            if b.shape != a.shape[::-1] or a.shape[0] != a.shape[1]:
                raise ValueError("Only a square matrix has an inverse, and the inverse has the same size.")
            b.setflags(write=False)
            self._inverse = b

    # ------------------------------------------------------------------------------------------------ factories

    @staticmethod
    def from_matrix(input_space, matrix, output_space=None) -> "Outermorphism":
        """The map with a given matrix. Without ``output_space`` it maps the space to itself."""
        return _create(input_space, output_space, matrix)

    @staticmethod
    def from_images(input_space, images, output_space=None) -> "Outermorphism":
        """The map that takes the basis vector i to ``images[i]``, for a list of vectors."""
        return _create(input_space, output_space, np.column_stack([U.as_vector(v) for v in images]))

    @staticmethod
    def from_frames(input_space, input_frame, output_frame, output_space=None) -> "Outermorphism":
        """The map that takes the columns of one matrix to those of another one, in the sense of least squares.

        If the input vectors do not span the space, the directions orthogonal to them (Euclidean) map to 0."""
        x, y = U.as_matrix(input_frame), U.as_matrix(output_frame)
        if x.shape[1] != y.shape[1]:
            raise ValueError("The two frames need the same number of vectors.")
        return _create(input_space, output_space, y @ np.linalg.pinv(x, rcond=input_space.tolerances.rank))

    @staticmethod
    def identity(space, output_space=None) -> "Outermorphism":
        """The identity, also between two space classes with the same metric matrix."""
        return Outermorphism.scaling(space, 1.0, output_space)

    @staticmethod
    def scaling(space, factor: float, output_space=None) -> "Outermorphism":
        """``x -> factor · x``. A blade of grade k is multiplied by ``factor**k``."""
        if output_space is not None:
            _require_same_metric(space, output_space)
        identity = np.eye(space.dimensions)
        return _create(space, output_space, factor * identity, None if factor == 0.0 else identity / factor)

    @staticmethod
    def coordinate_selection(input_space, indices, output_space) -> "Outermorphism":
        """The output coordinate i is the input coordinate ``indices[i]``."""
        a = np.zeros((output_space.dimensions, input_space.dimensions))
        if len(indices) != a.shape[0]:
            raise ValueError("Expected one index for each output dimension.")
        a[np.arange(a.shape[0]), indices] = 1.0
        return _create(input_space, output_space, a)

    @staticmethod
    def coordinate_embedding(input_space, indices, output_space) -> "Outermorphism":
        """The input coordinate i becomes the output coordinate ``indices[i]``. The other ones are 0."""
        a = np.zeros((output_space.dimensions, input_space.dimensions))
        if len(indices) != a.shape[1] or len(set(indices)) != len(indices):
            raise ValueError("Expected a different index for each input dimension.")
        a[indices, np.arange(a.shape[1])] = 1.0
        return _create(input_space, output_space, a)

    @staticmethod
    def from_similitude(similitude, output_space=None) -> "Outermorphism":
        """The matrix ``s·R`` of a similitude as an outermorphism."""
        space = similitude.base_space
        if output_space is not None:
            _require_same_metric(space, output_space)
        inverse = None if similitude.scaling_factor == 0.0 else similitude.get_inverse().get_similarity_matrix()
        return _create(space, output_space, similitude.get_similarity_matrix(), inverse)

    @staticmethod
    def from_bivector(bivector) -> "Outermorphism":
        """The skew-adjoint operator ``x -> B·x`` of a bivector. See :class:`OuterDerivation` for the rotation that it generates."""
        return _create(bivector.base_space, None, bivector.generator_matrix)

    @staticmethod
    def subspace_embedding(subspace) -> "Outermorphism":
        """An isometry from a small :class:`~nuga.spaces.canonical.CanonicalQuadraticSpace` whose image is a given subspace.

        The small space has the dimension and the signature of the subspace, and its pseudoscalar maps to a positive multiple of the
        blade. In a positive definite subspace the matrix is ``Q L⁻ᵀ`` for the stored basis Q and the Cholesky factor L of ``Qᵀ M Q``."""
        from ..spaces.canonical import CanonicalQuadraticSpace

        space, q = subspace.base_space, subspace.basis_matrix
        k = q.shape[1]
        if k == 0:
            raise ValueError("A scalar spans no subspace.")
        g = q.T @ space.get_metric_weighted_column_vectors(q)
        g = 0.5 * (g + g.T)
        size = space.metric_entry_scale
        values, vectors = np.linalg.eigh(g)
        if values[0] > space.tolerances.rank * size:
            eta, basis = np.ones(k), np.linalg.solve(np.linalg.cholesky(g), q.T).T
        else:
            sign = np.where(np.abs(values) <= space.tolerances.rank * size, 0.0, np.sign(values))
            order = np.argsort(np.where(sign > 0.0, 0, np.where(sign < 0.0, 1, 2)), kind="stable")
            eta, units = sign[order], np.where(sign == 0.0, 1.0, np.sqrt(np.abs(values)))[order]
            turn = vectors[:, order]
            if np.linalg.det(turn) < 0.0:
                turn[:, -1] *= -1.0
            basis = q @ (turn / units)
        if subspace.weight < 0.0:
            basis[:, -1] *= -1.0
        return Outermorphism(CanonicalQuadraticSpace.canonical(eta), space, basis)

    @staticmethod
    def direct_sum(maps, input_space=None, output_space=None) -> "Outermorphism":
        """The map ``(x_1, x_2, …) -> (f_1(x_1), f_2(x_2), …)``, whose matrix has the matrices of the maps as blocks.

        The spaces must have the metrics of the maps as blocks. Without spaces, all maps must be between Euclidean spaces."""
        from ..spaces.euclidean import EuclideanQuadraticSpace

        maps = list(maps)
        if not maps:
            raise ValueError("Expected at least one map.")

        def blocks(matrices):
            rows, columns = (sum(np.shape(a)[i] for a in matrices) for i in (0, 1))
            result, r, c = np.zeros((rows, columns)), 0, 0
            for a in matrices:
                result[r:r + a.shape[0], c:c + a.shape[1]] = a
                r, c = r + a.shape[0], c + a.shape[1]
            return result

        def join(space, parts):
            if space is None:
                if not all(isinstance(p, EuclideanQuadraticSpace) for p in parts):
                    raise ValueError("The direct sum needs the two spaces if a space is not Euclidean.")
                return EuclideanQuadraticSpace.euclidean(sum(p.dimensions for p in parts))
            metric, expected = np.asarray(space.metric_matrix), blocks([np.asarray(p.metric_matrix) for p in parts])
            if metric.shape != expected.shape or not np.all(
                    np.abs(metric - expected) <= space.tolerances.equivalence * space.metric_entry_scale):
                raise ValueError("The metric of the space must consist of the metrics of the maps.")
            return space

        inverse = None if any(f._inverse is None for f in maps) else blocks([f._inverse for f in maps])
        return _create(join(input_space, [f._input for f in maps]), join(output_space, [f._output for f in maps]),
                       blocks([f._matrix for f in maps]), inverse)

    @staticmethod
    def hyperplane_reflection(space, normal, output_space=None) -> "Outermorphism":
        """The reflection ``x - 2 (x·n)/(n·n) n`` in the hyperplane with the normal n."""
        return Outermorphism._subtract_normal(space, normal, 2.0, output_space)

    @staticmethod
    def hyperplane_projection(space, normal, output_space=None) -> "Outermorphism":
        """The projection ``x - (x·n)/(n·n) n`` on the hyperplane with the normal n."""
        return Outermorphism._subtract_normal(space, normal, 1.0, output_space)

    @staticmethod
    def _subtract_normal(space, normal, factor: float, output_space) -> "Outermorphism":
        if output_space is not None:
            _require_same_metric(space, output_space)
        n = U.as_vector(normal, space.dimensions)
        size = float(np.max(np.abs(n)))
        if not (size > 0.0 and math.isfinite(size)):
            raise ValueError("Normal vector must be non-zero and finite.")
        n = np.ldexp(n, 1 - math.frexp(size)[1])
        m = np.asarray(space.get_metric_weighted_vector(n), dtype=np.float64)
        square = A.compensated_dot(n, m)
        if not abs(square) > space.tolerances.zero * space.metric_entry_scale * float(n @ n):
            raise RuntimeError("The normal is a null vector, so it defines no reflection or projection.")
        a = np.eye(n.size) - np.outer(n, (factor / square) * m)
        return _create(space, output_space, a, a if factor == 2.0 else None)

    @staticmethod
    def subspace_projection(subspace, output_space=None) -> "Outermorphism":
        """The metric projection P on a subspace that is not null."""
        return Outermorphism._of_subspace(subspace, output_space, 1.0, 0.0)

    @staticmethod
    def subspace_rejection(subspace, output_space=None) -> "Outermorphism":
        """The rejection ``1 - P`` from a subspace that is not null."""
        return Outermorphism._of_subspace(subspace, output_space, -1.0, 1.0)

    @staticmethod
    def subspace_reflection(subspace, output_space=None) -> "Outermorphism":
        """The reflection ``2 P - 1`` in a subspace that is not null. It keeps the vectors of the subspace."""
        return Outermorphism._of_subspace(subspace, output_space, 2.0, -1.0)

    @staticmethod
    def _of_subspace(subspace, output_space, a: float, b: float) -> "Outermorphism":
        space = subspace.base_space
        if output_space is not None:
            _require_same_metric(space, output_space)
        if subspace.is_null():
            raise RuntimeError("The subspace is null (its metric is degenerate), so it defines no projection or reflection.")
        matrix = a * subspace.get_projection_matrix() + b * np.eye(space.dimensions)
        return _create(space, output_space, matrix, matrix if a == 2.0 else None)

    @staticmethod
    def random_with_singular_values(random: np.random.Generator, input_space, singular_values, output_space=None) -> "Outermorphism":
        """A random map with given stretches between spaces with positive definite metrics.

        There is one number for each dimension of the smaller space. Two orthonormal frames are drawn, one for each space."""
        s = np.asarray(singular_values, dtype=np.float64).reshape(-1)
        target = input_space if output_space is None else output_space
        if s.size != min(input_space.dimensions, target.dimensions) or not np.all(s >= 0.0):
            raise ValueError("Expected one non-negative number for each dimension of the smaller space.")
        to_in = _orthonormal_coordinates(input_space)[0]
        from_out = _orthonormal_coordinates(target)[1]
        u, v = (np.linalg.qr(random.normal(size=(space.dimensions, s.size)))[0] for space in (target, input_space))
        return _create(input_space, output_space, (from_out @ u * s) @ (v.T @ to_in))

    @staticmethod
    def change_of_coordinates(input_space, output_space) -> "Outermorphism":
        """An isometry between two spaces with the same signature, such as the canonical and the Witt layout of CGA.

        It goes through the canonical coordinates of both spaces, so it agrees with the converters of ``nuga.converters``."""
        if tuple(input_space.signature) != tuple(output_space.signature):
            raise ValueError("The two spaces have different signatures, so there is no isometry between them.")
        (to_in, from_in), (to_out, from_out) = _canonical_coordinates(input_space), _canonical_coordinates(output_space)
        return _create(input_space, output_space, from_out @ to_in, from_in @ to_out)

    # ----------------------------------------------------------------------------------------------- properties

    @property
    def input_space(self) -> TInSpace:
        return self._input

    @property
    def output_space(self) -> TOutSpace:
        return self._output

    @property
    def matrix(self) -> np.ndarray:
        """The read-only m×n matrix A."""
        return self._matrix

    @cached_property
    def _svd(self):
        return np.linalg.svd(self._matrix)

    @cached_property
    def rank(self) -> int:
        """The number of singular values above the rank tolerance times the largest one."""
        if self._inverse is not None:
            return self._matrix.shape[1]
        s = self._svd[1]
        return int(np.sum(s > self._input.tolerances.rank * s[0]))

    @property
    def is_injective(self) -> bool:
        """True if only 0 maps to 0."""
        return self.rank == self._matrix.shape[1]

    @property
    def is_surjective(self) -> bool:
        """True if the images fill the output space."""
        return self.rank == self._matrix.shape[0]

    @property
    def is_invertible(self) -> bool:
        return self.is_injective and self._matrix.shape[0] == self._matrix.shape[1]

    def kernel(self):
        """The subspace of the input space that maps to 0, with weight 1. It is the scalar 1 if there is none."""
        n, r = self._matrix.shape[1], self.rank
        if r == n:
            return self._input.scalar(1.0)
        return self._input.subspace(self._svd[2][r:].T, 1.0, assume_orthonormal=True)

    def image(self):
        """The subspace of all images, with weight 1. It is the scalar 1 for the zero map."""
        r = self.rank
        return self._output.scalar(1.0) if r == 0 else self._output.subspace(self._svd[0][:, :r], 1.0, assume_orthonormal=True)

    def _similarity(self, square: float | None) -> float | None:
        """The number c with ``Aᵀ M_out A = c M_in``, or None. With ``square`` only this number is tested."""
        a, expected = self._matrix, np.asarray(self._input.metric_matrix, dtype=np.float64)
        gram = a.T @ self._output.get_metric_weighted_column_vectors(a)
        norms = U.column_norms(a)
        size = self._output.metric_entry_scale * np.outer(norms, norms)
        if square is None:
            # Weights that make the rounding errors of all entries equal.
            w = np.zeros_like(size)
            np.divide(1.0, size, out=w, where=size > 0.0)
            w = np.where(expected != 0.0, w, 0.0)
            total = float(np.sum((w * expected) ** 2))
            square = float(np.sum((w * gram) * (w * expected))) / total if total > 0.0 else 0.0
        bound = self._input.metric_check_tolerance * np.maximum(np.abs(square * expected), size)
        return square if np.all(np.abs(gram - square * expected) <= bound) else None

    # ------------------------------------------------------------------------------------------- classification

    @cached_property
    def _has_same_metric(self) -> bool:
        return _same_metric(self._input, self._output)

    @cached_property
    def _is_isometry(self) -> bool:
        return self._similarity(1.0) is not None

    @cached_property
    def _similarity_factor(self) -> float | None:
        square = self._similarity(None)
        return math.sqrt(square) if square is not None and square > 0.0 else None

    def is_isometry(self) -> bool:
        """True if the map keeps all inner products, ``Aᵀ M_out A = M_in``. The matrix need not be square."""
        return self._is_isometry

    def get_similarity_factor(self) -> float | None:
        """The number s > 0 for which ``A / s`` keeps all inner products, or None."""
        return self._similarity_factor

    def is_similarity(self) -> bool:
        """True if the map keeps all inner products up to a common positive factor. The spaces can be different."""
        return self._similarity_factor is not None

    def is_automorphism(self) -> bool:
        """True if the map is invertible and both spaces are the same, which means that their metric matrices are equal.

        This is an automorphism of the vector space. :meth:`is_similitude` and :meth:`is_isometry` also test the inner products."""
        return self._has_same_metric and self.is_invertible

    def is_similitude(self) -> bool:
        """True if there is a similitude with the same matrix, so that :meth:`to_similitude` works."""
        return self._has_same_metric and self.is_similarity() and self.is_invertible

    def is_rotation(self) -> bool:
        """True for an isometry of a space with the determinant 1, which is a product of an even number of reflections."""
        return self._has_same_metric and self.is_isometry() and self.is_invertible and self.sign_and_log_determinant()[0] > 0.0

    def is_orientation_preserving(self) -> bool:
        """True if the determinant is positive. The input and the output space need the same dimension."""
        return self.is_invertible and self.sign_and_log_determinant()[0] > 0.0

    def is_zero(self) -> bool:
        """True if every vector maps to 0."""
        return not np.any(self._matrix)

    def is_scaling(self) -> bool:
        """True if the map is ``x -> c x`` between spaces with the same metric matrix."""
        return self._has_same_metric and self._is_multiple_of_identity(float(np.trace(self._matrix)) / self._matrix.shape[0])

    def is_identity(self) -> bool:
        """True if the map is ``x -> x`` between spaces with the same metric matrix."""
        return self._has_same_metric and self._is_multiple_of_identity(1.0)

    def _is_multiple_of_identity(self, factor: float) -> bool:
        a = self._matrix
        return self._is_near(a - factor * np.eye(a.shape[0]), max(abs(factor), float(np.max(np.abs(a)))))

    def _is_near(self, difference: np.ndarray, size: float) -> bool:
        return float(np.linalg.norm(difference)) <= self._input.tolerances.geometric * size

    def classify(self) -> OutermorphismKind:
        """All properties of the map in one step. The single tests share their results, so this costs little more than one of them."""
        k = OutermorphismKind
        tests = [(k.ZERO, self.is_zero), (k.INJECTIVE, lambda: self.is_injective), (k.SURJECTIVE, lambda: self.is_surjective),
                 (k.INVERTIBLE, lambda: self.is_invertible), (k.AUTOMORPHISM, self.is_automorphism),
                 (k.ORIENTATION_PRESERVING, self.is_orientation_preserving), (k.SIMILARITY, self.is_similarity),
                 (k.ISOMETRY, self.is_isometry), (k.SIMILITUDE, self.is_similitude), (k.ROTATION, self.is_rotation),
                 (k.SCALING, self.is_scaling), (k.IDENTITY, self.is_identity)]
        result = k.NONE
        for kind, test in tests + self._operator_tests():
            if test():
                result |= kind
        return result

    def _operator_tests(self) -> list:
        return []

    def try_to_similitude(self):
        """The similitude of the input space with the same matrix, or None if there is none.

        Both spaces need the same metric matrix, but not the same class."""
        if not self.is_similitude():
            return None
        try:
            return self._input.similitude_from_similarity_matrix(self._matrix)
        except (ValueError, RuntimeError, ArithmeticError):
            return None

    def to_similitude(self):
        """The similitude of the input space with the same matrix. Raises ``ValueError`` if there is none."""
        result = self.try_to_similitude()
        if result is None:
            raise ValueError("The map is not a similitude. Use nearest_similitude for an approximation.")
        return result

    def nearest_similitude(self):
        """The similitude ``s R`` with the smallest error ``Σ |f(e_i) - s R e_i|²`` over an orthonormal basis.

        It is a reflection or rotoreflection if the determinant is negative. Both spaces need the same positive definite metric."""
        _require_same_metric(self._input, self._output)
        polar = self.polar_decomposition()
        factor = polar.stretch.trace() / self._matrix.shape[0]
        if not factor > 0.0:
            raise ValueError("The zero map has no nearest similitude.")
        return self._input.similitude_from_isometry_matrix(polar.isometry.matrix, factor)

    # ----------------------------------------------------------------------------------------------- determinants

    def _require_square(self) -> None:
        if self._matrix.shape[0] != self._matrix.shape[1]:
            raise ValueError("Only a map between spaces of the same dimension has a determinant.")

    @cached_property
    def _determinant(self) -> DeterminantData:
        self._require_square()
        b, r, c = _equilibrated(self._matrix)
        d = determinant_data(b)
        return DeterminantData(d.mantissa, d.exponent + int(np.sum(r) + np.sum(c)))

    def determinant(self) -> float:
        """The number with ``f(I) = det(f) I'`` for the pseudoscalars I and I' of the coordinates of both spaces."""
        return self._determinant.value

    def sign_and_log_determinant(self) -> tuple[float, float]:
        """The sign of the determinant and the logarithm of its absolute value, which cannot overflow."""
        d = self._determinant
        return float(d.sign), float(d.log_abs)

    def adjugate(self) -> "Outermorphism":
        """The map with the matrix ``adj(A)``, where ``A adj(A) = det(A)``. It also exists for a singular map.

        Its transpose maps the coefficients of a hyperplane, up to a factor, as :meth:`inverse_transpose` does."""
        from ..calculus.spaces.matrix_functions import adjugate_and_determinant

        self._require_square()
        b, r, c = _equilibrated(self._matrix)
        matrix = np.ldexp(adjugate_and_determinant(b)[0], int(np.sum(r) + np.sum(c)) - c[:, None] - r)
        return _create(self._output, self._input, matrix)

    def volume_factor(self, subspace=None) -> float:
        """The factor of the metric volume in a subspace: a length for a vector, an area for a 2-blade, and so on.

        Without a subspace it is the factor of the whole input space. The subspace must not be null."""
        blade = self._input.pseudoscalar(1.0) if subspace is None else subspace
        self._check_input(blade.base_space)
        if blade.is_zero() or blade.is_null():
            raise ValueError("The subspace has no volume, because it is zero or null.")
        return self.map_subspace(blade).magnitude() / blade.magnitude()

    # --------------------------------------------------------------------------------------------- decompositions

    @cached_property
    def _metric_svd(self):
        from .decompositions import OutermorphismSvd

        return OutermorphismSvd(self)

    def singular_value_decomposition(self) -> "OutermorphismSvd":
        """The principal directions and stretches, as an :class:`OutermorphismSvd`. Both metrics must be positive definite."""
        return self._metric_svd

    def polar_decomposition(self) -> "PolarDecomposition":
        """The parts ``f = isometry ∘ stretch``, as a :class:`PolarDecomposition`.

        It exists for every map between spaces with positive definite metrics. For other metrics it needs an invertible map, and it need
        not exist: the method raises ``ValueError`` then."""
        from .decompositions import polar_decomposition

        return polar_decomposition(self)

    def norm(self) -> float:
        """The largest factor by which the map stretches a vector. Both metrics must be positive definite."""
        return float(self._metric_svd.singular_values[0])

    def condition_number(self, grade: int = 1) -> float:
        """The largest factor for the volume of a k-blade divided by the smallest one. It is infinite if a k-blade maps to 0.

        For ``grade = 1`` these are the lengths of vectors. For the grade of the whole space there is only one factor, so the number is 1."""
        return self._metric_svd.condition_number(grade)

    def distance_to_isometry(self) -> float:
        """``sqrt(Σ log² s_i)`` for the stretches s_i: the size of the logarithm of the stretch (the Hencky strain).

        It is 0 for an isometry, and f and its inverse have the same distance. It is infinite if a vector maps to 0. Both metrics must
        be positive definite."""
        svd = self._metric_svd
        if svd.rank < self._matrix.shape[1]:
            return math.inf
        return float(np.linalg.norm(np.log(svd.singular_values)))

    def low_rank_approximation(self, rank: int) -> "Outermorphism":
        """The nearest map whose image has at most ``rank`` dimensions. Both metrics must be positive definite."""
        return self._metric_svd.truncate(rank)

    def pseudoinverse(self, rank: int | None = None) -> "Outermorphism":
        """The map that takes y to the shortest x for which ``f(x)`` is as near as possible to y.

        Lengths are those of the two metrics, so a metric can hold the weights of measurements. ``rank`` keeps only the largest
        stretches, which suppresses noise. The metrics must be positive definite, except for an invertible map, whose inverse this is."""
        if rank is None and self.is_invertible:
            return self.inverse()
        return self._metric_svd.pseudoinverse(rank)

    def restrict(self, input_subspace=None, output_subspace=None) -> "Outermorphism":
        """The map limited to a subspace, in coordinates of the subspace.

        The spaces of the result are the small spaces of :meth:`subspace_embedding`. With ``output_subspace`` the images are projected
        on this subspace, which must not be null. Nothing is lost if it contains them."""
        result = self if input_subspace is None else self @ Outermorphism.subspace_embedding(input_subspace)
        if output_subspace is None:
            return result
        if output_subspace.is_null():
            raise ValueError("The subspace is null (its metric is degenerate), so it defines no projection.")
        return Outermorphism.subspace_embedding(output_subspace).adjoint() @ result

    def interpolate(self, other: "Outermorphism", t: float) -> "Outermorphism":
        """The map ``f exp(t log(f⁻¹ g))``, which is f at ``t = 0`` and g at ``t = 1``. Both maps must be invertible.

        Raises ``ValueError`` if ``f⁻¹ g`` has no real logarithm, for example if the determinants have different signs."""
        return self @ (self.inverse() @ other).fractional_power(t)

    @staticmethod
    def mean(maps, weights=None, max_iterations: int = 200) -> "Outermorphism":
        """The map m with ``Σ w_i log(m⁻¹ f_i) = 0``, for invertible maps between the same two spaces.

        For rotations about one axis it has the mean angle, and for commuting stretches the geometric mean. If all maps are composed with
        a map on either side, so is the mean. For similitudes it is a similitude. Raises ``ValueError`` if the maps are too far apart for a
        mean, for example if their determinants have different signs."""
        from .means import mean

        return mean(maps, weights, max_iterations)

    # ------------------------------------------------------------------------------------------- linear equations

    @cached_property
    def _factors(self):
        b, r, c = _equilibrated(self._matrix)
        return sla.lu_factor(b, check_finite=False), r, c

    def solve(self, y) -> np.ndarray:
        """The vector x with ``f(x) = y``, for an invertible map.

        This is more accurate than :meth:`inverse` and keeps its factorization for the next vector."""
        return self.solve_many(U.as_vector(y, self._matrix.shape[0])[:, None])[:, 0]

    def solve_many(self, y) -> np.ndarray:
        """:meth:`solve` for the columns of a matrix."""
        b = U.as_matrix(y, self._matrix.shape[0])
        if not self.is_invertible:
            raise ValueError("The map is not invertible. Use solve_least_squares.")
        if self._inverse is not None:
            return self._inverse @ b
        factors, r, c = self._factors
        return np.ldexp(sla.lu_solve(factors, np.ldexp(b, -r[:, None]), check_finite=False), -c[:, None])

    def solve_least_squares(self, y) -> np.ndarray:
        """The shortest x for which ``f(x)`` is as near as possible to y. y is a vector or a matrix of column vectors.

        Lengths are those of the two metrics, as in :meth:`pseudoinverse`, so the output metric can hold the weights of measurements."""
        many = np.ndim(y) == 2
        b = U.as_matrix(y, self._matrix.shape[0]) if many else U.as_vector(y, self._matrix.shape[0])[:, None]
        x = self.solve_many(b) if self.is_invertible else self._metric_svd.solve(b)
        return x if many else x[:, 0]

    # -------------------------------------------------------------------------------------------- maps of objects

    def __call__(self, x):
        """The image of a vector, a matrix of column vectors, a subspace, a bivector, a multivector or a tangent."""
        if isinstance(x, (np.ndarray, list, tuple)):
            return self.map_vector(x) if np.ndim(x) == 1 else self.map_column_vectors(x)
        value = getattr(x, "value", x) if getattr(x, "is_tangent", False) else x
        if isinstance(value, np.ndarray):
            return self.map_vector(x)
        if hasattr(value, "basis_matrix"):
            return self.map_subspace(x)
        if hasattr(value, "coefficients_matrix"):
            return self.map_bivector(x)
        if hasattr(value, "terms"):
            return self.map_multivector(x)
        raise TypeError(f"An outermorphism cannot map an object of type {type(x).__name__}.")

    def _check_input(self, space) -> None:
        if not _same_metric(self._input, space):
            raise ValueError("The object must belong to the input space.")

    def map_vector(self, vector):
        """``A x``, also for a :class:`~nuga.calculus.spaces.VectorTangent`."""
        if getattr(vector, "is_tangent", False):
            self._check_input(vector.space)
            return type(vector)(self._output, self._matrix @ vector.value, vector.rates @ self._matrix.T)
        return self._matrix @ U.as_vector(vector, self._matrix.shape[1])

    def map_column_vectors(self, vectors) -> np.ndarray:
        """The images of the columns of a matrix."""
        return self._matrix @ U.as_matrix(vectors, self._matrix.shape[1])

    @cached_property
    def _floor(self) -> float:
        """Lengths up to this number are rounding errors of a map that loses a dimension."""
        return 0.0 if self.is_injective else self._input.tolerances.rank * float(np.linalg.norm(self._matrix))

    def map_subspace(self, subspace):
        """The image of a blade, with its weight and orientation, also for a :class:`~nuga.calculus.spaces.SubspaceTangent`."""
        value = subspace.value if getattr(subspace, "is_tangent", False) else subspace
        self._check_input(value.base_space)
        image = _blade_image(self._output, self._matrix, value.basis_matrix, value.weight, self._floor)
        if value is subspace:
            return image
        return subspace._from_frame(image, value.weight, self._matrix @ value.basis_matrix, self._matrix @ subspace.basis_rates,
                                    subspace.weight_rates)

    def map_bivector(self, bivector):
        """The bivector with the coefficients ``A C Aᵀ``, also for a :class:`~nuga.calculus.spaces.BivectorTangent`."""
        value = bivector.value if getattr(bivector, "is_tangent", False) else bivector
        self._check_input(value.base_space)
        a = self._matrix
        image = self._output.bivector_from_coefficients_matrix(_skew(a @ value.coefficients_matrix @ a.T))
        return image if value is bivector else type(bivector)(image, _skew(a @ bivector.rates @ a.T))

    def map_multivector(self, multivector):
        """The image of a multivector of ``GeometricAlgebra.from_space(input_space)`` in the algebra of the output space."""
        from ..algebra.algebra import GeometricAlgebra
        from ..algebra.convert import _check_metric

        _check_metric(multivector, self._input)
        algebra = GeometricAlgebra.from_space(self._output)
        images = algebra.vectors(self._matrix)
        blades = {0: algebra.scalar(1.0)}

        def image(blade: int):
            if blade not in blades:
                last = blade.bit_length() - 1
                blades[blade] = image(blade ^ (1 << last)).op(images[last])
            return blades[blade]

        out: dict[int, float] = {}
        for blade, value in multivector.terms.items():
            for k, w in image(blade).terms.items():
                out[k] = out.get(k, 0.0) + value * w
        return algebra.multivector(out)

    def map_hyperplane_normal(self, normal) -> np.ndarray:
        """The normal of the image of a hyperplane. See :meth:`inverse_adjoint`."""
        return self.inverse_adjoint().map_vector(normal)

    def map_dual_subspace(self, dual_blade):
        """The dual blade of the image of a subspace that is given by its dual blade (IPNS). See :meth:`inverse_adjoint`."""
        return self.inverse_adjoint().map_subspace(dual_blade)

    def pull_back(self, subspace):
        """The subspace of all x whose image lies in a given subspace of the output space.

        For a camera the result is the line of sight of an image point, or the plane of an image line. It contains the kernel of the map.
        As a blade it is linear in the given one, and for a square matrix it is ``det(A) f⁻¹(B)``. It is the zero blade if the image of
        the map and the subspace together do not span the output space. No metric is used.
        """
        if not _same_metric(self._output, subspace.base_space):
            raise ValueError("The object must belong to the output space.")
        image = self.transpose().map_subspace(subspace.hodge_dual())
        return self._input.scalar_zero() if image.is_zero() else image.hodge_undual()

    # ------------------------------------------------------------------------------------------------ operations

    def compose(self, first: "Outermorphism") -> "Outermorphism":
        """The map "first ``first``, then this one"."""
        if not _same_metric(self._input, first._output):
            raise ValueError("The output space of the first map must be the input space of the second one.")
        inverse = None if self._inverse is None or first._inverse is None else first._inverse @ self._inverse
        return _create(first._input, self._output, self._matrix @ first._matrix, inverse)

    def __matmul__(self, other):
        return self.compose(other) if isinstance(other, Outermorphism) else NotImplemented

    def inverse(self) -> "Outermorphism":
        """The inverse map. Raises ``ValueError`` if there is none."""
        if not self.is_invertible:
            raise ValueError("The map is not invertible.")
        inverse = self._inverse
        if inverse is None:
            b, r, c = _equilibrated(self._matrix)
            inverse = np.ldexp(np.linalg.inv(b), -c[:, None] - r)
        return _create(self._output, self._input, inverse, self._matrix)

    def transpose(self) -> "Outermorphism":
        """The map with the matrix ``Aᵀ``. It uses no metric. See :meth:`adjoint` for the map that depends on the metrics."""
        return _create(self._output, self._input, self._matrix.T, None if self._inverse is None else self._inverse.T)

    def adjoint(self) -> "Outermorphism":
        """The map ``f̄`` with ``f(X)·Y = X·f̄(Y)`` for all blades. Its matrix is ``M_in⁻¹ Aᵀ M_out``.

        Raises ``ValueError`` if the metric of the input space is degenerate, as in PGA. :meth:`transpose` exists in every metric."""
        inverse = None
        if self._inverse is not None and not self._output.is_degenerate:
            inverse = self._adjoint_matrix(self._output, self._input, self._inverse)
        return _create(self._output, self._input, self._adjoint_matrix(self._input, self._output, self._matrix), inverse)

    @staticmethod
    def _adjoint_matrix(input_space, output_space, matrix: np.ndarray) -> np.ndarray:
        if input_space.is_degenerate:
            raise ValueError("A map from a space with a degenerate metric has no adjoint. Use transpose, or inverse_transpose for "
                             "the hyperplanes of PGA.")
        return np.asarray(input_space.metric_matrix_inverse) @ output_space.get_metric_weighted_column_vectors(matrix).T

    def inverse_transpose(self) -> "Outermorphism":
        """The map with the matrix ``A⁻ᵀ``, which maps the coefficients p of a hyperplane ``pᵀ x = 0``.

        The vectors of PGA are such coefficients, so this is the map of planes, lines and points in PGA if A maps homogeneous points."""
        return self.inverse().transpose()

    def inverse_adjoint(self) -> "Outermorphism":
        """The map ``f̄⁻¹``. If n is a normal of a hyperplane, then ``f̄⁻¹(n)`` is one of the image of the hyperplane, and dual (IPNS)
        blades map in the same way. The metric of the output space must not be degenerate. For an isometry this is f itself."""
        return self.inverse().adjoint()

    def compound_matrix(self, grade: int) -> np.ndarray:
        """The matrix of the map on k-vectors. The basis blades are in the order of ascending bit masks."""
        m, n = self._matrix.shape
        if grade < 0:
            raise ValueError("The grade must not be negative.")
        if math.comb(m, grade) * math.comb(n, grade) > _MAX_COMPOUND_ENTRIES:
            raise ValueError("The compound matrix is too large.")

        def ordered(size: int, k: int):
            return sorted(combinations(range(size), k), key=lambda c: c[::-1])

        # The minors of the columns J come from those of J without its last column, by expansion along this column.
        minors = {(): np.ones(1)}
        for k in range(1, grade + 1):
            rows = ordered(m, k)
            if not rows:
                return np.zeros((0, math.comb(n, grade)))
            position = {c: i for i, c in enumerate(ordered(m, k - 1))}
            removed = np.array([[position[c[:p] + c[p + 1:]] for p in range(k)] for c in rows])
            signs = np.array([-1.0 if (k - 1 - p) % 2 else 1.0 for p in range(k)])
            index = np.array(rows)
            minors = {c: np.sum(signs * self._matrix[index, c[-1]] * minors[c[:-1]][removed], axis=1) for c in combinations(range(n), k)}
        columns = [minors[c] for c in ordered(n, grade)]
        return np.column_stack(columns) if columns else np.zeros((math.comb(m, grade), 0))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({type(self._input).__name__}({self._matrix.shape[1]}) -> " \
               f"{type(self._output).__name__}({self._matrix.shape[0]}))"


class OperatorOutermorphism[TSpace](Outermorphism[TSpace, TSpace]):
    """The outermorphism of a linear operator, which maps a space to itself."""

    def __init__(self, space: TSpace, matrix, inverse=None) -> None:
        super().__init__(space, space, matrix, inverse)

    @property
    def space(self) -> TSpace:
        return self._input

    @staticmethod
    def from_multivector_outermorphism(outermorphism, space) -> "OperatorOutermorphism":
        """From a :class:`nuga.algebra.Outermorphism` whose algebra has the metric of the space."""
        n = space.dimensions
        if not np.array_equal(outermorphism.algebra.metric_matrix(n), np.asarray(space.metric_matrix)):
            raise ValueError("The algebra and the space have different metrics.")
        return OperatorOutermorphism(space, outermorphism.to_matrix(n))

    def to_multivector_outermorphism(self):
        """The same map as a :class:`nuga.algebra.Outermorphism` in ``GeometricAlgebra.from_space(space)``."""
        from ..algebra import GeometricAlgebra
        from ..algebra import Outermorphism as MultivectorOutermorphism

        return MultivectorOutermorphism(GeometricAlgebra.from_space(self._input), self._matrix)

    def power(self, exponent: int) -> "OperatorOutermorphism":
        """The map applied ``exponent`` times. A negative exponent needs an inverse."""
        base = self.inverse() if exponent < 0 else self
        k = abs(exponent)
        return OperatorOutermorphism(self._input, np.linalg.matrix_power(base._matrix, k),
                                     None if base._inverse is None else np.linalg.matrix_power(base._inverse, k))

    def get_invariant_eigenspaces(self) -> dict:
        """The subspaces that the map keeps, by eigenvalue. A complex pair has one real subspace."""
        return self._input.get_invariant_eigenspaces(self._matrix)

    def is_projection(self) -> bool:
        """True if ``f(f(x)) = f(x)``."""
        a, size = self._matrix, float(np.linalg.norm(self._matrix))
        return self._is_near(a @ a - a, max(size, size * size))

    def is_involution(self) -> bool:
        """True if ``f(f(x)) = x``, as for every reflection."""
        a = self._matrix
        return self._is_near(a @ a - np.eye(a.shape[0]), max(1.0, float(np.linalg.norm(a)) ** 2))

    def is_orthogonal_projection(self) -> bool:
        """True for a projection along the directions that are orthogonal to its image."""
        return self.is_projection() and self.is_self_adjoint()

    def _weighted(self) -> np.ndarray:
        return np.asarray(self._input.get_metric_weighted_column_vectors(self._matrix))

    def is_self_adjoint(self) -> bool:
        """True if ``f(x)·y = x·f(y)``. This also has a meaning in a degenerate metric."""
        g = self._weighted()
        return self._is_near(g - g.T, self._input.metric_entry_scale * float(np.linalg.norm(self._matrix)))

    def is_skew_adjoint(self) -> bool:
        """True if ``f(x)·y = -x·f(y)``, so that the map is ``x -> B·x`` for a bivector B."""
        g = self._weighted()
        return self._is_near(g + g.T, self._input.metric_entry_scale * float(np.linalg.norm(self._matrix)))

    def is_normal(self) -> bool:
        """True if the map commutes with its adjoint. The metric must not be degenerate."""
        a, b = self._matrix, self.adjoint().matrix
        return self._is_near(a @ b - b @ a, float(np.linalg.norm(a) * np.linalg.norm(b)))

    def _operator_tests(self) -> list:
        k = OutermorphismKind
        tests = [(k.PROJECTION, self.is_projection), (k.ORTHOGONAL_PROJECTION, self.is_orthogonal_projection),
                 (k.INVOLUTION, self.is_involution), (k.SELF_ADJOINT, self.is_self_adjoint), (k.SKEW_ADJOINT, self.is_skew_adjoint)]
        return tests if self._input.is_degenerate else tests + [(k.NORMAL, self.is_normal)]

    def get_order(self, max_order: int = 120) -> int | None:
        """The smallest ``k > 0`` with ``fᵏ = 1``, or None if there is none up to ``max_order``."""
        a = self._matrix
        # All powers of a map of finite order are bounded, so an eigenvalue with another size settles it.
        if np.any(np.abs(np.abs(np.linalg.eigvals(a)) - 1.0) > 1e-3):
            return None
        identity, power, size = np.eye(a.shape[0]), a, float(np.linalg.norm(a))
        largest = size
        for k in range(1, max_order + 1):
            if self._is_near(power - identity, max(1.0, largest * size)):
                return k
            power = power @ a
            largest = max(largest, float(np.linalg.norm(power)))
        return None

    def is_finite_order(self, max_order: int = 120) -> bool:
        """True if the map returns to the identity after at most ``max_order`` steps. See :meth:`get_order`."""
        return self.get_order(max_order) is not None

    def conjugate_by(self, change: "Outermorphism") -> "OperatorOutermorphism":
        """The same map for another observer, ``g ∘ f ∘ g⁻¹`` for an invertible map g from this space to the one of the observer."""
        return change @ self @ change.inverse()

    def boost_and_rotation(self, observer) -> "BoostAndRotation":
        """The parts ``f = boost ∘ rotation`` for an observer in a Lorentzian space, as a :class:`BoostAndRotation`.

        ``observer`` is the vector of the time axis. The rotation keeps this vector, and the boost turns it into its image. f must be an
        isometry that does not reverse the time direction."""
        from .decompositions import boost_and_rotation

        return boost_and_rotation(self, observer)

    def volume_preserving_part(self) -> "OperatorOutermorphism":
        """The map ``f / |det f|^(1/n)``, whose determinant is 1 or −1. In mechanics it is the isochoric part of a deformation."""
        sign, size = self.sign_and_log_determinant()
        if sign == 0.0:
            raise ValueError("The map is singular, so it has no volume-preserving part.")
        factor = math.exp(-size / self._matrix.shape[0])
        return OperatorOutermorphism(self._input, factor * self._matrix, None if self._inverse is None else self._inverse / factor)

    # ------------------------------------------------------------------------------------------------ invariants

    def trace(self) -> float:
        """The sum of the eigenvalues."""
        return float(np.trace(self._matrix))

    def characteristic_coefficients(self) -> np.ndarray:
        """The traces of the map on the k-vectors for ``k = 0, …, n``, which do not depend on the coordinates.

        The first ones are 1 and the trace, and the last one is the determinant. They are the coefficients in
        ``det(1 + t f) = Σ c_k tᵏ``."""
        c = np.zeros(self._matrix.shape[0] + 1, dtype=complex)
        c[0] = 1.0
        # The sums stay accurate if the eigenvalues come by size, because the largest products then come last.
        values = np.linalg.eigvals(self._matrix)
        for value in values[np.argsort(np.abs(values), kind="stable")]:
            c[1:] = c[1:] + value * c[:-1]
        c[-1] = self.determinant()
        return c.real

    def symmetric_part(self) -> "OperatorOutermorphism":
        """The self-adjoint part ``(f + f̄)/2``. The metric must not be degenerate."""
        return OperatorOutermorphism(self._input, 0.5 * (self._matrix + self.adjoint().matrix))

    def skew_part(self) -> "OperatorOutermorphism":
        """The part ``(f - f̄)/2``, which is ``x -> B·x`` for the bivector B of :meth:`skew_bivector`."""
        return OperatorOutermorphism(self._input, 0.5 * (self._matrix - self.adjoint().matrix))

    def skew_bivector(self):
        """The bivector B with ``f(x) = S(x) + B·x`` for the self-adjoint part S."""
        return self._input.bivector_from_isometry_generator_matrix(self.skew_part().matrix)

    # -------------------------------------------------------------------------------------- logarithm and powers

    def log(self) -> "OuterDerivation":
        """The principal logarithm: the derivation D with ``exp(D) = f``.

        Raises ``ValueError`` if a real eigenvalue is negative or 0, because there is no principal logarithm then. A rotation by 180°
        is an exception, because the logarithm of a similitude covers it."""
        from .derivation import OuterDerivation, principal_logarithm

        return OuterDerivation(self._input, principal_logarithm(self))

    def fractional_power(self, exponent: float) -> "OperatorOutermorphism":
        """The map ``exp(p log f)``. The square root is the one for ``p = 1/2``. See :meth:`power` for integers."""
        return self.log().exp(exponent)


__all__ = ["OperatorOutermorphism", "Outermorphism", "OutermorphismKind"]
