"""The kinds of states that a filter can estimate.

A state space gives coordinates to the small changes of a state. The covariance of a :class:`Gaussian` belongs to these
coordinates:

- :class:`VectorStates`: the change is added.
- :class:`VersorStates`: the change is the exponential of a bivector, on the body side ``X exp(δ)`` or the world side
  ``exp(δ) X``. :class:`MotorStates` are the versors of PGA and CGA that move points.
- :class:`SubspaceStates`: the change is a geodesic, with a tangent bivector as direction.
- :class:`SubspaceMotionStates`: a subspace together with its velocity.
- :class:`ProductStates`: several states together.
"""

from __future__ import annotations

import enum
import math
from abc import ABC, abstractmethod
from typing import NamedTuple, Sequence

import numpy as np
import scipy.linalg as sla

from ..calculus.scalar_jet import ScalarJet
from ..calculus.spaces.geodesics import _Coordinates, geodesic_exponential, geodesic_logarithm, parallel_transport
from ..calculus.spaces.matrix_functions import transpose
from ..calculus.spaces.tangents import BivectorTangent, SimilitudeTangent, SubspaceTangent, VectorTangent
from ..estimation.transformations import TransformationGroup, _Fields
from ..geometry._rates import _CallSize, cga_similitude, cga_velocity_field, pga_similitude, pga_velocity_field
from ..geometry.motions import RigidVelocity, VelocityField
from ..geometry.pga import PGaGeometricSpace
from ..spaces.euclidean import EuclideanQuadraticSpace


class ErrorSide(enum.Enum):
    """The side on which the error of a versor acts."""

    BODY = "body"  # X = X̂ exp(δ)
    WORLD = "world"  # X = exp(δ) X̂


class StateSpace(ABC):
    """States with coordinates for their small changes."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """The number of coordinates of a change."""

    @abstractmethod
    def move(self, x, change: np.ndarray):
        """The state after a change."""

    @abstractmethod
    def difference(self, x, y) -> np.ndarray:
        """The change from x to y. Raises ``ValueError`` if it is not unique."""

    @abstractmethod
    def with_rates(self, x, rates: np.ndarray):
        """The state with its rates. Each column of ``rates`` has the coordinates of one direction."""

    @abstractmethod
    def read_rates(self, x) -> tuple[object, np.ndarray]:
        """The state and the coordinates of its rates, the inverse of :meth:`with_rates`."""

    @abstractmethod
    def move_derivative(self, x, change: np.ndarray) -> np.ndarray:
        """The matrix J with ``move(x, change + ε) = move(move(x, change), J ε)`` to first order."""

    def move_derivative_at(self, x, change: np.ndarray, end) -> np.ndarray:
        """:meth:`move_derivative` with the coordinates of the result at ``end``, another object for ``move(x, change)``. The
        coordinates of a subspace belong to the blade object."""
        return self.move_derivative(x, change)

    @abstractmethod
    def start_derivative(self, x, change: np.ndarray) -> np.ndarray:
        """The derivative of ``difference(x, y)`` when x moves and y stays, at ``y = move(x, change)``."""

    def check(self, x):
        """The state in the form that the other methods expect."""
        return x


# ------------------------------------------------------------------------------------------------------------- vectors


class VectorStates(StateSpace):
    """Vectors, whose changes are added."""

    def __init__(self, dimension: int) -> None:
        self._dimension = int(dimension)
        self.space = EuclideanQuadraticSpace.euclidean(self._dimension) if dimension else None

    @property
    def dimension(self) -> int:
        return self._dimension

    def check(self, x):
        x = np.array(x, dtype=np.float64).reshape(-1)
        if x.size != self._dimension:
            raise ValueError(f"expected {self._dimension} numbers")
        return x

    def move(self, x, change):
        return x + change

    def difference(self, x, y):
        return np.asarray(y, dtype=np.float64).reshape(-1) - x

    def with_rates(self, x, rates):
        return VectorTangent(self.space, x, rates.T)

    def read_rates(self, x):
        return read_numbers(x)

    def move_derivative(self, x, change):
        return np.eye(self._dimension)

    def start_derivative(self, x, change):
        return -np.eye(self._dimension)


class NumbersWithRates(NamedTuple):
    """The numbers of a function and their derivative matrix."""

    value: np.ndarray
    rates: np.ndarray


def read_numbers(x) -> tuple[np.ndarray, np.ndarray | None]:
    """The values and the derivative matrix of the numbers and vectors that a function returned."""
    if isinstance(x, NumbersWithRates):
        return tuple(x)
    values, rates = [], []
    for part in x if isinstance(x, (list, tuple)) else [x]:
        if isinstance(part, ScalarJet):
            values.append([part.value])
            rates.append(np.array(part.coefficients[1:])[None, :])
        elif isinstance(part, VectorTangent):
            values.append(part.value)
            rates.append(part.rates.T)
        else:
            part = np.asarray(part, dtype=np.float64).reshape(-1)
            values.append(part)
            rates.append(part.size)
    p = next((r.shape[1] for r in rates if not isinstance(r, int)), None)
    if p is None:
        return np.concatenate(values), None
    return np.concatenate(values), np.concatenate([np.zeros((r, p)) if isinstance(r, int) else r for r in rates])


# ------------------------------------------------------------------------------------------------------------- versors


class _Recent:
    """A function of versors that keeps its last results. An update asks many times for the matrix of the same versor."""

    def __init__(self, function) -> None:
        self._function = function
        self._pairs: list[tuple[object, object]] = []

    def __call__(self, x):
        for key, value in self._pairs:
            if key is x:
                return value
        value = self._function(x)
        self._pairs = [(x, value), *self._pairs[:5]]
        return value


def _phi(a: np.ndarray) -> np.ndarray:
    """``(exp(A) - 1) / A``."""
    n = a.shape[0]
    block = np.zeros((2 * n, 2 * n))
    block[:n, :n], block[:n, n:] = a, np.eye(n)
    return sla.expm(block)[:n, n:]


class VersorStates(StateSpace):
    """The versors that are products of exponentials of some bivectors.

    ``generators`` is a list of bivectors. Their commutators must be combinations of them. Without a list, all bivectors
    of the space are generators.
    """

    def __init__(self, space, generators: Sequence | None = None, side: ErrorSide | str = ErrorSide.BODY) -> None:
        self.space = space
        n = space.dimensions
        if generators is None:
            c = np.zeros((n * (n - 1) // 2, n, n))
            for row, (i, j) in enumerate((i, j) for i in range(n) for j in range(i + 1, n)):
                c[row, i, j], c[row, j, i] = 1.0, -1.0
        else:
            c = np.array([getattr(g, "coefficients_matrix", g) for g in generators], dtype=np.float64).reshape(-1, n, n)
        self._c = c
        p = c.shape[0]
        self._metric = m = np.asarray(space.get_metric_matrix(), dtype=np.float64)
        # The product of two null vectors moves no vector. It can appear in a commutator, so the maps are compared.
        self._maps = (c @ m).reshape(p, -1)
        self._pinv = np.linalg.pinv(self._maps)
        if np.linalg.matrix_rank(self._maps) < p:
            raise ValueError("the generators must be independent")
        product = np.einsum("iab,bc,jcd->ijad", c, m, c)
        bracket = product - np.swapaxes(product, 0, 1)
        self._structure = np.zeros((p, p, p))  # [Gᵢ, Gⱼ] = Σ f[i, k, j] Gₖ
        for i in range(p):
            self._structure[i] = self._read(bracket[i])
        self.side = ErrorSide(side)
        self._matrices = _Recent(lambda x: np.asarray(x.get_isometry_matrix()))

    @property
    def dimension(self) -> int:
        return self._c.shape[0]

    def check(self, x):
        """The versor. A product of many versors becomes a product of a few reflections again, so that a filter does not become slower
        with each step."""
        n = self.space.dimensions
        return x if x.count <= 6 * n else self.space.similitude_from_isometry_matrix(self._matrices(x), 1.0)

    def with_side(self, side: ErrorSide | str) -> "VersorStates":
        """The same versors with the error on the given side."""
        import copy

        result = copy.copy(self)
        result.side = ErrorSide(side)
        return result

    def _read(self, w: np.ndarray, rounding: float = 0.0) -> np.ndarray:
        """The coordinates of a stack of bivectors, as columns."""
        flat = (w @ self._metric).reshape(w.shape[0], -1)
        x = flat @ self._pinv
        if np.max(np.abs(x @ self._maps - flat), initial=0.0) > 1e-8 * np.max(np.abs(flat), initial=0.0) + rounding:
            raise ValueError("the bivector is not a combination of the generators")
        return x.T

    def bivector(self, coordinates):
        """``Σ δₖ Gₖ``."""
        return self.space.bivector(self._combine(np.asarray(coordinates, dtype=np.float64)[:, None])[0])

    def _combine(self, coordinates: np.ndarray) -> np.ndarray:
        """The coefficient matrices of the bivectors with these coordinates, the columns of a matrix."""
        return np.tensordot(coordinates.T, self._c, 1)

    def coordinates(self, bivector) -> np.ndarray:
        """The numbers δ with ``Σ δₖ Gₖ`` equal to the bivector."""
        return self._read(bivector.coefficients_matrix[None])[:, 0]

    def exp(self, coordinates):
        return self.space.similitude_from_bivector(self.bivector(coordinates), 1.0)

    def log(self, versor) -> np.ndarray:
        return self._log(versor, 1.0)

    def _log(self, versor, size: float) -> np.ndarray:
        return self._read(versor.get_logarithm_bivector().coefficients_matrix[None], 1e-12 * size)[:, 0]

    def adjoint(self, versor) -> np.ndarray:
        """The matrix of ``B ↦ X B X⁻¹`` on the coordinates."""
        r = self._matrices(versor)
        return self._read(r @ self._c @ r.T)

    def commutator_matrix(self, coordinates) -> np.ndarray:
        """The matrix of ``B ↦ [δ, B]`` on the coordinates."""
        return np.tensordot(np.asarray(coordinates, dtype=np.float64), self._structure, 1)

    @property
    def _is_body(self) -> bool:
        return self.side is ErrorSide.BODY

    def move(self, x, change):
        step = self.exp(change)
        return x.compose(step) if self._is_body else step.compose(x)

    def difference(self, x, y):
        back = x.get_inverse()
        # The rounding error of the product belongs to the size of its factors.
        size = float(np.max(np.abs(self._matrices(x)))) * float(np.max(np.abs(self._matrices(y))))
        return self._log(back.compose(y) if self._is_body else y.compose(back), size)

    def with_rates(self, x, rates):
        if self._is_body:
            rates = self.adjoint(x) @ rates
        return SimilitudeTangent(x, np.zeros(rates.shape[1]), self._combine(rates))

    def read_rates(self, x):
        if not isinstance(x, SimilitudeTangent):
            return x, None
        if np.any(x.scale_rates):
            raise ValueError("the scaling factor of the versor changes")
        rates = self._read(x.bivector_rates)
        return x.value, self.adjoint(x.value.get_inverse()) @ rates if self._is_body else rates

    def move_derivative(self, x, change):
        a = self.commutator_matrix(change)
        return _phi(-a if self._is_body else a)

    def start_derivative(self, x, change):
        a = self.commutator_matrix(change)
        return -np.linalg.inv(_phi(a if self._is_body else -a))


class MotorStates(VersorStates):
    """The transformations of a group as versors of PGA or CGA.

    ``geometry`` is a ``PGaGeometricSpace`` for translations, rotations and rigid motions, or a conformal space, which has
    similarities too. The coordinates of a change are a velocity: first the vector a, then the entries (j, i) of Ω for the
    pairs i < j in the order (0,1), (0,2), …, (1,2), …, and then λ for similarities. A point y moves with ``a + Ω y + λ y``.
    """

    def __init__(self, geometry, group: TransformationGroup | str = TransformationGroup.RIGID,
                 side: ErrorSide | str = ErrorSide.BODY) -> None:
        self.geometry = geometry
        self.group = TransformationGroup(group)
        self._is_pga = isinstance(geometry, PGaGeometricSpace)
        if self.group is TransformationGroup.CONFORMAL:
            raise ValueError("a filter needs translations, rotations, rigid motions or similarities")
        if self._is_pga and self.group is TransformationGroup.SIMILARITY:
            raise ValueError("PGA versors are Euclidean motions. Use a conformal space for this group.")
        self.n = n = geometry.euclidean_space_base.dimensions
        fields = _Fields.of_group(self.group, n)
        self._fields = VelocityField(*fields)
        call = _CallSize(geometry, len(fields.scale), n)
        one = geometry.translation(np.zeros(n))
        space = geometry.galilean_space_base if self._is_pga else geometry.minkowski_space_base
        super().__init__(space, list((pga_similitude if self._is_pga else cga_similitude)(call, one, self._fields).bivector_rates),
                         side)
        self._motions = _Recent(self._decode)

    def change_of(self, linear=None, angular=None, scale: float = 0.0) -> np.ndarray:
        """The coordinates of a velocity. ``angular`` is a skew-symmetric matrix, or the vector ω in three dimensions."""
        n = self.n
        a = np.zeros(n) if linear is None else np.asarray(linear, dtype=np.float64).reshape(-1)
        w = np.zeros((n, n)) if angular is None else np.asarray(angular, dtype=np.float64)
        if w.ndim == 1:
            w = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
        f = self._fields
        d = f.linear @ a + 0.5 * np.tensordot(f.angular, w, 2) + f.scale * scale
        if not (np.allclose(d @ f.linear, a) and np.allclose(np.tensordot(d, f.angular, 1), w) and np.isclose(d @ f.scale, scale)):
            raise ValueError("the group does not have this velocity")
        return d

    def covariance_of(self, linear=0.0, angular=0.0, scale: float = 0.0):
        """Independent errors with one standard deviation for each part: lengths, angles in radians, relative lengths."""
        from .covariance import Covariance

        f = self._fields
        return Covariance.from_deviations(np.any(f.linear, axis=1) * linear + np.any(f.angular, axis=(1, 2)) * angular
                                          + (f.scale != 0.0) * scale)

    def velocity_of(self, change) -> RigidVelocity:
        """The velocity with these coordinates."""
        d, f = np.asarray(change, dtype=np.float64), self._fields
        return RigidVelocity(d @ f.linear, np.tensordot(d, f.angular, 1), float(d @ f.scale))

    def decode(self, versor) -> tuple[np.ndarray, np.ndarray, float]:
        """The parts of ``x ↦ s R x + t`` as (R, t, s)."""
        return self._motions(versor)

    def _decode(self, versor) -> tuple[np.ndarray, np.ndarray, float]:
        r, t, s = self.geometry.decode_motion(versor)
        return np.asarray(r), np.asarray(t), float(s)

    def encode(self, rotation, translation, scale: float = 1.0):
        """The versor of ``x ↦ s R x + t``."""
        g = self.geometry
        x = g.translation(np.asarray(translation, dtype=np.float64)).compose(g.euclidean_rotation(np.asarray(rotation)))
        return x if scale == 1.0 else x.compose(g.scaling(scale))

    def field_of(self, tangent: SimilitudeTangent) -> VelocityField:
        """The velocity fields of the moved points, one for each direction."""
        return (pga_velocity_field if self._is_pga else cga_velocity_field)(self.geometry, tangent)


# ----------------------------------------------------------------------------------------------------------- subspaces


class SubspaceStates(StateSpace):
    """Subspaces of one dimension in a space with a positive definite metric.

    A change is a tangent bivector. Its coordinates are the angles from each vector of an orthonormal basis of the subspace
    to each vector of an orthonormal basis of the complement. The bases belong to the blade object, so two covariances can
    be compared only for the same blade.
    """

    def __init__(self, space, subspace_dimension: int) -> None:
        self.space = space
        self.k = int(subspace_dimension)
        self.n = space.dimensions
        if not 0 < self.k < self.n:
            raise ValueError("the subspace must have a dimension between 0 and the dimension of the space")
        self._frame = _Coordinates(space)

    @property
    def dimension(self) -> int:
        return self.k * (self.n - self.k)

    def check(self, x):
        if x.subspace_dimensions != self.k or x.is_zero():
            raise ValueError(f"expected a subspace of dimension {self.k}")
        return x

    def _bases(self, x) -> tuple[np.ndarray, np.ndarray]:
        q = self._frame.image(x, np.zeros((0,) + x.basis_matrix.shape))[0]
        return q, np.linalg.qr(q, mode="complete")[0][:, self.k:]

    def generators(self, x, rates: np.ndarray) -> np.ndarray:
        """The matrices of the tangent bivectors whose coordinates are the columns of ``rates``."""
        q, across = self._bases(x)
        half = across @ rates.T.reshape(-1, self.n - self.k, self.k) @ q.T
        return half - transpose(half)

    def read_generators(self, x, w: np.ndarray) -> np.ndarray:
        q, across = self._bases(x)
        return (across.T @ w @ q).reshape(w.shape[0], -1).T

    def bivector(self, x, change):
        """The tangent bivector with these coordinates."""
        return self._frame.bivector(self.generators(x, np.asarray(change, dtype=np.float64)[:, None])[0], None)

    def coordinates(self, x, bivector) -> np.ndarray:
        """The coordinates of the tangent part of a bivector."""
        return self.read_generators(x, self._frame.generator(bivector, 0)[0][None])[:, 0]

    def move(self, x, change):
        return geodesic_exponential(x, self.bivector(x, change))

    def difference(self, x, y):
        return self.coordinates(x, geodesic_logarithm(x, y))

    def with_rates(self, x, rates):
        n = self.generators(x, rates) @ self._bases(x)[0]
        if self._frame.factor is not None:
            # The basis is F⁻¹ q r with the triangular matrix r of the change of basis.
            q = x.basis_matrix
            n = self._frame.inverse @ n @ (self._bases(x)[0].T @ self._frame.factor @ q)
            n = n - q @ (q.T @ n)
        return SubspaceTangent(x, np.zeros(rates.shape[1]), n)

    def read_rates(self, x):
        if not isinstance(x, SubspaceTangent):
            return x, None
        q, n, _ = self._frame.image(x.value, x.basis_rates)
        return x.value, (self._bases(x.value)[1].T @ n).reshape(n.shape[0], -1).T

    def _directed(self, x, change, rates):
        return BivectorTangent(self.bivector(x, change), np.stack(
            [self._frame.bivector(w, None).coefficients_matrix for w in self.generators(x, rates)]))

    def move_derivative(self, x, change):
        return self.read_rates(geodesic_exponential(x, self._directed(x, change, np.eye(self.dimension))))[1]

    def aligned(self, x, reference):
        """The blade, or the blade with rates, with the orientation of a reference blade."""
        (q, _, sign), (q2, _, sign2) = (self._frame.basis(b, 0) for b in (reference, getattr(x, "value", x)))
        return x if np.linalg.det(q.T @ q2) * sign * sign2 >= 0.0 else -x

    def frame_change(self, x, y) -> np.ndarray:
        """The matrix that takes the coordinates at a blade x to those at another blade y of the same subspace."""
        (q, across), (q2, across2) = self._bases(x), self._bases(y)
        return np.kron(across2.T @ across, q2.T @ q)

    def move_derivative_at(self, x, change, end):
        return self.frame_change(self.move(x, change), end) @ self.move_derivative(x, change)

    def start_derivative(self, x, change):
        one = np.eye(self.dimension)
        w, dw = self._frame.generator(geodesic_logarithm(self.with_rates(x, one), self.move(x, change)), self.dimension)
        # The bases turn with the subspace, so only the rest of the change counts.
        turn = self.generators(x, one)
        return self.read_generators(x, dw - (turn @ w - w @ turn))


class SubspaceMotionStates(StateSpace):
    """A subspace and the velocity with which it turns, as a pair of a blade and a tangent bivector.

    Both parts of a change have the coordinates of :class:`SubspaceStates`. The velocity follows the subspace by parallel
    transport.
    """

    def __init__(self, space, subspace_dimension: int) -> None:
        self.subspaces = SubspaceStates(space, subspace_dimension)

    @property
    def dimension(self) -> int:
        return 2 * self.subspaces.dimension

    def check(self, x):
        blade, velocity = x
        s = self.subspaces
        return s.check(blade), s.bivector(blade, s.coordinates(blade, velocity))

    def _split(self, change):
        return np.split(np.asarray(change, dtype=np.float64), 2)

    def move(self, x, change):
        s, (blade, velocity), (d, u) = self.subspaces, x, self._split(change)
        way = s.bivector(blade, d)
        end = geodesic_exponential(blade, way)
        turned = parallel_transport(blade, way, velocity + s.bivector(blade, u))
        return end, s.bivector(end, s.coordinates(end, turned))

    def difference(self, x, y):
        s, (blade, velocity), (blade2, velocity2) = self.subspaces, x, y
        back = parallel_transport(blade2, geodesic_logarithm(blade2, blade), velocity2)
        return np.concatenate([s.difference(blade, blade2), s.coordinates(blade, back) - s.coordinates(blade, velocity)])

    def with_rates(self, x, rates):
        s, (blade, velocity) = self.subspaces, x
        d, u = np.split(rates, 2)
        w = s._frame.generator(velocity, 0)[0]
        turn = s.generators(blade, d)
        dw = s.generators(blade, u) + turn @ w - w @ turn
        return s.with_rates(blade, d), s._frame.bivector(w, dw)

    def read_rates(self, x):
        s, (blade, velocity) = self.subspaces, x
        if not isinstance(blade, SubspaceTangent) and not isinstance(velocity, BivectorTangent):
            return (blade, velocity), None
        p = next(t.count for t in (blade, velocity) if isinstance(t, (SubspaceTangent, BivectorTangent)))
        value, d = s.read_rates(blade)
        d = np.zeros((s.dimension, p)) if d is None else d
        w, dw = s._frame.generator(velocity, p)
        turn = s.generators(value, d)
        u = s.read_generators(value, dw - (turn @ w - w @ turn))
        return (value, getattr(velocity, "value", velocity)), np.vstack([d, u])

    def _move_with_rates(self, x, change, rates_x, rates_change):
        s, (d, u) = self.subspaces, self._split(change)
        blade, velocity = x if rates_x is None else self.with_rates(x, rates_x)
        value = x[0]
        k = s.dimension
        way = s._directed(value, d, rates_change[:k])
        more = s._directed(value, u, rates_change[k:])
        return geodesic_exponential(blade, way), parallel_transport(blade, way, more + velocity)

    def move_derivative(self, x, change):
        return self.read_rates(self._move_with_rates(x, change, None, np.eye(self.dimension)))[1]

    def move_derivative_at(self, x, change, end):
        s = self.subspaces
        return np.kron(np.eye(2), s.frame_change(s.move(x[0], self._split(change)[0]), end[0])) @ self.move_derivative(x, change)

    def start_derivative(self, x, change):
        s, (blade, velocity), k = self.subspaces, x, self.subspaces.dimension
        end, velocity2 = self.move(x, change)
        one = np.eye(k)
        moving = s.with_rates(blade, one)
        log = geodesic_logarithm(end, moving)
        back = parallel_transport(end, log, velocity2)
        w, dw = s._frame.generator(back, k)
        turn = s.generators(blade, one)
        result = np.zeros((2 * k, 2 * k))
        result[:k, :k] = s.start_derivative(blade, self._split(change)[0])
        result[k:, :k] = s.read_generators(blade, dw - (turn @ w - w @ turn))
        result[k:, k:] = -one
        return result


# ------------------------------------------------------------------------------------------------------------ products


class ProductStates(StateSpace):
    """Several states together, as a tuple."""

    def __init__(self, *parts: StateSpace) -> None:
        self.parts = tuple(parts)
        ends = np.cumsum([0] + [p.dimension for p in parts])
        self.slices = tuple(slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:]))

    @property
    def dimension(self) -> int:
        return self.slices[-1].stop if self.slices else 0

    def _each(self):
        return zip(self.parts, self.slices)

    def check(self, x):
        if len(x) != len(self.parts):
            raise ValueError(f"expected {len(self.parts)} states")
        return tuple(p.check(y) for p, y in zip(self.parts, x))

    def move(self, x, change):
        return tuple(p.move(y, change[s]) for (p, s), y in zip(self._each(), x))

    def difference(self, x, y):
        return np.concatenate([p.difference(a, b) for p, a, b in zip(self.parts, x, y)])

    def with_rates(self, x, rates):
        return tuple(p.with_rates(y, rates[s]) for (p, s), y in zip(self._each(), x))

    def read_rates(self, x):
        pairs = [p.read_rates(y) for p, y in zip(self.parts, x)]
        count = next((r.shape[1] for _, r in pairs if r is not None), None)
        values = tuple(v for v, _ in pairs)
        if count is None:
            return values, None
        return values, np.vstack([np.zeros((p.dimension, count)) if r is None else r for p, (_, r) in zip(self.parts, pairs)])

    def move_derivative(self, x, change):
        return sla.block_diag(*[p.move_derivative(y, change[s]) for (p, s), y in zip(self._each(), x)])

    def move_derivative_at(self, x, change, end):
        return sla.block_diag(*[p.move_derivative_at(y, change[s], z) for (p, s), y, z in zip(self._each(), x, end)])

    def start_derivative(self, x, change):
        return sla.block_diag(*[p.start_derivative(y, change[s]) for (p, s), y in zip(self._each(), x)])


__all__ = ["ErrorSide", "MotorStates", "ProductStates", "StateSpace", "SubspaceMotionStates", "SubspaceStates", "VectorStates",
           "VersorStates"]
