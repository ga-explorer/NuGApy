"""Filters for moving subspaces and for circles and spheres."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import scipy.linalg as sla

from ..calculus.scalar_jet import ScalarJet
from ..calculus.spaces.geodesics import geodesic_exponential, parallel_transport
from ..calculus.spaces.tangents import SubspaceTangent, VectorTangent
from ..geometry.pga import PGaGeometricSpace
from .covariance import Covariance
from .filters import KalmanFilter, StateMeasurement, UpdateMode
from .gaussian import Gaussian
from .robust import RobustLoss
from .states import (ErrorSide, MotorStates, NumbersWithRates, ProductStates, StateSpace, SubspaceMotionStates, SubspaceStates,
                     VectorStates)

# ----------------------------------------------------------------------------------------------------------- subspaces


class SubspaceMeasurements:
    """The ready measurements for a subspace, alone or with its velocity."""

    def __init__(self, states: SubspaceStates | SubspaceMotionStates) -> None:
        self.states = states
        self.subspaces = states.subspaces if isinstance(states, SubspaceMotionStates) else states
        if not isinstance(self.subspaces, SubspaceStates):
            raise ValueError("the state must be a subspace")

    def _subspace(self, x):
        return x[0] if isinstance(x, tuple) else x

    def subspace(self, measured, noise=None) -> StateMeasurement:
        """A measured subspace: a :class:`Gaussian` of :class:`SubspaceStates`, or a blade with the covariance ``noise`` of its
        angles. The orientation of the blade does not count."""
        if not isinstance(measured, Gaussian):
            measured = Gaussian(self.subspaces, measured, noise)
        return StateMeasurement(lambda x: self.subspaces.aligned(self._subspace(x), measured.mean), measured)

    def vectors(self, vectors, variance) -> StateMeasurement:
        """Measured vectors that belong to the subspace, one in each row.

        ``variance`` is the variance of the error of a vector along every unit direction of the space. The part of a vector
        along the subspace says nothing about it, so only the part across it is used. There is no unscented update.
        """
        s = self.subspaces
        v = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
        if v.shape[1] != s.n:
            raise ValueError(f"expected rows of {s.n} numbers")
        if s._frame.factor is not None:
            v = v @ s._frame.factor.T
        size = len(v) * (s.n - s.k)

        def function(x):
            blade, rates = s.read_rates(self._subspace(x))
            q, across = s._bases(blade)
            y = (v @ across).ravel()
            if rates is None:
                return y
            # The complement turns against the subspace.
            return NumbersWithRates(y, -np.einsum("jip,vi->vjp", rates.reshape(s.n - s.k, s.k, -1), v @ q).reshape(size, -1))

        m = StateMeasurement.vector(function, np.zeros(size), variance, group_size=s.n - s.k)
        m.needs_rates = True
        return m


class SubspaceMotionFilter(KalmanFilter):
    """The Kalman filter for a subspace that turns with a slowly changing velocity.

    The first state is a :class:`Gaussian` of :class:`SubspaceMotionStates`.
    """

    def __init__(self, start: Gaussian, mode: UpdateMode | str = UpdateMode.ITERATED, gate: float | None = None,
                 keep_history: bool = True, loss: RobustLoss | None = None) -> None:
        if not isinstance(start.states, SubspaceMotionStates):
            raise ValueError("the state must be a subspace with its velocity")
        super().__init__(start, mode, gate, keep_history, loss)
        self.measurements = SubspaceMeasurements(start.states)

    def predict_motion(self, time: float, acceleration: float = 0.0) -> None:
        """The subspace turns along a geodesic, and its velocity is transported along it.

        ``acceleration`` is the variance that each angular velocity gets in a unit of time from random accelerations.
        """
        if not time >= 0.0 or not acceleration >= 0.0:
            raise ValueError("the time and the variance must not be negative")
        # The covariance of the integral of white noise and of its second integral.
        root = math.sqrt(acceleration * time) * np.array([[time / math.sqrt(3.0), 0.0], [0.5 * math.sqrt(3.0), 0.5]])
        noise = Covariance(np.kron(root, np.eye(self.states.subspaces.dimension)))

        def function(x):
            blade, velocity = x
            way = velocity * time
            return geodesic_exponential(blade, way), parallel_transport(blade, way, velocity)

        self.predict(function, noise)


# ------------------------------------------------------------------------------------------------------- round objects


class Round(NamedTuple):
    """A sphere, a circle or a pair of points: the sphere around a centre in a plane of any dimension."""

    center: np.ndarray
    direction: object
    """The subspace of the directions of the plane, or None for a sphere of the whole space."""
    radius: float


class RoundTangent(NamedTuple):
    """A round object with its rates."""

    center: VectorTangent
    direction: SubspaceTangent | None
    radius: ScalarJet


class RoundStates(StateSpace):
    """The round objects of a conformal space.

    ``direction_dimension`` is the dimension of the plane of the object: 2 for a circle, 3 for a sphere of the space with three
    dimensions. The coordinates of a change are the change of the centre, the angles of the direction as in
    :class:`SubspaceStates`, and the change of the logarithm of the radius.
    """

    def __init__(self, geometry, direction_dimension: int) -> None:
        if isinstance(geometry, PGaGeometricSpace):
            raise ValueError("round objects need a conformal space")
        self.geometry = geometry
        self.space = geometry.euclidean_space_base
        self.n, self.k = self.space.dimensions, int(direction_dimension)
        if not 0 < self.k <= self.n:
            raise ValueError("the direction must have a dimension between 1 and the dimension of the space")
        self.directions = SubspaceStates(self.space, self.k) if self.k < self.n else None
        parts = [VectorStates(self.n), *([self.directions] if self.directions else []), VectorStates(1)]
        self._parts = ProductStates(*parts)

    @property
    def dimension(self) -> int:
        return self._parts.dimension

    @property
    def direction_slice(self) -> slice:
        """The coordinates of the direction in a change. It is empty for a sphere of the whole space."""
        return slice(self.n, self.dimension - 1)

    def _open(self, x: Round) -> tuple:
        radius = np.array([math.log(x.radius)])
        return (x.center, radius) if self.directions is None else (x.center, x.direction, radius)

    def _close(self, parts) -> Round:
        return Round(parts[0], None if self.directions is None else parts[1], math.exp(parts[-1][0]))

    def check(self, x):
        center, direction, radius = x
        if not radius > 0.0:
            raise ValueError("the radius must be positive")
        return self._close(self._parts.check(self._open(Round(center, direction, float(radius)))))

    def move(self, x, change):
        return self._close(self._parts.move(self._open(x), change))

    def difference(self, x, y):
        return self._parts.difference(self._open(x), self._open(y))

    def with_rates(self, x, rates):
        parts = self._parts.with_rates(self._open(x), rates)
        radius = ScalarJet.from_rates(x.radius, x.radius * rates[-1])
        return RoundTangent(parts[0], None if self.directions is None else parts[1], radius)

    def read_rates(self, x):
        center, direction, radius = x
        if not isinstance(radius, ScalarJet):
            logarithm = np.array([math.log(radius)])
        else:
            logarithm = NumbersWithRates(np.array([math.log(radius.value)]),
                                         np.array(radius.coefficients[1:])[None, :] / radius.value)
        parts, rates = self._parts.read_rates((center, logarithm) if self.directions is None
                                              else (center, direction, logarithm))
        return self._close(parts), rates

    def move_derivative(self, x, change):
        return self._parts.move_derivative(self._open(x), change)

    def move_derivative_at(self, x, change, end):
        return self._parts.move_derivative_at(self._open(x), change, self._open(end))

    def start_derivative(self, x, change):
        return self._parts.start_derivative(self._open(x), change)

    def covariance_of(self, center: float, angular: float, relative_radius: float) -> Covariance:
        """Independent errors with one standard deviation for the centre, for the angles, and for the relative radius."""
        return Covariance.from_deviations(np.repeat([center, angular, relative_radius], [self.n, self.dimension - self.n - 1, 1]))

    def encode(self, x: Round):
        """The outer-product blade of the conformal space."""
        direction = self.space.subspace(np.eye(self.n)) if self.directions is None else x.direction
        return self.geometry.opns_round(x.center, direction, x.radius ** 2)

    def decode(self, blade) -> Round:
        """The round object of an outer-product blade."""
        parts = self.geometry.decode_opns_round(blade)
        if not parts.squared_radius > 0.0:
            raise ValueError("the blade is not a real round object")
        return self.check(Round(parts.center, parts.get_vga_attitude(), math.sqrt(parts.squared_radius)))

    def frame(self, x: Round) -> tuple[np.ndarray, np.ndarray]:
        """Orthonormal bases of the direction and of its complement."""
        if self.directions is None:
            return np.eye(self.n), np.zeros((self.n, 0))
        return self.directions._bases(x.direction)


class RoundMeasurements:
    """The ready measurements for a round object."""

    def __init__(self, states: RoundStates) -> None:
        self.states = states

    def round(self, measured: Gaussian) -> StateMeasurement:
        """A measured round object. The orientation of its direction does not count."""
        directions = self.states.directions
        if directions is None:
            return StateMeasurement(lambda x: x, measured)
        return StateMeasurement(lambda x: x._replace(direction=directions.aligned(x.direction, measured.mean.direction)), measured)

    def points(self, points, variance) -> StateMeasurement:
        """Measured points of the object, one in each row.

        ``variance`` is the variance of the error of a point along every unit direction. The numbers of a point are its
        distance from the plane and the difference of its distance from the centre and the radius. The place of the point along
        the object is not used. There is no unscented update.
        """
        s = self.states
        p = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if p.shape[1] != s.n:
            raise ValueError(f"expected rows of {s.n} numbers")
        across_size = s.n - s.k

        def function(x):
            x, rates = s.read_rates(x)
            q, across = s.frame(x)
            d = p - x.center
            inside, outside = d @ q, d @ across
            size = np.linalg.norm(inside, axis=1)
            if np.any(size == 0.0):
                raise ValueError("a point at the centre has no direction to the object")
            y = np.column_stack([outside, size - x.radius])
            if rates is None:
                return y
            u = inside / size[:, None]
            h = np.zeros((len(p), across_size + 1, s.dimension))
            h[:, :across_size, :s.n] = -across.T
            h[:, across_size, :s.n] = -u @ q.T
            turn = s.direction_slice
            h[:, :across_size, turn] = -np.einsum("ij,pk->pijk", np.eye(across_size), inside).reshape(
                len(p), across_size, across_size * s.k)
            h[:, across_size, turn] = np.einsum("pj,pk->pjk", outside, u).reshape(len(p), across_size * s.k)
            h[:, across_size, -1] = -x.radius
            return NumbersWithRates(y.ravel(), h.reshape(y.size, -1) @ rates)

        m = StateMeasurement.vector(function, np.zeros(len(p) * (across_size + 1)), variance, group_size=across_size + 1)
        m.needs_rates = across_size > 0
        return m


class RoundFilter(KalmanFilter):
    """The Kalman filter for a circle or a sphere that moves with known or uncertain motions.

    The first state is a :class:`Gaussian` of :class:`RoundStates`.
    """

    def __init__(self, start: Gaussian, mode: UpdateMode | str = UpdateMode.ITERATED, gate: float | None = None,
                 keep_history: bool = True, loss: RobustLoss | None = None) -> None:
        if not isinstance(start.states, RoundStates):
            raise ValueError("the state must be a round object")
        super().__init__(start, mode, gate, keep_history, loss)
        self.measurements = RoundMeasurements(start.states)

    def predict_motion(self, motion: Gaussian, noise=None) -> None:
        """The object moves with a rigid motion or a similarity with an uncertainty, a versor of PGA or CGA.

        ``noise`` is the covariance of more changes of the object, in the coordinates of :class:`RoundStates`.
        """
        s, m = self.states, motion.states
        if not isinstance(m, MotorStates) or m.n != s.n:
            raise ValueError("the motion must be a versor of MotorStates for the space of the object")
        r, t, scale = m.decode(motion.mean)
        error = motion.with_side(ErrorSide.WORLD).covariance
        more = Covariance.of(noise, s.dimension)
        fields = m._fields
        turn = s.direction_slice

        def evaluate(x):
            q, across = s.frame(x)
            center = scale * r @ x.center + t
            y = Round(center, None if s.directions is None else s.space.subspace(r @ x.direction.basis_matrix),
                      scale * x.radius)
            q2, across2 = s.frame(y)
            f = sla.block_diag(scale * r, np.kron(across2.T @ r @ across, q2.T @ r @ q), 1.0)
            g = np.zeros((s.dimension, m.dimension))
            g[:s.n] = (fields.linear + fields.angular @ center + fields.scale[:, None] * center).T
            g[turn] = (across2.T @ fields.angular @ q2).reshape(m.dimension, -1).T
            g[-1] = fields.scale
            return y, f, error.map(g).plus(more)

        self.predict_with(evaluate)


__all__ = ["Round", "RoundFilter", "RoundMeasurements", "RoundStates", "RoundTangent", "SubspaceMeasurements",
           "SubspaceMotionFilter"]
