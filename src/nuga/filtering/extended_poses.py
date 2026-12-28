"""Extended poses: a rotation and several vectors in one versor, and the filter for inertial sensors.

An extended pose has a rotation R from the body to the world and k vectors of the world, such as a velocity, a position and
landmarks. It is a versor of the space with three basis vectors of square 1 and k null basis vectors. The matrices

    ``[R T; 0 1]``  with the vectors as the columns of T

multiply as the versors do. The error of an inertial navigation follows a linear equation in this group.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import scipy.linalg as sla

from ..spaces.canonical import CanonicalQuadraticSpace
from .covariance import Covariance
from .filters import KalmanFilter, StateMeasurement, UpdateMode
from .gaussian import Gaussian
from .robust import RobustLoss
from .motors import Frame
from .states import ErrorSide, NumbersWithRates, ProductStates, StateSpace, VectorStates, VersorStates, _phi, _Recent


def _hat(w: np.ndarray) -> np.ndarray:
    """The matrices of ``x ↦ w × x`` for the rows of w."""
    w = np.asarray(w, dtype=np.float64)
    m = np.zeros(w.shape[:-1] + (3, 3))
    m[..., 0, 1], m[..., 0, 2], m[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    return m - np.swapaxes(m, -1, -2)


class ExtendedPoseStates(VersorStates):
    """The versors of a rotation and ``count`` vectors, in the space with the signature (3, 0, count).

    By convention the first vector is a velocity and the second one is a position. The others are landmarks. The coordinates of
    a change are the rotation vector ω and then one vector for each vector of the state. For an error on the body side all of
    them have components along the axes of the body.
    """

    def __init__(self, count: int = 2, side: ErrorSide | str = ErrorSide.BODY) -> None:
        self.count = int(count)
        if self.count < 1:
            raise ValueError("an extended pose has at least one vector")
        self.space = CanonicalQuadraticSpace.from_signature(3, 0, self.count)
        self.side = ErrorSide(side)
        self._matrices = _Recent(lambda x: np.asarray(x.get_isometry_matrix()))
        self._parts = _Recent(self._decode)

    @property
    def dimension(self) -> int:
        return 3 + 3 * self.count

    def slice_of(self, index: int) -> slice:
        """The coordinates of the vector with this index in a change."""
        if not 0 <= index < self.count:
            raise IndexError("there is no vector with this index")
        return slice(3 + 3 * index, 6 + 3 * index)

    def covariance_of(self, angular: float, *vectors: float) -> Covariance:
        """Independent errors with one standard deviation for the angle in radians and one for each vector."""
        if len(vectors) != self.count:
            raise ValueError(f"expected {self.count} deviations of vectors")
        return Covariance.from_deviations(np.repeat([angular, *vectors], 3))

    # ------------------------------------------------------------------------------------------- encoder and decoder

    def encode(self, rotation, *vectors):
        """The versor of a rotation matrix and the vectors."""
        r = np.asarray(rotation, dtype=np.float64)
        t = np.stack([np.asarray(v, dtype=np.float64).reshape(3) for v in vectors], axis=1) if vectors else np.zeros((3, 0))
        if r.shape != (3, 3) or t.shape[1] != self.count:
            raise ValueError(f"expected a rotation matrix and {self.count} vectors")
        # The vectors are linear functions of the points, so their matrix is the inverse transpose of [R T; 0 1].
        m = np.eye(3 + self.count)
        m[:3, :3] = r
        m[3:, :3] = -t.T @ r
        return self.space.similitude_from_isometry_matrix(m, 1.0)

    def decode(self, versor) -> tuple[np.ndarray, np.ndarray]:
        """The rotation matrix, and a matrix with the vectors as columns."""
        return self._parts(versor)

    def _decode(self, versor):
        m = self._matrices(versor)
        r = m[:3, :3]
        return r, -r @ m[3:, :3].T

    # ---------------------------------------------------------------------------------------- matrices in closed form

    def _combine(self, coordinates):
        d = coordinates.T.reshape(coordinates.shape[1], 1 + self.count, 3)
        c = np.zeros((len(d), 3 + self.count, 3 + self.count))
        c[:, :3, :3] = _hat(d[:, 0])
        v = np.swapaxes(d[:, 1:], 1, 2)
        c[:, :3, 3:], c[:, 3:, :3] = v, -np.swapaxes(v, 1, 2)
        return c

    def _read(self, w, rounding=0.0):
        angular = np.stack([w[:, 2, 1], w[:, 0, 2], w[:, 1, 0]], axis=1)
        return np.hstack([angular, np.swapaxes(w[:, :3, 3:], 1, 2).reshape(len(w), -1)]).T

    def _blocks(self, diagonal, first) -> np.ndarray:
        """The matrix with the same block for every part, and the blocks ``first`` from the rotation to the vectors."""
        m = np.kron(np.eye(1 + self.count), diagonal)
        m[3:, :3] = first.reshape(-1, 3)
        return m

    def adjoint(self, versor):
        r, t = self.decode(versor)
        return self._blocks(r, _hat(t.T) @ r)

    def commutator_matrix(self, coordinates):
        d = np.asarray(coordinates, dtype=np.float64).reshape(1 + self.count, 3)
        return self._blocks(_hat(d[0]), _hat(d[1:]))

    def _series(self, change, sign: float) -> tuple[np.ndarray, np.ndarray]:
        """The blocks of ``(exp(A) - 1) / A`` for the commutator matrix A times a sign."""
        d = sign * np.asarray(change, dtype=np.float64).reshape(1 + self.count, 3)
        m = np.zeros((self.count, 12, 12))
        m[:, :3, :3] = m[:, 3:6, 3:6] = _hat(d[0])
        m[:, 3:6, :3] = _hat(d[1:])
        m[:, :6, 6:] = np.eye(6)
        e = sla.expm(m)
        return e[0, :3, 6:9], e[:, 3:6, 6:9]

    def move_derivative(self, x, change):
        return self._blocks(*self._series(change, -1.0 if self._is_body else 1.0))

    def start_derivative(self, x, change):
        a, b = self._series(change, 1.0 if self._is_body else -1.0)
        inverse = np.linalg.inv(a)
        return -self._blocks(inverse, -inverse @ b @ inverse)

    def body_rates(self, x) -> tuple[object, np.ndarray | None]:
        """A versor, or a versor with rates, as the versor and the coordinates of its rates on the body side."""
        value, rates = self.read_rates(x)
        if rates is not None and not self._is_body:
            rates = self.adjoint(value.get_inverse()) @ rates
        return value, rates

    # -------------------------------------------------------------------------------------------- inertial navigation

    def inertial_step(self, x, angular_velocity, acceleration, time: float, gravity, slopes=None):
        """The state after a time with a constant angular velocity and a constant measured acceleration, both in the body.

        An acceleration sensor at rest measures the opposite of gravity. The result is exact. Returns the state, the
        derivative F by a change of x, and the derivative G by the six numbers of the sensor. F does not depend on x for an
        error on the body side, and neither does the law ``δ' = F δ`` depend on the size of δ.

        ``slopes`` are the changes per second of the angular velocity and of the acceleration, for values that change linearly around
        their given means. The first commutator of the Magnus expansion then corrects the result, and the error is of fifth order in
        the time. This is the coning and sculling correction of inertial navigation. G keeps the slopes fixed, as for a bias.
        """
        if self.count < 2:
            raise ValueError("an inertial step needs a velocity and a position")
        w, a, g = (np.asarray(v, dtype=np.float64).reshape(3) for v in (angular_velocity, acceleration, gravity))
        # The step is the matrix exp(L). It has the block [1 t; 0 1] below, which moves the position with the velocity.
        p, by_sensor = np.zeros(3), np.eye(9)[:, :6]
        if slopes is not None:
            # The correction is t²/12 times the commutator of L with its slope.
            dw, da = (time * time / 12.0 * np.asarray(v, dtype=np.float64).reshape(3) for v in slopes)
            by_sensor[:3, :3] -= _hat(dw)
            by_sensor[3:6, 3:] -= _hat(dw)
            by_sensor[3:6, :3] = -_hat(da)
            w, a, p = by_sensor[:3, :3] @ w, by_sensor[3:6, :3] @ w + by_sensor[3:6, 3:] @ a, -da
        step = np.zeros((5, 5))
        step[:3, :3], step[:3, 3], step[:3, 4], step[3, 4] = _hat(w), a, p, 1.0
        step = sla.expm(time * step)
        r, t = self.decode(x)
        t2 = t + 0.0
        t2[:, 0] += r @ step[:3, 3] + time * g
        t2[:, 1] += r @ step[:3, 4] + time * t[:, 0] + 0.5 * time * time * g
        y = self.encode(r @ step[:3, :3], *t2.T)
        # The commutator with L on (ω, velocity, position).
        l = np.kron(np.eye(3), _hat(w))
        l[3:6, :3], l[6:9, :3], l[6:9, 3:6] = _hat(a), _hat(p), -np.eye(3)
        block = np.zeros((18, 18))
        block[:9, :9], block[:9, 9:] = -time * l, np.eye(9)
        e = sla.expm(block)
        n = self.dimension
        f = sla.block_diag(e[:9, :9], np.kron(np.eye(self.count - 2), step[:3, :3].T))
        b = np.zeros((n, 6))
        b[:9] = time * e[:9, 9:] @ by_sensor
        if not self._is_body:
            up = self.adjoint(y)
            f, b = up @ f @ self.adjoint(x.get_inverse()), up @ b
        return y, f, b

    def inertial_prediction(self, angular_velocity, acceleration, time: float, gravity, noise=None) -> Callable:
        """An inertial step for :meth:`KalmanFilter.predict_with`. ``noise`` is the covariance of the six measured numbers."""
        q = Covariance.of(noise, 6)

        def evaluate(x):
            y, f, b = self.inertial_step(x, angular_velocity, acceleration, time, gravity)
            return y, f, q.map(b)

        return evaluate


class ExtendedPoseMeasurements:
    """The ready measurements for an extended pose, alone or as the first part of :class:`ProductStates`.

    ``noise`` is the covariance of the numbers of one object, or of all numbers. A robust loss gives each object its own weight.
    """

    def __init__(self, states: StateSpace) -> None:
        self.states = states
        self.poses = states.parts[0] if isinstance(states, ProductStates) else states
        if not isinstance(self.poses, ExtendedPoseStates):
            raise ValueError("the state must be an extended pose")

    def function(self, function: Callable, value, noise, invariant_side: ErrorSide | None = None,
                 group_size: int | None = None) -> StateMeasurement:
        """Measured numbers of an extended pose. Every ``group_size`` numbers in a row belong to one object.

        ``function(R, T)`` returns the numbers and their derivative by the coordinates of a change on the body side: the
        rotation changes by ``R [ω×]``, and a vector by ``R u``.
        """
        s = self.poses

        def evaluate(x):
            x, rates = s.body_rates(x[0] if isinstance(x, tuple) else x)
            y, h = function(*s.decode(x))
            return np.ravel(y) if rates is None else NumbersWithRates(np.ravel(y), h.reshape(-1, s.dimension) @ rates)

        value = np.asarray(value, dtype=np.float64).reshape(-1)
        return StateMeasurement.vector(evaluate, value, self._noise(noise, value.size), invariant_side, group_size)

    @staticmethod
    def _noise(noise, size: int) -> Covariance:
        if noise is None or hasattr(noise, "covariance_for"):
            return Covariance.of(noise, size)
        if not isinstance(noise, Covariance):
            noise = np.asarray(noise, dtype=np.float64)
            if noise.ndim == 0:
                return Covariance.of(noise, size)
            noise = Covariance.of(noise, noise.shape[0])
        return noise if noise.dimension == size else Covariance.join(*[noise] * (size // max(noise.dimension, 1)))

    def _seen(self, r, t, x, columns) -> tuple[np.ndarray, np.ndarray]:
        """Points or vectors of the world with the components of the body: ``Rᵀ x`` and its derivative.

        ``columns`` has pairs of a factor for each row and the index of a vector: the sum of them moves with the state."""
        y = x @ r
        h = np.zeros((len(y), 3, self.poses.dimension))
        h[:, :, :3] = _hat(y)
        for factor, index in columns:
            index = np.broadcast_to(index, len(y))
            for k, i in enumerate(index):
                h[k, :, self.poses.slice_of(i)] += factor * np.eye(3)
        return y, h

    def vector(self, index: int, value, noise, offset=None) -> StateMeasurement:
        """A measured vector of the state in the world. ``offset`` is the place of the sensor in the body, such as the place of
        a satellite antenna for a measured position."""
        o = np.zeros(3) if offset is None else np.asarray(offset, dtype=np.float64).reshape(3)
        block = self.poses.slice_of(index)

        def evaluate(r, t):
            h = np.zeros((3, self.poses.dimension))
            h[:, :3], h[:, block] = -r @ _hat(o), r
            return t[:, index] + r @ o, h

        return self.function(evaluate, value, noise, ErrorSide.BODY)

    def velocity(self, value, noise, seen_from: Frame | str = Frame.WORLD) -> StateMeasurement:
        """The measured velocity, with the components of the world or of the body."""
        if Frame(seen_from) is Frame.WORLD:
            return self.vector(0, value, noise)
        return self.function(lambda r, t: self._seen(r, t, t[:, :1].T, [(1.0, 0)]), value, noise, ErrorSide.WORLD)

    def position(self, value, noise, offset=None) -> StateMeasurement:
        """The measured position in the world of a point of the body, the origin if ``offset`` is not given."""
        return self.vector(1, value, noise, offset)

    def points(self, points, measured, noise) -> StateMeasurement:
        """The positions of known points of the world as the body sees them. NaN means that a number is missing."""
        x = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return self.function(lambda r, t: self._seen(r, t, x - t[:, 1], [(-1.0, 1)]), measured, noise, ErrorSide.WORLD, 3)

    def directions(self, directions, measured, noise) -> StateMeasurement:
        """Known directions of the world as the body sees them, such as the magnetic field. All are used as unit vectors."""
        x, y = (np.asarray(v, dtype=np.float64).reshape(-1, 3) for v in (directions, measured))
        x, y = (v / np.linalg.norm(v, axis=1)[:, None] for v in (x, y))
        return self.function(lambda r, t: self._seen(r, t, x, []), y, noise, ErrorSide.WORLD, 3)

    def landmarks(self, indices: Sequence[int] | int, measured, noise) -> StateMeasurement:
        """The positions of landmarks of the state as the body sees them. The first landmark has the index 0."""
        index = np.atleast_1d(np.asarray(indices, dtype=int)) + 2
        if np.any(index < 2) or np.any(index >= self.poses.count):
            raise IndexError("there is no landmark with this index")
        return self.function(lambda r, t: self._seen(r, t, (t[:, index] - t[:, 1:2]).T, [(1.0, index), (-1.0, 1)]), measured,
                             noise, ErrorSide.WORLD, 3)


class InertialFilter(KalmanFilter):
    """The Kalman filter for a body with sensors for its angular velocity and its acceleration.

    The state is an extended pose (velocity, position, landmarks) and the six biases of the sensor. A zero covariance of the
    biases means that they are known. The error on the body side follows a linear law exactly if the biases are known. With
    unknown biases the law holds to first order.
    """

    def __init__(self, start: Gaussian, gravity=(0.0, 0.0, -9.80665), mode: UpdateMode | str = UpdateMode.ITERATED,
                 gate: float | None = None, keep_history: bool = True, loss: RobustLoss | None = None,
                 coning_correction: bool = False) -> None:
        parts = start.states.parts if isinstance(start.states, ProductStates) else ()
        if len(parts) != 2 or not isinstance(parts[0], ExtendedPoseStates) or parts[0].count < 2 \
                or parts[0].side is not ErrorSide.BODY or parts[1].dimension != 6:
            raise ValueError("the state must be an extended pose with its error on the body side, and six biases")
        super().__init__(start, mode, gate, keep_history, loss)
        self.gravity = np.array(gravity, dtype=np.float64).reshape(3)
        self.coning_correction = coning_correction
        """True if a step takes into account that the angular velocity and the acceleration change during the step. Their slopes come
        from the difference to the step before, so this needs steps that follow each other without a gap."""
        self._last_step = None

    @classmethod
    def create(cls, rotation, velocity, position, covariance, biases=None, bias_covariance=None, **options) -> "InertialFilter":
        """The filter with a first estimate.

        ``covariance`` belongs to the nine coordinates of :class:`ExtendedPoseStates`: the rotation, the velocity and the
        position, each with components along the axes of the body. The first three biases belong to the angular velocity.
        """
        poses = ExtendedPoseStates(2)
        p = Covariance.join(Covariance.of(covariance, 9), Covariance.of(bias_covariance, 6))
        mean = poses.encode(rotation, velocity, position), np.zeros(6) if biases is None else biases
        return cls(Gaussian(ProductStates(poses, VectorStates(6)), mean, p), **options)

    # ------------------------------------------------------------------------------------------------ parts of the state

    @property
    def poses(self) -> ExtendedPoseStates:
        """The space of the extended pose. It changes with the number of landmarks."""
        return self.states.parts[0]

    @property
    def measurements(self) -> ExtendedPoseMeasurements:
        """Makes the measurements for :meth:`update` with the landmarks that the state has now."""
        return ExtendedPoseMeasurements(self.states)

    @property
    def rotation(self) -> np.ndarray:
        return self.poses.decode(self.mean[0])[0]

    @property
    def velocity(self) -> np.ndarray:
        return self.poses.decode(self.mean[0])[1][:, 0]

    @property
    def position(self) -> np.ndarray:
        return self.poses.decode(self.mean[0])[1][:, 1]

    @property
    def landmarks(self) -> np.ndarray:
        """The positions of the landmarks in the world, one in each row."""
        return self.poses.decode(self.mean[0])[1][:, 2:].T

    @property
    def biases(self) -> np.ndarray:
        """The biases of the angular velocity (three numbers) and of the acceleration."""
        return self.mean[1]

    @property
    def pose(self) -> Gaussian:
        """The extended pose alone."""
        return Gaussian(self.poses, self.mean[0], self.covariance.block(slice(0, self.poses.dimension)))

    def vector(self, index: int) -> Gaussian:
        """One vector of the state with its covariance in the world: 0 the velocity, 1 the position, then the landmarks."""
        r, t = self.poses.decode(self.mean[0])
        return Gaussian.vector(t[:, index], self.covariance.block(self.poses.slice_of(index)).map(r))

    # ------------------------------------------------------------------------------------------------------- prediction

    def predict_inertial(self, angular_velocity, acceleration, time: float, noise=None, bias_noise=None) -> None:
        """A step with the measured angular velocity and acceleration of the body.

        ``noise`` is the covariance of the six measured numbers, the means over the step. ``bias_noise`` is the covariance of
        the change of the biases in the step. See also :attr:`coning_correction`.
        """
        w, a = (np.asarray(v, dtype=np.float64).reshape(3) for v in (angular_velocity, acceleration))
        q, change, s, n = Covariance.of(noise, 6), Covariance.of(bias_noise, 6), self.poses, self.poses.dimension

        slopes = None
        if self.coning_correction:
            if self._last_step is not None:
                w0, a0, time0 = self._last_step
                slopes = 2.0 / (time + time0) * (w - w0), 2.0 / (time + time0) * (a - a0)
            self._last_step = w.copy(), a.copy(), time

        def evaluate(x):
            y, f, b = s.inertial_step(x[0], w - x[1][:3], a - x[1][3:], time, self.gravity, slopes)
            return (y, x[1]), np.block([[f, -b], [np.zeros((6, n)), np.eye(6)]]), Covariance.join(q.map(b), change)

        self.predict_with(evaluate)

    # -------------------------------------------------------------------------------------------------------- landmarks

    def add_landmark(self, seen, noise) -> int:
        """Adds a landmark that the body sees at a place for the first time. Returns its index.

        The smoother starts again here, because the state gets another dimension. ``noise`` can have unknown directions, such
        as the distance of a landmark that only has a direction.
        """
        y = np.asarray(seen, dtype=np.float64).reshape(3)
        r, t = self.poses.decode(self.mean[0])
        rows = np.zeros((3, self.states.dimension))
        rows[:, :3], rows[:, self.poses.slice_of(1)] = -_hat(y), np.eye(3)
        return self._add(t[:, 1] + r @ y, rows, Covariance.of(noise, 3))

    def add_known_landmark(self, position, covariance=None) -> int:
        """Adds a landmark with an independent estimate of its position in the world. Returns its index."""
        r, _ = self.poses.decode(self.mean[0])
        return self._add(position, np.zeros((3, self.states.dimension)), Covariance.of(covariance, 3).map(r.T))

    def _add(self, position, rows, noise) -> int:
        n, m = self.poses.dimension, self.states.dimension
        r, t = self.poses.decode(self.mean[0])
        one = np.eye(m)
        f = np.vstack([one[:n], rows, one[n:]])
        p = self.covariance.map(f).plus(noise.fixed.map(np.eye(m + 3)[:, n:n + 3]))
        self._replace(r, [*t.T, position], p)
        return self.poses.count - 3

    def remove_landmark(self, index: int) -> None:
        """Removes a landmark. The later ones get the next lower index. The smoother starts again here."""
        if not 0 <= index < self.poses.count - 2:
            raise IndexError("there is no landmark with this index")
        r, t = self.poses.decode(self.mean[0])
        block = self.poses.slice_of(index + 2)
        rows = np.r_[0:block.start, block.stop:self.states.dimension]
        self._replace(r, np.delete(t, index + 2, axis=1).T, self.covariance.block(rows))

    def _replace(self, rotation, vectors, covariance) -> None:
        s = ExtendedPoseStates(len(vectors))
        self._restart(Gaussian(ProductStates(s, self.states.parts[1]), (s.encode(rotation, *vectors), self.mean[1]), covariance))


__all__ = ["ExtendedPoseMeasurements", "ExtendedPoseStates", "InertialFilter"]
