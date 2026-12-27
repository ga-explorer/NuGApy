"""The Kalman filter for the pose of a moving body, as a versor of PGA or CGA."""

from __future__ import annotations

import enum

import numpy as np

from ..calculus.spaces.tangents import SimilitudeTangent
from ..geometry.motions import RigidVelocity, VelocityField
from .covariance import Covariance
from .filters import KalmanFilter, StateMeasurement, UpdateMode
from .gaussian import Gaussian
from .robust import RobustLoss
from .states import ErrorSide, MotorStates, NumbersWithRates, _phi


class Frame(enum.Enum):
    """The frame in which something is measured."""

    BODY = "body"
    WORLD = "world"


def noise_of_objects(noise, rows: int, numbers: int) -> Covariance:
    """The covariance of all numbers of some objects, from the one of all numbers or of a single object."""
    if noise is None:
        return Covariance.zero(rows * numbers)
    if hasattr(noise, "covariance_for"):
        return noise.covariance_for(rows * numbers) if numbers % noise.dimension == 0 or noise.dimension == rows * numbers \
            else noise.covariance_for(numbers)
    if not isinstance(noise, Covariance):
        noise = np.asarray(noise, dtype=np.float64)
    size = noise.dimension if isinstance(noise, Covariance) else noise.shape[0] if noise.ndim else 0
    if size == rows * numbers and rows > 1:
        return Covariance.of(noise, size)
    return Covariance.join(*[Covariance.of(noise, numbers)] * rows)


class MotorMeasurements:
    """The ready measurements for a versor X that takes the coordinates of a body to those of the world.

    ``seen_from`` says where the sensor is. A sensor on the body measures known objects of the world, and a sensor in the
    world measures known objects of the body. The objects are arrays with one row for each object. ``noise`` is the covariance
    of the numbers of one object, or of all numbers, in the order of the description. A robust loss gives each object its own weight.
    """

    def __init__(self, states: MotorStates) -> None:
        self.states = states

    # ----------------------------------------------------------------------------------------------------- the maps

    def _map(self, x, frame: Frame):
        """The parts (R, t, s) of the map from the known objects to the sensor, and its velocity field."""
        has_rates = isinstance(x, SimilitudeTangent)
        r, t, s = self.states.decode(x.value if has_rates else x)
        f = self.states.field_of(x) if has_rates else None
        if frame is Frame.WORLD:
            return (r, t, s), f
        if has_rates:
            # The velocity field of the inverse map.
            a = f.linear + f.angular @ t + f.scale[:, None] * t
            f = VelocityField.of(-(a @ r) / s, -(r.T @ f.angular @ r), -f.scale)
        return (r.T, -(t @ r) / s, 1.0 / s), f

    def _measurement(self, rows, value, noise, frame, build) -> StateMeasurement:
        """``build(map)`` returns the values and rates with the shapes (objects, numbers) and (directions, objects, numbers)."""
        frame = Frame(frame)
        value = np.asarray(value, dtype=np.float64).reshape(rows, -1)
        numbers = value.shape[1]
        r = noise_of_objects(noise, rows, numbers)

        def function(x):
            y, dy = build(*self._map(x, frame))
            y = y.reshape(-1)
            return y if dy is None else NumbersWithRates(y, dy.reshape(-1, y.size).T)

        side = ErrorSide.WORLD if frame is Frame.BODY else ErrorSide.BODY
        return StateMeasurement.vector(function, value, r, side, numbers)

    def _rows(self, x) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if x.shape[1] != self.states.n:
            raise ValueError(f"expected rows of {self.states.n} numbers")
        return x

    def _units(self, x) -> np.ndarray:
        x = self._rows(x)
        size = np.linalg.norm(x, axis=1)
        if np.any(size == 0.0):
            raise ValueError("a direction must not be zero")
        return x / size[:, None]

    @staticmethod
    def _points(motion, field, x):
        r, t, s = motion
        y = s * x @ r.T + t
        if field is None:
            return y, None
        return y, field.linear[:, None, :] + y @ np.swapaxes(field.angular, 1, 2) + field.scale[:, None, None] * y

    @staticmethod
    def _directions(motion, field, d):
        y = d @ motion[0].T
        return y, None if field is None else y @ np.swapaxes(field.angular, 1, 2)

    # ------------------------------------------------------------------------------------------------- measurements

    def points(self, points, measured, noise, seen_from: Frame | str = Frame.BODY) -> StateMeasurement:
        """The measured positions of known points. NaN means that a number is missing."""
        x = self._rows(points)
        return self._measurement(len(x), measured, noise, seen_from, lambda m, f: self._points(m, f, x))

    def directions(self, directions, measured, noise, seen_from: Frame | str = Frame.BODY) -> StateMeasurement:
        """The measured directions of known directions, such as the vertical or a star. All are used as unit vectors, so for
        small errors ``noise`` is the variance of the angle in radians."""
        d, e = self._units(directions), self._units(measured)
        return self._measurement(len(d), e, noise, seen_from, lambda m, f: self._directions(m, f, d))

    def planes(self, normals, distances, measured_normals, measured_distances, noise,
               seen_from: Frame | str = Frame.BODY) -> StateMeasurement:
        """The measured planes ``n·x = δ`` of known planes. The numbers of an object are the unit normal and δ."""
        n, e = self._rows(normals), self._rows(measured_normals)
        size, size2 = np.linalg.norm(n, axis=1), np.linalg.norm(e, axis=1)
        n, e = self._units(n), self._units(e)
        a = np.asarray(distances, dtype=np.float64).reshape(-1) / size
        z = np.column_stack([e, np.asarray(measured_distances, dtype=np.float64).reshape(-1) / size2])

        def build(motion, field):
            r, t, s = motion
            y, dy = self._directions(motion, field, n)
            d = s * a + y @ t
            if field is None:
                return np.column_stack([y, d]), None
            # A plane moves along its normal with the velocity of its point δ n.
            foot = d[:, None] * y
            speed = np.einsum("pi,ki->pk", field.linear, y) + np.einsum("ki,pij,kj->pk", y, field.angular, foot) \
                + field.scale[:, None] * d
            speed = speed + np.einsum("pki,ki->pk", dy, foot)
            return np.column_stack([y, d]), np.concatenate([dy, speed[:, :, None]], axis=2)

        return self._measurement(len(n), z, noise, seen_from, build)

    def lines(self, points, directions, measured_points, measured_directions, noise,
              seen_from: Frame | str = Frame.BODY) -> StateMeasurement:
        """The measured lines of known lines.

        The numbers of an object are the vector from the measured line to the point of the known line, and the difference of
        the unit directions. The point should be near the part of the line that the sensor sees.
        """
        x, d = self._rows(points), self._units(directions)
        p, e = self._rows(measured_points), self._units(measured_directions)

        def across(v):
            return v - np.sum(v * e, axis=-1, keepdims=True) * e

        def build(motion, field):
            y, dy = self._points(motion, field, x)
            u, du = self._directions(motion, field, d)
            return np.hstack([across(y - p), u]), None if field is None else np.concatenate([across(dy), du], axis=2)

        return self._measurement(len(x), np.hstack([np.zeros_like(p), e]), noise, seen_from, build)

    def spheres(self, centers, radii, measured_centers, measured_radii, noise,
                seen_from: Frame | str = Frame.BODY) -> StateMeasurement:
        """The measured spheres of known spheres. The numbers of an object are the centre and the radius."""
        x, rho = self._rows(centers), np.asarray(radii, dtype=np.float64).reshape(-1)
        z = np.column_stack([self._rows(measured_centers), np.asarray(measured_radii, dtype=np.float64).reshape(-1)])

        def build(motion, field):
            y, dy = self._points(motion, field, x)
            q = motion[2] * rho
            return np.column_stack([y, q]), None if field is None else np.concatenate(
                [dy, (field.scale[:, None] * q)[:, :, None]], axis=2)

        return self._measurement(len(x), z, noise, seen_from, build)

    def points_on_planes(self, points, normals, distances, noise, points_of: Frame | str = Frame.BODY) -> StateMeasurement:
        """Measured points that belong to known planes ``n·x = δ``, such as the points of a laser scanner.

        ``points_of`` is the frame of the points, and the planes belong to the other one. The number of an object is the
        distance from the plane, and ``noise`` is its variance.
        """
        x, n = self._rows(points), self._rows(normals)
        a = np.asarray(distances, dtype=np.float64).reshape(-1) / np.linalg.norm(n, axis=1)
        n = self._units(n)
        other = Frame.WORLD if Frame(points_of) is Frame.BODY else Frame.BODY

        def build(motion, field):
            y, dy = self._points(motion, field, x)
            return np.sum(y * n, axis=1) - a, None if field is None else np.sum(dy * n, axis=2)

        m = self._measurement(len(x), np.zeros((len(x), 1)), noise, other, build)
        m.invariant_side = None
        return m

    def _camera_matrix(self, camera, image_dimensions: int | None = None) -> np.ndarray:
        a = np.asarray(getattr(camera, "matrix", camera), dtype=np.float64)
        n = self.states.n
        if a.ndim != 2 or a.shape[1] != n + 1 or a.shape[0] < 2 or image_dimensions not in (None, a.shape[0] - 1):
            raise ValueError(f"expected a camera that maps the homogeneous coordinates of {n} dimensions")
        return a

    def camera_points(self, camera, points, measured, noise, seen_from: Frame | str = Frame.BODY) -> StateMeasurement:
        """The image points of known points, seen by a camera.

        ``camera`` is a :class:`~nuga.geometry.PGaProjectiveMap`, or its matrix P, and takes the coordinates of the sensor frame to the
        image. ``noise`` is the covariance of an image point. Leave out points behind the camera, because P cannot tell them from the
        ones in front of it. NaN means that a number is missing.
        """
        x, p = self._rows(points), self._camera_matrix(camera)

        def build(motion, field):
            y, dy = self._points(motion, field, x)
            h = y @ p[:, :-1].T + p[:, -1]
            depth = h[:, -1:]
            if np.any(depth == 0.0):
                raise ValueError("a point has no image, because it is in the plane of the camera centre")
            u = h[:, :-1] / depth
            if field is None:
                return u, None
            dh = dy @ p[:, :-1].T
            return u, (dh[:, :, :-1] - u * dh[:, :, -1:]) / depth

        m = self._measurement(len(x), measured, noise, seen_from, build)
        m.invariant_side = None
        return m

    def camera_lines(self, camera, points, directions, measured_starts, measured_ends, noise,
                     seen_from: Frame | str = Frame.BODY) -> StateMeasurement:
        """The images of known lines of the three-dimensional space, seen by a camera.

        A measured line is given by two of its points, such as the ends of a segment that a line detector found. They need not be the
        images of special points of the known line. The numbers of an object are the distances of the two points from the image of the
        known line, and ``noise`` is their covariance.
        """
        x, d, p = self._rows(points), self._units(directions), self._camera_matrix(camera, 2)
        if self.states.n != 3:
            raise ValueError("camera_lines needs three dimensions")
        ends = np.stack([np.asarray(e, dtype=np.float64).reshape(len(x), 2) for e in (measured_starts, measured_ends)], axis=1)
        ends = np.concatenate([ends, np.ones((len(x), 2, 1))], axis=2)

        def build(motion, field):
            # The image of the blade x ∧ d of two homogeneous points is the outer product of their images.
            y, dy = self._points(motion, field, x)
            v, dv = self._directions(motion, field, d)
            a, b = y @ p[:, :-1].T + p[:, -1], v @ p[:, :-1].T
            line = np.cross(a, b)
            size = np.linalg.norm(line[:, :2], axis=1)[:, None]
            if np.any(size <= 1e-12 * (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))[:, None]):
                raise ValueError("a line has no image, because it goes through the camera centre or lies at infinity")
            distances = np.einsum("kei,ki->ke", ends, line) / size
            if field is None:
                return distances, None
            rate = np.cross(dy @ p[:, :-1].T, b) + np.cross(a, dv @ p[:, :-1].T)
            growth = np.einsum("ki,pki->pk", line[:, :2], rate[:, :, :2])[:, :, None] / size**2
            return distances, np.einsum("kei,pki->pke", ends, rate) / size - growth * distances

        m = self._measurement(len(x), np.zeros((len(x), 2)), noise, seen_from, build)
        m.invariant_side = None
        return m

    def motor(self, measured: Gaussian) -> StateMeasurement:
        """A measured pose with its own uncertainty."""
        return StateMeasurement(lambda x: x, measured)


class MotorFilter(KalmanFilter):
    """The Kalman filter for a versor X that takes the coordinates of a body to those of the world.

    The first state is a :class:`Gaussian` of :class:`MotorStates`. :attr:`measurements` makes the measurements for
    :meth:`update`.
    """

    def __init__(self, start: Gaussian, mode: UpdateMode | str = UpdateMode.ITERATED, gate: float | None = None,
                 keep_history: bool = True, loss: RobustLoss | None = None) -> None:
        if not isinstance(start.states, MotorStates):
            raise ValueError("the state must be a versor of MotorStates")
        super().__init__(start, mode, gate, keep_history, loss)
        self.measurements = MotorMeasurements(start.states)

    def predict_velocity(self, velocity, time: float, noise=None, frame: Frame | str = Frame.BODY) -> None:
        """A motion with a constant velocity: ``X exp(t v + w)`` for a velocity in the body, ``exp(t v + w) X`` in the world.

        ``velocity`` has the coordinates of :class:`MotorStates`, or is a :class:`RigidVelocity`. ``noise`` is the covariance
        of w, the error of the whole step.
        """
        s = self.states
        if isinstance(velocity, RigidVelocity):
            velocity = s.change_of(velocity.linear, velocity.angular, velocity.scale)
        change = time * np.asarray(velocity, dtype=np.float64)
        step = s.exp(change)
        a = s.commutator_matrix(change)
        q = Covariance.of(noise, s.dimension)
        self._predict_motion(step, q, Frame(frame), lambda is_body: _phi(-a if is_body else a))

    def predict_motion(self, motion: Gaussian, frame: Frame | str = Frame.BODY) -> None:
        """A measured motion M with its uncertainty: ``X M`` for a motion in the body, ``M X`` in the world."""
        self._predict_motion(motion.mean, motion.covariance, Frame(frame), None, motion.states.side)

    def _predict_motion(self, step, q, frame, noise_derivative, side=None) -> None:
        s = self.states
        is_body = s.side is ErrorSide.BODY
        back = s.adjoint(step.get_inverse())
        if noise_derivative is not None:
            # The error of a step on its own body side, or on its own world side.
            side = ErrorSide.BODY if frame is Frame.BODY else ErrorSide.WORLD
            q = q.map(noise_derivative(side is ErrorSide.BODY))

        def evaluate(x):
            if frame is Frame.BODY:
                y = x.compose(step)
                f = back if is_body else np.eye(s.dimension)
                # A body-side error of the step is a body-side error of the result.
                p = q if side is ErrorSide.BODY else q.map(back)
                return y, f, p if is_body else p.map(s.adjoint(y))
            y = step.compose(x)
            f = np.eye(s.dimension) if is_body else s.adjoint(step)
            p = q if side is ErrorSide.WORLD else q.map(s.adjoint(step))
            return y, f, p.map(s.adjoint(y.get_inverse())) if is_body else p

        self.predict_with(evaluate)


__all__ = ["Frame", "MotorFilter", "MotorMeasurements"]
