"""Fits of motors, similarities and conformal maps to measured objects.

Each step multiplies the transformation by the exponential of a small bivector, so the result is always a valid versor.
The residuals are Euclidean distances and differences of unit directions.
"""

from __future__ import annotations

import enum
import math
from typing import Callable, NamedTuple

import numpy as np
from scipy.linalg import expm

from ..calculus.scalar_jet import ScalarJet
from ..calculus.spaces.tangents import SimilitudeTangent, VectorTangent
from ..geometry._rates import _CallSize, cga_similitude, pga_similitude
from ..geometry.motions import VelocityField
from ..geometry.pga import PGaGeometricSpace
from .least_squares import LeastSquaresResult, least_squares


class TransformationGroup(enum.Enum):
    """The transformations that a fit can use."""

    TRANSLATION = "translation"
    ROTATION = "rotation"  # about the origin
    RIGID = "rigid"
    SIMILARITY = "similarity"
    CONFORMAL = "conformal"


class TransformationFitResult(NamedTuple):
    """The result of a fit. A fit that does not converge returns the best transformation that it found."""

    transformation: object
    """The versor in the space of the fit."""
    residuals: np.ndarray
    """The errors of the single coordinates, distances or directions, multiplied by the roots of the weights."""
    is_converged: bool
    iterations: int
    """The number of steps from the best start."""

    @property
    def error(self) -> float:
        """The root of the sum of the squared residuals."""
        return float(np.linalg.norm(self.residuals))


# ---------------------------------------------------------------------------------------------- maps and generators


class _Fields(NamedTuple):
    """The velocity fields of the generators of a group."""

    linear: np.ndarray
    angular: np.ndarray
    scale: np.ndarray
    special: np.ndarray

    @classmethod
    def of_group(cls, group: TransformationGroup, n: int) -> "_Fields":
        g = TransformationGroup
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)] if group is not g.TRANSLATION else []
        parts = [("a", i) for i in range(n)] if group is not g.ROTATION else []
        parts += [("w", ij) for ij in pairs]
        parts += [("s", 0)] if group in (g.SIMILARITY, g.CONFORMAL) else []
        parts += [("b", i) for i in range(n)] if group is g.CONFORMAL else []
        k = len(parts)
        f = cls(np.zeros((k, n)), np.zeros((k, n, n)), np.zeros(k), np.zeros((k, n)))
        for row, (kind, index) in enumerate(parts):
            if kind == "a":
                f.linear[row, index] = 1.0
            elif kind == "w":
                i, j = index
                f.angular[row, i, j], f.angular[row, j, i] = -1.0, 1.0
            elif kind == "s":
                f.scale[row] = 1.0
            else:
                f.special[row, index] = 1.0
        return f

    def combine(self, d: np.ndarray) -> VelocityField:
        return VelocityField(*(np.tensordot(d[None, :], x, 1) for x in self))

    def matrix(self, d: np.ndarray) -> np.ndarray:
        """The generator of a step on the null coordinates (v, w, s) of ``v + w e_o + s e_∞``."""
        a, w, s, b = (np.tensordot(d, x, 1) for x in self)
        n = a.size
        m = np.zeros((n + 2, n + 2))
        m[:n, :n] = w
        m[:n, n] = a
        m[:n, n + 1] = b
        m[n, :n] = b
        m[n, n] = -s
        m[n + 1, :n] = a
        m[n + 1, n + 1] = s
        return m

    def read(self, m: np.ndarray) -> np.ndarray:
        """The coordinates of a generator of a similarity on the null coordinates, the inverse of :meth:`matrix`."""
        n = len(m) - 2
        return self.linear @ m[:n, n] + 0.5 * np.tensordot(self.angular, m[:n, :n], 2) + self.scale * m[n + 1, n + 1]


def _metric_transpose(m: np.ndarray) -> np.ndarray:
    """The adjoint of a matrix in the metric of the null coordinates. It is the inverse of a conformal map."""
    n = m.shape[0] - 2
    metric = np.eye(n + 2)
    metric[n:, n:] = [[0.0, -1.0], [-1.0, 0.0]]
    return metric @ m.T @ metric


def _similarity(s: float, rotation: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The matrix of ``x ↦ s R x + t`` on the null coordinates (v, w, s)."""
    n = t.size
    m = np.zeros((n + 2, n + 2))
    m[:n, :n] = rotation
    m[:n, n] = t / s
    m[n, n] = 1.0 / s
    m[n + 1, :n] = t @ rotation
    m[n + 1, n] = 0.5 * float(t @ t) / s
    m[n + 1, n + 1] = s
    return m


def _decode_similarity(m: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    n = m.shape[0] - 2
    return 1.0 / m[n, n], m[:n, :n], m[:n, n] / m[n, n]


# ----------------------------------------------------------------------------------------------------------- residuals


class _Residuals:
    """Pairs of objects: points, which can have a radius or a direction, and their targets."""

    def __init__(self, x, y, weights) -> None:
        self.x, self.y = x, y  # k × n
        self.roots = np.sqrt(weights)
        self.size = math.sqrt(float(self.roots ** 2 @ (np.sum(y * y, axis=1) + np.sum(x * x, axis=1))))

    def _map(self, m, square=None):
        """The images of the points, or of the centres and the radii of spheres."""
        n = self.x.shape[1]
        s = 0.5 * np.sum(self.x * self.x, axis=1)
        if square is not None:
            s = s - 0.5 * square
        z = np.column_stack([self.x, np.ones(len(s)), s]) @ m.T
        return z[:, :n] / z[:, n:n + 1], z[:, n]

    @staticmethod
    def _velocity(f: _Fields, y) -> np.ndarray:
        """The velocities of the points for each generator, k × n × p."""
        square = 0.5 * np.sum(y * y, axis=1)
        v = f.linear[:, None, :] + np.einsum("pij,kj->pki", f.angular, y) + f.scale[:, None, None] * y \
            + np.einsum("k,pi->pki", square, f.special) - np.einsum("pk,ki->pki", f.special @ y.T, y)
        return np.moveaxis(v, 0, 2)

    def _weighted(self, parts) -> tuple[np.ndarray, np.ndarray | None]:
        """Joins the parts of the residuals. A part has a row for each pair."""
        r, j = [], []
        for value, rates in parts:
            roots = self.roots.reshape((-1,) + (1,) * (value.ndim - 1))
            r.append((roots * value).ravel())
            if rates is not None:
                j.append((roots[..., None] * rates).reshape(-1, rates.shape[-1]))
        return np.concatenate(r), np.concatenate(j) if j else None


class _Points(_Residuals):
    def __call__(self, m, f):
        y, _ = self._map(m)
        return self._weighted([(y - self.y, None if f is None else self._velocity(f, y))])

    def starts(self, group):
        return [_umeyama(self.x, self.y, self.roots ** 2, group)] + _projective_start(self, group)


class _Spheres(_Residuals):
    def __init__(self, x, r, y, s, weights) -> None:
        super().__init__(x, y, weights)
        self.r, self.s = r, s
        self.size = math.hypot(self.size, float(np.linalg.norm(self.roots * s)))

    def __call__(self, m, f):
        c, w = self._map(m, self.r * self.r)
        r = self.r / np.abs(w)
        if f is None:
            return self._weighted([(c - self.y, None), (r - self.s, None)])
        # The image sphere of a conformal map has the centre velocity v(c) - ½ r² b and the radius rate (λ - b·c) r.
        dc = self._velocity(f, c) - 0.5 * np.einsum("k,pi->kip", r * r, f.special)
        dr = r[:, None] * (f.scale - c @ f.special.T)
        return self._weighted([(c - self.y, dc), (r - self.s, dr)])

    def starts(self, group):
        return [_umeyama(self.x, self.y, self.roots ** 2, group, self.r, self.s)]


class _Directed(_Residuals):
    """Lines or planes: points with a unit direction d and targets with a unit direction e."""

    def __init__(self, x, d, y, e, weights, direction_weight, is_line) -> None:
        super().__init__(x, y, weights)
        self.d, self.e, self.is_line = d, e, is_line
        self.factor = math.sqrt(direction_weight)
        self.size = math.hypot(self.size, float(np.linalg.norm(self.roots)))

    def _part(self, z):
        """The part of vectors z (k × n × ...) that counts: across a line, or along the normal of a plane."""
        along = np.einsum("ki,ki...->k...", self.e, z)
        return z - np.einsum("ki,k...->ki...", self.e, along) if self.is_line else along

    def __call__(self, m, f):
        n = self.x.shape[1]
        y, _ = self._map(m)
        parts = [(self._part(y - self.y), None if f is None else self._part(self._velocity(f, y)))]
        if self.d is not None:
            d = self.d @ m[:n, :n].T
            rates = None if f is None else self.factor * np.einsum("pij,kj->kip", f.angular, d)
            parts.append((self.factor * (d - self.e), rates))
        return self._weighted(parts)

    def starts(self, group):
        n = self.x.shape[1]
        g = TransformationGroup
        w = self.roots ** 2
        if group is g.TRANSLATION:
            rotations = [np.eye(n)]
        elif self.d is not None:
            rotations = [_nearest_rotation((w[:, None] * self.e).T @ self.d)]
        else:
            rotations = _rotations(n)
        return [self._with_rotation(r, group) for r in rotations]

    def _with_rotation(self, r, group):
        """The best translation and scaling factor for a rotation. The residuals are linear in both."""
        k, n = self.x.shape
        g = TransformationGroup
        if group is g.ROTATION:
            return _similarity(1.0, r, np.zeros(n))
        z = self.x @ r.T
        columns = [np.broadcast_to(np.eye(n), (k, n, n))]
        right = self.y
        if group is g.SIMILARITY:
            columns.append(z[:, :, None])
        else:
            right = right - z
        shape = (-1,) + (1,) * (1 if self.is_line else 0)
        a = self._part(np.concatenate(columns, axis=2)) * self.roots.reshape(shape + (1,))
        b = self._part(right) * self.roots.reshape(shape)
        u = np.linalg.lstsq(a.reshape(-1, a.shape[-1]), b.ravel(), rcond=1e-10)[0]
        s = float(u[n]) if group is g.SIMILARITY else 1.0
        return _similarity(s if s > 1e-3 else 1.0, r, u[:n])


# ------------------------------------------------------------------------------------------------------------- starts


def _nearest_rotation(m: np.ndarray) -> np.ndarray:
    """The rotation R with the largest ``tr(Rᵀ M)``."""
    u, _, v = np.linalg.svd(m)
    d = np.ones(len(m))
    d[-1] = math.copysign(1.0, float(np.linalg.det(u) * np.linalg.det(v)))
    return (u * d) @ v


def _umeyama(x, y, w, group, r=None, s=None) -> np.ndarray:
    """The optimal translation, rotation, rigid motion or similarity between points."""
    n = x.shape[1]
    g = TransformationGroup
    total = float(np.sum(w))
    a, b = (np.zeros(n), np.zeros(n)) if group is g.ROTATION else (w @ x / total, w @ y / total)
    if group is g.TRANSLATION:
        return _similarity(1.0, np.eye(n), b - a)
    p, q = x - a, y - b
    m = (w[:, None] * q).T @ p
    rotation = _nearest_rotation(m)
    scale = 1.0
    if group in (g.SIMILARITY, g.CONFORMAL):
        top, bottom = float(np.sum(rotation * m)), float(w @ np.sum(p * p, axis=1))
        if r is not None:
            top, bottom = top + float(w @ (r * s)), bottom + float(w @ (r * r))
        scale = top / bottom if top > 0.0 and bottom > 0.0 else 1.0
    return _similarity(scale, rotation, b - scale * rotation @ a)


def _projective_start(points: _Points, group) -> list[np.ndarray]:
    """A conformal map from the linear conditions ``Y ∼ M X`` on the null coordinates."""
    k, n = points.x.shape
    if group is not TransformationGroup.CONFORMAL or k * (n + 1) < (n + 2) ** 2 - 1:
        return []

    def lift(x):
        return np.column_stack([x, np.ones(k), 0.5 * np.sum(x * x, axis=1)])

    x, y = lift(points.x), lift(points.y)
    # The rows of the projector out of Y must vanish on M X.
    projector = np.eye(n + 2) - np.einsum("ki,kj->kij", y, y) / np.sum(y * y, axis=1)[:, None, None]
    rows = np.einsum("k,kij,kl->kijl", points.roots, projector, x / np.linalg.norm(x, axis=1)[:, None]).reshape(-1, (n + 2) ** 2)
    m = np.linalg.svd(rows, full_matrices=False)[2][-1].reshape(n + 2, n + 2)
    size = np.trace(_metric_transpose(m) @ m) / (n + 2)
    if not size > 0.0:
        return []
    m = m / math.sqrt(size)
    if np.sum((x @ m.T)[:, n]) < 0.0:
        m = -m
    # Newton steps to the nearest matrix that keeps the metric.
    for _ in range(30):
        if not np.all(np.isfinite(m)) or np.linalg.cond(m) > 1e8:
            return []
        step = 0.5 * (_metric_transpose(np.linalg.inv(m)) - m)
        m = m + step
        if float(np.linalg.norm(step)) <= 1e-14 * float(np.linalg.norm(m)):
            return [m]
    return []


def _rotations(n: int, count: int = 12) -> list[np.ndarray]:
    """The identity and a fixed set of rotations that covers the group."""
    if n == 2:
        return [np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) for t in 2.0 * math.pi / 6 * np.arange(6)]
    result = [np.eye(n)]
    if n == 1:
        return result
    # The fractions of k² φ look random, and every language gives the same numbers.
    k = np.arange(1.0, 20 * (count - 1) * n * n + 1)
    numbers = (k * k * 0.6180339887498949 % 1.0 - 0.5).reshape(count - 1, 20, n, n)
    for matrices in numbers:
        # The candidate farthest from the rotations so far.
        result.append(min(map(_nearest_rotation, matrices), key=lambda c: max(float(np.sum(c * r)) for r in result)))
    return result


# --------------------------------------------------------------------------------------------------------------- prior


class _Prior:
    """The residuals of an uncertain estimate."""

    def __init__(self, prior, space, group) -> None:
        self.states, self.mean = prior.states, prior.mean
        if getattr(self.states, "geometry", None) is not space or getattr(self.states, "group", None) is not group:
            raise ValueError("the prior must be an uncertain versor of the space and the group of the fit")
        self.factor = prior.covariance.whitening
        self.dimension = len(self.factor)

    def __call__(self, versor, with_rates: bool) -> tuple[np.ndarray, np.ndarray | None]:
        """The residuals, and their derivatives by a velocity of the world."""
        s = self.states
        d = s.difference(self.mean, versor)
        if not with_rates:
            return self.factor @ d, None
        rates = np.linalg.inv(s.move_derivative(self.mean, d))
        if s.side.value == "body":
            rates = rates @ s.adjoint(versor.get_inverse())
        return self.factor @ d, self.factor @ rates


# ---------------------------------------------------------------------------------------------------------------- fits


class TransformationFit:
    """Least-squares fits of the transformations of a group in a geometric space.

    ``space`` is a ``PGaGeometricSpace`` for translations, rotations and rigid motions, or one of the conformal spaces for
    all groups. The points and directions are arrays with one row for each object. The target j belongs to the source j.

    Without a start, the fits of points, spheres, lines and planes start from a closed-form estimate. The fits of points to
    planes and of a function choose the best ``start_count`` rotations of a fixed set, start from each of them and return the
    best result.

    ``prior`` is what is known about the transformation before the fit: a :class:`~nuga.filtering.Gaussian` of
    :class:`~nuga.filtering.MotorStates` for the same space and group. Its error in standard deviations joins the residuals as
    the last ones, so the weights of the objects should be the inverse variances of their coordinates. The covariance can have
    unknown directions but no exact ones.
    """

    def __init__(self, space, group: TransformationGroup | str = TransformationGroup.RIGID, *, max_iterations: int = 100,
                 tolerance: float = 1e-10, start_count: int = 8, prior=None) -> None:
        self.space = space
        self.group = TransformationGroup(group)
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.start_count = start_count
        self._is_pga = isinstance(space, PGaGeometricSpace)
        if self._is_pga and self.group in (TransformationGroup.SIMILARITY, TransformationGroup.CONFORMAL):
            raise ValueError("PGA versors are Euclidean motions. Use a conformal space for this group.")
        self._n = space.euclidean_space_base.dimensions
        self._fields = _Fields.of_group(self.group, self._n)
        self._prior = None if prior is None else _Prior(prior, space, self.group)

    # ------------------------------------------------------------------------------------------------------- objects

    def points(self, source, target, weights=None, start=None) -> TransformationFitResult:
        """Moves points to points. The residuals are the coordinates of the differences."""
        x, y = self._rows(source), self._rows(target)
        return self._fit(_Points(x, y, self._weights(weights, x, y)), start)

    def points_to_planes(self, points, plane_points, plane_normals, weights=None, start=None) -> TransformationFitResult:
        """Moves points to hyperplanes. The residuals are the signed distances.

        A plane has any of its points and a normal of any length.
        """
        x, y, e = self._rows(points), self._rows(plane_points), self._units(plane_normals)
        return self._fit(_Directed(x, None, y, e, self._weights(weights, x, y, e), 1.0, False), start)

    def lines(self, source_points, source_directions, target_points, target_directions, weights=None,
              direction_weight: float = 1.0, start=None) -> TransformationFitResult:
        """Moves lines to lines.

        The residuals are the vector from the target line to the moved source point, and the difference of the unit
        directions times ``√direction_weight``. The directions have an orientation.
        """
        return self._directed(source_points, source_directions, target_points, target_directions, weights, direction_weight,
                              True, start)

    def planes(self, source_points, source_normals, target_points, target_normals, weights=None,
               normal_weight: float = 1.0, start=None) -> TransformationFitResult:
        """Moves hyperplanes to hyperplanes.

        The residuals are the distance from the moved source point to the target plane, and the difference of the unit
        normals times ``√normal_weight``. The normals have an orientation.
        """
        return self._directed(source_points, source_normals, target_points, target_normals, weights, normal_weight,
                              False, start)

    def spheres(self, source_centers, source_radii, target_centers, target_radii, weights=None,
                start=None) -> TransformationFitResult:
        """Moves spheres to spheres. The residuals are the differences of the centres and of the radii."""
        x, y = self._rows(source_centers), self._rows(target_centers)
        r, s = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (source_radii, target_radii))
        if np.any(r < 0.0) or np.any(s < 0.0):
            raise ValueError("a radius must not be negative")
        return self._fit(_Spheres(x, r, y, s, self._weights(weights, x, y, r, s)), start)

    def _directed(self, x, d, y, e, weights, direction_weight, is_line, start):
        if self.group is TransformationGroup.CONFORMAL:
            raise ValueError("a conformal map does not keep lines and planes")
        x, y, d, e = self._rows(x), self._rows(y), self._units(d), self._units(e)
        return self._fit(_Directed(x, d, y, e, self._weights(weights, x, y, d, e), direction_weight, is_line), start)

    def _rows(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self._n or len(x) == 0:
            raise ValueError(f"expected an array with one row of {self._n} numbers for each object")
        return x

    def _units(self, x) -> np.ndarray:
        x = self._rows(x)
        size = np.linalg.norm(x, axis=1)
        if np.any(size == 0.0):
            raise ValueError("a direction must not be zero")
        return x / size[:, None]

    @staticmethod
    def _weights(weights, *objects) -> np.ndarray:
        k = len(objects[0])
        if any(len(x) != k for x in objects):
            raise ValueError("the source and the target need the same number of objects")
        w = np.ones(k) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size != k or np.any(w < 0.0) or not np.any(w > 0.0):
            raise ValueError("expected one weight for each pair, at least one of them positive")
        return w

    def _fit(self, residuals: _Residuals, start) -> TransformationFitResult:
        if isinstance(residuals, _Directed) and self.group is TransformationGroup.CONFORMAL:
            raise ValueError("a conformal map does not keep lines and planes")
        n = self._n
        # Coordinates near the origin with size 1 keep the equations well conditioned.
        x0, y0, unit = np.zeros(n), np.zeros(n), 1.0
        w = residuals.roots ** 2 / np.sum(residuals.roots ** 2)
        if self.group in (TransformationGroup.RIGID, TransformationGroup.SIMILARITY, TransformationGroup.CONFORMAL):
            x0, y0 = w @ residuals.x, w @ residuals.y
            spread = math.sqrt(float(w @ np.sum((residuals.y - y0) ** 2, axis=1)))
            unit = spread if spread > 1e-8 * (1.0 + float(np.linalg.norm(y0))) else 1.0
        local = _similarity(1.0 / unit, np.eye(n), -x0 / unit)
        back = _similarity(unit, np.eye(n), y0)
        residuals.x, residuals.y = (residuals.x - x0) / unit, (residuals.y - y0) / unit
        for name in ("r", "s"):
            if hasattr(residuals, name):
                setattr(residuals, name, getattr(residuals, name) / unit)
        if isinstance(residuals, _Directed):
            # The weight of the directions belongs to the original length unit.
            residuals.factor = residuals.factor / unit
        starts = residuals.starts(self.group) if start is None \
            else [_metric_transpose(back) @ self._to_null_matrix(start) @ _metric_transpose(local)]
        size = residuals.size / unit
        prior = self._prior
        if prior is not None:
            if start is None:
                starts.append(_metric_transpose(back) @ self._to_null_matrix(prior.mean) @ _metric_transpose(local))
            size = math.hypot(size, math.sqrt(prior.dimension) / unit)
            # The generators of the steps in the coordinates of the world.
            turn = np.stack([self._fields.read(back @ self._fields.matrix(e) @ _metric_transpose(back))
                             for e in np.eye(len(self._fields.scale))], axis=1)

        def evaluate(m, with_rates):
            r, j = residuals(m, self._fields if with_rates else None)
            if prior is None:
                return r, j
            r2, j2 = prior(self._from_null_matrix(back @ m @ local), with_rates)
            return np.append(r, r2 / unit), None if j is None else np.vstack([j, j2 @ turn / unit])

        def move(m, d):
            m = expm(self._fields.matrix(d)) @ m
            if self.group is TransformationGroup.CONFORMAL:
                # A map that moves some points nearly to infinity has large entries, and it cannot be stored accurately.
                if not float(np.linalg.norm(m)) <= 1e5:
                    raise ValueError("the step leaves the maps that can be stored")
                # A Newton step to the nearest matrix that keeps the metric removes the rounding errors.
                m = m + 0.5 * m @ (np.eye(len(m)) - _metric_transpose(m) @ m)
            return m

        best = self._best(evaluate, move, starts, size)
        return TransformationFitResult(self._from_null_matrix(back @ best.state @ local), unit * best.residuals,
                                       best.is_converged, best.iterations)

    def _best(self, evaluate, move, starts, size) -> LeastSquaresResult:
        best = None
        if len(starts) > self.start_count:
            starts = sorted(starts, key=lambda x: float(np.linalg.norm(evaluate(x, False)[0])))[:max(1, self.start_count)]
        for start in starts:
            r = least_squares(evaluate, move, start, max_iterations=self.max_iterations, tolerance=self.tolerance, size=size)
            if best is None or not math.isfinite(best.error) or r.error < best.error * (1.0 - 1e-12):
                best = r
            if best.is_converged and best.error <= 1e-13 * size:
                break
        return best

    def _to_null_matrix(self, versor) -> np.ndarray:
        n = self._n
        if self._is_pga or self.group is not TransformationGroup.CONFORMAL:
            r, t, s = self.space.decode_motion(versor)
            return _similarity(s, r, t)
        g = self.space
        basis = np.column_stack([g._from_null_coordinates(np.eye(n), np.zeros(n), np.zeros(n)), g._cga_eo_vector,
                                 -g._cga_ei_neg_vector])
        v, w, s = g._to_null_coordinates(np.asarray(versor.get_isometry_matrix()) @ basis)
        return np.vstack([v, w, s])

    def _from_null_matrix(self, m):
        g, n = self.space, self._n
        if self.group is TransformationGroup.CONFORMAL:
            v, w, s = g._to_null_coordinates(np.eye(n + 2))
            inside = m @ np.vstack([v, w, s])
            return g.minkowski_space_base.similitude_from_isometry_matrix(
                g._from_null_coordinates(inside[:n], inside[n], inside[n + 1]), 1.0)
        s, r, t = _decode_similarity(m)
        result = g.translation(t)
        if self.group is TransformationGroup.TRANSLATION:
            return result
        result = result.compose(g.euclidean_rotation(r)) if self.group is not TransformationGroup.ROTATION \
            else g.euclidean_rotation(r)
        return result.compose(g.scaling(s)) if self.group is TransformationGroup.SIMILARITY else result

    # -------------------------------------------------------------------------------------------------- own functions

    def function(self, residuals: Callable[[SimilitudeTangent], object], start=None) -> TransformationFitResult:
        """Minimises the sum of the squares of the numbers that a function of the versor returns.

        The function gets the versor with its rates as a ``SimilitudeTangent``. It returns a ``ScalarJet``, a
        ``VectorTangent`` or a list of them. The methods of the geometric space accept the versor and what follows from it.
        """
        g = self.space
        to_similitude = pga_similitude if self._is_pga else cga_similitude
        call = _CallSize(g, len(self._fields.scale), self._n)

        def evaluate(versor, with_rates):
            parts = residuals(to_similitude(call, versor, VelocityField(*self._fields)))
            values, rates = [], []
            for part in parts if isinstance(parts, (list, tuple)) else [parts]:
                if isinstance(part, ScalarJet):
                    values.append([part.value])
                    rates.append(np.array(part.coefficients[1:])[:, None])
                elif isinstance(part, VectorTangent):
                    values.append(part.value)
                    rates.append(part.rates)
                else:
                    raise TypeError("the function must return numbers and vectors with rates")
            if self._prior is not None:
                r, j = self._prior(versor, True)
                values.append(r)
                rates.append(j.T)
            return np.concatenate(values), np.concatenate(rates, axis=1).T

        def move(versor, d):
            step = to_similitude(_CallSize(g, 1, self._n), versor, self._fields.combine(d)).bivector_rates[0]
            space = g.galilean_space_base if self._is_pga else g.minkowski_space_base
            return space.bivector_from_coefficients_matrix(step).exp().compose(versor)

        if start is not None:
            starts = [start]
        elif self.group is TransformationGroup.TRANSLATION:
            starts = [g.translation(np.zeros(self._n))]
        else:
            starts = [g.euclidean_rotation(r) for r in _rotations(self._n)]
        if start is None and self._prior is not None:
            starts.append(self._prior.mean)
        size = max(float(np.linalg.norm(evaluate(x, False)[0])) for x in starts)
        best = self._best(evaluate, move, starts, size)
        return TransformationFitResult(best.state, best.residuals, best.is_converged, best.iterations)


__all__ = ["TransformationFit", "TransformationFitResult", "TransformationGroup"]
