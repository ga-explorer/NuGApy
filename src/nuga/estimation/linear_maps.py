"""Fits of linear maps, affine maps, homographies and cameras to measured points and lines."""

from __future__ import annotations

import math

import numpy as np

from ..calculus.spaces.tangents import SubspaceTangent
from ..filtering.consistency import chi_squared_quantile
from ..geometry.projective_maps import PGaProjectiveMap
from ..kernels.utils import real_array
from ..outermorphisms import Outermorphism
from ..spaces.euclidean import EuclideanQuadraticSpace
from .least_squares import least_squares

_GOLDEN = 0.6180339887498949


class MapFitResult:
    """A fitted map and its uncertainty."""

    def __init__(self, map_, covariance, residuals, line_residuals, weights, standard_deviation, is_converged, iterations) -> None:
        self.map = map_
        """The :class:`~nuga.outermorphisms.Outermorphism` or the :class:`~nuga.geometry.PGaProjectiveMap`."""
        self.covariance = covariance
        """The covariance of the numbers of the matrix, row by row. It is singular if the matrix has fixed numbers or a fixed norm. It
        holds NaN if the data have no redundancy and no standard deviation was given."""
        self.residuals = residuals
        """The differences between the image of each source point and its target, one row for each point."""
        self.line_residuals = line_residuals
        """The distances of the two measured points of each line from the image of the source line, one row for each line."""
        self.weights = weights
        """The weights of the robust loss, first for the points and then for the lines. A wrong measurement has a weight near 0."""
        self.standard_deviation = standard_deviation
        """The standard deviation of a measured number with the weight 1: the given one, or the one that the residuals show."""
        self.is_converged = is_converged
        self.iterations = iterations

    @property
    def matrix(self) -> np.ndarray:
        """The matrix of the map. The one of a homography or a camera has the norm 1, and the depths of the points are positive."""
        return self.map.matrix

    @property
    def error(self) -> float:
        """The root of the sum of the squared residuals, without weights."""
        return math.hypot(float(np.linalg.norm(self.residuals)), float(np.linalg.norm(self.line_residuals)))

    def point_covariance(self, point) -> np.ndarray:
        """The covariance of the image of an exact point, because of the uncertainty of the map."""
        a = self.matrix
        x = real_array(point).reshape(-1)
        if not isinstance(self.map, PGaProjectiveMap):
            j = np.kron(np.eye(a.shape[0]), x)
        else:
            j = _point_rows(a, np.append(x, 1.0)[None])[1][0]
        return j @ self.covariance @ j.T

    def subspace_covariance(self, subspace, covariance=None) -> "Gaussian":
        """The image of a subspace and its covariance, because of the uncertainty of the map and of the subspace.

        The result has the coordinates of :class:`~nuga.filtering.SubspaceStates` in the output space, whose metric must be positive
        definite. ``covariance`` is the one of the subspace in the same kind of coordinates in the input space. Without it the subspace is
        exact. The two errors are independent.

        For a homography or a camera, the subspaces belong to Euclidean spaces of homogeneous coordinates: a point x is the vector
        ``(x, 1)``, and a line is the span of two of them."""
        from ..filtering.covariance import Covariance
        from ..filtering.gaussian import Gaussian
        from ..filtering.states import SubspaceStates

        if not np.all(np.isfinite(self.covariance)):
            raise ValueError("The covariance of the map is not known. Give the standard deviation of the measurements.")
        a, q = self.matrix, subspace.basis_matrix
        m, n = a.shape
        if isinstance(self.map, PGaProjectiveMap):
            f = Outermorphism.from_matrix(EuclideanQuadraticSpace.euclidean(n), a, EuclideanQuadraticSpace.euclidean(m))
        else:
            f = self.map
        states, image = SubspaceStates(f.output_space, subspace.subspace_dimensions), f.map_subspace(subspace)

        def rates(da: np.ndarray) -> np.ndarray:
            return states.read_rates(SubspaceTangent._from_frame(image, subspace.weight, a @ q, da, np.zeros(len(da))))[1]

        by_map = rates(np.einsum("ri,jc->ijrc", np.eye(m), q).reshape(m * n, m, -1))
        result = Covariance.of(self.covariance, m * n).map(by_map)
        if covariance is not None:
            source = SubspaceStates(f.input_space, subspace.subspace_dimensions)
            changes = source.with_rates(subspace, np.eye(source.dimension))
            result = result.plus(Covariance.of(covariance, source.dimension).map(rates(a @ changes.basis_rates)))
        return Gaussian(states, image, result)


# ------------------------------------------------------------------------------------------------------- the residuals


def _point_rows(a: np.ndarray, x: np.ndarray):
    """The images of homogeneous points and their derivatives by the numbers of the matrix."""
    h = x @ a.T
    u = h[:, :-1] / h[:, -1:]
    q = u.shape[1]
    # The change of the image is the change of h[:q] minus u times the one of the depth, divided by the depth.
    factor = np.concatenate([np.broadcast_to(np.eye(q), (len(x), q, q)), -u[:, :, None]], axis=2) / h[:, -1, None, None]
    return u, (factor[:, :, :, None] * x[:, None, None, :]).reshape(len(x), q, a.size)


def _line_rows(a: np.ndarray, x: np.ndarray, y: np.ndarray, ends: np.ndarray):
    """The distances of measured points (k × 2 × 3) from the images of the lines x ∧ y, and their derivatives."""
    p, q = x @ a.T, y @ a.T
    line = np.cross(p, q)
    size = np.linalg.norm(line[:, :2], axis=1)[:, None]
    distances = np.einsum("kei,ki->ke", ends, line) / size
    unit = line / size
    unit[:, 2] = 0.0
    e = (ends - distances[:, :, None] * unit[:, None, :]) / size[:, :, None]
    by_p, by_q = np.cross(q[:, None, :], e), np.cross(e, p[:, None, :])
    j = by_p[:, :, :, None] * x[:, None, None, :] + by_q[:, :, :, None] * y[:, None, None, :]
    return distances, j.reshape(len(x), 2, a.size)


class _Data:
    """Points and lines in coordinates in which their centre is 0 and their size is about 1."""

    def __init__(self, source, target, lines, target_lines, weights, line_weights, is_centered: bool) -> None:
        n, q = source.shape[1], target.shape[1]
        self.points, self.lines = len(source), len(lines)
        self.to_source = _normalization(np.concatenate([source, lines.reshape(-1, n)]), is_centered)
        self.to_target = _normalization(np.concatenate([target, target_lines.reshape(-1, q)]), is_centered)
        self.x = _homogeneous(source) @ self.to_source.T
        self.u = (_homogeneous(target) @ self.to_target.T)[:, :-1]
        self.start, self.end = (_homogeneous(lines[:, i]) @ self.to_source.T for i in (0, 1))
        self.ends = _homogeneous(target_lines.reshape(-1, q)).reshape(-1, 2, q + 1) @ self.to_target.T
        self.scale = float(self.to_target[0, 0])
        self.weights = np.concatenate([weights, line_weights])
        self.sizes = np.array([q] * self.points + [2] * self.lines, dtype=int)
        self.count = int(np.sum(self.sizes))
        self.shape = (q + 1, n + 1)

    def equations(self) -> list[np.ndarray]:
        """For each object the rows of the linear equations ``R vec(A) = 0``, divided by their standard deviations."""
        q, n = self.shape[0] - 1, self.shape[1]
        rows = np.zeros((self.points, q, self.shape[0], n))
        for i in range(q):
            rows[:, i, i] = -self.x
            rows[:, i, q] = self.u[:, i, None] * self.x
        result = [np.sqrt(w) * r for w, r in zip(self.weights, rows.reshape(self.points, q, self.shape[0] * n))]
        for k in range(self.lines):
            line = np.cross(self.ends[k, 0], self.ends[k, 1])
            size = np.linalg.norm(line[:2])
            if not size > 0.0:
                raise ValueError("The two measured points of a line must be different.")
            result.append(math.sqrt(self.weights[self.points + k]) / size * np.stack([np.outer(line, self.start[k]).ravel(),
                                                                                     np.outer(line, self.end[k]).ravel()]))
        return result

    def residuals(self, a: np.ndarray):
        """The residuals and their derivatives in standard deviations, for each object."""
        roots = np.sqrt(self.weights)
        u, j = _point_rows(a, self.x)
        r, rates = list(roots[:self.points, None] * (u - self.u)), list(roots[:self.points, None, None] * j)
        if self.lines:
            d, j = _line_rows(a, self.start, self.end, self.ends)
            r += list(roots[self.points:, None] * d)
            rates += list(roots[self.points:, None, None] * j)
        return r, rates


def _homogeneous(x: np.ndarray) -> np.ndarray:
    return np.column_stack([x, np.ones(len(x))])


def _normalization(x: np.ndarray, is_centered: bool) -> np.ndarray:
    n = x.shape[1]
    center = np.mean(x, axis=0) if is_centered else np.zeros(n)
    size = math.sqrt(float(np.mean(np.sum((x - center) ** 2, axis=1))) / n)
    if not (size > 0.0 and math.isfinite(size)):
        raise ValueError("The data must be finite, and they must not all be the same point.")
    t = np.eye(n + 1) / size
    t[:n, n], t[n, n] = -center / size, 1.0
    return t


# ---------------------------------------------------------------------------------------------------------- the method


class _Linear:
    """Matrices ``[[L, t], [0, 1]]``, where t is 0 for a linear map."""

    def __init__(self, shape, has_translation: bool) -> None:
        q, n = shape[0] - 1, shape[1] - 1
        free = np.zeros(shape, dtype=bool)
        free[:q, :n] = True
        free[:q, n] = has_translation
        self.free = np.eye(free.size)[:, free.ravel()]
        self.fixed = np.zeros(shape)
        self.fixed[q, n] = 1.0

    @property
    def count(self) -> int:
        return self.free.shape[1]

    def basis(self, a):
        return self.free

    def solve(self, rows):
        d, _, rank, _ = np.linalg.lstsq(rows @ self.free, -rows @ self.fixed.ravel(), rcond=1e-12)
        return None if rank < self.count else self.fixed + (self.free @ d).reshape(self.fixed.shape)

    def normalize(self, a):
        return a


class _Projective:
    """Matrices of norm 1."""

    def __init__(self, shape) -> None:
        self.shape = shape

    @property
    def count(self) -> int:
        return self.shape[0] * self.shape[1] - 1

    def basis(self, a):
        """An orthonormal basis of the steps that keep the norm: the columns of a reflection."""
        v = a.ravel()
        p = int(np.argmax(np.abs(v)))
        w = v.copy()
        w[p] += math.copysign(1.0, v[p])
        return np.delete(np.eye(v.size) - np.outer(w, 2.0 / float(w @ w) * w), p, axis=1)

    def solve(self, rows):
        # Zero rows make the matrix square, so that the last singular vector exists.
        missing = max(self.count + 1 - len(rows), 0)
        _, s, v = np.linalg.svd(np.vstack([rows, np.zeros((missing, rows.shape[1]))]), full_matrices=False)
        return None if s[self.count - 1] <= 1e-12 * s[0] else v[-1].reshape(self.shape)

    def normalize(self, a):
        return a / np.linalg.norm(a)


def _robust(r, rates, deviation: float, loss):
    """Residuals whose sum of squares is the loss, and their derivatives."""
    if loss is None:
        return r / deviation, None if rates is None else rates / deviation
    r = r / deviation
    s, m = float(r @ r), r.size
    weight = loss.weight(s, m)
    if s < 1e-14:
        k = math.sqrt(weight)
        return k * r, None if rates is None else k * rates / deviation
    cost = loss.cost(s, m)
    k = math.sqrt(cost / s)
    if rates is None:
        return k * r, None
    rates = rates / deviation
    # The derivative of k by s is (w s - ρ) / (2 k s²).
    return k * r, k * rates + np.outer(r, (weight * s - cost) / (k * s * s) * (r @ rates))


def _median(x: np.ndarray) -> float:
    return float(np.median(x))


@np.errstate(all="ignore")
def _fit(data: _Data, family, loss, deviation, start_count: int, max_iterations: int, tolerance: float):
    """The matrix, its covariance, the weights, the standard deviation, the number of steps and whether the method converged."""
    if data.count < family.count:
        raise ValueError(f"The map has {family.count} unknown numbers, but the data have only {data.count}.")
    if not np.all(np.isfinite(data.x)) or not np.all(np.isfinite(data.u)) or not np.all(np.isfinite(data.ends)):
        raise ValueError("The data must be finite.")
    equations = data.equations()
    units = np.array([math.sqrt(chi_squared_quantile(0.5, int(m))) for m in data.sizes])
    redundancy = data.count - family.count

    def median_deviation(r) -> float:
        """The standard deviation that explains the median of the errors, which up to half of the data cannot spoil."""
        lengths = np.array([np.linalg.norm(x) for x in r]) / units
        return max(_median(lengths) * math.sqrt(data.count / max(redundancy, 1)), 1e-12)

    def quality(a) -> float:
        r = data.residuals(a)[0]
        if not all(np.all(np.isfinite(x)) for x in r):
            return math.inf
        if deviation is None:
            return median_deviation(r)
        return sum(loss.cost(float(x @ x) / deviation**2, x.size) for x in r)

    a = family.solve(np.concatenate(equations))
    if loss is not None:
        # Small sets of objects, of which some have no wrong measurement. The numbers are the same in every language.
        starts, needed, k = [] if a is None else [a], family.count, 0
        for _ in range(start_count):
            chosen, numbers = [], 0
            while numbers < needed:
                k += 1
                i = int(len(equations) * (k * k * _GOLDEN % 1.0))
                if i not in chosen:
                    chosen.append(i)
                    numbers += int(data.sizes[i])
            candidate = family.solve(np.concatenate([equations[i] for i in chosen]))
            if candidate is not None:
                starts.append(candidate)
        a = min(starts, key=quality, default=None)
    if a is None:
        raise ValueError("The data do not determine the map, for example because the points lie in a plane or on a line.")

    def minimize(a, sigma):
        def evaluate(a, with_rates):
            basis = family.basis(a) if with_rates else None
            parts = [_robust(r, j @ basis if with_rates else None, sigma, loss) for r, j in zip(*data.residuals(a))]
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]) if with_rates else None

        return least_squares(evaluate, lambda a, d: family.normalize(a + (family.basis(a) @ d).reshape(a.shape)), a,
                             max_iterations=max_iterations, tolerance=tolerance, size=math.sqrt(data.count) / sigma)

    if loss is None or deviation is not None:
        result = minimize(a, 1.0 if loss is None else deviation)
        steps = result.iterations
    else:
        sigma, steps = median_deviation(data.residuals(a)[0]), 0
        for _ in range(20):
            result = minimize(a, sigma)
            a, last, steps = result.state, sigma, steps + result.iterations
            sigma = median_deviation(data.residuals(a)[0])
            if abs(sigma - last) <= 1e-6 * last:
                break
    a = result.state
    r, rates = data.residuals(a)
    if deviation is not None:
        sigma = deviation
    elif loss is None:
        sigma = math.sqrt(sum(float(x @ x) for x in r) / redundancy) if redundancy > 0 else math.nan
    weights = np.ones(len(r)) if loss is None else np.array([loss.weight(float(x @ x) / sigma**2, x.size) for x in r])
    basis = family.basis(a)
    j = np.concatenate([math.sqrt(w) * (x @ basis) for w, x in zip(weights, rates)])
    _, s, v = np.linalg.svd(j, full_matrices=False)
    if not s[-1] > 1e-11 * s[0]:
        raise ValueError("The data do not determine the map, for example because the points lie in a plane or on a line.")
    if redundancy <= 0 and deviation is None:
        sigma = math.nan
    root = basis @ (v.T * (sigma / s))
    return a, root @ root.T, weights, sigma, steps, result.is_converged


def _rows(x, n: int, name: str) -> np.ndarray:
    a = np.zeros((0, n)) if x is None else np.atleast_2d(real_array(x))
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError(f"The {name} must have rows of {n} numbers.")
    return a


def _weights(weights, count: int) -> np.ndarray:
    w = np.ones(count) if weights is None else real_array(weights).reshape(-1)
    if w.size != count or not np.all((w > 0.0) & np.isfinite(w)):
        raise ValueError("Expected one positive weight for each object.")
    return w


def _solve(data: _Data, family, loss, deviation, start_count, max_iterations, tolerance, build) -> MapFitResult:
    if deviation is not None and not deviation > 0.0:
        raise ValueError("The standard deviation must be positive.")
    a, covariance, weights, sigma, steps, converged = _fit(
        data, family, loss, None if deviation is None else deviation * data.scale, start_count, max_iterations, tolerance)
    back = np.linalg.inv(data.to_target)
    if isinstance(family, _Projective) and np.sum(np.sign(np.concatenate([data.x, data.start, data.end]) @ a[-1])) < 0.0:
        a = -a
    matrix, turn = back @ a @ data.to_source, np.kron(back, data.to_source.T)
    if isinstance(family, _Projective):
        size = float(np.linalg.norm(matrix))
        matrix = matrix / size
        turn = (np.eye(matrix.size) - np.outer(matrix, matrix)) @ turn / size
    covariance = turn @ covariance @ turn.T
    r = [x / math.sqrt(w) / data.scale for x, w in zip(data.residuals(a)[0], data.weights)]
    return MapFitResult(*build(matrix, 0.5 * (covariance + covariance.T)), np.array(r[:data.points]).reshape(data.points, data.shape[0] - 1),
                        np.array(r[data.points:]).reshape(data.lines, 2), weights, sigma / data.scale, converged, steps)


# ------------------------------------------------------------------------------------------------------- the interface


def fit_outermorphism(input_space, source, target, output_space=None, *, weights=None, loss=None, standard_deviation=None,
                      start_count: int = 200, max_iterations: int = 100, tolerance: float = 1e-10) -> MapFitResult:
    """The linear map that takes the rows of ``source`` to the ones of ``target`` with the smallest errors.

    The errors are differences of coordinates in the output space. See :class:`ProjectiveMapFit` for the other arguments."""
    output_space = output_space or input_space
    x, y = _rows(source, input_space.dimensions, "source"), _rows(target, output_space.dimensions, "target")
    if len(x) != len(y) or not len(x):
        raise ValueError("Every source needs one target.")
    q, n = output_space.dimensions, input_space.dimensions
    data = _Data(x, y, np.zeros((0, 2, n)), np.zeros((0, 2, q)), _weights(weights, len(x)), np.ones(0), False)
    keep = [i * (n + 1) + j for i in range(q) for j in range(n)]
    return _solve(data, _Linear(data.shape, False), loss, standard_deviation, start_count, max_iterations, tolerance,
                  lambda a, c: (Outermorphism.from_matrix(input_space, a[:q, :n], output_space), c[np.ix_(keep, keep)]))


class ProjectiveMapFit:
    """Least-squares fits of affine maps, homographies and cameras.

    The spaces are two :class:`~nuga.geometry.PGaGeometricSpace`. The map is a homography if they have the same dimension, and a camera
    if the output space has one dimension less. With ``is_affine`` it is an affine map between any two spaces.

    The errors are distances in the output space. Without a loss, all errors have a normal distribution. A loss of :mod:`nuga.filtering`,
    such as ``StudentTLoss()``, limits the influence of wrong measurements. The fit then starts from ``start_count`` small sets of the
    data and takes the best one. ``standard_deviation`` is the one of a measured number with the weight 1. If it is not given, the fit
    estimates it from the residuals.
    """

    def __init__(self, input_space, output_space=None, *, is_affine: bool = False, loss=None, standard_deviation: float | None = None,
                 start_count: int = 200, max_iterations: int = 100, tolerance: float = 1e-10) -> None:
        self.input_space = input_space
        self.output_space = output_space or input_space
        self.is_affine = is_affine
        self.loss = loss
        self.standard_deviation = standard_deviation
        self.start_count = start_count
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def fit(self, source=None, target=None, source_lines=None, target_lines=None, *, weights=None, line_weights=None) -> MapFitResult:
        """The map that fits points and lines together.

        The points are rows of numbers, and the target i belongs to the source i. Lines need a plane as the output space. ``source_lines``
        and ``target_lines`` hold two points of each line, as arrays of the size k × 2 × n and k × 2 × 2. The measured points of a line
        need not be the images of the given ones."""
        n, q = (s.galilean_space_base.dimensions - 1 for s in (self.input_space, self.output_space))
        x, y = _rows(source, n, "source"), _rows(target, q, "target")
        lines = np.zeros((0, 2, n)) if source_lines is None else real_array(source_lines)
        measured = np.zeros((0, 2, q)) if target_lines is None else real_array(target_lines)
        if lines.shape[1:] != (2, n) or measured.shape[1:] != (2, q):
            raise ValueError(f"The lines must have the sizes k × 2 × {n} and k × 2 × {q}.")
        if len(x) != len(y) or len(lines) != len(measured) or not len(x) + len(lines):
            raise ValueError("Every source needs one target.")
        if len(lines) and q != 2:
            raise ValueError("Lines need a plane as the output space.")
        data = _Data(x, y, lines, measured, _weights(weights, len(x)), _weights(line_weights, len(lines)), True)
        family = _Linear(data.shape, True) if self.is_affine else _Projective(data.shape)
        return _solve(data, family, self.loss, self.standard_deviation, self.start_count, self.max_iterations, self.tolerance,
                      lambda a, c: (PGaProjectiveMap(self.input_space, self.output_space, a), c))


__all__ = ["MapFitResult", "ProjectiveMapFit", "fit_outermorphism"]
