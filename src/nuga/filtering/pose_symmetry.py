"""The symmetry that a set of markers gives to the error of a measured pose."""

from __future__ import annotations

import itertools

import numpy as np

from ..symmetry.groups import FiniteMatrixGroup
from ..symmetry.modes import ModeDecomposition
from .covariance import Covariance
from .states import MotorStates


def marker_symmetries(markers, kinds=None, tolerance: float = 1e-9) -> list[np.ndarray]:
    """The orthogonal matrices, also with reflections, that map a set of points to itself.

    They leave the origin where it is, so subtract the centre of the points first. ``kinds`` are labels, and only points with the
    same label can change places. ``tolerance`` is relative to the largest distance from the origin.

    If the points do not span the space, the matrices also act on the directions that are orthogonal to all points. There, the
    result contains the signed permutations of an orthonormal basis, which have the same invariant matrices as all rotations.
    """
    p = np.atleast_2d(np.array(markers, dtype=np.float64))
    count, n = p.shape
    labels = [0] * count if kinds is None else list(kinds)
    if len(labels) != count:
        raise ValueError("each marker needs one label")
    lengths = np.linalg.norm(p, axis=1)
    limit = tolerance * float(np.max(lengths, initial=0.0))
    # Points that span the same space as all points. The ones with the fewest possible images come first.
    images = [[j for j in range(count) if labels[i] == labels[j] and abs(lengths[i] - lengths[j]) <= limit] for i in range(count)]
    chosen, basis = [], np.zeros((n, 0))
    for i in sorted(range(count), key=lambda i: len(images[i])):
        rest = p[i] - basis @ (basis.T @ p[i])
        if np.linalg.norm(rest) > max(1e-6 * lengths[i], limit):
            chosen.append(i)
            basis = np.column_stack([basis, rest / np.linalg.norm(rest)])
    across = np.linalg.svd(basis)[0][:, basis.shape[1]:] if basis.shape[1] else np.eye(n)
    k = across.shape[1]
    turns = [across[:, order] * signs @ across.T for order in itertools.permutations(range(k)) for signs in
             itertools.product((1.0, -1.0), repeat=k)]
    gram, found = p @ p.T, []
    square = limit * float(np.max(lengths, initial=0.0))

    def is_symmetry(r: np.ndarray) -> bool:
        distances = np.linalg.norm((p @ r.T)[:, None] - p[None], axis=2)
        near = np.argmin(distances, axis=1)
        return bool(np.all(distances[range(count), near] <= 10.0 * limit)) and all(labels[i] == labels[j] for i, j in enumerate(near))

    def search(targets: list[int]) -> None:
        if len(targets) < len(chosen):
            i = chosen[len(targets)]
            for j in images[i]:
                if all(abs(gram[i, a] - gram[j, b]) <= 2.0 * square for a, b in zip(chosen, targets)):
                    search([*targets, j])
            return
        # The orthogonal matrix that maps the chosen points to their images.
        u, _, vt = np.linalg.svd(p[targets].T @ np.linalg.pinv(p[chosen].T)) if chosen else (np.zeros((n, 0)), None, np.zeros((0, n)))
        r = u[:, :len(chosen)] @ vt[:len(chosen)]
        if is_symmetry(r):
            found.extend(r + t for t in turns)

    search([])
    return found


class PoseSymmetry:
    """The symmetry of the error of a pose that is measured with a set of points.

    An isometry that maps the set of points to itself acts on the velocities of the body. If the errors of the points are equal
    in all directions, then the information of the measurement commutes with this action. So entries of the covariance are zero, and
    others are equal, for every size of the errors and every pose.

    For a pose with the error on the body side, ``markers`` are points of the body in its own coordinates, which a fixed sensor
    measures. For the world side, they are fixed points in the coordinates of the world, which a sensor on the body measures.
    ``kinds`` are labels. Give points with different variances different labels.
    """

    def __init__(self, states: MotorStates, markers, kinds=None, tolerance: float = 1e-9) -> None:
        p = np.atleast_2d(np.array(markers, dtype=np.float64))
        n = states.n
        if p.shape[1] != n:
            raise ValueError("the markers have the wrong dimension")
        f = states._fields
        has_linear = bool(np.any(f.linear))
        self.states = states
        self.center = np.mean(p, axis=0) if has_linear else np.zeros(n)
        """The fixed point of the symmetries: the mean of the markers, or the origin for a group without translations."""
        self.rotations = marker_symmetries(p - self.center, kinds, tolerance)
        """The orthogonal matrices that map the markers to themselves."""
        self.to_center = np.eye(states.dimension)
        """The matrix of the change of coordinates to the velocity of the point :attr:`center`."""
        if has_linear:
            self.to_center += f.linear @ (f.angular @ self.center + np.outer(f.scale, self.center)).T
        actions = [f.linear @ r @ f.linear.T + 0.5 * np.einsum("aij,ik,jl,bkl->ab", f.angular, r, r, f.angular)
                   + np.outer(f.scale, f.scale) for r in self.rotations]
        self.modes = ModeDecomposition(FiniteMatrixGroup(f"symmetry of {len(p)} markers", _generators(actions)))
        """The modes of the coordinates at the centre."""
        generic = np.random.default_rng(1).uniform(-1.0, 1.0, (states.dimension,) * 2)
        self.pattern = np.abs(self.modes.group.average(generic + generic.T)) > 1e-9
        """True for the entries of a covariance at the centre that can be different from zero."""

    @property
    def group(self) -> FiniteMatrixGroup:
        """The action on the coordinates at the centre."""
        return self.modes.group

    def center_covariance(self, covariance) -> Covariance:
        """The covariance of the coordinates at the centre."""
        return Covariance.of(covariance, self.states.dimension).map(self.to_center)

    def defect(self, covariance) -> float:
        """The largest entry of a covariance at the centre that does not have the symmetry, relative to its largest entry."""
        return self.modes.defect(self.center_covariance(covariance).matrix)

    def average(self, covariance) -> Covariance:
        """The nearest covariance at the centre with the symmetry, in the coordinates of the states."""
        p = Covariance.from_matrix(self.group.average(self.center_covariance(covariance).matrix))
        return p.map(np.linalg.inv(self.to_center))


def _generators(matrices: list[np.ndarray]) -> list[np.ndarray]:
    """Some of the matrices of a finite group that generate all of it."""
    def key(m: np.ndarray) -> bytes:
        return (np.round(m, 6) + 0.0).tobytes()

    n = len(matrices[0])
    result: list[np.ndarray] = []
    known = {key(np.eye(n)): np.eye(n)}
    for m in matrices:
        if key(m) in known:
            continue
        result.append(m)
        known, new = {key(np.eye(n)): np.eye(n)}, [np.eye(n)]
        while new:
            products = [g @ x for x in new for g in result]
            new = []
            for x in products:
                if key(x) not in known:
                    known[key(x)] = x
                    new.append(x)
    return result or [np.eye(n)]


__all__ = ["PoseSymmetry", "marker_symmetries"]
