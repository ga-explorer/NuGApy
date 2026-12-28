"""Oriented curves, surfaces and solids as domains of integration."""

from __future__ import annotations

import heapq
import math
from typing import Callable, NamedTuple, Sequence

import numpy as np

from ...algebra.algebra import GeometricAlgebra, as_algebra
from ...algebra.multivector import Multivector
from ..multivector_jet import MultivectorJet
from ..scalar_jet import ScalarJet
from ..truncation import Truncation
from .quadrature import QuadratureRule


class IntegralEstimate(NamedTuple):
    """An integral with an estimate of its error."""

    value: object
    error: float
    """The estimated error. It compares every piece with its parts, so it is usually much larger than the real error."""
    evaluations: int
    """The number of points at which the function was evaluated."""
    converged: bool
    """Whether the estimated error is within the tolerance."""


class _Cell:
    """One oriented piece: the image of a box ``[0, 1]^m`` or of the simplex ``u_i ≥ 0, Σ u_i ≤ 1``."""

    __slots__ = ("algebra", "sign", "dimension")

    def __init__(self, algebra: GeometricAlgebra, sign: float, dimension: int) -> None:
        self.algebra, self.sign, self.dimension = algebra, sign, dimension

    def points(self, order):
        """The position, the oriented blade of the tangent vectors, and the weight at every node."""
        raise NotImplementedError


class _MappedCell(_Cell):
    """The image of a box or a simplex of parameters. ``base + basis·u`` are the coordinates of the parametrization."""

    __slots__ = ("map", "base", "basis", "is_simplex", "periodic")

    def __init__(self, algebra, map: Callable, base: np.ndarray, basis: np.ndarray, sign: float, is_simplex: bool,
                 periodic: tuple[bool, ...]) -> None:
        super().__init__(algebra, sign, basis.shape[1])
        self.map, self.base, self.basis, self.is_simplex, self.periodic = map, base, basis, is_simplex, periodic

    def with_sign(self, sign: float) -> "_MappedCell":
        return _MappedCell(self.algebra, self.map, self.base, self.basis, sign, self.is_simplex, self.periodic)

    def rule(self, order) -> QuadratureRule:
        m = self.dimension
        counts = [order] * m if np.isscalar(order) else list(order)
        if len(counts) != m:
            raise ValueError(f"expected one order for each of the {m} coordinates")
        if self.is_simplex:
            return QuadratureRule.simplex(m, max(counts))
        return QuadratureRule.product([QuadratureRule.periodic(4 * c) if p else QuadratureRule.gauss_legendre(c)
                                       for c, p in zip(counts, self.periodic)])

    def points(self, order):
        m = self.dimension
        if m == 0:
            yield _vector_value(self.map(*map(float, self.base))), self.algebra.scalar(self.sign), 1.0
            return
        rule = self.rule(order)
        truncation = Truncation.directions(m)
        rates = self.basis.tolist()
        for u, w in zip(self.base + rule.nodes @ self.basis.T, rule.weights):
            x = self.map(*(ScalarJet(truncation, (c, *r)) for c, r in zip(u.tolist(), rates)))
            blade = self.algebra.scalar(self.sign)
            for i in range(m):
                blade = blade.op(x.derivative(i + 1) if isinstance(x, MultivectorJet) else self.algebra.zero())
            yield _vector_value(x), blade, float(w)

    def faces(self) -> "list[_MappedCell]":
        m = self.dimension
        out = []

        def add(base, basis, sign, periodic):
            out.append(_MappedCell(self.algebra, self.map, base, basis, sign, self.is_simplex and m > 2, periodic))

        if self.is_simplex:
            corners = [self.base, *(self.base + self.basis[:, i] for i in range(m))]
            for i in range(m + 1):
                rest = corners[:i] + corners[i + 1:]
                add(rest[0], np.stack([c - rest[0] for c in rest[1:]], axis=1) if m > 1 else np.zeros((len(self.base), 0)),
                    self.sign * (-1.0) ** i, (False,) * (m - 1))
            return out
        for i in range(m):
            if self.periodic[i]:
                continue  # the two faces are the same and have opposite signs
            basis, periodic = np.delete(self.basis, i, axis=1), self.periodic[:i] + self.periodic[i + 1:]
            sign = self.sign * (-1.0) ** i
            add(self.base + self.basis[:, i], basis, sign, periodic)
            add(self.base, basis, -sign, periodic)
        return out

    def split(self) -> "list[_MappedCell]":
        m = self.dimension
        if not self.is_simplex:
            return [_MappedCell(self.algebra, self.map, self.base + 0.5 * self.basis @ np.array(c, dtype=float), 0.5 * self.basis,
                                self.sign, False, (False,) * m) for c in np.ndindex(*(2,) * m)]
        corners = np.stack([self.base, *(self.base + self.basis[:, i] for i in range(m))])
        return [_MappedCell(self.algebra, self.map, c[0], (c[1:] - c[0]).T, self.sign, True, self.periodic) for c in _halves(corners)]


class _SimplexCell(_Cell):
    """A flat simplex with the given corners, one in each row. ``key`` has the numbers of the corners in a mesh."""

    __slots__ = ("corners", "key", "_blade")

    def __init__(self, algebra, corners: np.ndarray, sign: float, key: tuple | None = None) -> None:
        super().__init__(algebra, sign, corners.shape[0] - 1)
        self.corners, self.key, self._blade = corners, key, None

    def with_sign(self, sign: float) -> "_SimplexCell":
        return _SimplexCell(self.algebra, self.corners, sign, self.key)

    @property
    def blade(self) -> Multivector:
        if self._blade is None:
            blade = self.algebra.scalar(self.sign)
            for v in self.corners[1:] - self.corners[0]:
                blade = blade.op(self.algebra.vector(v))
            self._blade = blade
        return self._blade

    def points(self, order):
        m = self.dimension
        if m == 0:
            yield self.algebra.vector(self.corners[0]), self.blade, 1.0
            return
        rule = QuadratureRule.simplex(m, order if np.isscalar(order) else max(order))
        for x, w in zip(self.corners[0] + rule.nodes @ (self.corners[1:] - self.corners[0]), rule.weights):
            yield self.algebra.vector(x), self.blade, float(w)

    def faces(self) -> "list[_SimplexCell]":
        m = self.dimension
        return [_SimplexCell(self.algebra, np.delete(self.corners, i, axis=0), self.sign * (-1.0) ** i,
                             None if self.key is None else self.key[:i] + self.key[i + 1:]) for i in range(m + 1)]

    def split(self) -> "list[_SimplexCell]":
        return [_SimplexCell(self.algebra, c, self.sign) for c in _halves(self.corners)]


def _halves(corners: np.ndarray) -> list[np.ndarray]:
    """The two parts of a simplex that is cut in the middle of its longest edge."""
    n = len(corners)
    _, i, j = max(((float(np.sum((corners[i] - corners[j]) ** 2)), -i, -j) for i in range(n) for j in range(i + 1, n)))
    middle = 0.5 * (corners[-i] + corners[-j])
    a, b = corners.copy(), corners.copy()
    a[-j] = middle
    b[-i] = middle
    return [a, b]


def _vector_value(x) -> Multivector:
    x = x.value if isinstance(x, MultivectorJet) else x
    if not isinstance(x, Multivector) or (x and not x.is_k_vector(1)):
        raise ValueError("the points of a domain are vectors")
    return x


def _parity(key: Sequence[int]) -> float:
    """The sign of the permutation that sorts different numbers."""
    return -1.0 if sum(key[i] > key[j] for i in range(len(key)) for j in range(i + 1, len(key))) % 2 else 1.0


def _size(x) -> float:
    return x.enorm() if isinstance(x, Multivector) else float(np.linalg.norm(x)) if isinstance(x, np.ndarray) else abs(x)


class IntegrationDomain:
    """A sum of oriented pieces of the same dimension: points, curves, surfaces or solids in the vectors of an algebra.

    The domains can be added, subtracted and reversed with ``+`` and ``-``. A minus sign reverses the orientation. The order of the
    parameters of a piece gives its orientation, and :meth:`boundary` has the orientation of Stokes' theorem.

    In the methods, ``order`` is the number of Gauss nodes for every coordinate, or a sequence with a number for each of them. A periodic
    coordinate gets four times as many nodes at equal distances.
    """

    def __init__(self, cells: Sequence[_Cell]) -> None:
        cells = tuple(cells)
        if not cells:
            raise ValueError("a domain needs at least one piece")
        if len({c.dimension for c in cells}) != 1 or any(c.algebra != cells[0].algebra for c in cells):
            raise ValueError("the pieces of a domain have the same dimension and the same algebra")
        self._cells = cells

    # ------------------------------------------------------------------------------------------------------ factories

    @classmethod
    def from_parametrization(cls, f: Callable, bounds: Sequence[tuple[float, float]], *, periodic: bool | Sequence[bool] = False,
                             simplex: bool = False) -> "IntegrationDomain":
        """The points ``f(u_1, …, u_m)`` for coordinates between the given bounds. f returns a vector and must work on numbers with
        derivatives, so use the functions of ``nuga.calculus``, such as ``cos``.

        ``periodic`` says which coordinates close on themselves, as an angle does. They have no boundary. ``simplex=True`` keeps only
        the points with ``Σ (u_i − a_i)/(b_i − a_i) ≤ 1``.
        """
        bounds = np.array(bounds, dtype=np.float64).reshape(-1, 2)
        m = len(bounds)
        flags = (bool(periodic),) * m if isinstance(periodic, (bool, np.bool_)) else tuple(map(bool, periodic))
        if m == 0 or len(flags) != m or not np.all(np.isfinite(bounds)):
            raise ValueError("expected two finite bounds for each coordinate, and one periodic flag for each")
        if simplex and any(flags):
            raise ValueError("a simplex has no periodic coordinates")
        first = _vector_value(f(*bounds[:, 0].tolist()))
        return cls([_MappedCell(first.algebra, f, bounds[:, 0], np.diag(bounds[:, 1] - bounds[:, 0]), 1.0, simplex, flags)])

    @classmethod
    def curve(cls, f: Callable, start: float, end: float, *, periodic: bool = False) -> "IntegrationDomain":
        """The curve ``f(t)`` from start to end."""
        return cls.from_parametrization(f, [(start, end)], periodic=periodic)

    @classmethod
    def simplex(cls, points: Sequence[Multivector]) -> "IntegrationDomain":
        """The point, segment, triangle, tetrahedron … with the given corners, in this order."""
        points = list(points)
        if not points:
            raise ValueError("a simplex needs at least one corner")
        ga = points[0].algebra
        return cls.mesh(ga, _coordinates(ga, points), [range(len(points))])

    @classmethod
    def polyline(cls, points: Sequence[Multivector], *, closed: bool = False) -> "IntegrationDomain":
        """The segments from each point to the next one."""
        points = list(points)
        if len(points) < 2:
            raise ValueError("a polyline needs at least two points")
        n = len(points)
        ga = points[0].algebra
        return cls.mesh(ga, _coordinates(ga, points), [(i, (i + 1) % n) for i in range(n if closed else n - 1)])

    @classmethod
    def box(cls, corner: Multivector, edges: Sequence[Multivector]) -> "IntegrationDomain":
        """The parallelepiped with the given corner and edges, such as a rectangle or a brick."""
        edges = list(edges)
        if not edges:
            raise ValueError("a box needs at least one edge")
        return cls.from_parametrization(lambda *u: sum((c * e for c, e in zip(u, edges)), corner), [(0.0, 1.0)] * len(edges))

    @classmethod
    def mesh(cls, algebra, points, simplices: Sequence[Sequence[int]]) -> "IntegrationDomain":
        """A mesh of segments, triangles or tetrahedra. ``points`` has the coordinates of one point in each row, and ``simplices`` the
        numbers of the corners of each element. The order of the corners gives the orientation."""
        algebra = as_algebra(algebra)
        points = np.array(points, dtype=np.float64)
        if points.ndim != 2 or not np.all(np.isfinite(points)):
            raise ValueError("expected a matrix with the finite coordinates of one point in each row")
        keys = [tuple(int(i) for i in s) for s in simplices]
        for k in keys:
            if len(set(k)) != len(k) or min(k) < 0 or max(k) >= len(points):
                raise ValueError(f"{k} is not a list of different numbers of points")
        return cls([_SimplexCell(algebra, points[list(k)], 1.0, k) for k in keys])

    # ----------------------------------------------------------------------------------------------------- properties

    @property
    def algebra(self) -> GeometricAlgebra:
        """The algebra of the points."""
        return self._cells[0].algebra

    @property
    def dimension(self) -> int:
        """0 for points, 1 for curves, 2 for surfaces and 3 for solids."""
        return self._cells[0].dimension

    def __len__(self) -> int:
        """The number of pieces."""
        return len(self._cells)

    def __add__(self, other):
        return IntegrationDomain(self._cells + other._cells) if isinstance(other, IntegrationDomain) else NotImplemented

    def __neg__(self):
        return IntegrationDomain([c.with_sign(-c.sign) for c in self._cells])

    def __sub__(self, other):
        return self + (-other) if isinstance(other, IntegrationDomain) else NotImplemented

    def __repr__(self) -> str:
        return f"IntegrationDomain(dimension={self.dimension}, pieces={len(self)})"

    def boundary(self) -> "IntegrationDomain | None":
        """The oriented boundary, or None if the domain has none. Elements of a mesh lose the faces that they share."""
        if self.dimension == 0:
            return None
        out, shared = [], {}
        for cell in self._cells:
            for face in cell.faces():
                if isinstance(face, _SimplexCell):
                    # Faces with the same corners in space are the same, also if they come from different meshes.
                    corners = [tuple(c) for c in (face.corners + 0.0).tolist()]
                    order = sorted(range(len(corners)), key=corners.__getitem__)
                    entry = shared.setdefault(tuple(corners[i] for i in order), [0.0, face, _parity(order)])
                    entry[0] += face.sign * _parity(order)
                else:
                    out.append(face)
        for count, face, parity in shared.values():
            out += [face.with_sign(math.copysign(1.0, count) * parity)] * round(abs(count))
        return IntegrationDomain(out) if out else None

    def cone(self, apex: Multivector) -> "IntegrationDomain":
        """All segments from a point to this domain. The cone of a closed surface with outward orientation is the solid inside: parts
        that the segments cover twice have opposite signs, so the apex can be anywhere.

        For m-dimensional D the boundary of the cone is D minus the cone of the boundary of D."""
        p = _coordinates(self.algebra, [apex])[0]
        cells: list[_Cell] = []
        for c in self._cells:
            if isinstance(c, _SimplexCell):
                cells.append(_SimplexCell(c.algebra, np.vstack([p, c.corners]), c.sign))
            else:
                n, m = c.basis.shape
                if c.is_simplex:
                    raise ValueError("the cone of a curved simplex is not available; use a box of parameters")
                f = c.map
                basis = np.zeros((n + 1, m + 1))
                basis[0, 0], basis[1:, 1:] = 1.0, c.basis
                cells.append(_MappedCell(c.algebra, lambda t, *u, f=f: apex + t * (f(*u) - apex), np.concatenate([[0.0], c.base]), basis,
                                         c.sign, False, (False, *c.periodic)))
        return IntegrationDomain(cells)

    # ------------------------------------------------------------------------------------------------------ integrals

    def integrate(self, f: Callable, *, order=8):
        """``∫ f(x) |dX|``, the integral of a field with the length, area or volume. f returns a number, a multivector or an array.

        The size of a piece is always positive, so the orientation does not matter. For the boundary points of a curve, use
        :meth:`integrate_directed`."""
        return self._sum(self._undirected(f), order)

    def integrate_directed(self, f: Callable, *, order=8):
        """``∫ f(x, dX)`` of a function that is linear in the directed measure dX, a blade of the tangent space.

        Examples are ``lambda x, dx: F(x).sp(dx)`` for the work of a force and ``lambda x, dS: dS * F(x)``. The fundamental theorem says
        that the integral of ``f(x, dS)`` over the boundary is the integral of ``Σ_i ∂_i f(x, e^i ⌋ dX)`` over the domain, where
        the derivative ∂_i does not act on dX. For points, dX is the sign of the point."""
        return self._sum(f, order)

    def integrate_adaptive(self, f: Callable, *, relative_tolerance: float = 1e-10, absolute_tolerance: float = 1e-14, order=8,
                           max_evaluations: int = 200_000) -> IntegralEstimate:
        """As :meth:`integrate`, with pieces that are cut until the estimated error is within the tolerance. Use it for functions that
        change fast in a small region or that are not smooth."""
        return self._adaptive(self._undirected(f), relative_tolerance, absolute_tolerance, order, max_evaluations)

    def integrate_directed_adaptive(self, f: Callable, *, relative_tolerance: float = 1e-10, absolute_tolerance: float = 1e-14, order=8,
                                    max_evaluations: int = 200_000) -> IntegralEstimate:
        """As :meth:`integrate_directed`, with pieces that are cut until the estimated error is within the tolerance."""
        return self._adaptive(f, relative_tolerance, absolute_tolerance, order, max_evaluations)

    @staticmethod
    def _undirected(f: Callable) -> Callable:
        return lambda x, blade: f(x) * blade.norm()

    def _sum(self, f: Callable, order):
        total = None
        for c in self._cells:
            v = _cell_integral(c, f, order)[0]
            total = v if total is None else total + v
        return total

    def _adaptive(self, f, relative, absolute, order, limit) -> IntegralEstimate:
        if self.dimension == 0:
            return IntegralEstimate(self._sum(f, order), 0.0, len(self), True)
        groups, evaluations, serial = [], 0, 0

        def refine(cell, value) -> None:
            nonlocal evaluations, serial
            children = []
            total = None
            for c in cell.split():
                v, n = _cell_integral(c, f, order)
                evaluations += n
                children.append((c, v))
                total = v if total is None else total + v
            error = _size(total - value)
            if not math.isfinite(error):
                raise ValueError("the function has values that are not finite")
            heapq.heappush(groups, (-error, serial, total, children))
            serial += 1

        for cell in self._cells:
            v, n = _cell_integral(cell, f, order)
            evaluations += n
            refine(cell, v)
        while True:
            value = None
            for g in groups:
                value = g[2] if value is None else value + g[2]
            error = -math.fsum(g[0] for g in groups)
            if error <= max(absolute, relative * _size(value)) or evaluations >= limit:
                return IntegralEstimate(value, error, evaluations, error <= max(absolute, relative * _size(value)))
            # Cut all pieces with an error near the largest one, so that the sum above is not computed for each of them.
            largest = -groups[0][0]
            while groups and -groups[0][0] >= 0.25 * largest and evaluations < limit:
                for c, v in heapq.heappop(groups)[3]:
                    refine(c, v)

    # ----------------------------------------------------------------------------------------------- sizes and moments

    def measure(self, *, order=8) -> float:
        """The length, area or volume. For points it is their number."""
        return float(self.integrate(lambda x: 1.0, order=order))

    def directed_measure(self, *, order=8) -> Multivector:
        """``∫ dX``. For a plane area it is the area times the unit bivector of the plane, and for a closed surface it is zero."""
        return self.integrate_directed(lambda x, blade: blade, order=order)

    def moments(self, density: Callable | None = None, *, signed: bool = False, order=8) -> "Moments":
        """The mass, the centroid and the second moments. The density is a function of the position, by default 1.

        ``signed=True`` counts the volume of the pieces with the opposite orientation as negative, as the cone of a closed surface needs
        it. The domain must then have the dimension of the space."""
        ga = self.algebra
        n = ga.dimension
        if n is None:
            raise ValueError("the moments need an algebra with a fixed dimension")
        if signed and self.dimension != n:
            raise ValueError("signed moments need a domain with the dimension of the space")
        if density is None and all(isinstance(c, _SimplexCell) for c in self._cells) and self.dimension > 0:
            return self._mesh_moments(signed)
        scale = math.sqrt(abs(float(np.linalg.det(ga.metric_matrix(n))))) if signed else 1.0
        top = tuple(range(n))

        def f(x, blade):
            w = blade[top] * scale if signed else blade.norm()
            if density is not None:
                w *= density(x)
            v = np.append(x.to_vector(n), 1.0)
            return w * np.outer(v, v)

        return Moments._of(ga, self._sum(f, order))

    def _mesh_moments(self, signed: bool) -> "Moments":
        # ∫ x xᵀ over a simplex with the corners v_i and the size V is V (Σ v_i v_iᵀ + s sᵀ) / ((m + 1)(m + 2)) with s = Σ v_i.
        n, m = self.algebra.dimension, self.dimension
        corners = np.stack([c.corners for c in self._cells])
        edges = corners[:, 1:] - corners[:, :1]
        metric = np.asarray(self.algebra.metric_matrix(n))
        if signed:
            sizes = np.linalg.det(edges) * np.array([c.sign for c in self._cells]) * math.sqrt(abs(float(np.linalg.det(metric))))
        else:
            sizes = np.sqrt(np.abs(np.linalg.det(edges @ metric @ edges.transpose(0, 2, 1))))
        sizes = sizes / math.factorial(m)
        x = np.concatenate([corners, np.ones((len(corners), m + 1, 1))], axis=2)
        s = x.sum(axis=1)
        total = np.einsum("c,cki,ckj->ij", sizes, x, x) + np.einsum("c,ci,cj->ij", sizes, s, s)
        return Moments._of(self.algebra, total / ((m + 1) * (m + 2)))


def _coordinates(ga: GeometricAlgebra, points: Sequence[Multivector]) -> np.ndarray:
    n = max((p.span_dimension for p in points), default=0) if ga.dimension is None else ga.dimension
    return np.stack([_vector_value(p).to_vector(n) for p in points])


def _cell_integral(cell: _Cell, f: Callable, order) -> tuple:
    total, count = None, 0
    for x, blade, w in cell.points(order):
        v = f(x, blade) * w
        total = v if total is None else total + v
        count += 1
    return total, count


class Moments:
    """The mass, the centroid and the second moments of a domain."""

    def __init__(self, algebra: GeometricAlgebra, mass: float, centroid: Multivector, second_moment: np.ndarray) -> None:
        self.algebra = algebra
        self.mass = mass
        """``∫ ρ |dX|``: the length, area or volume if the density is 1."""
        self.centroid = centroid
        """The centre of mass."""
        self.second_moment = second_moment
        """The matrix ``∫ ρ (x − c)(x − c)ᵀ |dX|`` for the centroid c."""

    @classmethod
    def _of(cls, algebra, total: np.ndarray) -> "Moments":
        mass = float(total[-1, -1])
        if abs(mass) <= 1e-14 * np.max(np.abs(total)):
            raise ValueError("the mass is zero, so there is no centroid")
        c = total[:-1, -1] / mass
        s = total[:-1, :-1] - mass * np.outer(c, c)
        return cls(algebra, mass, algebra.vector(c), 0.5 * (s + s.T))

    def second_moment_about(self, point: Multivector) -> np.ndarray:
        """The matrix ``∫ ρ (x − p)(x − p)ᵀ |dX|`` for any point p."""
        d = (self.centroid - point).to_vector(len(self.second_moment))
        return self.second_moment + self.mass * np.outer(d, d)

    def inertia(self, space, point: Multivector | None = None):
        """The inertia as a :class:`~nuga.forms.BilinearForm` J of a Euclidean space with three dimensions: ``J(ω, ω)/2`` is the energy
        of the rotation with the angular velocity ω about the point, by default the centroid."""
        from ...forms import BilinearForm

        if self.second_moment.shape != (3, 3) or not np.array_equal(self.algebra.metric_matrix(3), np.eye(3)):
            raise ValueError("the inertia for an axis exists in three Euclidean dimensions; use second_moment in other spaces")
        s = self.second_moment if point is None else self.second_moment_about(point)
        return BilinearForm.from_matrix(space, np.trace(s) * np.eye(3) - s)


__all__ = ["IntegralEstimate", "IntegrationDomain", "Moments"]
