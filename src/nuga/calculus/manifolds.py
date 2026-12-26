"""Curved surfaces of any dimension as vector manifolds: tangent spaces, derivatives of fields, and curvature.

The definitions are those of Hestenes and Sobczyk, *Clifford Algebra to Geometric Calculus*, chapters 4 and 5. A surface is
given by a parametrisation or by equations, and every quantity belongs to one of its points::

    ga = GeometricAlgebra.euclidean(3)
    e = [ga.vector(*row) for row in np.eye(3)]
    torus = VectorManifold.from_parametrization(
        lambda u, v: (2 + 0.5 * cos(v)) * (cos(u) * e[0] + sin(u) * e[1]) + 0.5 * sin(v) * e[2], 2)
    p = torus.at(0.3, 1.0)
    p.sectional_curvature(*p.tangent_vectors)

    sphere = VectorManifold.from_equations(lambda x: (x * x).scalar_part - 1.0)
    p = sphere.at(e[2])
    p.laplacian(lambda x: x[0])

The functions work on numbers and multivectors that carry derivatives, so the results are exact up to rounding. The metric can
be indefinite, but the tangent space must not contain a null vector that is orthogonal to it. The cost grows as 2ⁿ, because
fields are multivectors.
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Callable, NamedTuple, Sequence

import numpy as np

from ..algebra.multivector import Multivector
from .multivector_jet import MultivectorJet
from .scalar_jet import ScalarJet
from .truncation import Truncation

_SINGULAR = 1e-12


def _coefficient(x, k: int):
    """Derivative k of a result, or 0 for a constant."""
    return x.derivative(k) if isinstance(x, (MultivectorJet, ScalarJet)) else 0.0


def _is_singular(a: np.ndarray) -> bool:
    s = np.linalg.svd(a, compute_uv=False)
    return s.size > 0 and not s[-1] > _SINGULAR * s[0]


class VectorManifold:
    """A surface of any dimension in the vectors of a geometric algebra."""

    def __init__(self, at: Callable[..., "ManifoldPoint"]) -> None:
        self._at = at

    def at(self, *point) -> "ManifoldPoint":
        """The geometry at one point: the coordinates for a parametrisation, or the vector x for equations.

        For equations ``f(x) = c`` the surface goes through the given point, so c is the value of f there.
        """
        return self._at(*point)

    @classmethod
    def from_parametrization(cls, f: Callable, dimension: int, *, n: int | None = None) -> "VectorManifold":
        """The surface of the vectors ``f(u_1, …, u_m)``. ``n`` is the dimension of the space, if the algebra has none."""
        m = dimension
        if m < 1:
            raise ValueError("the surface needs at least one dimension")

        truncation = Truncation.multilinear(2)

        def second(u, i: int, j: int):
            return f(*(ScalarJet(truncation, [c, float(k == i), float(k == j), 0.0]) for k, c in enumerate(u)))

        def at(*u) -> ManifoldPoint:
            if len(u) != m:
                raise ValueError(f"expected {m} coordinates")
            u = [float(c) for c in u]
            jets = {(i, j): second(u, i, j) for i, j in combinations_with_replacement(range(m), 2)}
            x = jets[0, 0].value
            size = _space_dimension(x, n)
            tangents = np.stack([jets[i, i].derivative(1).to_vector(size) for i in range(m)], axis=1)
            curves = np.zeros((size, m, m))
            for (i, j), jet in jets.items():
                curves[:, i, j] = curves[:, j, i] = jet.derivative(3).to_vector(size)
            return ManifoldPoint(x, tangents, curves, u)

        return cls(at)

    @classmethod
    def from_equations(cls, f: Callable, *, n: int | None = None) -> "VectorManifold":
        """The surface on which ``f(x)`` is constant. f returns a number or a sequence of numbers. Each number lowers the
        dimension of the surface by one, and the gradients must be independent."""

        def evaluate(x) -> list:
            r = f(x)
            return list(r) if isinstance(r, (tuple, list)) else [r]

        def at(x: Multivector) -> ManifoldPoint:
            size = _space_dimension(x, n)
            metric = x.algebra.metric_matrix(size)
            units = list(x.algebra.vectors(np.eye(size)))
            values = evaluate(MultivectorJet.from_directions(x, units))
            slopes = np.array([[float(_coefficient(v, k + 1)) for k in range(size)] for v in values])
            c = slopes.shape[0]
            if c >= size:
                raise ValueError("there are too many equations for a surface")
            scale = np.linalg.norm(slopes, axis=1)
            if np.any(scale == 0.0) or _is_singular(slopes / scale[:, None]):
                raise ValueError("the gradients of the equations are zero or dependent, so the surface has no tangent space")
            if _is_singular(metric):
                raise ValueError("the curvature of a surface needs a metric that is not degenerate")
            normals = np.linalg.solve(metric, slopes.T)
            tangents = np.linalg.qr(slopes.T, mode="complete")[0][:, c:]
            if np.linalg.det(np.column_stack([normals, tangents])) < 0.0:
                tangents[:, -1] *= -1.0
            m = size - c
            # A curve in the surface has f'' = 0, so the normal part of its acceleration follows from the second derivatives.
            seconds = np.zeros((c, m, m))
            truncation = Truncation.multilinear(2)
            vectors = list(x.algebra.vectors(tangents))
            for i, j in combinations_with_replacement(range(m), 2):
                values = evaluate(MultivectorJet(truncation, [x, vectors[i], vectors[j], x._new({})]))
                seconds[:, i, j] = seconds[:, j, i] = [float(_coefficient(v, 3)) for v in values]
            gram = slopes @ normals
            if _is_singular(gram / np.outer(scale, scale)):
                raise ValueError("the tangent space contains a null vector that is orthogonal to it")
            curves = -np.einsum("nc,cij->nij", normals @ np.linalg.inv(gram), seconds)
            return ManifoldPoint(x, tangents, curves, None)

        return cls(at)


def _space_dimension(x: Multivector, n: int | None) -> int:
    d = x.algebra.dimension if n is None else n
    if d is None:
        raise ValueError("the algebra has no fixed dimension; pass n")
    if not x.is_k_vector(1) and x:
        raise ValueError("the points of a surface are vectors")
    return d


class PrincipalCurvatures(NamedTuple):
    """The principal curvatures of a hypersurface, from the largest to the smallest."""

    values: np.ndarray
    directions: list[Multivector]
    """The orthogonal unit vectors of the principal directions."""


class ManifoldPoint:
    """The tangent space and the curvature of a surface at one point.

    Arguments that are vectors are projected onto the tangent space first. A field is a function of the position vector x. On a
    surface with a parametrisation it can also be a function of the coordinates, with ``of_coordinates=True``.
    """

    def __init__(self, x: Multivector, tangents: np.ndarray, curves: np.ndarray, coordinates: list[float] | None) -> None:
        self.position = x
        self.algebra = x.algebra
        self._u = coordinates
        self._t = tangents
        self._n, self._m = tangents.shape
        self._metric = np.asarray(self.algebra.metric_matrix(self._n), dtype=np.float64)
        gram = tangents.T @ self._metric @ tangents
        size = np.linalg.norm(tangents, axis=0)
        if np.any(size == 0.0) or _is_singular(tangents / size):
            raise ValueError("the tangent vectors are dependent at this point, so the surface has no tangent space there")
        if _is_singular(gram / np.outer(size, size)):
            raise ValueError("the tangent space contains a null vector that is orthogonal to it")
        self._gram = 0.5 * (gram + gram.T)
        self._inverse = np.linalg.inv(self._gram)
        self._inverse = 0.5 * (self._inverse + self._inverse.T)
        self._reciprocal = tangents @ self._inverse
        # The tangent parts of the accelerations are the Christoffel symbols, the normal parts the second fundamental form.
        self._christoffel = np.einsum("nk,nij->kij", self._metric @ self._reciprocal, curves)
        self._second = curves - np.einsum("nk,kij->nij", tangents, self._christoffel)
        self._curves = curves
        blade = self.algebra.scalar(1.0)
        for v in self.algebra.vectors(tangents):
            blade = blade.op(v)
        self._volume = float(np.sqrt(abs(np.linalg.det(self._gram))))
        self.tangent_blade = blade / self._volume
        """The unit blade of the tangent space, with the orientation of the coordinates. For equations it has the orientation in
        which the gradients and the tangent blade together give the orientation of the space."""
        self._blade_inverse = self.tangent_blade.reverse() / self.tangent_blade.norm_squared()

    # ------------------------------------------------------------------------------------------------ tangent space

    @property
    def dimension(self) -> int:
        """The dimension of the surface."""
        return self._m

    @property
    def tangent_vectors(self) -> list[Multivector]:
        """A basis of the tangent space: the derivatives by the coordinates, or for equations an orthonormal basis in the
        Euclidean metric."""
        return list(self.algebra.vectors(self._t))

    @property
    def reciprocal_vectors(self) -> list[Multivector]:
        """The reciprocal vectors of :attr:`tangent_vectors`."""
        return list(self.algebra.vectors(self._reciprocal))

    @property
    def gram_matrix(self) -> np.ndarray:
        """The metric of the surface in the basis :attr:`tangent_vectors`."""
        return self._gram.copy()

    @property
    def normal(self) -> Multivector:
        """The unit normal N of a hypersurface. ``N ∧ tangent_blade`` has the orientation of the space."""
        if self._m != self._n - 1:
            raise ValueError("only a hypersurface has one normal")
        # The Euclidean complement of the tangent vectors is M N.
        q = np.linalg.qr(self._t, mode="complete")[0][:, -1]
        v = np.linalg.solve(self._metric, q)
        v = v / np.sqrt(abs(v @ self._metric @ v))
        if np.linalg.det(np.column_stack([v, self._t])) < 0.0:
            v = -v
        return self.algebra.vector(v)

    def project(self, a):
        """The projection of a multivector onto the tangent space."""
        return (a | self.tangent_blade) * self._blade_inverse

    def _coordinates(self, a) -> np.ndarray:
        """The components of the tangent part of a vector in the basis of the tangent vectors."""
        v = a.to_vector(self._n) if isinstance(a, Multivector) else np.asarray(a, dtype=np.float64)
        return self._reciprocal.T @ (self._metric @ v)

    def _vector(self, x: np.ndarray) -> Multivector:
        return self.algebra.vector(x)

    # -------------------------------------------------------------------------------------------- derivatives of fields

    def _evaluate(self, field: Callable, truncation: Truncation, first: Sequence[tuple[int, int]], mixed, of_coordinates: bool):
        """The field on a curve or surface in the manifold. ``first`` has pairs of a coefficient and a tangent vector."""
        if of_coordinates:
            if self._u is None:
                raise ValueError("a surface given by equations has no coordinates")
            jets = []
            for k, u in enumerate(self._u):
                c = [u] + [0.0] * (truncation.size - 1)
                for index, i in first:
                    c[index] = float(k == i)
                jets.append(ScalarJet(truncation, c))
            return field(*jets)
        c = [self.position] + [self.position._new({})] * (truncation.size - 1)
        for index, i in first:
            c[index] = self._vector(self._t[:, i])
        if mixed is not None:
            c[3] = self._vector(mixed)
        return field(MultivectorJet(truncation, c))

    def _rates(self, field: Callable, of_coordinates: bool) -> list:
        """The derivatives of a field along the tangent vectors."""
        r = self._evaluate(field, Truncation.directions(self._m), [(i + 1, i) for i in range(self._m)], None, of_coordinates)
        return [_coefficient(r, i + 1) for i in range(self._m)]

    def directional_derivative(self, field: Callable, a, *, covariant: bool = False, of_coordinates: bool = False):
        """``a·∂F``, the derivative of a field along a tangent vector. ``covariant=True`` projects it onto the tangent space."""
        total = self.algebra.scalar(0.0)
        for c, d in zip(self._coordinates(a), self._rates(field, of_coordinates)):
            total = total + float(c) * d
        return self.project(total) if covariant else total

    def vector_derivative(self, field: Callable, *, part: str = "full", covariant: bool = False,
                          of_coordinates: bool = False) -> Multivector:
        """``∂F = Σ x^i ∂_i F`` for the tangent vectors x_i of the surface and their reciprocal vectors.

        ``part`` is ``'full'``, ``'inner'`` for ``∂·F`` or ``'outer'`` for ``∂∧F``. ``covariant=True`` projects the result onto
        the tangent space, which gives the derivative ∇F of a field in the surface.
        """
        products = {"full": Multivector.gp, "inner": Multivector.lcp, "outer": Multivector.op}
        if part not in products:
            raise ValueError("part must be 'full', 'inner' or 'outer'")
        total = self.algebra.scalar(0.0)
        for up, d in zip(self.reciprocal_vectors, self._rates(field, of_coordinates)):
            total = total + products[part](up, d if isinstance(d, Multivector) else self.algebra.scalar(d))
        return self.project(total) if covariant else total

    def gradient(self, field: Callable, *, of_coordinates: bool = False) -> Multivector:
        """The gradient of a function with real values, a tangent vector."""
        return self.vector_derivative(field, of_coordinates=of_coordinates)

    def divergence(self, field: Callable, *, of_coordinates: bool = False) -> Multivector:
        """``∇·F``, the covariant divergence of a field in the surface."""
        return self.vector_derivative(field, part="inner", covariant=True, of_coordinates=of_coordinates)

    def curl(self, field: Callable, *, of_coordinates: bool = False) -> Multivector:
        """``∇∧F``, the covariant curl of a field in the surface."""
        return self.vector_derivative(field, part="outer", covariant=True, of_coordinates=of_coordinates)

    def laplacian(self, field: Callable, *, of_coordinates: bool = False):
        """``∇·∇F``, the Laplacian of the covariant derivative. For a function with real values this is the Laplace-Beltrami
        operator. The multivectors of the field must belong to the surface."""
        m = self._m
        truncation = Truncation.multilinear(2)
        first, second, is_scalar = [None] * m, {}, False
        for i, j in combinations_with_replacement(range(m), 2):
            r = self._evaluate(field, truncation, [(1, i), (2, j)], self._curves[:, i, j], of_coordinates)
            is_scalar = not isinstance(r, (MultivectorJet, Multivector))
            second[i, j] = _coefficient(r, 3)
            if i == j:
                first[i] = _coefficient(r, 1)
        contracted = np.einsum("kij,ij->k", self._christoffel, self._inverse)
        weights = {(i, j): float(self._inverse[i, j]) * (1.0 if i == j else 2.0) for i, j in second}
        if is_scalar:
            return float(sum(weights[k] * second[k] for k in second) - contracted @ np.array(first))
        first = [d if isinstance(d, Multivector) else self.algebra.scalar(d) for d in first]
        total = self.algebra.scalar(0.0)
        for k, d in second.items():
            total = total + weights[k] * d
        for c, d in zip(contracted, first):
            total = total - float(c) * d
        # The projection turns with the tangent space: P ∂_i (P ∂_j F) = P ∂_i ∂_j F + P (∂_i P) ∂_j F.
        square = self.tangent_blade.norm_squared()
        for i in range(m):
            up = self.algebra.scalar(0.0)
            for j in range(m):
                up = up + float(self._inverse[i, j]) * first[j]
            rate = self._blade_rate(np.eye(m)[i])
            total = total + (up | rate) * self._blade_inverse + (up | self.tangent_blade) * (rate.reverse() / square)
        return self.project(total)

    def _blade_rate(self, a: np.ndarray) -> Multivector:
        """The derivative of the unit tangent blade along the tangent vector with components a."""
        turned = np.einsum("nij,i->nj", self._second, a)
        total = self.algebra.scalar(0.0)
        for j in range(self._m):
            columns = self._t.copy()
            columns[:, j] = turned[:, j]
            blade = self.algebra.scalar(1.0)
            for v in self.algebra.vectors(columns):
                blade = blade.op(v)
            total = total + blade
        return total / self._volume

    # ------------------------------------------------------------------------------------------------------ curvature

    def _dot(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The metric inner products of the vectors in the first axis of a and b."""
        return np.tensordot(a, self._metric @ b.reshape(self._n, -1), axes=(0, 0)).reshape(a.shape[1:] + b.shape[1:])

    def second_fundamental_form(self, a, b) -> Multivector:
        """The normal part of the derivative along a of a tangent field with the value b. It is symmetric."""
        return self._vector(np.einsum("nij,i,j->n", self._second, self._coordinates(a), self._coordinates(b)))

    def shape_bivector(self, a) -> Multivector:
        """``S(a) = I⁻¹ a·∂I`` for the unit tangent blade I: the angular velocity of the tangent space along a.

        The second fundamental form of a and b is ``b·S(a)``.
        """
        return (self._blade_inverse * self._blade_rate(self._coordinates(a))).grade(2)

    def shape_operator(self, a, normal=None) -> Multivector:
        """The tangent part of ``-a·∂N`` for a field N of normal vectors, by default the unit normal of a hypersurface.

        Its inner product with a tangent vector b is ``N·second_fundamental_form(a, b)``.
        """
        v = (self.normal if normal is None else normal).to_vector(self._n)
        form = np.einsum("nij,n->ij", self._second, self._metric @ v)
        return self._vector(self._reciprocal @ (form @ self._coordinates(a)))

    def principal_curvatures(self, normal=None) -> PrincipalCurvatures:
        """The eigenvalues and eigenvectors of the shape operator. The metric of the surface must be positive definite."""
        v = (self.normal if normal is None else normal).to_vector(self._n)
        if np.linalg.eigvalsh(self._gram)[0] <= 0.0:
            raise ValueError("the principal curvatures need a surface with a positive definite metric")
        factor = np.linalg.cholesky(self._inverse)
        form = np.einsum("nij,n->ij", self._second, self._metric @ v)
        values, axes = np.linalg.eigh(factor.T @ form @ factor)
        return PrincipalCurvatures(values[::-1].copy(), list(self.algebra.vectors(self._t @ (factor @ axes[:, ::-1]))))

    @property
    def mean_curvature_vector(self) -> Multivector:
        """The mean of the second fundamental form, a normal vector. It is zero on a minimal surface."""
        return self._vector(np.einsum("nij,ij->n", self._second, self._inverse) / self._m)

    def mean_curvature(self, normal=None) -> float:
        """The mean of the principal curvatures."""
        return float(self.mean_curvature_vector.sp(self.normal if normal is None else normal))

    def curvature_bivector(self, a, b) -> Multivector:
        """The Riemann curvature as a linear map Ω of bivectors: ``(∇_a ∇_b - ∇_b ∇_a) c = Ω(a∧b)·c`` for constant coordinates.

        On a sphere with the radius r it is ``a∧b / r²``.
        """
        x, y = (np.einsum("nij,i->nj", self._second, self._coordinates(v)) for v in (a, b))
        w = self._dot(x, y)
        w = self._reciprocal @ (w - w.T) @ self._reciprocal.T
        return self.algebra.bivector(0.5 * (w - w.T))

    def sectional_curvature(self, a, b) -> float:
        """The curvature of the surface in the plane of two tangent vectors. For a surface of dimension 2 it is the Gaussian
        curvature."""
        x, y = self._coordinates(a), self._coordinates(b)
        xx, xy, yy = (np.einsum("nij,i,j->n", self._second, p, q) for p, q in ((x, x), (x, y), (y, y)))
        g = self._gram
        area = (x @ g @ x) * (y @ g @ y) - (x @ g @ y) ** 2
        if abs(area) <= _SINGULAR * (x @ x) * (y @ y) * np.max(np.abs(g)) ** 2:
            raise ValueError("the sectional curvature needs two vectors that span a plane that is not degenerate")
        return float((self._dot(xx, yy) - self._dot(xy, xy)) / area)

    def ricci_curvature(self, a, b=None) -> float:
        """The Ricci curvature ``Ric(a, b)``. The default for b is a."""
        x = self._coordinates(a)
        y = x if b is None else self._coordinates(b)
        return float(x @ self._ricci() @ y)

    def _ricci(self) -> np.ndarray:
        trace = np.einsum("nij,ij->n", self._second, self._inverse)
        return self._dot(trace, self._second) - np.einsum("ikjl,kl->ij", self._dot(self._second, self._second), self._inverse)

    def scalar_curvature(self) -> float:
        """The trace of the Ricci curvature. For a surface of dimension 2 it is twice the Gaussian curvature."""
        return float(np.sum(self._ricci() * self._inverse))


__all__ = ["ManifoldPoint", "PrincipalCurvatures", "VectorManifold"]
