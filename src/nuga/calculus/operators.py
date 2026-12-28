"""Derivatives of functions of multivectors.

The definitions are those of Hestenes and Sobczyk, *Clifford Algebra to Geometric Calculus*, chapter 2, and of Hitzer,
*Multivector Differential Calculus* (2002). ``A ∗ B`` is the scalar part of ``A B``.

The functions given to these operators must work on :class:`MultivectorJet` arguments. Any function written with the
methods and operators of multivectors does. This includes the operators of this module: the point can carry derivatives, so
``curl(lambda y: curl(f, y), x)`` is an exact second derivative.
"""

from __future__ import annotations

import threading
from itertools import combinations, product
from typing import Callable, Iterable, NamedTuple, Sequence

import numpy as np

from ..algebra.basis import blade_of, indices_of
from ..algebra.convert import blade_factors
from ..algebra.multivector import Multivector
from .multivector_jet import MultivectorJet
from .scalar_jet import ScalarJet
from .truncation import Truncation

_MAX_BLADES = 1 << 14


def _is_sequence(x) -> bool:
    return isinstance(x, (tuple, list))


_active = threading.local()


class _Evaluation:
    """The result of a function whose arguments carry derivatives in the variables of one operator."""

    def __init__(self, f: Callable, truncation: Truncation, values: Sequence, terms: Sequence[dict]) -> None:
        outer = getattr(_active, "truncation", None)
        self._has_plain_point = not any(isinstance(v, MultivectorJet) for v in (*values, *(v for d in terms for v in d.values())))
        # The function may contain the variable of an outer derivative. Its derivatives must not mix with the new ones, so
        # the new series always goes inside the series of the outer derivative.
        jets = MultivectorJet.nested(truncation, values, terms, outer)
        self._truncation = _active.truncation = jets[0].truncation
        try:
            self._result = f(*jets)
        finally:
            _active.truncation = outer

    def derivative(self, k: int):
        """Derivative k; zero if the function returned a constant. If the point already had derivatives, the result has them too."""
        return self._part(self._result, k)

    def _part(self, x, k: int):
        if _is_sequence(x):
            return type(x)(self._part(r, k) for r in x)
        t = self._truncation
        if isinstance(x, (MultivectorJet, ScalarJet)):
            if x.truncation is not t:  # it depends on the outer variables only
                return x if k == 0 else x.value._new({}) if isinstance(x, MultivectorJet) else 0.0
            if t.outer is None:
                return x.derivative(k)
            x = x.inner_derivative(k)
            return x.value if self._has_plain_point and not any(x.coefficients[1:]) else x
        if k == 0:
            return x
        if isinstance(x, Multivector):
            return x._new({})
        if isinstance(x, (int, float, np.floating, np.integer)):
            return 0.0
        raise TypeError(f"the function returned {type(x).__name__}, which has no derivative")


# ------------------------------------------------------------------------------------------------- differentials


def differential(f: Callable, x, a):
    """``A ∗ ∂F(X)``, the derivative of F at X in the direction A.

    For a function of several multivectors, x and a are sequences of the same length.
    """
    return value_and_differential(f, x, a)[1]


def value_and_differential(f: Callable, x, a) -> tuple:
    """``(F(X), A ∗ ∂F(X))`` from one evaluation of F."""
    r = _along(f, x, a, 1)
    return r.derivative(0), r.derivative(1)


def higher_differential(f: Callable, x, a, order: int):
    """``(A ∗ ∂)^order F(X)``, the derivative of the given order along one direction."""
    return _along(f, x, a, order).derivative(order)


def _along(f: Callable, x, a, order: int) -> _Evaluation:
    xs, directions = (x, a) if _is_sequence(x) else ((x,), (a,))
    if len(xs) != len(directions):
        raise ValueError("each argument needs a direction")
    if not xs:
        raise ValueError("the function needs at least one argument")
    return _Evaluation(f, Truncation.taylor(order), xs, [{1: d} if order else {} for d in directions])


def mixed_differential(f: Callable, x: Multivector, directions: Sequence[Multivector]):
    """``A_1∗∂ A_2∗∂ … F(X)`` for different directions."""
    return _mixed(f, x, tuple(directions))


def _mixed(f, x, directions):
    truncation = Truncation.multilinear(len(directions))
    terms = {1 << i: d for i, d in enumerate(directions)}
    return _Evaluation(f, truncation, [x], [terms]).derivative(truncation.size - 1)


def second_differential(f: Callable, x: Multivector, a: Multivector, b: Multivector):
    """``F_AB(X) = B∗∂ A∗∂ F(X)``. It is symmetric in A and B."""
    return _mixed(f, x, (a, b))


# ------------------------------------------------------------------------------------ the multivector derivative


def _dimension(x: Multivector, n: int | None) -> int:
    d = x.algebra.dimension
    if n is None:
        n = d
    if n is None:
        raise ValueError("the algebra has no fixed dimension; pass n")
    if (d is not None and n > d) or x.span_dimension > n:
        raise ValueError(f"the dimension {n} does not fit the multivector and its algebra")
    return n


def _frames(algebra, n: int, within: Multivector | None, pairing: str) -> tuple[np.ndarray, np.ndarray]:
    """Vectors a_i and their reciprocal vectors a^i, as columns."""
    frame = np.eye(n) if within is None else blade_factors(within)[1]
    if frame.shape[0] < n:
        frame = np.vstack([frame, np.zeros((n - frame.shape[0], frame.shape[1]))])
    if pairing == "euclidean":
        gram = frame.T @ frame
    elif pairing == "metric":
        gram = frame.T @ algebra.metric_matrix(n) @ frame
    else:
        raise ValueError("pairing must be 'metric' or 'euclidean'")
    if frame.shape[1]:
        s = np.linalg.svd(gram, compute_uv=False)
        if not s[-1] > 1e-12 * s[0]:
            raise ValueError("the derivative needs reciprocal vectors, which a degenerate metric does not have. Use "
                             "differential() or jacobian(), or pass pairing='euclidean'.")
        return frame, np.linalg.solve(gram, frame.T).T
    return frame, frame


def basis_and_reciprocals(algebra, n: int, grades: Iterable[int] | int | None = None, within: Multivector | None = None,
                          pairing: str = "metric") -> list[tuple[Multivector, Multivector]]:
    """The basis blades ``a_J`` of the space of a multivector variable, each with its reciprocal blade ``a^J``, so that
    ``a^J ∗ a_K`` is 1 for J = K and 0 otherwise.

    ``grades`` restricts the variable to some grades, and ``within`` to the subspace of a blade.
    """
    frame, reciprocal = _frames(algebra, n, within, pairing)
    return _blade_pairs(algebra, n, _grade_list(frame.shape[1], grades), frame, reciprocal)


def _grade_list(d: int, grades) -> list[int]:
    return list(range(d + 1)) if grades is None else ([grades] if isinstance(grades, int) else sorted(set(grades)))


def _summation_basis(algebra, n: int, grades, within: Multivector | None, pairing: str, products: int = 1) -> list[tuple[Multivector, Multivector]]:
    """Basis blades and reciprocal blades for a sum over a basis, which does not depend on the choice of the basis.

    If the metric is not diagonal and nearly degenerate, the reciprocal vectors are nearly parallel, and their outer products
    lose digits. An orthogonal frame avoids this. ``products`` is the number of reciprocal blades that the sum multiplies.
    """
    frame, reciprocal = _frames(algebra, n, within, pairing)
    ks = _grade_list(frame.shape[1], grades)
    if max(ks, default=0) * products > 1:
        gram = frame.T @ frame if pairing == "euclidean" else frame.T @ algebra.metric_matrix(n) @ frame
        if np.any(gram != np.diag(np.diag(gram))):
            sizes, axes = np.linalg.eigh(0.5 * (gram + gram.T))
            frame = frame @ axes
            reciprocal = frame / sizes
    return _blade_pairs(algebra, n, ks, frame, reciprocal)


def _blade_pairs(algebra, n: int, ks: Sequence[int], frame: np.ndarray, reciprocal: np.ndarray) -> list[tuple[Multivector, Multivector]]:
    d = frame.shape[1]
    lower, upper = algebra.vectors(frame), algebra.vectors(reciprocal)
    out = []
    for k in ks:
        if not 0 <= k <= n:
            raise ValueError(f"there is no grade {k} in dimension {n}")
        for index in combinations(range(d), k):
            low = up = algebra.scalar(1.0)
            for i in index:
                low, up = low.op(lower[i]), upper[i].op(up)
            out.append((low, up))
            if len(out) > _MAX_BLADES:
                raise ValueError(f"the variable has more than {_MAX_BLADES} components; restrict its grades")
    return out


def _directional(f: Callable, x: Multivector, directions: Sequence[Multivector]) -> list:
    """The derivatives of F along several directions, from one evaluation."""
    if not directions:
        return []
    r = _Evaluation(f, Truncation.directions(len(directions)), [x], [dict(enumerate(directions, 1))])
    return [r.derivative(k) for k in range(1, len(directions) + 1)]


def _zero(x) -> Multivector:
    return (x.value if isinstance(x, MultivectorJet) else x)._new({})


def _as_multivector(algebra, d):
    """A derivative of a function with real values as a multivector."""
    return MultivectorJet.from_scalar_jet(algebra, d) if isinstance(d, ScalarJet) else algebra.scalar(d) if isinstance(d, float) else d


def derivative(f: Callable, x: Multivector, grades: Iterable[int] | int | None = None, *, within: Multivector | None = None,
               side: str = "left", n: int | None = None, pairing: str = "metric") -> Multivector:
    """The multivector derivative ``∂F(X) = Σ a^J (a_J ∗ ∂F)``.

    The result depends on the space that X can vary in. By default this is the whole algebra. ``grades=k`` is the
    derivative by a k-vector, and ``within=I`` keeps the variable in the subspace of the blade I.

    ``side='right'`` puts the reciprocal blades to the right of F, which is ``Ḟ ∂̇``.

    A degenerate metric has no reciprocal vectors, so the derivative raises ``ValueError``. ``pairing='euclidean'`` uses
    the reciprocal vectors of the Euclidean metric instead. All products still use the metric of the algebra.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    basis = _summation_basis(x.algebra, _dimension(x, n), grades, within, pairing)
    total = _zero(x)
    for (_, up), d in zip(basis, _directional(f, x, [low for low, _ in basis])):
        total = total + (up * d if side == "left" else d * up)
    return total


def vector_derivative(f: Callable, x: Multivector, *, part: str = "full", within: Multivector | None = None,
                      n: int | None = None, pairing: str = "metric") -> Multivector:
    """``∂F(x)`` for a vector variable. ``part`` is ``'full'``, ``'inner'`` for ``∂·F`` or ``'outer'`` for ``∂∧F``."""
    if part not in ("full", "inner", "outer"):
        raise ValueError("part must be 'full', 'inner' or 'outer'")
    if not x.is_k_vector(1):
        raise ValueError("x must be a vector")
    basis = _summation_basis(x.algebra, _dimension(x, n), 1, within, pairing)
    total = _zero(x)
    for (_, up), d in zip(basis, _directional(f, x, [low for low, _ in basis])):
        d = _as_multivector(x.algebra, d)
        total = total + (up * d if part == "full" else up | d if part == "inner" else up ^ d)
    return total


def gradient(f: Callable, x: Multivector, **options) -> Multivector:
    """``∂φ(x)`` of a function with real values and a vector variable."""
    return vector_derivative(f, x, **options)


def divergence(f: Callable, x: Multivector, **options) -> Multivector:
    """``∂·F(x)``, by the left contraction. It lowers every grade by one."""
    return vector_derivative(f, x, part="inner", **options)


def curl(f: Callable, x: Multivector, **options) -> Multivector:
    """``∂∧F(x)``. It raises every grade by one."""
    return vector_derivative(f, x, part="outer", **options)


def laplacian(f: Callable, x: Multivector, *, within: Multivector | None = None, n: int | None = None,
              pairing: str = "metric"):
    """``∂²F(x)`` for a vector variable. It keeps the grades of F."""
    if not x.is_k_vector(1):
        raise ValueError("x must be a vector")
    n = _dimension(x, n)
    frame, reciprocal = _frames(x.algebra, n, within, pairing)
    # ∂² = Σ g^{ij} a_i·∂ a_j·∂. In the eigenvectors of g^{ij} only second derivatives along one direction are left.
    metric = x.algebra.metric_matrix(n) if pairing == "metric" else np.eye(n)
    inverse_gram = reciprocal.T @ metric @ reciprocal
    weights, vectors = np.linalg.eigh(0.5 * (inverse_gram + inverse_gram.T))
    total = None
    for w, u in zip(weights, (frame @ vectors).T):
        term = higher_differential(f, x, x.algebra.vector(u), 2) * float(w)
        total = term if total is None else total + term
    return _zero(x) if total is None else total


def adjoint(f: Callable, x: Multivector, b: Multivector, grades: Iterable[int] | int | None = None, *,
            within: Multivector | None = None, n: int | None = None, pairing: str = "metric") -> Multivector:
    """The adjoint ``F̄(B) = ∂F ∗ B`` of the differential, for which ``B ∗ F(A) = F̄(B) ∗ A``."""
    basis = _summation_basis(x.algebra, _dimension(x, n), grades, within, pairing)
    total = _zero(x)
    for (_, up), d in zip(basis, _directional(f, x, [low for low, _ in basis])):
        total = total + up * (d.sp(b) if isinstance(d, (Multivector, MultivectorJet)) else d * b.scalar_part)
    return total


def simplicial_derivative(f: Callable, vectors: Sequence[Multivector], *, n: int | None = None,
                          pairing: str = "metric") -> Multivector:
    """``(1/r!) ∂_r ∧ … ∧ ∂_1 F(a_1, …, a_r)`` of a function of r vectors.

    For ``F = L(a_1 ∧ … ∧ a_r)`` with a linear L, this is the derivative of L by an r-vector. The cost grows as n^r.
    """
    vectors = list(vectors)
    r = len(vectors)
    if r == 0:
        raise ValueError("the function needs at least one vector")
    n = _dimension(vectors[0], n)
    basis = _summation_basis(vectors[0].algebra, n, 1, None, pairing, products=len(vectors))
    truncation = Truncation.multilinear(r)
    total = _zero(vectors[0])
    for index in product(range(n), repeat=r):
        if len(set(index)) < r:
            continue  # the outer product of equal reciprocal vectors is zero
        r_vector = _Evaluation(f, truncation, vectors, [{1 << i: basis[j][0]} for i, j in enumerate(index)])
        up = vectors[0].algebra.scalar(1.0)
        for j in index:
            up = basis[j][1].op(up)
        total = total + up * r_vector.derivative(truncation.size - 1)
    fact = 1
    for i in range(2, r + 1):
        fact *= i
    return total / fact


class Jacobian(NamedTuple):
    """The matrix of a differential. ``matrix[i, j]`` is the coefficient of ``output_blades[i]`` in the derivative
    along ``input_blades[j]``. Blades are tuples of basis indices."""

    matrix: np.ndarray
    output_blades: list[tuple[int, ...]]
    input_blades: list[tuple[int, ...]]


def jacobian(f: Callable, x: Multivector, grades: Iterable[int] | int | None = None, *, output_grades: Iterable[int] | int | None = None,
             n: int | None = None) -> Jacobian:
    """The matrix of the differential in the basis blades. It exists for every metric."""
    if isinstance(x, MultivectorJet):
        raise TypeError("the Jacobian matrix has numbers without derivatives; use differential() inside of other derivatives")
    n = _dimension(x, n)

    def blades(g):
        ks = range(n + 1) if g is None else ([g] if isinstance(g, int) else sorted(set(g)))
        return [c for k in ks for c in combinations(range(n), k)]

    inputs, outputs = blades(grades), blades(output_grades)
    if len(inputs) > _MAX_BLADES:
        raise ValueError(f"the variable has more than {_MAX_BLADES} components; restrict its grades")
    columns = _directional(f, x, [x.algebra.blade_term(c) for c in inputs])
    position = {blade_of(c)[1]: i for i, c in enumerate(outputs)}
    m = np.zeros((len(outputs), len(inputs)))
    for j, d in enumerate(columns):
        for b, v in (d._terms.items() if isinstance(d, Multivector) else [(0, float(d))] if d else []):
            if b not in position:
                if output_grades is None:
                    raise ValueError(f"the result has the blade {indices_of(b)} outside dimension {n}")
                continue
            m[position[b], j] = v
    return Jacobian(m, outputs, inputs)


__all__ = ["Jacobian", "adjoint", "basis_and_reciprocals", "curl", "derivative", "differential", "divergence", "gradient",
           "higher_differential", "jacobian", "laplacian", "mixed_differential", "second_differential",
           "simplicial_derivative", "value_and_differential", "vector_derivative"]
