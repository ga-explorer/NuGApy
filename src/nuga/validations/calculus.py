"""Validations of :mod:`nuga.calculus`: accuracy, independent methods, identities and large dimensions.

``run`` collects the failures of four parts:

* :func:`run_space_accuracy`: every derivative rule of the vectors, bivectors, blades and similitudes in six metrics,
  against central differences in 60-digit arithmetic (step 1e-20, so about 40 digits are correct). The reference knows only
  the formulas of the operations, not their derivative rules. The errors are divided by κ·ε, where the condition number κ
  comes from small random changes of the operands, and the 95th percentile of each operation must be at most
  :data:`LIMIT`;
* :func:`run_multivector_accuracy`: the same for functions of multivectors, with first and second derivatives;
* :func:`independent_methods`: the complex step, the bicomplex step for second derivatives, the finite-difference fallback of
  the library, and the multivector classes against the space classes;
* :func:`large_dimensions`: the complex step for dimensions up to 256.

Command line: ``python -m nuga.validations calculus --min 3 --max 256 --trials 24``. The reference arithmetic is slow, so
the first two parts use the dimensions from ``--min`` to 5 only.
"""

from __future__ import annotations

import math
import warnings
from itertools import combinations
from typing import Callable, Iterable

import mpmath
import numpy as np
import scipy.linalg as sla

from .. import calculus as gc
from ..algebra import GeometricAlgebra
from ..algebra.convert import from_subspace
from ..calculus import spaces as qc
from ..calculus.spaces import tangents as T
from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.grassmann import GrassmannSpace
from ..spaces.sylvester import SylvesterQuadraticSpace
from ..spaces.witt import WittQuadraticSpace

LIMIT = 10.0  # the largest 95th percentile of the errors in units of κ·ε
EPS = 2.0 ** -52
STRATA = ("generic", "nearly dependent vectors", "nearly null vectors", "scales 1e±3", "nearly equal angles",
          "small bivectors")
METRICS = ("euclidean", "minkowski", "galilean", "witt", "sylvester", "definite")

_MP = mpmath.MPContext()
_MP.dps = 60
_STEP = _MP.mpf(10) ** -20
_CHANGE = 2.0 ** -60
_to_mp = np.frompyfunc(_MP.mpf, 1, 1)


# --------------------------------------------------------------------------------------------- 60-digit arithmetic


def _mp(x) -> np.ndarray:
    return _to_mp(np.asarray(x, dtype=object))


def _eye(n: int) -> np.ndarray:
    return _mp(np.eye(n))


def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``A⁻¹B`` by elimination with row exchanges."""
    n = a.shape[0]
    w = np.hstack([a, b])
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(w[r, i]))
        if p != i:
            w[[i, p]] = w[[p, i]]
        w[i] = w[i] / w[i, i]
        for r in range(n):
            if r != i:
                w[r] = w[r] - w[i] * w[r, i]
    return w[:, n:]


def _det(a: np.ndarray):
    n = a.shape[0]
    if n == 0:
        return _MP.mpf(1)
    return sum(((-1) ** j * a[0, j] * _det(np.delete(a[1:], j, axis=1)) for j in range(n)), _MP.mpf(0))


def _expm(a: np.ndarray) -> np.ndarray:
    size = max(1.0, float(max(sum(abs(x) for x in row) for row in a)))
    steps = 8 + math.frexp(size)[1]
    x = a / _MP.mpf(2) ** steps
    term = total = _eye(a.shape[0])
    for k in range(1, 26):
        term = term @ x / k
        total = total + term
    for _ in range(steps):
        total = total @ total
    return total


def _logm(a: np.ndarray) -> np.ndarray:
    """The principal logarithm: square roots by the product form of the Denman-Beavers iteration, then a series."""
    one, steps = _eye(a.shape[0]), 0
    while max(abs(x) for x in (a - one).ravel()) > 1e-3:
        m, y = a, a
        for _ in range(100):
            inverse = _solve(m, one)
            y = y @ (one + inverse) / 2
            m = (one + (m + inverse) / 2) / 2
            if max(abs(x) for x in (m - one).ravel()) < _MP.mpf(10) ** -56:
                break
        else:
            raise ArithmeticError("the square root did not converge")
        a, steps = y, steps + 1
    z = _solve(a + one, a - one)
    square, power, total = z @ z, z, z
    for k in range(3, 40, 2):
        power = power @ square
        total = total + power / k
    return total * _MP.mpf(2) ** (steps + 1)


def _norm(a) -> float:
    return float(_MP.sqrt(sum((x * x for x in np.ravel(a)), _MP.mpf(0))))


def _rate(y: Callable) -> np.ndarray:
    return (np.asarray(y(_STEP)) - np.asarray(y(-_STEP))) / (2 * _STEP)


def _velocity(s: Callable) -> np.ndarray:
    """``S'S⁻¹``."""
    return _rate(s) @ _solve(s(_MP.mpf(0)), _eye(s(_MP.mpf(0)).shape[0]))


class _Blades:
    """Blades as dictionaries from sets of indices to numbers, for a symmetric metric matrix."""

    def __init__(self, m: np.ndarray) -> None:
        self.m, self.n = m, m.shape[0]

    def blade(self, a: np.ndarray) -> dict:
        return {s: _det(a[list(s)]) for s in combinations(range(self.n), a.shape[1])}

    def array(self, x: dict) -> np.ndarray:
        """The coefficients of a blade, in the order of the index sets of its grade."""
        k = len(next(iter(x)))
        return np.array([x.get(s, _MP.mpf(0)) for s in combinations(range(self.n), k)], dtype=object)

    def contract(self, v: np.ndarray, x: dict) -> dict:
        """``v ⌋ X``."""
        y, out = self.m @ v, {}
        for s, c in x.items():
            for i, j in enumerate(s):
                rest = s[:i] + s[i + 1:]
                out[rest] = out.get(rest, _MP.mpf(0)) + (-1) ** i * y[j] * c
        return out

    def lcp(self, a: np.ndarray, x: dict) -> dict:
        """``(a_1 ∧ … ∧ a_k) ⌋ X``."""
        for j in reversed(range(a.shape[1])):
            x = self.contract(a[:, j], x)
        return x

    def square(self, a: np.ndarray):
        """``A ∗ Ã``."""
        return _det(a.T @ self.m @ a)


# ------------------------------------------------------------------------------------------------- the space suite


def make_spaces(kind: str, n: int) -> list:
    """The spaces of a metric. A metric matrix that several families can represent gives several spaces."""
    c, s = CanonicalQuadraticSpace, SylvesterQuadraticSpace
    if kind == "euclidean":
        return [GrassmannSpace.grassmann(n), EuclideanQuadraticSpace.euclidean(n), c.euclidean(n), s.euclidean(n)]
    if kind in ("minkowski", "galilean", "witt"):
        lead = {"minkowski": lambda: c.minkowski(n), "galilean": lambda: c.galilean(n),
                "witt": lambda: WittQuadraticSpace.witt(n - 1, 1)}[kind]()
        return [lead, s.sylvester(np.asarray(lead.get_metric_matrix()))]
    q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(n, n)))
    signs = np.ones(n)
    if kind == "sylvester":
        signs[1] = -1
    m = (q * (signs * np.linspace(0.6, 1.7, n))) @ q.T
    return [s.sylvester(0.5 * (m + m.T))]


def _generate(rng, n: int, m: np.ndarray, stratum: int) -> dict:
    def vector():
        return rng.uniform(-1, 1, n) * (10.0 ** rng.uniform(-3, 3) if stratum == 3 else 1.0)

    def matrix(k):
        return np.stack([vector() for _ in range(k)], axis=1)

    a, b, u, v = matrix(2), matrix(n - 1), vector(), vector()
    if stratum == 1:
        a[:, 1] = a[:, 0] + 1e-4 * a[:, 1]
        b[:, 1] = b[:, 0] - 1e-4 * b[:, 1]
    elif stratum == 2:
        lam, e = np.linalg.eigh(m)
        if lam[0] < -1e-9:
            u = e[:, 0] + e[:, -1] * math.sqrt(-lam[0] / lam[-1]) * (1 + 1e-4 * rng.uniform(-1, 1))
    elif stratum == 4:
        b[:, 0] = a[:, 0] + 1e-3 * vector()
        v = u + 1e-3 * vector()
    size = {5: 1e-6, 3: 1.5}.get(stratum, 0.4)
    count = n * (n - 1) // 2
    x = dict(a=a, b=b, u=u, v=v, c=size * rng.uniform(-1, 1, count), e=size * rng.uniform(-1, 1, count))
    x.update(da=matrix(2), db=matrix(n - 1), du=vector(), dv=vector(), dc=rng.uniform(-1, 1, count),
             de=rng.uniform(-1, 1, count))
    return x


def _changed(p: dict, rng) -> dict:
    """Changes each column of each operand by random numbers of its size times 2⁻⁶⁰."""
    out = {}
    for key, x in p.items():
        size = np.max(np.abs(x), axis=0)
        out[key] = x + size * _mp(_CHANGE * rng.uniform(-1, 1, x.shape))
    return out


class _Reference:
    """The curves of the operands and the 60-digit formulas of the operations."""

    def __init__(self, m: np.ndarray, n: int) -> None:
        self.n, self.md = n, m
        self.m = _mp(m)
        self.g = _Blades(self.m)
        self.i = _eye(n)
        self.upper = np.triu_indices(n, 1)

    def curve(self, p: dict, name: str) -> Callable:
        x, d = p[name], p["d" + name]
        return lambda t: x + d * t

    def generator(self, p: dict, name: str) -> Callable:
        def y(t):
            w = _mp(np.zeros((self.n, self.n)))
            w[self.upper] = p[name] + p["d" + name] * t
            return (w - w.T) @ self.m
        return y

    def subtract_normal(self, x: np.ndarray, factor: float) -> np.ndarray:
        """``1 - factor · x xᵀM / (xᵀMx)``."""
        mx = self.m @ x
        return self.i - np.outer(x, mx) * (factor / (x @ mx))

    def projection(self, a: np.ndarray) -> np.ndarray:
        ma = self.m @ a
        return a @ _solve(a.T @ ma, ma.T)

    @staticmethod
    def span(a: np.ndarray) -> np.ndarray:
        return a @ _solve(a.T @ a, a.T)

    def similitude(self, p: dict, scaled: bool = True) -> Callable:
        u, v = self.curve(p, "u"), self.curve(p, "v")

        def s(t):
            x = u(t)
            r = self.subtract_normal(x, 2) @ self.subtract_normal(v(t), 2)
            return r * (x[0] + 2 * (x @ x)) if scaled else r
        return s

    def is_null(self, a: np.ndarray) -> bool:
        a = a.reshape(self.n, -1)
        return abs(_det(a.T @ self.m @ a)) < 1e-9 * _det(a.T @ a)


def _operations(r: _Reference) -> dict:
    """name -> (library function, reference, condition). The references take the operands and return the derivative."""
    n, g, m = r.n, r.g, r.m
    big = _det(m)

    def blades(f):
        return lambda p: _rate(lambda t: g.array(f(p, t)))

    def curve(f):
        return lambda p: _rate(lambda t: f(p, t))

    def at(name):
        return lambda p, t: p[name] + p["d" + name] * t

    a, b, u, v = at("a"), at("b"), at("u"), at("v")

    def columns(*parts):
        return np.column_stack(parts)

    def dual(p, t):
        sign = (-1) ** (n * (n - 1) // 2)
        return g.lcp(a(p, t), {tuple(range(n)): sign / big})

    def reversed_(x, k):
        return {s: -c if k * (k - 1) // 2 % 2 else c for s, c in x.items()}

    def right(p, t):  # B ⌊ A = reverse(Ã ⌋ B̃)
        k = n - 1
        x = g.lcp(a(p, t)[:, ::-1], reversed_(g.blade(b(p, t)), k))
        return reversed_(x, k - 2)

    def meet(p):
        def f(t):
            x, y = a(p, t), b(p, t)
            d = [_det(columns(y, x[:, i])) for i in range(2)]
            return r.span((x[:, 0] * d[1] - x[:, 1] * d[0])[:, None])
        # The library finds the common directions from cosines, so the condition is the inverse square of a sine.
        normal = _solve(columns(p["b"], _mp(np.random.default_rng(1).normal(size=n))).T, r.i[:, -1:])[:, 0]
        q = np.linalg.qr(np.array(p["a"] / np.max(np.abs(p["a"]), axis=0), dtype=float))[0]
        w = np.array(normal / max(abs(x) for x in normal), dtype=float)
        sine = float(np.linalg.norm(q.T @ w) / np.linalg.norm(w))
        return _rate(f), sine ** -2

    def skew_matrix(p, name, t):
        return r.generator(p, name)(t)

    no = r.is_null
    out: dict = {}

    def add(name, library, reference, condition=lambda p: True):
        out[name] = (library, reference, condition)

    add("metric product", lambda x: x.u.inner_product(x.v), curve(lambda p, t: [u(p, t) @ m @ v(p, t)]))
    add("norm", lambda x: x.u.norm(), curve(lambda p, t: [_MP.sqrt(abs(u(p, t) @ m @ u(p, t)))]), lambda p: not no(p["u"]))
    add("bivector on a vector", lambda x: x.c.apply_matrix(x.u), curve(lambda p, t: skew_matrix(p, "c", t) @ u(p, t)))

    add("blade from vectors", lambda x: x.a, blades(lambda p, t: g.blade(a(p, t))))
    add("outer product", lambda x: x.a.ga_op(x.u.to_subspace()), blades(lambda p, t: g.blade(columns(a(p, t), u(p, t)))))
    add("left contraction", lambda x: x.a.left_contraction(x.b), blades(lambda p, t: g.lcp(a(p, t), g.blade(b(p, t)))),
        lambda p: not no(p["a"]))
    add("right contraction", lambda x: x.b.right_contraction(x.a), blades(right), lambda p: not no(p["a"]))
    add("contraction with a vector", lambda x: x.b.vector_left_contraction(x.u),
        blades(lambda p, t: g.contract(u(p, t), g.blade(b(p, t)))))
    add("scalar product", lambda x: x.a.inner_product(T.SubspaceTangent.from_vectors([x.u, x.v])),
        curve(lambda p, t: [-_det(a(p, t).T @ m @ columns(u(p, t), v(p, t)))]))
    add("magnitude", lambda x: x.a.magnitude(), curve(lambda p, t: [_MP.sqrt(abs(g.square(a(p, t))))]), lambda p: not no(p["a"]))
    add("inverse of a blade", lambda x: x.a.ga_inverse(),
        blades(lambda p, t: {s: -c / g.square(a(p, t)) for s, c in g.blade(a(p, t)).items()}), lambda p: not no(p["a"]))
    if abs(big) > 1e-9:
        # The library divides the dual by a determinant from eigenvalues, with a relative error of about n·ε·cond(M).
        size = n * float(np.linalg.cond(r.md))
        add("dual", lambda x: x.a.ga_dual(), lambda p: (blades(dual)(p), size))
        add("undual", lambda x: x.a.ga_undual(), blades(lambda p, t: g.lcp(a(p, t), {tuple(range(n)): _MP.mpf(1)})))

    add("projection of a vector", lambda x: x.a.project_vector(x.u), curve(lambda p, t: r.projection(a(p, t)) @ u(p, t)),
        lambda p: not no(p["a"]))
    add("rejection of a vector", lambda x: x.a.reject_vector(x.u),
        curve(lambda p, t: u(p, t) - r.projection(a(p, t)) @ u(p, t)), lambda p: not no(p["a"]))
    add("reflection of a vector", lambda x: x.b.reflect_vector(x.u),
        curve(lambda p, t: 2 * r.projection(b(p, t)) @ u(p, t) - u(p, t)), lambda p: not no(p["b"]))
    add("projection of a blade", lambda x: x.b.project_subspace(x.a),
        blades(lambda p, t: g.blade(r.projection(b(p, t)) @ a(p, t))), lambda p: not no(p["b"]))
    add("rejection of a blade", lambda x: x.u.to_subspace().reject_subspace(x.a),
        blades(lambda p, t: g.blade(r.subtract_normal(u(p, t), 1) @ a(p, t))), lambda p: not (no(p["u"]) or no(p["a"])))
    add("reflection of a blade", lambda x: x.a.reflect_subspace(x.b),
        blades(lambda p, t: g.blade((2 * r.projection(a(p, t)) - r.i) @ b(p, t))), lambda p: not no(p["a"]))
    add("reflection in a hyperplane", lambda x: x.a.reflect_in_hyper_plane(x.u),
        blades(lambda p, t: g.blade(r.subtract_normal(u(p, t), 2) @ a(p, t))), lambda p: not no(p["u"]))
    add("projection on a hyperplane", lambda x: x.a.project_on_hyper_plane(x.u),
        blades(lambda p, t: g.blade(r.subtract_normal(u(p, t), 1) @ a(p, t))), lambda p: not no(p["u"]))

    if n > 3:
        add("join", lambda x: _Span(x.a.join(x.u.to_subspace())), curve(lambda p, t: r.span(columns(a(p, t), u(p, t)))))
    add("meet", lambda x: _Span(x.a.meet(x.b)), meet)

    def commutator(p, t):
        x, y = skew_matrix(p, "c", t), skew_matrix(p, "e", t)
        return x @ y - y @ x

    add("commutator", lambda x: _Generator(x.c.commutator(x.e)), curve(commutator))
    add("bivector product", lambda x: x.c.inner_product(x.e),
        curve(lambda p, t: [-sum(np.diag(skew_matrix(p, "c", t) @ skew_matrix(p, "e", t))) / 2]))
    exponential = lambda p: (lambda t: _expm(skew_matrix(p, "c", t)))  # noqa: E731
    add("exponential", lambda x: x.c.exp(), lambda p: _velocity(exponential(p)))
    add("cayley transform", lambda x: x.c.cayley(),
        lambda p: _velocity(lambda t: _solve(r.i + skew_matrix(p, "c", t), r.i - skew_matrix(p, "c", t))))

    regular = lambda p: not (no(p["u"]) or no(p["v"]))  # noqa: E731

    def stored(create, f):
        """The operations on similitudes start from the stored matrix and velocity, which have independent rounding errors."""
        def reference(p):
            s = create(p)
            truth, size, rng = f(p, s), 0.0, np.random.default_rng(1)
            for _ in range(3):
                x, y = create(_changed(p, rng)), create(_changed(p, rng))
                s0 = x(_MP.mpf(0)) * (1 + _mp(_CHANGE * rng.uniform(-1, 1, (n, n))))
                w = _velocity(y) * (1 + _mp(_CHANGE * rng.uniform(-1, 1, (n, n))))
                size = max(size, _norm(f(p, lambda t: s0 + w @ s0 * t) - truth) / _norm(truth) / _CHANGE)
            return truth, size
        return reference

    add("similitude from normals", lambda x: x.s(), lambda p: _velocity(r.similitude(p)), regular)
    add("composition", lambda x: x.s().compose(x.c.exp()),
        lambda p: _velocity(lambda t: r.similitude(p)(t) @ exponential(p)(t)), regular)
    add("inverse of a similitude", lambda x: x.s().get_inverse(),
        stored(r.similitude, lambda p, s: -_solve(s(_MP.mpf(0)), _rate(s))), regular)
    add("similitude of a similitude", lambda x: x.c.exp().map_similitude(x.s()), stored(
        r.similitude, lambda p, s: _velocity(lambda t: exponential(p)(t) @ s(t) @ _expm(-skew_matrix(p, "c", t)))), regular)
    add("image of a vector", lambda x: x.s().map_vector(x.w),
        stored(r.similitude, lambda p, s: _rate(lambda t: s(t) @ a(p, t)[:, 0])), regular)
    add("image of a blade", lambda x: x.s().map_subspace(x.a),
        stored(r.similitude, lambda p, s: _rate(lambda t: g.array(g.blade(s(t) @ a(p, t))))), regular)
    add("image of a bivector", lambda x: _Generator(x.c.exp().map_bivector(x.e)),
        curve(lambda p, t: exponential(p)(t) @ skew_matrix(p, "e", t) @ _expm(-skew_matrix(p, "c", t))))

    def elliptic(p):
        # The logarithm exists for a rotation, or for a boost with two normals of the same kind.
        x, y = p["u"], p["v"]
        return regular(p) and (x @ m @ x) * (y @ m @ y) > 0 and _half_turn_gap(r, p) > 1e-3

    add("logarithm", lambda x: _Generator(T.SimilitudeTangent.from_normals([x.u, x.v]).get_logarithm_bivector()),
        stored(lambda p: r.similitude(p, False), lambda p, s: _rate(lambda t: _logm(s(t)))), elliptic)
    return out


def _half_turn_gap(r: _Reference, p: dict) -> float:
    """The squared cosine of the angle between two normals, which is zero for a half turn."""
    x, y = p["u"], p["v"]
    cosine = (x @ r.m @ y) ** 2 / ((x @ r.m @ x) * (y @ r.m @ y))
    return float(abs(cosine))


class _Span:
    def __init__(self, x) -> None:
        self.x = x


class _Generator:
    def __init__(self, x) -> None:
        self.x = x


class _Operands:
    """The tangents of one trial."""

    def __init__(self, space, x: dict) -> None:
        n = space.dimensions
        upper = np.triu_indices(n, 1)

        def vectors(name):
            return [T.VectorTangent(space, c, d) for c, d in zip(x[name].T, x["d" + name].T)]

        def bivector(name):
            c, d = np.zeros((n, n)), np.zeros((n, n))
            c[upper], d[upper] = x[name], x["d" + name]
            return T.BivectorTangent(space.bivector(c - c.T), d - d.T)

        self.u, self.v = (T.VectorTangent(space, x[k], x["d" + k]) for k in "uv")
        self.w = vectors("a")[0]
        self.c, self.e = bivector("c"), bivector("e")
        self._parts = {k: vectors(k) for k in "ab"}

    a = property(lambda self: T.SubspaceTangent.from_vectors(self._parts["a"]))
    b = property(lambda self: T.SubspaceTangent.from_vectors(self._parts["b"]))

    def s(self):
        return T.SimilitudeTangent.from_normals([self.u, self.v], self.u[0] + 2.0 * self.u.dot(self.u))


def _result(y, r: _Reference) -> np.ndarray:
    """The derivative that a tangent holds, in the form of the references."""
    if isinstance(y, gc.ScalarJet):
        return _mp([y.derivative()])
    if isinstance(y, T.VectorTangent):
        return _mp(y.derivative())
    if isinstance(y, _Generator):
        return _mp(y.x.rates[0]) @ r.m
    if isinstance(y, _Span):
        half = _mp(y.x.basis_rates[0]) @ _mp(y.x.value.basis_matrix).T
        return half + half.T
    if isinstance(y, T.SimilitudeTangent):
        return _mp(y.bivector_rates[0]) @ r.m + r.i * _MP.mpf(float(y.scale_rates[0]))
    q, d = _mp(y.value.basis_matrix), _mp(y.basis_rates[0])
    w, rho = _MP.mpf(float(y.value.weight)), _MP.mpf(float(y.weight_rates[0]))
    return _rate(lambda t: w * (1 + rho * t) * r.g.array(r.g.blade(q + d * t)))


def _truth(reference: Callable, p: dict, changes: Iterable[dict]) -> tuple[np.ndarray, float]:
    """The derivative and its condition number."""
    def split(y):
        return y if isinstance(y, tuple) else (y, 1.0)

    truth, kappa = split(reference(p))
    size = _norm(truth)
    if size > 0.0:
        for q in changes:
            kappa = max(kappa, _norm(split(reference(q))[0] - truth) / size / _CHANGE)
    return truth, kappa


def _error(actual: np.ndarray, truth: np.ndarray, kappa: float) -> float:
    """The error in units of κ·ε."""
    size, error = _norm(truth), _norm(actual - truth)
    return error / size / (kappa * EPS) if size > 0.0 else (0.0 if error == 0.0 else math.inf)


def _judge(errors: dict, prefix: tuple, limit: float = LIMIT) -> list:
    failures = []
    for name, values in errors.items():
        p95 = sorted(values)[round(0.95 * (len(values) - 1))]
        if not p95 <= limit:
            failures.append((*prefix, name, f"error {p95:.3g} κ·ε"))
    return failures


def space_accuracy(kind: str, n: int, trials: int = 24, seed: int = 42) -> dict:
    """The errors of every operation in units of κ·ε, as lists by operation and family."""
    spaces = make_spaces(kind, n)
    r = _Reference(np.asarray(spaces[0].get_metric_matrix()), n)
    operations = _operations(r)
    errors: dict = {}
    for trial in range(trials):
        rng = np.random.default_rng([seed, n, METRICS.index(kind), trial])
        x = _generate(rng, n, r.md, trial % len(STRATA))
        p = {key: _mp(value) for key, value in x.items()}
        operands = [_Operands(s, x) for s in spaces]
        changes = [_changed(p, rng) for _ in range(4)]
        for name, (library, reference, condition) in operations.items():
            if not condition(p):
                continue
            truth, kappa = _truth(reference, p, changes)
            for space, y in zip(spaces, operands):
                try:
                    error = _error(_result(library(y), r), truth, kappa)
                except (ValueError, RuntimeError) as e:
                    warnings.warn(f"{kind} {n} {name} trial {trial}: {e}", stacklevel=2)
                    error = math.inf
                errors.setdefault(f"{name} / {type(space).__name__}", []).append(error)
    return errors


def run_space_accuracy(
    dimensions: Iterable[int] = (3, 4), trials: int = 24, seed: int = 42, metrics=METRICS, limit: float = LIMIT
) -> list:
    failures = []
    for n in dimensions:
        for kind in metrics:
            failures += _judge(space_accuracy(kind, n, trials, seed), ("space accuracy", kind, n), limit)
    return failures


# ------------------------------------------------------------------------------------------- the multivector suite


class _Algebra:
    """Multivectors as arrays of 2ⁿ numbers of 60 digits, for a diagonal metric."""

    def __init__(self, squares) -> None:
        self.size = 1 << len(squares)
        self.table = []
        for a in range(self.size):
            for b in range(self.size):
                sign, x = 1, a >> 1
                while x:
                    sign, x = -sign if (x & b).bit_count() & 1 else sign, x >> 1
                for i, s in enumerate(squares):
                    if a & b & 1 << i:
                        sign *= s
                self.table.append((a, b, a ^ b, sign))

    def product(self, x, y, keep=None) -> np.ndarray:
        out = [_MP.mpf(0)] * self.size
        for a, b, c, sign in self.table:
            if sign and (keep is None or keep(a.bit_count(), b.bit_count(), c.bit_count())):
                out[c] += sign * x[a] * y[b]
        return np.array(out, dtype=object)

    def op(self, x, y):
        return self.product(x, y, lambda i, j, k: k == i + j)

    def lcp(self, x, y):
        return self.product(x, y, lambda i, j, k: k == j - i)

    def rcp(self, x, y):
        return self.product(x, y, lambda i, j, k: k == i - j)

    def reverse(self, x):
        return np.array([-c if (k := i.bit_count()) * (k - 1) // 2 % 2 else c for i, c in enumerate(x)], dtype=object)

    def inverse(self, x):
        matrix = np.stack([self.product(x, e) for e in _eye(self.size)], axis=1)
        return _solve(matrix, _eye(self.size)[:, :1])[:, 0]

    def exp(self, x):
        steps = 6 + math.frexp(1.0 + float(sum(abs(c) for c in x)))[1]
        x = x / _MP.mpf(2) ** steps
        term = total = _eye(self.size)[0]
        for k in range(1, 28):
            term = self.product(term, x) / k
            total = total + term
        for _ in range(steps):
            total = self.product(total, total)
        return total


def multivector_accuracy(signature: tuple[int, int, int], trials: int = 10, seed: int = 42) -> dict:
    """The errors of first and second derivatives of functions of multivectors, in units of κ·ε."""
    p, q, z = signature
    n = p + q + z
    g = _Algebra([1] * p + [-1] * q + [0] * z)
    ga = GeometricAlgebra.from_signature(p, q, z)

    def even(x):
        return x * np.array([1 - i.bit_count() % 2 for i in range(g.size)])

    functions = {
        "gp": (lambda x, b: x * b * x, lambda x, b: g.product(g.product(x, b), x)),
        "op": (lambda x, b: x.op(b), g.op),
        "lcp": (lambda x, b: x.lcp(b) + x.lcp(x), lambda x, b: g.lcp(x, b) + g.lcp(x, x)),
        "rcp": (lambda x, b: x.rcp(b) - x.rcp(x), lambda x, b: g.rcp(x, b) - g.rcp(x, x)),
        "reverse": (lambda x, b: x.reverse() * b * x, lambda x, b: g.product(g.product(g.reverse(x), b), x)),
        "inverse": (lambda x, b: x.inverse() * b, lambda x, b: g.product(g.inverse(x), b)),
        "exp": (lambda x, b: x.exp() * b, lambda x, b: g.product(g.exp(x), b)),
        "exp of an even multivector": (lambda x, b: x.even_part().exp(), lambda x, b: g.exp(even(x))),
    }
    errors: dict = {}
    for trial in range(trials):
        rng = np.random.default_rng([seed, p, q, z, trial])
        scale = 10.0 ** rng.uniform(-1, 1) if trial % 3 == 2 else 1.0
        x, b, a = scale * rng.uniform(-1, 1, g.size), rng.uniform(-1, 1, g.size), rng.uniform(-1, 1, g.size)
        x[0] += 2.0 * scale  # keeps the inverse well defined in every metric
        values = dict(x=_mp(x), a=_mp(a), b=_mp(b))
        changes = [_changed(values, rng) for _ in range(3)]
        mx, ma, mb = (ga.multivector({i: float(c) for i, c in enumerate(y)}) for y in (x, a, b))
        for name, (library, reference) in functions.items():
            def first(v, _f=reference):
                return _rate(lambda t: _f(v["x"] + v["a"] * t, v["b"]))

            def second(v, _f=reference):
                h = _MP.mpf(10) ** -15
                return (_f(v["x"] + v["a"] * h, v["b"]) - 2 * _f(v["x"], v["b"]) + _f(v["x"] - v["a"] * h, v["b"])) / h ** 2

            for order, exact in ((1, first), (2, second)):
                y = gc.higher_differential(lambda v, _f=library: _f(v, mb), mx, ma, order)
                truth, kappa = _truth(exact, values, changes)
                errors.setdefault(f"{name}, order {order}", []).append(_error(_mp(y.to_array(n)), truth, kappa))
    return errors


def run_multivector_accuracy(signatures=((3, 0, 0), (2, 1, 0), (2, 0, 1)), trials: int = 10, seed: int = 42) -> list:
    failures = []
    for s in signatures:
        failures += _judge(multivector_accuracy(s, trials, seed), ("multivector accuracy", s, sum(s)))
    return failures


# ------------------------------------------------------------------------------ complex steps and other independent methods


def _bicomplex(f: Callable, x: np.ndarray, a: np.ndarray, b: np.ndarray, h: float = 1e-10) -> np.ndarray:
    """The mixed second derivative of an analytic matrix function along a and b.

    A bicomplex matrix X + i₁X₁ + i₂X₂ + i₁i₂X₁₂ is stored as the complex matrix ``[[P, -Q], [Q, P]]`` with
    ``P = X + iX₁`` and ``Q = X₂ + iX₁₂``. The part of i₁i₂ is the derivative times h², without a subtraction.
    """
    n = x.shape[0]
    p, q = x + 1j * h * a, h * b + 0j
    return f(np.block([[p, -q], [q, p]]))[n:, :n].imag / h ** 2


def independent_methods(n: int = 4, seed: int = 42, tol: float = 1e-9) -> list:
    """Complex step, bicomplex step, finite differences, and multivectors against the space classes."""
    rng = np.random.default_rng([seed, n])
    failures = []

    def check(kind, name, actual, expected, tolerance=tol):
        actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        error = float(np.linalg.norm(actual - expected)) / max(1e-3, float(np.linalg.norm(expected)))
        if not error <= tolerance:
            failures.append(("independent methods", kind, n, name, f"error {error:.3g}"))

    k = min(n, 4)
    for signature in ((k, 0, 0), (k - 1, 1, 0), (k - 1, 0, 1)):
        ga = GeometricAlgebra.from_signature(*signature)
        x, a, b = (ga.random_multivector(rng) * 0.5 for _ in range(3))
        x = x + 1.5
        mx, ma, mb = (y.left_product_matrix("gp", k) for y in (x, a, b))
        for name, library, matrix in (("inverse", lambda v: v.inverse(), np.linalg.inv), ("exp", lambda v: v.exp(), sla.expm),
                                      ("cube", lambda v: v * v * v, lambda y: y @ y @ y)):
            check(signature, f"complex step, {name}", gc.differential(library, x, a).to_array(k),
                  (matrix(mx + 1e-20j * ma).imag / 1e-20)[:, 0])
            check(signature, f"bicomplex step, {name}", gc.mixed_differential(library, x, [a, b]).to_array(k),
                  _bicomplex(matrix, mx, ma, mb)[:, 0])

    for kind in METRICS:
        for space in make_spaces(kind, n):
            _space_methods(space, f"{kind}, {type(space).__name__}", rng, check)
    return failures


def _space_methods(space, kind: str, rng, check) -> None:
    n = space.dimensions
    m = np.asarray(space.get_metric_matrix())
    a, da, b, db = rng.normal(size=(4, n, 2))
    x, dx = rng.normal(size=(2, n))
    c, d = (0.3 * (y - y.T) for y in rng.normal(size=(2, n, n)))
    step = 1e-20

    def frame(v, dv):
        return T.SubspaceTangent.from_vectors([T.VectorTangent(space, p, q) for p, q in zip(v.T, dv.T)])

    def projection(z, w):
        mz = m @ z
        return z @ np.linalg.solve(z.T @ mz, mz.T @ w)

    y = frame(a, da).project_vector(T.VectorTangent(space, x, dx)).derivative()
    check(kind, "complex step, projection", y, projection(a + step * 1j * da, x + step * 1j * dx).imag / step)
    bivector, rate = space.bivector(c), space.bivector(d)
    turn = T.BivectorTangent(bivector, d).exp()
    expected = sla.expm((c + step * 1j * d) @ m).imag / step
    check(kind, "complex step, exponential", turn.derivative().similarity_matrix_rate(), expected)

    # A function that uses nothing but library objects gives the finite-difference fallback of the library.
    ta, tb = frame(a, da), frame(b, db)
    blade, rate_a = ta.value, ta.derivative()

    def f(u):
        return u.reflect_vector(x)

    exact = qc.differential(f, blade, rate_a)
    check(kind, "finite differences, reflection", qc.finite_difference(f, blade, rate_a).value, exact, 1e-7)
    check(kind, "finite differences, exponential", qc.finite_difference(lambda u: u.exp().map_vector(x), bivector, rate).value,
          qc.differential(lambda u: u.exp().map_vector(x), bivector, rate), 1e-7)
    if type(space) is GrassmannSpace:
        return  # its blades have no multivector algebra of their own; the Euclidean space covers them
    ga = GeometricAlgebra.from_space(space)
    ja, jb = (gc.MultivectorJet.variable(from_subspace(t.value), t.derivative().to_multivector()) for t in (ta, tb))
    jx = gc.MultivectorJet.constant(ja.truncation, ga.vector(x))
    for name, result, jet in (("contraction", ta.vector_left_contraction(x), jx.lcp(ja)), ("inverse", ta.ga_inverse(), ja.inverse())):
        check(kind, f"multivectors, {name}", result.derivative().to_multivector().to_array(n), jet.derivative(1).to_array(n))
    check(kind, "multivectors, scalar product", ta.inner_product(tb).derivative(), ja.sp(jb).derivative())


def identities(n: int = 3, seed: int = 42, tol: float = 1e-10) -> list:
    """Rules of the multivector derivative from Hitzer (2002) and from Hestenes and Sobczyk, chapter 2."""
    rng = np.random.default_rng([seed, n])
    failures = []
    for signature in ((n, 0, 0), (n - 1, 1, 0)):
        ga = GeometricAlgebra.from_signature(*signature)
        x, a, b, c, d = (ga.random_multivector(rng) for _ in range(5))
        v = ga.random_vector(rng)

        def check(name, actual, expected, _s=signature):
            zero = ga.scalar(0.0)
            actual, expected = zero + actual, zero + expected
            error = (actual - expected).enorm() / max(1e-3, expected.enorm())
            if not error <= tol:
                failures.append(("identities", _s, n, name, f"error {error:.3g}"))

        def f(y):
            return y * c * y

        def g(y):
            return y.reverse() * d + y

        df, dg = gc.differential(f, x, a), gc.differential(g, x, a)
        check("product rule", gc.differential(lambda y: f(y) * g(y), x, a), df * g(x) + f(x) * dg)
        check("chain rule", gc.differential(lambda y: f(g(y)), x, a), gc.differential(f, g(x), dg))
        check("linearity", gc.differential(f, x, 2.0 * a - b), 2.0 * df - gc.differential(f, x, b))
        check("symmetry of second derivatives", gc.mixed_differential(f, x, [a, b]), gc.mixed_differential(f, x, [b, a]))
        check("adjoint", gc.adjoint(f, x, b).sp(a), df.sp(b))
        check("derivative of the identity", gc.derivative(lambda y: y, x), 2.0 ** n)
        check("derivative of a scalar product", gc.derivative(lambda y: y.sp(a), x), a)
        check("vector derivative of x²", gc.gradient(lambda y: y * y, v), 2.0 * v)
        check("vector derivative of x", gc.divergence(lambda y: y, v), float(n))
        check("curl of a gradient", gc.curl(lambda y: 2.0 * (y * y) * y + 3.0 * (y * y).scalar_part * y, v), 0.0)
    return failures


# ------------------------------------------------------------------------------------------------- large dimensions

DIMENSIONS = (2, 3, 4, 5, 8, 16, 32, 64, 128, 256)


def large_dimensions(n: int, seed: int = 42, tol: float = 1e-9) -> list:
    """Blades of grade n/4, projections, exponentials and maps against the complex step."""
    rng = np.random.default_rng([seed, n])
    failures = []
    step = 1e-20
    k = max(1, n // 4)
    for kind in METRICS:
        space = make_spaces(kind, n)[-1 if kind == "euclidean" else 0]
        m = np.asarray(space.get_metric_matrix())
        a, da = rng.normal(size=(2, n, k))
        x, dx = rng.normal(size=(2, n))
        c, d = ((y - y.T) / math.sqrt(n) for y in 0.3 * rng.normal(size=(2, n, n)))

        def check(name, actual, expected, _kind=kind):
            error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
            if not error <= tol:
                failures.append(("large dimensions", _kind, n, name, f"error {error:.3g}"))

        def projection(z):
            mz = m @ z
            return z @ np.linalg.solve(z.T @ mz, mz.T)

        blade = T.SubspaceTangent.from_vectors([T.VectorTangent(space, p, q) for p, q in zip(a.T, da.T)])
        vector = T.VectorTangent(space, x, dx)
        za, zx, zc = a + step * 1j * da, x + step * 1j * dx, (c + step * 1j * d) @ m
        rate = blade.derivative()
        half = rate.basis_rate @ blade.value.basis_matrix.T
        check("span of a blade", half + half.T, (za @ np.linalg.solve(za.T @ za, za.T)).imag / step)
        check("projection", blade.project_vector(vector).derivative(), (projection(za) @ zx).imag / step)
        turn = T.BivectorTangent(space.bivector(c), d).exp()
        r = sla.expm(zc)
        check("exponential", turn.derivative().similarity_matrix_rate(), r.imag / step)
        check("logarithm", turn.get_logarithm_bivector().rates[0], d)
        check("image of a vector", turn.map_vector(vector).derivative(), (r @ zx).imag / step)
        image = turn.map_subspace(blade)
        half = image.derivative().basis_rate @ image.value.basis_matrix.T
        z = r @ za
        check("image of a blade", half + half.T, (z @ np.linalg.solve(z.T @ z, z.T)).imag / step)
    return failures


def run(min_dimensions: int = 3, max_dimensions: int = 8, trials: int = 24, seed: int = 42) -> list:
    """All parts. Each failure is a tuple of the part, the metric, the dimension, the operation and the error."""
    small = range(max(3, min_dimensions), min(5, max_dimensions) + 1)
    failures = run_space_accuracy(small, trials, seed)
    failures += run_multivector_accuracy(trials=trials, seed=seed)
    for n in small:
        failures += independent_methods(n, seed)
    failures += identities(3, seed)
    for n in DIMENSIONS:
        if max(3, min_dimensions) <= n <= max_dimensions:
            failures += large_dimensions(n, seed)
    return failures
