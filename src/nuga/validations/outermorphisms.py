"""Validation of the outermorphisms against 60-digit references.

:func:`accuracy` maps random blades, bivectors and hyperplanes by random matrices between spaces of any metric. A blade is compared by all
its coefficients, which are minors in 60-digit arithmetic, so its weight and orientation are included. The errors are in units of κ·ε.
The condition number κ comes from small random changes of the matrix, the metric and the object.
:func:`function_accuracy` does the same for the decompositions, the pseudoinverse, the exponential, the logarithm and the invariants.

Command line: ``python -m nuga.validations outermorphisms --min 2 --max 6 --trials 24``.
"""

from __future__ import annotations

from itertools import combinations, permutations

import numpy as np

from ..outermorphisms import OuterDerivation, Outermorphism
from ..spaces.sylvester import SylvesterQuadraticSpace
from .calculus import _MP, EPS, LIMIT, make_spaces
from .filtering import _changed, _mp, _solve

STRATA = ("generic", "nearly singular", "scales 1e±4")
METRICS = ("euclidean", "minkowski", "galilean", "witt", "sylvester")
_CHANGE = 1e-20
_FUNCTION_LIMIT = 50.0
"""The limit for the functions, whose results come from several factorizations in a row."""


def _determinant(a: np.ndarray):
    total = _MP.mpf(0)
    for p in permutations(range(len(a))):
        sign = 1
        for i in range(len(p)):
            for j in range(i):
                sign = -sign if p[j] > p[i] else sign
        term = _MP.mpf(sign)
        for i, j in enumerate(p):
            term *= a[i, j]
        total += term
    return total


def _minors(a: np.ndarray) -> np.ndarray:
    """All coefficients of the outer product of the columns."""
    return np.array([_determinant(a[list(rows)]) for rows in combinations(range(a.shape[0]), a.shape[1])], dtype=object)


def _coefficients(blade) -> np.ndarray:
    return _MP.mpf(blade.weight) * _minors(_mp(blade.basis_matrix))


def _size(a: np.ndarray):
    return _MP.sqrt(sum(x * x for x in np.asarray(a, dtype=object).reshape(-1)))


def _inverse(a: np.ndarray) -> np.ndarray:
    return _solve(a, _mp(np.eye(len(a))))


def _big_determinant(a: np.ndarray):
    """The determinant by elimination, for any size."""
    a, result = a.copy(), _MP.mpf(1)
    for k in range(len(a)):
        p = max(range(k, len(a)), key=lambda i: abs(a[i, k]))
        if p != k:
            a[[k, p]], result = a[[p, k]], -result
        result *= a[k, k]
        for i in range(k + 1, len(a)):
            a[i, k:] = a[i, k:] - a[i, k] / a[k, k] * a[k, k:]
    return result


def _symmetric_change(m: np.ndarray, rng) -> np.ndarray:
    x = np.triu(_changed(m, rng))
    return x + np.triu(x, 1).T


def _matrix(rng, stratum: str, m: int, n: int) -> np.ndarray:
    a = rng.normal(size=(m, n))
    if stratum == "nearly singular":
        u, s, v = np.linalg.svd(a, full_matrices=False)
        s[-1] = 1e-8 * s[0]
        a = (u * s) @ v
    elif stratum.startswith("scales"):
        a = 10.0 ** rng.uniform(-4, 4, (m, 1)) * a
    return a


def accuracy(kind_in: str, kind_out: str, n: int, m: int, trials: int = 24, seed: int = 42) -> dict:
    """The errors of every operation in units of κ·ε and as relative errors, as lists by operation and stratum."""
    x, y = (next(s for s in make_spaces(kind, d) if hasattr(s, "metric_matrix")) for kind, d in ((kind_in, n), (kind_out, m)))
    metric_in, metric_out = _mp(x.get_metric_matrix()), _mp(y.get_metric_matrix())
    errors: dict = {}
    for trial in range(trials):
        rng, stratum = np.random.default_rng([seed, n, m, METRICS.index(kind_in), trial]), STRATA[trial % len(STRATA)]
        a = _matrix(rng, stratum, m, n)
        f = Outermorphism.from_matrix(x, a, y)
        k = 1 + int(rng.integers(min(m, n, 4)))
        blade = x.subspace(rng.normal(size=(n, k)), float(rng.normal()), assume_orthonormal=False)
        w, q = _MP.mpf(blade.weight), _mp(blade.basis_matrix)
        c = rng.normal(size=(n, n))
        bivector = x.bivector_from_coefficients_matrix(c - c.T)
        normal = rng.normal(size=n)
        a_mp = _mp(a)

        cases = {
            "blade": (_coefficients(f.map_subspace(blade)), (a_mp, q), lambda a, q: w * _minors(a @ q)),
            "bivector": (_mp(f.map_bivector(bivector).coefficients_matrix), (a_mp, _mp(np.triu(bivector.coefficients_matrix))),
                         lambda a, u: a @ (u - u.T) @ a.T),
            "compound matrix": (_mp(np.sum(np.abs(f.compound_matrix(k)) ** 2)).reshape(1), (a_mp,), lambda a: np.array([sum(
                x * x for columns in combinations(range(n), k) for x in _minors(a[:, columns]))], dtype=object)),
        }
        if not x.is_degenerate:
            cases["adjoint"] = (_mp(f.adjoint().matrix), (a_mp, metric_in, metric_out), lambda a, g, h: _solve(g, a.T @ h))
            size = float(normal @ x.get_metric_weighted_vector(normal))
            if abs(size) > 1e-3 * float(normal @ normal):
                reflected = Outermorphism.hyperplane_reflection(x, normal)

                def reflect(v, g):
                    u = g @ v
                    return _mp(np.eye(n)) - _MP.mpf(2) / (v @ u) * np.outer(v, u)

                cases["hyperplane reflection"] = (_mp(reflected.matrix), (_mp(normal), metric_in), reflect)
        if m == n:
            cases["determinant"] = (_mp([Outermorphism.from_matrix(x, a).determinant()]), (a_mp,),
                                    lambda a: np.array([_big_determinant(a)], dtype=object))
            target = y.subspace(rng.normal(size=(n, k)), 1.0, assume_orthonormal=False)
            u = _MP.mpf(target.weight)
            cases["pull-back"] = (_coefficients(f.pull_back(target)), (a_mp, _mp(target.basis_matrix)),
                                  lambda a, q: _big_determinant(a) * u * _minors(_inverse(a) @ q))
            if not y.is_degenerate:
                cases["map of normals"] = (_mp(f.inverse_adjoint().matrix), (a_mp, metric_in, metric_out),
                                           lambda a, g, h: _solve(h, _solve(a.T, g)))

        for name, (actual, inputs, exact) in cases.items():
            truth = exact(*inputs)
            size, kappa = _size(truth), 1.0
            for _ in range(8):
                # The dual of the given blade is a rounded orthonormal basis, so a pull-back has the errors of its small entries.
                noise = _mp(_CHANGE * rng.normal(size=(n, k))) if name == "pull-back" else None
                other = [_symmetric_change(z, rng) if z is metric_in or z is metric_out else _changed(z, rng) for z in inputs]
                if noise is not None:
                    other[1] = other[1] + noise
                kappa = max(kappa, float(_size(exact(*other) - truth) / size) / _CHANGE)
            error = float(_size(actual - truth) / size)
            errors.setdefault(f"{name} / {stratum}", []).append((error / (kappa * EPS), error))
    return errors


def _exponential(a: np.ndarray) -> np.ndarray:
    n = len(a)
    x, k = a / _MP.mpf(2) ** 10, 28
    result = term = _mp(np.eye(n))
    for i in range(1, k):
        term = term @ x / i
        result = result + term
    for _ in range(10):
        result = result @ result
    return result


def _logarithm(a: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Newton's method for ``exp(X) = A`` from the result with double precision."""
    x, one = _mp(start), _mp(np.eye(len(a)))
    for _ in range(4):
        # log(exp(-X) A) from the first terms of its series, because the matrix is near the identity.
        e = _exponential(-x) @ a - one
        d = e - e @ e / 2 + e @ e @ e / 3
        x = x + d + (x @ d - d @ x) / 2
    return x


def _isometry(a: np.ndarray, g: np.ndarray, h: np.ndarray) -> np.ndarray:
    """The isometry of the polar decomposition by Newton's method."""
    for _ in range(60):
        last = a
        a = (a + _solve(h, _inverse(a).T @ g)) / 2
        if _size(a - last) <= _MP.mpf(10) ** -50 * _size(a):
            break
    return a


def _definite(rng, n: int) -> np.ndarray:
    a = rng.normal(size=(n, n))
    m = a @ a.T + 0.1 * np.eye(n)
    return 0.5 * (m + m.T)


def function_accuracy(kind: str, n: int, m: int, trials: int = 6, seed: int = 42) -> dict:
    """The errors of the functions of a map in units of κ·ε and as relative errors, as lists by operation and stratum.

    The operators are in a space with a given metric. The pseudoinverse and the singular values are those of a map between two spaces with
    random positive definite metrics. Here κ belongs to changes of the whole matrix, not of the single numbers."""
    x = next(s for s in make_spaces(kind, n) if hasattr(s, "metric_matrix"))
    metric = _mp(x.get_metric_matrix())
    errors: dict = {}
    for trial in range(trials):
        rng, stratum = np.random.default_rng([seed, n, m, METRICS.index(kind), trial, 1]), STRATA[trial % len(STRATA)]
        u, v = SylvesterQuadraticSpace.sylvester(_definite(rng, n)), SylvesterQuadraticSpace.sylvester(_definite(rng, m))
        f = Outermorphism.from_matrix(u, _matrix(rng, stratum, m, n), v)
        f_mp, g_mp, h_mp = _mp(f.matrix), _mp(u.metric_matrix), _mp(v.metric_matrix)
        operator, a = Outermorphism.from_matrix(x, _matrix(rng, stratum, n, n)), rng.normal(size=(n, n))
        o_mp, d = _mp(operator.matrix), OuterDerivation(x, a)

        def pseudoinverse(a, g, h):
            return _solve(a.T @ h @ a, a.T @ h) if m >= n else _solve(g, a.T @ _inverse(a @ _solve(g, a.T)))

        def characteristic(a):
            return np.array([sum((_determinant(a[np.ix_(c, c)]) for c in combinations(range(n), k)), _MP.mpf(0)) for k in range(n + 1)])

        cases = {
            "pseudoinverse": (_mp(f.pseudoinverse(min(m, n)).matrix), (f_mp, g_mp, h_mp), pseudoinverse),
            "adjugate": (_mp(operator.adjugate().matrix), (o_mp,), lambda a: _big_determinant(a) * _inverse(a)),
            "characteristic coefficients": (_mp(operator.characteristic_coefficients()), (o_mp,), characteristic),
            "exponential": (_mp(d.exp().matrix), (_mp(a),), _exponential),
        }
        if n == m:
            cases["polar decomposition"] = (_mp(f.polar_decomposition().isometry.matrix), (f_mp, g_mp, h_mp), _isometry)
        near = (0.5 / float(np.linalg.norm(a)) * d).exp()
        logarithm = near.log().matrix
        cases["logarithm"] = (_mp(logarithm), (_mp(near.matrix),), lambda a: _logarithm(a, logarithm))
        if not x.is_degenerate:
            cases["polar decomposition, any metric"] = (_mp(near.polar_decomposition().isometry.matrix), (_mp(near.matrix), metric, metric),
                                                        _isometry)

        for name, (actual, inputs, exact) in cases.items():
            truth = exact(*inputs)
            size, kappa = _size(truth), 1.0
            for _ in range(4):
                noise = _CHANGE * rng.normal(size=inputs[0].shape)
                other = [inputs[0] + float(_size(inputs[0])) / len(noise) * _mp(noise)] + [_symmetric_change(z, rng) for z in inputs[1:]]
                kappa = max(kappa, float(_size(exact(*other) - truth) / size) / _CHANGE)
            error = float(_size(actual - truth) / size)
            errors.setdefault(f"{name} / {stratum}", []).append((error / (kappa * EPS), error))
    return errors


def run(min_dimensions: int = 2, max_dimensions: int = 6, trials: int = 24, seed: int = 42, limit: float = LIMIT) -> list:
    """All failures, for square, wide and tall matrices between spaces of every metric."""
    failures = []
    for n in range(max(min_dimensions, 2), max_dimensions + 1):
        for index, kind in enumerate(METRICS):
            for m in (n, n - 1, n + 1):
                other = METRICS[(index + 1 + n + m) % len(METRICS)]
                if m < 2:
                    continue
                results = accuracy(kind, other, n, m, max(trials, 6), seed)
                functions = function_accuracy(kind, n, m, max(trials // 2, 3), seed)
                for name, values in (results | functions).items():
                    # κ is an estimate from a few random changes, so a relative error of 1e-12 is always allowed.
                    p95 = sorted(x for x, _ in values)[round(0.95 * (len(values) - 1))]
                    if not p95 <= (_FUNCTION_LIMIT if name in functions else limit) and not max(x for _, x in values) <= 1e-12:
                        failures.append((f"{kind}({n}) to {other}({m})", name, f"error {p95:.3g} κ·ε"))
    return failures


__all__ = ["accuracy", "function_accuracy", "run"]
