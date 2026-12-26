"""Validations of the geometry calculus: rates in CGA and PGA, geodesics, sensitivity, fitted objects and curved surfaces.

:func:`run_geometry_accuracy` compares every operation with central differences in 60-digit arithmetic, as
:mod:`nuga.validations.calculus` does. The references use only elementary formulas. A reference is a chain of steps, and each
step gives the numbers that the library stores between two operations, for example the coordinates of a sphere. The condition
number κ comes from small random changes of the value and the rate at each step. So an object far from the origin has a large κ,
because its conformal coordinates grow with the square of the distance. The 95th percentile of the errors must be at most 10 κ·ε.

Command line: ``python -m nuga.validations geometry-calculus --trials 24``.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Callable, NamedTuple

import numpy as np

from .. import calculus as gc
from ..algebra import GeometricAlgebra
from ..calculus import spaces as qc
from ..estimation import fit_flat, fit_round
from ..geometry import CanonicalCGaGeometricSpace, PGaGeometricSpace, WittCGaGeometricSpace
from ..spaces.canonical import CanonicalQuadraticSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..spaces.sylvester import SylvesterQuadraticSpace
from .calculus import _CHANGE, _MP, _STEP, EPS, LIMIT, _det, _expm, _eye, _judge, _logm, _mp, _norm, _solve

STRATA = ("generic", "far from the origin", "scales 1e±3", "small angles", "nearly parallel vectors")
_ZERO = _MP.mpf(0)


# -------------------------------------------------------------------------------------------------- elementary formulas


def _span(a: np.ndarray) -> np.ndarray:
    return a @ _solve(a.T @ a, a.T)


def _orthonormal(a: np.ndarray) -> np.ndarray:
    q = a.copy()
    for j in range(q.shape[1]):
        for _ in range(2):
            for i in range(j):
                q[:, j] = q[:, j] - q[:, i] * (q[:, i] @ q[:, j])
        q[:, j] = q[:, j] / _MP.sqrt(q[:, j] @ q[:, j])
    return q


def _skew(x: np.ndarray, n: int) -> np.ndarray:
    w = _mp(np.zeros((n, n)))
    w[np.triu_indices(n, 1)] = x
    return w - w.T


def _cross(d: np.ndarray) -> np.ndarray:
    return np.array([[_ZERO, -d[2], d[1]], [d[2], _ZERO, -d[0]], [-d[1], d[0], _ZERO]], dtype=object)


def _turn(axis: np.ndarray, angle) -> np.ndarray:
    k = _cross(axis / _MP.sqrt(axis @ axis))
    return _eye(3) + k * _MP.sin(angle) + k @ k * (1 - _MP.cos(angle))


class _Conformal:
    """The conformal model on the basis e₁, e₂, e₃, e₊, e₋. Both families of CGA spaces store numbers of the same size."""

    m = _mp(np.diag([1.0, 1.0, 1.0, 1.0, -1.0]))
    infinity = _mp([0.0, 0.0, 0.0, 1.0, 1.0])

    @staticmethod
    def sphere(c, squared_radius=0) -> np.ndarray:
        s = c @ c - squared_radius
        return np.concatenate([c, [(s - 1) / 2, (s + 1) / 2]])

    @staticmethod
    def center(s) -> np.ndarray:
        return s[:3] / (s[4] - s[3])

    @classmethod
    def squared_radius(cls, s):
        w = s[4] - s[3]
        return (s @ cls.m @ s) / (w * w)

    @classmethod
    def translation(cls, t) -> np.ndarray:
        # T(x) = x + (x·t) e∞ - (x·e∞)(t + t²/2 e∞)
        i, y = cls.infinity, np.concatenate([t, [_ZERO, _ZERO]])
        return _eye(5) + np.outer(i, cls.m @ y) - np.outer(y + i * ((t @ t) / 2), cls.m @ i)

    @classmethod
    def rigid(cls, r, t) -> np.ndarray:
        s = _eye(5)
        s[:3, :3] = r
        return cls.translation(t) @ s

    @staticmethod
    def dilation(f) -> np.ndarray:
        s = _eye(5)
        s[3, 3] = s[4, 4] = (1 / f + f) / 2
        s[3, 4] = s[4, 3] = (f - 1 / f) / 2
        return s

    @classmethod
    def reflection(cls, s) -> np.ndarray:
        return _eye(5) - np.outer(s, cls.m @ s) * (2 / (s @ cls.m @ s))

    @classmethod
    def decode_round(cls, q) -> np.ndarray:
        """The centre, the squared radius and the projection on the attitude of the round with the span q."""
        mq = cls.m @ q
        nu = q @ _solve(q.T @ mq, mq.T @ cls.infinity[:, None])[:, 0]
        r2 = -1 / (nu @ cls.m @ nu)
        g = mq.T @ cls.infinity
        k = max(range(q.shape[1]), key=lambda j: abs(g[j]))
        flat = np.stack([q[:3, j] * g[k] - q[:3, k] * g[j] for j in range(q.shape[1]) if j != k], axis=1)
        return np.concatenate([nu[:3] * r2, [r2], _span(flat).ravel()])


# --------------------------------------------------------------------------------------------------------- operations


class _Operation(NamedTuple):
    library: Callable
    """Takes the operands with rates of the library and returns the rate as numbers."""
    steps: tuple
    """The formulas from the operands to the result."""


def _numbers(*parts) -> np.ndarray:
    """The rates of results of the library in one array."""
    out = []
    for x in parts:
        if isinstance(x, qc.SubspaceTangent):
            half = x.basis_rates[0] @ x.value.basis_matrix.T
            x = half + half.T
        elif not isinstance(x, (np.ndarray, float)):
            x = x.derivative()
        out.append(np.ravel(x))
    return np.concatenate(out)


def _on_versor(size: int, f: Callable) -> Callable:
    """Marks a step whose numbers start with the matrix of a versor."""
    f.versor_size = size
    return f


def _merge(*parts) -> np.ndarray:
    return np.concatenate([np.ravel(np.asarray(x, dtype=object)) for x in parts])


def _generate(rng, stratum: int) -> dict:
    def vector(size=1.0):
        return rng.uniform(-1, 1, 3) * size * (10.0 ** rng.uniform(-3, 3) if stratum == 2 else 1.0)

    far = 1e3 if stratum == 1 else 1.0
    c, y, d, u = vector(far), vector(far), vector(), vector()
    if stratum == 4:
        u = d + 1e-3 * vector()
    angle = 1e-6 if stratum == 3 else 1.0
    x = dict(c=c, y=y, d=d, u=u, numbers=np.array([angle * rng.uniform(0.3, 1.5), rng.uniform(-1, 1), rng.uniform(0.5, 2.0)]))
    x.update({"d" + k: rng.uniform(-1, 1, 3) * max(1.0, float(np.max(np.abs(v))) * 1e-2) for k, v in list(x.items())})
    x["dnumbers"] = rng.uniform(-1, 1, 3)
    return x


def _geometry_operations(g, name: str) -> dict:
    """The operands are ``c`` and ``y`` (points), ``d`` and ``u`` (directions) and ``numbers`` (angle, number, positive number)."""
    k = _Conformal
    out: dict = {}

    def add(label, library, *steps):
        out[label] = _Operation(library, steps)

    def screw(p):
        r = _turn(p["d"], p["numbers"][0])
        axis = p["d"] / _MP.sqrt(p["d"] @ p["d"])
        return r, p["c"] - r @ p["c"] + axis * p["numbers"][1]

    def motor(x):
        return g.screw_motion_3d(x["c"], x["d"], x["numbers"][0], x["numbers"][1])

    if name == "pga":
        def homogeneous(r, t):
            s = _eye(4)
            s[:3, :3], s[:3, 3] = r, t
            return s

        def position(v):
            return v[:3] / v[3]

        def plane(p):
            return np.append(p["d"], p["numbers"][1]) * p["numbers"][2]

        def split(v):
            size = _MP.sqrt(v[:3] @ v[:3])
            return v / size

        def line(p):
            size = _MP.sqrt(p["d"] @ p["d"])
            return _merge(p["d"] / size, np.cross(p["c"], p["d"]) / size)

        add("plane", lambda x: _numbers(*g.decode_hyper_plane(g.hyper_plane(x["d"], x["numbers"][1], x["numbers"][2]))[:2]), plane, split)
        add("line", lambda x: _numbers(*g.decode_line_3d(g.line(x["c"], x["d"]))[:2]), lambda p: _merge(p["c"], p["d"]),
            lambda v: line(dict(c=v[:3], d=v[3:])))
        add("point moved by a screw", lambda x: _numbers(g.decode_point(motor(x).map_subspace(g.point(x["y"])))),
            lambda p: _merge(homogeneous(*screw(p)), p["y"]), 
            _on_versor(4, lambda v: v[:16].reshape(4, 4) @ np.append(v[16:], _MP.mpf(1))), position)

        def interpolate(p):
            a, b = homogeneous(*screw(p)), homogeneous(_eye(3), p["u"])
            return _merge(a, _logm(b @ _solve(a, _eye(4))) * p["numbers"][2] / 3, p["y"])

        def finish(v):
            return _expm(v[16:32].reshape(4, 4)) @ v[:16].reshape(4, 4) @ np.append(v[32:], _MP.mpf(1))

        add("motor interpolation", lambda x: _numbers(g.decode_point(g.motor_interpolate(
            motor(x), g.translation(x["u"]), x["numbers"][2] / 3.0).map_subspace(g.point(x["y"])))), interpolate, finish, position)
        return out

    def center(x):
        return g.decode_ipns_hyper_sphere_center(x)

    def moved(versor):
        return lambda x: _numbers(center(versor(x).map_subspace(g.point(x["y"]))))

    def image(matrix):
        """The matrix and the point, then the image, then its position."""
        return (lambda p: _merge(matrix(p), k.sphere(p["y"])), _on_versor(5, lambda v: v[:25].reshape(5, 5) @ v[25:]), k.center)

    def sphere(p):
        return k.sphere(p["c"], p["numbers"][2])

    def decoded_sphere(x):
        z = g.decode_ipns_hyper_sphere(g.ipns_hyper_sphere(x["c"], x["numbers"][2]))
        return _numbers(z.center, z.squared_radius)

    add("sphere", decoded_sphere, sphere, lambda s: _merge(k.center(s), k.squared_radius(s)))

    def circle(x):
        blade = qc.SubspaceTangent.from_vectors([x["d"], x["u"]])
        z = g.decode_opns_round(g.opns_round(x["c"], blade, x["numbers"][2]))
        return _numbers(z.center, z.squared_radius, z.get_vga_attitude())

    def three_points(p):
        q = _orthonormal(np.stack([p["d"], p["u"]], axis=1)) * _MP.sqrt(p["numbers"][2])
        points = [k.sphere(p["c"] + w) for w in (q[:, 0], q[:, 1], -q[:, 0])]
        return _orthonormal(np.stack(points, axis=1)).ravel()

    add("circle", circle, three_points, lambda v: k.decode_round(v.reshape(5, 3)))
    add("point moved by a screw", moved(motor), *image(lambda p: k.rigid(*screw(p))))
    def three_maps(p):
        return _merge(k.translation(p["c"]), k.dilation(p["numbers"][2]), k.translation(-p["c"]), k.sphere(p["y"]))

    def compose(v):
        first, second, third = (v[i:i + 25].reshape(5, 5) for i in (0, 25, 50))
        return _merge(first @ second @ third, v[75:])

    # g.scaling(c, s) multiplies the reflections in two spheres around c and loses many more digits far from the origin.
    add("point moved by a scaling", moved(lambda x: g.translation(x["c"]).compose(g.scaling(x["numbers"][2])).compose(
        g.translation(-x["c"]))), three_maps, compose, _on_versor(5, lambda v: v[:25].reshape(5, 5) @ v[25:]), k.center)
    add("point moved by an inversion", moved(lambda x: g.spherical_inversion(x["c"], x["numbers"][2])),
        lambda p: _merge(sphere(p), k.sphere(p["y"])), lambda v: _merge(k.reflection(v[:5]), v[5:]),
        _on_versor(5, lambda v: v[:25].reshape(5, 5) @ v[25:]), k.center)

    def velocity(x):
        z = g.get_velocity(motor(x))
        return _numbers(z.linear, z.angular)

    def pose(p):
        r, t = screw(p)
        return k.rigid(r, t).ravel()

    def field(v, dv):
        """The velocity ``S'S⁻¹`` of the motor."""
        w = dv.reshape(5, 5) @ _solve(v.reshape(5, 5), _eye(5))
        return _merge(w[:3] @ _mp([0.0, 0.0, 0.0, -0.5, 0.5]), w[:3, :3])

    field.takes_rate = True
    add("velocity of a motor", velocity, pose, field)
    return out


def _run_steps(steps, p: dict, dp: dict, change=None) -> np.ndarray:
    """The rate of the result. ``change`` is a step number and a random generator: that step starts from changed numbers."""
    x, dx = p, dp
    for i, step in enumerate(steps):
        if change is not None and change[0] == i:
            x, dx = _change(x, change[1]), _change_rate(x, dx, change[1], getattr(step, "versor_size", 0))
        if getattr(step, "takes_rate", False):
            return step(x, dx)
        if isinstance(x, dict):
            at = lambda t, x=x, dx=dx, f=step: f({q: x[q] + dx[q] * t for q in x})  # noqa: E731
        else:
            at = lambda t, x=x, dx=dx, f=step: f(x + dx * t)  # noqa: E731
        y, a, b = (np.asarray(at(t), dtype=object) for t in (_ZERO, _STEP, -_STEP))
        x, dx = y, (a - b) / (2 * _STEP)
    return np.ravel(dx)


def _change(x, rng):
    if isinstance(x, dict):
        return {k: _change(v, rng) for k, v in x.items()}
    size = max((abs(c) for c in x), default=_ZERO)
    return x + _mp(_CHANGE * rng.uniform(-1, 1, x.shape)) * size


def _change_rate(x, dx, rng, versor_size: int):
    """Changes the rate. The library stores the rate of a versor as its velocity ``S'S⁻¹``, so that is changed for a versor."""
    if not versor_size:
        return _change(dx, rng)
    n = versor_size
    s, ds = (v[:n * n].reshape(n, n) for v in (x, dx))
    velocity = _change((ds @ _solve(s, _eye(n))).ravel(), rng).reshape(n, n)
    return np.concatenate([(velocity @ s).ravel(), _change(dx[n * n:], rng)])


def _measure(operation: _Operation, operands, p: dict, dp: dict, rng) -> float:
    """The error of the library in units of κ·ε."""
    truth = _run_steps(operation.steps, p, dp)
    size, kappa = _norm(truth), 1.0
    for i in range(len(operation.steps)):
        for _ in range(3):
            kappa = max(kappa, _norm(_run_steps(operation.steps, p, dp, (i, rng)) - truth) / size / _CHANGE)
    return _norm(_mp(operation.library(operands)) - truth) / size / (kappa * EPS)


def geometry_accuracy(trials: int = 24, seed: int = 42) -> dict:
    """The errors of the rates in CGA and PGA in units of κ·ε, as lists by space and operation."""
    space = EuclideanQuadraticSpace.euclidean(3)
    errors: dict = {}
    for name, geometry in (("canonical", CanonicalCGaGeometricSpace), ("witt", WittCGaGeometricSpace), ("pga", PGaGeometricSpace)):
        operations = _geometry_operations(geometry.create(3), name)
        for trial in range(trials):
            rng = np.random.default_rng([seed, trial])
            x = _generate(rng, trial % len(STRATA))
            p, dp = ({q[len(s):]: _mp(v) for q, v in x.items() if (q[:1] == "d" and len(q) > 1) == bool(s)} for s in ("", "d"))
            operands = {q: qc.VectorTangent(space, x[q], x["d" + q]) for q in "cydu"}
            operands["numbers"] = [gc.ScalarJet.from_rates(float(v), [float(d)]) for v, d in zip(x["numbers"], x["dnumbers"])]
            for label, operation in operations.items():
                if label == "point moved by an inversion" and np.linalg.norm(x["c"]) > 100.0:
                    continue  # the library treats such a small sphere so far from the origin as a point
                errors.setdefault(f"{name}, {label}", []).append(_measure(operation, operands, p, dp, rng))
    return errors


# --------------------------------------------------------------------------------- geodesics, sensitivity, fits, surfaces


def _pairs(rng, n: int, stratum: int) -> dict:
    """Two planes with their rates, two bivectors, and a full matrix."""
    a = rng.uniform(-1, 1, (n, 2))
    b = rng.uniform(-1, 1, (n, 2))
    if stratum in (1, 3):
        b = a + (1e-2 if stratum == 1 else 1e-5) * b
    if stratum == 4:
        a[:, 1] = a[:, 0] + 1e-3 * a[:, 1]
    size = {2: 2.0, 3: 1e-5}.get(stratum, 0.4)
    count = n * (n - 1) // 2
    return dict(a=a, b=b, c=size * rng.uniform(-1, 1, count), y=rng.uniform(-1, 1, (n, n)))


def geodesic_accuracy(n: int = 4, trials: int = 15, seed: int = 42) -> dict:
    """The errors of the geodesic calculus and of the adjoint derivatives in units of κ·ε."""
    q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(n, n)))
    dense = (q * np.linspace(0.6, 1.7, n)) @ q.T
    spaces = [EuclideanQuadraticSpace.euclidean(n), CanonicalQuadraticSpace.euclidean(n), SylvesterQuadraticSpace.sylvester(0.5 * (dense + dense.T))]
    errors: dict = {}
    upper = np.triu_indices(n, 1)
    for space in spaces:
        m = _mp(np.asarray(space.get_metric_matrix()))
        inverse = _solve(m, _eye(n))

        def projection(a, m=m):
            return a @ _solve(a.T @ m @ a, a.T @ m)

        def generator(a, b, projection=projection):
            # The product of the reflections in both blades is the exponential of twice the generator.
            i = _eye(n)
            return _logm((2 * projection(b) - i) @ (2 * projection(a) - i)) / 2

        def logarithm(v, inverse=inverse, generator=generator):
            return (generator(v[:2 * n].reshape(n, 2), v[2 * n:].reshape(n, 2)) @ inverse)[upper]

        def distance(v, generator=generator):
            w = generator(v[:2 * n].reshape(n, 2), v[2 * n:].reshape(n, 2))
            return [_MP.sqrt(-sum(np.diag(w @ w))) / 2]  # the mean of the squared angles

        def slerp(v, generator=generator):
            a = v[:2 * n].reshape(n, 2)
            return _span(_expm(generator(a, v[2 * n:].reshape(n, 2)) * _MP.mpf(0.3)) @ a).ravel()

        steps = {
            "logarithm": (lambda a, b: _numbers(qc.geodesic_logarithm(a, b).derivative().coefficients_matrix[upper]), logarithm),
            "distance": (lambda a, b: _numbers(a.get_geodesic_distance(b)), distance)}
        if np.allclose(np.asarray(space.get_metric_matrix()), np.eye(n)):  # the interpolation uses the Euclidean metric
            steps["slerp"] = (lambda a, b: _numbers(a.slerp(b, 0.3)), slerp)
        for trial in range(trials):
            stratum = trial % len(STRATA)
            rng = np.random.default_rng([seed, n, trial])
            x, d = _pairs(rng, n, stratum), _pairs(rng, n, 0)
            if np.linalg.det(x["a"].T @ np.array(m, dtype=float) @ x["b"]) < 0.0:  # the blades need similar orientations
                x["b"], d["b"] = x["b"][:, ::-1], d["b"][:, ::-1]
            a, b = (qc.SubspaceTangent.from_vectors([qc.VectorTangent(space, v, dv) for v, dv in zip(x[k].T, d[k].T)]) for k in "ab")
            p, dp = ({"v": _merge(_mp(z["a"]), _mp(z["b"]))} for z in (x, d))

            def scaled(v):
                """The columns of an operand with their own sizes, because the library orthonormalises them first."""
                return np.concatenate([_orthonormal(v["v"][i:i + 2 * n].reshape(n, 2)).ravel() for i in (0, 2 * n)])

            cosines = np.linalg.svd(np.linalg.qr(x["a"])[0].T @ np.linalg.qr(x["b"])[0], compute_uv=False)
            if cosines[-1] > 1e-3:
                for label, (library, f) in steps.items():
                    operation = _Operation(lambda z, h=library: h(*z), (scaled, f))
                    errors.setdefault(f"{label} / {type(space).__name__}", []).append(_measure(operation, (a, b), p, dp, rng))
            _adjoint_errors(space, m, inverse, x, errors, rng)
    return errors


def _adjoint_errors(space, m, inverse, x: dict, errors: dict, rng) -> None:
    n = space.dimensions
    c, y = x["c"], _mp(x["y"])

    def exponential(b):
        """The adjoint derivative: the inner product of Y with the derivative in each direction."""
        out = _mp(np.zeros((n, n)))
        for i, j in combinations(range(n), 2):
            e = _mp(np.zeros((n, n)))
            e[i, j], e[j, i] = _MP.mpf(1), _MP.mpf(-1)
            rate = (_expm((_skew(b, n) + e * _STEP) @ m) - _expm((_skew(b, n) - e * _STEP) @ m)) / (2 * _STEP)
            out[i, j] = np.sum(y * rate) / 2
            out[j, i] = -out[i, j]
        return out

    b, truth, kappa = _mp(c), None, 1.0
    truth = exponential(b)
    for _ in range(3):
        kappa = max(kappa, _norm(exponential(_change(b, rng)) - truth) / _norm(truth) / _CHANGE)
    skew = np.zeros((n, n))
    skew[np.triu_indices(n, 1)] = c
    actual = _mp(qc.exponential_adjoint(space.bivector(skew - skew.T), x["y"]))
    errors.setdefault(f"adjoint of the exponential / {type(space).__name__}", []).append(
        _norm(actual - truth) / _norm(truth) / (kappa * EPS))


def _eigenvectors(s: np.ndarray, k: int) -> np.ndarray:
    values, vectors = _MP.eigsy(_MP.matrix(s.tolist()))
    n = s.shape[0]
    order = sorted(range(n), key=lambda j: -values[j])[:k]
    return np.array([[vectors[i, j] for j in order] for i in range(n)], dtype=object)


def fit_accuracy(trials: int = 15, seed: int = 42) -> dict:
    """The errors of the rates of fitted planes and spheres in units of κ·ε."""
    space, count = EuclideanQuadraticSpace.euclidean(3), 7
    errors: dict = {}

    def plane(v):
        x = v["x"].reshape(count, 3)
        c = np.sum(x, axis=0) / count
        q = _eigenvectors((x - c).T @ (x - c), 2)
        return _merge(c, q @ q.T)

    def sphere(v, start):
        x, z = v["x"].reshape(count, 3), _mp(start)
        for _ in range(60):  # Newton's method for the centre; the best radius is the mean distance
            w = x - z
            size = np.array([_MP.sqrt(u @ u) for u in w], dtype=object)
            u = w / size[:, None]
            mean, h = np.sum(size) / count, np.sum(u, axis=0) / count
            gradient = -(size - mean) @ u
            hessian = _mp(np.zeros((3, 3)))
            for s, e in zip(size, u):
                hessian = hessian + np.outer(e, e - h) - (_eye(3) - np.outer(e, e)) * ((s - mean) / s)
            step = _solve(hessian, gradient[:, None])[:, 0]
            z = z - step
            if _norm(step) < 1e-45:
                break
        else:
            raise ArithmeticError("the reference did not converge")
        return _merge(z, mean)

    for trial in range(trials):
        stratum = trial % 3
        rng = np.random.default_rng([seed, trial])
        shift = rng.uniform(-1, 1, 3) * (1e3 if stratum == 1 else 1.0)
        a = rng.normal(size=(count, 3))
        points = {"plane": a * [1.0, 0.7, 1e-3 if stratum == 2 else 0.1] @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + shift,
                  "sphere": 2.0 * a / np.linalg.norm(a, axis=1)[:, None] * (1.0 + 0.03 * rng.uniform(-1, 1, (count, 1))) + shift}
        d = rng.uniform(-1, 1, (count, 3))
        for label, x in points.items():
            operands = [qc.VectorTangent(space, v, dv) for v, dv in zip(x, d)]
            if label == "plane":
                z = fit_flat(operands, 2)
                operation = _Operation(lambda _, z=z: _numbers(z.center, z.attitude), (plane,))
            else:
                z = fit_round(operands)
                operation = _Operation(lambda _, z=z: _numbers(z.center, z.radius), (lambda v, s=z.center.value: sphere(v, s),))
            errors.setdefault(f"fitted {label}", []).append(_measure(operation, operands, {"x": _mp(x).ravel()}, {"x": _mp(d).ravel()}, rng))
    return errors


def surface_accuracy(signature=(4, 0), trials: int = 12, seed: int = 42) -> dict:
    """The errors of the curvature of quadrics and the Laplacian of a function on them, in units of κ·ε."""
    n = sum(signature)
    signs = np.array([1.0] * signature[0] + [-1.0] * signature[1])
    ga, m = GeometricAlgebra.from_diagonal(list(signs)), _mp(np.diag(signs))
    errors: dict = {}

    def geometry(a, x, b):
        g = a @ x * 2
        up = m @ g
        square = g @ up
        i, h = _eye(n), 2 * a
        p = i - np.outer(up, g) / square  # projects vectors on the tangent space
        form = -(p.T @ h @ p)  # N·II times the size of the gradient
        shape = m @ form
        trace = sum(np.diag(shape))
        ricci = (trace * form - form @ shape) / square
        scalar = (trace ** 2 - sum(np.diag(shape @ shape))) / square
        # Laplacian of b·x + x₀²: the tangent part of the second derivative and the mean curvature.
        slope = b.copy()
        slope[0] += 2 * x[0]
        second = _mp(np.zeros((n, n)))
        second[0, 0] = _MP.mpf(2)
        laplacian = sum(np.diag(m @ p.T @ second @ p)) + trace * (slope @ up) / square
        return dict(ricci=[b @ p.T @ ricci @ p @ b], scalar=[scalar], laplacian=[laplacian])

    for trial in range(trials):
        rng = np.random.default_rng([seed, n, trial])
        a = rng.uniform(-1, 1, (n, n))
        a = 0.5 * (a + a.T) + 1.5 * np.eye(n)
        x, b = rng.uniform(-1, 1, (2, n)) * (10.0 ** rng.uniform(-2, 2) if trial % 2 else 1.0)
        surface = gc.VectorManifold.from_equations(
            lambda y, a=a: sum(float(a[i, j]) * y[i] * y[j] for i in range(n) for j in range(n)))

        def function(y, b=b):
            return sum(float(c) * y[i] for i, c in enumerate(b)) + y[0] ** 2

        p = surface.at(ga.vector(x))
        actual = dict(ricci=[p.ricci_curvature(ga.vector(b))], scalar=[p.scalar_curvature()], laplacian=[p.laplacian(function)])
        values = [_mp(v) for v in (a, x, b)]
        truth = geometry(*values)
        kappa = dict.fromkeys(truth, 1.0)
        for _ in range(5):
            other = geometry(*(v + _mp(_CHANGE * rng.uniform(-1, 1, v.shape)) * max(abs(c) for c in v.ravel()) for v in values))
            for k in truth:
                kappa[k] = max(kappa[k], _norm(np.subtract(other[k], truth[k])) / _norm(truth[k]) / _CHANGE)
        for k in truth:
            errors.setdefault(f"{k} of a quadric", []).append(
                _norm(_mp(actual[k]) - np.asarray(truth[k])) / _norm(truth[k]) / (kappa[k] * EPS))
    return errors


def run_geometry_accuracy(trials: int = 24, seed: int = 42, limit: float = LIMIT) -> list:
    """The operations whose 95th percentile is over the limit."""
    failures = _judge(geometry_accuracy(trials, seed), ("geometry accuracy",), limit)
    failures += _judge(geodesic_accuracy(4, max(5, trials // 2), seed), ("geodesic accuracy",), limit)
    failures += _judge(fit_accuracy(max(6, trials // 2), seed), ("fit accuracy",), limit)
    for signature in ((3, 0), (4, 0), (3, 1)):
        failures += _judge(surface_accuracy(signature, max(6, trials // 2), seed), ("surface accuracy", signature), limit)
    return failures
