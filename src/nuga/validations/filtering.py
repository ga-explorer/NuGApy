"""Validations of the filters.

* :func:`linear_accuracy` compares the linear filter and smoother with the solution of the whole problem in 100-digit arithmetic:
  all states and measurements have one joint distribution, and one large matrix is inverted. The errors are in units of κ·ε. The
  condition number κ comes from small random changes of all numbers of the problem.
* :func:`steady_state_accuracy` does the same for the steady state.
* :func:`margin_accuracy` does the same for the passivity margins and stability margins.
* :func:`consistency` runs filters many times with random data and tests whether the errors have the estimated covariance.
* :func:`compare_update_modes` prints the errors of the four update modes for a body with a large first error.

Command line: ``python -m nuga.validations filtering --trials 24``.
"""

from __future__ import annotations

import math

import numpy as np

from ..filtering import (Covariance, FilterStep, Gaussian, LinearKalmanFilter, MotorFilter, MotorStates, PolyphaseTracker, Round,
                         RoundFilter, RoundStates, SubspaceMotionFilter, SubspaceMotionStates, InertialFilter, simulate)
from ..geometry import CanonicalCGaGeometricSpace, PGaGeometricSpace
from ..spaces.euclidean import EuclideanQuadraticSpace
from ..symmetry import StabilityMargin, StateSpaceModel
from .calculus import _MP, EPS, LIMIT, _judge

STRATA = ("generic", "unknown start", "exact measurements", "nearly equal precise measurements", "scales 1e±4")
_DIGITS, _CHANGE = 100, 1e-20


# --------------------------------------------------------------------------------------------------------- linear filters


def _mp(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return np.array([_MP.mpf(float(x)) for x in a.reshape(-1)], dtype=object).reshape(a.shape)


def _changed(a: np.ndarray, rng) -> np.ndarray:
    return a * (1 + _mp(_CHANGE * rng.uniform(-1.0, 1.0, a.shape)))


def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elimination with the largest pivot of each column."""
    a, b = a.copy(), b.copy()
    n = len(a)
    for k in range(n):
        p = k + max(range(n - k), key=lambda i: abs(a[k + i, k]))
        if p != k:
            a[[k, p]], b[[k, p]] = a[[p, k]], b[[p, k]]
        for i in range(k + 1, n):
            f = a[i, k] / a[k, k]
            a[i, k:] = a[i, k:] - f * a[k, k:]
            b[i] = b[i] - f * b[k]
    for k in reversed(range(n)):
        b[k] = (b[k] - a[k, k + 1:] @ b[k + 1:]) / a[k, k]
    return b


def _joint_solution(problem: dict, steps: int) -> tuple:
    """The mean and the covariance of all states given all measurements, for a start with the mean 0."""
    f, h, g, r, s, d, c = (problem[k] for k in ("F", "H", "G", "R", "S", "D", "c"))
    n, m = h.shape[1], h.shape[0]
    size = s.shape[1] + steps * r.shape[1] + (steps - 1) * g.shape[1]
    a, b, mean = np.zeros((n, size), dtype=object), d, np.zeros(n, dtype=object)
    a[:, :s.shape[1]] = s
    at, states, rows, blind, e = s.shape[1], [], [], [], []
    for k in range(steps):
        row = h @ a
        row[:, at:at + r.shape[1]] = r
        at += r.shape[1]
        rows.append(row)
        blind.append(h @ b)
        e.append(problem["z"][k] - h @ mean)
        states.append((mean, a, b))
        if k < steps - 1:
            a, b, mean = f @ a, f @ b, f @ mean + c
            a[:, at:at + g.shape[1]] = g
            at += g.shape[1]
    noise, blind, e = np.vstack(rows), np.vstack(blind), np.concatenate(e)
    # The most probable numbers u and c with N u + B c = e, for the independent numbers u and the unknown numbers c.
    q = d.shape[1]
    total = np.block([[noise @ noise.T, blind], [blind.T, np.zeros((q, q), dtype=object)]])
    e = np.concatenate([e, np.zeros(q, dtype=object)])
    means, covariances = [], []
    for mean, a, b in states:
        k = np.hstack([a @ noise.T, b])
        x = _solve(total, np.column_stack([e, k.T]))
        means.append(mean + k @ x[:, 0])
        covariances.append(a @ a.T - k @ x[:, 1:])
    return means, covariances


def _make_problem(rng, stratum: str, n: int, m: int, steps: int) -> dict:
    p = {"F": np.eye(n) + 0.2 * rng.normal(size=(n, n)), "H": rng.normal(size=(m, n)), "G": 0.3 * rng.normal(size=(n, 1)),
         "R": 0.3 * np.eye(m), "S": rng.normal(size=(n, n)), "D": np.zeros((n, 0)), "c": rng.normal(size=n),
         "z": 3.0 * rng.normal(size=(steps, m))}
    if stratum == "unknown start":
        p["S"], p["D"] = np.zeros((n, 0)), np.eye(n)
    elif stratum == "exact measurements":
        p["R"] = p["R"][:, 1:]
    elif stratum.startswith("nearly"):
        p["H"][1] = p["H"][0] + 1e-3 * rng.normal(size=n)
        p["R"] = 1e-6 * np.eye(m)
    elif stratum.startswith("scales"):
        u, v = 10.0 ** rng.uniform(-4, 4, n), 10.0 ** rng.uniform(-4, 4, m)
        p["F"], p["H"] = u[:, None] * p["F"] / u, v[:, None] * p["H"] / u
        p["G"], p["R"], p["S"] = u[:, None] * p["G"], v[:, None] * p["R"], u[:, None] * p["S"]
        p["c"], p["z"] = u * p["c"], v * p["z"]
    return p


def _errors(actual: tuple, truth: tuple, units: list) -> np.ndarray:
    """The largest errors of the means and of the covariances, in units of the standard deviations and the means."""
    means = max(max(abs(x) for x in (a - b) / u) for a, b, u in zip(actual[0], truth[0], units))
    covariances = max(max(abs(x) for x in ((a - b) / u[:, None] / u).reshape(-1)) for a, b, u in zip(actual[1], truth[1], units))
    return np.array([float(means), float(covariances)])


def linear_accuracy(trials: int = 24, seed: int = 42, n: int = 3, m: int = 2, steps: int = 4) -> dict:
    """The errors of the filter with its smoother, in units of κ·ε and in units of the standard deviations and the means."""
    errors: dict = {}
    with _MP.workdps(_DIGITS):
        for trial in range(trials):
            rng, stratum = np.random.default_rng([seed, n, trial]), STRATA[trial % len(STRATA)]
            p = _make_problem(rng, stratum, n, m, steps)
            f = LinearKalmanFilter(np.zeros(n), Covariance(p["S"], p["D"]))
            for k in range(steps):
                f.update(p["z"][k], p["H"], Covariance(p["R"]))
                if k < steps - 1:
                    f.predict(p["F"], Covariance(p["G"]), p["c"])
            smooth = f.smooth()
            exact = {k: _mp(v) for k, v in p.items()}
            truth = _joint_solution(exact, steps)
            units = [_mp([math.sqrt(abs(float(q[i, i]))) + abs(float(x[i])) for i in range(n)]) for x, q in zip(*truth)]
            error = _errors(([_mp(g.mean) for g in smooth], [_mp(g.covariance.matrix) for g in smooth]), truth, units)
            kappa = np.ones(2)
            for _ in range(3):
                other = _joint_solution({k: _changed(v, rng) for k, v in exact.items()}, steps)
                kappa = np.maximum(kappa, _errors(other, truth, units) / _CHANGE)
            for name, x, y in zip(("mean", "covariance"), error / (kappa * EPS), error):
                errors.setdefault(f"{name} / {stratum}", []).append((x, y))
    return errors


def steady_state_accuracy(trials: int = 24, seed: int = 42, n: int = 3) -> dict:
    """The errors of the steady state, in units of κ·ε."""
    errors: dict = {}

    def limit(p: np.ndarray, f, h, q, r) -> np.ndarray:
        for _ in range(2000):
            k = _solve(h @ p @ h.T + r, h @ p)
            new = f @ (p - (h @ p).T @ k) @ f.T + q
            new = (new + new.T) / 2
            change, p = max(abs(x) for x in (new - p).reshape(-1)), new
            if change <= _MP.mpf(10) ** -32 * max(abs(x) for x in p.reshape(-1)):
                return p
        raise RuntimeError("the reference did not converge")

    for trial in range(trials):
        rng = np.random.default_rng([seed, n, trial, 1])
        f, g, h = rng.normal(size=(n, n)), rng.normal(size=(n, 2)), rng.normal(size=(1 + trial % 2, n))
        f *= rng.uniform(0.5, 1.5) / np.max(np.abs(np.linalg.eigvals(f)))
        r = 0.5 * np.eye(len(h))
        s = FilterStep(f, Covariance(g), h, Covariance(r)).steady_state()
        if np.max(np.abs(np.linalg.eigvals(s.closed_loop))) > 0.85:
            continue
        start, exact = _mp(s.prediction.matrix), [_mp(x) for x in (f, h, g, r)]

        def solve(values, p=start):
            a, b, c, d = values
            return limit(p, a, b, c @ c.T, d @ d.T)

        truth = solve(exact)
        size = max(abs(x) for x in truth.reshape(-1))
        kappa = 1.0
        for _ in range(3):
            other = solve([_changed(v, rng) for v in exact])
            kappa = max(kappa, float(max(abs(x) for x in (other - truth).reshape(-1)) / size) / _CHANGE)
        error = float(max(abs(x) for x in (start - truth).reshape(-1)) / size)
        errors.setdefault("steady state", []).append(error / (kappa * EPS))
    return errors


def margin_accuracy(trials: int = 24, seed: int = 42, n: int = 3) -> dict:
    """The errors of the passivity margin and of the stability margin, in units of κ·ε.

    The reference is the minimum near the frequency that the library found, from parabolas with 100 digits. That no other frequency
    has a smaller value is a subject of the unit tests, which use fine sweeps.
    """
    errors: dict = {}

    def minimum(value, w):
        # Away from the axis of a parabola the error of a step is of third order, so four steps are enough.
        step = _MP.mpf(10) ** -5
        for _ in range(4):
            low, mid, high = value(w - step), value(w), value(w + step)
            bend = low - 2 * mid + high
            if bend <= 0:
                break
            w, step = w + step * (low - high) / (2 * bend), step / 100
        return value(w)

    def poles(w):
        return _MP.mpc(0, w)

    def resistance(a, b, c, d):
        def value(w):
            h = d + c @ _solve(np.eye(n, dtype=object) * poles(w) - a, b + _MP.mpc(0))
            h = (h + np.array([[_MP.conj(x) for x in row] for row in h.T])) / 2
            return min(_MP.eighe(_MP.matrix(h.tolist()), eigvals_only=True))

        return value

    def distance(a):
        def value(w):
            m = _MP.matrix((np.eye(n, dtype=object) * poles(w) - a).tolist())
            return min(_MP.svd_c(m, compute_uv=False))

        return value

    with _MP.workdps(40):
        for trial in range(trials):
            rng = np.random.default_rng([seed, n, trial, 2])
            a = rng.normal(size=(n, n))
            a[::2, 1::2] *= 4.0
            a -= (np.max(np.linalg.eigvals(a).real) + rng.uniform(0.1, 1.0)) * np.eye(n)
            m = 1 + trial % 2
            model = StateSpaceModel(a, rng.normal(size=(n, m)), rng.normal(size=(m, n)), rng.normal(size=(m, m)))
            worst, margin = model.passivity().worst, StabilityMargin(a).worst
            for name, found, create, values in (("passivity margin", worst, resistance, (model.a, model.b, model.c, model.d)),
                                                ("stability margin", margin, distance, (a,))):
                if math.isinf(found.frequency) or abs(found.frequency) > 1e6:
                    continue
                exact, w = [_mp(x) for x in values], _MP.mpf(found.frequency)
                truth = minimum(create(*exact), w)
                kappa = max(1.0, *(float(abs(minimum(create(*[_changed(x, rng) for x in exact]), w) / truth - 1)) / _CHANGE
                                   for _ in range(3)))
                errors.setdefault(name, []).append(float(abs(found.margin / truth - 1)) / (kappa * EPS))
    return errors


# ------------------------------------------------------------------------------------------------------ simulated filters


def _tracker_run(is_known: bool, steps: int = 3):
    """Three phases with noise, whose phasors and frequency change slowly. The estimates are taken after 20, 40 and 60 samples."""
    def run(rng):
        phasors = (rng.normal(size=6) + np.array([0, 0, 0, 0, 8, 6])) / 10
        frequency = 50.0 if is_known else 50.0 + rng.normal()
        noises = {} if is_known else {"frequency_deviation": 1.0, "frequency_noise": 0.5}
        f = PolyphaseTracker(1000, 50, noise=4e-4, amplitude_noise=1e-3, keep_history=False, **noises)
        pairs = []
        for k in range(20 * steps):
            if k:
                angle = 2.0 * math.pi * frequency / 1000
                turned = np.exp(1j * angle) * (phasors[::2] + 1j * phasors[1::2])
                phasors = np.column_stack([turned.real, turned.imag]).reshape(-1) + math.sqrt(1e-6) * rng.normal(size=6)
                frequency += 0.0 if is_known else math.sqrt(0.5e-3) * rng.normal()
            z = np.array([x + 1j * y for x, y in phasors.reshape(3, 2)])
            phases = np.exp(2j * np.pi * np.outer(np.arange(3), np.arange(3)) / 3)
            f.update((phases @ z).real + 0.02 * rng.normal(size=3))
            if k % 20 == 19:
                e = f.estimate
                pairs.append((Gaussian.vector(e.mean, e.covariance), phasors if is_known else np.append(frequency, phasors)))
        return pairs

    return run


_POINTS = np.array([[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 3.0], [-3.0, 2.0, 1.0]])


def _pose_run(mode: str, angle: float, steps: int = 3, kind: str = "points", smooths: bool = False):
    """A body that moves with a known velocity and measures known points or directions with random errors."""
    s = MotorStates(PGaGeometricSpace.create(3))
    p, q, velocity = s.covariance_of(1.0, angle), s.covariance_of(0.02, 0.02), s.change_of([0.5, 0.0, 0.0], [0.0, 0.1, 0.2])
    one = s.exp(np.zeros(6))

    def run(rng):
        x = s.move(one, p.root @ rng.normal(size=6))
        f, pairs = MotorFilter(Gaussian(s, one, p), mode), []
        for k in range(steps):
            if k:
                x = s.move(x.compose(s.exp(velocity)), q.root @ rng.normal(size=6))
                f.predict_velocity(velocity, 1.0, q)
            r, t, _ = s.decode(x)
            if kind == "points":
                f.update(f.measurements.points(_POINTS, (_POINTS - t) @ r + 0.1 * rng.normal(size=(4, 3)), 0.01))
            elif kind == "far points":
                f.update(f.measurements.points(10.0 * _POINTS, (10.0 * _POINTS - t) @ r + 0.1 * rng.normal(size=(4, 3)), 0.01))
            elif kind == "marks on the body":
                marks = 0.25 * _POINTS[:3]
                f.update(f.measurements.points(marks, marks @ r.T + t + 0.1 * rng.normal(size=(3, 3)), 0.01, "world"))
            else:
                noise = s.covariance_of(0.1, 0.5)
                f.update(f.measurements.motor(Gaussian(s, s.move(x, noise.root @ rng.normal(size=6)), noise)))
            pairs.append((f.estimate, x))
        return [(g, x) for g, (_, x) in zip(f.smooth(), pairs)] if smooths else pairs

    return run


def _inertial_run(steps: int = 3):
    """A body with an inertial sensor with unknown biases, which measures its position and known points."""
    p = Covariance.from_deviations(np.repeat([0.4, 0.5, 1.0], 3))
    b, noise = Covariance.from_deviations(np.repeat([0.02, 0.1], 3)), np.repeat([1e-4, 1e-2], 3)
    gravity = np.array([0.0, 0.0, -9.81])

    def run(rng):
        f = InertialFilter.create(np.eye(3), [1.0, 0.0, 0.0], np.zeros(3), p, bias_covariance=b, gravity=gravity)
        s, pairs = f.states, []
        x = s.move(f.mean, np.append(p.root @ rng.normal(size=9), b.root @ rng.normal(size=6)))
        for _ in range(steps):
            for _ in range(5):
                w, a = np.array([0.1, 0.2, 0.5]), np.array([0.5, 0.0, 9.5])
                f.predict_inertial(w, a, 0.1, noise)
                e = x[1] + np.sqrt(noise) * rng.normal(size=6)
                x = (s.parts[0].inertial_step(x[0], w - e[:3], a - e[3:], 0.1, gravity)[0], x[1])
            r, t = s.parts[0].decode(x[0])
            f.update(f.measurements.points(_POINTS, (_POINTS - t[:, 1]) @ r + 0.1 * rng.normal(size=(4, 3)), 0.01))
            f.update(f.measurements.position(t[:, 1] + 0.1 * rng.normal(size=3), 0.01))
            pairs.append((f.estimate, x))
        return pairs

    return run


def _subspace_run(steps: int = 3):
    """A plane in four dimensions that turns with a slowly changing velocity."""
    space = EuclideanQuadraticSpace.euclidean(4)
    s, p = SubspaceMotionStates(space, 2), Covariance.from_deviations(np.repeat([0.2, 0.05], 4))
    start = s.check((space.subspace(np.eye(4)[:, :2]), space.bivector(np.zeros((4, 4)))))

    def run(rng):
        x, f, pairs = s.move(start, p.root @ rng.normal(size=8)), SubspaceMotionFilter(Gaussian(s, start, p)), []
        for k in range(steps):
            if k:
                step = SubspaceMotionFilter(Gaussian(s, x))
                step.predict_motion(1.0, 1e-3)
                x = step.estimate.sample(rng)
                f.predict_motion(1.0, 1e-3)
            f.update(f.measurements.subspace(s.subspaces.move(x[0], 0.1 * rng.normal(size=4)), 0.01))
            pairs.append((f.estimate, x))
        return pairs

    return run


def _circle_run(steps: int = 3):
    """A circle that moves with an uncertain motor. Points of the circle are measured."""
    g = CanonicalCGaGeometricSpace.create(3)
    s, m = RoundStates(g, 2), MotorStates(g)
    start = s.check(Round([1.0, 0.0, 0.0], s.space.subspace(np.eye(3)[:, :2]), 2.0))
    p, q, step = s.covariance_of(0.3, 0.2, 0.1), m.covariance_of(0.05, 0.05), m.exp(m.change_of([0.3, 0.0, 0.1], [0.1, 0.2, 0.0]))

    def run(rng):
        x, f, pairs = s.move(start, p.root @ rng.normal(size=6)), RoundFilter(Gaussian(s, start, p)), []
        for k in range(steps):
            if k:
                true = RoundFilter(Gaussian(s, x))
                true.predict_motion(Gaussian(m, m.move(step, q.root @ rng.normal(size=6))))
                x = true.mean
                f.predict_motion(Gaussian(m, step, q))
            angles = 2.0 * math.pi * rng.random(8)
            points = x.center + x.radius * np.column_stack([np.cos(angles), np.sin(angles)]) @ s.frame(x)[0].T
            f.update(f.measurements.points(points + 0.05 * rng.normal(size=(8, 3)), 0.0025))
            pairs.append((f.estimate, x))
        return pairs

    return run


def consistency(runs: int = 200, seed: int = 42, probability: float = 0.9999) -> list:
    """The filters whose errors do not have the estimated covariance."""
    failures = []
    for name, run in (("pose", _pose_run("iterated", 0.7)), ("smoothed pose", _pose_run("iterated", 0.7, smooths=True)),
                      ("inertial navigation", _inertial_run()), ("subspace", _subspace_run()), ("circle", _circle_run()),
                      ("polyphase signal", _tracker_run(True)), ("polyphase signal with an unknown frequency", _tracker_run(False))):
        result = simulate(run, runs, seed)
        for k in range(3):
            test = result.at(k, probability)
            if not test.is_consistent:
                failures.append(("consistency", name, f"time {k}", f"{test.mean:.3f} is not in [{test.lower:.3f}, {test.upper:.3f}]"))
    return failures


def compare_update_modes(runs: int = 40, seed: int = 42, angle: float = 40.0, steps: int = 12) -> dict:
    """The mean angle between the estimated and the true attitude in degrees, after the first and the last measurement.

    The first attitude has an error with the standard deviation ``angle`` in degrees about each axis, and the first position one of 1.
    The quadrature is not in this comparison: for the six numbers of a pose it needs 5⁶ points in every update.
    """
    result = {}
    s = MotorStates(PGaGeometricSpace.create(3))
    for kind in ("points", "far points", "marks on the body", "measured poses"):
        for mode in ("iterated", "single step", "invariant", "unscented"):
            if (kind, mode) == ("measured poses", "invariant"):
                continue  # there is no such update
            run, angles = _pose_run(mode, math.radians(angle), steps, kind), []
            for child in np.random.SeedSequence(seed).spawn(runs):
                pairs = run(np.random.default_rng(child))
                angles.append([np.linalg.norm(s.decode(e.mean)[0] - s.decode(x)[0]) for e, x in (pairs[0], pairs[-1])])
            # The distance of two rotation matrices is √8 sin(angle/2).
            result[kind, mode] = np.degrees(2.0 * np.arcsin(np.minimum(np.array(angles) / math.sqrt(8.0), 1.0))).mean(axis=0)
    return result


def run(trials: int = 24, seed: int = 42, runs: int = 200, limit: float = LIMIT) -> list:
    """All failures."""
    failures = []
    for name, values in linear_accuracy(max(trials, 5), seed).items():
        relative, absolute = np.sort([x for x, _ in values]), max(y for _, y in values)
        p95 = relative[round(0.95 * (len(values) - 1))]
        # κ comes from the numbers of the problem only. The filter also rounds the state between the steps, and a very precise
        # measurement can make that error larger. So a few larger errors are allowed as long as they do not matter.
        if not np.median(relative) <= limit or not p95 <= limit and not absolute <= 1e-8:
            failures.append(("linear filter", name, f"error {p95:.3g} κ·ε, {absolute:.3g} standard deviations"))
    failures += _judge(steady_state_accuracy(max(trials, 5), seed), ("steady state",), limit)
    failures += _judge(margin_accuracy(max(trials, 5), seed), ("margins",), limit)
    return failures + consistency(runs, seed)
