"""The shared values of robust updates and of estimated noises."""

import numpy as np

from nuga.filtering import (Covariance, Gaussian, HuberLoss, LinearKalmanFilter, MotorFilter, MotorStates, NoiseEstimate, StudentTLoss,
                            fit_noise)
from nuga.geometry import PGaGeometricSpace, RigidVelocity

from .test_reference_values import check, load

LOSSES = {"huber": HuberLoss(), "student": StudentTLoss(3)}


def test_robust_updates():
    inputs, outputs = load("filter-robust")
    h, z, r, points, seen, start = (inputs[k] for k in ("h", "z", "r", "points", "seen", "start"))
    s, results = MotorStates(PGaGeometricSpace.create(3)), {}
    for name, loss in LOSSES.items():
        results[f"{name}_numbers"] = [v for m in (1, 3, 4) for v in
                                      [f(x, m) for x in (0.5, 20.0) for f in (loss.weight, loss.log_density)] + [loss.mean_share(m)]]
        for kind, first in (("known", Covariance(inputs["root"])), ("unknown", Covariance.unknown_in(3))):
            k = LinearKalmanFilter(np.zeros(3), first)
            result = k.update(z[0], h, r, loss=loss, group_size=2)
            results |= {f"{name}_{kind}_mean": k.mean, f"{name}_{kind}_covariance": k.covariance.matrix,
                        f"{name}_{kind}_weights": result.weights, f"{name}_{kind}_likelihood": result.log_likelihood}
        f = MotorFilter(Gaussian(s, s.exp(start[0]), 1.0), loss=loss)
        update = f.update(f.measurements.points(points, seen, 0.01))
        f.predict_motion(Gaussian(s, s.exp(start[0]), 1e-3))
        f.update(f.measurements.points(points, seen, 0.01))
        rotation, translation, _ = s.decode(f.mean)
        results |= {f"{name}_rotation": rotation, f"{name}_translation": translation, f"{name}_pose_covariance": f.covariance.matrix,
                    f"{name}_pose_weights": update.weights, f"{name}_pose_likelihood": f.log_likelihood,
                    f"{name}_smooth": s.decode(f.smooth()[0].mean)[1]}
    check(outputs, results)


def test_noise_estimation():
    inputs, outputs = load("noise-estimation")
    z, g, points, seen = (inputs[k] for k in ("z", "g", "points", "seen"))
    results = {}

    def run(q, r, loss=None):
        f = LinearKalmanFilter(np.zeros(2), Covariance.unknown_in(2))
        for row in z:
            f.predict(0.9 * np.eye(2), q.through(g))
            f.update(row, np.eye(2), r, loss=loss, group_size=None if loss is None else 1)
        return f

    def create():
        return NoiseEstimate([[0.3, 0.1], [0.1, 0.2]]), NoiseEstimate([0.5, 0.5], "diagonal")

    for name, loss in {"normal": None, **LOSSES}.items():
        q, r = create()
        q.is_fixed = r.is_fixed = True
        results[f"{name}_score"] = run(q, r, loss).noise_learner.score
        q, r = create()
        f = run(q, r, loss)
        results |= {f"{name}_process": q.matrix, f"{name}_sensor": r.matrix, f"{name}_likelihood": f.log_likelihood}
    q, r = create()
    fit = fit_noise(lambda: run(q, r), [q, r])
    results |= {"fit_process": q.matrix, "fit_sensor": r.matrix, "fit_likelihood": fit.log_likelihood,
                "fit_deviations": np.concatenate([q.variance_deviations, r.variance_deviations])}

    s = MotorStates(PGaGeometricSpace.create(3))
    for mode in ("iterated", "invariant", "unscented"):
        q, r = NoiseEstimate(np.full(6, 0.01), "scale"), NoiseEstimate(np.full(3, 0.01), "diagonal", 2, 30)
        f = MotorFilter(Gaussian(s, s.exp(np.zeros(6)), 0.1), mode)
        for k in range(6):
            f.predict_velocity(RigidVelocity([0.1, 0.0, 0.0], np.zeros((3, 3))), 1.0, q)
            f.update(f.measurements.points(points, points + seen[4 * k:4 * k + 4], r))
        results |= {f"{mode}_process": q.matrix[0, 0], f"{mode}_sensor": np.diag(r.matrix), f"{mode}_translation": s.decode(f.mean)[1]}
    check(outputs, results)
