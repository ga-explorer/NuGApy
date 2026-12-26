"""The shared values of the Kalman filters."""

import numpy as np

from nuga.filtering import (Covariance, ExtendedPoseStates, FilterStep, Gaussian, InertialFilter, LinearKalmanFilter, MotorFilter,
                            MotorStates, Round, RoundFilter, RoundStates, SubspaceMotionFilter, SubspaceMotionStates,
                            SymmetricKalmanFilter, covariance_distance, observability)
from nuga.geometry import CanonicalCGaGeometricSpace, PGaGeometricSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.symmetry.groups import FiniteMatrixGroup, cyclic_shift_matrix

from .test_reference_values import check, load


def spread(p):
    return np.sort(np.linalg.eigvalsh(p.matrix))


def projector(blade):
    q = np.linalg.qr(blade.basis_matrix)[0]
    return q @ q.T


def test_linear_filter():
    inputs, outputs = load("filter-linear")
    f, h, g, z, c = (inputs[k] for k in "fhgzc")
    r, q, results = Covariance.from_deviations(0.1, 0.3), Covariance(g), {}
    for name, start in (("known", 2.0), ("unknown", Covariance.unknown_in(3))):
        k = LinearKalmanFilter(np.zeros(3), start)
        for row in z:
            k.update(row, h, r)
            k.predict(f, q, c[0])
        first = k.smooth()[0]
        results |= {f"{name}_mean": k.mean, f"{name}_covariance": k.covariance.matrix, f"{name}_likelihood": k.log_likelihood,
                    f"{name}_first": first.mean, f"{name}_first_covariance": first.covariance.matrix}
    steady = FilterStep(f, q, h, r).steady_state()
    results |= {"steady": steady.prediction.matrix, "gain": steady.gain, "angles": observability(f, h[:1]).angles,
                "distance": covariance_distance(steady.prediction, steady.estimate)}

    shift = cyclic_shift_matrix(3)
    small = SymmetricKalmanFilter(FiniteMatrixGroup("ring", [np.kron(shift, np.eye(2))]), np.zeros(6), 1.0)
    for k in range(2):
        small.update(z[k, 0] + np.arange(3) * z[k, 1], np.kron(np.eye(3), h[:1, :2]) + np.kron(shift, h[1:, :2]), 0.1)
        small.predict(np.kron(np.eye(3), f[:2, :2]) + np.kron(shift, 0.1 * g[:2]), 0.2)
    results |= {"ring_mean": small.mean, "ring_covariance": small.covariance.matrix, "ring_likelihood": small.log_likelihood}
    check(outputs, results)


def test_motor_filter():
    inputs, outputs = load("filter-motor")
    s, start, results = MotorStates(PGaGeometricSpace.create(3)), inputs["start"][0], {}
    prior = Gaussian(s, s.exp(start), Covariance(inputs["root"] + 0.3 * np.eye(6)))
    for name, mode in (("iterated", "iterated"), ("single", "single step"), ("invariant", "invariant"), ("unscented", "unscented")):
        f = MotorFilter(prior, mode)
        f.predict_motion(Gaussian(s, s.exp(0.5 * start), 1e-3))
        result = f.update(f.measurements.points(inputs["points"], inputs["seen"], 0.01))
        r, t, _ = s.decode(f.mean)
        results |= {f"{name}_rotation": r, f"{name}_translation": t, f"{name}_covariance": f.covariance.matrix,
                    f"{name}_likelihood": result.log_likelihood}
    check(outputs, results)


def test_inertial_filter():
    inputs, outputs = load("filter-inertial")
    s, seen = ExtendedPoseStates(2), inputs["seen"]
    r, v = s.decode(s.exp(inputs["change"][0]))
    f = InertialFilter.create(r, v[:, 0], v[:, 1], s.covariance_of(0.1, 0.2, 0.3), biases=np.full(6, 0.01), bias_covariance=1e-3)
    for w, a, z in zip(inputs["w"], inputs["a"], seen):
        f.predict_inertial(w, a, 0.1, 1e-3)
        f.update(f.measurements.position(0.1 * z, 0.01))
    f.update(f.measurements.directions(np.eye(3), np.eye(3), 0.1))
    f.add_landmark(seen[0], 0.01)
    check(outputs, {"rotation": f.rotation, "velocity": f.velocity, "position": f.position, "biases": f.biases,
                    "landmark": f.landmarks[0], "covariance": f.covariance.matrix, "likelihood": f.log_likelihood})


def test_tracking_filters():
    inputs, outputs = load("filter-tracking")
    space = EuclideanQuadraticSpace.euclidean(4)
    s = SubspaceMotionStates(space, 2)
    x = s.check((space.subspace(inputs["basis"], 1.0), space.bivector_from_coefficients_matrix(inputs["turn"])))
    f = SubspaceMotionFilter(Gaussian(s, x, Covariance.from_deviations(np.repeat([0.3, 0.1], 4))))
    f.predict_motion(1.0, 0.01)
    result = f.update(f.measurements.subspace(space.subspace(inputs["measured"]), 0.01))

    c, m = RoundStates(CanonicalCGaGeometricSpace.create(3), 2), MotorStates(PGaGeometricSpace.create(3))
    start = Round(np.full(3, 0.8), c.space.subspace(np.eye(3)[:, :2]), 2.2)
    g = RoundFilter(Gaussian(c, start, c.covariance_of(0.3, 0.2, 0.1)))
    update = g.update(g.measurements.points(inputs["points"], 0.01))
    g.predict_motion(Gaussian(m, m.exp(np.array([0.3, 0.0, 0.1, 0.0, 0.2, 0.1])), 0.01))
    check(outputs, {
        "subspace": projector(f.mean[0]), "velocity": f.mean[1].coefficients_matrix, "spread": spread(f.covariance),
        "likelihood": result.log_likelihood, "center": g.mean.center, "radius": g.mean.radius,
        "plane": projector(g.mean.direction), "round_spread": spread(g.covariance), "round_likelihood": update.log_likelihood})
