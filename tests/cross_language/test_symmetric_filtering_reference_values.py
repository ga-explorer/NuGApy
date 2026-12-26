"""The shared values of the filters with a symmetry, of passivity and of stability margins."""

import numpy as np

from nuga.filtering import (Covariance, FilterStep, Gaussian, KalmanFilter, MotorStates, PolyphaseTracker, PoseSymmetry,
                            RotatingFrameFilter, StateMeasurement, SteadyResponse, UncertainEllipse, averaged_filter_report,
                            circularity_coefficients, estimate_symmetric_covariance, frame_rotation, mirror_parts,
                            state_space_spectrum, symmetric_steady_state, symmetry_shares, symmetry_test, wiener_filter)
from nuga.geometry import PGaGeometricSpace
from nuga.symmetry import ModeDecomposition, StabilityMargin, StateSpaceModel
from nuga.symmetry.groups import FiniteMatrixGroup, cyclic_channel_shift, cyclic_shift_matrix

from .test_reference_values import check, load


def test_symmetric_system():
    inputs, outputs = load("symmetric-system")
    q, samples = Covariance(inputs["q"]), inputs["samples"]
    turn, shift = np.kron(cyclic_shift_matrix(3), np.eye(2)), cyclic_shift_matrix(3)
    group = FiniteMatrixGroup("ring", [turn])
    both = np.zeros((9, 9))
    both[6:, :6] = inputs["h"]
    joint = FiniteMatrixGroup("both", [np.block([[turn, np.zeros((6, 3))], [np.zeros((3, 6)), shift]])])
    f, h = group.average(inputs["a"]), joint.average(both)[6:, :6]
    modes = ModeDecomposition(group)
    steady = symmetric_steady_state(modes, f, group.average(q.matrix), h, 0.5)
    report = averaged_filter_report(group, cyclic_channel_shift(3), f, q, h, 0.5)
    check(outputs, {
        "prediction": steady.prediction.matrix, "estimate": steady.estimate.matrix, "gain": steady.gain,
        "loops": [np.max(np.abs(np.linalg.eigvals(b))) for b in modes.blocks(steady.closed_loop)],
        "shares": symmetry_shares(q, [group]), "circularity": circularity_coefficients(q),
        "sample_covariance": estimate_symmetric_covariance(samples, group).matrix,
        "statistic": symmetry_test(samples, modes).statistic, "total_variance": report.total_variance, "loss": report.loss})


def test_polyphase_tracker():
    inputs, outputs = load("polyphase-tracker")
    results = {}
    for name, options in (("known", {}), ("unknown", {"frequency_deviation": 1.0, "frequency_noise": 0.1})):
        tracker = PolyphaseTracker(1000, 50, noise=1e-3, amplitude_noise=0.5, **options)
        last = tracker.track(inputs["x"])[-1]
        smooth = tracker.smooth()[3]
        results |= {f"{name}_phasors": last.phasors, f"{name}_covariance": last.covariance.matrix,
                    f"{name}_likelihood": tracker.log_likelihood, f"{name}_frequency": last.frequencies, f"{name}_smooth": smooth.mean}
    check(outputs, results)


def test_frames_and_spectra():
    inputs, outputs = load("frames-and-spectra")
    f, q, turn = inputs["f"], Covariance(inputs["q"]), frame_rotation(0.3)
    k = RotatingFrameFilter([0, 0], 1.0, f, q, np.eye(2), 0.1, turn, turn)
    for z in inputs["z"]:
        k.predict([0.1, 0])
        k.update(z)
    linear, mirror = mirror_parts(k.frame_estimate.covariance)
    response = SteadyResponse(FilterStep(f, q, np.eye(2), 0.1))
    wiener = wiener_filter(state_space_spectrum(f, q, 8), np.array([0.1 * np.eye(2)] * 8))
    e = UncertainEllipse(inputs["c"][:, 0] + 1j * inputs["c"][:, 1], Covariance(inputs["root"]))
    check(outputs, {
        "mean": k.estimate.mean, "covariance": k.estimate.covariance.matrix, "likelihood": k.log_likelihood, "first": k.smooth()[1].mean,
        "linear": linear, "mirror": mirror, "filter": response.filter(0.7)[0], "prediction": response.prediction(0.7)[0],
        "smoother": response.smoother(0.7)[0], "wiener": wiener.operator.to_matrix(), "wiener_error": wiener.error_covariance,
        "axes": [e.semi_major, e.semi_minor, e.phase], "axes_covariance": e.axes_covariance.matrix, "normal": e.normal,
        "normal_covariance": e.normal_covariance.matrix,
        "angles": [e.phase_deviation, e.direction_deviation, *e.tilt_deviations]})


def test_passivity():
    inputs, outputs = load("passivity")
    a, b, c, d = (inputs[k] for k in "abcd")
    results = {}
    for name, m, is_discrete in (("continuous", a - 6 * np.eye(4), False), ("discrete", 0.2 * a, True)):
        model, margin = StateSpaceModel(m, b, c, d + 8 * np.eye(2), is_discrete), StabilityMargin(m, None, is_discrete)
        results |= {f"{name}_passivity": model.passivity().margin, f"{name}_storage": model.storage(),
                    f"{name}_margin": [margin.margin, margin.eigenvalue_margin]}
    check(outputs, results)


def test_pose_symmetry():
    inputs, outputs = load("pose-symmetry")
    center, root = inputs["center"][0], Covariance(inputs["root"])
    symmetry = PoseSymmetry(MotorStates(PGaGeometricSpace.create(3)), center + np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]))
    start = Gaussian.vector(center, Covariance(inputs["root"][:3, :3]))

    def turn(x):
        return np.array([np.sin(x[0]) * x[1], x[2] ** 3])

    part, f = start.best_linear_part(turn, order=6), KalmanFilter(start, "quadrature")
    f.update(StateMeasurement.vector(turn, [0.5, 0.2], 0.1))
    check(outputs, {
        "order": len(symmetry.rotations), "average": symmetry.average(root).matrix, "defect": symmetry.defect(root), "mean": part.mean,
        "gain": part.gain, "distortion": part.distortion.matrix, "updated": f.mean, "updated_covariance": f.covariance.matrix,
        "likelihood": f.log_likelihood})
