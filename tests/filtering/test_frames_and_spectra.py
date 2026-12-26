"""Rotating-frame filters, filters as functions of the frequency, and uncertain ellipses."""

import numpy as np
import pytest

from nuga.filtering import (Covariance, FilterStep, LinearKalmanFilter, PolyphaseTracker, RotatingFrameFilter, SteadyResponse,
                            UncertainEllipse, complex_structure, frame_rotation, mirror_parts, state_space_spectrum, wiener_filter)
from nuga.symmetry import ModeDecomposition, RotatingFrameOperator
from nuga.symmetry.groups import cyclic_channel_shift
from nuga.symmetry.transforms import dft_matrix

ANGLE = 2.0 * np.pi / 40.0


def _machine(**options):
    """A salient machine: the d and q axes have different time constants and noises."""
    f, q, r = np.diag([0.97, 0.90]), np.diag([0.02, 0.0005]), 0.05 * np.eye(2)
    turn = frame_rotation(ANGLE)
    return RotatingFrameFilter(np.zeros(2), 1.0, f, q, np.eye(2), r, turn, turn, **options), f, q, r


@pytest.mark.parametrize("has_gap", [False, True])
def test_filter_in_the_frame_and_outside(has_gap):
    rng = np.random.default_rng(1)
    inside, f, q, r = _machine()
    outside = LinearKalmanFilter(np.zeros(2), 1.0)
    for k in range(1, 151):
        now, before = frame_rotation(ANGLE * k), frame_rotation(ANGLE * (k - 1))
        inside.predict([0.1, 0.0])
        outside.predict(now @ f @ before.T, now @ q @ now.T, now @ [0.1, 0.0])
        z = rng.normal(size=2)
        if has_gap and k in (20, 21, 50):
            z[k % 2] = np.nan
        a, b = inside.update(z), outside.update(z, np.eye(2), r)
        np.testing.assert_allclose(a.log_likelihood, b.log_likelihood, rtol=1e-10)
    np.testing.assert_allclose(inside.estimate.mean, outside.mean, atol=1e-13)
    np.testing.assert_allclose(inside.estimate.covariance.matrix, outside.covariance.matrix, atol=1e-14)
    np.testing.assert_allclose(inside.frame, frame_rotation(150 * ANGLE), atol=1e-13)
    for a, b in zip(inside.smooth(), outside.smooth()):
        np.testing.assert_allclose(a.mean, b.mean, atol=1e-12)
        np.testing.assert_allclose(a.covariance.matrix, b.covariance.matrix, atol=1e-13)


def test_steady_gain_and_mirror_parts():
    rng = np.random.default_rng(2)
    exact, *_ = _machine()
    steady, *_ = _machine(uses_steady_gain=True)
    for _ in range(400):
        z = rng.normal(size=2)
        for f in (exact, steady):
            f.predict()
            f.update(z)
    np.testing.assert_allclose(steady.estimate.mean, exact.estimate.mean, atol=1e-10)
    np.testing.assert_allclose(steady.estimate.covariance.matrix, exact.estimate.covariance.matrix, atol=1e-12)
    # Outside, the mean over one turn is the complex-linear part.
    p = steady.steady_state().prediction.matrix
    linear, mirror = mirror_parts(p)
    turns = [frame_rotation(ANGLE * k) for k in range(40)]
    np.testing.assert_allclose(np.mean([t @ p @ t.T for t in turns], axis=0), linear, atol=1e-15)
    for t, twice in zip(turns, (frame_rotation(2.0 * ANGLE * k) for k in range(40))):
        np.testing.assert_allclose(t @ mirror @ t.T, twice @ mirror, atol=1e-15)
    assert np.linalg.norm(mirror) > 0.1 * np.linalg.norm(p)
    np.testing.assert_allclose(complex_structure(3) @ complex_structure(3), -np.eye(6))
    with pytest.raises(ValueError):
        RotatingFrameFilter(np.zeros(2), 1.0, np.eye(2), 1.0, np.eye(2), 1.0, 2.0 * np.eye(2), np.eye(2))


def test_steady_filter_is_a_rotating_frame_operator():
    """On a long periodic signal, the steady filter is the operator of Theorem 5 with the multipliers of its response."""
    period, base = 400, 10
    f, *_ = _machine(uses_steady_gain=True)
    t = SteadyResponse(f.step).filter(2.0 * np.pi * np.arange(period) / period)
    a, b = 0.5 * (t[:, 0, 0] + t[:, 1, 1] + 1j * (t[:, 1, 0] - t[:, 0, 1])), 0.5 * (t[:, 0, 0] - t[:, 1, 1] + 1j * (t[:, 1, 0] + t[:, 0, 1]))
    operator = RotatingFrameOperator.from_multipliers(base, a, b)
    z = np.random.default_rng(3).normal(size=(period, 2)) @ [1.0, 1j]
    expected, result = operator.apply(z), []
    f.update([z[0].real, z[0].imag])
    for k in range(1, 2 * period + 1):
        f.predict()
        f.update([z[k % period].real, z[k % period].imag])
        result.append(f.estimate.mean @ [1.0, 1j])
    np.testing.assert_allclose(result[period - 1:-1], expected, atol=1e-10)


def _balanced_system(rng):
    g = cyclic_channel_shift(3)
    f = g.average(rng.normal(size=(3, 3)))
    return g, 0.8 * f / np.max(np.abs(np.linalg.eigvals(f))), g.average(np.diag(rng.uniform(0.2, 1.0, 3)) + 0.05), 0.4 * np.eye(3)


def test_wiener_filter():
    rng = np.random.default_rng(4)
    g, f, q, r = _balanced_system(rng)
    period = 24
    s = state_space_spectrum(f, q, period)
    result = wiener_filter(s, np.broadcast_to(r, s.shape))
    # The direct solution for the periodic signal with x(t) = F x(t − 1) + w(t).
    inverse = np.linalg.inv(np.eye(3 * period) - np.kron(np.roll(np.eye(period), 1, 0), f))
    p = inverse @ np.kron(np.eye(period), q) @ inverse.T
    w = p @ np.linalg.inv(p + np.kron(np.eye(period), r))
    np.testing.assert_allclose(result.operator.to_matrix(), w, atol=1e-13)
    np.testing.assert_allclose(result.error_covariance, (p - w @ p)[:3, :3], atol=1e-13)
    surface = result.operator.transfer_surface()
    assert np.max(np.abs(surface.imag)) < 1e-13 and 0.0 < np.min(surface.real) and np.max(surface.real) < 1.0
    with pytest.raises(ValueError):
        wiener_filter(1j * s, s)
    # Without noise, the filter is the projection onto the frequencies of the signal.
    s[3:-2] = 0.0
    h = wiener_filter(s, 0.0 * s).operator.transfer_matrices()
    np.testing.assert_allclose(h[[0, 2, 3, 12, -2]], np.array([1, 1, 0, 0, 1])[:, None, None] * np.eye(3), atol=1e-12)


def test_responses_of_steady_filters():
    rng = np.random.default_rng(5)
    g, f, q, r = _balanced_system(rng)
    step = FilterStep(f, q, np.eye(3), r)
    response, period = SteadyResponse(step), 32
    angles = 2.0 * np.pi * np.arange(period) / period
    # The smoother is the Wiener filter.
    s = state_space_spectrum(f, q, period)
    np.testing.assert_allclose(response.smoother(angles), s @ np.linalg.inv(s + r), atol=1e-12)
    # The filter after a long time: the response to an oscillation.
    x = rng.normal(size=3) + 1j * rng.normal(size=3)
    z = np.real(np.exp(1j * angles[5] * np.arange(200))[:, None] * x)
    k = LinearKalmanFilter(np.zeros(3), 1.0)
    for i, v in enumerate(z):
        if i:
            k.predict(f, q)
        predicted = k.mean
        k.update(v, np.eye(3), r)
    last = np.exp(1j * angles[5] * 199)
    np.testing.assert_allclose(k.mean, np.real(last * response.filter(angles[5])[0] @ x), atol=1e-10)
    np.testing.assert_allclose(predicted, np.real(last * response.prediction(angles[5])[0] @ x), atol=1e-10)
    # The blocks are the gains of the sequences.
    modes, t = ModeDecomposition(g), response.filter(angles)
    zero, pair = response.mode_blocks(t, modes)
    surface = np.array([np.diag(dft_matrix(3) @ a @ dft_matrix(3).conj().T) for a in t])
    np.testing.assert_allclose(zero[:, 0, 0], surface[:, 0], atol=1e-13)
    kept = min(np.max(np.abs(pair[:, 0, 0] - surface[:, i])) for i in (1, 2))
    assert kept < 1e-13


def test_smoother_response_of_a_random_walk():
    """A pole on the unit circle, where the spectrum of the signal does not exist: q / (q + r |1 − e^{-iω}|²)."""
    q, r, w = 0.3, 2.0, np.array([0.0, 0.1, 2.0])
    h = SteadyResponse(FilterStep([[1.0]], q, [[1.0]], r)).smoother(w)[:, 0, 0]
    np.testing.assert_allclose(h, q / (q + r * np.abs(1.0 - np.exp(-1j * w)) ** 2), atol=1e-13)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_ellipse_errors_against_samples(n):
    rng = np.random.default_rng(6)
    a = 0.01 * rng.normal(size=(2 * n, 2 * n))
    z = rng.normal(size=n) + 1j * rng.normal(size=n)
    e = UncertainEllipse(z, Covariance(a))
    theta = np.linspace(0.0, 2.0 * np.pi, 7)
    np.testing.assert_allclose(np.real(z * np.exp(1j * theta)[:, None]), e.semi_major * np.cos(theta + e.phase)[:, None] * e.major_axis
                               + e.semi_minor * np.sin(theta + e.phase)[:, None] * e.minor_axis, atol=1e-13)
    draws = rng.normal(size=(4000, 2 * n)) @ a.T
    others = [UncertainEllipse(z + d[:n] + 1j * d[n:], Covariance.zero(2 * n)) for d in draws]
    angle = [np.arcsin(np.clip(o.major_axis @ e.minor_axis, -1, 1)) for o in others]
    phases = [(o.phase - e.phase + np.pi / 2) % np.pi - np.pi / 2 for o in others]
    np.testing.assert_allclose(np.cov([[o.semi_major, o.semi_minor] for o in others], rowvar=False), e.axes_covariance.matrix,
                               atol=0.08 * np.trace(e.axes_covariance.matrix))
    np.testing.assert_allclose([np.std(angle), np.std(phases)], [e.direction_deviation, e.phase_deviation], rtol=0.06)
    if n == 3:
        np.testing.assert_allclose(np.cov([o.normal for o in others], rowvar=False), e.normal_covariance.matrix,
                                   atol=0.08 * np.trace(e.normal_covariance.matrix))
        tilt = [o.major_axis @ e.normal * np.sign(o.major_axis @ e.major_axis) for o in others]
        np.testing.assert_allclose(np.std(tilt), e.tilt_deviations[0], rtol=0.06)


def test_circles_and_lines():
    circle = UncertainEllipse([1.0, -1j, 0.0], 1e-4)
    assert not circle.has_axes and circle.has_plane
    assert np.isinf(circle.phase_deviation) and np.isinf(circle.direction_deviation)
    # Re((1, −i) e^{iθ}) = (cos θ, sin θ) turns counterclockwise around the third axis.
    np.testing.assert_allclose(circle.normal, [0.0, 0.0, 1.0], atol=1e-15)
    line = UncertainEllipse([1.0, 0.001j, 0.0], 1e-4)
    assert line.has_axes and not line.has_plane and np.isinf(line.tilt_deviations[1])
    np.testing.assert_allclose(line.tilt_deviations[0], 0.01, rtol=1e-4)
    with pytest.raises(ValueError):
        line.normal_covariance
    flat = UncertainEllipse([1.0, -0.02j], 1e-4)
    assert flat.sense == 1 and UncertainEllipse([1.0, 0.02j], 1e-4).sense == -1
    np.testing.assert_allclose(flat.sense_probability, 0.97725, atol=1e-5)
    exact = UncertainEllipse([1.0, 0.0], None)
    assert exact.semi_minor == 0.0 and exact.has_axes and not exact.has_plane and exact.sense_probability == 0.5
    with pytest.raises(ValueError):
        UncertainEllipse([0.0, 0.0], 1.0)


def test_ellipse_of_a_tracked_signal():
    t = PolyphaseTracker(1000.0, 50.0, noise=1e-4, amplitude_noise=0.0)
    k = np.arange(100)
    x = [0.5, 1.0, 1.0] * np.cos(2.0 * np.pi * 0.05 * k[:, None] + np.array([0.0, -2.0, 2.0]) * np.pi / 3.0)
    t.track(x + 0.01 * np.random.default_rng(7).normal(size=x.shape))
    e = UncertainEllipse(*t.estimate.phase_phasors())
    exact = UncertainEllipse([0.5, np.exp(-2j * np.pi / 3), np.exp(2j * np.pi / 3)], None)
    assert np.all(np.abs(np.array([e.semi_major, e.semi_minor]) - [exact.semi_major, exact.semi_minor]) < 4.0 * e.semi_axis_deviations)
    assert np.linalg.norm(e.normal - exact.normal) < 5.0 * np.linalg.norm(e.normal_covariance.root)
