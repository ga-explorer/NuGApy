"""The tracker of sequences, harmonics and frequencies."""

import numpy as np
import pytest

import nuga.filtering.polyphase as polyphase
from nuga.filtering import (LinearKalmanFilter, PolyphaseTracker, SymmetricKalmanFilter, check_consistency)
from nuga.symmetry import analytic_signal
from nuga.symmetry.transforms import dft_matrix

LAGS = np.array([0.0, -2.0, 2.0]) * np.pi / 3.0


def _simulate(tracker, rng, count, phasors, frequencies=None):
    """A signal that follows the model of the tracker, with the true phasors and frequencies."""
    dt, c = 1.0 / tracker.sampling_rate, tracker.components
    z = np.array(phasors, dtype=complex)
    f = np.array(tracker._nominal if frequencies is None else frequencies, dtype=float)
    steps = tracker._step_noise.deviations
    turns = np.exp(2j * np.pi * np.outer(np.arange(tracker.phases), [x.sequence for x in c]) / tracker.phases)
    samples, truth = [], []
    for k in range(count):
        if k:
            z = z * np.exp(2j * np.pi * dt * np.array([x.harmonic * f[x.tone] for x in c]))
            noise = steps * rng.normal(size=steps.size)
            if tracker._unknown:
                f = f + noise[:len(f)]
            z = z + noise[-2 * len(c)::2] + 1j * noise[-2 * len(c) + 1::2]
        samples.append((turns @ z).real + tracker._noise.root @ rng.normal(size=tracker.phases))
        truth.append(np.concatenate([f if tracker._unknown else [], np.column_stack([z.real, z.imag]).ravel()]))
    return np.array(samples), np.array(truth)


@pytest.mark.parametrize("is_known", [True, False])
def test_errors_agree_with_the_covariance(is_known):
    rng, squares, smooth = np.random.default_rng(1), [], []
    for _ in range(60 if is_known else 30):
        deviation = None if is_known else 0.3
        f = 50.0 if is_known else 50.0 + 0.3 * rng.normal()
        t = PolyphaseTracker(1000.0, 50.0, [(2, 1), (1, 1), (0, 3)], noise=1e-4, amplitude_noise=[1e-2, 1e-2, 1e-3],
                             frequency_deviation=deviation, frequency_noise=1e-2)
        x, truth = _simulate(t, rng, 60, [1.0, 0.2j, 0.1], [f])
        last = t.track(x)[-1]
        squares.append(last.covariance.normalized_square(last.mean - truth[-1]))
        middle = t.smooth()[25]
        smooth.append(middle.covariance.normalized_square(middle.mean - truth[25]))
    dimension = 6 if is_known else 7
    assert check_consistency(squares, dimension, 0.9999).is_consistent
    assert check_consistency(smooth, dimension, 0.9999).is_consistent


def test_voltage_sag():
    """Example 20.1 with noise: phase a falls to 0.4 from 0.1 s to 0.2 s. The tracker is more accurate than an analytic signal."""
    rng, fs = np.random.default_rng(2), 2000.0
    time = np.arange(800) / fs
    sag = (time >= 0.1) & (time < 0.2)
    amplitudes = np.where(sag[:, None], [0.4, 1.0, 1.0], 1.0)
    x = amplitudes * np.cos(2.0 * np.pi * 50.0 * time[:, None] + LAGS) + 0.05 * rng.normal(size=(800, 3))
    expected = np.where(sag[:, None], [0.2, 0.2, 0.8], [0.0, 0.0, 1.0])
    t = PolyphaseTracker(fs, 50.0, noise=0.05 ** 2, amplitude_noise=1.0)
    filtered, smoothed = (np.array([e.amplitudes for e in path]) for path in (t.track(x), t.smooth()))
    classic = np.abs(analytic_signal(x) @ dft_matrix(3).conj()) / np.sqrt(3.0)
    error = [np.sqrt(np.mean((a - expected)[100:700] ** 2)) for a in (classic, filtered, smoothed)]
    assert error[2] < error[1] < 0.8 * error[0]
    # Steady before the sag: the phasors do not turn in the synchronous frame.
    np.testing.assert_allclose(t.smooth()[100].synchronous_phasors, [0.0, 0.0, 1.0], atol=0.03)


def test_frequency_of_an_unbalanced_supply():
    rng, fs = np.random.default_rng(3), 2000.0
    time = np.arange(1000) / fs
    x = [0.5, 1.0, 1.0] * np.cos(2.0 * np.pi * 50.5 * time[:, None] + LAGS) + 0.02 * rng.normal(size=(1000, 3))
    t = PolyphaseTracker(fs, 50.0, noise=4e-4, amplitude_noise=0.0, frequency_deviation=1.0)
    e = t.track(x)[-1]
    assert abs(e.frequencies[0] - 50.5) < 4.0 * e.frequency_deviations[0] < 0.02
    np.testing.assert_allclose(e.amplitudes, [1.0 / 6.0, 1.0 / 6.0, 5.0 / 6.0], atol=0.01)
    # For a constant signal, the smoothed state at the start turned to the end is the last estimate.
    first = t.smooth()[0]
    np.testing.assert_allclose(first.frequencies, e.frequencies, atol=1e-4)
    np.testing.assert_allclose(first.amplitudes, e.amplitudes, atol=1e-3)


def test_two_tones_that_a_fourier_transform_does_not_separate():
    """50 Hz and 52 Hz in 0.2 s: the resolution of a transform is 5 Hz."""
    rng, fs = np.random.default_rng(4), 5000.0
    time = np.arange(1000) / fs
    x = np.cos(2.0 * np.pi * 50.0 * time[:, None] + LAGS) + 0.3 * np.cos(2.0 * np.pi * 52.0 * time[:, None] + LAGS + 1.0)
    x += 0.02 * rng.normal(size=x.shape)
    known = PolyphaseTracker(fs, [50.0, 52.0], [(2, 1, 0), (2, 1, 1)], noise=4e-4, amplitude_noise=0.0)
    e = known.track(x)[-1]
    assert np.all(np.abs(e.amplitudes - [1.0, 0.3]) < 4.0 * e.amplitude_deviations)
    assert np.all(e.amplitude_deviations < 0.01)
    unknown = PolyphaseTracker(fs, [50.0, 52.3], [(2, 1, 0), (2, 1, 1)], noise=4e-4, amplitude_noise=0.0, frequency_deviation=0.5)
    unknown.track(x)
    e = unknown.smooth()[-1]
    assert np.all(np.abs(e.frequencies - [50.0, 52.0]) < 4.0 * e.frequency_deviations)
    assert np.all(e.frequency_deviations < 0.3)


def test_filters_for_modes_and_missing_values(monkeypatch):
    rng = np.random.default_rng(5)
    components = [(k, h) for h in (1, 3, 5, 7) for k in range(3)]
    options = dict(noise=0.01 * np.array([[2.0, 0.5, 0.5], [0.5, 2.0, 0.5], [0.5, 0.5, 2.0]]), amplitude_noise=300.0)
    x = rng.normal(size=(230, 3))
    x[60, 1] = np.nan
    full = PolyphaseTracker(2000.0, 50.0, components, **options)
    monkeypatch.setattr(polyphase, "_MODE_DIMENSION", 0)
    small = PolyphaseTracker(2000.0, 50.0, components, **options)
    uneven = PolyphaseTracker(2000.0, 50.0, components, noise=[0.01, 0.02, 0.01], amplitude_noise=1.0)
    assert isinstance(full._filter, LinearKalmanFilter) and isinstance(uneven._filter, LinearKalmanFilter)
    kinds = []
    for k, z in enumerate(x):
        gate = 0.999 if k == 30 else None
        a, b = (t.update(z + (50.0 if k == 30 else 0.0), gate=gate) for t in (full, small))
        assert a.is_accepted == b.is_accepted == (k != 30)
        kinds.append(isinstance(small._filter, SymmetricKalmanFilter))
    # The full filter takes over at the missing value, until its influence is gone.
    assert kinds[59] and not kinds[60] and kinds[-1]
    np.testing.assert_allclose(small.estimate.mean, full.estimate.mean, atol=1e-8)
    np.testing.assert_allclose(small.log_likelihood, full.log_likelihood, rtol=1e-9)
    for a, b in zip(small.smooth()[::20], full.smooth()[::20]):
        np.testing.assert_allclose(a.mean, b.mean, atol=1e-9)


def test_estimates_of_the_phases():
    t = PolyphaseTracker(1000.0, 50.0, [(2, 1), (1, 1), (2, 5)], noise=1e-6, amplitude_noise=0.0, start=([1.0, 0.5j, 0.1], 1.0))
    e = t.estimate
    turn = np.exp(2j * np.pi * np.arange(3) / 3.0)
    z, p = e.phase_phasors()
    np.testing.assert_allclose(z, turn ** 2 + 0.5j * turn, atol=1e-15)
    np.testing.assert_allclose(e.phase_phasors(5)[0], 0.1 * turn ** 2, atol=1e-15)
    np.testing.assert_allclose(e.signal, (z + 0.1 * turn ** 2).real, atol=1e-15)
    np.testing.assert_allclose(np.diag(p.matrix), 2.0, rtol=1e-14)
    np.testing.assert_allclose(e.amplitude_deviations, 1.0, rtol=1e-14)
    for wrong in ([(1, 1), (4, 1)], [(1, 1, 1)]):
        with pytest.raises(ValueError):
            PolyphaseTracker(1000.0, 50.0, wrong, noise=1.0, amplitude_noise=1.0)
    with pytest.raises(ValueError):
        t.update([1.0, 2.0])
