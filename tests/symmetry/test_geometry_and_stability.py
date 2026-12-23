"""Polarization, time–frequency analysis, steered convolutions, passivity and stability (Theorems 6, 10, 14–21)."""

import math

import numpy as np
import pytest
from numpy.linalg import norm

from nuga.symmetry import groups as g
from nuga.symmetry import operators as op
from nuga.symmetry import passivity as pa
from nuga.symmetry import polarization as po
from nuga.symmetry import steered as st
from nuga.symmetry import time_frequency as tf
from nuga.symmetry.transforms import ClarkeTransform, SequenceTransform, idft

RNG = np.random.default_rng


def cvec(rng, *shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def rel(a, b):
    return norm(a - b) / norm(b)


# ---------------------------------------------------------------- polarization

@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_polarization_split(n):
    rng = RNG(60 + n)
    for _ in range(50):
        z = cvec(rng, n)
        pol = po.polarization(z)
        assert norm(pol.reconstruct() - z) < 1e-13 and pol.energy == pytest.approx(norm(z) ** 2)
        assert pol.out_of_plane_residual < 1e-13 and not pol.is_linear
        assert po.radius_spread(pol.plus.phasor) < 1e-13 and po.radius_spread(pol.minus.phasor) < 1e-13
        assert po.is_isotropic(pol.plus.phasor) and not po.is_isotropic(z)
        major, minor = np.linalg.svd(np.stack([z.real, z.imag]), compute_uv=False)
        assert pol.semi_major == pytest.approx(major) and pol.semi_minor == pytest.approx(minor)
        assert np.allclose(tf.semi_axes(z), (major, minor))
        for comp in (pol.plus, pol.minus):  # sense of rotation in the oriented plane (p, q)
            x0, x1 = comp.evaluate(0.0), comp.evaluate(0.01)
            turn = (x0 @ comp.p) * (x1 @ comp.q) - (x0 @ comp.q) * (x1 @ comp.p)
            assert np.sign(turn) == comp.sense and norm(x0) == pytest.approx(comp.radius)


def test_linear_zero_and_nearly_linear_polarization():
    z = np.array([1.0, -2.0, 0.5]) * np.exp(0.7j)
    pol = po.polarization(z)
    assert pol.is_linear and abs(pol.plus.coefficient) == pytest.approx(abs(pol.minus.coefficient))
    assert pol.semi_minor < 1e-12 and norm(pol.reconstruct() - z) < 1e-14
    zero = po.polarization(np.zeros(3))
    assert zero.is_linear and zero.energy == 0
    # a very flat ellipse keeps an orthonormal plane and an accurate reconstruction
    z = np.array([1.0, 2.0, 3.0]) * (1 + 1j) + 1e-9j * np.array([1.0, 0, 0])
    pol = po.polarization(z)
    assert abs(pol.plus.p @ pol.plus.q) < 1e-15 and norm(pol.reconstruct() - z) < 1e-14


def test_fortescue_is_polarization_in_the_clarke_plane():
    rng, seq = RNG(61), SequenceTransform(3)
    for _ in range(30):
        u = cvec(rng, 3)
        u -= u.mean()
        pol = po.polarization(u)
        a, b = pol.plus.phasor, pol.minus.phasor
        s1, s2 = seq.component(u, 1), seq.component(u, 2)
        assert min(norm(a - s1) + norm(b - s2), norm(a - s2) + norm(b - s1)) < 1e-12


@pytest.mark.parametrize("n", range(3, 13))
def test_isotropy_of_sequence_components(n):
    for k in range(n):
        isotropic = not op.is_self_conjugate_sequence(n, k)
        assert abs(po.sequence_self_product(n, k) - (0 if isotropic else 1)) < 1e-14
        s = SequenceTransform(n).balanced_set(k)
        assert po.is_isotropic(s) == isotropic
        assert (po.radius_spread(s) < 1e-14) if isotropic else np.max(np.abs(s.imag)) < 1e-14


@pytest.mark.parametrize("n, period", [(3, 24), (4, 24), (5, 9)])
@pytest.mark.parametrize("mode", po.PlaneMode)
def test_polarized_harmonic_spectrum(n, period, mode):
    x = RNG(90 + n).standard_normal((period, n))
    s = po.PolarizedHarmonicSpectrum.analyze(x, mode)
    assert s.energy == pytest.approx(np.sum(x * x)) and np.max(np.abs(s.reconstruct() - x)) < 1e-13
    for c in s.components:
        if c.is_circle:
            assert po.radius_spread(c.phasor) < 1e-13 and norm(c.circle.phasor - c.phasor) < 1e-14
        else:
            assert c.piece < 0 or op.is_self_conjugate_sequence(n, c.piece)


def test_fixed_planes_are_additive_and_adaptive_planes_are_not():
    rng = RNG(102)

    def error(x1, x2, mode):
        w = [np.array([c.phasor for c in po.PolarizedHarmonicSpectrum.analyze(x, mode).components])
             for x in (x1 + x2, x1, x2)]
        return norm(w[0] - w[1] - w[2]) / norm(w[0])

    pairs = [(rng.standard_normal((8, 3)), rng.standard_normal((8, 3))) for _ in range(50)]
    assert max(error(*p, po.PlaneMode.SYMMETRY_FIXED) for p in pairs) < 1e-13
    assert np.median([error(*p, po.PlaneMode.SIGNAL_ADAPTIVE) for p in pairs]) > 0.1


# ---------------------------------------------------------------- time–frequency

def test_channel_uniform_maps_commute_with_channel_maps():
    t = 1024
    x = RNG(11).standard_normal((t, 3))
    maps = [tf.ChannelUniformAnalysis.stft(np.hanning(128), 32, t, circular=False), tf.ChannelUniformAnalysis.analytic(t)]
    for w in maps:
        assert max(w.commutation_defect(p, x) for p in tf.sequence_projectors(3)) < 1e-11
        assert np.array_equal(w.apply(x[:, 1]), w.apply(x)[:, 1])
    with pytest.raises(ValueError):
        maps[0].apply(x[:-1])


def test_tight_frame_energy_splits_over_pieces_and_tiles():
    t, size, hop = 512, 64, 16
    window = tf.periodic_hann(size)
    lower, upper = tf.circular_stft_frame_bounds(window, hop, t)
    assert upper - lower < 1e-12
    x = RNG(12).standard_normal((t, 3))
    w = tf.ChannelUniformAnalysis.stft(window, hop, t).apply(x)
    tiles = np.sum(np.abs(w) ** 2, axis=1)
    assert tiles.sum() == pytest.approx(lower * np.sum(x * x))
    projectors = tf.sequence_projectors(3)
    assert np.max(np.abs(tf.piece_energies(w, projectors).sum(axis=0) - tiles)) < 1e-10
    for k in (1, 2):  # circles in every tile
        parts = w @ projectors[k].T
        assert np.max(np.abs(np.sum(parts * parts, axis=1))) < 1e-10


@pytest.mark.parametrize("carrier, satisfied", [(400, True), (150, False)])
def test_bedrosian_condition(carrier, satisfied):
    t, bandwidth, rng = 4096, 200, RNG(13)
    spectrum = np.zeros((t, 3), dtype=complex)
    spectrum[:bandwidth], spectrum[-bandwidth + 1:] = cvec(rng, bandwidth, 3), cvec(rng, bandwidth - 1, 3)
    envelope = idft(spectrum) * math.sqrt(t) / (8 * bandwidth) + [1, 0.5j, 0.2]
    truth = envelope * np.exp(2j * np.pi * carrier * np.arange(t) / t)[:, None]
    z = tf.analytic_signal(truth.real)
    err = np.max(np.abs(z - truth)) / np.max(np.abs(truth))
    axes = np.max(np.abs(np.array(tf.semi_axes(z)) - np.array(tf.semi_axes(truth))))
    assert (err < 1e-10 and axes < 1e-9) if satisfied else (err > 1e-3 and axes > 1e-3)
    for s in range(0, t, 256):
        pol = tf.instantaneous_polarization(z, s)
        assert pol.semi_major == pytest.approx(tf.semi_axes(z[s])[0]) and pol.energy == pytest.approx(norm(z[s]) ** 2)


def test_instantaneous_symmetrical_components():
    t = 1024
    z = tf.analytic_signal(RNG(14).standard_normal((t, 3)))
    assert np.allclose(norm(tf.instantaneous_symmetrical_components(z), axis=1), norm(z, axis=1), rtol=1e-12)
    u = np.array([1.0, 0.8 * np.exp(-2.2j), 0.9 * np.exp(2.0j)])
    e = np.exp(2j * np.pi * 50 * np.arange(t) / t)[:, None]
    q = tf.instantaneous_symmetrical_components(tf.analytic_signal((u * e).real))
    assert np.max(np.abs(q - SequenceTransform(3).analyze(u) * e)) < 1e-11


def test_unresolved_tones_precess():
    t = 4096
    w = np.exp(2j * np.pi / 3 * np.array([0, -1, 1])) / math.sqrt(3)
    k = np.arange(t)[:, None]
    x = (w * np.exp(2j * np.pi * 400 * k / t) + 0.3 * w.conj() * np.exp(2j * np.pi * 420 * k / t)).real
    z = tf.analytic_signal(x)
    assert np.max(np.abs(tf.semi_axes(z)[1] - 0.7 / math.sqrt(2))) < 1e-10
    clarke = ClarkeTransform(3).matrix
    assert tf.major_axis_turns(z, clarke[1], clarke[2]) == pytest.approx(-10.0, abs=1e-6)


# ---------------------------------------------------------------- steered convolutions

def along_e1(h):
    out = np.zeros_like(h)
    out[:, 0] = h[:, 0]
    return out


def test_structure_of_the_rotor_convolution():
    rng, shape = RNG(3), (32, 3)
    h, x1, x2 = (rng.standard_normal(shape) for _ in range(3))
    f = st.SteeredConvolution(h)
    y1 = f.apply(x1)
    direct = sum(np.roll(norm(x1[s]) * h @ st.minimal_rotor(x1[s] / norm(x1[s])).T, s, axis=0) for s in range(32))
    assert rel(y1, direct) < 1e-13
    assert rel(f.linear_part(x1) + f.nonlinear_part(x1), y1) < 1e-13
    assert rel(f.apply(2.5 * x1), 2.5 * y1) < 1e-13 and rel(f.apply(-x1), -y1) > 0.1
    assert rel(f.apply(np.roll(x1, 5, axis=0)), np.roll(y1, 5, axis=0)) < 1e-13
    assert rel(y1 + f.apply(x2), f.apply(x1 + x2)) > 0.1
    along = f.with_kernel(along_e1(h))
    assert rel(along.apply(x1) + along.apply(x2), along.apply(x1 + x2)) < 1e-13
    c, s = math.cos(0.9), math.sin(0.9)
    r = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])  # fixes e₁
    assert rel(f.apply(x1 @ r.T), y1 @ r.T) > 0.1
    assert rel(along.apply(x1 @ r.T), along.apply(x1) @ r.T) < 1e-13
    assert rel(f.apply(x1 @ r.T), f.with_kernel(h @ r).apply(x1) @ r.T) < 1e-13
    u = x1[0] / norm(x1[0])
    assert norm(st.minimal_rotor(r @ u) - r @ st.minimal_rotor(u) @ r.T) < 1e-14


def test_rotor_convolution_agrees_with_nuga_signals():
    """The periodic rotor convolution is the VV convolution of nuga.signals wrapped to the period."""
    from nuga.signals import vv_convolve

    rng = RNG(4)
    x, h = rng.standard_normal((12, 3)), rng.standard_normal((12, 3))
    full = vv_convolve(np.vstack([x, np.zeros((12, 3))]), h).y
    wrapped = full[:12] + full[12:]
    assert rel(st.SteeredConvolution(h).apply(x), wrapped) < 1e-12


def test_minimal_rotor_edge_cases():
    e = np.eye(4)[0]
    assert np.array_equal(st.minimal_rotor(e), np.eye(4))
    for u in (-e, np.array([0.6, 0, 0.8, 0]), np.array([-1 + 5e-19, 1e-9, 0, 0])):
        r = st.minimal_rotor(u)
        assert norm(r.T @ r - np.eye(4)) < 1e-14 and np.linalg.det(r) == pytest.approx(1) and norm(r[:, 0] - u) < 1e-14


@pytest.mark.parametrize("n", [2, 3, 4, 8])
def test_linearity_of_steering(n):
    rng = RNG(30 + n)
    h, a, b = (rng.standard_normal((16, n)) for _ in range(3))
    f = st.SteeredConvolution(h)
    error = rel(f.apply(a) + f.apply(b), f.apply(a + b))
    assert error < 1e-13 if n == 2 else error > 0.1
    if not st.linear_steering_exists(n):
        with pytest.raises(ValueError, match="Hurwitz"):
            st.left_multiplication(np.ones(n))
        return
    u = rng.standard_normal(n)
    u /= norm(u)
    m = st.left_multiplication(u)
    assert norm(m.T @ m - np.eye(n)) < 1e-14 and np.linalg.det(m) == pytest.approx(1) and norm(m[:, 0] - u) < 1e-15
    f = st.SteeredConvolution(h, st.left_multiplication)
    assert rel(f.apply(a) + f.apply(b), f.apply(a + b)) < 1e-13


def test_haar_average_and_stabilizer():
    rng = RNG(7)
    f, x = st.SteeredConvolution(rng.standard_normal((16, 3))), rng.standard_normal((16, 3))
    target = f.linear_part(x)
    small, large = rel(f.haar_average(x, 50, 8), target), rel(f.haar_average(x, 1600, 9), target)
    assert large < small and large < 0.1
    u = x[0] / norm(x[0])
    for _ in range(10):
        k = st.stabilizer_factor(st.minimal_rotor, st.random_rotation(3, rng), u)
        assert norm(k[:, 0] - [1, 0, 0]) < 1e-12


def test_wiener_kernel():
    rng = RNG(10)
    v = rng.standard_normal(3)
    predicted = st.SteeredConvolution(v[None]).wiener_kernel()[0]
    x = rng.standard_normal((200_000, 3))
    # vectorised |x| Φ_min(x/|x|) v
    r = norm(x, axis=1, keepdims=True)
    u = x / r
    w = u * [0, 1, 1]
    s = norm(w, axis=1, keepdims=True)
    k, c = w / s, u[:, :1]
    e1, kv = np.eye(3)[0], (w / s) @ v
    f = r * (v + (c - 1) * (v[0] * e1 + kv[:, None] * k) + s * (v[0] * k - kv[:, None] * e1))
    assert norm(f[0] - r[0] * st.minimal_rotor(u[0]) @ v) < 1e-13
    assert np.max(np.abs(f.T @ x / len(x) - predicted)) < 0.02 * max(1, norm(v))


# ---------------------------------------------------------------- passivity and stability

Z3J = g.cyclic_phase_shift_with_quarter_turn(3)


def test_projection_preserves_passivity_margin_and_gain():
    rng = RNG(21)
    for _ in range(200):
        a = rng.standard_normal((6, 6))
        a += (rng.random() - pa.min_symmetric_eigenvalue(a)) * np.eye(6)
        p = Z3J.average(a)
        assert pa.is_passive(p) and pa.gain(p) <= pa.gain(a) + 1e-12
        assert pa.min_symmetric_eigenvalue(p) >= pa.min_symmetric_eigenvalue(a) - 1e-12


def test_passivity_certificate():
    rng, certified, missed = RNG(22), 0, 0
    for _ in range(800):
        b = Z3J.average(rng.standard_normal((6, 6)))
        b += (0.05 - pa.min_symmetric_eigenvalue(b)) * np.eye(6)
        e = rng.standard_normal((6, 6))
        e -= Z3J.average(e)
        a = b + 0.12 * rng.random() / pa.gain(e) * e
        cert = pa.certify_passivity(a, Z3J)
        assert cert.lower_bound <= pa.min_symmetric_eigenvalue(a) + 1e-12
        assert cert.certified or not cert.frobenius_certified
        if cert.certified:
            certified += 1
            assert pa.is_passive(a)
        missed += not pa.is_passive(a)
    assert certified > 100 and missed > 0


def test_blockwise_passivity():
    h = pa.symmetrize_surface(cvec(RNG(23), 3, 12))
    h -= pa.min_real_part(h)
    assert abs(pa.min_symmetric_eigenvalue(pa.operator_from_surface(h))) < 1e-12
    h[1, 2] -= h[1, 2].real + 0.1
    h[2, 10] = np.conj(h[1, 2])
    assert pa.min_symmetric_eigenvalue(pa.operator_from_surface(h)) == pytest.approx(-0.1, abs=1e-10)
    # the operator of a balanced convolution is recovered from its surface
    conv = op.ConvolutionOperator.from_circulant_kernel(RNG(1).standard_normal((3, 5)))
    assert norm(pa.operator_from_surface(conv.transfer_surface()) - conv.to_matrix()) < 1e-12
    with pytest.raises(ValueError, match="real operator"):
        pa.operator_from_surface(cvec(RNG(2), 3, 4))


@pytest.mark.parametrize("base", [0, 5])
def test_augmented_blocks_equal_the_direct_passivity_test(base):
    rng, period = RNG(24), 48
    f = op.RotatingFrameOperator.from_multipliers(base, cvec(rng, period), cvec(rng, period))
    assert f.min_augmented_hermitian_eigenvalue() == pytest.approx(
        pa.min_symmetric_eigenvalue(f.to_real_matrix()), abs=1e-10)
    odd = 1j * np.sin(2 * np.pi * np.arange(period) / period)
    lossless = op.RotatingFrameOperator.from_multipliers(base, np.zeros(period), odd)
    assert np.max(np.abs(pa.symmetric_part(lossless.to_real_matrix()))) < 1e-14 and lossless.is_passive()


def test_memoryless_maps():
    dq = pa.MemorylessPassivity.from_dq_gains(1.0, 0.6)
    assert dq.is_passive and dq.rho_j == pytest.approx(0.2425, abs=1e-4)
    assert op.RotatingFrameOperator.from_dq_gains(12, 1, 1.0, 0.6).is_passive()
    rng, worst = RNG(25), 0.0
    for _ in range(4000):
        m = rng.standard_normal((2, 2))
        split = pa.MemorylessPassivity.from_matrix(m)
        if abs(split.r - split.conjugate_magnitude) > 1e-9:
            assert split.is_passive == pa.is_passive(m)
        if split.is_passive:
            worst = max(worst, split.rho_j)
    assert 0.65 < worst <= split.PASSIVE_RHO_BOUND + 1e-12


def test_balanced_loop_and_unbalance_margin():
    loop = pa.BalancedStability(np.array([-1, 0.6, 0.3]) - [0.4, -0.9, 0.5])
    mu = loop.sequence_eigenvalues
    assert np.allclose(mu.real, [-0.1, -2.05, -2.05]) and abs(mu[1].imag) == pytest.approx(1.4722, abs=1e-4)
    assert loop.margin == pytest.approx(0.1) and loop.is_stable
    rng, certified, unstable = RNG(26), 0, 0
    for _ in range(1500):
        e = rng.standard_normal((3, 3))
        e *= 2 * loop.margin * rng.random() / pa.gain(e)
        stable = loop.spectral_abscissa(e) < 0
        if loop.certifies(e):
            certified += 1
            assert stable
        unstable += not stable
    assert certified > 300 and unstable > 0
