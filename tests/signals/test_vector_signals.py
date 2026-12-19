"""Tests for ``nuga.signals``: batched polar scale-rotations, VV convolution and planar Fourier transforms.

The batched kernels are checked against NuGA's own similitude and rotation objects (one call per sample), against
direct sums of the definitions, and against closed forms (complex convolution for n = 2, an exact DFT round trip).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from nuga.signals import (
    POLAR_ALIGNED, POLAR_ANTIPODAL, POLAR_REGULAR, POLAR_ZERO,
    canonical_planes, invariant_planes, map_vectors_by_reflections_batch, matrix_sequence_convolve,
    planar_components, planar_inverse_dft, planar_spectra, planar_spectra_dft, polar_decomposition,
    polar_reflection_normals, polar_rotation_matrices, polar_similarity_matrices, polar_similitudes,
    sandwich_fourier_transform, scale_rotate_batch, vv_convolve, vv_convolve_at,
)
from nuga.spaces.euclidean import EuclideanQuadraticSpace


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ------------------------------------------------------------------------------------------- polar data
@pytest.mark.parametrize("n", (2, 3, 4, 6))
@pytest.mark.parametrize("reference", (0, 1))
def test_polar_rotation_is_the_minimal_rotation_taking_e_to_x(n, reference):
    x = _rng(n + 10 * reference).normal(size=(40, n))
    m = polar_rotation_matrices(x, reference)
    e = np.zeros(n)
    e[reference] = 1.0
    xh = x / np.linalg.norm(x, axis=1)[:, None]
    assert np.allclose(np.einsum("tij,j->ti", m, e), xh, atol=1e-14)
    assert np.allclose(np.einsum("tki,tkj->tij", m, m), np.eye(n)[None], atol=1e-14)
    assert np.allclose(np.linalg.det(m), 1.0, atol=1e-12)
    # vectors orthogonal to the plane e ∧ x̂ are fixed
    pd = polar_decomposition(x, reference)
    for k in range(5):
        q = _rng(k).normal(size=n)
        q -= (q @ e) * e + (q @ pd.plane_vectors[k]) * pd.plane_vectors[k]
        assert np.allclose(m[k] @ q, q, atol=1e-13)


@pytest.mark.parametrize("n", (2, 3, 5))
def test_batched_maps_agree_with_nuga_similitudes(n):
    space = EuclideanQuadraticSpace.euclidean(n)
    rng = _rng(100 + n)
    x, v = rng.normal(size=(12, n)) * 2.0, rng.normal(size=(12, n))
    sims = polar_similitudes(space, x)
    one_by_one = np.array([sim.map_vector(v[k]) for k, sim in enumerate(sims)])
    assert np.allclose(scale_rotate_batch(x, v), one_by_one, atol=1e-13)
    sm = polar_similarity_matrices(x)
    assert np.allclose(sm, np.array([sim.get_similarity_matrix() for sim in sims]), atol=1e-13)
    normals, scaling, active = polar_reflection_normals(x)
    assert active.all()
    assert np.allclose(map_vectors_by_reflections_batch(normals, scaling, v), one_by_one, atol=1e-13)
    assert np.allclose(scale_rotate_batch(x, v[0]), np.einsum("tij,j->ti", sm, v[0]), atol=1e-13)


def test_reflection_batch_matches_general_similitudes():
    space = EuclideanQuadraticSpace.euclidean(4)
    rng = _rng(7)
    normals = rng.normal(size=(9, 3, 4))
    scaling = rng.uniform(0.5, 2.0, size=9)
    v = rng.normal(size=(9, 4))
    ref = np.array([space.similitude(normals[k].T.copy(), scaling[k]).map_vector(v[k]) for k in range(9)])
    assert np.allclose(map_vectors_by_reflections_batch(normals, scaling, v), ref, atol=1e-12)


def test_degenerate_samples_and_policies():
    x = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [1.0, 1e-200, 0.0], [-1.0, 1e-9, 0.0]])
    pd = polar_decomposition(x)
    assert list(pd.status) == [POLAR_ZERO, POLAR_ALIGNED, POLAR_ANTIPODAL, POLAR_ALIGNED, POLAR_REGULAR]
    v = np.array([0.3, -0.2, 0.9])
    y = scale_rotate_batch(x, v)
    assert np.allclose(y[0], 0.0) and np.allclose(y[1], 2.0 * v) and np.allclose(y[2], 0.0)   # zero; identity; skipped
    with pytest.raises(ValueError):
        scale_rotate_batch(x, v, antipodal="raise")
    yf = scale_rotate_batch(x, v, antipodal=[0.0, 0.0, 1.0])     # rotation by π in e1 ∧ e3
    assert np.allclose(yf[2], 3.0 * np.array([-v[0], v[1], -v[2]]))
    # near-antipodal sample: still an exact rotation taking e to x̂
    m = polar_rotation_matrices(x)[4]
    assert np.allclose(m.T @ m, np.eye(3), atol=1e-15)
    assert np.allclose(m[:, 0], x[4] / np.linalg.norm(x[4]), atol=1e-15)
    with pytest.raises(ValueError):
        scale_rotate_batch(x, v, antipodal=[1.0, 0.0, 0.0])      # fallback parallel to e
    with pytest.raises(ValueError):
        scale_rotate_batch(x, v, antipodal="nearest")


def test_extreme_magnitudes_do_not_overflow():
    x = np.array([[1e300, 2e300, 0.0], [1e-300, -3e-300, 2e-300]])
    pd = polar_decomposition(x)
    assert np.all(np.isfinite(pd.magnitudes)) and np.all(pd.status == POLAR_REGULAR)
    assert math.isclose(pd.magnitudes[0], math.sqrt(5.0) * 1e300, rel_tol=1e-15)
    unit = np.array([(r / np.abs(r).max()) / np.linalg.norm(r / np.abs(r).max()) for r in x])
    assert np.allclose(np.einsum("tij,j->ti", polar_rotation_matrices(x), [1.0, 0.0, 0.0]), unit, atol=1e-15)
    assert np.all(np.isfinite(scale_rotate_batch(x[1:], [0.0, 1.0, 0.0])))


def test_input_validation():
    with pytest.raises(ValueError):
        polar_decomposition(np.array([[np.nan, 1.0]]))
    with pytest.raises(ValueError):
        polar_decomposition(np.ones((3, 2)), reference=2)
    with pytest.raises(ValueError):
        vv_convolve(np.ones((4, 2)), np.ones((3, 3)))
    with pytest.raises(ValueError):
        vv_convolve(np.ones((4, 2)), np.ones((3, 2)), dt=0.0)
    with pytest.raises(ValueError):
        map_vectors_by_reflections_batch(np.zeros((1, 1, 2)), 1.0, np.ones((1, 2)))
    with pytest.raises(ValueError):
        planar_components(np.ones((3, 2)), planes=[[[1.0, 0.0], [1.0, 0.0]]])
    with pytest.raises(ValueError):
        polar_similitudes(object(), np.ones((2, 2)))


# ------------------------------------------------------------------------------------------- convolution
def _definition(x, h, dt, reference=0):
    """Literal double loop over the definition, one scale-rotation per term."""
    t_count, l_count = x.shape[0], h.shape[0]
    y = np.zeros_like(x)
    for k in range(t_count):
        for j in range(max(0, k - l_count + 1), k + 1):
            y[k] += scale_rotate_batch(x[j: j + 1], h[k - j], reference)[0]
    return y * dt


@pytest.mark.parametrize("n", (2, 3, 4))
def test_vv_convolution_methods_agree_with_the_definition(n):
    rng = _rng(200 + n)
    x, h, dt = rng.normal(size=(70, n)), rng.normal(size=(45, n)), 0.05
    ref = _definition(x, h, dt)
    direct, fft = vv_convolve(x, h, dt, method="direct"), vv_convolve(x, h, dt, method="fft")
    assert direct.method == "direct" and fft.method == "fft"
    assert np.allclose(direct.y, ref, atol=1e-12)
    assert np.allclose(fft.y, ref, atol=1e-11)
    idx = [0, 17, 69]
    assert np.allclose(vv_convolve_at(x, h, dt, idx), ref[idx], atol=1e-12)
    assert vv_convolve(x, h, dt).method == "direct"                         # 70 · 45 < FFT_CROSSOVER
    assert vv_convolve(np.ones((200, n)), np.ones((100, n)), dt).method == "fft"


def test_planar_vv_convolution_is_complex_convolution():
    rng = _rng(3)
    x, h, dt = rng.normal(size=(300, 2)), rng.normal(size=(120, 2)), 0.01
    zc = np.convolve(x[:, 0] + 1j * x[:, 1], h[:, 0] + 1j * h[:, 1])[:300] * dt
    for method in ("direct", "fft"):
        y = vv_convolve(x, h, dt, method=method).y
        assert np.allclose(y[:, 0] + 1j * y[:, 1], zc, atol=1e-12)


def test_matrix_sequence_convolution_methods_agree():
    rng = _rng(5)
    s, h = rng.normal(size=(90, 3, 3)), rng.normal(size=(130, 3))
    a, b = matrix_sequence_convolve(s, h, 0.1, "direct"), matrix_sequence_convolve(s, h, 0.1, "fft")
    assert a.shape == (90, 3) and np.allclose(a, b, atol=1e-11)


def test_convolution_counts_and_skips_degenerate_samples():
    x = np.array([[1.0, 0.0], [0.0, 0.0], [-2.0, 0.0], [0.0, 1.0]])
    h = np.array([[1.0, 0.5], [0.25, 0.0]])
    out = vv_convolve(x, h, 1.0, method="direct")
    assert (out.zero_count, out.antipodal_count) == (1, 1)
    ref = np.zeros((4, 2))
    ref[0] += h[0]; ref[1] += h[1]                                # sample 0: identity
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])                     # sample 3: rotation by π/2
    ref[3] += rot @ h[0]
    assert np.allclose(out.y, ref)
    assert np.allclose(vv_convolve(x, h, 1.0, method="fft").y, ref, atol=1e-13)
    with_fallback = vv_convolve(x, h, 1.0, method="direct", antipodal=[0.0, 1.0])
    assert np.allclose(with_fallback.y[2], -2.0 * h[0]) and np.allclose(with_fallback.y[3], ref[3] - 2.0 * h[1])


def test_dalal_example_4_steady_state():
    """D25 Example 4: x = c0 e1 e^{e12 ω0 t} (plane containing e1), h = b v e^{-αt}; output (4.40) after transients."""
    dt, w0, al, c0, bb = 0.002, 2.0, 1.0, 1.3, 0.8
    v = np.array([0.5, 0.3, 0.8]) / np.linalg.norm([0.5, 0.3, 0.8])
    t = np.arange(-15.0, 3.0, dt)
    x = np.stack([c0 * np.cos(w0 * t), c0 * np.sin(w0 * t), 0.0 * t], axis=1)
    h = bb * v[None, :] * np.exp(-al * np.arange(t.shape[0]) * dt)[:, None]
    y = vv_convolve(x, h, dt).y
    z = np.exp(1j * w0 * t) / (al + 1j * w0)
    zr = v[0] * z.real - v[1] * z.imag
    zi = v[0] * z.imag + v[1] * z.real
    ref = np.stack([c0 * bb * zr, c0 * bb * zi, np.full_like(t, c0 * bb * v[2] / al)], axis=1)
    tail = t > 0.0
    assert np.max(np.abs(y[tail] - ref[tail])) < 2e-3          # rectangle-rule error O(dt)


# ------------------------------------------------------------------------------------------- spectra
def test_canonical_planes_and_components():
    p = canonical_planes(5)
    assert p.shape == (3, 2, 5) and np.allclose(p[2, 1], 0.0)
    x = np.arange(10.0).reshape(2, 5)
    z = planar_components(x)
    assert np.allclose(z[:, 0], [0 + 1j, 2 + 3j, 4 + 0j])


@pytest.mark.parametrize("n", (3, 4))
def test_dft_spectra_round_trip_and_match_direct_sums(n):
    rng = _rng(40 + n)
    x, dt, t0 = rng.normal(size=(64, n)), 0.1, -1.7
    om, sp = planar_spectra_dft(x, dt, t0)
    assert np.allclose(planar_spectra(x, dt, t0, om), sp, atol=1e-11)
    assert np.allclose(planar_inverse_dft(sp, dt, t0, n=n), x, atol=1e-12)


def test_invariant_plane_spectra_separate_the_rates():
    space = EuclideanQuadraticSpace.euclidean(4)
    phi = 0.5
    q = np.eye(4)
    q[[1, 2], 1] = [math.cos(phi), math.sin(phi)]
    q[[1, 2], 2] = [-math.sin(phi), math.cos(phi)]
    c = np.zeros((4, 4))
    c[0, 1], c[2, 3] = 1.5, 3.0
    c = q @ (c - c.T) @ q.T
    biv = space.bivector(c)
    planes, rates = invariant_planes(biv)
    assert np.allclose(sorted(np.abs(rates)), [1.5, 3.0], atol=1e-10)
    # x(t) = exp(t L) x0 with L the isometry generator: compare with NuGA's own similitude exponential
    dt, t = 0.01, np.arange(2048) * 0.01
    x0 = np.array([0.4, 0.7, -0.2, 0.5])
    gen = space.bivector_isometry_generator_from_coefficients_matrix(c)
    from scipy.linalg import expm
    xs = np.array([expm(tt * gen) @ x0 for tt in t])
    z = planar_components(xs, planes)
    for p in range(2):
        inst = np.diff(np.unwrap(np.angle(z[p]))) / dt
        assert np.allclose(np.abs(inst), abs(rates[p]), atol=1e-6)


def test_sandwich_transform_matches_nuga_rotations():
    space = EuclideanQuadraticSpace.euclidean(3)
    rng = _rng(9)
    x, dt, t0 = rng.normal(size=(50, 3)), 0.05, 0.3
    u = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    w = np.array([0.0, 0.0, 1.0])
    plane = space.subspace(np.column_stack([u, w]))
    oms = np.array([-2.0, 0.0, 0.7, 5.0])
    got = sandwich_fourier_transform(x, dt, t0, [u, w], oms)
    t = t0 + dt * np.arange(50)
    for q, om in enumerate(oms):
        ref = sum(space.rotation(plane, -om * tk).map_vector(x[k]) for k, tk in enumerate(t)) * dt
        assert np.allclose(got[q], ref, atol=1e-12)
