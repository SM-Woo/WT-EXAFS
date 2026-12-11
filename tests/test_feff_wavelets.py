from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.fft import fft, fftfreq, fftshift, next_fast_len
from wtexafs.cwt import compute_cwt, compute_iwt
from wtexafs.fourier import trapezoid_weights
from wtexafs.models import WTParams, Spectrum, FeffPath
from wtexafs.wavelets import (
    build_feff_funke2007_mother,
    compute_resolution,
    scale_q_from_r,
)


@pytest.fixture
def path():
    k = np.arange(1, 321) * 0.05
    z = np.zeros_like(k)
    return FeffPath(
        k, z, np.exp(-0.5 * ((k - 6) / 2.5) ** 2), 0.25 + 0.1 * k, 1 + z, 50 + z, k, 2.2
    )


@pytest.mark.parametrize("mode", ["phase_only", "full_amplitude"])
def test_local_filter_direct_oracle_and_shift(path, mode):
    k = path.k[::2]
    f = np.sin(4.5 * k + 0.2)
    p = WTParams(
        wavelet="feff_local_filter",
        w_target=0,
        window="none",
        n_r=5,
        feff_delta_e0=3.81,
        feff_filter_mode=mode,
        dk_resample=0.1,
    )
    a = compute_cwt(Spectrum(k, f), p, path)
    i, j = 2, 67
    r = a.r[i]
    valid = k * k - 1 >= path.k[0] ** 2
    x = k[valid]
    kp = np.sqrt(x * x - 1)
    phase = np.interp(kp, path.k, path.total_phase)
    amplitude = (
        np.interp(kp, path.k, path.effective_amplitude)
        if mode == "full_amplitude"
        else 1.0
    )
    carrier = amplitude * np.exp(1j * (2 * r * kp + phase))
    q = scale_q_from_r(r, p)
    g = trapezoid_weights(x) * np.exp(-0.5 * ((x - k[j]) * q) ** 2) / np.sqrt(2 * np.pi)
    c = sum(g * carrier) / sum(g)
    assert a.w_complex[i, j] == pytest.approx(
        np.sqrt(q) * sum(g * f[valid] * (carrier - c).conj()), abs=1e-12
    )
    assert not a.coi_valid[:, ~valid].any()
    assert (
        np.max(abs(compute_cwt(Spectrum(k, np.ones_like(k)), p, path).w_complex))
        < 2e-14
    )
    resolution = compute_resolution(r, p, path, b=k[j])
    assert resolution.sigma_r > 0 and resolution.fwhm_r_right > 0
    with pytest.raises(ValueError, match="dual frame"):
        compute_iwt(a)


def test_funke_matching_scale(path):
    p = WTParams(
        wavelet="feff_funke2007",
        r_min=0.75,
        r_max=1.25,
        n_r=31,
        w_target=0,
        window="none",
        norm_mode="L2",
    )
    mother = build_feff_funke2007_mother(path)
    assert mother.r_fit == pytest.approx(2.25, abs=0.03)
    k = path.k
    a = compute_cwt(Spectrum(k, mother(k - mother.k_grav).real), p, path)
    assert a.r_axis_unit == "dimensionless" and a.ft is None
    assert a.r_nyquist is None and a.delta_r_range is None
    assert a.r[np.argmax(a.magnitude.max(axis=1))] == pytest.approx(1, abs=0.025)
    direct = compute_cwt(
        Spectrum(k, mother(k - mother.k_grav).real),
        replace(p, n_r=3, grid_mode="uniform_direct"),
        path,
    )
    np.testing.assert_allclose(a.w_complex[::15], direct.w_complex, atol=1e-11)
    res = compute_resolution(1, p, path)
    assert res.axis_unit == "dimensionless" and np.isnan(res.sigma_r)


def test_local_positive_branch_and_fft_support(path):
    k = np.arange(-40, 61) / 10
    spec = Spectrum(k, np.cos(k))
    p = WTParams(wavelet="feff_local_filter", w_target=0, n_r=3, dk_resample=0.1,
                 window="none", padding="none", feff_delta_e0=3.81)
    fast = compute_cwt(spec, p, path)
    direct = compute_cwt(spec, replace(p, grid_mode="uniform_direct"), path)
    positive = compute_cwt(Spectrum(k[k >= 0], spec.y[k >= 0]), p, path)
    assert not fast.coi_valid[:, k < 0].any()
    np.testing.assert_allclose(fast.w_complex[:, k >= 0], positive.w_complex, atol=2e-13)
    np.testing.assert_allclose(fast.w_complex, direct.w_complex, atol=2e-13)
    np.testing.assert_allclose(fast.coi_support, direct.coi_support, atol=2e-12)


def test_local_undefined_resolution(path):
    p = WTParams(wavelet="feff_local_filter", feff_filter_mode="full_amplitude")
    with pytest.raises(ValueError, match="support"):
        compute_resolution(2, p, path, b=1e5)
    for factor in [0, 1e-200]:
        with pytest.raises(ValueError, match="energy"):
            compute_resolution(2, p, replace(path, mag_feff=factor * path.mag_feff))


def test_local_resolution_phase_shift(path):
    p = WTParams(wavelet="feff_local_filter", kappa=4)
    # A linear FEFF phase adds half its slope to the carrier R.
    shifted = replace(path, phase_feff=2 * path.k)
    res = compute_resolution(2, p, shifted, b=8)
    assert res.r_mode_offset == pytest.approx(1, abs=0.04)
    # Place the atom on the table edge, where endpoint weights matter.
    k = np.linspace(path.k[0], path.k[-1], 2049)
    res = compute_resolution(2, p, shifted, b=k[0])
    weights = trapezoid_weights(k)
    carrier = np.exp(6j * k)
    g = np.exp(-0.5 * (k - k[0])**2)
    atom = g * (carrier - np.average(carrier, weights=g * weights))
    size = next_fast_len(8 * len(k))
    freq = np.pi * fftshift(fftfreq(size, k[1] - k[0]))
    power = abs(fftshift(fft(weights * atom, size)))**2
    centroid = np.average(freq, weights=power * trapezoid_weights(freq))
    assert 2 + res.r_center_offset == pytest.approx(centroid, abs=1e-9)


def test_funke_envelope_with_zero_tail(path):
    amp = np.where(path.k < 8, path.mag_feff, 0)
    mother = build_feff_funke2007_mother(replace(path, mag_feff=amp))
    assert np.isfinite(mother.envelope).all() and mother.norm_l2 > 0
    # Simpson quadrature per interval is exact for the squared linear envelope.
    x = np.empty(2 * len(mother.x) - 1)
    x[::2] = mother.x
    x[1::2] = (mother.x[1:] + mother.x[:-1]) / 2
    assert mother.norm_l2**2 == pytest.approx(simpson(abs(mother(x))**2, x=x), rel=1e-12)


def test_zero_local_atom_has_no_valid_peak(path):
    p = WTParams(wavelet="feff_local_filter", feff_filter_mode="full_amplitude",
                 n_r=2, coi_threshold=0)
    wt = compute_cwt(Spectrum(path.k, np.sin(path.k)), p, replace(path, mag_feff=0 * path.k))
    assert not wt.coi_valid.any() and wt.peak is None
