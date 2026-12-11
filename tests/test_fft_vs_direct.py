from dataclasses import replace
import numpy as np
import pytest
from wtexafs.cwt import _Quadrature, compute_cwt
from wtexafs.fourier import compute_ft, make_window, trapezoid_weights
from wtexafs.models import Spectrum, WTParams
from wtexafs.wavelets import morlet_psi


@pytest.mark.parametrize("family", ["morlet", "cauchy"])
@pytest.mark.parametrize("padding", ["none", "zero", "mirror"])
def test_uniform_complex_agreement(family, padding):
    k = 1.25 + np.arange(97) * 0.075
    y = np.random.default_rng(16).normal(size=len(k))
    p = WTParams(
        wavelet=family,
        padding=padding,
        n_order=4,
        kappa=5,
        n_r=13,
        dk_resample=0.075,
        w_target=2,
    )
    a, b = [
        compute_cwt(Spectrum(k, y, w_in=2), replace(p, grid_mode=m))
        for m in ["uniform_fft", "uniform_direct"]
    ]
    err = abs(a._w_full - b._w_full).max()
    print(f"{family} {padding} max error {err:.6g}")
    assert err < 1e-12
    np.testing.assert_allclose(a.coi_taper_support, b.coi_taper_support, atol=1e-13)
    np.testing.assert_array_equal(a.chi_weighted, y)


def test_irregular_quadrature():
    k = np.array([1, 1.11, 1.43, 2.1, 2.22, 2.81, 3.4])
    y = np.sin(4 * k)
    p = WTParams(grid_mode="nonuniform_direct", n_r=3, window="none", w_target=0)
    a = compute_cwt(Spectrum(k, y), p)
    q = a._q_values[1]
    expected = np.sum(
        trapezoid_weights(k) * y * morlet_psi(q * (k - k[2]), p.kappa, p.sigma).conj()
    ) * np.sqrt(q)
    assert a.w_complex[1, 2] == pytest.approx(expected, abs=1e-14)
    assert a.r_nyquist == pytest.approx(np.pi / (2 * max(np.diff(k))))


def test_ft_physical_phase():
    k = np.linspace(2.345, 9.345, 128)
    y = np.exp(3j * k)
    a = compute_ft(k, y, n_fft=512)
    b = compute_ft(k, y, a.r)
    np.testing.assert_allclose(a.complex_ft, b.complex_ft, atol=2e-13)


@pytest.mark.parametrize("kind", ["none", "tukey", "welch", "kaiser_bessel", "hanning"])
def test_physical_window(kind):
    k = np.arange(17) / 4
    dense = np.arange(33) / 8
    w = make_window(k, 0.5, 3.5, kind, 0.75, 4.0)
    np.testing.assert_allclose(w, make_window(dense, 0.5, 3.5, kind, 0.75, 4.0)[::2])
    assert w[0] == 0 and w[8] == pytest.approx(1.0)


def test_fft_quadrature_gapped_samples():
    x = np.array([-3.0, -2.0, 1.0, 2.0])
    b = np.arange(-3.0, 3.0)
    values = np.exp(1j * x)
    actual = _Quadrature(x, b, True).apply(values, np.cos)
    np.testing.assert_allclose(actual, np.cos(b[:, None] - x) @ values)


@pytest.mark.parametrize("taper,beta", [(np.nan, 4), (1, np.inf)])
def test_nonfinite_window_parameters(taper, beta):
    with pytest.raises(ValueError, match="window"):
        make_window(np.arange(4), 0, 3, "kaiser_bessel", taper, beta)
