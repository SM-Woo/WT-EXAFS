from dataclasses import replace
import numpy as np
import pytest
from wtexafs.cwt import compute_cwt, compute_iwt
from wtexafs.models import Spectrum, WTParams
from wtexafs.synthetic import make_two_shell_exafs


@pytest.mark.parametrize("wavelet", ["morlet", "cauchy"])
@pytest.mark.parametrize("norm_mode", ["L1", "L2", "admissibility"])
def test_inverse_and_complementary_roi(wavelet, norm_mode):
    k = np.arange(256) * 0.0625
    f = np.cos(4.2 * k) * np.exp(-0.5 * ((k - 8) / 1.6) ** 2)
    p = WTParams(
        wavelet=wavelet,
        kappa=5,
        n_order=6,
        norm_mode=norm_mode,
        mother_norm="unit_l2",
        r_min=0.1,
        r_max=15,
        n_r=111,
        window="none",
        w_target=0,
        dk_resample=0.0625,
        axis_basis="single_tone_ridge",
    )
    wt = compute_cwt(Spectrum(k, f), p)
    full = compute_iwt(wt)
    assert full.nrmse < 0.004
    assert full.r_sq == pytest.approx(full.nrmse**2)
    mask = np.random.default_rng(42).uniform(size=wt.w_complex.shape)
    parts = [compute_iwt(wt, m).f_reconstructed for m in (mask, 1 - mask)]
    np.testing.assert_allclose(sum(parts), full.f_reconstructed, atol=3e-14)
    assert wt._w_full.shape[1] > len(k)


def test_inverse_scale_grid_convergence():
    spec = make_two_shell_exafs()
    params = WTParams(r_min=0.15, r_max=12, n_r=15, kappa=5)
    coarse, fine = [
        compute_iwt(compute_cwt(spec, replace(params, n_r=n))) for n in [15, 241]
    ]
    assert fine.nrmse < 0.5 * coarse.nrmse


def test_peak_coi_and_no_valid_region():
    spec = make_two_shell_exafs()
    p = WTParams(n_r=15, coi_threshold=0.75)
    a = compute_cwt(spec, p)
    assert a.peak.coi_support >= 0.75
    assert np.all(a.coi_taper_support <= a.coi_support)
    assert a.coi_support[0, 0] <= 0.5
    assert compute_cwt(spec, replace(p, r_min=0.001, r_max=0.01)).peak is None
    with pytest.raises(ValueError, match="positive"):
        compute_cwt(spec, replace(p, r_min=0.0))


@pytest.mark.parametrize("weight,k_valid", [
    (0.5, [0, 1, 2]), (-0.5, [1, 2]), (-1.0, [1, 2]),
])
def test_real_k_weight_domain(weight, k_valid):
    k = np.arange(-2.0, 3.0)
    spectrum = Spectrum(k, np.ones_like(k))
    x, y = spectrum.weighted(weight)
    np.testing.assert_array_equal(x, k_valid)
    np.testing.assert_allclose(y, x**weight)
    assert Spectrum(k, spectrum.y, -weight).chi_raw is None
    subset = Spectrum(x, y, weight)
    if np.all(x != 0):
        np.testing.assert_allclose(subset.chi_raw, 1)
    with pytest.raises(ValueError, match="finite"):
        spectrum.weighted(np.nan)


def test_zero_phase_and_real_inverse_contract():
    k = np.linspace(0, 4, 65)
    wt = compute_cwt(Spectrum(k, np.exp(1j * k)), WTParams(n_r=3))
    with pytest.raises(ValueError, match="real input"):
        compute_iwt(wt)
    wt.w_complex[0, 0] = 0
    assert np.isnan(wt.phase(0)[0, 0])
