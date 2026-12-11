from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid

from wtexafs.models import WTParams
from wtexafs.wavelets import (
    _halfwidths,
    cauchy_admissibility,
    cauchy_norm_l2,
    cauchy_psi,
    cauchy_psi_hat,
    compute_resolution,
    morlet_admissibility,
    morlet_norm_l2,
    morlet_psi,
    morlet_psi_hat,
    scale_q_from_r,
    single_tone_ridge_z,
)


@pytest.mark.parametrize(
    "kappa,sigma", [(0.005, 0.8), (1.2, 1.1), (5.0, 1.0), (40.0, 1.0)]
)
def test_corrected_morlet_moments(kappa, sigma):
    p = WTParams(kappa=kappa, sigma=sigma)
    x = np.linspace(-10 * sigma, 10 * sigma, 8001)
    z = np.linspace(-12 / sigma, kappa + 12 / sigma, 10001)
    y = morlet_psi(x, kappa, sigma)
    power = abs(morlet_psi_hat(z, kappa, sigma)) ** 2
    assert abs(trapezoid(y, x)) < 2e-15
    np.testing.assert_allclose(
        trapezoid(abs(y) ** 2, x), morlet_norm_l2(kappa, sigma) ** 2
    )
    q = scale_q_from_r(2, p)
    res = compute_resolution(2, p)
    mean = trapezoid(z * power, z) / trapezoid(power, z)
    np.testing.assert_allclose(
        [res.sigma_k, res.sigma_r],
        [
            np.sqrt(trapezoid(x * x * abs(y) ** 2, x) / trapezoid(abs(y) ** 2, x)) / q,
            q
            / 2
            * np.sqrt(trapezoid((z - mean) ** 2 * power, z) / trapezoid(power, z)),
        ],
        rtol=1e-8,
    )
    assert morlet_psi_hat(0, kappa, sigma) == 0


@pytest.mark.parametrize("n", [1.0, 4.0, 150.0, 500.0])
def test_cauchy_energy_and_half_heights(n):
    p = WTParams(wavelet="cauchy", n_order=n)
    assert cauchy_psi_hat(-n, n) == 0
    assert cauchy_admissibility(n)[1] == 0
    assert np.isfinite(cauchy_admissibility(n)[0])
    area = 2 * quad(lambda x: abs(cauchy_psi(x, n)) ** 2, 0, np.inf)[0]
    np.testing.assert_allclose(area, cauchy_norm_l2(n) ** 2)
    res = compute_resolution(2, p)
    q = scale_q_from_r(2, p)
    assert res.fwhm_r_right > res.fwhm_r_left
    for offset in [-res.fwhm_r_left, res.fwhm_r_right]:
        np.testing.assert_allclose(
            (cauchy_psi_hat(n + 2 * offset / q, n) / cauchy_psi_hat(n, n)) ** 2, 0.5
        )


@pytest.mark.parametrize("family", ["morlet", "cauchy"])
def test_signed_tones_and_ridge(family):
    p = WTParams(wavelet=family, n_order=4, kappa=5)
    x = np.linspace(-40, 40, 40001)
    psi = morlet_psi(x, 5, 1) if family == "morlet" else cauchy_psi(x, 4)
    z = single_tone_ridge_z(p)
    pos, neg = [
        trapezoid(np.exp(sign * 1j * z * x) * psi.conj(), x) for sign in (1, -1)
    ]
    assert abs(neg) < 1e-6 * abs(pos)
    assert z > (5 if family == "morlet" else 4)
    assert scale_q_from_r(
        2, replace(p, axis_basis="single_tone_ridge")
    ) == pytest.approx(4 / z)
    if family == "morlet":
        cp, cm = morlet_admissibility(2, 1)
        assert 0 < cm < cp


@pytest.mark.parametrize("density,expected", [
    ([0, 0, 0, 0], (0, 0)), ([2, 2, 2, 2], (0, 3)), ([1, 1, 2, 1], (1, 1)),
])
def test_halfwidth_flat_density(density, expected):
    with np.errstate(all="raise"):
        assert _halfwidths(np.arange(4), np.asarray(density)) == expected


def test_ridge_cauchy_mode_and_centroid():
    p = WTParams(wavelet="cauchy", n_order=2, axis_basis="single_tone_ridge")
    r = 2.0
    q = scale_q_from_r(r, p)
    res = compute_resolution(r, p)
    assert r + res.r_mode_offset == pytest.approx(q * p.n_order / 2)
    assert r + res.r_center_offset == pytest.approx(q * (p.n_order + 0.5) / 2)
