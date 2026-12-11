from dataclasses import replace

import numpy as np
import pytest
from matplotlib.figure import Figure

from wtexafs.models import FTResult, IWTResult, PeakInfo, ResolutionInfo, WTParams, WTResult
from wtexafs.plotting import render_three_panel_figure, save_figure


def make_wt(unit="Å", with_ft=True) -> WTResult:
    k = np.linspace(3, 12, 60)
    r = np.linspace(0.5, 6, 40)
    kk, rr = np.meshgrid(k, r)
    w = np.exp(-((kk - 8) ** 2) / 4 - (rr - 2.5) ** 2) * np.exp(1j * kk)
    coi = np.clip(np.minimum(kk - 3, 12 - kk) * rr / 3, 0, 1)
    ft = FTResult(r=r, complex_ft=w.sum(1), magnitude=np.abs(w.sum(1)), real=w.sum(1).real,
                  imag=w.sum(1).imag, r_nyquist=31.4, delta_r_range=0.17) if with_ft else None
    return WTResult(
        k=k, r=r, w_complex=w, coi_support=coi, coi_taper_support=coi, coi_valid=coi >= 0.85,
        k_proc=k, chi_weighted=k**2 * np.sin(5 * k), window_values=np.hanning(k.size),
        f_signal=np.hanning(k.size) * k**2 * np.sin(5 * k), params=WTParams(), ft=ft,
        peak=PeakInfo(k_peak=8.0, r_peak=2.5, magnitude=1.0, real=0.0, imag=1.0, phase=0.0,
                      coi_support=1.0),
        r_nyquist=5.0, delta_r_range=0.17, r_axis_unit=unit,
        r_axis_label="R' (Å, phase-uncorrected)" if unit == "Å" else "s (dimensionless)",
    )


RES = [ResolutionInfo(r_coord=2.5, sigma_k=0.8, sigma_r=0.3, fwhm_k_left=0.9, fwhm_k_right=1.3,
                      fwhm_r_left=0.25, fwhm_r_right=0.45, is_asymmetric=True),
       ResolutionInfo(r_coord=4.0, sigma_k=0.5, sigma_r=0.5, fwhm_k_left=0.6, fwhm_k_right=0.6,
                      fwhm_r_left=0.6, fwhm_r_right=0.6)]


@pytest.mark.parametrize("use_fwhm", [False, True])
def test_three_panel_png_svg_pdf(tmp_path, use_fwhm):
    wt = make_wt()
    iwt = IWTResult(k=wt.k_proc, f_target=wt.f_signal, f_reconstructed=wt.f_signal, residual=0 * wt.k,
                    r_sq=0.0, nrmse=0.0, c_plus=1.0, c_minus=0.0)
    fig = render_three_panel_figure(wt, iwt_result=iwt, resolutions=RES, use_fwhm=use_fwhm, dpi=80)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 4  # top, center, left FT, colorbar
    for ext in ("png", "svg", "pdf"):
        out = save_figure(fig, tmp_path / f"f.{ext}", dpi=80)
        assert out.stat().st_size > 1000
    assert (tmp_path / "f.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert b"<svg" in (tmp_path / "f.svg").read_bytes()[:500]


def test_dimensionless_axis_two_panel(tmp_path):
    wt = make_wt(unit="dimensionless")
    fig = render_three_panel_figure(wt, resolutions=RES, component="phase", dpi=80)
    assert len(fig.axes) == 3  # no FT panel on s-axis
    center = fig.axes[0]
    assert center.get_ylabel() == "s (dimensionless)"
    assert not center.patches  # Å resolution ellipses not overlaid on s-axis
    save_figure(fig, tmp_path / "s.png", dpi=80)


def test_save_figure_rejects_unknown_format(tmp_path):
    with pytest.raises(ValueError):
        save_figure(render_three_panel_figure(make_wt(with_ft=False), dpi=60), tmp_path / "x.jpg")


@pytest.mark.parametrize("use_fwhm", [False, True])
@pytest.mark.parametrize("unit", ["dimensionless", "Å"])
def test_resolution_without_vertical_width(unit, use_fwhm):
    wt = make_wt(unit)
    res = replace(RES[0], axis_unit=unit, sigma_r=np.nan,
                  fwhm_r_left=np.nan, fwhm_r_right=np.nan)
    ax = render_three_panel_figure(wt, resolutions=[res], use_fwhm=use_fwhm).axes[0]
    assert not ax.patches
    horizontal, = [line for line in ax.lines if line.get_color() == "orange"]
    np.testing.assert_allclose(horizontal.get_ydata(), res.r_coord)
    assert np.isfinite(horizontal.get_xdata()).all()


@pytest.mark.parametrize("mask", [True, False])
def test_mask_coi_real_component_preserves_coefficients(mask):
    wt = make_wt()
    original = wt.w_complex.copy()
    ax = render_three_panel_figure(wt, component="real", mask_coi=mask, show_coi=False).axes[0]
    mesh = ax.collections[0].get_array().reshape(original.shape)
    np.testing.assert_array_equal(np.ma.getmaskarray(mesh), ~wt.coi_valid & mask)
    np.testing.assert_array_equal(wt.w_complex, original)


@pytest.mark.parametrize("fwhm,offset", [(True, -0.25), (False, 0.5)])
def test_resolution_uses_width_reference(fwhm, offset):
    res = replace(RES[0], r_mode_offset=-0.25, r_center_offset=0.5)
    ax = render_three_panel_figure(make_wt(), resolutions=[res], use_fwhm=fwhm).axes[0]
    horizontal = next(line for line in ax.lines if line.get_color() == "orange")
    np.testing.assert_allclose(horizontal.get_ydata(), res.r_coord + offset)
