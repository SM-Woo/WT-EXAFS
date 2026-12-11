"""End-to-end integration tests connecting I/O, CWT/iWT, Resolution, Origin export, and 3-panel plotting."""

from pathlib import Path

import numpy as np
import openpyxl
import pytest

from wtexafs import (
    WTParams,
    compute_cwt,
    compute_iwt,
    compute_resolution,
    export_origin_matrix_csv,
    export_origin_xlsx,
    load_ascii_spectra,
    make_two_shell_exafs,
    render_three_panel_figure,
    save_figure,
)

HAMA_TEST_SPECTRUM = Path(__file__).resolve().parents[1] / "Reference tool" / "HAMA_WT-EXAFS" / "testSpectrum.TXT"


@pytest.mark.parametrize("wavelet", ["morlet", "cauchy"])
def test_e2e_real_hama_spectrum_to_origin_and_figure(tmp_path: Path, wavelet: str) -> None:
    if not HAMA_TEST_SPECTRUM.exists():
        pytest.skip("HAMA testSpectrum.TXT not present")

    spectra = load_ascii_spectra(HAMA_TEST_SPECTRUM)
    assert len(spectra) == 1
    spec = spectra[0]
    assert spec.axis_quality is not None
    assert not spec.axis_quality.is_uniform

    params = WTParams(
        wavelet=wavelet,
        kappa=6.0,
        sigma=1.0,
        n_order=40.0,
        w_target=2.0,
        k_min=2.0,
        k_max=12.0,
        r_min=0.5,
        r_max=5.0,
        n_r=80,
        norm_mode="L2",
    )
    wt = compute_cwt(spec, params)
    assert wt.w_complex.shape == (80, wt.k.size)
    assert wt.peak is not None
    assert wt.ft is not None

    iwt = compute_iwt(wt)
    assert iwt.r_sq is not None and iwt.r_sq < 0.05
    assert iwt.nrmse == pytest.approx(np.sqrt(iwt.r_sq))

    res = compute_resolution(wt.peak.r_peak, params)
    assert res.sigma_k > 0.0 and res.sigma_r > 0.0

    # Export OriginPro multi-sheet xlsx & 17-digit matrix csv
    xlsx_path = tmp_path / f"hama_{wavelet}.xlsx"
    csv_path = tmp_path / f"hama_{wavelet}_matrix.csv"
    export_origin_xlsx(wt, xlsx_path, iwt_result=iwt, resolution_points=[res])
    export_origin_matrix_csv(wt, csv_path)

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    assert {"WT_Mag", "WT_XYZ", "k_space", "R_space", "Metadata_Resolution"} <= set(wb.sheetnames)
    assert csv_path.exists()

    # Render & save 3-panel figure (PNG + SVG)
    fig = render_three_panel_figure(wt, iwt_result=iwt, resolutions=[res], dpi=150)
    png_path = tmp_path / f"hama_{wavelet}.png"
    svg_path = tmp_path / f"hama_{wavelet}.svg"
    save_figure(fig, png_path, dpi=150)
    save_figure(fig, svg_path)
    assert png_path.stat().st_size > 10_000
    assert svg_path.stat().st_size > 10_000


def test_e2e_two_shell_synthetic_pipeline(tmp_path: Path) -> None:
    spec = make_two_shell_exafs()
    params = WTParams(wavelet="morlet", kappa=8.0, sigma=1.0, w_target=2.0, r_min=0.5, r_max=5.0, n_r=90)
    wt = compute_cwt(spec, params)
    assert wt.peak is not None
    res_list = [compute_resolution(r, params) for r in (1.8, 3.0)]
    fig = render_three_panel_figure(wt, resolutions=res_list, use_fwhm=True, dpi=120)
    out = tmp_path / "two_shell.png"
    save_figure(fig, out, dpi=120)
    assert out.stat().st_size > 10_000
