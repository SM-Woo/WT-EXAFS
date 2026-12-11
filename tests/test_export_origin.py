import csv
import json
import zipfile

import numpy as np
import pytest
from openpyxl import load_workbook

from wtexafs.io.export_origin import (
    export_batch_zip,
    export_lossless_npz,
    export_origin_matrix_csv,
    export_origin_xlsx,
    export_origin_xyz_csv,
)
from wtexafs.models import FTResult, IWTResult, PeakInfo, ResolutionInfo, WTParams, WTResult


def make_fixture(coi_all_valid=True) -> WTResult:
    """DESIGN_PLAN A3: X=b=(2,4,9), Y=R'=(1,3), Z[i,j]=100*i+j."""
    k = np.array([2.0, 4.0, 9.0])
    r = np.array([1.0, 3.0])
    z = np.array([[100 * i + j for j in range(3)] for i in range(2)], dtype=np.complex128)
    z = z + 1j * 0.5  # imag part for Real/Imag columns
    coi = np.ones((2, 3)) if coi_all_valid else np.array([[0.2, 1.0, 1.0], [1.0, 1.0, 1.0]])
    kp = np.linspace(2, 9, 8)
    return WTResult(
        k=k, r=r, w_complex=z, coi_support=coi, coi_taper_support=coi, coi_valid=coi >= 0.85,
        k_proc=kp, chi_weighted=np.sin(kp) * kp**2, window_values=np.ones_like(kp),
        f_signal=np.sin(kp) * kp**2, params=WTParams(),
        ft=FTResult(r=r, complex_ft=np.array([1 + 1j, 2 + 0j]), magnitude=np.array([np.sqrt(2), 2]),
                    real=np.array([1.0, 2.0]), imag=np.array([1.0, 0.0])),
        peak=PeakInfo(k_peak=9.0, r_peak=3.0, magnitude=102.0, real=102.0, imag=0.5, phase=0.0,
                      coi_support=1.0),
        r_nyquist=31.4, delta_r_range=0.22,
        provenance={"source_hash": "abc123", "w_in": 0.0},
    )


def _mag(i, j):
    return abs(100 * i + j + 0.5j)


def test_matrix_csv_coordinates(tmp_path):
    p = export_origin_matrix_csv(make_fixture(), tmp_path / "m.csv", component="real")
    rows = list(csv.reader(open(p)))
    assert rows[0] == ["", "2", "4", "9"]
    assert [r[0] for r in rows[1:]] == ["1", "3"]
    cell = {(float(rows[0][j]), float(rows[i][0])): float(rows[i][j]) for i in (1, 2) for j in (1, 2, 3)}
    assert cell[(9.0, 3.0)] == 102 and cell[(4.0, 1.0)] == 1
    meta = json.loads((tmp_path / "m.meta.json").read_text())
    assert meta["convention"].startswith("Z[i, j] = W(R'_i, b_j)") and meta["source_hash"] == "abc123"


def test_matrix_csv_17_digits_and_coi_blank(tmp_path):
    wt = make_fixture(coi_all_valid=False)
    wt.w_complex[1, 2] = 0.1 + 0j
    p = export_origin_matrix_csv(wt, tmp_path / "m.csv", component="real", mask_coi=True)
    rows = list(csv.reader(open(p)))
    assert rows[1][1] == ""  # masked, never "0"
    assert rows[2][3] == "0.10000000000000001" and float(rows[2][3]) == 0.1


def test_xyz_csv_r_major(tmp_path):
    p = export_origin_xyz_csv(make_fixture(coi_all_valid=False), tmp_path / "x.csv", mask_coi=True)
    rows = list(csv.DictReader(open(p)))
    assert [(float(r["R"]), float(r["k"])) for r in rows] == [(1, 2), (1, 4), (1, 9), (3, 2), (3, 4), (3, 9)]
    lut = {(float(r["k"]), float(r["R"])): r for r in rows}
    assert float(lut[(9, 3)]["Real"]) == 102 and float(lut[(4, 1)]["Real"]) == 1
    assert lut[(2, 1)]["Mag"] == "" and lut[(2, 1)]["COI_valid"] == "0"
    assert (tmp_path / "x.meta.json").exists()


def test_xlsx_workbook_roundtrip(tmp_path):
    wt = make_fixture()
    iwt = IWTResult(k=wt.k_proc, f_target=wt.f_signal, f_reconstructed=wt.f_signal * 0.99,
                    residual=wt.f_signal * 0.01, r_sq=1e-4, nrmse=1e-2, c_plus=1.0, c_minus=0.1)
    res = [ResolutionInfo(r_coord=2.0, sigma_k=0.5, sigma_r=0.3, fwhm_k_left=0.6, fwhm_k_right=0.6,
                          fwhm_r_left=0.35, fwhm_r_right=0.35)]
    p = export_origin_xlsx(wt, tmp_path / "o.xlsx", iwt_result=iwt, resolution_points=res)
    wb = load_workbook(p)
    assert wb.sheetnames == ["WT_Mag", "WT_XYZ", "k_space", "R_space", "Metadata_Resolution"]
    m = wb["WT_Mag"]
    assert m.cell(1, 1).value is None
    assert [m.cell(1, c).value for c in (2, 3, 4)] == [2, 4, 9]
    assert [m.cell(r, 1).value for r in (2, 3)] == [1, 3]
    xs = {m.cell(1, c).value: c for c in (2, 3, 4)}
    ys = {m.cell(r, 1).value: r for r in (2, 3)}
    assert m.cell(ys[3], xs[9]).value == pytest.approx(_mag(1, 2))
    assert m.cell(ys[1], xs[4]).value == pytest.approx(_mag(0, 1))
    xyz = {(r[0], r[1]): r for r in wb["WT_XYZ"].iter_rows(min_row=2, values_only=True)}
    assert xyz[(9, 3)][3] == 102 and xyz[(4, 1)][3] == 1
    ks = list(wb["k_space"].iter_rows(values_only=True))
    assert ks[0] == ("k", "chi_raw", "kw_chi", "window", "f_signal", "iwt_recon")
    kp = wt.k_proc[3]
    assert ks[4][1] == pytest.approx(np.sin(kp))  # chi_raw = kw_chi / k^2
    assert list(wb["R_space"].iter_rows(values_only=True))[0] == ("R", "FT_mag", "FT_real", "FT_imag")
    md = {r[0]: r[1] for r in wb["Metadata_Resolution"].iter_rows(values_only=True) if r and r[0]}
    assert md["source_hash"] == "abc123" and md["w_target"] == 2.0 and "15" in md["precision_note"]
    assert "resolution_table" in md


def test_xlsx_coi_masked_blank(tmp_path):
    p = export_origin_xlsx(make_fixture(coi_all_valid=False), tmp_path / "o.xlsx", mask_coi=True)
    m = load_workbook(p)["WT_Mag"]
    assert m.cell(2, 2).value is None and m.cell(2, 3).value == pytest.approx(_mag(0, 1))


def test_npz_lossless(tmp_path):
    wt = make_fixture()
    wt.w_complex[0, 0] = np.pi + 1j / 3
    p = export_lossless_npz(wt, tmp_path / "raw.npz")
    d = np.load(p)
    assert d["w_complex"].dtype == np.complex128
    np.testing.assert_array_equal(d["w_complex"], wt.w_complex)
    assert json.loads(str(d["metadata_json"]))["source_hash"] == "abc123"


def test_batch_zip_only_valid_peaks(tmp_path):
    good = make_fixture()
    bad = make_fixture()
    bad.peak = PeakInfo(k_peak=2.0, r_peak=1.0, magnitude=1.0, real=1.0, imag=0.0, phase=None,
                        coi_support=0.1)
    p = export_batch_zip({"good/1": good, "bad": bad}, tmp_path / "b.zip")
    with zipfile.ZipFile(p) as zf:
        assert set(zf.namelist()) == {"good_1.xlsx", "bad.xlsx", "summary_peaks.csv"}
        rows = list(csv.DictReader(zf.read("summary_peaks.csv").decode().splitlines()))
    assert [r["sample"] for r in rows] == ["good/1"] and float(rows[0]["R_peak"]) == 3.0


def test_xlsx_nan_resolution_cells_written_blank(tmp_path):
    wt = make_fixture()
    res = [
        ResolutionInfo(
            r_coord=1.0,
            sigma_k=0.5,
            sigma_r=float("nan"),
            fwhm_k_left=0.6,
            fwhm_k_right=0.6,
            fwhm_r_left=float("nan"),
            fwhm_r_right=float("nan"),
            uncertainty_product=float("nan"),
            axis_unit="dimensionless",
        )
    ]
    p = export_origin_xlsx(wt, tmp_path / "funke.xlsx", resolution_points=res)
    with zipfile.ZipFile(p) as zf:
        for nm in zf.namelist():
            if nm.startswith("xl/worksheets/"):
                assert ">nan<" not in zf.read(nm).decode("utf-8", errors="ignore").lower()
    wb = load_workbook(p)
    rows = list(wb["Metadata_Resolution"].iter_rows(values_only=True))
    assert rows[-1][3] is None  # sigma_r blank, not NaN
