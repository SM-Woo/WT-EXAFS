import gzip
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from openpyxl import load_workbook  # noqa: E402

from app.backend.main import app  # noqa: E402
from app.backend.session_store import HAMA_TEST_SPECTRUM  # noqa: E402

client = TestClient(app)

FAST = {"n_r": 40, "r_min": 0.5, "r_max": 5.0, "k_min": 2.0, "k_max": 13.0, "kappa": 6.0}

FEFF6 = """ Cu metal fcc a=3.6032                                  Feff 6L.02  potph 4.12
 Abs   Z=29 Rmt= 1.270 Rnm= 1.416 K  shell
 Pot 1 Z=29 Rmt= 1.270 Rnm= 1.416
 Gam_ch=1.729E+00 H-L exch
 Mu=-5.535E+00 kf=1.892E+00 Vint=-1.588E+01 Rs_int= 2.105
 Path    1      icalc       2
 -----------------------------------------------------------------------
   2  12.000   2.5478   3.8023  -5.53450 nleg, deg, reff, rnrmav(bohr), edge
        x         y         z   pot at#
    0.0000    0.0000    0.0000  0  29 Cu       absorbing atom
    0.0000    1.8016    1.8016  1  29 Cu
    k   real[2*phc]   mag[feff]  phase[feff] red factor   lambda     real[p]@#
"""


def _feff_bytes(n=200):
    rows = "\n".join(
        f"{a:7.3f} {2.0 - 0.1 * a:11.4E} {0.5 + 0.01 * a:11.4E} {-0.2 * a:11.4E} "
        f"{0.9:11.4E} {5 + a:11.4E} {a + 0.01:11.4E}" for a in np.linspace(0.0, 20.0, n))
    return (FEFF6 + rows + "\n").encode()


def _arr(a):
    a = np.asarray(a, dtype=np.float64)
    return {"__class__": "Array", "__shape__": list(a.shape), "__dtype__": "float64",
            "value": a.tolist()}


def _larix_bytes():
    k = np.arange(0, 14, 0.05)
    doc = {"groups": {
        "fe_foil": {"__class__": "Group", "label": "Fe foil", "k": _arr(k),
                    "chi": _arr(np.sin(5 * k) * np.exp(-0.02 * k**2)), "kweight": 2},
        "cu_foil": {"__class__": "Group", "label": "Cu foil", "k": _arr(k),
                    "chi": _arr(np.sin(4 * k) * np.exp(-0.03 * k**2))},
        "raw_only": {"__class__": "Group", "label": "raw scan",
                     "energy": _arr(np.linspace(7000, 7800, 50)), "mu": _arr(np.ones(50))},
    }}
    return gzip.compress(json.dumps(doc).encode())


def _demo():
    r = client.post("/api/data/demo/two-shell")
    assert r.status_code == 200, r.text
    return r.json()["spectrum_id"]


def _wt(sid, **kw):
    r = client.post("/api/compute/wt", json={"spectrum_id": sid, **FAST, **kw})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="module")
def full():
    return _wt(_demo(), resolution_r_points=[1.5, 3.0])


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_cors_preflight_for_vite():
    r = client.options("/api/health", headers={"Origin": "http://localhost:5173",
                                               "Access-Control-Request-Method": "GET"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_demo_two_shell_listed():
    sid = _demo()
    ids = [s["spectrum_id"] for s in client.get("/api/data/spectra").json()["spectra"]]
    assert sid in ids


@pytest.mark.skipif(not HAMA_TEST_SPECTRUM.exists(), reason="HAMA reference data missing")
def test_hama_demo_and_upload():
    d = client.post("/api/data/demo/hama-test").json()
    assert d["axis_quality"]["is_uniform"] is False and d["n_points"] > 100
    data = HAMA_TEST_SPECTRUM.read_bytes()
    p = client.post("/api/data/preview", files={"file": ("testSpectrum.TXT", data)}).json()
    assert len(p["lines"]) == 50 and p["n_columns"] == 2 and "w_in_hint" in p
    u = client.post("/api/data/upload", files={"file": ("testSpectrum.TXT", data)},
                    data={"w_in": "0"}).json()
    (s,) = u["spectra"]
    assert s["w_in"] == 0 and s["w_in_source"] == "explicit"
    assert s["source_path"] == "testSpectrum.TXT"
    assert s["axis_quality"]["dk_max"] >= s["axis_quality"]["dk_min"]
    wt = _wt(s["spectrum_id"], wavelet="cauchy", n_order=40)
    assert wt["peak"] is not None


def test_chik3_double_weighting_protection():
    k = np.arange(1.0, 14.0, 0.05)
    y = k**3 * np.sin(5 * k) * np.exp(-0.02 * k**2)  # already k^3-weighted
    text = "\n".join(f"{a:.5f} {b:.10e}" for a, b in zip(k, y))
    u = client.post("/api/data/upload", files={"file": ("s.chik3", text.encode())}).json()
    (s,) = u["spectra"]
    assert s["w_in"] == 3 and s["w_in_source"] == "extension_hint" and s["warnings"]
    wt = _wt(s["spectrum_id"], w_target=3.0)
    kp, cw = np.array(wt["k_proc"]), np.array(wt["chi_weighted"])
    np.testing.assert_allclose(cw, np.interp(kp, k, y), rtol=0, atol=0.05 * np.abs(y).max())


def test_larix_upload_and_group_selection():
    data = _larix_bytes()
    u = client.post("/api/data/upload", files={"file": ("sess.larix", data)}).json()
    assert u["kind"] == "project" and u["spectra"] == []
    labels = {g["label"]: g for g in u["groups"]}
    assert labels["Fe foil"]["has_chi"] and not labels["raw scan"]["has_chi"]
    u2 = client.post("/api/data/upload", files={"file": ("sess.larix", data)},
                     data={"group_ids": '["Cu foil"]'}).json()
    (s,) = u2["spectra"]
    assert s["name"] == "Cu foil" and s["w_in"] == 0  # stored kweight never treated as applied
    got = client.post("/api/data/load-groups", json={"file_id": u["file_id"]}).json()["spectra"]
    assert {g["name"] for g in got} == {"Fe foil", "Cu foil"}
    bad = client.post("/api/data/load-groups", json={"file_id": u["file_id"], "group_ids": ["raw scan"]})
    assert bad.status_code == 400 and "AUTOBK" in bad.json()["detail"]


def test_compute_wt_morlet_full(full):
    nr, nk = len(full["r"]), len(full["k"])
    assert nr == 40 and np.array(full["magnitude"]).shape == (nr, nk)
    assert full["compute_id"] and len(full["params_hash"]) == 64 and not full["is_preview"]
    for key in ("real", "imag", "phase", "coi_support", "coi_valid"):
        assert len(full[key]) == nr and len(full[key][0]) == nk
    assert any(v is None for row in full["phase"] for v in row)  # NaN -> null
    assert full["ft"]["r"] and full["peak"]["r_peak"] > 0 and full["r_nyquist"] > 0
    assert [r["source"] for r in full["resolutions"]] == ["peak", "user", "user"]
    assert full["resolutions"][1]["sigma_k"] > 0
    assert full["provenance"]["calculation_id"]
    assert full["elapsed_ms"] > 0


def test_compute_wt_preview_not_exportable():
    sid = _demo()
    p = _wt(sid, n_r=200, request_seq=7, preview=True)
    assert p["is_preview"] and p["compute_id"] is None and p["request_seq"] == 7
    assert len(p["r"]) <= 80
    r = client.post("/api/export/npz", json={"compute_id": "wt_doesnotexist"})
    assert r.status_code == 404


def test_compute_wt_cauchy():
    wt = _wt(_demo(), wavelet="cauchy", n_order=40)
    assert wt["peak"] is not None
    assert wt["resolutions"][0]["is_asymmetric"] is True


def test_compute_wt_feff_and_resolution():
    f = client.post("/api/data/feff", files={"file": ("feff0001.dat", _feff_bytes())})
    assert f.status_code == 200, f.text
    meta = f.json()
    assert meta["r_eff"] == pytest.approx(2.5478) and meta["absorber"] == "Cu"
    assert meta["degeneracy"] == 12 and meta["feff_version"] == "6L.02" and meta["k_max"] == 20
    sid = _demo()
    wt = _wt(sid, wavelet="feff_local_filter", feff_id=meta["feff_id"], kappa=10.0, n_r=20)
    assert wt["peak"] is not None and wt["provenance"]["feff_path"]["absorber"] == "Cu"
    # FEFF local filter is excluded from iWT -> clean 400
    r = client.post("/api/compute/iwt", json={"compute_id": wt["compute_id"]})
    assert r.status_code == 400
    res = client.post("/api/compute/resolution", json={
        "r_coord": 2.0, "wavelet": "feff_local_filter", "feff_id": meta["feff_id"]}).json()
    assert res["sigma_k"] > 0


def test_feff_rejects_generic_dat():
    r = client.post("/api/data/feff", files={"file": ("data.dat", b"# k chi\n1 2\n3 4\n")})
    assert r.status_code == 400


def test_resolution_morlet():
    r = client.post("/api/compute/resolution", json={"r_coord": 2.0, "kappa": 6.0}).json()
    assert r["sigma_k"] > 0 and r["sigma_r"] > 0 and r["r_coord"] == 2.0


def test_iwt_full_and_roi(full):
    r = client.post("/api/compute/iwt", json={"compute_id": full["compute_id"]}).json()
    assert r["r_sq"] < 0.05 and r["nrmse"] == pytest.approx(np.sqrt(r["r_sq"]))
    assert len(r["k"]) == len(r["f_reconstructed"]) == len(r["residual"])
    roi = {"shape": "ellipse", "k_min": 3, "k_max": 12, "r_min": 1.0, "r_max": 2.4, "taper_width": 0.2}
    r2 = client.post("/api/compute/iwt", json={"compute_id": full["compute_id"], "roi": roi}).json()
    assert r2["roi_applied"] and r2["r_sq"] > r["r_sq"]
    bad = client.post("/api/compute/iwt", json={"compute_id": full["compute_id"], "params_hash": "x"})
    assert bad.status_code == 409


def test_export_origin_xlsx(full):
    r = client.post("/api/export/origin-xlsx", json={
        "compute_id": full["compute_id"], "params_hash": full["params_hash"], "iwt": True,
        "mask_coi": True, "resolution_r_points": [2.0]})
    assert r.status_code == 200, r.text
    assert ".xlsx" in r.headers["content-disposition"]
    wb = load_workbook(io.BytesIO(r.content))
    assert {"WT_Mag", "WT_XYZ", "k_space", "R_space", "Metadata_Resolution"} <= set(wb.sheetnames)


def test_export_matrix_and_xyz_csv(full):
    r = client.post("/api/export/origin-matrix-csv", json={"compute_id": full["compute_id"]})
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    csv_name = next(n for n in zf.namelist() if n.endswith(".csv"))
    assert any(n.endswith(".meta.json") for n in zf.namelist())
    rows = zf.read(csv_name).decode().splitlines()
    assert len(rows) == len(full["r"]) + 1
    assert float(rows[0].split(",")[1]) == full["k"][0]  # 17 digits round-trip exactly
    plain = client.post("/api/export/origin-xyz-csv",
                        json={"compute_id": full["compute_id"], "as_zip": False})
    assert plain.headers["content-type"].startswith("text/csv")
    assert plain.text.startswith("k,R,Mag,Real,Imag")


def test_export_npz(full):
    r = client.post("/api/export/npz", json={"compute_id": full["compute_id"]})
    z = np.load(io.BytesIO(r.content))
    assert z["w_complex"].dtype == np.complex128
    np.testing.assert_array_equal(np.abs(z["w_complex"]), np.array(full["magnitude"], float))


def test_export_batch_zip():
    ids = [_demo(), _demo()]
    r = client.post("/api/export/batch-zip", json={"spectrum_ids": ids, **FAST})
    assert r.status_code == 200, r.text
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert "summary_peaks.csv" in names and sum(n.endswith(".xlsx") for n in names) == 2


@pytest.mark.parametrize("fmt,magic", [("png", b"\x89PNG"), ("svg", b"<svg"), ("pdf", b"%PDF")])
def test_export_figure(full, fmt, magic):
    r = client.post("/api/export/figure", json={"compute_id": full["compute_id"], "format": fmt,
                                                "iwt": True, "resolution_r_points": [2.5]})
    assert r.status_code == 200, r.text
    assert magic in r.content[:400]


def test_bad_params_are_400():
    r = client.post("/api/compute/wt", json={"spectrum_id": _demo(), "r_min": 5, "r_max": 1})
    assert r.status_code == 400
    r = client.post("/api/compute/wt", json={"spectrum_id": _demo(), "wavelet": "haar"})
    assert r.status_code == 422
    assert client.post("/api/compute/wt", json={"spectrum_id": "nope"}).status_code == 404


def test_unicode_filename_download_and_nan_k_summary():
    k = np.linspace(1.0, 12.0, 100)
    txt = "\n".join(f"{a:.3f} {np.sin(4 * a):.6f}" for a in k)
    u = client.post("/api/data/upload", files={"file": ("시료1_Fe.chi", txt.encode())})
    assert u.status_code == 200, u.text
    sid = u.json()["spectra"][0]["spectrum_id"]
    wt = _wt(sid)
    r = client.post("/api/export/npz", json={"compute_id": wt["compute_id"]})
    assert r.status_code == 200, r.text
    assert "filename*=UTF-8''" in r.headers["content-disposition"]

    nan_txt = "1.0 0.1\nNaN 0.2\n2.0 0.3\n3.0 0.4\n"
    u_nan = client.post("/api/data/upload", files={"file": ("nan_k.txt", nan_txt.encode())})
    assert u_nan.status_code == 200, u_nan.text
    spec_nan = u_nan.json()["spectra"][0]
    assert spec_nan["k_min"] == pytest.approx(1.0) and spec_nan["k_max"] == pytest.approx(3.0)


def test_feff_export_with_iwt_flag_and_mask_coi_figure():
    f = client.post("/api/data/feff", files={"file": ("feff0001.dat", _feff_bytes())}).json()
    sid = _demo()
    wt = _wt(
        sid,
        wavelet="feff_funke2007",
        feff_id=f["feff_id"],
        axis_basis="dimensionless_scale",
        r_min=0.5,
        r_max=1.5,
        n_r=20,
    )
    # Even if client sends iwt=True, FEFF exports gracefully omit iWT instead of 400
    rx = client.post("/api/export/origin-xlsx", json={"compute_id": wt["compute_id"], "iwt": True})
    assert rx.status_code == 200, rx.text
    rf = client.post(
        "/api/export/figure",
        json={
            "compute_id": wt["compute_id"],
            "iwt": True,
            "mask_coi": True,
            "show_nyquist": False,
            "format": "svg",
        },
    )
    assert rf.status_code == 200 and b"<svg" in rf.content[:500]


def test_missing_project_group_and_bad_gzip_are_400():
    u = client.post("/api/data/upload", files={"file": ("sess.larix", _larix_bytes())}).json()
    r = client.post("/api/data/load-groups", json={"file_id": u["file_id"], "group_ids": ["missing"]})
    assert r.status_code == 400
    bad_gz = client.post("/api/data/upload", files={"file": ("broken.larix", b"\x1f\x8bnot-valid-gzip")})
    assert bad_gz.status_code == 400
