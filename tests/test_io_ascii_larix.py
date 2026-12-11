import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from wtexafs.io.ascii import assess_axis_quality, load_ascii_spectra, preview_ascii_file
from wtexafs.io.larix import (
    list_athena_prj_groups,
    list_larix_groups,
    load_athena_prj_spectra,
    load_larix_spectra,
)

HAMA = Path(__file__).resolve().parents[1] / "Reference tool" / "HAMA_WT-EXAFS" / "testSpectrum.TXT"


def test_axis_quality_uniform_and_defects():
    q = assess_axis_quality(np.arange(0, 15.0001, 0.05))
    assert q.is_uniform and q.is_monotonic_increasing and not q.warnings
    k = np.r_[np.arange(2, 8, 0.05), np.arange(3, 9, 0.05)]  # concatenated multi-scan
    q = assess_axis_quality(k)
    assert not q.is_monotonic_increasing and not q.is_uniform
    assert any("NOT sorted" in w for w in q.warnings)
    q = assess_axis_quality(np.array([1, 1.1, 1.2, 1.2, 2.5, 2.6, np.nan, 2.7, 2.8, 2.9]))
    assert q.has_non_finite and q.duplicate_count == 1 and q.large_gap_indices


@pytest.mark.skipif(not HAMA.exists(), reason="reference file missing")
def test_hama_test_spectrum_nonuniform():
    specs = load_ascii_spectra(HAMA)
    assert len(specs) == 1
    s = specs[0]
    assert s.k.size == 244 and s.k[0] == pytest.approx(1.28985) and s.y[0] == pytest.approx(0.69073)
    q = s.axis_quality
    assert q.is_monotonic_increasing and not q.is_uniform and q.max_relative_dk_dev > 0.1
    assert any("Non-uniform" in w for w in q.warnings)
    assert s.w_in == 0.0 and s.metadata["w_in_source"] == "default"
    assert len(s.source_hash) == 64
    assert preview_ascii_file(HAMA, max_lines=5)["n_columns"] == 2


def test_chik3_extension_prevents_double_weighting(tmp_path):
    k = np.arange(2, 12, 0.05)
    chi = np.sin(2 * 2.5 * k) * np.exp(-0.01 * k**2)
    f = tmp_path / "sample.chik3"
    np.savetxt(f, np.c_[k, chi * k**3], header="k y", fmt="%.10e")
    (s,) = load_ascii_spectra(f)
    assert s.w_in == 3.0 and s.metadata["w_in_source"] == "extension_hint"
    _, y = s.weighted(3.0)
    np.testing.assert_allclose(y, chi * k**3, rtol=1e-9)  # no k^6
    _, y2 = s.weighted(2.0)
    np.testing.assert_allclose(y2, chi * k**2, rtol=1e-9)
    # explicit w_in wins over the extension
    (s0,) = load_ascii_spectra(f, w_in=0.0)
    assert s0.w_in == 0.0 and s0.metadata["w_in_source"] == "explicit"


def test_header_weight_and_athena_chi(tmp_path):
    f = tmp_path / "a.chi"
    k = np.arange(0, 10, 0.05)
    f.write_text("# Athena chi\n#------\n#  k chi*k^2 window\n"
                 + "\n".join(f"{a:.4f} {b:.6e} 1.0" for a, b in zip(k, k**2 * np.sin(k))))
    (s,) = load_ascii_spectra(f)
    assert s.column_name == "chi*k^2" and s.w_in == 2.0 and s.metadata["w_in_source"] == "header"


def test_csv_with_header(tmp_path):
    f = tmp_path / "d.csv"
    f.write_text("k,chi,other\n1,0.1,5\n2,0.2,6\n3,0.3,7\n")
    specs = load_ascii_spectra(f)
    assert [s.column_name for s in specs] == ["chi"]
    assert specs[0].w_in == 0.0 and specs[0].metadata["delimiter"] == ","
    assert len(load_ascii_spectra(f, y_cols=[1, 2])) == 2


def test_xdi_energy_rejected_and_k_accepted(tmp_path):
    e = tmp_path / "e.xdi"
    e.write_text("# XDI/1.0\n# Column.1: energy eV\n# Column.2: mu\n#----\n# energy mu\n"
                 "7000 0.1\n7001 0.2\n")
    with pytest.raises(ValueError, match="AUTOBK"):
        load_ascii_spectra(e)
    kx = tmp_path / "k.xdi"
    kx.write_text("# XDI/1.0\n# Column.1: k inverse Angstrom\n# Column.2: chi\n#----\n"
                  "2.0 0.1\n2.05 0.2\n2.1 0.3\n")
    (s,) = load_ascii_spectra(kx)
    assert s.metadata["format"] == "xdi" and s.w_in == 0.0 and s.k.size == 3


def _arr(a, b64=False):
    a = np.asarray(a, dtype=np.float64)
    val = base64.b64encode(a.tobytes()).decode() if b64 else a.tolist()
    return {"__class__": "Array", "__shape__": list(a.shape), "__dtype__": "float64", "value": val}


def _write_larix(path):
    k = np.arange(0, 14, 0.05)
    chi = np.sin(5 * k) * np.exp(-0.02 * k**2)
    doc = {
        "session_version": "1.0",
        "groups": {
            "fe_foil": {"__class__": "Group", "__name__": "fe_foil", "label": "Fe foil",
                        "energy": _arr(np.linspace(7000, 7800, 50)), "mu": _arr(np.ones(50)),
                        "k": _arr(k, b64=True), "chi": _arr(chi), "kweight": 2, "e0": 7112.0},
            "raw_only": {"__class__": "Group", "__name__": "raw_only", "label": "raw scan",
                         "energy": _arr(np.linspace(7000, 7800, 50)), "mu": _arr(np.ones(50))},
        },
    }
    path.write_bytes(gzip.compress(json.dumps(doc).encode()))
    return k, chi


def test_larix_groups_and_load(tmp_path):
    f = tmp_path / "s.larix"
    k, chi = _write_larix(f)
    groups = {g["label"]: g for g in list_larix_groups(f)}
    assert groups["Fe foil"]["has_chi"] and not groups["raw scan"]["has_chi"]
    assert groups["raw scan"]["has_mu"]
    specs = load_larix_spectra(f)
    assert len(specs) == 1
    s = specs[0]
    np.testing.assert_array_equal(s.k, k)
    np.testing.assert_array_equal(s.y, chi)
    assert s.w_in == 0.0  # stored kweight=2 must NOT be treated as applied
    assert s.metadata["stored_kweight_setting"] == 2 and s.e0 == 7112.0
    assert s.metadata["skipped_mu_only_groups"] == ["raw scan"]
    with pytest.raises(ValueError, match="AUTOBK"):
        load_larix_spectra(f, group_ids=["raw scan"])
    assert load_larix_spectra(f, group_ids=["groups/fe_foil"])[0].name == "Fe foil"


def test_larix_mu_only_file_raises(tmp_path):
    f = tmp_path / "mu.larix"
    doc = {"g": {"__class__": "Group", "energy": _arr([1, 2, 3]), "mu": _arr([1, 2, 3])}}
    f.write_bytes(gzip.compress(json.dumps(doc).encode()))
    with pytest.raises(ValueError, match="Larix/Athena"):
        load_larix_spectra(f)


def test_athena_prj(tmp_path):
    k = np.arange(0, 3, 0.5)
    prj = (
        "# Athena project file -- Demeter version 0.9.26\n"
        "$old_group = 'aaaa';\n@args = ('label','chi group','is_chi','1','is_xmu','0');\n"
        f"@x = ({','.join(repr(str(v)) for v in k)});\n@y = ({','.join(repr(str(v)) for v in k * 2)});\n"
        "[record] = 1;\n"
        "$old_group = 'bbbb';\n@args = ('label','mu group','is_xmu','1');\n"
        "@x = ('7000','7001','7002');\n@y = ('0.1','0.2','0.3');\n[record] = 2;\n"
    )
    f = tmp_path / "p.prj"
    f.write_bytes(gzip.compress(prj.encode()))
    g = {x["label"]: x for x in list_athena_prj_groups(f)}
    assert g["chi group"]["has_chi"] and g["mu group"]["has_mu"]
    (s,) = load_athena_prj_spectra(f)
    np.testing.assert_allclose(s.k, k)
    np.testing.assert_allclose(s.y, 2 * k)
    with pytest.raises(ValueError, match="AUTOBK"):
        load_athena_prj_spectra(f, group_ids=["mu group"])


def test_larix_real_sectioned_b64ndarray_format(tmp_path):
    """Verify real Larch ``##LARIX: 2.0`` sectioned format with ``b64ndarray`` and ``_xasgroups``."""
    k = np.linspace(0.0, 14.0, 281)
    chi = np.sin(4.0 * k) * np.exp(-0.02 * k**2)

    def b64arr(arr: np.ndarray) -> dict:
        inner = {
            "_type_": "b64ndarray",
            "shape": list(arr.shape),
            "dtype": "<f8",
            "value": base64.b64encode(arr.astype("<f8").tobytes()).decode(),
        }
        return {"__class__": "b64ndarray", "__value__": json.dumps(inner)}

    g1 = {"__class__": "Group", "k": b64arr(k), "chi": b64arr(chi), "e0": 7112.0, "filename": "Fe.dat"}
    g2 = {"__class__": "Group", "energy": b64arr(np.linspace(7000, 7800, 50)), "mu": b64arr(np.ones(50))}
    xasg = {"__class__": "Dict", "Fe Sample 300K": "fe_s1", "Fe Raw": "fe_raw"}
    text = "\n".join([
        "##LARIX: 2.0",
        "##<Configuration>",
        "##date: 2026-12-09",
        "##</Configuration>",
        "##<Symbols>",
        "<:_xasgroups:>",
        json.dumps(xasg),
        "<:fe_s1:>",
        json.dumps(g1),
        "<:fe_raw:>",
        json.dumps(g2),
        "##</Symbols>",
    ])
    f = tmp_path / "real_session.larix"
    f.write_bytes(gzip.compress(text.encode("utf-8")))
    groups = list_larix_groups(f)
    assert [g["label"] for g in groups] == ["Fe Sample 300K", "Fe Raw"]
    assert groups[0]["has_chi"] and not groups[1]["has_chi"]
    specs = load_larix_spectra(f)
    assert len(specs) == 1
    assert specs[0].name == "Fe Sample 300K"
    np.testing.assert_array_equal(specs[0].k, k)
    np.testing.assert_array_equal(specs[0].y, chi)


def test_ascii_comma_in_header_trailing_comma_and_k1_header(tmp_path):
    f1 = tmp_path / "hdr_comma.txt"
    f1.write_text("Sample Fe, 300K\nk chi*k\n1.0 0.1\n2.0 0.2\n3.0 0.3\n")
    (s1,) = load_ascii_spectra(f1)
    assert s1.k.size == 3 and s1.w_in == 1.0 and s1.metadata["w_in_source"] == "header"

    f2 = tmp_path / "trailing.csv"
    f2.write_text(",,,\nk,chik,\n1.0,0.1,\n2.0,0.2,\n3.0,0.3,\n")
    (s2,) = load_ascii_spectra(f2)
    assert s2.k.size == 3 and s2.w_in == 1.0 and np.all(np.isfinite(s2.y))


def test_larix_bool_list_ignored_and_prj_datatype_chi(tmp_path):
    f_l = tmp_path / "b.larix"
    doc = {
        "groups": {
            "g1": {
                "__class__": "Group",
                "label": "G1",
                "k": _arr([1.0, 2.0, 3.0]),
                "chi": _arr([0.1, 0.2, 0.3]),
                "flags": [True, False, True],
                "e0": True,
            }
        }
    }
    f_l.write_bytes(gzip.compress(json.dumps(doc).encode()))
    g = list_larix_groups(f_l)[0]
    assert "flags" not in g["arrays"]
    (s,) = load_larix_spectra(f_l)
    assert s.e0 is None

    f_p = tmp_path / "dt.prj"
    prj = (
        "$old_group = 'g1';\n"
        "@args = ('label','dt chi','is_chi','0','datatype','chi');\n"
        "@x = ('1.0','2.0','3.0');\n@y = ('0.1','0.2','0.3');\n"
    )
    f_p.write_bytes(gzip.compress(prj.encode()))
    (sp,) = load_athena_prj_spectra(f_p)
    assert sp.name == "dt chi" and sp.k.size == 3
