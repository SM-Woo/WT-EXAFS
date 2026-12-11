//! ASCII / Larix / Athena / FEFF parity tests (mirrors tests/test_io_ascii_larix.py + test_io_feff.py).
mod common;

use base64::Engine as _;
use common::gzip;
use serde_json::{json, Value};
use wtexafs_io::{
    assess_axis_quality, is_feff_dat_bytes, list_athena_prj_groups_bytes, list_larix_groups_bytes,
    load_ascii_spectra_bytes, load_athena_prj_spectra_bytes, load_feff_path_bytes,
    load_larix_spectra_bytes, preview_ascii_bytes, IoError,
};

fn arange(a: f64, b: f64, step: f64) -> Vec<f64> {
    let n = ((b - a) / step).ceil() as usize;
    (0..n).map(|i| a + step * i as f64).collect()
}

fn ids(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn close(a: &[f64], b: &[f64], rtol: f64) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= rtol * y.abs() + 1e-12, "{x} vs {y}");
    }
}

// --------------------------------------------------------------------------- axis quality

#[test]
fn axis_quality_uniform_and_defects() {
    let q = assess_axis_quality(&(0..=300).map(|i| i as f64 * 0.05).collect::<Vec<_>>());
    assert!(q.is_uniform && q.is_monotonic_increasing && q.warnings.is_empty());
    let mut k = arange(2.0, 8.0, 0.05);
    k.extend(arange(3.0, 9.0, 0.05)); // concatenated multi-scan
    let q = assess_axis_quality(&k);
    assert!(!q.is_monotonic_increasing && !q.is_uniform);
    assert!(q.warnings.iter().any(|w| w.contains("NOT sorted")));
    let q = assess_axis_quality(&[1.0, 1.1, 1.2, 1.2, 2.5, 2.6, f64::NAN, 2.7, 2.8, 2.9]);
    assert!(q.has_non_finite && q.duplicate_count == 1 && !q.large_gap_indices.is_empty());
    let empty = assess_axis_quality(&[f64::NAN]);
    assert!(empty.warnings.iter().any(|w| w == "No finite k values."));
}

// --------------------------------------------------------------------------- ASCII

#[test]
fn hama_test_spectrum_nonuniform() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Reference tool/HAMA_WT-EXAFS/testSpectrum.TXT");
    let data = std::fs::read(path).expect("HAMA reference file");
    let specs = load_ascii_spectra_bytes("testSpectrum.TXT", &data, 0, None, None, None).unwrap();
    assert_eq!(specs.len(), 1);
    let s = &specs[0];
    assert_eq!(s.k.len(), 244);
    assert!((s.k[0] - 1.28985).abs() < 1e-12 && (s.y[0] - 0.69073).abs() < 1e-12);
    let q = s.axis_quality.as_ref().unwrap();
    assert!(q.is_monotonic_increasing && !q.is_uniform && q.max_relative_dk_dev > 0.1);
    assert!(q.warnings.iter().any(|w| w.contains("Non-uniform")));
    assert_eq!(s.w_in, 0.0);
    assert_eq!(s.metadata["w_in_source"], "default");
    assert_eq!(s.source_hash.as_ref().unwrap().len(), 64);
    assert_eq!(s.name, "testSpectrum");
    assert_eq!(preview_ascii_bytes("testSpectrum.TXT", &data, 5).unwrap().n_columns, 2);
}

#[test]
fn chik3_extension_prevents_double_weighting() {
    let k = arange(2.0, 12.0, 0.05);
    let chi: Vec<f64> = k.iter().map(|x| (5.0 * x).sin() * (-0.01 * x * x).exp()).collect();
    let mut text = String::from("# k y\n");
    for (x, c) in k.iter().zip(&chi) {
        text.push_str(&format!("{:.10e} {:.10e}\n", x, c * x.powi(3)));
    }
    let specs = load_ascii_spectra_bytes("sample.chik3", text.as_bytes(), 0, None, None, None).unwrap();
    let s = &specs[0];
    assert_eq!(s.w_in, 3.0);
    assert_eq!(s.metadata["w_in_source"], "extension_hint");
    let (_, y3) = s.weighted(3.0).unwrap();
    close(&y3, &k.iter().zip(&chi).map(|(x, c)| c * x.powi(3)).collect::<Vec<_>>(), 1e-9); // no k^6
    let (_, y2) = s.weighted(2.0).unwrap();
    close(&y2, &k.iter().zip(&chi).map(|(x, c)| c * x.powi(2)).collect::<Vec<_>>(), 1e-9);
    // explicit w_in wins over the extension
    let s0 = &load_ascii_spectra_bytes("sample.chik3", text.as_bytes(), 0, None, None, Some(0.0)).unwrap()[0];
    assert_eq!(s0.w_in, 0.0);
    assert_eq!(s0.metadata["w_in_source"], "explicit");
}

#[test]
fn header_weight_and_athena_chi() {
    let mut text = String::from("# Athena chi\n#------\n#  k chi*k^2 window\n");
    for x in arange(0.0, 10.0, 0.05) {
        text.push_str(&format!("{x:.4} {:.6e} 1.0\n", x * x * x.sin()));
    }
    let s = &load_ascii_spectra_bytes("a.chi", text.as_bytes(), 0, None, None, None).unwrap()[0];
    assert_eq!(s.column_name.as_deref(), Some("chi*k^2"));
    assert_eq!(s.w_in, 2.0);
    assert_eq!(s.metadata["w_in_source"], "header");
    assert_eq!(s.metadata["header_w_hint"], 2.0);
    assert_eq!(s.metadata["extension_w_hint"], 0.0);
}

#[test]
fn csv_with_header_and_explicit_columns() {
    let data = b"k,chi,other\n1,0.1,5\n2,0.2,6\n3,0.3,7\n";
    let specs = load_ascii_spectra_bytes("d.csv", data, 0, None, None, None).unwrap();
    assert_eq!(specs.iter().map(|s| s.column_name.clone().unwrap()).collect::<Vec<_>>(), vec!["chi"]);
    assert_eq!(specs[0].w_in, 0.0);
    assert_eq!(specs[0].metadata["delimiter"], ",");
    assert_eq!(specs[0].metadata["format"], "csv");
    let two = load_ascii_spectra_bytes("d.csv", data, 0, Some(&[1, 2]), None, None).unwrap();
    assert_eq!(two.len(), 2);
    assert_eq!(two[1].name, "d:other");
    assert!(load_ascii_spectra_bytes("d.csv", data, 5, None, None, None).is_err());
    assert!(load_ascii_spectra_bytes("d.csv", data, 0, Some(&[0]), None, None).is_err());
}

#[test]
fn xdi_energy_rejected_and_k_accepted() {
    let e = b"# XDI/1.0\n# Column.1: energy eV\n# Column.2: mu\n#----\n# energy mu\n7000 0.1\n7001 0.2\n";
    let err = load_ascii_spectra_bytes("e.xdi", e, 0, None, None, None).unwrap_err();
    assert!(matches!(err, IoError::Value(_)) && err.to_string().contains("AUTOBK"));
    let kx = b"# XDI/1.0\n# Column.1: k inverse Angstrom\n# Column.2: chi\n#----\n2.0 0.1\n2.05 0.2\n2.1 0.3\n";
    let s = &load_ascii_spectra_bytes("k.xdi", kx, 0, None, None, None).unwrap()[0];
    assert_eq!(s.metadata["format"], "xdi");
    assert_eq!(s.w_in, 0.0);
    assert_eq!(s.k.len(), 3);
    let p = preview_ascii_bytes("k.xdi", kx, 50).unwrap();
    assert!(p.is_xdi);
    let pj = serde_json::to_value(&p).unwrap();
    assert_eq!(pj["xdi_columns"]["1"], json!({"name": "k", "units": "inverse Angstrom"}));
}

#[test]
fn ascii_comma_in_header_trailing_comma_and_k1_header() {
    let s1 = &load_ascii_spectra_bytes("hdr_comma.txt", b"Sample Fe, 300K\nk chi*k\n1.0 0.1\n2.0 0.2\n3.0 0.3\n", 0, None, None, None)
        .unwrap()[0];
    assert_eq!(s1.k.len(), 3);
    assert_eq!(s1.w_in, 1.0);
    assert_eq!(s1.metadata["w_in_source"], "header");
    let s2 = &load_ascii_spectra_bytes("trailing.csv", b",,,\nk,chik,\n1.0,0.1,\n2.0,0.2,\n3.0,0.3,\n", 0, None, None, None)
        .unwrap()[0];
    assert_eq!(s2.k.len(), 3);
    assert_eq!(s2.w_in, 1.0);
    assert!(s2.y.iter().all(|v| v.is_finite()));
}

#[test]
fn fortran_exponents_skip_rows_and_preview_contract() {
    let data = b"junk line 1\njunk line 2\nk  k^2*chi\n1.0D+00 1.0d-01\n2.0D+00 2.0d-01\n3.0 0.3\n4.0 0.4 9.9\n";
    let specs = load_ascii_spectra_bytes("f.dat", data, 0, None, Some(2), None).unwrap();
    let s = &specs[0];
    assert_eq!(s.k, vec![1.0, 2.0, 3.0]);
    assert_eq!(s.y, vec![0.1, 0.2, 0.3]);
    assert_eq!(s.w_in, 2.0);
    assert_eq!(s.metadata["skipped_rows"], 1);
    assert_eq!(s.metadata["header_comments"], json!(["junk line 1", "junk line 2"]));
    let p = serde_json::to_value(preview_ascii_bytes("dir/f.chik2", data, 2).unwrap()).unwrap();
    for key in [
        "path", "lines", "delimiter", "column_names", "names_from_header", "n_columns", "n_data_rows",
        "first_data_line", "skipped_rows", "is_xdi", "xdi_columns", "suggested_k_col", "extension_w_hint",
        "w_in_hint",
    ] {
        assert!(p.get(key).is_some(), "preview missing {key}");
    }
    assert_eq!(p["path"], "f.chik2");
    assert_eq!(p["lines"].as_array().unwrap().len(), 2);
    assert_eq!(p["extension_w_hint"], 2.0);
    assert_eq!(p["w_in_hint"], 2.0);
    assert_eq!(p["delimiter"], Value::Null);
    assert!(load_ascii_spectra_bytes("x.txt", b"# only\n# comments\n", 0, None, None, None).is_err());
}

// --------------------------------------------------------------------------- Larix

fn arr(a: &[f64], b64: bool) -> Value {
    let val = if b64 {
        json!(base64::engine::general_purpose::STANDARD.encode(a.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()))
    } else {
        json!(a)
    };
    json!({"__class__": "Array", "__shape__": [a.len()], "__dtype__": "float64", "value": val})
}

fn larix_legacy() -> (Vec<u8>, Vec<f64>, Vec<f64>) {
    let k = arange(0.0, 14.0, 0.05);
    let chi: Vec<f64> = k.iter().map(|x| (5.0 * x).sin() * (-0.02 * x * x).exp()).collect();
    let e = common::linspace(7000.0, 7800.0, 50);
    let ones = vec![1.0; 50];
    let doc = json!({
        "session_version": "1.0",
        "groups": {
            "fe_foil": {"__class__": "Group", "__name__": "fe_foil", "label": "Fe foil",
                        "energy": arr(&e, false), "mu": arr(&ones, false),
                        "k": arr(&k, true), "chi": arr(&chi, false), "kweight": 2, "e0": 7112.0},
            "raw_only": {"__class__": "Group", "__name__": "raw_only", "label": "raw scan",
                         "energy": arr(&e, false), "mu": arr(&ones, false)},
        }
    });
    (gzip(doc.to_string().as_bytes()), k, chi)
}

#[test]
fn larix_groups_and_load() {
    let (data, k, chi) = larix_legacy();
    let groups = list_larix_groups_bytes("s.larix", &data).unwrap();
    let fe = groups.iter().find(|g| g.label == "Fe foil").unwrap();
    let raw = groups.iter().find(|g| g.label == "raw scan").unwrap();
    assert!(fe.has_chi && !raw.has_chi && raw.has_mu);
    assert_eq!(fe.group_id, "groups/fe_foil");
    let specs = load_larix_spectra_bytes("s.larix", &data, None).unwrap();
    assert_eq!(specs.len(), 1);
    let s = &specs[0];
    assert_eq!(s.k, k);
    assert_eq!(s.y, chi);
    assert_eq!(s.w_in, 0.0); // stored kweight=2 must NOT be treated as applied
    assert_eq!(s.metadata["stored_kweight_setting"], 2);
    assert_eq!(s.e0, Some(7112.0));
    assert_eq!(s.metadata["skipped_mu_only_groups"], json!(["raw scan"]));
    let err = load_larix_spectra_bytes("s.larix", &data, Some(&ids(&["raw scan"]))).unwrap_err();
    assert!(err.to_string().contains("AUTOBK"));
    assert_eq!(load_larix_spectra_bytes("s.larix", &data, Some(&ids(&["groups/fe_foil"]))).unwrap()[0].name, "Fe foil");
    let missing = load_larix_spectra_bytes("s.larix", &data, Some(&ids(&["nope"]))).unwrap_err();
    assert!(matches!(missing, IoError::Key(_)));
}

#[test]
fn larix_mu_only_file_raises() {
    let doc = json!({"g": {"__class__": "Group", "energy": arr(&[1.0, 2.0, 3.0], false), "mu": arr(&[1.0, 2.0, 3.0], false)}});
    let err = load_larix_spectra_bytes("mu.larix", &gzip(doc.to_string().as_bytes()), None).unwrap_err();
    assert!(err.to_string().contains("Larix/Athena"));
}

fn b64arr(a: &[f64]) -> Value {
    let inner = json!({
        "_type_": "b64ndarray", "shape": [a.len()], "dtype": "<f8",
        "value": base64::engine::general_purpose::STANDARD.encode(a.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()),
    });
    json!({"__class__": "b64ndarray", "__value__": inner.to_string()})
}

#[test]
fn larix_real_sectioned_b64ndarray_format() {
    let k = common::linspace(0.0, 14.0, 281);
    let chi: Vec<f64> = k.iter().map(|x| (4.0 * x).sin() * (-0.02 * x * x).exp()).collect();
    let g1 = json!({"__class__": "Group", "k": b64arr(&k), "chi": b64arr(&chi), "e0": 7112.0, "filename": "Fe.dat"});
    let g2 = json!({"__class__": "Group", "energy": b64arr(&common::linspace(7000.0, 7800.0, 50)), "mu": b64arr(&[1.0; 50])});
    // Hand-written to keep insertion order ("Fe Sample 300K" before "Fe Raw").
    let xasg = r#"{"__class__": "Dict", "Fe Sample 300K": "fe_s1", "Fe Raw": "fe_raw"}"#;
    let text = [
        "##LARIX: 2.0", "##<Configuration>", "##date: 2026-12-09", "##</Configuration>", "##<Symbols>",
        "<:_xasgroups:>", xasg, "<:fe_s1:>", &g1.to_string(), "<:fe_raw:>", &g2.to_string(), "##</Symbols>",
    ]
    .join("\n");
    let data = gzip(text.as_bytes());
    let groups = list_larix_groups_bytes("real_session.larix", &data).unwrap();
    assert_eq!(groups.iter().map(|g| g.label.as_str()).collect::<Vec<_>>(), vec!["Fe Sample 300K", "Fe Raw"]);
    assert!(groups[0].has_chi && !groups[1].has_chi);
    let specs = load_larix_spectra_bytes("real_session.larix", &data, None).unwrap();
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].name, "Fe Sample 300K");
    assert_eq!(specs[0].k, k);
    assert_eq!(specs[0].y, chi);
    assert_eq!(specs[0].e0, Some(7112.0));
    // Plain (non-gzip) text works too.
    assert_eq!(list_larix_groups_bytes("plain.larix", text.as_bytes()).unwrap().len(), 2);
}

#[test]
fn larix_bool_list_ignored_and_prj_datatype_chi() {
    let doc = json!({"groups": {"g1": {"__class__": "Group", "label": "G1",
        "k": arr(&[1.0, 2.0, 3.0], false), "chi": arr(&[0.1, 0.2, 0.3], false),
        "flags": [true, false, true], "e0": true}}});
    let data = gzip(doc.to_string().as_bytes());
    let g = &list_larix_groups_bytes("b.larix", &data).unwrap()[0];
    assert!(!g.arrays.contains(&"flags".to_string()));
    assert_eq!(load_larix_spectra_bytes("b.larix", &data, None).unwrap()[0].e0, None);

    let prj = "$old_group = 'g1';\n@args = ('label','dt chi','is_chi','0','datatype','chi');\n\
               @x = ('1.0','2.0','3.0');\n@y = ('0.1','0.2','0.3');\n";
    let sp = &load_athena_prj_spectra_bytes("dt.prj", &gzip(prj.as_bytes()), None).unwrap()[0];
    assert_eq!(sp.name, "dt chi");
    assert_eq!(sp.k.len(), 3);
}

#[test]
fn athena_prj() {
    let k = arange(0.0, 3.0, 0.5);
    let q = |v: &[f64]| v.iter().map(|x| format!("'{x:?}'")).collect::<Vec<_>>().join(",");
    let prj = format!(
        "# Athena project file -- Demeter version 0.9.26\n\
         $old_group = 'aaaa';\n@args = ('label','chi group','is_chi','1','is_xmu','0');\n\
         @x = ({});\n@y = ({});\n[record] = 1;\n\
         $old_group = 'bbbb';\n@args = ('label','mu group','is_xmu','1');\n\
         @x = ('7000','7001','7002');\n@y = ('0.1','0.2','0.3');\n[record] = 2;\n",
        q(&k),
        q(&k.iter().map(|x| 2.0 * x).collect::<Vec<_>>())
    );
    let data = gzip(prj.as_bytes());
    let g = list_athena_prj_groups_bytes("p.prj", &data).unwrap();
    assert!(g.iter().find(|x| x.label == "chi group").unwrap().has_chi);
    assert!(g.iter().find(|x| x.label == "mu group").unwrap().has_mu);
    let specs = load_athena_prj_spectra_bytes("p.prj", &data, None).unwrap();
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].k, k);
    assert_eq!(specs[0].y, k.iter().map(|x| 2.0 * x).collect::<Vec<_>>());
    assert_eq!(specs[0].group_id.as_deref(), Some("aaaa"));
    let err = load_athena_prj_spectra_bytes("p.prj", &data, Some(&ids(&["mu group"]))).unwrap_err();
    assert!(err.to_string().contains("AUTOBK"));
    assert!(matches!(load_athena_prj_spectra_bytes("p.prj", &data, Some(&ids(&["zzz"]))), Err(IoError::Key(_))));
}

// --------------------------------------------------------------------------- FEFF

const FEFF6: &str = " Cu metal fcc a=3.6032                                  Feff 6L.02  potph 4.12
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
";

#[test]
fn feff6_path_parsing() {
    let k = common::linspace(0.0, 20.0, 40);
    let mut text = FEFF6.to_string();
    for a in &k {
        text.push_str(&format!(
            "{a:7.3} {:11.4E} {:11.4E} {:11.4E} {:11.4E} {:11.4E} {:11.4E}\n",
            2.0 - 0.1 * a, 0.5 + 0.01 * a, -0.2 * a, 0.9, 5.0 + a, a + 0.01
        ));
    }
    assert!(is_feff_dat_bytes(text.as_bytes()));
    let p = load_feff_path_bytes("feff0001.dat", text.as_bytes()).unwrap();
    for (x, y) in p.k.iter().zip(&k) {
        assert!((x - y).abs() < 5e-4);
    }
    assert!((p.r_eff - 2.5478).abs() < 1e-12 && p.degeneracy == 12.0);
    assert_eq!(p.metadata["nleg"], 2);
    assert_eq!(p.feff_version, "6L.02");
    assert_eq!((p.absorber.as_str(), p.scatterer.as_str()), ("Cu", "Cu"));
    assert!((p.real_2phc[0] - 2.0).abs() < 1e-9 && (p.lam[39] - 25.0).abs() < 1e-9);
    close(&p.effective_amplitude(), &p.mag_feff.iter().map(|m| m * 0.9).collect::<Vec<_>>(), 1e-12);
    assert_eq!(p.source_hash.as_ref().unwrap().len(), 64);
    assert_eq!(p.metadata["n_points"], 40);
}

#[test]
fn generic_dat_is_not_feff() {
    let data = b"# k chi\n1 2\n3 4\n";
    assert!(!is_feff_dat_bytes(data));
    assert!(load_feff_path_bytes("data.dat", data).unwrap_err().to_string().contains("not a feffNNNN"));
}

#[test]
fn feff_nonmonotonic_rejected() {
    let text = format!("{FEFF6}0.0 1 1 1 1 1 1\n1.0 1 1 1 1 1 1\n0.5 1 1 1 1 1 1\n");
    assert!(load_feff_path_bytes("feff0002.dat", text.as_bytes()).unwrap_err().to_string().contains("strictly increasing"));
}

#[test]
fn feff8_atom_table_uppercase_nleg_and_lowercase_d() {
    let feff8 = " Fe2O3 Feff 8.40
  2  6.000  1.9450  3.1000  -5.0 NLEG, deg, reff, rnrmav, edge
     x        y        z   ipot  label   rleg   beta   eta
  0.0000   0.0000   0.0000  0    Fe     0.000  0.000  0.000
  1.9450   0.0000   0.0000  1    O      1.945  0.000  0.000
  k  real[2*phc]  mag[feff]  phase[feff]  red factor  lambda  real[p]
  0.000  1.0d+00  5.0d-01  0.0d+00  9.0d-01  5.0d+00  1.0d-02
  1.000  9.0d-01  6.0d-01 -1.0d-01  9.0d-01  6.0d+00  1.0d+00
";
    assert!(is_feff_dat_bytes(feff8.as_bytes()));
    let p = load_feff_path_bytes("feff0008.dat", feff8.as_bytes()).unwrap();
    assert_eq!((p.absorber.as_str(), p.scatterer.as_str()), ("Fe", "O"));
    assert!((p.r_eff - 1.945).abs() < 1e-12 && p.degeneracy == 6.0);
    assert!((p.mag_feff[0] - 0.5).abs() < 1e-12);
    assert_eq!(p.feff_version, "8.40");
}
