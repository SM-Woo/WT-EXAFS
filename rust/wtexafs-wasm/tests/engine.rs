//! Host-side tests of the serverless engine behind the `#[wasm_bindgen]` exports.
//! WT results are injected as fixtures so these tests do not depend on `wtexafs-core` math.

use num_complex::Complex64;
use serde_json::{json, Value};
use wtexafs_core::{PeakInfo, WTParams, WTResult, WaveletKind};
use wtexafs_wasm::engine;

fn fixture(wavelet: WaveletKind) -> WTResult {
    let k = vec![2.0, 4.0, 9.0];
    let r = vec![1.0, 3.0];
    let w = (0..2).flat_map(|i| (0..3).map(move |j| Complex64::new((100 * i + j) as f64, 0.5))).collect();
    let kp: Vec<f64> = (0..8).map(|i| 2.0 + i as f64).collect();
    WTResult {
        k,
        r,
        w_complex: w,
        coi_support: vec![0.2, 1.0, 1.0, 1.0, 1.0, 1.0],
        coi_taper_support: vec![0.2, 1.0, 1.0, 1.0, 1.0, 1.0],
        coi_valid: vec![false, true, true, true, true, true],
        chi_weighted: kp.iter().map(|x| x.sin() * x * x).collect(),
        window_values: vec![1.0; 8],
        f_signal: kp.iter().map(|x| x.sin() * x * x).collect(),
        k_proc: kp,
        params: WTParams { wavelet, ..WTParams::default() },
        ft: None,
        peak: Some(PeakInfo {
            k_peak: 9.0,
            r_peak: 3.0,
            magnitude: 102.0,
            real: 102.0,
            imag: 0.5,
            phase: Some(0.0),
            coi_support: 1.0,
            on_boundary: false,
            is_tied: false,
        }),
        r_nyquist: Some(31.4),
        delta_r_range: Some(0.22),
        r_axis_unit: "Å".into(),
        r_axis_label: "R' (Å, phase-uncorrected)".into(),
        k_full: None,
        w_full: None,
        q_values: None,
        provenance: json!({"source_hash": "abc123"}),
    }
}

/// Upload a tiny spectrum so exports get a real stem ("demo_..." naming).
fn spectrum_id() -> String {
    let up = engine::upload_data_file("uploads/Fe foil 300K.csv", b"k,chi\n1,0.1\n2,0.2\n3,0.3\n", "").unwrap();
    up["spectra"][0]["spectrum_id"].as_str().unwrap().to_string()
}

#[test]
fn ascii_preview_upload_and_listing() {
    let p = engine::preview_ascii("a.chik2", b"# k chik2\n1 0.1\n2 0.2\n").unwrap();
    assert_eq!(p["n_columns"], 2);
    assert_eq!(p["w_in_hint"], 2.0);
    assert!(engine::preview_ascii("x.larix", b"{}").unwrap_err().contains("ASCII files only"));

    let up = engine::upload_data_file("d.csv", b"k,chi,other\n1,0.1,5\n2,0.2,6\n3,0.3,7\n", r#"{"y_cols":"1,2","w_in":1}"#).unwrap();
    assert_eq!(up["kind"], "ascii");
    let specs = up["spectra"].as_array().unwrap();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0]["w_in"], 1.0);
    assert_eq!(specs[0]["w_in_source"], "explicit");
    assert_eq!(specs[0]["source_path"], "d.csv");
    assert_eq!(specs[0]["k_min"], 1.0);
    assert!(specs[0]["spectrum_id"].as_str().unwrap().starts_with("spec_"));
    let arr = engine::upload_data_file("d.csv", b"k,chi,other\n1,0.1,5\n2,0.2,6\n", r#"{"y_cols":[2]}"#).unwrap();
    assert_eq!(arr["spectra"][0]["column_name"], "other");
    assert!(engine::upload_data_file("x.exe", b"1 2", "").unwrap_err().contains("Unsupported"));

    let hama = engine::load_demo_hama().unwrap();
    assert_eq!(hama["name"], "demo: HAMA testSpectrum");
    assert_eq!(hama["n_points"], 244);
    assert_eq!(hama["axis_quality"]["is_uniform"], false);
    let all = engine::list_spectra();
    assert_eq!(all.as_array().unwrap().len(), 4);
}

#[test]
fn project_upload_then_load_groups() {
    let prj = "$old_group = 'g1';\n@args = ('label','dt chi','datatype','chi');\n@x = ('1.0','2.0','3.0');\n@y = ('0.1','0.2','0.3');\n\
               $old_group = 'g2';\n@args = ('label','mu');\n@x = ('7000','7001');\n@y = ('0.1','0.2');\n";
    let up = engine::upload_data_file("p.prj", prj.as_bytes(), "{}").unwrap();
    assert_eq!(up["kind"], "project");
    assert_eq!(up["groups"].as_array().unwrap().len(), 2);
    assert_eq!(up["spectra"], json!([]));
    let fid = up["file_id"].as_str().unwrap();
    let loaded = engine::load_project_groups(fid, r#"["dt chi"]"#).unwrap();
    assert_eq!(loaded[0]["name"], "dt chi");
    assert_eq!(loaded[0]["format"], "athena_prj");
    assert!(engine::load_project_groups(fid, r#"["mu"]"#).unwrap_err().contains("AUTOBK"));
    assert!(engine::load_project_groups("file_nope", "null").unwrap_err().contains("Unknown file_id"));
    let direct = engine::upload_data_file("p.prj", prj.as_bytes(), r#"{"group_ids":["g1"]}"#).unwrap();
    assert_eq!(direct["spectra"].as_array().unwrap().len(), 1);
}

#[test]
fn feff_upload() {
    let feff8 = " Fe2O3 Feff 8.40
  2  6.000  1.9450  3.1000  -5.0 NLEG, deg, reff, rnrmav, edge
     x        y        z   ipot  label   rleg   beta   eta
  0.0000   0.0000   0.0000  0    Fe     0.000  0.000  0.000
  1.9450   0.0000   0.0000  1    O      1.945  0.000  0.000
  k  real[2*phc]  mag[feff]  phase[feff]  red factor  lambda  real[p]
  0.000  1.0d+00  5.0d-01  0.0d+00  9.0d-01  5.0d+00  1.0d-02
  1.000  9.0d-01  6.0d-01 -1.0d-01  9.0d-01  6.0d+00  1.0d+00
";
    let info = engine::upload_feff_file("feff0008.dat", feff8.as_bytes()).unwrap();
    assert!(info["feff_id"].as_str().unwrap().starts_with("feff_"));
    assert_eq!(info["scatterer"], "O");
    assert_eq!(info["k_max"], 1.0);
    assert_eq!(info["n_points"], 2);
    assert!(engine::upload_feff_file("x.dat", b"# k chi\n1 2\n").unwrap_err().contains("not a feffNNNN"));
}

#[test]
fn exports_from_cached_result() {
    let sid = spectrum_id();
    let (cid, phash) = engine::insert_result(fixture(WaveletKind::Morlet), &sid, None);
    let req = |extra: Value| {
        let mut v = json!({"compute_id": cid, "params_hash": phash});
        v.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        v.to_string()
    };

    let x = engine::export_origin_xlsx(&req(json!({"mask_coi": true}))).unwrap();
    assert_eq!(x.filename, "Fe_foil_300K_morlet.xlsx");
    assert!(x.bytes.starts_with(b"PK"));
    let m = engine::export_origin_matrix_csv(&req(json!({"component": "real", "normalize": true}))).unwrap();
    assert_eq!((m.filename.as_str(), m.mime.as_str()), ("Fe_foil_300K_morlet_matrix_real_norm.zip", "application/zip"));
    let m = engine::export_origin_matrix_csv(&req(json!({"as_zip": false}))).unwrap();
    assert_eq!(m.filename, "Fe_foil_300K_morlet_matrix_magnitude.csv");
    assert!(String::from_utf8(m.bytes).unwrap().starts_with(",2,4,9\r\n1,"));
    let xyz = engine::export_origin_xyz_csv(&req(json!({}))).unwrap();
    assert_eq!(xyz.filename, "Fe_foil_300K_morlet_xyz.zip");
    let npz = engine::export_npz(&req(json!({}))).unwrap();
    assert_eq!(npz.filename, "Fe_foil_300K_morlet.npz");
    let pdf = engine::export_figure_pdf(&req(json!({"cmap": "inferno", "use_fwhm": true, "format": "pdf", "dpi": 600}))).unwrap();
    assert!(pdf.bytes.starts_with(b"%PDF-"));
    assert_eq!((pdf.filename.as_str(), pdf.mime.as_str()), ("Fe_foil_300K_morlet_figure.pdf", "application/pdf"));
    let (name, svg) = engine::export_figure_svg(&req(json!({"component": "phase", "mask_coi": true}))).unwrap();
    assert_eq!(name, "Fe_foil_300K_morlet_figure.svg");
    assert!(svg.contains("<svg") && svg.contains("arg W (rad)"));

    let bad = json!({"compute_id": cid, "params_hash": "nope"}).to_string();
    assert!(engine::export_npz(&bad).unwrap_err().contains("params_hash"));
    let gone = json!({"compute_id": "wt_missing"}).to_string();
    assert!(engine::export_npz(&gone).unwrap_err().contains("never exportable"));
}

#[test]
fn feff_wavelet_iwt_request_is_omitted_not_an_error() {
    let sid = spectrum_id();
    let (cid, phash) = engine::insert_result(fixture(WaveletKind::FeffFunke2007), &sid, None);
    let req = json!({"compute_id": cid, "params_hash": phash, "iwt": true}).to_string();
    let x = engine::export_origin_xlsx(&req).unwrap();
    assert_eq!(x.filename, "Fe_foil_300K_feff_funke2007.xlsx");
    assert!(engine::export_figure_pdf(&req).unwrap().bytes.starts_with(b"%PDF-"));
}

#[test]
fn lru_cap_and_params_hash() {
    let first = engine::insert_result(fixture(WaveletKind::Morlet), "spec_x", None).0;
    for _ in 0..engine::MAX_RESULTS + 5 {
        engine::insert_result(fixture(WaveletKind::Morlet), "spec_x", None);
    }
    assert_eq!(engine::cached_results(), engine::MAX_RESULTS);
    assert!(engine::export_npz(&json!({"compute_id": first}).to_string()).is_err());

    let p = WTParams::default();
    let h = engine::params_hash(&p, "spec_a", None);
    assert_eq!(h.len(), 64);
    assert_eq!(h, engine::params_hash(&p, "spec_a", None));
    assert_ne!(h, engine::params_hash(&p, "spec_b", None));
    assert_ne!(h, engine::params_hash(&WTParams { kappa: 5.0, ..p.clone() }, "spec_a", None));
    assert!(engine::new_id("wt").len() == 15);
}

#[test]
fn request_validation_errors() {
    assert!(engine::compute_wt("{not json").is_err());
    assert!(engine::compute_wt(r#"{"spectrum_id":"spec_missing"}"#).unwrap_err().contains("Unknown spectrum_id"));
    assert!(engine::compute_iwt_route(r#"{"compute_id":"wt_missing"}"#).is_err());
    assert!(engine::export_batch_zip(r#"{"spectrum_ids":[]}"#).is_err());
    assert!(engine::export_batch_zip(r#"{"spectrum_ids":["spec_missing"]}"#).unwrap_err().contains("Unknown spectrum_id"));
}
