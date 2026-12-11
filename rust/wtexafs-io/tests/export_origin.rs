//! OriginPro export parity tests (mirrors tests/test_export_origin.py) on the asymmetric
//! `(2, 4, 9) x (1, 3)` coordinate fixture.
mod common;

use common::{entry, iwt_for, make_fixture, res, unzip};
use num_complex::Complex64;
use std::collections::HashMap;
use wtexafs_io::export_origin::{component_values, s17};
use wtexafs_io::wtexafs_core::WTComponent;
use wtexafs_io::{
    build_metadata, export_batch_zip_bytes, export_lossless_npz_bytes, export_origin_matrix_csv_bytes,
    export_origin_xlsx_bytes, export_origin_xyz_csv_bytes,
};

fn mag(i: usize, j: usize) -> f64 {
    Complex64::new((100 * i + j) as f64, 0.5).norm()
}

fn csv_rows(text: &str) -> Vec<Vec<String>> {
    assert!(text.ends_with("\r\n"), "csv.writer uses CRLF line endings");
    text.split("\r\n").filter(|l| !l.is_empty()).map(|l| l.split(',').map(String::from).collect()).collect()
}

/// Cell value (`<v>` text) of a worksheet XML, `None` when the cell is absent/blank.
fn cell(xml: &str, r: &str) -> Option<String> {
    let start = xml.find(&format!("<c r=\"{r}\""))?;
    let rest = &xml[start..];
    let c = &rest[..rest.find("</c>")?];
    let v0 = c.find("<v>")? + 3;
    Some(c[v0..c.find("</v>")?].to_string())
}

fn shared_strings(files: &[(String, Vec<u8>)]) -> Vec<String> {
    let xml = String::from_utf8(entry(files, "xl/sharedStrings.xml").to_vec()).unwrap();
    xml.split("<si>")
        .skip(1)
        .map(|s| {
            let s = &s[s.find("<t").unwrap()..];
            let s = &s[s.find('>').unwrap() + 1..];
            s[..s.find("</t>").unwrap()]
                .replace("&quot;", "\"")
                .replace("&apos;", "'")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&")
        })
        .collect()
}

fn sheet(files: &[(String, Vec<u8>)], n: usize) -> String {
    String::from_utf8(entry(files, &format!("xl/worksheets/sheet{n}.xml")).to_vec()).unwrap()
}

#[test]
fn matrix_csv_coordinates_and_meta_zip() {
    let wt = make_fixture(true);
    let (bytes, name, mime) = export_origin_matrix_csv_bytes(&wt, WTComponent::Real, false, false, true, "m").unwrap();
    assert_eq!((name.as_str(), mime.as_str()), ("m.zip", "application/zip"));
    let files = unzip(&bytes);
    assert_eq!(files.iter().map(|f| f.0.as_str()).collect::<Vec<_>>(), vec!["m.csv", "m.meta.json"]);
    let rows = csv_rows(std::str::from_utf8(entry(&files, "m.csv")).unwrap());
    assert_eq!(rows[0], vec!["", "2", "4", "9"]);
    assert_eq!(rows[1..].iter().map(|r| r[0].as_str()).collect::<Vec<_>>(), vec!["1", "3"]);
    let at = |kv: &str, rv: &str| -> f64 {
        let j = rows[0].iter().position(|x| x == kv).unwrap();
        let i = rows.iter().position(|r| r[0] == rv).unwrap();
        rows[i][j].parse().unwrap()
    };
    assert_eq!(at("9", "3"), 102.0);
    assert_eq!(at("4", "1"), 1.0);
    let meta: serde_json::Value = serde_json::from_slice(entry(&files, "m.meta.json")).unwrap();
    assert!(meta["convention"].as_str().unwrap().starts_with("Z[i, j] = W(R'_i, b_j)"));
    assert_eq!(meta["source_hash"], "abc123");
    assert_eq!(meta["component"], "real");
    assert_eq!(meta["shape_NR_Nb"], serde_json::json!([2, 3]));
    assert_eq!(meta["k_range"], serde_json::json!([2.0, 9.0]));
    assert_eq!(meta["software"], "wtexafs");
    assert!(meta["exported_utc"].as_str().unwrap().ends_with("+00:00"));
}

#[test]
fn matrix_csv_17_digits_and_coi_blank() {
    let mut wt = make_fixture(false);
    wt.w_complex[5] = Complex64::new(0.1, 0.0);
    let (bytes, name, mime) = export_origin_matrix_csv_bytes(&wt, WTComponent::Real, true, false, false, "m").unwrap();
    assert_eq!((name.as_str(), mime.as_str()), ("m.csv", "text/csv"));
    let rows = csv_rows(std::str::from_utf8(&bytes).unwrap());
    assert_eq!(rows[1][1], ""); // masked, never "0"
    assert_eq!(rows[2][3], "0.10000000000000001");
    assert_eq!(rows[2][3].parse::<f64>().unwrap(), 0.1);
    assert_eq!(s17(f64::NAN), "");
    assert_eq!(s17(1.0 / 3.0), "0.33333333333333331");
}

#[test]
fn matrix_csv_normalized_and_phase() {
    let wt = make_fixture(true);
    let (bytes, _, _) = export_origin_matrix_csv_bytes(&wt, WTComponent::Magnitude, false, true, true, "n").unwrap();
    let files = unzip(&bytes);
    let rows = csv_rows(std::str::from_utf8(entry(&files, "n.csv")).unwrap());
    assert_eq!(rows[2][3], "1");
    let meta: serde_json::Value = serde_json::from_slice(entry(&files, "n.meta.json")).unwrap();
    assert_eq!(meta["normalized"], true);
    assert!((meta["normalization_scale"].as_f64().unwrap() - mag(1, 2)).abs() < 1e-12);
    let (ph, scale) = component_values(&wt, WTComponent::Phase, false, true);
    assert!(scale.is_none() && ph.iter().all(|v| v.is_finite()));
}

#[test]
fn xyz_csv_r_major() {
    let (bytes, _, _) = export_origin_xyz_csv_bytes(&make_fixture(false), true, false, true, "x").unwrap();
    let files = unzip(&bytes);
    assert!(files.iter().any(|f| f.0 == "x.meta.json"));
    let rows = csv_rows(std::str::from_utf8(entry(&files, "x.csv")).unwrap());
    assert_eq!(rows[0], vec!["k", "R", "Mag", "Real", "Imag", "COI_support", "COI_valid"]);
    let kr: Vec<(f64, f64)> = rows[1..].iter().map(|r| (r[1].parse().unwrap(), r[0].parse().unwrap())).collect();
    assert_eq!(kr, vec![(1.0, 2.0), (1.0, 4.0), (1.0, 9.0), (3.0, 2.0), (3.0, 4.0), (3.0, 9.0)]);
    let find = |k: &str, r: &str| rows.iter().find(|x| x[0] == k && x[1] == r).unwrap().clone();
    assert_eq!(find("9", "3")[3], "102");
    assert_eq!(find("4", "1")[3], "1");
    assert_eq!(find("2", "1")[2], "");
    assert_eq!(find("2", "1")[6], "0");
    assert_eq!(find("2", "1")[5], "0.20000000000000001");
    let meta: serde_json::Value = serde_json::from_slice(entry(&files, "x.meta.json")).unwrap();
    assert_eq!(meta["component"], "xyz");
}

#[test]
fn xlsx_workbook_roundtrip() {
    let wt = make_fixture(true);
    let iwt = iwt_for(&wt);
    let resv = vec![res(2.0, 0.5, 0.3, 0.6, 0.6, 0.35, 0.35, "Å")];
    let bytes = export_origin_xlsx_bytes(&wt, Some(&iwt), false, Some(&resv), false).unwrap();
    let files = unzip(&bytes);
    let wbxml = String::from_utf8(entry(&files, "xl/workbook.xml").to_vec()).unwrap();
    let names: Vec<&str> = wbxml.split("<sheet name=\"").skip(1).map(|s| &s[..s.find('"').unwrap()]).collect();
    assert_eq!(names, vec!["WT_Mag", "WT_XYZ", "k_space", "R_space", "Metadata_Resolution"]);
    let ss = shared_strings(&files);
    let s = |xml: &str, r: &str| cell(xml, r).map(|v| ss[v.parse::<usize>().unwrap()].clone());

    let m = sheet(&files, 1);
    assert_eq!(cell(&m, "A1"), None);
    assert_eq!([cell(&m, "B1"), cell(&m, "C1"), cell(&m, "D1")], [Some("2".into()), Some("4".into()), Some("9".into())]);
    assert_eq!([cell(&m, "A2"), cell(&m, "A3")], [Some("1".into()), Some("3".into())]);
    let num = |xml: &str, r: &str| cell(xml, r).unwrap().parse::<f64>().unwrap();
    assert!((num(&m, "D3") - mag(1, 2)).abs() < 1e-9); // (k=9, R=3)
    assert!((num(&m, "C2") - mag(0, 1)).abs() < 1e-9); // (k=4, R=1)

    let x = sheet(&files, 2);
    assert_eq!(s(&x, "A1").as_deref(), Some("k"));
    assert_eq!((num(&x, "A7"), num(&x, "B7"), num(&x, "D7")), (9.0, 3.0, 102.0));
    assert_eq!((num(&x, "A3"), num(&x, "B3"), num(&x, "D3")), (4.0, 1.0, 1.0));
    assert_eq!(num(&x, "F2"), 1.0);

    let ks = sheet(&files, 3);
    let hdr: Vec<String> = ["A1", "B1", "C1", "D1", "E1", "F1"].iter().map(|r| s(&ks, r).unwrap()).collect();
    assert_eq!(hdr, vec!["k", "chi_raw", "kw_chi", "window", "f_signal", "iwt_recon"]);
    let kp = wt.k_proc[3];
    assert!((num(&ks, "B5") - kp.sin()).abs() < 1e-9); // chi_raw = kw_chi / k^2
    assert!((num(&ks, "F5") - 0.99 * wt.f_signal[3]).abs() < 1e-9);

    let rs = sheet(&files, 4);
    let hdr: Vec<String> = ["A1", "B1", "C1", "D1"].iter().map(|r| s(&rs, r).unwrap()).collect();
    assert_eq!(hdr, vec!["R", "FT_mag", "FT_real", "FT_imag"]);

    let md = sheet(&files, 5);
    let mut kv: HashMap<String, Option<String>> = HashMap::new();
    for row in 2..60 {
        if let Some(key) = s(&md, &format!("A{row}")) {
            kv.insert(key, cell(&md, &format!("B{row}")));
        }
    }
    assert_eq!(ss[kv["source_hash"].as_ref().unwrap().parse::<usize>().unwrap()], "abc123");
    assert_eq!(kv["w_target"].as_deref(), Some("2"));
    assert!(ss[kv["precision_note"].as_ref().unwrap().parse::<usize>().unwrap()].contains("15"));
    assert!(kv.contains_key("resolution_table"));
    assert!(kv.contains_key("iwt") && kv.contains_key("params") && kv.contains_key("ft_r_nyquist"));
    let params = &ss[kv["params"].as_ref().unwrap().parse::<usize>().unwrap()];
    assert!(params.contains("\"wavelet\": \"morlet\""), "python json.dumps separators: {params}");
}

#[test]
fn xlsx_coi_masked_blank_and_no_ft_sheet() {
    let mut wt = make_fixture(false);
    wt.ft = None;
    let files = unzip(&export_origin_xlsx_bytes(&wt, None, true, None, false).unwrap());
    let wbxml = String::from_utf8(entry(&files, "xl/workbook.xml").to_vec()).unwrap();
    assert!(!wbxml.contains("R_space"));
    let m = sheet(&files, 1);
    assert_eq!(cell(&m, "B2"), None);
    assert!((cell(&m, "C2").unwrap().parse::<f64>().unwrap() - mag(0, 1)).abs() < 1e-9);
    let ks = sheet(&files, 3);
    assert_eq!(cell(&ks, "F1"), None); // no iwt column without iWT
}

#[test]
fn xlsx_nan_resolution_cells_written_blank() {
    let wt = make_fixture(true);
    let resv = vec![res(1.0, 0.5, f64::NAN, 0.6, 0.6, f64::NAN, f64::NAN, "dimensionless")];
    let mut resv = resv;
    resv[0].uncertainty_product = f64::NAN;
    let files = unzip(&export_origin_xlsx_bytes(&wt, None, false, Some(&resv), false).unwrap());
    for (n, data) in &files {
        if n.starts_with("xl/worksheets/") {
            let x = String::from_utf8_lossy(data).to_lowercase();
            assert!(!x.contains(">nan<") && !x.contains(">inf<"), "{n}");
        }
    }
    let md = sheet(&files, 5);
    let tail = &md[md.rfind("<row r=\"").unwrap() + 8..];
    let last_row: usize = tail[..tail.find('"').unwrap()].parse().unwrap();
    assert!(cell(&md, &format!("B{last_row}")).is_some()); // r_coord
    assert!(cell(&md, &format!("C{last_row}")).is_some()); // sigma_k
    assert_eq!(cell(&md, &format!("D{last_row}")), None); // sigma_r blank, not NaN
    assert_eq!(cell(&md, &format!("J{last_row}")), None); // uncertainty_product blank
}

fn npy_header(b: &[u8]) -> (String, usize) {
    assert_eq!(&b[..8], b"\x93NUMPY\x01\x00");
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    assert_eq!((10 + hl) % 64, 0, "npy header aligned");
    (String::from_utf8(b[10..10 + hl].to_vec()).unwrap(), 10 + hl)
}

#[test]
fn npz_lossless() {
    let mut wt = make_fixture(true);
    wt.w_complex[0] = Complex64::new(std::f64::consts::PI, 1.0 / 3.0);
    let files = unzip(&export_lossless_npz_bytes(&wt).unwrap());
    let names: Vec<&str> = files.iter().map(|f| f.0.as_str()).collect();
    for n in [
        "k.npy", "r.npy", "w_complex.npy", "coi_support.npy", "coi_taper_support.npy", "coi_valid.npy",
        "k_proc.npy", "chi_weighted.npy", "window_values.npy", "f_signal.npy", "metadata_json.npy",
        "ft_r.npy", "ft_complex.npy",
    ] {
        assert!(names.contains(&n), "missing {n}");
    }
    let w = entry(&files, "w_complex.npy");
    let (h, off) = npy_header(w);
    assert!(h.contains("'descr': '<c16'") && h.contains("'shape': (2, 3)") && h.ends_with('\n'));
    let back: Vec<Complex64> = w[off..]
        .chunks_exact(16)
        .map(|c| Complex64::new(f64::from_le_bytes(c[..8].try_into().unwrap()), f64::from_le_bytes(c[8..].try_into().unwrap())))
        .collect();
    assert_eq!(back, wt.w_complex); // bit-exact
    let (h, _) = npy_header(entry(&files, "coi_valid.npy"));
    assert!(h.contains("'|b1'") && h.contains("(2, 3)"));
    let (h, _) = npy_header(entry(&files, "k.npy"));
    assert!(h.contains("'<f8'") && h.contains("(3,)"));
    let mj = entry(&files, "metadata_json.npy");
    let (h, off) = npy_header(mj);
    assert!(h.contains("'<U") && h.contains("'shape': ()"));
    let text: String = mj[off..]
        .chunks_exact(4)
        .map(|c| char::from_u32(u32::from_le_bytes(c.try_into().unwrap())).unwrap())
        .filter(|&c| c != '\0')
        .collect();
    let meta: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(meta["source_hash"], "abc123");
    assert_eq!(meta["r_axis_unit"], "Å"); // ensure_ascii escapes round-trip
    assert!(text.is_ascii());
}

#[test]
fn batch_zip_only_valid_peaks() {
    let good = make_fixture(true);
    let mut bad = make_fixture(true);
    bad.peak = Some(wtexafs_io::wtexafs_core::PeakInfo { phase: None, ..common::peak(2.0, 1.0, 0.1) });
    let results = vec![("good/1".to_string(), good.clone()), ("bad".to_string(), bad), ("good/1 ".to_string(), good)];
    let files = unzip(&export_batch_zip_bytes(&results, None, false, None, false).unwrap());
    let mut names: Vec<&str> = files.iter().map(|f| f.0.as_str()).collect();
    names.sort();
    assert_eq!(names, vec!["bad.xlsx", "good_1.xlsx", "good_1_2.xlsx", "summary_peaks.csv"]);
    let rows = csv_rows(std::str::from_utf8(entry(&files, "summary_peaks.csv")).unwrap());
    assert_eq!(rows[0][0], "sample");
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[1][0], "good/1");
    assert_eq!(rows[1][2], "3");
    assert_eq!(rows[1][10], "Å");
}

#[test]
fn metadata_fields() {
    let wt = make_fixture(true);
    let iwt = iwt_for(&wt);
    let meta = build_metadata(&wt, "magnitude", true, Some(&[res(2.0, 0.5, f64::NAN, 0.6, 0.6, 0.3, 0.3, "Å")]), Some(&iwt), false, None);
    assert_eq!(meta["mask_coi"], true);
    assert_eq!(meta["window"], "hanning");
    assert_eq!(meta["wavelet"], "morlet");
    assert_eq!(meta["norm_mode"], "L2");
    assert_eq!(meta["coi_valid_fraction"], 1.0);
    assert_eq!(meta["resolution"][0]["sigma_r"], serde_json::Value::Null);
    assert_eq!(meta["iwt"]["c_minus"], 0.1);
    assert_eq!(meta["peak"]["r_peak"], 3.0);
    assert_eq!(meta["r_nyquist"], 31.4);
    assert_eq!(meta["normalization_scale"], serde_json::Value::Null);
}

#[test]
fn rejects_bad_axes() {
    let mut wt = make_fixture(true);
    wt.k = vec![2.0, 9.0, 4.0];
    assert!(export_origin_matrix_csv_bytes(&wt, WTComponent::Magnitude, false, false, false, "x").is_err());
    let mut wt = make_fixture(true);
    wt.w_complex.pop();
    assert!(export_origin_xlsx_bytes(&wt, None, false, None, false).is_err());
}
