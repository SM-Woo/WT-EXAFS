//! OriginPro-oriented exports with the fixed convention `Z[i, j] = W(R'_i, b_j)`
//! (1:1 parity with `wtexafs.io.export_origin`).
//!
//! Matrix layout: top-left blank, row 0 = increasing b (k, Å^-1), column 0 = increasing R'
//! (Å, or dimensionless s). No transpose/rotation. Masked/missing cells are blank, never 0.

use crate::util::{csv_row, fmt_g, fnum, fopt, py_json_dumps, utc_now_iso};
use crate::{verr, IoResult, SOFTWARE_VERSION};
use num_complex::Complex64;
use regex::Regex;
use rust_xlsxwriter::{Workbook, Worksheet};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Write};
use wtexafs_core::{IWTResult, ResolutionInfo, WTComponent, WTResult};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

pub const EXCEL_MAX_ROWS: usize = 1_048_576;
pub const CONVENTION: &str =
    "Z[i, j] = W(R'_i, b_j); row 0 = b (k, increasing), col 0 = R' (increasing)";
pub const PRECISION_NOTE: &str = "Excel numeric cells hold ~15 significant digits; use the 17-digit CSV or the .npz \
(raw complex128) export for bit-exact values.";
pub const MIME_XLSX: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
pub const MIME_CSV: &str = "text/csv";
pub const MIME_ZIP: &str = "application/zip";
pub const MIME_NPZ: &str = "application/octet-stream";

pub fn component_name(c: WTComponent) -> &'static str {
    match c {
        WTComponent::Magnitude => "magnitude",
        WTComponent::Real => "real",
        WTComponent::Imag => "imag",
        WTComponent::Phase => "phase",
    }
}

fn to_json<T: serde::Serialize>(v: &T) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}

/// Ordered metadata entries (Python dict insertion order).
fn metadata_entries(
    wt: &WTResult,
    component: &str,
    mask_coi: bool,
    resolutions: Option<&[ResolutionInfo]>,
    iwt: Option<&IWTResult>,
    normalize: bool,
    norm_scale: Option<f64>,
) -> Vec<(String, Value)> {
    let prov = &wt.provenance;
    let pget = |k: &str| prov.get(k).cloned().unwrap_or(Value::Null);
    let p = &wt.params;
    let coi_frac = if wt.coi_valid.is_empty() {
        Value::Null
    } else {
        fnum(wt.coi_valid.iter().filter(|&&b| b).count() as f64 / wt.coi_valid.len() as f64)
    };
    let range = |v: &[f64]| {
        if v.is_empty() {
            Value::Null
        } else {
            json!([fnum(v[0]), fnum(v[v.len() - 1])])
        }
    };
    let mut m: Vec<(String, Value)> = vec![
        ("software".into(), json!("wtexafs")),
        ("software_version".into(), json!(SOFTWARE_VERSION)),
        ("exported_utc".into(), json!(utc_now_iso())),
        ("convention".into(), json!(CONVENTION)),
        ("precision_note".into(), json!(PRECISION_NOTE)),
        ("component".into(), json!(component)),
        ("mask_coi".into(), json!(mask_coi)),
        ("normalized".into(), json!(normalize)),
        ("normalization_scale".into(), fopt(norm_scale)),
        ("masked_cells".into(), json!("blank/NaN (never 0)")),
        ("shape_NR_Nb".into(), json!([wt.r.len(), wt.k.len()])),
        ("k_range".into(), range(&wt.k)),
        ("r_range".into(), range(&wt.r)),
        ("r_axis_unit".into(), json!(wt.r_axis_unit)),
        ("r_axis_label".into(), json!(wt.r_axis_label)),
        ("source_hash".into(), pget("source_hash")),
        ("w_in".into(), pget("w_in")),
        ("w_target".into(), fnum(p.w_target)),
        ("window".into(), to_json(&p.window)),
        ("window_taper".into(), fnum(p.window_taper)),
        ("padding".into(), to_json(&p.padding)),
        ("wavelet".into(), to_json(&p.wavelet)),
        ("norm_mode".into(), to_json(&p.norm_mode)),
        ("axis_basis".into(), to_json(&p.axis_basis)),
        ("coi_threshold".into(), fnum(p.coi_threshold)),
        ("coi_valid_fraction".into(), coi_frac),
        ("r_nyquist".into(), fopt(wt.r_nyquist)),
        ("delta_r_range".into(), fopt(wt.delta_r_range)),
        ("params".into(), to_json(p)),
        ("peak".into(), to_json(&wt.peak)),
        ("provenance".into(), prov.clone()),
        ("resolution".into(), to_json(&resolutions.unwrap_or(&[]))),
    ];
    if let Some(ft) = &wt.ft {
        m.push(("ft_r_nyquist".into(), fopt(ft.r_nyquist)));
        m.push(("ft_delta_r_range".into(), fopt(ft.delta_r_range)));
    }
    if let Some(i) = iwt {
        m.push((
            "iwt".into(),
            json!({"r_sq": fopt(i.r_sq), "nrmse": fopt(i.nrmse), "c_plus": fnum(i.c_plus),
                   "c_minus": fnum(i.c_minus), "roi_applied": i.roi_applied,
                   "warnings": i.warnings}),
        ));
    }
    m
}

fn entries_to_value(m: Vec<(String, Value)>) -> Value {
    Value::Object(m.into_iter().collect::<Map<String, Value>>())
}

/// Full provenance dictionary shared by every export.
pub fn build_metadata(
    wt: &WTResult,
    component: &str,
    mask_coi: bool,
    resolutions: Option<&[ResolutionInfo]>,
    iwt: Option<&IWTResult>,
    normalize: bool,
    norm_scale: Option<f64>,
) -> Value {
    entries_to_value(metadata_entries(wt, component, mask_coi, resolutions, iwt, normalize, norm_scale))
}

/// Component matrix (row-major `n_r x n_k`), masked cells NaN, optional max-abs normalization.
pub fn component_values(
    wt: &WTResult,
    component: WTComponent,
    mask_coi: bool,
    normalize: bool,
) -> (Vec<f64>, Option<f64>) {
    let mut z: Vec<f64> = match component {
        WTComponent::Magnitude => wt.magnitude(),
        WTComponent::Real => wt.real(),
        WTComponent::Imag => wt.imag(),
        WTComponent::Phase => wt.phase(1e-3),
    };
    if mask_coi {
        for (v, &ok) in z.iter_mut().zip(&wt.coi_valid) {
            if !ok {
                *v = f64::NAN;
            }
        }
    }
    let mut scale = None;
    if normalize && component != WTComponent::Phase {
        let max_val = z.iter().filter(|v| v.is_finite()).map(|v| v.abs()).fold(0.0, f64::max);
        let s = if max_val > 0.0 { max_val } else { 1.0 };
        z.iter_mut().for_each(|v| *v /= s);
        scale = Some(s);
    }
    (z, scale)
}

fn check(wt: &WTResult) -> IoResult<()> {
    let (nr, nb) = (wt.r.len(), wt.k.len());
    if wt.w_complex.len() != nr * nb
        || wt.coi_valid.len() != nr * nb
        || wt.coi_support.len() != nr * nb
    {
        return verr(format!(
            "w_complex shape ({}) != (len(r), len(k)) = ({nr}, {nb})",
            wt.w_complex.len()
        ));
    }
    let incr = |v: &[f64]| v.windows(2).all(|w| w[1] > w[0]);
    if !incr(&wt.k) || !incr(&wt.r) {
        return verr("k and r axes must be strictly increasing for Origin export.");
    }
    Ok(())
}

/// `format(v, ".17g")`, blank for non-finite.
pub fn s17(v: f64) -> String {
    if v.is_finite() {
        fmt_g(v, 17)
    } else {
        String::new()
    }
}

fn zip_files(files: &[(&str, &[u8])]) -> IoResult<Vec<u8>> {
    let mut zw = ZipWriter::new(Cursor::new(Vec::new()));
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for (name, data) in files {
        zw.start_file(*name, opts)?;
        zw.write_all(data)?;
    }
    Ok(zw.finish()?.into_inner())
}

/// CSV + companion `.meta.json`: ZIP of both when `as_zip`, else the CSV alone.
fn csv_with_meta(csv: String, meta: Value, as_zip: bool, base_stem: &str) -> IoResult<(Vec<u8>, String, String)> {
    let csv_name = format!("{base_stem}.csv");
    if !as_zip {
        return Ok((csv.into_bytes(), csv_name, MIME_CSV.into()));
    }
    let meta_json = serde_json::to_string_pretty(&meta)?;
    let meta_name = format!("{base_stem}.meta.json");
    let bytes = zip_files(&[(&csv_name, csv.as_bytes()), (&meta_name, meta_json.as_bytes())])?;
    Ok((bytes, format!("{base_stem}.zip"), MIME_ZIP.into()))
}

/// Origin matrix CSV (17 significant digits). Returns `(bytes, filename, mime)`.
pub fn export_origin_matrix_csv_bytes(
    wt: &WTResult,
    component: WTComponent,
    mask_coi: bool,
    normalize: bool,
    as_zip: bool,
    base_stem: &str,
) -> IoResult<(Vec<u8>, String, String)> {
    check(wt)?;
    let (z, scale) = component_values(wt, component, mask_coi, normalize);
    let nk = wt.k.len();
    let mut csv = String::new();
    let head: Vec<String> = std::iter::once(String::new()).chain(wt.k.iter().map(|&x| s17(x))).collect();
    csv_row(&mut csv, &head);
    for (i, &r) in wt.r.iter().enumerate() {
        let row: Vec<String> =
            std::iter::once(s17(r)).chain(z[i * nk..(i + 1) * nk].iter().map(|&v| s17(v))).collect();
        csv_row(&mut csv, &row);
    }
    let meta = build_metadata(wt, component_name(component), mask_coi, None, None, normalize, scale);
    csv_with_meta(csv, meta, as_zip, base_stem)
}

/// `(k, R, mag, re, im, coi_support, valid)` rows, R-major (R outer, k inner increasing).
fn xyz_rows(wt: &WTResult, mask_coi: bool, scale: f64) -> impl Iterator<Item = ([f64; 6], bool)> + '_ {
    let nk = wt.k.len();
    wt.r.iter().enumerate().flat_map(move |(i, &r)| {
        wt.k.iter().enumerate().map(move |(j, &k)| {
            let idx = i * nk + j;
            let valid = wt.coi_valid[idx];
            let w: Complex64 = wt.w_complex[idx];
            let (m, re, im) = if mask_coi && !valid {
                (f64::NAN, f64::NAN, f64::NAN)
            } else {
                (w.norm() / scale, w.re / scale, w.im / scale)
            };
            ([k, r, m, re, im, wt.coi_support[idx]], valid)
        })
    })
}

/// Long-format XYZ CSV. Returns `(bytes, filename, mime)`.
pub fn export_origin_xyz_csv_bytes(
    wt: &WTResult,
    mask_coi: bool,
    normalize: bool,
    as_zip: bool,
    base_stem: &str,
) -> IoResult<(Vec<u8>, String, String)> {
    check(wt)?;
    let (_, scale) = component_values(wt, WTComponent::Magnitude, mask_coi, normalize);
    let div = if normalize { scale.filter(|s| *s != 0.0).unwrap_or(1.0) } else { 1.0 };
    let mut csv = String::new();
    let head: Vec<String> =
        ["k", "R", "Mag", "Real", "Imag", "COI_support", "COI_valid"].iter().map(|s| s.to_string()).collect();
    csv_row(&mut csv, &head);
    for (row, valid) in xyz_rows(wt, mask_coi, div) {
        let mut f: Vec<String> = row.iter().map(|&v| s17(v)).collect();
        f.push(u8::from(valid).to_string());
        csv_row(&mut csv, &f);
    }
    let meta = build_metadata(wt, "xyz", mask_coi, None, None, normalize, scale);
    csv_with_meta(csv, meta, as_zip, base_stem)
}

// --------------------------------------------------------------------------- xlsx

fn put_num(ws: &mut Worksheet, row: u32, col: u16, v: f64) -> IoResult<()> {
    if v.is_finite() {
        ws.write_number(row, col, v)?;
    }
    Ok(())
}

fn put_value(ws: &mut Worksheet, row: u32, col: u16, v: &Value) -> IoResult<()> {
    match v {
        Value::Null => {}
        Value::Bool(b) => {
            ws.write_boolean(row, col, *b)?;
        }
        Value::Number(n) => put_num(ws, row, col, n.as_f64().unwrap_or(f64::NAN))?,
        Value::String(s) => {
            ws.write_string(row, col, s)?;
        }
        other => {
            ws.write_string(row, col, py_json_dumps(other, false))?;
        }
    }
    Ok(())
}

fn allclose(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-8 + 1e-5 * y.abs())
}

/// `np.interp(x, xp, fp, left=nan, right=nan)`.
fn interp_nan(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&xi| {
            if xp.is_empty() || !(xi >= xp[0] && xi <= xp[xp.len() - 1]) {
                return f64::NAN;
            }
            let j = xp.partition_point(|&v| v <= xi);
            if j >= xp.len() {
                return fp[xp.len() - 1];
            }
            let (x0, x1) = (xp[j - 1], xp[j]);
            fp[j - 1] + (fp[j] - fp[j - 1]) * (xi - x0) / (x1 - x0)
        })
        .collect()
}

const RES_FIELDS: [&str; 12] = [
    "r_coord", "sigma_k", "sigma_r", "fwhm_k_left", "fwhm_k_right", "fwhm_r_left", "fwhm_r_right",
    "r_center_offset", "uncertainty_product", "is_asymmetric", "axis_unit", "r_mode_offset",
];

fn workbook(
    wt: &WTResult,
    iwt: Option<&IWTResult>,
    mask_coi: bool,
    resolutions: Option<&[ResolutionInfo]>,
    normalize: bool,
) -> IoResult<Vec<u8>> {
    check(wt)?;
    let (z, scale) = component_values(wt, WTComponent::Magnitude, mask_coi, normalize);
    let div = if normalize { scale.filter(|s| *s != 0.0).unwrap_or(1.0) } else { 1.0 };
    let mut meta = metadata_entries(wt, "magnitude", mask_coi, resolutions, iwt, normalize, scale);
    let mut wb = Workbook::new();
    let nk = wt.k.len();

    let mut ws = Worksheet::new();
    ws.set_name("WT_Mag")?;
    for (j, &k) in wt.k.iter().enumerate() {
        put_num(&mut ws, 0, (j + 1) as u16, k)?;
    }
    for (i, &r) in wt.r.iter().enumerate() {
        let row = (i + 1) as u32;
        put_num(&mut ws, row, 0, r)?;
        for j in 0..nk {
            put_num(&mut ws, row, (j + 1) as u16, z[i * nk + j])?;
        }
    }
    wb.push_worksheet(ws);

    let mut ws = Worksheet::new();
    ws.set_name("WT_XYZ")?;
    for (c, h) in ["k", "R", "Mag", "Real", "Imag", "COI_valid"].iter().enumerate() {
        ws.write_string(0, c as u16, *h)?;
    }
    let n_rows = wt.r.len() * nk;
    if n_rows + 1 > EXCEL_MAX_ROWS {
        let msg = format!("omitted: {n_rows} rows exceed Excel limit {EXCEL_MAX_ROWS}");
        ws.write_string(1, 0, format!("{msg}; use export_origin_xyz_csv or .npz."))?;
        meta.push(("wt_xyz_sheet".into(), json!(msg)));
    } else {
        for (n, (row, valid)) in xyz_rows(wt, mask_coi, div).enumerate() {
            let rr = (n + 1) as u32;
            for (c, &v) in row[..5].iter().enumerate() {
                put_num(&mut ws, rr, c as u16, v)?;
            }
            ws.write_number(rr, 5, f64::from(u8::from(valid)))?;
        }
    }
    wb.push_worksheet(ws);

    let mut ws = Worksheet::new();
    ws.set_name("k_space")?;
    let kp = &wt.k_proc;
    let w_t = wt.params.w_target;
    let chi_raw: Vec<f64> = if w_t != 0.0 {
        kp.iter()
            .zip(&wt.chi_weighted)
            .map(|(&k, &c)| if k > 0.0 { c / k.powf(w_t) } else { f64::NAN })
            .collect()
    } else {
        wt.chi_weighted.clone()
    };
    let mut cols = vec!["k", "chi_raw", "kw_chi", "window", "f_signal"];
    let recon = iwt.map(|i| {
        if allclose(&i.k, kp) {
            i.f_reconstructed.clone()
        } else {
            interp_nan(kp, &i.k, &i.f_reconstructed)
        }
    });
    if recon.is_some() {
        cols.push("iwt_recon");
    }
    for (c, h) in cols.iter().enumerate() {
        ws.write_string(0, c as u16, *h)?;
    }
    let at = |v: &[f64], j: usize| v.get(j).copied().unwrap_or(f64::NAN);
    for j in 0..kp.len() {
        let rr = (j + 1) as u32;
        let mut vals = vec![kp[j], chi_raw[j], at(&wt.chi_weighted, j), at(&wt.window_values, j), at(&wt.f_signal, j)];
        if let Some(r) = &recon {
            vals.push(r[j]);
        }
        for (c, v) in vals.into_iter().enumerate() {
            put_num(&mut ws, rr, c as u16, v)?;
        }
    }
    wb.push_worksheet(ws);

    if let Some(ft) = &wt.ft {
        let mut ws = Worksheet::new();
        ws.set_name("R_space")?;
        for (c, h) in ["R", "FT_mag", "FT_real", "FT_imag"].iter().enumerate() {
            ws.write_string(0, c as u16, *h)?;
        }
        let n = ft.r.len().min(ft.magnitude.len()).min(ft.real.len()).min(ft.imag.len());
        for j in 0..n {
            let rr = (j + 1) as u32;
            for (c, v) in [ft.r[j], ft.magnitude[j], ft.real[j], ft.imag[j]].into_iter().enumerate() {
                put_num(&mut ws, rr, c as u16, v)?;
            }
        }
        wb.push_worksheet(ws);
    }

    let mut ws = Worksheet::new();
    ws.set_name("Metadata_Resolution")?;
    ws.write_string(0, 0, "key")?;
    ws.write_string(0, 1, "value")?;
    let mut row = 1u32;
    for (key, val) in meta.iter().filter(|(k, _)| k != "resolution") {
        ws.write_string(row, 0, key)?;
        put_value(&mut ws, row, 1, val)?;
        row += 1;
    }
    row += 1; // blank separator row
    ws.write_string(row, 0, "resolution_table")?;
    for (c, f) in RES_FIELDS.iter().enumerate() {
        ws.write_string(row, (c + 1) as u16, *f)?;
    }
    for res in resolutions.unwrap_or(&[]) {
        row += 1;
        let vals = [
            json!(res.r_coord), fnum(res.sigma_k), fnum(res.sigma_r), fnum(res.fwhm_k_left),
            fnum(res.fwhm_k_right), fnum(res.fwhm_r_left), fnum(res.fwhm_r_right),
            fnum(res.r_center_offset), fnum(res.uncertainty_product), json!(res.is_asymmetric),
            json!(res.axis_unit), fnum(res.r_mode_offset),
        ];
        for (c, v) in vals.iter().enumerate() {
            put_value(&mut ws, row, (c + 1) as u16, v)?;
        }
    }
    wb.push_worksheet(ws);
    Ok(wb.save_to_buffer()?)
}

/// Five-sheet OriginPro workbook (`WT_Mag`, `WT_XYZ`, `k_space`, [`R_space`], `Metadata_Resolution`).
pub fn export_origin_xlsx_bytes(
    wt: &WTResult,
    iwt: Option<&IWTResult>,
    mask_coi: bool,
    resolutions: Option<&[ResolutionInfo]>,
    normalize: bool,
) -> IoResult<Vec<u8>> {
    workbook(wt, iwt, mask_coi, resolutions, normalize)
}

// --------------------------------------------------------------------------- npz

fn npy(descr: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
    let shape_s = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => format!("({})", shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_s}, }}");
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat((64 - total % 64) % 64));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + payload.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    out
}

fn npy_f64(v: &[f64], shape: &[usize]) -> Vec<u8> {
    npy("<f8", shape, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

fn npy_c128(v: &[Complex64], shape: &[usize]) -> Vec<u8> {
    let bytes: Vec<u8> = v.iter().flat_map(|c| c.re.to_le_bytes().into_iter().chain(c.im.to_le_bytes())).collect();
    npy("<c16", shape, &bytes)
}

fn npy_bool(v: &[bool], shape: &[usize]) -> Vec<u8> {
    npy("|b1", shape, &v.iter().map(|&b| u8::from(b)).collect::<Vec<u8>>())
}

/// 0-d numpy unicode scalar (`np.array(str)` -> `<U{n}`, UTF-32LE).
fn npy_str(s: &str) -> Vec<u8> {
    let n = s.chars().count().max(1);
    let mut bytes: Vec<u8> = s.chars().flat_map(|c| (c as u32).to_le_bytes()).collect();
    bytes.resize(n * 4, 0);
    npy(&format!("<U{n}"), &[], &bytes)
}

/// Raw complex128 arrays + JSON provenance (bit-exact backup), loadable by `numpy.load()`.
pub fn export_lossless_npz_bytes(wt: &WTResult) -> IoResult<Vec<u8>> {
    let shape2 = [wt.r.len(), wt.k.len()];
    let meta = py_json_dumps(&build_metadata(wt, "magnitude", false, None, None, false, None), true);
    let mut files: Vec<(String, Vec<u8>)> = vec![
        ("k.npy".into(), npy_f64(&wt.k, &[wt.k.len()])),
        ("r.npy".into(), npy_f64(&wt.r, &[wt.r.len()])),
        ("w_complex.npy".into(), npy_c128(&wt.w_complex, &shape2)),
        ("coi_support.npy".into(), npy_f64(&wt.coi_support, &shape2)),
        ("coi_taper_support.npy".into(), npy_f64(&wt.coi_taper_support, &shape2)),
        ("coi_valid.npy".into(), npy_bool(&wt.coi_valid, &shape2)),
        ("k_proc.npy".into(), npy_f64(&wt.k_proc, &[wt.k_proc.len()])),
        ("chi_weighted.npy".into(), npy_f64(&wt.chi_weighted, &[wt.chi_weighted.len()])),
        ("window_values.npy".into(), npy_f64(&wt.window_values, &[wt.window_values.len()])),
        ("f_signal.npy".into(), npy_f64(&wt.f_signal, &[wt.f_signal.len()])),
        ("metadata_json.npy".into(), npy_str(&meta)),
    ];
    if let Some(ft) = &wt.ft {
        files.push(("ft_r.npy".into(), npy_f64(&ft.r, &[ft.r.len()])));
        files.push(("ft_complex.npy".into(), npy_c128(&ft.complex_ft, &[ft.complex_ft.len()])));
    }
    let refs: Vec<(&str, &[u8])> = files.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect();
    zip_files(&refs)
}

// --------------------------------------------------------------------------- batch

/// Per-sample `.xlsx` + `summary_peaks.csv` (COI-valid peaks only) in one ZIP.
pub fn export_batch_zip_bytes(
    results: &[(String, WTResult)],
    iwt_map: Option<&HashMap<String, IWTResult>>,
    mask_coi: bool,
    res_map: Option<&HashMap<String, Vec<ResolutionInfo>>>,
    normalize: bool,
) -> IoResult<Vec<u8>> {
    let safe_re = Regex::new(r"[^\w.-]+").unwrap();
    let mut summary = String::new();
    let head: Vec<String> = [
        "sample", "k_peak", "R_peak", "magnitude", "real", "imag", "phase", "coi_support",
        "on_boundary", "is_tied", "r_axis_unit",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    csv_row(&mut summary, &head);
    let mut used: HashSet<String> = HashSet::new();
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    for (name, wt) in results {
        let cleaned = safe_re.replace_all(name, "_");
        let cleaned = cleaned.trim_matches('_');
        let base = if cleaned.is_empty() { "sample".to_string() } else { cleaned.to_string() };
        let mut safe = base.clone();
        let mut n = 1;
        while used.contains(&safe) {
            n += 1;
            safe = format!("{base}_{n}");
        }
        used.insert(safe.clone());
        let xlsx = workbook(
            wt,
            iwt_map.and_then(|m| m.get(name)),
            mask_coi,
            res_map.and_then(|m| m.get(name)).map(Vec::as_slice),
            normalize,
        )?;
        files.push((format!("{safe}.xlsx"), xlsx));
        if let Some(pk) = wt.peak.as_ref().filter(|p| p.coi_support >= wt.params.coi_threshold) {
            let mut row = vec![name.clone()];
            row.extend([pk.k_peak, pk.r_peak, pk.magnitude, pk.real, pk.imag].iter().map(|&v| s17(v)));
            row.push(pk.phase.map(s17).unwrap_or_default());
            row.push(s17(pk.coi_support));
            row.push(u8::from(pk.on_boundary).to_string());
            row.push(u8::from(pk.is_tied).to_string());
            row.push(wt.r_axis_unit.clone());
            csv_row(&mut summary, &row);
        }
    }
    files.push(("summary_peaks.csv".into(), summary.into_bytes()));
    let refs: Vec<(&str, &[u8])> = files.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect();
    zip_files(&refs)
}
