//! Shared fixtures built directly from model structs (independent of `wtexafs-core` math).
#![allow(dead_code)]

use num_complex::Complex64;
use serde_json::json;
use std::io::{Read, Write};
use wtexafs_io::wtexafs_core::{FTResult, IWTResult, PeakInfo, ResolutionInfo, WTParams, WTResult};

pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| a + (b - a) * i as f64 / (n - 1) as f64).collect()
}

pub fn res(r: f64, sk: f64, sr: f64, kl: f64, kr: f64, rl: f64, rr: f64, unit: &str) -> ResolutionInfo {
    ResolutionInfo {
        r_coord: r,
        sigma_k: sk,
        sigma_r: sr,
        fwhm_k_left: kl,
        fwhm_k_right: kr,
        fwhm_r_left: rl,
        fwhm_r_right: rr,
        r_center_offset: 0.0,
        uncertainty_product: 0.25,
        is_asymmetric: kl != kr || rl != rr,
        axis_unit: unit.into(),
        r_mode_offset: 0.0,
    }
}

pub fn peak(k: f64, r: f64, coi: f64) -> PeakInfo {
    PeakInfo {
        k_peak: k,
        r_peak: r,
        magnitude: 102.0,
        real: 102.0,
        imag: 0.5,
        phase: Some(0.0),
        coi_support: coi,
        on_boundary: false,
        is_tied: false,
    }
}

/// DESIGN_PLAN A3 fixture: X = b = (2, 4, 9), Y = R' = (1, 3), Z[i, j] = 100*i + j + 0.5i.
pub fn make_fixture(coi_all_valid: bool) -> WTResult {
    let k = vec![2.0, 4.0, 9.0];
    let r = vec![1.0, 3.0];
    let w: Vec<Complex64> =
        (0..2).flat_map(|i| (0..3).map(move |j| Complex64::new((100 * i + j) as f64, 0.5))).collect();
    let coi = if coi_all_valid { vec![1.0; 6] } else { vec![0.2, 1.0, 1.0, 1.0, 1.0, 1.0] };
    let kp = linspace(2.0, 9.0, 8);
    let chi: Vec<f64> = kp.iter().map(|x| x.sin() * x * x).collect();
    WTResult {
        k,
        r: r.clone(),
        w_complex: w,
        coi_valid: coi.iter().map(|&c| c >= 0.85).collect(),
        coi_taper_support: coi.clone(),
        coi_support: coi,
        k_proc: kp.clone(),
        chi_weighted: chi.clone(),
        window_values: vec![1.0; kp.len()],
        f_signal: chi,
        params: WTParams::default(),
        ft: Some(FTResult {
            r,
            complex_ft: vec![Complex64::new(1.0, 1.0), Complex64::new(2.0, 0.0)],
            magnitude: vec![2f64.sqrt(), 2.0],
            real: vec![1.0, 2.0],
            imag: vec![1.0, 0.0],
            r_nyquist: None,
            delta_r_range: None,
        }),
        peak: Some(peak(9.0, 3.0, 1.0)),
        r_nyquist: Some(31.4),
        delta_r_range: Some(0.22),
        r_axis_unit: "Å".into(),
        r_axis_label: "R' (Å, phase-uncorrected)".into(),
        k_full: None,
        w_full: None,
        q_values: None,
        provenance: json!({"source_hash": "abc123", "w_in": 0.0}),
    }
}

pub fn iwt_for(wt: &WTResult) -> IWTResult {
    IWTResult {
        k: wt.k_proc.clone(),
        f_target: wt.f_signal.clone(),
        f_reconstructed: wt.f_signal.iter().map(|v| v * 0.99).collect(),
        residual: wt.f_signal.iter().map(|v| v * 0.01).collect(),
        r_sq: Some(1e-4),
        nrmse: Some(1e-2),
        c_plus: 1.0,
        c_minus: 0.1,
        roi_applied: false,
        warnings: vec![],
    }
}

/// Plotting fixture (`tests/test_plotting.py::make_wt`): 60 x 40 Gaussian blob.
pub fn make_wt(unit: &str, with_ft: bool) -> WTResult {
    let k = linspace(3.0, 12.0, 60);
    let r = linspace(0.5, 6.0, 40);
    let mut w = Vec::new();
    let mut coi = Vec::new();
    for &rr in &r {
        for &kk in &k {
            let env = (-(kk - 8.0).powi(2) / 4.0 - (rr - 2.5).powi(2)).exp();
            w.push(Complex64::from_polar(env, kk));
            coi.push(((kk - 3.0).min(12.0 - kk) * rr / 3.0).clamp(0.0, 1.0));
        }
    }
    let n = k.len();
    let hann: Vec<f64> =
        (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()).collect();
    let chi: Vec<f64> = k.iter().map(|x| x * x * (5.0 * x).sin()).collect();
    let ft = with_ft.then(|| {
        let sums: Vec<Complex64> = (0..r.len()).map(|i| w[i * n..(i + 1) * n].iter().sum()).collect();
        FTResult {
            r: r.clone(),
            magnitude: sums.iter().map(|c| c.norm()).collect(),
            real: sums.iter().map(|c| c.re).collect(),
            imag: sums.iter().map(|c| c.im).collect(),
            complex_ft: sums,
            r_nyquist: Some(31.4),
            delta_r_range: Some(0.17),
        }
    });
    WTResult {
        k: k.clone(),
        r,
        w_complex: w,
        coi_valid: coi.iter().map(|&c| c >= 0.85).collect(),
        coi_taper_support: coi.clone(),
        coi_support: coi,
        k_proc: k.clone(),
        f_signal: chi.iter().zip(&hann).map(|(c, h)| c * h).collect(),
        chi_weighted: chi,
        window_values: hann,
        params: WTParams::default(),
        ft,
        peak: Some(PeakInfo { magnitude: 1.0, real: 0.0, imag: 1.0, ..peak(8.0, 2.5, 1.0) }),
        r_nyquist: Some(5.0),
        delta_r_range: Some(0.17),
        r_axis_unit: unit.into(),
        r_axis_label: if unit == "Å" { "R' (Å, phase-uncorrected)".into() } else { "s (dimensionless)".into() },
        k_full: None,
        w_full: None,
        q_values: None,
        provenance: json!({}),
    }
}

pub fn gzip(data: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

/// Read every entry of a ZIP archive (name -> bytes), preserving archive order.
pub fn unzip(data: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut za = zip::ZipArchive::new(std::io::Cursor::new(data)).unwrap();
    (0..za.len())
        .map(|i| {
            let mut f = za.by_index(i).unwrap();
            let mut buf = Vec::new();
            f.read_to_end(&mut buf).unwrap();
            (f.name().to_string(), buf)
        })
        .collect()
}

pub fn entry<'a>(files: &'a [(String, Vec<u8>)], name: &str) -> &'a [u8] {
    &files.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("missing {name}")).1
}
