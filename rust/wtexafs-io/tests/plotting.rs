//! Publication 3-panel vector PDF + SVG tests (mirrors tests/test_plotting.py).
mod common;

use common::{make_wt, res};
use wtexafs_io::wtexafs_core::{IWTResult, ResolutionInfo, WTComponent};
use wtexafs_io::{render_three_panel_pdf_bytes, render_three_panel_svg, PlotOptions};

fn resolutions() -> Vec<ResolutionInfo> {
    vec![res(2.5, 0.8, 0.3, 0.9, 1.3, 0.25, 0.45, "Å"), res(4.0, 0.5, 0.5, 0.6, 0.6, 0.6, 0.6, "Å")]
}

fn opts() -> PlotOptions {
    PlotOptions::default()
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn ascii_at(pdf: &[u8], at: usize, n: usize) -> String {
    String::from_utf8_lossy(&pdf[at..(at + n).min(pdf.len())]).into_owned()
}

/// Structural PDF validation (byte offsets): header, every xref entry, trailer, EOF.
fn assert_valid_pdf(pdf: &[u8]) {
    assert!(pdf.starts_with(b"%PDF-"), "missing %PDF- header");
    let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]).into_owned();
    assert!(tail.trim_end().ends_with("%%EOF"));
    let sx = tail.rfind("startxref").expect("startxref");
    let off: usize = tail[sx + 9..].split_whitespace().next().unwrap().parse().unwrap();
    let xref = ascii_at(pdf, off, 20 * 64);
    assert!(xref.starts_with("xref"), "startxref must point at the xref table");
    let mut lines = xref.lines().skip(1);
    let header: Vec<usize> = lines.next().unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
    assert!(header[1] >= 7);
    for (n, line) in lines.take(header[1]).enumerate().skip(1) {
        let o: usize = line[..10].parse().unwrap();
        assert!(ascii_at(pdf, o, 16).starts_with(&format!("{n} 0 obj")), "xref entry {n} -> {o}");
    }
    assert!(find(&pdf[off..], b"trailer").is_some());
    for needle in ["/Type /Catalog", "/Helvetica", "/Symbol", "/Subtype /Image", "/FlateDecode", "/WinAnsiEncoding"] {
        assert!(find(pdf, needle.as_bytes()).is_some(), "PDF lacks {needle}");
    }
}

#[test]
fn three_panel_pdf_and_svg_with_iwt_and_resolutions() {
    let wt = make_wt("Å", true);
    let iwt = IWTResult {
        k: wt.k_proc.clone(),
        f_target: wt.f_signal.clone(),
        f_reconstructed: wt.f_signal.clone(),
        residual: vec![0.0; wt.k.len()],
        r_sq: Some(0.0),
        nrmse: Some(0.0),
        c_plus: 1.0,
        c_minus: 0.0,
        roi_applied: false,
        warnings: vec![],
    };
    for use_fwhm in [false, true] {
        let o = PlotOptions { use_fwhm, ..opts() };
        let pdf = render_three_panel_pdf_bytes(&wt, Some(&iwt), Some(&resolutions()), &o).unwrap();
        assert!(pdf.len() > 1000);
        assert_valid_pdf(&pdf);
        let svg = render_three_panel_svg(&wt, Some(&iwt), Some(&resolutions()), &o).unwrap();
        assert!(svg[..500].contains("<svg"));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("data:image/png;base64,"));
        for label in ["|FT|", "iWT", "window", "|W|", "R' (Å, phase-uncorrected)", "ΔR_range ≈ 0.17 Å"] {
            assert!(svg.contains(label), "SVG lacks {label}");
        }
        // asymmetric 4-quarter resolution ellipses are dashed orange outlines
        assert_eq!(svg.matches("stroke=\"#ffa500\" stroke-width=\"1\" stroke-linejoin=\"round\" stroke-dasharray").count(), 2);
        assert!(svg.contains("stroke=\"#ff0000\" stroke-width=\"0.8\" stroke-linejoin=\"round\" stroke-dasharray"), "Nyquist line");
        assert!(svg.contains("stroke-opacity=\"0.7\""), "contours");
        assert!(svg.contains("fill-opacity=\"0.35\""), "COI shading");
    }
}

#[test]
fn dimensionless_axis_two_panel() {
    let wt = make_wt("dimensionless", true);
    let o = PlotOptions { component: WTComponent::Phase, ..opts() };
    let svg = render_three_panel_svg(&wt, None, Some(&resolutions()), &o).unwrap();
    assert!(!svg.contains("|FT|"), "no FT panel on s-axis");
    assert!(svg.contains("s (dimensionless)") && svg.contains("arg W (rad)"));
    assert!(!svg.contains("#ffa500"), "Å resolution widths never overlaid on s-axis");
    assert!(!svg.contains("ΔR_range"), "Nyquist annotations only on Å axis");
    assert_valid_pdf(&render_three_panel_pdf_bytes(&wt, None, Some(&resolutions()), &o).unwrap());
}

#[test]
fn resolution_without_vertical_width_draws_finite_k_bar_only() {
    for unit in ["dimensionless", "Å"] {
        for use_fwhm in [false, true] {
            let wt = make_wt(unit, true);
            let mut r = resolutions()[0].clone();
            r.axis_unit = unit.into();
            r.sigma_r = f64::NAN;
            r.fwhm_r_left = f64::NAN;
            r.fwhm_r_right = f64::NAN;
            let o = PlotOptions { use_fwhm, show_contours: false, ..opts() };
            let svg = render_three_panel_svg(&wt, None, Some(&[r]), &o).unwrap();
            let bars: Vec<&str> = svg.lines().filter(|l| l.contains("#ffa500")).collect();
            assert_eq!(bars.len(), 1, "exactly one horizontal k-bar ({unit}, fwhm={use_fwhm})");
            assert!(!bars[0].contains("dasharray") && !bars[0].to_lowercase().contains("nan"));
            let d = &bars[0][bars[0].find("d=\"M").unwrap() + 4..];
            let nums: Vec<f64> = d[..d.find('"').unwrap()]
                .split(|c| c == 'L' || c == ' ')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().unwrap())
                .collect();
            assert_eq!(nums.len(), 4);
            assert!(nums.iter().all(|v| v.is_finite()));
            assert_eq!(nums[1], nums[3], "horizontal");
        }
    }
}

#[test]
fn resolution_uses_width_reference_offsets() {
    // r_mode_offset for FWHM, r_center_offset for 1σ: bars land at different heights.
    let wt = make_wt("Å", true);
    let bar_y = |use_fwhm: bool| -> f64 {
        let mut r = resolutions()[0].clone();
        r.r_mode_offset = -0.25;
        r.r_center_offset = 0.5;
        let o = PlotOptions { use_fwhm, show_contours: false, ..opts() };
        let svg = render_three_panel_svg(&wt, None, Some(&[r]), &o).unwrap();
        let line = svg.lines().find(|l| l.contains("#ffa500") && !l.contains("dasharray") && {
            let d = &l[l.find("d=\"M").unwrap() + 4..];
            let v: Vec<&str> = d[..d.find('"').unwrap()].split(|c| c == 'L' || c == ' ').collect();
            v[1] == v[3]
        }).unwrap();
        let d = &line[line.find("d=\"M").unwrap() + 4..];
        d.split(|c| c == 'L' || c == ' ').nth(1).unwrap().parse().unwrap()
    };
    let (y_fwhm, y_sigma) = (bar_y(true), bar_y(false));
    // center axis: R' 0.5..6 over 0.75 of the height; R' + 0.5 vs R' - 0.25 → sigma bar is higher (smaller y)
    assert!(y_sigma < y_fwhm);
}

#[test]
fn mask_coi_and_all_components_colormaps() {
    let wt = make_wt("Å", true);
    let original = wt.w_complex.clone();
    for mask in [true, false] {
        let o = PlotOptions { component: WTComponent::Real, mask_coi: mask, show_coi: false, ..opts() };
        assert_valid_pdf(&render_three_panel_pdf_bytes(&wt, None, None, &o).unwrap());
        let svg = render_three_panel_svg(&wt, None, None, &o).unwrap();
        assert!(svg.contains("Re W") && !svg.contains("fill-opacity=\"0.35\""));
    }
    assert_eq!(wt.w_complex, original, "rendering never mutates coefficients");
    for cmap in ["viridis", "inferno", "plasma", "RdBu", "rainbow"] {
        for component in [WTComponent::Magnitude, WTComponent::Real, WTComponent::Imag, WTComponent::Phase] {
            let o = PlotOptions { cmap: cmap.into(), component, ..opts() };
            render_three_panel_pdf_bytes(&wt, None, None, &o).unwrap();
        }
    }
    let bad = PlotOptions { cmap: "jet".into(), ..opts() };
    assert!(render_three_panel_pdf_bytes(&wt, None, None, &bad).is_err());
}

#[test]
fn no_ft_and_explicit_limits_and_nonuniform_grid() {
    let mut wt = make_wt("Å", false);
    let o = PlotOptions { vmin: Some(0.0), vmax: Some(0.5), ..opts() };
    let svg = render_three_panel_svg(&wt, None, None, &o).unwrap();
    assert!(!svg.contains("|FT|") && svg.contains("R' (Å, phase-uncorrected)"));
    // non-uniform k grid -> resampled nearest-cell heatmap
    for (i, v) in wt.k.iter_mut().enumerate() {
        *v += 0.001 * (i * i) as f64;
    }
    assert_valid_pdf(&render_three_panel_pdf_bytes(&wt, None, None, &o).unwrap());
    let opts_json: PlotOptions = serde_json::from_str(r#"{"cmap":"plasma","component":"imag","use_fwhm":true}"#).unwrap();
    assert!(opts_json.show_coi && opts_json.use_fwhm && opts_json.component == WTComponent::Imag);
}

/// Writes sample artifacts when `WTEXAFS_DUMP_DIR` is set (manual check with numpy/openpyxl/viewers).
#[test]
fn dump_artifacts_when_requested() {
    let Ok(dir) = std::env::var("WTEXAFS_DUMP_DIR") else { return };
    let dir = std::path::Path::new(&dir);
    let wt = make_wt("Å", true);
    let o = PlotOptions { use_fwhm: true, ..opts() };
    std::fs::write(dir.join("fig.pdf"), render_three_panel_pdf_bytes(&wt, None, Some(&resolutions()), &o).unwrap()).unwrap();
    std::fs::write(dir.join("fig.svg"), render_three_panel_svg(&wt, None, Some(&resolutions()), &o).unwrap()).unwrap();
    let wd = make_wt("dimensionless", true);
    let mut r = resolutions()[0].clone();
    r.axis_unit = "dimensionless".into();
    r.sigma_r = f64::NAN;
    let od = PlotOptions { cmap: "RdBu".into(), component: WTComponent::Real, mask_coi: true, ..opts() };
    std::fs::write(dir.join("fig_s.pdf"), render_three_panel_pdf_bytes(&wd, None, Some(&[r]), &od).unwrap()).unwrap();
    let fx = common::make_fixture(false);
    std::fs::write(dir.join("raw.npz"), wtexafs_io::export_lossless_npz_bytes(&fx).unwrap()).unwrap();
    let iwt = common::iwt_for(&fx);
    let rs = vec![common::res(1.0, 0.5, f64::NAN, 0.6, 0.6, f64::NAN, f64::NAN, "dimensionless")];
    std::fs::write(dir.join("o.xlsx"), wtexafs_io::export_origin_xlsx_bytes(&fx, Some(&iwt), true, Some(&rs), false).unwrap()).unwrap();
}
