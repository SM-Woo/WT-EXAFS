use num_complex::Complex64;
use serde_json::{json, Value};
use std::{cell::Cell, sync::OnceLock};
use wtexafs_core::*;

#[test]
fn not_a_knot_resampling_reproduces_a_cubic_on_irregular_knots() {
    let cubic = |x: f64| (x - 1.) * (x + 2.) * (x - 0.4);
    let x = vec![0.1, 0.6, 0.9, 1.2, 2.6, 4.];
    let y = x.iter().copied().map(cubic).collect();
    let s = Spectrum::new(x, y, "cubic");
    let p = WTParams {
        w_target: 0.,
        n_r: 2,
        k_min: Some(0.3),
        k_max: Some(3.8),
        dk_resample: 0.055,
        ..Default::default()
    };
    let wt = compute_cwt(&s, &p, None).unwrap();
    for (x, y) in wt.k.iter().zip(&wt.chi_weighted) {
        assert!((y - cubic(*x)).abs() < 1e-12);
    }
}

#[test]
fn corrected_morlet_support_across_carriers() {
    // Python _stationary_support on the irregular grid below at q = 1.
    let s = Spectrum::new(vec![0., 0.27, 2., 17.], vec![1.; 4], "COI");
    for (u, near, interior) in [
        (0.005, 0.5070895412118729, 0.9769945777126106),
        (0.08, 0.507545342987613, 0.9771040462328521),
        (0.081, 0.507556826004584, 0.9771068025260115),
        (0.3, 0.513327462096293, 0.9784820017226866),
        (1., 0.5594701539779412, 0.9885296623243992),
        (4., 0.6486291142690305, 0.9976601740707151),
        (8., 0.648709109273505, 0.9976611325094764),
        (9.999, 0.6487091092735064, 0.9976611325094764),
        (10., 0.6487091092735064, 0.9976611325094764),
    ] {
        let p = WTParams {
            kappa: u,
            r_min: u / 2.,
            r_max: u,
            n_r: 2,
            grid_mode: GridMode::NonuniformDirect,
            padding: PaddingKind::None,
            ..Default::default()
        };
        let w = compute_cwt(&s, &p, None).unwrap();
        for (a, b) in w.coi_support.iter().zip([0.5, near, interior, 0.5]) {
            assert!((a - b).abs() < 1e-11, "u={u}, {a} vs {b}");
        }
    }
}

fn oracle() -> &'static Value {
    static FIXTURE: OnceLock<Value> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        serde_json::from_str(include_str!("../../fixtures/python_oracle.json")).unwrap()
    })
}
fn scalar(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(scalar).collect()
}
fn indices(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|i| i.as_u64().unwrap() as usize)
        .collect()
}
fn path() -> FeffPath {
    let mut v = oracle()["feff_path"].clone();
    for field in ["feff_version", "absorber", "scatterer"] {
        v[field] = json!("fixture")
    }
    v["metadata"] = json!({});
    serde_json::from_value(v).unwrap()
}
struct Errors {
    label: &'static str,
    max: Cell<f64>,
}
impl Errors {
    fn new(label: &'static str) -> Self {
        Self {
            label,
            max: Cell::new(0.),
        }
    }
    fn compare(&self, key: &str, a: f64, b: f64) {
        let err = (a - b).abs();
        assert!(
            err < 1e-10,
            "{} {key}: {a} vs {b}, error {err:e}",
            self.label
        );
        self.max.set(self.max.get().max(err))
    }
    fn value(&self, key: &str, a: f64, b: &Value) {
        self.compare(key, a, scalar(b))
    }
    fn json(&self, a: &Value, b: &Value) {
        for (k, v) in b.as_object().unwrap() {
            if v.is_number() {
                self.value(k, scalar(&a[k]), v)
            } else {
                assert_eq!(&a[k], v, "{k}")
            }
        }
    }
    fn report(&self) {
        println!("{} max oracle error {:.4e}", self.label, self.max.get())
    }
}
#[test]
fn synthetic_oracle() {
    let s = make_two_shell_exafs();
    let e = Errors::new("synthetic");
    for (k, v) in [("k", s.k), ("y", s.y)] {
        let expected = numbers(&oracle()["synthetic_two_shell"][k]);
        assert_eq!(v.len(), expected.len());
        for (a, b) in v.iter().zip(expected) {
            e.compare(k, *a, b)
        }
    }
    e.report()
}
#[test]
fn analytic_wavelets() {
    let d = &oracle()["wavelets"];
    let e = Errors::new("analytic wavelets");
    let native = MotherNormMode::Native;
    for (name, k, s, n) in [
        ("morlet_5_1", 5., 1., 0.),
        ("morlet_small", 0.005, 0.8, 0.),
        ("cauchy_4", 0., 0., 4.),
        ("cauchy_150", 0., 0., 150.),
    ] {
        let c = &d[name];
        let is_m = n == 0.;
        let mut p = WTParams {
            kappa: k,
            sigma: s,
            n_order: n,
            wavelet: if is_m {
                WaveletKind::Morlet
            } else {
                WaveletKind::Cauchy
            },
            ..Default::default()
        };
        let norm = if is_m {
            morlet_norm_l2(k, s)
        } else {
            cauchy_norm_l2(n)
        }
        .unwrap();
        e.value(name, norm, &c["norm_l2"]);
        let (cp, cm) = if is_m {
            morlet_admissibility(k, s)
        } else {
            cauchy_admissibility(n)
        }
        .unwrap();
        e.value("c_plus", cp, &c["admissibility"][0]);
        e.value("c_minus", cm, &c["admissibility"][1]);
        if c["psi_re"].is_array() {
            for (i, x) in numbers(&d["xs"]).into_iter().enumerate() {
                let psi = if is_m {
                    morlet_psi(x, k, s, native)
                } else {
                    cauchy_psi(x, n, native)
                }
                .unwrap();
                e.value("psi real", psi.re, &c["psi_re"][i]);
                e.value("psi imag", psi.im, &c["psi_im"][i])
            }
            for (i, z) in numbers(&d["zs"]).into_iter().enumerate() {
                let psi = if is_m {
                    morlet_psi_hat(z, k, s, native)
                } else {
                    cauchy_psi_hat(z, n, native)
                }
                .unwrap();
                e.value("psi_hat", psi, &c["psi_hat"][i])
            }
        }
        if c["resolution_r2"].is_object() {
            e.json(
                &json!(compute_resolution(2., &p, None, None).unwrap()),
                &c["resolution_r2"],
            )
        }
        for (key, mode) in [("ridge_l1", NormMode::L1), ("ridge_l2", NormMode::L2)] {
            if c[key].is_number() {
                p.norm_mode = mode;
                e.value(key, single_tone_ridge_z(&p).unwrap(), &c[key])
            }
        }
    }
    e.report()
}
fn compare_wt(e: &Errors, w: &WTResult, d: &Value) {
    assert_eq!(w.n_k(), d["n_k"].as_u64().unwrap() as usize);
    assert_eq!(w.n_r(), d["n_r"].as_u64().unwrap() as usize);
    for (key, grid) in [("k_first_last", &w.k), ("r_first_last", &w.r)] {
        e.value(key, grid[0], &d[key][0]);
        e.value(key, *grid.last().unwrap(), &d[key][1])
    }
    for (ii, i) in indices(&d["r_indices"]).into_iter().enumerate() {
        for (jj, j) in indices(&d["k_indices"]).into_iter().enumerate() {
            let a = i * w.n_k() + j;
            for (key, val) in [
                ("w_real", w.w_complex[a].re),
                ("w_imag", w.w_complex[a].im),
                ("coi_support", w.coi_support[a]),
                ("coi_taper_support", w.coi_taper_support[a]),
            ] {
                e.value(key, val, &d[key][ii][jj])
            }
            assert_eq!(w.coi_valid[a], d["coi_valid"][ii][jj].as_bool().unwrap())
        }
    }
    e.json(&json!(w.peak.as_ref().unwrap()), &d["peak"]);
    assert_eq!(w.r_axis_unit, d["r_axis_unit"]);
    for (key, opt) in [
        ("r_nyquist", w.r_nyquist),
        ("delta_r_range", w.delta_r_range),
    ] {
        if let Some(v) = opt {
            e.value(key, v, &d[key])
        } else {
            assert!(d[key].is_null())
        }
    }
    if let Some(ft) = &w.ft {
        let f = &d["ft"];
        assert_eq!(ft.r.len(), f["n_ft"].as_u64().unwrap() as usize);
        for key in ["r", "real", "imag", "magnitude"] {
            let a = match key {
                "r" => &ft.r,
                "real" => &ft.real,
                "imag" => &ft.imag,
                _ => &ft.magnitude,
            };
            for (i, j) in indices(&f["indices"]).into_iter().enumerate() {
                e.value(key, a[j], &f[key][i])
            }
        }
    } else {
        assert!(d["ft"].is_null())
    }
}
fn compare_iwt(e: &Errors, i: &IWTResult, c: &Value) {
    e.value("r_sq", i.r_sq.unwrap(), &c["r_sq"]);
    e.value("nrmse", i.nrmse.unwrap(), &c["nrmse"]);
    if c["c_plus"].is_number() {
        e.value("c_plus", i.c_plus, &c["c_plus"]);
        e.value("c_minus", i.c_minus, &c["c_minus"])
    }
    for (j, idx) in indices(&c["sample_indices"]).into_iter().enumerate() {
        e.value(
            "reconstructed",
            i.f_reconstructed[idx],
            &c["f_reconstructed"][j],
        )
    }
}
fn case(name: &'static str) {
    let d = &oracle()["cases"][name];
    let p: WTParams = serde_json::from_value(d["params"].clone()).unwrap();
    let path = path();
    let mut s = make_two_shell_exafs();
    if name.starts_with("hama") {
        let h = &oracle()["hama_spectrum"];
        s = Spectrum::new(numbers(&h["k"]), numbers(&h["y"]), "HAMA");
        s.w_in = scalar(&h["w_in"])
    }
    let e = Errors::new(name);
    let w = compute_cwt(&s, &p, Some(&path)).unwrap();
    compare_wt(&e, &w, &d["wt"]);
    if d["provenance_fit"].is_object() {
        e.json(&w.provenance, &d["provenance_fit"])
    }
    if d["iwt_full"].is_object() {
        compare_iwt(&e, &compute_iwt(&w, None).unwrap(), &d["iwt_full"])
    }
    if d["roi_ellipse"].is_object() {
        let roi = serde_json::from_value(d["roi_ellipse"].clone()).unwrap();
        let mask = roi_mask(&roi, &w.k, &w.r).unwrap();
        compare_iwt(
            &e,
            &compute_iwt(&w, Some(&mask)).unwrap(),
            &d["iwt_roi_ellipse"],
        )
    }
    e.report()
}
#[test]
fn morlet_oracle() {
    case("morlet_l2")
}
#[test]
fn cauchy_oracle() {
    case("cauchy_l1_mirror")
}
#[test]
fn hama_oracle() {
    case("hama_nonuniform_admissibility")
}
#[test]
fn funke_oracle() {
    case("feff_funke2007")
}
#[test]
fn local_feff_oracle() {
    case("feff_local_filter")
}
#[test]
fn feff_resolutions() {
    let path = path();
    let e = Errors::new("FEFF resolutions");
    for (name, key, r, b) in [
        ("feff_funke2007", "feff_funke_res_s1", 1., None),
        ("feff_local_filter", "feff_local_res_r2_b7", 2., Some(7.)),
    ] {
        let p: WTParams =
            serde_json::from_value(oracle()["cases"][name]["params"].clone()).unwrap();
        let res = compute_resolution(r, &p, Some(&path), b).unwrap();
        e.json(&json!(res), &oracle()["wavelets"][key])
    }
    e.report()
}
#[test]
fn fft_direct_and_roi_complement() {
    let s = make_two_shell_exafs();
    let p = WTParams {
        k_min: Some(2.),
        k_max: Some(8.),
        dk_resample: 0.13,
        n_r: 7,
        ..Default::default()
    };
    for wavelet in [
        WaveletKind::Morlet,
        WaveletKind::Cauchy,
        WaveletKind::FeffLocalFilter,
        WaveletKind::FeffFunke2007,
    ] {
        let path = path();
        let p = WTParams {
            wavelet,
            n_order: 8.,
            ..p.clone()
        };
        let fft = compute_cwt(&s, &p, Some(&path)).unwrap();
        let direct = compute_cwt(
            &s,
            &WTParams {
                grid_mode: GridMode::UniformDirect,
                ..p
            },
            Some(&path),
        )
        .unwrap();
        let err = fft
            .w_full
            .as_ref()
            .unwrap()
            .iter()
            .zip(direct.w_full.as_ref().unwrap())
            .map(|(a, b)| (a - b).norm())
            .fold(0., f64::max);
        assert!(err < 1e-12, "{wavelet:?} FFT/direct {err:e}");
        if wavelet == WaveletKind::Morlet {
            let mask = roi_mask(
                &RoiSpec {
                    shape: RoiShape::Ellipse,
                    k_min: 2.4,
                    k_max: 7.6,
                    r_min: 1.,
                    r_max: 4.,
                    taper_width: 0.2,
                },
                &fft.k,
                &fft.r,
            )
            .unwrap();
            let comp: Vec<_> = mask.iter().map(|v| 1. - v).collect();
            let full = compute_iwt(&fft, None).unwrap();
            let a = compute_iwt(&fft, Some(&mask)).unwrap();
            let b = compute_iwt(&fft, Some(&comp)).unwrap();
            let error = (0..fft.n_k())
                .map(|i| {
                    (a.f_reconstructed[i] + b.f_reconstructed[i] - full.f_reconstructed[i]).abs()
                })
                .fold(0., f64::max);
            assert!(error < 1e-13);
            println!("ROI complement {error:e}");
        }
        println!("{wavelet:?} FFT/direct {err:e}");
    }
}
#[test]
fn invalid_inputs_and_zero_signal() {
    for x in [vec![], vec![1.], vec![0., 0.], vec![0., f64::NAN]] {
        assert!(trapezoid_weights(&x).is_err())
    }
    assert!(morlet_norm_l2(0., 1.).is_err());
    assert!(cauchy_psi(0., 0.5, MotherNormMode::Native).is_err());
    assert!(cauchy_psi_hat(500., 500., MotherNormMode::UnitL2)
        .unwrap()
        .is_finite());
    let s = Spectrum::new(vec![0., 1., 2., 3.], vec![0.; 4], "zero");
    let p = WTParams {
        n_r: 3,
        coi_threshold: 0.,
        ..Default::default()
    };
    let wt = compute_cwt(&s, &p, None).unwrap();
    assert!(wt.peak.as_ref().unwrap().is_tied);
    assert!(wt.w_complex.iter().all(|z| *z == Complex64::default()));
    let iwt = compute_iwt(&wt, None).unwrap();
    assert!(iwt.nrmse.is_none());
    assert!(compute_iwt(&wt, Some(&[2.])).is_err());
    assert!(compute_cwt(
        &s,
        &WTParams {
            wavelet: WaveletKind::FeffLocalFilter,
            ..p
        },
        None
    )
    .is_err())
}
