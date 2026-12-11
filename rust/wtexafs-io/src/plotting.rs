//! Publication-grade 3-panel WT-EXAFS figure (parity with `wtexafs.plotting`), rendered to a
//! pure-Rust **vector PDF** (standard Helvetica/Symbol fonts, FlateDecode RGB heatmap image)
//! and a matching **SVG** (inline PNG heatmap) for client-side high-DPI rasterization.
//!
//! Layout: top = k^w chi(k) + window (+ iWT); left = |FT| (Å axis only, inverted x);
//! center = WT map with contours, COI shading/boundary, Nyquist line, peak marker and
//! resolution ellipses/bars; right = colorbar.

use crate::util::fmt_g;
use crate::{verr, IoResult};
use flate2::write::ZlibEncoder;
use flate2::Compression;
use pdf_writer::{Content, Filter, Finish, Name, Pdf, Rect, Ref, Str};
use serde::Deserialize;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use wtexafs_core::{IWTResult, ResolutionInfo, WTComponent, WTResult};

const FIG_W: f64 = 612.0; // 8.5 in
const FIG_H: f64 = 540.0; // 7.5 in
const TICK_FS: f64 = 8.0;
const LABEL_FS: f64 = 9.0;

/// Figure options (defaults match `render_three_panel_figure`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct PlotOptions {
    pub component: WTComponent,
    pub show_coi: bool,
    pub show_contours: bool,
    pub show_nyquist: bool,
    pub use_fwhm: bool,
    pub cmap: String,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub mask_coi: bool,
}

impl Default for PlotOptions {
    fn default() -> Self {
        Self {
            component: WTComponent::Magnitude,
            show_coi: true,
            show_contours: true,
            show_nyquist: true,
            use_fwhm: false,
            cmap: "viridis".into(),
            vmin: None,
            vmax: None,
            mask_coi: false,
        }
    }
}

// --------------------------------------------------------------------------- colormaps

type Rgb = [f64; 3];
const BLACK: Rgb = [0.0, 0.0, 0.0];
const WHITE: Rgb = [1.0, 1.0, 1.0];
const RED: Rgb = [1.0, 0.0, 0.0];
const ORANGE: Rgb = [1.0, 0.647, 0.0];
const TAB_BLUE: Rgb = [0.122, 0.467, 0.706];
const TAB_RED: Rgb = [0.839, 0.153, 0.157];

const VIRIDIS: [u32; 10] =
    [0x440154, 0x482878, 0x3e4989, 0x31688e, 0x26828e, 0x1f9e89, 0x35b779, 0x6ece58, 0xb5de2b, 0xfde725];
const INFERNO: [u32; 10] =
    [0x000004, 0x1b0c41, 0x4a0c6b, 0x781c6d, 0xa52c60, 0xcf4446, 0xed6925, 0xfb9b06, 0xf7d13d, 0xfcffa4];
const PLASMA: [u32; 10] =
    [0x0d0887, 0x46039f, 0x7201a8, 0x9c179e, 0xbd3786, 0xd8576b, 0xed7953, 0xfb9f3a, 0xfdca26, 0xf0f921];
const RDBU: [u32; 11] = [
    0x67001f, 0xb2182b, 0xd6604d, 0xf4a582, 0xfddbc7, 0xf7f7f7, 0xd1e5f0, 0x92c5de, 0x4393c3, 0x2166ac,
    0x053061,
];

#[derive(Clone, Copy)]
enum Cmap {
    Stops(&'static [u32]),
    Rainbow,
}

impl Cmap {
    fn parse(name: &str) -> Option<Self> {
        Some(match name.to_ascii_lowercase().as_str() {
            "viridis" => Cmap::Stops(&VIRIDIS),
            "inferno" => Cmap::Stops(&INFERNO),
            "plasma" => Cmap::Stops(&PLASMA),
            "rdbu" => Cmap::Stops(&RDBU),
            "rainbow" => Cmap::Rainbow,
            _ => return None,
        })
    }

    fn at(self, t: f64) -> [u8; 3] {
        let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
        let c = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        match self {
            Cmap::Rainbow => {
                let pi = std::f64::consts::PI;
                [c((2.0 * t - 0.5).abs()), c((pi * t).sin()), c((pi * t / 2.0).cos())]
            }
            Cmap::Stops(s) => {
                let x = t * (s.len() - 1) as f64;
                let i = (x.floor() as usize).min(s.len() - 2);
                let f = x - i as f64;
                let ch = |v: u32, sh: u32| ((v >> sh) & 0xff) as f64;
                let mix = |sh| (ch(s[i], sh) * (1.0 - f) + ch(s[i + 1], sh) * f).round() as u8;
                [mix(16), mix(8), mix(0)]
            }
        }
    }
}

// --------------------------------------------------------------------------- scene

#[derive(Clone)]
struct Stroke {
    color: Rgb,
    width: f64,
    dash: Option<Vec<f64>>,
    alpha: f64,
}

fn stroke(color: Rgb, width: f64) -> Stroke {
    Stroke { color, width, dash: None, alpha: 1.0 }
}

#[derive(Clone, Copy, PartialEq)]
enum Anchor {
    Start,
    Middle,
    End,
}

#[derive(Clone)]
struct Span {
    text: String,
    sup: bool,
}

fn plain(s: &str) -> Vec<Span> {
    vec![Span { text: s.to_string(), sup: false }]
}

fn rich(parts: &[(&str, bool)]) -> Vec<Span> {
    parts.iter().map(|(t, s)| Span { text: t.to_string(), sup: *s }).collect()
}

struct Image {
    px_w: usize,
    px_h: usize,
    rgb: Vec<u8>,
}

enum Prim {
    /// Polylines (figure coordinates, y down); `closed` closes every subpath.
    Path { subpaths: Vec<Vec<(f64, f64)>>, closed: bool, stroke: Option<Stroke>, fill: Option<(Rgb, f64)> },
    Text { x: f64, y: f64, spans: Vec<Span>, size: f64, anchor: Anchor, color: Rgb, rot90: bool },
    Image { x: f64, y: f64, w: f64, h: f64, img: usize },
    ClipStart { x: f64, y: f64, w: f64, h: f64 },
    ClipEnd,
}

#[derive(Default)]
struct Scene {
    prims: Vec<Prim>,
    images: Vec<Image>,
}

impl Scene {
    fn polyline(&mut self, pts: Vec<(f64, f64)>, s: Stroke) {
        // Break at non-finite points (matplotlib behaviour for NaN gaps).
        let mut subs = Vec::new();
        let mut cur = Vec::new();
        for p in pts {
            if p.0.is_finite() && p.1.is_finite() {
                cur.push(p);
            } else if !cur.is_empty() {
                subs.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            subs.push(cur);
        }
        subs.retain(|s: &Vec<(f64, f64)>| s.len() >= 2);
        if !subs.is_empty() {
            self.prims.push(Prim::Path { subpaths: subs, closed: false, stroke: Some(s), fill: None });
        }
    }

    fn text(&mut self, x: f64, y: f64, spans: Vec<Span>, size: f64, anchor: Anchor, rot90: bool) {
        self.prims.push(Prim::Text { x, y, spans, size, anchor, color: BLACK, rot90 });
    }

    fn rect_stroke(&mut self, x: f64, y: f64, w: f64, h: f64, s: Stroke) {
        self.prims.push(Prim::Path {
            subpaths: vec![vec![(x, y), (x + w, y), (x + w, y + h), (x, y + h)]],
            closed: true,
            stroke: Some(s),
            fill: None,
        });
    }

    fn image(&mut self, x: f64, y: f64, w: f64, h: f64, img: Image) {
        self.images.push(img);
        self.prims.push(Prim::Image { x, y, w, h, img: self.images.len() - 1 });
    }
}

// --------------------------------------------------------------------------- fonts / text metrics

#[rustfmt::skip]
const HELV: [u16; 95] = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
    333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
];

#[derive(Clone, Copy, PartialEq)]
enum Font {
    Helv,
    Symbol,
}

/// Map a char to (PDF font, single-byte code, advance width / 1000 em).
fn glyph(c: char) -> (Font, u8, f64) {
    let u = c as u32;
    if (0x20..0x7f).contains(&u) {
        return (Font::Helv, u as u8, HELV[(u - 0x20) as usize] as f64);
    }
    let sym = |b: u8| (Font::Symbol, b, 600.0);
    match c {
        '\u{2212}' | '\u{207b}' => (Font::Helv, b'-', 333.0),
        '\u{c5}' => (Font::Helv, 0xc5, 667.0),
        '\u{b9}' | '\u{b2}' | '\u{b3}' => (Font::Helv, u as u8, 333.0),
        '\u{a0}'..='\u{ff}' => (Font::Helv, u as u8, 584.0),
        '\u{2248}' => (Font::Symbol, 0xbb, 549.0),
        '\u{2264}' => sym(0xa3),
        '\u{2265}' => sym(0xb3),
        '\u{221e}' => sym(0xa5),
        'χ' => (Font::Symbol, b'c', 549.0),
        'Δ' => (Font::Symbol, b'D', 612.0),
        'α' => sym(b'a'), 'β' => sym(b'b'), 'δ' => sym(b'd'), 'ε' => sym(b'e'), 'φ' => sym(b'f'),
        'γ' => sym(b'g'), 'η' => sym(b'h'), 'ι' => sym(b'i'), 'κ' => sym(b'k'), 'λ' => sym(b'l'),
        'μ' => sym(b'm'), 'ν' => sym(b'n'), 'π' => sym(b'p'), 'θ' => sym(b'q'), 'ρ' => sym(b'r'),
        'σ' => sym(b's'), 'τ' => sym(b't'), 'ω' => sym(b'w'), 'ξ' => sym(b'x'), 'ψ' => sym(b'y'),
        'ζ' => sym(b'z'), 'Σ' => sym(b'S'), 'Ω' => sym(b'W'), 'Φ' => sym(b'F'), 'Γ' => sym(b'G'),
        'Λ' => sym(b'L'), 'Π' => sym(b'P'), 'Θ' => sym(b'Q'), 'Ψ' => sym(b'Y'),
        _ => (Font::Helv, b'?', 556.0),
    }
}

const SUP_SCALE: f64 = 0.7;
const SUP_RISE: f64 = 0.38;

fn text_width(spans: &[Span], size: f64) -> f64 {
    spans
        .iter()
        .map(|s| {
            let fs = if s.sup { size * SUP_SCALE } else { size };
            s.text.chars().map(|c| glyph(c).2).sum::<f64>() * fs / 1000.0
        })
        .sum()
}

// --------------------------------------------------------------------------- axes helpers

#[derive(Clone, Copy)]
struct Ax {
    x0: f64,
    y0: f64,
    w: f64,
    h: f64,
    xl: (f64, f64),
    yl: (f64, f64),
}

impl Ax {
    fn fx(&self, x: f64) -> f64 {
        self.x0 + (x - self.xl.0) / (self.xl.1 - self.xl.0) * self.w
    }
    fn fy(&self, y: f64) -> f64 {
        self.y0 + self.h - (y - self.yl.0) / (self.yl.1 - self.yl.0) * self.h
    }
    fn pt(&self, x: f64, y: f64) -> (f64, f64) {
        (self.fx(x), self.fy(y))
    }
    fn clip(&self, sc: &mut Scene) {
        sc.prims.push(Prim::ClipStart { x: self.x0, y: self.y0, w: self.w, h: self.h });
    }
}

fn finite_lims(a: f64, b: f64) -> (f64, f64) {
    if !(a.is_finite() && b.is_finite()) {
        return (0.0, 1.0);
    }
    if a == b {
        let d = if a == 0.0 { 0.5 } else { a.abs() * 0.05 };
        return (a - d, b + d);
    }
    (a, b)
}

/// Data limits with matplotlib's 5% autoscale margins.
fn auto_lims(vals: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in vals.filter(|v| v.is_finite()) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !lo.is_finite() {
        return (0.0, 1.0);
    }
    let m = 0.05 * (hi - lo);
    finite_lims(lo - m, hi + m)
}

fn nice_ticks(a: f64, b: f64) -> (Vec<f64>, usize) {
    let (lo, hi) = (a.min(b), a.max(b));
    if !(hi > lo) || !lo.is_finite() || !hi.is_finite() {
        return (vec![], 0);
    }
    let raw = (hi - lo) / 5.0;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw * 0.999).unwrap_or(10.0 * mag);
    let mut decimals = (-(step.log10() + 1e-9).floor()).max(0.0) as usize;
    if ((step * 10f64.powi(decimals as i32)).round() - step * 10f64.powi(decimals as i32)).abs() > 1e-6 {
        decimals += 1;
    }
    let start = (lo / step - 1e-9).ceil();
    let mut ticks = Vec::new();
    let mut i = 0.0;
    while (start + i) * step <= hi + 1e-9 * step && ticks.len() < 50 {
        ticks.push((start + i) * step);
        i += 1.0;
    }
    (ticks, decimals.min(12))
}

fn tick_label(t: f64, decimals: usize) -> String {
    let s = format!("{t:.decimals$}");
    if s.trim_start_matches('-').chars().all(|c| c == '0' || c == '.') {
        s.trim_start_matches('-').to_string()
    } else {
        s.replace('-', "\u{2212}")
    }
}

/// Frame + outward ticks. Returns the widest y tick label (for y-label placement).
fn draw_frame(sc: &mut Scene, ax: &Ax, x_labels: bool, y_labels: bool, y_right: bool) -> f64 {
    let s = stroke(BLACK, 0.8);
    let tl = 3.5;
    let (xt, xd) = nice_ticks(ax.xl.0, ax.xl.1);
    for t in xt {
        let x = ax.fx(t);
        sc.polyline(vec![(x, ax.y0 + ax.h), (x, ax.y0 + ax.h + tl)], s.clone());
        if x_labels {
            sc.text(x, ax.y0 + ax.h + tl + 2.0 + TICK_FS * 0.72, plain(&tick_label(t, xd)), TICK_FS, Anchor::Middle, false);
        }
    }
    let (yt, yd) = nice_ticks(ax.yl.0, ax.yl.1);
    let mut max_w: f64 = 0.0;
    for t in yt {
        let y = ax.fy(t);
        let lab = plain(&tick_label(t, yd));
        max_w = max_w.max(text_width(&lab, TICK_FS));
        if y_right {
            let x = ax.x0 + ax.w;
            sc.polyline(vec![(x, y), (x + tl, y)], s.clone());
            if y_labels {
                sc.text(x + tl + 2.0, y + TICK_FS * 0.35, lab, TICK_FS, Anchor::Start, false);
            }
        } else {
            sc.polyline(vec![(ax.x0 - tl, y), (ax.x0, y)], s.clone());
            if y_labels {
                sc.text(ax.x0 - tl - 2.0, y + TICK_FS * 0.35, lab, TICK_FS, Anchor::End, false);
            }
        }
    }
    sc.rect_stroke(ax.x0, ax.y0, ax.w, ax.h, s);
    max_w
}

fn x_label(sc: &mut Scene, ax: &Ax, spans: Vec<Span>) {
    sc.text(ax.x0 + ax.w / 2.0, ax.y0 + ax.h + 3.5 + 2.0 + TICK_FS + 4.0 + LABEL_FS * 0.72, spans, LABEL_FS, Anchor::Middle, false);
}

fn y_label(sc: &mut Scene, ax: &Ax, spans: Vec<Span>, tick_w: f64) {
    sc.text(ax.x0 - 3.5 - 2.0 - tick_w - 4.0, ax.y0 + ax.h / 2.0, spans, LABEL_FS, Anchor::Middle, true);
}

// --------------------------------------------------------------------------- marching squares

/// Iso-lines of a row-major `ny x nx` grid at `level`, chained into polylines (data coords).
fn contour_lines(z: &[f64], xs: &[f64], ys: &[f64], level: f64) -> Vec<Vec<(f64, f64)>> {
    let (nx, ny) = (xs.len(), ys.len());
    if nx < 2 || ny < 2 {
        return vec![];
    }
    let v = |i: usize, j: usize| z[i * nx + j];
    // Edge ids: horizontal (i, j)-(i, j+1) -> 2*(i*nx+j); vertical (i, j)-(i+1, j) -> 2*(i*nx+j)+1.
    let hid = |i: usize, j: usize| 2 * (i * nx + j);
    let vid = |i: usize, j: usize| 2 * (i * nx + j) + 1;
    let point = |id: usize| -> (f64, f64) {
        let cell = id / 2;
        let (i, j) = (cell / nx, cell % nx);
        let (a, b, p0, p1) = if id % 2 == 0 {
            (v(i, j), v(i, j + 1), (xs[j], ys[i]), (xs[j + 1], ys[i]))
        } else {
            (v(i, j), v(i + 1, j), (xs[j], ys[i]), (xs[j], ys[i + 1]))
        };
        let t = if b != a { ((level - a) / (b - a)).clamp(0.0, 1.0) } else { 0.5 };
        (p0.0 + t * (p1.0 - p0.0), p0.1 + t * (p1.1 - p0.1))
    };
    let mut segs: Vec<(usize, usize)> = Vec::new();
    for i in 0..ny - 1 {
        for j in 0..nx - 1 {
            let c = [v(i, j), v(i, j + 1), v(i + 1, j + 1), v(i + 1, j)];
            if c.iter().any(|x| !x.is_finite()) {
                continue;
            }
            let case = c.iter().enumerate().fold(0u8, |acc, (b, &x)| acc | (u8::from(x >= level) << b));
            // edges: 0 bottom, 1 right, 2 top, 3 left
            let e = [hid(i, j), vid(i, j + 1), hid(i + 1, j), vid(i, j)];
            let center_hi = c.iter().sum::<f64>() / 4.0 >= level;
            let pairs: &[(usize, usize)] = match case {
                1 | 14 => &[(3, 0)],
                2 | 13 => &[(0, 1)],
                3 | 12 => &[(3, 1)],
                4 | 11 => &[(1, 2)],
                6 | 9 => &[(0, 2)],
                7 | 8 => &[(3, 2)],
                5 => if center_hi { &[(0, 1), (2, 3)] } else { &[(3, 0), (1, 2)] },
                10 => if center_hi { &[(3, 0), (1, 2)] } else { &[(0, 1), (2, 3)] },
                _ => &[],
            };
            segs.extend(pairs.iter().map(|&(a, b)| (e[a], e[b])));
        }
    }
    let mut at: HashMap<usize, Vec<usize>> = HashMap::new();
    for (n, &(a, b)) in segs.iter().enumerate() {
        at.entry(a).or_default().push(n);
        at.entry(b).or_default().push(n);
    }
    let mut used = vec![false; segs.len()];
    let mut lines = Vec::new();
    for s0 in 0..segs.len() {
        if used[s0] {
            continue;
        }
        used[s0] = true;
        let mut chain = std::collections::VecDeque::from([segs[s0].0, segs[s0].1]);
        for forward in [true, false] {
            loop {
                let end = if forward { *chain.back().unwrap() } else { *chain.front().unwrap() };
                let Some(&n) = at[&end].iter().find(|&&n| !used[n]) else { break };
                used[n] = true;
                let next = if segs[n].0 == end { segs[n].1 } else { segs[n].0 };
                if forward {
                    chain.push_back(next);
                } else {
                    chain.push_front(next);
                }
            }
        }
        lines.push(chain.into_iter().map(point).collect());
    }
    lines
}

// --------------------------------------------------------------------------- figure

fn quarter_ellipse(kc: f64, rc: f64, kl: f64, kr: f64, rd: f64, ru: f64) -> Vec<(f64, f64)> {
    let n = 24;
    let mut pts = Vec::with_capacity(4 * n);
    for ((ax, ay), (t0, t1)) in [((kr, ru), (0.0, 0.5)), ((kl, ru), (0.5, 1.0)), ((kl, rd), (1.0, 1.5)), ((kr, rd), (1.5, 2.0))] {
        for s in 0..n {
            let t = (t0 + (t1 - t0) * s as f64 / (n - 1) as f64) * std::f64::consts::PI;
            pts.push((kc + ax * t.cos(), rc + ay * t.sin()));
        }
    }
    pts
}

fn draw_resolution(sc: &mut Scene, ax: &Ax, res: &ResolutionInfo, kc: f64, use_fwhm: bool) {
    let (kl, kr, rd, ru) = if use_fwhm {
        (res.fwhm_k_left, res.fwhm_k_right, res.fwhm_r_left, res.fwhm_r_right)
    } else {
        (res.sigma_k, res.sigma_k, res.sigma_r, res.sigma_r)
    };
    let rc = res.r_coord + if use_fwhm { res.r_mode_offset } else { res.r_center_offset };
    if ![kc, rc, kl, kr].iter().all(|v| v.is_finite()) {
        return;
    }
    sc.polyline(vec![ax.pt(kc - kl, rc), ax.pt(kc + kr, rc)], stroke(ORANGE, 0.8));
    if res.axis_unit == "dimensionless" || !(rd.is_finite() && ru.is_finite()) {
        return;
    }
    let pts: Vec<(f64, f64)> = quarter_ellipse(kc, rc, kl, kr, rd, ru).into_iter().map(|(x, y)| ax.pt(x, y)).collect();
    sc.prims.push(Prim::Path {
        subpaths: vec![pts],
        closed: true,
        stroke: Some(Stroke { color: ORANGE, width: 1.0, dash: Some(vec![3.7, 1.6]), alpha: 1.0 }),
        fill: None,
    });
    sc.polyline(vec![ax.pt(kc, rc - rd), ax.pt(kc, rc + ru)], stroke(ORANGE, 0.8));
}

fn is_uniform(v: &[f64]) -> bool {
    if v.len() < 3 {
        return true;
    }
    let d0 = (v[v.len() - 1] - v[0]) / (v.len() - 1) as f64;
    v.windows(2).all(|w| ((w[1] - w[0]) - d0).abs() <= 1e-6 * d0.abs())
}

fn nearest_index(v: &[f64], x: f64) -> usize {
    let j = v.partition_point(|&a| a < x);
    if j == 0 {
        0
    } else if j >= v.len() {
        v.len() - 1
    } else if (x - v[j - 1]) <= (v[j] - x) {
        j - 1
    } else {
        j
    }
}

fn build_scene(
    wt: &WTResult,
    iwt: Option<&IWTResult>,
    resolutions: Option<&[ResolutionInfo]>,
    opts: &PlotOptions,
) -> IoResult<Scene> {
    let (k, r) = (&wt.k, &wt.r);
    let (nk, nr) = (k.len(), r.len());
    if nk == 0 || nr == 0 || wt.w_complex.len() != nk * nr || wt.coi_valid.len() != nk * nr {
        return verr("WT result is empty or inconsistent (w_complex must be len(r) x len(k)).");
    }
    let Some(cmap) = Cmap::parse(&opts.cmap) else {
        return verr(format!(
            "Unknown colormap '{}'; use one of viridis, inferno, plasma, RdBu, rainbow.",
            opts.cmap
        ));
    };
    let (mut z, zlabel) = match opts.component {
        WTComponent::Magnitude => (wt.magnitude(), "|W|"),
        WTComponent::Real => (wt.real(), "Re W"),
        WTComponent::Imag => (wt.imag(), "Im W"),
        WTComponent::Phase => (wt.phase(1e-3), "arg W (rad)"),
    };
    let mut mag = wt.magnitude();
    if opts.mask_coi {
        for ((zv, mv), &ok) in z.iter_mut().zip(mag.iter_mut()).zip(&wt.coi_valid) {
            if !ok {
                *zv = f64::NAN;
                *mv = f64::NAN;
            }
        }
    }
    let with_ft = wt.ft.is_some() && wt.r_axis_unit == "Å";

    // ---- layout (points, y down)
    let (ml, mr, mt, mb, gap) = (60.0, 62.0, 12.0, 42.0, 8.0);
    let avail_w = FIG_W - ml - mr;
    let avail_h = FIG_H - mt - mb - gap;
    let (top_h, cen_h) = (avail_h * 0.25, avail_h * 0.75);
    let (left_w, cen_w, cb_w) = if with_ft {
        let u = (avail_w - 2.0 * gap) / 5.15;
        (u, 4.0 * u, 0.15 * u)
    } else {
        let u = (avail_w - gap) / 4.15;
        (0.0, 4.0 * u, 0.15 * u)
    };
    let cen_x = if with_ft { ml + left_w + gap } else { ml };
    let cen_y = mt + top_h + gap;
    let xl = finite_lims(k[0], k[nk - 1]);
    let yl = finite_lims(r[0], r[nr - 1]);
    let cen = Ax { x0: cen_x, y0: cen_y, w: cen_w, h: cen_h, xl, yl };
    let mut sc = Scene::default();

    // ---- center: WT heatmap
    let finite_z = || z.iter().copied().filter(|v| v.is_finite());
    let vmin = opts.vmin.unwrap_or_else(|| finite_z().fold(f64::INFINITY, f64::min));
    let vmax = opts.vmax.unwrap_or_else(|| finite_z().fold(f64::NEG_INFINITY, f64::max));
    let norm = |v: f64| if vmax > vmin { (v - vmin) / (vmax - vmin) } else { 0.0 };
    let color_of = |v: f64| if v.is_finite() { cmap.at(norm(v)) } else { [255, 255, 255] };
    let (px_w, px_h, cols, rows, rect) = if is_uniform(k) && is_uniform(r) {
        let dk = if nk > 1 { (k[nk - 1] - k[0]) / (nk - 1) as f64 } else { 1.0 };
        let dr = if nr > 1 { (r[nr - 1] - r[0]) / (nr - 1) as f64 } else { 1.0 };
        let (x0, x1) = (cen.fx(k[0] - dk / 2.0), cen.fx(k[nk - 1] + dk / 2.0));
        let (y0, y1) = (cen.fy(r[nr - 1] + dr / 2.0), cen.fy(r[0] - dr / 2.0));
        (nk, nr, (0..nk).collect::<Vec<_>>(), (0..nr).collect::<Vec<_>>(), (x0, y0, x1 - x0, y1 - y0))
    } else {
        let pw = (nk * 4).clamp(nk, 2048);
        let ph = (nr * 4).clamp(nr, 2048);
        let cols = (0..pw).map(|c| nearest_index(k, xl.0 + (c as f64 + 0.5) / pw as f64 * (xl.1 - xl.0))).collect();
        let rows = (0..ph).map(|c| nearest_index(r, yl.0 + (c as f64 + 0.5) / ph as f64 * (yl.1 - yl.0))).collect();
        (pw, ph, cols, rows, (cen.x0, cen.y0, cen.w, cen.h))
    };
    let mut rgb = Vec::with_capacity(px_w * px_h * 3);
    for py in 0..px_h {
        let i = rows[px_h - 1 - py]; // image row 0 = top = largest R'
        for &j in &cols {
            rgb.extend_from_slice(&color_of(z[i * nk + j]));
        }
    }
    cen.clip(&mut sc);
    sc.image(rect.0, rect.1, rect.2, rect.3, Image { px_w, px_h, rgb });

    // contours of |W|
    let (mmin, mmax) = mag.iter().filter(|v| v.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    if opts.show_contours && mmin.is_finite() && mmax > mmin && nk >= 2 && nr >= 2 {
        for n in 1..7 {
            let level = mmin + (mmax - mmin) * n as f64 / 7.0;
            for line in contour_lines(&mag, k, r, level) {
                let pts = line.into_iter().map(|(x, y)| cen.pt(x, y)).collect();
                sc.polyline(pts, Stroke { color: WHITE, width: 0.5, dash: None, alpha: 0.7 });
            }
        }
    }

    // COI shading (invalid cells, white 35%) + dotted boundary
    let all_valid = wt.coi_valid.iter().all(|&b| b);
    if opts.show_coi && !all_valid && nk >= 2 && nr >= 2 {
        let edge = |v: &[f64], i: usize, lo: bool| -> f64 {
            let n = v.len();
            if lo {
                if i == 0 { v[0] - (v[1] - v[0]) / 2.0 } else { (v[i - 1] + v[i]) / 2.0 }
            } else if i + 1 == n {
                v[n - 1] + (v[n - 1] - v[n - 2]) / 2.0
            } else {
                (v[i] + v[i + 1]) / 2.0
            }
        };
        let mut subs = Vec::new();
        for i in 0..nr {
            let mut j = 0;
            while j < nk {
                if wt.coi_valid[i * nk + j] {
                    j += 1;
                    continue;
                }
                let start = j;
                while j < nk && !wt.coi_valid[i * nk + j] {
                    j += 1;
                }
                let (xa, xb) = (edge(k, start, true), edge(k, j - 1, false));
                let (ya, yb) = (edge(r, i, true), edge(r, i, false));
                subs.push(vec![cen.pt(xa, ya), cen.pt(xb, ya), cen.pt(xb, yb), cen.pt(xa, yb)]);
            }
        }
        sc.prims.push(Prim::Path { subpaths: subs, closed: true, stroke: None, fill: Some((WHITE, 0.35)) });
        let valid_f: Vec<f64> = wt.coi_valid.iter().map(|&b| f64::from(u8::from(b))).collect();
        for line in contour_lines(&valid_f, k, r, 0.5) {
            let pts = line.into_iter().map(|(x, y)| cen.pt(x, y)).collect();
            sc.polyline(pts, Stroke { color: WHITE, width: 0.8, dash: Some(vec![0.8, 1.32]), alpha: 1.0 });
        }
    }

    // Nyquist line + ΔR_range text (Å axis only)
    if opts.show_nyquist && wt.r_axis_unit == "Å" {
        if let Some(rn) = wt.r_nyquist.filter(|&v| v >= r[0] && v <= r[nr - 1]) {
            sc.polyline(
                vec![cen.pt(xl.0, rn), cen.pt(xl.1, rn)],
                Stroke { color: RED, width: 0.8, dash: Some(vec![2.96, 1.28]), alpha: 1.0 },
            );
        }
        if let Some(d) = wt.delta_r_range.filter(|d| d.is_finite()) {
            sc.prims.push(Prim::Text {
                x: cen.x0 + 0.02 * cen.w,
                y: cen.y0 + 0.02 * cen.h + 8.0 * 0.75,
                spans: plain(&format!("ΔR_range ≈ {} Å", fmt_g(d, 3))),
                size: 8.0,
                anchor: Anchor::Start,
                color: WHITE,
                rot90: false,
            });
        }
    }

    // peak marker
    if let Some(pk) = &wt.peak {
        let (x, y) = cen.pt(pk.k_peak, pk.r_peak);
        if x.is_finite() && y.is_finite() {
            sc.polyline(vec![(x - 6.0, y), (x + 6.0, y)], stroke(RED, 1.5));
            sc.polyline(vec![(x, y - 6.0), (x, y + 6.0)], stroke(RED, 1.5));
        }
    }

    // resolution ellipses / bars (never Å widths on a dimensionless axis)
    if let Some(list) = resolutions.filter(|l| !l.is_empty()) {
        let kc = wt.peak.as_ref().map(|p| p.k_peak).unwrap_or(0.5 * (k[0] + k[nk - 1]));
        for res in list.iter().filter(|res| res.axis_unit == wt.r_axis_unit) {
            draw_resolution(&mut sc, &cen, res, kc, opts.use_fwhm);
        }
    }
    sc.prims.push(Prim::ClipEnd);
    let cen_tick_w = draw_frame(&mut sc, &cen, true, !with_ft, false);
    x_label(&mut sc, &cen, rich(&[("k (Å", false), ("\u{2212}1", true), (")", false)]));
    if !with_ft {
        y_label(&mut sc, &cen, plain(&wt.r_axis_label), cen_tick_w);
    }

    // ---- colorbar
    let cb = Ax { x0: cen.x0 + cen.w + gap, y0: cen.y0, w: cb_w, h: cen.h, xl: (0.0, 1.0), yl: finite_lims(vmin, vmax) };
    let grad: Vec<u8> = (0..256).rev().flat_map(|i| cmap.at(i as f64 / 255.0)).collect();
    sc.image(cb.x0, cb.y0, cb.w, cb.h, Image { px_w: 1, px_h: 256, rgb: grad });
    let cb_tick_w = {
        let s = stroke(BLACK, 0.8);
        let (yt, yd) = nice_ticks(cb.yl.0, cb.yl.1);
        let mut w: f64 = 0.0;
        for t in yt {
            let y = cb.fy(t);
            let lab = plain(&tick_label(t, yd));
            w = w.max(text_width(&lab, TICK_FS));
            sc.polyline(vec![(cb.x0 + cb.w, y), (cb.x0 + cb.w + 3.5, y)], s.clone());
            sc.text(cb.x0 + cb.w + 5.5, y + TICK_FS * 0.35, lab, TICK_FS, Anchor::Start, false);
        }
        sc.rect_stroke(cb.x0, cb.y0, cb.w, cb.h, s);
        w
    };
    sc.text(cb.x0 + cb.w + 5.5 + cb_tick_w + 4.0 + LABEL_FS * 0.75, cb.y0 + cb.h / 2.0, plain(zlabel), LABEL_FS, Anchor::Middle, true);

    // ---- top: k-space
    let w_lab = fmt_g(wt.params.w_target, 6);
    let kchi = || rich(&[("k", false), (&w_lab, true), ("χ(k)", false)]);
    let amp = wt.chi_weighted.iter().filter(|v| v.is_finite()).map(|v| v.abs()).fold(f64::NAN, f64::max);
    let amp = if wt.chi_weighted.is_empty() || amp == 0.0 || amp.is_nan() { 1.0 } else { amp };
    let win: Vec<f64> = wt.window_values.iter().map(|w| w * amp).collect();
    let mut ys: Vec<f64> = wt.chi_weighted.iter().chain(&win).copied().collect();
    if let Some(i) = iwt {
        ys.extend(&i.f_reconstructed);
    }
    let top = Ax { x0: cen.x0, y0: mt, w: cen.w, h: top_h, xl, yl: auto_lims(ys.into_iter()) };
    top.clip(&mut sc);
    let series = |xs: &[f64], ys: &[f64]| xs.iter().zip(ys).map(|(&x, &y)| top.pt(x, y)).collect::<Vec<_>>();
    sc.polyline(series(&wt.k_proc, &wt.chi_weighted), stroke(BLACK, 1.0));
    sc.polyline(series(&wt.k_proc, &win), Stroke { color: TAB_BLUE, width: 0.8, dash: Some(vec![2.96, 1.28]), alpha: 1.0 });
    if let Some(i) = iwt {
        sc.polyline(series(&i.k, &i.f_reconstructed), stroke(TAB_RED, 0.8));
    }
    sc.prims.push(Prim::ClipEnd);
    let top_tick_w = draw_frame(&mut sc, &top, false, true, false);
    y_label(&mut sc, &top, kchi(), top_tick_w);
    // legend (upper right, no frame)
    let mut entries: Vec<(Vec<Span>, Stroke)> = vec![
        (kchi(), stroke(BLACK, 1.0)),
        (plain("window"), Stroke { color: TAB_BLUE, width: 0.8, dash: Some(vec![2.96, 1.28]), alpha: 1.0 }),
    ];
    if iwt.is_some() {
        entries.push((plain("iWT"), stroke(TAB_RED, 0.8)));
    }
    let lw = entries.iter().map(|(s, _)| text_width(s, 7.0)).fold(0.0, f64::max);
    let lx = top.x0 + top.w - 5.0 - lw - 4.0 - 14.0;
    for (n, (spans, st)) in entries.into_iter().enumerate() {
        let y = top.y0 + 6.0 + 9.0 * n as f64 + 3.5;
        sc.polyline(vec![(lx, y), (lx + 14.0, y)], st);
        sc.text(lx + 18.0, y + 7.0 * 0.35, spans, 7.0, Anchor::Start, false);
    }

    // ---- left: |FT| (inverted x-axis)
    if with_ft {
        let ft = wt.ft.as_ref().unwrap();
        let (a, b) = auto_lims(ft.magnitude.iter().copied());
        let left = Ax { x0: ml, y0: cen.y0, w: left_w, h: cen.h, xl: (b, a), yl };
        left.clip(&mut sc);
        let pts = ft.magnitude.iter().zip(&ft.r).map(|(&m, &rr)| left.pt(m, rr)).collect();
        sc.polyline(pts, stroke(BLACK, 1.0));
        sc.prims.push(Prim::ClipEnd);
        let tw = draw_frame(&mut sc, &left, true, true, false);
        x_label(&mut sc, &left, plain("|FT|"));
        y_label(&mut sc, &left, plain(&wt.r_axis_label), tw);
    }
    Ok(sc)
}

// --------------------------------------------------------------------------- PDF backend

fn zlib(data: &[u8]) -> Vec<u8> {
    let mut e = ZlibEncoder::new(Vec::new(), Compression::default());
    e.write_all(data).expect("in-memory write");
    e.finish().expect("in-memory write")
}

fn f(v: f64) -> f32 {
    v as f32
}

/// Group consecutive chars sharing a PDF font into (font, bytes, width_em) runs.
fn pdf_runs(text: &str) -> Vec<(Font, Vec<u8>, f64)> {
    let mut runs: Vec<(Font, Vec<u8>, f64)> = Vec::new();
    for c in text.chars() {
        let (font, b, w) = glyph(c);
        match runs.last_mut() {
            Some(last) if last.0 == font => {
                last.1.push(b);
                last.2 += w;
            }
            _ => runs.push((font, vec![b], w)),
        }
    }
    runs
}

fn render_pdf(sc: &Scene) -> Vec<u8> {
    let mut pdf = Pdf::new();
    let catalog = Ref::new(1);
    let tree = Ref::new(2);
    let page = Ref::new(3);
    let content_id = Ref::new(4);
    let helv = Ref::new(5);
    let symbol = Ref::new(6);
    let mut next = 7;
    let mut alloc = || {
        let r = Ref::new(next);
        next += 1;
        r
    };
    let image_refs: Vec<Ref> = sc.images.iter().map(|_| alloc()).collect();
    let mut alphas: Vec<f64> = Vec::new();
    for p in &sc.prims {
        if let Prim::Path { stroke, fill, .. } = p {
            for a in [stroke.as_ref().map(|s| s.alpha), fill.map(|f| f.1)].into_iter().flatten() {
                if a < 1.0 && !alphas.iter().any(|&x| x == a) {
                    alphas.push(a);
                }
            }
        }
    }
    let gs_refs: Vec<Ref> = alphas.iter().map(|_| alloc()).collect();

    pdf.catalog(catalog).pages(tree);
    pdf.pages(tree).kids([page]).count(1);
    {
        let mut pg = pdf.page(page);
        pg.media_box(Rect::new(0.0, 0.0, f(FIG_W), f(FIG_H)));
        pg.parent(tree);
        pg.contents(content_id);
        let mut res = pg.resources();
        res.fonts().pair(Name(b"F1"), helv).pair(Name(b"F2"), symbol);
        {
            let mut xo = res.x_objects();
            for (n, r) in image_refs.iter().enumerate() {
                let name = format!("Im{n}");
                xo.pair(Name(name.as_bytes()), *r);
            }
        }
        {
            let mut gs = res.ext_g_states();
            for (n, r) in gs_refs.iter().enumerate() {
                let name = format!("GS{n}");
                gs.pair(Name(name.as_bytes()), *r);
            }
        }
        res.finish();
        pg.finish();
    }
    pdf.type1_font(helv).base_font(Name(b"Helvetica")).encoding_predefined(Name(b"WinAnsiEncoding"));
    pdf.type1_font(symbol).base_font(Name(b"Symbol"));
    for (n, &a) in alphas.iter().enumerate() {
        pdf.ext_graphics(gs_refs[n]).non_stroking_alpha(f(a)).stroking_alpha(f(a));
    }
    for (img, &r) in sc.images.iter().zip(&image_refs) {
        let data = zlib(&img.rgb);
        let mut x = pdf.image_xobject(r, &data);
        x.filter(Filter::FlateDecode);
        x.width(img.px_w as i32);
        x.height(img.px_h as i32);
        x.color_space().device_rgb();
        x.bits_per_component(8);
        x.interpolate(false);
        x.finish();
    }

    let y = |v: f64| f(FIG_H - v);
    let mut c = Content::new();
    c.set_line_join(pdf_writer::types::LineJoinStyle::RoundJoin);
    for p in &sc.prims {
        match p {
            Prim::ClipStart { x, y: y0, w, h } => {
                c.save_state();
                c.rect(f(*x), y(*y0 + *h), f(*w), f(*h));
                c.clip_nonzero();
                c.end_path();
            }
            Prim::ClipEnd => {
                c.restore_state();
            }
            Prim::Image { x, y: y0, w, h, img } => {
                c.save_state();
                c.transform([f(*w), 0.0, 0.0, f(*h), f(*x), y(*y0 + *h)]);
                c.x_object(Name(format!("Im{img}").as_bytes()));
                c.restore_state();
            }
            Prim::Path { subpaths, closed, stroke, fill } => {
                c.save_state();
                let alpha = stroke.as_ref().map(|s| s.alpha).or(fill.map(|f| f.1)).unwrap_or(1.0);
                if let Some(n) = alphas.iter().position(|&a| a == alpha) {
                    c.set_parameters(Name(format!("GS{n}").as_bytes()));
                }
                for sp in subpaths {
                    c.move_to(f(sp[0].0), y(sp[0].1));
                    for q in &sp[1..] {
                        c.line_to(f(q.0), y(q.1));
                    }
                    if *closed {
                        c.close_path();
                    }
                }
                if let Some((col, _)) = fill {
                    c.set_fill_rgb(f(col[0]), f(col[1]), f(col[2]));
                    c.fill_nonzero();
                } else if let Some(s) = stroke {
                    c.set_stroke_rgb(f(s.color[0]), f(s.color[1]), f(s.color[2]));
                    c.set_line_width(f(s.width));
                    if let Some(d) = &s.dash {
                        c.set_dash_pattern(d.iter().map(|&v| f(v)), 0.0);
                    }
                    c.stroke();
                }
                c.restore_state();
            }
            Prim::Text { x, y: y0, spans, size, anchor, color, rot90 } => {
                let total = text_width(spans, *size);
                let shift = match anchor {
                    Anchor::Start => 0.0,
                    Anchor::Middle => total / 2.0,
                    Anchor::End => total,
                };
                let (ux, uy) = if *rot90 { (0.0, 1.0) } else { (1.0, 0.0) }; // advance direction (PDF coords)
                let (nx, ny) = (-uy, ux); // "up" direction
                let (bx, by) = (*x, FIG_H - *y0);
                let mut adv = -shift;
                c.set_fill_rgb(f(color[0]), f(color[1]), f(color[2]));
                c.begin_text();
                for s in spans {
                    let fs = if s.sup { size * SUP_SCALE } else { *size };
                    let rise = if s.sup { size * SUP_RISE } else { 0.0 };
                    for (font, bytes, wem) in pdf_runs(&s.text) {
                        let px = bx + ux * adv + nx * rise;
                        let py = by + uy * adv + ny * rise;
                        c.set_font(Name(if font == Font::Helv { b"F1" } else { b"F2" }), f(fs));
                        c.set_text_matrix([f(ux), f(uy), f(nx), f(ny), f(px), f(py)]);
                        c.show(Str(&bytes));
                        adv += wem * fs / 1000.0;
                    }
                }
                c.end_text();
            }
        }
    }
    let raw = c.finish();
    let data = zlib(&raw);
    pdf.stream(content_id, &data).filter(Filter::FlateDecode);
    pdf.finish()
}

// --------------------------------------------------------------------------- SVG backend

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

/// Minimal RGB8 PNG encoder (filter 0 rows + zlib).
fn png_rgb(w: usize, h: usize, rgb: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(h * (1 + 3 * w));
    for row in rgb.chunks(3 * w) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &zlib(&raw));
    chunk(b"IEND", &[]);
    out
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn hex(c: &Rgb) -> String {
    let b = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", b(c[0]), b(c[1]), b(c[2]))
}

fn render_svg(sc: &Scene) -> String {
    use base64::Engine as _;
    let mut o = String::new();
    let _ = write!(
        o,
        r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{FIG_W}pt" height="{FIG_H}pt" viewBox="0 0 {FIG_W} {FIG_H}" font-family="Helvetica, Arial, sans-serif">
<rect width="100%" height="100%" fill="#ffffff"/>
"##
    );
    let mut clip_n = 0;
    for p in &sc.prims {
        match p {
            Prim::ClipStart { x, y, w, h } => {
                let _ = write!(
                    o,
                    "<clipPath id=\"c{clip_n}\"><rect x=\"{x:.3}\" y=\"{y:.3}\" width=\"{w:.3}\" height=\"{h:.3}\"/></clipPath>\n<g clip-path=\"url(#c{clip_n})\">\n"
                );
                clip_n += 1;
            }
            Prim::ClipEnd => o.push_str("</g>\n"),
            Prim::Image { x, y, w, h, img } => {
                let im = &sc.images[*img];
                let b64 = base64::engine::general_purpose::STANDARD.encode(png_rgb(im.px_w, im.px_h, &im.rgb));
                let _ = writeln!(
                    o,
                    "<image x=\"{x:.3}\" y=\"{y:.3}\" width=\"{w:.3}\" height=\"{h:.3}\" preserveAspectRatio=\"none\" image-rendering=\"optimizeSpeed\" style=\"image-rendering:pixelated\" xlink:href=\"data:image/png;base64,{b64}\"/>"
                );
            }
            Prim::Path { subpaths, closed, stroke, fill } => {
                let mut d = String::new();
                for sp in subpaths {
                    let _ = write!(d, "M{:.3} {:.3}", sp[0].0, sp[0].1);
                    for q in &sp[1..] {
                        let _ = write!(d, "L{:.3} {:.3}", q.0, q.1);
                    }
                    if *closed {
                        d.push('Z');
                    }
                }
                let mut attrs = String::new();
                match fill {
                    Some((c, a)) => {
                        let _ = write!(attrs, " fill=\"{}\" fill-opacity=\"{a}\"", hex(c));
                    }
                    None => attrs.push_str(" fill=\"none\""),
                }
                if let Some(s) = stroke {
                    let _ = write!(
                        attrs,
                        " stroke=\"{}\" stroke-width=\"{}\" stroke-linejoin=\"round\"",
                        hex(&s.color),
                        s.width
                    );
                    if s.alpha < 1.0 {
                        let _ = write!(attrs, " stroke-opacity=\"{}\"", s.alpha);
                    }
                    if let Some(dash) = &s.dash {
                        let ds: Vec<String> = dash.iter().map(|v| format!("{v}")).collect();
                        let _ = write!(attrs, " stroke-dasharray=\"{}\"", ds.join(" "));
                    }
                }
                let _ = writeln!(o, "<path d=\"{d}\"{attrs}/>");
            }
            Prim::Text { x, y, spans, size, anchor, color, rot90 } => {
                let anchor = match anchor {
                    Anchor::Start => "start",
                    Anchor::Middle => "middle",
                    Anchor::End => "end",
                };
                let rot = if *rot90 { format!(" transform=\"rotate(-90 {x:.3} {y:.3})\"") } else { String::new() };
                let _ = write!(
                    o,
                    "<text x=\"{x:.3}\" y=\"{y:.3}\" font-size=\"{size}\" text-anchor=\"{anchor}\" fill=\"{}\"{rot}>",
                    hex(color)
                );
                let rise = size * SUP_RISE;
                let mut raised = false;
                for s in spans {
                    if s.sup {
                        let _ = write!(o, "<tspan dy=\"{:.3}\" font-size=\"{:.2}\">{}</tspan>", -rise, size * SUP_SCALE, esc(&s.text));
                        raised = true;
                    } else if raised {
                        let _ = write!(o, "<tspan dy=\"{rise:.3}\">{}</tspan>", esc(&s.text));
                        raised = false;
                    } else {
                        o.push_str(&esc(&s.text));
                    }
                }
                o.push_str("</text>\n");
            }
        }
    }
    o.push_str("</svg>\n");
    o
}

/// Publication 3-panel figure as a vector PDF (`%PDF-` bytes).
pub fn render_three_panel_pdf_bytes(
    wt: &WTResult,
    iwt: Option<&IWTResult>,
    resolutions: Option<&[ResolutionInfo]>,
    opts: &PlotOptions,
) -> IoResult<Vec<u8>> {
    Ok(render_pdf(&build_scene(wt, iwt, resolutions, opts)?))
}

/// Same figure as SVG (inline PNG heatmap) for crisp client-side rasterization (e.g. 600 DPI PNG).
pub fn render_three_panel_svg(
    wt: &WTResult,
    iwt: Option<&IWTResult>,
    resolutions: Option<&[ResolutionInfo]>,
    opts: &PlotOptions,
) -> IoResult<String> {
    Ok(render_svg(&build_scene(wt, iwt, resolutions, opts)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marching_squares_closed_ring() {
        // 5x5 bump: level 0.5 must yield one closed chain around the center.
        let xs: Vec<f64> = (0..5).map(f64::from).collect();
        let mut z = vec![0.0; 25];
        z[12] = 1.0;
        let lines = contour_lines(&z, &xs, &xs, 0.5);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].first(), lines[0].last());
        assert_eq!(lines[0].len(), 5);
    }

    #[test]
    fn ticks_and_colormaps() {
        let (t, d) = nice_ticks(3.0, 12.0);
        assert_eq!(t, vec![4.0, 6.0, 8.0, 10.0, 12.0]);
        assert_eq!(d, 0);
        assert_eq!(tick_label(-0.0, 1), "0.0");
        assert_eq!(Cmap::parse("viridis").unwrap().at(0.0), [0x44, 0x01, 0x54]);
        assert_eq!(Cmap::parse("RdBu").unwrap().at(1.0), [0x05, 0x30, 0x61]);
        assert_eq!(Cmap::parse("rainbow").unwrap().at(1.0), [255, 0, 0]);
        assert!(Cmap::parse("jet").is_none());
        assert_eq!(&png_rgb(1, 1, &[1, 2, 3])[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(crc32(b"IEND"), 0xae42_6082);
    }
}
