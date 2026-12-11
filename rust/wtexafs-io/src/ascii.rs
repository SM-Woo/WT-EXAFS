//! ASCII k-space loaders (Athena .chi/.chik*, .xdi, .txt/.csv/.dat) with `w_in` tracking.
//! 1:1 parity with `wtexafs.io.ascii`.

use crate::util::{base_name, fmt_g, splitlines, stem, suffix};
use crate::{verr, IoResult};
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use wtexafs_core::{AxisQuality, Spectrum};

const COMMENT_CHARS: [char; 4] = ['#', '%', '!', ';'];
const MIN_POINTS: usize = 8;
const ENERGY_NAMES: [&str; 7] =
    ["energy", "e", "en", "ene", "monochromator.energy", "mono.energy", "energy_ev"];

fn ext_weight(ext_lower: &str) -> Option<f64> {
    match ext_lower {
        ".chi" => Some(0.0),
        ".chik" | ".chik1" => Some(1.0),
        ".chik2" => Some(2.0),
        ".chik3" => Some(3.0),
        _ => None,
    }
}

// --------------------------------------------------------------------------- axis quality

fn median_sorted(v: &[f64]) -> f64 {
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Diagnose a k-grid. Never sorts or merges: problems are reported, not repaired.
pub fn assess_axis_quality(k: &[f64]) -> AxisQuality {
    assess_axis_quality_with(k, 1e-3, 2.5)
}

pub fn assess_axis_quality_with(k: &[f64], rtol: f64, gap_factor: f64) -> AxisQuality {
    let n = k.len();
    let kf: Vec<f64> = k.iter().copied().filter(|v| v.is_finite()).collect();
    let n_bad = n - kf.len();
    let has_non_finite = n > 0 && n_bad > 0;
    let mut warnings = Vec::new();
    if has_non_finite {
        warnings.push(format!("{n_bad} non-finite k value(s) (NaN/Inf) present."));
    }
    let nan = f64::NAN;
    if kf.is_empty() {
        warnings.push("No finite k values.".into());
        return AxisQuality {
            n_points: n,
            k_min: nan,
            k_max: nan,
            dk_median: nan,
            dk_min: nan,
            dk_max: nan,
            max_relative_dk_dev: nan,
            is_uniform: false,
            has_non_finite,
            is_monotonic_increasing: false,
            duplicate_count: 0,
            large_gap_indices: vec![],
            warnings,
        };
    }
    let d: Vec<f64> = kf.windows(2).map(|w| w[1] - w[0]).collect();
    let monotonic = d.iter().all(|&x| x > 0.0);
    let mut uniq = kf.clone();
    uniq.sort_by(|a, b| a.partial_cmp(b).unwrap());
    uniq.dedup();
    let duplicate_count = kf.len() - uniq.len();
    let mut dpos: Vec<f64> = d.iter().copied().filter(|&x| x > 0.0).collect();
    let (dk_median, dk_min, dk_max, max_dev) = if dpos.is_empty() {
        (nan, nan, nan, nan)
    } else {
        dpos.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = median_sorted(&dpos);
        let dev = dpos.iter().map(|x| (x - med).abs()).fold(0.0, f64::max) / med;
        (med, dpos[0], *dpos.last().unwrap(), dev)
    };
    let is_uniform = monotonic && !has_non_finite && !dpos.is_empty() && max_dev <= rtol;
    let gaps: Vec<usize> = if dpos.is_empty() {
        vec![]
    } else {
        d.iter()
            .enumerate()
            .filter(|(_, &x)| x > gap_factor * dk_median)
            .map(|(j, _)| j)
            .collect()
    };
    if !monotonic {
        let n_dec = d.iter().filter(|&&x| x < 0.0).count();
        if n_dec > 0 {
            warnings.push(format!(
                "k is not monotonically increasing ({n_dec} decrease(s)); possibly concatenated \
                 multi-scan data. Data were NOT sorted or merged — split the scans explicitly."
            ));
        }
    }
    if duplicate_count > 0 {
        warnings.push(format!("{duplicate_count} duplicate k value(s); not merged."));
    }
    if !dpos.is_empty() && !is_uniform && monotonic {
        warnings.push(format!(
            "Non-uniform k-grid: dk median={}, min={}, max={} (max relative deviation {}). \
             Use resampling or nonuniform_direct.",
            fmt_g(dk_median, 6),
            fmt_g(dk_min, 6),
            fmt_g(dk_max, 6),
            fmt_g(max_dev, 3)
        ));
    }
    if !gaps.is_empty() {
        let shown: Vec<String> = gaps.iter().take(10).map(|g| g.to_string()).collect();
        warnings.push(format!(
            "{} large gap(s) > {}x median dk after indices [{}].",
            gaps.len(),
            crate::util::py_float_repr(gap_factor),
            shown.join(", ")
        ));
    }
    if kf.len() < MIN_POINTS {
        warnings.push(format!("Only {} finite points (< {MIN_POINTS}).", kf.len()));
    }
    let k_min = kf.iter().copied().fold(f64::INFINITY, f64::min);
    let k_max = kf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if k_min < 0.0 {
        warnings.push("Negative k values present.".into());
    }
    AxisQuality {
        n_points: n,
        k_min,
        k_max,
        dk_median,
        dk_min,
        dk_max,
        max_relative_dk_dev: max_dev,
        is_uniform,
        has_non_finite,
        is_monotonic_increasing: monotonic,
        duplicate_count,
        large_gap_indices: gaps,
        warnings,
    }
}

// --------------------------------------------------------------------------- parsing

struct Parsed {
    lines: Vec<String>,
    delimiter: Option<char>,
    data: Vec<Vec<f64>>,
    column_names: Vec<String>,
    names_from_header: bool,
    comments: Vec<String>,
    first_data_line: i64,
    skipped_rows: usize,
    is_xdi: bool,
    xdi_columns: BTreeMap<usize, (String, String)>,
}

impl Parsed {
    fn ncol(&self) -> usize {
        self.data[0].len()
    }
}

fn detect_delimiter(line: &str) -> Option<char> {
    [',', ';', '\t'].into_iter().find(|&d| line.contains(d))
}

fn split(line: &str, delim: Option<char>) -> Vec<String> {
    match delim {
        Some(d) => line.split(d).map(|t| t.trim().to_string()).collect(),
        None => line.split_whitespace().map(str::to_string).collect(),
    }
}

fn to_floats(tokens: &[String]) -> Option<Vec<f64>> {
    let mut end = tokens.len();
    while end > 0 && tokens[end - 1].is_empty() {
        end -= 1;
    }
    if end == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(end);
    let mut has_numeric = false;
    for t in &tokens[..end] {
        if t.is_empty() {
            out.push(f64::NAN);
            continue;
        }
        out.push(crate::util::py_float(&t.replace('D', "E").replace('d', "e"))?);
        has_numeric = true;
    }
    has_numeric.then_some(out)
}

fn strip_comment_chars(s: &str) -> &str {
    s.trim_start_matches(COMMENT_CHARS)
}

fn re_xdi_col() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)^column\.(\d+)\s*:\s*(\S+)\s*(.*)$").unwrap())
}

fn parse(filename: &str, data: &[u8], skip_rows: Option<usize>) -> IoResult<Parsed> {
    let text = String::from_utf8_lossy(data);
    let lines = splitlines(&text);
    let start = skip_rows.unwrap_or(0);
    let mut comments: Vec<String> = lines
        .iter()
        .take(start)
        .map(|ln| strip_comment_chars(ln.trim()).to_string())
        .collect();
    let is_xdi = lines.first().is_some_and(|l| l.trim().to_uppercase().starts_with("# XDI/"));
    let mut xdi_cols = BTreeMap::new();
    let mut header_raw: Option<String> = None;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut delim: Option<char> = None;
    let mut first_data: i64 = -1;
    let mut skipped = 0usize;

    for (idx, line) in lines.iter().enumerate().skip(start) {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if s.starts_with(COMMENT_CHARS) {
            let body = strip_comment_chars(s).trim();
            if !rows.is_empty() {
                continue;
            }
            comments.push(body.to_string());
            if is_xdi {
                if let Some(m) = re_xdi_col().captures(body) {
                    if let Ok(i) = m[1].parse::<usize>() {
                        xdi_cols.insert(i, (m[2].to_string(), m[3].trim().to_string()));
                    }
                }
            }
            continue;
        }
        // Only lock the delimiter once the first valid numeric data row is parsed.
        let mut cand = if rows.is_empty() { detect_delimiter(s) } else { delim };
        let mut vals = to_floats(&split(s, cand));
        if vals.is_none() && rows.is_empty() && cand.is_some() {
            cand = None;
            vals = to_floats(&split(s, None));
        }
        let Some(vals) = vals else {
            if rows.is_empty() {
                header_raw = Some(s.to_string());
            } else {
                skipped += 1;
            }
            continue;
        };
        if rows.is_empty() {
            delim = cand;
            first_data = idx as i64;
        } else if vals.len() != rows[0].len() {
            skipped += 1;
            continue;
        }
        rows.push(vals);
    }
    if rows.is_empty() {
        return verr(format!("No numeric data rows found in {}.", base_name(filename)));
    }
    let ncol = rows[0].len();
    let header = header_raw.map(|h| {
        let mut toks = split(&h, delim);
        while toks.last().is_some_and(|t| t.is_empty()) {
            toks.pop();
        }
        toks
    });
    let mut names: Option<Vec<String>> = None;
    if is_xdi && !xdi_cols.is_empty() {
        names = Some(
            (0..ncol)
                .map(|i| xdi_cols.get(&(i + 1)).map(|c| c.0.clone()).unwrap_or(format!("col{i}")))
                .collect(),
        );
    } else if let Some(h) = header.filter(|h| !h.is_empty() && h.len() == ncol) {
        names = Some(h);
    } else {
        let kv = Regex::new(r"[:=]").unwrap();
        for c in comments.iter().rev() {
            let toks = split(c, delim);
            if toks.len() == ncol && to_floats(&toks).is_none() && !kv.is_match(c) {
                names = Some(toks);
                break;
            }
        }
    }
    let names_from_header = names.is_some();
    let column_names = names.unwrap_or_else(|| (0..ncol).map(|i| format!("col{i}")).collect());
    Ok(Parsed {
        lines,
        delimiter: delim,
        data: rows,
        column_names,
        names_from_header,
        comments,
        first_data_line: first_data,
        skipped_rows: skipped,
        is_xdi,
        xdi_columns: xdi_cols,
    })
}

fn weight_regexes() -> &'static [Regex; 5] {
    static R: OnceLock<[Regex; 5]> = OnceLock::new();
    R.get_or_init(|| {
        [
            Regex::new(r"k\^?\*?(\d+(?:\.\d+)?)\*?chi").unwrap(),
            Regex::new(r"chi(?:\(k\))?\*?k\^?(\d+(?:\.\d+)?)").unwrap(),
            Regex::new(r"^chik(\d)$").unwrap(),
            Regex::new(r"^(?:k\*?chi(?:\(k\))?|chi(?:\(k\))?\*?k|chik)$").unwrap(),
            Regex::new(r"^chi(\(k\))?$").unwrap(),
        ]
    })
}

/// `(w, is_explicit_weighted_pattern)`; bare `chi` -> `(Some(0), false)`.
fn weight_from_name(name: &str) -> (Option<f64>, bool) {
    let n = name.to_lowercase().replace(' ', "").replace('χ', "chi");
    let r = weight_regexes();
    for re in &r[..3] {
        if let Some(m) = re.captures(&n) {
            return (m[1].parse().ok(), true);
        }
    }
    if r[3].is_match(&n) {
        return (Some(1.0), true);
    }
    if r[4].is_match(&n) {
        return (Some(0.0), false);
    }
    (None, false)
}

fn is_energy_column(name: &str, unit: &str) -> bool {
    let n = name.trim().to_lowercase();
    ENERGY_NAMES.contains(&n.as_str())
        || n.starts_with("energy")
        || matches!(unit.trim().to_lowercase().as_str(), "ev" | "kev")
}

#[derive(Debug, Clone, Serialize)]
pub struct XdiColumn {
    pub name: String,
    pub units: String,
}

/// Matches `AsciiPreviewResponse` in `app/frontend/src/api.ts`.
#[derive(Debug, Clone, Serialize)]
pub struct AsciiPreview {
    pub path: String,
    pub lines: Vec<String>,
    pub delimiter: Option<String>,
    pub column_names: Vec<String>,
    pub names_from_header: bool,
    pub n_columns: usize,
    pub n_data_rows: usize,
    pub first_data_line: i64,
    pub skipped_rows: usize,
    pub is_xdi: bool,
    pub xdi_columns: BTreeMap<usize, XdiColumn>,
    pub suggested_k_col: usize,
    pub extension_w_hint: Option<f64>,
    pub w_in_hint: Option<f64>,
}

/// Raw head lines plus auto-detected layout (for a column-selection UI).
pub fn preview_ascii_bytes(filename: &str, data: &[u8], max_lines: usize) -> IoResult<AsciiPreview> {
    let p = parse(filename, data, None)?;
    let suggested_k_col = p
        .column_names
        .iter()
        .position(|n| matches!(n.to_lowercase().as_str(), "k" | "wavenumber"))
        .unwrap_or(0);
    let ext_w = ext_weight(&suffix(filename).to_lowercase());
    Ok(AsciiPreview {
        path: base_name(filename).to_string(),
        lines: p.lines.iter().take(max_lines).cloned().collect(),
        delimiter: p.delimiter.map(|c| c.to_string()),
        n_columns: p.ncol(),
        n_data_rows: p.data.len(),
        column_names: p.column_names,
        names_from_header: p.names_from_header,
        first_data_line: p.first_data_line,
        skipped_rows: p.skipped_rows,
        is_xdi: p.is_xdi,
        xdi_columns: p
            .xdi_columns
            .into_iter()
            .map(|(i, (name, units))| (i, XdiColumn { name, units }))
            .collect(),
        suggested_k_col,
        extension_w_hint: ext_w,
        w_in_hint: ext_w,
    })
}

/// Load one `Spectrum` per y column. Data are never sorted/merged; see `axis_quality`.
///
/// `w_in` precedence: explicit argument > weighted column header (e.g. `chi*k^2`) >
/// file extension hint (`.chik3`) > bare `chi` header > default 0.
pub fn load_ascii_spectra_bytes(
    filename: &str,
    data: &[u8],
    k_col: usize,
    y_cols: Option<&[usize]>,
    skip_rows: Option<usize>,
    w_in: Option<f64>,
) -> IoResult<Vec<Spectrum>> {
    let p = parse(filename, data, skip_rows)?;
    let fname = base_name(filename);
    let ncol = p.ncol();
    if k_col >= ncol {
        return verr(format!("k_col={k_col} out of range for {ncol} column(s)."));
    }
    let k_name = &p.column_names[k_col];
    let k_unit = if p.is_xdi {
        p.xdi_columns.get(&(k_col + 1)).map(|c| c.1.as_str()).unwrap_or("")
    } else {
        ""
    };
    if is_energy_column(k_name, k_unit) {
        return verr(format!(
            "Column {k_col} ('{k_name}' {k_unit}) of {fname} is energy, not k (Å^-1). \
             wtexafs does not perform background removal (AUTOBK): extract chi(k) in \
             Larix/Athena first and load the exported k-space file."
        ));
    }
    let y_cols: Vec<usize> = match y_cols {
        Some(c) => c.to_vec(),
        None => {
            let all: Vec<usize> = (0..ncol).filter(|&i| i != k_col).collect();
            let chi_like: Vec<usize> = all
                .iter()
                .copied()
                .filter(|&i| weight_from_name(&p.column_names[i]).0.is_some())
                .collect();
            if p.names_from_header && !chi_like.is_empty() {
                chi_like
            } else {
                all
            }
        }
    };
    if y_cols.is_empty() {
        return verr(format!("{fname} has no y column besides k."));
    }
    for &c in &y_cols {
        if c >= ncol || c == k_col {
            return verr(format!("Invalid y column {c}."));
        }
    }
    let digest = crate::sha256_hex(data);
    let k: Vec<f64> = p.data.iter().map(|r| r[k_col]).collect();
    let quality = assess_axis_quality(&k);
    let sfx = suffix(filename);
    let ext_w = ext_weight(&sfx.to_lowercase());
    let fstem = stem(filename);
    let format = if p.is_xdi {
        "xdi".to_string()
    } else {
        let f = sfx.to_lowercase().trim_start_matches('.').to_string();
        if f.is_empty() {
            "ascii".into()
        } else {
            f
        }
    };
    let mut out = Vec::with_capacity(y_cols.len());
    for &c in &y_cols {
        let name = p.column_names[c].clone();
        let (hdr_w, explicit) =
            if p.names_from_header { weight_from_name(&name) } else { (None, false) };
        let mut warns: Vec<String> = Vec::new();
        let (w, src) = if let Some(w) = w_in {
            (w, "explicit")
        } else if let (Some(h), true) = (hdr_w, explicit) {
            (h, "header")
        } else if let Some(e) = ext_w.filter(|&e| e != 0.0) {
            warns.push(format!(
                "w_in={} inferred only from file extension '{sfx}'; pass w_in explicitly to confirm.",
                fmt_g(e, 6)
            ));
            if let Some(h) = hdr_w {
                warns.push(format!(
                    "Header column '{name}' suggests w_in={}; extension used.",
                    fmt_g(h, 6)
                ));
            }
            (e, "extension_hint")
        } else if let Some(h) = hdr_w {
            (h, "header")
        } else {
            warns.push("k-weight of input unknown; assumed w_in=0 (pass w_in explicitly).".into());
            (0.0, "default")
        };
        let y: Vec<f64> = p.data.iter().map(|r| r[c]).collect();
        let n_bad = y.iter().filter(|v| !v.is_finite()).count();
        if n_bad > 0 {
            warns.push(format!("{n_bad} non-finite y value(s)."));
        }
        warns.extend(quality.warnings.iter().cloned());
        let mut md = Map::new();
        md.insert("format".into(), json!(format));
        md.insert("w_in_source".into(), json!(src));
        md.insert("extension_w_hint".into(), json!(ext_w));
        md.insert("header_w_hint".into(), json!(hdr_w));
        md.insert("k_col".into(), json!(k_col));
        md.insert("y_col".into(), json!(c));
        md.insert("column_names".into(), json!(p.column_names));
        md.insert("delimiter".into(), json!(p.delimiter.map(|d| d.to_string())));
        md.insert("skipped_rows".into(), json!(p.skipped_rows));
        md.insert("header_comments".into(), json!(p.comments.iter().take(200).collect::<Vec<_>>()));
        md.insert("warnings".into(), json!(warns));
        out.push(Spectrum {
            k: k.clone(),
            y,
            w_in: w,
            name: if y_cols.len() > 1 { format!("{fstem}:{name}") } else { fstem.to_string() },
            source_path: Some(fname.to_string()),
            source_hash: Some(digest.clone()),
            group_id: None,
            column_name: Some(name),
            e0: None,
            axis_quality: Some(quality.clone()),
            metadata: Value::Object(md),
        });
    }
    Ok(out)
}
