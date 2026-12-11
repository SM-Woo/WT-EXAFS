//! Parser for FEFF6/8/9/10 `feffNNNN.dat` scattering-path files (parity with `wtexafs.io.feff`).

use crate::util::{base_name, py_float, splitlines};
use crate::{verr, IoResult};
use regex::Regex;
use serde_json::json;
use wtexafs_core::FeffPath;

const TABLE_MARK: &str = "real[2*phc]";

/// True if the header carries FEFF path signatures (not just any `.dat` file).
pub fn is_feff_dat_bytes(data: &[u8]) -> bool {
    let text = String::from_utf8_lossy(data);
    let head: String = text.split_inclusive('\n').take(200).collect::<String>().to_lowercase();
    head.contains(TABLE_MARK) && head.contains("nleg") && head.contains("reff")
}

fn num(t: &str) -> Option<f64> {
    py_float(&t.replace(['D', 'd'], "e"))
}

pub fn load_feff_path_bytes(filename: &str, data: &[u8]) -> IoResult<FeffPath> {
    let name = base_name(filename);
    let text = String::from_utf8_lossy(data);
    let lines = splitlines(&text);
    let Some(t_idx) = lines.iter().position(|l| l.to_lowercase().contains(TABLE_MARK)) else {
        return verr(format!("{name} is not a feffNNNN.dat file (no '{TABLE_MARK}' table header)."));
    };
    let header = &lines[..t_idx];

    let ver_re = Regex::new(r"(?i)feff\s*([0-9][\w.]*)").unwrap();
    let version = header
        .iter()
        .find_map(|ln| ver_re.captures(ln).map(|m| m[1].to_string()))
        .unwrap_or_else(|| "unknown".into());

    let nleg_re = Regex::new(r"(?i)nleg").unwrap();
    let num_re = Regex::new(r"[-+]?\d*\.?\d+(?:[eEdD][-+]?\d+)?").unwrap();
    let mut nld: Option<(i64, f64, f64)> = None;
    let mut atoms_start = 0;
    for (i, ln) in header.iter().enumerate() {
        let low = ln.to_lowercase();
        if low.contains("nleg") && low.contains("reff") {
            let prefix = nleg_re.split(ln).next().unwrap_or("");
            let nums: Vec<f64> = num_re.find_iter(prefix).filter_map(|m| num(m.as_str())).collect();
            if nums.len() < 3 {
                return verr(format!("Malformed nleg/deg/reff line in {name}: '{ln}'"));
            }
            nld = Some((nums[0] as i64, nums[1], nums[2]));
            atoms_start = i + 1;
        }
    }
    let Some((nleg, deg, reff)) = nld else {
        return verr(format!("{name}: nleg/deg/reff line not found in header."));
    };

    let float_re = Regex::new(r"^[-+]?\d*\.?\d+$").unwrap();
    let int_re = Regex::new(r"^[-+]?\d+$").unwrap();
    let ident_re = Regex::new(r"^[A-Za-z][A-Za-z0-9_]*$").unwrap();
    let mut atoms: Vec<String> = Vec::new();
    for ln in &header[atoms_start..] {
        let toks: Vec<&str> = ln.split_whitespace().collect();
        if toks.len() >= 5 && float_re.is_match(toks[0]) {
            // FEFF6: x y z pot at# label ... ; FEFF8/9/10: x y z ipot label rleg ...
            if toks.len() >= 6 && int_re.is_match(toks[4]) {
                atoms.push(toks[5].into());
            } else if ident_re.is_match(toks[4]) {
                atoms.push(toks[4].into());
            } else if toks.len() >= 6 {
                atoms.push(toks[5].into());
            }
        }
    }

    let mut rows: Vec<[f64; 7]> = Vec::new();
    for ln in &lines[t_idx + 1..] {
        let toks: Vec<String> =
            ln.replace('D', "E").replace('d', "e").split_whitespace().map(String::from).collect();
        if toks.is_empty() {
            continue;
        }
        let Some(vals) = toks.iter().take(7).map(|t| py_float(t)).collect::<Option<Vec<f64>>>() else {
            break;
        };
        if vals.len() < 7 {
            return verr(format!(
                "{name}: expected 7 table columns, got {}: '{ln}'",
                vals.len()
            ));
        }
        rows.push(vals.try_into().unwrap());
    }
    if rows.len() < 2 {
        return verr(format!("{name}: FEFF table has fewer than 2 rows."));
    }
    if rows.iter().flatten().any(|v| !v.is_finite()) {
        return verr(format!("{name}: non-finite values in FEFF table."));
    }
    if rows.windows(2).any(|w| w[1][0] - w[0][0] <= 0.0) {
        return verr(format!("{name}: k column is not strictly increasing."));
    }
    let col = |j: usize| rows.iter().map(|r| r[j]).collect::<Vec<f64>>();
    let k = col(0);
    let metadata = json!({
        "nleg": nleg,
        "atoms": atoms,
        "k_range": [k[0], k[k.len() - 1]],
        "title": header.first().map(|h| h.trim()).unwrap_or(""),
        "n_points": rows.len(),
    });
    Ok(FeffPath {
        k,
        real_2phc: col(1),
        mag_feff: col(2),
        phase_feff: col(3),
        red_factor: col(4),
        lam: col(5),
        real_p: col(6),
        r_eff: reff,
        degeneracy: deg,
        feff_version: version,
        absorber: atoms.first().cloned().unwrap_or_default(),
        scatterer: atoms.get(1).cloned().unwrap_or_default(),
        source_path: Some(name.to_string()),
        source_hash: Some(crate::sha256_hex(data)),
        metadata,
    })
}
