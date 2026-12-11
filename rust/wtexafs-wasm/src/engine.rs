//! Pure-Rust serverless engine behind the `#[wasm_bindgen]` exports (parity with
//! `app/backend/{routes_data,routes_compute,routes_export,session_store}.py`).
//!
//! Everything here is plain Rust (`serde_json::Value` / byte vectors) so it is unit-testable on
//! the host; `lib.rs` only converts to `JsValue` / typed arrays.

use serde::Deserialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::HashMap;
use wtexafs_core::{
    compute_cwt, compute_iwt, compute_resolution, make_two_shell_exafs, roi_mask, FeffPath,
    IWTResult, ResolutionInfo, RoiSpec, Spectrum, WTComponent, WTParams, WTResult, WaveletKind,
};
use wtexafs_io::export_origin::{component_name, MIME_NPZ, MIME_XLSX, MIME_ZIP};
use wtexafs_io::{py_json_dumps, PlotOptions};

pub const MAX_RESULTS: usize = 32; // ponytail: LRU cap on cached full-precision WT results
pub const PREVIEW_MAX_K: usize = 160;
pub const PREVIEW_MAX_R: usize = 80;
pub const PREVIEW_MAX_NR: usize = 64;
pub const HAMA_TEST_SPECTRUM: &[u8] =
    include_bytes!("../../../Reference tool/HAMA_WT-EXAFS/testSpectrum.TXT");

pub type EngineResult<T> = Result<T, String>;

fn e<E: std::fmt::Display>(err: E) -> String {
    err.to_string()
}

// --------------------------------------------------------------------------- session store

pub struct ComputeEntry {
    pub wt: WTResult,
    pub params_hash: String,
    pub spectrum_id: String,
    pub feff_id: Option<String>,
    pub iwt: Option<IWTResult>,
}

#[derive(Default)]
pub struct SessionStore {
    spectra: Vec<(String, Spectrum)>,
    feff: HashMap<String, FeffPath>,
    files: HashMap<String, (String, Vec<u8>)>,
    /// LRU order: least recently used first.
    results: Vec<(String, ComputeEntry)>,
}

thread_local! {
    static STORE: RefCell<SessionStore> = RefCell::new(SessionStore::default());
}

fn with_store<T>(f: impl FnOnce(&mut SessionStore) -> T) -> T {
    STORE.with(|s| f(&mut s.borrow_mut()))
}

pub fn new_id(prefix: &str) -> String {
    let mut buf = [0u8; 6];
    getrandom::getrandom(&mut buf).expect("random id");
    let hex: String = buf.iter().map(|b| format!("{b:02x}")).collect();
    format!("{prefix}_{hex}")
}

impl SessionStore {
    fn add_spectrum(&mut self, s: Spectrum) -> String {
        let sid = new_id("spec");
        self.spectra.push((sid.clone(), s));
        sid
    }

    fn get_spectrum(&self, sid: &str) -> EngineResult<&Spectrum> {
        self.spectra
            .iter()
            .find(|(id, _)| id == sid)
            .map(|(_, s)| s)
            .ok_or_else(|| format!("Unknown spectrum_id '{sid}'"))
    }

    fn get_feff(&self, fid: Option<&str>) -> EngineResult<Option<FeffPath>> {
        match fid {
            None => Ok(None),
            Some(f) => self.feff.get(f).cloned().map(Some).ok_or_else(|| format!("Unknown feff_id '{f}'")),
        }
    }

    fn add_result(&mut self, entry: ComputeEntry) -> String {
        let cid = new_id("wt");
        self.results.push((cid.clone(), entry));
        while self.results.len() > MAX_RESULTS {
            self.results.remove(0);
        }
        cid
    }

    fn get_result(&mut self, cid: &str, phash: Option<&str>) -> EngineResult<&mut ComputeEntry> {
        let Some(pos) = self.results.iter().position(|(id, _)| id == cid) else {
            return Err(format!(
                "Unknown or expired compute_id '{cid}' (preview results are never exportable; \
                 recompute with preview=false)"
            ));
        };
        if let Some(h) = phash {
            if h != self.results[pos].1.params_hash {
                return Err("params_hash does not match the cached full-precision result".into());
            }
        }
        let item = self.results.remove(pos);
        self.results.push(item);
        Ok(&mut self.results.last_mut().unwrap().1)
    }
}

/// Number of cached full-precision results (LRU size).
pub fn cached_results() -> usize {
    with_store(|s| s.results.len())
}

/// Register an externally built result (tests / future persistence).
pub fn insert_result(wt: WTResult, spectrum_id: &str, feff_id: Option<&str>) -> (String, String) {
    let phash = params_hash(&wt.params, spectrum_id, feff_id);
    let cid = with_store(|s| {
        s.add_result(ComputeEntry {
            wt,
            params_hash: phash.clone(),
            spectrum_id: spectrum_id.into(),
            feff_id: feff_id.map(String::from),
            iwt: None,
        })
    });
    (cid, phash)
}

/// SHA-256 of `json.dumps({"params", "spectrum_id", "feff_id"}, sort_keys=True)`.
pub fn params_hash(params: &WTParams, spectrum_id: &str, feff_id: Option<&str>) -> String {
    let blob = json!({"params": params, "spectrum_id": spectrum_id, "feff_id": feff_id});
    let digest = Sha256::digest(py_json_dumps(&blob, true).as_bytes());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        js_sys::Date::now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64() * 1e3)
            .unwrap_or(0.0)
    }
}

// --------------------------------------------------------------------------- JSON helpers

fn fnum(v: f64) -> Value {
    serde_json::Number::from_f64(v).map(Value::Number).unwrap_or(Value::Null)
}

fn arr(v: &[f64]) -> Value {
    Value::Array(v.iter().map(|&x| fnum(x)).collect())
}

fn ext(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    match base.rfind('.') {
        Some(i) if i > 0 => base[i..].to_lowercase(),
        _ => String::new(),
    }
}

fn safe_name(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or("").trim();
    if base.is_empty() {
        "upload.dat".into()
    } else {
        base.into()
    }
}

fn is_ascii_name(name: &str) -> bool {
    let x = ext(name);
    matches!(x.as_str(), ".chi" | ".xdi" | ".txt" | ".csv" | ".dat" | "") || x.starts_with(".chik")
}

fn is_project_name(name: &str) -> bool {
    matches!(ext(name).as_str(), ".larix" | ".prj")
}

pub fn spectrum_summary(sid: &str, s: &Spectrum) -> Value {
    let md = &s.metadata;
    let get = |k: &str| md.get(k).cloned().unwrap_or(Value::Null);
    let fin = s.k.iter().copied().filter(|v| v.is_finite());
    let k_min = fin.clone().fold(f64::INFINITY, f64::min);
    let k_max = fin.fold(f64::NEG_INFINITY, f64::max);
    json!({
        "spectrum_id": sid, "name": s.name, "n_points": s.k.len(),
        "k_min": fnum(k_min), "k_max": fnum(k_max),
        "w_in": fnum(s.w_in), "w_in_source": get("w_in_source"),
        "extension_w_hint": get("extension_w_hint"), "header_w_hint": get("header_w_hint"),
        "group_id": s.group_id, "column_name": s.column_name, "source_path": s.source_path,
        "source_hash": s.source_hash, "format": get("format"),
        "axis_quality": s.axis_quality,
        "warnings": md.get("warnings").cloned().unwrap_or(json!([])),
    })
}

fn register(spectra: Vec<Spectrum>, filename: &str) -> Vec<Value> {
    with_store(|st| {
        spectra
            .into_iter()
            .map(|mut s| {
                s.source_path = Some(filename.to_string());
                let sid = st.add_spectrum(s);
                spectrum_summary(&sid, &st.spectra.last().unwrap().1)
            })
            .collect()
    })
}

// --------------------------------------------------------------------------- data routes

pub fn load_demo_two_shell() -> EngineResult<Value> {
    let mut s = make_two_shell_exafs();
    s.name = "demo: two-shell synthetic".into();
    s.metadata["demo"] = json!("two-shell");
    Ok(register(vec![s], "demo: two-shell synthetic").remove(0))
}

pub fn load_demo_hama() -> EngineResult<Value> {
    let mut specs = wtexafs_io::load_ascii_spectra_bytes("testSpectrum.TXT", HAMA_TEST_SPECTRUM, 0, None, None, None)
        .map_err(e)?;
    let mut s = specs.remove(0);
    s.name = "demo: HAMA testSpectrum".into();
    s.metadata["demo"] = json!("hama-test");
    Ok(register(vec![s], "testSpectrum.TXT").remove(0))
}

pub fn list_spectra() -> Value {
    with_store(|st| Value::Array(st.spectra.iter().map(|(sid, s)| spectrum_summary(sid, s)).collect()))
}

pub fn preview_ascii(filename: &str, data: &[u8]) -> EngineResult<Value> {
    let name = safe_name(filename);
    if !is_ascii_name(&name) {
        return Err(format!("Preview supports ASCII files only, got '{name}'"));
    }
    serde_json::to_value(wtexafs_io::preview_ascii_bytes(&name, data, 50).map_err(e)?).map_err(e)
}

/// `"1,2"`, `"[1,2]"`, `[1, 2]` or `null` -> list.
fn parse_list(v: Option<&Value>) -> EngineResult<Option<Vec<Value>>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(a)) => Ok((!a.is_empty()).then(|| a.clone())),
        Some(Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.starts_with('[') {
                parse_list(Some(&serde_json::from_str::<Value>(t).map_err(e)?))
            } else {
                Ok(Some(t.split(',').map(str::trim).filter(|x| !x.is_empty()).map(|x| json!(x)).collect()))
            }
        }
        Some(other) => Err(format!("Expected a list, got {other}")),
    }
}

fn as_usize(v: &Value) -> EngineResult<usize> {
    match v {
        Value::Number(n) => n.as_u64().map(|x| x as usize).ok_or_else(|| format!("Invalid column {n}")),
        Value::String(s) => s.trim().parse().map_err(|_| format!("Invalid column '{s}'")),
        other => Err(format!("Invalid column {other}")),
    }
}

fn as_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct UploadOpts {
    k_col: Option<usize>,
    y_cols: Option<Value>,
    skip_rows: Option<usize>,
    w_in: Option<f64>,
    group_ids: Option<Value>,
}

fn parse_json<T: for<'de> Deserialize<'de> + Default>(s: &str) -> EngineResult<T> {
    if s.trim().is_empty() {
        return Ok(T::default());
    }
    serde_json::from_str(s).map_err(|err| format!("Invalid request JSON: {err}"))
}

fn load_project(name: &str, data: &[u8], group_ids: Option<&[String]>) -> EngineResult<Vec<Spectrum>> {
    let r = if ext(name) == ".larix" {
        wtexafs_io::load_larix_spectra_bytes(name, data, group_ids)
    } else {
        wtexafs_io::load_athena_prj_spectra_bytes(name, data, group_ids)
    };
    r.map_err(e)
}

pub fn upload_data_file(filename: &str, data: &[u8], opts_json: &str) -> EngineResult<Value> {
    let opts: UploadOpts = parse_json(opts_json)?;
    let name = safe_name(filename);
    if is_project_name(&name) {
        let groups = if ext(&name) == ".larix" {
            wtexafs_io::list_larix_groups_bytes(&name, data)
        } else {
            wtexafs_io::list_athena_prj_groups_bytes(&name, data)
        }
        .map_err(|err| format!("Could not read project file '{name}': {err}"))?;
        let file_id = new_id("file");
        with_store(|st| st.files.insert(file_id.clone(), (name.clone(), data.to_vec())));
        let gids: Option<Vec<String>> = parse_list(opts.group_ids.as_ref())?.map(|v| v.iter().map(as_string).collect());
        let spectra = match &gids {
            Some(g) => register(load_project(&name, data, Some(g))?, &name),
            None => vec![],
        };
        return Ok(json!({"kind": "project", "file_id": file_id, "filename": name,
                         "groups": groups, "spectra": spectra}));
    }
    if !is_ascii_name(&name) {
        return Err(format!("Unsupported file type '{name}'"));
    }
    let y_cols: Option<Vec<usize>> = match parse_list(opts.y_cols.as_ref())? {
        Some(v) => Some(v.iter().map(as_usize).collect::<EngineResult<_>>()?),
        None => None,
    };
    let spectra = wtexafs_io::load_ascii_spectra_bytes(
        &name,
        data,
        opts.k_col.unwrap_or(0),
        y_cols.as_deref(),
        opts.skip_rows,
        opts.w_in,
    )
    .map_err(e)?;
    Ok(json!({"kind": "ascii", "filename": name, "spectra": register(spectra, &name)}))
}

/// Load groups from a previously uploaded `.larix`/`.prj` without re-uploading it.
pub fn load_project_groups(file_id: &str, group_ids_json: &str) -> EngineResult<Value> {
    let (name, data) = with_store(|st| st.files.get(file_id).cloned())
        .ok_or_else(|| format!("Unknown file_id '{file_id}'"))?;
    let gids: Option<Vec<String>> = if group_ids_json.trim().is_empty() {
        None
    } else {
        parse_list(Some(&serde_json::from_str::<Value>(group_ids_json).map_err(e)?))?
            .map(|v| v.iter().map(as_string).collect())
    };
    Ok(Value::Array(register(load_project(&name, &data, gids.as_deref())?, &name)))
}

pub fn upload_feff_file(filename: &str, data: &[u8]) -> EngineResult<Value> {
    let name = safe_name(filename);
    if !wtexafs_io::is_feff_dat_bytes(data) {
        return Err(format!("'{name}' is not a feffNNNN.dat file"));
    }
    let p = wtexafs_io::load_feff_path_bytes(&name, data).map_err(e)?;
    let info = json!({
        "filename": name, "r_eff": fnum(p.r_eff), "absorber": p.absorber,
        "scatterer": p.scatterer, "degeneracy": fnum(p.degeneracy), "feff_version": p.feff_version,
        "k_min": fnum(p.k.iter().copied().fold(f64::INFINITY, f64::min)),
        "k_max": fnum(p.k.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        "n_points": p.k.len(), "source_hash": p.source_hash, "metadata": p.metadata,
    });
    let fid = new_id("feff");
    with_store(|st| st.feff.insert(fid.clone(), p));
    let mut info = info;
    info["feff_id"] = json!(fid);
    Ok(info)
}

// --------------------------------------------------------------------------- compute routes

#[derive(Deserialize)]
struct ComputeWTRequest {
    #[serde(flatten)]
    params: WTParams,
    spectrum_id: String,
    #[serde(default)]
    feff_id: Option<String>,
    #[serde(default)]
    resolution_r_points: Vec<f64>,
    #[serde(default)]
    preview: bool,
    #[serde(default)]
    compact: bool,
    #[serde(default)]
    request_seq: i64,
}

fn resolve(wt: &WTResult, feff: Option<&FeffPath>, r_points: &[f64]) -> Vec<(&'static str, f64, Result<ResolutionInfo, String>)> {
    let b = wt.peak.as_ref().map(|p| p.k_peak);
    let mut pts: Vec<(&'static str, f64)> = wt.peak.iter().map(|p| ("peak", p.r_peak)).collect();
    pts.extend(r_points.iter().map(|&r| ("user", r)));
    pts.into_iter()
        .map(|(src, r)| (src, r, compute_resolution(r, &wt.params, feff, b).map_err(e)))
        .collect()
}

fn resolutions_for(wt: &WTResult, feff: Option<&FeffPath>, r_points: &[f64]) -> Vec<Value> {
    resolve(wt, feff, r_points)
        .into_iter()
        .map(|(src, r, info)| match info {
            Ok(i) => {
                let mut v = serde_json::to_value(&i).unwrap_or(json!({}));
                let mut m = Map::new();
                m.insert("source".into(), json!(src));
                if let Value::Object(o) = &mut v {
                    m.append(o);
                }
                Value::Object(m)
            }
            Err(err) => json!({"source": src, "r_coord": fnum(r), "error": err}),
        })
        .collect()
}

fn resolution_objects(wt: &WTResult, feff: Option<&FeffPath>, r_points: &[f64]) -> Vec<ResolutionInfo> {
    resolve(wt, feff, r_points).into_iter().filter_map(|(_, _, i)| i.ok()).collect()
}

/// Decimated (preview) or full-precision view for the client; typed arrays travel separately.
#[derive(Debug)]
pub struct ComputeOutput {
    pub meta: Value,
    pub magnitude: Vec<f32>,
    pub real: Vec<f32>,
    pub imag: Vec<f32>,
    pub phase: Vec<f32>,
    pub coi_support: Vec<f32>,
    pub coi_valid: Vec<u8>,
}

pub fn compute_wt(req_json: &str) -> EngineResult<ComputeOutput> {
    let req: ComputeWTRequest = serde_json::from_str(req_json).map_err(|err| format!("Invalid request JSON: {err}"))?;
    let params = req.params.clone();
    let (spectrum, feff) = with_store(|st| -> EngineResult<_> {
        Ok((st.get_spectrum(&req.spectrum_id)?.clone(), st.get_feff(req.feff_id.as_deref())?))
    })?;
    let mut compute_params = params.clone();
    if req.preview && compute_params.n_r > PREVIEW_MAX_NR {
        compute_params.n_r = PREVIEW_MAX_NR;
    }
    let t0 = now_ms();
    let wt = compute_cwt(&spectrum, &compute_params, feff.as_ref()).map_err(e)?;
    let elapsed = now_ms() - t0;
    let phash = params_hash(&params, &req.spectrum_id, req.feff_id.as_deref());
    let resolutions = resolutions_for(&wt, feff.as_ref(), &req.resolution_r_points);
    let (nk, nr) = (wt.k.len(), wt.r.len());
    let (sk, sr) = if req.preview {
        (nk.div_ceil(PREVIEW_MAX_K).max(1), nr.div_ceil(PREVIEW_MAX_R).max(1))
    } else {
        (1, 1)
    };
    let cols: Vec<usize> = (0..nk).step_by(sk).collect();
    let rows: Vec<usize> = (0..nr).step_by(sr).collect();
    let phase_full = wt.phase(1e-3);
    let mut out = ComputeOutput {
        meta: Value::Null,
        magnitude: Vec::with_capacity(rows.len() * cols.len()),
        real: Vec::new(),
        imag: Vec::new(),
        phase: Vec::new(),
        coi_support: Vec::new(),
        coi_valid: Vec::new(),
    };
    for &i in &rows {
        for &j in &cols {
            let idx = i * nk + j;
            let w: num_complex::Complex64 = wt.w_complex[idx];
            out.magnitude.push(w.norm() as f32);
            out.real.push(w.re as f32);
            out.imag.push(w.im as f32);
            out.phase.push(phase_full[idx] as f32);
            out.coi_support.push(wt.coi_support[idx] as f32);
            out.coi_valid.push(u8::from(wt.coi_valid[idx]));
        }
    }
    let k_out: Vec<f64> = cols.iter().map(|&j| wt.k[j]).collect();
    let r_out: Vec<f64> = rows.iter().map(|&i| wt.r[i]).collect();
    let ft = wt.ft.as_ref().map(|ft| {
        json!({"r": arr(&ft.r), "magnitude": arr(&ft.magnitude), "real": arr(&ft.real), "imag": arr(&ft.imag)})
    });
    let mut meta = json!({
        "params_hash": phash, "request_seq": req.request_seq,
        "is_preview": req.preview, "compact": req.compact, "elapsed_ms": fnum(elapsed),
        "n_r": r_out.len(), "n_k": k_out.len(), "k": arr(&k_out), "r": arr(&r_out),
        "k_proc": arr(&wt.k_proc), "chi_weighted": arr(&wt.chi_weighted),
        "window_values": arr(&wt.window_values), "f_signal": arr(&wt.f_signal),
        "ft": ft, "peak": wt.peak, "r_nyquist": wt.r_nyquist.map(fnum),
        "delta_r_range": wt.delta_r_range.map(fnum), "r_axis_unit": wt.r_axis_unit,
        "r_axis_label": wt.r_axis_label, "resolutions": resolutions,
        "provenance": if req.preview { json!({}) } else { wt.provenance.clone() },
    });
    // Preview results are never registered -> never exportable (A4).
    let cid = if req.preview {
        Value::Null
    } else {
        let entry = ComputeEntry {
            wt,
            params_hash: phash,
            spectrum_id: req.spectrum_id,
            feff_id: req.feff_id,
            iwt: None,
        };
        json!(with_store(|st| st.add_result(entry)))
    };
    meta["compute_id"] = cid;
    out.meta = meta;
    Ok(out)
}

#[derive(Deserialize)]
struct IWTRequest {
    compute_id: String,
    #[serde(default)]
    params_hash: Option<String>,
    #[serde(default)]
    roi: Option<RoiSpec>,
}

pub fn compute_iwt_route(req_json: &str) -> EngineResult<Value> {
    let req: IWTRequest = serde_json::from_str(req_json).map_err(|err| format!("Invalid request JSON: {err}"))?;
    with_store(|st| {
        let entry = st.get_result(&req.compute_id, req.params_hash.as_deref())?;
        let mask = match &req.roi {
            Some(roi) => Some(roi_mask(roi, &entry.wt.k, &entry.wt.r).map_err(e)?),
            None => None,
        };
        let res = compute_iwt(&entry.wt, mask.as_deref()).map_err(e)?;
        entry.iwt = Some(res.clone());
        Ok(json!({
            "compute_id": req.compute_id, "params_hash": entry.params_hash,
            "k": arr(&res.k), "f_target": arr(&res.f_target), "f_reconstructed": arr(&res.f_reconstructed),
            "residual": arr(&res.residual), "r_sq": res.r_sq.map(fnum), "nrmse": res.nrmse.map(fnum),
            "c_plus": fnum(res.c_plus), "c_minus": fnum(res.c_minus), "roi_applied": res.roi_applied,
            "warnings": res.warnings,
        }))
    })
}

#[derive(Deserialize)]
struct ResolutionRequest {
    #[serde(flatten)]
    params: WTParams,
    r_coord: f64,
    #[serde(default)]
    feff_id: Option<String>,
    #[serde(default)]
    b: Option<f64>,
}

pub fn query_resolution(req_json: &str) -> EngineResult<Value> {
    let req: ResolutionRequest = serde_json::from_str(req_json).map_err(|err| format!("Invalid request JSON: {err}"))?;
    let feff = with_store(|st| st.get_feff(req.feff_id.as_deref()))?;
    let info = compute_resolution(req.r_coord, &req.params, feff.as_ref(), req.b).map_err(e)?;
    serde_json::to_value(info).map_err(e)
}

// --------------------------------------------------------------------------- export routes

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct ExportRequest {
    compute_id: String,
    #[serde(default)]
    params_hash: Option<String>,
    #[serde(default)]
    iwt: bool,
    #[serde(default)]
    mask_coi: bool,
    #[serde(default)]
    resolution_r_points: Vec<f64>,
    #[serde(default = "default_component")]
    component: WTComponent,
    #[serde(default = "default_true")]
    as_zip: bool,
    #[serde(default)]
    normalize: bool,
}

fn default_component() -> WTComponent {
    WTComponent::Magnitude
}

#[derive(Deserialize)]
struct FigureRequest {
    compute_id: String,
    #[serde(default)]
    params_hash: Option<String>,
    #[serde(default)]
    iwt: bool,
    #[serde(default)]
    resolution_r_points: Vec<f64>,
    #[serde(flatten)]
    plot: PlotOptions,
}

#[derive(Deserialize)]
struct BatchRequest {
    #[serde(flatten)]
    params: WTParams,
    spectrum_ids: Vec<String>,
    #[serde(default)]
    feff_id: Option<String>,
    #[serde(default)]
    mask_coi: bool,
    #[serde(default)]
    normalize: bool,
}

/// Downloadable artifact `{ filename, mime, bytes }`.
#[derive(Debug)]
pub struct ExportFile {
    pub filename: String,
    pub mime: String,
    pub bytes: Vec<u8>,
}

/// Python `re.sub(r"[^\w.-]+", "_", name)`.
fn sanitize(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut in_run = false;
    for c in name.chars() {
        if c.is_alphanumeric() || matches!(c, '_' | '.' | '-') {
            out.push(c);
            in_run = false;
        } else if !in_run {
            out.push('_');
            in_run = true;
        }
    }
    out
}

fn stem(st: &SessionStore, spectrum_id: &str, wavelet: WaveletKind) -> String {
    let name = st.get_spectrum(spectrum_id).map(|s| s.name.clone()).unwrap_or_else(|_| "wt".into());
    let s = sanitize(&name);
    let s = s.trim_matches('_');
    format!("{}_{}", if s.is_empty() { "wt" } else { s }, wavelet.as_str())
}

/// iWT only for analytic mothers; FEFF wavelets silently omit it (no error).
fn iwt_for(entry: &mut ComputeEntry, want: bool) -> EngineResult<Option<IWTResult>> {
    if !want || !matches!(entry.wt.params.wavelet, WaveletKind::Morlet | WaveletKind::Cauchy) {
        return Ok(None);
    }
    if entry.iwt.is_none() {
        entry.iwt = Some(compute_iwt(&entry.wt, None).map_err(e)?);
    }
    Ok(entry.iwt.clone())
}

/// Run `f(stem, entry, feff)` on a cached full-precision result.
fn with_entry<T>(
    compute_id: &str,
    phash: Option<&str>,
    f: impl FnOnce(&str, &mut ComputeEntry, Option<FeffPath>) -> EngineResult<T>,
) -> EngineResult<T> {
    with_store(|st| {
        let (fid, sid, wavelet) = {
            let en = st.get_result(compute_id, phash)?;
            (en.feff_id.clone(), en.spectrum_id.clone(), en.wt.params.wavelet)
        };
        let feff = fid.and_then(|f| st.feff.get(&f).cloned());
        let stem_name = stem(st, &sid, wavelet);
        f(&stem_name, st.get_result(compute_id, phash)?, feff)
    })
}

fn parse_export(req_json: &str) -> EngineResult<ExportRequest> {
    serde_json::from_str(req_json).map_err(|err| format!("Invalid request JSON: {err}"))
}

fn suffix(normalize: bool) -> &'static str {
    if normalize {
        "_norm"
    } else {
        ""
    }
}

pub fn export_origin_xlsx(req_json: &str) -> EngineResult<ExportFile> {
    let req = parse_export(req_json)?;
    with_entry(&req.compute_id, req.params_hash.as_deref(), |stem, entry, feff| {
        let res = resolution_objects(&entry.wt, feff.as_ref(), &req.resolution_r_points);
        let iwt = iwt_for(entry, req.iwt)?;
        let bytes = wtexafs_io::export_origin_xlsx_bytes(&entry.wt, iwt.as_ref(), req.mask_coi, Some(&res), req.normalize)
            .map_err(e)?;
        Ok(ExportFile { filename: format!("{stem}{}.xlsx", suffix(req.normalize)), mime: MIME_XLSX.into(), bytes })
    })
}

pub fn export_origin_matrix_csv(req_json: &str) -> EngineResult<ExportFile> {
    let req = parse_export(req_json)?;
    with_entry(&req.compute_id, req.params_hash.as_deref(), |stem, entry, _| {
        let base = format!("{stem}_matrix_{}{}", component_name(req.component), suffix(req.normalize));
        let (bytes, filename, mime) = wtexafs_io::export_origin_matrix_csv_bytes(
            &entry.wt, req.component, req.mask_coi, req.normalize, req.as_zip, &base,
        )
        .map_err(e)?;
        Ok(ExportFile { filename, mime, bytes })
    })
}

pub fn export_origin_xyz_csv(req_json: &str) -> EngineResult<ExportFile> {
    let req = parse_export(req_json)?;
    with_entry(&req.compute_id, req.params_hash.as_deref(), |stem, entry, _| {
        let base = format!("{stem}_xyz{}", suffix(req.normalize));
        let (bytes, filename, mime) =
            wtexafs_io::export_origin_xyz_csv_bytes(&entry.wt, req.mask_coi, req.normalize, req.as_zip, &base)
                .map_err(e)?;
        Ok(ExportFile { filename, mime, bytes })
    })
}

pub fn export_npz(req_json: &str) -> EngineResult<ExportFile> {
    let req = parse_export(req_json)?;
    with_entry(&req.compute_id, req.params_hash.as_deref(), |stem, entry, _| {
        let bytes = wtexafs_io::export_lossless_npz_bytes(&entry.wt).map_err(e)?;
        Ok(ExportFile { filename: format!("{stem}.npz"), mime: MIME_NPZ.into(), bytes })
    })
}

pub fn export_batch_zip(req_json: &str) -> EngineResult<ExportFile> {
    let req: BatchRequest = serde_json::from_str(req_json).map_err(|err| format!("Invalid request JSON: {err}"))?;
    if req.spectrum_ids.is_empty() {
        return Err("spectrum_ids must contain at least one id".into());
    }
    let (specs, feff) = with_store(|st| -> EngineResult<_> {
        let specs = req
            .spectrum_ids
            .iter()
            .map(|sid| st.get_spectrum(sid).map(|s| (sid.clone(), s.clone())))
            .collect::<EngineResult<Vec<_>>>()?;
        Ok((specs, st.get_feff(req.feff_id.as_deref())?))
    })?;
    let mut results: Vec<(String, WTResult)> = Vec::new();
    for (sid, s) in &specs {
        let key = if results.iter().any(|(n, _)| *n == s.name) { format!("{}_{sid}", s.name) } else { s.name.clone() };
        results.push((key, compute_cwt(s, &req.params, feff.as_ref()).map_err(e)?));
    }
    let bytes = wtexafs_io::export_batch_zip_bytes(&results, None, req.mask_coi, None, req.normalize).map_err(e)?;
    Ok(ExportFile {
        filename: format!("wt_batch_{}{}.zip", req.params.wavelet.as_str(), suffix(req.normalize)),
        mime: MIME_ZIP.into(),
        bytes,
    })
}

fn figure<T>(
    req_json: &str,
    render: impl FnOnce(&WTResult, Option<&IWTResult>, &[ResolutionInfo], &PlotOptions) -> EngineResult<T>,
) -> EngineResult<(String, T)> {
    let req: FigureRequest = serde_json::from_str(req_json).map_err(|err| format!("Invalid request JSON: {err}"))?;
    with_entry(&req.compute_id, req.params_hash.as_deref(), |stem, entry, feff| {
        let iwt = iwt_for(entry, req.iwt)?;
        let res = resolution_objects(&entry.wt, feff.as_ref(), &req.resolution_r_points);
        Ok((format!("{stem}_figure"), render(&entry.wt, iwt.as_ref(), &res, &req.plot)?))
    })
}

pub fn export_figure_pdf(req_json: &str) -> EngineResult<ExportFile> {
    let (stem, bytes) = figure(req_json, |wt, iwt, res, o| {
        wtexafs_io::render_three_panel_pdf_bytes(wt, iwt, Some(res), o).map_err(e)
    })?;
    Ok(ExportFile { filename: format!("{stem}.pdf"), mime: "application/pdf".into(), bytes })
}

/// `(filename, svg)` for client-side high-DPI PNG rasterization.
pub fn export_figure_svg(req_json: &str) -> EngineResult<(String, String)> {
    let (stem, svg) = figure(req_json, |wt, iwt, res, o| {
        wtexafs_io::render_three_panel_svg(wt, iwt, Some(res), o).map_err(e)
    })?;
    Ok((format!("{stem}.svg"), svg))
}
