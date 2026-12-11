//! `wtexafs-wasm`: WebAssembly bindings exposing the serverless WT-EXAFS engine to React.
//!
//! Every export mirrors a function of `app/frontend/src/api.ts`; request bodies are passed as JSON
//! strings (same shape as the FastAPI payloads) and errors surface as JS `Error` objects.
use serde::Serialize;
use wasm_bindgen::prelude::*;

pub mod engine;

#[wasm_bindgen(start)]
pub fn init() {
    wtexafs_io::set_time_source(js_sys::Date::now);
}

fn js_err(msg: impl AsRef<str>) -> JsValue {
    js_sys::Error::new(msg.as_ref()).into()
}

/// Plain-object (not `Map`) conversion; NaN/Inf already mapped to `null` by the engine.
fn to_js<T: Serialize + ?Sized>(v: &T) -> Result<JsValue, JsValue> {
    v.serialize(&serde_wasm_bindgen::Serializer::json_compatible()).map_err(|e| js_err(e.to_string()))
}

fn json_out(r: engine::EngineResult<serde_json::Value>) -> Result<JsValue, JsValue> {
    to_js(&r.map_err(js_err)?)
}

fn set(obj: &JsValue, key: &str, val: &JsValue) -> Result<(), JsValue> {
    js_sys::Reflect::set(obj, &JsValue::from_str(key), val).map(|_| ())
}

/// `{ filename, mime, bytes: Uint8Array }`
fn file_out(r: engine::EngineResult<engine::ExportFile>) -> Result<JsValue, JsValue> {
    let f = r.map_err(js_err)?;
    let obj: JsValue = js_sys::Object::new().into();
    set(&obj, "filename", &JsValue::from_str(&f.filename))?;
    set(&obj, "mime", &JsValue::from_str(&f.mime))?;
    set(&obj, "bytes", &js_sys::Uint8Array::from(f.bytes.as_slice()).into())?;
    Ok(obj)
}

#[wasm_bindgen]
pub fn wtexafs_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// `SpectrumSummary`
#[wasm_bindgen]
pub fn load_demo_two_shell() -> Result<JsValue, JsValue> {
    json_out(engine::load_demo_two_shell())
}

/// `SpectrumSummary`
#[wasm_bindgen]
pub fn load_demo_hama() -> Result<JsValue, JsValue> {
    json_out(engine::load_demo_hama())
}

/// `SpectrumSummary[]`
#[wasm_bindgen]
pub fn list_spectra() -> Result<JsValue, JsValue> {
    to_js(&engine::list_spectra())
}

/// `AsciiPreviewResponse`
#[wasm_bindgen]
pub fn preview_ascii(filename: &str, data: &[u8]) -> Result<JsValue, JsValue> {
    json_out(engine::preview_ascii(filename, data))
}

/// `UploadResponse`; `opts_json` = `{k_col?, y_cols?, skip_rows?, w_in?, group_ids?}`.
#[wasm_bindgen]
pub fn upload_data_file(filename: &str, data: &[u8], opts_json: &str) -> Result<JsValue, JsValue> {
    json_out(engine::upload_data_file(filename, data, opts_json))
}

/// `SpectrumSummary[]`; `group_ids_json` = JSON array of ids/labels (or `"null"` for all).
#[wasm_bindgen]
pub fn load_project_groups(file_id: &str, group_ids_json: &str) -> Result<JsValue, JsValue> {
    json_out(engine::load_project_groups(file_id, group_ids_json))
}

/// `FeffInfo`
#[wasm_bindgen]
pub fn upload_feff_file(filename: &str, data: &[u8]) -> Result<JsValue, JsValue> {
    json_out(engine::upload_feff_file(filename, data))
}

/// `ComputeWTResponse` with `Float32Array` maps and `Uint8Array` `coi_valid` (row-major n_r x n_k).
#[wasm_bindgen]
pub fn compute_wt(req_json: &str) -> Result<JsValue, JsValue> {
    let out = engine::compute_wt(req_json).map_err(js_err)?;
    let obj = to_js(&out.meta)?;
    for (key, v) in [
        ("magnitude", &out.magnitude),
        ("real", &out.real),
        ("imag", &out.imag),
        ("phase", &out.phase),
        ("coi_support", &out.coi_support),
    ] {
        set(&obj, key, &js_sys::Float32Array::from(v.as_slice()).into())?;
    }
    set(&obj, "coi_valid", &js_sys::Uint8Array::from(out.coi_valid.as_slice()).into())?;
    Ok(obj)
}

/// `IWTResponse`; `req_json` = `{compute_id, params_hash?, roi?}`.
#[wasm_bindgen]
pub fn compute_iwt(req_json: &str) -> Result<JsValue, JsValue> {
    json_out(engine::compute_iwt_route(req_json))
}

/// `ResolutionInfo`; `req_json` = `{...WTParamsState, r_coord, feff_id?, b?}`.
#[wasm_bindgen]
pub fn query_resolution(req_json: &str) -> Result<JsValue, JsValue> {
    json_out(engine::query_resolution(req_json))
}

#[wasm_bindgen]
pub fn export_origin_xlsx(req_json: &str) -> Result<JsValue, JsValue> {
    file_out(engine::export_origin_xlsx(req_json))
}

#[wasm_bindgen]
pub fn export_origin_matrix_csv(req_json: &str) -> Result<JsValue, JsValue> {
    file_out(engine::export_origin_matrix_csv(req_json))
}

#[wasm_bindgen]
pub fn export_origin_xyz_csv(req_json: &str) -> Result<JsValue, JsValue> {
    file_out(engine::export_origin_xyz_csv(req_json))
}

#[wasm_bindgen]
pub fn export_npz(req_json: &str) -> Result<JsValue, JsValue> {
    file_out(engine::export_npz(req_json))
}

#[wasm_bindgen]
pub fn export_batch_zip(req_json: &str) -> Result<JsValue, JsValue> {
    file_out(engine::export_batch_zip(req_json))
}

/// Vector PDF `{ filename, mime: "application/pdf", bytes }`.
#[wasm_bindgen]
pub fn export_figure_pdf(req_json: &str) -> Result<JsValue, JsValue> {
    file_out(engine::export_figure_pdf(req_json))
}

/// `{ filename, svg }` for client-side 600 DPI PNG rasterization.
#[wasm_bindgen]
pub fn export_figure_svg(req_json: &str) -> Result<JsValue, JsValue> {
    let (filename, svg) = engine::export_figure_svg(req_json).map_err(js_err)?;
    let obj: JsValue = js_sys::Object::new().into();
    set(&obj, "filename", &JsValue::from_str(&filename))?;
    set(&obj, "svg", &JsValue::from_str(&svg))?;
    Ok(obj)
}
