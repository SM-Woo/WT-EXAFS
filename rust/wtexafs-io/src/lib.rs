//! `wtexafs-io`: Pure-Rust parsers, OriginPro exporters, and 3-panel Vector PDF / SVG renderer.
//!
//! Everything works on in-memory byte slices (no filesystem access) so the crate runs unchanged
//! inside `wasm32-unknown-unknown`.
pub use wtexafs_core;

pub mod ascii;
pub mod export_origin;
pub mod feff;
pub mod larix;
pub mod plotting;
mod util;

pub use ascii::{assess_axis_quality, load_ascii_spectra_bytes, preview_ascii_bytes, AsciiPreview};
pub use export_origin::{
    build_metadata, export_batch_zip_bytes, export_lossless_npz_bytes, export_origin_matrix_csv_bytes,
    export_origin_xlsx_bytes, export_origin_xyz_csv_bytes,
};
pub use feff::{is_feff_dat_bytes, load_feff_path_bytes};
pub use larix::{
    list_athena_prj_groups_bytes, list_larix_groups_bytes, load_athena_prj_spectra_bytes,
    load_larix_spectra_bytes, ProjectGroupInfo,
};
pub use plotting::{render_three_panel_pdf_bytes, render_three_panel_svg, PlotOptions};
pub use util::{fmt_g, py_json_dumps, set_time_source, sha256_hex};

/// Python `wtexafs.__version__` parity.
pub const SOFTWARE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, thiserror::Error)]
pub enum IoError {
    /// Python `ValueError` parity.
    #[error("{0}")]
    Value(String),
    /// Python `KeyError` parity (unknown group id / label).
    #[error("{0}")]
    Key(String),
    #[error("zip error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("xlsx error: {0}")]
    Xlsx(#[from] rust_xlsxwriter::XlsxError),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Core(#[from] wtexafs_core::CoreError),
}

pub type IoResult<T> = Result<T, IoError>;

pub(crate) fn verr<T>(msg: impl Into<String>) -> IoResult<T> {
    Err(IoError::Value(msg.into()))
}
