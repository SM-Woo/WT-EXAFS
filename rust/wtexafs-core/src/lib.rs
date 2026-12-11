//! `wtexafs-core`: Pure-Rust, WASM-compatible Wavelet Transform EXAFS scientific engine.

pub mod cwt;
pub mod fourier;
pub mod models;
pub mod synthetic;
pub mod wavelets;

pub use cwt::{compute_cwt, compute_iwt, roi_mask};
pub use fourier::{compute_ft, make_window, trapezoid_weights};
pub use models::*;
pub use synthetic::make_two_shell_exafs;
pub use wavelets::{
    build_feff_funke2007_mother, cauchy_admissibility, cauchy_norm_l2, cauchy_psi, cauchy_psi_hat,
    compute_resolution, morlet_admissibility, morlet_norm_l2, morlet_psi, morlet_psi_hat,
    scale_q_from_r, single_tone_ridge_z, FunkeMother,
};
