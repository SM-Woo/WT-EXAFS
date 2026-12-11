//! Shared data contracts for the `wtexafs-core` library (1:1 parity with `wtexafs.models`).

use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("{0}")]
    InvalidInput(String),
}

pub type CoreResult<T> = Result<T, CoreError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaveletKind {
    Morlet,
    Cauchy,
    FeffFunke2007,
    FeffLocalFilter,
}

impl WaveletKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Morlet => "morlet",
            Self::Cauchy => "cauchy",
            Self::FeffFunke2007 => "feff_funke2007",
            Self::FeffLocalFilter => "feff_local_filter",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormMode {
    L2,
    L1,
    #[serde(rename = "admissibility")]
    Admissibility,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotherNormMode {
    Native,
    UnitL2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowKind {
    Hanning,
    KaiserBessel,
    Tukey,
    Welch,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PaddingKind {
    Zero,
    Mirror,
    Hama3x,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridMode {
    UniformFft,
    UniformDirect,
    NonuniformDirect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisBasis {
    KernelFrequency,
    SingleToneRidge,
    DimensionlessScale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeffFilterMode {
    PhaseOnly,
    FullAmplitude,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterpolationKind {
    Cubic,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WTComponent {
    Magnitude,
    Real,
    Imag,
    Phase,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoiShape {
    Rect,
    Ellipse,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoiSpec {
    #[serde(default = "default_roi_shape")]
    pub shape: RoiShape,
    pub k_min: f64,
    pub k_max: f64,
    pub r_min: f64,
    pub r_max: f64,
    #[serde(default)]
    pub taper_width: f64,
}

fn default_roi_shape() -> RoiShape {
    RoiShape::Rect
}

/// Serialize non-finite f64 as JSON `null` (matching Python `jsonable()`).
pub fn ser_opt_f64<S: serde::Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
    if v.is_finite() {
        s.serialize_f64(*v)
    } else {
        s.serialize_none()
    }
}

pub fn ser_opt_f64_option<S: serde::Serializer>(v: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
    match v {
        Some(x) if x.is_finite() => s.serialize_f64(*x),
        _ => s.serialize_none(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisQuality {
    pub n_points: usize,
    #[serde(serialize_with = "ser_opt_f64")]
    pub k_min: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub k_max: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub dk_median: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub dk_min: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub dk_max: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub max_relative_dk_dev: f64,
    pub is_uniform: bool,
    pub has_non_finite: bool,
    pub is_monotonic_increasing: bool,
    pub duplicate_count: usize,
    pub large_gap_indices: Vec<usize>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Spectrum {
    pub k: Vec<f64>,
    pub y: Vec<f64>,
    pub w_in: f64,
    pub name: String,
    pub source_path: Option<String>,
    pub source_hash: Option<String>,
    pub group_id: Option<String>,
    pub column_name: Option<String>,
    pub e0: Option<f64>,
    pub axis_quality: Option<AxisQuality>,
    pub metadata: serde_json::Value,
}

impl Spectrum {
    pub fn new(k: Vec<f64>, y: Vec<f64>, name: impl Into<String>) -> Self {
        Self {
            k,
            y,
            w_in: 0.0,
            name: name.into(),
            source_path: None,
            source_hash: None,
            group_id: None,
            column_name: None,
            e0: None,
            axis_quality: None,
            metadata: serde_json::json!({}),
        }
    }

    /// Return unweighted `chi(k)` if recoverable without invalid power domain.
    pub fn chi_raw(&self) -> Option<Vec<f64>> {
        if self.w_in == 0.0 {
            return Some(self.y.clone());
        }
        let exp = -self.w_in;
        if !exp.is_finite() {
            return None;
        }
        let is_int = (exp - exp.round()).abs() == 0.0;
        let mut out = Vec::with_capacity(self.y.len());
        for (&ki, &yi) in self.k.iter().zip(self.y.iter()) {
            if !ki.is_finite() {
                return None;
            }
            if exp < 0.0 && ki == 0.0 {
                return None;
            }
            if !is_int && ki < 0.0 {
                return None;
            }
            out.push(yi * ki.powf(exp));
        }
        Some(out)
    }

    /// Return `(k_valid, k**w_target * chi(k))` without double k-weighting.
    pub fn weighted(&self, w_target: f64) -> CoreResult<(Vec<f64>, Vec<f64>)> {
        if !w_target.is_finite() || !self.w_in.is_finite() {
            return Err(CoreError::InvalidInput(
                "k-weight exponents must be finite".into(),
            ));
        }
        if self.k.len() != self.y.len() {
            return Err(CoreError::InvalidInput(
                "k and y arrays must have equal length".into(),
            ));
        }
        let delta_w = w_target - self.w_in;
        if delta_w == 0.0 {
            return Ok((self.k.clone(), self.y.clone()));
        }
        let is_int = (delta_w - delta_w.round()).abs() == 0.0;
        let mut kv = Vec::with_capacity(self.k.len());
        let mut yv = Vec::with_capacity(self.y.len());
        for (&ki, &yi) in self.k.iter().zip(self.y.iter()) {
            if delta_w < 0.0 && ki == 0.0 {
                continue;
            }
            if !is_int && ki < 0.0 {
                continue;
            }
            kv.push(ki);
            yv.push(yi * ki.powf(delta_w));
        }
        Ok((kv, yv))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeffPath {
    pub k: Vec<f64>,
    pub real_2phc: Vec<f64>,
    pub mag_feff: Vec<f64>,
    pub phase_feff: Vec<f64>,
    pub red_factor: Vec<f64>,
    pub lam: Vec<f64>,
    pub real_p: Vec<f64>,
    pub r_eff: f64,
    pub degeneracy: f64,
    pub feff_version: String,
    pub absorber: String,
    pub scatterer: String,
    pub source_path: Option<String>,
    pub source_hash: Option<String>,
    pub metadata: serde_json::Value,
}

impl FeffPath {
    /// Unwrapped total phase shift `phi(k) = unwrap(real[2*phc] + phase[feff])`.
    pub fn total_phase(&self) -> Vec<f64> {
        let n = self.real_2phc.len();
        if n == 0 {
            return Vec::new();
        }
        let mut raw: Vec<f64> = self
            .real_2phc
            .iter()
            .zip(self.phase_feff.iter())
            .map(|(a, b)| a + b)
            .collect();
        let pi = std::f64::consts::PI;
        let two_pi = 2.0 * pi;
        let mut offset = 0.0;
        let mut prev = raw[0];
        for v in raw.iter_mut().skip(1) {
            let cur = *v;
            let mut dd = cur - prev;
            if dd > pi {
                dd = ((dd + pi).rem_euclid(two_pi)) - pi;
                offset += dd - (cur - prev);
            } else if dd < -pi {
                dd = ((dd + pi).rem_euclid(two_pi)) - pi;
                if dd == -pi {
                    dd = pi;
                }
                offset += dd - (cur - prev);
            }
            *v = cur + offset;
            prev = cur;
        }
        raw
    }

    /// Effective backscattering amplitude `F_eff(k) = mag[feff] * red_factor`.
    pub fn effective_amplitude(&self) -> Vec<f64> {
        self.mag_feff
            .iter()
            .zip(self.red_factor.iter())
            .map(|(a, b)| a * b)
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WTParams {
    pub wavelet: WaveletKind,
    pub kappa: f64,
    pub sigma: f64,
    pub n_order: f64,
    pub feff_filter_mode: FeffFilterMode,
    pub feff_sigma_dw2: f64,
    pub feff_delta_e0: f64,
    pub w_target: f64,
    pub k_min: Option<f64>,
    pub k_max: Option<f64>,
    pub dk_resample: f64,
    pub interpolation: InterpolationKind,
    pub r_min: f64,
    pub r_max: f64,
    pub n_r: usize,
    pub window: WindowKind,
    pub window_taper: f64,
    pub kaiser_beta: f64,
    pub padding: PaddingKind,
    pub norm_mode: NormMode,
    pub mother_norm: MotherNormMode,
    pub axis_basis: AxisBasis,
    pub grid_mode: GridMode,
    pub coi_threshold: f64,
}

impl Default for WTParams {
    fn default() -> Self {
        Self {
            wavelet: WaveletKind::Morlet,
            kappa: 10.0,
            sigma: 1.0,
            n_order: 50.0,
            feff_filter_mode: FeffFilterMode::PhaseOnly,
            feff_sigma_dw2: 0.0,
            feff_delta_e0: 0.0,
            w_target: 2.0,
            k_min: None,
            k_max: None,
            dk_resample: 0.05,
            interpolation: InterpolationKind::Cubic,
            r_min: 0.5,
            r_max: 6.0,
            n_r: 120,
            window: WindowKind::Hanning,
            window_taper: 1.0,
            kaiser_beta: 4.0,
            padding: PaddingKind::Zero,
            norm_mode: NormMode::L2,
            mother_norm: MotherNormMode::Native,
            axis_basis: AxisBasis::KernelFrequency,
            grid_mode: GridMode::UniformFft,
            coi_threshold: 0.85,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolutionInfo {
    pub r_coord: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub sigma_k: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub sigma_r: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub fwhm_k_left: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub fwhm_k_right: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub fwhm_r_left: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub fwhm_r_right: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub r_center_offset: f64,
    #[serde(serialize_with = "ser_opt_f64")]
    pub uncertainty_product: f64,
    pub is_asymmetric: bool,
    pub axis_unit: String,
    #[serde(serialize_with = "ser_opt_f64")]
    pub r_mode_offset: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeakInfo {
    pub k_peak: f64,
    pub r_peak: f64,
    pub magnitude: f64,
    pub real: f64,
    pub imag: f64,
    #[serde(serialize_with = "ser_opt_f64_option")]
    pub phase: Option<f64>,
    pub coi_support: f64,
    pub on_boundary: bool,
    pub is_tied: bool,
}

#[derive(Debug, Clone)]
pub struct FTResult {
    pub r: Vec<f64>,
    pub complex_ft: Vec<Complex64>,
    pub magnitude: Vec<f64>,
    pub real: Vec<f64>,
    pub imag: Vec<f64>,
    pub r_nyquist: Option<f64>,
    pub delta_r_range: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IWTResult {
    pub k: Vec<f64>,
    pub f_target: Vec<f64>,
    pub f_reconstructed: Vec<f64>,
    pub residual: Vec<f64>,
    #[serde(serialize_with = "ser_opt_f64_option")]
    pub r_sq: Option<f64>,
    #[serde(serialize_with = "ser_opt_f64_option")]
    pub nrmse: Option<f64>,
    pub c_plus: f64,
    pub c_minus: f64,
    pub roi_applied: bool,
    pub warnings: Vec<String>,
}

/// Complete WT result with row-major convention: `w_complex[i * n_k + j] = W(r[i], k[j])`.
#[derive(Debug, Clone)]
pub struct WTResult {
    pub k: Vec<f64>,
    pub r: Vec<f64>,
    pub w_complex: Vec<Complex64>,
    pub coi_support: Vec<f64>,
    pub coi_taper_support: Vec<f64>,
    pub coi_valid: Vec<bool>,
    pub k_proc: Vec<f64>,
    pub chi_weighted: Vec<f64>,
    pub window_values: Vec<f64>,
    pub f_signal: Vec<f64>,
    pub params: WTParams,
    pub ft: Option<FTResult>,
    pub peak: Option<PeakInfo>,
    pub r_nyquist: Option<f64>,
    pub delta_r_range: Option<f64>,
    pub r_axis_unit: String,
    pub r_axis_label: String,
    // Internal uncropped data for rigorous iWT
    pub k_full: Option<Vec<f64>>,
    pub w_full: Option<Vec<Complex64>>,
    pub q_values: Option<Vec<f64>>,
    pub provenance: serde_json::Value,
}

impl WTResult {
    pub fn n_r(&self) -> usize {
        self.r.len()
    }

    pub fn n_k(&self) -> usize {
        self.k.len()
    }

    pub fn magnitude(&self) -> Vec<f64> {
        self.w_complex.iter().map(|c| c.norm()).collect()
    }

    pub fn real(&self) -> Vec<f64> {
        self.w_complex.iter().map(|c| c.re).collect()
    }

    pub fn imag(&self) -> Vec<f64> {
        self.w_complex.iter().map(|c| c.im).collect()
    }

    pub fn phase(&self, mag_rel_threshold: f64) -> Vec<f64> {
        let mag = self.magnitude();
        let max_mag = mag
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0_f64, f64::max);
        if max_mag <= 0.0 {
            return vec![f64::NAN; mag.len()];
        }
        let cutoff = mag_rel_threshold * max_mag;
        self.w_complex
            .iter()
            .zip(mag.iter())
            .map(|(c, &m)| {
                if m > 0.0 && m >= cutoff {
                    c.im.atan2(c.re)
                } else {
                    f64::NAN
                }
            })
            .collect()
    }
}
