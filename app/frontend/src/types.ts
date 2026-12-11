export type WaveletKind = 'morlet' | 'cauchy' | 'feff_funke2007' | 'feff_local_filter';
export type NormMode = 'L2' | 'L1' | 'admissibility';
export type MotherNormMode = 'native' | 'unit_l2';
export type WindowKind = 'hanning' | 'kaiser_bessel' | 'tukey' | 'welch' | 'none';
export type PaddingKind = 'zero' | 'mirror' | 'hama3x' | 'none';
export type GridMode = 'uniform_fft' | 'uniform_direct' | 'nonuniform_direct';
export type AxisBasis = 'kernel_frequency' | 'single_tone_ridge' | 'dimensionless_scale';
export type FeffFilterMode = 'phase_only' | 'full_amplitude';
export type WTComponent = 'magnitude' | 'real' | 'imag' | 'phase';
export type ColormapName = 'viridis' | 'inferno' | 'plasma' | 'RdBu' | 'rainbow';

export interface AxisQuality {
  n_points: number;
  k_min: number;
  k_max: number;
  dk_median: number;
  dk_min: number;
  dk_max: number;
  max_relative_dk_dev: number;
  is_uniform: boolean;
  has_non_finite: boolean;
  is_monotonic_increasing: boolean;
  duplicate_count: number;
  large_gap_indices: number[];
  warnings: string[];
}

export interface SpectrumSummary {
  spectrum_id: string;
  name: string;
  n_points: number;
  k_min: number | null;
  k_max: number | null;
  w_in: number;
  w_in_source?: string | null;
  extension_w_hint?: number | null;
  header_w_hint?: number | null;
  group_id?: string | null;
  column_name?: string | null;
  source_path?: string | null;
  source_hash?: string | null;
  format?: string | null;
  axis_quality?: AxisQuality | null;
  warnings: string[];
}

export interface ProjectGroupInfo {
  group_id: string;
  label?: string;
  name?: string;
  has_k_chi?: boolean;
  has_chi?: boolean;
  arrays?: string[];
  n_points?: number | null;
  note?: string;
}

export interface FeffInfo {
  feff_id: string;
  filename: string;
  r_eff: number;
  absorber: string;
  scatterer: string;
  degeneracy: number;
  feff_version: string;
  k_min: number;
  k_max: number;
  n_points: number;
  source_hash?: string | null;
}

export interface WTParamsState {
  wavelet: WaveletKind;
  kappa: number;
  sigma: number;
  n_order: number;
  feff_filter_mode: FeffFilterMode;
  feff_sigma_dw2: number;
  feff_delta_e0: number;
  w_target: number;
  k_min: number | null;
  k_max: number | null;
  dk_resample: number;
  interpolation: 'cubic' | 'linear';
  r_min: number;
  r_max: number;
  n_r: number;
  window: WindowKind;
  window_taper: number;
  kaiser_beta: number;
  padding: PaddingKind;
  norm_mode: NormMode;
  mother_norm: MotherNormMode;
  axis_basis: AxisBasis;
  grid_mode: GridMode;
  coi_threshold: number;
}

export interface ResolutionInfo {
  source?: string;
  r_coord: number;
  sigma_k: number | null;
  sigma_r: number | null;
  fwhm_k_left: number | null;
  fwhm_k_right: number | null;
  fwhm_r_left: number | null;
  fwhm_r_right: number | null;
  r_center_offset: number | null;
  r_mode_offset?: number | null;
  uncertainty_product: number | null;
  is_asymmetric: boolean;
  axis_unit: string;
  error?: string;
}

export interface PeakInfo {
  k_peak: number;
  r_peak: number;
  magnitude: number;
  real: number;
  imag: number;
  phase: number | null;
  coi_support: number;
  on_boundary: boolean;
  is_tied: boolean;
}

export interface FTData {
  r: number[];
  magnitude: number[];
  real: number[];
  imag: number[];
}

export interface ComputeWTResponse {
  compute_id: string | null;
  params_hash: string;
  request_seq: number;
  is_preview: boolean;
  elapsed_ms: number;
  n_r: number;
  n_k: number;
  k: number[];
  r: number[];
  magnitude: Float32Array;
  real: Float32Array;
  imag: Float32Array;
  phase: Float32Array;
  coi_support: Float32Array;
  coi_valid: Uint8Array;
  k_proc: number[];
  chi_weighted: number[];
  window_values: number[];
  f_signal: number[];
  ft: FTData | null;
  peak: PeakInfo | null;
  r_nyquist: number | null;
  delta_r_range: number | null;
  r_axis_unit: string;
  r_axis_label: string;
  resolutions: ResolutionInfo[];
  provenance: Record<string, unknown>;
}

export interface IWTResponse {
  compute_id: string;
  params_hash: string;
  k: number[];
  f_target: number[];
  f_reconstructed: number[];
  residual: number[];
  r_sq: number | null;
  nrmse: number | null;
  c_plus: number;
  c_minus: number;
  roi_applied: boolean;
  warnings: string[];
}

export interface PinnedMarker {
  id: string;
  k: number;
  r: number;
  label: string;
  color: string;
  resolution?: ResolutionInfo;
}

export interface ROIBox {
  shape: 'rect' | 'ellipse';
  k_min: number;
  k_max: number;
  r_min: number;
  r_max: number;
  taper_width: number;
}
