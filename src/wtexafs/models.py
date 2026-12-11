"""Shared data contracts for the wtexafs library."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
BoolArray = NDArray[np.bool_]

WaveletKind = Literal["morlet", "cauchy", "feff_funke2007", "feff_local_filter"]
NormMode = Literal["L2", "L1", "admissibility"]
MotherNormMode = Literal["native", "unit_l2"]
WindowKind = Literal["hanning", "kaiser_bessel", "tukey", "welch", "none"]
PaddingKind = Literal["zero", "mirror", "hama3x", "none"]
GridMode = Literal["uniform_fft", "uniform_direct", "nonuniform_direct"]
AxisBasis = Literal["kernel_frequency", "single_tone_ridge", "dimensionless_scale"]
FeffFilterMode = Literal["phase_only", "full_amplitude"]


@dataclass(frozen=True)
class AxisQuality:
    """Diagnostics for an input k-grid."""

    n_points: int
    k_min: float
    k_max: float
    dk_median: float
    dk_min: float
    dk_max: float
    max_relative_dk_dev: float
    is_uniform: bool
    has_non_finite: bool
    is_monotonic_increasing: bool
    duplicate_count: int
    large_gap_indices: tuple[int, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass
class Spectrum:
    """Loaded k-space EXAFS spectrum with explicit k-weighting provenance."""

    k: FloatArray
    y: FloatArray  # values as stored in source (weighted by k**w_in)
    w_in: float = 0.0
    name: str = "spectrum"
    source_path: str | None = None
    source_hash: str | None = None
    group_id: str | None = None
    column_name: str | None = None
    e0: float | None = None
    axis_quality: AxisQuality | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def chi_raw(self) -> FloatArray | None:
        """Unweighted chi(k) if recoverable without dividing by zero."""
        k, raw = self.weighted(0.0)
        return raw if len(k) == len(self.k) else None

    def weighted(self, w_target: float) -> tuple[FloatArray, FloatArray]:
        """Return (k_valid, k**w_target * chi(k)) without double k-weighting."""
        delta_w = float(w_target) - float(self.w_in)
        if not np.isfinite(delta_w):
            raise ValueError("Weight exponents must be finite")
        if delta_w == 0.0:
            return self.k.copy(), self.y.copy()
        mask = np.ones(self.k.shape, dtype=bool)
        if delta_w < 0:
            # Preserve the positive-domain convention when undoing a weight.
            mask = self.k > 0
        elif not delta_w.is_integer():
            mask = self.k >= 0
        k = self.k[mask]
        return k, self.y[mask] * np.power(k, delta_w)


@dataclass(frozen=True)
class FeffPath:
    """Parsed FEFF scattering path (feffNNNN.dat)."""

    k: FloatArray
    real_2phc: FloatArray
    mag_feff: FloatArray
    phase_feff: FloatArray
    red_factor: FloatArray
    lam: FloatArray
    real_p: FloatArray
    r_eff: float
    degeneracy: float = 1.0
    feff_version: str = "unknown"
    absorber: str = ""
    scatterer: str = ""
    source_path: str | None = None
    source_hash: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_phase(self) -> FloatArray:
        """Unwrapped total phase shift phi(k) = real[2*phc] + phase[feff]."""
        return np.unwrap(self.real_2phc + self.phase_feff)

    @property
    def effective_amplitude(self) -> FloatArray:
        """Effective backscattering amplitude F_eff(k) = mag[feff] * red_factor."""
        return self.mag_feff * self.red_factor


@dataclass(frozen=True)
class WTParams:
    """Complete, serializable parameters for a WT-EXAFS computation."""

    wavelet: WaveletKind = "morlet"
    # Morlet parameters
    kappa: float = 10.0
    sigma: float = 1.0
    # Cauchy parameter
    n_order: float = 50.0
    # FEFF parameters
    feff_filter_mode: FeffFilterMode = "phase_only"
    feff_sigma_dw2: float = 0.0
    feff_delta_e0: float = 0.0  # eV; k' = sqrt(k^2 - dE0 / 3.81)
    # Weighting & k-range
    w_target: float = 2.0
    k_min: float | None = None
    k_max: float | None = None
    dk_resample: float = 0.05
    interpolation: Literal["cubic", "linear"] = "cubic"
    # R' (or dimensionless s for feff_funke2007) grid
    r_min: float = 0.5
    r_max: float = 6.0
    n_r: int = 120
    # Window & padding
    window: WindowKind = "hanning"
    window_taper: float = 1.0  # Å^-1 (explicitly separate from dk)
    kaiser_beta: float = 4.0
    padding: PaddingKind = "zero"
    # Normalization & engine
    norm_mode: NormMode = "L2"
    mother_norm: MotherNormMode = "native"
    axis_basis: AxisBasis = "kernel_frequency"
    grid_mode: GridMode = "uniform_fft"
    coi_threshold: float = 0.85


@dataclass(frozen=True)
class ResolutionInfo:
    """Kernel resolution metrics at a specific (k, R') or scale coordinate."""

    r_coord: float
    sigma_k: float
    sigma_r: float
    fwhm_k_left: float
    fwhm_k_right: float
    fwhm_r_left: float
    fwhm_r_right: float
    r_center_offset: float = 0.0
    uncertainty_product: float = 0.25
    is_asymmetric: bool = False
    axis_unit: str = "Å"
    # Both offsets are relative to r_coord. Sigma uses the energy centroid,
    # while asymmetric half-height widths are measured from the energy mode.
    r_mode_offset: float = 0.0


@dataclass(frozen=True)
class PeakInfo:
    """Detected ridge / maximum coordinate in the valid (non-COI) WT region."""

    k_peak: float
    r_peak: float
    magnitude: float
    real: float
    imag: float
    phase: float | None
    coi_support: float
    on_boundary: bool = False
    is_tied: bool = False


@dataclass
class FTResult:
    """EXAFS Fourier transform result (consistent preprocessing & k0 phase)."""

    r: FloatArray
    complex_ft: ComplexArray
    magnitude: FloatArray
    real: FloatArray
    imag: FloatArray
    r_nyquist: float | None = None
    delta_r_range: float | None = None


@dataclass
class IWTResult:
    """Inverse Wavelet Transform reconstruction result."""

    k: FloatArray
    f_target: FloatArray  # preprocessed f(k) = v(k) * k^w * chi(k)
    f_reconstructed: FloatArray
    residual: FloatArray
    r_sq: float | None  # sum(d_j |f - f_rec|^2) / sum(d_j |f|^2)
    nrmse: float | None  # sqrt(r_sq)
    c_plus: float
    c_minus: float
    roi_applied: bool = False
    warnings: tuple[str, ...] = ()


@dataclass
class WTResult:
    """Complete Wavelet Transform result with Z[i, j] = W(R'_i, b_j) convention."""

    k: FloatArray  # 1D length N_b (cropped to analysis [k_min, k_max])
    r: FloatArray  # 1D length N_R (strictly > 0; Å or dimensionless s for Funke2007)
    w_complex: ComplexArray  # shape (N_R, N_b), Z[i, j] = W(r[i], k[j])
    coi_support: FloatArray  # shape (N_R, N_b), eta(b, q) in [0, 1]
    coi_taper_support: FloatArray  # shape (N_R, N_b), taper-weighted support
    coi_valid: BoolArray  # shape (N_R, N_b), coi_support >= coi_threshold
    # Preprocessed k-space arrays on analysis grid
    k_proc: FloatArray
    chi_weighted: FloatArray
    window_values: FloatArray
    f_signal: FloatArray  # v(k) * k^w * chi(k)
    # Associated diagnostics
    params: WTParams
    ft: FTResult | None = None
    peak: PeakInfo | None = None
    r_nyquist: float | None = None
    delta_r_range: float | None = None
    r_axis_unit: str = "Å"
    r_axis_label: str = "R' (Å, phase-uncorrected)"
    # Internal uncropped data for rigorous iWT
    _k_full: FloatArray | None = field(default=None, repr=False)
    _w_full: ComplexArray | None = field(default=None, repr=False)
    _q_values: FloatArray | None = field(default=None, repr=False)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def magnitude(self) -> FloatArray:
        return np.abs(self.w_complex)

    @property
    def real(self) -> FloatArray:
        return self.w_complex.real

    @property
    def imag(self) -> FloatArray:
        return self.w_complex.imag

    def phase(self, mag_rel_threshold: float = 1e-3) -> FloatArray:
        """Phase angle (rad) with NaN masking where |W| is below threshold."""
        mag = self.magnitude
        max_mag = float(np.nanmax(mag)) if mag.size else 0.0
        ph = np.angle(self.w_complex)
        if max_mag > 0.0:
            ph = np.where((mag > 0) & (mag >= mag_rel_threshold * max_mag), ph, np.nan)
        else:
            ph = np.full_like(ph, np.nan)
        return ph
