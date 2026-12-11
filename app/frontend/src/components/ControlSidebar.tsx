import React, { useRef } from 'react';
import { uploadFeffFile } from '../api';
import type {
  AxisBasis,
  FeffFilterMode,
  FeffInfo,
  GridMode,
  NormMode,
  PaddingKind,
  WaveletKind,
  WindowKind,
  WTParamsState,
} from '../types';

interface ControlSidebarProps {
  params: WTParamsState;
  onChange: (patch: Partial<WTParamsState>, isDragging?: boolean) => void;
  onCommit: () => void;
  kBounds: [number, number];
  feffInfo: FeffInfo | null;
  onFeffLoaded: (info: FeffInfo) => void;
  onError: (msg: string) => void;
  showCoi: boolean;
  onToggleCoi: (v: boolean) => void;
  showNyquist: boolean;
  onToggleNyquist: (v: boolean) => void;
  showContours: boolean;
  onToggleContours: (v: boolean) => void;
  showIwt: boolean;
  onToggleIwt: (v: boolean) => void;
}

export const ControlSidebar: React.FC<ControlSidebarProps> = ({
  params,
  onChange,
  onCommit,
  kBounds,
  feffInfo,
  onFeffLoaded,
  onError,
  showCoi,
  onToggleCoi,
  showNyquist,
  onToggleNyquist,
  showContours,
  onToggleContours,
  showIwt,
  onToggleIwt,
}) => {
  const feffInputRef = useRef<HTMLInputElement>(null);
  const kMinVal = params.k_min ?? kBounds[0];
  const kMaxVal = params.k_max ?? kBounds[1];
  const isFeff = params.wavelet === 'feff_funke2007' || params.wavelet === 'feff_local_filter';

  const handleWaveletChange = (w: WaveletKind) => {
    const nextNorm: NormMode =
      (w === 'feff_funke2007' || w === 'feff_local_filter') && params.norm_mode === 'admissibility'
        ? 'L2'
        : params.norm_mode;
    const nextPadding: PaddingKind =
      w === 'feff_local_filter' && params.padding === 'mirror' ? 'zero' : params.padding;

    if (w === 'feff_funke2007') {
      onChange(
        {
          wavelet: w,
          axis_basis: 'dimensionless_scale',
          norm_mode: nextNorm,
          padding: nextPadding,
          r_min: 0.4,
          r_max: 2.0,
        },
        false
      );
    } else if (w === 'feff_local_filter') {
      const nextRMin = params.wavelet === 'feff_funke2007' ? 0.5 : params.r_min;
      const nextRMax = params.wavelet === 'feff_funke2007' ? 6.0 : params.r_max;
      onChange(
        {
          wavelet: w,
          axis_basis: 'kernel_frequency',
          norm_mode: nextNorm,
          padding: nextPadding,
          r_min: nextRMin,
          r_max: nextRMax,
        },
        false
      );
    } else {
      const nextBasis: AxisBasis = params.axis_basis === 'dimensionless_scale' ? 'kernel_frequency' : params.axis_basis;
      const nextRMin = params.wavelet === 'feff_funke2007' ? 0.5 : params.r_min;
      const nextRMax = params.wavelet === 'feff_funke2007' ? 6.0 : params.r_max;
      onChange(
        {
          wavelet: w,
          axis_basis: nextBasis,
          norm_mode: nextNorm,
          padding: nextPadding,
          r_min: nextRMin,
          r_max: nextRMax,
        },
        false
      );
    }
  };

  const handleFeffUpload = async (file: File) => {
    try {
      const info = await uploadFeffFile(file);
      onFeffLoaded(info);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <aside className="sidebar">
      {/* 1. Mother Wavelet & Normalization */}
      <div className="card">
        <div className="card-header">
          <span className="card-title">1. Mother Wavelet &amp; Norm</span>
          <span className="badge-mini">{params.axis_basis}</span>
        </div>

        <div className="seg-group">
          {(
            [
              ['morlet', 'Morlet'],
              ['cauchy', 'Cauchy'],
              ['feff_local_filter', 'FEFF Local'],
              ['feff_funke2007', 'Funke 2007'],
            ] as [WaveletKind, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              className={`seg-btn ${params.wavelet === id ? 'active' : ''}`}
              onClick={() => handleWaveletChange(id)}
            >
              {label}
            </button>
          ))}
        </div>

        {(params.wavelet === 'morlet' || params.wavelet === 'feff_local_filter') && (
          <>
            <div className="slider-row">
              <div className="slider-label">
                <span>κ (Carrier freq)</span>
                <span className="slider-val">{params.kappa.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={2}
                max={20}
                step={0.5}
                value={params.kappa}
                onChange={(e) => onChange({ kappa: Number(e.target.value) }, true)}
                onPointerUp={onCommit}
                onMouseUp={onCommit}
                onTouchEnd={onCommit}
                onKeyUp={onCommit}
                onBlur={onCommit}
              />
            </div>
            <div className="slider-row">
              <div className="slider-label">
                <span>σ (Gaussian width)</span>
                <span className="slider-val">{params.sigma.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.3}
                max={3.0}
                step={0.05}
                value={params.sigma}
                onChange={(e) => onChange({ sigma: Number(e.target.value) }, true)}
                onPointerUp={onCommit}
                onMouseUp={onCommit}
                onTouchEnd={onCommit}
                onKeyUp={onCommit}
                onBlur={onCommit}
              />
            </div>
          </>
        )}

        {params.wavelet === 'cauchy' && (
          <div className="slider-row">
            <div className="slider-label">
              <span>n (Cauchy order)</span>
              <span className="slider-val">{params.n_order.toFixed(0)}</span>
            </div>
            <input
              type="range"
              min={2}
              max={200}
              step={1}
              value={params.n_order}
              onChange={(e) => onChange({ n_order: Number(e.target.value) }, true)}
              onPointerUp={onCommit}
              onMouseUp={onCommit}
              onTouchEnd={onCommit}
              onKeyUp={onCommit}
              onBlur={onCommit}
            />
          </div>
        )}

        {isFeff && (
          <div style={{ marginBottom: 8 }}>
            <input
              ref={feffInputRef}
              type="file"
              style={{ display: 'none' }}
              accept=".dat,.txt"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleFeffUpload(f);
                e.target.value = '';
              }}
            />
            <button
              className="btn"
              style={{ width: '100%', justifyContent: 'space-between', marginBottom: 6 }}
              onClick={() => feffInputRef.current?.click()}
            >
              <span>{feffInfo ? feffInfo.filename : 'Upload feffNNNN.dat...'}</span>
              <span className="badge-mini">{feffInfo ? `R=${feffInfo.r_eff.toFixed(2)}Å` : 'FEFF'}</span>
            </button>
            {feffInfo && (
              <div style={{ fontSize: 10.5, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginBottom: 6 }}>
                {feffInfo.absorber || '?'}→{feffInfo.scatterer || '?'} · deg={feffInfo.degeneracy} · k=[{feffInfo.k_min.toFixed(1)},{' '}
                {feffInfo.k_max.toFixed(1)}]
              </div>
            )}
            {params.wavelet === 'feff_local_filter' && (
              <div className="two-col" style={{ marginBottom: 6 }}>
                <select
                  value={params.feff_filter_mode}
                  onChange={(e) => onChange({ feff_filter_mode: e.target.value as FeffFilterMode }, false)}
                >
                  <option value="phase_only">phase_only</option>
                  <option value="full_amplitude">full_amplitude</option>
                </select>
                <input
                  type="number"
                  step={0.001}
                  min={0}
                  max={0.05}
                  value={params.feff_sigma_dw2}
                  title="Debye-Waller σ² (Å²)"
                  onChange={(e) => onChange({ feff_sigma_dw2: Number(e.target.value) }, false)}
                />
              </div>
            )}
            <div className="slider-row">
              <div className="slider-label">
                <span>ΔE₀ shift (eV)</span>
                <span className="slider-val">{params.feff_delta_e0.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={-15}
                max={15}
                step={0.5}
                value={params.feff_delta_e0}
                onChange={(e) => onChange({ feff_delta_e0: Number(e.target.value) }, true)}
                onPointerUp={onCommit}
                onMouseUp={onCommit}
                onTouchEnd={onCommit}
                onKeyUp={onCommit}
                onBlur={onCommit}
              />
            </div>
            <div className="feff-note">
              ⚠ FEFF 경로 선택은 사전 가설입니다. 무모델(Morlet) 지도 및 대안 경로와 반드시 교차 확인하세요.
            </div>
          </div>
        )}

        <div className="two-col" style={{ marginTop: 4 }}>
          <div>
            <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 3 }}>Scale Norm</div>
            <div className="seg-group cols-3" style={{ marginBottom: 0 }}>
              {(
                [
                  ['L2', 'L²'],
                  ['L1', 'L¹'],
                  ['admissibility', 'Cψ'],
                ] as [NormMode, string][]
              ).map(([m, lbl]) => {
                const disabled = m === 'admissibility' && isFeff;
                return (
                  <button
                    key={m}
                    className={`seg-btn ${params.norm_mode === m ? 'active' : ''}`}
                    disabled={disabled}
                    title={disabled ? 'Admissibility scaling is unavailable for FEFF wavelets' : undefined}
                    onClick={() => !disabled && onChange({ norm_mode: m }, false)}
                  >
                    {lbl}
                  </button>
                );
              })}
            </div>
          </div>
          <div>
            <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 3 }}>Target k-weight</div>
            <div className="seg-group cols-4" style={{ marginBottom: 0 }}>
              {[0, 1, 2, 3].map((w) => (
                <button
                  key={w}
                  className={`seg-btn ${params.w_target === w ? 'active' : ''}`}
                  onClick={() => onChange({ w_target: w }, false)}
                >
                  {w}
                </button>
              ))}
            </div>
          </div>
        </div>

        {(params.wavelet === 'morlet' || params.wavelet === 'cauchy') && (
          <div style={{ marginTop: 8 }}>
            <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 3 }}>R&apos; Axis Basis</div>
            <select
              value={params.axis_basis}
              onChange={(e) => onChange({ axis_basis: e.target.value as AxisBasis }, false)}
            >
              <option value="kernel_frequency">Kernel frequency (R&apos; = ω_c·q/2)</option>
              <option value="single_tone_ridge">Single-tone ridge corrected</option>
            </select>
          </div>
        )}
      </div>

      {/* 2. k/R Range & Apodization */}
      <div className="card">
        <div className="card-header">
          <span className="card-title">2. k / R Range &amp; Window</span>
        </div>
        <div className="slider-row">
          <div className="slider-label">
            <span>k range (Å⁻¹)</span>
            <span className="slider-val">
              {kMinVal.toFixed(1)} – {kMaxVal.toFixed(1)}
            </span>
          </div>
          <div className="two-col">
            <input
              type="range"
              min={kBounds[0]}
              max={Math.max(kBounds[0] + 0.2, Math.min(kBounds[1] - 0.2, kMaxVal - 0.5))}
              step={0.2}
              value={kMinVal}
              onChange={(e) => onChange({ k_min: Number(e.target.value) }, true)}
              onPointerUp={onCommit}
              onMouseUp={onCommit}
              onTouchEnd={onCommit}
              onKeyUp={onCommit}
              onBlur={onCommit}
            />
            <input
              type="range"
              min={Math.min(kBounds[1] - 0.2, Math.max(kBounds[0] + 0.2, kMinVal + 0.5))}
              max={kBounds[1]}
              step={0.2}
              value={kMaxVal}
              onChange={(e) => onChange({ k_max: Number(e.target.value) }, true)}
              onPointerUp={onCommit}
              onMouseUp={onCommit}
              onTouchEnd={onCommit}
              onKeyUp={onCommit}
              onBlur={onCommit}
            />
          </div>
        </div>

        <div className="slider-row">
          <div className="slider-label">
            <span>{params.wavelet === 'feff_funke2007' ? 's scale range' : "R' range (Å)"}</span>
            <span className="slider-val">
              {params.r_min.toFixed(2)} – {params.r_max.toFixed(2)} ({params.n_r})
            </span>
          </div>
          <div className="two-col">
            <input
              type="number"
              step={0.1}
              min={0.05}
              max={Math.max(0.05, Number((params.r_max - 0.1).toFixed(2)))}
              value={params.r_min}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v)) return;
                const clamped = Math.max(0.05, Math.min(v, params.r_max - 0.05));
                onChange({ r_min: Number(clamped.toFixed(3)) }, false);
              }}
            />
            <input
              type="number"
              step={0.2}
              min={Number((params.r_min + 0.1).toFixed(2))}
              value={params.r_max}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v)) return;
                const clamped = Math.max(params.r_min + 0.05, v);
                onChange({ r_max: Number(clamped.toFixed(3)) }, false);
              }}
            />
          </div>
        </div>

        <div className="slider-row">
          <div className="slider-label">
            <span>Window &amp; Taper (Å⁻¹)</span>
            <span className="slider-val">{params.window_taper.toFixed(1)}</span>
          </div>
          <div className="two-col">
            <select
              value={params.window}
              onChange={(e) => onChange({ window: e.target.value as WindowKind }, false)}
            >
              <option value="hanning">Hanning</option>
              <option value="kaiser_bessel">Kaiser-Bessel</option>
              <option value="tukey">Tukey</option>
              <option value="welch">Welch</option>
              <option value="none">None</option>
            </select>
            <input
              type="range"
              min={0.1}
              max={3.0}
              step={0.1}
              value={params.window_taper}
              onChange={(e) => onChange({ window_taper: Number(e.target.value) }, true)}
              onPointerUp={onCommit}
              onMouseUp={onCommit}
              onTouchEnd={onCommit}
              onKeyUp={onCommit}
              onBlur={onCommit}
            />
          </div>
        </div>

        <div className="two-col">
          <div>
            <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 2 }}>Engine</div>
            <select
              value={params.grid_mode}
              onChange={(e) => onChange({ grid_mode: e.target.value as GridMode }, false)}
            >
              <option value="uniform_fft">Uniform FFT (fast)</option>
              <option value="uniform_direct">Uniform Direct</option>
              <option value="nonuniform_direct">Non-uniform Direct</option>
            </select>
          </div>
          <div>
            <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 2 }}>Padding</div>
            <select
              value={params.padding}
              onChange={(e) => onChange({ padding: e.target.value as PaddingKind }, false)}
            >
              <option value="zero">Zero</option>
              <option value="mirror" disabled={params.wavelet === 'feff_local_filter'}>
                Mirror{params.wavelet === 'feff_local_filter' ? ' (N/A for FEFF Local)' : ''}
              </option>
              <option value="none">None</option>
            </select>
          </div>
        </div>
      </div>

      {/* 3. Overlays & COI */}
      <div className="card">
        <div className="card-header">
          <span className="card-title">3. Overlays &amp; COI Guard</span>
          <span className="badge-mini">η ≥ {params.coi_threshold.toFixed(2)}</span>
        </div>
        <div className="slider-row">
          <div className="slider-label">
            <span>COI Support Threshold (η)</span>
            <span className="slider-val">{params.coi_threshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.5}
            max={0.98}
            step={0.02}
            value={params.coi_threshold}
            onChange={(e) => onChange({ coi_threshold: Number(e.target.value) }, true)}
            onPointerUp={onCommit}
            onMouseUp={onCommit}
            onTouchEnd={onCommit}
            onKeyUp={onCommit}
            onBlur={onCommit}
          />
        </div>
        <label className="check-row">
          <span>Show COI Shading</span>
          <input type="checkbox" checked={showCoi} onChange={(e) => onToggleCoi(e.target.checked)} />
        </label>
        <label className="check-row">
          <span>Show Contours</span>
          <input type="checkbox" checked={showContours} onChange={(e) => onToggleContours(e.target.checked)} />
        </label>
        <label className="check-row">
          <span>Show Nyquist &amp; ΔR_range</span>
          <input type="checkbox" checked={showNyquist} onChange={(e) => onToggleNyquist(e.target.checked)} />
        </label>
        <label className="check-row" style={{ opacity: isFeff ? 0.55 : 1 }}>
          <span>Show iWT Reconstruction{isFeff ? ' (Morlet/Cauchy only)' : ''}</span>
          <input
            type="checkbox"
            disabled={isFeff}
            checked={!isFeff && showIwt}
            onChange={(e) => onToggleIwt(e.target.checked)}
          />
        </label>
      </div>
    </aside>
  );
};
