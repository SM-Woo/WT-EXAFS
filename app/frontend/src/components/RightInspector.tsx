import React, { useState } from 'react';
import {
  exportBatchZip,
  exportFigure,
  exportNpz,
  exportOriginCsv,
  exportOriginXlsx,
  pickSaveFolder,
} from '../api';
import type {
  ColormapName,
  ComputeWTResponse,
  PinnedMarker,
  SpectrumSummary,
  WTComponent,
  WTParamsState,
} from '../types';

interface RightInspectorProps {
  wt: ComputeWTResponse | null;
  params: WTParamsState;
  spectra: SpectrumSummary[];
  feffId: string | null;
  component: WTComponent;
  cmap: ColormapName;
  showCoi: boolean;
  showContours: boolean;
  showNyquist: boolean;
  showIwt: boolean;
  useFwhm: boolean;
  markers: PinnedMarker[];
  onRemoveMarker: (id: string) => void;
  saveDir: string;
  onSaveDirChange: (dir: string) => void;
  normalizeExport: boolean;
  onToggleNormalizeExport: (v: boolean) => void;
  onSavedNotice: (msg: string) => void;
  onError: (msg: string) => void;
}

export const RightInspector: React.FC<RightInspectorProps> = ({
  wt,
  params,
  spectra,
  feffId,
  component,
  cmap,
  showCoi,
  showContours,
  showNyquist,
  showIwt,
  useFwhm,
  markers,
  onRemoveMarker,
  saveDir,
  onSaveDirChange,
  normalizeExport,
  onToggleNormalizeExport,
  onSavedNotice,
  onError,
}) => {
  const [maskCoiExport, setMaskCoiExport] = useState(false);
  const [busyExport, setBusyExport] = useState(false);

  const canExport = Boolean(wt && wt.compute_id && !wt.is_preview);
  const iwtSupported = params.wavelet === 'morlet' || params.wavelet === 'cauchy';
  const includeIwt = showIwt && iwtSupported;
  const peakRes = wt?.resolutions?.find((r) => r.source === 'peak' && !r.error);
  const resPoints = markers.map((m) => m.r);
  const cleanDir = saveDir.trim() || null;
  const fmtNum = (v: number | null | undefined, digits: number) =>
    typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : null;

  const runExport = async (fn: () => Promise<string | null>) => {
    setBusyExport(true);
    try {
      const savedPath = await fn();
      if (savedPath) onSavedNotice(`Saved: ${savedPath}`);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyExport(false);
    }
  };

  const handleBrowse = async () => {
    try {
      const picked = await pickSaveFolder();
      if (picked) onSaveDirChange(picked);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <aside className="inspector">
      {/* 1. Ridge Peak (COI-Valid) */}
      <div className="card">
        <div className="card-header">
          <span className="card-title">Ridge Peak (COI-Valid)</span>
          <span className="badge-mini" style={{ color: wt?.peak ? '#34d399' : 'var(--warn)' }}>
            {wt?.peak ? (wt.peak.on_boundary ? 'BOUNDARY' : 'VALID') : 'NONE'}
          </span>
        </div>
        <div className="stat-grid">
          <div className="stat-box">
            <div className="k">k_peak</div>
            <div className="v">{wt?.peak ? `${wt.peak.k_peak.toFixed(2)} Å⁻¹` : '—'}</div>
          </div>
          <div className="stat-box">
            <div className="k">{wt?.r_axis_unit === 'Å' ? "R'_peak" : 's_peak'}</div>
            <div className="v">{wt?.peak ? `${wt.peak.r_peak.toFixed(3)} ${wt.r_axis_unit}` : '—'}</div>
          </div>
          <div className="stat-box">
            <div className="k">σ_k(R&apos;)</div>
            <div className="v">{fmtNum(peakRes?.sigma_k, 2) ? `${fmtNum(peakRes?.sigma_k, 2)} Å⁻¹` : '—'}</div>
          </div>
          <div className="stat-box">
            <div className="k">σ_R(R&apos;)</div>
            <div className="v">
              {fmtNum(peakRes?.sigma_r, 3) ? `${fmtNum(peakRes?.sigma_r, 3)} ${peakRes?.axis_unit ?? ''}` : '—'}
            </div>
          </div>
        </div>
      </div>

      {/* 2. Pinned Resolution Boxes */}
      <div className="card">
        <div className="card-header">
          <span className="card-title">Pinned Resolution Boxes</span>
          <span className="badge-mini">{useFwhm ? 'FWHM/2' : '1σ Energy'}</span>
        </div>
        {markers.length === 0 ? (
          <div style={{ fontSize: 11, color: 'var(--text-dim)' }}>Click anywhere on the 2D WT map to pin σ_k / σ_R.</div>
        ) : (
          markers.map((m) => (
            <div key={m.id} className="marker-item" style={{ borderLeftColor: m.color }}>
              <div>
                <b>{m.label}</b>
                <br />
                k={m.k.toFixed(2)}, R={m.r.toFixed(2)}
              </div>
              <div style={{ textAlign: 'right' }}>
                {m.resolution && !m.resolution.error ? (
                  <>
                    σk={fmtNum(m.resolution.sigma_k, 2) ?? '—'}
                    <br />
                    σR={fmtNum(m.resolution.sigma_r, 3) ?? '—'}
                  </>
                ) : (
                  '...'
                )}
              </div>
              <button
                style={{
                  background: 'none',
                  border: 'none',
                  color: 'var(--text-muted)',
                  cursor: 'pointer',
                  fontSize: 12,
                }}
                onClick={() => onRemoveMarker(m.id)}
                title="Remove pin"
              >
                ✕
              </button>
            </div>
          ))
        )}
      </div>

      {/* 3. OriginPro Export (Main) */}
      <div className="card">
        <div className="card-header">
          <span className="card-title">OriginPro Export (Main)</span>
          <span className="badge-mini">Z[R&apos;, k]</span>
        </div>
        <div style={{ marginBottom: 7 }}>
          <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 3 }}>
            Save folder (blank = browser Downloads)
          </div>
          <div style={{ display: 'flex', gap: 4 }}>
            <input
              type="text"
              readOnly
              placeholder="Browser Downloads"
              value={saveDir}
              title="Click Browse to pick a local folder (Chrome/Edge), or leave blank for Browser Downloads"
              style={{ flex: 1, minWidth: 0, fontSize: 11 }}
            />
            <button className="btn" style={{ padding: '4px 8px', fontSize: 11 }} onClick={() => void handleBrowse()}>
              Browse
            </button>
            {saveDir && (
              <button
                className="btn"
                style={{ padding: '4px 6px', fontSize: 11 }}
                onClick={() => onSaveDirChange('')}
                title="Reset to browser Downloads"
              >
                ✕
              </button>
            )}
          </div>
        </div>
        <label className="check-row" style={{ marginBottom: 2 }}>
          <span>Mask COI cells as blank</span>
          <input type="checkbox" checked={maskCoiExport} onChange={(e) => setMaskCoiExport(e.target.checked)} />
        </label>
        <label className="check-row" style={{ marginBottom: 6 }}>
          <span>Normalize to [0, 1]</span>
          <input
            type="checkbox"
            checked={normalizeExport}
            onChange={(e) => onToggleNormalizeExport(e.target.checked)}
          />
        </label>
        <div className="export-btn-stack">
          <button
            className="btn primary"
            disabled={!canExport || busyExport}
            onClick={() =>
              wt?.compute_id &&
              void runExport(() =>
                exportOriginXlsx({
                  compute_id: wt.compute_id!,
                  params_hash: wt.params_hash,
                  iwt: includeIwt,
                  mask_coi: maskCoiExport,
                  resolution_r_points: resPoints,
                  normalize: normalizeExport,
                  save_dir: cleanDir,
                })
              )
            }
          >
            <span>Multi-Sheet .xlsx</span>
            <span>★</span>
          </button>
          <button
            className="btn"
            disabled={!canExport || busyExport}
            onClick={() =>
              wt?.compute_id &&
              void runExport(() =>
                exportOriginCsv('matrix', {
                  compute_id: wt.compute_id!,
                  params_hash: wt.params_hash,
                  component,
                  mask_coi: maskCoiExport,
                  normalize: normalizeExport,
                  save_dir: cleanDir,
                })
              )
            }
          >
            <span>Matrix CSV (17-digit + meta)</span>
            <span>.zip</span>
          </button>
          <button
            className="btn"
            disabled={!canExport || busyExport}
            onClick={() =>
              wt?.compute_id &&
              void runExport(() =>
                exportOriginCsv('xyz', {
                  compute_id: wt.compute_id!,
                  params_hash: wt.params_hash,
                  component,
                  mask_coi: maskCoiExport,
                  normalize: normalizeExport,
                  save_dir: cleanDir,
                })
              )
            }
          >
            <span>XYZ Long-Format</span>
            <span>.zip</span>
          </button>
          <button
            className="btn"
            disabled={!canExport || busyExport}
            onClick={() =>
              wt?.compute_id &&
              void runExport(() => exportNpz(wt.compute_id!, wt.params_hash, cleanDir))
            }
          >
            <span>Lossless Complex</span>
            <span>.npz</span>
          </button>
          <button
            className="btn"
            disabled={spectra.length === 0 || busyExport}
            onClick={() =>
              void runExport(() =>
                exportBatchZip(
                  spectra.map((s) => s.spectrum_id),
                  params,
                  feffId,
                  maskCoiExport,
                  cleanDir,
                  normalizeExport
                )
              )
            }
          >
            <span>Batch Export ({spectra.length} spectra)</span>
            <span>.zip</span>
          </button>
        </div>
      </div>

      {/* 4. Publication 3-Panel Figure */}
      <div className="card">
        <div className="card-header">
          <span className="card-title">Publication Figure (3-Panel)</span>
        </div>
        <div className="two-col">
          <button
            className="btn"
            disabled={!canExport || busyExport}
            onClick={() =>
              wt?.compute_id &&
              void runExport(() =>
                exportFigure({
                  compute_id: wt.compute_id!,
                  params_hash: wt.params_hash,
                  format: 'png',
                  dpi: 600,
                  component,
                  iwt: includeIwt,
                  mask_coi: maskCoiExport,
                  show_coi: showCoi,
                  show_contours: showContours,
                  show_nyquist: showNyquist,
                  use_fwhm: useFwhm,
                  cmap,
                  resolution_r_points: resPoints,
                  save_dir: cleanDir,
                })
              )
            }
          >
            PNG 600dpi
          </button>
          <button
            className="btn"
            disabled={!canExport || busyExport}
            onClick={() =>
              wt?.compute_id &&
              void runExport(() =>
                exportFigure({
                  compute_id: wt.compute_id!,
                  params_hash: wt.params_hash,
                  format: 'pdf',
                  dpi: 300,
                  component,
                  iwt: includeIwt,
                  mask_coi: maskCoiExport,
                  show_coi: showCoi,
                  show_contours: showContours,
                  show_nyquist: showNyquist,
                  use_fwhm: useFwhm,
                  cmap,
                  resolution_r_points: resPoints,
                  save_dir: cleanDir,
                })
              )
            }
          >
            Vector PDF
          </button>
        </div>
      </div>
    </aside>
  );
};
