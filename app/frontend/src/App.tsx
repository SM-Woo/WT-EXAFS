import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  clearSaveFolder,
  computeIWT,
  computeWT,
  exportOriginXlsx,
  loadDemoTwoShell,
  queryResolution,
} from './api';
import { ControlSidebar } from './components/ControlSidebar';
import { DataDrawer } from './components/DataDrawer';
import { RightInspector } from './components/RightInspector';
import { ThreePanelPlot } from './components/ThreePanelPlot';
import type {
  ColormapName,
  ComputeWTResponse,
  FeffInfo,
  IWTResponse,
  PinnedMarker,
  ROIBox,
  SpectrumSummary,
  WTComponent,
  WTParamsState,
} from './types';

const DEFAULT_PARAMS: WTParamsState = {
  wavelet: 'morlet',
  kappa: 8.0,
  sigma: 1.0,
  n_order: 50.0,
  feff_filter_mode: 'phase_only',
  feff_sigma_dw2: 0.0,
  feff_delta_e0: 0.0,
  w_target: 2.0,
  k_min: 2.0,
  k_max: 13.0,
  dk_resample: 0.05,
  interpolation: 'cubic',
  r_min: 0.5,
  r_max: 5.5,
  n_r: 120,
  window: 'hanning',
  window_taper: 1.0,
  kaiser_beta: 4.0,
  padding: 'zero',
  norm_mode: 'L2',
  mother_norm: 'native',
  axis_basis: 'kernel_frequency',
  grid_mode: 'uniform_fft',
  coi_threshold: 0.85,
};

const MARKER_PALETTE = ['#38bdf8', '#f59e0b', '#ec4899', '#a78bfa', '#34d399'];

export default function App() {
  const [lightMode, setLightMode] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [spectra, setSpectra] = useState<SpectrumSummary[]>([]);
  const [activeSpectrumId, setActiveSpectrumId] = useState<string | null>(null);
  const [feffInfo, setFeffInfo] = useState<FeffInfo | null>(null);

  const [params, setParams] = useState<WTParamsState>(DEFAULT_PARAMS);
  const [wt, setWt] = useState<ComputeWTResponse | null>(null);
  const [iwt, setIwt] = useState<IWTResponse | null>(null);
  const [computing, setComputing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [component, setComponent] = useState<WTComponent>('magnitude');
  const [cmap, setCmap] = useState<ColormapName>('viridis');
  const [showCoi, setShowCoi] = useState(true);
  const [showContours, setShowContours] = useState(true);
  const [showNyquist, setShowNyquist] = useState(true);
  const [showIwt, setShowIwt] = useState(true);
  const [useFwhm, setUseFwhm] = useState(false);
  const [markers, setMarkers] = useState<PinnedMarker[]>([]);
  const [roiMode, setRoiMode] = useState(false);
  const [roiBox, setRoiBox] = useState<ROIBox | null>(null);
  const [hoverText, setHoverText] = useState('Hover 2D WT map to inspect (k, R\', |W|, η_COI)');
  const [saveDir, setSaveDir] = useState<string>('');
  const [normalizeExport, setNormalizeExport] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const handleSaveDirChange = (dir: string) => {
    setSaveDir(dir);
    if (!dir.trim()) clearSaveFolder();
  };

  const showNotice = (msg: string) => {
    setSavedNotice(msg);
    window.setTimeout(() => setSavedNotice((cur) => (cur === msg ? null : cur)), 5000);
  };

  const seqRef = useRef(0);
  const iwtSeqRef = useRef(0);
  const initLoadedRef = useRef(false);
  const inFlightRef = useRef(false);
  const pendingRef = useRef<{ sid: string; p: WTParamsState; fid: string | null; preview: boolean } | null>(null);
  const draggingRef = useRef(false);
  const paramsRef = useRef(params);
  paramsRef.current = params;
  const activeSpecRef = useRef(activeSpectrumId);
  activeSpecRef.current = activeSpectrumId;
  const feffIdRef = useRef<string | null>(feffInfo?.feff_id ?? null);
  feffIdRef.current = feffInfo?.feff_id ?? null;
  const markersRef = useRef<PinnedMarker[]>([]);
  markersRef.current = markers;
  const showIwtRef = useRef(showIwt);
  showIwtRef.current = showIwt;
  const roiBoxRef = useRef(roiBox);
  roiBoxRef.current = roiBox;

  const activeSpectrum = spectra.find((s) => s.spectrum_id === activeSpectrumId) ?? null;
  const hasFiniteBounds =
    activeSpectrum !== null &&
    typeof activeSpectrum.k_min === 'number' &&
    typeof activeSpectrum.k_max === 'number' &&
    Number.isFinite(activeSpectrum.k_min) &&
    Number.isFinite(activeSpectrum.k_max) &&
    activeSpectrum.k_max > activeSpectrum.k_min;
  const kBounds: [number, number] = hasFiniteBounds
    ? [Number(activeSpectrum!.k_min!.toFixed(2)), Number(activeSpectrum!.k_max!.toFixed(2))]
    : [0.5, 15.0];

  useEffect(() => {
    document.body.classList.toggle('light-mode', lightMode);
  }, [lightMode]);

  // Auto-load demo 2-shell spectrum on startup (guarded against React StrictMode double-invoke)
  useEffect(() => {
    if (initLoadedRef.current) return;
    initLoadedRef.current = true;
    void (async () => {
      try {
        const demo = await loadDemoTwoShell();
        setSpectra([demo]);
        setActiveSpectrumId(demo.spectrum_id);
        const kMin = typeof demo.k_min === 'number' && Number.isFinite(demo.k_min) ? demo.k_min : 0.5;
        const kMax = typeof demo.k_max === 'number' && Number.isFinite(demo.k_max) ? demo.k_max : 15.0;
        setParams((p) => ({
          ...p,
          k_min: Math.max(kMin, 2.0),
          k_max: Math.min(kMax, 13.0),
        }));
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    })();
  }, []);

  const runComputeNow = useCallback(
    async (sid: string, p: WTParamsState, fid: string | null, preview: boolean) => {
      if ((p.wavelet === 'feff_funke2007' || p.wavelet === 'feff_local_filter') && !fid) {
        setError('FEFF mode requires uploading a feffNNNN.dat file first.');
        return;
      }
      if (inFlightRef.current) {
        pendingRef.current = { sid, p, fid, preview };
        return;
      }
      inFlightRef.current = true;
      const seq = ++seqRef.current;
      setComputing(true);
      setError(null);
      try {
        const curMarkers = markersRef.current;
        const res = await computeWT(sid, p, {
          feff_id: fid,
          resolution_r_points: curMarkers.map((m) => m.r),
          preview,
          request_seq: seq,
        });
        setWt(res);

        if (curMarkers.length > 0 && res.resolutions.length > 0) {
          const userRes = res.resolutions.filter((r) => r.source === 'user');
          const resById = new Map(curMarkers.map((m, i) => [m.id, userRes[i]]));
          setMarkers((prev) =>
            prev.map((m) => {
              const updated = resById.get(m.id);
              return updated ? { ...m, resolution: updated } : m;
            })
          );
        }

        if (!preview && res.compute_id && showIwtRef.current && (p.wavelet === 'morlet' || p.wavelet === 'cauchy')) {
          const iwtSeq = ++iwtSeqRef.current;
          try {
            const iwtRes = await computeIWT(res.compute_id, res.params_hash, roiBoxRef.current);
            if (iwtSeq === iwtSeqRef.current) setIwt(iwtRes);
          } catch {
            if (iwtSeq === iwtSeqRef.current) setIwt(null);
          }
        } else if (!showIwtRef.current || p.wavelet.startsWith('feff')) {
          setIwt(null);
        }
      } catch (e) {
        if ((e as Error).name !== 'AbortError') {
          setError(e instanceof Error ? e.message : String(e));
        }
      } finally {
        inFlightRef.current = false;
        const next = pendingRef.current;
        if (next) {
          pendingRef.current = null;
          void runComputeNow(next.sid, next.p, next.fid, next.preview);
        } else {
          setComputing(false);
        }
      }
    },
    []
  );

  // Dispatch compute via in-flight coalescing (no dropped/stalled frames during slider drag)
  useEffect(() => {
    if (!activeSpectrumId) return;
    void runComputeNow(activeSpectrumId, params, feffInfo?.feff_id ?? null, draggingRef.current);
  }, [activeSpectrumId, params, feffInfo, runComputeNow]);

  // Safety net: ensure slider drags released outside an input always commit full-precision compute
  useEffect(() => {
    const commitIfDragging = () => {
      if (!draggingRef.current || !activeSpecRef.current) return;
      draggingRef.current = false;
      void runComputeNow(activeSpecRef.current, paramsRef.current, feffIdRef.current, false);
    };
    window.addEventListener('pointerup', commitIfDragging);
    window.addEventListener('mouseup', commitIfDragging);
    return () => {
      window.removeEventListener('pointerup', commitIfDragging);
      window.removeEventListener('mouseup', commitIfDragging);
    };
  }, [runComputeNow]);

  // Re-run or clear iWT when ROI or showIwt changes on an existing full-precision compute_id
  useEffect(() => {
    if (!showIwt || (params.wavelet !== 'morlet' && params.wavelet !== 'cauchy')) {
      iwtSeqRef.current++;
      setIwt(null);
      return;
    }
    if (!wt?.compute_id || wt.is_preview) return;
    const iwtSeq = ++iwtSeqRef.current;
    const cid = wt.compute_id;
    const phash = wt.params_hash;
    void (async () => {
      try {
        const res = await computeIWT(cid, phash, roiBox);
        if (iwtSeq === iwtSeqRef.current) setIwt(res);
      } catch (e) {
        if (iwtSeq === iwtSeqRef.current) setError(e instanceof Error ? e.message : String(e));
      }
    })();
  }, [roiBox, showIwt, params.wavelet]);

  const handleParamChange = (patch: Partial<WTParamsState>, isDragging = false) => {
    draggingRef.current = isDragging;
    if (patch.wavelet && (patch.wavelet === 'feff_funke2007') !== (params.wavelet === 'feff_funke2007')) {
      // Switching between dimensionless s-axis and Å R'-axis invalidates existing pins & ROI
      setMarkers([]);
      setRoiBox(null);
    }
    setParams((prev) => ({ ...prev, ...patch }));
  };

  const handleCommit = () => {
    if (!draggingRef.current || !activeSpectrumId) return;
    draggingRef.current = false;
    void runComputeNow(activeSpectrumId, paramsRef.current, feffIdRef.current, false);
  };

  const handleAddMarker = async (k: number, r: number) => {
    const id = `pin_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const color = MARKER_PALETTE[markers.length % MARKER_PALETTE.length];
    const newMarker: PinnedMarker = { id, k, r, label: `Pin #${markers.length + 1}`, color };
    const snapWavelet = params.wavelet;
    const snapSeq = seqRef.current;
    setMarkers((prev) => [...prev, newMarker]);
    try {
      const res = await queryResolution(r, params, feffInfo?.feff_id ?? null, k);
      if (paramsRef.current.wavelet === snapWavelet && seqRef.current === snapSeq) {
        setMarkers((prev) => prev.map((m) => (m.id === id ? { ...m, resolution: res } : m)));
      }
    } catch {
      /* ignore */
    }
  };

  const handleQuickExport = async () => {
    if (!wt?.compute_id || wt.is_preview) return;
    const iwtSupported = params.wavelet === 'morlet' || params.wavelet === 'cauchy';
    try {
      const savedPath = await exportOriginXlsx({
        compute_id: wt.compute_id,
        params_hash: wt.params_hash,
        iwt: showIwt && iwtSupported,
        mask_coi: false,
        resolution_r_points: markers.map((m) => m.r),
        normalize: normalizeExport,
        save_dir: saveDir.trim() || null,
      });
      if (savedPath) showNotice(`Saved: ${savedPath}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const nonUniform = Boolean(activeSpectrum?.axis_quality && !activeSpectrum.axis_quality.is_uniform);

  return (
    <>
      {/* TOP HEADER */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-logo">WT</div>
          <div className="brand-title">WT-EXAFS Studio</div>
        </div>

        {/* Opus-style Data Integrity Bar */}
        <div className="status-pills">
          <button className="pill clickable" onClick={() => setDrawerOpen(true)} title="Open Data & Larix Manager">
            📂 <b>{activeSpectrum ? activeSpectrum.name : 'Load Data...'}</b> ▾
          </button>
          {activeSpectrum && (
            <span className="pill ok">
              w_in={activeSpectrum.w_in} → w={params.w_target}
            </span>
          )}
          {nonUniform && (
            <span className="pill warn">
              ⚠ Non-uniform Δk ({activeSpectrum?.axis_quality?.dk_min.toFixed(3)}–
              {activeSpectrum?.axis_quality?.dk_max.toFixed(3)})
            </span>
          )}
          {wt && (
            <span className={`pill ${wt.is_preview ? 'preview' : 'ok'}`}>
              {wt.is_preview ? 'PREVIEW' : `LOCKED · #${wt.params_hash.slice(0, 6)}`}
            </span>
          )}
        </div>

        <div className="topbar-actions">
          <button className="btn" onClick={() => setLightMode((v) => !v)}>
            {lightMode ? '🌙 Dark' : '☀ Light'}
          </button>
          <button
            className="btn primary"
            disabled={!wt?.compute_id || wt.is_preview}
            onClick={() => void handleQuickExport()}
            title="Export OriginPro Multi-Sheet .xlsx"
          >
            ⬇ Export
          </button>
        </div>
      </header>

      {error && (
        <div style={{ padding: '6px 14px 0' }}>
          <div className="err-banner">{error}</div>
        </div>
      )}
      {savedNotice && (
        <div style={{ padding: '6px 14px 0' }}>
          <div
            style={{
              background: 'rgba(16,185,129,0.16)',
              border: '1px solid rgba(16,185,129,0.5)',
              color: '#34d399',
              padding: '6px 10px',
              borderRadius: 6,
              fontSize: 11.5,
              fontFamily: 'var(--font-mono)',
            }}
          >
            ✓ {savedNotice}
          </div>
        </div>
      )}

      {/* MAIN 3-COLUMN WORKSPACE */}
      <div className="workspace">
        <ControlSidebar
          params={params}
          onChange={handleParamChange}
          onCommit={handleCommit}
          kBounds={kBounds}
          feffInfo={feffInfo}
          onFeffLoaded={(info) => setFeffInfo(info)}
          onError={(m) => setError(m)}
          showCoi={showCoi}
          onToggleCoi={setShowCoi}
          showNyquist={showNyquist}
          onToggleNyquist={setShowNyquist}
          showContours={showContours}
          onToggleContours={setShowContours}
          showIwt={showIwt}
          onToggleIwt={setShowIwt}
        />

        <ThreePanelPlot
          wt={wt}
          iwt={iwt}
          component={component}
          onComponentChange={setComponent}
          cmap={cmap}
          onCmapChange={setCmap}
          showCoi={showCoi}
          showContours={showContours}
          showNyquist={showNyquist}
          showIwt={showIwt}
          useFwhm={useFwhm}
          onToggleFwhm={setUseFwhm}
          markers={markers}
          onAddMarker={(k, r) => void handleAddMarker(k, r)}
          onClearMarkers={() => setMarkers([])}
          roiMode={roiMode}
          onToggleRoiMode={setRoiMode}
          roiBox={roiBox}
          onRoiChange={setRoiBox}
          onHoverChange={setHoverText}
          lightMode={lightMode}
        />

        <RightInspector
          wt={wt}
          params={params}
          spectra={spectra}
          feffId={feffInfo?.feff_id ?? null}
          component={component}
          cmap={cmap}
          showCoi={showCoi}
          showContours={showContours}
          showNyquist={showNyquist}
          showIwt={showIwt}
          useFwhm={useFwhm}
          markers={markers}
          onRemoveMarker={(id) => setMarkers((prev) => prev.filter((m) => m.id !== id))}
          saveDir={saveDir}
          onSaveDirChange={handleSaveDirChange}
          normalizeExport={normalizeExport}
          onToggleNormalizeExport={setNormalizeExport}
          onSavedNotice={showNotice}
          onError={(m) => setError(m)}
        />
      </div>

      {/* BOTTOM TELEMETRY BAR */}
      <footer className="statusbar">
        <div>
          <span className={`dot ${computing ? 'busy' : ''}`} />
          WASM Engine: <b>{params.grid_mode}</b> · {wt ? `${wt.elapsed_ms.toFixed(1)} ms` : '—'}
        </div>
        <div>{hoverText}</div>
      </footer>

      {/* OPUS-STYLE DATA & LARIX DRAWER */}
      <DataDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        spectra={spectra}
        activeSpectrumId={activeSpectrumId}
        onSelectSpectrum={(id) => {
          setActiveSpectrumId(id);
          setMarkers([]);
          setRoiBox(null);
          const s = spectra.find((x) => x.spectrum_id === id);
          if (
            s &&
            typeof s.k_min === 'number' &&
            typeof s.k_max === 'number' &&
            Number.isFinite(s.k_min) &&
            Number.isFinite(s.k_max)
          ) {
            setParams((p) => ({ ...p, k_min: s.k_min, k_max: s.k_max }));
          }
        }}
        onSpectraAdded={(added, selectFirst) => {
          setSpectra((prev) => [...prev, ...added]);
          if (selectFirst && added.length > 0) {
            const first = added[0];
            setActiveSpectrumId(first.spectrum_id);
            setMarkers([]);
            setRoiBox(null);
            if (
              typeof first.k_min === 'number' &&
              typeof first.k_max === 'number' &&
              Number.isFinite(first.k_min) &&
              Number.isFinite(first.k_max)
            ) {
              setParams((p) => ({
                ...p,
                k_min: Number(first.k_min!.toFixed(2)),
                k_max: Number(first.k_max!.toFixed(2)),
              }));
            }
          }
        }}
      />
    </>
  );
}
