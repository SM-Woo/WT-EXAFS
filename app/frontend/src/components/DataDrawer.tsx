import React, { useRef, useState } from 'react';
import {
  loadDemoHama,
  loadDemoTwoShell,
  loadProjectGroups,
  previewAscii,
  uploadDataFile,
  type AsciiPreviewResponse,
} from '../api';
import type { ProjectGroupInfo, SpectrumSummary } from '../types';

interface DataDrawerProps {
  open: boolean;
  onClose: () => void;
  spectra: SpectrumSummary[];
  activeSpectrumId: string | null;
  onSelectSpectrum: (id: string) => void;
  onSpectraAdded: (added: SpectrumSummary[], selectFirst?: boolean) => void;
}

export const DataDrawer: React.FC<DataDrawerProps> = ({
  open,
  onClose,
  spectra,
  activeSpectrumId,
  onSelectSpectrum,
  onSpectraAdded,
}) => {
  const fileRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // ASCII staging state
  const [stagedFile, setStagedFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<AsciiPreviewResponse | null>(null);
  const [kCol, setKCol] = useState<number>(0);
  const [yCols, setYCols] = useState<string>('1');
  const [skipRows, setSkipRows] = useState<string>('');
  const [wInOverride, setWInOverride] = useState<string>('');

  // Project (.larix / .prj) staging state
  const [projectFileId, setProjectFileId] = useState<string | null>(null);
  const [projectName, setProjectName] = useState<string>('');
  const [projectGroups, setProjectGroups] = useState<ProjectGroupInfo[]>([]);
  const [selectedGroups, setSelectedGroups] = useState<Set<string>>(new Set());

  if (!open) return null;

  const handleFileChosen = async (file: File) => {
    setError(null);
    setBusy(true);
    setStagedFile(null);
    setPreview(null);
    setProjectFileId(null);
    setProjectGroups([]);
    try {
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.larix') || lower.endsWith('.prj')) {
        const res = await uploadDataFile(file);
        setProjectFileId(res.file_id ?? null);
        setProjectName(res.filename);
        const groups = res.groups ?? [];
        setProjectGroups(groups);
        const validIds = groups
          .filter((g) => g.has_k_chi !== false && g.has_chi !== false)
          .map((g) => g.group_id);
        setSelectedGroups(new Set(validIds.slice(0, 5)));
      } else {
        const prev = await previewAscii(file);
        setStagedFile(file);
        setPreview(prev);
        const suggestedK = typeof prev.suggested_k_col === 'number' ? prev.suggested_k_col : 0;
        setKCol(suggestedK);
        // Leave yCols blank when header names are present so backend auto-picks chi columns;
        // otherwise default to the first non-k column.
        const fallbackY = suggestedK === 0 ? '1' : '0';
        setYCols(prev.names_from_header ? '' : fallbackY);
        // Leave skipRows blank for auto header/comment detection (never skip header lines).
        setSkipRows('');
        const hint = prev.w_in_hint ?? prev.extension_w_hint;
        setWInOverride(hint !== undefined && hint !== null ? String(hint) : '');
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleConfirmAscii = async () => {
    if (!stagedFile) return;
    setError(null);
    setBusy(true);
    try {
      const res = await uploadDataFile(stagedFile, {
        k_col: kCol,
        y_cols: yCols.trim() || undefined,
        skip_rows: skipRows.trim() === '' ? null : Number(skipRows),
        w_in: wInOverride.trim() === '' ? null : Number(wInOverride),
      });
      onSpectraAdded(res.spectra, true);
      setStagedFile(null);
      setPreview(null);
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleConfirmProjectGroups = async () => {
    if (!projectFileId || selectedGroups.size === 0) return;
    setError(null);
    setBusy(true);
    try {
      const added = await loadProjectGroups(projectFileId, Array.from(selectedGroups));
      onSpectraAdded(added, true);
      setProjectFileId(null);
      setProjectGroups([]);
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleDemo = async (which: 'two-shell' | 'hama') => {
    setError(null);
    setBusy(true);
    try {
      const spec = which === 'two-shell' ? await loadDemoTwoShell() : await loadDemoHama();
      onSpectraAdded([spec], true);
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const toggleGroup = (gid: string) => {
    setSelectedGroups((prev) => {
      const next = new Set(prev);
      if (next.has(gid)) next.delete(gid);
      else next.add(gid);
      return next;
    });
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h3 style={{ fontSize: 15, fontWeight: 700 }}>Data &amp; Larix Manager</h3>
          <button className="btn" onClick={onClose}>
            ✕ Close
          </button>
        </div>

        {error && <div className="err-banner">{error}</div>}

        {/* Upload Dropzone */}
        <div
          className="dropzone"
          onClick={() => fileRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files?.[0];
            if (f) void handleFileChosen(f);
          }}
        >
          <input
            ref={fileRef}
            type="file"
            style={{ display: 'none' }}
            accept=".larix,.prj,.chi,.chik,.chik1,.chik2,.chik3,.xdi,.txt,.csv,.dat"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleFileChosen(f);
              e.target.value = '';
            }}
          />
          <div style={{ fontWeight: 600, marginBottom: 4 }}>
            Drop <span style={{ color: 'var(--accent)' }}>.larix / .prj / .chi / .chik* / .xdi / .txt / .csv</span>
          </div>
          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
            Pure-Python Larix &amp; Athena ingestion · Automatic double k-weighting &amp; non-uniform Δk guard
          </div>
        </div>

        {/* Built-in Demo Quick Loaders */}
        <div className="two-col">
          <button className="btn" disabled={busy} onClick={() => void handleDemo('two-shell')}>
            + Demo: 2-Shell Synthetic
          </button>
          <button className="btn" disabled={busy} onClick={() => void handleDemo('hama')}>
            + Demo: HAMA testSpectrum.TXT
          </button>
        </div>

        {/* ASCII Staging Preview */}
        {stagedFile && preview && (
          <div className="card">
            <div className="card-header">
              <span className="card-title">ASCII Import Settings — {stagedFile.name}</span>
              <span className="badge-mini">
                {preview.n_columns ?? '?'} cols
                {typeof preview.first_data_line === 'number' && preview.first_data_line >= 0
                  ? ` · data@L${preview.first_data_line + 1}`
                  : ''}
              </span>
            </div>
            {preview.column_names && preview.column_names.length > 0 && (
              <div style={{ fontSize: 10.5, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginBottom: 6 }}>
                Cols: {preview.column_names.map((c, i) => `${i}:${c}`).join(' · ')}
              </div>
            )}
            <div className="preview-pre">{preview.lines.slice(0, 14).join('\n')}</div>
            <div className="two-col" style={{ marginTop: 8 }}>
              <div>
                <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 2 }}>k column (0-based)</div>
                <input type="number" min={0} value={kCol} onChange={(e) => setKCol(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 2 }}>χ(k) columns (blank = auto)</div>
                <input type="text" placeholder="auto (or e.g. 1,2)" value={yCols} onChange={(e) => setYCols(e.target.value)} />
              </div>
              <div>
                <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 2 }}>Skip rows (auto if blank)</div>
                <input type="text" placeholder="auto" value={skipRows} onChange={(e) => setSkipRows(e.target.value)} />
              </div>
              <div>
                <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginBottom: 2 }}>
                  Input w_in override (prevents double-kW)
                </div>
                <input
                  type="text"
                  placeholder="auto (header/ext)"
                  value={wInOverride}
                  onChange={(e) => setWInOverride(e.target.value)}
                />
              </div>
            </div>
            <button
              className="btn primary"
              style={{ width: '100%', justifyContent: 'center', marginTop: 10 }}
              disabled={busy}
              onClick={() => void handleConfirmAscii()}
            >
              Load ASCII Spectrum
            </button>
          </div>
        )}

        {/* Larix / Athena Project Group Picker */}
        {projectFileId && (
          <div className="card">
            <div className="card-header">
              <span className="card-title">Project Groups — {projectName}</span>
              <span className="badge-mini">{selectedGroups.size} selected</span>
            </div>
            <div className="group-list">
              {projectGroups.map((g) => {
                const hasChi = g.has_k_chi !== false && g.has_chi !== false;
                const checked = selectedGroups.has(g.group_id);
                return (
                  <label
                    key={g.group_id}
                    className={`group-row ${checked ? 'active' : ''} ${!hasChi ? 'disabled' : ''}`}
                    style={{ cursor: hasChi ? 'pointer' : 'not-allowed' }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <input
                        type="checkbox"
                        disabled={!hasChi}
                        checked={checked}
                        onChange={() => toggleGroup(g.group_id)}
                      />
                      <span>{g.label || g.name || g.group_id}</span>
                    </div>
                    <span className="badge-mini">{hasChi ? 'k, chi' : 'μ(E) only — extract in Larix'}</span>
                  </label>
                );
              })}
            </div>
            <button
              className="btn primary"
              style={{ width: '100%', justifyContent: 'center', marginTop: 10 }}
              disabled={busy || selectedGroups.size === 0}
              onClick={() => void handleConfirmProjectGroups()}
            >
              Load Selected Groups ({selectedGroups.size})
            </button>
          </div>
        )}

        {/* Loaded Session Spectra */}
        <div className="card">
          <div className="card-header">
            <span className="card-title">Loaded Session Spectra ({spectra.length})</span>
            <span className="badge-mini">In-Memory</span>
          </div>
          <div className="group-list">
            {spectra.map((s) => {
              const active = s.spectrum_id === activeSpectrumId;
              const nonUnif = s.axis_quality && !s.axis_quality.is_uniform;
              return (
                <div
                  key={s.spectrum_id}
                  className={`group-row ${active ? 'active' : ''}`}
                  style={{ cursor: 'pointer' }}
                  onClick={() => {
                    onSelectSpectrum(s.spectrum_id);
                    onClose();
                  }}
                >
                  <div>
                    <div style={{ fontWeight: 600 }}>{s.name}</div>
                    <div style={{ fontSize: 10.5, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                      k=[
                      {typeof s.k_min === 'number' && Number.isFinite(s.k_min) ? s.k_min.toFixed(2) : 'NaN'},{' '}
                      {typeof s.k_max === 'number' && Number.isFinite(s.k_max) ? s.k_max.toFixed(2) : 'NaN'}] · N={s.n_points} · w_in={s.w_in}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 4 }}>
                    {nonUnif && (
                      <span className="badge-mini" style={{ color: 'var(--warn)' }}>
                        non-unif
                      </span>
                    )}
                    <span className="badge-mini">{active ? 'ACTIVE' : 'Select'}</span>
                  </div>
                </div>
              );
            })}
            {spectra.length === 0 && (
              <div style={{ color: 'var(--text-dim)', fontSize: 11.5 }}>No spectra loaded yet.</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
