import initWasm, * as wasm from './wasm/wtexafs_wasm';
import type {
  ComputeWTResponse,
  FeffInfo,
  IWTResponse,
  ProjectGroupInfo,
  ResolutionInfo,
  ROIBox,
  SpectrumSummary,
  WTComponent,
  WTParamsState,
} from './types';

// Lazy singleton WASM initialization
let wasmReady: Promise<void> | null = null;
async function ready(): Promise<void> {
  if (!wasmReady) {
    wasmReady = initWasm().then(() => undefined);
  }
  await wasmReady;
}

function asError(err: unknown): Error {
  if (err instanceof Error) return err;
  return new Error(typeof err === 'string' ? err : String(err));
}

// Optional browser File System Access API folder handle (Chrome/Edge)
interface WritableStreamLike {
  write(data: Blob | BufferSource | string): Promise<void>;
  close(): Promise<void>;
}
interface FileHandleLike {
  createWritable(): Promise<WritableStreamLike>;
}
interface DirHandleLike {
  name: string;
  getFileHandle(name: string, opts?: { create?: boolean }): Promise<FileHandleLike>;
}
type WindowWithDirPicker = Window & {
  showDirectoryPicker?: (opts?: { mode?: 'read' | 'readwrite' }) => Promise<DirHandleLike>;
};

let selectedDirHandle: DirHandleLike | null = null;

export function clearSaveFolder(): void {
  selectedDirHandle = null;
}

export async function pickSaveFolder(): Promise<string | null> {
  const picker = (window as WindowWithDirPicker).showDirectoryPicker;
  if (!picker) {
    throw new Error('This browser does not support direct folder saving; standard browser Downloads will be used.');
  }
  try {
    const handle = await picker({ mode: 'readwrite' });
    selectedDirHandle = handle;
    return handle.name;
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') return null;
    throw asError(err);
  }
}

async function saveOrDownloadBytes(
  bytes: Uint8Array,
  filename: string,
  mime: string,
  saveDir?: string | null
): Promise<string | null> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: mime });
  if (selectedDirHandle && saveDir && saveDir.trim()) {
    const fh = await selectedDirHandle.getFileHandle(filename, { create: true });
    const writable = await fh.createWritable();
    await writable.write(blob);
    await writable.close();
    return `${selectedDirHandle.name}/${filename}`;
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  return null;
}

async function rasterizeSvgToPng(svg: string, dpi: number): Promise<Uint8Array> {
  // plotting.rs emits width="612pt" height="540pt" (8.5in x 7.5in)
  const wMatch = svg.match(/width="([0-9.]+)pt"/);
  const hMatch = svg.match(/height="([0-9.]+)pt"/);
  const widthPt = wMatch ? Number(wMatch[1]) : 612;
  const heightPt = hMatch ? Number(hMatch[1]) : 540;
  const pxW = Math.max(1, Math.round((widthPt / 72) * dpi));
  const pxH = Math.max(1, Math.round((heightPt / 72) * dpi));

  const svgBlob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(svgBlob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Failed to rasterize SVG figure to PNG'));
      el.src = url;
    });
    const canvas = document.createElement('canvas');
    canvas.width = pxW;
    canvas.height = pxH;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context unavailable');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, pxW, pxH);
    ctx.drawImage(img, 0, 0, pxW, pxH);
    const pngBlob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('PNG encoding failed'))), 'image/png');
    });
    return new Uint8Array(await pngBlob.arrayBuffer());
  } finally {
    URL.revokeObjectURL(url);
  }
}

interface WasmFileOutput {
  filename: string;
  mime: string;
  bytes: Uint8Array;
}

interface WasmSvgOutput {
  filename: string;
  svg: string;
}

export async function loadDemoTwoShell(): Promise<SpectrumSummary> {
  await ready();
  try {
    return wasm.load_demo_two_shell() as SpectrumSummary;
  } catch (e) {
    throw asError(e);
  }
}

export async function loadDemoHama(): Promise<SpectrumSummary> {
  await ready();
  try {
    return wasm.load_demo_hama() as SpectrumSummary;
  } catch (e) {
    throw asError(e);
  }
}

export async function listSpectra(): Promise<SpectrumSummary[]> {
  await ready();
  try {
    return wasm.list_spectra() as SpectrumSummary[];
  } catch (e) {
    throw asError(e);
  }
}

export interface AsciiPreviewResponse {
  path: string;
  lines: string[];
  delimiter?: string | null;
  column_names?: string[];
  names_from_header?: boolean;
  n_columns?: number;
  n_data_rows?: number;
  first_data_line?: number;
  skipped_rows?: number;
  is_xdi?: boolean;
  suggested_k_col?: number;
  extension_w_hint?: number | null;
  w_in_hint?: number | null;
}

export async function previewAscii(file: File): Promise<AsciiPreviewResponse> {
  await ready();
  const data = new Uint8Array(await file.arrayBuffer());
  try {
    return wasm.preview_ascii(file.name, data) as AsciiPreviewResponse;
  } catch (e) {
    throw asError(e);
  }
}

export interface UploadResponse {
  kind: 'ascii' | 'project';
  filename: string;
  file_id?: string;
  groups?: ProjectGroupInfo[];
  spectra: SpectrumSummary[];
}

export async function uploadDataFile(
  file: File,
  opts?: { k_col?: number; y_cols?: string; skip_rows?: number | null; w_in?: number | null; group_ids?: string[] }
): Promise<UploadResponse> {
  await ready();
  const data = new Uint8Array(await file.arrayBuffer());
  const optsObj: Record<string, unknown> = {};
  if (opts?.k_col !== undefined) optsObj.k_col = opts.k_col;
  if (opts?.y_cols) optsObj.y_cols = opts.y_cols;
  if (opts?.skip_rows !== undefined && opts.skip_rows !== null) optsObj.skip_rows = opts.skip_rows;
  if (opts?.w_in !== undefined && opts.w_in !== null) optsObj.w_in = opts.w_in;
  if (opts?.group_ids?.length) optsObj.group_ids = opts.group_ids;
  try {
    return wasm.upload_data_file(file.name, data, JSON.stringify(optsObj)) as UploadResponse;
  } catch (e) {
    throw asError(e);
  }
}

export async function loadProjectGroups(file_id: string, group_ids: string[]): Promise<SpectrumSummary[]> {
  await ready();
  try {
    return wasm.load_project_groups(file_id, JSON.stringify(group_ids)) as SpectrumSummary[];
  } catch (e) {
    throw asError(e);
  }
}

export async function uploadFeffFile(file: File): Promise<FeffInfo> {
  await ready();
  const data = new Uint8Array(await file.arrayBuffer());
  try {
    return wasm.upload_feff_file(file.name, data) as FeffInfo;
  } catch (e) {
    throw asError(e);
  }
}

export async function computeWT(
  spectrum_id: string,
  params: WTParamsState,
  opts: {
    feff_id?: string | null;
    resolution_r_points?: number[];
    preview?: boolean;
    request_seq: number;
    signal?: AbortSignal;
  }
): Promise<ComputeWTResponse> {
  await ready();
  const req = {
    ...params,
    spectrum_id,
    feff_id: opts.feff_id ?? null,
    resolution_r_points: opts.resolution_r_points ?? [],
    preview: opts.preview ?? false,
    compact: true,
    request_seq: opts.request_seq,
  };
  try {
    // Yield a microtask so React can paint busy/preview state cleanly during drags
    await Promise.resolve();
    return wasm.compute_wt(JSON.stringify(req)) as ComputeWTResponse;
  } catch (e) {
    throw asError(e);
  }
}

export async function computeIWT(
  compute_id: string,
  params_hash: string,
  roi?: ROIBox | null
): Promise<IWTResponse> {
  await ready();
  try {
    return wasm.compute_iwt(JSON.stringify({ compute_id, params_hash, roi: roi ?? null })) as IWTResponse;
  } catch (e) {
    throw asError(e);
  }
}

export async function queryResolution(
  r_coord: number,
  params: WTParamsState,
  feff_id?: string | null,
  b?: number | null
): Promise<ResolutionInfo> {
  await ready();
  try {
    return wasm.query_resolution(
      JSON.stringify({
        ...params,
        r_coord,
        feff_id: feff_id ?? null,
        b: b ?? null,
      })
    ) as ResolutionInfo;
  } catch (e) {
    throw asError(e);
  }
}

export async function exportOriginXlsx(opts: {
  compute_id: string;
  params_hash: string;
  iwt: boolean;
  mask_coi: boolean;
  resolution_r_points: number[];
  normalize?: boolean;
  save_dir?: string | null;
}): Promise<string | null> {
  await ready();
  try {
    const out = wasm.export_origin_xlsx(JSON.stringify(opts)) as WasmFileOutput;
    return await saveOrDownloadBytes(out.bytes, out.filename, out.mime, opts.save_dir);
  } catch (e) {
    throw asError(e);
  }
}

export async function exportOriginCsv(
  kind: 'matrix' | 'xyz',
  opts: {
    compute_id: string;
    params_hash: string;
    component: WTComponent;
    mask_coi: boolean;
    as_zip?: boolean;
    normalize?: boolean;
    save_dir?: string | null;
  }
): Promise<string | null> {
  await ready();
  const payload = JSON.stringify({ ...opts, as_zip: opts.as_zip ?? true });
  try {
    const out = (
      kind === 'matrix' ? wasm.export_origin_matrix_csv(payload) : wasm.export_origin_xyz_csv(payload)
    ) as WasmFileOutput;
    return await saveOrDownloadBytes(out.bytes, out.filename, out.mime, opts.save_dir);
  } catch (e) {
    throw asError(e);
  }
}

export async function exportNpz(
  compute_id: string,
  params_hash: string,
  save_dir?: string | null
): Promise<string | null> {
  await ready();
  try {
    const out = wasm.export_npz(JSON.stringify({ compute_id, params_hash })) as WasmFileOutput;
    return await saveOrDownloadBytes(out.bytes, out.filename, out.mime, save_dir);
  } catch (e) {
    throw asError(e);
  }
}

export async function exportBatchZip(
  spectrum_ids: string[],
  params: WTParamsState,
  feff_id?: string | null,
  mask_coi = false,
  save_dir?: string | null,
  normalize = false
): Promise<string | null> {
  await ready();
  const payload = JSON.stringify({
    ...params,
    spectrum_ids,
    feff_id: feff_id ?? null,
    mask_coi,
    normalize,
  });
  try {
    const out = wasm.export_batch_zip(payload) as WasmFileOutput;
    return await saveOrDownloadBytes(out.bytes, out.filename, out.mime, save_dir);
  } catch (e) {
    throw asError(e);
  }
}

export async function exportFigure(opts: {
  compute_id: string;
  params_hash: string;
  format: 'png' | 'svg' | 'pdf';
  dpi: 300 | 600;
  component: WTComponent;
  iwt: boolean;
  mask_coi: boolean;
  show_coi: boolean;
  show_contours: boolean;
  show_nyquist?: boolean;
  use_fwhm: boolean;
  cmap: string;
  resolution_r_points: number[];
  save_dir?: string | null;
}): Promise<string | null> {
  await ready();
  const payload = JSON.stringify(opts);
  try {
    if (opts.format === 'pdf') {
      const out = wasm.export_figure_pdf(payload) as WasmFileOutput;
      return await saveOrDownloadBytes(out.bytes, out.filename, out.mime, opts.save_dir);
    }
    const svgOut = wasm.export_figure_svg(payload) as WasmSvgOutput;
    if (opts.format === 'svg') {
      const bytes = new TextEncoder().encode(svgOut.svg);
      return await saveOrDownloadBytes(bytes, svgOut.filename, 'image/svg+xml', opts.save_dir);
    }
    const pngBytes = await rasterizeSvgToPng(svgOut.svg, opts.dpi);
    const pngName = svgOut.filename.replace(/\.svg$/i, '.png');
    return await saveOrDownloadBytes(pngBytes, pngName, 'image/png', opts.save_dir);
  } catch (e) {
    throw asError(e);
  }
}
