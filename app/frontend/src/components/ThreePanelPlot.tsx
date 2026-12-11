import React, { useEffect, useRef, useState } from 'react';
import { colormapCssGradient, drawContoursFlat, getColormapLUT } from '../colormaps';
import type {
  ColormapName,
  ComputeWTResponse,
  IWTResponse,
  PinnedMarker,
  ROIBox,
  WTComponent,
} from '../types';

interface ThreePanelPlotProps {
  wt: ComputeWTResponse | null;
  iwt: IWTResponse | null;
  component: WTComponent;
  onComponentChange: (c: WTComponent) => void;
  cmap: ColormapName;
  onCmapChange: (c: ColormapName) => void;
  showCoi: boolean;
  showContours: boolean;
  showNyquist: boolean;
  showIwt: boolean;
  useFwhm: boolean;
  onToggleFwhm: (v: boolean) => void;
  markers: PinnedMarker[];
  onAddMarker: (k: number, r: number) => void;
  onClearMarkers: () => void;
  roiMode: boolean;
  onToggleRoiMode: (v: boolean) => void;
  roiBox: ROIBox | null;
  onRoiChange: (roi: ROIBox | null) => void;
  onHoverChange: (text: string) => void;
  lightMode: boolean;
}

function findNearestIndex(arr: number[], target: number): number {
  const n = arr.length;
  if (n <= 1) return 0;
  if (target <= arr[0]) return 0;
  if (target >= arr[n - 1]) return n - 1;
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= target) lo = mid;
    else hi = mid;
  }
  return Math.abs(target - arr[lo]) <= Math.abs(arr[hi] - target) ? lo : hi;
}

export const ThreePanelPlot: React.FC<ThreePanelPlotProps> = ({
  wt,
  iwt,
  component,
  onComponentChange,
  cmap,
  onCmapChange,
  showCoi,
  showContours,
  showNyquist,
  showIwt,
  useFwhm,
  onToggleFwhm,
  markers,
  onAddMarker,
  onClearMarkers,
  roiMode,
  onToggleRoiMode,
  roiBox,
  onRoiChange,
  onHoverChange,
  lightMode,
}) => {
  const plotGridRef = useRef<HTMLDivElement>(null);
  const cvKRef = useRef<HTMLCanvasElement>(null);
  const cvRRef = useRef<HTMLCanvasElement>(null);
  const cvWTRef = useRef<HTMLCanvasElement>(null);

  // Cached base layers so hover crosshairs/markers/ROI repaint in < 0.5 ms
  const baseKRef = useRef<HTMLCanvasElement | null>(null);
  const baseRRef = useRef<HTMLCanvasElement | null>(null);
  const baseWTRef = useRef<HTMLCanvasElement | null>(null);

  const [hoverKR, setHoverKR] = useState<{ k: number; r: number } | null>(null);
  const [dragStart, setDragStart] = useState<{ k: number; r: number } | null>(null);
  const [dragCurrent, setDragCurrent] = useState<{ k: number; r: number } | null>(null);
  const dragStartRef = useRef<{ k: number; r: number } | null>(null);
  const dragCurrentRef = useRef<{ k: number; r: number } | null>(null);
  dragStartRef.current = dragStart;
  dragCurrentRef.current = dragCurrent;
  const [cbarRange, setCbarRange] = useState<[string, string]>(['0.0', '1.0']);
  const [resizeTick, setResizeTick] = useState(0);
  const [baseTick, setBaseTick] = useState(0);

  const hasFT = Boolean(wt?.ft && wt.r_axis_unit === 'Å');

  useEffect(() => {
    const onResize = () => setResizeTick((t) => t + 1);
    window.addEventListener('resize', onResize);
    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined' && plotGridRef.current) {
      ro = new ResizeObserver(() => setResizeTick((t) => t + 1));
      ro.observe(plotGridRef.current);
    }
    return () => {
      window.removeEventListener('resize', onResize);
      ro?.disconnect();
    };
  }, []);

  // Finish ROI drag cleanly even if mouse button is released outside the canvas
  useEffect(() => {
    if (!dragStart) return;
    const onWinUp = () => {
      const ds = dragStartRef.current;
      const dc = dragCurrentRef.current;
      if (ds && dc) {
        const k_min = Math.min(ds.k, dc.k);
        const k_max = Math.max(ds.k, dc.k);
        const r_min = Math.min(ds.r, dc.r);
        const r_max = Math.max(ds.r, dc.r);
        if (k_max - k_min > 0.2 && r_max - r_min > 0.1) {
          onRoiChange({ shape: 'rect', k_min, k_max, r_min, r_max, taper_width: 0.15 });
        }
      }
      setDragStart(null);
      setDragCurrent(null);
    };
    window.addEventListener('mouseup', onWinUp);
    return () => window.removeEventListener('mouseup', onWinUp);
  }, [dragStart, onRoiChange]);

  // PASS 1: Heavy base layers (only when wt / display settings / size change)
  useEffect(() => {
    if (!wt || wt.k.length < 2 || wt.r.length < 2) return;
    const kMin = wt.k[0];
    const kMax = wt.k[wt.k.length - 1];
    const rMin = wt.r[0];
    const rMax = wt.r[wt.r.length - 1];
    const gridColor = lightMode ? 'rgba(15,23,42,0.12)' : 'rgba(255,255,255,0.09)';
    const textColor = lightMode ? '#334155' : '#94a3b8';

    // 1. Base k-space
    const cvK = cvKRef.current;
    if (cvK) {
      const box = cvK.parentElement;
      const W = Math.max(1, box?.clientWidth || cvK.clientWidth || 400);
      const H = Math.max(1, box?.clientHeight || cvK.clientHeight || 130);
      const off = baseKRef.current ?? (baseKRef.current = document.createElement('canvas'));
      off.width = W;
      off.height = H;
      const ctx = off.getContext('2d')!;
      ctx.clearRect(0, 0, W, H);

      const sig = wt.f_signal;
      let maxAbs = 1e-9;
      for (let i = 0; i < sig.length; i++) {
        const a = Math.abs(sig[i]);
        if (a > maxAbs) maxAbs = a;
      }
      ctx.strokeStyle = gridColor;
      ctx.beginPath();
      ctx.moveTo(0, H / 2);
      ctx.lineTo(W, H / 2);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(245,158,11,0.65)';
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let i = 0; i < wt.k_proc.length; i++) {
        const x = ((wt.k_proc[i] - kMin) / (kMax - kMin)) * W;
        const y = H * (0.88 - 0.76 * wt.window_values[i]);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = lightMode ? '#0284c7' : '#38bdf8';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < wt.k_proc.length; i++) {
        const x = ((wt.k_proc[i] - kMin) / (kMax - kMin)) * W;
        const y = H / 2 - (sig[i] / maxAbs) * (H * 0.4);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();

      if (showIwt && iwt && iwt.k.length === iwt.f_reconstructed.length) {
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = 1.3;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        for (let i = 0; i < iwt.k.length; i++) {
          const x = ((iwt.k[i] - kMin) / (kMax - kMin)) * W;
          const y = H / 2 - (iwt.f_reconstructed[i] / maxAbs) * (H * 0.4);
          i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // 2. Base R-space FT
    const cvR = cvRRef.current;
    if (cvR && hasFT && wt.ft) {
      const box = cvR.parentElement;
      const W = Math.max(1, box?.clientWidth || cvR.clientWidth || 165);
      const H = Math.max(1, box?.clientHeight || cvR.clientHeight || 300);
      const off = baseRRef.current ?? (baseRRef.current = document.createElement('canvas'));
      off.width = W;
      off.height = H;
      const ctx = off.getContext('2d')!;
      ctx.clearRect(0, 0, W, H);

      const ftR = wt.ft.r;
      const ftM = wt.ft.magnitude;
      let maxFt = 1e-9;
      for (let i = 0; i < ftR.length; i++) {
        if (ftR[i] >= rMin && ftR[i] <= rMax && ftM[i] > maxFt) maxFt = ftM[i];
      }

      ctx.strokeStyle = lightMode ? '#0284c7' : '#38bdf8';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < ftR.length; i++) {
        if (ftR[i] < rMin || ftR[i] > rMax) continue;
        const y = ((rMax - ftR[i]) / (rMax - rMin)) * H;
        const x = W - 8 - (ftM[i] / maxFt) * (W - 22);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();

      ctx.fillStyle = textColor;
      ctx.font = '10px monospace';
      for (let t = 0; t <= 4; t++) {
        const rv = rMin + ((rMax - rMin) * t) / 4;
        const y = ((rMax - rv) / (rMax - rMin)) * H;
        ctx.fillText(rv.toFixed(1), 4, Math.min(H - 3, Math.max(10, y + 3)));
      }
    }

    // 3. Base 2D WT Heatmap + Contours + COI + Nyquist + Peak
    const cvWT = cvWTRef.current;
    if (cvWT) {
      const box = cvWT.parentElement;
      const W = Math.max(1, box?.clientWidth || cvWT.clientWidth || 500);
      const H = Math.max(1, box?.clientHeight || cvWT.clientHeight || 340);
      const off = baseWTRef.current ?? (baseWTRef.current = document.createElement('canvas'));
      off.width = W;
      off.height = H;
      const ctx = off.getContext('2d')!;

      const flat: Float32Array =
        component === 'magnitude'
          ? wt.magnitude
          : component === 'real'
          ? wt.real
          : component === 'imag'
          ? wt.imag
          : wt.phase;
      const nR = wt.n_r;
      const nK = wt.n_k;

      let vmin = Infinity;
      let vmax = -Infinity;
      for (let idx = 0; idx < flat.length; idx++) {
        const v = flat[idx];
        if (Number.isFinite(v)) {
          if (v < vmin) vmin = v;
          if (v > vmax) vmax = v;
        }
      }
      if (!Number.isFinite(vmin) || !Number.isFinite(vmax)) {
        vmin = 0;
        vmax = 1;
      }
      if (component === 'real' || component === 'imag') {
        const m = Math.max(Math.abs(vmin), Math.abs(vmax), 1e-12);
        vmin = -m;
        vmax = m;
      } else if (component === 'phase') {
        vmin = -Math.PI;
        vmax = Math.PI;
      } else if (vmax <= vmin) {
        vmax = vmin + 1e-12;
      }
      setCbarRange([vmin.toPrecision(3), vmax.toPrecision(3)]);

      // Map every pixel directly onto physical (k, R') coordinates so uniform AND
      // non-uniform k-grids align exactly with top k-space, left FT, contours & hover.
      const colJ = new Int32Array(W);
      const colT = new Float32Array(W);
      let jCur = 0;
      for (let px = 0; px < W; px++) {
        const kv = W > 1 ? kMin + ((kMax - kMin) * px) / (W - 1) : kMin;
        while (jCur < nK - 2 && wt.k[jCur + 1] < kv) jCur++;
        const denom = wt.k[jCur + 1] - wt.k[jCur];
        colJ[px] = jCur;
        colT[px] = denom > 0 ? Math.max(0, Math.min(1, (kv - wt.k[jCur]) / denom)) : 0;
      }
      const rowI = new Int32Array(H);
      const rowT = new Float32Array(H);
      let iCur = nR - 2;
      for (let py = 0; py < H; py++) {
        const rv = H > 1 ? rMax - ((rMax - rMin) * py) / (H - 1) : rMax;
        while (iCur > 0 && wt.r[iCur] > rv) iCur--;
        const denom = wt.r[iCur + 1] - wt.r[iCur];
        rowI[py] = iCur;
        rowT[py] = denom > 0 ? Math.max(0, Math.min(1, (rv - wt.r[iCur]) / denom)) : 0;
      }

      const img = ctx.createImageData(W, H);
      const lut = getColormapLUT(cmap);
      const span = vmax - vmin || 1;
      const invSpan = 255 / span;
      const nearestOnly = component === 'phase';

      for (let py = 0; py < H; py++) {
        const i0 = rowI[py];
        const ti = rowT[py];
        const iNear = ti >= 0.5 ? i0 + 1 : i0;
        const r0Off = i0 * nK;
        const r1Off = (i0 + 1) * nK;
        const rNearOff = iNear * nK;
        const dstRow = py * W;
        for (let px = 0; px < W; px++) {
          const j0 = colJ[px];
          const tj = colT[px];
          let v: number;
          if (nearestOnly) {
            const jNear = tj >= 0.5 ? j0 + 1 : j0;
            v = flat[rNearOff + jNear];
          } else {
            const v00 = flat[r0Off + j0];
            const v10 = flat[r0Off + j0 + 1];
            const v01 = flat[r1Off + j0];
            const v11 = flat[r1Off + j0 + 1];
            if (Number.isFinite(v00) && Number.isFinite(v10) && Number.isFinite(v01) && Number.isFinite(v11)) {
              const b0 = v00 + tj * (v10 - v00);
              const b1 = v01 + tj * (v11 - v01);
              v = b0 + ti * (b1 - b0);
            } else {
              const jNear = tj >= 0.5 ? j0 + 1 : j0;
              v = flat[rNearOff + jNear];
            }
          }
          const p = (dstRow + px) * 4;
          if (!Number.isFinite(v)) {
            img.data[p] = 20;
            img.data[p + 1] = 26;
            img.data[p + 2] = 36;
            img.data[p + 3] = 255;
          } else {
            let ci = Math.round((v - vmin) * invSpan);
            if (ci < 0) ci = 0;
            else if (ci > 255) ci = 255;
            img.data[p] = lut[ci * 3];
            img.data[p + 1] = lut[ci * 3 + 1];
            img.data[p + 2] = lut[ci * 3 + 2];
            img.data[p + 3] = 255;
          }
        }
      }
      ctx.putImageData(img, 0, 0);

      if (showContours && component !== 'phase' && !wt.is_preview) {
        const levels: number[] = [];
        for (let l = 1; l <= 6; l++) levels.push(vmin + (span * l) / 7);
        drawContoursFlat(ctx, flat, nR, nK, levels, W, H, 'rgba(255,255,255,0.42)', wt.k, wt.r);
      }

      if (showCoi && wt.coi_valid.length === nR * nK) {
        const coiImg = ctx.createImageData(W, H);
        for (let py = 0; py < H; py++) {
          const iNear = rowT[py] >= 0.5 ? rowI[py] + 1 : rowI[py];
          const rNearOff = iNear * nK;
          const dstRow = py * W;
          for (let px = 0; px < W; px++) {
            const jNear = colT[px] >= 0.5 ? colJ[px] + 1 : colJ[px];
            if (!wt.coi_valid[rNearOff + jNear]) {
              const p = (dstRow + px) * 4;
              coiImg.data[p] = 10;
              coiImg.data[p + 1] = 14;
              coiImg.data[p + 2] = 24;
              coiImg.data[p + 3] = ((px + py) & 7) < 2 ? 175 : 115;
            }
          }
        }
        const coiC = document.createElement('canvas');
        coiC.width = W;
        coiC.height = H;
        coiC.getContext('2d')!.putImageData(coiImg, 0, 0);
        ctx.drawImage(coiC, 0, 0);
      }

      if (showNyquist && wt.r_axis_unit === 'Å' && wt.r_nyquist && wt.r_nyquist >= rMin && wt.r_nyquist <= rMax) {
        const ny = ((rMax - wt.r_nyquist) / (rMax - rMin)) * H;
        ctx.save();
        ctx.strokeStyle = '#ef4444';
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(0, ny);
        ctx.lineTo(W, ny);
        ctx.stroke();
        ctx.restore();
      }

      if (wt.peak) {
        const px = ((wt.peak.k_peak - kMin) / (kMax - kMin)) * W;
        const py = ((rMax - wt.peak.r_peak) / (rMax - rMin)) * H;
        ctx.save();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(px, py, 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      ctx.fillStyle = 'rgba(255,255,255,0.85)';
      ctx.font = '10px monospace';
      for (let t = 0; t <= 5; t++) {
        const kv = kMin + ((kMax - kMin) * t) / 5;
        const x = (t / 5) * W;
        ctx.fillText(kv.toFixed(1), Math.min(W - 26, Math.max(3, x - 10)), H - 4);
      }
    }

    setBaseTick((t) => t + 1);
  }, [wt, iwt, component, cmap, showCoi, showContours, showNyquist, showIwt, lightMode, hasFT, resizeTick]);

  // PASS 2: Ultra-fast overlay blit (< 0.5 ms) for hover crosshairs, resolution ellipses & ROI
  useEffect(() => {
    if (!wt || wt.k.length < 2 || wt.r.length < 2) return;
    const kMin = wt.k[0];
    const kMax = wt.k[wt.k.length - 1];
    const rMin = wt.r[0];
    const rMax = wt.r[wt.r.length - 1];

    const crosshairColor = lightMode ? 'rgba(15,23,42,0.48)' : 'rgba(255,255,255,0.45)';

    // Blit k-space + vertical crosshair
    const cvK = cvKRef.current;
    const bK = baseKRef.current;
    if (cvK && bK) {
      if (cvK.width !== bK.width || cvK.height !== bK.height) {
        cvK.width = bK.width;
        cvK.height = bK.height;
      }
      const ctx = cvK.getContext('2d')!;
      ctx.clearRect(0, 0, cvK.width, cvK.height);
      ctx.drawImage(bK, 0, 0);
      if (hoverKR) {
        const hx = ((hoverKR.k - kMin) / (kMax - kMin)) * cvK.width;
        ctx.strokeStyle = crosshairColor;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, 0);
        ctx.lineTo(hx, cvK.height);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // Blit R-space + horizontal crosshair
    const cvR = cvRRef.current;
    const bR = baseRRef.current;
    if (cvR && bR && hasFT) {
      if (cvR.width !== bR.width || cvR.height !== bR.height) {
        cvR.width = bR.width;
        cvR.height = bR.height;
      }
      const ctx = cvR.getContext('2d')!;
      ctx.clearRect(0, 0, cvR.width, cvR.height);
      ctx.drawImage(bR, 0, 0);
      if (hoverKR) {
        const hy = ((rMax - hoverKR.r) / (rMax - rMin)) * cvR.height;
        ctx.strokeStyle = crosshairColor;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(0, hy);
        ctx.lineTo(cvR.width, hy);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // Blit 2D WT + resolution ellipses + ROI + crosshair
    const cvWT = cvWTRef.current;
    const bWT = baseWTRef.current;
    if (cvWT && bWT) {
      const W = bWT.width;
      const H = bWT.height;
      if (cvWT.width !== W || cvWT.height !== H) {
        cvWT.width = W;
        cvWT.height = H;
      }
      const ctx = cvWT.getContext('2d')!;
      ctx.drawImage(bWT, 0, 0);

      for (const m of markers) {
        if (!m.resolution || m.resolution.error) continue;
        const res = m.resolution;
        if (res.axis_unit !== wt.r_axis_unit) continue;
        const dkL = useFwhm ? res.fwhm_k_left : res.sigma_k;
        const dkR = useFwhm ? res.fwhm_k_right : res.sigma_k;
        if (typeof dkL !== 'number' || typeof dkR !== 'number' || !Number.isFinite(dkL) || !Number.isFinite(dkR)) {
          continue;
        }
        const drL = useFwhm ? res.fwhm_r_left : res.sigma_r;
        const drR = useFwhm ? res.fwhm_r_right : res.sigma_r;
        const hasR =
          wt.r_axis_unit === 'Å' &&
          typeof drL === 'number' &&
          typeof drR === 'number' &&
          Number.isFinite(drL) &&
          Number.isFinite(drR);
        const rawOffset = useFwhm ? res.r_mode_offset : res.r_center_offset;
        const rOffset = typeof rawOffset === 'number' && Number.isFinite(rawOffset) ? rawOffset : 0;
        const cx = ((m.k - kMin) / (kMax - kMin)) * W;
        const cy = ((rMax - (m.r + (hasR ? rOffset : 0))) / (rMax - rMin)) * H;
        const rxL = (dkL / (kMax - kMin)) * W;
        const rxR = (dkR / (kMax - kMin)) * W;

        ctx.save();
        ctx.strokeStyle = m.color;
        ctx.fillStyle = `${m.color}28`;
        ctx.lineWidth = 1.8;
        if (hasR) {
          const ryDown = ((drL as number) / (rMax - rMin)) * H;
          const ryUp = ((drR as number) / (rMax - rMin)) * H;
          ctx.beginPath();
          ctx.ellipse(
            cx + (rxR - rxL) / 2,
            cy + (ryDown - ryUp) / 2,
            Math.max(3, (rxL + rxR) / 2),
            Math.max(3, (ryUp + ryDown) / 2),
            0,
            0,
            Math.PI * 2
          );
          ctx.fill();
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(cx - rxL, cy);
          ctx.lineTo(cx + rxR, cy);
          ctx.moveTo(cx, cy - ryUp);
          ctx.lineTo(cx, cy + ryDown);
          ctx.stroke();
        } else {
          // Dimensionless axis (e.g., Funke 2007): k-width bar only, never Å R-widths
          ctx.beginPath();
          ctx.moveTo(cx - rxL, cy);
          ctx.lineTo(cx + rxR, cy);
          ctx.moveTo(cx - rxL, cy - 4);
          ctx.lineTo(cx - rxL, cy + 4);
          ctx.moveTo(cx + rxR, cy - 4);
          ctx.lineTo(cx + rxR, cy + 4);
          ctx.stroke();
        }
        ctx.fillStyle = '#fff';
        ctx.beginPath();
        ctx.arc(cx, cy, 2.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      const activeRoi =
        dragStart && dragCurrent
          ? {
              k_min: Math.min(dragStart.k, dragCurrent.k),
              k_max: Math.max(dragStart.k, dragCurrent.k),
              r_min: Math.min(dragStart.r, dragCurrent.r),
              r_max: Math.max(dragStart.r, dragCurrent.r),
            }
          : roiBox;

      if (activeRoi) {
        const x1 = ((activeRoi.k_min - kMin) / (kMax - kMin)) * W;
        const x2 = ((activeRoi.k_max - kMin) / (kMax - kMin)) * W;
        const y1 = ((rMax - activeRoi.r_max) / (rMax - rMin)) * H;
        const y2 = ((rMax - activeRoi.r_min) / (rMax - rMin)) * H;
        ctx.save();
        ctx.strokeStyle = '#10b981';
        ctx.fillStyle = 'rgba(16, 185, 129, 0.16)';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([5, 3]);
        ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.restore();
      }

      if (hoverKR) {
        const hx = ((hoverKR.k - kMin) / (kMax - kMin)) * W;
        const hy = ((rMax - hoverKR.r) / (rMax - rMin)) * H;
        ctx.save();
        ctx.strokeStyle = 'rgba(255,255,255,0.5)';
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, 0);
        ctx.lineTo(hx, H);
        ctx.moveTo(0, hy);
        ctx.lineTo(W, hy);
        ctx.stroke();
        ctx.restore();
      }
    }
  }, [wt, baseTick, hoverKR, markers, useFwhm, roiBox, dragStart, dragCurrent, hasFT, lightMode]);

  const toKR = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!wt || wt.k.length < 2 || wt.r.length < 2) return null;
    const rect = e.currentTarget.getBoundingClientRect();
    const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const k = wt.k[0] + (wt.k[wt.k.length - 1] - wt.k[0]) * fx;
    const r = wt.r[wt.r.length - 1] - (wt.r[wt.r.length - 1] - wt.r[0]) * fy;
    return { k, r, fx, fy };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = toKR(e);
    if (!pt || !wt) return;
    setHoverKR({ k: pt.k, r: pt.r });
    if (dragStart) setDragCurrent({ k: pt.k, r: pt.r });
    const ri = findNearestIndex(wt.r, pt.r);
    const ki = findNearestIndex(wt.k, pt.k);
    const flatIdx = ri * wt.n_k + ki;
    const mag = wt.magnitude[flatIdx];
    const eta = wt.coi_support[flatIdx];
    onHoverChange(
      `k = ${pt.k.toFixed(2)} Å⁻¹ | ${wt.r_axis_unit === 'Å' ? "R'" : 's'} = ${pt.r.toFixed(2)} ${wt.r_axis_unit} | |W| = ${
        Number.isFinite(mag) ? mag.toPrecision(4) : '-'
      } | η_COI = ${Number.isFinite(eta) ? eta.toFixed(2) : '-'}`
    );
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = toKR(e);
    if (!pt) return;
    if (roiMode || e.shiftKey) {
      setDragStart({ k: pt.k, r: pt.r });
      setDragCurrent({ k: pt.k, r: pt.r });
    } else {
      onAddMarker(pt.k, pt.r);
    }
  };

  const handleMouseUp = () => {
    if (dragStart && dragCurrent) {
      const k_min = Math.min(dragStart.k, dragCurrent.k);
      const k_max = Math.max(dragStart.k, dragCurrent.k);
      const r_min = Math.min(dragStart.r, dragCurrent.r);
      const r_max = Math.max(dragStart.r, dragCurrent.r);
      if (k_max - k_min > 0.2 && r_max - r_min > 0.1) {
        onRoiChange({ shape: 'rect', k_min, k_max, r_min, r_max, taper_width: 0.15 });
      }
    }
    setDragStart(null);
    setDragCurrent(null);
  };

  return (
    <main className="canvas-stage">
      <div className="view-toolbar">
        <div className="seg-group cols-4" style={{ marginBottom: 0, width: 255 }}>
          {(
            [
              ['magnitude', '|W| Mag'],
              ['real', 'Real'],
              ['imag', 'Imag'],
              ['phase', 'Phase'],
            ] as [WTComponent, string][]
          ).map(([c, lbl]) => (
            <button
              key={c}
              className={`seg-btn ${component === c ? 'active' : ''}`}
              onClick={() => onComponentChange(c)}
            >
              {lbl}
            </button>
          ))}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <select
            style={{ width: 105 }}
            value={cmap}
            onChange={(e) => onCmapChange(e.target.value as ColormapName)}
            title="Colormap"
          >
            <option value="viridis">Viridis</option>
            <option value="inferno">Inferno</option>
            <option value="plasma">Plasma</option>
            <option value="RdBu">RdBu</option>
            <option value="rainbow">Rainbow</option>
          </select>

          <label style={{ fontSize: 11.5, display: 'flex', alignItems: 'center', gap: 4, cursor: 'pointer' }}>
            <input type="checkbox" checked={useFwhm} onChange={(e) => onToggleFwhm(e.target.checked)} />
            <span>FWHM</span>
          </label>

          <button
            className={`btn ${roiMode ? 'active-mode' : ''}`}
            onClick={() => onToggleRoiMode(!roiMode)}
            title="Drag on 2D map (or hold Shift+drag) to filter iWT ROI"
          >
            {roiMode ? '▣ ROI Drag: ON' : '▣ ROI Mode'}
          </button>
          {roiBox && (
            <button className="btn" onClick={() => onRoiChange(null)}>
              Clear ROI
            </button>
          )}
          <button className="btn" onClick={onClearMarkers}>
            Clear Pins
          </button>
        </div>
      </div>

      <div ref={plotGridRef} className={`plot-grid ${hasFT ? '' : 'two-panel'}`}>
        {hasFT && (
          <div className="corner-box">
            <div style={{ fontSize: 10.5, fontWeight: 700, color: 'var(--accent)' }}>3-PANEL SYNC</div>
            <div className="corner-metric">
              R&apos;_Nyq: <b>{wt?.r_nyquist ? `${wt.r_nyquist.toFixed(1)} Å` : '—'}</b>
              <br />
              ΔR_range: <b>{wt?.delta_r_range ? `${wt.delta_r_range.toFixed(3)} Å` : '—'}</b>
              <br />
              iWT R_sq: <b>{iwt?.r_sq !== null && iwt?.r_sq !== undefined ? iwt.r_sq.toFixed(4) : '—'}</b>
              <br />
              NRMSE: <b>{iwt?.nrmse !== null && iwt?.nrmse !== undefined ? `${(iwt.nrmse * 100).toFixed(2)}%` : '—'}</b>
            </div>
            <div style={{ fontSize: 9.8, color: 'var(--text-dim)' }}>
              Click: Pin σ_k/σ_R · Shift+Drag: ROI
            </div>
          </div>
        )}

        <div className="panel-box">
          <span className="panel-label">k^w χ(k) + Window {showIwt && iwt ? '+ iWT (green)' : ''}</span>
          <canvas ref={cvKRef} />
        </div>
        <div />

        {hasFT && (
          <div className="panel-box">
            <span className="panel-label">|FT| (R&apos;)</span>
            <canvas ref={cvRRef} />
          </div>
        )}

        <div className="panel-box" style={{ cursor: roiMode ? 'cell' : 'crosshair' }}>
          <span className="panel-label">
            2D WT ({component.toUpperCase()}) — {wt?.r_axis_label ?? 'Loading...'}
          </span>
          <canvas
            ref={cvWTRef}
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverKR(null)}
            onMouseDown={handleMouseDown}
            onMouseUp={handleMouseUp}
          />
        </div>

        <div className="colorbar-box">
          <span>{cbarRange[1]}</span>
          <div className="colorbar-grad" style={{ background: colormapCssGradient(cmap) }} />
          <span>{cbarRange[0]}</span>
        </div>
      </div>
    </main>
  );
};
