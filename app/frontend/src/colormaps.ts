import type { ColormapName } from './types';

type RGB = [number, number, number];

const STOPS: Record<ColormapName, RGB[]> = {
  viridis: [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ],
  inferno: [
    [0, 0, 4],
    [87, 16, 110],
    [188, 55, 84],
    [249, 142, 9],
    [252, 255, 164],
  ],
  plasma: [
    [13, 8, 135],
    [126, 3, 168],
    [204, 71, 120],
    [248, 149, 64],
    [240, 249, 33],
  ],
  RdBu: [
    [5, 48, 97],
    [67, 147, 195],
    [247, 247, 247],
    [214, 96, 77],
    [103, 0, 31],
  ],
  rainbow: [
    [48, 18, 59],
    [40, 188, 235],
    [164, 252, 60],
    [251, 126, 33],
    [122, 4, 3],
  ],
};

const LUT_CACHE: Partial<Record<ColormapName, Uint8ClampedArray>> = {};

export function getColormapLUT(name: ColormapName): Uint8ClampedArray {
  const cached = LUT_CACHE[name];
  if (cached) return cached;
  const stops = STOPS[name] ?? STOPS.viridis;
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    const x = t * (stops.length - 1);
    const idx = Math.min(stops.length - 2, Math.floor(x));
    const f = x - idx;
    lut[i * 3] = Math.round(stops[idx][0] + f * (stops[idx + 1][0] - stops[idx][0]));
    lut[i * 3 + 1] = Math.round(stops[idx][1] + f * (stops[idx + 1][1] - stops[idx][1]));
    lut[i * 3 + 2] = Math.round(stops[idx][2] + f * (stops[idx + 1][2] - stops[idx][2]));
  }
  LUT_CACHE[name] = lut;
  return lut;
}

export function colormapCssGradient(name: ColormapName): string {
  const stops = STOPS[name] ?? STOPS.viridis;
  return `linear-gradient(to top, ${stops.map(([r, g, b]) => `rgb(${r},${g},${b})`).join(', ')})`;
}

/** Lightweight marching-squares contour renderer on a flat (nR * nK) Float32Array. */
export function drawContoursFlat(
  ctx: CanvasRenderingContext2D,
  flat: Float32Array,
  nR: number,
  nK: number,
  levels: number[],
  width: number,
  height: number,
  strokeStyle: string,
  kAxis?: number[],
  rAxis?: number[]
): void {
  if (nR < 2 || nK < 2) return;

  ctx.save();
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = 0.85;

  const useK = kAxis && kAxis.length === nK && kAxis[nK - 1] > kAxis[0];
  const useR = rAxis && rAxis.length === nR && rAxis[nR - 1] > rAxis[0];
  const kMin = useK ? kAxis[0] : 0;
  const kSpan = useK ? kAxis[nK - 1] - kAxis[0] : nK - 1;
  const rMin = useR ? rAxis[0] : 0;
  const rSpan = useR ? rAxis[nR - 1] - rAxis[0] : nR - 1;

  const xAt = (j: number, frac: number) => {
    const kVal = useK ? kAxis[j] + frac * (kAxis[j + 1] - kAxis[j]) : j + frac;
    return ((kVal - kMin) / kSpan) * width;
  };
  const yAt = (i: number, frac: number) => {
    const rVal = useR ? rAxis[i] + frac * (rAxis[i + 1] - rAxis[i]) : i + frac;
    return (1 - (rVal - rMin) / rSpan) * height;
  };

  for (const lv of levels) {
    ctx.beginPath();
    for (let i = 0; i < nR - 1; i++) {
      const r0 = i * nK;
      const r1 = (i + 1) * nK;
      for (let j = 0; j < nK - 1; j++) {
        const v00 = flat[r0 + j];
        const v10 = flat[r0 + j + 1];
        const v11 = flat[r1 + j + 1];
        const v01 = flat[r1 + j];
        if (!Number.isFinite(v00) || !Number.isFinite(v10) || !Number.isFinite(v11) || !Number.isFinite(v01)) continue;

        const pts: [number, number][] = [];
        const interp = (a: number, b: number) => {
          const d = b - a;
          return Math.abs(d) < 1e-15 ? 0.5 : (lv - a) / d;
        };
        if ((v00 < lv) !== (v10 < lv)) pts.push([xAt(j, interp(v00, v10)), yAt(i, 0)]);
        if ((v10 < lv) !== (v11 < lv)) pts.push([xAt(j + 1, 0), yAt(i, interp(v10, v11))]);
        if ((v01 < lv) !== (v11 < lv)) pts.push([xAt(j, interp(v01, v11)), yAt(i + 1, 0)]);
        if ((v00 < lv) !== (v01 < lv)) pts.push([xAt(j, 0), yAt(i, interp(v00, v01))]);

        if (pts.length >= 2) {
          ctx.moveTo(pts[0][0], pts[0][1]);
          ctx.lineTo(pts[1][0], pts[1][1]);
          if (pts.length === 4) {
            ctx.moveTo(pts[2][0], pts[2][1]);
            ctx.lineTo(pts[3][0], pts[3][1]);
          }
        }
      }
    }
    ctx.stroke();
  }
  ctx.restore();
}
