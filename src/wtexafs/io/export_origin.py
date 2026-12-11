"""OriginPro-oriented exports with the fixed convention Z[i, j] = W(R'_i, b_j).

Matrix layout: top-left blank, row 0 = increasing b (k, Å^-1), column 0 = increasing R'
(Å, or dimensionless s). No transpose/rotation. Masked/missing cells are blank, never 0.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from wtexafs.models import IWTResult, ResolutionInfo, WTResult

EXCEL_MAX_ROWS = 1_048_576
CONVENTION = "Z[i, j] = W(R'_i, b_j); row 0 = b (k, increasing), col 0 = R' (increasing)"
PRECISION_NOTE = (
    "Excel numeric cells hold ~15 significant digits; use the 17-digit CSV or the .npz "
    "(raw complex128) export for bit-exact values."
)
_COMPONENTS = ("magnitude", "real", "imag", "phase")


def _version() -> str:
    try:
        from wtexafs import __version__
        return __version__
    except Exception:  # pragma: no cover
        return "unknown"


def _jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist()) if obj.size <= 64 else f"<ndarray shape={obj.shape}>"
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def build_metadata(wt: WTResult, component: str = "magnitude", mask_coi: bool = False,
                   resolution_points: Iterable[ResolutionInfo] | None = None,
                   iwt: IWTResult | None = None, normalize: bool = False,
                   normalization_scale: float | None = None) -> dict:
    """Full provenance dictionary shared by every export."""
    prov = dict(wt.provenance)
    meta = {
        "software": "wtexafs", "software_version": _version(),
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "convention": CONVENTION, "precision_note": PRECISION_NOTE,
        "component": component, "mask_coi": mask_coi,
        "normalized": normalize,
        "normalization_scale": normalization_scale,
        "masked_cells": "blank/NaN (never 0)",
        "shape_NR_Nb": list(wt.w_complex.shape),
        "k_range": [float(wt.k[0]), float(wt.k[-1])] if wt.k.size else None,
        "r_range": [float(wt.r[0]), float(wt.r[-1])] if wt.r.size else None,
        "r_axis_unit": wt.r_axis_unit, "r_axis_label": wt.r_axis_label,
        "source_hash": prov.get("source_hash"), "w_in": prov.get("w_in"),
        "w_target": wt.params.w_target,
        "window": wt.params.window, "window_taper": wt.params.window_taper,
        "padding": wt.params.padding, "wavelet": wt.params.wavelet,
        "norm_mode": wt.params.norm_mode, "axis_basis": wt.params.axis_basis,
        "coi_threshold": wt.params.coi_threshold,
        "coi_valid_fraction": float(np.mean(wt.coi_valid)) if wt.coi_valid.size else None,
        "r_nyquist": wt.r_nyquist, "delta_r_range": wt.delta_r_range,
        "params": wt.params, "peak": wt.peak, "provenance": prov,
        "resolution": list(resolution_points or []),
    }
    if wt.ft is not None:
        meta["ft_r_nyquist"] = wt.ft.r_nyquist
        meta["ft_delta_r_range"] = wt.ft.delta_r_range
    if iwt is not None:
        meta["iwt"] = {"r_sq": iwt.r_sq, "nrmse": iwt.nrmse, "c_plus": iwt.c_plus,
                       "c_minus": iwt.c_minus, "roi_applied": iwt.roi_applied,
                       "warnings": list(iwt.warnings)}
    return _jsonable(meta)


def _component(wt: WTResult, component: str, mask_coi: bool, normalize: bool = False) -> tuple[np.ndarray, float | None]:
    if component not in _COMPONENTS:
        raise ValueError(f"component must be one of {_COMPONENTS}, got {component!r}")
    z = wt.phase() if component == "phase" else np.asarray(getattr(wt, component), dtype=np.float64)
    z = np.array(z, dtype=np.float64)
    if mask_coi:
        z[~wt.coi_valid] = np.nan
    scale: float | None = None
    if normalize and component != "phase":
        finite = np.abs(z[np.isfinite(z)])
        max_val = float(np.max(finite)) if finite.size else 0.0
        scale = max_val if max_val > 0.0 else 1.0
        z = z / scale
    return z, scale


def _check(wt: WTResult) -> None:
    nr, nb = wt.r.size, wt.k.size
    if wt.w_complex.shape != (nr, nb):
        raise ValueError(f"w_complex shape {wt.w_complex.shape} != (len(r), len(k)) = {(nr, nb)}")
    if (nb > 1 and not np.all(np.diff(wt.k) > 0)) or (nr > 1 and not np.all(np.diff(wt.r) > 0)):
        raise ValueError("k and r axes must be strictly increasing for Origin export.")


def _s17(v: float) -> str:
    return "" if not math.isfinite(v) else format(float(v), ".17g")


def _xl(v: float) -> float | None:
    return float(v) if math.isfinite(v) else None


def _write_meta(path: Path, meta: dict) -> Path:
    mp = path.with_name(path.name + ".meta.json") if path.suffix == "" else path.with_suffix(".meta.json")
    mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return mp


def export_origin_matrix_csv(wt_result: WTResult, path: str | Path, component: str = "magnitude",
                             mask_coi: bool = False, normalize: bool = False) -> Path:
    _check(wt_result)
    path = Path(path)
    z, scale = _component(wt_result, component, mask_coi, normalize=normalize)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([""] + [_s17(x) for x in wt_result.k])
        for i, r in enumerate(wt_result.r):
            w.writerow([_s17(r)] + [_s17(v) for v in z[i]])
    _write_meta(path, build_metadata(wt_result, component, mask_coi, normalize=normalize, normalization_scale=scale))
    return path


def _xyz_rows(wt: WTResult, mask_coi: bool, with_support: bool, scale: float = 1.0):
    mag, re_, im = wt.magnitude / scale, wt.real / scale, wt.imag / scale
    for i, r in enumerate(wt.r):
        for j, k in enumerate(wt.k):
            valid = bool(wt.coi_valid[i, j])
            hide = mask_coi and not valid
            vals = (math.nan,) * 3 if hide else (mag[i, j], re_[i, j], im[i, j])
            row = [k, r, *vals]
            if with_support:
                row.append(wt.coi_support[i, j])
            yield row, valid


def export_origin_xyz_csv(wt_result: WTResult, path: str | Path, mask_coi: bool = False,
                          normalize: bool = False) -> Path:
    """Long format, R-major (R outer, k inner increasing)."""
    _check(wt_result)
    path = Path(path)
    _, scale = _component(wt_result, "magnitude", mask_coi, normalize=normalize)
    div = scale if (normalize and scale) else 1.0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "R", "Mag", "Real", "Imag", "COI_support", "COI_valid"])
        for row, valid in _xyz_rows(wt_result, mask_coi, True, scale=div):
            w.writerow([_s17(v) for v in row] + [int(valid)])
    _write_meta(path, build_metadata(wt_result, "xyz", mask_coi, normalize=normalize, normalization_scale=scale))
    return path


def _workbook(wt: WTResult, iwt: IWTResult | None, mask_coi: bool, resolution_points, normalize: bool = False):
    from openpyxl import Workbook

    _check(wt)
    wb = Workbook(write_only=True)
    z, scale = _component(wt, "magnitude", mask_coi, normalize=normalize)
    div = scale if (normalize and scale) else 1.0
    meta = build_metadata(wt, "magnitude", mask_coi, resolution_points, iwt,
                          normalize=normalize, normalization_scale=scale)

    ws = wb.create_sheet("WT_Mag")
    ws.append([None] + [float(x) for x in wt.k])
    for i, r in enumerate(wt.r):
        ws.append([float(r)] + [_xl(v) for v in z[i]])

    ws = wb.create_sheet("WT_XYZ")
    n_rows = wt.r.size * wt.k.size
    ws.append(["k", "R", "Mag", "Real", "Imag", "COI_valid"])
    if n_rows + 1 > EXCEL_MAX_ROWS:
        meta["wt_xyz_sheet"] = f"omitted: {n_rows} rows exceed Excel limit {EXCEL_MAX_ROWS}"
        ws.append([meta["wt_xyz_sheet"] + "; use export_origin_xyz_csv or .npz."])
    else:
        for row, valid in _xyz_rows(wt, mask_coi, False, scale=div):
            ws.append([_xl(v) for v in row] + [int(valid)])

    ws = wb.create_sheet("k_space")
    kp = np.asarray(wt.k_proc, dtype=np.float64)
    cols = ["k", "chi_raw", "kw_chi", "window", "f_signal"]
    w_t = float(wt.params.w_target)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi_raw = np.where(kp > 0, wt.chi_weighted / np.power(np.where(kp > 0, kp, 1.0), w_t), np.nan) \
            if w_t != 0 else np.asarray(wt.chi_weighted, dtype=np.float64)
    recon = None
    if iwt is not None:
        cols.append("iwt_recon")
        ik = np.asarray(iwt.k)
        if ik.shape == kp.shape and np.allclose(ik, kp):
            recon = np.asarray(iwt.f_reconstructed, dtype=np.float64)
        else:
            recon = np.interp(kp, ik, iwt.f_reconstructed, left=np.nan, right=np.nan)
    ws.append(cols)
    for j in range(kp.size):
        row = [kp[j], chi_raw[j], wt.chi_weighted[j], wt.window_values[j], wt.f_signal[j]]
        if recon is not None:
            row.append(recon[j])
        ws.append([_xl(float(v)) for v in row])

    if wt.ft is not None:
        ws = wb.create_sheet("R_space")
        ws.append(["R", "FT_mag", "FT_real", "FT_imag"])
        for row in zip(wt.ft.r, wt.ft.magnitude, wt.ft.real, wt.ft.imag):
            ws.append([_xl(float(v)) for v in row])

    ws = wb.create_sheet("Metadata_Resolution")
    ws.append(["key", "value"])
    for key, val in meta.items():
        if key == "resolution":
            continue
        ws.append([key, val if isinstance(val, (str, int, float, bool)) or val is None
                   else json.dumps(val, ensure_ascii=False)])
    ws.append([])
    fields = [f.name for f in dataclasses.fields(ResolutionInfo)]
    ws.append(["resolution_table"] + fields)
    for res in resolution_points or []:
        row_vals = []
        for f in fields:
            v = getattr(res, f)
            if isinstance(v, (float, np.floating)):
                row_vals.append(_xl(float(v)))
            elif isinstance(v, np.generic):
                row_vals.append(v.item())
            else:
                row_vals.append(v)
        ws.append([None] + row_vals)
    return wb


def export_origin_xlsx(wt_result: WTResult, path: str | Path, iwt_result: IWTResult | None = None,
                       mask_coi: bool = False,
                       resolution_points: list[ResolutionInfo] | None = None,
                       normalize: bool = False) -> Path:
    path = Path(path)
    _workbook(wt_result, iwt_result, mask_coi, resolution_points, normalize=normalize).save(path)
    return path


def export_lossless_npz(wt_result: WTResult, path: str | Path) -> Path:
    """Raw complex128 arrays + JSON provenance (bit-exact backup)."""
    path = Path(path)
    arrays = {
        "k": wt_result.k, "r": wt_result.r,
        "w_complex": np.asarray(wt_result.w_complex, dtype=np.complex128),
        "coi_support": wt_result.coi_support, "coi_taper_support": wt_result.coi_taper_support,
        "coi_valid": wt_result.coi_valid, "k_proc": wt_result.k_proc,
        "chi_weighted": wt_result.chi_weighted, "window_values": wt_result.window_values,
        "f_signal": wt_result.f_signal,
        "metadata_json": np.array(json.dumps(build_metadata(wt_result))),
    }
    if wt_result.ft is not None:
        arrays["ft_r"] = wt_result.ft.r
        arrays["ft_complex"] = np.asarray(wt_result.ft.complex_ft, dtype=np.complex128)
    np.savez_compressed(path, **arrays)
    return path if path.suffix == ".npz" else path.with_name(path.name + ".npz")


def export_batch_zip(results_dict: dict[str, WTResult], path: str | Path,
                     iwt_results: dict[str, IWTResult] | None = None, mask_coi: bool = False,
                     resolution_points: dict[str, list[ResolutionInfo]] | None = None,
                     normalize: bool = False) -> Path:
    """Per-sample .xlsx + summary_peaks.csv (COI-valid peaks only) in one ZIP."""
    path = Path(path)
    iwt_results, resolution_points = iwt_results or {}, resolution_points or {}
    summary = io.StringIO()
    sw = csv.writer(summary)
    sw.writerow(["sample", "k_peak", "R_peak", "magnitude", "real", "imag", "phase",
                 "coi_support", "on_boundary", "is_tied", "r_axis_unit"])
    used: set[str] = set()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, wt in results_dict.items():
            safe = re.sub(r"[^\w.-]+", "_", str(name)).strip("_") or "sample"
            base, n = safe, 1
            while safe in used:
                n += 1
                safe = f"{base}_{n}"
            used.add(safe)
            buf = io.BytesIO()
            _workbook(wt, iwt_results.get(name), mask_coi, resolution_points.get(name), normalize=normalize).save(buf)
            zf.writestr(f"{safe}.xlsx", buf.getvalue())
            pk = wt.peak
            if pk is not None and pk.coi_support >= wt.params.coi_threshold:
                sw.writerow([name] + [_s17(v) if isinstance(v, float) else ("" if v is None else v)
                                      for v in (pk.k_peak, pk.r_peak, pk.magnitude, pk.real, pk.imag,
                                                pk.phase, pk.coi_support)]
                            + [int(pk.on_boundary), int(pk.is_tied), wt.r_axis_unit])
        zf.writestr("summary_peaks.csv", summary.getvalue())
    return path
