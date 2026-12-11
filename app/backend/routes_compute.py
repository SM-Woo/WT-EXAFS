"""WT / iWT / resolution compute endpoints."""

from __future__ import annotations

import base64
import dataclasses
import math
import time

import numpy as np
from fastapi import APIRouter

from wtexafs import FeffPath, WTResult, compute_cwt, compute_iwt, compute_resolution

from .schemas import ROI, ComputeWTRequest, IWTRequest, ResolutionRequest, jsonable, to_params
from .session_store import ComputeEntry, params_hash, store

router = APIRouter(prefix="/api/compute", tags=["compute"])

PREVIEW_MAX_K, PREVIEW_MAX_R = 160, 80


def _resolve(wt: WTResult, feff: FeffPath | None, r_points: list[float]):
    """(source, r, ResolutionInfo | ValueError) at the peak (first) and each requested R'."""
    b = wt.peak.k_peak if wt.peak else None
    pts = ([("peak", wt.peak.r_peak)] if wt.peak else []) + [("user", float(r)) for r in r_points]
    for source, r in pts:
        try:
            yield source, r, compute_resolution(r, wt.params, feff, b=b)
        except ValueError as exc:
            yield source, r, exc


def resolutions_for(wt: WTResult, feff: FeffPath | None, r_points: list[float]) -> list[dict]:
    return [{"source": s, "r_coord": r, "error": str(i)} if isinstance(i, ValueError)
            else {"source": s, **jsonable(i)} for s, r, i in _resolve(wt, feff, r_points)]


def resolution_objects(wt: WTResult, feff: FeffPath | None, r_points: list[float]):
    return [i for _, _, i in _resolve(wt, feff, r_points) if not isinstance(i, ValueError)]


def _b64_f32(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")


def _b64_u8(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode("ascii")


@router.post("/wt")
def compute_wt(req: ComputeWTRequest):
    params = to_params(req)
    feff = store.get_feff(req.feff_id)
    compute_params = (
        dataclasses.replace(params, n_r=min(params.n_r, 64))
        if req.preview and params.n_r > 64
        else params
    )
    t0 = time.perf_counter()
    wt = compute_cwt(store.get_spectrum(req.spectrum_id), compute_params, feff)
    elapsed = (time.perf_counter() - t0) * 1e3
    phash = params_hash(params, req.spectrum_id, req.feff_id)
    resolutions = resolutions_for(wt, feff, req.resolution_r_points)

    if req.preview:  # never registered -> never exportable (A4)
        sk = max(1, math.ceil(wt.k.size / PREVIEW_MAX_K))
        sr = max(1, math.ceil(wt.r.size / PREVIEW_MAX_R))
        cid, rows, cols = None, slice(None, None, sr), slice(None, None, sk)
    else:
        cid = store.add_result(ComputeEntry(wt, phash, req.spectrum_id, req.feff_id))
        rows = cols = slice(None)

    w = wt.w_complex[rows, cols]
    ft = wt.ft
    k_out = wt.k[cols]
    r_out = wt.r[rows]
    base_payload = {
        "compute_id": cid, "params_hash": phash, "request_seq": req.request_seq,
        "is_preview": req.preview, "compact": req.compact, "elapsed_ms": elapsed,
        "n_r": int(r_out.size), "n_k": int(k_out.size),
        "k": jsonable(k_out), "r": jsonable(r_out),
        "k_proc": jsonable(wt.k_proc), "chi_weighted": jsonable(wt.chi_weighted),
        "window_values": jsonable(wt.window_values), "f_signal": jsonable(wt.f_signal),
        "ft": None if ft is None else {"r": jsonable(ft.r), "magnitude": jsonable(ft.magnitude),
                                       "real": jsonable(ft.real), "imag": jsonable(ft.imag)},
        "peak": jsonable(wt.peak), "r_nyquist": jsonable(wt.r_nyquist),
        "delta_r_range": jsonable(wt.delta_r_range), "r_axis_unit": wt.r_axis_unit,
        "r_axis_label": wt.r_axis_label, "resolutions": resolutions,
        "provenance": {} if req.preview else jsonable(wt.provenance),
    }
    if req.compact:
        base_payload.update({
            "magnitude_b64": _b64_f32(np.abs(w)),
            "real_b64": _b64_f32(w.real),
            "imag_b64": _b64_f32(w.imag),
            "phase_b64": _b64_f32(wt.phase()[rows, cols]),
            "coi_support_b64": _b64_f32(wt.coi_support[rows, cols]),
            "coi_valid_b64": _b64_u8(wt.coi_valid[rows, cols]),
        })
        return base_payload

    base_payload.update({
        "magnitude": jsonable(np.abs(w)), "real": jsonable(w.real), "imag": jsonable(w.imag),
        "phase": jsonable(wt.phase()[rows, cols]),
        "coi_support": jsonable(wt.coi_support[rows, cols]),
        "coi_valid": jsonable(wt.coi_valid[rows, cols]),
    })
    return base_payload


def roi_mask(roi: ROI, k: np.ndarray, r: np.ndarray) -> np.ndarray:
    """1 inside the ROI, raised-cosine roll-off to 0 over `taper_width` (fraction of half-axes)."""
    kc, rc = (roi.k_min + roi.k_max) / 2, (roi.r_min + roi.r_max) / 2
    ak, ar = (roi.k_max - roi.k_min) / 2, (roi.r_max - roi.r_min) / 2
    if ak <= 0 or ar <= 0:
        raise ValueError("ROI requires k_max > k_min and r_max > r_min")
    dk = np.abs(k[None, :] - kc) / ak
    dr = np.abs(r[:, None] - rc) / ar
    d = np.maximum(dk, dr) if roi.shape == "rect" else np.hypot(dk, dr)
    if roi.taper_width == 0:
        return (d <= 1).astype(float)
    t = np.clip((d - 1) / roi.taper_width, 0, 1)
    return 0.5 * (1 + np.cos(np.pi * t))


@router.post("/iwt")
def iwt(req: IWTRequest):
    entry = store.get_result(req.compute_id, req.params_hash)
    wt = entry.wt
    mask = None if req.roi is None else roi_mask(req.roi, wt.k, wt.r)
    res = compute_iwt(wt, mask)
    entry.iwt = res
    return jsonable({
        "compute_id": req.compute_id, "params_hash": entry.params_hash,
        "k": res.k, "f_target": res.f_target, "f_reconstructed": res.f_reconstructed,
        "residual": res.residual, "r_sq": res.r_sq, "nrmse": res.nrmse,
        "c_plus": res.c_plus, "c_minus": res.c_minus, "roi_applied": res.roi_applied,
        "warnings": list(res.warnings),
    })


@router.post("/resolution")
def resolution(req: ResolutionRequest):
    info = compute_resolution(req.r_coord, to_params(req), store.get_feff(req.feff_id), b=req.b)
    return jsonable(info)
