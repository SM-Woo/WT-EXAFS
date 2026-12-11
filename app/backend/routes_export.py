"""Downloads built only from cached full-precision results (A4)."""

from __future__ import annotations

import io
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse

from wtexafs import (
    compute_cwt,
    compute_iwt,
    export_batch_zip,
    export_lossless_npz,
    export_origin_matrix_csv,
    export_origin_xlsx,
    export_origin_xyz_csv,
    render_three_panel_figure,
    save_figure,
)

from .routes_compute import resolution_objects
from .schemas import BatchRequest, ExportRequest, FigureRequest, to_params
from .session_store import ComputeEntry, store

router = APIRouter(prefix="/api/export", tags=["export"])

MEDIA = {
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".csv": "text/csv", ".zip": "application/zip", ".npz": "application/octet-stream",
    ".png": "image/png", ".svg": "image/svg+xml", ".pdf": "application/pdf",
}


def _stem(entry: ComputeEntry) -> str:
    with store._lock:
        spec = store.spectra.get(entry.spectrum_id)
        name = spec.name if spec is not None else "wt"
    return (re.sub(r"[^\w.-]+", "_", name).strip("_") or "wt") + f"_{entry.wt.params.wavelet}"


def _content_disposition(filename: str) -> str:
    ascii_fallback = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("_") or "download"
    if not Path(ascii_fallback).suffix:
        ascii_fallback += Path(filename).suffix.lower()
    encoded = quote(filename, safe="")
    return f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded}'


def _download(data: bytes, filename: str, save_dir: str | None = None):
    if save_dir and save_dir.strip():
        try:
            target_dir = Path(save_dir.strip()).expanduser()
            target_dir.mkdir(parents=True, exist_ok=True)
            dest = target_dir / filename
            dest.write_bytes(data)
        except OSError as exc:
            raise ValueError(f"Could not save export to {save_dir!r}: {exc}") from exc
        return JSONResponse({"saved": True, "path": str(dest), "filename": filename, "bytes": len(data)})
    return StreamingResponse(io.BytesIO(data), media_type=MEDIA[Path(filename).suffix.lower()],
                             headers={"Content-Disposition": _content_disposition(filename)})


@router.post("/pick-folder")
def pick_folder():
    """Open a native OS folder selection dialog in an isolated subprocess (thread-safe Tcl)."""
    script = (
        "import tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "print(filedialog.askdirectory(title='Select WT-EXAFS Save Folder') or ''); "
        "root.destroy()"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, timeout=300, check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            raise ValueError(f"Could not open folder dialog: {err}")
        selected = proc.stdout.strip()
        return {"path": selected or None}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not open folder dialog: {exc}") from exc


def _iwt_for(entry: ComputeEntry, want: bool):
    if not want or entry.wt.params.wavelet not in ("morlet", "cauchy"):
        return None
    if entry.iwt is None:
        entry.iwt = compute_iwt(entry.wt)
    return entry.iwt


def _export_file(write, filename: str, companions: bool = False, as_zip: bool = True):
    """Run `write(path)` in a temp dir, return file bytes (or ZIP of it + its .meta.json)."""
    with tempfile.TemporaryDirectory(prefix="wtexafs_") as d:
        out = Path(write(Path(d) / filename))
        if not (companions and as_zip):
            return out.read_bytes(), out.name
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(Path(d).iterdir()):
                zf.write(f, f.name)
        return buf.getvalue(), Path(filename).stem + ".zip"


@router.post("/origin-xlsx")
def origin_xlsx(req: ExportRequest):
    entry = store.get_result(req.compute_id, req.params_hash)
    with store._lock:
        feff = store.feff.get(entry.feff_id) if entry.feff_id else None
    res = resolution_objects(entry.wt, feff, req.resolution_r_points)
    iwt = _iwt_for(entry, req.iwt)
    suf = "_norm" if req.normalize else ""
    data, name = _export_file(
        lambda p: export_origin_xlsx(entry.wt, p, iwt_result=iwt, mask_coi=req.mask_coi,
                                     resolution_points=res, normalize=req.normalize),
        f"{_stem(entry)}{suf}.xlsx")
    return _download(data, name, req.save_dir)


@router.post("/origin-matrix-csv")
def origin_matrix_csv(req: ExportRequest):
    entry = store.get_result(req.compute_id, req.params_hash)
    suf = "_norm" if req.normalize else ""
    data, name = _export_file(
        lambda p: export_origin_matrix_csv(entry.wt, p, component=req.component,
                                           mask_coi=req.mask_coi, normalize=req.normalize),
        f"{_stem(entry)}_matrix_{req.component}{suf}.csv", companions=True, as_zip=req.as_zip)
    return _download(data, name, req.save_dir)


@router.post("/origin-xyz-csv")
def origin_xyz_csv(req: ExportRequest):
    entry = store.get_result(req.compute_id, req.params_hash)
    suf = "_norm" if req.normalize else ""
    data, name = _export_file(
        lambda p: export_origin_xyz_csv(entry.wt, p, mask_coi=req.mask_coi, normalize=req.normalize),
        f"{_stem(entry)}_xyz{suf}.csv", companions=True, as_zip=req.as_zip)
    return _download(data, name, req.save_dir)


@router.post("/npz")
def npz(req: ExportRequest):
    entry = store.get_result(req.compute_id, req.params_hash)
    data, name = _export_file(lambda p: export_lossless_npz(entry.wt, p), f"{_stem(entry)}.npz")
    return _download(data, name, req.save_dir)


@router.post("/batch-zip")
def batch_zip(req: BatchRequest):
    params, feff = to_params(req), store.get_feff(req.feff_id)
    results = {}
    for sid in req.spectrum_ids:
        s = store.get_spectrum(sid)
        key = s.name if s.name not in results else f"{s.name}_{sid}"
        results[key] = compute_cwt(s, params, feff)
    suf = "_norm" if req.normalize else ""
    data, name = _export_file(lambda p: export_batch_zip(results, p, mask_coi=req.mask_coi, normalize=req.normalize),
                              f"wt_batch_{params.wavelet}{suf}.zip")
    return _download(data, name, req.save_dir)


@router.post("/figure")
def figure(req: FigureRequest):
    entry = store.get_result(req.compute_id, req.params_hash)
    with store._lock:
        feff = store.feff.get(entry.feff_id) if entry.feff_id else None
    fig = render_three_panel_figure(
        entry.wt, iwt_result=_iwt_for(entry, req.iwt),
        resolutions=resolution_objects(entry.wt, feff, req.resolution_r_points),
        component=req.component, show_coi=req.show_coi, show_contours=req.show_contours,
        show_nyquist=req.show_nyquist, use_fwhm=req.use_fwhm, cmap=req.cmap, dpi=req.dpi,
        mask_coi=req.mask_coi)
    data, name = _export_file(lambda p: save_figure(fig, p, dpi=req.dpi),
                              f"{_stem(entry)}_figure.{req.format}")
    return _download(data, name, req.save_dir)
