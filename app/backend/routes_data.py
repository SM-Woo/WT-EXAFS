"""Data ingestion: ASCII preview/upload, .larix/.prj groups, FEFF paths, demos."""

from __future__ import annotations

import dataclasses
import gzip
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from wtexafs import (
    Spectrum,
    is_feff_dat,
    list_athena_prj_groups,
    list_larix_groups,
    load_ascii_spectra,
    load_athena_prj_spectra,
    load_feff_path,
    load_larix_spectra,
    preview_ascii_file,
)

from .schemas import LoadGroupsRequest, jsonable
from .session_store import load_demo_hama, load_demo_two_shell, store

router = APIRouter(prefix="/api/data", tags=["data"])

ASCII_EXT = {".chi", ".xdi", ".txt", ".csv", ".dat"}
PROJECT_EXT = {".larix", ".prj"}


def _safe_name(name: str | None) -> str:
    return Path(name or "upload.dat").name or "upload.dat"


def _ext(name: str) -> str:
    return Path(name).suffix.lower()


def _is_ascii(name: str) -> bool:
    ext = _ext(name)
    return ext in ASCII_EXT or ext.startswith(".chik") or ext == ""


@contextmanager
def _as_file(name: str, data: bytes):
    """Core loaders take paths; keep the original file name (extension hints like .chik3 matter)."""
    with tempfile.TemporaryDirectory(prefix="wtexafs_") as d:
        p = Path(d) / name
        p.write_bytes(data)
        yield p


def _parse_list(raw: str | None, cast=str):
    if raw is None or not raw.strip():
        return None
    raw = raw.strip()
    items = json.loads(raw) if raw.startswith("[") else [x.strip() for x in raw.split(",") if x.strip()]
    return [cast(x) for x in items]


def spectrum_summary(sid: str, s: Spectrum) -> dict:
    md = s.metadata
    finite_k = s.k[np.isfinite(s.k)]
    k_min = float(finite_k.min()) if finite_k.size else None
    k_max = float(finite_k.max()) if finite_k.size else None
    return jsonable({
        "spectrum_id": sid, "name": s.name, "n_points": int(s.k.size),
        "k_min": k_min, "k_max": k_max,
        "w_in": s.w_in, "w_in_source": md.get("w_in_source"),
        "extension_w_hint": md.get("extension_w_hint"), "header_w_hint": md.get("header_w_hint"),
        "group_id": s.group_id, "column_name": s.column_name, "source_path": s.source_path,
        "source_hash": s.source_hash, "format": md.get("format"),
        "axis_quality": s.axis_quality, "warnings": md.get("warnings", []),
    })


def _register(spectra: list[Spectrum], filename: str) -> list[dict]:
    out = []
    for s in spectra:
        s.source_path = filename  # never leak the temp path
        out.append(spectrum_summary(store.add_spectrum(s), s))
    return out


def _load_project(name: str, data: bytes, group_ids: list[str] | None) -> list[Spectrum]:
    loader = load_larix_spectra if _ext(name) == ".larix" else load_athena_prj_spectra
    with _as_file(name, data) as p:
        try:
            return loader(p, group_ids=group_ids)
        except (gzip.BadGzipFile, OSError) as exc:
            raise ValueError(f"Could not read project file {name!r}: {exc}") from exc


@router.post("/preview")
async def preview(file: UploadFile = File(...)):
    name = _safe_name(file.filename)
    if not _is_ascii(name):
        raise HTTPException(415, f"Preview supports ASCII files only, got {name!r}")
    with _as_file(name, await file.read()) as p:
        info = preview_ascii_file(p, max_lines=50)
    info["path"] = name
    info["w_in_hint"] = info.get("extension_w_hint")
    return jsonable(info)


@router.post("/upload")
async def upload(
    file: UploadFile = File(...),
    k_col: int = Form(0),
    y_cols: str | None = Form(None),  # "1,2" or "[1,2]"
    skip_rows: int | None = Form(None),
    w_in: float | None = Form(None),
    group_ids: str | None = Form(None),  # project files: '["g1","g2"]' or "g1,g2"
):
    name, data = _safe_name(file.filename), await file.read()
    if _ext(name) in PROJECT_EXT:
        lister = list_larix_groups if _ext(name) == ".larix" else list_athena_prj_groups
        with _as_file(name, data) as p:
            try:
                groups = lister(p)
            except (gzip.BadGzipFile, OSError) as exc:
                raise ValueError(f"Could not read project file {name!r}: {exc}") from exc
        file_id = store.add_file(name, data)
        gids = _parse_list(group_ids)
        spectra = _register(_load_project(name, data, gids), name) if gids else []
        return jsonable({"kind": "project", "file_id": file_id, "filename": name,
                         "groups": groups, "spectra": spectra})
    if not _is_ascii(name):
        raise HTTPException(415, f"Unsupported file type {name!r}")
    with _as_file(name, data) as p:
        spectra = load_ascii_spectra(p, k_col=k_col, y_cols=_parse_list(y_cols, int),
                                     skip_rows=skip_rows, w_in=w_in)
    return {"kind": "ascii", "filename": name, "spectra": _register(spectra, name)}


@router.post("/load-groups")
def load_groups(req: LoadGroupsRequest):
    """Load groups from a previously uploaded .larix/.prj without re-uploading it."""
    name, data = store.get_file(req.file_id)
    return {"spectra": _register(_load_project(name, data, req.group_ids), name)}


@router.post("/feff")
async def feff(file: UploadFile = File(...)):
    name, data = _safe_name(file.filename), await file.read()
    with _as_file(name, data) as p:
        if not is_feff_dat(p):
            raise HTTPException(400, f"{name!r} is not a feffNNNN.dat file")
        path = load_feff_path(p)
    path = dataclasses.replace(path, source_path=name)
    fid = store.add_feff(path)
    return jsonable({
        "feff_id": fid, "filename": name, "r_eff": path.r_eff, "absorber": path.absorber,
        "scatterer": path.scatterer, "degeneracy": path.degeneracy,
        "feff_version": path.feff_version, "k_min": float(path.k.min()),
        "k_max": float(path.k.max()), "n_points": int(path.k.size),
        "source_hash": path.source_hash, "metadata": path.metadata,
    })


@router.get("/spectra")
def spectra():
    with store._lock:
        items = list(store.spectra.items())
    return {"spectra": [spectrum_summary(sid, s) for sid, s in items]}


@router.post("/demo/two-shell")
def demo_two_shell():
    s = load_demo_two_shell()
    return spectrum_summary(store.add_spectrum(s), s)


@router.post("/demo/hama-test")
def demo_hama():
    s = load_demo_hama()
    return spectrum_summary(store.add_spectrum(s), s)
