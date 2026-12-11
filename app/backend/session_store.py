"""Thread-safe in-memory session cache (A4: exports/ROI locked to full-precision results)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from fastapi import HTTPException

from wtexafs import (
    FeffPath,
    IWTResult,
    Spectrum,
    WTParams,
    WTResult,
    load_ascii_spectra,
    make_two_shell_exafs,
)

from . import REPO_ROOT

HAMA_TEST_SPECTRUM = REPO_ROOT / "Reference tool" / "HAMA_WT-EXAFS" / "testSpectrum.TXT"
MAX_RESULTS = 32  # ponytail: LRU cap on cached full-precision WT results; raise if users juggle more


def params_hash(params: WTParams, spectrum_id: str, feff_id: str | None) -> str:
    blob = json.dumps({"params": dataclasses.asdict(params), "spectrum_id": spectrum_id,
                       "feff_id": feff_id}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


@dataclass
class ComputeEntry:
    wt: WTResult
    params_hash: str
    spectrum_id: str
    feff_id: str | None
    iwt: IWTResult | None = None
    extra: dict = field(default_factory=dict)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class SessionStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.spectra: dict[str, Spectrum] = {}
        self.feff: dict[str, FeffPath] = {}
        self.files: dict[str, tuple[str, bytes]] = {}  # project files kept for later group picks
        self.results: OrderedDict[str, ComputeEntry] = OrderedDict()

    # --- spectra / feff / files
    def add_spectrum(self, s: Spectrum) -> str:
        sid = _new_id("spec")
        with self._lock:
            self.spectra[sid] = s
        return sid

    def get_spectrum(self, sid: str) -> Spectrum:
        with self._lock:
            if sid not in self.spectra:
                raise HTTPException(404, f"Unknown spectrum_id {sid!r}")
            return self.spectra[sid]

    def add_feff(self, p: FeffPath) -> str:
        fid = _new_id("feff")
        with self._lock:
            self.feff[fid] = p
        return fid

    def get_feff(self, fid: str | None) -> FeffPath | None:
        if fid is None:
            return None
        with self._lock:
            if fid not in self.feff:
                raise HTTPException(404, f"Unknown feff_id {fid!r}")
            return self.feff[fid]

    def add_file(self, name: str, data: bytes) -> str:
        fid = _new_id("file")
        with self._lock:
            self.files[fid] = (name, data)
        return fid

    def get_file(self, fid: str) -> tuple[str, bytes]:
        with self._lock:
            if fid not in self.files:
                raise HTTPException(404, f"Unknown file_id {fid!r}")
            return self.files[fid]

    # --- full-precision results
    def add_result(self, entry: ComputeEntry) -> str:
        cid = _new_id("wt")
        with self._lock:
            self.results[cid] = entry
            while len(self.results) > MAX_RESULTS:
                self.results.popitem(last=False)
        return cid

    def get_result(self, cid: str, phash: str | None = None) -> ComputeEntry:
        with self._lock:
            entry = self.results.get(cid)
            if entry is None:
                raise HTTPException(404, f"Unknown or expired compute_id {cid!r} (preview results "
                                         "are never exportable; recompute with preview=false)")
            if phash is not None and phash != entry.params_hash:
                raise HTTPException(409, "params_hash does not match the cached full-precision result")
            self.results.move_to_end(cid)
            return entry


store = SessionStore()


def load_demo_two_shell() -> Spectrum:
    s = make_two_shell_exafs(name="demo: two-shell synthetic")
    s.metadata["demo"] = "two-shell"
    return s


def load_demo_hama() -> Spectrum:
    if not HAMA_TEST_SPECTRUM.exists():
        raise HTTPException(404, "HAMA testSpectrum.TXT not found under 'Reference tool/'")
    (s,) = load_ascii_spectra(HAMA_TEST_SPECTRUM)
    s.name = "demo: HAMA testSpectrum"
    s.metadata["demo"] = "hama-test"
    return s
