"""Parser for FEFF6/8/9/10 ``feffNNNN.dat`` scattering-path files."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from wtexafs.io.ascii import file_sha256
from wtexafs.models import FeffPath

_TABLE_MARK = "real[2*phc]"
_COLUMNS = ("k", "real_2phc", "mag_feff", "phase_feff", "red_factor", "lam", "real_p")


def is_feff_dat(path: str | Path, max_lines: int = 200) -> bool:
    """True if the header carries FEFF path signatures (not just any .dat file)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            head = [next(fh, "") for _ in range(max_lines)]
    except OSError:
        return False
    text = "".join(head).lower()
    return _TABLE_MARK in text and "nleg" in text and "reff" in text


def load_feff_path(path: str | Path) -> FeffPath:
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        t_idx = next(i for i, ln in enumerate(lines) if _TABLE_MARK in ln.lower())
    except StopIteration:
        raise ValueError(f"{path.name} is not a feffNNNN.dat file (no '{_TABLE_MARK}' table header).")
    header = lines[:t_idx]

    version = "unknown"
    for ln in header:
        m = re.search(r"feff\s*([0-9][\w.]*)", ln, re.I)
        if m:
            version = m.group(1)
            break

    nleg = deg = reff = None
    atoms_start = None
    for i, ln in enumerate(header):
        if "nleg" in ln.lower() and "reff" in ln.lower():
            prefix = re.split(r"nleg", ln, maxsplit=1, flags=re.I)[0]
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eEdD][-+]?\d+)?", prefix)
            if len(nums) < 3:
                raise ValueError(f"Malformed nleg/deg/reff line in {path.name}: {ln!r}")
            nleg, deg, reff = int(float(nums[0])), float(nums[1]), float(nums[2])
            atoms_start = i + 1
    if reff is None:
        raise ValueError(f"{path.name}: nleg/deg/reff line not found in header.")

    atoms: list[str] = []
    for ln in header[atoms_start:]:
        toks = ln.split()
        if len(toks) >= 5 and re.fullmatch(r"[-+]?\d*\.?\d+", toks[0]):
            # FEFF6: x y z pot at# label ... ; FEFF8/9/10: x y z ipot label rleg ...
            if len(toks) >= 6 and re.fullmatch(r"[-+]?\d+", toks[4]):
                atoms.append(toks[5])
            elif re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", toks[4]):
                atoms.append(toks[4])
            elif len(toks) >= 6:
                atoms.append(toks[5])

    rows = []
    for ln in lines[t_idx + 1:]:
        toks = ln.replace("D", "E").replace("d", "e").split()
        if not toks:
            continue
        try:
            vals = [float(t) for t in toks[:7]]
        except ValueError:
            break
        if len(vals) < 7:
            raise ValueError(f"{path.name}: expected 7 table columns, got {len(vals)}: {ln!r}")
        rows.append(vals)
    if len(rows) < 2:
        raise ValueError(f"{path.name}: FEFF table has fewer than 2 rows.")
    tab = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(tab)):
        raise ValueError(f"{path.name}: non-finite values in FEFF table.")
    if not np.all(np.diff(tab[:, 0]) > 0):
        raise ValueError(f"{path.name}: k column is not strictly increasing.")

    cols = {name: tab[:, j].copy() for j, name in enumerate(_COLUMNS)}
    return FeffPath(
        **cols, r_eff=reff, degeneracy=deg, feff_version=version,
        absorber=atoms[0] if atoms else "", scatterer=atoms[1] if len(atoms) > 1 else "",
        source_path=str(path), source_hash=file_sha256(path),
        metadata={"nleg": nleg, "atoms": atoms, "k_range": (float(tab[0, 0]), float(tab[-1, 0])),
                  "title": header[0].strip() if header else "", "n_points": int(tab.shape[0])},
    )
