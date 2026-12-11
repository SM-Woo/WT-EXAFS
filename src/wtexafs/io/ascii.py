"""ASCII k-space loaders (Athena .chi/.chik*, .xdi, .txt/.csv/.dat) with w_in tracking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wtexafs.models import AxisQuality, FloatArray, Spectrum

COMMENT_CHARS = ("#", "%", "!", ";")
MIN_POINTS = 8
_EXT_WEIGHT = {".chi": 0.0, ".chik": 1.0, ".chik1": 1.0, ".chik2": 2.0, ".chik3": 3.0}
_ENERGY_NAMES = {"energy", "e", "en", "ene", "monochromator.energy", "mono.energy", "energy_ev"}


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- axis quality
def assess_axis_quality(k: FloatArray, rtol: float = 1e-3, gap_factor: float = 2.5) -> AxisQuality:
    """Diagnose a k-grid. Never sorts or merges: problems are reported, not repaired."""
    k = np.asarray(k, dtype=np.float64).ravel()
    n = int(k.size)
    finite = np.isfinite(k)
    has_non_finite = bool(n and not finite.all())
    kf = k[finite]
    warnings: list[str] = []
    if has_non_finite:
        warnings.append(f"{int((~finite).sum())} non-finite k value(s) (NaN/Inf) present.")
    if kf.size == 0:
        nan = float("nan")
        return AxisQuality(n, nan, nan, nan, nan, nan, nan, False, has_non_finite, False, 0,
                           (), tuple(warnings + ["No finite k values."]))

    d = np.diff(kf)
    monotonic = bool(np.all(d > 0.0))
    duplicate_count = int(kf.size - np.unique(kf).size)
    dpos = d[d > 0.0]
    if dpos.size:
        dk_median, dk_min, dk_max = float(np.median(dpos)), float(dpos.min()), float(dpos.max())
        max_dev = float(np.max(np.abs(dpos - dk_median)) / dk_median)
    else:
        dk_median = dk_min = dk_max = max_dev = float("nan")
    is_uniform = bool(monotonic and not has_non_finite and dpos.size and max_dev <= rtol)
    gaps = tuple(int(j) for j in np.flatnonzero(d > gap_factor * dk_median)) if dpos.size else ()

    if not monotonic:
        n_dec = int(np.sum(d < 0.0))
        if n_dec:
            warnings.append(
                f"k is not monotonically increasing ({n_dec} decrease(s)); possibly concatenated "
                "multi-scan data. Data were NOT sorted or merged — split the scans explicitly."
            )
    if duplicate_count:
        warnings.append(f"{duplicate_count} duplicate k value(s); not merged.")
    if dpos.size and not is_uniform and monotonic:
        warnings.append(
            f"Non-uniform k-grid: dk median={dk_median:.6g}, min={dk_min:.6g}, max={dk_max:.6g} "
            f"(max relative deviation {max_dev:.3g}). Use resampling or nonuniform_direct."
        )
    if gaps:
        warnings.append(f"{len(gaps)} large gap(s) > {gap_factor}x median dk after indices {list(gaps)[:10]}.")
    if kf.size < MIN_POINTS:
        warnings.append(f"Only {kf.size} finite points (< {MIN_POINTS}).")
    if kf.min() < 0.0:
        warnings.append("Negative k values present.")
    return AxisQuality(
        n_points=n, k_min=float(kf.min()), k_max=float(kf.max()), dk_median=dk_median,
        dk_min=dk_min, dk_max=dk_max, max_relative_dk_dev=max_dev, is_uniform=is_uniform,
        has_non_finite=has_non_finite, is_monotonic_increasing=monotonic,
        duplicate_count=duplicate_count, large_gap_indices=gaps, warnings=tuple(warnings),
    )


# --------------------------------------------------------------------------- parsing
@dataclass
class _Parsed:
    lines: list[str]
    delimiter: str | None
    data: np.ndarray
    column_names: list[str]
    names_from_header: bool
    comments: list[str]
    first_data_line: int
    skipped_rows: int
    is_xdi: bool = False
    xdi_columns: dict[int, tuple[str, str]] = field(default_factory=dict)


def _detect_delimiter(line: str) -> str | None:
    for d in (",", ";", "\t"):
        if d in line:
            return d
    return None


def _split(line: str, delim: str | None) -> list[str]:
    return [t.strip() for t in line.split(delim)] if delim else line.split()


def _to_floats(tokens: list[str]) -> list[float] | None:
    # Strip trailing empty token from trailing delimiter (e.g. "1.0,2.0,")
    trimmed = list(tokens)
    while trimmed and trimmed[-1] == "":
        trimmed.pop()
    if not trimmed:
        return None
    out = []
    has_numeric = False
    for t in trimmed:
        if t == "":
            out.append(float("nan"))
            continue
        try:
            out.append(float(t.replace("D", "E").replace("d", "e")))
            has_numeric = True
        except ValueError:
            return None
    return out if has_numeric else None


def _parse(path: str | Path, skip_rows: int | None = None) -> _Parsed:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    comments: list[str] = []
    header_candidate_raw: str | None = None
    rows: list[list[float]] = []
    delim: str | None = None
    first_data = -1
    skipped = 0
    start = int(skip_rows or 0)
    comments.extend(ln.strip().lstrip("".join(COMMENT_CHARS)) for ln in lines[:start])
    is_xdi = bool(lines) and lines[0].strip().upper().startswith("# XDI/")
    xdi_cols: dict[int, tuple[str, str]] = {}

    for idx in range(start, len(lines)):
        s = lines[idx].strip()
        if not s:
            continue
        if s.startswith(COMMENT_CHARS):
            body = s.lstrip("".join(COMMENT_CHARS)).strip()
            if rows:
                continue  # trailing comments
            comments.append(body)
            m = re.match(r"column\.(\d+)\s*:\s*(\S+)\s*(.*)$", body, re.I)
            if is_xdi and m:
                xdi_cols[int(m.group(1))] = (m.group(2), m.group(3).strip())
            continue
        # Only lock delimiter once the first valid numeric data row is parsed
        cand_delim = _detect_delimiter(s) if not rows else delim
        vals = _to_floats(_split(s, cand_delim))
        if vals is None and not rows and cand_delim is not None:
            cand_delim = None
            vals = _to_floats(_split(s, None))
        if vals is None:
            if rows:
                skipped += 1
            else:
                header_candidate_raw = s
            continue
        if not rows:
            delim = cand_delim
            first_data = idx
        elif len(vals) != len(rows[0]):
            skipped += 1
            continue
        rows.append(vals)

    if not rows:
        raise ValueError(f"No numeric data rows found in {Path(path).name}.")
    data = np.asarray(rows, dtype=np.float64)
    ncol = data.shape[1]

    header_candidate = _split(header_candidate_raw, delim) if header_candidate_raw is not None else None
    if header_candidate is not None:
        while header_candidate and header_candidate[-1] == "":
            header_candidate.pop()

    names: list[str] | None = None
    if is_xdi and xdi_cols:
        names = [xdi_cols.get(i + 1, (f"col{i}", ""))[0] for i in range(ncol)]
    elif header_candidate and len(header_candidate) == ncol:
        names = header_candidate
    else:
        for c in reversed(comments):
            toks = _split(c, delim) if delim else c.split()
            if len(toks) == ncol and _to_floats(toks) is None and not re.search(r"[:=]", c):
                names = toks
                break
    from_header = names is not None
    if names is None:
        names = [f"col{i}" for i in range(ncol)]
    return _Parsed(lines, delim, data, names, from_header, comments, first_data, skipped,
                   is_xdi, xdi_cols)


def _weight_from_name(name: str) -> tuple[float | None, bool]:
    """Return (w, is_explicit_weighted_pattern). Bare 'chi' -> (0.0, False)."""
    n = name.lower().replace(" ", "").replace("χ", "chi")
    for pat in (r"k\^?\*?(\d+(?:\.\d+)?)\*?chi", r"chi(?:\(k\))?\*?k\^?(\d+(?:\.\d+)?)", r"^chik(\d)$"):
        m = re.search(pat, n)
        if m:
            return float(m.group(1)), True
    if re.fullmatch(r"(?:k\*?chi(?:\(k\))?|chi(?:\(k\))?\*?k|chik)", n):
        return 1.0, True
    if re.fullmatch(r"chi(\(k\))?", n):
        return 0.0, False
    return None, False


def _is_energy_column(name: str, unit: str = "") -> bool:
    n = name.lower().strip()
    return n in _ENERGY_NAMES or n.startswith("energy") or unit.strip().lower() in {"ev", "kev"}


def preview_ascii_file(path: str | Path, max_lines: int = 50) -> dict:
    """Return raw head lines plus auto-detected layout (for a column-selection UI)."""
    p = _parse(path)
    k_guess = 0
    for i, nm in enumerate(p.column_names):
        if nm.lower() in {"k", "wavenumber"}:
            k_guess = i
            break
    return {
        "path": str(path),
        "lines": p.lines[:max_lines],
        "delimiter": p.delimiter,
        "column_names": p.column_names,
        "names_from_header": p.names_from_header,
        "n_columns": int(p.data.shape[1]),
        "n_data_rows": int(p.data.shape[0]),
        "first_data_line": p.first_data_line,
        "skipped_rows": p.skipped_rows,
        "is_xdi": p.is_xdi,
        "xdi_columns": {i: {"name": n, "units": u} for i, (n, u) in p.xdi_columns.items()},
        "suggested_k_col": k_guess,
        "extension_w_hint": _EXT_WEIGHT.get(Path(path).suffix.lower()),
    }


def load_ascii_spectra(
    path: str | Path,
    k_col: int = 0,
    y_cols: list[int] | None = None,
    skip_rows: int | None = None,
    w_in: float | None = None,
) -> list[Spectrum]:
    """Load one Spectrum per y column. Data are never sorted/merged; see axis_quality.

    w_in precedence: explicit argument > weighted column header (e.g. ``chi*k^2``) >
    file extension hint (``.chik3``) > bare ``chi`` header > default 0.
    """
    path = Path(path)
    p = _parse(path, skip_rows)
    ncol = p.data.shape[1]
    if not 0 <= k_col < ncol:
        raise ValueError(f"k_col={k_col} out of range for {ncol} column(s).")
    k_name = p.column_names[k_col]
    k_unit = p.xdi_columns.get(k_col + 1, ("", ""))[1] if p.is_xdi else ""
    if _is_energy_column(k_name, k_unit):
        raise ValueError(
            f"Column {k_col} ('{k_name}' {k_unit}) of {path.name} is energy, not k (Å^-1). "
            "wtexafs does not perform background removal (AUTOBK): extract chi(k) in "
            "Larix/Athena first and load the exported k-space file."
        )
    if y_cols is None:
        y_cols = [i for i in range(ncol) if i != k_col]
        chi_like = [i for i in y_cols if _weight_from_name(p.column_names[i])[0] is not None]
        if p.names_from_header and chi_like:
            y_cols = chi_like
    if not y_cols:
        raise ValueError(f"{path.name} has no y column besides k.")
    for c in y_cols:
        if not 0 <= c < ncol or c == k_col:
            raise ValueError(f"Invalid y column {c}.")

    digest = file_sha256(path)
    k = p.data[:, k_col].copy()
    quality = assess_axis_quality(k)
    ext_w = _EXT_WEIGHT.get(path.suffix.lower())
    out: list[Spectrum] = []
    for c in y_cols:
        name = p.column_names[c]
        hdr_w, explicit_pattern = _weight_from_name(name) if p.names_from_header else (None, False)
        warns: list[str] = []
        if w_in is not None:
            w, src = float(w_in), "explicit"
        elif hdr_w is not None and explicit_pattern:
            w, src = hdr_w, "header"
        elif ext_w is not None and ext_w != 0.0:
            w, src = ext_w, "extension_hint"
            warns.append(f"w_in={ext_w:g} inferred only from file extension '{path.suffix}'; "
                         "pass w_in explicitly to confirm.")
            if hdr_w is not None:
                warns.append(f"Header column '{name}' suggests w_in={hdr_w:g}; extension used.")
        elif hdr_w is not None:
            w, src = hdr_w, "header"
        else:
            w, src = 0.0, "default"
            warns.append("k-weight of input unknown; assumed w_in=0 (pass w_in explicitly).")
        y = p.data[:, c].copy()
        if not np.all(np.isfinite(y)):
            warns.append(f"{int((~np.isfinite(y)).sum())} non-finite y value(s).")
        out.append(Spectrum(
            k=k.copy(), y=y, w_in=w,
            name=f"{path.stem}:{name}" if len(y_cols) > 1 else path.stem,
            source_path=str(path), source_hash=digest, column_name=name,
            axis_quality=quality,
            metadata={
                "format": "xdi" if p.is_xdi else path.suffix.lower().lstrip(".") or "ascii",
                "w_in_source": src, "extension_w_hint": ext_w, "header_w_hint": hdr_w,
                "k_col": k_col, "y_col": c, "column_names": p.column_names,
                "delimiter": p.delimiter, "skipped_rows": p.skipped_rows,
                "header_comments": p.comments[:200], "warnings": warns + list(quality.warnings),
            },
        ))
    return out
