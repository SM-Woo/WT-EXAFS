"""Defensive, dependency-free readers for Larix ``.larix`` sessions and Athena ``.prj`` projects.

Neither reader performs background removal: groups holding only mu(E) are reported with
actionable guidance to extract chi(k) in Larix/Athena first.
"""

from __future__ import annotations

import base64
import gzip
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from numpy.lib import format as npformat

from wtexafs.io.ascii import assess_axis_quality, file_sha256
from wtexafs.models import Spectrum

MU_ONLY_GUIDANCE = (
    "contains only mu(E) (no chi(k)). wtexafs does not perform background removal (AUTOBK): "
    "open the file in Larix/Athena, run background subtraction to obtain chi(k), then save "
    "the session/project again or export chi(k) as .chi/.xdi."
)
_LABEL_KEYS = ("label", "__name__", "groupname", "filename", "name")


def _read_maybe_gzip(path: str | Path) -> bytes:
    raw = Path(path).read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


# --------------------------------------------------------------------------- Larix
def _decode_b64ndarray(dct: dict) -> np.ndarray:
    dtype = npformat.descr_to_dtype(dct["dtype"])
    arr = np.frombuffer(base64.b64decode(dct["value"]), dtype=dtype).copy()
    shape = dct.get("shape")
    if shape is not None:
        arr = arr.reshape(shape)
    return arr


def _decode_array(obj: dict) -> np.ndarray:
    dtype = np.dtype(obj.get("__dtype__", obj.get("dtype", "float64")))
    shape = obj.get("__shape__", obj.get("shape"))
    val = obj.get("value", obj.get("__b64__", obj.get("data")))
    if isinstance(val, str):
        arr = np.frombuffer(base64.b64decode(val), dtype=dtype).copy()
    else:
        if str(dtype).startswith("complex") and isinstance(val, list) and len(val) == 2 and isinstance(val[0], list):
            arr = np.asarray(val[0], dtype=np.float64) + 1j * np.asarray(val[1], dtype=np.float64)
        else:
            arr = np.asarray(val)
            imag = obj.get("imag")
            if imag is not None:
                arr = arr + 1j * np.asarray(imag)
            arr = arr.astype(dtype, copy=False) if arr.dtype.kind in "biufc" else arr
    if shape is not None and arr.size == int(np.prod(shape)):
        arr = arr.reshape(shape)
    return arr


def _npjson_hook(dct: dict) -> Any:
    tname = dct.get("_type_")
    if tname == "b64ndarray":
        return _decode_b64ndarray(dct)
    if tname == "complex" and isinstance(dct.get("value"), (list, tuple)) and len(dct["value"]) == 2:
        return complex(dct["value"][0], dct["value"][1])
    if tname in {"tuple", "namedtuple"} and "value" in dct:
        return list(dct["value"])
    return dct


def _decode(obj: Any) -> Any:
    """Decode Larch JSON encodings (``__class__`` / ``_type_`` / ``b64ndarray``) recursively."""
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    if obj.get("_type_") == "b64ndarray":
        return _decode_b64ndarray(obj)
    cls = str(obj.get("__class__", ""))
    if cls == "b64ndarray" and "__value__" in obj:
        raw_val = obj["__value__"]
        inner = json.loads(raw_val, object_hook=_npjson_hook) if isinstance(raw_val, str) else _decode(raw_val)
        return inner
    if cls.lower() in {"array", "ndarray"}:
        return _decode_array(obj)
    if cls in {"List", "Tuple", "NamedTuple"} and "value" in obj:
        return [_decode(v) for v in obj["value"]]
    if cls in {"Dict", "dict"}:
        if isinstance(obj.get("value"), dict) and len(obj) == 2:
            return {k: _decode(v) for k, v in obj["value"].items()}
        return {k: _decode(v) for k, v in obj.items() if k != "__class__"}
    out: dict = {}
    if isinstance(obj.get("value"), dict) and cls:
        out.update({k: _decode(v) for k, v in obj["value"].items()})
    out.update({k: _decode(v) for k, v in obj.items() if k != "value" or not cls})
    return out


def _parse_larix_session_text(text: str) -> dict[str, Any]:
    """Parse real Larch ``##LARIX:`` sectioned session text into decoded symbols dict."""
    lines = text.splitlines()
    symbols: dict[str, Any] = {}
    section = "_unknown_"
    symname: str | None = None
    for line in lines[1:]:
        if line.startswith("##<"):
            sec = line.replace("##<", "").replace(">", "").strip().lower()
            if ":" in sec:
                sec = sec.split(":", 1)[0].strip()
            section = "_unknown_" if sec.startswith("/") else sec
            symname = None
        elif section == "symbols":
            if line.startswith("<:") and line.endswith(":>"):
                symname = line[2:-2]
            elif symname and line.strip():
                try:
                    raw_obj = json.loads(line, object_hook=_npjson_hook)
                    symbols[symname] = _decode(raw_obj)
                except Exception:
                    continue
    # Attach display labels from _xasgroups (maps label -> symname)
    xasgroups = symbols.get("_xasgroups")
    if isinstance(xasgroups, dict):
        for disp_label, gname in xasgroups.items():
            if isinstance(gname, str) and isinstance(symbols.get(gname), dict):
                symbols[gname].setdefault("label", disp_label)
    return symbols


def _numeric_1d(v: Any) -> np.ndarray | None:
    if isinstance(v, np.ndarray) and v.ndim == 1 and v.size > 1 and v.dtype.kind in "iuf":
        return v.astype(np.float64)
    if (
        isinstance(v, list)
        and len(v) > 1
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
    ):
        return np.asarray(v, dtype=np.float64)
    return None


def _walk_groups(obj: Any, path: str, found: list[tuple[str, dict]]) -> None:
    if isinstance(obj, dict):
        arrays = {k for k, v in obj.items() if _numeric_1d(v) is not None}
        if {"k", "chi"} <= arrays or "energy" in arrays:
            found.append((path or "root", obj))
            return  # do not double-count nested sub-groups inside an XAS group
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                _walk_groups(v, f"{path}/{k}" if path else str(k), found)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk_groups(v, f"{path}[{i}]", found)


def _larix_groups(path: str | Path) -> list[tuple[str, dict]]:
    data = _read_maybe_gzip(path)
    text = data.decode("utf-8", errors="replace")
    if text.lstrip().startswith("##LARIX:"):
        symbols = _parse_larix_session_text(text)
        found: list[tuple[str, dict]] = []
        # Preserve _xasgroups order when present
        xasgroups = symbols.get("_xasgroups")
        seen: set[str] = set()
        if isinstance(xasgroups, dict):
            for _label_key, gname in xasgroups.items():
                if isinstance(gname, str) and isinstance(symbols.get(gname), dict):
                    g = symbols[gname]
                    arrays = {k for k, v in g.items() if _numeric_1d(v) is not None}
                    if {"k", "chi"} <= arrays or "energy" in arrays:
                        found.append((gname, g))
                        seen.add(gname)
        for symname, val in symbols.items():
            if symname in seen or symname.startswith("_"):
                continue
            if isinstance(val, dict):
                arrays = {k for k, v in val.items() if _numeric_1d(v) is not None}
                if {"k", "chi"} <= arrays or "energy" in arrays:
                    found.append((symname, val))
        return found
    try:
        doc = json.loads(text, object_hook=_npjson_hook)
    except json.JSONDecodeError:
        # Some sessions store one JSON document per line.
        doc = [json.loads(ln, object_hook=_npjson_hook) for ln in text.splitlines() if ln.strip()]
    found = []
    _walk_groups(_decode(doc), "", found)
    return found


def _label(g: dict, gid: str) -> str:
    for key in _LABEL_KEYS:
        if isinstance(g.get(key), str) and g[key]:
            return g[key]
    return gid


def _summary(gid: str, g: dict) -> dict:
    arrays = sorted(k for k, v in g.items() if _numeric_1d(v) is not None)
    return {"group_id": gid, "label": _label(g, gid), "has_k": "k" in arrays,
            "has_chi": "chi" in arrays and "k" in arrays,
            "has_mu": "mu" in arrays, "arrays": arrays}


def list_larix_groups(path: str | Path) -> list[dict]:
    """List groups in a .larix session (id, label, has_k/has_chi/has_mu, available arrays)."""
    return [_summary(gid, g) for gid, g in _larix_groups(path)]


def _select(groups: list[tuple[str, dict]], group_ids, path) -> list[tuple[str, dict]]:
    if group_ids is None:
        return groups
    by_id = {gid: g for gid, g in groups}
    by_label = {_label(g, gid): (gid, g) for gid, g in groups}
    out = []
    for want in group_ids:
        if want in by_id:
            out.append((want, by_id[want]))
        elif want in by_label:
            out.append(by_label[want])
        else:
            raise KeyError(f"Group '{want}' not found in {Path(path).name}; available: {list(by_id)}")
    return out


def load_larix_spectra(path: str | Path, group_ids: list[str] | None = None) -> list[Spectrum]:
    """Load chi(k) from Larix groups (w_in=0: stored FT kweight is NOT applied to chi).

    With ``group_ids=None`` mu-only groups are skipped (raises if none has chi). Explicitly
    requested mu-only groups raise ValueError with extraction guidance.
    """
    path = Path(path)
    groups = _select(_larix_groups(path), group_ids, path)
    digest = file_sha256(path)
    out: list[Spectrum] = []
    skipped: list[str] = []
    for gid, g in groups:
        k, chi = _numeric_1d(g.get("k")), _numeric_1d(g.get("chi"))
        label = _label(g, gid)
        if k is None or chi is None:
            if group_ids is not None:
                raise ValueError(f"Larix group '{label}' {MU_ONLY_GUIDANCE}")
            skipped.append(label)
            continue
        if k.size != chi.size:
            raise ValueError(f"Group '{label}': k ({k.size}) and chi ({chi.size}) lengths differ.")
        e0 = g.get("e0")
        out.append(Spectrum(
            k=k, y=chi, w_in=0.0, name=label, source_path=str(path), source_hash=digest,
            group_id=gid, column_name="chi",
            e0=float(e0) if isinstance(e0, (int, float, np.number)) and not isinstance(e0, bool) else None,
            axis_quality=assess_axis_quality(k),
            metadata={"format": "larix", "w_in_source": "larch_chi_unweighted",
                      "stored_kweight_setting": g.get("kweight"),
                      "note": "Stored FT kweight is a display/FT setting, not applied to chi."},
        ))
    if not out:
        raise ValueError(f"No group in {path.name} has chi(k); groups {skipped} {MU_ONLY_GUIDANCE}")
    if skipped:
        for s in out:
            s.metadata["skipped_mu_only_groups"] = skipped
    return out


# --------------------------------------------------------------------------- Athena .prj
_TOKEN = re.compile(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"|([^,\s()]+)")


def _perl_list(body: str) -> list[str]:
    return [a or b or c for a, b, c in _TOKEN.findall(body)]


def _prj_records(path: str | Path) -> list[tuple[str, dict]]:
    text = _read_maybe_gzip(path).decode("utf-8", errors="replace")
    records: list[tuple[str, dict]] = []
    for chunk in re.split(r"^\s*\$old_group\s*=\s*", text, flags=re.M)[1:]:
        m = re.match(r"['\"]?([^'\";]*)['\"]?\s*;", chunk)
        gid = m.group(1) if m else f"group{len(records)}"
        rec: dict[str, Any] = {"__arrays__": {}}
        for am in re.finditer(r"^\s*@(\w+)\s*=\s*\((.*?)\)\s*;", chunk, flags=re.M | re.S):
            name, vals = am.group(1), _perl_list(am.group(2))
            if name == "args":
                rec["args"] = dict(zip(vals[0::2], vals[1::2]))
            else:
                try:
                    rec["__arrays__"][name] = np.asarray([float(v) for v in vals], dtype=np.float64)
                except ValueError:
                    rec[name] = vals
        records.append((gid, rec))
    return records


def _prj_chi(rec: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    args, arrs = rec.get("args", {}), rec["__arrays__"]
    is_chi = str(args.get("is_chi", "")).strip() == "1"
    datatype_chi = str(args.get("datatype", "")).strip().lower() == "chi"
    if (is_chi or datatype_chi) and "x" in arrs and "y" in arrs:
        return arrs["x"], arrs["y"]
    if "k" in arrs and "chi" in arrs:
        return arrs["k"], arrs["chi"]
    return None, None


def list_athena_prj_groups(path: str | Path) -> list[dict]:
    out = []
    for gid, rec in _prj_records(path):
        k, chi = _prj_chi(rec)
        args = rec.get("args", {})
        out.append({"group_id": gid, "label": args.get("label", gid), "has_k": k is not None,
                    "has_chi": chi is not None,
                    "has_mu": chi is None and "x" in rec["__arrays__"],
                    "arrays": sorted(rec["__arrays__"])})
    return out


def load_athena_prj_spectra(path: str | Path, group_ids: list[str] | None = None) -> list[Spectrum]:
    """Load chi(k) groups from an Athena project; mu(E)-only groups follow the larix rules."""
    path = Path(path)
    records = _prj_records(path)
    if group_ids is not None:
        idx = {gid: (gid, r) for gid, r in records}
        idx.update({r.get("args", {}).get("label", gid): (gid, r) for gid, r in records})
        missing = [g for g in group_ids if g not in idx]
        if missing:
            raise KeyError(f"Groups {missing} not found in {path.name}.")
        records = [idx[g] for g in group_ids]
    digest = file_sha256(path)
    out, skipped = [], []
    for gid, rec in records:
        label = rec.get("args", {}).get("label", gid)
        k, chi = _prj_chi(rec)
        if k is None:
            if group_ids is not None:
                raise ValueError(f"Athena group '{label}' {MU_ONLY_GUIDANCE}")
            skipped.append(label)
            continue
        if k.size != chi.size:
            raise ValueError(f"Group '{label}': k and chi lengths differ.")
        out.append(Spectrum(
            k=k, y=chi, w_in=0.0, name=label, source_path=str(path), source_hash=digest,
            group_id=gid, column_name="chi", axis_quality=assess_axis_quality(k),
            metadata={"format": "athena_prj", "w_in_source": "athena_chi_unweighted",
                      "args": rec.get("args", {})},
        ))
    if not out:
        raise ValueError(f"No group in {path.name} has chi(k); groups {skipped} {MU_ONLY_GUIDANCE}")
    return out
