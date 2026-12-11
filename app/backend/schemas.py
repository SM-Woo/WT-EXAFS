"""Request models + JSON conversion helpers.

WT parameter fields are generated from ``wtexafs.WTParams`` so the API can never drift from the core.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Literal, get_type_hints

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, create_model

from wtexafs import WTParams

_HINTS = get_type_hints(WTParams)
PARAM_NAMES = tuple(f.name for f in dataclasses.fields(WTParams))

WTParamsFields: type[BaseModel] = create_model(
    "WTParamsFields",
    __config__=ConfigDict(extra="forbid"),
    **{f.name: (_HINTS[f.name], f.default) for f in dataclasses.fields(WTParams)},
)


def to_params(model: BaseModel) -> WTParams:
    return WTParams(**{n: getattr(model, n) for n in PARAM_NAMES})


class ComputeWTRequest(WTParamsFields):
    spectrum_id: str
    feff_id: str | None = None
    resolution_r_points: list[float] = Field(default_factory=list)
    preview: bool = False
    compact: bool = False
    request_seq: int = 0


class ResolutionRequest(WTParamsFields):
    r_coord: float
    feff_id: str | None = None
    b: float | None = None  # k-center, only used by feff_local_filter


class ROI(BaseModel):
    shape: Literal["rect", "ellipse"] = "rect"
    k_min: float
    k_max: float
    r_min: float
    r_max: float
    # soft edge as a fraction of the half-axes (0 = hard edge); raised-cosine roll-off
    taper_width: float = Field(0.0, ge=0.0)


class IWTRequest(BaseModel):
    compute_id: str
    params_hash: str | None = None
    roi: ROI | None = None


class ExportRequest(BaseModel):
    compute_id: str
    params_hash: str | None = None
    iwt: bool = False
    mask_coi: bool = False
    resolution_r_points: list[float] = Field(default_factory=list)
    component: Literal["magnitude", "real", "imag", "phase"] = "magnitude"
    as_zip: bool = True  # csv exports: ZIP(csv + .meta.json); False -> csv only
    normalize: bool = False
    save_dir: str | None = None


class FigureRequest(ExportRequest):
    format: Literal["png", "svg", "pdf"] = "png"
    dpi: Literal[300, 600] = 300
    use_fwhm: bool = False
    show_coi: bool = True
    show_contours: bool = True
    show_nyquist: bool = True
    cmap: str = "viridis"


class BatchRequest(WTParamsFields):
    spectrum_ids: list[str] = Field(min_length=1)
    feff_id: str | None = None
    mask_coi: bool = False
    normalize: bool = False
    save_dir: str | None = None


class LoadGroupsRequest(BaseModel):
    file_id: str
    group_ids: list[str] | None = None


def jsonable(obj: Any) -> Any:
    """numpy/dataclass -> plain JSON; NaN/Inf -> null."""
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "f":
            out = obj.astype(object)
            out[~np.isfinite(obj)] = None
            return out.tolist()
        if obj.dtype.kind == "c":
            raise TypeError("split complex arrays into real/imag before serialising")
        return obj.tolist()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)
                if not f.name.startswith("_")}
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj
