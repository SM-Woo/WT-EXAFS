"""Publication-grade 3-panel WT-EXAFS figure (headless; never touches pyplot/global backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon

from wtexafs.models import IWTResult, ResolutionInfo, WTResult

_FWHM = np.sqrt(2.0 * np.log(2.0))  # half-width at half max / sigma
_SAVE_FORMATS = {".png", ".svg", ".pdf"}


def _component(wt: WTResult, component: str) -> tuple[np.ndarray, str]:
    if component == "magnitude":
        return wt.magnitude, "|W|"
    if component == "real":
        return wt.real, "Re W"
    if component == "imag":
        return wt.imag, "Im W"
    if component == "phase":
        return wt.phase(), "arg W (rad)"
    raise ValueError(f"Unknown component {component!r}")


def _quarter_ellipse(kc: float, rc: float, kl: float, kr: float, rd: float, ru: float,
                     n: int = 24) -> np.ndarray:
    """Closed outline made of four quarter-ellipses (handles asymmetric half-widths)."""
    pts = []
    for (ax, ay), (t0, t1) in (((kr, ru), (0, 0.5)), ((kl, ru), (0.5, 1.0)),
                               ((kl, rd), (1.0, 1.5)), ((kr, rd), (1.5, 2.0))):
        t = np.linspace(t0, t1, n) * np.pi
        pts.append(np.column_stack([kc + ax * np.cos(t), rc + ay * np.sin(t)]))
    return np.vstack(pts)


def _draw_resolution(ax, res: ResolutionInfo, kc: float, use_fwhm: bool, color: str) -> None:
    if use_fwhm:
        kl, kr, rd, ru = res.fwhm_k_left, res.fwhm_k_right, res.fwhm_r_left, res.fwhm_r_right
    else:
        kl = kr = res.sigma_k
        rd = ru = res.sigma_r
    rc = res.r_coord + (res.r_mode_offset if use_fwhm else res.r_center_offset)
    if not np.all(np.isfinite([kc, rc, kl, kr])):
        return
    ax.plot([kc - kl, kc + kr], [rc, rc], color=color, lw=0.8)
    if res.axis_unit == "dimensionless" or not np.all(np.isfinite([rd, ru])):
        return
    ax.add_patch(Polygon(_quarter_ellipse(kc, rc, kl, kr, rd, ru), closed=True, fill=False,
                         edgecolor=color, lw=1.0, ls="--"))
    ax.plot([kc, kc], [rc - rd, rc + ru], color=color, lw=0.8)


def render_three_panel_figure(
    wt_result: WTResult,
    iwt_result: IWTResult | None = None,
    resolutions: Sequence[ResolutionInfo] | None = None,
    component: str = "magnitude",
    show_coi: bool = True,
    show_contours: bool = True,
    show_nyquist: bool = True,
    use_fwhm: bool = False,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    dpi: int = 300,
    figsize: tuple[float, float] = (8.5, 7.5),
    mask_coi: bool = False,
) -> Figure:
    """Top: k^w chi(k) + window; Left: |FT| (Å axis only); Center: WT map with overlays."""
    wt = wt_result
    k, r = np.asarray(wt.k), np.asarray(wt.r)
    z, zlabel = _component(wt, component)
    if mask_coi:
        z = np.where(wt.coi_valid, z, np.nan)
    with_ft = wt.ft is not None and wt.r_axis_unit == "Å"

    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    if with_ft:
        gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 4.0, 0.15], height_ratios=[1.0, 3.0],
                      wspace=0.05, hspace=0.05)
        ax_c = fig.add_subplot(gs[1, 1])
        ax_t = fig.add_subplot(gs[0, 1], sharex=ax_c)
        ax_l = fig.add_subplot(gs[1, 0], sharey=ax_c)
        cax = fig.add_subplot(gs[1, 2])
    else:
        gs = GridSpec(2, 2, figure=fig, width_ratios=[4.0, 0.15], height_ratios=[1.0, 3.0],
                      wspace=0.05, hspace=0.05)
        ax_c = fig.add_subplot(gs[1, 0])
        ax_t = fig.add_subplot(gs[0, 0], sharex=ax_c)
        ax_l = None
        cax = fig.add_subplot(gs[1, 1])

    # --- center: WT map
    mesh = ax_c.pcolormesh(k, r, z, shading="nearest", cmap=cmap, vmin=vmin, vmax=vmax,
                           rasterized=True)
    fig.colorbar(mesh, cax=cax, label=zlabel)
    mag = wt.magnitude
    if mask_coi:
        mag = np.where(wt.coi_valid, mag, np.nan)
    if show_contours and np.isfinite(mag).any() and np.nanmax(mag) > np.nanmin(mag) and min(mag.shape) >= 2:
        ax_c.contour(k, r, mag, levels=np.linspace(np.nanmin(mag), np.nanmax(mag), 8)[1:-1],
                     colors="white", linewidths=0.5, alpha=0.7)
    if show_coi and wt.coi_valid.size and not wt.coi_valid.all() and min(wt.coi_valid.shape) >= 2:
        ax_c.contourf(k, r, (~wt.coi_valid).astype(float), levels=[0.5, 1.5], colors=["white"],
                      alpha=0.35)
        ax_c.contour(k, r, wt.coi_valid.astype(float), levels=[0.5], colors="white",
                     linewidths=0.8, linestyles=":")
    if show_nyquist and wt.r_axis_unit == "Å":
        if wt.r_nyquist is not None and r.size and r[0] <= wt.r_nyquist <= r[-1]:
            ax_c.axhline(wt.r_nyquist, color="red", ls="--", lw=0.8, label="R'_Nyq")
        if wt.delta_r_range is not None:
            ax_c.text(0.02, 0.98, f"ΔR_range ≈ {wt.delta_r_range:.3g} Å", transform=ax_c.transAxes,
                      va="top", ha="left", color="white", fontsize=8)
    pk = wt.peak
    if pk is not None:
        ax_c.plot(pk.k_peak, pk.r_peak, marker="+", ms=12, mew=1.5, color="red", ls="none")
    if resolutions:
        kc = pk.k_peak if pk is not None else float(0.5 * (k[0] + k[-1]))
        for res in resolutions:
            if res.axis_unit == wt.r_axis_unit:  # never overlay Å widths on a dimensionless axis
                _draw_resolution(ax_c, res, kc, use_fwhm, "orange")
    ax_c.set_xlim(k[0], k[-1])
    ax_c.set_ylim(r[0], r[-1])
    ax_c.set_xlabel("k (Å$^{-1}$)")
    if ax_l is None:
        ax_c.set_ylabel(wt.r_axis_label)
    else:
        ax_c.tick_params(labelleft=False)

    # --- top: k-space
    w = wt.params.w_target
    ax_t.plot(wt.k_proc, wt.chi_weighted, color="k", lw=1.0, label=f"k$^{{{w:g}}}$χ(k)")
    amp = float(np.nanmax(np.abs(wt.chi_weighted))) if np.size(wt.chi_weighted) else 1.0
    ax_t.plot(wt.k_proc, np.asarray(wt.window_values) * (amp or 1.0), color="tab:blue", ls="--",
              lw=0.8, label="window")
    if iwt_result is not None:
        ax_t.plot(iwt_result.k, iwt_result.f_reconstructed, color="tab:red", lw=0.8, label="iWT")
    ax_t.set_ylabel(f"k$^{{{w:g}}}$χ(k)")
    ax_t.tick_params(labelbottom=False)
    ax_t.legend(fontsize=7, loc="upper right", frameon=False)

    # --- left: |FT|
    if ax_l is not None:
        ax_l.plot(wt.ft.magnitude, wt.ft.r, color="k", lw=1.0)
        ax_l.invert_xaxis()
        ax_l.set_xlabel("|FT|")
        ax_l.set_ylabel(wt.r_axis_label)
    return fig


def save_figure(fig: Figure, path: str | Path, dpi: int = 600) -> Path:
    path = Path(path)
    if path.suffix.lower() not in _SAVE_FORMATS:
        raise ValueError(f"Unsupported format {path.suffix!r}; use one of {sorted(_SAVE_FORMATS)}")
    if fig.canvas is None or not isinstance(fig.canvas, FigureCanvasAgg):
        FigureCanvasAgg(fig)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
