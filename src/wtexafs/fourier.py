"""Windowing and Fourier quadrature in physical k coordinates."""

import numpy as np
from scipy.fft import fft, rfftfreq
from scipy.special import i0e

from .models import FTResult


def trapezoid_weights(x):
    x = np.asarray(x, float)
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x)):
        raise ValueError("Expected at least two finite grid coordinates")
    gaps = np.diff(x)
    if np.any(gaps <= 0):
        raise ValueError("Grid coordinates must increase strictly")
    return np.r_[gaps[0], gaps[:-1] + gaps[1:], gaps[-1]] / 2


def make_window(k, k_min, k_max, window="hanning", taper=1.0, kaiser_beta=4.0):
    """Flat interior with configurable one-sided taper width in inverse Å."""
    k = np.asarray(k, float)
    if (not np.all(np.isfinite([k_min, k_max, taper, kaiser_beta]))
            or not k_max > k_min or taper < 0 or kaiser_beta < 0):
        raise ValueError("Invalid window interval, taper or beta")
    if window not in {"none", "tukey", "hanning", "welch", "kaiser_bessel"}:
        raise ValueError(f"Unknown window {window}")
    inside = (k >= k_min) & (k <= k_max)
    if window == "none" or taper == 0:
        return inside.astype(float)
    edge = np.minimum(k - k_min, k_max - k)
    x = np.clip(edge / min(taper, (k_max - k_min) / 2), 0, 1)
    if window == "welch":
        values = x * (2 - x)
    elif window == "kaiser_bessel":
        arg = kaiser_beta * np.sqrt(x * (2 - x))
        values = i0e(arg) / i0e(kaiser_beta) * np.exp(arg - kaiser_beta)
    else:
        values = np.sin(np.pi * x / 2) ** 2
    return np.where(inside, values, 0.0)


def compute_ft(k, f_signal, r_grid=None, n_fft=4096):
    k, f = np.asarray(k, float), np.asarray(f_signal)
    weights = trapezoid_weights(k)
    if f.shape != k.shape or not np.all(np.isfinite(f)):
        raise ValueError("Signal must have one finite value for each k")
    gaps = np.diff(k)
    dk = np.mean(gaps)
    n_fft = max(len(k), int(n_fft))
    r = np.pi * rfftfreq(n_fft, dk) if r_grid is None else np.asarray(r_grid, float)
    if r.ndim != 1 or not np.all(np.isfinite(r)):
        raise ValueError("Expected a finite 1D R grid")
    if r_grid is None and np.allclose(gaps, dk, rtol=1e-11, atol=0):
        ft = fft(f * weights, n_fft)[: len(r)] * np.exp(-2j * k[0] * r)
    else:
        ft = np.empty(len(r), complex)
        for start in range(0, len(r), 128):
            block = slice(start, start + 128)
            ft[block] = np.exp(-2j * r[block, None] * k) @ (f * weights)
    return FTResult(
        r,
        ft,
        abs(ft),
        ft.real,
        ft.imag,
        np.pi / (2 * max(gaps)),
        np.pi / (2 * (k[-1] - k[0])),
    )
