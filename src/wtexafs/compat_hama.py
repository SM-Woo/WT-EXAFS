"""Isolated reproduction of the legacy WL.exe Morlet magnitude convention."""

import numpy as np


def hama_compat_wl(k, chi_w, r_min, r_max, n_r, kappa, sigma):
    k, y = np.asarray(k, float), np.asarray(chi_w, float)
    if len(k) < 2 or y.shape != k.shape or n_r < 2 or kappa <= 0 or sigma <= 0:
        raise ValueError("Invalid HAMA spectrum or Morlet parameters")
    n = len(k) - 1
    length = k[-1] - k[0]
    dk = length / n
    b = np.empty(3 * n + 1)
    current = k[0] - length - dk
    for i in range(len(b)):
        current += dk
        b[i] = current
    r = r_min + np.arange(n_r) * ((r_max - r_min) / (n_r - 1))
    q0, q1 = 2 * r_min / kappa, 2 * r_max / kappa
    qs = q0 + np.arange(n_r) * ((q1 - q0) / (n_r - 1))
    qs[0] = max(qs[0], float(np.float32(0.001)))
    y = y.copy()
    y[[0, -1]] *= 0.5
    offsets = k - b[:, None]
    output = np.empty((n_r, len(b)))
    norm = 1 / (np.sqrt(2 * float(np.float32(np.pi))) * sigma)
    dc = np.exp(-0.5 * kappa**2)
    for i, q in enumerate(qs):
        x = q * offsets
        g = norm * np.exp(-x * x / (2 * sigma**2))
        g *= (x > -15) & (x < float(np.float32(36.95)))
        real = ((np.cos(kappa * x) - dc) * g * y).sum(axis=1)
        imag = (np.sin(kappa * x) * g * y).sum(axis=1)
        output[i] = np.hypot(real, imag) * np.sqrt(abs(q)) * dk
    return b, r, output
