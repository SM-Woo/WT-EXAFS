"""Synthetic two-shell EXAFS with independently configurable envelopes."""

import numpy as np
from .models import Spectrum


def make_two_shell_exafs(
    k=None,
    distances=(1.9, 2.7),
    amplitudes=(1.0, 0.8),
    centers=(4.5, 9.0),
    widths=(2.2, 3.0),
    phases=(-0.4, 0.6),
    noise=0.0,
    seed=0,
    name="two-shell EXAFS",
):
    """Simulate unweighted chi with Gaussian light/heavy scattering envelopes.

    distances are in Å, centers and widths in inverse Å and phases in radians.
    noise is the standard deviation of additive noise on unweighted chi.
    """
    k = np.linspace(0.05, 15.0, 300) if k is None else np.asarray(k, float)
    shells = np.asarray([distances, amplitudes, centers, widths, phases], float)
    if shells.shape != (5, 2) or not np.isfinite(shells).all():
        raise ValueError("Specify two finite parameters per shell property")
    if np.any(shells[0] <= 0) or np.any(shells[3] <= 0) or noise < 0:
        raise ValueError("Distances and widths must be positive and noise nonnegative")
    y = np.zeros_like(k)
    for r, amp, center, width, phase in shells.T:
        env = amp * np.exp(-0.5 * ((k - center) / width) ** 2)
        y += env * np.sin(2 * r * k + phase) / (np.maximum(k, 1.0) * r * r)
    if noise:
        y += np.random.default_rng(seed).normal(scale=noise, size=len(k))
    return Spectrum(
        k, y, name=name, metadata={"distances": list(distances), "seed": seed}
    )
