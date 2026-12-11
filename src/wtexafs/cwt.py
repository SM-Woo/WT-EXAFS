"""Complex forward and inverse continuous wavelet transforms."""

from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.fft import fft, ifft, next_fast_len
from scipy.interpolate import CubicSpline
from scipy.special import erf, stdtr

from .fourier import compute_ft, make_window, trapezoid_weights
from .models import FeffPath, IWTResult, PeakInfo, Spectrum, WTParams, WTResult
from .wavelets import (
    build_feff_funke2007_mother,
    cauchy_admissibility,
    cauchy_norm_l2,
    cauchy_psi,
    feff_components,
    morlet_admissibility,
    morlet_norm_l2,
    morlet_psi,
    scale_q_from_r,
)


_GAUSS_NODES, _GAUSS_WEIGHTS = leggauss(64)


class _Quadrature:
    """Apply a stationary lag kernel to sampled, already weighted inputs."""

    def __init__(self, x, b, fast):
        self.x, self.b, self.fast = x, b, fast
        if fast:
            dk = (x[-1] - x[0]) / (len(x) - 1)
            if not all(np.allclose(np.diff(grid), dk, rtol=1e-10, atol=0) for grid in (x, b)):
                self.fast = False
                return
            self.lags = b[0] - x[-1] + np.arange(len(x) + len(b) - 1) * dk
            self.size = next_fast_len(len(x) + len(self.lags) - 1)
            self.crop = slice(len(x) - 1, len(x) - 1 + len(b))

    def apply(self, values, kernel):
        if self.fast:
            product = fft(values, self.size) * fft(kernel(self.lags), self.size)
            return ifft(product)[self.crop]
        result = np.empty(len(self.b), complex)
        # Limit temporary storage on long, irregular scans.
        for i in range(0, len(self.b), 64):
            block = slice(i, i + 64)
            result[block] = np.einsum(
                "ij,j->i", kernel(self.b[block, None] - self.x), values
            )
        return result


def _mother(params, path):
    if params.wavelet == "morlet":
        args = params.kappa, params.sigma
        return (
            partial(
                morlet_psi, kappa=args[0], sigma=args[1], mother_norm=params.mother_norm
            ),
            morlet_norm_l2(*args),
            morlet_admissibility(*args),
            None,
        )
    if params.wavelet == "cauchy":
        n = params.n_order
        return (
            partial(cauchy_psi, n_order=n, mother_norm=params.mother_norm),
            cauchy_norm_l2(n),
            cauchy_admissibility(n),
            None,
        )
    if params.wavelet == "feff_funke2007":
        mother = build_feff_funke2007_mother(
            path, sigma_dw2=params.feff_sigma_dw2, delta_e0=params.feff_delta_e0
        )
        divisor = mother.norm_l2 if params.mother_norm == "unit_l2" else 1.0
        return lambda x: mother(x) / divisor, mother.norm_l2, None, mother
    raise ValueError(f"Unsupported stationary wavelet {params.wavelet}")


def _stationary_support(b, k, q, params, mother, norm):
    """Analytic energy integral between the two measured endpoints."""
    a, z = q * (k[0] - b), q * (k[-1] - b)
    if params.wavelet == "cauchy":
        df = 2 * params.n_order + 1
        return stdtr(df, z * np.sqrt(df)) - stdtr(df, a * np.sqrt(df))
    if params.wavelet == "morlet":
        s, u = params.sigma, params.sigma * params.kappa
        gaussian = 0.5 * (erf(z / s) - erf(a / s))
        if u >= 10:
            return gaussian
        if u > 0.08:
            c = np.exp(-u * u / 2)
            ct = np.exp(-0.75 * u * u)
            oscillatory = 0.5 * (erf(z / s - 0.5j * u) - erf(a / s - 0.5j * u)).real
            return ((1 + c * c) * gaussian - 2 * ct * oscillatory) / (
                1 + c * c - 2 * ct
            )
        # Evaluate the small difference through a stable positive integrand.
        lo, hi = np.clip(a / s, -10, 10), np.clip(z / s, -10, 10)
        half = (hi - lo) / 2
        nodes = (lo + half)[:, None] + half[:, None] * _GAUSS_NODES
        density = abs(morlet_psi(s * nodes, params.kappa, s)) ** 2
        return half * (density @ _GAUSS_WEIGHTS) * s / norm**2
    # The fitted envelope is piecewise linear. Integrate its square exactly.
    x, y = mother.x, mother.envelope
    slopes = np.diff(y) / np.diff(x)
    area = np.r_[
        0.0, np.cumsum(np.diff(x) * (y[:-1] ** 2 + y[:-1] * y[1:] + y[1:] ** 2) / 3)
    ]

    def primitive(t):
        t = np.clip(t, x[0], x[-1])
        i = np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2)
        h = t - x[i]
        return area[i] + h * (
            y[i] ** 2 + h * (y[i] * slopes[i] + h * slopes[i] ** 2 / 3)
        )

    return (primitive(z) - primitive(a)) / area[-1]


def _prepare(spectrum, p):
    k0, weighted = spectrum.weighted(p.w_target)
    trapezoid_weights(k0)
    if np.any(~np.isfinite(weighted)):
        raise ValueError("Signal must be finite")
    lo = max(k0[0], p.k_min) if p.k_min is not None else k0[0]
    hi = min(k0[-1], p.k_max) if p.k_max is not None else k0[-1]
    if hi <= lo:
        raise ValueError("No measured k interval in selected range")
    if p.grid_mode == "nonuniform_direct":
        use = (k0 >= lo) & (k0 <= hi)
        k, y = k0[use], weighted[use]
    elif p.grid_mode in {"uniform_fft", "uniform_direct"}:
        if not np.isfinite(p.dk_resample) or p.dk_resample <= 0:
            raise ValueError("Sampling interval must be positive")
        n = max(2, int(round((hi - lo) / p.dk_resample)) + 1)
        k = np.linspace(lo, hi, n)
        if k.shape == k0.shape and np.allclose(k, k0, atol=1e-13, rtol=1e-14):
            y = weighted
        elif p.interpolation == "cubic":
            y = CubicSpline(k0, weighted, extrapolate=False)(k)
        elif p.interpolation == "linear":
            y = np.interp(k, k0, weighted)
        else:
            raise ValueError("Unknown interpolation mode")
    else:
        raise ValueError("Unknown grid mode")
    trapezoid_weights(k)
    gaps = np.diff(k0)[(k0[:-1] < hi) & (k0[1:] > lo)]
    window = make_window(k, lo, hi, p.window, p.window_taper, p.kaiser_beta)
    return k, y, window, gaps


def _peak(k, r, w, valid, support):
    if not np.any(valid):
        return None
    mag = np.where(valid, abs(w), -np.inf)
    i, j = np.unravel_index(np.argmax(mag), mag.shape)
    value = w[i, j]
    boundary = (
        i in (0, len(r) - 1)
        or j in (0, len(k) - 1)
        or not valid[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2].all()
    )
    ties = np.count_nonzero(np.isclose(mag, abs(value), rtol=1e-12, atol=0)) > 1
    return PeakInfo(
        k[j],
        r[i],
        abs(value),
        value.real,
        value.imag,
        np.angle(value) if abs(value) else None,
        support[i, j],
        boundary,
        ties,
    )


def _local_row(k, b, f, window, r, q, p, path, fast):
    kp, phase, amp, valid = feff_components(k, path, p)
    if valid.sum() < 2:
        raise ValueError("FEFF and spectrum have insufficient overlapping k support")
    # Restrict quadrature itself to the common domain, including half endpoints.
    x = k[valid]
    weights = trapezoid_weights(x)
    op = _Quadrature(x, b, fast)
    a = amp[valid] * np.exp(1j * (2 * r * kp[valid] + phase[valid]))

    def gaussian(t):
        return np.exp(-0.5 * (q * t / p.sigma) ** 2) / (np.sqrt(2 * np.pi) * p.sigma)

    def energy_kernel(t):
        return gaussian(t) ** 2

    mass = op.apply(weights, gaussian).real
    c = np.divide(
        op.apply(weights * a, gaussian),
        mass,
        out=np.zeros(len(b), complex),
        where=mass > 1e-14 * mass.max(),
    )
    wf = weights * f[valid]
    row = op.apply(wf * a.conj(), gaussian) - c.conj() * op.apply(wf, gaussian)

    def energy(operator, w, carrier):
        return np.maximum(
            0.0,
            (
                operator.apply(w * abs(carrier) ** 2, energy_kernel)
                - 2 * c.conj() * operator.apply(w * carrier, energy_kernel)
                + abs(c) ** 2 * operator.apply(w, energy_kernel)
            ).real,
        )

    measured = energy(op, weights, a)
    tapered = energy(op, weights * window[valid] ** 2, a)
    # A local atom exists only where the FEFF table defines its carrier.
    # Use the same integration mesh for total and measured on their overlap.
    lo, hi = np.sqrt(np.maximum(0.0, path.k[[0, -1]] ** 2 + p.feff_delta_e0 / 3.81))
    if p.grid_mode in {"uniform_fft", "uniform_direct"}:
        dk = (k[-1] - k[0]) / (len(k) - 1)
        left = np.arange(1, int(np.floor((x[0] - lo) / dk + 1e-10)) + 1)
        right = np.arange(1, int(np.floor((hi - x[-1]) / dk + 1e-10)) + 1)
        ext = np.r_[x[0] - left[::-1] * dk, x, x[-1] + right * dk]
    else:
        theoretical = np.sqrt(np.maximum(0.0, path.k**2 + p.feff_delta_e0 / 3.81))
        ext = np.unique(
            np.r_[theoretical[theoretical < x[0]], x, theoretical[theoretical > x[-1]]]
        )
    if len(ext) == len(x):
        total = measured
    else:
        ep, phi, ea, ev = feff_components(ext, path, p)
        full = _Quadrature(ext, b, fast)
        total = energy(
            full, trapezoid_weights(ext) * ev, ea * np.exp(1j * (2 * r * ep + phi))
        )
    good = total > np.max(total) * 1e-13
    support = np.divide(measured, total, out=np.zeros_like(total), where=good)
    taper_support = np.divide(tapered, total, out=np.zeros_like(total), where=good)
    if p.mother_norm == "unit_l2":
        row = np.divide(row, np.sqrt(total * q), out=np.zeros_like(row), where=good)
    exponent = 1 if p.norm_mode == "L1" else 0.5
    return row * q**exponent, support, taper_support


def compute_cwt(
    spectrum: Spectrum, params: WTParams, feff_path: FeffPath | None = None
) -> WTResult:
    p = params
    if p.n_r < 2 or not 0 < p.r_min < p.r_max or not 0 <= p.coi_threshold <= 1:
        raise ValueError(
            "Require an increasing positive R/scale range and valid COI threshold"
        )
    if p.norm_mode not in {"L1", "L2", "admissibility"} or p.mother_norm not in {
        "native",
        "unit_l2",
    }:
        raise ValueError("Unknown normalization")
    if p.wavelet.startswith("feff") and (feff_path is None or p.feff_sigma_dw2 < 0):
        raise ValueError(
            "FEFF modes require a path and nonnegative Debye-Waller variance"
        )
    k, y, win, gaps = _prepare(spectrum, p)
    f = y * win
    span = k[-1] - k[0]
    r = np.linspace(p.r_min, p.r_max, p.n_r)
    qs = scale_q_from_r(r, p)
    weights = trapezoid_weights(k)
    fast = p.grid_mode == "uniform_fft"
    if p.padding == "none":
        b, crop = k, slice(None)
    elif p.padding in {"mirror", "zero", "hama3x"}:
        b = np.r_[2 * k[0] - k[:0:-1], k, 2 * k[-1] - k[-2::-1]]
        crop = slice(len(k) - 1, 2 * len(k) - 1)
    else:
        raise ValueError("Unknown padding mode")
    local = p.wavelet == "feff_local_filter"
    x, wf = k, f * weights
    if p.padding == "mirror":
        if local:
            raise ValueError("Mirror padding is undefined beyond FEFF path support")
        x, wf = b, np.pad(f, len(k) - 1, mode="reflect") * trapezoid_weights(b)
    op = _Quadrature(x, b, fast)
    support_op = _Quadrature(k, k, fast)
    out = np.empty((len(r), len(b)), complex)
    eta = np.empty((len(r), len(k)))
    taper = np.empty_like(eta)
    extra = {}
    if not local:
        psi, native, c, mother = _mother(p, feff_path)
        energy = 1.0 if p.mother_norm == "unit_l2" else native**2
        if p.norm_mode == "admissibility" and c is None:
            raise ValueError(
                "Funke mother has a measured DC residual and no exact admissibility constant"
            )
        gain = (
            1 / np.sqrt(sum(c) * (energy / native**2))
            if p.norm_mode == "admissibility"
            else 1.0
        )
        if mother is not None:
            extra.update(
                feff_r_fit=mother.r_fit,
                feff_phase_fit=mother.phase_fit,
                feff_k_grav=mother.k_grav,
                feff_dc_residual=abs(mother.dc_residual),
            )
    elif p.norm_mode == "admissibility" or not np.isfinite(p.sigma) or p.sigma <= 0:
        raise ValueError(
            "Local FEFF requires a positive Gaussian width and L1 or L2 scaling"
        )
    for i, q in enumerate(qs):
        if local:
            out[i], e, t = _local_row(k, b, f, win, r[i], q, p, feff_path, fast)
            eta[i], taper[i] = e[crop], t[crop]
        else:
            factor = q ** (1 if p.norm_mode == "L1" else 0.5) * gain
            out[i] = factor * op.apply(wf, lambda t: psi(-q * t).conj())
            eta[i] = _stationary_support(k, k, q, p, mother, native)
            if np.all(win == 1):
                taper[i] = eta[i]
            else:
                taper[i] = (
                    support_op.apply(
                        weights * win**2, lambda t: abs(psi(-q * t)) ** 2
                    ).real
                    * q
                    / energy
                )
    eta = np.clip(eta, 0, 1)
    taper = np.clip(taper, 0, eta)
    valid = eta >= p.coi_threshold
    if local:
        valid &= (eta > 0) & feff_components(k, feff_path, p)[-1]
    wt = out[:, crop]
    funke = p.wavelet == "feff_funke2007"
    ft = None if funke else compute_ft(k, f)
    nyquist = np.pi / (2 * max(np.max(gaps), np.max(np.diff(k))))
    delta = np.pi / (2 * span)
    if ft is not None:
        ft.r_nyquist = nyquist
    if feff_path is not None:
        extra["feff_path"] = {
            key: getattr(feff_path, key)
            for key in (
                "r_eff",
                "absorber",
                "scatterer",
                "feff_version",
                "source_hash",
                "source_path",
            )
        }
    extra.update(
        w_in=spectrum.w_in,
        source_hash=spectrum.source_hash,
        parameters=asdict(p),
        original_max_gap=float(max(gaps)),
        original_median_gap=float(np.median(gaps)),
    )
    digest = sha256(json.dumps(asdict(p), sort_keys=True).encode("utf-8"))
    for array in (k, f, qs, out):
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    extra["calculation_id"] = digest.hexdigest()
    extra["source_path"] = spectrum.source_path
    extra["group_id"] = spectrum.group_id
    return WTResult(
        k,
        r,
        wt,
        eta,
        taper,
        valid,
        k,
        y,
        win,
        f,
        p,
        ft,
        _peak(k, r, wt, valid, eta),
        None if funke else nyquist,
        None if funke else delta,
        "dimensionless" if funke else "Å",
        "s (dimensionless)" if funke else "R' (Å, phase-uncorrected)",
        b,
        out,
        qs,
        extra,
    )


def compute_iwt(wt_result: WTResult, roi_mask=None) -> IWTResult:
    result, p = wt_result, wt_result.params
    if np.any(np.imag(result.f_signal) != 0):
        raise ValueError("Inverse reconstruction requires a real input signal")
    if p.wavelet == "feff_local_filter":
        raise ValueError("Local FEFF iWT requires a verified dual frame")
    if p.wavelet == "feff_funke2007":
        raise ValueError("Funke iWT requires a zero-mean admissible mother")
    b, w, qs = result._k_full, result._w_full, result._q_values
    if b is None or w is None or qs is None:
        raise ValueError("Inverse transform requires uncropped complex coefficients")
    k = result.k_proc
    if roi_mask is not None:
        mask = np.asarray(roi_mask, float)
        if not np.all(np.isfinite(mask)) or np.any((mask < 0) | (mask > 1)):
            raise ValueError("ROI weights must lie in [0, 1]")
        if mask.shape == result.w_complex.shape and mask.shape != w.shape:
            # Extend the edge values to preserve complementarity on hidden translations.
            left = np.searchsorted(b, k[0])
            mask = np.pad(mask, ((0, 0), (left, len(b) - left - len(k))), mode="edge")
        if mask.shape != w.shape:
            raise ValueError(
                "ROI mask must match the displayed or full coefficient grid"
            )
        w = w * mask
    psi, norm, constants, _ = _mother(p, None)
    cp, cm = np.array(constants) / (norm**2 if p.mother_norm == "unit_l2" else 1.0)
    gain_inverse = np.sqrt(cp + cm) if p.norm_mode == "admissibility" else 1.0
    dq = trapezoid_weights(result.r) * (qs[0] / result.r[0])
    db = trapezoid_weights(b)
    op = _Quadrature(b, k, p.grid_mode == "uniform_fft")
    total = np.zeros(len(k), complex)
    for row, q, weight in zip(w, qs, dq):
        coefficient = row / np.sqrt(q) if p.norm_mode == "L1" else row
        total += weight * np.sqrt(q) * op.apply(coefficient * db, lambda t: psi(q * t))
    reconstructed = 2 * total.real * gain_inverse / (cp + cm)
    target = result.f_signal
    residual = target - reconstructed
    dk = trapezoid_weights(k)
    energy = np.dot(dk, abs(target) ** 2)
    rsq = np.dot(dk, abs(residual) ** 2) / energy if energy else None
    diagnostics = []
    if energy:
        dc = np.dot(dk, residual) / dk.sum()
        dc_fraction = abs(dc) ** 2 * dk.sum() / energy
        diagnostics.append(f"Residual DC energy / target energy = {dc_fraction:.8g}.")
        # Mean-remove before estimating the residual beyond the nominal carrier
        # interval. This is a spectral diagnostic; wavelet responses overlap.
        frequency = compute_ft(k, residual - dc)
        power = frequency.magnitude**2
        band = (frequency.r >= result.r[0]) & (frequency.r <= result.r[-1])
        dr = trapezoid_weights(frequency.r)
        if np.dot(dr, power) > 0:
            outside = np.dot(dr[~band], power[~band]) / np.dot(dr, power)
            diagnostics.append(
                f"Fraction of mean-removed residual FT energy outside the nominal "
                f"R interval = {outside:.8g}."
            )
    return IWTResult(
        k,
        target,
        reconstructed,
        residual,
        rsq,
        np.sqrt(rsq) if rsq is not None else None,
        cp,
        cm,
        roi_mask is not None,
        tuple(diagnostics),
    )
