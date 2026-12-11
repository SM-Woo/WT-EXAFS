"""Mother wavelets, reciprocal scales and kernel energy widths."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import fft, fftfreq, fftshift, next_fast_len
from scipy.integrate import quad, trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks
from scipy.special import gammaln

from .fourier import trapezoid_weights
from .models import ResolutionInfo


def _positive(*values):
    if not all(np.isfinite(v) and v > 0 for v in values):
        raise ValueError("Wavelet parameters must be positive and finite")


def _norm_factor(mode, norm):
    if mode == "native":
        return 1.0
    if mode == "unit_l2":
        return norm
    raise ValueError(f"Unknown mother normalization {mode}")


def _morlet_d(u):
    return np.expm1(-u * u) - 2 * np.expm1(-0.75 * u * u)


def morlet_norm_l2(kappa, sigma):
    _positive(kappa, sigma)
    return np.sqrt(_morlet_d(kappa * sigma) / (2 * np.sqrt(np.pi) * sigma))


def morlet_psi(x, kappa, sigma, mother_norm="native"):
    norm = _norm_factor(mother_norm, morlet_norm_l2(kappa, sigma))
    x = np.asarray(x, float)
    carrier = np.expm1(1j * kappa * x) - np.expm1(-0.5 * (kappa * sigma) ** 2)
    return (
        np.exp(-0.5 * (x / sigma) ** 2) * carrier / (np.sqrt(2 * np.pi) * sigma * norm)
    )


def morlet_psi_hat(z, kappa, sigma, mother_norm="native"):
    norm = _norm_factor(mother_norm, morlet_norm_l2(kappa, sigma))
    z = np.asarray(z, float)
    t = sigma**2 * kappa * z
    first = -0.5 * (sigma * (z - kappa)) ** 2
    second = -0.5 * ((sigma * z) ** 2 + (sigma * kappa) ** 2)
    return np.sign(t) * np.exp(np.maximum(first, second)) * (-np.expm1(-abs(t))) / norm


@lru_cache(128)
def morlet_admissibility(kappa, sigma):
    _positive(kappa, sigma)
    u = kappa * sigma

    def energy(z, sign):
        return morlet_psi_hat(sign * z, u, 1.0) ** 2 / z if z else 0.0

    # Splitting at the carrier keeps narrow high-frequency peaks in view.
    breaks = sorted({0.0, max(0.0, u - 12), u, u + 12})
    return tuple(
        sum(
            quad(energy, a, b, args=(sign,), epsabs=1e-26)[0]
            for a, b in zip(breaks, breaks[1:])
        )
        for sign in (1, -1)
    )


def cauchy_norm_l2(n_order):
    if not np.isfinite(n_order) or n_order <= 0.5:
        raise ValueError("Cauchy order must exceed 1/2")
    return np.exp(
        (0.5 * np.log(np.pi) + gammaln(n_order + 0.5) - gammaln(n_order + 1)) / 2
    )


def cauchy_psi(x, n_order, mother_norm="native"):
    norm = _norm_factor(mother_norm, cauchy_norm_l2(n_order))
    return (1 - 1j * np.asarray(x, float)) ** (-n_order - 1) / norm


def cauchy_psi_hat(z, n_order, mother_norm="native"):
    norm = _norm_factor(mother_norm, cauchy_norm_l2(n_order))
    z = np.asarray(z, float)
    positive = np.maximum(z, np.finfo(float).tiny)
    return np.where(
        z > 0,
        2
        * np.pi
        * np.exp(n_order * np.log(positive) - positive - gammaln(n_order + 1))
        / norm,
        0.0,
    )


def cauchy_admissibility(n_order):
    cauchy_norm_l2(n_order)
    log_c = 2 * np.log(2 * np.pi) + gammaln(2 * n_order) - 2 * gammaln(n_order + 1)
    return np.exp(log_c - 2 * n_order * np.log(2)), 0.0


def single_tone_ridge_z(params):
    shift = 0.5 if params.norm_mode != "L1" else 0.0
    if params.wavelet == "cauchy":
        return params.n_order + shift
    if params.wavelet != "morlet":
        raise ValueError(
            "Single-tone ridge calibration requires a stationary analytic mother"
        )
    k, s = params.kappa, params.sigma

    def objective(z):
        return -(z**shift) * morlet_psi_hat(z, k, s)

    return minimize_scalar(
        objective,
        bounds=(max(0.0, k - 6 / s), k + 6 / s),
        method="bounded",
        options={"xatol": 1e-13},
    ).x


def scale_q_from_r(r, params):
    r = np.asarray(r, float)
    if np.any(~np.isfinite(r)) or np.any(r <= 0):
        raise ValueError("Scale and distance coordinates must be positive and finite")
    if params.wavelet == "feff_funke2007":
        return 1 / r
    if params.axis_basis == "single_tone_ridge":
        center = single_tone_ridge_z(params)
    elif params.axis_basis == "kernel_frequency":
        center = params.n_order if params.wavelet == "cauchy" else params.kappa
    else:
        raise ValueError("Physical distance axis requires a frequency calibration")
    _positive(center)
    return 2 * r / center


def _halfwidths(x, density):
    i = np.argmax(density)
    if not np.isfinite(density).all():
        raise ValueError("Half-height widths require a finite energy density")
    if density[i] <= 0:
        return 0.0, 0.0
    y = density - density[i] / 2
    left = np.flatnonzero(y[:i] <= 0)
    right = np.flatnonzero(y[i + 1 :] <= 0)

    def crossing(j):
        if y[j + 1] == y[j]:
            return x[j]
        return x[j] - y[j] * (x[j + 1] - x[j]) / (y[j + 1] - y[j])

    lo = crossing(left[-1]) if len(left) else x[0]
    hi = crossing(i + right[0]) if len(right) else x[-1]
    return x[i] - lo, hi - x[i]


def feff_components(k, path, params):
    """Evaluate FEFF on its tabulated domain, returning the validity mask."""
    squared = k * k - params.feff_delta_e0 / 3.81
    kp = np.sqrt(np.maximum(squared, 0))
    # The positive square root maps the measured, nonnegative FEFF branch.
    valid = (k >= 0) & (squared >= 0) & (kp >= path.k[0]) & (kp <= path.k[-1])
    phase = np.zeros_like(kp)
    phase[valid] = np.interp(kp[valid], path.k, path.total_phase)
    amplitude = valid.astype(float)
    if params.feff_filter_mode == "full_amplitude":
        amplitude[valid] = np.interp(kp[valid], path.k, path.effective_amplitude)
        amplitude[valid] *= np.exp(-2 * params.feff_sigma_dw2 * kp[valid] ** 2)
    elif params.feff_filter_mode != "phase_only":
        raise ValueError("Unknown FEFF amplitude mode")
    return kp, phase, amplitude, valid


@dataclass
class FunkeMother:
    x: np.ndarray
    values: np.ndarray
    envelope: np.ndarray
    r_fit: float
    phase_fit: float
    k_grav: float
    dc_residual: complex
    norm_l2: float

    def __call__(self, x):
        env = np.interp(x, self.x, self.envelope, left=0.0, right=0.0)
        return env * np.exp(1j * (2 * (x + self.k_grav) * self.r_fit + self.phase_fit))


def build_feff_funke2007_mother(feff_path, w_model=3.0, sigma_dw2=0.0, delta_e0=0.0):
    path = feff_path
    if path is None or path.r_eff <= 0 or sigma_dw2 < 0:
        raise ValueError(
            "Funke mother requires a positive FEFF path distance and damping"
        )
    # Map the theoretical samples to the measured coordinate, discarding invalid roots.
    valid = (path.k > 0) & (path.k**2 + delta_e0 / 3.81 > 0) & (path.lam > 0)
    kp = path.k[valid]
    k = np.sqrt(kp**2 + delta_e0 / 3.81)
    if len(k) < 6:
        raise ValueError("Insufficient FEFF samples for envelope fitting")
    amp = (
        path.degeneracy
        * path.effective_amplitude[valid]
        / (kp * path.r_eff**2)
        * np.exp(-2 * path.r_eff / path.lam[valid] - 2 * sigma_dw2 * kp**2)
    )
    model = k**w_model * amp * np.sin(2 * kp * path.r_eff + path.total_phase[valid])
    peaks = find_peaks(abs(model))[0]
    if not len(peaks):
        raise ValueError("FEFF model has no resolved oscillations")
    heights = abs(model[peaks])
    peaks = peaks[heights > np.r_[0.0, np.maximum.accumulate(heights)[:-1]]]
    if len(peaks) < 2:
        raise ValueError("Insufficient rising FEFF extrema to fit a mother")
    apex = peaks[-1]
    height = abs(model[apex])
    spline = PchipInterpolator(np.r_[k[0], k[peaks]], np.r_[0.0, abs(model[peaks])])
    # Estimate the tail from later extrema or the rising half-height width.
    later = find_peaks(abs(model))[0]
    later = later[(later > apex) & (abs(model[later]) > 0) & (abs(model[later]) < height)]
    with np.errstate(divide="ignore", under="ignore"):
        widths = (k[later] - k[apex]) / np.sqrt(-2 * np.log(abs(model[later]) / height))
    widths = widths[np.isfinite(widths) & (widths > 0)]
    width = (
        np.median(widths)
        if len(widths)
        else (k[apex] - brentq(lambda x: spline(x) - height / 2, k[0], k[apex]))
        / np.sqrt(2 * np.log(2))
    )
    _positive(width)

    def envelope(x):
        return np.where(
            x <= k[apex],
            spline(np.minimum(x, k[apex])),
            height * np.exp(-0.5 * ((x - k[apex]) / width) ** 2),
        )

    grid = np.linspace(k[0], k[apex] + 8 * width, max(2049, 4 * len(k)))
    env = envelope(grid)
    center = trapezoid(grid * env, grid) / trapezoid(env, grid)
    weights = np.sqrt(trapezoid_weights(k))

    def ls(r):
        angles = 2 * r * k
        basis = (weights * envelope(k))[:, None] * np.column_stack(
            (np.cos(angles), np.sin(angles))
        )
        coeff = np.linalg.lstsq(basis, weights * model, rcond=None)[0]
        return np.linalg.norm(basis @ coeff - weights * model), np.arctan2(
            -coeff[1], coeff[0]
        )

    trials = np.linspace(0.0, 2 * path.r_eff + 2, max(81, int(8 * np.ptp(k))))
    best = np.argmin([ls(r)[0] for r in trials])
    fit = minimize_scalar(
        lambda r: ls(r)[0],
        bounds=(trials[max(0, best - 1)], trials[min(len(trials) - 1, best + 1)]),
        method="bounded",
    ).x
    phase = ls(fit)[1]
    values = env * np.exp(1j * (2 * grid * fit + phase))
    # __call__ interpolates the envelope linearly between nodes.
    energy = np.dot(np.diff(grid), env[:-1]**2 + env[:-1]*env[1:] + env[1:]**2) / 3
    return FunkeMother(
        grid - center,
        values,
        env,
        fit,
        phase,
        center,
        trapezoid(values, grid),
        np.sqrt(energy),
    )


def compute_resolution(r_coord, params, feff_path=None, *, b=None):
    q = float(scale_q_from_r(r_coord, params))
    if params.wavelet == "feff_funke2007":
        mother = build_feff_funke2007_mother(
            feff_path, sigma_dw2=params.feff_sigma_dw2, delta_e0=params.feff_delta_e0
        )
        x, density = mother.x / q, mother.envelope**2
        mass = trapezoid(density, x)
        mean = trapezoid(x * density, x) / mass
        sk = np.sqrt(trapezoid((x - mean) ** 2 * density, x) / mass)
        return ResolutionInfo(
            r_coord,
            sk,
            np.nan,
            *_halfwidths(x, density),
            np.nan,
            np.nan,
            axis_unit="dimensionless",
            uncertainty_product=np.nan,
        )
    if params.wavelet == "cauchy":
        n = params.n_order
        cauchy_norm_l2(n)
        sk, sr = 1 / (q * np.sqrt(2 * n - 1)), q * np.sqrt(2 * n + 1) / 4
        mode, center = n * q / 2, (n + 0.5) * q / 2
        hk = np.sqrt(np.expm1(np.log(2) / (n + 1))) / q

        def half(z):
            return 2 * (n * np.log(z / n) - (z - n)) + np.log(2)

        lo = brentq(half, n * 1e-8, n)
        hi = brentq(half, n, 2 * n + 10)
        return ResolutionInfo(
            r_coord,
            sk,
            sr,
            hk,
            hk,
            mode - lo * q / 2,
            hi * q / 2 - mode,
            center - r_coord,
            sk * sr,
            True,
            r_mode_offset=mode - r_coord,
        )
    if params.wavelet == "morlet":
        k, s = params.kappa, params.sigma
        _positive(k, s)
        u = k * s
        d, ct = _morlet_d(u), np.exp(-0.75 * u * u)
        vx = s * s / 2 * (1 + ct * u * u / d)
        mean = k * (-np.expm1(-0.75 * u * u)) / d
        vz = 0.5 / s**2 + k * k * (1 - 0.5 * ct) / d - mean**2
        if u < 0.05:

            def energy(z):
                return (morlet_psi_hat(z, u, 1.0) / u) ** 2

            moments = [quad(lambda z: z**i * energy(z), -12, 12)[0] for i in range(3)]
            mean = moments[1] / moments[0] / s
            vz = moments[2] / moments[0] / s**2 - mean**2
        elif u > 12:
            vz = 0.5 / s**2
        sk, sr = np.sqrt(vx) / q, q * np.sqrt(vz) / 2
        hk, hr = np.sqrt(2 * np.log(2)) * np.array([sk, sr])
        return ResolutionInfo(
            r_coord, sk, sr, hk, hk, hr, hr, mean * q / 2 - r_coord, sk * sr,
            # The specified Gaussian-equivalent Morlet widths share the centroid.
            r_mode_offset=mean * q / 2 - r_coord,
        )
    if params.wavelet != "feff_local_filter" or feff_path is None:
        raise ValueError("Local resolution requires a FEFF path")
    path = feff_path
    bounds = np.sqrt(np.maximum(path.k[[0, -1]] ** 2 + params.feff_delta_e0 / 3.81, 0))
    k = np.linspace(*bounds, max(2049, 4 * len(path.k)))
    b = np.mean(bounds) if b is None else b
    kp, phase, amp, valid = feff_components(k, path, params)
    carrier = amp * np.exp(1j * (2 * r_coord * kp + phase))
    _positive(params.sigma)
    g = valid * np.exp(-0.5 * ((k - b) * q / params.sigma) ** 2)
    mass = trapezoid(g, k)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("No FEFF support at this coordinate")
    atom = g * (carrier - trapezoid(g * carrier, k) / mass)
    density = abs(atom) ** 2

    def moments(x, y):
        total = trapezoid(y, x)
        if not np.isfinite(total) or total <= 0:
            raise ValueError("FEFF resolution requires positive finite kernel energy")
        mu = trapezoid(x * y, x) / total
        return mu, np.sqrt(trapezoid((x - mu) ** 2 * y, x) / total)

    _, sk = moments(k, density)
    size = next_fast_len(len(k) * 8)
    freq = np.pi * fftshift(fftfreq(size, k[1] - k[0]))
    # Use the same finite-interval quadrature as the DC subtraction, so
    # the Fourier-domain atom also vanishes at zero frequency.
    power = abs(fftshift(fft(atom * trapezoid_weights(k), size))) ** 2
    center, sr = moments(freq, power)
    return ResolutionInfo(
        r_coord,
        sk,
        sr,
        *_halfwidths(k, density),
        *_halfwidths(freq, power),
        center - r_coord,
        sk * sr,
        True,
        r_mode_offset=freq[np.argmax(power)] - r_coord,
    )
