use crate::fourier::{invalid, linspace, median, trapezoid_weights};
use crate::models::*;
use num_complex::Complex64 as C;
use rustfft::FftPlanner;
use statrs::function::gamma::ln_gamma;
use std::{f64::consts::PI, sync::OnceLock};

fn positive(x: f64) -> bool {
    x > 0. && x.is_finite()
}
pub(crate) fn divisor(mode: MotherNormMode, norm: f64) -> f64 {
    if mode == MotherNormMode::UnitL2 {
        norm
    } else {
        1.
    }
}
fn morlet_d(u: f64) -> f64 {
    (-u * u).exp_m1() - 2. * (-0.75 * u * u).exp_m1()
}
pub fn morlet_norm_l2(kappa: f64, sigma: f64) -> CoreResult<f64> {
    if !positive(kappa) || !positive(sigma) {
        return invalid("Expected positive finite Morlet parameters");
    }
    Ok((morlet_d(kappa * sigma) / (2. * PI.sqrt() * sigma)).sqrt())
}
pub(crate) fn morlet(x: f64, k: f64, s: f64, norm: f64) -> C {
    let t = k * x;
    let real = -2. * (t / 2.).sin().powi(2) - (-0.5 * (k * s).powi(2)).exp_m1();
    C::new(real, t.sin()) * ((-0.5 * (x / s).powi(2)).exp() / ((2. * PI).sqrt() * s * norm))
}
pub fn morlet_psi(x: f64, kappa: f64, sigma: f64, mother_norm: MotherNormMode) -> CoreResult<C> {
    Ok(morlet(
        x,
        kappa,
        sigma,
        divisor(mother_norm, morlet_norm_l2(kappa, sigma)?),
    ))
}
fn morlet_hat(z: f64, k: f64, s: f64) -> f64 {
    let t = s * s * k * z;
    t.signum()
        * (-0.5 * (s * (z - k)).powi(2))
            .max(-0.5 * ((s * z).powi(2) + (s * k).powi(2)))
            .exp()
        * (-(-t.abs()).exp_m1())
}
pub fn morlet_psi_hat(
    z: f64,
    kappa: f64,
    sigma: f64,
    mother_norm: MotherNormMode,
) -> CoreResult<f64> {
    Ok(morlet_hat(z, kappa, sigma) / divisor(mother_norm, morlet_norm_l2(kappa, sigma)?))
}
pub(crate) fn integrate(a: f64, b: f64, f: impl Fn(f64) -> f64) -> f64 {
    static RULE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    let rule = RULE.get_or_init(|| {
        (0..32)
            .map(|j| {
                let mut x = (PI * (j as f64 + 0.75) / 64.5).cos();
                loop {
                    let (mut p, mut prev) = (1., 0.);
                    for i in 1..=64 {
                        let next = ((2 * i - 1) as f64 * x * p - (i - 1) as f64 * prev) / i as f64;
                        prev = p;
                        p = next
                    }
                    let dp = 64. * (prev - x * p) / (1. - x * x);
                    let dx = p / dp;
                    if dx.abs() < 2e-16 {
                        return (x, 2. / ((1. - x * x) * dp * dp));
                    }
                    x -= dx
                }
            })
            .collect()
    });
    let h = (b - a) / 2.;
    let c = a + h;
    h * rule
        .iter()
        .map(|(x, w)| w * (f(c - h * x) + f(c + h * x)))
        .sum::<f64>()
}
pub fn morlet_admissibility(kappa: f64, sigma: f64) -> CoreResult<(f64, f64)> {
    morlet_norm_l2(kappa, sigma)?;
    let u = kappa * sigma;
    let energy = |sign: f64| {
        [(u - 12.).max(0.), u, u + 12.]
            .into_iter()
            .scan(0., |a, b| {
                let lo = *a;
                *a = b;
                Some(if b - lo > 24. {
                    0.
                } else {
                    integrate(lo, b, |z| {
                        if z == 0. {
                            0.
                        } else {
                            morlet_hat(sign * z, u, 1.).powi(2) / z
                        }
                    })
                })
            })
            .sum()
    };
    Ok((energy(1.), energy(-1.)))
}
pub fn cauchy_norm_l2(n_order: f64) -> CoreResult<f64> {
    if !n_order.is_finite() || n_order <= 0.5 {
        return invalid("Cauchy order must exceed 1/2");
    }
    Ok(((0.5 * PI.ln() + ln_gamma(n_order + 0.5) - ln_gamma(n_order + 1.)) / 2.).exp())
}
pub(crate) fn cauchy(x: f64, n: f64, norm: f64) -> C {
    C::from_polar(
        (-(n + 1.) * 0.5 * (x * x).ln_1p()).exp() / norm,
        (n + 1.) * x.atan(),
    )
}
pub fn cauchy_psi(x: f64, n_order: f64, mother_norm: MotherNormMode) -> CoreResult<C> {
    Ok(cauchy(
        x,
        n_order,
        divisor(mother_norm, cauchy_norm_l2(n_order)?),
    ))
}
pub fn cauchy_psi_hat(z: f64, n_order: f64, mother_norm: MotherNormMode) -> CoreResult<f64> {
    let norm = divisor(mother_norm, cauchy_norm_l2(n_order)?);
    Ok(if z > 0. {
        2. * PI * (n_order * z.ln() - z - ln_gamma(n_order + 1.)).exp() / norm
    } else {
        0.
    })
}
pub fn cauchy_admissibility(n_order: f64) -> CoreResult<(f64, f64)> {
    cauchy_norm_l2(n_order)?;
    Ok((
        (2. * (2. * PI).ln() + ln_gamma(2. * n_order)
            - 2. * ln_gamma(n_order + 1.)
            - 2. * n_order * 2f64.ln())
        .exp(),
        0.,
    ))
}
// Bounded Brent search, including the stopping rule used by SciPy.
fn bounded(mut a: f64, mut b: f64, tol: f64, f: impl Fn(f64) -> f64) -> f64 {
    let golden = (3. - 5f64.sqrt()) / 2.;
    let mut x = a + golden * (b - a);
    let (mut w, mut v) = (x, x);
    let mut fx = f(x);
    let (mut fw, mut fv) = (fx, fx);
    let (mut e, mut d) = (0f64, 0f64);
    for _ in 0..500 {
        let mid = (a + b) / 2.;
        let t = 2.2e-16f64.sqrt() * x.abs() + tol / 3.;
        if (x - mid).abs() <= 2. * t - (b - a) / 2. {
            break;
        }
        let mut parabola = false;
        if e.abs() > t {
            let r = (x - w) * (fx - fv);
            let q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            let q = 2. * (q - r);
            if q > 0. {
                p = -p
            }
            let q = q.abs();
            let old = e;
            e = d;
            if p.abs() < (0.5 * q * old).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                parabola = true;
                if x + d - a < 2. * t || b - x - d < 2. * t {
                    d = if mid >= x { t } else { -t }
                }
            }
        }
        if !parabola {
            e = if x >= mid { a - x } else { b - x };
            d = golden * e
        }
        let u = x + if d >= 0. { d.max(t) } else { d.min(-t) };
        let fu = f(u);
        if fu <= fx {
            if u >= x {
                a = x
            } else {
                b = x
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu
        } else {
            if u < x {
                a = u
            } else {
                b = u
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu
            }
        }
    }
    x
}
pub fn single_tone_ridge_z(p: &WTParams) -> CoreResult<f64> {
    let shift = if p.norm_mode == NormMode::L1 { 0. } else { 0.5 };
    match p.wavelet {
        WaveletKind::Cauchy => {
            cauchy_norm_l2(p.n_order)?;
            Ok(p.n_order + shift)
        }
        WaveletKind::Morlet => {
            morlet_norm_l2(p.kappa, p.sigma)?;
            Ok(bounded(
                (p.kappa - 6. / p.sigma).max(0.),
                p.kappa + 6. / p.sigma,
                1e-13,
                |z| -z.powf(shift) * morlet_hat(z, p.kappa, p.sigma),
            ))
        }
        _ => invalid("Ridge calibration requires analytic mother"),
    }
}
pub fn scale_q_from_r(r: &[f64], p: &WTParams) -> CoreResult<Vec<f64>> {
    if r.iter().any(|&v| !positive(v)) {
        return invalid("Expected positive finite scale coordinates");
    }
    if p.wavelet == WaveletKind::FeffFunke2007 {
        return Ok(r.iter().map(|v| 1. / v).collect());
    }
    let center = match p.axis_basis {
        AxisBasis::SingleToneRidge => single_tone_ridge_z(p)?,
        AxisBasis::KernelFrequency => {
            if p.wavelet == WaveletKind::Cauchy {
                p.n_order
            } else {
                p.kappa
            }
        }
        _ => return invalid("Physical axis requires frequency calibration"),
    };
    if !positive(center) {
        return invalid("Invalid center frequency");
    }
    Ok(r.iter().map(|v| 2. * v / center).collect())
}
pub(crate) fn interval(x: &[f64], v: f64) -> usize {
    x.partition_point(|&p| p < v)
        .saturating_sub(1)
        .min(x.len() - 2)
}
pub(crate) fn interp(x: &[f64], y: &[f64], v: f64) -> f64 {
    let i = interval(x, v);
    y[i] + (v - x[i]) * ((y[i + 1] - y[i]) / (x[i + 1] - x[i]))
}
pub(crate) fn validate_path(path: &FeffPath) -> CoreResult<()> {
    trapezoid_weights(&path.k)?;
    for col in [
        &path.real_2phc,
        &path.phase_feff,
        &path.mag_feff,
        &path.red_factor,
        &path.lam,
    ] {
        if col.len() != path.k.len() || col.iter().any(|v| !v.is_finite()) {
            return invalid("Invalid FEFF column");
        }
    }
    Ok(())
}
pub struct FeffComponents {
    pub kp: Vec<f64>,
    pub phase: Vec<f64>,
    pub amp: Vec<f64>,
    pub valid: Vec<bool>,
}
pub fn feff_components(k: &[f64], path: &FeffPath, p: &WTParams) -> CoreResult<FeffComponents> {
    validate_path(path)?;
    let phases = path.total_phase();
    let amps = path.effective_amplitude();
    let mut out = FeffComponents {
        kp: vec![],
        phase: vec![],
        amp: vec![],
        valid: vec![],
    };
    for &v in k {
        let sq = v * v - p.feff_delta_e0 / 3.81;
        let kp = sq.max(0.).sqrt();
        let valid = v >= 0. && sq >= 0. && kp >= path.k[0] && kp <= path.k[path.k.len() - 1];
        out.kp.push(kp);
        out.valid.push(valid);
        out.phase.push(if valid {
            interp(&path.k, &phases, kp)
        } else {
            0.
        });
        out.amp.push(if !valid {
            0.
        } else if p.feff_filter_mode == FeffFilterMode::PhaseOnly {
            1.
        } else {
            interp(&path.k, &amps, kp) * (-2. * p.feff_sigma_dw2 * kp.powi(2)).exp()
        });
    }
    Ok(out)
}
#[derive(Debug, Clone)]
pub struct FunkeMother {
    pub x: Vec<f64>,
    pub values: Vec<C>,
    pub envelope: Vec<f64>,
    pub r_fit: f64,
    pub phase_fit: f64,
    pub k_grav: f64,
    pub dc_residual: C,
    pub norm_l2: f64,
}
impl FunkeMother {
    pub fn eval(&self, x: f64) -> C {
        if self.x.len() < 2 || x < self.x[0] || x > self.x[self.x.len() - 1] {
            return C::default();
        }
        C::from_polar(
            interp(&self.x, &self.envelope, x),
            2. * (x + self.k_grav) * self.r_fit + self.phase_fit,
        )
    }
}

fn root(mut a: f64, mut b: f64, f: impl Fn(f64) -> f64) -> f64 {
    // Brent's bracketed root search. Keep b as the best endpoint and
    // fall back to bisection when interpolation fails to reduce the bracket.
    let (mut fa, mut fb) = (f(a), f(b));
    if fa.abs() < fb.abs() {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }
    let (mut c, mut fc, mut d) = (a, fa, a);
    let mut bisected = true;
    for _ in 0..128 {
        let tol = 4. * f64::EPSILON * b.abs().max(1.);
        if fb == 0. || (b - a).abs() <= tol {
            return b;
        }
        let mut s = if fa != fc && fb != fc {
            a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
        } else {
            b - fb * (b - a) / (fb - fa)
        };
        let edge = 0.75 * a + 0.25 * b;
        let previous = if bisected {
            (b - c).abs()
        } else {
            (c - d).abs()
        };
        bisected = !(s > edge.min(b) && s < edge.max(b))
            || (s - b).abs() >= previous / 2.
            || previous < tol;
        if bisected {
            s = a + (b - a) / 2.;
        }
        let fs = f(s);
        d = c;
        c = b;
        fc = fb;
        if fs.is_sign_positive() == fa.is_sign_positive() {
            a = s;
            fa = fs;
        } else {
            b = s;
            fb = fs;
        }
        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
    }
    b
}
fn pchip_derivatives(x: &[f64], y: &[f64]) -> Vec<f64> {
    let h: Vec<_> = x.windows(2).map(|v| v[1] - v[0]).collect();
    let m: Vec<_> = y
        .windows(2)
        .zip(&h)
        .map(|(v, h)| (v[1] - v[0]) / h)
        .collect();
    let edge = |a: usize, b: usize| {
        let v = ((2. * h[a] + h[b]) * m[a] - h[a] * m[b]) / (h[a] + h[b]);
        if v.signum() != m[a].signum() {
            0.
        } else if m[a].signum() != m[b].signum() && v.abs() > 3. * m[a].abs() {
            3. * m[a]
        } else {
            v
        }
    };
    let mut d = vec![0.; x.len()];
    let n = m.len();
    d[0] = edge(0, 1);
    d[n] = edge(n - 1, n - 2);
    for i in 1..n {
        let w1 = 2. * h[i] + h[i - 1];
        let w2 = h[i] + 2. * h[i - 1];
        if m[i] * m[i - 1] > 0. {
            d[i] = (w1 + w2) / (w1 / m[i - 1] + w2 / m[i])
        }
    }
    d
}
pub fn build_feff_funke2007_mother(
    path: &FeffPath,
    w_model: f64,
    sigma_dw2: f64,
    delta_e0: f64,
) -> CoreResult<FunkeMother> {
    validate_path(path)?;
    if !positive(path.r_eff) || sigma_dw2 < 0. {
        return invalid("Invalid FEFF distance or damping");
    }
    let phases = path.total_phase();
    let amps = path.effective_amplitude();
    let (mut k, mut model) = (vec![], vec![]);
    for (i, &kp) in path.k.iter().enumerate() {
        let sq = kp * kp + delta_e0 / 3.81;
        if kp > 0. && sq > 0. && path.lam[i] > 0. {
            let x = sq.sqrt();
            k.push(x);
            model.push(
                x.powf(w_model) * path.degeneracy * amps[i] / (kp * path.r_eff.powi(2))
                    * (-2. * path.r_eff / path.lam[i] - 2. * sigma_dw2 * kp * kp).exp()
                    * (2. * kp * path.r_eff + phases[i]).sin(),
            )
        }
    }
    if k.len() < 6 {
        return invalid("Insufficient FEFF samples");
    }
    let mut peaks = vec![];
    let mut i = 1;
    while i + 1 < k.len() {
        let start = i;
        let v = model[i].abs();
        while i + 1 < k.len() && model[i + 1].abs() == v {
            i += 1
        }
        if i + 1 < k.len() && v > model[start - 1].abs() && v > model[i + 1].abs() {
            peaks.push((i + start) / 2)
        }
        i += 1
    }
    let mut px = vec![k[0]];
    let mut py = vec![0.];
    for &j in &peaks {
        if model[j].abs() > *py.last().unwrap() {
            px.push(k[j]);
            py.push(model[j].abs())
        }
    }
    if px.len() < 3 {
        return invalid("Insufficient rising FEFF extrema");
    }
    let apex = *px.last().unwrap();
    let height = *py.last().unwrap();
    let d = pchip_derivatives(&px, &py);
    let spline = |x: f64| {
        let j = interval(&px, x);
        let h = px[j + 1] - px[j];
        let t = (x - px[j]) / h;
        (1. - t).powi(2) * ((1. + 2. * t) * py[j] + t * h * d[j])
            + t * t * ((3. - 2. * t) * py[j + 1] + (t - 1.) * h * d[j + 1])
    };
    let widths: Vec<_> = peaks
        .iter()
        .filter(|&&j| k[j] > apex && model[j].abs() > 0. && model[j].abs() < height)
        .map(|&j| (k[j] - apex) / (-2. * (model[j].abs() / height).ln()).sqrt())
        .filter(|&v| positive(v))
        .collect();
    let width = if widths.is_empty() {
        (apex - root(k[0], apex, |x| spline(x) - height / 2.)) / (2. * 2f64.ln()).sqrt()
    } else {
        median(&widths)
    };
    if !positive(width) {
        return invalid("Invalid FEFF envelope width");
    }
    let envelope = |x: f64| {
        if x <= apex {
            spline(x)
        } else {
            height * (-0.5 * ((x - apex) / width).powi(2)).exp()
        }
    };
    let grid = linspace(k[0], apex + 8. * width, 2049.max(4 * k.len()));
    let env: Vec<_> = grid.iter().copied().map(envelope).collect();
    let weights = trapezoid_weights(&grid)?;
    let mass: f64 = weights.iter().zip(&env).map(|(w, y)| w * y).sum();
    let center = weights
        .iter()
        .zip(&env)
        .zip(&grid)
        .map(|((w, y), x)| w * y * x)
        .sum::<f64>()
        / mass;
    let w = trapezoid_weights(&k)?;
    let ek: Vec<_> = k.iter().copied().map(envelope).collect();
    let ls = |r: f64| {
        let (mut cc, mut cs, mut ss, mut cy, mut sy) = (0., 0., 0., 0., 0.);
        for j in 0..k.len() {
            let (s, c) = (2. * r * k[j]).sin_cos();
            let c = c * ek[j];
            let s = s * ek[j];
            cc += w[j] * c * c;
            ss += w[j] * s * s;
            cs += w[j] * s * c;
            cy += w[j] * c * model[j];
            sy += w[j] * s * model[j]
        }
        let det = cc * ss - cs * cs;
        let (a, b) = if det > 0. {
            ((cy * ss - sy * cs) / det, (sy * cc - cy * cs) / det)
        } else {
            (cy / cc, 0.)
        };
        let loss = (0..k.len())
            .map(|j| {
                let (s, c) = (2. * r * k[j]).sin_cos();
                w[j] * (ek[j] * (a * c + b * s) - model[j]).powi(2)
            })
            .sum::<f64>()
            .sqrt();
        (loss, (-b).atan2(a))
    };
    let trials = linspace(
        0.,
        2. * path.r_eff + 2.,
        81.max((8. * (k[k.len() - 1] - k[0])) as usize),
    );
    let best = argmin(&trials, |r| ls(r).0);
    let fit = bounded(
        trials[best.saturating_sub(1)],
        trials[(best + 1).min(trials.len() - 1)],
        1e-5,
        |r| ls(r).0,
    );
    let phase = ls(fit).1;
    let values: Vec<_> = grid
        .iter()
        .zip(&env)
        .map(|(x, e)| C::from_polar(*e, 2. * x * fit + phase))
        .collect();
    let dc_residual = values.iter().zip(weights).map(|(z, w)| z * w).sum();
    let norm_l2 = (grid
        .windows(2)
        .zip(env.windows(2))
        .map(|(x, y)| (x[1] - x[0]) * (y[0] * y[0] + y[0] * y[1] + y[1] * y[1]))
        .sum::<f64>()
        / 3.)
        .sqrt();
    Ok(FunkeMother {
        x: grid.iter().map(|v| v - center).collect(),
        values,
        envelope: env,
        r_fit: fit,
        phase_fit: phase,
        k_grav: center,
        dc_residual,
        norm_l2,
    })
}
fn argmin(v: &[f64], f: impl Fn(f64) -> f64) -> usize {
    let (mut idx, mut best) = (0, f(v[0]));
    for (i, &x) in v.iter().enumerate().skip(1) {
        let y = f(x);
        if y < best {
            idx = i;
            best = y
        }
    }
    idx
}
fn moments(x: &[f64], y: &[f64]) -> CoreResult<(f64, f64)> {
    let weights = trapezoid_weights(x)?;
    let avg = |f: &dyn Fn(f64) -> f64| {
        x.iter()
            .zip(y)
            .zip(&weights)
            .map(|((&x, y), w)| f(x) * y * w)
            .sum::<f64>()
    };
    let mass = avg(&|_| 1.);
    if !positive(mass) {
        return invalid("Kernel needs positive finite energy");
    }
    let mean = avg(&|x| x) / mass;
    Ok((mean, (avg(&|x| (x - mean).powi(2)) / mass).sqrt()))
}
fn widths(x: &[f64], y: &[f64]) -> (f64, f64) {
    let i = argmin(y, |v| -v);
    let h = y[i] / 2.;
    if h <= 0. {
        return (0., 0.);
    }
    let cross = |j: usize| x[j] + (h - y[j]) * (x[j + 1] - x[j]) / (y[j + 1] - y[j]);
    let lo = (0..i).rev().find(|&j| y[j] <= h).map_or(x[0], cross);
    let hi = (i + 1..x.len())
        .find(|&j| y[j] <= h)
        .map_or(x[x.len() - 1], |j| cross(j - 1));
    (x[i] - lo, hi - x[i])
}
pub(crate) fn smooth_len(n: usize, primes: &[usize]) -> usize {
    (n..)
        .find(|&v| {
            let mut k = v;
            for p in primes {
                while k % p == 0 {
                    k /= p
                }
            }
            k == 1
        })
        .unwrap()
}
pub fn compute_resolution(
    r_coord: f64,
    p: &WTParams,
    feff: Option<&FeffPath>,
    b: Option<f64>,
) -> CoreResult<ResolutionInfo> {
    let q = scale_q_from_r(&[r_coord], p)?[0];
    let mut res = ResolutionInfo {
        r_coord,
        sigma_k: 0.,
        sigma_r: f64::NAN,
        fwhm_k_left: 0.,
        fwhm_k_right: 0.,
        fwhm_r_left: f64::NAN,
        fwhm_r_right: f64::NAN,
        r_center_offset: 0.,
        uncertainty_product: f64::NAN,
        is_asymmetric: false,
        axis_unit: "Å".into(),
        r_mode_offset: 0.,
    };
    match p.wavelet {
        WaveletKind::Cauchy => {
            let n = p.n_order;
            cauchy_norm_l2(n)?;
            res.sigma_k = 1. / (q * (2. * n - 1.).sqrt());
            res.sigma_r = q * (2. * n + 1.).sqrt() / 4.;
            res.fwhm_k_left = (2f64.ln() / (n + 1.)).exp_m1().sqrt() / q;
            res.fwhm_k_right = res.fwhm_k_left;
            let half = |z: f64| 2. * (n * (z / n).ln() - (z - n)) + 2f64.ln();
            res.fwhm_r_left = (n - root(n * 1e-8, n, half)) * q / 2.;
            res.fwhm_r_right = (root(n, 2. * n + 10., half) - n) * q / 2.;
            res.r_mode_offset = n * q / 2. - r_coord;
            res.r_center_offset = (n + 0.5) * q / 2. - r_coord;
            res.is_asymmetric = true;
        }
        WaveletKind::Morlet => {
            let (k, s) = (p.kappa, p.sigma);
            morlet_norm_l2(k, s)?;
            let u = k * s;
            let d = morlet_d(u);
            let ct = (-0.75 * u * u).exp();
            res.sigma_k = (s * s / 2. * (1. + ct * u * u / d)).sqrt() / q;
            let mut mean = k * (-(-0.75 * u * u).exp_m1()) / d;
            let mut vz = 0.5 / s.powi(2);
            if u < 0.05 {
                let m = |i: i32| {
                    integrate(-12., 0., |z| z.powi(i) * (morlet_hat(z, u, 1.) / u).powi(2))
                        + integrate(0., 12., |z| z.powi(i) * (morlet_hat(z, u, 1.) / u).powi(2))
                };
                mean = m(1) / m(0) / s;
                vz = m(2) / m(0) / s.powi(2) - mean * mean
            } else if u <= 12. {
                vz += k * k * (1. - 0.5 * ct) / d - mean * mean
            }
            res.sigma_r = q * vz.sqrt() / 2.;
            let h = (2. * 2f64.ln()).sqrt();
            res.fwhm_k_left = h * res.sigma_k;
            res.fwhm_k_right = res.fwhm_k_left;
            res.fwhm_r_left = h * res.sigma_r;
            res.fwhm_r_right = res.fwhm_r_left;
            res.r_center_offset = mean * q / 2. - r_coord;
            res.r_mode_offset = res.r_center_offset;
        }
        WaveletKind::FeffFunke2007 => {
            let m = build_feff_funke2007_mother(
                feff.ok_or_else(|| CoreError::InvalidInput("Missing FEFF path".into()))?,
                3.,
                p.feff_sigma_dw2,
                p.feff_delta_e0,
            )?;
            let x: Vec<_> = m.x.iter().map(|v| v / q).collect();
            let y: Vec<_> = m.envelope.iter().map(|v| v * v).collect();
            res.sigma_k = moments(&x, &y)?.1;
            (res.fwhm_k_left, res.fwhm_k_right) = widths(&x, &y);
            res.axis_unit = "dimensionless".into();
        }
        WaveletKind::FeffLocalFilter => {
            let path = feff.ok_or_else(|| CoreError::InvalidInput("Missing FEFF path".into()))?;
            validate_path(path)?;
            if !positive(p.sigma) {
                return invalid("Expected positive Gaussian width");
            }
            let bound = |v: f64| (v * v + p.feff_delta_e0 / 3.81).max(0.).sqrt();
            let lo = bound(path.k[0]);
            let hi = bound(path.k[path.k.len() - 1]);
            let k = linspace(lo, hi, 2049.max(4 * path.k.len()));
            let b = b.unwrap_or((lo + hi) / 2.);
            let c = feff_components(&k, path, p)?;
            let w = trapezoid_weights(&k)?;
            let a: Vec<_> = (0..k.len())
                .map(|i| C::from_polar(c.amp[i], 2. * r_coord * c.kp[i] + c.phase[i]))
                .collect();
            let g: Vec<_> = (0..k.len())
                .map(|i| {
                    if c.valid[i] {
                        (-0.5 * ((k[i] - b) * q / p.sigma).powi(2)).exp()
                    } else {
                        0.
                    }
                })
                .collect();
            let mass = g.iter().zip(&w).map(|(v, w)| v * w).sum::<f64>();
            if !positive(mass) {
                return invalid("No FEFF support at this coordinate");
            }
            let dc = (0..k.len()).map(|i| g[i] * a[i] * w[i]).sum::<C>() / mass;
            let mut atom: Vec<_> = (0..k.len()).map(|i| g[i] * (a[i] - dc)).collect();
            let y: Vec<_> = atom.iter().map(|v| v.norm_sqr()).collect();
            res.sigma_k = moments(&k, &y)?.1;
            (res.fwhm_k_left, res.fwhm_k_right) = widths(&k, &y);
            let size = smooth_len(8 * k.len(), &[2, 3, 5, 7, 11]);
            for (z, w) in atom.iter_mut().zip(w) {
                *z *= w
            }
            atom.resize(size, C::default());
            FftPlanner::new().plan_fft_forward(size).process(&mut atom);
            atom.rotate_right(size / 2);
            let freq: Vec<_> = (0..size)
                .map(|i| PI * ((i as f64 - (size / 2) as f64) / (size as f64 * (k[1] - k[0]))))
                .collect();
            let power: Vec<_> = atom.iter().map(|z| z.norm_sqr()).collect();
            let (mean, sr) = moments(&freq, &power)?;
            res.sigma_r = sr;
            (res.fwhm_r_left, res.fwhm_r_right) = widths(&freq, &power);
            res.r_center_offset = mean - r_coord;
            res.r_mode_offset = freq[argmin(&power, |v| -v)] - r_coord;
            res.is_asymmetric = true
        }
    }
    res.uncertainty_product = res.sigma_k * res.sigma_r;
    Ok(res)
}
