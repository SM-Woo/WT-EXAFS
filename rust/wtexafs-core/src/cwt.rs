use crate::{fourier::*, models::*, wavelets::*};
use num_complex::Complex64 as C;
use rustfft::{Fft, FftPlanner};
use sha2::{Digest, Sha256};
use statrs::distribution::{ContinuousCDF, StudentsT};
use std::{f64::consts::PI, sync::Arc};

struct Convolution {
    lags: Vec<f64>,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}
struct Quadrature<'a> {
    x: &'a [f64],
    b: &'a [f64],
    fft: Option<Convolution>,
}
impl<'a> Quadrature<'a> {
    fn new(x: &'a [f64], b: &'a [f64], fast: bool) -> Self {
        let dk = (x[x.len() - 1] - x[0]) / (x.len() - 1) as f64;
        let uniform = |v: &[f64]| v.windows(2).all(|v| (v[1] - v[0] - dk).abs() <= 1e-10 * dk);
        let fft = if fast && uniform(x) && uniform(b) {
            let lags: Vec<_> = (0..x.len() + b.len() - 1)
                .map(|i| b[0] - x[x.len() - 1] + i as f64 * dk)
                .collect();
            let size = smooth_len(x.len() + lags.len() - 1, &[2, 3, 5]);
            let mut planner = FftPlanner::new();
            Some(Convolution {
                lags,
                forward: planner.plan_fft_forward(size),
                inverse: planner.plan_fft_inverse(size),
            })
        } else {
            None
        };
        Self { x, b, fft }
    }
    fn apply(&self, values: &[C], kernel: impl Fn(f64) -> C) -> Vec<C> {
        if let Some(plan) = &self.fft {
            let n = plan.forward.len();
            let mut v = values.to_vec();
            v.resize(n, C::default());
            let mut g: Vec<_> = plan.lags.iter().copied().map(kernel).collect();
            g.resize(n, C::default());
            plan.forward.process(&mut v);
            plan.forward.process(&mut g);
            for (z, t) in v.iter_mut().zip(g) {
                *z *= t
            }
            plan.inverse.process(&mut v);
            v[self.x.len() - 1..self.x.len() - 1 + self.b.len()]
                .iter()
                .map(|z| z / n as f64)
                .collect()
        } else {
            self.b
                .iter()
                .map(|b| {
                    self.x
                        .iter()
                        .zip(values)
                        .map(|(x, v)| kernel(b - x) * v)
                        .sum()
                })
                .collect()
        }
    }
}
struct Mother<'a> {
    params: &'a WTParams,
    norm: f64,
    constants: Option<(f64, f64)>,
    funke: Option<FunkeMother>,
    area: Vec<f64>,
    student: Option<StudentsT>,
}
impl<'a> Mother<'a> {
    fn new(p: &'a WTParams, path: Option<&FeffPath>) -> CoreResult<Self> {
        let (mut funke, mut area, mut student) = (None, vec![], None);
        let (norm, constants) = match p.wavelet {
            WaveletKind::Morlet => (
                morlet_norm_l2(p.kappa, p.sigma)?,
                Some(morlet_admissibility(p.kappa, p.sigma)?),
            ),
            WaveletKind::Cauchy => {
                let norm = cauchy_norm_l2(p.n_order)?;
                student = StudentsT::new(0., 1., 2. * p.n_order + 1.).ok();
                (norm, Some(cauchy_admissibility(p.n_order)?))
            }
            WaveletKind::FeffFunke2007 => {
                let m = build_feff_funke2007_mother(
                    path.ok_or_else(|| CoreError::InvalidInput("Missing FEFF path".into()))?,
                    3.,
                    p.feff_sigma_dw2,
                    p.feff_delta_e0,
                )?;
                area.push(0.);
                for (x, y) in m.x.windows(2).zip(m.envelope.windows(2)) {
                    area.push(
                        area.last().unwrap()
                            + (x[1] - x[0]) * (y[0] * y[0] + y[0] * y[1] + y[1] * y[1]) / 3.,
                    )
                }
                let norm = m.norm_l2;
                funke = Some(m);
                (norm, None)
            }
            _ => return invalid("Local FEFF requires a position-dependent kernel"),
        };
        Ok(Self {
            params: p,
            norm,
            constants,
            funke,
            area,
            student,
        })
    }
    fn eval(&self, x: f64) -> C {
        let p = self.params;
        let d = divisor(p.mother_norm, self.norm);
        match p.wavelet {
            WaveletKind::Morlet => morlet(x, p.kappa, p.sigma, d),
            WaveletKind::Cauchy => cauchy(x, p.n_order, d),
            _ => self.funke.as_ref().unwrap().eval(x) / d,
        }
    }
    fn support(&self, a: f64, z: f64) -> f64 {
        if let Some(t) = &self.student {
            let scale = (2. * self.params.n_order + 1.).sqrt();
            // Near zero the usual beta argument rounds to one. Integrate the
            // short central interval directly to preserve sub-grid offsets.
            let cdf = |x: f64| {
                if (x * scale).abs() < 0.25 {
                    0.5 + integrate(0., x, |v| {
                        (-(self.params.n_order + 1.) * (v * v).ln_1p()).exp()
                    }) / self.norm.powi(2)
                } else {
                    t.cdf(x * scale)
                }
            };
            return cdf(z) - cdf(a);
        }
        if let Some(m) = &self.funke {
            let primitive = |v: f64| {
                let v = v.clamp(m.x[0], m.x[m.x.len() - 1]);
                let i = interval(&m.x, v);
                let h = v - m.x[i];
                let y = m.envelope[i];
                let slope = (m.envelope[i + 1] - y) / (m.x[i + 1] - m.x[i]);
                self.area[i] + h * (y * y + h * (y * slope + h * slope * slope / 3.))
            };
            return (primitive(z) - primitive(a)) / self.area.last().unwrap();
        }
        let s = self.params.sigma;
        let u = self.params.kappa * s;
        let (a, z) = ((a / s).clamp(-10., 10.), (z / s).clamp(-10., 10.));
        if u >= 10. {
            return 0.5 * (statrs::function::erf::erf(z) - statrs::function::erf::erf(a));
        }
        // Short panels resolve the carrier oscillations even near the Gaussian limit.
        let panels = ((z - a) / 4.).ceil().max(1.) as usize;
        let h = (z - a) / panels as f64;
        (0..panels)
            .map(|i| {
                integrate(a + i as f64 * h, a + (i + 1) as f64 * h, |x| {
                    morlet(s * x, self.params.kappa, s, 1.).norm_sqr()
                })
            })
            .sum::<f64>()
            * s
            / self.norm.powi(2)
    }
}
// Not-a-knot spline using the tridiagonal first-derivative equations.
fn spline(x: &[f64], y: &[f64], grid: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 2 {
        return grid.iter().map(|&v| interp(x, y, v)).collect();
    }
    let h: Vec<_> = x.windows(2).map(|p| p[1] - p[0]).collect();
    let m: Vec<_> = y
        .windows(2)
        .zip(&h)
        .map(|(p, h)| (p[1] - p[0]) / h)
        .collect();
    let mut d = vec![0.; n];
    if n == 3 {
        let curvature = (m[1] - m[0]) / (h[0] + h[1]);
        for i in 0..3 {
            d[i] = m[0] + curvature * (2. * (x[i] - x[0]) - h[0])
        }
    } else {
        let mut diag = vec![0.; n];
        let mut upper = vec![0.; n];
        let mut lower = vec![0.; n];
        for i in 1..n - 1 {
            lower[i] = h[i];
            diag[i] = 2. * (h[i - 1] + h[i]);
            upper[i] = h[i - 1];
            d[i] = 3. * (h[i] * m[i - 1] + h[i - 1] * m[i])
        }
        let span = x[2] - x[0];
        diag[0] = h[1];
        upper[0] = span;
        d[0] = ((h[0] + 2. * span) * h[1] * m[0] + h[0] * h[0] * m[1]) / span;
        let span = x[n - 1] - x[n - 3];
        diag[n - 1] = h[n - 3];
        lower[n - 1] = span;
        d[n - 1] =
            (h[n - 2] * h[n - 2] * m[n - 3] + (2. * span + h[n - 2]) * h[n - 3] * m[n - 2]) / span;
        for i in 1..n {
            let f = lower[i] / diag[i - 1];
            diag[i] -= f * upper[i - 1];
            d[i] -= f * d[i - 1]
        }
        d[n - 1] /= diag[n - 1];
        for i in (0..n - 1).rev() {
            d[i] = (d[i] - upper[i] * d[i + 1]) / diag[i]
        }
    }
    grid.iter()
        .map(|&v| {
            let i = interval(x, v);
            let t = (v - x[i]) / h[i];
            (1. - t).powi(2) * ((1. + 2. * t) * y[i] + t * h[i] * d[i])
                + t * t * ((3. - 2. * t) * y[i + 1] + (t - 1.) * h[i] * d[i + 1])
        })
        .collect()
}
struct Prepared {
    k: Vec<f64>,
    y: Vec<f64>,
    win: Vec<f64>,
    gaps: Vec<f64>,
}
fn prepare(spectrum: &Spectrum, p: &WTParams) -> CoreResult<Prepared> {
    let (x, y) = spectrum.weighted(p.w_target)?;
    trapezoid_weights(&x)?;
    if y.iter().any(|v| !v.is_finite()) {
        return invalid("Signal must be finite");
    }
    let lo = p.k_min.unwrap_or(x[0]).max(x[0]);
    let hi = p.k_max.unwrap_or(x[x.len() - 1]).min(x[x.len() - 1]);
    if hi <= lo {
        return invalid("No measured k interval");
    }
    let gaps = x
        .windows(2)
        .filter(|s| s[0] < hi && s[1] > lo)
        .map(|s| s[1] - s[0])
        .collect();
    let (k, y) = if p.grid_mode == GridMode::NonuniformDirect {
        let a = x.partition_point(|&v| v < lo);
        let z = x.partition_point(|&v| v <= hi);
        (x[a..z].to_vec(), y[a..z].to_vec())
    } else {
        if !p.dk_resample.is_finite() || p.dk_resample <= 0. {
            return invalid("Sampling interval must be positive");
        }
        let count = ((hi - lo) / p.dk_resample).round_ties_even();
        if count >= usize::MAX as f64 {
            return invalid("Sampling interval too small");
        }
        let k = linspace(lo, hi, 2.max(count as usize + 1));
        let y = if x.len() == k.len()
            && x.iter()
                .zip(&k)
                .all(|(a, b)| (a - b).abs() <= 1e-13 + 1e-14 * a.abs())
        {
            y
        } else if p.interpolation == InterpolationKind::Cubic {
            spline(&x, &y, &k)
        } else {
            k.iter().map(|&v| interp(&x, &y, v)).collect()
        };
        (k, y)
    };
    trapezoid_weights(&k)?;
    let win = make_window(&k, lo, hi, p.window, p.window_taper, p.kaiser_beta)?;
    Ok(Prepared { k, y, win, gaps })
}
fn peak(k: &[f64], r: &[f64], w: &[C], valid: &[bool], support: &[f64]) -> Option<PeakInfo> {
    let mut best = None;
    for (i, z) in w.iter().enumerate() {
        if valid[i] && best.is_none_or(|j: usize| z.norm() > w[j].norm()) {
            best = Some(i)
        }
    }
    let idx = best?;
    let (i, j) = (idx / k.len(), idx % k.len());
    let z = w[idx];
    let mag = z.norm();
    let boundary = i == 0
        || j == 0
        || i + 1 == r.len()
        || j + 1 == k.len()
        || (i - 1..=i + 1).any(|a| (j - 1..=j + 1).any(|b| !valid[a * k.len() + b]));
    Some(PeakInfo {
        k_peak: k[j],
        r_peak: r[i],
        magnitude: mag,
        real: z.re,
        imag: z.im,
        phase: (mag > 0.).then(|| z.arg()),
        coi_support: support[idx],
        on_boundary: boundary,
        is_tied: w
            .iter()
            .zip(valid)
            .filter(|(v, ok)| **ok && (v.norm() - mag).abs() <= 1e-12 * mag)
            .count()
            > 1,
    })
}
struct LocalGrid {
    coords: Vec<f64>,
    weights: Vec<f64>,
    components: FeffComponents,
}
impl LocalGrid {
    fn new(coords: Vec<f64>, path: &FeffPath, p: &WTParams) -> CoreResult<Self> {
        let components = feff_components(&coords, path, p)?;
        let mut weights = trapezoid_weights(&coords)?;
        for (w, v) in weights.iter_mut().zip(&components.valid) {
            if !v {
                *w = 0.
            }
        }
        Ok(Self {
            coords,
            weights,
            components,
        })
    }
    fn carrier(&self, r: f64) -> Vec<C> {
        let c = &self.components;
        (0..self.coords.len())
            .map(|i| C::from_polar(c.amp[i], 2. * r * c.kp[i] + c.phase[i]))
            .collect()
    }
}
struct Local<'a> {
    measured: LocalGrid,
    extended: Option<LocalGrid>,
    indices: Vec<usize>,
    p: &'a WTParams,
}
impl<'a> Local<'a> {
    fn new(k: &[f64], path: &FeffPath, p: &'a WTParams) -> CoreResult<Self> {
        let components = feff_components(k, path, p)?;
        let indices: Vec<_> = (0..k.len()).filter(|&i| components.valid[i]).collect();
        if indices.len() < 2 {
            return invalid("Insufficient overlapping FEFF support");
        }
        let x: Vec<_> = indices.iter().map(|&i| k[i]).collect();
        let bounds = |v: f64| (v * v + p.feff_delta_e0 / 3.81).max(0.).sqrt();
        let lo = bounds(path.k[0]);
        let hi = bounds(path.k[path.k.len() - 1]);
        let last = x[x.len() - 1];
        let ext: Vec<_> = if p.grid_mode != GridMode::NonuniformDirect {
            let dk = (k[k.len() - 1] - k[0]) / (k.len() - 1) as f64;
            let nl = ((x[0] - lo) / dk + 1e-10).floor() as usize;
            let nr = ((hi - last) / dk + 1e-10).floor() as usize;
            (1..=nl)
                .rev()
                .map(|i| x[0] - i as f64 * dk)
                .chain(x.iter().copied())
                .chain((1..=nr).map(|i| last + i as f64 * dk))
                .collect()
        } else {
            let mut t: Vec<_> = path
                .k
                .iter()
                .map(|&v| bounds(v))
                .filter(|v| *v < x[0] || *v > last)
                .chain(x.iter().copied())
                .collect();
            t.sort_by(f64::total_cmp);
            t.dedup();
            t
        };
        let extended = if ext.len() == x.len() {
            None
        } else {
            Some(LocalGrid::new(ext, path, p)?)
        };
        Ok(Self {
            measured: LocalGrid::new(x, path, p)?,
            extended,
            indices,
            p,
        })
    }
    fn row(
        &self,
        b: &[f64],
        f: &[f64],
        win: &[f64],
        r: f64,
        q: f64,
    ) -> (Vec<C>, Vec<f64>, Vec<f64>) {
        let fast = self.p.grid_mode == GridMode::UniformFft;
        let g = |x: f64| {
            (-0.5 * (q * x / self.p.sigma).powi(2)).exp() / ((2. * PI).sqrt() * self.p.sigma)
        };
        let op = Quadrature::new(&self.measured.coords, b, fast);
        let a = self.measured.carrier(r);
        let weights = &self.measured.weights;
        let apply = |v: Vec<C>| op.apply(&v, |x| C::from(g(x)));
        let mass = apply(weights.iter().copied().map(C::from).collect());
        let cutoff = 1e-14 * mass.iter().map(|v| v.re).fold(0., f64::max);
        let mut c = apply(a.iter().zip(weights).map(|(z, w)| z * w).collect());
        for (z, m) in c.iter_mut().zip(mass) {
            *z = if m.re > cutoff {
                *z / m.re
            } else {
                C::default()
            }
        }
        let wf: Vec<_> = self
            .indices
            .iter()
            .zip(weights)
            .map(|(&i, w)| f[i] * w)
            .collect();
        let mut row = apply(a.iter().zip(&wf).map(|(z, w)| z.conj() * w).collect());
        let sf = apply(wf.into_iter().map(C::from).collect());
        for ((z, c), s) in row.iter_mut().zip(&c).zip(sf) {
            *z -= c.conj() * s
        }
        let energy = |op: &Quadrature, w: &[f64], a: &[C]| {
            let convolve = |v: Vec<C>| op.apply(&v, |x| C::from(g(x).powi(2)));
            let aa = convolve(
                w.iter()
                    .zip(a)
                    .map(|(w, z)| C::from(w * z.norm_sqr()))
                    .collect(),
            );
            let az = convolve(w.iter().zip(a).map(|(w, z)| w * z).collect());
            let mass = convolve(w.iter().copied().map(C::from).collect());
            (0..b.len())
                .map(|i| {
                    (aa[i] - 2. * c[i].conj() * az[i] + c[i].norm_sqr() * mass[i])
                        .re
                        .max(0.)
                })
                .collect::<Vec<_>>()
        };
        let mut measured = energy(&op, weights, &a);
        let mut tapered = energy(
            &op,
            &self
                .indices
                .iter()
                .zip(weights)
                .map(|(&i, w)| win[i].powi(2) * w)
                .collect::<Vec<_>>(),
            &a,
        );
        let total = if let Some(ext) = &self.extended {
            energy(
                &Quadrature::new(&ext.coords, b, fast),
                &ext.weights,
                &ext.carrier(r),
            )
        } else {
            measured.clone()
        };
        let threshold = 1e-13 * total.iter().copied().fold(0., f64::max);
        let gain = if self.p.norm_mode == NormMode::L1 {
            q
        } else {
            q.sqrt()
        };
        for (i, t) in total.into_iter().enumerate() {
            if t > threshold {
                measured[i] /= t;
                tapered[i] /= t;
                if self.p.mother_norm == MotherNormMode::UnitL2 {
                    row[i] /= (t * q).sqrt()
                }
            } else {
                measured[i] = 0.;
                tapered[i] = 0.;
                if self.p.mother_norm == MotherNormMode::UnitL2 {
                    row[i] = C::default()
                }
            }
            row[i] *= gain
        }
        (row, measured, tapered)
    }
}
pub fn compute_cwt(
    spectrum: &Spectrum,
    p: &WTParams,
    feff: Option<&FeffPath>,
) -> CoreResult<WTResult> {
    if p.n_r < 2 || !(0. < p.r_min && p.r_min < p.r_max) || !(0. ..=1.).contains(&p.coi_threshold) {
        return invalid("Invalid R range or COI threshold");
    }
    let local = p.wavelet == WaveletKind::FeffLocalFilter;
    let funke = p.wavelet == WaveletKind::FeffFunke2007;
    if (local || funke)
        && (feff.is_none() || !p.feff_sigma_dw2.is_finite() || p.feff_sigma_dw2 < 0.)
    {
        return invalid("FEFF requires path and nonnegative damping");
    }
    if local
        && (p.padding == PaddingKind::Mirror
            || p.norm_mode == NormMode::Admissibility
            || !p.sigma.is_finite()
            || p.sigma <= 0.)
    {
        return invalid("Invalid local FEFF padding, normalization or Gaussian width");
    }
    let Prepared { k, y, win, gaps } = prepare(spectrum, p)?;
    let weights = trapezoid_weights(&k)?;
    let n = k.len();
    let span = k[n - 1] - k[0];
    let fast = p.grid_mode == GridMode::UniformFft;
    let f: Vec<_> = y.iter().zip(&win).map(|(a, b)| a * b).collect();
    let r = linspace(p.r_min, p.r_max, p.n_r);
    let qs = scale_q_from_r(&r, p)?;
    let mut b = k.clone();
    let mut offset = 0;
    if p.padding != PaddingKind::None {
        offset = n - 1;
        b = k[1..]
            .iter()
            .rev()
            .map(|v| 2. * k[0] - v)
            .chain(k.iter().copied())
            .chain(k[..n - 1].iter().rev().map(|v| 2. * k[n - 1] - v))
            .collect()
    }
    let (x, wf) = if p.padding == PaddingKind::Mirror {
        let wf = f[1..]
            .iter()
            .rev()
            .chain(&f)
            .chain(f[..n - 1].iter().rev())
            .zip(trapezoid_weights(&b)?)
            .map(|(v, w)| C::from(v * w))
            .collect::<Vec<_>>();
        (&b, wf)
    } else {
        (
            &k,
            f.iter()
                .zip(&weights)
                .map(|(v, w)| C::from(v * w))
                .collect(),
        )
    };
    let op = Quadrature::new(x, &b, fast);
    let sop = Quadrature::new(&k, &k, fast);
    let local_grid = if local {
        Some(Local::new(&k, feff.unwrap(), p)?)
    } else {
        None
    };
    let mother = if local {
        None
    } else {
        Some(Mother::new(p, feff)?)
    };
    let mut w = vec![];
    let mut full = vec![];
    let mut support = vec![];
    let mut tapered = vec![];
    let mut valid = vec![];
    let windowed_weights: Vec<_> = weights
        .iter()
        .zip(&win)
        .map(|(w, v)| C::from(w * v * v))
        .collect();
    for (i, &q) in qs.iter().enumerate() {
        let (row, e, t) = if let Some(m) = &mother {
            let energy = (m.norm / divisor(p.mother_norm, m.norm)).powi(2);
            let gain = if p.norm_mode == NormMode::Admissibility {
                let (cp, cm) = m.constants.ok_or_else(|| {
                    CoreError::InvalidInput("Funke has no admissibility constant".into())
                })?;
                1. / ((cp + cm) * energy / m.norm.powi(2)).sqrt()
            } else {
                1.
            };
            let factor = gain
                * if p.norm_mode == NormMode::L1 {
                    q
                } else {
                    q.sqrt()
                };
            let mut row = op.apply(&wf, |lag| m.eval(-q * lag).conj());
            for z in &mut row {
                *z *= factor
            }
            let e: Vec<_> = k
                .iter()
                .map(|v| m.support(q * (k[0] - v), q * (k[n - 1] - v)))
                .collect();
            let t = if win.iter().all(|&v| v == 1.) {
                e.clone()
            } else {
                sop.apply(&windowed_weights, |lag| {
                    C::from(m.eval(-q * lag).norm_sqr())
                })
                .iter()
                .map(|v| v.re * q / energy)
                .collect()
            };
            (row, e, t)
        } else {
            let (row, e, t) = local_grid.as_ref().unwrap().row(&b, &f, &win, r[i], q);
            (
                row,
                e[offset..offset + n].to_vec(),
                t[offset..offset + n].to_vec(),
            )
        };
        for j in 0..n {
            let eta = e[j].clamp(0., 1.);
            support.push(eta);
            tapered.push(t[j].clamp(0., eta));
            valid.push(
                eta >= p.coi_threshold
                    && local_grid
                        .as_ref()
                        .is_none_or(|grid| eta > 0. && grid.indices.binary_search(&j).is_ok()),
            )
        }
        w.extend_from_slice(&row[offset..offset + n]);
        full.extend(row)
    }
    let max_gap = gaps.iter().copied().fold(0., f64::max);
    let nyquist = PI / (2. * k.windows(2).map(|v| v[1] - v[0]).fold(max_gap, f64::max));
    let delta = PI / (2. * span);
    let ft = if funke {
        None
    } else {
        let mut ft = compute_ft(&k, &f, None, 4096)?;
        ft.r_nyquist = Some(nyquist);
        Some(ft)
    };
    let peak = peak(&k, &r, &w, &valid, &support);
    let params = serde_json::json!(p);
    let mut digest = Sha256::new();
    let header = params
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, v)| format!("\"{key}\": {v}"))
        .collect::<Vec<_>>()
        .join(", ");
    digest.update(format!("{{{header}}}"));
    for v in k.iter().chain(&f).chain(&qs) {
        digest.update(v.to_le_bytes())
    }
    for z in &full {
        digest.update(z.re.to_le_bytes());
        digest.update(z.im.to_le_bytes())
    }
    let mut provenance = serde_json::json!({"w_in":spectrum.w_in,"source_hash":spectrum.source_hash,"source_path":spectrum.source_path,"group_id":spectrum.group_id,"parameters":params,"original_max_gap":max_gap,"original_median_gap":median(&gaps),"calculation_id":format!("{:x}",digest.finalize())});
    if let Some(path) = feff {
        provenance["feff_path"] = serde_json::json!({"r_eff":path.r_eff,"absorber":path.absorber,"scatterer":path.scatterer,"feff_version":path.feff_version,"source_hash":path.source_hash,"source_path":path.source_path})
    }
    if let Some(m) = mother.as_ref().and_then(|m| m.funke.as_ref()) {
        for (key, v) in [
            ("feff_r_fit", m.r_fit),
            ("feff_phase_fit", m.phase_fit),
            ("feff_k_grav", m.k_grav),
            ("feff_dc_residual", m.dc_residual.norm()),
        ] {
            provenance[key] = v.into()
        }
    }
    Ok(WTResult {
        k: k.clone(),
        r,
        w_complex: w,
        coi_support: support,
        coi_taper_support: tapered,
        coi_valid: valid,
        k_proc: k,
        chi_weighted: y,
        window_values: win,
        f_signal: f,
        params: p.clone(),
        ft,
        peak,
        r_nyquist: (!funke).then_some(nyquist),
        delta_r_range: (!funke).then_some(delta),
        r_axis_unit: if funke { "dimensionless" } else { "Å" }.into(),
        r_axis_label: if funke {
            "s (dimensionless)"
        } else {
            "R' (Å, phase-uncorrected)"
        }
        .into(),
        k_full: Some(b),
        w_full: Some(full),
        q_values: Some(qs),
        provenance,
    })
}
pub fn roi_mask(roi: &RoiSpec, k: &[f64], r: &[f64]) -> CoreResult<Vec<f64>> {
    let ak = (roi.k_max - roi.k_min) / 2.;
    let ar = (roi.r_max - roi.r_min) / 2.;
    if !(ak > 0. && ar > 0. && roi.taper_width >= 0.)
        || [ak, ar, roi.taper_width]
            .iter()
            .chain(k)
            .chain(r)
            .any(|v| !v.is_finite())
    {
        return invalid("Invalid ROI coordinates or taper");
    }
    let kc = (roi.k_max + roi.k_min) / 2.;
    let rc = (roi.r_max + roi.r_min) / 2.;
    let mut mask = vec![];
    for &y in r {
        for &x in k {
            let dx = (x - kc).abs() / ak;
            let dy = (y - rc).abs() / ar;
            let d = if roi.shape == RoiShape::Rect {
                dx.max(dy)
            } else {
                dx.hypot(dy)
            };
            mask.push(if roi.taper_width == 0. {
                (d <= 1.) as u8 as f64
            } else {
                0.5 * (1. + (PI * ((d - 1.) / roi.taper_width).clamp(0., 1.)).cos())
            })
        }
    }
    Ok(mask)
}
pub fn compute_iwt(result: &WTResult, roi_mask: Option<&[f64]>) -> CoreResult<IWTResult> {
    let p = &result.params;
    if !matches!(p.wavelet, WaveletKind::Morlet | WaveletKind::Cauchy) {
        return invalid("Inverse requires an admissible stationary mother");
    }
    let (Some(b), Some(w), Some(qs)) = (&result.k_full, &result.w_full, &result.q_values) else {
        return invalid("Missing uncropped inverse data");
    };
    let k = &result.k_proc;
    let target = &result.f_signal;
    let dr = trapezoid_weights(&result.r)?;
    let db = trapezoid_weights(b)?;
    let dk = trapezoid_weights(k)?;
    if qs.len() != dr.len()
        || qs.iter().any(|&q| q <= 0. || !q.is_finite())
        || dr.len().checked_mul(b.len()) != Some(w.len())
        || target.len() != k.len()
    {
        return invalid("Invalid inverse dimensions or scales");
    }
    let left = b.partition_point(|v| *v < k[0]);
    let mask_len = k.len() * dr.len();
    if let Some(m) = roi_mask {
        if (m.len() != mask_len && m.len() != w.len()) || m.iter().any(|v| !(0. ..=1.).contains(v))
        {
            return invalid("Invalid ROI dimensions or weights");
        }
    }
    let m = Mother::new(p, None)?;
    let (cp, cm) = m.constants.unwrap();
    let norm = divisor(p.mother_norm, m.norm).powi(2);
    let (cp, cm) = (cp / norm, cm / norm);
    let gain = if p.norm_mode == NormMode::Admissibility {
        (cp + cm).sqrt()
    } else {
        1.
    };
    let op = Quadrature::new(b, k, p.grid_mode == GridMode::UniformFft);
    let mut total = vec![0.; k.len()];
    for (i, &q) in qs.iter().enumerate() {
        let v: Vec<_> = (0..b.len())
            .map(|j| {
                let weight = roi_mask.map_or(1., |m| {
                    if m.len() == w.len() {
                        m[i * b.len() + j]
                    } else {
                        m[i * k.len() + j.saturating_sub(left).min(k.len() - 1)]
                    }
                });
                let c = w[i * b.len() + j] * weight;
                if p.norm_mode == NormMode::L1 {
                    c / q.sqrt() * db[j]
                } else {
                    c * db[j]
                }
            })
            .collect();
        let factor = dr[i] * (qs[0] / result.r[0]) * q.sqrt();
        for (t, z) in total.iter_mut().zip(op.apply(&v, |lag| m.eval(q * lag))) {
            *t += factor * z.re
        }
    }
    let reconstructed: Vec<_> = total.iter().map(|v| 2. * v * gain / (cp + cm)).collect();
    let residual: Vec<_> = target
        .iter()
        .zip(&reconstructed)
        .map(|(a, b)| a - b)
        .collect();
    let energy = |v: &[f64]| v.iter().zip(&dk).map(|(v, w)| w * v * v).sum::<f64>();
    let e = energy(target);
    let r_sq = (e > 0.).then(|| energy(&residual) / e);
    let mut warnings = vec![];
    if e > 0. {
        let mass = dk.iter().sum::<f64>();
        let dc = dk.iter().zip(&residual).map(|(v, w)| v * w).sum::<f64>() / mass;
        warnings.push(format!(
            "Residual DC energy / target energy = {}.",
            significant(dc * dc * mass / e)
        ));
        let ft = compute_ft(
            k,
            &residual.iter().map(|v| v - dc).collect::<Vec<_>>(),
            None,
            4096,
        )?;
        let dr = trapezoid_weights(&ft.r)?;
        let (mut power, mut outside) = (0., 0.);
        for ((v, r), w) in ft.magnitude.iter().zip(&ft.r).zip(dr) {
            let val = v * v * w;
            power += val;
            if *r < result.r[0] || *r > result.r[result.r.len() - 1] {
                outside += val
            }
        }
        if power > 0. {
            warnings.push(format!(
                "Fraction of mean-removed residual FT energy outside the nominal R interval = {}.",
                significant(outside / power)
            ))
        }
    }
    Ok(IWTResult {
        k: k.clone(),
        f_target: target.clone(),
        f_reconstructed: reconstructed,
        residual,
        r_sq,
        nrmse: r_sq.map(f64::sqrt),
        c_plus: cp,
        c_minus: cm,
        roi_applied: roi_mask.is_some(),
        warnings,
    })
}
fn significant(v: f64) -> String {
    if v == 0. {
        return "0".into();
    }
    let scientific = format!("{v:.7e}");
    let (m, e) = scientific.split_once('e').unwrap();
    let exp = e.parse::<i32>().unwrap();
    if !(-4..8).contains(&exp) {
        format!(
            "{}e{exp:+03}",
            m.trim_end_matches('0').trim_end_matches('.')
        )
    } else {
        let s = format!("{v:.prec$}", prec = (7 - exp) as usize);
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').into()
        } else {
            s
        }
    }
}
