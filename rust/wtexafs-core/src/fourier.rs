use crate::models::*;
use num_complex::Complex64;
use rustfft::FftPlanner;
use std::f64::consts::PI;

pub(crate) fn invalid<T>(s: &str) -> CoreResult<T> {
    Err(CoreError::InvalidInput(s.into()))
}
pub(crate) fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let h = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { b } else { a + i as f64 * h })
        .collect()
}
pub(crate) fn median(x: &[f64]) -> f64 {
    let mut v = x.to_vec();
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}
pub fn trapezoid_weights(x: &[f64]) -> CoreResult<Vec<f64>> {
    if x.len() < 2 || x.iter().any(|v| !v.is_finite()) || x.windows(2).any(|p| p[1] <= p[0]) {
        return invalid("Expected strictly increasing finite grid");
    }
    let mut w = vec![0.; x.len()];
    for (i, p) in x.windows(2).enumerate() {
        let h = (p[1] - p[0]) / 2.;
        w[i] += h;
        w[i + 1] += h;
    }
    Ok(w)
}
fn i0e(x: f64) -> f64 {
    if x < 50. {
        let mut term = 1.;
        let mut sum = 1.;
        for k in 1..200 {
            term *= (x / (2. * k as f64)).powi(2);
            sum += term;
            if term <= sum * f64::EPSILON {
                break;
            }
        }
        sum * (-x).exp()
    } else {
        let mut term = 1.;
        let mut sum = 1.;
        for k in 1..50 {
            term *= ((2 * k - 1) as f64).powi(2) / (8. * k as f64) / x;
            sum += term;
            if term <= sum * f64::EPSILON {
                break;
            }
        }
        sum / (2. * PI).sqrt() / x.sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::i0e;

    #[test]
    fn scaled_bessel_across_series_transition() {
        for (x, reference) in [
            (0., 1.),
            (1e-10, 0.9999999998999998),
            (0.125, 0.885947524030331),
            (1., 0.46575960759364043),
            (20., 0.089780311884826),
            (49.999, 0.0565621951587804),
            (50., 0.056561626647454184),
            (64., 0.04996605338235737),
            (710., 0.014974675005024156),
            (1e6, 0.00039894233026924577),
            (1e300, 3.989422804014327e-151),
        ] {
            assert!((i0e(x) / reference - 1.).abs() < 1e-14, "x = {x}");
        }
    }
}
pub fn make_window(
    k: &[f64],
    k_min: f64,
    k_max: f64,
    window: WindowKind,
    taper: f64,
    kaiser_beta: f64,
) -> CoreResult<Vec<f64>> {
    if [k_min, k_max, taper, kaiser_beta]
        .iter()
        .chain(k)
        .any(|v| !v.is_finite())
        || k_min >= k_max
        || taper < 0.
        || kaiser_beta < 0.
    {
        return invalid("Invalid window coordinates, taper or beta");
    }
    Ok(k.iter()
        .map(|&v| {
            if v < k_min || v > k_max {
                return 0.;
            }
            if taper == 0. {
                return 1.;
            }
            let x = ((v - k_min).min(k_max - v) / taper.min((k_max - k_min) / 2.)).clamp(0., 1.);
            match window {
                WindowKind::None => 1.,
                WindowKind::Welch => x * (2. - x),
                WindowKind::KaiserBessel => {
                    let arg = kaiser_beta * (x * (2. - x)).sqrt();
                    i0e(arg) / i0e(kaiser_beta) * (arg - kaiser_beta).exp()
                }
                _ => (PI * x / 2.).sin().powi(2),
            }
        })
        .collect())
}
pub fn compute_ft(
    k: &[f64],
    f_signal: &[f64],
    r_grid: Option<&[f64]>,
    n_fft: usize,
) -> CoreResult<FTResult> {
    let weights = trapezoid_weights(k)?;
    if k.len() != f_signal.len() || f_signal.iter().any(|x| !x.is_finite()) {
        return invalid("Signal must contain one finite value per coordinate");
    }
    let n = n_fft.max(k.len());
    let span = k[k.len() - 1] - k[0];
    let dk = span / (k.len() - 1) as f64;
    let r = r_grid.map_or_else(
        || {
            (0..=n / 2)
                .map(|i| PI * (i as f64 * (1. / (n as f64 * dk))))
                .collect()
        },
        |v| v.to_vec(),
    );
    if r.iter().any(|v| !v.is_finite()) {
        return invalid("Nonfinite R grid");
    }
    let wf: Vec<_> = weights.iter().zip(f_signal).map(|(a, b)| a * b).collect();
    let complex_ft: Vec<Complex64> =
        if r_grid.is_none() && k.windows(2).all(|p| (p[1] - p[0] - dk).abs() <= 1e-11 * dk) {
            let mut v: Vec<_> = wf.iter().copied().map(Complex64::from).collect();
            v.resize(n, Complex64::default());
            FftPlanner::new().plan_fft_forward(n).process(&mut v);
            v.iter()
                .zip(&r)
                .map(|(a, t)| a * Complex64::from_polar(1., -2. * k[0] * t))
                .collect()
        } else {
            r.iter()
                .map(|t| {
                    wf.iter()
                        .zip(k)
                        .map(|(w, x)| Complex64::from_polar(*w, -2. * t * x))
                        .sum()
                })
                .collect()
        };
    Ok(FTResult {
        r,
        magnitude: complex_ft.iter().map(|z| z.norm()).collect(),
        real: complex_ft.iter().map(|z| z.re).collect(),
        imag: complex_ft.iter().map(|z| z.im).collect(),
        complex_ft,
        r_nyquist: Some(PI / (2. * k.windows(2).map(|p| p[1] - p[0]).fold(0., f64::max))),
        delta_r_range: Some(PI / (2. * span)),
    })
}
