use crate::fourier::linspace;
use crate::models::Spectrum;

pub fn make_two_shell_exafs() -> Spectrum {
    let k = linspace(0.05, 15., 300);
    let y = k
        .iter()
        .map(|&v| {
            [(1.9, 1., 4.5, 2.2, -0.4), (2.7, 0.8, 9., 3., 0.6)]
                .iter()
                .map(|&(r, amp, center, width, phase)| {
                    amp * (-0.5 * ((v - center) / width).powi(2)).exp() * (2. * r * v + phase).sin()
                        / (v.max(1.) * r * r)
                })
                .sum()
        })
        .collect();
    let mut spectrum = Spectrum::new(k, y, "two-shell EXAFS");
    spectrum.metadata = serde_json::json!({"distances":[1.9,2.7],"seed":0});
    spectrum
}
