#![deny(missing_docs)]

//! `nnnoiseless` is a crate for removing noise from audio. The main entry point is
//! [`DenoiseState`].
//!
//! [`DenoiseState`]: struct.DenoiseState.html

use std::sync::LazyLock;

#[cfg(any(cargo_c, feature = "capi"))]
mod capi;

#[cfg(feature = "train")]
pub mod util;

#[cfg(not(feature = "train"))]
mod util;

#[cfg(feature = "dasp")]
mod signal;
#[cfg(feature = "dasp")]
pub use dasp;

mod denoise;
mod features;
mod pitch;
mod rnn;

pub use denoise::DenoiseState;
pub use features::DenoiseFeatures;
pub use rnn::RnnModel;
#[cfg(feature = "dasp")]
pub use signal::DenoiseSignal;

#[doc(hidden)]
pub const FRAME_SIZE_SHIFT: usize = 2;
#[doc(hidden)]
pub const FRAME_SIZE: usize = 120 << FRAME_SIZE_SHIFT;
pub(crate) const WINDOW_SIZE: usize = 2 * FRAME_SIZE;
#[doc(hidden)]
pub const FREQ_SIZE: usize = FRAME_SIZE + 1;

pub(crate) const PITCH_MIN_PERIOD: usize = 60;
pub(crate) const PITCH_MAX_PERIOD: usize = 768;
pub(crate) const PITCH_FRAME_SIZE: usize = 960;
pub(crate) const PITCH_BUF_SIZE: usize = PITCH_MAX_PERIOD + PITCH_FRAME_SIZE;

#[doc(hidden)]
pub const NB_BANDS: usize = 22;
pub(crate) const CEPS_MEM: usize = 8;
const NB_DELTA_CEPS: usize = 6;
#[doc(hidden)]
pub const NB_FEATURES: usize = NB_BANDS + 3 * NB_DELTA_CEPS + 2;
#[doc(hidden)]
pub const EBAND_5MS: [usize; 22] = [
    // 0  200 400 600 800  1k 1.2 1.4 1.6  2k 2.4 2.8 3.2  4k 4.8 5.6 6.8  8k 9.6 12k 15.6 20k*/
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];
type Complex = rustfft::num_complex::Complex<f32>;
const DCT_SCALE: f32 = 0.30151135;

/// Computes the correlation between two frequency-domain signals, and aggregates the correlation
/// into bands.
///
/// `out` is the output (duh), and it has length `NB_BANDS`.
pub(crate) fn compute_band_corr(out: &mut [f32], x: &[Complex], p: &[Complex]) {
    for y in out.iter_mut() {
        *y = 0.0;
    }

    for i in 0..(NB_BANDS - 1) {
        let band_size = (EBAND_5MS[i + 1] - EBAND_5MS[i]) << FRAME_SIZE_SHIFT;
        for j in 0..band_size {
            let frac = j as f32 / band_size as f32;
            let idx = (EBAND_5MS[i] << FRAME_SIZE_SHIFT) + j;
            let corr = x[idx].re * p[idx].re + x[idx].im * p[idx].im;
            out[i] += (1.0 - frac) * corr;
            out[i + 1] += frac * corr;
        }
    }
    out[0] *= 2.0;
    out[NB_BANDS - 1] *= 2.0;
}

fn interp_band_gain(out: &mut [f32], band_e: &[f32]) {
    for y in out.iter_mut() {
        *y = 0.0;
    }

    for i in 0..(NB_BANDS - 1) {
        let band_size = (EBAND_5MS[i + 1] - EBAND_5MS[i]) << FRAME_SIZE_SHIFT;
        for j in 0..band_size {
            let frac = j as f32 / band_size as f32;
            let idx = (EBAND_5MS[i] << FRAME_SIZE_SHIFT) + j;
            out[idx] = (1.0 - frac) * band_e[i] + frac * band_e[i + 1];
        }
    }
}

static WINDOW: LazyLock<[f32; WINDOW_SIZE]> = LazyLock::new(|| {
    let pi = std::f64::consts::PI;
    let mut window = [0.0; WINDOW_SIZE];
    for i in 0..FRAME_SIZE {
        let sin = (0.5 * pi * (i as f64 + 0.5) / FRAME_SIZE as f64).sin();
        window[i] = (0.5 * pi * sin * sin).sin() as f32;
        window[WINDOW_SIZE - i - 1] = (0.5 * pi * sin * sin).sin() as f32;
    }
    window
});

static WNORM: LazyLock<f32> = LazyLock::new(|| {
    let window = &*WINDOW;
    1_f32 / window.iter().map(|x| x * x).sum::<f32>()
});

static DCT_TABLE: LazyLock<[f32; NB_BANDS * NB_BANDS]> = LazyLock::new(|| {
    let pi = std::f64::consts::PI;
    let mut dct_table = [0.0; NB_BANDS * NB_BANDS];
    for i in 0..NB_BANDS {
        for j in 0..NB_BANDS {
            dct_table[i * NB_BANDS + j] =
                ((i as f64 + 0.5) * j as f64 * pi / NB_BANDS as f64).cos() as f32;
            if j == 0 {
                dct_table[i * NB_BANDS + j] *= 0.5f32.sqrt();
            }
        }
    }
    dct_table
});

/// A brute-force DCT (discrete cosine transform) of size NB_BANDS.
pub(crate) fn dct(out: &mut [f32], x: &[f32]) {
    let dct_table = &*DCT_TABLE;
    for i in 0..NB_BANDS {
        let mut sum = 0.0;
        for j in 0..NB_BANDS {
            sum += x[j] * dct_table[j * NB_BANDS + i];
        }
        out[i] = sum * DCT_SCALE;
    }
}

fn apply_window_in_place(xs: &mut [f32]) {
    for (x, &w) in xs.iter_mut().zip(&*WINDOW) {
        *x *= w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_f32(bytes: &[u8]) -> Vec<f32> {
        let mut ret = Vec::with_capacity(bytes.len() / 2);
        for x in bytes.chunks_exact(2) {
            ret.push(i16::from_le_bytes([x[0], x[1]]) as f32);
        }
        ret
    }

    fn to_i16(bytes: &[u8]) -> Vec<i16> {
        let mut ret = Vec::with_capacity(bytes.len() / 2);
        for x in bytes.chunks_exact(2) {
            ret.push(i16::from_le_bytes([x[0], x[1]]));
        }
        ret
    }

    fn compare(output: &[f32], reference_output: &[i16]) {
        assert_eq!(output.len(), reference_output.len());
        let output = output.iter().map(|&x| x as i16).collect::<Vec<_>>();
        let xx: f64 = output.iter().map(|&x| (x as f64).powi(2)).sum();
        let diff: f64 = reference_output
            .into_iter()
            .zip(output)
            .map(|(&x, y)| (x as f64 - y as f64).powi(2))
            .sum();
        assert!(diff / xx < 1e-4);
    }

    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn compare_to_reference() {
        let reference_input = to_f32(include_bytes!("../test_data/testing.raw"));
        let reference_output = to_i16(include_bytes!("../test_data/reference_output.raw"));
        let mut output = Vec::new();
        let mut out_buf = [0.0; FRAME_SIZE];
        let mut state = DenoiseState::new();
        let mut first = true;
        for chunk in reference_input.chunks_exact(FRAME_SIZE) {
            state.process_frame(&mut out_buf[..], chunk);
            if !first {
                output.extend_from_slice(&out_buf[..]);
            }
            first = false;
        }

        compare(&output, &reference_output);
    }

    #[cfg(feature = "dasp")]
    #[test]
    fn compare_signal_to_reference() {
        use dasp::signal::{self, Signal};

        let reference_input = to_i16(include_bytes!("../test_data/testing.raw"));
        let reference_output = to_i16(include_bytes!("../test_data/reference_output.raw"));
        let output: Vec<f32> = DenoiseSignal::new(signal::from_iter(reference_input.into_iter()))
            .until_exhausted()
            .map(|x| x * 32768.0)
            .collect();

        compare(&output, &reference_output);
    }

    /// xorshift64*, so failures reproduce.
    struct Rng(u64);

    impl Rng {
        fn next_f32(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            f32::from_bits(((x >> 40) & 0x007F_FFFF) as u32 | 0x3F80_0000) - 1.5
        }
    }

    #[test]
    fn dct_scale_is_the_f32_rounding_of_sqrt_2_over_nb_bands() {
        // The constant replaces a per-call f64 sqrt that upstream computed; it must be the same
        // value bit for bit or every feature would shift.
        assert_eq!((2.0f64 / NB_BANDS as f64).sqrt() as f32, DCT_SCALE);
    }

    #[test]
    fn dct_matches_an_f64_definition() {
        let mut rng = Rng(0x5EED);
        for _ in 0..200 {
            let x: [f32; NB_BANDS] = std::array::from_fn(|_| rng.next_f32() * 8.0);
            let mut out = [0.0f32; NB_BANDS];
            dct(&mut out, &x);
            for (i, &got) in out.iter().enumerate() {
                let sum: f64 = (0..NB_BANDS)
                    .map(|j| {
                        x[j] as f64
                            * (((j as f64 + 0.5) * i as f64 * std::f64::consts::PI
                                / NB_BANDS as f64)
                                .cos())
                    })
                    .sum();
                let expected =
                    sum * (2.0 / NB_BANDS as f64).sqrt() * if i == 0 { 0.5f64.sqrt() } else { 1.0 };
                let expected = expected as f32;
                let err = (got as f64 - expected as f64).abs();
                assert!(
                    err <= 2.0
                        * NB_BANDS as f64
                        * f32::EPSILON as f64
                        * (1.0 + expected.abs() as f64),
                    "dct[{}]: {} vs {}",
                    i,
                    got,
                    expected
                );
            }
        }
    }
}
