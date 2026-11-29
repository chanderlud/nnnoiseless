//! Input signals shared by the native and wasm benches.

use nnnoiseless::DenoiseState;

/// A pure 440 Hz tone at full scale, one frame long.
pub fn synthetic_frame() -> Vec<f32> {
    (0..DenoiseState::FRAME_SIZE)
        .map(|x| (x as f32 * 440.0 * 2.0 * std::f32::consts::PI / 48_000.0).sin() * i16::MAX as f32)
        .collect()
}

/// The speech clip the reference tests use, as 48 kHz frames of i16 samples scaled to f32.
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
pub fn realistic_frames() -> Vec<Vec<f32>> {
    let bytes = include_bytes!("../test_data/testing.raw");
    let samples: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]) as f32)
        .collect();

    samples
        .chunks_exact(DenoiseState::FRAME_SIZE)
        .map(<[f32]>::to_vec)
        .collect()
}
