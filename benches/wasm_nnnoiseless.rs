//! WASM benchmarks for nnnoiseless `DenoiseState`, through the public API.
//!
//! Run with:
//! ```sh
//! export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner
//! export RUSTUP_TOOLCHAIN=nightly
//! export RUSTFLAGS="-Ctarget-feature=+simd128"
//! cargo bench --target wasm32-unknown-unknown --bench wasm_nnnoiseless -Z build-std=std,panic_abort
//! ```
//! Build without `+simd128` to measure the scalar fallback on wasm.

// Unused on native, where the bench body below is compiled out.
#[allow(dead_code)]
mod common;

#[cfg(target_family = "wasm")]
mod wasm {
    use common::{realistic_frames, synthetic_frame};
    use nnnoiseless::DenoiseState;
    use std::hint::black_box;
    use wasm_bindgen_test::{wasm_bindgen_bench, Criterion};

    const FRAME_SIZE: usize = DenoiseState::FRAME_SIZE;
    const STREAM_FRAMES: usize = 48_000 / FRAME_SIZE;

    fn synthetic_frames(n: usize) -> Vec<Vec<f32>> {
        (0..n * FRAME_SIZE)
            .map(|x| {
                (x as f32 * 440.0 * 2.0 * std::f32::consts::PI / 48_000.0).sin() * i16::MAX as f32
            })
            .collect::<Vec<_>>()
            .chunks_exact(FRAME_SIZE)
            .map(<[f32]>::to_vec)
            .collect()
    }

    #[wasm_bindgen_bench]
    fn frame_synthetic(c: &mut Criterion) {
        let frame = synthetic_frame();
        c.bench_function("frame/synthetic", |b| {
            b.iter(|| {
                let mut state = DenoiseState::new();
                let mut output = [0.0f32; FRAME_SIZE];
                state.process_frame(&mut output, black_box(&frame));
                black_box(output);
            })
        });
    }

    #[wasm_bindgen_bench]
    fn frame_speech(c: &mut Criterion) {
        let frames = realistic_frames();
        let frame = frames
            .first()
            .expect("realistic input must contain at least one full frame")
            .clone();
        c.bench_function("frame/speech", |b| {
            b.iter(|| {
                let mut state = DenoiseState::new();
                let mut output = [0.0f32; FRAME_SIZE];
                state.process_frame(&mut output, black_box(&frame));
                black_box(output);
            })
        });
    }

    #[wasm_bindgen_bench]
    fn stream_synthetic(c: &mut Criterion) {
        let frames = synthetic_frames(STREAM_FRAMES);
        c.bench_function("stream/synthetic", |b| {
            b.iter(|| {
                let mut state = DenoiseState::new();
                let mut output = [0.0f32; FRAME_SIZE];
                for frame in &frames {
                    state.process_frame(&mut output, black_box(frame));
                }
                black_box(output);
            })
        });
    }

    #[wasm_bindgen_bench]
    fn stream_speech(c: &mut Criterion) {
        let frames = realistic_frames();
        c.bench_function("stream/speech", |b| {
            b.iter(|| {
                let mut state = DenoiseState::new();
                let mut output = [0.0f32; FRAME_SIZE];
                for frame in &frames {
                    state.process_frame(&mut output, black_box(frame));
                }
                black_box(output);
            })
        });
    }
}

fn main() {
    // Nothing runs natively; the wasm-bindgen-test runner drives the benches above.
}
