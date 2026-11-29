//! End-to-end benchmarks through the public API.
//!
//! Run with `cargo bench --bench native_nnnoiseless`. Per-kernel numbers live in the
//! `kernel_timing_report` test in `src/rnn.rs`.

mod common;

use common::{realistic_frames, synthetic_frame};
use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use nnnoiseless::{DenoiseFeatures, DenoiseState};
use std::hint::black_box;

const FRAME_SIZE: usize = DenoiseState::FRAME_SIZE;
/// One second of audio, so stream numbers are per second of input.
const STREAM_FRAMES: usize = 48_000 / FRAME_SIZE;

#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
fn synthetic_frames(n: usize) -> Vec<Vec<f32>> {
    (0..n * FRAME_SIZE)
        .map(|x| (x as f32 * 440.0 * 2.0 * std::f32::consts::PI / 48_000.0).sin() * i16::MAX as f32)
        .collect::<Vec<_>>()
        .chunks_exact(FRAME_SIZE)
        .map(<[f32]>::to_vec)
        .collect()
}

/// One `process_frame` on a fresh state; set-up happens outside the timed region.
fn bench_frame(c: &mut Criterion, name: &str, frame: &[f32]) {
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements(FRAME_SIZE as u64));
    group.bench_function("one_frame", |b| {
        b.iter_batched(
            DenoiseState::new,
            |mut state| {
                let mut out = [0.0f32; FRAME_SIZE];
                state.process_frame(&mut out, black_box(frame));
                black_box(out);
            },
            BatchSize::SmallInput,
        )
    });
    group.finish();
}

/// A whole stream on one state, in steady state.
fn bench_stream(c: &mut Criterion, name: &str, frames: &[Vec<f32>]) {
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements((FRAME_SIZE * frames.len()) as u64));
    group.bench_function("stream", |b| {
        b.iter(|| {
            let mut state = DenoiseState::new();
            let mut out = [0.0f32; FRAME_SIZE];
            for frame in frames {
                state.process_frame(&mut out, black_box(frame));
            }
            black_box(out);
        })
    });
    group.finish();
}

/// Feature extraction alone (high-pass, FFTs, pitch tracking), i.e. everything except the
/// recurrent network. Useful to see how much of a frame the network kernels account for.
fn bench_features(c: &mut Criterion, frames: &[Vec<f32>]) {
    let mut group = c.benchmark_group("features/speech");
    group.throughput(Throughput::Elements((FRAME_SIZE * frames.len()) as u64));
    group.bench_function("stream", |b| {
        b.iter(|| {
            let mut features = DenoiseFeatures::new();
            for frame in frames {
                features.shift_input(black_box(frame));
                black_box(features.compute_frame_features());
            }
        })
    });
    group.finish();
}

fn benches(c: &mut Criterion) {
    let synthetic = synthetic_frames(STREAM_FRAMES);
    let speech = realistic_frames();
    let first_speech_frame = &speech[0];

    bench_frame(c, "frame/synthetic", &synthetic_frame());
    bench_frame(c, "frame/speech", first_speech_frame);
    bench_stream(c, "stream/synthetic", &synthetic);
    bench_stream(c, "stream/speech", &speech);
    bench_features(c, &speech);
}

criterion_group!(native, benches);
criterion_main!(native);
