# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- SIMD kernels for the neural network's weight-matrix multiply-accumulate on x86_64: AVX and
  AVX2+FMA, chosen at run time, with a scalar loop everywhere else that the compiler can
  vectorise. On an AVX2 machine this roughly halves the time spent per frame; see the README.
- A `simd128` kernel for wasm32, compiled in when the crate is built with
  `-Ctarget-feature=+simd128`, and a NEON kernel for aarch64, which is always used there.
- End-to-end benchmarks (`cargo bench`) for a frame and a one-second stream, plus a
  features-only bench that isolates the FFT and pitch work from the network.
- `examples/batch_denoise_wav.rs` denoises every WAV file in a directory, optionally with a
  custom model.
- A test suite for the weight-matrix multiply-accumulate at the heart of the dense and GRU
  layers, checked against an f64 reference on the built-in model's shapes, every SIMD tail
  length, and the i8 sign-extension edges, plus an ignored `kernel_timing_report` test that
  prints per-kernel timings.

### Changed
- **Breaking:** `DenoiseFeatures::x` and `DenoiseFeatures::p` are now `Vec<Complex<f32>>`
  (from `num-complex`) instead of `easyfft::DynRealDft<f32>`. `easyfft` is replaced by
  `realfft` and `rustfft` directly, which lets wasm32 builds enable rustfft's `wasm_simd`.
- `DenoiseFeatures` keeps its input history in a mirrored ring buffer instead of shifting
  the whole buffer on every frame.
- The biquad filters compute in `f32` rather than `f64`.
- The DCT normalisation constant is precomputed.
- `RnnState`'s GRU buffers are stack arrays rather than `Vec`s.

### Fixed
- `SubMatrix::mul_add` with an `offset` at or past `stride` adds nothing instead of panicking.
- `cargo test --no-default-features` and `--features dasp` now build: the dasp-dependent test
  and the CLI integration test are gated on the features they need.

## [0.5.2] - 2025-12-18

### Fixed
- Updated tests to avoid being broken by upcoming cargo changes.

## [0.5.1] - 2022-12-16

### Changed
- Reverts to the weights from RNNoise, which work better for voice detection.

## [0.5.0] - 2022-05-26

### Added
- Adds a more user-friendly API, based on the `dasp` crate. This adds a dependency on `dasp`,
  which can be removed by disabling the (on-by-default) "dasp" feature.

### Changed
- Publically exposes some training-related functions, even when the `train` feature is disabled.

## [0.4.0] - 2022-2-22

### Added
- New `train` feature allows for generating training features.
- Documentation for training new available in `train/README.md`.
- `RnnModel::from_static_bytes` allows for loading models without allocation.

### Changed
- `RnnModel::from_read` replaced by `RnnModel::from_bytes`. *(Breaking change!)*
