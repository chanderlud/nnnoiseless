# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- SIMD kernels for the neural network's weight-matrix multiply-accumulate: AVX and AVX2+FMA
  with run-time dispatch on x86_64, a NEON kernel on aarch64, wasm32 `simd128` when that
  target feature is enabled, and a scalar loop elsewhere that the compiler can vectorise. On
  an AVX2 machine this roughly halves the time spent per frame; see the README.
- End-to-end benchmarks (`cargo bench`) and a kernel test suite checked against an f64
  reference.
- `examples/batch_denoise_wav.rs` denoises a directory of 48 kHz WAV files.

### Changed
- **Breaking:** `DenoiseFeatures::x` and `DenoiseFeatures::p` are now `Vec<Complex<f32>>`
  (from `num-complex`) instead of `easyfft::DynRealDft<f32>`. `easyfft` is replaced by
  `realfft` and `rustfft` directly, which lets wasm32 builds enable rustfft's `wasm_simd`.
- `DenoiseFeatures` keeps its input history in a mirrored ring buffer instead of shifting
  the whole buffer on every frame.
- The biquad filters compute in `f32` rather than `f64`.
- The DCT normalisation constant is precomputed.
- The `[profile.release]` table is gone from the manifest: cargo ignores profiles declared by
  dependencies, and consumers own their own.

### Fixed
- `cargo test --no-default-features` and `--features dasp` now build.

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
