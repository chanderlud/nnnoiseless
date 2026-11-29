use std::borrow::Cow;

use crate::util::{relu, sigmoid_approx, tansig_approx, zip3};

const MAX_NEURONS: usize = 128;

// It's annoying to expose a public API with `i8`s, because `include_bytes` works with `u8`s only.
// So we do conversions from `&[i8]` to `&[u8]` internally. Hopefully at some point rust will have
// a safe API for this...
fn to_i8(x: &[u8]) -> &[i8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const i8, x.len()) }
}

#[derive(Clone, Copy, Debug)]
pub enum Activation {
    Tanh = 0,
    Sigmoid = 1,
    Relu = 2,
}

const WEIGHTS_SCALE: f32 = 1.0 / 256.0;

#[derive(Clone)]
pub struct DenseLayer {
    /// An array of length `nb_neurons`.
    pub bias: Cow<'static, [i8]>,
    /// An array of length `nb_inputs * nb_neurons`.
    pub input_weights: Cow<'static, [i8]>,
    pub nb_inputs: usize,
    pub nb_neurons: usize,
    pub activation: Activation,
}

#[derive(Clone)]
pub struct GruLayer {
    /// An array of length `3 * nb_neurons`.
    pub bias: Cow<'static, [i8]>,
    /// An array of length `3 * nb_inputs * nb_neurons`.
    pub input_weights: Cow<'static, [i8]>,
    /// An array of length `3 * nb_neurons^2`.
    pub recurrent_weights: Cow<'static, [i8]>,
    pub nb_inputs: usize,
    pub nb_neurons: usize,
    pub activation: Activation,
}

/// An `RnnModel` contains all the model parameters for the denoising algorithm.
/// `nnnoiseless` has a built-in model that should work for most purposes, but if you have
/// specific needs then you might benefit from training a custom model. Scripts for model
/// training are available as part of [`RNNoise`]; once the model is trained, you can load it
/// here.
///
/// [`RNNoise`]: https://github.com/xiph/rnnoise
#[derive(Clone)]
pub struct RnnModel {
    pub(crate) input_dense: DenseLayer,
    pub(crate) vad_gru: GruLayer,
    pub(crate) noise_gru: GruLayer,
    pub(crate) denoise_gru: GruLayer,
    pub(crate) denoise_output: DenseLayer,
    pub(crate) vad_output: DenseLayer,
}

#[derive(Clone)]
pub struct RnnState<'model> {
    model: Cow<'model, RnnModel>,
    vad_gru_state: [f32; MAX_NEURONS],
    noise_gru_state: [f32; MAX_NEURONS],
    denoise_gru_state: [f32; MAX_NEURONS],
}

impl RnnModel {
    /// Reads an `RnnModel` from an array of bytes, in the format produced by the
    /// `nnnoiseless` training scripts.
    pub fn from_bytes(bytes: &[u8]) -> Option<RnnModel> {
        RnnModel::from_bytes_impl(to_i8(bytes), |xs| Cow::Owned(xs.to_owned()))
    }

    /// Reads an `RnnModel` from a static array of bytes, in the format produced by the
    /// `nnnoiseless` training scripts.
    ///
    /// This differs from [`RnnModel::from_bytes`] in that the returned model doesn't need to
    /// allocate its own byte buffers; it will just store references to the provided `bytes` array.
    ///
    /// For example, if you have your neural network weights available at compile-time then the
    /// following code will embed them into your binary and initialize a model without allocation:
    ///
    /// ```ignore
    /// let weight_data: &'static [u8] = include_bytes!("/path/to/model/weights.rnn");
    /// let model = RnnModel::from_static_bytes(weight_data).expect("Corrupted model file");
    /// ```
    pub fn from_static_bytes(bytes: &'static [u8]) -> Option<RnnModel> {
        RnnModel::from_bytes_impl(to_i8(bytes), Cow::Borrowed)
    }

    /// Reads an `RnnModel` from an array of bytes, in our new nnnoiseless format.
    ///
    /// The format is simple: each NN layer is represented by an array of signed `i8`'s,
    /// and these layers as simply concatenated.
    ///
    /// The format for a dense layer is
    /// <nb_neurons> <nb_inputs> <activation>
    /// <weights...>
    /// <bias...>
    /// where each of the <?> terms represents a single integer, and each of the <?...> terms
    /// represents an array of integers of the appropriate length (`weights` has length
    /// `nb_neurons * nb_inputs` and `bias` has length `nb_neurons`).
    ///
    /// The format for a GRU layer is
    /// <nb_neurons> <nb_inputs> <activation>
    /// <input_weights...>
    /// <recurrent_weights...>
    /// <bias...>
    /// where `input_weights` and `recurrent_weights` have length `3 * nb_inputs * nb_neurons` each,
    /// and `bias` has length `3 * nb_neurons`.
    fn from_bytes_impl<'a>(
        bytes: &'a [i8],
        moo: fn(&'a [i8]) -> Cow<'static, [i8]>,
    ) -> Option<RnnModel> {
        let read_array = |bytes: &'a [i8], len: usize| -> Option<(Cow<'static, [i8]>, &[i8])> {
            if bytes.len() >= len {
                Some((moo(&bytes[..len]), &bytes[len..]))
            } else {
                None
            }
        };

        fn unsigned(b: i8) -> Option<usize> {
            if b >= 0 {
                Some(b as usize)
            } else {
                None
            }
        }

        fn act(x: i8) -> Option<Activation> {
            match x {
                0 => Some(Activation::Tanh),
                1 => Some(Activation::Sigmoid),
                2 => Some(Activation::Relu),
                _ => None,
            }
        }

        let read_dense = |bytes: &'a [i8]| -> Option<(DenseLayer, &[i8])> {
            if bytes.len() < 3 {
                return None;
            }

            let nb_inputs = unsigned(bytes[0])?;
            let nb_neurons = unsigned(bytes[1])?;
            let activation = act(bytes[2])?;
            let (input_weights, bytes) = read_array(&bytes[3..], nb_neurons * nb_inputs)?;
            let (bias, bytes) = read_array(bytes, nb_neurons)?;

            let layer = DenseLayer {
                nb_inputs,
                nb_neurons,
                input_weights,
                bias,
                activation,
            };
            Some((layer, bytes))
        };

        let read_gru = |bytes: &'a [i8]| -> Option<(GruLayer, &[i8])> {
            if bytes.len() < 3 {
                return None;
            }

            let nb_inputs = unsigned(bytes[0])?;
            let nb_neurons = unsigned(bytes[1])?;
            let activation = act(bytes[2])?;
            let (input_weights, bytes) = read_array(&bytes[3..], 3 * nb_neurons * nb_inputs)?;
            let (recurrent_weights, bytes) = read_array(bytes, 3 * nb_neurons * nb_neurons)?;
            let (bias, bytes) = read_array(bytes, 3 * nb_neurons)?;

            let layer = GruLayer {
                nb_inputs,
                nb_neurons,
                input_weights,
                recurrent_weights,
                bias,
                activation,
            };
            Some((layer, bytes))
        };

        let (input_dense, bytes) = read_dense(bytes)?;
        let (vad_gru, bytes) = read_gru(bytes)?;
        let (noise_gru, bytes) = read_gru(bytes)?;
        let (denoise_gru, bytes) = read_gru(bytes)?;
        let (denoise_output, bytes) = read_dense(bytes)?;
        let (vad_output, bytes) = read_dense(bytes)?;

        if !bytes.is_empty() {
            return None;
        }

        // The input to the first layer must be of size 42, because that's how many features
        // there are. The denoise output must be of size 22, and the vad output must be of size 1.
        // Other than that, the output of one layer must match with the inputs of the following
        // layer.
        if input_dense.nb_inputs != 42
            || denoise_output.nb_neurons != 22
            || vad_output.nb_neurons != 1
        {
            return None;
        }
        if input_dense.nb_neurons != vad_gru.nb_inputs || vad_gru.nb_neurons != vad_output.nb_inputs
        {
            return None;
        }
        if 42 + input_dense.nb_neurons + vad_gru.nb_neurons != noise_gru.nb_inputs {
            return None;
        }
        if 42 + vad_gru.nb_neurons + noise_gru.nb_neurons != denoise_gru.nb_inputs {
            return None;
        }
        if denoise_gru.nb_neurons != denoise_output.nb_inputs {
            return None;
        }

        Some(RnnModel {
            input_dense,
            vad_gru,
            noise_gru,
            denoise_gru,
            denoise_output,
            vad_output,
        })
    }
}

impl Default for RnnModel {
    fn default() -> RnnModel {
        let bytes: &'static [u8] = include_bytes!("weights.rnn");
        RnnModel::from_static_bytes(bytes).unwrap()
    }
}

impl DenseLayer {
    fn matrix(&self) -> SubMatrix<'_> {
        SubMatrix {
            data: self.input_weights.as_ref(),
            stride: self.nb_neurons,
            offset: 0,
        }
    }

    fn compute(&self, output: &mut [f32], input: &[f32]) {
        copy_i8(output, &self.bias[..]);
        self.matrix().mul_add(output, input);

        match self.activation {
            Activation::Sigmoid => {
                for out in output.iter_mut() {
                    *out = sigmoid_approx(*out * WEIGHTS_SCALE);
                }
            }
            Activation::Tanh => {
                for out in output.iter_mut() {
                    *out = tansig_approx(*out * WEIGHTS_SCALE);
                }
            }
            Activation::Relu => {
                for out in output.iter_mut() {
                    *out = relu(*out * WEIGHTS_SCALE);
                }
            }
        }
    }
}

impl GruLayer {
    fn input_submatrix(&self, offset: usize) -> SubMatrix<'_> {
        SubMatrix {
            data: self.input_weights.as_ref(),
            stride: self.nb_neurons * 3,
            offset,
        }
    }

    fn rec_submatrix(&self, offset: usize) -> SubMatrix<'_> {
        SubMatrix {
            data: self.recurrent_weights.as_ref(),
            stride: self.nb_neurons * 3,
            offset,
        }
    }

    fn compute(&self, state: &mut [f32], input: &[f32]) {
        let mut z = [0.0; MAX_NEURONS];
        let mut r = [0.0; MAX_NEURONS];
        let mut h = [0.0; MAX_NEURONS];
        let n = self.nb_neurons;

        // Compute update gate.
        copy_i8(&mut z[0..n], &self.bias[0..n]);
        self.input_submatrix(0).mul_add(&mut z[0..n], input);
        self.rec_submatrix(0).mul_add(&mut z[0..n], &state[..]);
        for z in z[0..n].iter_mut() {
            *z = sigmoid_approx(WEIGHTS_SCALE * *z);
        }

        // Compute reset gate.
        copy_i8(&mut r[0..n], &self.bias[n..(2 * n)]);
        self.input_submatrix(n).mul_add(&mut r[0..n], input);
        self.rec_submatrix(n).mul_add(&mut r[0..n], &state[..]);
        for (out, &s) in r[0..n].iter_mut().zip(&state[..]) {
            *out = s * sigmoid_approx(WEIGHTS_SCALE * *out);
        }

        // Compute output.
        copy_i8(&mut h[0..n], &self.bias[(2 * n)..]);
        self.input_submatrix(2 * n).mul_add(&mut h[0..n], input);
        self.rec_submatrix(2 * n).mul_add(&mut h[0..n], &r[0..n]);

        for (s, &z, &h) in zip3(state, &z[0..n], &h[0..n]) {
            let h = match self.activation {
                Activation::Sigmoid => sigmoid_approx(WEIGHTS_SCALE * h),
                Activation::Tanh => tansig_approx(WEIGHTS_SCALE * h),
                Activation::Relu => relu(WEIGHTS_SCALE * h),
            };
            *s = z * *s + (1.0 - z) * h;
        }
    }
}

impl<'model> RnnState<'model> {
    pub(crate) fn new(model: Cow<'model, RnnModel>) -> RnnState<'model> {
        RnnState {
            model,
            vad_gru_state: [0.0; MAX_NEURONS],
            noise_gru_state: [0.0; MAX_NEURONS],
            denoise_gru_state: [0.0; MAX_NEURONS],
        }
    }

    pub fn compute(&mut self, gains: &mut [f32], vad: &mut [f32], input: &[f32]) {
        assert_eq!(input.len(), INPUT_SIZE);

        let mut buf = [0.0; MAX_NEURONS * 3];
        let mut denoise_buf = [0.0; MAX_NEURONS * 3];
        let model = &self.model;

        let vad_gru_state = &mut self.vad_gru_state[..model.vad_gru.nb_neurons];
        let noise_gru_state = &mut self.noise_gru_state[..model.noise_gru.nb_neurons];
        let denoise_gru_state = &mut self.denoise_gru_state[..model.denoise_gru.nb_neurons];
        model
            .input_dense
            .compute(&mut buf[0..model.input_dense.nb_neurons], input);
        model
            .vad_gru
            .compute(vad_gru_state, &buf[0..model.input_dense.nb_neurons]);
        model.vad_output.compute(vad, vad_gru_state);

        copy(&mut buf[model.input_dense.nb_neurons..], vad_gru_state);
        copy(
            &mut buf[(model.input_dense.nb_neurons + model.vad_gru.nb_neurons)..],
            input,
        );
        model.noise_gru.compute(noise_gru_state, &buf);

        copy(&mut denoise_buf, vad_gru_state);
        copy(
            &mut denoise_buf[model.vad_gru.nb_neurons..],
            noise_gru_state,
        );
        copy(
            &mut denoise_buf[(model.vad_gru.nb_neurons + model.noise_gru.nb_neurons)..],
            input,
        );
        model.denoise_gru.compute(denoise_gru_state, &denoise_buf);
        model.denoise_output.compute(gains, denoise_gru_state);
    }
}

const INPUT_SIZE: usize = 42;

fn copy(dst: &mut [f32], src: &[f32]) {
    for (x, y) in dst.iter_mut().zip(src) {
        *x = *y;
    }
}

fn copy_i8(dst: &mut [f32], src: &[i8]) {
    for (x, y) in dst.iter_mut().zip(src) {
        *x = *y as f32;
    }
}

/// A column slice of a row-major `i8` weight matrix.
///
/// The matrix has `data.len() / stride` rows (one per input) and `stride` columns (one per
/// neuron of the owning layer, spanning all three gates for GRUs). `offset` selects the first
/// column, so a `SubMatrix` covers the `stride - offset` columns from `offset` onwards: for a
/// GRU gate that is one third of the layer's columns.
///
/// [`SubMatrix::mul_add`] accumulates `output[j] += sum_i data[i * stride + offset + j] * input[i]`.
#[derive(Clone, Copy)]
struct SubMatrix<'a> {
    data: &'a [i8],
    stride: usize,
    offset: usize,
}

impl<'a> SubMatrix<'a> {
    /// The number of rows, i.e. the number of inputs the matrix multiplies.
    fn rows(&self) -> usize {
        self.data.len() / self.stride
    }

    /// Adds `matrix * input` to `output`.
    ///
    /// Inputs beyond the matrix's row count and outputs at or past column `stride` are left
    /// alone, so callers may pass buffers larger than the matrix covers.
    ///
    /// The backend is chosen at run time on x86_64, and at compile time on wasm32 (the `simd128`
    /// target feature) and aarch64 (`neon`, which is part of the baseline target); everywhere
    /// else a portable scalar loop is used. Backends differ only in floating-point rounding:
    /// the fused-multiply-add backends round each product-add once instead of twice, so their
    /// results stay within a few ulps of the scalar loop.
    #[inline]
    fn mul_add(&self, output: &mut [f32], input: &[f32]) {
        let input_len = input.len().min(self.rows());
        let output_len = output.len().min(self.stride.saturating_sub(self.offset));
        let input = &input[..input_len];
        let output = &mut output[..output_len];

        #[cfg(target_arch = "x86_64")]
        {
            // `is_x86_feature_detected!` caches its result after the first call.
            // SAFETY: each kernel is only called on CPUs reporting the features it enables.
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                unsafe {
                    return self.mul_add_avx2_fma(output, input);
                }
            }
            if std::is_x86_feature_detected!("avx") {
                unsafe {
                    return self.mul_add_avx(output, input);
                }
            }
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            // SAFETY: the `simd128` target feature is enabled for the whole crate.
            unsafe {
                return self.mul_add_wasm(output, input);
            }
        }

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: NEON is part of the baseline aarch64 target, so every CPU has it.
            unsafe {
                return self.mul_add_neon(output, input);
            }
        }

        self.mul_add_scalar(output, input)
    }

    /// The portable fallback.
    fn mul_add_scalar(&self, output: &mut [f32], input: &[f32]) {
        self.mul_add_scalar_from(output, input, 0);
    }

    /// Scalar loop over the output columns from `start` onwards.
    ///
    /// The SIMD kernels use this for their trailing columns, which is why the bound handling
    /// lives here exactly once.
    ///
    /// Accumulation runs row by row over contiguous columns so the compiler can vectorise
    /// it on every target (SSE2 on baseline x86_64, NEON on aarch64). Each column is still
    /// summed from zero and added to its bias at the end, in the same order as the SIMD
    /// kernels, so all non-FMA backends produce identical bits.
    fn mul_add_scalar_from(&self, output: &mut [f32], input: &[f32], start: usize) {
        let n = output.len() - start;
        let mut acc = [0.0f32; 3 * MAX_NEURONS];
        let acc = &mut acc[..n];
        for (row, &x) in input.iter().enumerate() {
            let weights = &self.data[row * self.stride + self.offset + start..][..n];
            for (a, &w) in acc.iter_mut().zip(weights) {
                *a += w as f32 * x;
            }
        }
        for (out, a) in output[start..].iter_mut().zip(acc) {
            *out += *a;
        }
    }

    /// AVX kernel: 16 columns at a time as two 8-wide accumulators.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx")]
    unsafe fn mul_add_avx(&self, output: &mut [f32], input: &[f32]) {
        use core::arch::x86_64::*;

        let base = self.offset;
        let stride = self.stride;
        let data = self.data.as_ptr();
        const CHUNK: usize = 16;
        let mut col = 0;

        while col + CHUNK <= output.len() {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();

            for (row, &x) in input.iter().enumerate() {
                // SAFETY: `base + col + CHUNK <= stride` and `row < rows`, so this reads 16
                // bytes inside `self.data`.
                let w = _mm_loadu_si128(data.add(row * stride + base + col) as *const __m128i);
                let x = _mm256_set1_ps(x);
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(widen_i8x8_avx(w), x));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(widen_i8x8_avx(_mm_srli_si128(w, 8)), x));
            }

            // SAFETY: `col + CHUNK <= output.len()`, so these address 16 f32 inside `output`.
            let out = output[col..].as_mut_ptr();
            _mm256_storeu_ps(out, _mm256_add_ps(_mm256_loadu_ps(out), acc0));
            _mm256_storeu_ps(out.add(8), _mm256_add_ps(_mm256_loadu_ps(out.add(8)), acc1));
            col += CHUNK;
        }

        self.mul_add_scalar_from(output, input, col)
    }

    /// AVX2 + FMA kernel: 16 columns at a time, sign-extending with `vpmovsxbd` and
    /// accumulating with fused multiply-adds.
    ///
    /// AVX2 without FMA does not occur on shipping CPUs; such a machine falls through to the
    /// AVX kernel, which is correct and nearly as fast.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn mul_add_avx2_fma(&self, output: &mut [f32], input: &[f32]) {
        use core::arch::x86_64::*;

        let base = self.offset;
        let stride = self.stride;
        let data = self.data.as_ptr();
        const CHUNK: usize = 16;
        let mut col = 0;

        while col + CHUNK <= output.len() {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();

            for (row, &x) in input.iter().enumerate() {
                // SAFETY: `base + col + CHUNK <= stride` and `row < rows`, so this reads 16
                // bytes inside `self.data`.
                let w = _mm_loadu_si128(data.add(row * stride + base + col) as *const __m128i);
                let x = _mm256_set1_ps(x);
                acc0 = _mm256_fmadd_ps(widen_i8x8_avx2(w), x, acc0);
                acc1 = _mm256_fmadd_ps(widen_i8x8_avx2(_mm_srli_si128(w, 8)), x, acc1);
            }

            // SAFETY: `col + CHUNK <= output.len()`, so these address 16 f32 inside `output`.
            let out = output[col..].as_mut_ptr();
            _mm256_storeu_ps(out, _mm256_add_ps(_mm256_loadu_ps(out), acc0));
            _mm256_storeu_ps(out.add(8), _mm256_add_ps(_mm256_loadu_ps(out.add(8)), acc1));
            col += CHUNK;
        }

        self.mul_add_scalar_from(output, input, col)
    }

    /// wasm32 SIMD kernel: 16 columns at a time as four 4-wide accumulators.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[target_feature(enable = "simd128")]
    unsafe fn mul_add_wasm(&self, output: &mut [f32], input: &[f32]) {
        use core::arch::wasm32::*;

        let base = self.offset;
        let stride = self.stride;
        let data = self.data.as_ptr();
        const CHUNK: usize = 16;
        let mut col = 0;

        while col + CHUNK <= output.len() {
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);
            let mut acc2 = f32x4_splat(0.0);
            let mut acc3 = f32x4_splat(0.0);

            for (row, &x) in input.iter().enumerate() {
                // SAFETY: `base + col + CHUNK <= stride` and `row < rows`, so this reads 16
                // bytes inside `self.data`.
                let w = v128_load(data.add(row * stride + base + col) as *const _);
                let w_lo = i16x8_extend_low_i8x16(w);
                let w_hi = i16x8_extend_high_i8x16(w);
                let x = f32x4_splat(x);
                acc0 = f32x4_add(
                    acc0,
                    f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(w_lo)), x),
                );
                acc1 = f32x4_add(
                    acc1,
                    f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(w_lo)), x),
                );
                acc2 = f32x4_add(
                    acc2,
                    f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(w_hi)), x),
                );
                acc3 = f32x4_add(
                    acc3,
                    f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(w_hi)), x),
                );
            }

            // SAFETY: `col + CHUNK <= output.len()`, so these address 16 f32 inside `output`.
            let out = output[col..].as_mut_ptr();
            for (k, acc) in [acc0, acc1, acc2, acc3].iter().copied().enumerate() {
                v128_store(
                    out.add(4 * k) as *mut _,
                    f32x4_add(v128_load(out.add(4 * k) as *const _), acc),
                );
            }
            col += CHUNK;
        }

        self.mul_add_scalar_from(output, input, col)
    }

    /// aarch64 NEON kernel: 16 columns at a time as four 4-wide accumulators.
    ///
    /// NEON is part of the baseline aarch64 target, so unlike x86_64 this needs no run-time
    /// dispatch. Like the AVX2+FMA kernel it accumulates with fused multiply-adds.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[target_feature(enable = "neon")]
    unsafe fn mul_add_neon(&self, output: &mut [f32], input: &[f32]) {
        use core::arch::aarch64::*;

        let base = self.offset;
        let stride = self.stride;
        let data = self.data.as_ptr();
        const CHUNK: usize = 16;
        let mut col = 0;

        while col + CHUNK <= output.len() {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);

            for (row, &x) in input.iter().enumerate() {
                // SAFETY: `base + col + CHUNK <= stride` and `row < rows`, so this reads 16
                // bytes inside `self.data`.
                let w = vld1q_s8(data.add(row * stride + base + col));
                let x = vdupq_n_f32(x);
                // Sign-extend i8 -> i16 -> i32 -> f32, four lanes at a time.
                let w16_lo = vmovl_s8(vget_low_s8(w));
                let w16_hi = vmovl_high_s8(w);
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_lo))), x);
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_high_s16(w16_lo)), x);
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_hi))), x);
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vmovl_high_s16(w16_hi)), x);
            }

            // SAFETY: `col + CHUNK <= output.len()`, so these address 16 f32 inside `output`.
            let out = output[col..].as_mut_ptr();
            for (k, acc) in [acc0, acc1, acc2, acc3].iter().copied().enumerate() {
                vst1q_f32(out.add(4 * k), vaddq_f32(vld1q_f32(out.add(4 * k)), acc));
            }
            col += CHUNK;
        }

        self.mul_add_scalar_from(output, input, col)
    }
}

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__m128i, __m256};

/// Sign-extend the low 8 bytes of `w` into eight f32 lanes, using only AVX.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn widen_i8x8_avx(w: __m128i) -> __m256 {
    use core::arch::x86_64::*;
    let i16 = _mm_srai_epi16(_mm_unpacklo_epi8(w, w), 8);
    let i32_lo = _mm_srai_epi32(_mm_unpacklo_epi16(i16, i16), 16);
    let i32_hi = _mm_srai_epi32(_mm_unpackhi_epi16(i16, i16), 16);
    _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_cvtepi32_ps(i32_lo)),
        _mm_cvtepi32_ps(i32_hi),
        1,
    )
}

/// Sign-extend the low 8 bytes of `w` into eight f32 lanes, using `vpmovsxbd`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn widen_i8x8_avx2(w: __m128i) -> __m256 {
    use core::arch::x86_64::*;
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Declares a test that runs under `cargo test` natively and under wasm-bindgen-test
    /// on wasm32.
    macro_rules! test_on_all_targets {
        ($(#[$meta:meta])* fn $name:ident() $body:block) => {
            #[cfg_attr(not(target_arch = "wasm32"), test)]
            #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
            $(#[$meta])*
            fn $name() $body
        };
    }

    /// Every `SubMatrix` shape the built-in model produces, as `(rows, stride, offset, columns)`.
    /// GRUs call `mul_add` three times with offsets `0`, `n`, `2n`; one gate is listed per layer.
    const MODEL_SHAPES: [(&str, usize, usize, usize, usize); 6] = [
        ("input_dense", 42, 24, 0, 24),
        ("vad_gru/reset", 24, 72, 24, 24),
        ("noise_gru/reset", 90, 144, 48, 48),
        ("denoise_gru/output", 114, 288, 192, 96),
        ("denoise_output", 96, 22, 0, 22),
        ("vad_output", 24, 1, 0, 1),
    ];

    /// xorshift64*: seeded, so failures reproduce exactly.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Rng {
            Rng(seed | 1)
        }

        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        }

        /// A full-mantissa f32 uniform in `[-mag, mag)`.
        fn next_f32(&mut self, mag: f32) -> f32 {
            let m = f32::from_bits((self.next_u32() & 0x007F_FFFF) | 0x3F80_0000);
            (m - 1.5) * 2.0 * mag
        }

        fn next_i8(&mut self) -> i8 {
            (self.next_u32() >> 24) as i8
        }
    }

    /// One `mul_add` problem: a weight matrix, starting output values (the biases), and an
    /// input vector of a chosen length.
    #[derive(Clone)]
    struct Case {
        name: String,
        data: Vec<i8>,
        stride: usize,
        offset: usize,
        initial: Vec<f32>,
        input: Vec<f32>,
    }

    impl Case {
        fn with_input_len(
            name: &str,
            rows: usize,
            stride: usize,
            offset: usize,
            columns: usize,
            input_len: usize,
            seed: u64,
        ) -> Case {
            let mut rng = Rng::new(seed);
            let initial: Vec<f32> = (0..columns.min(stride.saturating_sub(offset)))
                .map(|_| rng.next_f32(16.0))
                .collect();
            Case {
                name: name.to_owned(),
                // A trailing partial row, which must be ignored like upstream's chunks_exact did.
                data: (0..rows * stride + stride / 2)
                    .map(|_| rng.next_i8())
                    .collect(),
                stride,
                offset,
                initial,
                input: (0..input_len).map(|_| rng.next_f32(2.0)).collect(),
            }
        }

        fn new(
            name: &str,
            rows: usize,
            stride: usize,
            offset: usize,
            columns: usize,
            extra_inputs: usize,
            seed: u64,
        ) -> Case {
            Self::with_input_len(
                name,
                rows,
                stride,
                offset,
                columns,
                rows + extra_inputs,
                seed,
            )
        }

        /// Same shape as `base` but every weight is `w`: exercises the sign-extension edges.
        fn with_uniform_weights(base: &Case, w: i8) -> Case {
            let mut c = base.clone();
            c.name = format!("{} weights={}", base.name, w);
            c.data.iter_mut().for_each(|x| *x = w);
            c
        }

        fn rows(&self) -> usize {
            self.data.len() / self.stride
        }

        fn columns(&self) -> usize {
            self.initial.len()
        }

        fn matrix(&self) -> SubMatrix<'_> {
            SubMatrix {
                data: &self.data,
                stride: self.stride,
                offset: self.offset,
            }
        }

        /// Slices clipped exactly as `mul_add` clips them, for calling kernels directly.
        fn clipped(&self) -> (Vec<f32>, &[f32]) {
            (
                self.initial.clone(),
                &self.input[..self.input.len().min(self.rows())],
            )
        }

        /// The full output buffer with NaN sentinels past the matrix's columns.
        fn padded(&self) -> Vec<f32> {
            let mut out = self.initial.clone();
            out.extend([f32::NAN; 3]);
            out
        }

        /// Goes through the run-time dispatch with the unclipped buffers.
        fn run_dispatch(&self) -> Vec<f32> {
            let mut out = self.padded();
            self.matrix().mul_add(&mut out, &self.input);
            out
        }

        fn run_scalar(&self) -> Vec<f32> {
            let (mut out, input) = self.clipped();
            self.matrix().mul_add_scalar(&mut out, input);
            out
        }

        #[cfg(target_arch = "x86_64")]
        fn run_avx(&self) -> Vec<f32> {
            let (mut out, input) = self.clipped();
            unsafe { self.matrix().mul_add_avx(&mut out, input) };
            out
        }

        #[cfg(target_arch = "x86_64")]
        fn run_avx2_fma(&self) -> Vec<f32> {
            let (mut out, input) = self.clipped();
            unsafe { self.matrix().mul_add_avx2_fma(&mut out, input) };
            out
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        fn run_wasm(&self) -> Vec<f32> {
            let (mut out, input) = self.clipped();
            unsafe { self.matrix().mul_add_wasm(&mut out, input) };
            out
        }

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        fn run_neon(&self) -> Vec<f32> {
            let (mut out, input) = self.clipped();
            unsafe { self.matrix().mul_add_neon(&mut out, input) };
            out
        }
    }

    /// Model shapes plus awkward ones: every SIMD tail length, the last column, offsets past
    /// the stride, and inputs shorter or longer than the row count.
    fn cases() -> Vec<Case> {
        let mut cases = Vec::new();
        for (i, &(name, rows, stride, offset, columns)) in MODEL_SHAPES.iter().enumerate() {
            // Five extra inputs must be ignored.
            cases.push(Case::new(
                name,
                rows,
                stride,
                offset,
                columns,
                5,
                0x1000 + i as u64,
            ));
        }
        // Every tail length 0..=48 for the 16-wide kernels, with an unaligned stride and offset.
        for columns in 0..=48 {
            cases.push(Case::new(
                "tail",
                37,
                50,
                2,
                columns,
                0,
                0x2000 + columns as u64,
            ));
        }
        cases.push(Case::new("last_column", 9, 8, 7, 8, 0, 0x3000));
        cases.push(Case::new("offset_past_stride", 9, 8, 9, 4, 0, 0x3001));
        cases.push(Case::with_input_len(
            "short_input",
            20,
            24,
            0,
            24,
            13,
            0x3002,
        ));
        cases.push(Case::with_input_len(
            "empty_input",
            20,
            24,
            0,
            24,
            0,
            0x3003,
        ));
        cases.push(Case::new("no_columns", 20, 24, 0, 0, 0, 0x3004));
        // Sign-extension edges over a shape that hits the SIMD path and its tail.
        let base = Case::new("weights", 40, 24, 0, 24, 0, 0x4000);
        for w in [i8::MIN, -1, 0, 1, i8::MAX] {
            cases.push(Case::with_uniform_weights(&base, w));
        }
        cases
    }

    /// f64 reference and a per-element rounding bound, independent of f32 accumulation order.
    fn reference(case: &Case) -> (Vec<f32>, Vec<f32>) {
        let n = case.rows().min(case.input.len());
        let mut expected = Vec::with_capacity(case.columns());
        let mut bound = Vec::with_capacity(case.columns());
        for j in 0..case.columns() {
            let mut acc = 0.0f64;
            let mut magnitude = case.initial[j] as f64;
            for i in 0..n {
                let term = case.data[i * case.stride + case.offset + j] as f32 as f64
                    * case.input[i] as f64;
                acc += term;
                magnitude += term.abs();
            }
            expected.push((case.initial[j] as f64 + acc) as f32);
            // Each f32 rounding costs at most eps/2 relative to the running magnitude; allow
            // one per product-add plus two, then double the budget so only real defects fail.
            bound.push(((n + 2) as f64 * f32::EPSILON as f64 * magnitude.abs() * 2.0) as f32);
        }
        (expected, bound)
    }

    fn assert_values_match(backend: &str, case: &Case, actual: &[f32]) {
        let (expected, bound) = reference(case);
        assert!(
            actual.len() >= case.columns(),
            "{backend}/{}: got {} outputs, need at least {}",
            case.name,
            actual.len(),
            case.columns()
        );
        for j in 0..case.columns() {
            let err = (actual[j] as f64 - expected[j] as f64).abs();
            assert!(
                err <= bound[j] as f64,
                "{backend}/{}: output[{}] is {} but reference is {} (error {} exceeds bound {})",
                case.name,
                j,
                actual[j],
                expected[j],
                err,
                bound[j]
            );
        }
    }

    test_on_all_targets! {
        /// The scalar path on every case; this is also the only path on targets without a kernel.
        fn scalar_matches_reference() {
            for case in cases() {
                assert_values_match("scalar", &case, &case.run_scalar());
            }
        }
    }

    test_on_all_targets! {
        /// The public entry point must clip inputs and outputs exactly like the reference does
        /// and never write past the matrix's columns.
        fn dispatch_matches_reference_and_respects_bounds() {
            for case in cases() {
                let out = case.run_dispatch();
                assert_values_match("dispatch", &case, &out);
                let columns = case.columns();
                for (k, x) in out[columns..].iter().enumerate() {
                    assert!(
                        x.is_nan(),
                        "dispatch/{}: wrote into padding[{k}] ({x}) past column {columns}",
                        case.name
                    );
                }
            }
        }
    }

    test_on_all_targets! {
        /// Inputs beyond the matrix's rows must not influence the result.
        fn extra_inputs_are_ignored() {
            for (i, &(name, rows, stride, offset, columns)) in MODEL_SHAPES.iter().enumerate() {
                let base = Case::new(name, rows, stride, offset, columns, 0, 0x5000 + i as u64);
                let mut extra = Case::new(name, rows, stride, offset, columns, 9, 0x5000 + i as u64);
                // Same weights, biases and first `rows` inputs; then garbage.
                extra.input[rows..].iter_mut().for_each(|x| *x = f32::from_bits(0x7F7F_FFFF));
                let (base, extra) = (base.run_dispatch(), extra.run_dispatch());
                // The padding is NaN sentinels, which never compare equal; compare the columns.
                assert_eq!(base[..columns], extra[..columns], "{name}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    test_on_all_targets! {
        fn avx_matches_reference() {
            if !std::is_x86_feature_detected!("avx") {
                eprintln!("skipping: no AVX");
                return;
            }
            for case in cases() {
                assert_values_match("avx", &case, &case.run_avx());
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    test_on_all_targets! {
        fn avx2_fma_matches_reference() {
            if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
                eprintln!("skipping: no AVX2+FMA");
                return;
            }
            for case in cases() {
                assert_values_match("avx2+fma", &case, &case.run_avx2_fma());
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    test_on_all_targets! {
        /// Without FMA the AVX kernel performs the same mul-then-add sequence as the scalar
        /// loop, so it must be bit-identical: users with and without AVX get the same output.
        fn avx_is_bit_identical_to_scalar() {
            if !std::is_x86_feature_detected!("avx") {
                return;
            }
            for case in cases() {
                assert_eq!(case.run_scalar(), case.run_avx(), "{}", case.name);
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    test_on_all_targets! {
        fn wasm_simd_matches_reference() {
            for case in cases() {
                assert_values_match("wasm-simd128", &case, &case.run_wasm());
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    test_on_all_targets! {
        /// NEON is the one backend that is always present on its target, so the dispatch test
        /// above already exercises it; this pins the kernel itself to the f64 reference.
        fn neon_matches_reference() {
            for case in cases() {
                assert_values_match("neon", &case, &case.run_neon());
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    test_on_all_targets! {
        /// Same argument as for AVX: mul-then-add, so bit-identical to the scalar loop.
        fn wasm_simd_is_bit_identical_to_scalar() {
            for case in cases() {
                assert_eq!(case.run_scalar(), case.run_wasm(), "{}", case.name);
            }
        }
    }

    /// Times every backend on the real model shapes and prints ns per call. A dev tool, not a
    /// correctness check; run with
    /// `cargo test --release kernel_timing_report -- --ignored --nocapture`.
    /// Times every backend compiled in on the real model shapes and prints ns per call. A dev
    /// tool, not a correctness check; run with
    /// `cargo test --release kernel_timing_report -- --ignored --nocapture`.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore]
    fn kernel_timing_report() {
        use std::time::{Duration, Instant};

        /// ns per `run()`, calibrated to take at least 30 ms in total.
        fn measure(mut run: impl FnMut()) -> f64 {
            let mut iters = 1u64;
            loop {
                let start = Instant::now();
                for _ in 0..iters {
                    run();
                }
                let elapsed = start.elapsed();
                if elapsed >= Duration::from_millis(30) || iters >= 1 << 26 {
                    return elapsed.as_secs_f64() * 1e9 / iters as f64;
                }
                iters *= 2;
            }
        }

        println!(
            "{:>18} {:>6} {:>10}   {:<40} {:>7}",
            "shape", "MACs", "scalar ns", "other backends, ns", "best x"
        );
        for &(name, rows, stride, offset, columns) in MODEL_SHAPES.iter() {
            let case = Case::new(name, rows, stride, offset, columns, 0, 7);
            let (out, input) = case.clipped();
            let m = case.matrix();
            // Every timed call starts from a fresh copy of the biases; subtract that copy's cost.
            let reset = measure(|| {
                let o = out.clone();
                std::hint::black_box(&o);
            });
            let mut backends: Vec<(&str, f64)> = Vec::new();

            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx") {
                    backends.push((
                        "avx",
                        measure(|| {
                            let mut o = out.clone();
                            std::hint::black_box(&mut o);
                            unsafe { m.mul_add_avx(&mut o, input) };
                        }) - reset,
                    ));
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    backends.push((
                        "avx2+fma",
                        measure(|| {
                            let mut o = out.clone();
                            std::hint::black_box(&mut o);
                            unsafe { m.mul_add_avx2_fma(&mut o, input) };
                        }) - reset,
                    ));
                }
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            backends.push((
                "neon",
                measure(|| {
                    let mut o = out.clone();
                    std::hint::black_box(&mut o);
                    unsafe { m.mul_add_neon(&mut o, input) };
                }) - reset,
            ));

            let scalar = measure(|| {
                let mut o = out.clone();
                std::hint::black_box(&mut o);
                m.mul_add_scalar(&mut o, input);
            }) - reset;
            let best = backends.iter().fold(scalar, |a, b| a.min(b.1));
            let cells: Vec<String> = backends
                .iter()
                .map(|(backend, ns)| format!("{backend} {ns:.1}"))
                .collect();
            println!(
                "{:>18} {:>6} {:>10.1}   {:<40} {:>6.2}x",
                name,
                rows * columns,
                scalar,
                cells.join("  "),
                scalar / best
            );
        }
    }
}
