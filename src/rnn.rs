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
    vad_gru_state: Vec<f32>,
    noise_gru_state: Vec<f32>,
    denoise_gru_state: Vec<f32>,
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
        let vad_gru_state = vec![0.0f32; model.vad_gru.nb_neurons];
        let noise_gru_state = vec![0.0f32; model.noise_gru.nb_neurons];
        let denoise_gru_state = vec![0.0f32; model.denoise_gru.nb_neurons];
        RnnState {
            model,
            vad_gru_state,
            noise_gru_state,
            denoise_gru_state,
        }
    }

    pub fn compute(&mut self, gains: &mut [f32], vad: &mut [f32], input: &[f32]) {
        assert_eq!(input.len(), INPUT_SIZE);

        let mut buf = [0.0; MAX_NEURONS * 3];
        let mut denoise_buf = [0.0; MAX_NEURONS * 3];
        let model = &self.model;

        let vad_gru_state = &mut self.vad_gru_state[..];
        let noise_gru_state = &mut self.noise_gru_state[..];
        let denoise_gru_state = &mut self.denoise_gru_state[..];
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
    /// alone, so callers may pass buffers larger than the matrix covers. An `offset` at or
    /// past `stride` therefore adds nothing, where it used to panic.
    fn mul_add(&self, output: &mut [f32], input: &[f32]) {
        let input_len = input.len().min(self.rows());
        let output_len = output.len().min(self.stride.saturating_sub(self.offset));
        self.mul_add_scalar(&mut output[..output_len], &input[..input_len])
    }

    /// The scalar loop, on slices that `mul_add` has already clipped.
    fn mul_add_scalar(&self, output: &mut [f32], input: &[f32]) {
        if output.is_empty() {
            return;
        }
        for (col, input) in self.data.chunks_exact(self.stride).zip(input) {
            for (&x, out) in col[self.offset..].iter().zip(&mut *output) {
                *out += x as f32 * input;
            }
        }
    }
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
        // Every tail length 0..=48 for 16-wide kernels, with an unaligned stride and offset.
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
                        "dispatch/{}: wrote into padding[{}] ({}) past column {}",
                        case.name, k, x, columns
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
                assert_eq!(base[..columns], extra[..columns], "{}", name);
            }
        }
    }

    /// Times the backends compiled in on the real model shapes and prints ns per call. A dev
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

        println!("{:>18} {:>6} {:>10}", "shape", "MACs", "scalar ns");
        for &(name, rows, stride, offset, columns) in MODEL_SHAPES.iter() {
            let case = Case::new(name, rows, stride, offset, columns, 0, 7);
            let (out, input) = case.clipped();
            let m = case.matrix();
            // Every timed call starts from a fresh copy of the biases; subtract that copy's cost.
            let reset = measure(|| {
                let o = out.clone();
                std::hint::black_box(&o);
            });
            let scalar = measure(|| {
                let mut o = out.clone();
                std::hint::black_box(&mut o);
                m.mul_add_scalar(&mut o, input);
            }) - reset;
            println!("{:>18} {:>6} {:>10.1}", name, rows * columns, scalar);
        }
    }
}
