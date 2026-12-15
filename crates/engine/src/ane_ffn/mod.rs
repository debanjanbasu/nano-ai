//! Apple Neural Engine ("ANE") `SwiGLU` FFN offload for `Yowie-2B` (`WIDTH = 2048`, `FFN = 6144`).
//!
//! - Compiles a MIL program (`program(1.3)`) with functions `ffn256` and `ffn512` in a background
//!   thread at engine startup (`<user cache dir>/nano-ai-yowie-2b-ffn/<hash>/`).
//! - Stages `INT4_G64` or `INT3_G64` `gate_proj`, `up_proj`, and `down_proj` into fp16 `IOSurface`
//!   weight sets (their exact dequantized values) while the ANE evaluates the previous layer.
//! - Uses `MTLSharedEvent` GPU->ANE (`ready`) and ANE->GPU (`done`) handoffs so no host thread
//!   blocks mid-layer, and checks layer 0 against the Metal GPU FFN (result and speed) before enabling.
//! - Falls back transparently to the Metal GPU FFN if the private framework is unavailable,
//!   compilation fails, the GPU is faster on this chip, or any evaluation times out / produces
//!   non-finite rows.

mod ffn;
mod vision;

pub use ffn::{ANE_MAX_ROWS, ANE_MIN_ROWS, AneFfnOffload, AneState};
pub use vision::{VisionAneOffload, VisionAneState};

use std::sync::mpsc;
use std::time::Duration;

use nano_metal::ane::{Handoff, Program, SurfaceLayout};
use nano_metal::buffer::MetalBuffer;

pub(super) const COMPILE_LIMIT: Duration = Duration::from_secs(120);
pub(super) const JOB_BOUND: Duration = Duration::from_secs(2);
const CHECK_ROWS: u32 = 128;
/// fp16 keeps the ANE FFN within ~0.2% of the GPU's; the old `W8A8` path's ~4% would fail.
const CHECK_TOLERANCE: f64 = 0.01;

fn hex(value: f64) -> String {
    let bits = value.to_bits();
    let sign = if value.is_sign_negative() { "-" } else { "" };
    let exponent = ((bits >> 52) & 0x7ff).cast_signed() - 1023;
    let fraction = format!("{:013x}", bits & ((1 << 52) - 1));
    let fraction = fraction.trim_end_matches('0');
    if fraction.is_empty() {
        format!("{sign}0x1p{exponent:+}")
    } else {
        format!("{sign}0x1.{fraction}p{exponent:+}")
    }
}

pub(super) fn fp16(value: f64) -> String {
    format!("fp16({})", hex(value))
}

pub(super) struct MilFunction {
    pub(super) rows: u32,
    pub(super) params: Vec<String>,
    pub(super) body: String,
}

impl MilFunction {
    pub(super) fn line(&mut self, text: &str) {
        self.body.push_str("        ");
        self.body.push_str(text);
        self.body.push_str(";\n");
    }

    pub(super) fn tensor(ty: &str, rows: u32, width: u32) -> String {
        format!("tensor<{ty}, [1, 1, {rows}, {width}]>")
    }

    pub(super) fn half(&mut self, name: &str, rows: u32, width: u32, expression: &str) {
        let tensor = Self::tensor("fp16", rows, width);
        self.line(&format!("{tensor} {name} = {expression}"));
    }

    pub(super) fn input(&mut self, name: &str, layout: SurfaceLayout, rows: u32, width: u32) {
        self.params
            .push(format!("{} {name}", layout.buffer_type(rows, width)));
        let tensor = Self::tensor(layout.mil_type(), rows, width);
        self.line(&format!(
            "{tensor} {name}_t = tensor_buffer_to_tensor<ios17>(input = {name})"
        ));
    }

    pub(super) fn dequantize(&mut self, name: &str, rows: u32, width: u32) {
        let unit = fp16(1.0 / 128.0);
        self.half(
            &format!("{name}_d"),
            rows,
            width,
            &format!("dequantize(input = {name}_t, scale = {unit})"),
        );
    }

    pub(super) fn matmul(&mut self, name: &str, weights: &str, input: &str, rows: u32) {
        let tensor = Self::tensor("fp16", rows, self.rows);
        self.line(&format!(
            "{tensor} {name} = matmul(transpose_x = bool(false), transpose_y = bool(false), x = {weights}, y = {input})"
        ));
    }
}
fn placeholder_blob() -> Vec<u8> {
    let mut blob = vec![0_u8; 192];
    blob[0..4].copy_from_slice(&1_u32.to_le_bytes());
    blob[4..8].copy_from_slice(&2_u32.to_le_bytes());
    blob[64..68].copy_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
    blob[68..72].copy_from_slice(&1_u32.to_le_bytes());
    blob[72..80].copy_from_slice(&64_u64.to_le_bytes());
    blob[80..88].copy_from_slice(&128_u64.to_le_bytes());
    blob
}

/// Spawn the background ANE compile thread; `Err` only when the thread itself fails to spawn.
pub(super) fn spawn_compile(
    thread_name: &str,
    program_text: String,
    cache_tag: &str,
) -> std::io::Result<mpsc::Receiver<crate::Result<Program>>> {
    let (sender, receiver) = mpsc::channel();
    let cache_tag = cache_tag.to_owned();
    std::thread::Builder::new()
        .name(thread_name.to_owned())
        .spawn(move || {
            let prog = Program::compile(
                &program_text,
                &placeholder_blob(),
                &cache_tag,
                COMPILE_LIMIT,
            )
            .map_err(crate::Error::Metal);
            let _ = sender.send(prog);
        })?;
    Ok(receiver)
}

#[expect(unsafe_code)]
pub(super) fn finish_and_check(handoff: &Handoff, status: &MetalBuffer) -> bool {
    if !handoff.finish() {
        return false;
    }
    let status = unsafe { status.as_slice::<u32>()[0] };
    status == 0
}

#[must_use]
pub fn relative_difference(gpu: &[f32], ane: &[f32]) -> f64 {
    let (diff, reference) = gpu
        .iter()
        .zip(ane)
        .fold((0.0_f64, 0.0_f64), |(d, r), (&g, &a)| {
            let (g, a) = (f64::from(g), f64::from(a));
            ((g - a).mul_add(g - a, d), g.mul_add(g, r))
        });
    if reference == 0.0 {
        0.0
    } else {
        (diff / reference).sqrt()
    }
}

#[must_use]
pub const fn check_rows_and_tolerance() -> (u32, f64) {
    (CHECK_ROWS, CHECK_TOLERANCE)
}
