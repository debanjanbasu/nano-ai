//! Language-model `SwiGLU` FFN ANE offload (`WIDTH = 2048`, `FFN = 6144`).

use std::sync::{Arc, mpsc};

use nano_metal::ane::{self, AneKernels, Binding, Handoff, Program, Surface, SurfaceLayout};
use nano_metal::batch::CommandBatch;
use nano_metal::buffer::MetalBuffer;
use nano_metal::context::MetalContext;
use nano_metal::projection::AnyMatrix;
use nano_metal::shaders::ShaderLibrary;

use super::{JOB_BOUND, MilFunction, finish_and_check, fp16, spawn_compile};
use crate::artifact::{MappedArtifact, MatrixHandle};
use crate::model::{FFN, LAYERS, WIDTH};

const ANE_FUNCTION_ROWS: [u32; 2] = [256, 512];
/// Narrowest prefill chunk the ANE takes; narrower chunks stay on the GPU.
///
/// The ANE's fixed per-call cost and the serial command encoding it needs lost to the GPU end
/// to end at 128 rows on an iPhone SE 3 (252 vs 328 tok/s) and won from 256 rows up (346–419 vs
/// ~290 tok/s).
pub const ANE_MIN_ROWS: usize = 256;
pub const ANE_MAX_ROWS: usize = 512;
const CACHE_TAG: &str = "nano-ai-yowie-2b-ffn";
const X_LAYOUT: SurfaceLayout = SurfaceLayout::new(WIDTH as u32, ANE_MAX_ROWS as u32, true);
const Y_LAYOUT: SurfaceLayout = SurfaceLayout::new(WIDTH as u32, ANE_MAX_ROWS as u32, true);
const GATE_LAYOUT: SurfaceLayout = SurfaceLayout::new(FFN as u32, WIDTH as u32, true);
const DOWN_LAYOUT: SurfaceLayout = SurfaceLayout::new(WIDTH as u32, FFN as u32, true);
/// The ANE's `down_proj` matmul adds a fixed ~4e-4 rms absolute error at its output, ~1.5% of this
/// FFN's typical output (rms ~0.02); scaling its input by 32 (and the join by 1/32) leaves fp16
/// rounding (~0.1%) as the only error, with |y| up to 2047 before fp16 overflows.
const DOWN_INPUT_SCALE: f64 = 32.0;
/// Generate MIL function `ffn{rows}<ios18>` for Yowie-2B's 2048 -> 6144 -> 2048 `SwiGLU` FFN.
/// Everything stays fp16: int8 activations, per-row int8 weights and an int8 `SwiGLU` intermediate
/// (`W8A8`) cost ~4% relative error per layer and +0.7% wikitext perplexity.
fn ffn_mil_function(rows: u32) -> String {
    let (width, ffn) = (WIDTH as u32, FFN as u32);
    let mut f = MilFunction {
        rows,
        params: Vec::new(),
        body: String::new(),
    };
    f.input("x0", X_LAYOUT, width, rows);
    f.input("wg", GATE_LAYOUT, ffn, width);
    f.input("wu", GATE_LAYOUT, ffn, width);
    f.input("wd", DOWN_LAYOUT, width, ffn);
    f.matmul("gm", "wg_t", "x0_t", ffn);
    f.matmul("um", "wu_t", "x0_t", ffn);

    // SiLU(g) = (g / 2) * (1 + tanh(g / 2))
    f.half("gh", ffn, rows, &format!("mul(x = gm, y = {})", fp16(0.5)));
    f.half("th", ffn, rows, "tanh(x = gh)");
    f.half("tp", ffn, rows, &format!("add(x = th, y = {})", fp16(1.0)));
    f.half("si", ffn, rows, "mul(x = gh, y = tp)");
    f.half("h", ffn, rows, "mul(x = si, y = um)");
    f.half(
        "hs",
        ffn,
        rows,
        &format!("mul(x = h, y = {})", fp16(DOWN_INPUT_SCALE)),
    );
    f.matmul("yt", "wd_t", "hs", width);

    let stride = Y_LAYOUT.stride / Y_LAYOUT.element_bytes();
    let plane = stride * Y_LAYOUT.rows as usize;
    f.line(&format!(
        "{} y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([{plane}, {plane}, {stride}, 1]))",
        Y_LAYOUT.buffer_type(width, rows)
    ));
    format!(
        "    func ffn{rows}<ios18>({}) {{\n{}    }} -> (y);\n",
        f.params.join(", "),
        f.body
    )
}

#[must_use]
fn ffn_program_text() -> String {
    let mut text = String::from("program(1.3)\n{\n");
    for rows in ANE_FUNCTION_ROWS {
        text.push_str(&ffn_mil_function(rows));
    }
    text.push_str("}\n");
    text
}
fn function_for(rows: u32) -> Option<usize> {
    ANE_FUNCTION_ROWS
        .iter()
        .position(|&capacity| capacity >= rows)
}

struct WeightSet {
    wg: Surface,
    wu: Surface,
    wd: Surface,
}

impl WeightSet {
    fn new(ctx: &MetalContext) -> crate::Result<Self> {
        Ok(Self {
            wg: Surface::new(ctx, GATE_LAYOUT)?,
            wu: Surface::new(ctx, GATE_LAYOUT)?,
            wd: Surface::new(ctx, DOWN_LAYOUT)?,
        })
    }

    fn input<'a>(&'a self, name: &str, x0: &'a Surface) -> Option<&'a Surface> {
        Some(match name {
            "x0" => x0,
            "wg" => &self.wg,
            "wu" => &self.wu,
            "wd" => &self.wd,
            _ => return None,
        })
    }
}

pub struct AneFfnOffload {
    handoff: Handoff,
    kernels: AneKernels,
    x0: Surface,
    y: Surface,
    sets: Vec<WeightSet>,
    /// `[set][func_idx]`
    bindings: Vec<[Arc<Binding>; 2]>,
    pub status: MetalBuffer,
    /// Per-layer FFN time `(gpu, ane)` in ms measured when the offload was enabled.
    pub layer_ms: (f64, f64),
    /// `gate/up/down` handles resolved once per layer, so `stage_layer` does no tensor-name
    /// lookups on the prefill path.
    ffn_handles: Vec<Option<(MatrixHandle, MatrixHandle, MatrixHandle)>>,
}

impl AneFfnOffload {
    pub fn new(
        ctx: &MetalContext,
        shaders: &ShaderLibrary,
        program: &Program,
    ) -> crate::Result<Self> {
        let handoff = Handoff::new(ctx, JOB_BOUND)?;
        let kernels = AneKernels::new(shaders)?;
        let x0 = Surface::new(ctx, X_LAYOUT)?;
        let y = Surface::new(ctx, Y_LAYOUT)?;
        #[cfg(target_os = "ios")]
        let num_sets = 1_usize;
        #[cfg(not(target_os = "ios"))]
        let num_sets = 2_usize;
        let mut sets = Vec::with_capacity(num_sets);
        for _ in 0..num_sets {
            sets.push(WeightSet::new(ctx)?);
        }

        let bind_fn = |set_idx: usize, func_idx: usize| -> crate::Result<Arc<Binding>> {
            let rows = ANE_FUNCTION_ROWS[func_idx];
            let fname = format!("ffn{rows}");
            let proc_idx = program
                .procedure(&fname)
                .ok_or_else(|| crate::Error::InvalidFormat(format!("missing ANE proc {fname}")))?;
            let names = program.inputs(proc_idx);
            let mut inputs = Vec::with_capacity(names.len());
            for n in names {
                let s = sets[set_idx]
                    .input(n, &x0)
                    .ok_or_else(|| crate::Error::InvalidFormat(format!("unknown ANE input {n}")))?;
                inputs.push(s);
            }
            Ok(Arc::new(program.bind(proc_idx, &inputs, &y)?))
        };

        let mut bindings = Vec::with_capacity(num_sets);
        for s in 0..num_sets {
            bindings.push([bind_fn(s, 0)?, bind_fn(s, 1)?]);
        }
        let status = MetalBuffer::empty(ctx.device(), 16)?;
        status.clear();
        Ok(Self {
            handoff,
            kernels,
            x0,
            y,
            sets,
            bindings,
            status,
            layer_ms: (0.0, 0.0),
            ffn_handles: Vec::new(),
        })
    }

    /// Resolve every language layer's `gate_proj`/`up_proj`/`down_proj` handles once, so later
    /// `stage_layer` calls do no tensor-name lookups. Accepts `INT4_G64`, `INT3_G64`, and `INT8`
    /// unrotated matrices.
    pub fn resolve_ffn_handles(&mut self, artifact: &MappedArtifact) -> crate::Result<bool> {
        let supported = |(mat, rot): (AnyMatrix<'_>, bool)| {
            !rot && matches!(
                mat,
                AnyMatrix::Int4(_) | AnyMatrix::Int3(_) | AnyMatrix::Int8(_)
            )
        };
        self.ffn_handles = (0..LAYERS)
            .map(|layer| {
                let m = |name: &str| {
                    let prefix = format!("model.language_model.layers.{layer}.mlp");
                    artifact.matrix(&format!("{prefix}.{name}"))
                };
                if !supported(m("gate_proj.weight")?)
                    || !supported(m("up_proj.weight")?)
                    || !supported(m("down_proj.weight")?)
                {
                    return Ok(None);
                }
                let h = |name: &str| {
                    artifact
                        .matrix_handle(&format!("model.language_model.layers.{layer}.mlp.{name}"))
                };
                Ok(Some((
                    h("gate_proj.weight")?,
                    h("up_proj.weight")?,
                    h("down_proj.weight")?,
                )))
            })
            .collect::<crate::Result<Vec<_>>>()?;
        Ok(self.ffn_handles.iter().all(Option::is_some))
    }

    /// Stage `layer`'s `gate_proj`, `up_proj`, and `down_proj` into weight set `set_idx`.
    pub fn stage_layer(
        &self,
        batch: &mut CommandBatch,
        artifact: &MappedArtifact,
        layer: usize,
        set_idx: usize,
    ) -> crate::Result<bool> {
        let Some((gate_h, up_h, down_h)) = self.ffn_handles.get(layer).copied().flatten() else {
            return Ok(false);
        };
        let set = &self.sets[set_idx % self.sets.len()];
        let stage_one =
            |h: MatrixHandle, dst: &Surface, batch: &mut CommandBatch| -> crate::Result<bool> {
                match artifact.matrix_at(h) {
                    (AnyMatrix::Int4(m), false) => {
                        self.kernels.stage_int4_half(batch, m, dst)?;
                        Ok(true)
                    }
                    (AnyMatrix::Int3(m), false) => {
                        self.kernels.stage_int3_half(batch, m, dst)?;
                        Ok(true)
                    }
                    (AnyMatrix::Int8(m), false) => {
                        self.kernels.stage_int8_half(batch, m, dst)?;
                        Ok(true)
                    }
                    _ => Ok(false),
                }
            };
        Ok(stage_one(gate_h, &set.wg, batch)?
            && stage_one(up_h, &set.wu, batch)?
            && stage_one(down_h, &set.wd, batch)?)
    }

    /// Encode one layer's FFN on the ANE for `tokens` rows (`normed` -> `branch`), while
    /// simultaneously staging `next_layer` into the alternate weight set on the GPU!
    pub fn encode_layer_ffn(
        &self,
        batch: &mut CommandBatch,
        artifact: &MappedArtifact,
        layer: usize,
        next_layer: Option<usize>,
        normed: &MetalBuffer,
        branch: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<bool> {
        let Some(func_idx) = function_for(tokens) else {
            return Ok(false);
        };
        let func_rows = ANE_FUNCTION_ROWS[func_idx];
        let set_idx = layer % self.sets.len();
        self.kernels
            .pack_half(batch, normed, WIDTH as u32, tokens, func_rows, &self.x0)?;
        let ready = self.handoff.next_ready();
        let done = self.handoff.next_done();
        self.handoff
            .queue(&self.bindings[set_idx][func_idx], ready, done);
        batch.signal_event(self.handoff.ready_event(), ready)?;

        // When double-buffered (macOS), overlap staging `next_layer` into the alternate weight set!
        if self.sets.len() > 1
            && let Some(next_l) = next_layer
            && !self.stage_layer(batch, artifact, next_l, (layer + 1) % self.sets.len())?
        {
            return Err(crate::Error::InvalidFormat(format!(
                "failed to stage layer {next_l} weights into the ANE alternate set"
            )));
        }

        batch.wait_event(self.handoff.done_event(), done)?;
        if self.sets.len() == 1
            && let Some(next_l) = next_layer
            && !self.stage_layer(batch, artifact, next_l, 0)?
        {
            return Err(crate::Error::InvalidFormat(format!(
                "failed to stage layer {next_l} weights into the ANE weight set"
            )));
        }
        self.kernels.join(
            batch,
            &self.y,
            branch,
            &self.status,
            WIDTH as u32,
            tokens,
            (1.0 / DOWN_INPUT_SCALE) as f32,
        )?;
        Ok(true)
    }

    #[must_use]
    pub fn finish_and_check(&self) -> bool {
        finish_and_check(&self.handoff, &self.status)
    }

    pub fn reset_status(&self) {
        self.status.clear();
    }
}
pub enum AneState {
    Off(String),
    Pending(mpsc::Receiver<crate::Result<Program>>),
    Ready(Box<AneFfnOffload>),
    Busy,
}

impl AneState {
    /// Compile the FFN program in the background on any chip; the first offloaded layer is
    /// checked against the GPU and the engine falls back to the GPU if they disagree.
    #[must_use]
    pub fn start() -> Self {
        if let Some(reason) = ane::unavailable() {
            return Self::Off(reason);
        }
        match spawn_compile("nano-ane-compile", ffn_program_text(), CACHE_TAG) {
            Ok(receiver) => Self::Pending(receiver),
            Err(e) => Self::Off(format!("compile thread: {e}")),
        }
    }

    #[must_use]
    pub fn status_json(&self) -> serde_json::Value {
        match self {
            Self::Off(reason) => serde_json::json!({"enabled": false, "reason": reason}),
            Self::Ready(offload) => serde_json::json!({
                "enabled": true,
                "min_rows": ANE_MIN_ROWS,
                "max_rows": ANE_MAX_ROWS,
                "ffn_layer_ms": { "gpu": offload.layer_ms.0, "ane": offload.layer_ms.1 },
            }),
            Self::Pending(_) | Self::Busy => serde_json::json!({
                "enabled": true,
                "min_rows": ANE_MIN_ROWS,
                "max_rows": ANE_MAX_ROWS,
            }),
        }
    }
}
