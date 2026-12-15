//! Vision tower MLP ANE offload (24-layer `ViT` `fc1` [4096, 1024] + `fc2` [1024, 4096]).

use std::sync::{Arc, mpsc};

use nano_metal::ane::{self, AneKernels, Binding, Handoff, Program, Surface, SurfaceLayout};
use nano_metal::batch::CommandBatch;
use nano_metal::buffer::MetalBuffer;
use nano_metal::context::MetalContext;
use nano_metal::projection::AnyMatrix;
use nano_metal::shaders::ShaderLibrary;

use super::{JOB_BOUND, MilFunction, finish_and_check, fp16, spawn_compile};
use crate::artifact::MappedArtifact;

const VIS_ANE_ROWS: [u32; 2] = [256, 1024];
const VIS_CACHE_TAG: &str = "nano-ai-yowie-2b-vision";
const VIS_WIDTH: u32 = 1024;
const VIS_FFN: u32 = 4096;
const VIS_MAX_ROWS: u32 = 1024;

const VX_LAYOUT: SurfaceLayout = SurfaceLayout::new(VIS_WIDTH, VIS_MAX_ROWS, false);
const VTX_LAYOUT: SurfaceLayout = SurfaceLayout::new(1, VIS_MAX_ROWS, true);
const VFC1_W_LAYOUT: SurfaceLayout = SurfaceLayout::new(VIS_FFN, VIS_WIDTH, false);
const VFC1_S_LAYOUT: SurfaceLayout = SurfaceLayout::new(VIS_FFN, 1, true);
const VFC2_W_LAYOUT: SurfaceLayout = SurfaceLayout::new(VIS_WIDTH, VIS_FFN, false);
const VFC2_S_LAYOUT: SurfaceLayout = SurfaceLayout::new(VIS_WIDTH, 1, true);
const VY_LAYOUT: SurfaceLayout = SurfaceLayout::new(VIS_WIDTH + 1, VIS_MAX_ROWS, true);

fn vmlp_mil_function(rows: u32) -> String {
    let (width, ffn) = (VIS_WIDTH, VIS_FFN);
    let mut f = MilFunction {
        rows,
        params: Vec::new(),
        body: String::new(),
    };
    f.input("x0", VX_LAYOUT, width, rows);
    f.input("tx", VTX_LAYOUT, 1, rows);
    f.input("w1", VFC1_W_LAYOUT, ffn, width);
    f.input("s1", VFC1_S_LAYOUT, ffn, 1);
    f.input("b1", VFC1_S_LAYOUT, ffn, 1);
    f.input("w2", VFC2_W_LAYOUT, width, ffn);
    f.input("s2", VFC2_S_LAYOUT, width, 1);

    f.dequantize("x0", width, rows);
    f.dequantize("w1", ffn, width);
    f.matmul("m1", "w1_d", "x0_d", ffn);
    f.half("m1s", ffn, rows, "mul(x = m1, y = s1_t)");
    f.half("m1t", ffn, rows, "mul(x = m1s, y = tx_t)");
    f.half("z", ffn, rows, "add(x = m1t, y = b1_t)");

    f.half("z2", ffn, rows, "mul(x = z, y = z)");
    f.half("z3", ffn, rows, "mul(x = z2, y = z)");
    f.half(
        "zc",
        ffn,
        rows,
        &format!("mul(x = z3, y = {})", fp16(0.044_715)),
    );
    f.half("zi", ffn, rows, "add(x = z, y = zc)");
    f.half(
        "arg",
        ffn,
        rows,
        &format!("mul(x = zi, y = {})", fp16(0.797_884_560_802_865_4)),
    );
    f.half("th", ffn, rows, "tanh(x = arg)");
    f.half("tp", ffn, rows, &format!("add(x = th, y = {})", fp16(1.0)));
    f.half("zh", ffn, rows, &format!("mul(x = z, y = {})", fp16(0.5)));
    f.half("h", ffn, rows, "mul(x = zh, y = tp)");

    f.half("ha", ffn, rows, "abs(x = h)");
    f.half(
        "pk",
        1,
        rows,
        "reduce_max(x = ha, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))",
    );
    f.half(
        "fl",
        1,
        rows,
        &format!("maximum(x = pk, y = {})", fp16(f64::powi(2.0, -9))),
    );
    f.half(
        "iv",
        1,
        rows,
        &format!("real_div(x = {}, y = fl)", fp16(127.0)),
    );
    f.half("hs", ffn, rows, "mul(x = h, y = iv)");
    let q_ty = MilFunction::tensor("int8", ffn, rows);
    f.line(&format!(
        "{q_ty} hq = quantize(input = hs, scale = fp16(1), output_dtype = string(\"int8\"))"
    ));
    f.half(
        "hd",
        ffn,
        rows,
        &format!("dequantize(input = hq, scale = {})", fp16(1.0 / 128.0)),
    );
    f.half(
        "hsc",
        1,
        rows,
        &format!("mul(x = fl, y = {})", fp16(128.0 / 127.0)),
    );

    f.dequantize("w2", width, ffn);
    f.matmul("m2", "w2_d", "hd", width);
    f.half("ds", width, rows, "mul(x = m2, y = s2_t)");
    f.half(
        "yt",
        width + 1,
        rows,
        "concat(axis = int32(2), interleave = bool(false), values = (ds, hsc))",
    );

    let stride = VY_LAYOUT.stride / VY_LAYOUT.element_bytes();
    let plane = stride * VY_LAYOUT.rows as usize;
    f.line(&format!(
        "{} y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([{plane}, {plane}, {stride}, 1]))",
        VY_LAYOUT.buffer_type(width + 1, rows)
    ));
    format!(
        "    func vmlp_{rows}<ios18>({}) {{\n{}    }} -> (y);\n",
        f.params.join(", "),
        f.body
    )
}

#[must_use]
fn vision_program_text() -> String {
    let mut text = String::from("program(1.3)\n{\n");
    for rows in VIS_ANE_ROWS {
        text.push_str(&vmlp_mil_function(rows));
    }
    text.push_str("}\n");
    text
}

struct VisWeightSet {
    w1: Surface,
    s1: Surface,
    b1: Surface,
    w2: Surface,
    s2: Surface,
}

impl VisWeightSet {
    fn new(ctx: &MetalContext) -> crate::Result<Self> {
        Ok(Self {
            w1: Surface::new(ctx, VFC1_W_LAYOUT)?,
            s1: Surface::new(ctx, VFC1_S_LAYOUT)?,
            b1: Surface::new(ctx, VFC1_S_LAYOUT)?,
            w2: Surface::new(ctx, VFC2_W_LAYOUT)?,
            s2: Surface::new(ctx, VFC2_S_LAYOUT)?,
        })
    }

    fn input<'a>(&'a self, name: &str, x0: &'a Surface, tx: &'a Surface) -> Option<&'a Surface> {
        Some(match name {
            "x0" => x0,
            "tx" => tx,
            "w1" => &self.w1,
            "s1" => &self.s1,
            "b1" => &self.b1,
            "w2" => &self.w2,
            "s2" => &self.s2,
            _ => return None,
        })
    }
}

pub struct VisionAneOffload {
    handoff: Handoff,
    kernels: AneKernels,
    x0: Surface,
    tx: Surface,
    y: Surface,
    sets: [VisWeightSet; 2],
    /// `[set][func_idx]` for `vmlp_{256, 1024}`
    bindings: [[Arc<Binding>; 2]; 2],
    pub status: MetalBuffer,
}

impl VisionAneOffload {
    pub fn new(
        ctx: &MetalContext,
        shaders: &ShaderLibrary,
        program: &Program,
    ) -> crate::Result<Self> {
        let handoff = Handoff::new(ctx, JOB_BOUND)?;
        let kernels = AneKernels::new(shaders)?;
        let x0 = Surface::new(ctx, VX_LAYOUT)?;
        let tx = Surface::new(ctx, VTX_LAYOUT)?;
        let y = Surface::new(ctx, VY_LAYOUT)?;
        let sets = [VisWeightSet::new(ctx)?, VisWeightSet::new(ctx)?];

        let bind_vmlp = |fname: &str, set: &VisWeightSet| -> crate::Result<Arc<Binding>> {
            let proc_idx = program
                .procedure(fname)
                .ok_or_else(|| crate::Error::InvalidFormat(format!("missing ANE proc {fname}")))?;
            let names = program.inputs(proc_idx);
            let mut inputs = Vec::with_capacity(names.len());
            for n in names {
                let s = set
                    .input(n, &x0, &tx)
                    .ok_or_else(|| crate::Error::InvalidFormat(format!("unknown ANE input {n}")))?;
                inputs.push(s);
            }
            Ok(Arc::new(program.bind(proc_idx, &inputs, &y)?))
        };

        let bindings = [
            [
                bind_vmlp("vmlp_256", &sets[0])?,
                bind_vmlp("vmlp_1024", &sets[0])?,
            ],
            [
                bind_vmlp("vmlp_256", &sets[1])?,
                bind_vmlp("vmlp_1024", &sets[1])?,
            ],
        ];
        let status = MetalBuffer::empty(ctx.device(), 16)?;
        status.clear();
        Ok(Self {
            handoff,
            kernels,
            x0,
            tx,
            y,
            sets,
            bindings,
            status,
        })
    }

    pub fn stage_layer(
        &self,
        batch: &mut CommandBatch,
        artifact: &MappedArtifact,
        layer: usize,
        set_idx: usize,
    ) -> crate::Result<bool> {
        let p = format!("model.visual.blocks.{layer}.mlp");
        let fc1_name = format!("{p}.linear_fc1.weight");
        let fc2_name = format!("{p}.linear_fc2.weight");
        let (b1_buf, b1_off, _) = artifact.f32_slice(&format!("{p}.linear_fc1.bias"))?;
        let set = &self.sets[set_idx & 1];
        let desc1 = artifact.descriptor(&fc1_name)?;
        let desc2 = artifact.descriptor(&fc2_name)?;
        let stage_mat = |name: &str,
                         desc: &crate::artifact::TensorDescriptor,
                         rows: u32,
                         cols: u32,
                         w_dst: &Surface,
                         s_dst: &Surface,
                         batch: &mut CommandBatch|
         -> crate::Result<bool> {
            if desc.dtype == crate::artifact::TensorDtype::F32 {
                self.kernels.stage_f32(
                    batch,
                    (&artifact.payload_buffer, desc.offset),
                    rows,
                    cols,
                    w_dst,
                    s_dst,
                )?;
                return Ok(true);
            }
            match artifact.matrix(name)? {
                (AnyMatrix::Int3(m), false) => {
                    self.kernels.stage_int3(batch, m, w_dst, s_dst)?;
                    Ok(true)
                }
                (AnyMatrix::Int4(m), false) => {
                    self.kernels.stage_int4(batch, m, w_dst, s_dst)?;
                    Ok(true)
                }
                _ => Ok(false),
            }
        };
        batch.independent(|batch| {
            let ok1 = stage_mat(
                &fc1_name, desc1, VIS_FFN, VIS_WIDTH, &set.w1, &set.s1, batch,
            )?;
            if !ok1 {
                return Ok(false);
            }
            self.kernels
                .stage_bias(batch, (b1_buf, b1_off), VIS_FFN, &set.b1)?;
            stage_mat(
                &fc2_name, desc2, VIS_WIDTH, VIS_FFN, &set.w2, &set.s2, batch,
            )
        })
    }

    /// Execute Yowie-2B `ViT` layer `layer`'s `linear_fc1` (with `gelu_tanh`) and `linear_fc2`
    /// (accumulated into `hidden`) on the ANE while overlapping next-layer weight staging on the
    /// Metal GPU. Automatically tiles images with `tokens > 1024` into `1024`-row chunks.
    pub fn encode_layer_mlp(
        &self,
        batch: &mut CommandBatch,
        artifact: &MappedArtifact,
        layer: usize,
        next_layer: Option<usize>,
        normed: &MetalBuffer,
        hidden: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<bool> {
        if tokens == 0 {
            return Ok(false);
        }
        let set_idx = layer & 1;
        let p = format!("model.visual.blocks.{layer}.mlp");
        let (b2_buf, b2_off, _) = artifact.f32_slice(&format!("{p}.linear_fc2.bias"))?;

        let mut offset_rows = 0_u32;
        while offset_rows < tokens {
            let chunk = (tokens - offset_rows).min(VIS_MAX_ROWS);
            let func_idx = VIS_ANE_ROWS
                .iter()
                .position(|&r| r >= chunk)
                .unwrap_or(VIS_ANE_ROWS.len() - 1);
            let func_rows = VIS_ANE_ROWS[func_idx];
            let byte_off = offset_rows as usize * VIS_WIDTH as usize * std::mem::size_of::<f32>();
            let is_last_chunk = offset_rows + chunk >= tokens;

            self.kernels.pack_at(
                batch,
                (normed, byte_off),
                VIS_WIDTH,
                chunk,
                func_rows,
                &self.tx,
                &self.x0,
            )?;
            let ready = self.handoff.next_ready();
            let done = self.handoff.next_done();
            self.handoff
                .queue(&self.bindings[set_idx][func_idx], ready, done);
            batch.signal_event(self.handoff.ready_event(), ready)?;

            // Overlap next-layer weight staging into the alternate weight set while ANE runs the final chunk
            if is_last_chunk
                && let Some(nl) = next_layer
                && !self.stage_layer(batch, artifact, nl, (layer + 1) & 1)?
            {
                return Err(crate::Error::InvalidFormat(format!(
                    "failed to stage ViT layer {nl} weights into the ANE alternate set"
                )));
            }

            batch.wait_event(self.handoff.done_event(), done)?;
            self.kernels.join_linear_at(
                batch,
                &self.y,
                &self.tx,
                (b2_buf, b2_off),
                (hidden, byte_off),
                &self.status,
                VIS_WIDTH,
                chunk,
                4,
            )?;
            offset_rows += chunk;
        }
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
pub enum VisionAneState {
    Off(String),
    Pending(mpsc::Receiver<crate::Result<Program>>),
    Ready(Box<VisionAneOffload>),
}

impl VisionAneState {
    /// Compile the vision MLP program in the background on any chip; failures fall back to the GPU.
    /// (iPhone SE 3: ~3.2 s per image with the ANE against ~5.3 s on the GPU alone.)
    #[must_use]
    pub fn start() -> Self {
        if let Some(reason) = ane::unavailable() {
            return Self::Off(reason);
        }
        match spawn_compile("nano-vis-ane-compile", vision_program_text(), VIS_CACHE_TAG) {
            Ok(receiver) => Self::Pending(receiver),
            Err(e) => Self::Off(format!("compile thread: {e}")),
        }
    }
}
