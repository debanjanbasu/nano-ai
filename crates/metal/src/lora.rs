//! Runtime unmerged BF16 `LoRA` adapter kernels (`y += scale * B @ (A @ x)`).

use objc2_metal::MTLSize;

use crate::batch::CommandBatch;
use crate::buffer::MetalBuffer;
use crate::shaders::{Pipeline, ShaderLibrary};

pub const LORA_MAX_RANK: u32 = 128;

/// One unmerged BF16 `LoRA` delta (`A: [rank, in_dim]`, `B_T: [rank, out_dim]`).
#[derive(Clone, Copy)]
pub struct LoraMatrix<'a> {
    pub a: &'a MetalBuffer,
    pub a_offset: usize,
    pub b_t: &'a MetalBuffer,
    pub b_t_offset: usize,
    pub in_dim: u32,
    pub out_dim: u32,
    pub rank: u32,
    pub scale: f32,
}

pub struct LoraKernels {
    down: Pipeline,
    up_add: Pipeline,
}

impl LoraKernels {
    /// Compile the BF16 `LoRA` projection pipelines.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::PipelineCreation`] if either shader function fails to compile.
    pub fn new(shaders: &ShaderLibrary) -> crate::Result<Self> {
        Ok(Self {
            down: shaders.pipeline("lora_down_bf16")?,
            up_add: shaders.pipeline("lora_up_add_bf16")?,
        })
    }

    /// Accumulate `output += lora.scale * B @ (A @ input)` for `tokens` rows.
    ///
    /// `mid` must have space for at least `tokens * lora.rank * 4` bytes.
    pub fn apply(
        &self,
        batch: &mut CommandBatch,
        lora: LoraMatrix<'_>,
        input: &MetalBuffer,
        mid: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        if tokens == 0 || lora.rank == 0 {
            return;
        }
        debug_assert!(lora.rank <= LORA_MAX_RANK);
        {
            let enc = batch.encoder();
            enc.set_pipeline(&self.down);
            enc.bind(lora.a, lora.a_offset, 0);
            enc.bind(input, 0, 1);
            enc.bind(mid, 0, 2);
            enc.set_val(&lora.in_dim, 3);
            enc.set_val(&lora.rank, 4);
            enc.dispatch_threadgroups(
                MTLSize {
                    width: lora.rank as usize,
                    height: tokens as usize,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
        }
        batch.record_dispatch();
        {
            let enc = batch.encoder();
            enc.set_pipeline(&self.up_add);
            enc.bind(lora.b_t, lora.b_t_offset, 0);
            enc.bind(mid, 0, 1);
            enc.bind(output, 0, 2);
            enc.set_val(&lora.out_dim, 3);
            enc.set_val(&lora.rank, 4);
            enc.set_val(&lora.scale, 5);
            enc.dispatch_threadgroups(
                MTLSize {
                    width: (lora.out_dim as usize).div_ceil(64),
                    height: tokens as usize,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
        }
        batch.record_dispatch();
    }
}
