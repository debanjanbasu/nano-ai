//! `ProjectionKernels` core: pipeline set, MPP dequant path, format dispatchers.

use std::sync::OnceLock;

use objc2_metal::{MTLResource as _, MTLSize};

use crate::Error;

use crate::batch::{CommandBatch, ComputeEncoder, bind, set_val};

use crate::buffer::MetalBuffer;

use crate::ops::{MODEL_FFN, MODEL_WIDTH};

use crate::shaders::{Pipeline, ShaderLibrary};

use super::types::{AnyMatrix, INT4_GROUP, Int3Matrix, Int4Matrix};

pub struct ProjectionKernels {
    pub(super) int8_vec1: Pipeline,
    pub(super) int8_vec2: Pipeline,
    pub(super) int8_vec3: Pipeline,
    pub(super) int8_vec4: Pipeline,
    pub(super) int8_wide: Pipeline,
    pub(super) int8_swiglu: Pipeline,
    pub(super) int4_mv: [Pipeline; 4],
    pub(super) int4_mv3: [Pipeline; 4],
    pub(super) int4_mv_gdn: [Pipeline; 4],
    pub(super) int4_mv_swiglu: [Pipeline; 4],
    pub(super) int4_wide1: Pipeline,
    pub(super) int4_wide2: Pipeline,
    pub(super) int4_wide4: Pipeline,
    pub(super) int4_wide_swiglu: Pipeline,
    pub(super) int4_wide_concat3: Pipeline,
    pub(super) int4_wide2_concat2: Pipeline,
    pub(super) int3_mv: [Pipeline; 4],
    pub(super) int3_mv_swiglu: [Pipeline; 4],
    pub(super) int3_wide1: Pipeline,
    pub(super) int3_wide_swiglu: Pipeline,
    /// Threads per `int4_matmul_wide*` threadgroup: 32 per SIMD group sharing a tile's columns.
    pub(super) wide_threads: usize,
    /// 8-row tiles per wide threadgroup for vocabulary-sized (`lm_head`) matrices.
    pub(super) vocab_tiles: usize,
    pub(super) ptq1_matvec: Pipeline,
    pub(super) ptq1_swiglu: Pipeline,
    pub(super) ptq1_vec2: Pipeline,
    pub(super) ptq1_vec3: Pipeline,
    pub(super) ptq1_vec4: Pipeline,
    pub(super) ptq1_wide1: Pipeline,
    pub(super) ptq1_wide2: Pipeline,
    pub(super) fwht512_fwd: Pipeline,
    pub(super) fwht512_inv: Pipeline,
    pub(super) bf16_mv: Pipeline,
    pub(super) bf16_pair: Pipeline,
    pub(super) embed_bf16: Pipeline,
    pub(super) embed_int8: Pipeline,
    pub(super) embed_ptq1: Pipeline,
    pub(super) embed_ptq1_fwht512: Pipeline,
    pub(super) embed_int4: Pipeline,
    pub(super) embed_int3: Pipeline,
    pub(super) embed_int3_fwht512: Pipeline,
    pub(super) mpp_dequant: Pipeline,
    pub(super) mpp_int3_dequant: Pipeline,
    pub(super) mpp_int8_dequant: Pipeline,
    pub(super) mpp_matmul: Pipeline,
    pub(super) mpp_swiglu: Pipeline,
    /// Half weights for the MPP path, allocated on the first GEMM that takes it (decode never does).
    pub(super) mpp_scratch: OnceLock<MetalBuffer>,
}

/// Threads per small-batch (`tokens <= 2`) threadgroup: 2 SIMD groups.
pub(super) const MV_THREADS: usize = 64;
/// Rows per small-batch threadgroup: 4 rows per SIMD group.
pub(super) const MV_TG_ROWS: u32 = 8;
/// Rows from which INT4 GEMMs dequantize to half and run MPP `matmul2d` (`shaders/mpp.metal`):
/// at 256 rows every LM shape ran 0.70-0.91x the wide int4 kernels' time on M4 Pro; at 128, k/v, o
/// and gate+up were slower.
pub(super) const MPP_MIN_TOKENS: u32 = 256;
/// Output tile edge of the MPP kernels (`MPP_TILE` in `mpp.metal`), 4 SIMD groups each.
const MPP_TILE: usize = 64;
/// Half elements in the dequant scratch: on macOS holds fused LM gate + up (`48 MiB`),
/// on 4 GB iOS holds one matrix (`24 MiB`, keeping RAM well below jetsam).
#[cfg(target_os = "ios")]
const MPP_SCRATCH_HALFS: usize = MODEL_FFN as usize * MODEL_WIDTH as usize;
#[cfg(not(target_os = "ios"))]
const MPP_SCRATCH_HALFS: usize = 2 * MODEL_FFN as usize * MODEL_WIDTH as usize;

pub(super) fn dispatch_1d(encoder: &ComputeEncoder, groups: usize, threads: usize) {
    encoder.dispatch_threadgroups(
        MTLSize {
            width: groups,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
    );
}

/// `output[t, r] = input[t] . scratch[r]` (`mpp_matmul`) or its `SwiGLU` over gate rows `r` and up
/// rows `rows + r` (`mpp_matmul_swiglu`), for `[tokens, rows, columns]`.
pub(super) fn mpp_dispatch(
    batch: &mut CommandBatch,
    pipeline: &Pipeline,
    scratch: &MetalBuffer,
    input: (&MetalBuffer, usize),
    output: (&MetalBuffer, usize),
    [tokens, rows, columns]: [u32; 3],
) {
    let enc = batch.encoder();
    enc.set_pipeline(pipeline);
    bind(enc, input.0, input.1, 0);
    bind(enc, scratch, 0, 1);
    bind(enc, output.0, output.1, 2);
    set_val(enc, &[tokens, rows, columns, 0], 3);
    enc.dispatch_threadgroups(
        MTLSize {
            width: (rows as usize).div_ceil(MPP_TILE),
            height: (tokens as usize).div_ceil(MPP_TILE),
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    batch.record_dispatch();
}

impl ProjectionKernels {
    pub fn new(shaders: &ShaderLibrary) -> crate::Result<Self> {
        let make = |name: &str| shaders.pipeline(name);
        // A-series (phone) GPUs have 4-6 cores. On an A15, 2 SIMD groups per wide threadgroup ran
        // verify blocks 1.3x faster than 8, whose cross-SIMD reduction dominated, and 4 tiles cut
        // `lm_head` 10% more. Other GPUs keep 8 and 2 (and their exact sums).
        let (wide, wide_split, vocab_tiles) = if shaders.device_name().starts_with("Apple A") {
            ("_s2", 2, 4)
        } else {
            ("", 8, 2)
        };
        let quad = |name: &str| -> crate::Result<[Pipeline; 4]> {
            Ok([
                make(&format!("{name}_1"))?,
                make(&format!("{name}_2"))?,
                make(&format!("{name}_3"))?,
                make(&format!("{name}_4"))?,
            ])
        };
        Ok(Self {
            int8_vec1: make("int8_matvec")?,
            int8_vec2: make("int8_matmul_2")?,
            int8_vec3: make("int8_matmul_3")?,
            int8_vec4: make("int8_matmul_4")?,
            int8_wide: make("int8_matmul_wide")?,
            int8_swiglu: make("int8_matvec_swiglu")?,
            int4_mv: quad("int4_mv")?,
            int4_mv3: quad("int4_mv3")?,
            int4_mv_gdn: quad("int4_mv_gdn")?,
            int4_mv_swiglu: quad("int4_mv_swiglu")?,
            int4_wide1: make(&format!("int4_matmul_wide{wide}"))?,
            int4_wide2: make(&format!("int4_matmul_wide_2{wide}"))?,
            int4_wide4: make(&format!("int4_matmul_wide_4{wide}"))?,
            int4_wide_swiglu: make(&format!("int4_matmul_wide_swiglu{wide}"))?,
            int4_wide_concat3: make(&format!("int4_matmul_wide_concat3{wide}"))?,
            int4_wide2_concat2: make(&format!("int4_matmul_wide_2_concat2{wide}"))?,
            int3_mv: quad("int3_mv")?,
            int3_mv_swiglu: quad("int3_mv_swiglu")?,
            int3_wide1: make(&format!("int3_wide_s{wide_split}"))?,
            int3_wide_swiglu: make(&format!("int3_wide_swiglu_s{wide_split}"))?,
            wide_threads: 32 * wide_split,
            vocab_tiles,
            ptq1_matvec: make("ptq1_matvec")?,
            ptq1_swiglu: make("ptq1_matvec_swiglu")?,
            ptq1_vec2: make("ptq1_matmul_2")?,
            ptq1_vec3: make("ptq1_matmul_3")?,
            ptq1_vec4: make("ptq1_matmul_4")?,
            ptq1_wide1: make("ptq1_matmul_wide")?,
            ptq1_wide2: make("ptq1_matmul_wide_2")?,
            fwht512_fwd: make("fwht512_forward")?,
            fwht512_inv: make("fwht512_inverse")?,
            bf16_mv: make("bf16_mv")?,
            bf16_pair: make("bf16_mv_pair")?,
            embed_bf16: make("embed_gather_bf16")?,
            embed_int8: make("embed_gather_int8")?,
            embed_ptq1: make("embed_gather_ptq1")?,
            embed_ptq1_fwht512: make("embed_gather_ptq1_fwht512")?,
            embed_int4: make("embed_gather_int4")?,
            embed_int3: make("embed_gather_int3")?,
            embed_int3_fwht512: make("embed_gather_int3_fwht512")?,
            mpp_dequant: make("mpp_int4_dequant")?,
            mpp_int3_dequant: make("mpp_int3_dequant")?,
            mpp_int8_dequant: make("mpp_int8_dequant")?,
            mpp_matmul: make("mpp_matmul")?,
            mpp_swiglu: make("mpp_matmul_swiglu")?,
            mpp_scratch: OnceLock::new(),
        })
    }

    pub(super) fn mpp_scratch_min(
        &self,
        batch: &CommandBatch,
        input: &MetalBuffer,
        columns: u32,
        halfs: usize,
        tokens: u32,
        min_tokens: u32,
    ) -> Option<&MetalBuffer> {
        // One scratch serves every MPP GEMM: dequant -> matmul -> next dequant must not overlap.
        if tokens < min_tokens
            || !columns.is_multiple_of(INT4_GROUP)
            || halfs > MPP_SCRATCH_HALFS
            || batch.overlapping()
        {
            return None;
        }
        if let Some(scratch) = self.mpp_scratch.get() {
            return Some(scratch);
        }
        // Without the allocation the int4/int8 kernels compute the same product.
        let scratch = MetalBuffer::empty(&input.raw().device(), MPP_SCRATCH_HALFS * 2).ok()?;
        Some(self.mpp_scratch.get_or_init(|| scratch))
    }

    /// The dequant scratch when `tokens` rows against `columns`-wide INT4 weights of up to `halfs`
    /// elements per scratch fill take the MPP path; `None` keeps the int4 kernels.
    pub(super) fn mpp_scratch(
        &self,
        batch: &CommandBatch,
        input: &MetalBuffer,
        columns: u32,
        halfs: usize,
        tokens: u32,
    ) -> Option<&MetalBuffer> {
        self.mpp_scratch_min(batch, input, columns, halfs, tokens, MPP_MIN_TOKENS)
    }

    /// Dequantize `matrix` to half rows at byte `offset` of `scratch`.
    pub(super) fn mpp_dequant(
        &self,
        batch: &mut CommandBatch,
        matrix: Int4Matrix<'_>,
        scratch: &MetalBuffer,
        offset: usize,
    ) {
        let total = matrix.rows * (matrix.columns / 8);
        let enc = batch.encoder();
        enc.set_pipeline(&self.mpp_dequant);
        bind(enc, matrix.codes, matrix.codes_offset, 0);
        bind(enc, matrix.groups, matrix.groups_offset, 1);
        bind(enc, scratch, offset, 2);
        set_val(enc, &matrix.columns, 3);
        set_val(enc, &total, 4);
        dispatch_1d(enc, total.div_ceil(256) as usize, 256);
        batch.record_dispatch();
    }

    /// `output = input x matrix^T` for `tokens` rows through the MPP path.
    pub(super) fn mpp_int4(
        &self,
        batch: &mut CommandBatch,
        matrix: Int4Matrix<'_>,
        scratch: &MetalBuffer,
        input: (&MetalBuffer, usize),
        output: (&MetalBuffer, usize),
        tokens: u32,
    ) {
        self.mpp_dequant(batch, matrix, scratch, 0);
        mpp_dispatch(
            batch,
            &self.mpp_matmul,
            scratch,
            input,
            output,
            [tokens, matrix.rows, matrix.columns],
        );
    }

    /// Dequantize an `INT3_G64` matrix to half rows at byte `offset` of `scratch`.
    pub(super) fn mpp_dequant_int3(
        &self,
        batch: &mut CommandBatch,
        matrix: Int3Matrix<'_>,
        scratch: &MetalBuffer,
        offset: usize,
    ) {
        let total = matrix.rows * (matrix.columns / 8);
        let enc = batch.encoder();
        enc.set_pipeline(&self.mpp_int3_dequant);
        bind(enc, matrix.codes, matrix.codes_offset, 0);
        bind(enc, matrix.groups, matrix.groups_offset, 1);
        bind(enc, scratch, offset, 2);
        set_val(enc, &matrix.columns, 3);
        set_val(enc, &total, 4);
        dispatch_1d(enc, total.div_ceil(256) as usize, 256);
        batch.record_dispatch();
    }

    pub(super) fn mpp_int3(
        &self,
        batch: &mut CommandBatch,
        matrix: Int3Matrix<'_>,
        scratch: &MetalBuffer,
        input: (&MetalBuffer, usize),
        output: (&MetalBuffer, usize),
        tokens: u32,
    ) {
        self.mpp_dequant_int3(batch, matrix, scratch, 0);
        mpp_dispatch(
            batch,
            &self.mpp_matmul,
            scratch,
            input,
            output,
            [tokens, matrix.rows, matrix.columns],
        );
    }

    pub fn matmul(
        &self,
        batch: &mut CommandBatch,
        matrix: AnyMatrix<'_>,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        match matrix {
            AnyMatrix::Int4(m) => self.int4_matmul(batch, m, input, output, tokens),
            AnyMatrix::Int3(m) => self.int3_matmul(batch, m, input, output, tokens),
            AnyMatrix::Ptq1(m) => self.ptq1_matmul(batch, m, input, output, tokens),
            AnyMatrix::Int8(m) => self.int8_matmul(batch, m, input, output, tokens),
            AnyMatrix::Bf16(m) => self.bf16_matmul(batch, m, input, output, tokens),
        }
    }
}

impl ProjectionKernels {
    pub fn matvec_swiglu(
        &self,
        batch: &mut CommandBatch,
        gate: AnyMatrix<'_>,
        up: AnyMatrix<'_>,
        input: &MetalBuffer,
        output: &MetalBuffer,
    ) -> crate::Result<()> {
        match (gate, up) {
            (AnyMatrix::Int4(g), AnyMatrix::Int4(u)) => {
                self.int4_mv_swiglu(batch, g, u, input, output, 1);
                Ok(())
            }
            (AnyMatrix::Int3(g), AnyMatrix::Int3(u)) => {
                self.int3_mv_swiglu(batch, g, u, input, output, 1);
                Ok(())
            }
            (AnyMatrix::Ptq1(g), AnyMatrix::Ptq1(u)) => {
                let enc = batch.encoder();
                enc.set_pipeline(&self.ptq1_swiglu);
                bind(enc, g.buffer, g.offset, 0);
                bind(enc, input, 0, 1);
                bind(enc, output, 0, 2);
                set_val(enc, &g.rows, 3);
                set_val(enc, &g.columns, 4);
                bind(enc, u.buffer, u.offset, 5);
                dispatch_1d(enc, (g.rows as usize).div_ceil(4), 32);
                batch.record_dispatch();
                Ok(())
            }
            (AnyMatrix::Int8(g), AnyMatrix::Int8(u)) => {
                let enc = batch.encoder();
                enc.set_pipeline(&self.int8_swiglu);
                bind(enc, g.weights, g.weights_offset, 0);
                bind(enc, g.scales, g.scales_offset, 1);
                bind(enc, u.weights, u.weights_offset, 2);
                bind(enc, u.scales, u.scales_offset, 3);
                bind(enc, input, 0, 4);
                bind(enc, output, 0, 5);
                set_val(enc, &g.rows, 6);
                set_val(enc, &g.columns, 7);
                dispatch_1d(enc, (g.rows as usize).div_ceil(2), 32);
                batch.record_dispatch();
                Ok(())
            }
            _ => Err(Error::InvalidArgument(
                "SwiGLU requires matching gate/up formats".into(),
            )),
        }
    }

    pub fn matmul_swiglu(
        &self,
        batch: &mut CommandBatch,
        gate: AnyMatrix<'_>,
        up: AnyMatrix<'_>,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidArgument("matmul_swiglu tokens == 0".into()));
        }
        if tokens == 1 {
            return self.matvec_swiglu(batch, gate, up, input, output);
        }
        if let (AnyMatrix::Int4(g), AnyMatrix::Int4(u)) = (gate, up)
            && g.rows == u.rows
            && g.columns == u.columns
            && let Some(scratch) = self.mpp_scratch(
                batch,
                input,
                g.columns,
                2 * g.rows as usize * g.columns as usize,
                tokens,
            )
        {
            // Gate rows, then up rows, in one scratch; one fused MPP GEMM + SwiGLU.
            self.mpp_dequant(batch, g, scratch, 0);
            self.mpp_dequant(batch, u, scratch, g.rows as usize * g.columns as usize * 2);
            mpp_dispatch(
                batch,
                &self.mpp_swiglu,
                scratch,
                (input, 0),
                (output, 0),
                [tokens, g.rows, g.columns],
            );
            return Ok(());
        }
        if let (AnyMatrix::Int3(g), AnyMatrix::Int3(u)) = (gate, up)
            && g.rows == u.rows
            && g.columns == u.columns
            && let Some(scratch) = self.mpp_scratch(
                batch,
                input,
                g.columns,
                2 * g.rows as usize * g.columns as usize,
                tokens,
            )
        {
            self.mpp_dequant_int3(batch, g, scratch, 0);
            self.mpp_dequant_int3(batch, u, scratch, g.rows as usize * g.columns as usize * 2);
            mpp_dispatch(
                batch,
                &self.mpp_swiglu,
                scratch,
                (input, 0),
                (output, 0),
                [tokens, g.rows, g.columns],
            );
            return Ok(());
        }
        match (gate, up) {
            (AnyMatrix::Int4(g), AnyMatrix::Int4(u)) if tokens <= 4 => {
                self.int4_mv_swiglu(batch, g, u, input, output, tokens);
                Ok(())
            }
            (AnyMatrix::Int3(g), AnyMatrix::Int3(u)) if tokens <= 4 => {
                self.int3_mv_swiglu(batch, g, u, input, output, tokens);
                Ok(())
            }
            (AnyMatrix::Int3(g), AnyMatrix::Int3(u)) if g.columns.is_multiple_of(128) => {
                let enc = batch.encoder();
                enc.set_pipeline(&self.int3_wide_swiglu);
                bind(enc, g.codes, g.codes_offset, 0);
                bind(enc, g.groups, g.groups_offset, 1);
                bind(enc, u.codes, u.codes_offset, 2);
                bind(enc, u.groups, u.groups_offset, 3);
                bind(enc, input, 0, 4);
                bind(enc, output, 0, 5);
                set_val(enc, &g.rows, 6);
                set_val(enc, &g.columns, 7);
                set_val(enc, &tokens, 8);
                enc.dispatch_threadgroups(
                    MTLSize {
                        width: (g.rows as usize).div_ceil(8),
                        height: (tokens as usize).div_ceil(8),
                        depth: 1,
                    },
                    MTLSize {
                        width: self.wide_threads,
                        height: 1,
                        depth: 1,
                    },
                );
                batch.record_dispatch();
                Ok(())
            }
            (AnyMatrix::Int4(g), AnyMatrix::Int4(u)) if g.columns.is_multiple_of(128) => {
                let enc = batch.encoder();
                enc.set_pipeline(&self.int4_wide_swiglu);
                bind(enc, g.codes, g.codes_offset, 0);
                bind(enc, g.groups, g.groups_offset, 1);
                bind(enc, u.codes, u.codes_offset, 2);
                bind(enc, u.groups, u.groups_offset, 3);
                bind(enc, input, 0, 4);
                bind(enc, output, 0, 5);
                set_val(enc, &g.rows, 6);
                set_val(enc, &g.columns, 7);
                set_val(enc, &tokens, 8);
                enc.dispatch_threadgroups(
                    MTLSize {
                        width: (g.rows as usize).div_ceil(8),
                        height: (tokens as usize).div_ceil(8),
                        depth: 1,
                    },
                    MTLSize {
                        width: self.wide_threads,
                        height: 1,
                        depth: 1,
                    },
                );
                batch.record_dispatch();
                Ok(())
            }
            _ => Err(Error::InvalidArgument(
                "Multi-row SwiGLU requires INT4 gate/up with columns % 128 == 0".into(),
            )),
        }
    }
}
