//! INT3 projection kernels.

use crate::Error;
use objc2_metal::MTLSize;

use crate::batch::{CommandBatch, bind, set_val};

use crate::buffer::MetalBuffer;

use super::kernels::{MV_TG_ROWS, MV_THREADS, ProjectionKernels, dispatch_1d};

use super::types::Int3Matrix;

impl ProjectionKernels {
    /// Small-batch (`tokens <= 2`) fused `silu(gate) * up` over `INT3_G64` gate/up rows.
    pub(super) fn int3_mv_swiglu(
        &self,
        batch: &mut CommandBatch,
        gate: Int3Matrix<'_>,
        up: Int3Matrix<'_>,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        let enc = batch.encoder();
        enc.set_pipeline(&self.int3_mv_swiglu[tokens as usize - 1]);
        bind(enc, gate.codes, gate.codes_offset, 0);
        bind(enc, gate.groups, gate.groups_offset, 1);
        bind(enc, up.codes, up.codes_offset, 2);
        bind(enc, up.groups, up.groups_offset, 3);
        bind(enc, input, 0, 4);
        bind(enc, output, 0, 5);
        set_val(enc, &gate.rows, 6);
        set_val(enc, &gate.columns, 7);
        set_val(enc, &tokens, 8);
        dispatch_1d(enc, gate.rows.div_ceil(MV_TG_ROWS / 2) as usize, MV_THREADS);
        batch.record_dispatch();
    }

    pub fn int3_matmul(
        &self,
        batch: &mut CommandBatch,
        matrix: Int3Matrix<'_>,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        self.int3_matmul_at(batch, matrix, input, 0, output, tokens)
    }

    pub fn int3_matmul_at(
        &self,
        batch: &mut CommandBatch,
        matrix: Int3Matrix<'_>,
        input: &MetalBuffer,
        input_offset: usize,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidArgument("int3_matmul tokens == 0".into()));
        }
        let halfs = matrix.rows as usize * matrix.columns as usize;
        if let Some(scratch) = self.mpp_scratch(batch, input, matrix.columns, halfs, tokens) {
            self.mpp_int3(
                batch,
                matrix,
                scratch,
                (input, input_offset),
                (output, 0),
                tokens,
            );
            return Ok(());
        }
        let enc = batch.encoder();
        if tokens <= 4 {
            enc.set_pipeline(&self.int3_mv[tokens as usize - 1]);
            bind(enc, matrix.codes, matrix.codes_offset, 0);
            bind(enc, matrix.groups, matrix.groups_offset, 1);
            bind(enc, input, input_offset, 2);
            bind(enc, output, 0, 3);
            set_val(enc, &matrix.rows, 4);
            set_val(enc, &matrix.columns, 5);
            set_val(enc, &tokens, 6);
            dispatch_1d(enc, matrix.rows.div_ceil(MV_TG_ROWS) as usize, MV_THREADS);
        } else {
            let enc = batch.encoder();
            enc.set_pipeline(&self.int3_wide1);
            bind(enc, matrix.codes, matrix.codes_offset, 0);
            bind(enc, matrix.groups, matrix.groups_offset, 1);
            bind(enc, input, input_offset, 2);
            bind(enc, output, 0, 3);
            set_val(enc, &matrix.rows, 4);
            set_val(enc, &matrix.columns, 5);
            set_val(enc, &tokens, 6);
            enc.dispatch_threadgroups(
                MTLSize {
                    width: (matrix.rows as usize).div_ceil(8),
                    height: (tokens as usize).div_ceil(8),
                    depth: 1,
                },
                MTLSize {
                    width: self.wide_threads,
                    height: 1,
                    depth: 1,
                },
            );
        }
        batch.record_dispatch();
        Ok(())
    }
}
