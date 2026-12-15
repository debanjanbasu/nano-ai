//! BF16, INT8, and PTQ1 projection kernels.

use crate::Error;
use objc2_metal::MTLSize;

use crate::batch::{CommandBatch, bind, set_val};

use crate::buffer::MetalBuffer;

use super::kernels::{MV_TG_ROWS, MV_THREADS, ProjectionKernels, dispatch_1d, mpp_dispatch};

use super::types::{Bf16Matrix, Int8Matrix, Ptq1Matrix};

impl ProjectionKernels {
    pub fn bf16_matmul_pair(
        &self,
        batch: &mut CommandBatch,
        a: Bf16Matrix<'_>,
        b: Bf16Matrix<'_>,
        input: &MetalBuffer,
        out_a: &MetalBuffer,
        out_b: &MetalBuffer,
        tokens: u32,
    ) {
        let enc = batch.encoder();
        enc.set_pipeline(&self.bf16_pair);
        bind(enc, a.buffer, a.offset, 0);
        bind(enc, b.buffer, b.offset, 1);
        bind(enc, input, 0, 2);
        bind(enc, out_a, 0, 3);
        bind(enc, out_b, 0, 4);
        set_val(enc, &a.rows, 5);
        set_val(enc, &a.columns, 6);
        set_val(enc, &tokens, 7);
        enc.dispatch_threadgroups(
            MTLSize {
                width: (a.rows as usize) / 2,
                height: tokens as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        batch.record_dispatch();
    }

    pub fn int8_matmul(
        &self,
        batch: &mut CommandBatch,
        matrix: Int8Matrix<'_>,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidArgument("int8_matmul tokens == 0".into()));
        }
        let halfs = matrix.rows as usize * matrix.columns as usize;
        if let Some(scratch) = self.mpp_scratch_min(batch, input, matrix.columns, halfs, tokens, 16)
        {
            let total = matrix.rows * (matrix.columns / 8);
            let enc = batch.encoder();
            enc.set_pipeline(&self.mpp_int8_dequant);
            bind(enc, matrix.weights, matrix.weights_offset, 0);
            bind(enc, matrix.scales, matrix.scales_offset, 1);
            bind(enc, scratch, 0, 2);
            set_val(enc, &matrix.columns, 3);
            set_val(enc, &total, 4);
            dispatch_1d(enc, total.div_ceil(256) as usize, 256);
            batch.record_dispatch();
            mpp_dispatch(
                batch,
                &self.mpp_matmul,
                scratch,
                (input, 0),
                (output, 0),
                [tokens, matrix.rows, matrix.columns],
            );
            return Ok(());
        }
        let chunks = tokens.div_ceil(8);
        let mut start = 0;
        for chunk in 0..chunks {
            let end = (tokens * (chunk + 1)).div_ceil(chunks);
            let count = end - start;
            let wide = count > 4;
            let enc = batch.encoder();
            enc.set_pipeline(match count {
                1 => &self.int8_vec1,
                2 => &self.int8_vec2,
                3 => &self.int8_vec3,
                4 => &self.int8_vec4,
                _ => &self.int8_wide,
            });
            bind(enc, matrix.weights, matrix.weights_offset, 0);
            bind(enc, matrix.scales, matrix.scales_offset, 1);
            bind(enc, input, (start * matrix.columns) as usize * 4, 2);
            bind(enc, output, (start * matrix.rows) as usize * 4, 3);
            set_val(enc, &matrix.rows, 4);
            set_val(enc, &matrix.columns, 5);
            if wide {
                set_val(enc, &count, 6);
                dispatch_1d(enc, (matrix.rows as usize).div_ceil(8), 256);
            } else {
                dispatch_1d(
                    enc,
                    (matrix.rows as usize).div_ceil(MV_TG_ROWS as usize),
                    MV_THREADS,
                );
            }
            batch.record_dispatch();
            start = end;
        }
        Ok(())
    }

    pub fn ptq1_matmul(
        &self,
        batch: &mut CommandBatch,
        matrix: Ptq1Matrix<'_>,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        self.ptq1_matmul_at(batch, matrix, input, 0, output, tokens)
    }

    pub fn ptq1_matmul_at(
        &self,
        batch: &mut CommandBatch,
        matrix: Ptq1Matrix<'_>,
        input: &MetalBuffer,
        input_offset: usize,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidArgument("ptq1_matmul tokens == 0".into()));
        }
        if tokens == 1 {
            let enc = batch.encoder();
            enc.set_pipeline(&self.ptq1_matvec);
            bind(enc, matrix.buffer, matrix.offset, 0);
            bind(enc, input, input_offset, 1);
            bind(enc, output, 0, 2);
            set_val(enc, &matrix.rows, 3);
            set_val(enc, &matrix.columns, 4);
            dispatch_1d(enc, (matrix.rows as usize).div_ceil(8), 32);
        } else if (2..=4).contains(&tokens) {
            let enc = batch.encoder();
            enc.set_pipeline(match tokens {
                2 => &self.ptq1_vec2,
                3 => &self.ptq1_vec3,
                _ => &self.ptq1_vec4,
            });
            bind(enc, matrix.buffer, matrix.offset, 0);
            bind(enc, input, input_offset, 1);
            bind(enc, output, 0, 2);
            set_val(enc, &matrix.rows, 3);
            set_val(enc, &matrix.columns, 4);
            dispatch_1d(enc, (matrix.rows as usize).div_ceil(8), 32);
        } else {
            let tiles = if matrix.rows >= 2048 { 2 } else { 1 };
            let enc = batch.encoder();
            enc.set_pipeline(if tiles == 2 {
                &self.ptq1_wide2
            } else {
                &self.ptq1_wide1
            });
            bind(enc, matrix.buffer, matrix.offset, 0);
            bind(enc, input, input_offset, 1);
            bind(enc, output, 0, 2);
            set_val(enc, &matrix.rows, 3);
            set_val(enc, &matrix.columns, 4);
            set_val(enc, &tokens, 5);
            enc.dispatch_threadgroups(
                MTLSize {
                    width: (matrix.rows as usize).div_ceil(8 * tiles),
                    height: (tokens as usize).div_ceil(8),
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
        batch.record_dispatch();
        Ok(())
    }

    pub fn bf16_matmul(
        &self,
        batch: &mut CommandBatch,
        matrix: Bf16Matrix<'_>,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidArgument("bf16_matmul tokens == 0".into()));
        }
        let enc = batch.encoder();
        enc.set_pipeline(&self.bf16_mv);
        bind(enc, matrix.buffer, matrix.offset, 0);
        bind(enc, input, 0, 1);
        bind(enc, output, 0, 2);
        set_val(enc, &matrix.rows, 3);
        set_val(enc, &matrix.columns, 4);
        dispatch_1d(enc, (matrix.rows * tokens) as usize, 32);
        batch.record_dispatch();
        Ok(())
    }
}
