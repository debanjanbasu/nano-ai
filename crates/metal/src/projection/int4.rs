//! INT4 projection kernels.

use crate::Error;
use objc2_metal::MTLSize;

use crate::batch::{CommandBatch, bind, set_val};

use crate::buffer::MetalBuffer;

use super::kernels::{MV_TG_ROWS, MV_THREADS, ProjectionKernels, dispatch_1d};

use super::types::{Bf16Matrix, Int4Matrix};

impl ProjectionKernels {
    /// Small-batch (`tokens <= 2`) projection of up to three INT4 matrices (rows multiple of 4)
    /// sharing `input`, each written to `(output, byte offset)`.
    fn int4_mv3(
        &self,
        batch: &mut CommandBatch,
        mats: &[(Int4Matrix<'_>, &MetalBuffer, usize)],
        input: &MetalBuffer,
        tokens: u32,
    ) {
        let enc = batch.encoder();
        enc.set_pipeline(&self.int4_mv3[tokens as usize - 1]);
        let mut dims = [0_u32, 0, 0, mats[0].0.columns];
        for slot in 0..3 {
            // Unused slots repeat matrix 0 so every argument is bound; `dims` keeps them empty.
            let (m, out, out_offset) = mats.get(slot).copied().unwrap_or(mats[0]);
            bind(enc, m.codes, m.codes_offset, 2 * slot);
            bind(enc, m.groups, m.groups_offset, 2 * slot + 1);
            bind(enc, out, out_offset, 7 + slot);
            if slot < mats.len() {
                dims[slot] = m.rows;
            }
        }
        bind(enc, input, 0, 6);
        set_val(enc, &dims, 10);
        set_val(enc, &tokens, 11);
        dispatch_1d(
            enc,
            (dims[0] + dims[1] + dims[2]).div_ceil(MV_TG_ROWS) as usize,
            MV_THREADS,
        );
        batch.record_dispatch();
    }

    pub fn int4_matmul_concat2(
        &self,
        batch: &mut CommandBatch,
        m0: Int4Matrix<'_>,
        m1: Int4Matrix<'_>,
        input: &MetalBuffer,
        out0: &MetalBuffer,
        out0_offset: usize,
        out1: &MetalBuffer,
        out1_offset: usize,
        tokens: u32,
    ) {
        if tokens <= 4 {
            self.int4_mv3(
                batch,
                &[(m0, out0, out0_offset), (m1, out1, out1_offset)],
                input,
                tokens,
            );
            return;
        }
        let halfs = m0.rows.max(m1.rows) as usize * m0.columns as usize;
        if let Some(scratch) = self.mpp_scratch(batch, input, m0.columns, halfs, tokens) {
            self.mpp_int4(batch, m0, scratch, (input, 0), (out0, out0_offset), tokens);
            self.mpp_int4(batch, m1, scratch, (input, 0), (out1, out1_offset), tokens);
            return;
        }
        let enc = batch.encoder();
        enc.set_pipeline(&self.int4_wide2_concat2);
        bind(enc, m0.codes, m0.codes_offset, 0);
        bind(enc, m0.groups, m0.groups_offset, 1);
        bind(enc, m1.codes, m1.codes_offset, 2);
        bind(enc, m1.groups, m1.groups_offset, 3);
        bind(enc, input, 0, 4);
        bind(enc, out0, out0_offset, 5);
        bind(enc, out1, out1_offset, 6);
        set_val(enc, &m0.rows, 7);
        set_val(enc, &m1.rows, 8);
        set_val(enc, &m0.columns, 9);
        set_val(enc, &tokens, 10);
        enc.dispatch_threadgroups(
            MTLSize {
                width: ((m0.rows + m1.rows) as usize).div_ceil(16),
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
    }

    pub fn int4_matmul_concat3(
        &self,
        batch: &mut CommandBatch,
        m0: Int4Matrix<'_>,
        m1: Int4Matrix<'_>,
        m2: Int4Matrix<'_>,
        input: &MetalBuffer,
        out0: &MetalBuffer,
        out1: &MetalBuffer,
        out2: &MetalBuffer,
        tokens: u32,
    ) {
        if tokens <= 4 {
            self.int4_mv3(
                batch,
                &[(m0, out0, 0), (m1, out1, 0), (m2, out2, 0)],
                input,
                tokens,
            );
            return;
        }
        let halfs = m0.rows.max(m1.rows).max(m2.rows) as usize * m0.columns as usize;
        if let Some(scratch) = self.mpp_scratch(batch, input, m0.columns, halfs, tokens) {
            for (matrix, output) in [(m0, out0), (m1, out1), (m2, out2)] {
                self.mpp_int4(batch, matrix, scratch, (input, 0), (output, 0), tokens);
            }
            return;
        }
        let enc = batch.encoder();
        enc.set_pipeline(&self.int4_wide_concat3);
        bind(enc, m0.codes, m0.codes_offset, 0);
        bind(enc, m0.groups, m0.groups_offset, 1);
        bind(enc, m1.codes, m1.codes_offset, 2);
        bind(enc, m1.groups, m1.groups_offset, 3);
        bind(enc, m2.codes, m2.codes_offset, 4);
        bind(enc, m2.groups, m2.groups_offset, 5);
        bind(enc, input, 0, 6);
        bind(enc, out0, 0, 7);
        bind(enc, out1, 0, 8);
        bind(enc, out2, 0, 9);
        set_val(enc, &m0.rows, 10);
        set_val(enc, &m1.rows, 11);
        set_val(enc, &m2.rows, 12);
        set_val(enc, &m0.columns, 13);
        set_val(enc, &tokens, 14);
        enc.dispatch_threadgroups(
            MTLSize {
                width: ((m0.rows + m1.rows + m2.rows) as usize).div_ceil(8),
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
    }

    pub fn int4_matmul_gdn(
        &self,
        batch: &mut CommandBatch,
        qkv: Int4Matrix<'_>,
        z: Int4Matrix<'_>,
        a: Bf16Matrix<'_>,
        b: Bf16Matrix<'_>,
        input: &MetalBuffer,
        out_qkv: &MetalBuffer,
        out_z: &MetalBuffer,
        out_a: &MetalBuffer,
        out_b: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        if tokens <= 4 {
            // Fused BF16 `a`/`b` (rows multiple of 4) + INT4 `qkv` + `z` in one dispatch.
            let enc = batch.encoder();
            enc.set_pipeline(&self.int4_mv_gdn[tokens as usize - 1]);
            bind(enc, qkv.codes, qkv.codes_offset, 0);
            bind(enc, qkv.groups, qkv.groups_offset, 1);
            bind(enc, z.codes, z.codes_offset, 2);
            bind(enc, z.groups, z.groups_offset, 3);
            bind(enc, a.buffer, a.offset, 4);
            bind(enc, b.buffer, b.offset, 5);
            bind(enc, input, 0, 6);
            bind(enc, out_qkv, 0, 7);
            bind(enc, out_z, 0, 8);
            bind(enc, out_a, 0, 9);
            bind(enc, out_b, 0, 10);
            set_val(enc, &[qkv.rows, z.rows, a.rows, qkv.columns], 11);
            set_val(enc, &tokens, 12);
            let rows = 2 * a.rows + qkv.rows + z.rows;
            dispatch_1d(enc, rows.div_ceil(MV_TG_ROWS) as usize, MV_THREADS);
            batch.record_dispatch();
            return Ok(());
        }
        let halfs = qkv.rows.max(z.rows) as usize * qkv.columns as usize;
        if let Some(scratch) = self.mpp_scratch(batch, input, qkv.columns, halfs, tokens) {
            self.mpp_int4(batch, qkv, scratch, (input, 0), (out_qkv, 0), tokens);
            self.mpp_int4(batch, z, scratch, (input, 0), (out_z, 0), tokens);
            self.bf16_matmul_pair(batch, a, b, input, out_a, out_b, tokens);
            return Ok(());
        }
        batch.independent(|batch| {
            let enc = batch.encoder();
            enc.set_pipeline(&self.int4_wide2_concat2);
            bind(enc, qkv.codes, qkv.codes_offset, 0);
            bind(enc, qkv.groups, qkv.groups_offset, 1);
            bind(enc, z.codes, z.codes_offset, 2);
            bind(enc, z.groups, z.groups_offset, 3);
            bind(enc, input, 0, 4);
            bind(enc, out_qkv, 0, 5);
            bind(enc, out_z, 0, 6);
            set_val(enc, &qkv.rows, 7);
            set_val(enc, &z.rows, 8);
            set_val(enc, &qkv.columns, 9);
            set_val(enc, &tokens, 10);
            enc.dispatch_threadgroups(
                MTLSize {
                    width: ((qkv.rows + z.rows) as usize).div_ceil(16),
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
            self.bf16_matmul_pair(batch, a, b, input, out_a, out_b, tokens);
            Ok(())
        })
    }

    /// Small-batch (`tokens <= 2`) fused `silu(gate) * up` over INT4 gate/up rows.
    pub(super) fn int4_mv_swiglu(
        &self,
        batch: &mut CommandBatch,
        gate: Int4Matrix<'_>,
        up: Int4Matrix<'_>,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        let enc = batch.encoder();
        enc.set_pipeline(&self.int4_mv_swiglu[tokens as usize - 1]);
        bind(enc, gate.codes, gate.codes_offset, 0);
        bind(enc, gate.groups, gate.groups_offset, 1);
        bind(enc, up.codes, up.codes_offset, 2);
        bind(enc, up.groups, up.groups_offset, 3);
        bind(enc, input, 0, 4);
        bind(enc, output, 0, 5);
        set_val(enc, &gate.rows, 6);
        set_val(enc, &gate.columns, 7);
        set_val(enc, &tokens, 8);
        // 2 gate + 2 up rows per SIMD group.
        dispatch_1d(enc, gate.rows.div_ceil(MV_TG_ROWS / 2) as usize, MV_THREADS);
        batch.record_dispatch();
    }

    pub fn int4_matmul(
        &self,
        batch: &mut CommandBatch,
        matrix: Int4Matrix<'_>,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        self.int4_matmul_at(batch, matrix, input, 0, output, tokens)
    }

    pub fn int4_matmul_at(
        &self,
        batch: &mut CommandBatch,
        matrix: Int4Matrix<'_>,
        input: &MetalBuffer,
        input_offset: usize,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidArgument("int4_matmul tokens == 0".into()));
        }
        let halfs = matrix.rows as usize * matrix.columns as usize;
        if let Some(scratch) = self.mpp_scratch(batch, input, matrix.columns, halfs, tokens) {
            self.mpp_int4(
                batch,
                matrix,
                scratch,
                (input, input_offset),
                (output, 0),
                tokens,
            );
            return Ok(());
        }
        if tokens <= 4 {
            let enc = batch.encoder();
            enc.set_pipeline(&self.int4_mv[tokens as usize - 1]);
            bind(enc, matrix.codes, matrix.codes_offset, 0);
            bind(enc, matrix.groups, matrix.groups_offset, 1);
            bind(enc, input, input_offset, 2);
            bind(enc, output, 0, 3);
            set_val(enc, &matrix.rows, 4);
            set_val(enc, &matrix.columns, 5);
            set_val(enc, &tokens, 6);
            dispatch_1d(enc, matrix.rows.div_ceil(MV_TG_ROWS) as usize, MV_THREADS);
        } else {
            let tiles = match matrix.rows {
                65_536.. => self.vocab_tiles,
                4096.. => 2,
                _ => 1,
            };
            let enc = batch.encoder();
            enc.set_pipeline(match tiles {
                4 => &self.int4_wide4,
                2 => &self.int4_wide2,
                _ => &self.int4_wide1,
            });
            bind(enc, matrix.codes, matrix.codes_offset, 0);
            bind(enc, matrix.groups, matrix.groups_offset, 1);
            bind(enc, input, input_offset, 2);
            bind(enc, output, 0, 3);
            set_val(enc, &matrix.rows, 4);
            set_val(enc, &matrix.columns, 5);
            set_val(enc, &tokens, 6);
            enc.dispatch_threadgroups(
                MTLSize {
                    width: (matrix.rows as usize).div_ceil(8 * tiles),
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
