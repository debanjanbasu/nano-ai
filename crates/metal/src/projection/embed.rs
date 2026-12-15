//! Hadamard rotation and embedding gathers.

use crate::batch::{CommandBatch, bind, set_val};

use crate::buffer::MetalBuffer;

use super::kernels::{ProjectionKernels, dispatch_1d};

use super::types::{
    Bf16Matrix, HADAMARD_512, Int3Matrix, Int4Matrix, Int8Matrix, Ptq1Matrix, SignedHadamard512,
};

impl ProjectionKernels {
    pub fn rotate512(
        &self,
        batch: &mut CommandBatch,
        rotation: &SignedHadamard512,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
        inverse: bool,
    ) -> crate::Result<()> {
        let blocks_per_row = rotation.columns / HADAMARD_512 as u32;
        let total_blocks = (blocks_per_row * tokens) as usize;
        let enc = batch.encoder();
        enc.set_pipeline(if inverse {
            &self.fwht512_inv
        } else {
            &self.fwht512_fwd
        });
        bind(enc, input, 0, 0);
        bind(enc, &rotation.signs, 0, 1);
        bind(enc, output, 0, 2);
        set_val(enc, &blocks_per_row, 3);
        dispatch_1d(enc, total_blocks, 64);
        batch.record_dispatch();
        Ok(())
    }

    pub fn embed_gather_bf16(
        &self,
        batch: &mut CommandBatch,
        table: Bf16Matrix<'_>,
        token_ids: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        let total = (tokens * table.columns) as usize;
        let enc = batch.encoder();
        enc.set_pipeline(&self.embed_bf16);
        bind(enc, table.buffer, table.offset, 0);
        bind(enc, token_ids, 0, 1);
        bind(enc, output, 0, 2);
        set_val(enc, &table.columns, 3);
        set_val(enc, &table.rows, 4);
        set_val(enc, &tokens, 5);
        dispatch_1d(enc, total.div_ceil(256), 256);
        batch.record_dispatch();
    }

    pub fn embed_gather_int8(
        &self,
        batch: &mut CommandBatch,
        table: Int8Matrix<'_>,
        token_ids: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        let total = (tokens * table.columns) as usize;
        let enc = batch.encoder();
        enc.set_pipeline(&self.embed_int8);
        bind(enc, table.weights, table.weights_offset, 0);
        bind(enc, table.scales, table.scales_offset, 1);
        bind(enc, token_ids, 0, 2);
        bind(enc, output, 0, 3);
        set_val(enc, &table.columns, 4);
        set_val(enc, &table.rows, 5);
        set_val(enc, &tokens, 6);
        dispatch_1d(enc, total.div_ceil(256), 256);
        batch.record_dispatch();
    }

    pub fn embed_gather_ptq1(
        &self,
        batch: &mut CommandBatch,
        table: Ptq1Matrix<'_>,
        token_ids: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        let total = (tokens * table.columns) as usize;
        let enc = batch.encoder();
        enc.set_pipeline(&self.embed_ptq1);
        bind(enc, table.buffer, table.offset, 0);
        bind(enc, token_ids, 0, 1);
        bind(enc, output, 0, 2);
        set_val(enc, &table.columns, 3);
        set_val(enc, &table.rows, 4);
        set_val(enc, &tokens, 5);
        dispatch_1d(enc, total.div_ceil(256), 256);
        batch.record_dispatch();
    }

    pub fn embed_gather_ptq1_fwht512(
        &self,
        batch: &mut CommandBatch,
        table: Ptq1Matrix<'_>,
        token_ids: &MetalBuffer,
        rotation: &SignedHadamard512,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        let blocks_per_row = table.columns / HADAMARD_512 as u32;
        let total_blocks = (tokens * blocks_per_row) as usize;
        let enc = batch.encoder();
        enc.set_pipeline(&self.embed_ptq1_fwht512);
        bind(enc, table.buffer, table.offset, 0);
        bind(enc, token_ids, 0, 1);
        bind(enc, &rotation.signs, 0, 2);
        bind(enc, output, 0, 3);
        set_val(enc, &blocks_per_row, 4);
        set_val(enc, &table.rows, 5);
        dispatch_1d(enc, total_blocks, 64);
        batch.record_dispatch();
    }

    pub fn embed_gather_int4(
        &self,
        batch: &mut CommandBatch,
        table: Int4Matrix<'_>,
        token_ids: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        let total = (tokens * table.columns) as usize;
        let enc = batch.encoder();
        enc.set_pipeline(&self.embed_int4);
        bind(enc, table.codes, table.codes_offset, 0);
        bind(enc, table.groups, table.groups_offset, 1);
        bind(enc, token_ids, 0, 2);
        bind(enc, output, 0, 3);
        set_val(enc, &table.columns, 4);
        set_val(enc, &table.rows, 5);
        set_val(enc, &tokens, 6);
        dispatch_1d(enc, total.div_ceil(256), 256);
        batch.record_dispatch();
    }

    pub fn embed_gather_int3(
        &self,
        batch: &mut CommandBatch,
        table: Int3Matrix<'_>,
        token_ids: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        let total = (tokens * table.columns) as usize;
        let enc = batch.encoder();
        enc.set_pipeline(&self.embed_int3);
        bind(enc, table.codes, table.codes_offset, 0);
        bind(enc, table.groups, table.groups_offset, 1);
        bind(enc, token_ids, 0, 2);
        bind(enc, output, 0, 3);
        set_val(enc, &table.columns, 4);
        set_val(enc, &table.rows, 5);
        set_val(enc, &tokens, 6);
        dispatch_1d(enc, total.div_ceil(256), 256);
        batch.record_dispatch();
    }

    pub fn embed_gather_int3_fwht512(
        &self,
        batch: &mut CommandBatch,
        table: Int3Matrix<'_>,
        token_ids: &MetalBuffer,
        rotation: &SignedHadamard512,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        let blocks_per_row = table.columns / HADAMARD_512 as u32;
        let total_blocks = (tokens * blocks_per_row) as usize;
        let enc = batch.encoder();
        enc.set_pipeline(&self.embed_int3_fwht512);
        bind(enc, table.codes, table.codes_offset, 0);
        bind(enc, table.groups, table.groups_offset, 1);
        bind(enc, token_ids, 0, 2);
        bind(enc, &rotation.signs, 0, 3);
        bind(enc, output, 0, 4);
        set_val(enc, &blocks_per_row, 5);
        set_val(enc, &table.rows, 6);
        dispatch_1d(enc, total_blocks, 64);
        batch.record_dispatch();
    }
}
