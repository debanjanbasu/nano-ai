//! Metal pack/stage/join kernels for ANE inputs and outputs.

use objc2_metal::MTLSize;

use crate::Error;

use crate::batch::{CommandBatch, ComputeEncoder};

use crate::buffer::MetalBuffer;

use crate::projection::{Int3Matrix, Int4Matrix};

use crate::shaders::{Pipeline, ShaderLibrary};

use super::surface::Surface;

// ============================================================================
// Metal Pack / Stage / Join Kernels (`shaders/ane.metal`)
// ============================================================================

#[derive(Clone, Copy)]
#[repr(C)]
struct ScaleParams {
    tokens: u32,
    width: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct PackParams {
    tokens: u32,
    width: u32,
    stride: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct StageInt4Params {
    rows: u32,
    columns: u32,
    stride: u32,
    scale_stride: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct JoinParams {
    tokens: u32,
    width: u32,
    ystride: u32,
    scale: f32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct JoinLinearParams {
    tokens: u32,
    rows: u32,
    ystride: u32,
    mode: u32,
}

fn bytes<T: Copy>(encoder: &ComputeEncoder, value: &T, index: usize) {
    encoder.set_val(value, index);
}

fn bind_buf(encoder: &ComputeEncoder, buffer: &MetalBuffer, offset: usize, index: usize) {
    encoder.bind(buffer, offset, index);
}

fn dispatch(encoder: &ComputeEncoder, groups: (usize, usize), threads: (usize, usize)) {
    encoder.dispatch_threadgroups(
        MTLSize {
            width: groups.0,
            height: groups.1,
            depth: 1,
        },
        MTLSize {
            width: threads.0,
            height: threads.1,
            depth: 1,
        },
    );
}

pub struct AneKernels {
    token_scales: Pipeline,
    pack: Pipeline,
    pack_half: Pipeline,
    stage_int4: Pipeline,
    stage_int3: Pipeline,
    stage_int4_half: Pipeline,
    stage_int3_half: Pipeline,
    stage_int8_half: Pipeline,
    join: Pipeline,
    stage_f32: Pipeline,
    join_linear: Pipeline,
    stage_bias: Pipeline,
}

impl AneKernels {
    pub fn new(shaders: &ShaderLibrary) -> crate::Result<Self> {
        let pipeline = |name: &str| shaders.pipeline(name);
        Ok(Self {
            token_scales: pipeline("mc_ane_token_scales")?,
            pack: pipeline("mc_ane_pack")?,
            pack_half: pipeline("mc_ane_pack_half")?,
            stage_int4: pipeline("mc_ane_stage_int4")?,
            stage_int3: pipeline("mc_ane_stage_int3")?,
            stage_int4_half: pipeline("mc_ane_stage_int4_half")?,
            stage_int3_half: pipeline("mc_ane_stage_int3_half")?,
            stage_int8_half: pipeline("mc_ane_stage_int8_half")?,
            join: pipeline("mc_ane_join")?,
            stage_f32: pipeline("mc_ane_stage_f32")?,
            join_linear: pipeline("mc_ane_join_linear")?,
            stage_bias: pipeline("mc_ane_stage_bias")?,
        })
    }

    /// Pack `tokens` F32 rows of `input` at `input.1` byte offset (`width` wide) into channel-major
    /// int8 `output` (`[width, rows]`) and per-token fp16 `scales` (`[1, rows]`).
    pub fn pack_at(
        &self,
        batch: &mut CommandBatch,
        input: (&MetalBuffer, usize),
        width: u32,
        tokens: u32,
        rows: u32,
        scales: &Surface,
        output: &Surface,
    ) -> crate::Result<()> {
        let stride = output.layout().stride;
        if tokens == 0
            || tokens > rows
            || !rows.is_multiple_of(32)
            || !width.is_multiple_of(32)
            || !scales.layout().fp16
            || output.layout().fp16
            || output.layout().rows != width
            || output.layout().width < rows
        {
            return Err(Error::InvalidArgument("ANE pack surface mismatch".into()));
        }
        let enc = batch.encoder();
        enc.set_pipeline(&self.token_scales);
        let sp = ScaleParams { tokens, width };
        bind_buf(enc, input.0, input.1, 0);
        bind_buf(enc, scales.buffer(), 0, 1);
        bytes(enc, &sp, 2);
        dispatch(enc, (rows as usize, 1), (256, 1));
        batch.record_dispatch();

        let enc = batch.encoder();
        enc.set_pipeline(&self.pack);
        let pp = PackParams {
            tokens,
            width,
            stride: stride as u32,
        };
        bind_buf(enc, input.0, input.1, 0);
        bind_buf(enc, scales.buffer(), 0, 1);
        bind_buf(enc, output.buffer(), 0, 2);
        bytes(enc, &pp, 3);
        dispatch(enc, ((rows / 32) as usize, (width / 32) as usize), (32, 8));
        batch.record_dispatch();
        Ok(())
    }

    /// Pack `tokens` F32 rows of `input` (`width` wide) into channel-major fp16 `output` (`[width, rows]`).
    pub fn pack_half(
        &self,
        batch: &mut CommandBatch,
        input: &MetalBuffer,
        width: u32,
        tokens: u32,
        rows: u32,
        output: &Surface,
    ) -> crate::Result<()> {
        let layout = output.layout();
        if tokens == 0
            || tokens > rows
            || !rows.is_multiple_of(32)
            || !width.is_multiple_of(32)
            || !layout.fp16
            || layout.rows != width
            || layout.width < rows
        {
            return Err(Error::InvalidArgument(
                "ANE pack_half surface mismatch".into(),
            ));
        }
        let params = PackParams {
            tokens,
            width,
            stride: (layout.stride / 2) as u32,
        };
        let enc = batch.encoder();
        enc.set_pipeline(&self.pack_half);
        bind_buf(enc, input, 0, 0);
        bind_buf(enc, output.buffer(), 0, 1);
        bytes(enc, &params, 2);
        dispatch(enc, ((rows / 32) as usize, (width / 32) as usize), (32, 8));
        batch.record_dispatch();
        Ok(())
    }

    /// Stage an `INT4_G64` matrix into per-row int8 `output` (`[rows, columns]`) and fp16 `scales` (`[rows, 1]`).
    pub fn stage_int4(
        &self,
        batch: &mut CommandBatch,
        matrix: Int4Matrix<'_>,
        output: &Surface,
        scales: &Surface,
    ) -> crate::Result<()> {
        let layout = output.layout();
        if layout.fp16
            || layout.rows < matrix.rows
            || layout.width != matrix.columns
            || !scales.layout().fp16
            || scales.layout().rows < matrix.rows
        {
            return Err(Error::InvalidArgument(
                "ANE stage_int4 surface mismatch".into(),
            ));
        }
        let params = StageInt4Params {
            rows: matrix.rows,
            columns: matrix.columns,
            stride: layout.stride as u32,
            scale_stride: (scales.layout().stride / 2) as u32,
        };
        let enc = batch.encoder();
        enc.set_pipeline(&self.stage_int4);
        bind_buf(enc, matrix.codes, matrix.codes_offset, 0);
        bind_buf(enc, matrix.groups, matrix.groups_offset, 1);
        bind_buf(enc, output.buffer(), 0, 2);
        bind_buf(enc, scales.buffer(), 0, 3);
        bytes(enc, &params, 4);
        dispatch(enc, (matrix.rows.div_ceil(8) as usize, 1), (256, 1));
        batch.record_dispatch();
        Ok(())
    }

    /// Stage an `INT4_G64` matrix (`columns` a multiple of 128) into fp16 `output` (`[rows, columns]`)
    /// holding its dequantized values.
    pub fn stage_int4_half(
        &self,
        batch: &mut CommandBatch,
        matrix: Int4Matrix<'_>,
        output: &Surface,
    ) -> crate::Result<()> {
        let layout = output.layout();
        if !layout.fp16
            || layout.rows < matrix.rows
            || layout.width != matrix.columns
            || !matrix.columns.is_multiple_of(128)
        {
            return Err(Error::InvalidArgument(
                "ANE stage_int4_half surface mismatch".into(),
            ));
        }
        let params = StageInt4Params {
            rows: matrix.rows,
            columns: matrix.columns,
            stride: (layout.stride / 2) as u32,
            scale_stride: 0,
        };
        let enc = batch.encoder();
        enc.set_pipeline(&self.stage_int4_half);
        bind_buf(enc, matrix.codes, matrix.codes_offset, 0);
        bind_buf(enc, matrix.groups, matrix.groups_offset, 1);
        bind_buf(enc, output.buffer(), 0, 2);
        bytes(enc, &params, 3);
        dispatch(enc, (matrix.rows.div_ceil(8) as usize, 1), (256, 1));
        batch.record_dispatch();
        Ok(())
    }

    /// Stage an `INT3_G64` matrix (`columns` a multiple of 64) into fp16 `output` (`[rows, columns]`)
    /// holding its dequantized values.
    pub fn stage_int3_half(
        &self,
        batch: &mut CommandBatch,
        matrix: Int3Matrix<'_>,
        output: &Surface,
    ) -> crate::Result<()> {
        let layout = output.layout();
        if !layout.fp16
            || layout.rows < matrix.rows
            || layout.width != matrix.columns
            || !matrix.columns.is_multiple_of(64)
        {
            return Err(Error::InvalidArgument(
                "ANE stage_int3_half surface mismatch".into(),
            ));
        }
        let params = StageInt4Params {
            rows: matrix.rows,
            columns: matrix.columns,
            stride: (layout.stride / 2) as u32,
            scale_stride: 0,
        };
        let enc = batch.encoder();
        enc.set_pipeline(&self.stage_int3_half);
        bind_buf(enc, matrix.codes, matrix.codes_offset, 0);
        bind_buf(enc, matrix.groups, matrix.groups_offset, 1);
        bind_buf(enc, output.buffer(), 0, 2);
        bytes(enc, &params, 3);
        dispatch(enc, (matrix.rows.div_ceil(8) as usize, 1), (256, 1));
        batch.record_dispatch();
        Ok(())
    }

    /// Stage an `INT3_G64` matrix (`columns` a multiple of 64) into per-row int8 `output` and fp16 `scales`.
    pub fn stage_int3(
        &self,
        batch: &mut CommandBatch,
        matrix: Int3Matrix<'_>,
        output: &Surface,
        scales: &Surface,
    ) -> crate::Result<()> {
        let layout = output.layout();
        if layout.fp16
            || layout.rows < matrix.rows
            || layout.width != matrix.columns
            || !matrix.columns.is_multiple_of(64)
            || !scales.layout().fp16
            || scales.layout().rows < matrix.rows
        {
            return Err(Error::InvalidArgument(
                "ANE stage_int3 surface mismatch".into(),
            ));
        }
        let params = StageInt4Params {
            rows: matrix.rows,
            columns: matrix.columns,
            stride: layout.stride as u32,
            scale_stride: (scales.layout().stride / 2) as u32,
        };
        let enc = batch.encoder();
        enc.set_pipeline(&self.stage_int3);
        bind_buf(enc, matrix.codes, matrix.codes_offset, 0);
        bind_buf(enc, matrix.groups, matrix.groups_offset, 1);
        bind_buf(enc, output.buffer(), 0, 2);
        bind_buf(enc, scales.buffer(), 0, 3);
        bytes(enc, &params, 4);
        dispatch(enc, (matrix.rows.div_ceil(8) as usize, 1), (256, 1));
        batch.record_dispatch();
        Ok(())
    }

    /// Stage a per-row `INT8` matrix (`columns` a multiple of 4) into fp16 `output` (`[rows, columns]`).
    pub fn stage_int8_half(
        &self,
        batch: &mut CommandBatch,
        matrix: crate::projection::Int8Matrix<'_>,
        output: &Surface,
    ) -> crate::Result<()> {
        let layout = output.layout();
        if !layout.fp16
            || layout.rows < matrix.rows
            || layout.width != matrix.columns
            || !matrix.columns.is_multiple_of(4)
        {
            return Err(Error::InvalidArgument(
                "ANE stage_int8_half surface mismatch".into(),
            ));
        }
        let params = StageInt4Params {
            rows: matrix.rows,
            columns: matrix.columns,
            stride: (layout.stride / 2) as u32,
            scale_stride: 0,
        };
        let enc = batch.encoder();
        enc.set_pipeline(&self.stage_int8_half);
        bind_buf(enc, matrix.weights, matrix.weights_offset, 0);
        bind_buf(enc, matrix.scales, matrix.scales_offset, 1);
        bind_buf(enc, output.buffer(), 0, 2);
        bytes(enc, &params, 3);
        dispatch(enc, (matrix.rows.div_ceil(8) as usize, 1), (256, 1));
        batch.record_dispatch();
        Ok(())
    }

    /// Stage an `F32` matrix `[rows, columns]` into per-row int8 `output` and fp16 `scales`.
    pub fn stage_f32(
        &self,
        batch: &mut CommandBatch,
        weights: (&MetalBuffer, usize),
        rows: u32,
        columns: u32,
        output: &Surface,
        scales: &Surface,
    ) -> crate::Result<()> {
        let layout = output.layout();
        if layout.fp16
            || layout.rows < rows
            || layout.width != columns
            || !scales.layout().fp16
            || scales.layout().rows < rows
        {
            return Err(Error::InvalidArgument(
                "ANE stage_f32 surface mismatch".into(),
            ));
        }
        let params = StageInt4Params {
            rows,
            columns,
            stride: layout.stride as u32,
            scale_stride: (scales.layout().stride / 2) as u32,
        };
        let enc = batch.encoder();
        enc.set_pipeline(&self.stage_f32);
        bind_buf(enc, weights.0, weights.1, 0);
        bind_buf(enc, output.buffer(), 0, 1);
        bind_buf(enc, scales.buffer(), 0, 2);
        bytes(enc, &params, 3);
        dispatch(enc, (rows.div_ceil(8) as usize, 1), (256, 1));
        batch.record_dispatch();
        Ok(())
    }

    /// Stage an `F32` bias vector `[rows]` into an `FP16` surface `output` (`[rows, 1]`).
    pub fn stage_bias(
        &self,
        batch: &mut CommandBatch,
        bias: (&MetalBuffer, usize),
        rows: u32,
        output: &Surface,
    ) -> crate::Result<()> {
        let layout = output.layout();
        if !layout.fp16 || layout.rows < rows {
            return Err(Error::InvalidArgument(
                "ANE stage_bias surface mismatch".into(),
            ));
        }
        let params = [rows, (layout.stride / 2) as u32];
        let enc = batch.encoder();
        enc.set_pipeline(&self.stage_bias);
        bind_buf(enc, bias.0, bias.1, 0);
        bind_buf(enc, output.buffer(), 0, 1);
        bytes(enc, &params, 2);
        dispatch(enc, (rows.div_ceil(256) as usize, 1), (256, 1));
        batch.record_dispatch();
        Ok(())
    }

    pub fn join_linear_at(
        &self,
        batch: &mut CommandBatch,
        partial: &Surface,
        scales: &Surface,
        bias: (&MetalBuffer, usize),
        output: (&MetalBuffer, usize),
        status: &MetalBuffer,
        rows: u32,
        tokens: u32,
        mode: u32,
    ) -> crate::Result<()> {
        let layout = partial.layout();
        if tokens == 0
            || !layout.fp16
            || layout.rows < rows
            || output.0.length() < output.1 + tokens as usize * rows as usize * size_of::<f32>()
            || status.length() < size_of::<u32>()
        {
            return Err(Error::InvalidArgument(
                "ANE join_linear buffer mismatch".into(),
            ));
        }
        let params = JoinLinearParams {
            tokens,
            rows,
            ystride: (layout.stride / 2) as u32,
            mode,
        };
        let enc = batch.encoder();
        enc.set_pipeline(&self.join_linear);
        bind_buf(enc, partial.buffer(), 0, 0);
        bind_buf(enc, scales.buffer(), 0, 1);
        bind_buf(enc, bias.0, bias.1, 2);
        bind_buf(enc, output.0, output.1, 3);
        bind_buf(enc, status, 0, 4);
        bytes(enc, &params, 5);
        dispatch(
            enc,
            (tokens.div_ceil(32) as usize, rows.div_ceil(32) as usize),
            (32, 8),
        );
        batch.record_dispatch();
        Ok(())
    }

    /// Join ANE FFN output `partial` (`[width, rows]`) times `scale` into `output` (`[tokens, width]`).
    pub fn join(
        &self,
        batch: &mut CommandBatch,
        partial: &Surface,
        output: &MetalBuffer,
        status: &MetalBuffer,
        width: u32,
        tokens: u32,
        scale: f32,
    ) -> crate::Result<()> {
        let layout = partial.layout();
        if tokens == 0
            || !width.is_multiple_of(32)
            || !layout.fp16
            || layout.rows != width
            || output.length() < tokens as usize * width as usize * size_of::<f32>()
            || status.length() < size_of::<u32>()
        {
            return Err(Error::InvalidArgument("ANE join buffer mismatch".into()));
        }
        let params = JoinParams {
            tokens,
            width,
            ystride: (layout.stride / 2) as u32,
            scale,
        };
        let enc = batch.encoder();
        enc.set_pipeline(&self.join);
        bind_buf(enc, partial.buffer(), 0, 0);
        bind_buf(enc, output, 0, 1);
        bind_buf(enc, status, 0, 2);
        bytes(enc, &params, 3);
        dispatch(
            enc,
            (tokens.div_ceil(32) as usize, (width / 32) as usize),
            (32, 8),
        );
        batch.record_dispatch();
        Ok(())
    }
}
