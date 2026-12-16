//! Metal 24-layer `ViT` + merger encoder (lazily loaded & auto-evicted).

use std::path::Path;
use std::time::Instant;

use yowie_metal::batch::CommandBatch;
use yowie_metal::buffer::MetalBuffer;
use yowie_metal::context::MetalContext;
use yowie_metal::projection::{AnyMatrix, ProjectionKernels};
use yowie_metal::shaders::ShaderLibrary;
use yowie_metal::vision::{Epilogue, Linear, VisionKernels};

use super::mgvb::run_mgvb;
use super::{EncodedImage, MERGER_IN, PATCH_DIM, PreparedImage, VIT_DEPTH, VIT_FFN, VIT_WIDTH};
use crate::Error;
use crate::ane_ffn::{VisionAneOffload, relative_difference};
use crate::artifact::{MappedArtifact, PRGRN_MAGIC};
use crate::model::WIDTH;

// ============================================================================
// Metal Yowie-2B 24-Layer ViT + Merger Encoder (Lazily Loaded & Auto-Evicted!)
// ============================================================================

pub struct VisionEncoder {
    artifact: MappedArtifact,
    vision: VisionKernels,
    proj: ProjectionKernels,
    max_patches: usize,
    patches_buf: MetalBuffer,
    hidden: MetalBuffer,
    normed: MetalBuffer,
    q: MetalBuffer,
    k: MetalBuffer,
    v: MetalBuffer,
    attn_out: MetalBuffer,
    mlp_buf: MetalBuffer,
    merger_mid: MetalBuffer,
    merger_out: MetalBuffer,
}

impl VisionEncoder {
    /// Lazily open Region `"vision"` from a unified `yowie-2b.bin` artifact!
    /// Dropping `VisionEncoder` immediately frees all ~150 MiB of vision weights & scratch buffers.
    pub fn open_region(
        ctx: &MetalContext,
        shaders: &ShaderLibrary,
        artifact_path: &Path,
    ) -> crate::Result<Self> {
        let artifact = MappedArtifact::open_region(ctx, artifact_path, PRGRN_MAGIC, "vision")?;
        Self::from_artifact(ctx, shaders, artifact)
    }

    pub fn from_artifact(
        ctx: &MetalContext,
        shaders: &ShaderLibrary,
        artifact: MappedArtifact,
    ) -> crate::Result<Self> {
        let vision = VisionKernels::new(shaders)?;
        let proj = ProjectionKernels::new(shaders)?;
        let max_patches = 4096_usize; // up to 1024 merged tokens -> MGVB <= 512
        let dev = ctx.device();
        let alloc = |floats: usize| -> crate::Result<MetalBuffer> {
            Ok(MetalBuffer::empty(dev, floats * 4)?)
        };
        Ok(Self {
            artifact,
            vision,
            proj,
            max_patches,
            patches_buf: alloc(max_patches * PATCH_DIM)?,
            hidden: alloc(max_patches * VIT_WIDTH)?,
            normed: alloc(max_patches * VIT_WIDTH)?,
            q: alloc(max_patches * VIT_WIDTH)?,
            k: alloc(max_patches * VIT_WIDTH)?,
            v: alloc(max_patches * VIT_WIDTH)?,
            attn_out: alloc(max_patches * VIT_WIDTH)?,
            mlp_buf: alloc(max_patches * VIT_FFN)?,
            merger_mid: alloc((max_patches / 4) * MERGER_IN)?,
            merger_out: alloc((max_patches / 4) * WIDTH)?,
        })
    }

    fn linear_spec(&self, w_name: &str, b_name: &str) -> crate::Result<Linear<'_>> {
        let wd = self.artifact.descriptor(w_name)?;
        let bd = self.artifact.descriptor(b_name)?;
        Ok(Linear {
            f32: wd.dtype == crate::artifact::TensorDtype::F32,
            weights: &self.artifact.payload_buffer,
            weights_offset: wd.offset,
            bias: &self.artifact.payload_buffer,
            bias_offset: bd.offset,
            rows: wd.shape[0] as u32,
            columns: wd.shape[1] as u32,
        })
    }

    fn run_linear(
        &self,
        batch: &mut CommandBatch,
        w_name: &str,
        b_name: &str,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
        epilogue: Epilogue,
    ) -> crate::Result<()> {
        let wd = self.artifact.descriptor(w_name)?;
        let bd = self.artifact.descriptor(b_name)?;
        match wd.dtype {
            crate::artifact::TensorDtype::Int4G64 => {
                let (AnyMatrix::Int4(mat), _) = self.artifact.matrix(w_name)? else {
                    unreachable!();
                };
                self.vision.int4_gemm_epilogue(
                    batch,
                    mat,
                    (&self.artifact.payload_buffer, bd.offset),
                    input,
                    output,
                    tokens,
                    epilogue,
                );
            }
            crate::artifact::TensorDtype::Int3G64 => {
                let (mat, _) = self.artifact.matrix(w_name)?;
                let tmp_out = if epilogue == Epilogue::Accumulate {
                    if std::ptr::eq(input, &raw const self.attn_out) {
                        &self.normed
                    } else {
                        &self.attn_out
                    }
                } else {
                    output
                };
                self.proj.matmul(batch, mat, input, tmp_out, tokens)?;
                self.vision.bias_epilogue(
                    batch,
                    tmp_out,
                    (&self.artifact.payload_buffer, bd.offset),
                    output,
                    wd.shape[0] as u32,
                    tokens,
                    epilogue,
                );
            }
            _ => {
                let lin = self.linear_spec(w_name, b_name)?;
                self.vision
                    .gemm(batch, lin, input, output, tokens, epilogue);
            }
        }
        Ok(())
    }

    /// Calibrate `VisionAneOffload` against the Metal GPU across 4 `ViT` MLP layers (`tokens` patches),
    /// returning `Ok((gpu_layer_ms, ane_layer_ms, rel_diff))` when the ANE is both accurate (`<= 0.05`)
    /// and strictly faster than the GPU on this chip.
    #[expect(unsafe_code)]
    pub fn calibrate_ane(
        &mut self,
        ctx: &MetalContext,
        offload: &VisionAneOffload,
        tokens: u32,
    ) -> crate::Result<Result<(f64, f64, f32), String>> {
        let calib_layers = 4_usize.min(VIT_DEPTH);
        let rows = (tokens as usize).clamp(64, self.max_patches);
        let rows_u32 = rows as u32;
        let elems = rows * VIT_WIDTH;
        unsafe {
            let src = &mut self.normed.as_mut_slice::<f32>()[..elems];
            for (i, v) in src.iter_mut().enumerate() {
                let x = ((i.wrapping_mul(2_654_435_761) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0;
                *v = x * 0.5;
            }
        }
        let mut ane_s = f64::INFINITY;
        let mut gpu_s = f64::INFINITY;
        for _ in 0..2 {
            self.hidden.clear();
            offload.reset_status();
            let t0 = Instant::now();
            let mut batch = CommandBatch::new(ctx)?;
            if !offload.stage_layer(&mut batch, &self.artifact, 0, 0)? {
                return Ok(Err("vision MLP tensors unsupported on ANE".into()));
            }
            for layer in 0..calib_layers {
                let next = (layer + 1 < calib_layers).then_some(layer + 1);
                if !offload.encode_layer_mlp(
                    &mut batch,
                    &self.artifact,
                    layer,
                    next,
                    &self.normed,
                    &self.hidden,
                    rows_u32,
                )? {
                    return Ok(Err("vision ANE dispatch skipped".into()));
                }
            }
            batch.commit_and_wait()?;
            if !offload.finish_and_check() {
                return Ok(Err("vision ANE evaluation failed".into()));
            }
            ane_s = ane_s.min(t0.elapsed().as_secs_f64());

            self.q.clear();
            let t1 = Instant::now();
            let mut batch = CommandBatch::new(ctx)?;
            for layer in 0..calib_layers {
                let p = format!("model.visual.blocks.{layer}");
                self.run_linear(
                    &mut batch,
                    &format!("{p}.mlp.linear_fc1.weight"),
                    &format!("{p}.mlp.linear_fc1.bias"),
                    &self.normed,
                    &self.mlp_buf,
                    rows_u32,
                    Epilogue::GeluTanh,
                )?;
                self.run_linear(
                    &mut batch,
                    &format!("{p}.mlp.linear_fc2.weight"),
                    &format!("{p}.mlp.linear_fc2.bias"),
                    &self.mlp_buf,
                    &self.q,
                    rows_u32,
                    Epilogue::Accumulate,
                )?;
            }
            batch.commit_and_wait()?;
            gpu_s = gpu_s.min(t1.elapsed().as_secs_f64());
        }
        let (gpu, ane) = unsafe {
            (
                &self.q.as_slice::<f32>()[..elems],
                &self.hidden.as_slice::<f32>()[..elems],
            )
        };
        let err = relative_difference(gpu, ane);
        let gpu_ms = gpu_s * 1e3 / calib_layers as f64;
        let ane_ms = ane_s * 1e3 / calib_layers as f64;
        if err.is_nan() || err > 0.05 {
            return Ok(Err(format!("vision ANE rel_diff {err:.4} > 0.05")));
        }
        if ane_s >= gpu_s {
            return Ok(Err(format!(
                "GPU faster for vision MLP ({gpu_ms:.2} ms vs ANE {ane_ms:.2} ms, rel_diff={err:.4})"
            )));
        }
        Ok(Ok((gpu_ms, ane_ms, err as f32)))
    }

    /// Encode one `PreparedImage` through Yowie-2B 24L `ViT` + 2×2 Merger + MGVB (`<= 512` tokens).
    pub fn encode(
        &mut self,
        ctx: &MetalContext,
        image: &PreparedImage,
    ) -> crate::Result<EncodedImage> {
        self.encode_with_ane(ctx, image, None)
    }

    /// Encode one `PreparedImage` through Yowie-2B 24L `ViT` + 2×2 Merger + MGVB (`<= 512` tokens),
    /// optionally offloading the 24 `ViT` MLP blocks to `VisionAneOffload`.
    #[expect(unsafe_code)]
    pub fn encode_with_ane(
        &mut self,
        ctx: &MetalContext,
        image: &PreparedImage,
        vision_ane: Option<&VisionAneOffload>,
    ) -> crate::Result<EncodedImage> {
        let count = image.num_patches();
        if count > self.max_patches {
            return Err(Error::InvalidArgument(format!(
                "image has {count} patches, max {}",
                self.max_patches
            )));
        }
        unsafe {
            self.patches_buf.as_mut_slice::<f32>()[..image.patches.len()]
                .copy_from_slice(&image.patches);
        }

        let tokens = count as u32;
        let mut batch = CommandBatch::new(ctx)?;
        let use_ane = if let Some(offload) = vision_ane.filter(|_| tokens >= 64) {
            offload.reset_status();
            offload.stage_layer(&mut batch, &self.artifact, 0, 0)?
        } else {
            false
        };

        // 1. Patch embedding (`[1024, 1536]`) + 48×48 bilinear pos_embed
        self.run_linear(
            &mut batch,
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            &self.patches_buf,
            &self.hidden,
            tokens,
            Epilogue::Store,
        )?;
        let pos_d = self.artifact.descriptor("model.visual.pos_embed.weight")?;
        self.vision.add_positions_bf16(
            &mut batch,
            &self.hidden,
            (&self.artifact.payload_buffer, pos_d.offset),
            image.grid_h as u32,
            image.grid_w as u32,
        );

        // 2. 24 Yowie-2B ViT blocks (LayerNorm -> Q/K/V -> 2D Axial RoPE -> FlashAttn -> Proj -> MLP)
        for layer in 0..VIT_DEPTH {
            let p = format!("model.visual.blocks.{layer}");
            let (nw1, nb1) = (
                self.artifact.descriptor(&format!("{p}.norm1.weight"))?,
                self.artifact.descriptor(&format!("{p}.norm1.bias"))?,
            );
            self.vision.layernorm(
                &mut batch,
                &self.hidden,
                (&self.artifact.payload_buffer, nw1.offset),
                (&self.artifact.payload_buffer, nb1.offset),
                &self.normed,
                VIT_WIDTH as u32,
                tokens,
                1e-6,
            );

            // Split QKV (`[3072, 1024]` -> 3 × `[1024, 1024]`) via fused INT4 or generic slices!
            let qkv_w = format!("{p}.attn.qkv.weight");
            let qkv_b = format!("{p}.attn.qkv.bias");
            let qkv_bd = self.artifact.descriptor(&qkv_b)?;
            let b_stride = VIT_WIDTH * 4;
            let (qkv_mat, _) = self.artifact.matrix(&qkv_w)?;
            match qkv_mat {
                AnyMatrix::Int4(m) => {
                    let AnyMatrix::Int4(qm) = AnyMatrix::Int4(m).slice_rows(0, VIT_WIDTH as u32)
                    else {
                        unreachable!()
                    };
                    let AnyMatrix::Int4(km) =
                        AnyMatrix::Int4(m).slice_rows(VIT_WIDTH as u32, VIT_WIDTH as u32)
                    else {
                        unreachable!()
                    };
                    let AnyMatrix::Int4(vm) =
                        AnyMatrix::Int4(m).slice_rows(2 * VIT_WIDTH as u32, VIT_WIDTH as u32)
                    else {
                        unreachable!()
                    };
                    self.vision.int4_qkv_bias(
                        &mut batch,
                        qm,
                        (&self.artifact.payload_buffer, qkv_bd.offset),
                        km,
                        (&self.artifact.payload_buffer, qkv_bd.offset + b_stride),
                        vm,
                        (&self.artifact.payload_buffer, qkv_bd.offset + 2 * b_stride),
                        &self.normed,
                        &self.q,
                        &self.k,
                        &self.v,
                        tokens,
                    );
                }
                _ => {
                    for (idx, dst) in [(&self.q, 0), (&self.k, 1), (&self.v, 2)] {
                        let slice =
                            qkv_mat.slice_rows(idx_u32(dst) * VIT_WIDTH as u32, VIT_WIDTH as u32);
                        self.proj
                            .matmul(&mut batch, slice, &self.normed, idx, tokens)?;
                        self.vision.bias_epilogue(
                            &mut batch,
                            idx,
                            (
                                &self.artifact.payload_buffer,
                                qkv_bd.offset + dst * b_stride,
                            ),
                            idx,
                            VIT_WIDTH as u32,
                            tokens,
                            Epilogue::Store,
                        );
                    }
                }
            }

            // 2D Axial Vision RoPE + Bidirectional FlashAttention
            self.vision.vision_rope(
                &mut batch,
                &self.q,
                &self.k,
                image.grid_h as u32,
                image.grid_w as u32,
            );
            self.vision.attention(
                &mut batch,
                &self.q,
                &self.k,
                &self.v,
                &self.attn_out,
                tokens,
                0,
            );

            // Output projection + residual
            self.run_linear(
                &mut batch,
                &format!("{p}.attn.proj.weight"),
                &format!("{p}.attn.proj.bias"),
                &self.attn_out,
                &self.hidden,
                tokens,
                Epilogue::Accumulate,
            )?;

            // MLP (`norm2 -> fc1 (gelu_tanh) -> fc2 + residual`)
            let (nw2, nb2) = (
                self.artifact.descriptor(&format!("{p}.norm2.weight"))?,
                self.artifact.descriptor(&format!("{p}.norm2.bias"))?,
            );
            self.vision.layernorm(
                &mut batch,
                &self.hidden,
                (&self.artifact.payload_buffer, nw2.offset),
                (&self.artifact.payload_buffer, nb2.offset),
                &self.normed,
                VIT_WIDTH as u32,
                tokens,
                1e-6,
            );
            let ran_ane = if use_ane && let Some(offload) = vision_ane {
                offload.encode_layer_mlp(
                    &mut batch,
                    &self.artifact,
                    layer,
                    (layer + 1 < VIT_DEPTH).then_some(layer + 1),
                    &self.normed,
                    &self.hidden,
                    tokens,
                )?
            } else {
                false
            };
            if !ran_ane {
                self.run_linear(
                    &mut batch,
                    &format!("{p}.mlp.linear_fc1.weight"),
                    &format!("{p}.mlp.linear_fc1.bias"),
                    &self.normed,
                    &self.mlp_buf,
                    tokens,
                    Epilogue::GeluTanh,
                )?;
                self.run_linear(
                    &mut batch,
                    &format!("{p}.mlp.linear_fc2.weight"),
                    &format!("{p}.mlp.linear_fc2.bias"),
                    &self.mlp_buf,
                    &self.hidden,
                    tokens,
                    Epilogue::Accumulate,
                )?;
            }
        }

        // 3. Merger (`LayerNorm(1024)` per patch -> already in 2×2 spatial-merge block order -> `[N/4, 4096]`)
        let (mnw, mnb) = (
            self.artifact
                .descriptor("model.visual.merger.norm.weight")?,
            self.artifact.descriptor("model.visual.merger.norm.bias")?,
        );
        self.vision.layernorm(
            &mut batch,
            &self.hidden,
            (&self.artifact.payload_buffer, mnw.offset),
            (&self.artifact.payload_buffer, mnb.offset),
            &self.normed,
            VIT_WIDTH as u32,
            tokens,
            1e-6,
        );
        let merged_tokens = (count / 4) as u32;
        self.run_linear(
            &mut batch,
            "model.visual.merger.linear_fc1.weight",
            "model.visual.merger.linear_fc1.bias",
            &self.normed,
            &self.merger_mid,
            merged_tokens,
            Epilogue::GeluErf,
        )?;
        self.run_linear(
            &mut batch,
            "model.visual.merger.linear_fc2.weight",
            "model.visual.merger.linear_fc2.bias",
            &self.merger_mid,
            &self.merger_out,
            merged_tokens,
            Epilogue::Store,
        )?;
        batch.commit_and_wait()?;
        if use_ane
            && let Some(offload) = vision_ane
            && !offload.finish_and_check()
        {
            return self.encode_with_ane(ctx, image, None);
        }

        let native_len = (merged_tokens as usize) * WIDTH;
        let native = unsafe { self.merger_out.as_slice::<f32>()[..native_len].to_vec() };

        // 4. True MGVB (`<= 512` tokens with exact G/R/F positions)
        run_mgvb(&self.artifact, &native, image.merged_h(), image.merged_w())
    }
}

const fn idx_u32(v: usize) -> u32 {
    v as u32
}
