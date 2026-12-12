//! `Yowie-2B` Vision Tower + True Multi-Granularity Visual Bottleneck (`MGVB`):
//! - Yowie-2B 24-layer `ViT` (`width = 1024`, `16 × 64` heads, `ffn = 4096`, `gelu_tanh`, 2D Axial `RoPE`,
//!   `48 × 48` bilinear `pos_embed` with `align_corners = true`, `patch = 16`, `spatial_merge = 2`)
//! - 2×2 Spatial Merger (`LayerNorm(1024)` -> `[N/4, 4096]` -> `fc1(4096→4096, gelu_erf)` -> `fc2(4096→2048)`)
//! - True `MGVB` (`≤ 512` tokens: `8` global + `64` region + `440` fine) for `Yowie-2B`
//! - 3D M-RoPE position builder (`[t, h, w, 0]`) for `NanoOps::prepare_attention(Rope::Canvas)`

use std::path::Path;
use std::time::Instant;

use image::GenericImageView as _;
use image::imageops::FilterType;
use nano_metal::batch::CommandBatch;
use nano_metal::buffer::MetalBuffer;
use nano_metal::context::MetalContext;
use nano_metal::projection::{AnyMatrix, ProjectionKernels};
use nano_metal::shaders::ShaderLibrary;
use nano_metal::vision::{Epilogue, Linear, VISION_WIDTH, VisionKernels};

use crate::Error;
use crate::ane_ffn::{VisionAneOffload, relative_difference};
use crate::artifact::{MappedArtifact, PRGRN_MAGIC};
use crate::model::WIDTH;

pub const PATCH_SIZE: usize = 16;
pub const SPATIAL_MERGE: usize = 2;
pub const TEMPORAL_PATCH: usize = 2;
pub const PATCH_ALIGN: usize = PATCH_SIZE * SPATIAL_MERGE; // 32 px
pub const PATCH_DIM: usize = 3 * TEMPORAL_PATCH * PATCH_SIZE * PATCH_SIZE; // 1536
pub const VIT_DEPTH: usize = 24;
pub const VIT_WIDTH: usize = VISION_WIDTH as usize; // 1024
pub const VIT_FFN: usize = 4096;
pub const MERGER_IN: usize = VIT_WIDTH * SPATIAL_MERGE * SPATIAL_MERGE; // 4096
pub const MGVB_BUDGET: usize = 512;
pub const MGVB_GLOBAL: usize = 8;
pub const MGVB_REGION: usize = 64;
pub const MGVB_FINE: usize = MGVB_BUDGET - MGVB_GLOBAL - MGVB_REGION; // 440
pub const MGVB_ADAPTER_DIM: usize = 512;
pub const MGVB_GLOBAL_HEADS: usize = 8;

/// Special token IDs from `Yowie-2B` `config.json`.
pub const VISION_START_ID: u32 = 248_053;
pub const VISION_END_ID: u32 = 248_054;
pub const IMAGE_TOKEN_ID: u32 = 248_056;
pub const VIDEO_TOKEN_ID: u32 = 248_057;
pub const NEWLINE_ID: u32 = 198;

/// Preprocessed image ready for Yowie-2B `ViT` encoding (`2×2` spatial-merge block patch order).
#[derive(Clone, Debug)]
pub struct PreparedImage {
    /// Patch grid height (divisible by `SPATIAL_MERGE = 2`).
    pub grid_h: usize,
    /// Patch grid width (divisible by `SPATIAL_MERGE = 2`).
    pub grid_w: usize,
    /// Flattened patches `[grid_h * grid_w, 1536]` in `2×2` spatial-merge block order,
    /// layout `[C=3, T=2, Kh=16, Kw=16]`, normalized `(px / 255.0 - 0.5) / 0.5`.
    pub patches: Vec<f32>,
}

impl PreparedImage {
    #[must_use]
    pub const fn num_patches(&self) -> usize {
        self.grid_h * self.grid_w
    }

    #[must_use]
    pub const fn merged_h(&self) -> usize {
        self.grid_h / SPATIAL_MERGE
    }

    #[must_use]
    pub const fn merged_w(&self) -> usize {
        self.grid_w / SPATIAL_MERGE
    }

    #[must_use]
    pub const fn native_tokens(&self) -> usize {
        self.merged_h() * self.merged_w()
    }

    /// Decode and smart-resize an image from raw bytes (PNG/JPEG/WebP), matching `Yowie-2B`'s
    /// `prepare_model_image` + Yowie-2B `16×16` patcher (`max_pixels` capped for fast on-device `ViT`).
    pub fn from_bytes(bytes: &[u8], max_long_edge: usize) -> crate::Result<Self> {
        // Internal decode safety bounds (dimension/alloc ceilings), applied before any
        // resize; the model patch geometry below still caps the encoded grid.
        let format = image::guess_format(bytes)
            .map_err(|e| Error::InvalidArgument(format!("image decode failed: {e}")))?;
        let mut reader = image::ImageReader::with_format(std::io::Cursor::new(bytes), format);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(16_384);
        limits.max_image_height = Some(16_384);
        limits.max_alloc = Some(512 << 20);
        reader.limits(limits);
        let img = reader
            .decode()
            .map_err(|e| Error::InvalidArgument(format!("image decode failed: {e}")))?;
        let (orig_w, orig_h) = img.dimensions();
        let (orig_w, orig_h) = (orig_w.max(1) as usize, orig_h.max(1) as usize);

        // 1. Scale down to `max_long_edge` (default 1024–1500) and cap total patches <= 4096 (1024 merged).
        let cap_edge = if max_long_edge == 0 {
            1024
        } else {
            max_long_edge
        };
        let scale_edge = (cap_edge as f64 / orig_w.max(orig_h) as f64).min(1.0);
        let mut tw = ((orig_w as f64 * scale_edge).round() as usize).max(PATCH_ALIGN);
        let mut th = ((orig_h as f64 * scale_edge).round() as usize).max(PATCH_ALIGN);

        // Cap area at `4096 * 16 * 16` = 1,048,576 px (1024 merged tokens -> MGVB compresses to 512)
        // so even huge 4K invoices encode cleanly on 4 GB iPhone SE 3!
        let max_px = 4096.0 * (PATCH_SIZE * PATCH_SIZE) as f64;
        if (tw * th) as f64 > max_px {
            let s = (max_px / (tw * th) as f64).sqrt();
            tw = ((tw as f64 * s).floor() as usize).max(PATCH_ALIGN);
            th = ((th as f64 * s).floor() as usize).max(PATCH_ALIGN);
        }

        // Round to nearest multiple of 32 (`PATCH_SIZE * SPATIAL_MERGE`).
        let rw = ((tw + PATCH_ALIGN / 2) / PATCH_ALIGN).max(1) * PATCH_ALIGN;
        let rh = ((th + PATCH_ALIGN / 2) / PATCH_ALIGN).max(1) * PATCH_ALIGN;
        let rgb = if rw == orig_w && rh == orig_h {
            // Already at target size: skip the identity CatmullRom resample and its copy.
            match img {
                image::DynamicImage::ImageRgb8(buf) => buf,
                other => other.to_rgb8(),
            }
        } else {
            img.resize_exact(rw as u32, rh as u32, FilterType::CatmullRom)
                .to_rgb8()
        };

        let grid_h = rh / PATCH_SIZE;
        let grid_w = rw / PATCH_SIZE;
        let blocks_h = grid_h / SPATIAL_MERGE;
        let blocks_w = grid_w / SPATIAL_MERGE;
        let total_patches = grid_h * grid_w;
        let mut patches = vec![0.0_f32; total_patches * PATCH_DIM];

        let raw = rgb.as_raw();
        let inv1275 = 1.0_f32 / 127.5_f32;
        let mut patch_idx = 0_usize;
        for bh in 0..blocks_h {
            for bw in 0..blocks_w {
                for ih in 0..SPATIAL_MERGE {
                    for iw in 0..SPATIAL_MERGE {
                        let py = (bh * SPATIAL_MERGE + ih) * PATCH_SIZE;
                        let px = (bw * SPATIAL_MERGE + iw) * PATCH_SIZE;
                        let dst = &mut patches[patch_idx * PATCH_DIM..(patch_idx + 1) * PATCH_DIM];
                        // Layout matches PyTorch `Conv3d` weight `[1024, C=3, T=2, Kh=16, Kw=16]`
                        for y in 0..PATCH_SIZE {
                            let row_off = ((py + y) * rw + px) * 3;
                            for x in 0..PATCH_SIZE {
                                let p_off = row_off + x * 3;
                                let r = f32::from(raw[p_off]).mul_add(inv1275, -1.0);
                                let g = f32::from(raw[p_off + 1]).mul_add(inv1275, -1.0);
                                let b = f32::from(raw[p_off + 2]).mul_add(inv1275, -1.0);
                                let k = y * PATCH_SIZE + x;
                                // C=0, T=0 & T=1
                                dst[k] = r;
                                dst[256 + k] = r;
                                // C=1, T=0 & T=1
                                dst[512 + k] = g;
                                dst[768 + k] = g;
                                // C=2, T=0 & T=1
                                dst[1024 + k] = b;
                                dst[1280 + k] = b;
                            }
                        }
                        patch_idx += 1;
                    }
                }
            }
        }

        Ok(Self {
            grid_h,
            grid_w,
            patches,
        })
    }
}

/// Encoded visual tokens (`[token_count, WIDTH=2048]`) + their 3D `(t, h, w)` coordinates.
#[derive(Clone, Debug)]
pub struct EncodedImage {
    pub token_count: usize,
    pub embeddings: Vec<f32>,
    /// Per-token `(t, h, w)` grid coordinates (either native or MGVB-compressed).
    pub positions: Vec<[u32; 3]>,
}

/// Compute 3D M-RoPE `[t, h, w, 0]` positions for a multimodal token sequence.
///
/// Handles `<|vision_start|> <|image_pad|>... <|vision_end|>` spans and returns
/// `(flat_positions_4xN, rope_delta)` for `NanoOps::prepare_attention(Rope::Canvas)`.
#[must_use]
pub fn compute_mrope_positions(token_ids: &[u32], images: &[EncodedImage]) -> (Vec<u32>, i32) {
    let total_tokens = token_ids.len();
    let mut pos = Vec::with_capacity(total_tokens * 4);
    let mut cur_pos = 0_u32;
    let mut img_idx = 0_usize;
    let mut cursor = 0_usize;
    while cursor < total_tokens {
        if token_ids[cursor] == IMAGE_TOKEN_ID && img_idx < images.len() {
            let img = &images[img_idx];
            let count = img.token_count;
            let mut max_coord = 0_u32;
            for offset in 0..count {
                if cursor + offset >= total_tokens {
                    break;
                }
                let [pt, ph, pw] = img.positions[offset];
                pos.extend_from_slice(&[cur_pos + pt, cur_pos + ph, cur_pos + pw, 0]);
                max_coord = max_coord.max(pt).max(ph).max(pw);
            }
            cur_pos += max_coord + 1;
            cursor += count;
            img_idx += 1;
        } else {
            pos.extend_from_slice(&[cur_pos, cur_pos, cur_pos, 0]);
            cur_pos += 1;
            cursor += 1;
        }
    }
    let rope_delta = (i64::from(cur_pos) - total_tokens.cast_signed() as i64) as i32;
    (pos, rope_delta)
}

// ============================================================================
// Yowie-2B MGVB Spatial Partitioning & Compression
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SpatialCell {
    temporal: usize,
    top: usize,
    left: usize,
    bottom: usize,
    right: usize,
}

impl SpatialCell {
    const fn height(self) -> usize {
        self.bottom - self.top
    }
    const fn width(self) -> usize {
        self.right - self.left
    }
    const fn area(self) -> usize {
        self.height() * self.width()
    }
}

fn partition_spatial_grid(
    temporal: usize,
    height: usize,
    width: usize,
    cell_count: usize,
) -> Vec<SpatialCell> {
    let mut cells: Vec<SpatialCell> = (0..temporal)
        .map(|t| SpatialCell {
            temporal: t,
            top: 0,
            left: 0,
            bottom: height,
            right: width,
        })
        .collect();
    while cells.len() < cell_count {
        let mut best: Option<(usize, usize, isize, usize)> = None;
        for (idx, c) in cells.iter().enumerate() {
            if c.area() > 1 {
                let key = (c.area(), c.height().max(c.width()), -idx.cast_signed(), idx);
                if best.is_none_or(|b| key > b) {
                    best = Some(key);
                }
            }
        }
        let Some((_, _, _, split_idx)) = best else {
            break;
        };
        let c = cells.remove(split_idx);
        if c.width() >= c.height() && c.width() > 1 {
            let mid = c.left + c.width() / 2;
            cells.push(SpatialCell {
                temporal: c.temporal,
                top: c.top,
                left: c.left,
                bottom: c.bottom,
                right: mid,
            });
            cells.push(SpatialCell {
                temporal: c.temporal,
                top: c.top,
                left: mid,
                bottom: c.bottom,
                right: c.right,
            });
        } else {
            let mid = c.top + c.height() / 2;
            cells.push(SpatialCell {
                temporal: c.temporal,
                top: c.top,
                left: c.left,
                bottom: mid,
                right: c.right,
            });
            cells.push(SpatialCell {
                temporal: c.temporal,
                top: mid,
                left: c.left,
                bottom: c.bottom,
                right: c.right,
            });
        }
    }
    cells.sort();
    cells
}

fn native_positions(height: usize, width: usize) -> Vec<[u32; 3]> {
    let mut out = Vec::with_capacity(height * width);
    for h in 0..height {
        for w in 0..width {
            out.push([0, h as u32, w as u32]);
        }
    }
    out
}

fn read_f32_tensor(artifact: &MappedArtifact, name: &str) -> crate::Result<Vec<f32>> {
    let d = artifact.descriptor(name)?;
    let elem_size = match d.dtype {
        crate::artifact::TensorDtype::F32 => 4_usize,
        crate::artifact::TensorDtype::Bf16 => 2,
        _ => {
            return Err(Error::InvalidFormat(format!(
                "MGVB tensor {name} must be F32 or BF16"
            )));
        }
    };
    let n = d.shape[0].checked_mul(d.shape[1]).ok_or_else(|| {
        Error::InvalidFormat(format!("MGVB tensor {name} shape product overflows"))
    })?;
    let expected_bytes = n
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidFormat(format!("MGVB tensor {name} byte size overflows")))?;
    let end = d
        .offset
        .checked_add(d.length)
        .ok_or_else(|| Error::InvalidFormat(format!("MGVB tensor {name} range overflows")))?;
    #[expect(unsafe_code)]
    let bytes = unsafe {
        artifact
            .payload_buffer
            .as_slice::<u8>()
            .get(d.offset..end)
            .ok_or_else(|| {
                Error::InvalidFormat(format!("MGVB tensor {name} out of payload bounds"))
            })?
    };
    if bytes.len() != expected_bytes {
        return Err(Error::InvalidFormat(format!(
            "MGVB tensor {name} holds {} bytes, expected {expected_bytes} for shape {:?}",
            bytes.len(),
            d.shape
        )));
    }
    match d.dtype {
        crate::artifact::TensorDtype::F32 => {
            let mut out = Vec::with_capacity(n);
            for &c in bytes.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(c));
            }
            Ok(out)
        }
        crate::artifact::TensorDtype::Bf16 => {
            let mut out = Vec::with_capacity(n);
            for &c in bytes.as_chunks::<2>().0 {
                let u = u32::from(u16::from_le_bytes(c)) << 16;
                out.push(f32::from_bits(u));
            }
            Ok(out)
        }
        _ => unreachable!("dtype checked above"),
    }
}

/// Read an F32/BF16 tensor and require exactly `expected_elems` elements, so a short
/// or oversized MGVB tensor fails here instead of panicking mid-matmul.
fn read_f32_tensor_expected(
    artifact: &MappedArtifact,
    name: &str,
    expected_elems: usize,
) -> crate::Result<Vec<f32>> {
    let d = artifact.descriptor(name)?;
    crate::artifact::validate_tensor_descriptor(name, d)?;
    let elems = d.shape[0].checked_mul(d.shape[1]).ok_or_else(|| {
        Error::InvalidFormat(format!("MGVB tensor {name} shape product overflows"))
    })?;
    if elems != expected_elems {
        return Err(Error::InvalidFormat(format!(
            "MGVB tensor {name} shape {:?} holds {elems} elements, expected {expected_elems}",
            d.shape
        )));
    }
    read_f32_tensor(artifact, name)
}

fn matmul_row_major(x: &[f32], rows: usize, k: usize, w: &[f32], out_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let yr = &mut y[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &w[o * k..(o + 1) * k];
            let mut acc = 0.0_f32;
            for i in 0..k {
                acc = xr[i].mul_add(wr[i], acc);
            }
            yr[o] = acc;
        }
    }
    y
}

fn rmsnorm_rows(x: &[f32], rows: usize, dim: usize, weight: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let ss: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv = (ss + 1e-6_f32).sqrt().recip();
        let yr = &mut y[r * dim..(r + 1) * dim];
        for i in 0..dim {
            yr[i] = xr[i] * inv * weight[i];
        }
    }
    y
}

fn layernorm_rows(x: &[f32], rows: usize, dim: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mean = xr.iter().sum::<f32>() / (dim as f32);
        let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
        let inv = (var + 1e-5_f32).sqrt().recip();
        let yr = &mut y[r * dim..(r + 1) * dim];
        for i in 0..dim {
            yr[i] = ((xr[i] - mean) * inv).mul_add(w[i], b[i]);
        }
    }
    y
}

fn gelu_erf_f32(x: f32) -> f32 {
    let z = (x.abs() * std::f32::consts::FRAC_1_SQRT_2).min(8.0);
    let t = 1.0 / 0.327_591_1_f32.mul_add(z, 1.0);
    let p = t.mul_add(1.061_405_4, -1.453_152);
    let p = t.mul_add(p, 1.421_413_7);
    let p = t.mul_add(p, -0.284_496_74);
    let poly = t * t.mul_add(p, 0.254_829_6);
    let erf_z = poly.mul_add(-(-z * z).exp(), 1.0);
    0.5 * x * (1.0 + if x < 0.0 { -erf_z } else { erf_z })
}

fn apply_adapter_residual(
    artifact: &MappedArtifact,
    prefix: &str,
    adapter_tokens: &[f32],
    count: usize,
) -> crate::Result<Vec<f32>> {
    let nw =
        read_f32_tensor_expected(artifact, &format!("{prefix}.norm.weight"), MGVB_ADAPTER_DIM)?;
    let nb = read_f32_tensor_expected(artifact, &format!("{prefix}.norm.bias"), MGVB_ADAPTER_DIM)?;
    let fc1 = read_f32_tensor_expected(
        artifact,
        &format!("{prefix}.fc1.weight"),
        MGVB_ADAPTER_DIM * 2 * MGVB_ADAPTER_DIM,
    )?;
    let fc2 = read_f32_tensor_expected(
        artifact,
        &format!("{prefix}.fc2.weight"),
        WIDTH * MGVB_ADAPTER_DIM * 2,
    )?;
    let normed = layernorm_rows(adapter_tokens, count, MGVB_ADAPTER_DIM, &nw, &nb);
    let mut h = matmul_row_major(&normed, count, MGVB_ADAPTER_DIM, &fc1, MGVB_ADAPTER_DIM * 2);
    for v in &mut h {
        *v = gelu_erf_f32(*v);
    }
    Ok(matmul_row_major(
        &h,
        count,
        MGVB_ADAPTER_DIM * 2,
        &fc2,
        WIDTH,
    ))
}

fn run_mgvb(
    artifact: &MappedArtifact,
    native: &[f32],
    height: usize,
    width: usize,
) -> crate::Result<EncodedImage> {
    if height == 0 || width == 0 {
        return Err(Error::InvalidArgument("image grid is empty".into()));
    }
    let n = height
        .checked_mul(width)
        .ok_or_else(|| Error::InvalidArgument("image grid overflows".into()))?;
    let expected_native = n
        .checked_mul(WIDTH)
        .ok_or_else(|| Error::InvalidArgument("image grid overflows".into()))?;
    if native.len() != expected_native {
        return Err(Error::InvalidFormat(format!(
            "MGVB native embeddings hold {} elements, expected {expected_native} for {height}x{width} grid",
            native.len()
        )));
    }
    if !artifact
        .header
        .tensors
        .contains_key("unimodel.mgvb.input_norm.weight")
    {
        return Ok(EncodedImage {
            token_count: n,
            embeddings: native[..n * WIDTH].to_vec(),
            positions: native_positions(height, width),
        });
    }
    if n <= MGVB_BUDGET {
        return Ok(EncodedImage {
            token_count: n,
            embeddings: native[..n * WIDTH].to_vec(),
            positions: native_positions(height, width),
        });
    }

    let in_norm_w = read_f32_tensor_expected(artifact, "unimodel.mgvb.input_norm.weight", WIDTH)?;
    let in_proj = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.input_proj.weight",
        MGVB_ADAPTER_DIM * WIDTH,
    )?;
    let null_q = read_f32_tensor_expected(artifact, "unimodel.mgvb.null_query", MGVB_ADAPTER_DIM)?;

    let normed = rmsnorm_rows(native, n, WIDTH, &in_norm_w);
    let adapter = matmul_row_major(&normed, n, WIDTH, &in_proj, MGVB_ADAPTER_DIM);

    let mut norm_coords = vec![0.0_f32; n * 4];
    let dh = (height.saturating_sub(1)).max(1) as f32;
    let dw = (width.saturating_sub(1)).max(1) as f32;
    let area = 1.0 / (n.max(1) as f32);
    for h in 0..height {
        for w in 0..width {
            let idx = (h * width + w) * 4;
            norm_coords[idx] = 0.0;
            norm_coords[idx + 1] = h as f32 / dh;
            norm_coords[idx + 2] = w as f32 / dw;
            norm_coords[idx + 3] = area;
        }
    }

    // 1. Global branch (`8` multi-head cross-attention tokens)
    let g_queries = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.global_queries",
        MGVB_GLOBAL * MGVB_ADAPTER_DIM,
    )?;
    let g_qcond = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.global_query_condition.weight",
        MGVB_ADAPTER_DIM * MGVB_ADAPTER_DIM,
    )?;
    let g_key_w = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.global_key.weight",
        MGVB_ADAPTER_DIM * MGVB_ADAPTER_DIM,
    )?;
    let g_val_w = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.global_value.weight",
        MGVB_ADAPTER_DIM * MGVB_ADAPTER_DIM,
    )?;

    let q_delta = matmul_row_major(&null_q, 1, MGVB_ADAPTER_DIM, &g_qcond, MGVB_ADAPTER_DIM);
    let mut cond_q = g_queries;
    for g in 0..MGVB_GLOBAL {
        for d in 0..MGVB_ADAPTER_DIM {
            cond_q[g * MGVB_ADAPTER_DIM + d] += q_delta[d];
        }
    }
    let gk = matmul_row_major(&adapter, n, MGVB_ADAPTER_DIM, &g_key_w, MGVB_ADAPTER_DIM);
    let gv = matmul_row_major(&adapter, n, MGVB_ADAPTER_DIM, &g_val_w, MGVB_ADAPTER_DIM);

    let hd = MGVB_ADAPTER_DIM / MGVB_GLOBAL_HEADS;
    let inv_sqrt_hd = (hd as f32).sqrt().recip();
    let mut global_native = vec![0.0_f32; MGVB_GLOBAL * WIDTH];
    let mut global_adapter = vec![0.0_f32; MGVB_GLOBAL * MGVB_ADAPTER_DIM];

    for g in 0..MGVB_GLOBAL {
        let mut avg_w = vec![0.0_f32; n];
        for h in 0..MGVB_GLOBAL_HEADS {
            let q_off = g * MGVB_ADAPTER_DIM + h * hd;
            let mut logits = vec![0.0_f32; n];
            let mut mx = f32::NEG_INFINITY;
            for i in 0..n {
                let k_off = i * MGVB_ADAPTER_DIM + h * hd;
                let mut dot = 0.0_f32;
                for d in 0..hd {
                    dot = cond_q[q_off + d].mul_add(gk[k_off + d], dot);
                }
                let s = dot * inv_sqrt_hd;
                logits[i] = s;
                mx = mx.max(s);
            }
            let mut sum = 0.0_f32;
            for l in &mut logits {
                *l = (*l - mx).exp();
                sum += *l;
            }
            let inv_s = 1.0 / sum;
            let out_off = g * MGVB_ADAPTER_DIM + h * hd;
            for i in 0..n {
                let w = logits[i] * inv_s;
                avg_w[i] += w / (MGVB_GLOBAL_HEADS as f32);
                let v_off = i * MGVB_ADAPTER_DIM + h * hd;
                for d in 0..hd {
                    global_adapter[out_off + d] =
                        w.mul_add(gv[v_off + d], global_adapter[out_off + d]);
                }
            }
        }
        let dst = &mut global_native[g * WIDTH..(g + 1) * WIDTH];
        for i in 0..n {
            let w = avg_w[i];
            let src = &native[i * WIDTH..(i + 1) * WIDTH];
            for d in 0..WIDTH {
                dst[d] = w.mul_add(src[d], dst[d]);
            }
        }
    }
    let g_res = apply_adapter_residual(
        artifact,
        "unimodel.mgvb.global_residual",
        &global_adapter,
        MGVB_GLOBAL,
    )?;
    for i in 0..global_native.len() {
        global_native[i] += g_res[i];
    }

    // 2 & 3. Region (`64`, halo=1) & Fine (`440`, halo=0) segment-softmax branches
    let run_segment_branch =
        |prefix: &str, cells: &[SpatialCell], halo: usize| -> crate::Result<Vec<f32>> {
            let val_w = read_f32_tensor_expected(
                artifact,
                &format!("{prefix}_value.weight"),
                MGVB_ADAPTER_DIM * MGVB_ADAPTER_DIM,
            )?;
            let qry_w = read_f32_tensor_expected(
                artifact,
                &format!("{prefix}_query.weight"),
                MGVB_ADAPTER_DIM * MGVB_ADAPTER_DIM,
            )?;
            let pos_w = read_f32_tensor_expected(
                artifact,
                &format!("{prefix}_position.weight"),
                MGVB_ADAPTER_DIM * 4,
            )?;
            let scr_w = read_f32_tensor_expected(
                artifact,
                &format!("{prefix}_score.weight"),
                MGVB_ADAPTER_DIM,
            )?;

            let q_bias = matmul_row_major(&null_q, 1, MGVB_ADAPTER_DIM, &qry_w, MGVB_ADAPTER_DIM);
            let v_all = matmul_row_major(&adapter, n, MGVB_ADAPTER_DIM, &val_w, MGVB_ADAPTER_DIM);
            let p_all = matmul_row_major(&norm_coords, n, 4, &pos_w, MGVB_ADAPTER_DIM);

            let mut token_logits = vec![0.0_f32; n];
            for i in 0..n {
                let mut s = 0.0_f32;
                let base = i * MGVB_ADAPTER_DIM;
                for d in 0..MGVB_ADAPTER_DIM {
                    let h = (v_all[base + d] + q_bias[d] + p_all[base + d]).tanh();
                    s = scr_w[d].mul_add(h, s);
                }
                token_logits[i] = s;
            }

            let seg_count = cells.len();
            let mut pooled_native = vec![0.0_f32; seg_count * WIDTH];
            let mut pooled_adapter = vec![0.0_f32; seg_count * MGVB_ADAPTER_DIM];
            for (cid, c) in cells.iter().enumerate() {
                let top = c.top.saturating_sub(halo);
                let left = c.left.saturating_sub(halo);
                let bottom = (c.bottom + halo).min(height);
                let right = (c.right + halo).min(width);
                let mut mx = f32::NEG_INFINITY;
                for r in top..bottom {
                    for col in left..right {
                        mx = mx.max(token_logits[r * width + col]);
                    }
                }
                let mut sum = 0.0_f32;
                for r in top..bottom {
                    for col in left..right {
                        sum += (token_logits[r * width + col] - mx).exp();
                    }
                }
                let inv_s = 1.0 / sum;
                let dst_n = &mut pooled_native[cid * WIDTH..(cid + 1) * WIDTH];
                let dst_a =
                    &mut pooled_adapter[cid * MGVB_ADAPTER_DIM..(cid + 1) * MGVB_ADAPTER_DIM];
                for r in top..bottom {
                    for col in left..right {
                        let ti = r * width + col;
                        let w = (token_logits[ti] - mx).exp() * inv_s;
                        let src_n = &native[ti * WIDTH..(ti + 1) * WIDTH];
                        for d in 0..WIDTH {
                            dst_n[d] = w.mul_add(src_n[d], dst_n[d]);
                        }
                        let src_a = &adapter[ti * MGVB_ADAPTER_DIM..(ti + 1) * MGVB_ADAPTER_DIM];
                        for d in 0..MGVB_ADAPTER_DIM {
                            dst_a[d] = w.mul_add(src_a[d], dst_a[d]);
                        }
                    }
                }
            }
            let res = apply_adapter_residual(
                artifact,
                &format!("{prefix}_residual"),
                &pooled_adapter,
                seg_count,
            )?;
            for i in 0..pooled_native.len() {
                pooled_native[i] += res[i];
            }
            Ok(pooled_native)
        };

    let region_cells = partition_spatial_grid(1, height, width, MGVB_REGION);
    let fine_cells = partition_spatial_grid(1, height, width, MGVB_FINE);
    let mut region_tokens = run_segment_branch("unimodel.mgvb.region", &region_cells, 1)?;
    let mut fine_tokens = run_segment_branch("unimodel.mgvb.fine", &fine_cells, 0)?;

    // Build exact MGVB positions + decorate with granularity_embedding & output_position.
    let center = [0_u32, ((height - 1) / 2) as u32, ((width - 1) / 2) as u32];
    let mut positions = Vec::with_capacity(MGVB_BUDGET);
    for _ in 0..MGVB_GLOBAL {
        positions.push(center);
    }
    for c in &region_cells {
        positions.push([
            c.temporal as u32,
            ((c.top + c.bottom - 1) / 2) as u32,
            ((c.left + c.right - 1) / 2) as u32,
        ]);
    }
    for c in &fine_cells {
        positions.push([
            c.temporal as u32,
            ((c.top + c.bottom - 1) / 2) as u32,
            ((c.left + c.right - 1) / 2) as u32,
        ]);
    }

    let gran_emb = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.granularity_embedding.weight",
        3 * WIDTH,
    )?;
    let out_pos_w =
        read_f32_tensor_expected(artifact, "unimodel.mgvb.output_position.weight", WIDTH * 4)?;
    let decorate = |tokens: &mut [f32], pos_slice: &[[u32; 3]], gran: usize| {
        let g_row = &gran_emb[gran * WIDTH..(gran + 1) * WIDTH];
        for (i, &[t, h, w]) in pos_slice.iter().enumerate() {
            let pf = [t as f32, h as f32 / dh, w as f32 / dw, 0.0];
            let dst = &mut tokens[i * WIDTH..(i + 1) * WIDTH];
            for d in 0..WIDTH {
                let pw = &out_pos_w[d * 4..(d + 1) * 4];
                let pdot = pf[3].mul_add(
                    pw[3],
                    pf[2].mul_add(pw[2], pf[1].mul_add(pw[1], pf[0] * pw[0])),
                );
                dst[d] += g_row[d] + pdot;
            }
        }
    };
    decorate(&mut global_native, &positions[..MGVB_GLOBAL], 0);
    decorate(
        &mut region_tokens,
        &positions[MGVB_GLOBAL..MGVB_GLOBAL + MGVB_REGION],
        1,
    );
    decorate(&mut fine_tokens, &positions[MGVB_GLOBAL + MGVB_REGION..], 2);

    let mut embeddings = Vec::with_capacity(MGVB_BUDGET * WIDTH);
    embeddings.extend_from_slice(&global_native);
    embeddings.extend_from_slice(&region_tokens);
    embeddings.extend_from_slice(&fine_tokens);

    Ok(EncodedImage {
        token_count: MGVB_BUDGET,
        embeddings,
        positions,
    })
}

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
