//! Image decode, smart-resize and patchification, plus encoded-image positions.

use image::GenericImageView as _;
use image::imageops::FilterType;

use super::{IMAGE_TOKEN_ID, PATCH_ALIGN, PATCH_DIM, PATCH_SIZE, SPATIAL_MERGE};
use crate::Error;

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
/// `(flat_positions_4xN, rope_delta)` for `YowieOps::prepare_attention(Rope::Canvas)`.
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
