//! `Yowie-2B` Vision Tower + True Multi-Granularity Visual Bottleneck (`MGVB`):
//! - Yowie-2B 24-layer `ViT` (`width = 1024`, `16 × 64` heads, `ffn = 4096`, `gelu_tanh`, 2D Axial `RoPE`,
//!   `48 × 48` bilinear `pos_embed` with `align_corners = true`, `patch = 16`, `spatial_merge = 2`)
//! - 2×2 Spatial Merger (`LayerNorm(1024)` -> `[N/4, 4096]` -> `fc1(4096→4096, gelu_erf)` -> `fc2(4096→2048)`)
//! - True `MGVB` (`≤ 512` tokens: `8` global + `64` region + `440` fine) for `Yowie-2B`
//! - 3D M-RoPE position builder (`[t, h, w, 0]`) for `YowieOps::prepare_attention(Rope::Canvas)`

mod forward;
mod mgvb;
mod prepare;

pub use forward::VisionEncoder;
pub use prepare::{EncodedImage, PreparedImage, compute_mrope_positions};

use yowie_metal::vision::VISION_WIDTH;

pub(crate) const PATCH_SIZE: usize = 16;
pub(crate) const SPATIAL_MERGE: usize = 2;
pub(crate) const TEMPORAL_PATCH: usize = 2;
pub(crate) const PATCH_ALIGN: usize = PATCH_SIZE * SPATIAL_MERGE; // 32 px
pub(crate) const PATCH_DIM: usize = 3 * TEMPORAL_PATCH * PATCH_SIZE * PATCH_SIZE; // 1536
pub(crate) const VIT_DEPTH: usize = 24;
pub(crate) const VIT_WIDTH: usize = VISION_WIDTH as usize; // 1024
pub(crate) const VIT_FFN: usize = 4096;
pub(crate) const MERGER_IN: usize = VIT_WIDTH * SPATIAL_MERGE * SPATIAL_MERGE; // 4096
pub(crate) const MGVB_BUDGET: usize = 512;
pub(crate) const MGVB_GLOBAL: usize = 8;
pub(crate) const MGVB_REGION: usize = 64;
pub(crate) const MGVB_FINE: usize = MGVB_BUDGET - MGVB_GLOBAL - MGVB_REGION; // 440
pub(crate) const MGVB_ADAPTER_DIM: usize = 512;
pub(crate) const MGVB_GLOBAL_HEADS: usize = 8;

/// Special token IDs from `Yowie-2B` `config.json`.
pub const VISION_START_ID: u32 = 248_053;
pub const VISION_END_ID: u32 = 248_054;
pub const IMAGE_TOKEN_ID: u32 = 248_056;
pub const NEWLINE_ID: u32 = 198;
