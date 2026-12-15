//! Single-file unified container format for `Yowie-2B` (`PRGRN\0\0\x02`) and dynamic `LoRA`
//! adapters (`NCLRA\0\0\x01`).
//!
//! Layout:
//! - `0..8`: 8-byte magic (`PRGRN\0\0\x02`)
//! - `8..16`: `u64` little-endian JSON header length `H`
//! - `16..16+H`: JSON header (`format`, `version`, `config`, embedded `tokenizer_offset`/`tokenizer_length`,
//!   and `regions`: independently Zstd-22 compressed `lm`, `aux` [System One + MRL + `LoRA`], and
//!   `vision` [Yowie-2B 24L `ViT` + Merger + MGVB] payload tables)
//! - From the next 16-KiB boundary: embedded compact tokenizer bytes followed by each region's
//!   parallel `8 MiB` `zstd_col_delta` frames. Opening a region decodes ONLY that region on every
//!   CPU core into anonymous 16-KiB-aligned memory mapped zero-copy into Metal!
//!
//! Supported tensor dtypes:
//! - `int4_g64`: packed 4-bit nibbles `[rows, cols / 2]` (`codes`) + `[rows, cols / 64]` `half2` `(scale, bias)`
//! - `int3_g64`: `2+1` bit-plane 3-bit `[rows, (cols / 64) * 24]` (`codes`) + `[rows, cols / 64]` `half2` `(scale, bias)`
//! - `ptq1`: ternary g128 `PTQ1_0` 28-byte blocks `[rows, (cols / 128) * 28]`
//! - `int8_row`: per-row int8 `[rows, cols]` + `[rows]` `f32` row scales
//! - `bf16`: raw BF16 `[rows, cols]`
//! - `f32`: 32-bit float vectors/weights

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

mod codec;
mod header;
mod mapped;
mod payload;
mod writer;

#[allow(unused_imports)]
pub(crate) use codec::{
    byte_shuffle4_decode, col_delta_post_decode_in_place, col_delta_pre_encode_in_place,
    transpose_2d_bytes,
};
pub use codec::{byte_shuffle4_encode, unshuffle4_and_untranspose_2d};
pub(crate) use header::read_f32_tensor;
pub use header::{validate_expected_shapes, validate_tensor_descriptor, validate_tensor_shape};
pub use mapped::MappedArtifact;
pub use payload::{http_zstd_dict, zstd_compress_with_dict, zstd_decompress_with_dict};
pub use writer::{RegionInput, write_synthetic_lm_artifact, write_yowie_artifact};

pub const METAL_PAGE: usize = 16 * 1024;
pub const PRGRN_MAGIC: [u8; 8] = *b"PRGRN\0\0\x02";
pub const LORA_MAGIC: [u8; 8] = *b"NCLRA\0\0\x01";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorDtype {
    Int4G64,
    Int3G64,
    Ptq1,
    Int8Row,
    Bf16,
    F32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorDescriptor {
    pub dtype: TensorDtype,
    pub shape: [usize; 2],
    /// Byte offset relative to payload start.
    pub offset: usize,
    /// Primary byte length (`codes` for `Int4G64`, `weights` for `Int8Row`, or whole tensor).
    pub length: usize,
    /// Secondary byte offset relative to payload start (`groups` for `Int4G64`, `scales` for `Int8Row`).
    #[serde(default)]
    pub aux_offset: usize,
    #[serde(default)]
    pub aux_length: usize,
    /// Whether this matrix lives in the 512-block signed-Hadamard rotated basis.
    #[serde(default)]
    pub rotated: bool,
    /// Optional base tensor name for lossless byte-delta encoding (`tensor - base mod 256`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_from: Option<String>,
}

/// A matrix tensor resolved by name once (see `MappedArtifact::matrix_handle`).
#[derive(Clone, Copy, Debug)]
pub struct MatrixHandle {
    format: MatrixFormat,
    offset: usize,
    aux_offset: usize,
    rows: u32,
    columns: u32,
    rotated: bool,
}

#[derive(Clone, Copy, Debug)]
enum MatrixFormat {
    Int4,
    Int3,
    Ptq1,
    Int8,
    Bf16,
}

/// Independently compressed lazy-loadable region inside a single `PRGRN\0\0\x02` file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegionDescriptor {
    pub tensors: BTreeMap<String, TensorDescriptor>,
    /// Byte offset of this region's compressed/raw body relative to `payload_start`.
    pub body_offset: u64,
    /// Stored byte length in the file.
    pub body_length: u64,
    /// Uncompressed 16-KiB-aligned Metal payload length.
    pub payload_length: u64,
    pub payload_sha256: String,
    #[serde(default)]
    pub compression: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub zstd_frame_bytes: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zstd_frames: Vec<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArtifactHeader {
    pub format: String,
    pub version: u32,
    pub config: serde_json::Value,
    #[serde(default)]
    pub tensors: BTreeMap<String, TensorDescriptor>,
    #[serde(default)]
    pub payload_length: u64,
    #[serde(default)]
    pub payload_sha256: String,
    /// Payload compression: `"zstd"`, `"zstd_shuffle4"` or `"zstd_col_delta"` (`None` = raw).
    #[serde(default)]
    pub compression: Option<String>,
    /// Byte length of the optional zstd dictionary stored at `payload_start` (legacy artifacts).
    #[serde(default)]
    pub zstd_dict_length: usize,
    /// Uncompressed bytes per zstd frame (the last may be shorter); `0` = one frame (legacy).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub zstd_frame_bytes: u64,
    /// Compressed byte length of each zstd frame, in payload order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zstd_frames: Vec<u64>,
    /// Embedded compact `tokenizer.bin` bytes stored at `payload_start + tokenizer_offset`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub tokenizer_offset: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub tokenizer_length: u64,
    /// Named independently lazy-loadable regions (`"lm"`, `"aux"`, `"vision"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub regions: BTreeMap<String, RegionDescriptor>,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde `skip_serializing_if` signature"
)]
const fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// Uncompressed bytes per independently compressed zstd frame (decoded in parallel at load).
pub(crate) const ZSTD_FRAME_BYTES: usize = 8 << 20;

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::with_capacity(64), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}
