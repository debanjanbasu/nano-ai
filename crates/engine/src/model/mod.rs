//! Native Metal 4 execution of `Yowie-2B` (Apache-2.0, `PRGRN\0\0\x02` single-file artifact):
//! - 24-layer Yowie-2B hybrid backbone (`width = 2048`, `ffn = 6144`, `vocab = 248,320`, tied embeddings):
//!   - 18 Gated `DeltaNet` recurrent layers (`layers % 4 != 3`), F32 state `[16 * 128][128]` with zero-copy rollback
//!   - 6 Full-Attention layers (`layers 3, 7, 11, 15, 19, 23`), 4× Dynamic `YaRN` (`262K → 1M`),
//!     adaptive Q8/Q4 hot KV + `QsaNvmeKvStore` (`MTLIOCommandQueue` + `F_NOCACHE`) 1M-token `NVMe` overflow
//! - Adaptive middle-block `LT2` looping (`layers 4..16`, `T = 1..3` → effective `24 / 36 / 48` layers)
//! - Automatic lazy Vision (`Region "vision"`, Yowie-2B 24L `ViT` + `MGVB` `≤ 512` tokens, 0 MiB RAM during text)
//! - Swappable System One `LoRA` + direct `DecisionHead` (`J`-slot) & Matryoshka `EmbeddingHead` (`E`-slot) in `Region "aux"`
//! - Zero-weight adaptive N-gram speculative decoding with zero-copy GDN rollback

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::Instant;

use yowie_metal::batch::{BufferCopyRequest, CommandBatch};
use yowie_metal::buffer::MetalBuffer;
use yowie_metal::context::MetalContext;
use yowie_metal::lora::{LORA_MAX_RANK, LoraKernels};
use yowie_metal::nvme_kv::{
    PageCentroid, QSA_DEFAULT_TOP_K_PAGES, QSA_PAGE_TOKENS, QSA_SUBBLOCK_TOKENS,
    QSA_SUBBLOCKS_PER_PAGE, QsaNvmeKvStore,
};
use yowie_metal::ops::{
    AttentionWorkspace, CONV_CHANNELS, GDN_DIM, GDN_HEADS, GDN_OUT_WIDTH, HEAD_DIM, KV_HEADS,
    KvFormat, MAX_CONTEXT_TOKENS_1M, MODEL_FFN, MODEL_WIDTH, NATIVE_CONTEXT_TOKENS, YowieOps, Rope,
};
use yowie_metal::projection::{AnyMatrix, ProjectionKernels, SignedHadamard512};
use yowie_metal::sampling::{GreedyRowResult, SamplingKernels};
use yowie_metal::shaders::ShaderLibrary;
use serde::Serialize;

use crate::Error;
use crate::ane_ffn::{
    ANE_MAX_ROWS, ANE_MIN_ROWS, AneFfnOffload, AneState, VisionAneOffload, VisionAneState,
    check_rows_and_tolerance, relative_difference,
};
use crate::artifact::{MappedArtifact, MatrixHandle, PRGRN_MAGIC, validate_tensor_shape};
use crate::drafter::{detect_degenerate_cycle, lookup_ngram_draft_adaptive};
use crate::lora::{LoraAdapter, LoraTarget};
use crate::prompt_cache::DiskCache;
use crate::quant::deterministic_signs;
use crate::sampler::{Sampler, SamplingParams};
use crate::system_one::{
    SYSTEM_ONE_LM_HEAD_MAX_OPTIONS, SystemOneAnswer, SystemOneRequest, SystemOneResponse,
    SystemOneUsage, build_answer, prepare_request, render_systemone_lm_head,
    render_systemone_visible_v1, softmax_logits,
};
use crate::tokenizer::Tokenizer;
use crate::vision::{
    EncodedImage, IMAGE_TOKEN_ID, NEWLINE_ID, PreparedImage, VISION_END_ID, VISION_START_ID,
    VisionEncoder, compute_mrope_positions,
};
use weights::{
    FullAttentionCache, LayerWeights, Lt2Weights, Mixer, MtpWeights, PendingDrafts, RecurrentState,
    slice_any_matrix,
};

pub const LAYERS: usize = 24;
pub const WIDTH: usize = MODEL_WIDTH as usize;
pub const FFN: usize = MODEL_FFN as usize;
pub const VOCAB: usize = 248_320;
pub const FULL_INTERVAL: usize = 4;
pub const LT2_START_LAYER: usize = 4;
pub const LT2_END_LAYER: usize = 16;
pub const LT2_MAX_EXTRA_PASSES: usize = 2;
pub const EPSILON: f32 = 1e-6;
pub const ROPE_THETA: f32 = 10_000_000.0;
pub const MAX_VERIFY_TOKENS: usize = 8;
/// Prefix slice of the tied Yowie-2B `embed_tokens`/`lm_head` table scored by the MTP drafter
/// (covers 99.7% of English/Rust/TypeScript/math tokens at 2.5× lower memory bandwidth; the main
/// 24L model still verifies against all 248,320 tokens so sampling is 100% lossless).
const MTP_VOCAB_SLICE: usize = 65_536;
/// Maximum chained MTP draft tokens per speculative verify round.
const MTP_MAX_DRAFTS: usize = 2;
/// Minimum generated tokens before repeated verbatim `<think>` n-grams can trigger graceful close.
const LOOP_THINK_FLOOR: usize = 384;
/// Distinct loop-detector hits past `LOOP_THINK_FLOOR` required to close a `<think>` spiral.
const LOOP_CONFIRM_HITS: usize = 3;
pub const MAX_CONTEXT_TOKENS: usize = MAX_CONTEXT_TOKENS_1M as usize;
/// Rows per `score_tokens` pass (capped by `MemoryProfile::prefill_rows`). Wider blocks would take
/// the ANE's fp16 FFN (mean |Δ logprob| ~0.007 vs ~0.001 between GPU block sizes) and 2-4x the
/// logits buffer for little speed.
const SCORE_ROWS: usize = 128;
const _: () = assert!(SCORE_ROWS < ANE_MIN_ROWS);
/// KV caches start this small and double on demand up to `MemoryProfile::hot_kv_capacity`
/// before spilling older 64-token pages to `NVMe` via `QsaNvmeKvStore`.
pub const INITIAL_KV_CAPACITY: usize = 1_024;
/// Layers timed when deciding between the ANE and the GPU (a full 24-layer pass cost ~1 s on
/// an iPhone SE 3, where the GPU half runs at 512 rows).
const CALIBRATION_LAYERS: usize = 4;
pub const EOS_TOKEN_ID: u32 = 248_044;
pub const IM_START_ID: u32 = 248_045;
pub const IM_END_ID: u32 = 248_046;
pub const THINK_START_ID: u32 = 248_068;
pub const THINK_END_ID: u32 = 248_069;
const TOOL_CALL_START_ID: u32 = 248_058;
const FENCE_NEWLINE_ID: u32 = 74_694;
const FENCE_BARE_ID: u32 = 13_874;
struct ThreadParker(Thread);

impl Wake for ThreadParker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on_future<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    let waker = Waker::from(Arc::new(ThreadParker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}

/// Top token under one row of logits.
/// Non-finite logits never win the fold (`l > tm` is false for NaN), so an all-NaN row
/// yields `top = 0`: scoring is diagnostic and propagates that rather than erroring
/// (its signature has no error channel per row); decode paths use the GPU greedy
/// sentinel check instead.
fn row_score(row: &[f32]) -> TokenScore {
    let (top, _) = row
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(ti, tm), (i, &l)| {
            if l > tm { (i, l) } else { (ti, tm) }
        });
    TokenScore { top: top as u32 }
}

/// Greedy decode sentinel: the Metal greedy kernel yields `u32::MAX` when every
/// logit in the row is non-finite; surface that as an error instead of emitting
/// an out-of-vocab token.
fn check_greedy_token(token_id: u32) -> crate::Result<u32> {
    if token_id == u32::MAX {
        return Err(Error::InvalidArgument(
            "non-finite logits: greedy sampling produced no valid token".into(),
        ));
    }
    Ok(token_id)
}
/// Output of `Yowie-2B` generation with timing and speculation telemetry.
#[derive(Clone, Debug, Serialize)]
pub struct GenerationReport {
    pub text: String,
    pub reasoning_text: Option<String>,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub generated_tokens: usize,
    /// Generated ids; only `tests.rs` compares them.
    #[cfg(test)]
    pub token_ids: Vec<u32>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_per_s: f64,
    pub decode_tok_per_s: f64,
    pub speculative_rounds: usize,
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub ngram_accepted_tokens: usize,
    /// CPU time spent encoding command batches during decode (excludes GPU waits).
    pub decode_encode_ms: f64,
    /// CPU time in the CPU-only per-round work: DRY penalty build, n-gram lookup, recent-token
    /// bookkeeping. Included in `decode_encode_ms`.
    pub decode_cpu_ms: f64,
    /// GPU dispatches encoded during decode — the launch-overhead surface.
    pub decode_dispatches: u64,
}

/// Top token at one position of a teacher-forced prompt (`YowieEngine::score_tokens`).
#[derive(Clone, Copy, Debug)]
pub struct TokenScore {
    pub top: u32,
}

/// Engine sizing derived from the memory budget the device grants this process.
///
/// Every device supports the full `MAX_CONTEXT_TOKENS` (1,048,576) window by keeping
/// `hot_kv_capacity` tokens in unified RAM and spilling older 64-token pages to `NVMe` via
/// `QsaNvmeKvStore` (`F_NOCACHE`).
#[derive(Clone, Copy, Debug, Serialize)]
pub struct MemoryProfile {
    /// Bytes available at open: the jetsam headroom on iOS, Metal's recommended working set elsewhere.
    pub budget_bytes: u64,
    /// Prompt rows per prefill pass; prefill scratch costs ~320 KiB per row.
    pub prefill_rows: usize,
    /// Full-attention KV precision: 8 bits when a full hot-window cache fits, else 4.
    pub kv_bits: u8,
    /// Context length at or below which the engine runs the full-attention KV cache in Q8;
    /// above it the engine switches to Q4 (`apply_kv_format_for_position` in `YowieEngine`).
    pub kv_q8_max_tokens: usize,
    /// Maximum tokens held hot in unified RAM before spilling older 64-token pages to `NVMe`.
    pub hot_kv_capacity: usize,
    /// Prefix-cache checkpoints kept (~10.4 MiB of recurrent state each, plus their KV).
    pub prefix_checkpoints: usize,
    /// Byte budget of the on-disk prompt cache (`prompt_cache`), least recently used files evicted first.
    pub prompt_cache_bytes: u64,
}

impl MemoryProfile {
    /// Mac-class budgets keep wider prefill batches and larger hot KV rings; phones keep a 4,096-token
    /// hot ring (~14 MiB Q4) and spill older pages to `NVMe` automatically up to 1,048,576 tokens.
    #[must_use]
    pub fn for_budget(budget_bytes: u64) -> Self {
        let peak =
            |bytes_per_token: usize, tokens: usize| (bytes_per_token * tokens) as u64 * 3 / 2;
        let roomy = budget_bytes >= 6 << 30;
        // Roomy (Mac-class) hot ring spans 512k tokens in Q4 (~1.7 GiB worst case) so
        // contexts up to 512k stay hot without NVMe spill; phones keep the 4,096-token ring
        // and spill to NVMe automatically up to 1,048,576 tokens.
        let hot_kv_capacity = if roomy { 524_288 } else { 4_096 };
        // Q8 precision is decided by the Q8 window (kv_q8_max_tokens), not the full ring size,
        // so short contexts keep Q8 quality even when the ring is large.
        let q8_window = hot_kv_capacity.min(32_768);
        let lm_q8 = peak(12 * KvFormat::Q8.token_bytes(), q8_window);
        Self {
            budget_bytes,
            prefill_rows: if roomy { 512 } else { 128 },
            kv_bits: if roomy && lm_q8 <= budget_bytes / 4 {
                8
            } else {
                4
            },
            kv_q8_max_tokens: {
                let mut threshold = 1024usize;
                while threshold * 2 <= q8_window
                    && peak(12 * KvFormat::Q8.token_bytes(), threshold * 2) <= budget_bytes / 4
                {
                    threshold *= 2;
                }
                threshold
            },
            hot_kv_capacity,
            prefix_checkpoints: if roomy { 12 } else { 2 },
            prompt_cache_bytes: if roomy { 4 << 30 } else { 512 << 20 },
        }
    }

    /// Profile for this device: its memory budget, and whether the ANE is reachable.
    #[must_use]
    pub fn detect() -> Self {
        let mut profile = Self::for_budget(yowie_metal::memory::budget());
        // 768 MiB of jetsam headroom still leaves room for the 512-row prefill scratch on a
        // 4 GB phone (measured peak ~1.4 GiB total), so ANE+MPP prefill stays enabled there.
        if profile.budget_bytes >= 768 << 20 && yowie_metal::ane::unavailable().is_none() {
            profile.prefill_rows = ANE_MAX_ROWS;
        }
        profile
    }
}

/// Saved recurrent + KV cache state at an exact prefix boundary in unified memory.
pub struct PrefixCheckpoint {
    pub tokens: Vec<u32>,
    pub rope_delta: i32,
    recurrent: Vec<(MetalBuffer, MetalBuffer)>,
    attn_kv: Vec<(MetalBuffer, MetalBuffer)>,
    mtp_kv: Option<(MetalBuffer, MetalBuffer)>,
    mtp_h_last: Option<MetalBuffer>,
    last_used_tick: u64,
    pinned_system: bool,
}

/// Prompt-cache directory key: the first 16 hex digits of the payload SHA-256. The header is
/// untrusted and the key names a directory, so anything but hex (`..`, `/`) disables the cache.
pub(crate) fn prompt_cache_key(payload_sha256: &str) -> Option<&str> {
    payload_sha256
        .get(..16)
        .filter(|k| k.bytes().all(|b| b.is_ascii_hexdigit()))
}

#[allow(clippy::struct_excessive_bools)]
pub struct YowieEngine {
    model_path: PathBuf,
    ctx: MetalContext,
    shaders: ShaderLibrary,
    proj: ProjectionKernels,
    ops: YowieOps,
    sampling: SamplingKernels,
    lora_kernels: LoraKernels,
    artifact: MappedArtifact,
    layers: Vec<LayerWeights>,
    embed: MatrixHandle,
    lm_head: MatrixHandle,
    /// Byte offset of the final norm's F32 weights in the artifact payload.
    final_norm: usize,
    tokenizer: Option<Tokenizer>,
    vision: Option<VisionEncoder>,
    has_vision_region: bool,
    aux: Option<LoraAdapter>,
    has_aux_region: bool,
    lora_active: bool,
    lora_mid: MetalBuffer,
    lt2: Option<Lt2Weights>,
    loop_depth: usize,
    lt2_recurrent: Vec<Vec<RecurrentState>>,
    lt2_attention: Vec<Vec<FullAttentionCache>>,
    lt2_h_pre: Option<MetalBuffer>,
    lt2_mid: Option<MetalBuffer>,
    lt2_halt_out: Option<MetalBuffer>,
    mtp: Option<MtpWeights>,
    mtp_kv: Option<FullAttentionCache>,
    mtp_pos: usize,
    mtp_token_ids_buf: MetalBuffer,
    mtp_h_buf: MetalBuffer,
    mtp_logits_buf: MetalBuffer,
    ane: AneState,
    vision_ane: Option<VisionAneState>,
    vision_ane_decision: Option<Result<(f64, f64, f32), String>>,
    rope_rows_buf: MetalBuffer,
    rot512_2048: SignedHadamard512,
    recurrent: Vec<RecurrentState>,
    attention_caches: Vec<FullAttentionCache>,
    workspace: AttentionWorkspace,
    nvme_kv: QsaNvmeKvStore,
    hot_base_pos: usize,
    sparse_kv: Option<(MetalBuffer, MetalBuffer)>,
    yarn_factor: f32,
    kv_format: KvFormat,
    position: usize,
    kv_capacity: usize,
    profile: MemoryProfile,
    rope_delta: i32,
    // Scratch buffers sized for up to `profile.prefill_rows` rows
    token_ids_buf: MetalBuffer,
    hidden: MetalBuffer,
    hidden_alt: MetalBuffer,
    normed: MetalBuffer,
    rotated_width: MetalBuffer,
    branch: MetalBuffer,
    qkv: MetalBuffer,
    convolved: MetalBuffer,
    gdn_gate: MetalBuffer,
    alpha: MetalBuffer,
    raw_beta: MetalBuffer,
    decay: MetalBuffer,
    beta: MetalBuffer,
    gdn_out: MetalBuffer,
    attn_qg: MetalBuffer,
    attn_k: MetalBuffer,
    attn_v: MetalBuffer,
    attn_q: MetalBuffer,
    attn_gate: MetalBuffer,
    attn_out: MetalBuffer,
    ffn_gate: MetalBuffer,
    ffn_up: MetalBuffer,
    ffn_prod: MetalBuffer,
    logits: MetalBuffer,
    /// `SCORE_ROWS`-row logits for `score_tokens`, allocated on its first call.
    score_logits: Option<MetalBuffer>,
    rep_penalty: f32,
    presence_penalty: f32,
    recent_token_counts: Vec<[u32; 2]>,
    dry_scratch: Vec<[u32; 2]>,
    active_tokens: Vec<u32>,
    prefix_cache: Vec<PrefixCheckpoint>,
    cache_tick: u64,
    /// Checkpoints persisted next to the model; `None` when that directory is not writable.
    disk_cache: Option<DiskCache>,
    /// Per-generation instrumentation: CPU ms spent in `encode_forward_step` and the dispatches
    /// encoded, reset at decode start and drained into `GenerationReport`.
    last_encode_ms: f64,
    last_dispatches: u64,
    /// CPU-only per-round work (n-gram lookup), part of the encode-side share.
    last_cpu_ms: f64,
}

mod ane;
mod async_handle;
mod checkpoint;
mod decode;
mod engine;
mod forward;
mod generate;
mod heads;
mod kv;
mod mtp;
mod prompt;
mod tokens;
mod weights;

pub use async_handle::{AsyncEngineHandle, EngineStatus};
