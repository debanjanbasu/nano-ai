//! Native Metal 4 execution of `Yowie-2B` (Apache-2.0, `PRGRN\0\0\x02` single-file artifact):
//! - 24-layer Yowie-2B hybrid backbone (`width = 2048`, `ffn = 6144`, `vocab = 248,320`, tied embeddings):
//!   - 18 Gated `DeltaNet` recurrent layers (`layers % 4 != 3`), F16 state `[16 * 128][128]` with zero-copy rollback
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

use nano_metal::batch::{BufferCopyRequest, CommandBatch};
use nano_metal::buffer::MetalBuffer;
use nano_metal::context::MetalContext;
use nano_metal::lora::{LORA_MAX_RANK, LoraKernels};
use nano_metal::nvme_kv::{
    PageCentroid, QSA_DEFAULT_TOP_K_PAGES, QSA_PAGE_TOKENS, QSA_SUBBLOCK_TOKENS,
    QSA_SUBBLOCKS_PER_PAGE, QsaNvmeKvStore,
};
use nano_metal::ops::{
    AttentionWorkspace, CONV_CHANNELS, GDN_DIM, GDN_HEADS, GDN_OUT_WIDTH, HEAD_DIM, KV_HEADS,
    KvFormat, MAX_CONTEXT_TOKENS_1M, MODEL_FFN, MODEL_WIDTH, NATIVE_CONTEXT_TOKENS, NanoOps, Rope,
};
use nano_metal::projection::{AnyMatrix, ProjectionKernels, SignedHadamard512};
use nano_metal::sampling::{GreedyRowResult, SamplingKernels};
use nano_metal::shaders::ShaderLibrary;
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

/// Top token, its log-probability and `next`'s log-probability under one row of logits.
/// Non-finite logits never win the fold (`l > tm` is false for NaN), so an all-NaN row
/// yields `top = 0` with NaN log-probabilities: scoring is diagnostic and propagates NaN
/// rather than erroring (its signature has no error channel per row); decode paths use
/// the GPU greedy sentinel check instead.
fn row_score(row: &[f32], next: Option<u32>) -> TokenScore {
    let (top, max) = row
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(ti, tm), (i, &l)| {
            if l > tm { (i, l) } else { (ti, tm) }
        });
    let log_sum = row.iter().map(|&l| (l - max).exp()).sum::<f32>().ln() + max;
    TokenScore {
        top: top as u32,
        top_logprob: max - log_sum,
        next_logprob: next.map(|n| row[n as usize] - log_sum),
    }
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
    /// Generated ids; only `tests.rs` compares them. Not serialized (the CLI, the server and
    /// `nano-ios` never use it) to keep long reports small.
    #[cfg_attr(not(test), serde(skip))]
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

/// Next-token statistics at one position of a teacher-forced prompt (`NanoEngine::score_tokens`).
#[derive(Clone, Copy, Debug)]
pub struct TokenScore {
    /// The model's most likely next token and its log-probability.
    pub top: u32,
    pub top_logprob: f32,
    /// Log-probability of the prompt's actual next token (`None` at the last position).
    pub next_logprob: Option<f32>,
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
    /// above it the engine switches to Q4 (`apply_kv_format_for_position` in `NanoEngine`).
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
        // Roomy (Mac-class) hot ring spans 128k tokens in Q4 (~452 MiB worst case) so
        // long-context prefill/decode on Macs never enters the spill path (which commits
        // and synchronizes per chunk); phones keep the 4,096-token ring and spill to NVMe.
        let hot_kv_capacity = if roomy { 131_072 } else { 4_096 };
        let lm_q8 = peak(12 * KvFormat::Q8.token_bytes(), hot_kv_capacity);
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
                while threshold * 2 <= hot_kv_capacity.min(32_768)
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
        let mut profile = Self::for_budget(nano_metal::memory::budget());
        // 768 MiB of jetsam headroom still leaves room for the 512-row prefill scratch on a
        // 4 GB phone (measured peak ~1.4 GiB total), so ANE+MPP prefill stays enabled there.
        if profile.budget_bytes >= 768 << 20 && nano_metal::ane::unavailable().is_none() {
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

/// Encoded checkpoint copy batch plus the buffers it fills; created by
/// `save_checkpoint_prep`, committed (sync or async), then `finish_save_checkpoint`.
struct CheckpointPrep {
    batch: Option<CommandBatch>,
    tokens: Vec<u32>,
    rope_delta: i32,
    recurrent: Vec<(MetalBuffer, MetalBuffer)>,
    attn_kv: Vec<(MetalBuffer, MetalBuffer)>,
    mtp_kv: Option<(MetalBuffer, MetalBuffer)>,
    mtp_h_last: Option<MetalBuffer>,
    last_used_tick: u64,
    pinned_system: bool,
}

/// Encoded restore blits plus the state the finisher applies after commit.
enum RestorePrep {
    /// Fully applied already (resident reuse or reset); value is the reused prefix length.
    Ready(usize),
    Restored(Box<RestoreBatch>),
}

struct RestoreBatch {
    batch: Option<CommandBatch>,
    mtp_batch: Option<CommandBatch>,
    ckpt_idx: usize,
    matched: usize,
    restored_mtp_len: usize,
    rope_delta: i32,
    tokens: Vec<u32>,
}

struct RecurrentState {
    /// F16 state `[16 * 128][128]` (65,536 bytes)
    state: MetalBuffer,
    /// F16 rollback state for copy-free speculative verification
    rollback_state: MetalBuffer,
    /// F32 conv history `[6144 * 3]` (73,728 bytes)
    history: MetalBuffer,
    /// F32 rollback conv history
    rollback_history: MetalBuffer,
    /// Recorded verify block `qkv` `[8 * 6144]` (196,608 B) for exact conv history replay
    tape_qkv: MetalBuffer,
    /// Recorded verify block `convolved` `[8 * 6144]` (196,608 B) for zero-pass partial acceptance replay
    tape_convolved: MetalBuffer,
    /// Recorded verify block `decay` `[8 * 16]` (512 B)
    tape_decay: MetalBuffer,
    /// Recorded verify block `beta` `[8 * 16]` (512 B)
    tape_beta: MetalBuffer,
}

impl RecurrentState {
    fn new(ctx: &MetalContext) -> crate::Result<Self> {
        let dev = ctx.device();
        let state_bytes = (GDN_HEADS * GDN_DIM * GDN_DIM) as usize * 2;
        let hist_bytes = (CONV_CHANNELS as usize) * 3 * 4;
        let s = MetalBuffer::empty(dev, state_bytes)?;
        s.clear();
        let rs = MetalBuffer::empty(dev, state_bytes)?;
        rs.clear();
        let h = MetalBuffer::empty(dev, hist_bytes)?;
        h.clear();
        let rh = MetalBuffer::empty(dev, hist_bytes)?;
        rh.clear();
        Ok(Self {
            state: s,
            rollback_state: rs,
            history: h,
            rollback_history: rh,
            tape_qkv: MetalBuffer::empty(dev, MAX_VERIFY_TOKENS * CONV_CHANNELS as usize * 4)?,
            tape_convolved: MetalBuffer::empty(
                dev,
                MAX_VERIFY_TOKENS * CONV_CHANNELS as usize * 4,
            )?,
            tape_decay: MetalBuffer::empty(dev, MAX_VERIFY_TOKENS * GDN_HEADS as usize * 4)?,
            tape_beta: MetalBuffer::empty(dev, MAX_VERIFY_TOKENS * GDN_HEADS as usize * 4)?,
        })
    }

    fn clear(&self) {
        self.state.clear();
        self.history.clear();
    }
}

struct FullAttentionCache {
    k_cache: MetalBuffer,
    v_cache: MetalBuffer,
}

/// Optional `LT2` middle-block looping weights (`layers 4..16`, `T = 1..3`) stored inside Region `"lm"`.
#[derive(Clone, Copy)]
struct Lt2Weights {
    bridge_norm: usize,
    bridge_down: MatrixHandle,
    bridge_up: MatrixHandle,
    step_gate: [usize; LT2_MAX_EXTRA_PASSES],
    halt_norm: usize,
    halt_w: usize,
    halt_b: usize,
    rank: usize,
}

impl Lt2Weights {
    fn try_resolve(artifact: &MappedArtifact) -> Option<Self> {
        let bridge_norm = artifact.f32_slice("lt2.bridge_norm").ok()?.1;
        let bridge_down = artifact.matrix_handle("lt2.bridge_down.weight").ok()?;
        let bridge_up = artifact.matrix_handle("lt2.bridge_up.weight").ok()?;
        let step_gate_0 = artifact.f32_slice("lt2.step_gate.0").ok()?.1;
        let step_gate_1 = artifact
            .f32_slice("lt2.step_gate.1")
            .ok()
            .map_or(step_gate_0, |x| x.1);
        let halt_norm = artifact.f32_slice("lt2.halt_norm").ok()?.1;
        let halt_w = artifact.f32_slice("lt2.halt_head.weight").ok()?.1;
        let halt_b = artifact.f32_slice("lt2.halt_head.bias").ok()?.1;
        let rank = artifact.matrix_at(bridge_down).0.rows() as usize;
        Some(Self {
            bridge_norm,
            bridge_down,
            bridge_up,
            step_gate: [step_gate_0, step_gate_1],
            halt_norm,
            halt_w,
            halt_b,
            rank,
        })
    }
}

/// One layer's weights, resolved by name once at open so encoding a step does no lookups.
/// Norm and per-channel vectors are byte offsets of F32 tensors in the artifact payload.
#[derive(Clone, Copy)]
struct LayerWeights {
    input_norm: usize,
    post_norm: usize,
    mixer: Mixer,
    gate: MatrixHandle,
    up: MatrixHandle,
    down: MatrixHandle,
}

#[derive(Clone, Copy)]
enum Mixer {
    Attention {
        q: MatrixHandle,
        k: MatrixHandle,
        v: MatrixHandle,
        o: MatrixHandle,
        q_norm_at: usize,
        k_norm_at: usize,
    },
    Recurrent {
        qkv: MatrixHandle,
        z: MatrixHandle,
        a: MatrixHandle,
        b: MatrixHandle,
        out: MatrixHandle,
        conv_at: usize,
        a_log_at: usize,
        dt_bias_at: usize,
        norm_at: usize,
    },
}

impl LayerWeights {
    fn resolve(artifact: &MappedArtifact, layer: usize) -> crate::Result<Self> {
        let prefix = format!("model.language_model.layers.{layer}");
        let full = |name: &str| format!("{prefix}.{name}");
        // Shape-check every tensor resolve() dereferences against model geometry before
        // any handle reaches GPU dispatch: a crafted descriptor must fail at load, not
        // read/write out of bounds in kernels that trust descriptor rows/columns.
        let attn = layer % FULL_INTERVAL == FULL_INTERVAL - 1;
        let kv_dim = (KV_HEADS * HEAD_DIM) as usize;
        let mut expected: Vec<(String, [usize; 2])> = vec![
            (full("mlp.gate_proj.weight"), [FFN, WIDTH]),
            (full("mlp.up_proj.weight"), [FFN, WIDTH]),
            (full("mlp.down_proj.weight"), [WIDTH, FFN]),
        ];
        if attn {
            expected.extend([
                // Q projection rows are 4096 in the shipped artifact (2 * WIDTH).
                (full("self_attn.q_proj.weight"), [2 * WIDTH, WIDTH]),
                (full("self_attn.k_proj.weight"), [kv_dim, WIDTH]),
                (full("self_attn.v_proj.weight"), [kv_dim, WIDTH]),
                (full("self_attn.o_proj.weight"), [WIDTH, WIDTH]),
            ]);
        } else {
            expected.extend([
                (
                    full("linear_attn.in_proj_qkv.weight"),
                    [CONV_CHANNELS as usize, WIDTH],
                ),
                (
                    full("linear_attn.in_proj_z.weight"),
                    [GDN_OUT_WIDTH as usize, WIDTH],
                ),
                (
                    full("linear_attn.in_proj_a.weight"),
                    [GDN_HEADS as usize, WIDTH],
                ),
                (
                    full("linear_attn.in_proj_b.weight"),
                    [GDN_HEADS as usize, WIDTH],
                ),
                (
                    full("linear_attn.out_proj.weight"),
                    [WIDTH, GDN_OUT_WIDTH as usize],
                ),
            ]);
        }
        let expected_refs: Vec<(&str, [usize; 2])> =
            expected.iter().map(|(n, s)| (n.as_str(), *s)).collect();
        crate::artifact::validate_expected_shapes(&artifact.header, &expected_refs)?;
        // F32 vectors: check element counts only (descriptor orientation [n, 1] vs
        // [1, n] differs between the shipped artifact and synthetic fixtures).
        let mut f32_expected: Vec<(String, usize)> = vec![
            (full("input_layernorm.weight"), WIDTH),
            (full("post_attention_layernorm.weight"), WIDTH),
        ];
        if attn {
            f32_expected.extend([
                (full("self_attn.q_norm.weight"), HEAD_DIM as usize),
                (full("self_attn.k_norm.weight"), HEAD_DIM as usize),
            ]);
        } else {
            f32_expected.extend([
                (
                    full("linear_attn.conv1d.weight"),
                    CONV_CHANNELS as usize * 4,
                ),
                (full("linear_attn.A_log"), GDN_HEADS as usize),
                (full("linear_attn.dt_bias"), GDN_HEADS as usize),
                (full("linear_attn.norm.weight"), GDN_DIM as usize),
            ]);
        }
        for (name, elems) in &f32_expected {
            let d = artifact.descriptor(name)?;
            let actual = d.shape[0].checked_mul(d.shape[1]).ok_or_else(|| {
                Error::InvalidFormat(format!("tensor {name} shape product overflows"))
            })?;
            if actual != *elems {
                return Err(Error::InvalidFormat(format!(
                    "tensor {name} has {actual} elements, expected {elems}"
                )));
            }
        }
        let m = |name: &str| artifact.matrix_handle(&full(name));
        let f = |name: &str| Ok::<_, Error>(artifact.f32_slice(&full(name))?.1);
        let mixer = if attn {
            Mixer::Attention {
                q: m("self_attn.q_proj.weight")?,
                k: m("self_attn.k_proj.weight")?,
                v: m("self_attn.v_proj.weight")?,
                o: m("self_attn.o_proj.weight")?,
                q_norm_at: f("self_attn.q_norm.weight")?,
                k_norm_at: f("self_attn.k_norm.weight")?,
            }
        } else {
            Mixer::Recurrent {
                qkv: m("linear_attn.in_proj_qkv.weight")?,
                z: m("linear_attn.in_proj_z.weight")?,
                a: m("linear_attn.in_proj_a.weight")?,
                b: m("linear_attn.in_proj_b.weight")?,
                out: m("linear_attn.out_proj.weight")?,
                conv_at: f("linear_attn.conv1d.weight")?,
                a_log_at: f("linear_attn.A_log")?,
                dt_bias_at: f("linear_attn.dt_bias")?,
                norm_at: f("linear_attn.norm.weight")?,
            }
        };
        Ok(Self {
            input_norm: f("input_layernorm.weight")?,
            post_norm: f("post_attention_layernorm.weight")?,
            mixer,
            gate: m("mlp.gate_proj.weight")?,
            up: m("mlp.up_proj.weight")?,
            down: m("mlp.down_proj.weight")?,
        })
    }
}

/// Native Yowie-2B 1-layer Multi-Token Prediction (MTP) drafter bundled in Region `"lm"`.
#[derive(Clone, Copy)]
struct MtpWeights {
    pre_fc_norm_embed: usize,
    pre_fc_norm_hidden: usize,
    fc: MatrixHandle,
    input_norm: usize,
    post_norm: usize,
    q: MatrixHandle,
    k: MatrixHandle,
    v: MatrixHandle,
    o: MatrixHandle,
    q_norm_at: usize,
    k_norm_at: usize,
    gate: MatrixHandle,
    up: MatrixHandle,
    down: MatrixHandle,
    norm: usize,
}

struct PendingDrafts {
    tokens: Vec<u32>,
    dists: Vec<Vec<(u32, f32)>>,
    is_mtp: bool,
    pre_verified: bool,
}

impl MtpWeights {
    fn try_resolve(artifact: &MappedArtifact) -> Option<Self> {
        let m = |name: &str| artifact.matrix_handle(name).ok();
        let f = |name: &str| artifact.f32_slice(name).ok().map(|(_, off, _)| off);
        Some(Self {
            pre_fc_norm_embed: f("mtp.pre_fc_norm_embedding.weight")?,
            pre_fc_norm_hidden: f("mtp.pre_fc_norm_hidden.weight")?,
            fc: m("mtp.fc.weight")?,
            input_norm: f("mtp.layers.0.input_layernorm.weight")?,
            post_norm: f("mtp.layers.0.post_attention_layernorm.weight")?,
            q: m("mtp.layers.0.self_attn.q_proj.weight")?,
            k: m("mtp.layers.0.self_attn.k_proj.weight")?,
            v: m("mtp.layers.0.self_attn.v_proj.weight")?,
            o: m("mtp.layers.0.self_attn.o_proj.weight")?,
            q_norm_at: f("mtp.layers.0.self_attn.q_norm.weight")?,
            k_norm_at: f("mtp.layers.0.self_attn.k_norm.weight")?,
            gate: m("mtp.layers.0.mlp.gate_proj.weight")?,
            up: m("mtp.layers.0.mlp.up_proj.weight")?,
            down: m("mtp.layers.0.mlp.down_proj.weight")?,
            norm: f("mtp.norm.weight")?,
        })
    }
}

fn slice_any_matrix(mat: AnyMatrix<'_>, max_rows: u32) -> AnyMatrix<'_> {
    match mat {
        AnyMatrix::Int4(mut m) => {
            m.rows = m.rows.min(max_rows);
            AnyMatrix::Int4(m)
        }
        AnyMatrix::Int3(mut m) => {
            m.rows = m.rows.min(max_rows);
            AnyMatrix::Int3(m)
        }
        AnyMatrix::Bf16(mut m) => {
            m.rows = m.rows.min(max_rows);
            AnyMatrix::Bf16(m)
        }
        AnyMatrix::Int8(mut m) => {
            m.rows = m.rows.min(max_rows);
            AnyMatrix::Int8(m)
        }
        AnyMatrix::Ptq1(mut m) => {
            m.rows = m.rows.min(max_rows);
            AnyMatrix::Ptq1(m)
        }
    }
}

/// Prompt-cache directory key: the first 16 hex digits of the payload SHA-256. The header is
/// untrusted and the key names a directory, so anything but hex (`..`, `/`) disables the cache.
pub(crate) fn prompt_cache_key(payload_sha256: &str) -> Option<&str> {
    payload_sha256
        .get(..16)
        .filter(|k| k.bytes().all(|b| b.is_ascii_hexdigit()))
}

#[allow(clippy::struct_excessive_bools)]
pub struct NanoEngine {
    model_path: PathBuf,
    ctx: MetalContext,
    shaders: ShaderLibrary,
    proj: ProjectionKernels,
    ops: NanoOps,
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
    centroid_i8: MetalBuffer,
    centroid_scales: MetalBuffer,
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

impl NanoEngine {
    pub const DEFAULT_SYSTEM_PROMPT: &'static str = "You are a helpful assistant.";

    /// Open the single-file `Yowie-2B` artifact, sizing every buffer for this device's memory budget.
    /// Vision (`Region "vision"`) and System One / Embeddings (`Region "aux"`) remain unmapped until used.
    pub fn open(model_path: &Path) -> crate::Result<Self> {
        Self::open_with_profile(model_path, MemoryProfile::detect())
    }

    pub(crate) fn open_with_profile(
        model_path: &Path,
        profile: MemoryProfile,
    ) -> crate::Result<Self> {
        let model_path_buf = model_path.to_path_buf();
        let parent = model_path.parent();
        let tok_model_path = model_path_buf.clone();
        let tok_dir = parent.map(Path::to_path_buf);
        // Load embedded tokenizer from `yowie-2b.bin` (with sibling fallback) while Metal pipelines compile.
        let tokenizer_job = thread::spawn(move || -> crate::Result<Option<Tokenizer>> {
            if let Some(bytes) = MappedArtifact::read_embedded_tokenizer(&tok_model_path)? {
                return Ok(Some(Tokenizer::from_bytes(&bytes)?));
            }
            tok_dir.map_or(Ok(None), |dir| Tokenizer::load(&dir))
        });

        let ctx = MetalContext::new()?;
        let shaders = ShaderLibrary::new(ctx.device())?;
        let proj = ProjectionKernels::new(&shaders)?;
        let ops = NanoOps::new(&shaders)?;
        let sampling = SamplingKernels::new(&ctx, &shaders, VOCAB, MAX_VERIFY_TOKENS)?;
        let lora_kernels = LoraKernels::new(&shaders)?;
        let artifact = MappedArtifact::open_region(&ctx, model_path, PRGRN_MAGIC, "lm")?;
        let has_vision_region = MappedArtifact::has_region(model_path, "vision").unwrap_or(false);
        let has_aux_region = MappedArtifact::has_region(model_path, "aux").unwrap_or(false);

        let layers = (0..LAYERS)
            .map(|layer| LayerWeights::resolve(&artifact, layer))
            .collect::<crate::Result<Vec<_>>>()?;
        validate_tensor_shape(
            "model.language_model.embed_tokens.weight",
            artifact.descriptor("model.language_model.embed_tokens.weight")?,
            [VOCAB, WIDTH],
        )?;
        let embed = artifact.matrix_handle("model.language_model.embed_tokens.weight")?;
        // `Yowie-2B` ties `lm_head.weight` to `embed_tokens.weight`.
        let lm_head = artifact.matrix_handle("lm_head.weight").unwrap_or(embed);
        let final_norm = {
            let (_, off, elems) = artifact.f32_slice("model.language_model.norm.weight")?;
            if elems != WIDTH {
                return Err(Error::InvalidFormat(format!(
                    "tensor model.language_model.norm.weight has {elems} elements, expected {WIDTH}"
                )));
            }
            off
        };
        let lt2 = Lt2Weights::try_resolve(&artifact);
        let mtp = MtpWeights::try_resolve(&artifact);
        let loop_depth = if lt2.is_some() { 3 } else { 1 };
        let tokenizer = tokenizer_job
            .join()
            .map_err(|_| Error::Tokenizer("tokenizer loader thread panicked".into()))??;

        let rot512_2048 = SignedHadamard512::new(&ctx, &deterministic_signs(WIDTH))?;

        let dev = ctx.device();
        let kv_format = if profile.kv_bits == 4 {
            KvFormat::Q4
        } else {
            KvFormat::Q8
        };

        let mut recurrent = Vec::with_capacity(18);
        for _ in 0..18 {
            recurrent.push(RecurrentState::new(&ctx)?);
        }

        let init_cap = INITIAL_KV_CAPACITY.min(profile.hot_kv_capacity);
        let kv_bytes = init_cap * kv_format.token_bytes();
        let mut attention_caches = Vec::with_capacity(6);
        for _ in 0..6 {
            attention_caches.push(FullAttentionCache {
                k_cache: MetalBuffer::empty(dev, kv_bytes)?,
                v_cache: MetalBuffer::empty(dev, kv_bytes)?,
            });
        }
        let mtp_kv = if mtp.is_some() {
            Some(FullAttentionCache {
                k_cache: MetalBuffer::empty(dev, kv_bytes)?,
                v_cache: MetalBuffer::empty(dev, kv_bytes)?,
            })
        } else {
            None
        };

        let m = profile.prefill_rows;
        let (lt2_recurrent, lt2_attention, lt2_h_pre, lt2_mid, lt2_halt_out) =
            if let Some(lt2_w) = lt2 {
                let mut lrec = Vec::with_capacity(LT2_MAX_EXTRA_PASSES);
                let mut lattn = Vec::with_capacity(LT2_MAX_EXTRA_PASSES);
                for _ in 0..LT2_MAX_EXTRA_PASSES {
                    let mut recs = Vec::with_capacity(9);
                    for _ in 0..9 {
                        recs.push(RecurrentState::new(&ctx)?);
                    }
                    let mut attns = Vec::with_capacity(3);
                    for _ in 0..3 {
                        attns.push(FullAttentionCache {
                            k_cache: MetalBuffer::empty(dev, kv_bytes)?,
                            v_cache: MetalBuffer::empty(dev, kv_bytes)?,
                        });
                    }
                    lrec.push(recs);
                    lattn.push(attns);
                }
                (
                    lrec,
                    lattn,
                    Some(MetalBuffer::empty(dev, m * WIDTH * 4)?),
                    Some(MetalBuffer::empty(dev, m * lt2_w.rank.max(256) * 4)?),
                    Some(MetalBuffer::empty(dev, 4)?),
                )
            } else {
                (Vec::new(), Vec::new(), None, None, None)
            };

        let nvme_layers = 6 + if lt2.is_some() {
            3 * LT2_MAX_EXTRA_PASSES
        } else {
            0
        };
        let nvme_kv = QsaNvmeKvStore::new(
            &ctx,
            nvme_layers,
            KvFormat::Q4,
            profile.hot_kv_capacity as u32,
            parent,
        )?;
        let centroid_i8 =
            MetalBuffer::empty(dev, QSA_SUBBLOCKS_PER_PAGE * (KV_HEADS as usize) * 256)?;
        let centroid_scales =
            MetalBuffer::empty(dev, QSA_SUBBLOCKS_PER_PAGE * (KV_HEADS as usize) * 4)?;

        // 2048 partial rows (16.9 MiB, independent of context) let a 512-row prefill split 4 ways
        // and an 8-row verify 256 ways over a long prefix. `encode_forward_step` rejects blocks
        // wider than `m`; the only other attention call uses one row, so `tokens <= workspace.rows`.
        let workspace = AttentionWorkspace::new(&ctx, m.max(2048) as u32)?;
        let rope_rows_buf = MetalBuffer::empty(dev, m * 16)?;
        let token_ids_buf = MetalBuffer::empty(dev, m * 4)?;
        let hidden = MetalBuffer::empty(dev, m * WIDTH * 4)?;
        let hidden_alt = MetalBuffer::empty(dev, m * WIDTH * 4)?;
        let normed = MetalBuffer::empty(dev, m * WIDTH * 4)?;
        let rotated_width = MetalBuffer::empty(dev, m * WIDTH * 4)?;
        let branch = MetalBuffer::empty(dev, m * WIDTH * 4)?;
        let qkv = MetalBuffer::empty(dev, m * CONV_CHANNELS as usize * 4)?;
        let convolved = MetalBuffer::empty(dev, m * CONV_CHANNELS as usize * 4)?;
        let gdn_gate = MetalBuffer::empty(dev, m * GDN_OUT_WIDTH as usize * 4)?;
        let alpha = MetalBuffer::empty(dev, m * GDN_HEADS as usize * 4)?;
        let raw_beta = MetalBuffer::empty(dev, m * GDN_HEADS as usize * 4)?;
        let decay = MetalBuffer::empty(dev, m * GDN_HEADS as usize * 4)?;
        let beta = MetalBuffer::empty(dev, m * GDN_HEADS as usize * 4)?;
        let gdn_out = MetalBuffer::empty(dev, m * GDN_OUT_WIDTH as usize * 4)?;
        let attn_qg = MetalBuffer::empty(dev, m * 4096 * 4)?;
        let attn_k = MetalBuffer::empty(dev, m * 512 * 4)?;
        let attn_v = MetalBuffer::empty(dev, m * 512 * 4)?;
        let attn_q = MetalBuffer::empty(dev, m * 2048 * 4)?;
        let attn_gate = MetalBuffer::empty(dev, m * 2048 * 4)?;
        let attn_out = MetalBuffer::empty(dev, m * 2048 * 4)?;
        let ffn_gate = MetalBuffer::empty(dev, m * FFN * 4)?;
        let ffn_up = MetalBuffer::empty(dev, m * FFN * 4)?;
        let ffn_prod = MetalBuffer::empty(dev, m * FFN * 4)?;
        let logits = MetalBuffer::empty(dev, MAX_VERIFY_TOKENS * VOCAB * 4)?;
        let lora_mid = MetalBuffer::empty(dev, m * (LORA_MAX_RANK as usize) * 4)?;
        let mtp_token_ids_buf = MetalBuffer::empty(dev, m * 4)?;
        let mtp_h_buf = MetalBuffer::empty(dev, (MAX_VERIFY_TOKENS + 1) * WIDTH * 4)?;
        // One compact logits row per draft-round row (row stride = the lm_head slice the MTP
        // scores), so a whole chain is sampled with a single multi-row greedy/top-k pass.
        let mtp_slice_vocab = (artifact.matrix_at(lm_head).0.rows() as usize).min(MTP_VOCAB_SLICE);
        let mtp_logits_buf = MetalBuffer::empty(dev, (MTP_MAX_DRAFTS + 1) * mtp_slice_vocab * 4)?;

        let disk_cache = parent
            .zip(prompt_cache_key(&artifact.header.payload_sha256))
            .and_then(|(dir, key)| {
                DiskCache::open(
                    &dir.join(".prompt-cache"),
                    key,
                    kv_format,
                    profile.prompt_cache_bytes,
                )
            });
        let ane = AneState::start();
        let engine = Self {
            model_path: model_path_buf,
            shaders,
            proj,
            ops,
            sampling,
            lora_kernels,
            vision: None,
            has_vision_region,
            aux: None,
            has_aux_region,
            lora_active: false,
            lora_mid,
            lt2,
            loop_depth,
            lt2_recurrent,
            lt2_attention,
            lt2_h_pre,
            lt2_mid,
            lt2_halt_out,
            mtp,
            mtp_kv,
            mtp_pos: 0,
            mtp_token_ids_buf,
            mtp_h_buf,
            mtp_logits_buf,
            ane,
            vision_ane: None,
            vision_ane_decision: None,
            rope_rows_buf,
            artifact,
            layers,
            embed,
            lm_head,
            final_norm,
            tokenizer,
            rot512_2048,
            kv_capacity: init_cap,
            profile,
            recurrent,
            attention_caches,
            workspace,
            nvme_kv,
            hot_base_pos: 0,
            sparse_kv: None,
            centroid_i8,
            centroid_scales,
            yarn_factor: 1.0,
            kv_format,
            position: 0,
            rope_delta: 0,
            token_ids_buf,
            hidden,
            hidden_alt,
            normed,
            rotated_width,
            branch,
            qkv,
            convolved,
            gdn_gate,
            alpha,
            raw_beta,
            decay,
            beta,
            gdn_out,
            attn_qg,
            attn_k,
            attn_v,
            attn_q,
            attn_gate,
            attn_out,
            ffn_gate,
            ffn_up,
            ffn_prod,
            logits,
            score_logits: None,
            ctx,
            rep_penalty: 1.0,
            presence_penalty: 0.0,
            recent_token_counts: Vec::new(),
            dry_scratch: Vec::new(),
            active_tokens: Vec::new(),
            prefix_cache: Vec::with_capacity(profile.prefix_checkpoints),
            cache_tick: 0,
            disk_cache,
            last_encode_ms: 0.0,
            last_dispatches: 0,
            last_cpu_ms: 0.0,
        };
        Ok(engine)
    }

    #[must_use]
    pub const fn loop_depth(&self) -> usize {
        self.loop_depth
    }

    #[must_use]
    pub const fn has_lt2(&self) -> bool {
        self.lt2.is_some()
    }

    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.has_vision_region || self.vision.is_some()
    }

    #[must_use]
    pub const fn vision_loaded(&self) -> bool {
        self.vision.is_some()
    }

    #[must_use]
    pub const fn nvme_spilled(&self) -> bool {
        self.nvme_kv.has_spilled()
    }

    #[must_use]
    pub const fn has_aux(&self) -> bool {
        self.has_aux_region || self.aux.is_some()
    }

    /// Switch the full-attention KV cache format (`KvFormat::Q8` or `KvFormat::Q4`) and clear prefix checkpoints.
    #[cfg(test)]
    pub(crate) fn set_kv_format(&mut self, format: KvFormat) {
        if format != self.kv_format
            && let Some(disk) = self.disk_cache.take()
        {
            self.disk_cache = disk.reopen(format);
        }
        self.kv_format = format;
        self.reallocate_kv_buffers();
        self.prefix_cache.clear();
        self.reset();
    }

    /// Reallocate the KV caches for the current format and capacity, dropping their contents.
    ///
    /// Each layer gets its own allocation, as it does at construction: `MetalBuffer` is
    /// handle-based, so handing the same buffer to two layers would make them overwrite each
    /// other's cache.
    ///
    /// If the allocation fails the old buffers stay in place, so the cache keeps its old size;
    /// the next `ensure_kv_capacity` then reallocates at the new format's size.
    fn reallocate_kv_buffers(&mut self) {
        let bytes = self.kv_capacity * self.kv_format.token_bytes();
        let dev = self.ctx.device();
        let count = self.attention_caches.len()
            + self.lt2_attention.iter().map(Vec::len).sum::<usize>()
            + usize::from(self.mtp_kv.is_some());
        // Stage every allocation first: if one fails, all old buffers stay in place
        // instead of leaving a mix of old- and new-sized caches behind.
        let mut staged = Vec::with_capacity(count);
        for _ in 0..count {
            match (
                MetalBuffer::empty(dev, bytes),
                MetalBuffer::empty(dev, bytes),
            ) {
                (Ok(k), Ok(v)) => staged.push((k, v)),
                _ => return,
            }
        }
        let mut staged = staged.into_iter();
        let mut swap = |cache: &mut FullAttentionCache| {
            if let Some((k, v)) = staged.next() {
                cache.k_cache = k;
                cache.v_cache = v;
            }
        };
        for cache in &mut self.attention_caches {
            swap(cache);
        }
        for pass_caches in &mut self.lt2_attention {
            for cache in pass_caches {
                swap(cache);
            }
        }
        if let Some(cache) = &mut self.mtp_kv {
            swap(cache);
        }
    }

    /// The KV cache buffers and the capacity they are sized for, for tests that assert the
    /// buffers match the current KV format.
    #[cfg(test)]
    pub(crate) fn kv_cache_geometry(&self) -> (Vec<(usize, usize)>, usize) {
        (
            self.attention_caches
                .iter()
                .map(|c| (c.k_cache.length(), c.v_cache.length()))
                .collect(),
            self.kv_capacity,
        )
    }

    pub fn reset(&mut self) {
        self.position = 0;
        self.mtp_pos = 0;
        self.hot_base_pos = 0;
        self.rope_delta = 0;
        self.yarn_factor = 1.0;
        self.active_tokens.clear();
        self.recent_token_counts.clear();
        self.dry_scratch.clear();
        self.nvme_kv.reset();
        for r in &self.recurrent {
            r.clear();
        }
        for pass in &self.lt2_recurrent {
            for r in pass {
                r.clear();
            }
        }
    }

    /// Async twin: awaits the copy batch instead of blocking the worker thread.
    /// The disk persist is queued only after completion (its writer reads the buffers).
    async fn save_prefix_checkpoint_async(
        &mut self,
        prefix_tokens: &[u32],
        pinned_system: bool,
    ) -> crate::Result<()> {
        if let Some(mut prep) = self.save_checkpoint_prep(prefix_tokens, pinned_system)? {
            if let Some(batch) = prep.batch.take() {
                batch.commit_and_await().await?;
            }
            self.finish_save_checkpoint(prep);
        }
        Ok(())
    }

    fn finish_save_checkpoint(&mut self, prep: CheckpointPrep) {
        self.prefix_cache.push(PrefixCheckpoint {
            tokens: prep.tokens,
            rope_delta: prep.rope_delta,
            recurrent: prep.recurrent,
            attn_kv: prep.attn_kv,
            mtp_kv: prep.mtp_kv,
            mtp_h_last: prep.mtp_h_last,
            last_used_tick: prep.last_used_tick,
            pinned_system: prep.pinned_system,
        });
        self.persist_checkpoint(self.prefix_cache.len() - 1);
    }

    fn save_checkpoint_prep(
        &mut self,
        prefix_tokens: &[u32],
        pinned_system: bool,
    ) -> crate::Result<Option<CheckpointPrep>> {
        let prefix_len = prefix_tokens.len();
        if self.loop_depth > 1
            || self.nvme_kv.has_spilled()
            || prefix_len < 8
            || prefix_len != self.position
            || self.rope_delta != 0
        {
            return Ok(None);
        }
        self.cache_tick += 1;
        let tick = self.cache_tick;
        if let Some(idx) = self
            .prefix_cache
            .iter()
            .position(|ckpt| ckpt.tokens == prefix_tokens)
        {
            let existing = &mut self.prefix_cache[idx];
            existing.last_used_tick = tick;
            existing.pinned_system |= pinned_system;
            self.persist_checkpoint(idx);
            return Ok(None);
        }
        if !self.make_room_for_checkpoint(self.checkpoint_bytes(prefix_len)) {
            return Ok(None);
        }
        let dev = self.ctx.device();
        let state_bytes = (GDN_HEADS * GDN_DIM * GDN_DIM) as usize * 2;
        let hist_bytes = (CONV_CHANNELS as usize) * 3 * 4;
        let attn_bytes = prefix_len * self.kv_format.token_bytes();

        let mut rec_bufs = Vec::with_capacity(self.recurrent.len());
        for _ in &self.recurrent {
            rec_bufs.push((
                MetalBuffer::empty(dev, state_bytes)?,
                MetalBuffer::empty(dev, hist_bytes)?,
            ));
        }
        let mut attn_bufs = Vec::with_capacity(self.attention_caches.len());
        for _ in &self.attention_caches {
            attn_bufs.push((
                MetalBuffer::empty(dev, attn_bytes)?,
                MetalBuffer::empty(dev, attn_bytes)?,
            ));
        }

        let mut batch = CommandBatch::new(&self.ctx)?;
        let mut copies = Vec::with_capacity(48);
        for (rstate, (dst_s, dst_h)) in self.recurrent.iter().zip(&rec_bufs) {
            copies.push(BufferCopyRequest {
                source: &rstate.state,
                source_offset: 0,
                destination: dst_s,
                destination_offset: 0,
                size: state_bytes,
            });
            copies.push(BufferCopyRequest {
                source: &rstate.history,
                source_offset: 0,
                destination: dst_h,
                destination_offset: 0,
                size: hist_bytes,
            });
        }
        for (acache, (dst_k, dst_v)) in self.attention_caches.iter().zip(&attn_bufs) {
            copies.push(BufferCopyRequest {
                source: &acache.k_cache,
                source_offset: 0,
                destination: dst_k,
                destination_offset: 0,
                size: attn_bytes,
            });
            copies.push(BufferCopyRequest {
                source: &acache.v_cache,
                source_offset: 0,
                destination: dst_v,
                destination_offset: 0,
                size: attn_bytes,
            });
        }
        let (mtp_kv_bufs, mtp_h_last_buf) = if let Some(mtp_cache) = &self.mtp_kv
            && self.mtp_pos >= prefix_len.saturating_sub(1)
            && prefix_len >= 2
        {
            let mtp_bytes = (prefix_len - 1) * self.kv_format.token_bytes();
            let mk = MetalBuffer::empty(dev, mtp_bytes)?;
            let mv = MetalBuffer::empty(dev, mtp_bytes)?;
            let mh = MetalBuffer::empty(dev, WIDTH * 4)?;
            (Some((mtp_cache, mk, mv, mtp_bytes)), Some(mh))
        } else {
            (None, None)
        };
        if let (Some((mtp_cache, mk, mv, mtp_bytes)), Some(mh)) = (&mtp_kv_bufs, &mtp_h_last_buf) {
            copies.push(BufferCopyRequest {
                source: &mtp_cache.k_cache,
                source_offset: 0,
                destination: mk,
                destination_offset: 0,
                size: *mtp_bytes,
            });
            copies.push(BufferCopyRequest {
                source: &mtp_cache.v_cache,
                source_offset: 0,
                destination: mv,
                destination_offset: 0,
                size: *mtp_bytes,
            });
            copies.push(BufferCopyRequest {
                source: &self.mtp_h_buf,
                source_offset: 0,
                destination: mh,
                destination_offset: 0,
                size: WIDTH * 4,
            });
        }
        batch.blit_buffer_copies(copies)?;
        Ok(Some(CheckpointPrep {
            batch: Some(batch),
            tokens: prefix_tokens.to_vec(),
            rope_delta: self.rope_delta,
            recurrent: rec_bufs,
            attn_kv: attn_bufs,
            mtp_kv: mtp_kv_bufs.map(|(_, mk, mv, _)| (mk, mv)),
            mtp_h_last: mtp_h_last_buf,
            last_used_tick: tick,
            pinned_system,
        }))
    }

    /// Evict the least valuable in-memory checkpoints until one more of `incoming` bytes fits;
    /// `false` (nothing evicted) when it never can.
    fn make_room_for_checkpoint(&mut self, incoming: u64) -> bool {
        let cap = self.profile.budget_bytes / 4;
        if incoming > cap {
            return false;
        }
        let mut total: u64 = self
            .prefix_cache
            .iter()
            .map(|c| self.checkpoint_bytes(c.tokens.len()))
            .sum();
        while (self.prefix_cache.len() >= self.profile.prefix_checkpoints || total + incoming > cap)
            && let Some((evict_idx, _)) = self
                .prefix_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, ckpt)| (ckpt.pinned_system, ckpt.last_used_tick))
        {
            total -= self.checkpoint_bytes(self.prefix_cache[evict_idx].tokens.len());
            self.prefix_cache.swap_remove(evict_idx);
        }
        true
    }

    fn checkpoint_bytes(&self, prefix_len: usize) -> u64 {
        self.checkpoint_section_lens(prefix_len)
            .iter()
            .sum::<usize>() as u64
    }

    /// Bytes of each checkpoint section for a `prefix_len` prefix, in `PrefixCheckpoint` order:
    /// (state, history) per GDN layer, (K, V) per attention layer, and optional MTP `(K, V, h_last)`.
    fn checkpoint_section_lens(&self, prefix_len: usize) -> Vec<usize> {
        let state_bytes = (GDN_HEADS * GDN_DIM * GDN_DIM) as usize * 2;
        let hist_bytes = (CONV_CHANNELS as usize) * 3 * 4;
        let attn_bytes = prefix_len * self.kv_format.token_bytes();
        let mut lens = Vec::with_capacity(51);
        for _ in &self.recurrent {
            lens.extend([state_bytes, hist_bytes]);
        }
        for _ in &self.attention_caches {
            lens.extend([attn_bytes, attn_bytes]);
        }
        if self.mtp.is_some() && prefix_len >= 2 {
            let mtp_bytes = (prefix_len - 1) * self.kv_format.token_bytes();
            lens.extend([mtp_bytes, mtp_bytes, WIDTH * 4]);
        }
        lens
    }

    /// Queue checkpoint `idx` for the on-disk cache (or mark its file used).
    fn persist_checkpoint(&self, idx: usize) {
        let (Some(disk), Some(ckpt)) = (&self.disk_cache, self.prefix_cache.get(idx)) else {
            return;
        };
        let mut raw_bufs: Vec<&MetalBuffer> = ckpt
            .recurrent
            .iter()
            .chain(&ckpt.attn_kv)
            .flat_map(|(a, b)| [a, b])
            .collect();
        if self.mtp.is_some() && ckpt.tokens.len() >= 2 {
            let (Some((mk, mv)), Some(mh)) = (&ckpt.mtp_kv, &ckpt.mtp_h_last) else {
                eprintln!(
                    "warning: prompt-cache persist skipped for checkpoint {idx}: MTP KV buffers missing"
                );
                return;
            };
            raw_bufs.extend([mk, mv, mh]);
        }
        let section_lens = self.checkpoint_section_lens(ckpt.tokens.len());
        if raw_bufs.len() != section_lens.len() {
            eprintln!(
                "warning: prompt-cache persist skipped for checkpoint {idx}: {} in-memory buffers vs {} checkpoint sections",
                raw_bufs.len(),
                section_lens.len()
            );
            return;
        }
        let buffers = raw_bufs
            .into_iter()
            .zip(section_lens)
            .map(|(buffer, len)| (buffer.clone(), len))
            .collect();
        disk.persist(
            &ckpt.tokens,
            ckpt.rope_delta,
            0,
            ckpt.pinned_system,
            buffers,
        );
    }

    /// Async twin: awaits both restore batches instead of blocking the worker thread.
    async fn restore_or_advance_prefix_async(
        &mut self,
        prompt_ids: &[u32],
    ) -> crate::Result<usize> {
        match self.restore_prep(prompt_ids)? {
            RestorePrep::Ready(reused) => Ok(reused),
            RestorePrep::Restored(mut prep) => {
                if let Some(batch) = prep.batch.take()
                    && let Err(e) = batch.commit_and_await().await
                {
                    return Err(self.restore_failed(prep.ckpt_idx, e));
                }
                self.apply_restore_state(&prep);
                if let Some(mtp_batch) = prep.mtp_batch.take() {
                    mtp_batch.commit_and_await().await?;
                    self.mtp_pos = prep.matched;
                }
                Ok(prep.matched)
            }
        }
    }

    fn restore_failed(&mut self, ckpt_idx: usize, e: nano_metal::Error) -> Error {
        self.reset();
        self.prefix_cache.swap_remove(ckpt_idx);
        e.into()
    }

    fn apply_restore_state(&mut self, prep: &RestoreBatch) {
        self.position = prep.matched;
        self.mtp_pos = prep.restored_mtp_len;
        self.hot_base_pos = 0;
        self.rope_delta = prep.rope_delta;
        self.active_tokens.clone_from(&prep.tokens);
        self.recent_token_counts.clear();
        self.dry_scratch.clear();
    }

    fn restore_prep(&mut self, prompt_ids: &[u32]) -> crate::Result<RestorePrep> {
        if prompt_ids.len() <= 1 || self.loop_depth > 1 || self.nvme_kv.has_spilled() {
            self.reset();
            return Ok(RestorePrep::Ready(0));
        }
        let max_reusable = prompt_ids.len() - 1;
        let resident_lcp = self
            .active_tokens
            .iter()
            .zip(prompt_ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(max_reusable);
        let mut best_ckpt_idx = self
            .prefix_cache
            .iter()
            .enumerate()
            .filter(|(_, ckpt)| {
                ckpt.tokens.len() <= max_reusable
                    && ckpt.tokens.len() <= self.profile.hot_kv_capacity
                    && prompt_ids.starts_with(&ckpt.tokens)
            })
            .max_by_key(|(_, ckpt)| ckpt.tokens.len())
            .map(|(idx, _)| idx);
        let mut best_ckpt_len = best_ckpt_idx.map_or(0, |idx| self.prefix_cache[idx].tokens.len());
        let resident_usable =
            resident_lcp == self.position && self.position > 0 && self.rope_delta == 0;

        // A longer prefix on disk is mapped zero-copy and joins the in-memory checkpoints.
        // (The map is mmap + header validation only; buffers wrap the mapping zero-copy.)
        if let Some(disk) = &self.disk_cache
            && let Some(loaded) = disk.load(
                &self.ctx,
                prompt_ids,
                max_reusable,
                best_ckpt_len.max(if resident_usable { resident_lcp } else { 0 }),
                |len| self.checkpoint_section_lens(len),
            )
            && loaded.header.tokens.len() <= self.profile.hot_kv_capacity
            && self.make_room_for_checkpoint(self.checkpoint_bytes(loaded.header.tokens.len()))
        {
            let mut buffers = loaded.buffers.into_iter();
            let (recurrent, attn_kv) = {
                let mut pairs = std::iter::from_fn(|| Some((buffers.next()?, buffers.next()?)));
                let recurrent = pairs.by_ref().take(self.recurrent.len()).collect();
                let attn_kv = pairs.by_ref().take(self.attention_caches.len()).collect();
                (recurrent, attn_kv)
            };
            let (mtp_kv, mtp_h_last) = if self.mtp.is_some() && loaded.header.tokens.len() >= 2 {
                match (buffers.next(), buffers.next(), buffers.next()) {
                    (Some(mk), Some(mv), Some(mh)) => (Some((mk, mv)), Some(mh)),
                    _ => (None, None),
                }
            } else {
                (None, None)
            };
            best_ckpt_len = loaded.header.tokens.len();
            self.prefix_cache.push(PrefixCheckpoint {
                tokens: loaded.header.tokens,
                rope_delta: loaded.header.rope_delta,
                recurrent,
                attn_kv,
                mtp_kv,
                mtp_h_last,
                last_used_tick: self.cache_tick,
                pinned_system: loaded.header.pinned,
            });
            best_ckpt_idx = Some(self.prefix_cache.len() - 1);
        }

        if resident_usable && best_ckpt_len <= resident_lcp {
            self.active_tokens.truncate(resident_lcp);
            return Ok(RestorePrep::Ready(resident_lcp));
        }

        if let Some(ckpt_idx) = best_ckpt_idx {
            let matched = self.prefix_cache[ckpt_idx].tokens.len();
            self.ensure_kv_capacity(matched)?;
            self.cache_tick += 1;
            self.prefix_cache[ckpt_idx].last_used_tick = self.cache_tick;
            if let Some(disk) = &self.disk_cache {
                disk.touch(&self.prefix_cache[ckpt_idx].tokens);
            }
            let ckpt = &self.prefix_cache[ckpt_idx];
            let state_bytes = (GDN_HEADS * GDN_DIM * GDN_DIM) as usize * 2;
            let hist_bytes = (CONV_CHANNELS as usize) * 3 * 4;
            let attn_bytes = matched * self.kv_format.token_bytes();

            let mut batch = CommandBatch::new(&self.ctx)?;
            let mut copies = Vec::with_capacity(48);
            for (rstate, (src_s, src_h)) in self.recurrent.iter().zip(&ckpt.recurrent) {
                copies.push(BufferCopyRequest {
                    source: src_s,
                    source_offset: 0,
                    destination: &rstate.state,
                    destination_offset: 0,
                    size: state_bytes,
                });
                copies.push(BufferCopyRequest {
                    source: src_h,
                    source_offset: 0,
                    destination: &rstate.history,
                    destination_offset: 0,
                    size: hist_bytes,
                });
            }
            if resident_lcp < matched {
                for (acache, (src_k, src_v)) in self.attention_caches.iter().zip(&ckpt.attn_kv) {
                    copies.push(BufferCopyRequest {
                        source: src_k,
                        source_offset: 0,
                        destination: &acache.k_cache,
                        destination_offset: 0,
                        size: attn_bytes,
                    });
                    copies.push(BufferCopyRequest {
                        source: src_v,
                        source_offset: 0,
                        destination: &acache.v_cache,
                        destination_offset: 0,
                        size: attn_bytes,
                    });
                }
            }
            let restored_mtp_len = if let (Some(dst_mtp), Some((src_mk, src_mv)), Some(src_mh)) =
                (&self.mtp_kv, &ckpt.mtp_kv, &ckpt.mtp_h_last)
                && matched >= 2
            {
                let mtp_bytes = (matched - 1) * self.kv_format.token_bytes();
                copies.push(BufferCopyRequest {
                    source: src_mk,
                    source_offset: 0,
                    destination: &dst_mtp.k_cache,
                    destination_offset: 0,
                    size: mtp_bytes,
                });
                copies.push(BufferCopyRequest {
                    source: src_mv,
                    source_offset: 0,
                    destination: &dst_mtp.v_cache,
                    destination_offset: 0,
                    size: mtp_bytes,
                });
                copies.push(BufferCopyRequest {
                    source: src_mh,
                    source_offset: 0,
                    destination: &self.mtp_h_buf,
                    destination_offset: 0,
                    size: WIDTH * 4,
                });
                matched - 1
            } else {
                0
            };
            if let Err(e) = batch.blit_buffer_copies(copies) {
                return Err(self.restore_failed(ckpt_idx, e));
            }
            let rope_delta = ckpt.rope_delta;
            let restored_tokens = ckpt.tokens.clone();
            let mtp_batch =
                if restored_mtp_len == matched.saturating_sub(1) && matched < prompt_ids.len() {
                    let mut mtp_batch = CommandBatch::new(&self.ctx)?;
                    let h_buf = self.mtp_h_buf.clone();
                    self.encode_mtp_step(
                        &mut mtp_batch,
                        &[prompt_ids[matched]],
                        None,
                        (&h_buf, 0),
                        restored_mtp_len,
                        false,
                        0,
                    )?;
                    Some(mtp_batch)
                } else {
                    None
                };
            return Ok(RestorePrep::Restored(Box::new(RestoreBatch {
                batch: Some(batch),
                mtp_batch,
                ckpt_idx,
                matched,
                restored_mtp_len,
                rope_delta,
                tokens: restored_tokens,
            })));
        }

        self.reset();
        Ok(RestorePrep::Ready(0))
    }

    #[must_use]
    pub fn device_name(&self) -> String {
        self.ctx.device_name()
    }

    #[must_use]
    pub fn ane_status(&self) -> serde_json::Value {
        self.ane.status_json()
    }
    /// Sizing chosen for this device at open.
    #[must_use]
    pub const fn memory_profile(&self) -> MemoryProfile {
        self.profile
    }

    fn take_ane(&mut self) -> Option<Box<AneFfnOffload>> {
        match std::mem::replace(&mut self.ane, AneState::Busy) {
            AneState::Ready(offload) => Some(offload),
            AneState::Pending(rx) => {
                // Still compiling: this chunk runs on the GPU instead of waiting.
                let prog = match rx.try_recv() {
                    Ok(prog) => prog,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        self.ane = AneState::Pending(rx);
                        return None;
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        Err(Error::InvalidFormat("ANE compile thread exited".into()))
                    }
                };
                let checked = prog.and_then(|prog| self.check_ane(&prog));
                match checked {
                    Ok(Ok(offload)) => Some(offload),
                    Ok(Err(reason)) => {
                        self.ane = AneState::Off(reason);
                        None
                    }
                    Err(e) => {
                        self.ane = AneState::Off(e.to_string());
                        None
                    }
                }
            }
            other => {
                self.ane = other;
                None
            }
        }
    }

    /// Run the first `CALIBRATION_LAYERS` FFNs on the ANE and on the GPU at the prefill batch
    /// size, each in one command batch as prefill encodes them. The ANE is kept (`Ok(Ok(_))`)
    /// only if it agrees with the GPU and is faster on this chip; otherwise `Ok(Err(reason))`.
    #[expect(unsafe_code)]
    fn check_ane(
        &mut self,
        prog: &nano_metal::ane::Program,
    ) -> crate::Result<Result<Box<AneFfnOffload>, String>> {
        let mut offload = AneFfnOffload::new(&self.ctx, &self.shaders, prog)?;
        if !offload.resolve_ffn_handles(&self.artifact)? {
            return Ok(Err(
                "an FFN layer is not three INT4_G64/INT3_G64 matrices".into()
            ));
        }
        let (_, tol) = check_rows_and_tolerance();
        let rows = self.profile.prefill_rows.min(ANE_MAX_ROWS);
        unsafe {
            let slice = &mut self.normed.as_mut_slice::<f32>()[..rows * WIDTH];
            for (i, v) in slice.iter_mut().enumerate() {
                *v = ((i as f32) * 0.017).sin() * 0.5;
            }
        }
        let (mut ane_s, mut gpu_s) = (f64::INFINITY, f64::INFINITY);
        // The first pass warms pipelines and the ANE model; keep each path's best time.
        for _ in 0..2 {
            offload.reset_status();
            let mut stage = CommandBatch::new(&self.ctx)?;
            if !offload.stage_layer(&mut stage, &self.artifact, 0, 0)? {
                return Ok(Err("layer 0 is not INT4_G64".into()));
            }
            stage.commit_and_wait()?;
            let start = Instant::now();
            let mut batch = CommandBatch::new(&self.ctx)?;
            for l in 0..CALIBRATION_LAYERS {
                // The GPU stages layer l + 1 while the ANE evaluates layer l.
                let next = (l + 1 < CALIBRATION_LAYERS).then_some(l + 1);
                if !offload.encode_layer_ffn(
                    &mut batch,
                    &self.artifact,
                    l,
                    next,
                    &self.normed,
                    &self.branch,
                    rows as u32,
                )? {
                    return Ok(Err(format!("no ANE function for {rows} rows")));
                }
            }
            batch.commit_and_wait()?;
            if !offload.finish_and_check() {
                return Ok(Err("ANE evaluation failed".into()));
            }
            ane_s = ane_s.min(start.elapsed().as_secs_f64());

            let start = Instant::now();
            let mut batch = CommandBatch::new(&self.ctx)?;
            for l in 0..CALIBRATION_LAYERS {
                let lw = self.layers[l];
                self.project_layer_matrix(
                    &mut batch,
                    lw.gate,
                    &self.normed,
                    &self.ffn_gate,
                    rows as u32,
                )?;
                self.project_layer_matrix(
                    &mut batch,
                    lw.up,
                    &self.normed,
                    &self.ffn_up,
                    rows as u32,
                )?;
                self.ops.swiglu(
                    &mut batch,
                    &self.ffn_gate,
                    &self.ffn_up,
                    &self.ffn_prod,
                    (rows * FFN) as u32,
                );
                self.project_layer_matrix(
                    &mut batch,
                    lw.down,
                    &self.ffn_prod,
                    &self.hidden_alt,
                    rows as u32,
                )?;
            }
            batch.commit_and_wait()?;
            gpu_s = gpu_s.min(start.elapsed().as_secs_f64());
        }
        // Both paths end with the last layer's FFN of the same input.
        let (gpu, ane) = unsafe {
            (
                &self.hidden_alt.as_slice::<f32>()[..rows * WIDTH],
                &self.branch.as_slice::<f32>()[..rows * WIDTH],
            )
        };
        let err = relative_difference(gpu, ane);
        if err.is_nan() || err > tol {
            return Ok(Err(format!("ANE check relative diff {err:.4} > {tol}")));
        }
        let per_layer_ms = |s: f64| s * 1e3 / CALIBRATION_LAYERS as f64;
        offload.layer_ms = (per_layer_ms(gpu_s), per_layer_ms(ane_s));
        if ane_s >= gpu_s {
            return Ok(Err(format!(
                "GPU is faster on this chip: an FFN layer at {rows} rows takes {:.2} ms on the GPU, {:.2} ms with the ANE",
                offload.layer_ms.0, offload.layer_ms.1
            )));
        }
        Ok(Ok(Box::new(offload)))
    }

    /// Introspection for tests: `(position, rope_delta, resident tokens, prefix checkpoints,
    /// prefill_rows)` after open.
    #[cfg(test)]
    pub(crate) const fn calibration_test_state(&self) -> (usize, i32, usize, usize, usize) {
        (
            self.position,
            self.rope_delta,
            self.active_tokens.len(),
            self.prefix_cache.len(),
            self.profile.prefill_rows,
        )
    }

    /// Format a single-turn user prompt using `Yowie-2B`'s chat template (maximum thinking enabled).
    #[must_use]
    pub fn format_chat_prompt(prompt: &str) -> String {
        Self::format_chat_prompt_with_system(Self::DEFAULT_SYSTEM_PROMPT, prompt)
    }

    /// Format a single-turn user prompt with a custom `system_prompt`.
    #[must_use]
    pub fn format_chat_prompt_with_system(system_prompt: &str, prompt: &str) -> String {
        Self::format_chat_messages(
            &[(String::from("user"), String::from(prompt))],
            Some(system_prompt),
        )
    }

    /// Format `messages` (`(role, content)` pairs) using `Yowie-2B`'s chat template,
    /// always leaving `<think>` open for the assistant. `system` overrides the default
    /// system prompt; a `system`-role entry replaces it (and is emitted in order), and
    /// the effective system block is emitted before the first non-system message (or at
    /// the end when there is none).
    #[must_use]
    pub fn format_chat_messages(messages: &[(String, String)], system: Option<&str>) -> String {
        let mut system_prompt = system.unwrap_or(Self::DEFAULT_SYSTEM_PROMPT).to_owned();
        let mut saw_system = false;
        let mut formatted = String::new();
        for (role, content) in messages {
            use std::fmt::Write as _;
            if role == "system" {
                system_prompt.clone_from(content);
                saw_system = true;
                let _ = write!(formatted, "<|im_start|>system\n{content}<|im_end|>\n");
            } else {
                if !saw_system {
                    saw_system = true;
                    let _ = write!(formatted, "<|im_start|>system\n{system_prompt}<|im_end|>\n");
                }
                let _ = write!(formatted, "<|im_start|>{role}\n{content}<|im_end|>\n");
            }
        }
        if !saw_system {
            use std::fmt::Write as _;
            let _ = write!(formatted, "<|im_start|>system\n{system_prompt}<|im_end|>\n");
        }
        formatted.push_str("<|im_start|>assistant\n<think>\n");
        formatted
    }

    /// Pre-prefill and pin a shared `prefix_text` (e.g. a system prompt + shared context) in `PrefixCache`
    /// so all subsequent agent prompts starting with `prefix_text` skip prefilling it!
    pub fn warm_prefix_cache(&mut self, prefix_text: &str) -> crate::Result<usize> {
        block_on_future(self.warm_prefix_cache_async(prefix_text))
    }

    /// Async twin of `warm_prefix_cache`: every GPU step is awaited, never waited on.
    pub async fn warm_prefix_cache_async(&mut self, prefix_text: &str) -> crate::Result<usize> {
        let ids = self.encode_text(prefix_text)?;
        if ids.len() < 8 {
            return Ok(0);
        }
        self.prefill_prefix_async(&ids).await?;
        // Best-effort: the prefix stays resident even when no checkpoint fits.
        let _ = self.save_prefix_checkpoint_async(&ids, true).await;
        Ok(ids.len())
    }

    /// Prefill `ids` into the resident state without saving a checkpoint, reusing the resident
    /// tokens or a checkpoint for any shared prefix, so a prompt that extends `ids` (the user's
    /// text so far, while they type) only prefills its remainder.
    pub fn prefill_prefix(&mut self, ids: &[u32]) -> crate::Result<()> {
        block_on_future(self.prefill_prefix_async(ids))
    }

    /// Async twin of `prefill_prefix`.
    pub async fn prefill_prefix_async(&mut self, ids: &[u32]) -> crate::Result<()> {
        if self.position == ids.len() && self.active_tokens == ids {
            return Ok(());
        }
        let mut start = self.restore_or_advance_prefix_async(ids).await?;
        while start < ids.len() {
            let end = (start + self.profile.prefill_rows).min(ids.len());
            let chunk = &ids[start..end];
            let is_last = end == ids.len();
            self.forward_step_async(
                Some(chunk),
                chunk.len(),
                Rope::Text(self.rope_delta),
                false,
                0,
                0,
            )
            .await?;
            self.position += chunk.len();
            self.active_tokens.extend_from_slice(chunk);
            if self.mtp.is_some()
                && !self.nvme_kv.has_spilled()
                && self.mtp_pos == start
                && end <= self.kv_capacity
            {
                let payload = self.artifact.payload_buffer.clone();
                let chunk_len = chunk.len();
                let mut mtp_batch = CommandBatch::new(&self.ctx)?;
                self.ops.rms_norm(
                    &mut mtp_batch,
                    &self.hidden,
                    &payload,
                    self.final_norm,
                    &self.normed,
                    WIDTH as u32,
                    chunk_len as u32,
                    EPSILON,
                );
                mtp_batch.blit_buffer_copies([BufferCopyRequest {
                    source: &self.normed,
                    source_offset: (chunk_len - 1) * WIDTH * 4,
                    destination: &self.mtp_h_buf,
                    destination_offset: 0,
                    size: WIDTH * 4,
                }])?;
                let normed_buf = self.normed.clone();
                if is_last {
                    if chunk_len >= 2 {
                        self.encode_mtp_step(
                            &mut mtp_batch,
                            &ids[start + 1..end],
                            None,
                            (&normed_buf, 0),
                            start,
                            false,
                            0,
                        )?;
                    }
                    mtp_batch.commit_and_await().await?;
                    self.mtp_pos = end.saturating_sub(1);
                } else {
                    self.encode_mtp_step(
                        &mut mtp_batch,
                        &ids[start + 1..=end],
                        None,
                        (&normed_buf, 0),
                        start,
                        false,
                        0,
                    )?;
                    mtp_batch.commit_and_await().await?;
                    self.mtp_pos = end;
                }
            }
            start = end;
        }
        Ok(())
    }

    /// Teacher-forced scoring of `ids` from an empty context, one entry per position. Backs the
    /// `OpenAI` `/v1/completions` `echo` + `logprobs` mode that evaluation harnesses use.
    pub fn score_tokens(&mut self, ids: &[u32]) -> crate::Result<Vec<TokenScore>> {
        block_on_future(self.score_tokens_async(ids))
    }

    /// Async twin of `score_tokens`.
    pub async fn score_tokens_async(&mut self, ids: &[u32]) -> crate::Result<Vec<TokenScore>> {
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= VOCAB) {
            return Err(Error::InvalidArgument(
                "ids must be 1+ token ids below the vocab size".into(),
            ));
        }
        let rows = self.profile.prefill_rows.min(SCORE_ROWS);
        let mut logits = match self.score_logits.take() {
            Some(buf) => buf,
            None => MetalBuffer::empty(self.ctx.device(), rows * VOCAB * 4)?,
        };
        // Generation keeps its small buffer; scoring borrows the wide one and always swaps back.
        std::mem::swap(&mut self.logits, &mut logits);
        self.reset();
        let scores = self.score_blocks_async(ids, rows).await;
        std::mem::swap(&mut self.logits, &mut logits);
        self.score_logits = Some(logits);
        self.reset();
        scores
    }

    #[expect(unsafe_code)]
    async fn score_blocks_async(
        &mut self,
        ids: &[u32],
        rows: usize,
    ) -> crate::Result<Vec<TokenScore>> {
        let threads = thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let empty = TokenScore {
            top: 0,
            top_logprob: 0.0,
            next_logprob: None,
        };
        let mut scores = vec![empty; ids.len()];
        for (b, block) in ids.chunks(rows).enumerate() {
            self.forward_step_async(
                Some(block),
                block.len(),
                Rope::Text(0),
                false,
                block.len(),
                0,
            )
            .await?;
            self.position += block.len();
            let logits = unsafe { &self.logits.as_slice::<f32>()[..block.len() * VOCAB] };
            let next = &ids[b * rows + 1..];
            let out = &mut scores[b * rows..b * rows + block.len()];
            // Single-threaded, these row statistics cost about as much as the GPU pass itself.
            let per = block.len().div_ceil(threads);
            thread::scope(|s| {
                for (c, (out, chunk)) in out
                    .chunks_mut(per)
                    .zip(logits.chunks(per * VOCAB))
                    .enumerate()
                {
                    s.spawn(move || {
                        for (r, (score, row)) in
                            out.iter_mut().zip(chunk.as_chunks::<VOCAB>().0).enumerate()
                        {
                            *score = row_score(row, next.get(c * per + r).copied());
                        }
                    });
                }
            });
        }
        Ok(scores)
    }

    /// Tokenize (if needed) and teacher-force `prompt`, returning each token's text with its score.
    pub fn score_prompt(&mut self, prompt: ScorePrompt) -> crate::Result<ScoredPrompt> {
        block_on_future(self.score_prompt_async(prompt))
    }

    /// Async twin of `score_prompt`.
    pub async fn score_prompt_async(&mut self, prompt: ScorePrompt) -> crate::Result<ScoredPrompt> {
        let ids = match prompt {
            ScorePrompt::Text(text) => self.encode_text(&text)?,
            ScorePrompt::Ids(ids) => ids,
        };
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= VOCAB) {
            return Err(Error::InvalidArgument(
                "prompt must be 1+ valid token ids".into(),
            ));
        }
        let scores = self.score_tokens_async(&ids).await?;
        let piece = |id: u32| {
            self.tokenizer.as_ref().map_or_else(
                || id.to_string(),
                |tok| String::from_utf8_lossy(tok.token_bytes(id)).into_owned(),
            )
        };
        let pieces = ids.iter().map(|&id| piece(id)).collect();
        let top_pieces = scores.iter().map(|s| piece(s.top)).collect();
        Ok(ScoredPrompt {
            ids,
            pieces,
            scores,
            top_pieces,
        })
    }

    pub fn encode_text(&self, text: &str) -> crate::Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Tokenizer("no tokenizer loaded".into()))?;
        Ok(tok.encode(text))
    }

    /// Whether `id` decodes to visible text: ordinary tokens plus the non-special added tokens
    /// (`<tool_call>`, `</tool_call>`, fim, `<tool_response>`, `<think>`, `</think>`).
    const fn is_text_token(id: u32) -> bool {
        id < 248_044 || matches!(id, 248_058..=248_069)
    }

    /// Decode token IDs to UTF-8 text, dropping special tokens.
    pub fn decode_tokens(&self, ids: &[u32]) -> crate::Result<String> {
        let Some(tok) = &self.tokenizer else {
            return Ok(format!("{ids:?}"));
        };
        let filtered: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&id| Self::is_text_token(id))
            .collect();
        Ok(tok.decode(&filtered))
    }

    /// Split `generated` tokens at the first `</think>` (`248_069`) when thinking is active.
    pub fn split_reasoning_and_text(&self, ids: &[u32]) -> crate::Result<(Option<String>, String)> {
        if let Some(end_pos) = ids.iter().position(|&id| id == THINK_END_ID) {
            let think_slice = ids[..end_pos]
                .iter()
                .copied()
                .filter(|&id| id != THINK_START_ID && id != THINK_END_ID)
                .collect::<Vec<_>>();
            let answer_slice = ids[end_pos + 1..]
                .iter()
                .copied()
                .filter(|&id| id != THINK_START_ID && id != THINK_END_ID)
                .collect::<Vec<_>>();
            let reasoning = self.decode_tokens(&think_slice)?;
            let answer = self.decode_tokens(&answer_slice)?;
            let r_trimmed = reasoning.trim().to_owned();
            Ok((
                (!r_trimmed.is_empty()).then_some(r_trimmed),
                answer.trim_start().to_owned(),
            ))
        } else if let Some(split_pos) = ids
            .iter()
            .position(|&id| matches!(id, TOOL_CALL_START_ID | FENCE_NEWLINE_ID | FENCE_BARE_ID))
        {
            let think_slice = ids[..split_pos]
                .iter()
                .copied()
                .filter(|&id| id != THINK_START_ID && id != THINK_END_ID)
                .collect::<Vec<_>>();
            let answer_slice = ids[split_pos..]
                .iter()
                .copied()
                .filter(|&id| id != THINK_START_ID && id != THINK_END_ID)
                .collect::<Vec<_>>();
            let reasoning = self.decode_tokens(&think_slice)?;
            let answer = self.decode_tokens(&answer_slice)?;
            let r_trimmed = reasoning.trim().to_owned();
            Ok((
                (!r_trimmed.is_empty()).then_some(r_trimmed),
                answer.trim_start().to_owned(),
            ))
        } else {
            Ok((None, self.decode_tokens(ids)?))
        }
    }

    /// Incrementally decode token `id` (whole UTF-8 characters only), keeping `<think>` and `</think>` visible.
    fn stream_token_piece(&self, pending: &mut Vec<u8>, id: u32) -> Option<String> {
        let tok = self.tokenizer.as_ref()?;
        if !Self::is_text_token(id) {
            return None;
        }
        tok.stream_piece(pending, id)
    }

    /// Flush bytes left in the streaming decoder at end of generation: decode whatever complete
    /// code points remain and emit U+FFFD for a trailing partial or invalid sequence.
    fn flush_stream_state(pending: &mut Vec<u8>) -> Option<String> {
        if pending.is_empty() {
            return None;
        }
        let bytes = std::mem::take(pending);
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if text.is_empty() { None } else { Some(text) }
    }

    fn project_layer_matrix(
        &self,
        batch: &mut CommandBatch,
        handle: MatrixHandle,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        let (mat, rotated) = self.artifact.matrix_at(handle);
        if rotated {
            if mat.columns() != WIDTH as u32 {
                return Err(Error::InvalidFormat(format!(
                    "unsupported rotated matrix width {}",
                    mat.columns()
                )));
            }
            self.proj.rotate512(
                batch,
                &self.rot512_2048,
                input,
                &self.rotated_width,
                tokens,
                false,
            )?;
            Ok(self
                .proj
                .matmul(batch, mat, &self.rotated_width, output, tokens)?)
        } else {
            Ok(self.proj.matmul(batch, mat, input, output, tokens)?)
        }
    }

    fn apply_lora_if_active(
        &self,
        batch: &mut CommandBatch,
        layer: usize,
        target: LoraTarget,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        if self.lora_active
            && let Some(aux) = &self.aux
            && let Some(mat) = aux.matrix(layer, target)
        {
            self.lora_kernels
                .apply(batch, mat, input, &self.lora_mid, output, tokens);
        }
    }

    /// Ensure hot KV capacity for `needed` total sequence tokens, growing up to
    /// `profile.hot_kv_capacity` in RAM and spilling older 64-token pages to `NVMe` beyond that
    /// (up to `MAX_CONTEXT_TOKENS = 1,048,576`).
    fn ensure_kv_capacity(&mut self, needed: usize) -> crate::Result<()> {
        if needed > MAX_CONTEXT_TOKENS {
            return Err(Error::InvalidArgument(format!(
                "sequence length {needed} exceeds the {MAX_CONTEXT_TOKENS}-token context window"
            )));
        }
        // Enable 4x Dynamic YaRN smoothly once the sequence exceeds 262,144 native tokens.
        if needed > NATIVE_CONTEXT_TOKENS as usize {
            let target_factor = ((needed as f32) / (NATIVE_CONTEXT_TOKENS as f32)).clamp(1.0, 4.0);
            if target_factor > self.yarn_factor {
                self.yarn_factor = target_factor;
            }
        }
        let hot_cap = self.profile.hot_kv_capacity;
        let hot_needed = needed.saturating_sub(self.hot_base_pos);
        if hot_needed <= self.kv_capacity {
            self.apply_kv_format_for_position(needed)?;
            return Ok(());
        }
        if hot_needed <= hot_cap {
            self.apply_kv_format_for_position(needed)?;
            if hot_needed <= self.kv_capacity {
                return Ok(());
            }
            let new_cap = hot_needed.next_power_of_two().min(hot_cap);
            self.grow_hot_kv_buffers(new_cap)?;
            return Ok(());
        }
        if self.kv_format != KvFormat::Q4 {
            self.convert_hot_kv_to_q4()?;
        }
        if self.kv_capacity < hot_cap {
            self.grow_hot_kv_buffers(hot_cap)?;
        }
        let incoming = needed.saturating_sub(self.position);
        self.spill_hot_kv_pages(incoming)
    }

    fn grow_hot_kv_buffers(&mut self, new_cap: usize) -> crate::Result<()> {
        let new_bytes = new_cap * self.kv_format.token_bytes();
        let hot_used = self.position.saturating_sub(self.hot_base_pos);
        let used_bytes = hot_used * self.kv_format.token_bytes();
        let dev = self.ctx.device();
        let mut batch = CommandBatch::new(&self.ctx)?;
        let mut grow_vec = |caches: &mut Vec<FullAttentionCache>| -> crate::Result<()> {
            let mut new_caches = Vec::with_capacity(caches.len());
            for old in caches.iter() {
                let nk = MetalBuffer::empty(dev, new_bytes)?;
                let nv = MetalBuffer::empty(dev, new_bytes)?;
                if used_bytes > 0 {
                    batch.blit_buffer_copies([
                        BufferCopyRequest {
                            source: &old.k_cache,
                            source_offset: 0,
                            destination: &nk,
                            destination_offset: 0,
                            size: used_bytes,
                        },
                        BufferCopyRequest {
                            source: &old.v_cache,
                            source_offset: 0,
                            destination: &nv,
                            destination_offset: 0,
                            size: used_bytes,
                        },
                    ])?;
                }
                new_caches.push(FullAttentionCache {
                    k_cache: nk,
                    v_cache: nv,
                });
            }
            *caches = new_caches;
            Ok(())
        };
        grow_vec(&mut self.attention_caches)?;
        for pass_caches in &mut self.lt2_attention {
            grow_vec(pass_caches)?;
        }
        if let Some(mtp_cache) = &mut self.mtp_kv {
            let nk = MetalBuffer::empty(dev, new_bytes)?;
            let nv = MetalBuffer::empty(dev, new_bytes)?;
            let mtp_used_bytes = self.mtp_pos.min(self.kv_capacity) * self.kv_format.token_bytes();
            if mtp_used_bytes > 0 {
                batch.blit_buffer_copies([
                    BufferCopyRequest {
                        source: &mtp_cache.k_cache,
                        source_offset: 0,
                        destination: &nk,
                        destination_offset: 0,
                        size: mtp_used_bytes,
                    },
                    BufferCopyRequest {
                        source: &mtp_cache.v_cache,
                        source_offset: 0,
                        destination: &nv,
                        destination_offset: 0,
                        size: mtp_used_bytes,
                    },
                ])?;
            }
            mtp_cache.k_cache = nk;
            mtp_cache.v_cache = nv;
        }
        if used_bytes > 0 || self.mtp_pos > 0 {
            batch.commit_and_wait()?;
        }
        self.kv_capacity = new_cap;
        Ok(())
    }

    /// Re-quantize live Q8 hot KV slots in-place into Q4 buffers before the first `NVMe` spill.
    #[expect(unsafe_code)]
    fn convert_hot_kv_to_q4(&mut self) -> crate::Result<()> {
        if self.kv_format == KvFormat::Q4 {
            return Ok(());
        }
        let hot_used = self.position.saturating_sub(self.hot_base_pos);
        let q4_bytes = self.kv_capacity * KvFormat::Q4.token_bytes();
        let dev = self.ctx.device();
        let convert_buf = |src: &[u8], dst: &mut [u8]| {
            for t in 0..hot_used {
                let srow = &src[t * 544..(t + 1) * 544];
                let drow = &mut dst[t * 288..(t + 1) * 288];
                for head in 0..2 {
                    for blk in 0..8 {
                        let s_off = 512 + (head * 8 + blk) * 2;
                        let q8_scale =
                            half::f16::from_le_bytes([srow[s_off], srow[s_off + 1]]).to_f32();
                        let q4_scale = (q8_scale * (127.0 / 7.0)).min(65504.0);
                        let inv = if q4_scale > 0.0 {
                            q8_scale / q4_scale
                        } else {
                            0.0
                        };
                        let d_soff = 256 + (head * 8 + blk) * 2;
                        drow[d_soff..d_soff + 2]
                            .copy_from_slice(&half::f16::from_f32(q4_scale).to_le_bytes());
                        for p in 0..16 {
                            let i0 = srow[head * 256 + blk * 32 + p * 2].cast_signed();
                            let i1 = srow[head * 256 + blk * 32 + p * 2 + 1].cast_signed();
                            let q0 = ((f32::from(i0) * inv).round() + 8.0).clamp(0.0, 15.0) as u8;
                            let q1 = ((f32::from(i1) * inv).round() + 8.0).clamp(0.0, 15.0) as u8;
                            drow[head * 128 + blk * 16 + p] = q0 | (q1 << 4);
                        }
                    }
                }
            }
        };
        // Stage every Q4 buffer before swapping any: if an allocation fails, all old
        // Q8 buffers stay in place and the error propagates to the caller. The
        // requantization itself is embarrassingly parallel across caches (disjoint
        // buffers), so run it on scoped threads.
        let count = self.attention_caches.len()
            + self.lt2_attention.iter().map(Vec::len).sum::<usize>()
            + usize::from(self.mtp_kv.is_some());
        let mut staged: Vec<(MetalBuffer, MetalBuffer)> = Vec::with_capacity(count);
        for _ in 0..count {
            staged.push((
                MetalBuffer::empty(dev, q4_bytes)?,
                MetalBuffer::empty(dev, q4_bytes)?,
            ));
        }
        let mut caches: Vec<&mut FullAttentionCache> = Vec::with_capacity(count);
        caches.extend(self.attention_caches.iter_mut());
        for pass in &mut self.lt2_attention {
            caches.extend(pass.iter_mut());
        }
        if let Some(mtp_cache) = &mut self.mtp_kv {
            caches.push(mtp_cache);
        }
        if hot_used > 0 {
            // `MetalBuffer` is not `Sync`, so hand each thread raw pointers into the
            // disjoint, stable old/new allocations (both outlive the scope join).
            let mut jobs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(count * 2);
            for (cache, (nk, nv)) in caches.iter().zip(&staged) {
                for (old, new) in [(&cache.k_cache, nk), (&cache.v_cache, nv)] {
                    let s = unsafe { old.as_slice::<u8>() };
                    let d = unsafe { new.as_slice::<u8>() };
                    jobs.push((s.as_ptr() as usize, d.as_ptr() as usize, s.len(), d.len()));
                }
            }
            std::thread::scope(|scope| {
                for (sp, dp, slen, dlen) in jobs {
                    scope.spawn(move || {
                        let src = unsafe { std::slice::from_raw_parts(sp as *const u8, slen) };
                        let dst = unsafe { std::slice::from_raw_parts_mut(dp as *mut u8, dlen) };
                        convert_buf(src, dst);
                    });
                }
            });
        }
        for (cache, (nk, nv)) in caches.into_iter().zip(staged) {
            cache.k_cache = nk;
            cache.v_cache = nv;
        }
        if let Some(disk) = self.disk_cache.take() {
            self.disk_cache = disk.reopen(KvFormat::Q4);
        }
        self.kv_format = KvFormat::Q4;
        self.prefix_cache.clear();
        Ok(())
    }

    /// Spill oldest complete 64-token pages from hot RAM buffers into `QsaNvmeKvStore` (`F_NOCACHE`),
    /// record their INT8 key centroids in RAM, and shift remaining hot slots to index 0.
    #[expect(unsafe_code)]
    fn spill_hot_kv_pages(&mut self, incoming: usize) -> crate::Result<()> {
        let page_toks = QSA_PAGE_TOKENS as usize;
        let hot_used = self.position.saturating_sub(self.hot_base_pos);
        let overflow = (hot_used + incoming).saturating_sub(self.kv_capacity);
        if overflow == 0 {
            return Ok(());
        }
        let min_pages = overflow.div_ceil(page_toks);
        let target_pages = min_pages.max((self.kv_capacity / 4) / page_toks).max(1);
        let avail_pages = hot_used / page_toks;
        let pages_to_spill = target_pages.min(avail_pages);
        if pages_to_spill == 0 {
            return Err(Error::InvalidArgument(format!(
                "incoming chunk ({incoming}) exceeds hot KV capacity ({})",
                self.kv_capacity
            )));
        }
        let spill_tokens = pages_to_spill * page_toks;
        let base_page_id = (self.hot_base_pos / page_toks) as u32;
        let active_extra = self.loop_depth.saturating_sub(1);

        let mut spill_layer =
            |nvme_layer_idx: usize, cache: &FullAttentionCache| -> crate::Result<()> {
                let sub_i8_bytes = (KV_HEADS as usize) * 256;
                let sub_sc_bytes = (KV_HEADS as usize) * 4;
                for p in 0..pages_to_spill {
                    let slot = (p * page_toks) as u32;
                    let mut batch = CommandBatch::new(&self.ctx)?;
                    for sb in 0..QSA_SUBBLOCKS_PER_PAGE {
                        self.ops.kv_page_centroid_at(
                            &mut batch,
                            &cache.k_cache,
                            (&self.centroid_i8, sb * sub_i8_bytes),
                            (&self.centroid_scales, sb * sub_sc_bytes),
                            slot + (sb as u32) * QSA_SUBBLOCK_TOKENS,
                            QSA_SUBBLOCK_TOKENS,
                            self.kv_format,
                        );
                    }
                    batch.commit_and_wait()?;
                    let mut centroid = PageCentroid::default();
                    unsafe {
                        let qi = self.centroid_i8.as_slice::<i8>();
                        let sc = self.centroid_scales.as_slice::<f32>();
                        for sb in 0..QSA_SUBBLOCKS_PER_PAGE {
                            let i8_base = sb * sub_i8_bytes;
                            let sc_base = sb * (KV_HEADS as usize);
                            centroid.blocks[sb]
                                .i8_vecs
                                .copy_from_slice(&qi[i8_base..i8_base + sub_i8_bytes]);
                            centroid.blocks[sb].scales[0] = sc[sc_base];
                            centroid.blocks[sb].scales[1] = sc[sc_base + 1];
                        }
                    }
                    let page_id = base_page_id + p as u32;
                    self.nvme_kv
                        .set_page_centroid(nvme_layer_idx, page_id, centroid);
                    self.nvme_kv.spill_page(
                        nvme_layer_idx,
                        page_id,
                        &cache.k_cache,
                        &cache.v_cache,
                        slot,
                        QSA_PAGE_TOKENS,
                    )?;
                }
                Ok(())
            };

        for idx in 0..self.attention_caches.len() {
            let ck = self.attention_caches[idx].k_cache.clone();
            let cv = self.attention_caches[idx].v_cache.clone();
            spill_layer(
                idx,
                &FullAttentionCache {
                    k_cache: ck,
                    v_cache: cv,
                },
            )?;
        }
        for extra in 0..active_extra {
            for idx in 0..self.lt2_attention[extra].len() {
                let ck = self.lt2_attention[extra][idx].k_cache.clone();
                let cv = self.lt2_attention[extra][idx].v_cache.clone();
                spill_layer(
                    6 + extra * 3 + idx,
                    &FullAttentionCache {
                        k_cache: ck,
                        v_cache: cv,
                    },
                )?;
            }
        }

        let remain_tokens = hot_used - spill_tokens;
        if remain_tokens > 0 {
            let slot_bytes = self.kv_format.token_bytes();
            let src_off = spill_tokens * slot_bytes;
            let len = remain_tokens * slot_bytes;
            let shift_buf = |buf: &mut MetalBuffer| unsafe {
                let s = buf.as_mut_slice::<u8>();
                s.copy_within(src_off..src_off + len, 0);
            };
            for c in &mut self.attention_caches {
                shift_buf(&mut c.k_cache);
                shift_buf(&mut c.v_cache);
            }
            for extra in 0..active_extra {
                for c in &mut self.lt2_attention[extra] {
                    shift_buf(&mut c.k_cache);
                    shift_buf(&mut c.v_cache);
                }
            }
        }
        self.hot_base_pos += spill_tokens;
        Ok(())
    }

    /// Switch the KV cache to Q4 once the context grows past `profile.kv_q8_max_tokens`.
    fn apply_kv_format_for_position(&mut self, needed: usize) -> crate::Result<()> {
        if needed <= self.profile.kv_q8_max_tokens || self.kv_format != KvFormat::Q8 {
            return Ok(());
        }
        if self.position > 0 {
            self.convert_hot_kv_to_q4()
        } else {
            if let Some(disk) = self.disk_cache.take() {
                self.disk_cache = disk.reopen(KvFormat::Q4);
            }
            self.kv_format = KvFormat::Q4;
            self.prefix_cache.clear();
            self.reallocate_kv_buffers();
            Ok(())
        }
    }

    /// Encode a forward step and await GPU completion asynchronously without blocking the worker thread.
    async fn forward_step_async(
        &mut self,
        token_ids: Option<&[u32]>,
        tokens: usize,
        rope: Rope<'_>,
        speculative_verify: bool,
        compute_logits_rows: usize,
        sample_top_k: usize,
    ) -> crate::Result<()> {
        let (fut, ane_offload) = {
            let t = Instant::now();
            let (batch, ane_offload) = self.encode_forward_step(
                None,
                token_ids,
                tokens,
                rope,
                speculative_verify,
                compute_logits_rows,
                sample_top_k,
                !speculative_verify,
            )?;
            self.last_encode_ms = t.elapsed().as_secs_f64().mul_add(1e3, self.last_encode_ms);
            self.last_dispatches += u64::from(batch.dispatch_count());
            (batch.commit_and_await(), ane_offload)
        };
        fut.await?;
        self.finish_ane(ane_offload)
    }

    /// Hand a finished ANE offload back, or, when it failed, switch the ANE off and reset: the
    /// step's KV rows and in-place GDN state are garbage and must never be used or checkpointed.
    fn finish_ane(&mut self, ane_offload: Option<Box<AneFfnOffload>>) -> crate::Result<()> {
        if let Some(ane) = ane_offload {
            if !ane.finish_and_check() {
                self.ane =
                    AneState::Off("ANE evaluation failed or produced non-finite values".into());
                self.reset();
                return Err(Error::AneFailed);
            }
            self.ane = AneState::Ready(ane);
        }
        Ok(())
    }

    /// Encode a single transformer layer (for primary pass `pass_idx == 0` or LT2 extra pass `pass_idx >= 1`).
    #[expect(unsafe_code)]
    #[allow(clippy::too_many_arguments, clippy::ref_option)]
    fn encode_single_layer(
        &mut self,
        batch: &mut CommandBatch,
        layer: usize,
        pass_idx: usize,
        tokens: usize,
        rope: Rope<'_>,
        speculative_verify: bool,
        ane_offload: &Option<Box<AneFfnOffload>>,
        ane_next_layer: Option<usize>,
        fuse_next_norm: Option<usize>,
        fuse_final_lm_head: bool,
    ) -> crate::Result<()> {
        let tokens_u32 = tokens as u32;
        let lw = self.layers[layer];
        let payload = self.artifact.payload_buffer.clone();
        let has_lora = self.lora_active && self.aux.as_ref().is_some_and(|a| a.has_lora);
        let has_mlp_lora = self.lora_active && self.aux.as_ref().is_some_and(|a| a.has_mlp);

        if let Mixer::Attention {
            q,
            k,
            v,
            o,
            q_norm_at,
            k_norm_at,
        } = lw.mixer
        {
            let (q_mat, q_rot) = self.artifact.matrix_at(q);
            let (k_mat, k_rot) = self.artifact.matrix_at(k);
            let (v_mat, v_rot) = self.artifact.matrix_at(v);
            if !q_rot
                && !k_rot
                && !v_rot
                && let (AnyMatrix::Int4(qm), AnyMatrix::Int4(km), AnyMatrix::Int4(vm)) =
                    (q_mat, k_mat, v_mat)
            {
                self.proj.int4_matmul_concat3(
                    batch,
                    qm,
                    km,
                    vm,
                    &self.normed,
                    &self.attn_qg,
                    &self.attn_k,
                    &self.attn_v,
                    tokens_u32,
                );
            } else if !q_rot && !k_rot && !v_rot {
                batch.independent(|batch| {
                    self.proj
                        .matmul(batch, q_mat, &self.normed, &self.attn_qg, tokens_u32)?;
                    self.proj
                        .matmul(batch, k_mat, &self.normed, &self.attn_k, tokens_u32)?;
                    self.proj
                        .matmul(batch, v_mat, &self.normed, &self.attn_v, tokens_u32)
                })?;
            } else {
                self.project_layer_matrix(batch, q, &self.normed, &self.attn_qg, tokens_u32)?;
                self.project_layer_matrix(batch, k, &self.normed, &self.attn_k, tokens_u32)?;
                self.project_layer_matrix(batch, v, &self.normed, &self.attn_v, tokens_u32)?;
            }
            if has_lora {
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::QProj,
                    &self.normed,
                    &self.attn_qg,
                    tokens_u32,
                );
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::KProj,
                    &self.normed,
                    &self.attn_k,
                    tokens_u32,
                );
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::VProj,
                    &self.normed,
                    &self.attn_v,
                    tokens_u32,
                );
            }

            let (cache_k, cache_v, nvme_layer_idx) = if pass_idx == 0 {
                let attn_idx = layer / FULL_INTERVAL;
                let c = &self.attention_caches[attn_idx];
                (c.k_cache.clone(), c.v_cache.clone(), attn_idx)
            } else {
                let extra = pass_idx - 1;
                let lt2_attn_idx = (layer - LT2_START_LAYER) / FULL_INTERVAL;
                let c = &self.lt2_attention[extra][lt2_attn_idx];
                (
                    c.k_cache.clone(),
                    c.v_cache.clone(),
                    6 + extra * 3 + lt2_attn_idx,
                )
            };
            let hot_len = self.position.saturating_sub(self.hot_base_pos);
            let kv_pos = hot_len as u32;

            self.ops.prepare_attention_slot(
                batch,
                &self.attn_qg,
                &self.attn_k,
                &self.attn_v,
                (&payload, q_norm_at),
                (&payload, k_norm_at),
                &self.attn_q,
                &self.attn_gate,
                &cache_k,
                &cache_v,
                self.position as u32,
                kv_pos,
                self.kv_format,
                EPSILON,
                ROPE_THETA,
                self.yarn_factor,
                tokens_u32,
                rope,
            );

            if self.nvme_kv.has_spilled() {
                // Sparse 1M-context NVMe QSA retrieval: flush query, pick sink + top-K cold pages
                // from INT8 centroids, DMA them via `MTLIOCommandQueue`, append hot window, attend!
                let prev = std::mem::replace(batch, CommandBatch::new(&self.ctx)?);
                prev.commit_and_wait()?;
                let last_q_off = (tokens - 1) * 2048;
                let q_row =
                    unsafe { &self.attn_q.as_slice::<f32>()[last_q_off..last_q_off + 2048] };
                let max_spilled_page = (self.hot_base_pos / QSA_PAGE_TOKENS as usize) as u32;
                let page_ids =
                    self.nvme_kv
                        .select_top_k_pages(nvme_layer_idx, q_row, max_spilled_page);
                let slot_bytes = self.kv_format.token_bytes();
                let sparse_slots = QSA_DEFAULT_TOP_K_PAGES * QSA_PAGE_TOKENS as usize
                    + self.profile.hot_kv_capacity;
                let (mut sk, mut sv) = if let Some(pair) = self.sparse_kv.take() {
                    pair
                } else {
                    let bytes = sparse_slots * slot_bytes;
                    let dev = self.ctx.device();
                    (
                        MetalBuffer::empty(dev, bytes)?,
                        MetalBuffer::empty(dev, bytes)?,
                    )
                };
                let fetched_tokens =
                    self.nvme_kv
                        .fetch_pages_into(nvme_layer_idx, &page_ids, &mut sk, &mut sv)?;
                let hot_copy_bytes = (hot_len + tokens) * slot_bytes;
                let fetched_bytes = (fetched_tokens as usize) * slot_bytes;
                batch.blit_buffer_copies([
                    BufferCopyRequest {
                        source: &cache_k,
                        source_offset: 0,
                        destination: &sk,
                        destination_offset: fetched_bytes,
                        size: hot_copy_bytes,
                    },
                    BufferCopyRequest {
                        source: &cache_v,
                        source_offset: 0,
                        destination: &sv,
                        destination_offset: fetched_bytes,
                        size: hot_copy_bytes,
                    },
                ])?;
                self.ops.attention_causal_block(
                    batch,
                    &self.attn_q,
                    &sk,
                    &sv,
                    &self.attn_gate,
                    &self.attn_out,
                    fetched_tokens + hot_len as u32,
                    tokens_u32,
                    self.kv_format,
                    &self.workspace,
                );
                self.sparse_kv = Some((sk, sv));
            } else {
                self.ops.attention_causal_block(
                    batch,
                    &self.attn_q,
                    &cache_k,
                    &cache_v,
                    &self.attn_gate,
                    &self.attn_out,
                    hot_len as u32,
                    tokens_u32,
                    self.kv_format,
                    &self.workspace,
                );
            }

            self.project_layer_matrix(batch, o, &self.attn_out, &self.branch, tokens_u32)?;
            if has_lora {
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::OProj,
                    &self.attn_out,
                    &self.branch,
                    tokens_u32,
                );
            }
        } else if let Mixer::Recurrent {
            qkv,
            z,
            a,
            b,
            out,
            conv_at,
            a_log_at,
            dt_bias_at,
            norm_at,
        } = lw.mixer
        {
            let rstate = if pass_idx == 0 {
                let rec_idx = layer - layer / FULL_INTERVAL;
                &self.recurrent[rec_idx]
            } else {
                let extra = pass_idx - 1;
                let rel = layer - LT2_START_LAYER;
                let lt2_rec_idx = rel - rel / FULL_INTERVAL;
                &self.lt2_recurrent[extra][lt2_rec_idx]
            };
            let (qkv_mat, qkv_rot) = self.artifact.matrix_at(qkv);
            let (z_mat, z_rot) = self.artifact.matrix_at(z);
            let (a_mat, _) = self.artifact.matrix_at(a);
            let (b_mat, _) = self.artifact.matrix_at(b);
            let qkv_dst = if speculative_verify {
                &rstate.tape_qkv
            } else {
                &self.qkv
            };
            if !qkv_rot
                && !z_rot
                && let (
                    AnyMatrix::Int4(qkvm),
                    AnyMatrix::Int4(zm),
                    AnyMatrix::Bf16(am),
                    AnyMatrix::Bf16(bm),
                ) = (qkv_mat, z_mat, a_mat, b_mat)
            {
                self.proj.int4_matmul_gdn(
                    batch,
                    qkvm,
                    zm,
                    am,
                    bm,
                    &self.normed,
                    qkv_dst,
                    &self.gdn_gate,
                    &self.alpha,
                    &self.raw_beta,
                    tokens_u32,
                )?;
            } else if !qkv_rot
                && !z_rot
                && let (AnyMatrix::Bf16(am), AnyMatrix::Bf16(bm)) = (a_mat, b_mat)
            {
                batch.independent(|batch| {
                    self.proj
                        .matmul(batch, qkv_mat, &self.normed, qkv_dst, tokens_u32)?;
                    self.proj
                        .matmul(batch, z_mat, &self.normed, &self.gdn_gate, tokens_u32)?;
                    self.proj.bf16_matmul_pair(
                        batch,
                        am,
                        bm,
                        &self.normed,
                        &self.alpha,
                        &self.raw_beta,
                        tokens_u32,
                    );
                    Ok::<(), nano_metal::Error>(())
                })?;
            } else {
                self.project_layer_matrix(batch, qkv, &self.normed, qkv_dst, tokens_u32)?;
                self.project_layer_matrix(batch, z, &self.normed, &self.gdn_gate, tokens_u32)?;
                self.project_layer_matrix(batch, a, &self.normed, &self.alpha, tokens_u32)?;
                self.project_layer_matrix(batch, b, &self.normed, &self.raw_beta, tokens_u32)?;
            }
            if has_lora {
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::InProjQkv,
                    &self.normed,
                    qkv_dst,
                    tokens_u32,
                );
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::InProjZ,
                    &self.normed,
                    &self.gdn_gate,
                    tokens_u32,
                );
            }

            let (final_hist, final_st, conv_buf, dec_buf, beta_buf) = if speculative_verify {
                (
                    &rstate.rollback_history,
                    &rstate.rollback_state,
                    &rstate.tape_convolved,
                    &rstate.tape_decay,
                    &rstate.tape_beta,
                )
            } else {
                (
                    &rstate.history,
                    &rstate.state,
                    &self.convolved,
                    &self.decay,
                    &self.beta,
                )
            };

            self.ops.conv_l2_decay(
                batch,
                qkv_dst,
                (&payload, conv_at),
                &rstate.history,
                final_hist,
                conv_buf,
                (&payload, a_log_at),
                &self.alpha,
                (&payload, dt_bias_at),
                &self.raw_beta,
                dec_buf,
                beta_buf,
                tokens_u32,
                tokens_u32,
                EPSILON,
            );
            self.ops.gdn_recurrence_f16(
                batch,
                conv_buf,
                dec_buf,
                beta_buf,
                &rstate.state,
                final_st,
                &self.gdn_out,
                tokens_u32,
                tokens_u32,
            );
            self.ops.gdn_postprocess(
                batch,
                &self.gdn_out,
                &self.gdn_gate,
                (&payload, norm_at),
                &self.attn_out,
                tokens_u32,
                EPSILON,
            );
            self.project_layer_matrix(batch, out, &self.attn_out, &self.branch, tokens_u32)?;
            if has_lora {
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::GdnOutProj,
                    &self.attn_out,
                    &self.branch,
                    tokens_u32,
                );
            }
        }

        // Fused residual add + post-attention RMSNorm
        self.ops.residual_add_rms(
            batch,
            &self.hidden,
            &self.branch,
            &payload,
            lw.post_norm,
            &self.hidden_alt,
            &self.normed,
            WIDTH as u32,
            tokens_u32,
            EPSILON,
        );

        // Feed-forward SwiGLU (ANE offload for prefill chunks without MLP LoRA, or Metal GPU)
        let ran_on_ane = if !has_mlp_lora && let Some(ane) = ane_offload {
            ane.encode_layer_ffn(
                batch,
                &self.artifact,
                layer,
                ane_next_layer,
                &self.normed,
                &self.branch,
                tokens_u32,
            )?
        } else {
            false
        };
        if !ran_on_ane {
            let (gate_mat, gate_rot) = self.artifact.matrix_at(lw.gate);
            let (up_mat, up_rot) = self.artifact.matrix_at(lw.up);
            if !has_mlp_lora
                && !gate_rot
                && !up_rot
                && (tokens_u32 == 1
                    || matches!(
                        (gate_mat, up_mat),
                        (AnyMatrix::Int4(_), AnyMatrix::Int4(_))
                            | (AnyMatrix::Int3(_), AnyMatrix::Int3(_))
                    ))
            {
                self.proj.matmul_swiglu(
                    batch,
                    gate_mat,
                    up_mat,
                    &self.normed,
                    &self.ffn_prod,
                    tokens_u32,
                )?;
            } else {
                self.project_layer_matrix(
                    batch,
                    lw.gate,
                    &self.normed,
                    &self.ffn_gate,
                    tokens_u32,
                )?;
                self.project_layer_matrix(batch, lw.up, &self.normed, &self.ffn_up, tokens_u32)?;
                if has_mlp_lora {
                    self.apply_lora_if_active(
                        batch,
                        layer,
                        LoraTarget::GateProj,
                        &self.normed,
                        &self.ffn_gate,
                        tokens_u32,
                    );
                    self.apply_lora_if_active(
                        batch,
                        layer,
                        LoraTarget::UpProj,
                        &self.normed,
                        &self.ffn_up,
                        tokens_u32,
                    );
                }
                self.ops.swiglu(
                    batch,
                    &self.ffn_gate,
                    &self.ffn_up,
                    &self.ffn_prod,
                    (tokens * FFN) as u32,
                );
            }
            self.project_layer_matrix(batch, lw.down, &self.ffn_prod, &self.branch, tokens_u32)?;
            if has_mlp_lora {
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::DownProj,
                    &self.ffn_prod,
                    &self.branch,
                    tokens_u32,
                );
            }
        }

        // Residual add (+ fused next-layer RMSNorm or fused final norm before lm_head)
        if let Some(next_norm_off) = fuse_next_norm {
            if ane_offload.is_none() {
                self.ops.residual_add_rms(
                    batch,
                    &self.hidden_alt,
                    &self.branch,
                    &payload,
                    next_norm_off,
                    &self.hidden,
                    &self.normed,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
            } else {
                self.ops.residual_add(
                    batch,
                    &self.hidden_alt,
                    &self.branch,
                    &self.hidden,
                    (tokens * WIDTH) as u32,
                );
                self.ops.rms_norm(
                    batch,
                    &self.hidden,
                    &payload,
                    next_norm_off,
                    &self.normed,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
            }
        } else if fuse_final_lm_head && ane_offload.is_none() {
            if self.artifact.matrix_at(self.lm_head).1 {
                self.ops.residual_add_rms_fwht512(
                    batch,
                    &self.hidden_alt,
                    &self.branch,
                    &payload,
                    self.final_norm,
                    &self.rot512_2048.signs,
                    &self.hidden,
                    &self.rotated_width,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
            } else {
                self.ops.residual_add_rms(
                    batch,
                    &self.hidden_alt,
                    &self.branch,
                    &payload,
                    self.final_norm,
                    &self.hidden,
                    &self.normed,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
            }
        } else {
            self.ops.residual_add(
                batch,
                &self.hidden_alt,
                &self.branch,
                &self.hidden,
                (tokens * WIDTH) as u32,
            );
        }
        Ok(())
    }

    /// Encode a forward step into `into` (or a fresh batch) and return the batch.
    fn encode_forward_step(
        &mut self,
        into: Option<CommandBatch>,
        token_ids: Option<&[u32]>,
        tokens: usize,
        rope: Rope<'_>,
        speculative_verify: bool,
        compute_logits_rows: usize,
        sample_top_k: usize,
        allow_ane: bool,
    ) -> crate::Result<(CommandBatch, Option<Box<AneFfnOffload>>)> {
        if tokens > self.profile.prefill_rows {
            return Err(Error::InvalidArgument(format!(
                "chunk tokens {tokens} exceeds prefill_rows {}",
                self.profile.prefill_rows
            )));
        }
        let tokens_u32 = tokens as u32;
        self.ensure_kv_capacity(self.position + tokens)?;
        if tokens > MAX_VERIFY_TOKENS {
            self.artifact.prefetch();
        }
        let has_mlp_lora = self.lora_active && self.aux.as_ref().is_some_and(|a| a.has_mlp);
        let mut ane_offload = if allow_ane
            && !speculative_verify
            && !has_mlp_lora
            && !self.nvme_kv.has_spilled()
            && (ANE_MIN_ROWS..=ANE_MAX_ROWS).contains(&tokens)
        {
            self.take_ane()
        } else {
            None
        };
        let mut batch = match into {
            Some(batch) => batch,
            None if tokens > MAX_VERIFY_TOKENS && ane_offload.is_none() => {
                CommandBatch::new_concurrent(&self.ctx)?
            }
            None => CommandBatch::new(&self.ctx)?,
        };
        if let Some(ids) = token_ids {
            self.encode_embed_tokens(&mut batch, ids);
        }
        if let Some(ane) = &ane_offload {
            ane.reset_status();
            if !ane
                .stage_layer(&mut batch, &self.artifact, 0, 0)
                .unwrap_or(false)
                && let Some(a) = ane_offload.take()
            {
                self.ane = AneState::Ready(a);
            }
        }

        let payload = self.artifact.payload_buffer.clone();
        let active_loops = if self.lt2.is_some() {
            self.loop_depth
        } else {
            1
        };

        // Initial input RMSNorm for layer 0
        self.ops.rms_norm(
            &mut batch,
            &self.hidden,
            &payload,
            self.layers[0].input_norm,
            &self.normed,
            WIDTH as u32,
            tokens_u32,
            EPSILON,
        );

        // 1. Entry block: layers 0..LT2_START_LAYER (0..4)
        for layer in 0..LT2_START_LAYER {
            let next_norm = Some(self.layers[layer + 1].input_norm);
            self.encode_single_layer(
                &mut batch,
                layer,
                0,
                tokens,
                rope,
                speculative_verify,
                &ane_offload,
                Some(layer + 1),
                next_norm,
                false,
            )?;
        }

        // Snapshot `h_pre` before the middle block if LT2 looping is active (`T >= 2`).
        if active_loops > 1
            && let Some(h_pre) = &self.lt2_h_pre
        {
            batch.blit_buffer_copies([BufferCopyRequest {
                source: &self.hidden,
                source_offset: 0,
                destination: h_pre,
                destination_offset: 0,
                size: tokens * WIDTH * 4,
            }])?;
        }

        // 2. Adaptive Middle Block (`layers 4..16`), looped `T = active_loops` (`1..=3`) times!
        for pass in 0..active_loops {
            let is_last_pass = pass + 1 == active_loops;
            if pass > 0
                && let Some(lt2) = self.lt2
                && let (Some(h_pre), Some(lt2_mid)) = (self.lt2_h_pre.clone(), self.lt2_mid.clone())
            {
                let extra = pass - 1;
                self.ops.rms_norm(
                    &mut batch,
                    &self.hidden,
                    &payload,
                    lt2.bridge_norm,
                    &self.normed,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
                let (down_mat, _) = self.artifact.matrix_at(lt2.bridge_down);
                let (up_mat, _) = self.artifact.matrix_at(lt2.bridge_up);
                self.proj
                    .matmul(&mut batch, down_mat, &self.normed, &lt2_mid, tokens_u32)?;
                self.ops
                    .lt2_silu(&mut batch, &lt2_mid, (tokens * lt2.rank) as u32);
                self.proj
                    .matmul(&mut batch, up_mat, &lt2_mid, &self.branch, tokens_u32)?;
                self.ops.lt2_bridge_mix(
                    &mut batch,
                    &h_pre,
                    &self.branch,
                    (&payload, lt2.step_gate[extra]),
                    &self.hidden,
                    WIDTH as u32,
                    tokens_u32,
                );
                self.ops.rms_norm(
                    &mut batch,
                    &self.hidden,
                    &payload,
                    self.layers[LT2_START_LAYER].input_norm,
                    &self.normed,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
            }
            for layer in LT2_START_LAYER..LT2_END_LAYER {
                let is_block_end = layer + 1 == LT2_END_LAYER;
                let next_norm = if !is_block_end {
                    Some(self.layers[layer + 1].input_norm)
                } else if is_last_pass {
                    Some(self.layers[LT2_END_LAYER].input_norm)
                } else {
                    None
                };
                let ane_next = if !is_block_end {
                    Some(layer + 1)
                } else if is_last_pass {
                    Some(LT2_END_LAYER)
                } else {
                    Some(LT2_START_LAYER)
                };
                self.encode_single_layer(
                    &mut batch,
                    layer,
                    pass,
                    tokens,
                    rope,
                    speculative_verify,
                    &ane_offload,
                    ane_next,
                    next_norm,
                    false,
                )?;
            }
        }

        // Evaluate LT2 halting confidence on the last row exiting the middle block.
        if let (Some(lt2), Some(halt_out)) = (self.lt2, &self.lt2_halt_out) {
            let last_row_off = (tokens - 1) * WIDTH * 4;
            self.ops.lt2_halt_score(
                &mut batch,
                (&self.hidden, last_row_off),
                (&payload, lt2.halt_norm),
                (&payload, lt2.halt_w),
                (&payload, lt2.halt_b),
                halt_out,
                WIDTH as u32,
                EPSILON,
            );
        }

        // 3. Exit block: layers LT2_END_LAYER..LAYERS (16..24)
        for layer in LT2_END_LAYER..LAYERS {
            let is_last = layer + 1 == LAYERS;
            let next_norm = (!is_last).then(|| self.layers[layer + 1].input_norm);
            let ane_next = (!is_last).then_some(layer + 1);
            let fuse_final = is_last && compute_logits_rows == tokens;
            self.encode_single_layer(
                &mut batch,
                layer,
                0,
                tokens,
                rope,
                speculative_verify,
                &ane_offload,
                ane_next,
                next_norm,
                fuse_final,
            )?;
        }

        if compute_logits_rows > 0 {
            let (lm_mat, lm_rot) = self.artifact.matrix_at(self.lm_head);
            let (norm_off, norm_rows) = if compute_logits_rows == tokens {
                (0, tokens_u32)
            } else {
                ((tokens - 1) * WIDTH * 4, 1)
            };
            if lm_rot {
                if compute_logits_rows != tokens || ane_offload.is_some() {
                    self.ops.rms_norm_fwht512_at(
                        &mut batch,
                        &self.hidden,
                        norm_off,
                        &payload,
                        self.final_norm,
                        &self.rot512_2048.signs,
                        &self.rotated_width,
                        WIDTH as u32,
                        norm_rows,
                        EPSILON,
                    );
                }
                if self.mtp.is_some()
                    && compute_logits_rows == tokens
                    && tokens <= MAX_VERIFY_TOKENS + 1
                {
                    self.ops.rms_norm(
                        &mut batch,
                        &self.hidden,
                        &payload,
                        self.final_norm,
                        &self.mtp_h_buf,
                        WIDTH as u32,
                        tokens_u32,
                        EPSILON,
                    );
                }
                self.proj.matmul(
                    &mut batch,
                    lm_mat,
                    &self.rotated_width,
                    &self.logits,
                    norm_rows,
                )?;
            } else {
                if compute_logits_rows != tokens || ane_offload.is_some() {
                    self.ops.rms_norm_at(
                        &mut batch,
                        &self.hidden,
                        norm_off,
                        &payload,
                        self.final_norm,
                        &self.normed,
                        WIDTH as u32,
                        norm_rows,
                        EPSILON,
                    );
                }
                if self.mtp.is_some()
                    && compute_logits_rows == tokens
                    && tokens <= MAX_VERIFY_TOKENS + 1
                {
                    batch.blit_buffer_copies([BufferCopyRequest {
                        source: &self.normed,
                        source_offset: 0,
                        destination: &self.mtp_h_buf,
                        destination_offset: 0,
                        size: tokens * WIDTH * 4,
                    }])?;
                }
                self.proj
                    .matmul(&mut batch, lm_mat, &self.normed, &self.logits, norm_rows)?;
            }
        }

        if sample_top_k > 0 && compute_logits_rows > 0 {
            if !self.dry_scratch.is_empty() {
                let freq_pen = 0.10_f32;
                self.sampling.encode_repetition_penalty(
                    &mut batch,
                    &self.logits,
                    0,
                    &self.dry_scratch,
                    VOCAB,
                    compute_logits_rows,
                    self.rep_penalty,
                    freq_pen,
                    self.presence_penalty,
                );
            }
            if sample_top_k == 1 {
                self.sampling.encode_greedy_rows(
                    &mut batch,
                    &self.logits,
                    0,
                    VOCAB,
                    compute_logits_rows,
                )?;
            } else {
                self.sampling.encode_topk_rows(
                    &mut batch,
                    &self.logits,
                    0,
                    VOCAB,
                    compute_logits_rows,
                    sample_top_k,
                )?;
            }
        }
        Ok((batch, ane_offload))
    }

    /// Async twin of `embed_tokens_into_hidden`: await GPU completion instead of
    /// blocking the worker thread (the caller CPU-splices the result right after).
    async fn embed_tokens_into_hidden_async(&mut self, ids: &[u32]) -> crate::Result<()> {
        let mut batch = CommandBatch::new(&self.ctx)?;
        self.encode_embed_tokens(&mut batch, ids);
        batch.commit_and_await().await?;
        Ok(())
    }

    #[expect(unsafe_code)]
    fn encode_embed_tokens(&mut self, batch: &mut CommandBatch, ids: &[u32]) {
        let count = ids.len();
        unsafe {
            let dst = &mut self.token_ids_buf.as_mut_slice::<u32>()[..count];
            dst.copy_from_slice(ids);
        }
        self.encode_embed_gather(batch, &self.token_ids_buf, count);
    }

    /// Gather the embeddings of the first `count` token ids in `ids` into `hidden`.
    fn encode_embed_gather(&self, batch: &mut CommandBatch, ids: &MetalBuffer, count: usize) {
        self.encode_embed_gather_into(batch, ids, &self.hidden, count);
    }

    fn encode_embed_gather_into(
        &self,
        batch: &mut CommandBatch,
        ids: &MetalBuffer,
        dst: &MetalBuffer,
        count: usize,
    ) {
        let (emb_mat, rotated) = self.artifact.matrix_at(self.embed);
        match emb_mat {
            AnyMatrix::Bf16(m) => {
                self.proj
                    .embed_gather_bf16(batch, m, ids, dst, count as u32);
            }
            AnyMatrix::Int8(m) => {
                self.proj
                    .embed_gather_int8(batch, m, ids, dst, count as u32);
            }
            AnyMatrix::Ptq1(m) => {
                if rotated {
                    self.proj.embed_gather_ptq1_fwht512(
                        batch,
                        m,
                        ids,
                        &self.rot512_2048,
                        dst,
                        count as u32,
                    );
                } else {
                    self.proj
                        .embed_gather_ptq1(batch, m, ids, dst, count as u32);
                }
            }
            AnyMatrix::Int4(m) => {
                self.proj
                    .embed_gather_int4(batch, m, ids, dst, count as u32);
            }
            AnyMatrix::Int3(m) => {
                if rotated {
                    self.proj.embed_gather_int3_fwht512(
                        batch,
                        m,
                        ids,
                        &self.rot512_2048,
                        dst,
                        count as u32,
                    );
                } else {
                    self.proj
                        .embed_gather_int3(batch, m, ids, dst, count as u32);
                }
            }
        }
    }

    /// Encode one batched step of Yowie-2B's native 1-layer MTP drafter:
    /// `rows` pairs `(tok_ids[r], h_src[r])` written to `mtp_kv[mtp_slot_start .. +rows]`.
    /// When `compute_last_logits` is true, the final post-`mtp.norm` hidden row and the
    /// `lm_head[:MTP_VOCAB_SLICE]` logits are routed to row `out_row` of `mtp_h_buf` /
    /// `mtp_logits_buf` (row 0 is blitted over when `out_row > 0`), so a whole draft round can
    /// be sampled with one multi-row pass. `gather_ids` lets chained steps read their token id
    /// straight from a GPU buffer (the previous step's greedy `best_id`) instead of a
    /// host-written id, which is what allows chaining without a per-step sync.
    #[expect(unsafe_code)]
    fn encode_mtp_step(
        &mut self,
        batch: &mut CommandBatch,
        tok_ids: &[u32],
        gather_ids: Option<&MetalBuffer>,
        h_src: (&MetalBuffer, usize),
        mtp_slot_start: usize,
        compute_last_logits: bool,
        out_row: u32,
    ) -> crate::Result<usize> {
        let (Some(mtp), Some(mtp_kv)) = (self.mtp, self.mtp_kv.as_ref()) else {
            return Ok(0);
        };
        let rows = tok_ids.len();
        if rows == 0 {
            return Ok(0);
        }
        let rows_u32 = rows as u32;
        let ids_buf = if let Some(buf) = gather_ids {
            buf.clone()
        } else {
            unsafe {
                let dst = &mut self.mtp_token_ids_buf.as_mut_slice::<u32>()[..rows];
                dst.copy_from_slice(tok_ids);
            }
            self.mtp_token_ids_buf.clone()
        };
        let payload = self.artifact.payload_buffer.clone();
        let mtp_k = mtp_kv.k_cache.clone();
        let mtp_v = mtp_kv.v_cache.clone();

        // 1. Embed `tok_ids` into `attn_out`, fused RMSNorm + `[embed || hidden]` -> `attn_qg` [rows, 4096].
        self.encode_embed_gather_into(batch, &ids_buf, &self.attn_out, rows);
        self.ops.mtp_pre_fc_concat(
            batch,
            (&self.attn_out, 0),
            h_src,
            (&payload, mtp.pre_fc_norm_embed),
            (&payload, mtp.pre_fc_norm_hidden),
            &self.attn_qg,
            WIDTH as u32,
            rows_u32,
            EPSILON,
        );
        // 2. FC `[2048, 4096]` -> `hidden` [rows, 2048], then pre-attention RMSNorm -> `normed`.
        self.project_layer_matrix(batch, mtp.fc, &self.attn_qg, &self.hidden, rows_u32)?;
        self.ops.rms_norm(
            batch,
            &self.hidden,
            &payload,
            mtp.input_norm,
            &self.normed,
            WIDTH as u32,
            rows_u32,
            EPSILON,
        );
        // 3. Full gated self-attention layer (`mtp.layers.0`) with stateful KV cache `mtp_kv`.
        // When `!compute_last_logits` (prefill chunks), only `K`/`V` persist in `mtp_kv`: skip `Q`,
        // attention, `o_proj`, and the entire MTP MLP.
        let (k_mat, k_rot) = self.artifact.matrix_at(mtp.k);
        let (v_mat, v_rot) = self.artifact.matrix_at(mtp.v);
        if !compute_last_logits {
            if !k_rot
                && !v_rot
                && let (AnyMatrix::Int4(k4), AnyMatrix::Int4(v4)) = (k_mat, v_mat)
            {
                self.proj.int4_matmul_concat2(
                    batch,
                    k4,
                    v4,
                    &self.normed,
                    &self.attn_k,
                    0,
                    &self.attn_v,
                    0,
                    rows_u32,
                );
            } else {
                self.project_layer_matrix(batch, mtp.k, &self.normed, &self.attn_k, rows_u32)?;
                self.project_layer_matrix(batch, mtp.v, &self.normed, &self.attn_v, rows_u32)?;
            }
            self.ops.prepare_attention_slot(
                batch,
                &self.attn_qg,
                &self.attn_k,
                &self.attn_v,
                (&payload, mtp.q_norm_at),
                (&payload, mtp.k_norm_at),
                &self.attn_q,
                &self.attn_gate,
                &mtp_k,
                &mtp_v,
                mtp_slot_start as u32,
                mtp_slot_start as u32,
                self.kv_format,
                EPSILON,
                ROPE_THETA,
                self.yarn_factor,
                rows_u32,
                Rope::Text(self.rope_delta),
            );
            return Ok(0);
        }

        let (q_mat, q_rot) = self.artifact.matrix_at(mtp.q);
        if !q_rot
            && !k_rot
            && !v_rot
            && let (AnyMatrix::Int4(q4), AnyMatrix::Int4(k4), AnyMatrix::Int4(v4)) =
                (q_mat, k_mat, v_mat)
        {
            self.proj.int4_matmul_concat3(
                batch,
                q4,
                k4,
                v4,
                &self.normed,
                &self.attn_qg,
                &self.attn_k,
                &self.attn_v,
                rows_u32,
            );
        } else {
            self.project_layer_matrix(batch, mtp.q, &self.normed, &self.attn_qg, rows_u32)?;
            self.project_layer_matrix(batch, mtp.k, &self.normed, &self.attn_k, rows_u32)?;
            self.project_layer_matrix(batch, mtp.v, &self.normed, &self.attn_v, rows_u32)?;
        }
        self.ops.prepare_attention_slot(
            batch,
            &self.attn_qg,
            &self.attn_k,
            &self.attn_v,
            (&payload, mtp.q_norm_at),
            (&payload, mtp.k_norm_at),
            &self.attn_q,
            &self.attn_gate,
            &mtp_k,
            &mtp_v,
            mtp_slot_start as u32,
            mtp_slot_start as u32,
            self.kv_format,
            EPSILON,
            ROPE_THETA,
            self.yarn_factor,
            rows_u32,
            Rope::Text(self.rope_delta),
        );
        // Only the final row (`rows - 1`) feeds attention output, MLP, and `lm_head`.
        // Blit that single row (`8 KiB`, non-overlapping for all `rows >= 2`) to slot 0 and run
        // the rest of the MTP layer at `tokens = 1` (using split-K `attn_decode` and `int4_mv_1`).
        if rows > 1 {
            let last_off = (rows - 1) * WIDTH * 4;
            batch.blit_buffer_copies([
                BufferCopyRequest {
                    source: &self.attn_q,
                    source_offset: last_off,
                    destination: &self.attn_q,
                    destination_offset: 0,
                    size: WIDTH * 4,
                },
                BufferCopyRequest {
                    source: &self.attn_gate,
                    source_offset: last_off,
                    destination: &self.attn_gate,
                    destination_offset: 0,
                    size: WIDTH * 4,
                },
                BufferCopyRequest {
                    source: &self.hidden,
                    source_offset: last_off,
                    destination: &self.hidden,
                    destination_offset: 0,
                    size: WIDTH * 4,
                },
            ])?;
        }
        let last_slot = (mtp_slot_start + rows - 1) as u32;
        self.ops.attention_causal_block(
            batch,
            &self.attn_q,
            &mtp_k,
            &mtp_v,
            &self.attn_gate,
            &self.attn_out,
            last_slot,
            1,
            self.kv_format,
            &self.workspace,
        );
        self.project_layer_matrix(batch, mtp.o, &self.attn_out, &self.branch, 1)?;
        // 4. Residual + post-attention RMSNorm + SwiGLU MLP (1 row only).
        self.ops.residual_add_rms(
            batch,
            &self.hidden,
            &self.branch,
            &payload,
            mtp.post_norm,
            &self.hidden_alt,
            &self.normed,
            WIDTH as u32,
            1,
            EPSILON,
        );
        let (gate_mat, gate_rot) = self.artifact.matrix_at(mtp.gate);
        let (up_mat, up_rot) = self.artifact.matrix_at(mtp.up);
        if !gate_rot && !up_rot {
            self.proj
                .matmul_swiglu(batch, gate_mat, up_mat, &self.normed, &self.ffn_prod, 1)?;
        } else {
            self.project_layer_matrix(batch, mtp.gate, &self.normed, &self.ffn_gate, 1)?;
            self.project_layer_matrix(batch, mtp.up, &self.normed, &self.ffn_up, 1)?;
            self.ops.swiglu(
                batch,
                &self.ffn_gate,
                &self.ffn_up,
                &self.ffn_prod,
                FFN as u32,
            );
        }
        self.project_layer_matrix(batch, mtp.down, &self.ffn_prod, &self.branch, 1)?;
        // 5. Final MTP RMSNorm directly into `mtp_h_buf[0]` -> shared `lm_head[:MTP_VOCAB_SLICE]`.
        self.ops.residual_add_rms(
            batch,
            &self.hidden_alt,
            &self.branch,
            &payload,
            mtp.norm,
            &self.hidden,
            &self.mtp_h_buf,
            WIDTH as u32,
            1,
            EPSILON,
        );
        let (lm_mat, lm_rot) = self.artifact.matrix_at(self.lm_head);
        let slice_vocab = (lm_mat.rows() as usize).min(MTP_VOCAB_SLICE);
        let sliced_lm = slice_any_matrix(lm_mat, slice_vocab as u32);
        if lm_rot {
            self.proj.rotate512(
                batch,
                &self.rot512_2048,
                &self.mtp_h_buf,
                &self.rotated_width,
                1,
                false,
            )?;
            self.proj
                .matmul(batch, sliced_lm, &self.rotated_width, &self.logits, 1)?;
        } else {
            self.proj
                .matmul(batch, sliced_lm, &self.mtp_h_buf, &self.logits, 1)?;
        }
        // Route the tail outputs to `out_row` so chained steps and the round's single multi-row
        // sampling pass each see their own row (in-order dispatches make the row-0 blit safe).
        if out_row > 0 {
            batch.blit_buffer_copies([BufferCopyRequest {
                source: &self.mtp_h_buf,
                source_offset: 0,
                destination: &self.mtp_h_buf,
                destination_offset: out_row as usize * WIDTH * 4,
                size: WIDTH * 4,
            }])?;
        }
        batch.blit_buffer_copies([BufferCopyRequest {
            source: &self.logits,
            source_offset: 0,
            destination: &self.mtp_logits_buf,
            destination_offset: out_row as usize * slice_vocab * 4,
            size: slice_vocab * 4,
        }])?;
        Ok(slice_vocab)
    }

    /// Per-draft-row repetition penalty + selection on `mtp_logits_buf` row `row` (bound at its
    /// byte offset, `rows = 1`). Greedy mode argmaxes into `greedy_out[0]`; stochastic mode
    /// top-k + GPU-samples into `sampled_ids[0]`. Either way the next chain step's embed gather
    /// reads the chosen id directly from the GPU buffer — the in-device feedback that lets a
    /// whole draft chain run inside one batch without a per-step host sync.
    #[expect(clippy::too_many_arguments)]
    fn encode_mtp_row_sample(
        &mut self,
        batch: &mut CommandBatch,
        row: u32,
        slice_vocab: usize,
        stochastic: bool,
        top_k: usize,
        gpu_params: (f32, f32, f32),
        seed: u32,
        rep_len: Option<usize>,
    ) -> crate::Result<()> {
        let off = row as usize * slice_vocab * 4;
        if let Some(len) = rep_len {
            self.sampling.encode_repetition_penalty_prepped(
                batch,
                &self.mtp_logits_buf,
                off,
                len,
                slice_vocab,
                1,
                self.rep_penalty,
                0.10,
                self.presence_penalty,
            );
        }
        if stochastic {
            let (inv_temp, top_p, min_p) = gpu_params;
            self.sampling.encode_topk_rows(
                batch,
                &self.mtp_logits_buf,
                off,
                slice_vocab,
                1,
                top_k,
            )?;
            self.sampling.encode_sample_rows(
                batch,
                1,
                top_k,
                inv_temp,
                top_p,
                min_p,
                seed ^ row,
                row as usize * 4,
            )?;
        } else {
            self.sampling
                .encode_greedy_rows(batch, &self.mtp_logits_buf, off, slice_vocab, 1)?;
        }
        Ok(())
    }

    /// Encode the chained draft steps `1..=max_chain` of an MTP round into `batch` (the sync step
    /// at row 0 must already be encoded). Step `j` runs at `mtp_kv` slot `chain_base + j - 1`,
    /// reads its token id from the GPU selection buffer (greedy argmax or sampled id of row
    /// `j - 1`) and its hidden source from `mtp_h_buf` row `j - 1`, and writes its tail outputs
    /// to row `j`. Finishes with one multi-row selection pass over rows `0..=max_chain` for the
    /// CPU read. Returns the total row count `max_chain + 1`.
    fn encode_mtp_chain(
        &mut self,
        batch: &mut CommandBatch,
        chain_base: usize,
        max_chain: usize,
        slice_vocab: usize,
        top_k: usize,
        gpu_params: (f32, f32, f32),
    ) -> crate::Result<usize> {
        let h_buf = self.mtp_h_buf.clone();
        let stochastic = top_k > 1;
        let ids_buf = if stochastic {
            self.sampling.sample_feedback_buffer().clone()
        } else {
            self.sampling.greedy_ids_buffer().clone()
        };
        let seed = chain_base as u32;
        let rep_len = if (self.rep_penalty - 1.0).abs() > 1e-4 || self.presence_penalty.abs() > 1e-4
        {
            self.sampling.prepare_repetition_penalty(
                &self.recent_token_counts,
                self.rep_penalty,
                0.10,
                self.presence_penalty,
            )
        } else {
            None
        };
        self.encode_mtp_row_sample(
            batch,
            0,
            slice_vocab,
            stochastic,
            top_k,
            gpu_params,
            seed,
            rep_len,
        )?;
        for j in 1..=max_chain {
            let slot = chain_base + j - 1;
            self.encode_mtp_step(
                batch,
                &[0],
                Some(&ids_buf),
                (&h_buf, (j - 1) * WIDTH * 4),
                slot,
                true,
                j as u32,
            )?;
            self.encode_mtp_row_sample(
                batch,
                j as u32,
                slice_vocab,
                stochastic,
                top_k,
                gpu_params,
                seed ^ (j as u32),
                rep_len,
            )?;
        }
        let n = max_chain + 1;
        if stochastic {
            self.sampling.encode_topk_rows(
                batch,
                &self.mtp_logits_buf,
                0,
                slice_vocab,
                n,
                top_k,
            )?;
        } else {
            self.sampling
                .encode_greedy_rows(batch, &self.mtp_logits_buf, 0, slice_vocab, n)?;
        }
        Ok(n)
    }

    /// Read MTP round rows 0..n after `encode_mtp_chain`: the draft tokens (greedy argmax or
    /// GPU-sampled ids) with their top-k q-distributions. Truncates after the first eos /
    /// low-confidence row (that row is kept as the last draft), matching the old per-step
    /// chaining behaviour.
    fn read_mtp_round(
        &self,
        sampler: &Sampler,
        top_k: usize,
        n: usize,
    ) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        let toks_raw = if top_k == 1 {
            self.sampling
                .read_greedy_rows(n)
                .iter()
                .map(|g| (g.best_id, g.best_logit - g.second_logit))
                .collect::<Vec<_>>()
        } else {
            self.sampling
                .read_sampled_ids(n)
                .into_iter()
                .map(|id| (id, 0.0))
                .collect()
        };
        let mut toks = Vec::with_capacity(n);
        let mut dists = Vec::with_capacity(n);
        for (i, &(tok, margin)) in toks_raw.iter().enumerate() {
            let (dist, conf) = if top_k == 1 {
                (Vec::new(), 1.0 / (1.0 + (-margin.max(0.0)).exp()))
            } else {
                let d = sampler.distribution(self.sampling.read_topk_row(i, top_k));
                let top1 = d.first().map_or(0.0, |&(_, p)| p);
                (d, top1)
            };
            let eos = sampler.is_eos(tok);
            toks.push(tok);
            dists.push(dist);
            if eos || conf < 0.35 {
                break;
            }
        }
        (toks, dists)
    }

    /// Generate a completion from `prompt_ids` with adaptive N-gram prompt-lookup speculation.
    pub fn generate_ids(
        &mut self,
        prompt_ids: &[u32],
        params: SamplingParams,
    ) -> crate::Result<GenerationReport> {
        self.generate_ids_streaming(prompt_ids, params, |_| {})
    }
    /// Read sampled row `row` of the batch: greedy rows when `greedy_rows` is `Some` (its `row`
    /// entry), else the row's top-k candidates through `sampler`. Returns the pick and the step's
    /// RPDI entropy, `exp(-margin / 2)` from the top-2 logit margin (4.0 when unknown).
    fn sample_row(
        &self,
        sampler: &mut Sampler,
        row: usize,
        greedy_rows: Option<&[GreedyRowResult]>,
    ) -> (u32, f32) {
        greedy_rows.map_or_else(
            || {
                let cands = self.sampling.read_topk_row(row, sampler.active_top_k());
                let margin = if cands.len() >= 2 {
                    (cands[0].logit - cands[1].logit).max(0.0)
                } else {
                    4.0
                };
                (
                    sampler.select_from_candidates(cands).token_id,
                    (-0.5 * margin).exp(),
                )
            },
            |rows| {
                let r = &rows[row];
                let margin = (r.best_logit - r.second_logit).max(0.0);
                (r.best_id, (-0.5 * margin).exp())
            },
        )
    }

    /// Whether the DRY scratch shows a heavy repeating n-gram (weight >= 32) or verbatim loop.
    #[must_use]
    fn dry_scratch_has_loop(&self) -> bool {
        self.dry_scratch
            .iter()
            .any(|&[t, w]| (t >> 24) < 0x80 && w >= 32)
    }

    /// Push the dynamic think-end boost only as a late safety net after `think_floor` tokens when
    /// a genuine verbatim cycle is reached inside `<think>`. Line-break
    /// tokens triple the boost.
    fn push_think_end_boost(
        &mut self,
        row: u32,
        prev_tok: u32,
        generated_len: usize,
        think_floor: usize,
    ) {
        if self.dry_scratch.len() >= 4096 {
            return;
        }
        let excess = generated_len.saturating_sub(think_floor);
        // Only close `</think>` on newline/paragraph boundaries (`\n`, `\n\n`, `.\n\n`, `.\n`) —
        // never on bare `.` (token 13), which splits decimal numbers (`4.1357`) and Rust method calls.
        let at_boundary = matches!(prev_tok, 198 | 271 | 382 | 624);
        // Prefer closing `</think>` on a line boundary so code blocks and formulas are
        // never split mid-token; fall back to an unconditional boost only past 64 tokens of excess.
        if !at_boundary && excess < 64 {
            return;
        }
        let base_boost = (120 + excess * 8).min(500) as u32;
        let mult = if at_boundary || excess >= 80 { 3 } else { 1 };
        let cap = if excess >= 80 { 900 } else { 500 };
        let tagged = (0x80_u32 | row) << 24 | THINK_END_ID;
        self.dry_scratch
            .push([tagged, (base_boost * mult).min(cap)]);
    }

    fn record_recent_token(&mut self, token_id: u32, weight: u32) {
        // Counts are only consumed while a penalty is active (`build_dry_penalties` gate),
        // and every activation site clears the list first, so tracking while inactive is waste.
        if (self.rep_penalty - 1.0).abs() <= 1e-4 && self.presence_penalty.abs() <= 1e-4 {
            return;
        }
        let tagged = 0xFF00_0000 | (token_id & 0x00FF_FFFF);
        if let Some(entry) = self
            .recent_token_counts
            .iter_mut()
            .find(|pair| pair[0] == tagged)
        {
            entry[1] = entry[1].saturating_add(weight);
        } else if self.recent_token_counts.len() >= 2048 {
            self.recent_token_counts.remove(0);
            self.recent_token_counts.push([tagged, weight]);
        } else {
            self.recent_token_counts.push([tagged, weight]);
        }
    }

    /// Build `dry_scratch` combining global `recent_token_counts` (`0xFF` row mask) with, when
    /// `ngrams` (reasoning still open), exact per-row DRY (Don't Repeat Yourself) exponential
    /// n-gram penalties for each row `r` of `block`. Answers, code and tool calls must copy
    /// identifiers verbatim, so they never get DRY. For row `r`, the context ends with `history` +
    /// `block[1..=r]`; any earlier match of length `L >= 3` in the last 512 tokens penalizes it.
    pub(crate) fn build_dry_penalties(
        &mut self,
        history: &[u32],
        block: &[u32],
        ngrams: bool,
        min_pos: usize,
    ) {
        let t_cpu = Instant::now();
        self.dry_scratch.clear();
        if (self.rep_penalty - 1.0).abs() > 1e-4 || self.presence_penalty.abs() > 1e-4 {
            self.dry_scratch
                .extend_from_slice(&self.recent_token_counts);
        }
        let hist_len = history.len();
        let search_start = hist_len.saturating_sub(512).max(min_pos);
        if !ngrams {
            // Answers, code and tool calls never get DRY (identifiers must copy verbatim), but a
            // degenerate verbatim cycle is not legitimate repetition: penalize the token that
            // would extend the loop, growing with how many times it has already repeated. The
            // cycle is already established in `history`, so the detection runs once and the
            // penalty applies to every verify row (each row's context ends inside the same loop).
            if let Some((period, cycles)) = detect_degenerate_cycle(history)
                && cycles >= 4
            {
                let continuation = history[history.len() - period];
                let excess = (cycles - 4).min(7);
                let weight = (32_u32 << excess).min(500);
                for row_idx in 0..block.len().min(MAX_VERIFY_TOKENS) {
                    if self.dry_scratch.len() >= 1024 {
                        break;
                    }
                    let tagged = ((row_idx as u32) << 24) | (continuation & 0x00FF_FFFF);
                    self.dry_scratch.push([tagged, weight]);
                }
            }
            self.last_cpu_ms = t_cpu.elapsed().as_secs_f64().mul_add(1e3, self.last_cpu_ms);
            return;
        }
        if hist_len < search_start + 4 {
            return;
        }
        for row_idx in 0..block.len().min(MAX_VERIFY_TOKENS) {
            let extra = &block[1..=row_idx];
            let total_len = hist_len + extra.len();
            let token_at = |idx: usize| -> u32 {
                if idx < hist_len {
                    history[idx]
                } else {
                    extra[idx - hist_len]
                }
            };
            let last_tok = token_at(total_len - 1);
            let prev_tok = token_at(total_len - 2);
            let mut max_match_per_tok: Vec<(u32, usize)> = Vec::new();
            for end_pos in (search_start + 3..total_len - 1).rev() {
                if token_at(end_pos - 1) == last_tok
                    && token_at(end_pos - 2) == prev_tok
                    && token_at(end_pos - 3) == token_at(total_len - 3)
                {
                    let mut match_len = 3_usize;
                    while match_len < 16
                        && end_pos > match_len
                        && total_len > match_len
                        && token_at(end_pos - 1 - match_len) == token_at(total_len - 1 - match_len)
                    {
                        match_len += 1;
                    }
                    let cand = token_at(end_pos);
                    if let Some(existing) = max_match_per_tok.iter_mut().find(|p| p.0 == cand) {
                        existing.1 = existing.1.max(match_len);
                    } else if max_match_per_tok.len() < 16 {
                        max_match_per_tok.push((cand, match_len));
                    }
                }
            }
            for (cand, match_len) in max_match_per_tok {
                // Only penalize long (>= 6-token) repeats inside `<think>` so normal math steps,
                // variable names, and structured checklists never get corrupted.
                if match_len < 6 {
                    continue;
                }
                let exp_shift = (match_len.saturating_sub(6)).min(7);
                let weight = (8_u32 << exp_shift).min(500);
                let tagged = ((row_idx as u32) << 24) | (cand & 0x00FF_FFFF);
                if self.dry_scratch.len() < 4096 {
                    self.dry_scratch.push([tagged, weight]);
                }
            }
        }
        if let Some((period, cycles)) = detect_degenerate_cycle(history)
            && cycles >= 8
        {
            let continuation = history[history.len() - period];
            let excess = (cycles - 8).min(7);
            let weight = (32_u32 << excess).min(500);
            for row_idx in 0..block.len().min(MAX_VERIFY_TOKENS) {
                if self.dry_scratch.len() >= 4096 {
                    break;
                }
                let tagged = ((row_idx as u32) << 24) | (continuation & 0x00FF_FFFF);
                self.dry_scratch.push([tagged, weight]);
            }
        }
        self.last_cpu_ms = t_cpu.elapsed().as_secs_f64().mul_add(1e3, self.last_cpu_ms);
    }
    /// Checkpoint boundaries to stop prefill at: the longest resident-prefix LCP, the system
    /// turn's end (agents resend it), and — for short prompts — the final row. Each is `(row,
    /// pinned)`; `pinned` checkpoints survive eviction.
    fn prefill_milestones(&self, prompt_ids: &[u32]) -> Vec<(usize, bool)> {
        let mut milestones = Vec::with_capacity(3);
        let lcp_with_resident = self
            .active_tokens
            .iter()
            .zip(prompt_ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_ids.len().saturating_sub(1));
        if lcp_with_resident >= 8 && lcp_with_resident < prompt_ids.len() {
            milestones.push((lcp_with_resident, true));
        }
        // The first turn's end (the system prompt, however long) is the prefix agents resend.
        if let Some(pos) = prompt_ids.iter().position(|&id| id == IM_END_ID) {
            let se = if prompt_ids.get(pos + 1) == Some(&NEWLINE_ID) {
                pos + 2
            } else {
                pos + 1
            };
            if se >= 8 && se < prompt_ids.len() {
                milestones.push((se, true));
            }
        }
        if prompt_ids.len() >= 32 && prompt_ids.len() <= ANE_MIN_ROWS {
            milestones.push((prompt_ids.len() - 1, false));
        }
        milestones.sort_by_key(|&(pos, _)| pos);
        milestones.dedup_by_key(|m| m.0);
        milestones
    }

    pub fn generate_ids_streaming(
        &mut self,
        prompt_ids: &[u32],
        params: SamplingParams,
        on_piece: impl FnMut(&str),
    ) -> crate::Result<GenerationReport> {
        let mut on_piece = Some(on_piece);
        block_on_future(self.generate_ids_streaming_async_stoppable(
            prompt_ids,
            params,
            |piece| {
                if let Some(f) = &mut on_piece {
                    f(piece);
                }
            },
            || false,
        ))
    }

    /// Generate a multimodal response from an image (`image_bytes`) + text prompt (`prompt`),
    /// automatically lazy-loading `Region "vision"` (Yowie-2B 24L `ViT` + MGVB `≤ 512` tokens)
    /// and evicting it before text decode when `keep_vision == false`.
    pub fn generate_multimodal(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        params: SamplingParams,
    ) -> crate::Result<GenerationReport> {
        self.generate_multimodal_streaming(image_bytes, prompt, params, |_| {})
    }

    pub fn generate_multimodal_streaming(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        params: SamplingParams,
        on_piece: impl FnMut(&str),
    ) -> crate::Result<GenerationReport> {
        let mut on_piece = Some(on_piece);
        let report = block_on_future(self.generate_multimodal_streaming_async_stoppable(
            image_bytes,
            prompt,
            params,
            |piece| {
                if let Some(f) = &mut on_piece {
                    f(piece);
                }
            },
            || false,
        ))?;
        self.active_tokens.clear();
        self.rope_delta = 0;
        self.position = 0;
        Ok(report)
    }

    /// Build the multimodal token sequence for `images` + `prompt` using `Yowie-2B`'s
    /// `<|vision_start|><|image_pad|>...<|vision_end|>` layout and 3D M-RoPE positions.
    fn build_multimodal_prompt(
        &self,
        images: &[EncodedImage],
        prompt: &str,
    ) -> crate::Result<(Vec<u32>, Vec<[u32; 4]>, i32)> {
        const USER_MARKER: &str = "<|im_start|>user\n";
        let prompt_ids = if let Some(marker_pos) = prompt.rfind(USER_MARKER) {
            // Preformatted conversation (e.g. from the HTTP server): encode up to and including
            // the final user marker, splice in the vision blocks, then encode the tail.
            let head_end = marker_pos + USER_MARKER.len();
            let (head, tail) = prompt.split_at_checked(head_end).ok_or_else(|| {
                Error::InvalidArgument("user marker boundary is not a char boundary".into())
            })?;
            let mut ids = self.encode_text(head)?;
            for img in images {
                ids.push(VISION_START_ID);
                ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, img.token_count));
                ids.push(VISION_END_ID);
            }
            ids.extend(self.encode_text(tail)?);
            ids
        } else {
            let mut ids = self.encode_text(&format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n",
                Self::DEFAULT_SYSTEM_PROMPT
            ))?;
            for img in images {
                ids.push(VISION_START_ID);
                ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, img.token_count));
                ids.push(VISION_END_ID);
            }
            let suffix = format!("{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n");
            ids.extend(self.encode_text(&suffix)?);
            ids
        };

        let (flat_pos, rope_delta) = compute_mrope_positions(&prompt_ids, images);
        let pos3d: Vec<[u32; 4]> = flat_pos.as_chunks::<4>().0.to_vec();
        Ok((prompt_ids, pos3d, rope_delta))
    }

    /// Lazily map `Region "vision"` from `self.model_path` only when visual input arrives.
    fn ensure_vision_tower(&mut self) -> crate::Result<()> {
        if self.vision.is_some() {
            return Ok(());
        }
        if self.has_vision_region {
            self.vision = Some(VisionEncoder::open_region(
                &self.ctx,
                &self.shaders,
                &self.model_path,
            )?);
            return Ok(());
        }
        Err(Error::InvalidArgument(
            "this artifact does not include a \"vision\" region".into(),
        ))
    }

    /// Lazily map `Region "aux"` (System One `LoRA`, `DecisionHead`, `EmbeddingHead`) on first use.
    fn ensure_aux_region(&mut self) -> crate::Result<()> {
        if self.aux.is_some() {
            return Ok(());
        }
        if self.has_aux_region {
            self.aux = Some(LoraAdapter::open_aux_region(&self.ctx, &self.model_path)?);
        }
        Ok(())
    }

    /// Encode already-prepared images (async entry points decode on the blocking pool
    /// first). Evicting the vision tower afterwards is the caller's job.
    fn encode_images_inner(
        &mut self,
        prepared: &[PreparedImage],
    ) -> crate::Result<Vec<EncodedImage>> {
        if prepared.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_vision_tower()?;
        if self.vision_ane.is_none() {
            self.vision_ane = Some(VisionAneState::start());
        }
        // Non-blocking poll: a still-compiling program just means GPU encode for this call.
        if matches!(self.vision_ane, Some(VisionAneState::Pending(_))) {
            let state = self.vision_ane.take();
            if let Some(VisionAneState::Pending(rx)) = state {
                self.vision_ane = Some(match rx.try_recv() {
                    Ok(Ok(prog)) => match VisionAneOffload::new(&self.ctx, &self.shaders, &prog) {
                        Ok(offload) => VisionAneState::Ready(Box::new(offload)),
                        Err(e) => VisionAneState::Off(e.to_string()),
                    },
                    Ok(Err(e)) => VisionAneState::Off(e.to_string()),
                    Err(std::sync::mpsc::TryRecvError::Empty) => VisionAneState::Pending(rx),
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        VisionAneState::Off("vision ANE compile thread disconnected".into())
                    }
                });
            }
        }
        let mut encoded = Vec::with_capacity(prepared.len());
        {
            let vis = self
                .vision
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("vision tower not loaded".into()))?;
            let offload = match &self.vision_ane {
                Some(VisionAneState::Ready(off))
                    if !matches!(self.vision_ane_decision, Some(Err(_))) =>
                {
                    Some(off.as_ref())
                }
                _ => None,
            };
            let mut calibrated = self.vision_ane_decision.is_some();
            for img in prepared {
                if !calibrated && let Some(off) = offload {
                    let calib_tokens = (img.num_patches() as u32).clamp(64, 1024);
                    self.vision_ane_decision =
                        Some(vis.calibrate_ane(&self.ctx, off, calib_tokens)?);
                    calibrated = true;
                }
                let active_ane =
                    offload.filter(|_| matches!(self.vision_ane_decision, Some(Ok(_))));
                encoded.push(vis.encode_with_ane(&self.ctx, img, active_ane)?);
            }
        }
        Ok(encoded)
    }

    /// Decode+patchify images on the blocking pool; async entry points call this so
    /// image CPU work never parks the engine worker thread.
    async fn prepare_images_async(images: Vec<Vec<u8>>) -> crate::Result<Vec<PreparedImage>> {
        tokio::task::spawn_blocking(move || {
            images
                .iter()
                .map(|raw| PreparedImage::from_bytes(raw, 1280))
                .collect()
        })
        .await
        .map_err(|e| Error::InvalidArgument(format!("image prep join failed: {e}")))?
    }

    /// Asynchronously prefill and decode `prompt_ids`, awaiting GPU completion through Metal 4
    /// commit feedback.
    pub async fn generate_ids_streaming_async(
        &mut self,
        prompt_ids: &[u32],
        params: SamplingParams,
        on_piece: impl FnMut(&str),
    ) -> crate::Result<GenerationReport> {
        self.generate_ids_streaming_async_stoppable(prompt_ids, params, on_piece, || false)
            .await
    }

    async fn generate_ids_streaming_async_stoppable(
        &mut self,
        prompt_ids: &[u32],
        params: SamplingParams,
        mut on_piece: impl FnMut(&str),
        mut should_stop: impl FnMut() -> bool,
    ) -> crate::Result<GenerationReport> {
        if prompt_ids.is_empty() {
            return Err(Error::InvalidArgument("prompt_ids cannot be empty".into()));
        }
        if prompt_ids.iter().any(|&id| id as usize >= VOCAB) {
            return Err(Error::InvalidArgument(
                "prompt_ids contain an id >= vocab size".into(),
            ));
        }
        let mut sampler = Sampler::new(params);
        let t_prefill_start = Instant::now();
        // Restore longest matching prefix checkpoint (or zero-copy resident continuation), then
        // prefill remaining tokens in chunks with automatic milestone checkpointing.
        let mut reused = self.restore_or_advance_prefix_async(prompt_ids).await?;
        // YaRN factor derives only from the actual prompt length (never a planned
        // generation budget): set it before the first prefill read so every chunk
        // sees one consistent factor; `ensure_kv_capacity` only ever raises it.
        if prompt_ids.len() > NATIVE_CONTEXT_TOKENS as usize {
            self.yarn_factor =
                ((prompt_ids.len() as f32) / (NATIVE_CONTEXT_TOKENS as f32)).clamp(1.0, 4.0);
        }
        // Grow KV once for the known prompt length (capped at the hot window) instead of
        // doubling from 1,024 mid-prefill and blitting the accumulated cache at every step.
        self.ensure_kv_capacity(prompt_ids.len().min(self.profile.hot_kv_capacity))?;
        let milestones = self.prefill_milestones(prompt_ids);
        let mut start = reused;
        let mut last_chunk_start = start;
        while start < prompt_ids.len() {
            if should_stop() {
                self.active_tokens = prompt_ids[..self.position.min(prompt_ids.len())].to_vec();
                let generated: Vec<u32> = Vec::new();
                let (reasoning_text, text) = self.split_reasoning_and_text(&generated)?;
                let prefill_ms = t_prefill_start.elapsed().as_secs_f64() * 1000.0;
                return Ok(GenerationReport {
                    text,
                    reasoning_text,
                    prompt_tokens: prompt_ids.len(),
                    cached_prefix_tokens: reused,
                    generated_tokens: 0,
                    token_ids: generated,
                    prefill_ms,
                    decode_ms: 0.0,
                    prefill_tok_per_s: (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
                    decode_tok_per_s: 0.0,
                    speculative_rounds: 0,
                    drafted_tokens: 0,
                    accepted_tokens: 0,
                    ngram_accepted_tokens: 0,
                    decode_encode_ms: 0.0,
                    decode_cpu_ms: 0.0,
                    decode_dispatches: 0,
                });
            }
            last_chunk_start = start;
            let mut end = (start + self.profile.prefill_rows).min(prompt_ids.len());
            let mut hit_milestone = None;
            for &(m_pos, pinned) in &milestones {
                if m_pos > start
                    && m_pos < end
                    && !self
                        .prefix_cache
                        .iter()
                        .any(|ckpt| ckpt.tokens == prompt_ids[..m_pos])
                {
                    end = m_pos;
                    hit_milestone = Some((m_pos, pinned));
                    break;
                }
            }
            let chunk = &prompt_ids[start..end];
            let is_last = end == prompt_ids.len();
            self.dry_scratch.clear();
            match self
                .forward_step_async(
                    Some(chunk),
                    chunk.len(),
                    Rope::Text(self.rope_delta),
                    false,
                    usize::from(is_last),
                    if is_last { sampler.active_top_k() } else { 0 },
                )
                .await
            {
                Ok(()) => {}
                // The ANE failed (now off) and the engine was reset: prefill it all again on the GPU.
                Err(Error::AneFailed) => {
                    (start, reused) = (0, 0);
                    continue;
                }
                Err(e) => return Err(e),
            }
            self.position += chunk.len();
            self.active_tokens.extend_from_slice(chunk);
            if !is_last
                && self.mtp.is_some()
                && !self.nvme_kv.has_spilled()
                && self.mtp_pos == start
                && end <= self.kv_capacity
            {
                // Warm MTP KV cache for this non-final prefill chunk (`prompt_ids[start+1..=end]`)
                // and stash `h_post[end-1]` in `mtp_h_buf[0]` for milestone checkpointing.
                let payload = self.artifact.payload_buffer.clone();
                let chunk_len = chunk.len();
                let mut mtp_batch = CommandBatch::new(&self.ctx)?;
                self.ops.rms_norm(
                    &mut mtp_batch,
                    &self.hidden,
                    &payload,
                    self.final_norm,
                    &self.normed,
                    WIDTH as u32,
                    chunk_len as u32,
                    EPSILON,
                );
                mtp_batch.blit_buffer_copies([BufferCopyRequest {
                    source: &self.normed,
                    source_offset: (chunk_len - 1) * WIDTH * 4,
                    destination: &self.mtp_h_buf,
                    destination_offset: 0,
                    size: WIDTH * 4,
                }])?;
                let normed_buf = self.normed.clone();
                self.encode_mtp_step(
                    &mut mtp_batch,
                    &prompt_ids[start + 1..=end],
                    None,
                    (&normed_buf, 0),
                    start,
                    false,
                    0,
                )?;
                mtp_batch.commit_and_await().await?;
                self.mtp_pos = end;
            }
            if let Some((m_pos, pinned)) = hit_milestone
                && !is_last
            {
                // Best-effort: a checkpoint that cannot be made only costs a later prefill.
                let _ = self
                    .save_prefix_checkpoint_async(&prompt_ids[..m_pos], pinned)
                    .await;
            }
            start = end;
        }
        self.decode_from_prefilled_logits_async_stoppable(
            prompt_ids,
            reused,
            t_prefill_start.elapsed().as_secs_f64() * 1000.0,
            Some(last_chunk_start),
            &mut sampler,
            &mut on_piece,
            &mut should_stop,
        )
        .await
    }

    async fn decode_from_prefilled_logits_async_stoppable(
        &mut self,
        prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        prefill_ms: f64,
        mtp_final_chunk_start: Option<usize>,
        sampler: &mut Sampler,
        on_piece: &mut impl FnMut(&str),
        mut should_stop: impl FnMut() -> bool,
    ) -> crate::Result<GenerationReport> {
        let max_new_tokens = MAX_CONTEXT_TOKENS.saturating_sub(self.position);
        if max_new_tokens == 0 {
            self.active_tokens = prompt_ids[..self.position.min(prompt_ids.len())].to_vec();
            let generated: Vec<u32> = Vec::new();
            let (reasoning_text, text) = self.split_reasoning_and_text(&generated)?;
            return Ok(GenerationReport {
                text,
                reasoning_text,
                prompt_tokens: prompt_ids.len(),
                cached_prefix_tokens,
                generated_tokens: 0,
                token_ids: generated,
                prefill_ms,
                decode_ms: 0.0,
                prefill_tok_per_s: (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
                decode_tok_per_s: 0.0,
                speculative_rounds: 0,
                drafted_tokens: 0,
                accepted_tokens: 0,
                ngram_accepted_tokens: 0,
                decode_encode_ms: 0.0,
                decode_cpu_ms: 0.0,
                decode_dispatches: 0,
            });
        }
        let mut history = prompt_ids.to_vec();
        let mut stream_state = Vec::new();
        self.rep_penalty = 1.0;
        self.recent_token_counts.clear();
        // The template leaves `<think>` open for reasoning or closes it up front (`<think>\n\n</think>`).
        let thinking_open = prompt_ids.iter().rposition(|&id| id == THINK_START_ID)
            > prompt_ids.iter().rposition(|&id| id == THINK_END_ID);
        // Official Yowie-2B coding/VL thinking profile (`temperature=0.6, top_p=0.95, top_k=20,
        // presence_penalty=0.0`); verbatim loops are handled by DRY (`match_len >= 6`) + cycle guard.
        self.presence_penalty = 0.0;
        let prompt_len = prompt_ids.len();
        let anchor_only = [*prompt_ids.last().unwrap_or(&0)];
        self.build_dry_penalties(&history, &anchor_only, thinking_open, prompt_len);
        let first_top_k = sampler.active_top_k();
        let first = if !self.dry_scratch.is_empty() {
            let freq_pen = 0.10_f32;
            let fut = {
                let mut batch = CommandBatch::new(&self.ctx)?;
                self.sampling.encode_repetition_penalty(
                    &mut batch,
                    &self.logits,
                    0,
                    &self.dry_scratch,
                    VOCAB,
                    1,
                    self.rep_penalty,
                    freq_pen,
                    self.presence_penalty,
                );
                if first_top_k == 1 {
                    self.sampling
                        .encode_greedy_rows(&mut batch, &self.logits, 0, VOCAB, 1)?;
                } else {
                    self.sampling.encode_topk_rows(
                        &mut batch,
                        &self.logits,
                        0,
                        VOCAB,
                        1,
                        first_top_k,
                    )?;
                }
                batch.commit_and_await()
            };
            fut.await?;
            if first_top_k == 1 {
                let token_id = check_greedy_token(self.sampling.read_greedy_row0().best_id)?;
                crate::sampler::SamplingResult {
                    token_id,
                    is_eos: sampler.is_eos(token_id),
                }
            } else {
                sampler.select_from_candidates(self.sampling.read_topk_row(0, first_top_k))
            }
        } else if first_top_k == 1 {
            let token_id = check_greedy_token(self.sampling.read_greedy_row0().best_id)?;
            crate::sampler::SamplingResult {
                token_id,
                is_eos: sampler.is_eos(token_id),
            }
        } else {
            sampler.select_from_candidates(self.sampling.read_topk_row(0, first_top_k))
        };
        let mut generated = vec![first.token_id];
        history.push(first.token_id);
        self.record_recent_token(first.token_id, 1);
        if !first.is_eos
            && let Some(piece) = self.stream_token_piece(&mut stream_state, first.token_id)
        {
            on_piece(&piece);
        }
        if first.is_eos || max_new_tokens <= 1 || should_stop() {
            if let Some(piece) = Self::flush_stream_state(&mut stream_state) {
                on_piece(&piece);
            }
            self.active_tokens = prompt_ids[..self.position.min(prompt_ids.len())].to_vec();
            let (reasoning_text, text) = self.split_reasoning_and_text(&generated)?;
            return Ok(GenerationReport {
                text,
                reasoning_text,
                prompt_tokens: prompt_ids.len(),
                cached_prefix_tokens,
                generated_tokens: generated.len(),
                token_ids: generated,
                prefill_ms,
                decode_ms: 0.0,
                prefill_tok_per_s: (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
                decode_tok_per_s: 0.0,
                speculative_rounds: 0,
                drafted_tokens: 0,
                accepted_tokens: 0,
                ngram_accepted_tokens: 0,
                decode_encode_ms: 0.0,
                decode_cpu_ms: 0.0,
                decode_dispatches: 0,
            });
        }

        let t_decode_start = Instant::now();
        self.last_encode_ms = 0.0;
        self.last_dispatches = 0;
        self.last_cpu_ms = 0.0;
        let mut speculative_rounds = 0_usize;
        let mut drafted_tokens = 0_usize;
        let mut accepted_tokens = 0_usize;
        let mut ngram_accepted_tokens = 0_usize;
        let mut pending_drafts: Option<PendingDrafts> = None;
        let mut ngram_ema = 0.5_f32;
        let mut closed_thinking = !thinking_open || first.token_id == THINK_END_ID;
        if closed_thinking {
            self.rep_penalty = sampler.repetition_penalty();
            self.presence_penalty = 0.0;
            self.recent_token_counts.clear();
        }
        // Always run maximum uninterrupted `<think>` reasoning until EOS/stop/context-full.
        // Intervene with a graceful boundary-aligned `</think>` close only when
        // `dry_scratch_has_loop()` confirms `LOOP_CONFIRM_HITS` verbatim n-gram repeats
        // (`>= 8` tokens) past `LOOP_THINK_FLOOR` (breaking thinking spirals without truncating
        // genuine deep reasoning).
        let mut loop_hits = 0_usize;
        let mut loop_triggered_at: Option<usize> = None;
        let mut mtp_synced = false;
        if let Some(last_start) = mtp_final_chunk_start
            && self.mtp.is_some()
            && !self.nvme_kv.has_spilled()
            && self.mtp_pos == last_start
            && self.position + MTP_MAX_DRAFTS + 2 <= self.profile.hot_kv_capacity
        {
            self.ensure_kv_capacity(self.position + MTP_MAX_DRAFTS + 2)?;
            if !self.nvme_kv.has_spilled() && self.position + MTP_MAX_DRAFTS + 2 <= self.kv_capacity
            {
                let chunk_len = prompt_ids.len() - last_start;
                let mut sync_toks = Vec::with_capacity(chunk_len);
                sync_toks.extend_from_slice(&prompt_ids[last_start + 1..]);
                sync_toks.push(first.token_id);
                let top_k = sampler.active_top_k();
                let gpu_params = sampler.gpu_sample_params();
                let payload = self.artifact.payload_buffer.clone();
                let rem = max_new_tokens.saturating_sub(generated.len());
                let max_d = rem.saturating_sub(1).min(MTP_MAX_DRAFTS);
                let chain_base = last_start + chunk_len;
                let max_chain = max_d
                    .saturating_sub(1)
                    .min(MTP_MAX_DRAFTS - 1)
                    .min(self.kv_capacity.saturating_sub(chain_base));
                let round_rows = usize::from(max_d >= 1) * (max_chain + 1);
                let fut = {
                    let mut batch = CommandBatch::new(&self.ctx)?;
                    self.ops.rms_norm(
                        &mut batch,
                        &self.hidden,
                        &payload,
                        self.final_norm,
                        &self.normed,
                        WIDTH as u32,
                        chunk_len as u32,
                        EPSILON,
                    );
                    let normed_buf = self.normed.clone();
                    let slice = self.encode_mtp_step(
                        &mut batch,
                        &sync_toks,
                        None,
                        (&normed_buf, 0),
                        last_start,
                        true,
                        0,
                    )?;
                    if round_rows > 0 {
                        self.encode_mtp_chain(
                            &mut batch, chain_base, max_chain, slice, top_k, gpu_params,
                        )?;
                    }
                    batch.commit_and_await()
                };
                fut.await?;
                self.mtp_pos = self.position;
                mtp_synced = true;
                if round_rows > 0 {
                    let (d_toks, d_dists) = self.read_mtp_round(sampler, top_k, round_rows);
                    for &t in &d_toks {
                        check_greedy_token(t)?;
                    }
                    pending_drafts = Some(PendingDrafts {
                        tokens: d_toks,
                        dists: d_dists,
                        is_mtp: true,
                        pre_verified: false,
                    });
                }
            }
        }
        // Reused `[anchor, drafts...]` verify-block buffer; `MAX_VERIFY_TOKENS + 1` rows is the
        // longest block a round can encode.
        let mut verify_block = Vec::with_capacity(MAX_VERIFY_TOKENS + 1);
        let mut think_checked = 0_usize;

        while generated.len() < max_new_tokens && !should_stop() {
            if !closed_thinking {
                // Monotonic cursor: by invariant no think-end exists before `think_checked`,
                // so only the unscanned tail needs checking (was an O(n) rescan per token).
                let hit = generated[think_checked..]
                    .iter()
                    .any(|&id| matches!(id, THINK_END_ID | TOOL_CALL_START_ID));
                think_checked = generated.len();
                if hit {
                    closed_thinking = true;
                    self.rep_penalty = sampler.repetition_penalty();
                    self.presence_penalty = 0.0;
                    self.recent_token_counts.clear();
                }
            }
            let anchor = *generated.last().unwrap_or(&0);
            let remaining = max_new_tokens - generated.len();
            let mut pre_verified = false;
            let mut is_mtp_draft = false;
            let mut draft_dists: Vec<Vec<(u32, f32)>> = Vec::new();
            let drafts = if let Some(p) = pending_drafts.take() {
                draft_dists = p.dists;
                is_mtp_draft = p.is_mtp;
                pre_verified = p.pre_verified;
                p.tokens
            } else if remaining > 1
                && !self.nvme_kv.has_spilled()
                && detect_degenerate_cycle(&history).is_none()
            {
                let t_cpu = Instant::now();
                let ng = lookup_ngram_draft_adaptive(&history, remaining.min(7), ngram_ema);
                self.last_cpu_ms = t_cpu.elapsed().as_secs_f64().mul_add(1e3, self.last_cpu_ms);
                ng
            } else {
                Vec::new()
            };

            if !drafts.is_empty() {
                speculative_rounds += 1;
                let draft_count = drafts.len();
                drafted_tokens += draft_count;
                let block = {
                    verify_block.clear();
                    verify_block.push(anchor);
                    verify_block.extend_from_slice(&drafts);
                    &*verify_block
                };

                let top_k = sampler.active_top_k();
                let gpu_params = sampler.gpu_sample_params();
                if pre_verified {
                    if !closed_thinking
                        && generated.len() >= LOOP_THINK_FLOOR
                        && self.dry_scratch_has_loop()
                    {
                        loop_hits += 1;
                        if loop_hits >= LOOP_CONFIRM_HITS && loop_triggered_at.is_none() {
                            loop_triggered_at = Some(generated.len());
                        }
                    }
                } else {
                    self.build_dry_penalties(&history, block, !closed_thinking, prompt_len);
                    if !closed_thinking {
                        if generated.len() >= LOOP_THINK_FLOOR && self.dry_scratch_has_loop() {
                            loop_hits += 1;
                            if loop_hits >= LOOP_CONFIRM_HITS && loop_triggered_at.is_none() {
                                loop_triggered_at = Some(generated.len());
                            }
                        }
                        let close_floor = loop_triggered_at;
                        if let Some(floor) = close_floor {
                            for (r, &prev_tok) in block.iter().enumerate() {
                                self.push_think_end_boost(
                                    r as u32,
                                    prev_tok,
                                    generated.len(),
                                    floor,
                                );
                            }
                        }
                    }
                    self.forward_step_async(
                        Some(block),
                        block.len(),
                        Rope::Text(self.rope_delta),
                        true,
                        block.len(),
                        top_k,
                    )
                    .await?;
                }
                let greedy_rows = (top_k == 1).then(|| self.sampling.read_greedy_rows(block.len()));
                let mut accepted = 0_usize;
                let mut hit_eos = false;
                for i in 0..draft_count {
                    let (ok, target_pick) = if let Some(rows) = greedy_rows.as_deref() {
                        let best = check_greedy_token(rows[i].best_id)?;
                        (best == drafts[i], best)
                    } else {
                        let q_dist = draft_dists.get(i).map_or(&[][..], Vec::as_slice);
                        let (acc, res) = sampler.verify_draft(
                            drafts[i],
                            q_dist,
                            self.sampling.read_topk_row(i, top_k),
                        );
                        (acc, res.token_id)
                    };
                    if ok {
                        accepted += 1;
                        generated.push(target_pick);
                        history.push(target_pick);
                        self.record_recent_token(target_pick, 1);
                        if sampler.is_eos(target_pick) {
                            hit_eos = true;
                            break;
                        }
                        if let Some(piece) = self.stream_token_piece(&mut stream_state, target_pick)
                        {
                            on_piece(&piece);
                        }
                        if generated.len() >= max_new_tokens || should_stop() {
                            hit_eos = true;
                            break;
                        }
                    } else {
                        generated.push(target_pick);
                        history.push(target_pick);
                        self.record_recent_token(target_pick, 1);
                        if sampler.is_eos(target_pick) {
                            hit_eos = true;
                        } else if let Some(piece) =
                            self.stream_token_piece(&mut stream_state, target_pick)
                        {
                            on_piece(&piece);
                        }
                        if should_stop() {
                            hit_eos = true;
                        }
                        break;
                    }
                }
                if !hit_eos && accepted == draft_count && generated.len() < max_new_tokens {
                    let (bonus, _bonus_ent) =
                        self.sample_row(sampler, draft_count, greedy_rows.as_deref());
                    let bonus = check_greedy_token(bonus)?;
                    generated.push(bonus);
                    history.push(bonus);
                    self.record_recent_token(bonus, 1);
                    if sampler.is_eos(bonus) {
                        hit_eos = true;
                    } else if let Some(piece) = self.stream_token_piece(&mut stream_state, bonus) {
                        on_piece(&piece);
                        if should_stop() {
                            hit_eos = true;
                        }
                    }
                }

                accepted_tokens += accepted;
                if !is_mtp_draft {
                    ngram_accepted_tokens += accepted;
                    ngram_ema = 0.2_f32
                        .mul_add(accepted as f32 / draft_count.max(1) as f32, 0.8 * ngram_ema);
                }

                let active_extra = if self.lt2.is_some() {
                    self.loop_depth.saturating_sub(1)
                } else {
                    0
                };
                if accepted == draft_count {
                    for rstate in &mut self.recurrent {
                        std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                        std::mem::swap(&mut rstate.history, &mut rstate.rollback_history);
                    }
                    for pass in &mut self.lt2_recurrent[..active_extra] {
                        for rstate in pass {
                            std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                            std::mem::swap(&mut rstate.history, &mut rstate.rollback_history);
                        }
                    }
                }
                let kept_len = if accepted == draft_count {
                    block.len()
                } else {
                    accepted + 1
                };
                if !hit_eos && generated.len() < max_new_tokens {
                    let kept_u32 = kept_len as u32;
                    let mut has_work = false;
                    let next_rem = max_new_tokens - generated.len();
                    let next_anchor = *generated.last().unwrap_or(&0);
                    let can_mtp_next = mtp_synced
                        && next_rem > 1
                        && !self.nvme_kv.has_spilled()
                        && self.position + kept_len + MTP_MAX_DRAFTS + 2
                            <= self.profile.hot_kv_capacity;
                    if can_mtp_next {
                        self.ensure_kv_capacity(self.position + kept_len + MTP_MAX_DRAFTS + 2)?;
                    }
                    let use_mtp_next = can_mtp_next
                        && !self.nvme_kv.has_spilled()
                        && self.position + kept_len + MTP_MAX_DRAFTS + 2 <= self.kv_capacity;
                    if !use_mtp_next {
                        mtp_synced = false;
                    }
                    let ng_cpu = if !use_mtp_next
                        && next_rem > 1
                        && !self.nvme_kv.has_spilled()
                        && detect_degenerate_cycle(&history).is_none()
                    {
                        lookup_ngram_draft_adaptive(&history, next_rem.min(7), ngram_ema)
                    } else {
                        Vec::new()
                    };
                    let fuse_verify = !use_mtp_next
                        && loop_triggered_at.is_none()
                        && sampler.is_greedy()
                        && !ng_cpu.is_empty();
                    let mut fused = false;
                    let mut mtp_round: Option<usize> = None;
                    let fut_opt = {
                        let mut batch = CommandBatch::new_concurrent(&self.ctx)?;
                        if accepted < draft_count {
                            has_work = true;
                            batch.independent(|batch| {
                                for rstate in &self.recurrent {
                                    self.ops.gdn_replay_state_only(
                                        batch,
                                        &rstate.tape_qkv,
                                        &rstate.tape_convolved,
                                        &rstate.tape_decay,
                                        &rstate.tape_beta,
                                        &rstate.history,
                                        &rstate.rollback_history,
                                        &rstate.state,
                                        &rstate.rollback_state,
                                        kept_u32,
                                    );
                                }
                                for pass in &self.lt2_recurrent[..active_extra] {
                                    for rstate in pass {
                                        self.ops.gdn_replay_state_only(
                                            batch,
                                            &rstate.tape_qkv,
                                            &rstate.tape_convolved,
                                            &rstate.tape_decay,
                                            &rstate.tape_beta,
                                            &rstate.history,
                                            &rstate.rollback_history,
                                            &rstate.state,
                                            &rstate.rollback_state,
                                            kept_u32,
                                        );
                                    }
                                }
                                Ok::<(), nano_metal::Error>(())
                            })?;
                            for rstate in &mut self.recurrent {
                                std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                                std::mem::swap(&mut rstate.history, &mut rstate.rollback_history);
                            }
                            for pass in &mut self.lt2_recurrent[..active_extra] {
                                for rstate in pass {
                                    std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                                    std::mem::swap(
                                        &mut rstate.history,
                                        &mut rstate.rollback_history,
                                    );
                                }
                            }
                        }
                        self.position += kept_len;
                        if use_mtp_next {
                            let mut sync_toks = Vec::with_capacity(kept_len);
                            sync_toks.extend_from_slice(&drafts[..accepted]);
                            sync_toks.push(next_anchor);
                            let h_buf = self.mtp_h_buf.clone();
                            let slot = self.mtp_pos;
                            let chain_base = slot + kept_len;
                            let max_d = next_rem.saturating_sub(1).min(MTP_MAX_DRAFTS);
                            let max_chain = max_d
                                .saturating_sub(1)
                                .min(MTP_MAX_DRAFTS - 1)
                                .min(self.kv_capacity.saturating_sub(chain_base));
                            let slice = self.encode_mtp_step(
                                &mut batch,
                                &sync_toks,
                                None,
                                (&h_buf, 0),
                                slot,
                                true,
                                0,
                            )?;
                            mtp_round = (max_d >= 1)
                                .then(|| {
                                    self.encode_mtp_chain(
                                        &mut batch, chain_base, max_chain, slice, top_k, gpu_params,
                                    )
                                })
                                .transpose()?;
                            self.mtp_pos += kept_len;
                            Some(batch.commit_and_await())
                        } else if fuse_verify {
                            let rows = 1 + ng_cpu.len();
                            batch.submit_and_renew()?;
                            verify_block.clear();
                            verify_block.push(next_anchor);
                            verify_block.extend_from_slice(&ng_cpu);
                            self.build_dry_penalties(
                                &history,
                                &verify_block,
                                !closed_thinking,
                                prompt_len,
                            );
                            self.encode_embed_tokens(&mut batch, &verify_block);
                            let (verify_batch, _) = {
                                let t = Instant::now();
                                let r = self.encode_forward_step(
                                    Some(batch),
                                    None,
                                    rows,
                                    Rope::Text(self.rope_delta),
                                    true,
                                    rows,
                                    sampler.active_top_k(),
                                    false,
                                )?;
                                self.last_encode_ms =
                                    t.elapsed().as_secs_f64().mul_add(1e3, self.last_encode_ms);
                                self.last_dispatches += u64::from(r.0.dispatch_count());
                                r
                            };
                            fused = true;
                            Some(verify_batch.commit_and_await())
                        } else {
                            has_work.then(|| batch.commit_and_await())
                        }
                    };
                    if let Some(fut) = fut_opt {
                        fut.await?;
                    }
                    if use_mtp_next {
                        if let Some(n) = mtp_round {
                            let (d_toks, d_dists) = self.read_mtp_round(sampler, top_k, n);
                            for &t in &d_toks {
                                check_greedy_token(t)?;
                            }
                            pending_drafts = Some(PendingDrafts {
                                tokens: d_toks,
                                dists: d_dists,
                                is_mtp: true,
                                pre_verified: false,
                            });
                        }
                    } else if !ng_cpu.is_empty() {
                        pending_drafts = Some(PendingDrafts {
                            tokens: ng_cpu,
                            dists: Vec::new(),
                            is_mtp: false,
                            pre_verified: fused,
                        });
                    }
                    continue;
                }
                if accepted < draft_count {
                    // The verify round left `state`/`history` at the pre-verify boundary and only
                    // wrote `rollback_*`. Replaying the accepted prefix here keeps the GDN state
                    // consistent with `position` when generation exits early (EOS/stop/max tokens);
                    // without it a reused engine that prefix-caches these tokens would skip
                    // prefill over tokens the recurrent state never consumed. Same ops and
                    // buffer-handle swap as the continue path above.
                    let kept_u32 = kept_len as u32;
                    let mut batch = CommandBatch::new_concurrent(&self.ctx)?;
                    for rstate in &self.recurrent {
                        self.ops.gdn_replay_state_only(
                            &mut batch,
                            &rstate.tape_qkv,
                            &rstate.tape_convolved,
                            &rstate.tape_decay,
                            &rstate.tape_beta,
                            &rstate.history,
                            &rstate.rollback_history,
                            &rstate.state,
                            &rstate.rollback_state,
                            kept_u32,
                        );
                    }
                    for pass in &self.lt2_recurrent[..active_extra] {
                        for rstate in pass {
                            self.ops.gdn_replay_state_only(
                                &mut batch,
                                &rstate.tape_qkv,
                                &rstate.tape_convolved,
                                &rstate.tape_decay,
                                &rstate.tape_beta,
                                &rstate.history,
                                &rstate.rollback_history,
                                &rstate.state,
                                &rstate.rollback_state,
                                kept_u32,
                            );
                        }
                    }
                    for rstate in &mut self.recurrent {
                        std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                        std::mem::swap(&mut rstate.history, &mut rstate.rollback_history);
                    }
                    for pass in &mut self.lt2_recurrent[..active_extra] {
                        for rstate in pass {
                            std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                            std::mem::swap(&mut rstate.history, &mut rstate.rollback_history);
                        }
                    }
                    batch.commit_and_await().await?;
                }
                // Keep position consistent with the tokens committed to `generated` even when
                // ending here on EOS/should_stop or context-full.
                self.position += kept_len;
                break;
            }

            let top_k = sampler.active_top_k();
            self.build_dry_penalties(&history, &[anchor], !closed_thinking, prompt_len);
            if !closed_thinking {
                if generated.len() >= LOOP_THINK_FLOOR && self.dry_scratch_has_loop() {
                    loop_hits += 1;
                    if loop_hits >= LOOP_CONFIRM_HITS && loop_triggered_at.is_none() {
                        loop_triggered_at = Some(generated.len());
                    }
                }
                let close_floor = loop_triggered_at;
                if let Some(floor) = close_floor {
                    self.push_think_end_boost(0, anchor, generated.len(), floor);
                }
            }
            self.forward_step_async(
                Some(&[anchor]),
                1,
                Rope::Text(self.rope_delta),
                false,
                1,
                top_k,
            )
            .await?;
            self.position += 1;
            let next_id = if top_k == 1 {
                check_greedy_token(self.sampling.read_greedy_row0().best_id)?
            } else {
                self.sample_row(sampler, 0, None).0
            };
            let next_id = check_greedy_token(next_id)?;
            let next_is_eos = sampler.is_eos(next_id);
            generated.push(next_id);
            history.push(next_id);
            self.record_recent_token(next_id, 1);
            if next_is_eos {
                break;
            }
            if let Some(piece) = self.stream_token_piece(&mut stream_state, next_id) {
                on_piece(&piece);
                if should_stop() {
                    break;
                }
            }
        }

        if let Some(piece) = Self::flush_stream_state(&mut stream_state) {
            on_piece(&piece);
        }

        self.active_tokens = history[..self.position.min(history.len())].to_vec();
        let decode_ms = t_decode_start.elapsed().as_secs_f64() * 1000.0;
        let decode_tokens = generated.len().saturating_sub(1);
        let (reasoning_text, text) = self.split_reasoning_and_text(&generated)?;
        Ok(GenerationReport {
            text,
            reasoning_text,
            prompt_tokens: prompt_ids.len(),
            cached_prefix_tokens,
            generated_tokens: generated.len(),
            token_ids: generated,
            prefill_ms,
            decode_ms,
            prefill_tok_per_s: (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
            decode_tok_per_s: if decode_ms > 0.0 {
                (decode_tokens as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            },
            speculative_rounds,
            drafted_tokens,
            accepted_tokens,
            ngram_accepted_tokens,
            decode_encode_ms: self.last_encode_ms + self.last_cpu_ms,
            decode_cpu_ms: self.last_cpu_ms,
            decode_dispatches: self.last_dispatches,
        })
    }

    /// Asynchronously generate a multimodal response from an image (`image_bytes`) + text prompt (`prompt`),
    /// lazily loading `Region "vision"` (Yowie-2B 24L `ViT` + MGVB `≤ 512` tokens) and immediately evicting it
    /// before text generation (`0 MiB` vision RAM during decode).
    pub async fn generate_multimodal_streaming_async(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        params: SamplingParams,
        on_piece: impl FnMut(&str),
    ) -> crate::Result<GenerationReport> {
        self.generate_multimodal_streaming_async_stoppable(
            image_bytes,
            prompt,
            params,
            on_piece,
            || false,
        )
        .await
    }

    #[expect(unsafe_code)]
    async fn generate_multimodal_streaming_async_stoppable(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        params: SamplingParams,
        mut on_piece: impl FnMut(&str),
        mut should_stop: impl FnMut() -> bool,
    ) -> crate::Result<GenerationReport> {
        let owned_bytes = image_bytes.to_vec();
        let prep =
            tokio::task::spawn_blocking(move || PreparedImage::from_bytes(&owned_bytes, 1280))
                .await
                .map_err(|e| Error::InvalidArgument(format!("image prep join failed: {e}")))??;
        self.ensure_vision_tower()?;
        let encoded = {
            let vis = self
                .vision
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("vision tower not loaded".into()))?;
            vis.encode(&self.ctx, &prep)?
        };
        self.vision = None;

        let images = [encoded];
        let (prompt_ids, pos3d, rope_delta) = self.build_multimodal_prompt(&images, prompt)?;
        let flat_img_embeds = &images[0].embeddings;
        self.reset();
        self.rope_delta = rope_delta;

        let t_prefill_start = Instant::now();
        let mut img_feat_cursor = 0_usize;
        let mut start = 0;
        let mut sampler = Sampler::new(params);
        while start < prompt_ids.len() {
            if should_stop() {
                self.active_tokens.clear();
                self.rope_delta = 0;
                self.position = 0;
                let generated: Vec<u32> = Vec::new();
                let (reasoning_text, text) = self.split_reasoning_and_text(&generated)?;
                let prefill_ms = t_prefill_start.elapsed().as_secs_f64() * 1000.0;
                return Ok(GenerationReport {
                    text,
                    reasoning_text,
                    prompt_tokens: prompt_ids.len(),
                    cached_prefix_tokens: 0,
                    generated_tokens: 0,
                    token_ids: generated,
                    prefill_ms,
                    decode_ms: 0.0,
                    prefill_tok_per_s: (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
                    decode_tok_per_s: 0.0,
                    speculative_rounds: 0,
                    drafted_tokens: 0,
                    accepted_tokens: 0,
                    ngram_accepted_tokens: 0,
                    decode_encode_ms: 0.0,
                    decode_cpu_ms: 0.0,
                    decode_dispatches: 0,
                });
            }
            let end = (start + self.profile.prefill_rows).min(prompt_ids.len());
            let chunk = &prompt_ids[start..end];
            let is_last = end == prompt_ids.len();
            self.embed_tokens_into_hidden_async(chunk).await?;
            unsafe {
                let h_slice = &mut self.hidden.as_mut_slice::<f32>()[..chunk.len() * WIDTH];
                for (t, &id) in chunk.iter().enumerate() {
                    if id == IMAGE_TOKEN_ID && img_feat_cursor + WIDTH <= flat_img_embeds.len() {
                        h_slice[t * WIDTH..(t + 1) * WIDTH].copy_from_slice(
                            &flat_img_embeds[img_feat_cursor..img_feat_cursor + WIDTH],
                        );
                        img_feat_cursor += WIDTH;
                    }
                }
                let r_slice = &mut self.rope_rows_buf.as_mut_slice::<[u32; 4]>()[..chunk.len()];
                r_slice.copy_from_slice(&pos3d[start..end]);
            }
            let rope_buf = self.rope_rows_buf.clone();
            self.dry_scratch.clear();
            self.forward_step_async(
                None,
                chunk.len(),
                Rope::Canvas(&rope_buf, 0),
                false,
                usize::from(is_last),
                if is_last { sampler.active_top_k() } else { 0 },
            )
            .await?;
            self.position += chunk.len();
            start = end;
        }
        let report = self
            .decode_from_prefilled_logits_async_stoppable(
                &prompt_ids,
                0,
                t_prefill_start.elapsed().as_secs_f64() * 1000.0,
                None,
                &mut sampler,
                &mut on_piece,
                &mut should_stop,
            )
            .await;
        self.active_tokens.clear();
        self.rope_delta = 0;
        self.position = 0;
        report
    }

    /// Evaluate a `TypeSafe` System One request (`noul` / `choice` / `score`) in one prefill pass
    /// per question (`0` generated tokens), using native `lm_head` option-logit readout (with an
    /// optional swappable System One `LoRA` in `Region "aux"`), or `DecisionHead` when packed.
    pub fn system_one(&mut self, req: &SystemOneRequest) -> crate::Result<SystemOneResponse> {
        block_on_future(self.system_one_async(req.clone()))
    }

    /// Async twin of `system_one`: image decode runs on the blocking pool and every
    /// GPU step is awaited instead of waited on.
    #[expect(unsafe_code)]
    pub async fn system_one_async(
        &mut self,
        mut req: SystemOneRequest,
    ) -> crate::Result<SystemOneResponse> {
        let t0 = Instant::now();
        let (state_text, questions) = prepare_request(&req)?;
        let prepared = Self::prepare_images_async(std::mem::take(&mut req.images)).await?;
        let encoded_images = self.encode_images_inner(&prepared)?;
        self.vision = None;

        // Lazily load Region "aux" if present (optional swappable System One `LoRA` / `DecisionHead`).
        self.ensure_aux_region()?;
        let (decision_head, has_s1_lora) = self.aux.as_ref().map_or((None, false), |aux| {
            (aux.decision_head.clone(), aux.has_lora)
        });

        let saved_loop_depth = self.loop_depth;
        self.loop_depth = 1; // System One uses a single causal prefill pass
        self.lora_active = has_s1_lora;

        let result = async {
            let mut answers: BTreeMap<String, SystemOneAnswer> = BTreeMap::new();
            let mut total_input_tokens = 0_usize;
            let mut used_decision_head = false;

            let flat_embeds: Vec<f32> = encoded_images
                .iter()
                .flat_map(|im| im.embeddings.iter().copied())
                .collect();

            for q in &questions {
                let use_dh =
                    decision_head.is_some() && q.options.len() > SYSTEM_ONE_LM_HEAD_MAX_OPTIONS;

                if !use_dh && q.options.len() > SYSTEM_ONE_LM_HEAD_MAX_OPTIONS {
                    return Err(Error::InvalidArgument(format!(
                        "question '{}' has {} options (> {SYSTEM_ONE_LM_HEAD_MAX_OPTIONS}) and no DecisionHead is packed in Region \"aux\"",
                        q.id,
                        q.options.len()
                    )));
                }

                let mut ids = self.encode_text("<|im_start|>user\n")?;
                for img in &encoded_images {
                    ids.push(VISION_START_ID);
                    ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, img.token_count));
                    ids.push(VISION_END_ID);
                }

                let option_token_ids = if use_dh {
                    used_decision_head = true;
                    let prompt_text = render_systemone_visible_v1(&state_text, q);
                    ids.extend(self.encode_text(&format!("{prompt_text}<|im_end|>\n"))?);
                    // Trailing soft J-slot position (embedding replaced with `head.decision_slot`).
                    ids.push(EOS_TOKEN_ID);
                    Vec::new()
                } else {
                    let (prompt_text, option_labels) = render_systemone_lm_head(&state_text, q)?;
                    ids.extend(self.encode_text(&format!(
                        "{prompt_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
                    ))?);
                    let mut tok_ids = Vec::with_capacity(option_labels.len());
                    for lbl in &option_labels {
                        let enc = self.encode_text(lbl)?;
                        let tok_id = *enc.first().ok_or_else(|| {
                            Error::Tokenizer(format!("empty tokenization for option label {lbl:?}"))
                        })?;
                        tok_ids.push(tok_id as usize);
                    }
                    tok_ids
                };
                total_input_tokens += ids.len();

                let (flat_pos, _) = compute_mrope_positions(&ids, &encoded_images);
                let pos3d: Vec<[u32; 4]> = flat_pos.as_chunks::<4>().0.to_vec();

                self.reset();
                let mut img_cursor = 0_usize;
                let mut start = 0_usize;
                let total_len = ids.len();
                while start < total_len {
                    let end = (start + self.profile.prefill_rows).min(total_len);
                    let chunk = &ids[start..end];
                    let is_last = end == total_len;
                    self.embed_tokens_into_hidden_async(chunk).await?;
                    unsafe {
                        let h_slice = &mut self.hidden.as_mut_slice::<f32>()[..chunk.len() * WIDTH];
                        if !encoded_images.is_empty() {
                            for (t, &id) in chunk.iter().enumerate() {
                                if id == IMAGE_TOKEN_ID && img_cursor + WIDTH <= flat_embeds.len() {
                                    h_slice[t * WIDTH..(t + 1) * WIDTH].copy_from_slice(
                                        &flat_embeds[img_cursor..img_cursor + WIDTH],
                                    );
                                    img_cursor += WIDTH;
                                }
                            }
                        }
                        if use_dh
                            && is_last
                            && let Some(head) = decision_head.as_ref()
                        {
                            let last_off = (chunk.len() - 1) * WIDTH;
                            h_slice[last_off..last_off + WIDTH]
                                .copy_from_slice(&head.decision_slot);
                        }
                        if !encoded_images.is_empty() {
                            let r_slice =
                                &mut self.rope_rows_buf.as_mut_slice::<[u32; 4]>()[..chunk.len()];
                            r_slice.copy_from_slice(&pos3d[start..end]);
                        }
                    }
                    let rope_buf = self.rope_rows_buf.clone();
                    let rope = if encoded_images.is_empty() {
                        Rope::Text(0)
                    } else {
                        Rope::Canvas(&rope_buf, 0)
                    };
                    let compute_logits_rows = usize::from(!use_dh && is_last);
                    self.forward_step_async(None, chunk.len(), rope, false, compute_logits_rows, 0)
                        .await?;
                    self.position += chunk.len();
                    start = end;
                }

                let probs = if use_dh {
                    let head = decision_head
                        .as_ref()
                        .ok_or_else(|| Error::InvalidArgument("missing DecisionHead".into()))?;
                    let last_chunk_len = (total_len - 1) % self.profile.prefill_rows + 1;
                    let last_row_off = (last_chunk_len - 1) * WIDTH * 4;
                    let payload = self.artifact.payload_buffer.clone();
                    let mut norm_batch = CommandBatch::new(&self.ctx)?;
                    self.ops.rms_norm_at(
                        &mut norm_batch,
                        &self.hidden,
                        last_row_off,
                        &payload,
                        self.final_norm,
                        &self.normed,
                        WIDTH as u32,
                        1,
                        EPSILON,
                    );
                    norm_batch.commit_and_await().await?;
                    let h_j = unsafe { &self.normed.as_slice::<f32>()[..WIDTH] };
                    head.probabilities(h_j, q.options.len())
                } else {
                    let logits_row = unsafe { &self.logits.as_slice::<f32>()[..VOCAB] };
                    let opt_logits: Vec<f32> = option_token_ids
                        .iter()
                        .map(|&tid| logits_row.get(tid).copied().unwrap_or(f32::NEG_INFINITY))
                        .collect();
                    softmax_logits(&opt_logits)
                };
                answers.insert(q.id.clone(), build_answer(q, &probs));
            }

            let mode = match (used_decision_head, has_s1_lora) {
                (true, true) => "decision_head_lora",
                (true, false) => "decision_head",
                (false, true) => "lm_head_lora",
                (false, false) => "lm_head",
            };
            Ok(SystemOneResponse {
                model: req.model.clone(),
                answers,
                usage: SystemOneUsage {
                    input_tokens: total_input_tokens,
                    output_tokens: 0,
                },
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                mode: mode.into(),
            })
        }
        .await;

        self.lora_active = false;
        self.loop_depth = saved_loop_depth;
        self.reset();
        result
    }

    /// Compute an L2-normalized Matryoshka (`64..=2048d`) multimodal embedding from text and/or
    /// images, using `EmbeddingHead` in `Region "aux"` when packed or the final-RMSNorm last-token
    /// representation natively.
    pub fn embed(&mut self, text: &str, images: &[Vec<u8>], dim: usize) -> crate::Result<Vec<f32>> {
        block_on_future(self.embed_async(text.to_owned(), images.to_vec(), dim))
    }

    /// Async twin of `embed`: image decode runs on the blocking pool and every GPU
    /// step is awaited instead of waited on.
    #[expect(unsafe_code)]
    pub async fn embed_async(
        &mut self,
        text: String,
        images: Vec<Vec<u8>>,
        dim: usize,
    ) -> crate::Result<Vec<f32>> {
        let prepared = Self::prepare_images_async(images).await?;
        let encoded_images = self.encode_images_inner(&prepared)?;
        self.vision = None;
        self.ensure_aux_region()?;
        let head = self.aux.as_ref().and_then(|a| a.embedding_head.clone());

        let saved_loop_depth = self.loop_depth;
        self.loop_depth = 1;
        self.lora_active = false;

        let result = async {
            let mut ids = self.encode_text("<|im_start|>user\n")?;
            for img in &encoded_images {
                ids.push(VISION_START_ID);
                ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, img.token_count));
                ids.push(VISION_END_ID);
            }
            ids.extend(self.encode_text(&format!("{text}<|im_end|>\n"))?);
            if head.is_some() {
                ids.push(EOS_TOKEN_ID);
            }

            let flat_embeds: Vec<f32> = encoded_images
                .iter()
                .flat_map(|im| im.embeddings.iter().copied())
                .collect();
            let (flat_pos, _) = compute_mrope_positions(&ids, &encoded_images);
            let pos3d: Vec<[u32; 4]> = flat_pos.as_chunks::<4>().0.to_vec();

            self.reset();
            let mut img_cursor = 0_usize;
            let mut start = 0_usize;
            let total_len = ids.len();
            while start < total_len {
                let end = (start + self.profile.prefill_rows).min(total_len);
                let chunk = &ids[start..end];
                let is_last = end == total_len;
                self.embed_tokens_into_hidden_async(chunk).await?;
                unsafe {
                    let h_slice = &mut self.hidden.as_mut_slice::<f32>()[..chunk.len() * WIDTH];
                    if !encoded_images.is_empty() {
                        for (t, &id) in chunk.iter().enumerate() {
                            if id == IMAGE_TOKEN_ID && img_cursor + WIDTH <= flat_embeds.len() {
                                h_slice[t * WIDTH..(t + 1) * WIDTH]
                                    .copy_from_slice(&flat_embeds[img_cursor..img_cursor + WIDTH]);
                                img_cursor += WIDTH;
                            }
                        }
                    }
                    if is_last && let Some(h) = head.as_ref() {
                        let last_off = (chunk.len() - 1) * WIDTH;
                        h_slice[last_off..last_off + WIDTH].copy_from_slice(&h.embedding_slot);
                    }
                    if !encoded_images.is_empty() {
                        let r_slice =
                            &mut self.rope_rows_buf.as_mut_slice::<[u32; 4]>()[..chunk.len()];
                        r_slice.copy_from_slice(&pos3d[start..end]);
                    }
                }
                let rope_buf = self.rope_rows_buf.clone();
                let rope = if encoded_images.is_empty() {
                    Rope::Text(0)
                } else {
                    Rope::Canvas(&rope_buf, 0)
                };
                self.forward_step_async(None, chunk.len(), rope, false, 0, 0)
                    .await?;
                self.position += chunk.len();
                start = end;
            }

            let last_chunk_len = (total_len - 1) % self.profile.prefill_rows + 1;
            let last_row_off = (last_chunk_len - 1) * WIDTH * 4;
            let payload = self.artifact.payload_buffer.clone();
            let mut norm_batch = CommandBatch::new(&self.ctx)?;
            self.ops.rms_norm_at(
                &mut norm_batch,
                &self.hidden,
                last_row_off,
                &payload,
                self.final_norm,
                &self.normed,
                WIDTH as u32,
                1,
                EPSILON,
            );
            norm_batch.commit_and_await().await?;
            let h_e = unsafe { &self.normed.as_slice::<f32>()[..WIDTH] };
            Ok(head.as_ref().map_or_else(
                || {
                    let d = dim.clamp(1, WIDTH);
                    let mut out = h_e[..d].to_vec();
                    let norm = out.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
                    for v in &mut out {
                        *v /= norm;
                    }
                    out
                },
                |h| h.project(h_e, dim),
            ))
        }
        .await;

        self.loop_depth = saved_loop_depth;
        self.reset();
        result
    }
}

/// A raw prompt to score: text the engine tokenizes, or token ids a client already produced.
pub enum ScorePrompt {
    Text(String),
    Ids(Vec<u32>),
}

/// A teacher-forced prompt: its tokens and their text, the per-position scores, and the text of
/// each position's top token.
pub struct ScoredPrompt {
    pub ids: Vec<u32>,
    pub pieces: Vec<String>,
    pub scores: Vec<TokenScore>,
    pub top_pieces: Vec<String>,
}

mod async_handle;

pub use async_handle::{AgentStreamEvent, AsyncEngineHandle, EngineStatus};
