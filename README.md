# yowie (`Yowie-2B`)
![Yowie](assets/logo.svg#gh-light-mode-only)
![Yowie](assets/logo-light.svg#gh-dark-mode-only)

Native Rust and Metal 4 inference engine for **`Yowie-2B`** — a dual-licensed (MIT OR Apache-2.0) single-file multimodal model (24-layer hybrid language backbone + native 1-layer MTP speculative drafter + lazy 24-layer Vision Tower + single-pass System One + multimodal embeddings + embedded 248K tokenizer) running natively on Apple Silicon Macs and iPhones/iPads.

Targets macOS / iOS 27.3+ (Xcode 27.3+ SDKs), Metal 4 (`MSL 4.1`), Swift 6, and Apple7-family GPUs or newer (A14 / M1 and later; verified on Apple M2 16 GB and physical iPhone SE 3rd gen A15 4 GB).

![Yowie promo artwork](assets/yowie-promo.jpg)

*Promo artwork, kept for inspiration — illustrative only; the engine is pure Rust.*
## Architecture & Optimizations

1. **Unified Single-File Zstd-22 Container (`PRGRN\0\0\x02`, `1,108.43 MiB`)**
   - One file (`models/yowie-2b/yowie-2b.bin`) bundles independently Zstd-22 (`zstd_col_delta` ZigZag bit-planes + 8 MiB parallel frames) lazy-loadable regions plus the compact `MCTOK` 248,320-token BPE tokenizer (`6.5 MiB`):
     - **Region `"lm"` (`1,045.6 MiB` raw):** 24-layer hybrid backbone (18 Gated DeltaNet recurrent layers + 6 full GQA attention layers) quantized with layer-by-layer **AWQ + Cholesky GPTQ `INT4_G64`** + 2-iteration WLS `INT4_G64` tied `embed_tokens` / `lm_head`, bundled with the **native 1-layer Multi-Token Prediction (MTP) drafter**.
     - **Region `"vision"` (`155.1 MiB` raw, automatic lazy load + immediate eviction):** 24-layer ViT + 2×2 spatial merger + MGVB (`≤ 512` visual tokens), quantized to `INT3_G64` (`2+1` bit-plane 3-bit) with **0 MiB RAM** resident during text inference (`vision_loaded: false`).
     - **Optional Region `"aux"` (lazy-loaded when bundled):** Swappable BF16 System One `LoRA` adapter and auxiliary heads when needed; by default System One uses zero-overhead single-pass native `lm_head` logit readout (`0` output tokens, order-invariant across options).

2. **Zero-Knob Defaults: Maximum Thinking & 1,048,576-Token (1M) Context**
  - **Always-On Maximum Thinking (no token budget):** Native reasoning blocks run uninterrupted until EOS on all devices, paired with DRY-C verbatim-loop detection and boundary-aligned think-block closing when thinking spirals. Generation always runs to the full 1M context ceiling; CLI and HTTP server are both uncapped by default (max-context mode), honoring only an explicit client `max_tokens` when sent (`finish_reason="length"` then, or at context-full).
   - **Full 1M Context via NVMe QSA Overflow:** Canvas 3D M-RoPE + Dynamic YaRN scaling + Hadamard-256 rotated Q4/Q8/F16 hot KV cache in unified RAM (`512K` hot on Mac, `4K` hot on 4 GB iPhone) spilling older 64-token pages to NVMe via `MTLIOCommandQueue` + `F_NOCACHE` with RAM-resident INT8 page centroids for top-K sparse DMA retrieval up to **`1,048,576` tokens**.
   - **Native MTP Speculative Decoding:** Lossless Leviathan rejection sampling verifying 2 chained MTP drafts (`T = 3` fused `int4_mv_3`, `int4_mv3_3`, `int4_mv_gdn_3`, `int4_mv_swiglu_3` kernels, with `int4_mv_4` ready for 4-row batches and fused K/V-only MTP prefill), seamlessly falling back to adaptive N-gram speculation during spilled long contexts.

3. **All Apple Silicon Compute Units**
  - **Metal 4 GPU + MPP:** Bandwidth-bound 1–4 row `INT4_G64` / `INT3_G64` SIMD matvecs (`int4_mv*`, `int3_mv*`), `simdgroup_float8x8` wide tiles, GQA split-K flash attention (`mc_attn_decode` / `mc_attn_flash`), and Metal Performance Primitives `matmul2d` (`shaders/mpp.metal`) for wide prefill GEMMs. GDN prefill uses the serial scan kernel (`mc_gdn_rows_4`, 512 threadgroups) parallelized across heads/rows; a chunkwise WY variant was tried and reverted for being ~8× slower at real prefill sizes on Apple Silicon (serial-scan chunked-prefill parity is regression-tested: `gdn_recurrence_chunked_prefill_matches_whole_run`).
   - **Apple Neural Engine (`AppleNeuralEngine.framework`):** Background-compiled fp16 MIL FFN offload (`ffn256`, `ffn512`, `2048 → 6144 → 2048` SwiGLU) using zero-copy `IOSurface` + `MTLSharedEvent` handoffs, auto-calibrated for both accuracy (`rel_err ≤ 0.01`) and speed against the GPU.
   - **CPU NEON & NVMe DMA:** Parallel Zstd-22 frame decoding + NEON `VLD4`/`VST4` byte-plane unshuffle, single-allocation vocabulary un-transpose, and asynchronous `MTLIOCommandQueue` page transfers.

## Verified Performance & Benchmarks

### Hardware Throughput & Footprint (`models/yowie-2b/yowie-2b.bin`, `1,108.43 MiB`)

Measured 2026-12-16 on an idle Apple M2 16 GB (`./target/release/yowie bench`; repeat decode runs vary ~±15%):

| Device | Prefill | Decode (Native MTP) | Memory (Steady / Peak) | Vision RAM (Text) | ANE |
| --- | --- | --- | --- | --- | --- |
| **Apple M2 (16 GB)** | `1,079.7 tok/s` | `112.5 tok/s` plain / `100.4 tok/s` Rust | ~1.30 GiB | `0 MiB` (`vision_loaded: false`) | Enabled |
| **iPhone SE 3 (A15, 4 GB)** | `264.6 tok/s`¹ | **`43.4 tok/s`**¹ (620-token Rust prompt) | `1,289 MiB` / **`1,342 MiB`** | `0 MiB` (`vision_loaded: false`) | Enabled |

¹ iPhone figures measured 2026-12-16 on the SE 3 via `./ios/test-device.sh` (xtool build/sign/install; model copy + console capture via devicectl — xtool has no file-copy). Warm run; a cold first run measured 110.9 tok/s prefill. M2 memory figure carried from the last verified run. Optimization research/backlog: `docs/PERFORMANCE_RESEARCH_2026-12.md`; eval detail: `EVAL_REPORT.md`.

### Quality Benchmarks (`scripts/bench.py`, Zstd-22 AWQ+GPTQ `1,108.43 MiB`)

> Sampling-era results (ran before the 2026-12-16 greedy-determinism fix in `scripts/bench.py`); treat as historical — see `EVAL_REPORT.md` for current measured status.

| Benchmark | `Yowie-2B` (`1,108.43 MiB`) |
| --- | --- |
| **MultiPL-E Rust (`rustc` pass@1 / verified@2)** | **9/15 (60.0%, bigger-n)** |
| **MultiPL-E TypeScript (Node pass@1)** | **13/15 (86.7%, bigger-n)** |
| **SWE-bench Verified Fault Localization** | **18/18 (100.0%, bigger-n)** |
| **GSM8K** | **30/35 (85.7%, bigger-n)** |
| **MATH-500** | **16/35 (45.7%, bigger-n)** |
| **GPQA-Diamond** | **7/20 (35.0%, bigger-n)** |
| **MMLU-Pro (10-way)** | **7/20 (35.0%, bigger-n)** |
| **Financial Multimodal System One** (invoice / receipt / bank transfer / utility bill) | **4/4 (100.0%, 99.5–99.99% confidence, order-invariant)** |

## Workspace Layout

```text
crates/
  metal/     Metal 4 context, residency set, command batches, compiled shaders, NVMe QSA KV, LoRA, ANE client
  engine/    PRGRN single-file converter & parallel Zstd-22 reader, INT4/INT3 quantizer, 24L hybrid + MTP engine,
             lazy Vision + MGVB encoder, single-pass System One, embeddings, adaptive N-gram drafter, MCTOK tokenizer
  cli/       Async Tokio CLI (`chat`, `systemone`, `embed`, `convert`, `bench`) & OpenAI HTTP server (`serve`)
  ios/       Static library (`aarch64-apple-ios`) bridging `YowieEngine` into Swift 6
shaders/     Metal 4 shaders (`ops.metal`, `projection.metal`, `sampling.metal`, `vision.metal`, `mpp.metal`, `ane.metal`, `lora.metal`)
scripts/     Benchmark suite (`bench.py` + `eval_mac.sh`), offline AWQ+GPTQ quantizer (`quantize.py`), Rust stdlib extractor (`extract_rust_nightly.py`)
ios/         SwiftPM app (`Package.swift`, `xtool.yml`) & headless benchmark app (`./ios/test-device.sh` via xtool)
models/      Unified single-file Zstd-22 artifact (`models/yowie-2b/yowie-2b.bin`)
```

## Building & Running

# Nightly toolchain required (pinned in rust-toolchain.toml); --offline needs a pre-populated registry cache
# Run workspace tests and strict clippy checks
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings

# Build release CLI/server
cargo build --release -p yowie --offline

# Pack unified single-file Zstd-22 artifact (with optional AWQ+GPTQ safetensors & System One LoRA)
./target/release/yowie convert \
  --src /path/to/checkpoint \
  --prequant /path/to/awq_gptq.safetensors \
  --out models/yowie-2b/yowie-2b.bin

# Chat (text or image; maximum thinking & 1M context enabled automatically; vision auto-evicts after image turn)
./target/release/yowie chat "Write a Rust binary search."
./target/release/yowie chat --image invoice.png "Extract the gross total."

# System One structured classification / scoring (text or multimodal, single-pass 0 output tokens)
./target/release/yowie systemone --image invoice.png @request.json

# Multimodal embeddings (L2-normalized)
./target/release/yowie embed "Async Rust Metal 4 runtime"

# Local OpenAI-compatible HTTP server (GET /v1/models, /v1/chat/completions, /v1/systemone, /v1/embeddings, /health)
./target/release/yowie serve --port 8080

# Built-in hardware benchmark
./target/release/yowie bench

# Full quality benchmark suite
uv run --with datasets python3 scripts/bench.py --model models/yowie-2b/yowie-2b.bin

# Build, deploy, and benchmark on an attached iPhone via xtool
./ios/test-device.sh
```

## License

Dual-licensed under Apache-2.0 or MIT (`LICENSE-APACHE`, `LICENSE-MIT`). `Yowie-2B` uses Apache-2.0 weights.
