# Performance Research — December 2026

Scope: deep-research pass over Metal 4 / Xcode 27.3 / MPP TensorOps / ANE / linear-attention
literature, mapped onto this repo (`Yowie-2B`, main @bf935b6). Read-only research document; no
code changed. Every repo claim below was verified by reading the cited file:line on this checkout.
Every external claim carries a citation.

**Machine/device note:** no benchmarks were run for this document (research-only assignment).
All "current" numbers are the repo's own measured baselines from `README.md` (Apple M2 16 GB and
iPhone SE 3 / A15 4 GB); they are attributed there, not re-measured here (SE figures updated from the 2026-12-16 xtool device run documented in README.md).

## Baseline (repo-measured, from README.md)

| Device | Prefill | Decode | Notes |
|---|---|---|---|
| Apple M2 16 GB | 1,079.7 tok/s | 112.5 tok/s plain / 100.4 Rust (MTP) | ANE on, ~1.30 GiB steady |
| iPhone SE 3 (A15, 4 GB) | 264.6 tok/s | 43.4 tok/s (620-token Rust prompt) | 1,289/1,342 MiB, ANE on |

Key decode facts verified in code:

- Every token step builds one `CommandBatch` (Metal 4 command buffer over a recycled frame),
  encodes 24 layers + sampling, then `commit_and_await()`
  (`crates/engine/src/model/forward.rs:10-38`; `crates/metal/src/batch.rs:193-270`).
- Small-token steps already split into segments every 6 layers so the GPU starts early segments
  while the CPU keeps encoding (`crates/engine/src/model/forward.rs:651-659,709`; also
  `decode.rs:726`, `forward.rs:802,842`). Serial batches barrier after every dispatch
  (`crates/metal/src/batch.rs:280-284`); concurrent batches exist and are used for
  >`MAX_VERIFY_TOKENS` prefill (`forward.rs:644-649`).
- The report already tracks `decode_encode_ms`, `decode_cpu_ms`, `decode_dispatches`
  (`crates/engine/src/model/decode.rs:213-215`) — per-step encode CPU time is already measured.
- Weights: `INT4_G64` group-64 affine 4-bit (2 codes/byte + `half2` scale/bias), `INT3_G64`
  2+1 bit-plane, `INT8_ROW`, with 512-block signed-Hadamard rotation
  (`crates/engine/src/quant.rs:1-6`). KV: Q8 hot → Q4 before spill, INT8 page centroids
  (`crates/engine/src/model/kv.rs:172-260,386-397`).
- Prefill GEMMs ≥256 rows dequantize to half scratch and run MPP `matmul2d`
  (`shaders/mpp.metal:80-82`; gate `MPP_MIN_TOKENS = 256`,
  `crates/metal/src/projection/kernels.rs:75-78`); below that, hand-written `simdgroup_float8x8`
  int4 matvec kernels (`shaders/projection_int4.metal:109-112,287-330`).
- GDN (18 of 24 layers) prefill uses the serial per-token scan `mc_gdn_rows_4`, 512 threadgroups,
  F32 state (`shaders/ops.metal:316-345`); README records a chunkwise WY variant was parity-tested
  and reverted at ~8× slower at real prefill sizes on Apple Silicon.
- ANE: fp16 MIL FFN (`ffn256`/`ffn512`) offloaded for 256–512-row blocks, `IOSurface` zero-copy +
  `MTLSharedEvent` handoff, auto-calibrated vs GPU (`crates/engine/src/ane_ffn/mod.rs:1-12`,
  `crates/engine/src/ane_ffn/ffn.rs:22-23,352-359`, `crates/metal/src/ane/handoff.rs:1-9`).
- All Metal buffers are `StorageModeShared` in unified memory, single residency set bound to the
  queue (`crates/metal/src/buffer.rs:43-99`, `crates/metal/src/context.rs:52-56,74-82`).
- NVMe KV overflow: `MTLIOCommandQueue` + `F_NOCACHE`, but the load path does a blocking
  `waitUntilCompleted()` (`crates/metal/src/nvme_kv.rs:479-505`); phone hot ring is 4,096 tokens
  (`crates/engine/src/model/mod.rs:222`), and the spill path "commits and synchronizes per chunk"
  (own comment, `crates/engine/src/model/mod.rs:219-221`).

---

## Candidates

### 1. Cooperative tensors / TensorOps for wide matmuls — **partially adopted already**

**What:** Metal 4 MPP `tensor_ops::matmul2d` with cooperative tensors (elements distributed across
a threadgroup's registers) instead of hand-written `simdgroup_matrix` code; WWDC26 session 330
covers the Metal Tensor API + TensorOps and states quantized tensors can be passed straight to
TensorOps with automatic hardware acceleration ([WWDC26 #330](https://developer.apple.com/videos/play/wwdc2026/330)).
Apple docs: [Running inline ML operations in a shader with Metal 4](https://developer.apple.com/documentation/metal/running-inline-ml-operations-in-a-shader-with-metal-4).

**Repo applicability:** already done for prefill ≥256 rows (`shaders/mpp.metal`,
`crates/metal/src/projection/kernels.rs:62-78`). What remains:
- The dequant-to-scratch step costs a full half-precision write+read of the weights per GEMM
  (`shaders/mpp.metal:16-31`, 48 MiB scratch on Mac / 24 MiB on iOS,
  `crates/metal/src/projection/kernels.rs:82-86`). Feeding native quantized tensors to
  `matmul2d` (Xcode 27 adds int4/int8/fp8/fp4/E8M0 multiplane tensors; the macOS 27.0 SDK ships
  them shader-side behind a 27.0 deployment gate —
  [TensorOps quantized operands guide](https://hbmartin.github.io/Foundation-Models-and-Core-AI-and-MLX-skills/part-11-metal-and-tensorops/references/01-tensorops-and-quantized-operands),
  [WWDC26 #330 @6:04](https://developer.apple.com/videos/play/wwdc2026/330?time=364)) would delete
  the scratch pass and the `mpp_int4_dequant`/`mpp_int3_dequant` kernels.
- Decode (1–8 rows) stays on hand-written matvec kernels
  (`shaders/projection_int4.metal:109-112`): correct choice — `matmul2d` tiles are 64×64 and
  measured 0.70–0.91× the int4 kernels at 256 rows on M4 Pro (repo's own note,
  `crates/metal/src/projection/kernels.rs:75-78`). **Not applicable to decode.**

**Expected gain / measurement:** removes one full weight-sized memory pass per prefill GEMM;
prefill-bound (M2 1,499 → est. 10–30% prefill, unmeasured — do not trust without a run).
Measure: `nano-ai bench` prefill tok/s on M2 + `./ios/test-device.sh` on SE, before/after, same
artifact. **Effort/risk:** high (new container layout for weights + converter changes) / medium
(parity risk vs AWQ+GPTQ semantics; `INT3_G64` 3.5 bpw has no native TensorOps equivalent and
would stay on the dequant path). **SDK/OS:** Xcode 27 SDK compiles it now; runtime formats need
the 27.0 deployment gate — **not usable on iOS 26 SE today; needs iOS 27**. On A15 there is no
GPU Neural Accelerator (M5-only, [Apple ML Research: LLMs with MLX and M5 Neural Accelerators](https://machinelearning.apple.com/research/exploring-llms-mlx-m5),
[MPP Programming Guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)), so even with iOS 27 the HW path falls back to SIMD-group emulation on A15 — gain there unproven.

### 2. Native 4/8-bit quantized tensor formats vs current INT4_G64/INT3_G64 scheme

**What:** Xcode 27 / macOS 27 SDK add host-side multiplane quantized tensors and int2/FP4/FP8/E8M0
dtypes for TensorOps ([TensorOps quantized operands](https://hbmartin.github.io/Foundation-Models-and-Core-AI-and-MLX-skills/part-11-metal-and-tensorops/references/01-tensorops-and-quantized-operands);
[WWDC26 #330](https://developer.apple.com/videos/play/wwdc2026/330)).

**Repo applicability:** current scheme is group-64 affine 4-bit with fp16 (scale, bias) pairs plus
FWHT-512 rotation (`crates/engine/src/quant.rs:1-6`) — already close to what TensorOps wants
(per-group scale + zero-point/bias). The migration is a weight-container rewrite, not a quantizer
rewrite: `zstd_col_delta` region format (`crates/engine/src/artifact/`) + converter
(`crates/engine/src/convert/`) would emit TensorOps-layout tensors.

**Expected gain / measurement:** same as #1 (dequant-scratch elimination); quality must be
re-verified with `scripts/bench.py` suites since re-packing changes nothing numerically if done
exactly (pure relayout) — that is the safe first step: **relayout-only, identical codes/scales**,
measured by GSM8K/MATH500 parity + prefill tok/s. **Effort/risk:** high / medium-high.
**SDK/OS:** compile now (Xcode 27.3), runtime gated to OS 27 → **needs newer OS than iOS 26 SE;
speculative on A15 hardware acceleration**.

### 3. Decode-loop graph capture / command-buffer reuse

**What:** capturing the per-token command graph once and re-issuing it (Metal indirect command
buffers: [Indirect command encoding](https://developer.apple.com/documentation/metal/indirect-command-encoding),
[Encoding indirect command buffers on the CPU](https://developer.apple.com/documentation/metal/encoding-indirect-command-buffers-on-the-cpu)),
or committing in chunks so encode and execute overlap (llama.cpp merged exactly this: commit the
Metal graph in 256-node chunks, +17% decode on M5 Ultra —
[llama.cpp PR #32947](https://github.com/ggml-org/llama.cpp/pull/32947)).

**Repo applicability:** mostly already covered — the repo recycles command-buffer frames
(`crates/metal/src/batch.rs:217-238`) and splits small-token steps every 6 layers
(`crates/engine/src/model/forward.rs:651-659`). What is *not* covered: the decode step's shape is
dynamic (MTP draft count, sampling mode, LT2 loop depth, DRY penalties all change encoding per
token — `crates/engine/src/model/decode.rs:333-560`), so a single captured graph is not viable
without freezing the control flow. Independent-capture-of-verify-block exists via fused verify
(`decode.rs:723-756`).

**Expected gain / measurement:** unknown until measured; the repo already records
`decode_encode_ms`/`decode_cpu_ms` (`decode.rs:213-215`) — first step is to read those numbers on
SE (a profiling task, not a code change). If encode CPU is <10% of the 22.5 ms/token budget
(43.4 tok/s), this whole area is **not applicable** because the bottleneck is GPU bandwidth, not
encoding. Third-party decode profiles on Apple Silicon find large non-kernel overheads
([frederic.ai decode profile](https://frederic.ai/posts/where-the-other-half-goes)), so measure
before dismissing. **Effort/risk:** medium (chunked commit) / low; full graph capture high / high.
**SDK/OS:** ICB is long-standing Metal; usable now on SE.

### 4. Async / parallel encode

**What:** overlapping CPU encoding of the next step with GPU execution of the current one;
Metal 4 command encoders are designed for efficient CPU-side encoding
([Understanding the Metal 4 core API](https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api);
[WWDC25 #205 Discover Metal 4](https://developer.apple.com/videos/play/wwdc2025/205)).

**Repo applicability:** already substantially present: `commit_and_await` returns a future so CPU
work overlaps GPU (`crates/metal/src/batch.rs:392-397`); 6-layer segment splits
(`forward.rs:651-659,709`); concurrent batches with `independent` groups for prefill
(`batch.rs:280-308`). Remaining gap: the MTP draft readback (`read_mtp_round`,
`crates/engine/src/model/mtp.rs:519`) forces a host round-trip between draft and verify, serializing the pipeline.
That is intrinsic to rejection sampling, not an encoding defect.

**Expected gain / measurement:** small; only worth it if `decode_encode_ms` profiling (see #3)
shows encode-bound steps. **Effort/risk:** low / low. **SDK/OS:** usable now everywhere.

### 5. Unified-memory zero-copy

**What:** avoiding host↔device copies by keeping everything in one shared allocation.

**Repo applicability:** already done — every buffer is `StorageModeShared`
(`crates/metal/src/buffer.rs:43-99`), one residency set on the queue
(`crates/metal/src/context.rs:52-82`), ANE weights are `IOSurface` zero-copy
(`crates/metal/src/ane/surface.rs:1-13`), NVMe DMA loads straight into Metal buffers
(`crates/metal/src/nvme_kv.rs:479-505`). **Not applicable — nothing left to win here** except the
blocking `waitUntilCompleted()` on the NVMe load path (`nvme_kv.rs:504`), which could become an
event wait so decode can overlap page fetches with the current step's compute (only matters in
spilled long-context on SE; the repo's own comment at `model/mod.rs:219-221` admits the spill path
synchronizes per chunk). **Effort/risk:** low / medium (ordering bugs are nasty). **SDK/OS:** now.

### 6. GDN chunked-scan prefill (DeltaNet literature)

**What:** chunked DeltaNet/GDN prefill moves per-chunk work into a fully-parallel prep kernel
(WY representation, UT transform), leaving a short state-only scan
([flash-linear-attention delta_rule](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/delta_rule/README.md);
[GDN two-pass prep/scan writeup](https://github.com/lxe/inference-optimization/blob/main/techniques/linear-attention-ssm/gdn-two-pass-prep-scan-prefill.md);
[H100 GDN kernels](https://kingsleykim.dev/blog/gated-deltanet);
a Metal-side chunked GDN attempt with staged tiles:
[kapitsa M5 Max probe](https://github.com/nace-ai/kapitsa/blob/main/bench/results/2026-11-05-m5-max-gdn-chunk-probe-2/README.md)).

**Repo applicability:** the repo already tried and reverted this — README: "a chunkwise WY variant
was parity-verified then reverted for being ~8× slower at real prefill sizes on Apple Silicon".
Current kernel: `mc_gdn_rows_4`, serial over tokens, 512 threadgroups × 32 threads, F32 state
(`shaders/ops.metal:316-345`). The literature's wins are H100/CUDA-shaped (large chunks, tensor
cores); the one Metal datapoint found (kapitsa, M5 Max) also reports the scan dominating over the
prep at staged tiles. **Verdict: keep the serial kernel; do not re-litigate without a new Metal
datapoint.** The only untried angle: the state is F32 end-to-end by design
(`shaders/ops.metal:317-319` comment) — an fp16/BF16 state would halve state traffic (16×128×128×4
B ≈ 1 MiB/layer read+write per step) but risks the parity guarantee the comment explicitly wants.
**Effort/risk:** high / high (accuracy). **SDK/OS:** now, but not recommended.

### 7. ANE expansion beyond the 256–512-row FFN window

**What:** AppleNeuralEngine private framework (`_ANEClient`, MIL text programs, `IOSurface`
weights, `MTLSharedEvent` ordering) — the repo already uses it for `ffn256`/`ffn512` SwiGLU FFN
(`crates/engine/src/ane_ffn/mod.rs:1-12`). External guides confirm the class structure and
roofline behavior ([ane-guide](https://ane-guide.readthedocs.io/en/latest),
[Inside the M4 ANE](https://maderix.github.io/articles/inside-the-m4-ane-part-1),
[Apple: Deploying Transformers on the ANE](https://machinelearning.apple.com/research/neural-engine-transformers)).

**Repo applicability:** the offload window is `ANE_MIN_ROWS=256..ANE_MAX_ROWS=512`
(`crates/engine/src/ane_ffn/ffn.rs:22-23`, gated at `forward.rs:637`), and on SE
`prefill_rows = 512` (`model/mod.rs:254`). Decode (1–8 rows) can never use the ANE — the
handoff/event overhead dwarfs a matvec. Candidates that *could* extend ANE use: (a) attention
Q/K/V/O projections at the 512-row prefill boundary (same shape class as FFN), (b) the ViT/vision
tower (already has `VisionAneOffload`, `crates/engine/src/ane_ffn/vision.rs`). A15 ANE is 16-core
~15.8 TOPS fp16-class ([AI Wiki ANE table](https://aiwiki.ai/wiki/apple_neural_engine)) — real
compute, but the repo's auto-calibration (`ane_ffn/mod.rs:8-10`) already gates on measured speed,
so any expansion must pass the same `rel_err ≤ 0.01` + speed check.

**Expected gain / measurement:** prefill-only; measure `nano-ai bench` prefill + ANE status JSON
(`ffn.rs:348-359` reports per-layer gpu/ane ms). **Effort/risk:** medium / medium (private API
risk — Apple can break it any OS; the repo already treats it as best-effort with GPU fallback).
**SDK/OS:** works on SE today (it is enabled there per README).

### 8. NVMe spill path: stop synchronizing per chunk (SE long-context)

**Repo applicability:** `nvme_kv.rs:479-505` batches all missed-page DMA loads into one
`MTLIOCommandBuffer` but then blocks on `waitUntilCompleted()`; the Q8→Q4 re-quantize and spill
commits use `commit_and_wait()` (`crates/engine/src/model/kv.rs:166,307`). On SE the hot ring is
only 4,096 tokens (`model/mod.rs:222`), so any >4K-token conversation hits this path every page.

**Expected gain:** latency only in spilled contexts (not the 43.4 tok/s steady number); makes
long-context SE responses stream instead of stalling per 64-token page. **Measurement:** time to
first token + tok/s at 8K–32K context on SE via `./ios/test-device.sh`. **Effort/risk:** low-medium
/ medium. **SDK/OS:** `MTLIOCommandQueue` is concurrent-type capable already
(`nvme_kv.rs:165-167`); usable now.

### 9. Tooling: Xcode 27 Metal diagnostics (no code change)

Xcode 27 ships Shader Validation and Metal performance workflows
([Shader Validation](https://developer.apple.com/documentation/xcode/validating-your-apps-metal-shader-usage),
[Metal Performance HUD](https://developer.apple.com/documentation/xcode/gaining-performance-insights-with-metal-performance-hud),
[Xcode 27 Release Notes](https://developer.apple.com/documentation/xcode-release-notes/xcode-27-release-notes)).
Useful for the measurement steps above (per-dispatch GPU time on SE) before committing to any
kernel work. Zero risk.

### Speculative / rejected

- **GPU Neural Accelerators (M5+):** matrix units in M5 GPU cores exposed to MLX/Metal
  ([Apple ML Research](https://machinelearning.apple.com/research/exploring-llms-mlx-m5));
  **not applicable to A15 or M2** — hardware does not exist there. Future-Mac-only.
- **FP4/E8M0 weights:** same 27.0 gate as #2; speculative until a benchmark shows TensorOps fp4
  beats int4 on Apple GPUs at these shapes.
- **Full decode graph capture:** see #3 — dynamic control flow (MTP/DRY/LT2/sampling) makes a
  single static capture infeasible without freezing behavior; chunked commit is the realistic
  subset and is already largely implemented.
- **Bigger MTP batch (`int4_mv_4` exists, `shaders/projection_int4.metal:112`):** a quality/throughput
  knob, not a perf research item; acceptance rate (59/71 on SE, README) caps the win.

---

## Ranked backlog

| # | Change | Target files | Expected gain | Effort | Risk | Measurement |
|---|--------|--------------|---------------|--------|------|-------------|
| 1 | Profile decode encode-vs-GPU split on SE (read existing `decode_encode_ms`/`decode_cpu_ms`/`decode_dispatches`) | `crates/engine/src/model/decode.rs:213-215`, `ios/test-device.sh` | decides items 2–4; 0 direct | XS | none | SE bench run, report fields |
| 2 | Async NVMe page loads (drop `waitUntilCompleted`, use event/completion handler) | `crates/metal/src/nvme_kv.rs:479-505`, `crates/engine/src/model/kv.rs:166,307` | long-context SE: removes per-page stalls | S | M | tok/s + TTFT at 8K–32K ctx on SE |
| 3 | TensorOps native quantized weights (relayout-only first: same codes/scales, no dequant scratch) | `shaders/mpp.metal`, `crates/metal/src/projection/kernels.rs:62-86`, `crates/engine/src/artifact/`, `crates/engine/src/convert/` | prefill +10–30% est. (unmeasured); iOS 27+ only, A15 HW accel unproven | L | M-H | `nano-ai bench` prefill, M2 + SE(iOS 27) |
| 4 | ANE projection offload at 512-row prefill boundary (extend ffn window to QKV/O) | `crates/engine/src/ane_ffn/`, `crates/engine/src/model/forward.rs:637` | prefill-only, small-medium; auto-gated by speed check | M | M (private API) | ANE status JSON `ffn_layer_ms`, bench prefill |
| 5 | Chunked command-buffer commit tuning (extend llama.cpp-style splitting to MTP rounds) | `crates/metal/src/batch.rs:365-372`, `crates/engine/src/model/decode.rs:723-756` | unknown until #1 says encode-bound; llama.cpp saw +17% on M5 Ultra | S-M | L | decode tok/s before/after |
| 6 | GDN fp16 state (halve state traffic) | `shaders/ops.metal:316-345` | prefill GDN-bound share only | M | H (parity) | GSM8K/MATH parity + prefill tok/s |
| 7 | Xcode 27 Shader Validation / Perf HUD pass over hot kernels | none (tooling) | 0 direct; enables 2–6 | XS | none | GPU timeline capture on SE |

**Skipped / not checked:** no benchmarks were run this session (research-only ticket; all numbers
are repo-measured baselines or cited external results). TensorOps-on-A15 and native-4bit-on-Apple-6/7
hardware acceleration are unverified claims from third-party guides — treat as hypotheses requiring
the measurement column before any investment. Risk if skipped: items 3/4 could underdeliver on
A15-class hardware; item 1 exists precisely to prevent that.
