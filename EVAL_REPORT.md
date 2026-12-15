# Yowie-2B eval report

## Yowie-2B local (Apple M2 16 GB, artifact 1108 MiB, ANE + MTP on)

Sources: bigger-n run `bench_out/bench_*.json` (scripts/bench.py, per-suite timeouts); prior small-n `yowie_bench_local.json`.

| Suite | Score (bigger-n run) | Prior small-n |
|---|---|---|
| MultiPL-E Rust pass@1 | 9/15 (0.60) | 8/10 (0.80) |
| MultiPL-E TypeScript pass@1 | 13/15 (0.87), 1 request error | 10/10 (1.00) |
| SWE-bench-Verified (local subset) | 18/18 (1.00) | 12/12 (1.00) |
| GSM8K acc | 30/35 (0.86) | 8/10 (0.80) |
| MATH500 acc | 16/35 (0.46), 0 request errors (fixed binary) | 7/10 (0.70) |
| GPQA Diamond acc | 7/20 (0.35) | 3/10 (0.30) |
| MMLU-Pro acc | 7/20 (0.35) | 4/10 (0.40) |
| Rust nightly std (feature gates) | — | 4/10 (0.40) |
| System One financial vision | — | 4/4 (1.00) |

Suite avg_tok_s (bigger-n): Rust 47.18, TS 42.65, SWE 40.11, GSM8K 43.73, MATH500 70.07, GPQA 66.64, MMLU-Pro 62.73. Hang root cause (fixed, commit `3b08af7`): decode had **no token cap** (`max_new_tokens = 1M − position`, server ignored client `max_tokens`), so non-EOS prompts generated until context-full and hit the bench client's 300 s timeout (`request_errors`). Fix: engine cap `min(context−position, sampler.max_new_tokens())` (`model.rs`, `sampler.rs`); server honors client `max_tokens`/`max_completion_tokens`, default 8192, `finish_reason="length"` at cap (`server.rs`). Verified: MATH500/GPQA/MMLU rerun on fixed binary — all requests complete, 0 request errors (14/35 MATH prompts end `length` at 8,192 tok); cargo test + clippy clean.
## Published frontier (Dec 2026 leaders, full-size benchmarks — not comparable n)

| Benchmark | Leader | Score | Source |
|---|---|---|---|
| SWE-bench Verified | Claude Opus 4.5 | 79.2% | llmbenchmark.ai (Dec 9, 2026) |
| GPQA Diamond | GPT-6.2 Astra | 96.8% | noometry.com (Dec 5, 2026) |
| MATH-500 | LongCat-Flash-Thinking | 99.2% | llm-stats.com |
| MMLU-Pro | Claude Fable 5.1 | 92.4% | llmbenchmark.ai (Dec 2026) |

## Comparison: Qwen4-35B-A3B on Kaggle GPU (GGUF, both T4s) — complete

Target: Qwen4-35B-A3B (`UD-IQ4_XS` GGUF via llama.cpp `llama-server`, `-ngl 999`), same suites/scorers as local Yowie-2B. Suite sizes: Rust/TS 10, SWE 12, GSM8K/MATH500/GPQA/MMLU-Pro 20 — smaller smoke sizes than Yowie's bigger-n run, so compare rates, not counts.

| Suite | Qwen4-35B-A3B (T4×2) | Yowie-2B (M2, bigger-n) |
|---|---|---|
| MultiPL-E Rust pass@1 | 10/10 (1.00) | 9/15 (0.60) |
| MultiPL-E TypeScript pass@1 | 10/10 (1.00) | 13/15 (0.87) |
| SWE-bench-Verified (local subset) | 11/12 (0.92) | 18/18 (1.00) |
| GSM8K acc | 17/20 (0.85) | 30/35 (0.86) |
| MATH500 acc | 16/20 (0.80) | 16/35 (0.46) |
| GPQA Diamond acc | 11/20 (0.55) | 7/20 (0.35) |
| MMLU-Pro acc | 14/20 (0.70) | 7/20 (0.35) |

Speed: Qwen4 mean_tok_s per suite 18.9 (SWE) – 43.8 (GPQA), typically ~41–43 on T4×2. Yowie bigger-n avg_tok_s: MATH500 70.07, GPQA 66.64, MMLU-Pro 62.73, Rust 47.18, TS 42.65, SWE 40.11, GSM8K 43.73 on M2 — faster per-token on most suites despite 17× fewer params, but scores lower on math/reasoning (MATH500 0.46 vs 0.80, GPQA 0.35 vs 0.55, MMLU-Pro 0.35 vs 0.70). Coding is close (Rust is the gap: 0.60 vs 1.00 at smoke n=10).

Evidence chain:
- HF+bnb track (kernel `yowie-2b-bleeding-edge-eval`): v28–v33 all failed at load. Root cause proven locally + from transformers source: Qwen4 fused MoE experts are 3D `nn.Parameter`s (`gate_up_proj`/`down_proj`); neither manual `_replace_linears_4bit` nor the native bnb quantizer (which only quantizes `Linear4bit` modules) touches them, so experts stay bf16 (~64 GB) — cannot fit 2×T4 (29 GB). GPU0 OOM at ~13 GiB used was placement-correct but weight-format-wrong (accelerate packing itself verified correct on a tiny repro).
- GGUF track (kernel `debanjanbasuaus/yowie-2b-gguf-gpu-eval-qwen4-35b-a3b`): v1/v2 (pip llama-cpp-python CUDA build) failed silently — pip swallowed the cmake log. v3 (direct llama.cpp build → `llama-server` HTTP): configure failed, `CUDA::cuda_driver` target not found. v4: probe found real driver lib at `/usr/local/nvidia/lib64/libcuda.so.1` but candidate list missed it — never linked. v5: symlink that lib into stub dir + toolkit `lib64` dirs (stubs dirs read-only); `llamacpp_configure_rc=0`, `llamacpp_build_rc=0`, `llama_server_bin_exists=true`, all 7 suites scored.

## Changes applied this session

- Async-everywhere: blocking surfaces removed from async paths (System One, embed, warm, score, server decode); tests/clippy/bench parity verified.
- Cross-request divergence fix: KV-grow no longer drops just-verified MTP slots (`crates/engine/src/model.rs`).
- Limits removal: CLI max-context/thinking caps and their controls removed (support max context + thinking always); HTTP server retains an 8192-token default cap honoring client `max_tokens`.
- Audit-fix wave from ponytail audit (server origin/host checks, connection/job bounds, image decode size limits, tensor-shape validation at load, non-finite logit handling in sampler, System One question cap, streaming stop-string scan) — committed in checkpoint history.
