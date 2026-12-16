# Yowie-2B eval report

## Local Mac hardware bench — measured 2026-12-16
Machine: Apple M2 16 GB (macOS), artifact `models/yowie-2b/yowie-2b.bin` (1,108.43 MiB), ANE + MTP on.
Command: `./target/release/nano-ai bench` (built from `bf935b6`; full run ~4 s).

| Metric | Measured this run | README claim (unmeasured this session) |
|---|---|---|
| Prefill | 1,017.1 tok/s (34.4 ms / 96 pieces) | 1,499 tok/s |
| Decode (plain) | 97.9 tok/s (98 tokens) | 104.2 tok/s |
| Decode (Rust prompt) | 58.0 tok/s (97 tokens) | 109.6 tok/s |
| MTP acceptance | 60/74 drafted plain; 55/82 Rust | — |

Note: the CLI bench is a fixed 96-piece micro-workload; the HTTP server path reports higher decode (113.6–115.3 tok/s, measured with `curl` on `serve`, port 18081, max_tokens=64) and prefill varies 135–2,113 tok/s with cache warmth. README's 1,499/104.2/109.6 figures do not reproduce with the current binary on this machine — treat them as stale until re-measured and attributed to a specific command.

## Eval-script determinism fix — measured 2026-12-16
`scripts/bench.py` previously sent no `temperature`, so the server used its `SamplingParams::default()` (**temperature 0.6 sampling**, `crates/engine/src/sampler.rs:20`) — all published local quality scores were non-reproducible draws, and not comparable to the Kaggle tracks which score greedy (`kaggle_eval/eval.py:515` `do_sample=False`; `kaggle_gguf/eval_gguf.py:493` `temperature: 0.0`). Fix: `scripts/bench.py:85-92` now sends `"temperature": 0.0`. Verified deterministic: identical greedy completions across 2 runs (`scripts/eval_mac.sh` determinism check, PASS).

Consequence: **every local quality number below is from the pre-fix (sampling, temperature 0.6) era and is labeled stale/unmeasured.** Greedy re-runs will shift scores.

## Local Mac quality bench — partial re-run 2026-12-16 (greedy, fixed script)
Command: `uv run --with datasets python3 scripts/bench.py --gsm8k 2 --rust 1 --no-s1-vision` (smoke sizes; TS/SWE/MATH ran at script defaults 10/12/10). Stopped before full completion; partial results (greedy):

- MultiPL-E Rust: 1/1 PASS (tok 557, 107.3 tok/s)
- MultiPL-E TypeScript: 7/10 (70.0%), tok/s 102–110
- SWE-bench Verified loc (12): 12/12 (100.0%)
- GSM8K (2): 2/2
- MATH-500 first 5: 3/5 (two prompts hit the 8,192-token `length` cap — decode-decay watch item)
- avg tok/s observed: ~102–115 decode across suites (much higher than the stale 40–70 band below, consistent with greedy + shorter completions)

## Prior local quality numbers — STALE (temperature-0.6 era, not re-verified)
From `bench_out/bench_{math,gpqa,mmlu}.json` and `yowie_bench_local.json` (bigger-n + small-n runs, ~Dec 7 build). Kept for reference only; do not compare to Kaggle numbers without a greedy re-run:

- Rust 9/15 (0.60) bigger-n · 8/10 small-n · TS 13/15 · SWE 18/18 · GSM8K 30/35 · MATH500 16/35 (0.46) · GPQA 7/20 (0.35) · MMLU-Pro 7/20 (0.35); avg_tok_s 40–70.

## Kaggle T4×2 — Qwen4-35B-A3B GGUF (llama-server) — historical, not re-run
Kernel `debanjanbasuaus/yowie-2b-gguf-gpu-eval-qwen4-35b-a3b` v5 (scored; earlier versions v1–v4 failed at configure/link — root causes documented in git history of `kaggle_gguf/eval_gguf.py`): Rust 10/10, TS 10/10, SWE 11/12, GSM8K 17/20, MATH500 16/20, GPQA 11/20, MMLU-Pro 14/20; mean_tok_s ~19 (SWE)–44 (GPQA). Smoke suite sizes (10–20) vs local bigger-n (35): compare rates only. The HF+bnb kernel track (`kaggle_eval/eval.py`, v28–v33) failed at load: Qwen4 fused MoE 3D expert params are untouched by both manual and native bnb quantization, experts stay bf16 (~64 GB) — cannot fit 2×T4. `ensure_bitsandbytes()` (≥0.46.1 pip guard, `kaggle_eval/eval.py:765`) is present and correct.

## Published frontier (Dec 2026, full-size) — external claims, not verified here
SWE-bench Verified: Claude Opus 4.5 79.2% (llmbenchmark.ai). GPQA Diamond: GPT-6.2 Astra 96.8% (noometry.com). MATH-500: LongCat-Flash-Thinking 99.2% (llm-stats.com). MMLU-Pro: Claude Fable 5.1 92.4% (llmbenchmark.ai).

## Coverage gaps (open)
- No prefill-vs-decode scaling sweep (only the fixed 96-piece CLI bench and single-prompt server telemetry).
- No DeltaNet chunked-prefill vs token-by-token logits/state parity check in the eval scripts (README claim corrected 2026-12-16; serial-scan chunked-prefill parity regression test exists in engine tests, no eval-script parity check).
- MATH prompts ending `length` at 8,192 tokens (2/5 in the partial re-run) → decode decay on long reasoning deserves a telemetry-tracked suite.
- iPhone SE 3 re-measured 2026-12-16 via `./ios/test-device.sh` (xtool): 264.6 tok/s prefill (warm; 110.9 cold), 43.4 tok/s decode (620-token Rust prompt), 1,289 MiB footprint / 1,342 MiB peak.

## Reproduce
```sh
./scripts/eval_mac.sh                # hardware bench + greedy determinism assert
./target/release/nano-ai bench       # same hardware bench, JSON
uv run --with datasets python3 scripts/bench.py --gsm8k 10 --rust 10 --ts 10  # quality (greedy now)
```
