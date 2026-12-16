#!/bin/sh
# Local Mac eval self-checks (no datasets needed):
#  1. hardware bench: ./target/release/nano-ai bench (prefill/decode tok/s, MTP acceptance)
#  2. greedy determinism: same prompt twice at temperature 0 must return identical text
#     (guards against the server default temperature 0.6 leaking back into eval scripts;
#      scripts/bench.py sends temperature 0 for exactly this reason).
set -eu
cd "$(dirname "$0")/.."
BIN=${BIN:-./target/release/nano-ai}
PORT=${PORT:-18099}

"$BIN" bench

"$BIN" serve --port "$PORT" >/dev/null 2>&1 &
SRV=$!
trap 'kill "$SRV" 2>/dev/null || true' EXIT
i=0
while [ "$i" -lt 60 ]; do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    i=$((i + 1)); sleep 0.5
done

ask() {
    curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"yowie-2b","messages":[{"role":"user","content":"What is 17*23? Reply with just the number."}],"max_tokens":64,"temperature":0.0}'
}
a=$(ask); b=$(ask)
A="$a" B="$b" python3 - <<'PY'
import json, os
ra = json.loads(os.environ["A"], strict=False)
rb = json.loads(os.environ["B"], strict=False)
ta = ra["telemetry"]
ca = ra["choices"][0]["message"]["content"]
cb = rb["choices"][0]["message"]["content"]
print("decode_tok_s=%.1f prefill_tok_s=%.1f reply=%r" % (ta["decode_tok_per_s"], ta["prefill_tok_per_s"], ca[:60]))
assert ca == cb, f"greedy decode NOT deterministic:\n{ca[:200]!r}\n{cb[:200]!r}"
print("determinism check: PASS (identical greedy completions across 2 runs)")
PY
