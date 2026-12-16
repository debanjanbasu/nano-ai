#!/usr/bin/env python3
"""Modern SWE, systems coding, reasoning, and multimodal vision benchmark suite for Yowie-2B.

Evaluates compiled `./target/release/nano-ai` (served over localhost HTTP for zero reload overhead) on:
  1. MultiPL-E Rust (`nuprl/MultiPL-E` humaneval-rs) — compiled & executed `rustc` pass@1
  2. MultiPL-E TypeScript (`nuprl/MultiPL-E` humaneval-ts) — executed Node TS pass@1
  3. SWE-bench Verified (`princeton-nlp/SWE-bench_Verified`) — 4-way bug file localization
  4. GSM8K (`openai/gsm8k`) — multi-step math exact accuracy
  5. MATH-500 (`HuggingFaceH4/MATH-500`) — competition math exact equivalence
  6. GPQA-Diamond (`fingertap/GPQA-Diamond`) — graduate-level STEM 4-way reasoning
  7. MMLU-Pro (`TIGER-Lab/MMLU-Pro`) — 10-way cross-domain reasoning
  8. Bleeding-edge Rust 1.94..1.102 Nightly std/core/alloc API benchmark (`scripts/fixtures/rust_nightly_bench.json`)
  9. Everyday Financial Multimodal System One (4 held-out images: invoice, receipt, bank_transfer, utility_bill)
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def load_dataset(*args: Any, **kwargs: Any) -> Any:
    from datasets import load_dataset as _load

    return _load(*args, **kwargs)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 180.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class NanoServer:
    def __init__(self, bin_path: Path, model_path: Path) -> None:
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc = subprocess.Popen(
            [str(bin_path), "serve", "--model", str(model_path), "--host", "127.0.0.1", "--port", str(self.port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.time() + 90.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"nano-ai serve exited early ({self.proc.returncode}): {err}")
            try:
                http_json(f"{self.base}/health", timeout=2.0)
                return
            except Exception:
                time.sleep(0.25)
        self.close()
        raise RuntimeError("timed out waiting for nano-ai serve /health")

    def chat(
        self,
        prompt: str,
    ) -> tuple[str, dict[str, Any]]:
        t0 = time.time()
        payload: dict[str, Any] = {
            "model": "yowie-2b",
            # Greedy: server default is temperature 0.6 sampling, which makes
            # scores non-reproducible; the Kaggle tracks score greedy (do_sample=False /
            # temperature 0.0), so this keeps local and Kaggle numbers comparable.
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        res = http_json(
            f"{self.base}/v1/chat/completions",
            payload,
            timeout=300.0,
        )
        wall_s = time.time() - t0
        msg = res["choices"][0]["message"]
        text = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        combined = text if text else reasoning
        perf = res.get("telemetry") or res.get("perf") or {}
        meta = {
            "wall_s": round(wall_s, 3),
            "tok_s": perf.get("decode_tok_per_s", 0.0),
            "prefill_tok_s": perf.get("prefill_tok_per_s", 0.0),
            "completion_tokens": res.get("usage", {}).get("completion_tokens", 0),
        }
        return combined, meta

    def system_one(self, image_path: Path, state: str, questions: dict[str, Any]) -> dict[str, Any]:
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return http_json(
            f"{self.base}/v1/systemone",
            {
                "model": "yowie-2b-systemone",
                "state": state,
                "questions": questions,
                "images": [f"data:image/png;base64,{b64}"],
            },
            timeout=180.0,
        )

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()


_request_errors: list[str] = []


def ask(srv: Any, prompt: str, tps_list: list[float]) -> tuple[str, dict[str, Any]]:
    try:
        resp, meta = srv.chat(prompt)
    except Exception as e:
        # One failed/timed-out request must not abort the whole bench: count the
        # item incorrect (empty reply) and continue with the next one.
        _request_errors.append(repr(e))
        print(f"    [request error] {e!r} — item counts as incorrect", flush=True)
        return "", {"wall_s": 0.0, "tok_s": 0.0, "prefill_tok_s": 0.0, "completion_tokens": 0, "error": repr(e)}
    if meta.get("tok_s", 0.0) > 0:
        tps_list.append(meta["tok_s"])
    return resp, meta


def extract_code_block(text: str, langs: tuple[str, ...]) -> str:
    lang_pat = "|".join(re.escape(x) for x in langs)
    # Only fenced blocks tagged with a requested language; fall back to the whole text.
    blocks = re.findall(rf"```(?:{lang_pat})\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def strip_fn_main(code: str) -> str:
    """Remove every `fn main(...) { ... }` definition, keeping code before and after it.

    Splitting at the first `fn main(` used to drop helper functions defined
    after `main`; keeping `main` would clash with the test harness entry point.
    """
    out = code
    while True:
        m = re.search(r"\bfn\s+main\s*\([^)]*\)\s*(?:->\s*[^{]+)?\{", out)
        if not m:
            return out.strip()
        depth = 0
        end = None
        for i in range(m.end() - 1, len(out)):
            if out[i] == "{":
                depth += 1
            elif out[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            return out.strip()
        out = out[: m.start()] + out[end:]


def run_rust_check(prompt: str, completion: str, tests: str, timeout_s: float = 12.0) -> tuple[bool, str]:
    code = extract_code_block(completion, ("rust", "rs"))
    m_fn = re.search(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prompt)
    fn_name = m_fn.group(1) if m_fn else ""

    if fn_name and re.search(rf"\bfn\s+{re.escape(fn_name)}\b", code):
        cleaned = strip_fn_main(code)
        t_clean = re.sub(r"^\s*\}\s*", "\n", tests, count=1)
        preamble = "\n".join(ln for ln in prompt.splitlines() if ln.strip().startswith("use "))
        src = f"{preamble}\n{cleaned}\n{t_clean}\n"
    else:
        body = re.sub(r"\n\s*\}\s*$", "", code.strip())
        src = f"{prompt}\n{body}\n{tests}\n"

    with tempfile.TemporaryDirectory() as td:
        rs_path = Path(td) / "main.rs"
        bin_path = Path(td) / "main"
        rs_path.write_text(src)
        try:
            c = subprocess.run(
                ["rustc", "--edition=2021", str(rs_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if c.returncode != 0:
                return False, "compile: " + c.stderr.strip()[:160]
            r = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=5.0)
            if r.returncode != 0:
                return False, "runtime: " + (r.stderr or r.stdout).strip()[:160]
            return True, ""
        except subprocess.TimeoutExpired:
            return False, "timeout"


def node_version_ok() -> tuple[bool, str]:
    """Type stripping for `.mts` files requires Node >= 23.6 (or >= 22.18 with it enabled by default).

    Returns (ok, message). When the installed Node is too old the TS tasks are skipped rather than failed.
    """
    try:
        r = subprocess.run(["node", "--version"], capture_output=True, text=True, timeout=5.0)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False, "node not found or `node --version` timed out"
    if r.returncode != 0:
        return False, f"`node --version` exited with {r.returncode}"
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", r.stdout.strip())
    if not m:
        return False, f"unparseable node version: {r.stdout.strip()!r}"
    major, minor = int(m.group(1)), int(m.group(2))
    if (major, minor) < (23, 6):
        return False, f"node {major}.{minor} < 23.6 (needs type-stripping support for .mts)"
    return True, f"node {major}.{minor}"

def run_ts_check(prompt: str, completion: str, tests: str, timeout_s: float = 6.0) -> tuple[bool, str]:
    code = extract_code_block(completion, ("typescript", "ts", "javascript", "js"))
    m_fn = re.search(r"\bfunction\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prompt)
    fn_name = m_fn.group(1) if m_fn else ""

    t_clean = tests.replace("declare var require: any;", "")
    t_clean = t_clean.replace("const assert = require('node:assert');", "import assert from 'node:assert';")

    if fn_name and re.search(rf"\bfunction\s+{re.escape(fn_name)}\b", code):
        src = f"{code}\n\n{t_clean}\n"
    else:
        body = re.sub(r"\n\s*\}\s*$", "", code.strip())
        src = f"{prompt}\n{body}\n}}\n\n{t_clean}\n"

    with tempfile.TemporaryDirectory() as td:
        ts_path = Path(td) / "test.mts"
        ts_path.write_text(src)
        try:
            r = subprocess.run(["node", str(ts_path)], capture_output=True, text=True, timeout=timeout_s)
            if r.returncode != 0:
                return False, (r.stderr or r.stdout).strip()[:160]
            return True, ""
        except subprocess.TimeoutExpired:
            return False, "timeout"


def extract_last_number(text: str) -> str | None:
    num = r"[-+]?(?:[0-9][0-9,]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?"
    m = re.search(rf"####\s*({num})", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    m = re.search(rf"\\boxed\{{({num})\}}", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    # Prefer the last non-empty line (answers are usually stated there), else the last number.
    for line in reversed([ln for ln in text.splitlines() if ln.strip()]):
        nums = re.findall(num, line)
        if nums:
            return nums[-1].replace(",", "").rstrip(".")
    return None


def numbers_equal(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-4
    except ValueError:
        return a.strip() == b.strip()


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    buf: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            buf.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    return "".join(buf).strip() if depth == 0 else None


def _expand_fracs(s: str) -> str:
    """Expand `\\frac{X}{Y}` / `\\dfrac{X}{Y}` to `(X)/(Y)`, looping for nesting."""

    def read_arg(text: str, j: int) -> tuple[str, int] | None:
        while j < len(text) and text[j].isspace():
            j += 1
        if j >= len(text) or text[j] != "{":
            return None
        depth = 0
        for k in range(j, len(text)):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    return text[j + 1 : k], k + 1
        return None

    while True:
        m = re.search(r"\\d?frac(?![A-Za-z])", s)
        if not m:
            return s
        a = read_arg(s, m.end())
        b = read_arg(s, a[1]) if a else None
        if not a or not b:
            return s
        s = s[: m.start()] + f"({a[0]})/({b[0]})" + s[b[1] :]


def norm_math(s: str | None) -> str:
    if not s:
        return ""
    s = s.strip().replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("\\,", "").replace("\\ ", "").replace("$", "").replace("\\dfrac", "\\frac")
    s = _expand_fracs(s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def math_equal(pred: str | None, gold: str | None) -> bool:
    if not pred or not gold:
        return False
    a, b = norm_math(pred), norm_math(gold)
    if a == b:
        return True
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-4
    except ValueError:
        return False


def extract_choice_letter(text: str, valid: str = "ABCDEFGHIJ") -> str | None:
    patterns = [
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\**\s*(?:option\s*)?\(?([A-J])\)?",
        r"\\boxed\{\s*([A-J])\s*\}",
        r"(?:^|\n)\s*\**\s*\(?([A-J])\)?\s*\**\s*\.?\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.I)
        for m in reversed(matches):
            up = m.upper()
            if up in valid:
                return up
    return None


def gpqa_gold_letter(answer: Any, options: list[str]) -> str | None:
    """Resolve a GPQA `answer` field to a letter A-D.

    Handles a bare letter (`"B"`), a 0/1-based digit index, or the answer text itself
    (matched against the option list, case-insensitively).
    """
    s = str(answer).strip()
    up = s.upper()
    if len(s) == 1 and up in "ABCD":
        return up
    if s.isdigit() and options:
        idx = int(s)
        # Prefer a 1-based reading when it fits (A=1..D=4); fall back to 0-based.
        if 1 <= idx <= len(options):
            return chr(ord("A") + idx - 1)
        if 0 <= idx < len(options):
            return chr(ord("A") + idx)
        return None
    norm = re.sub(r"\s+", " ", s).strip().lower()
    for i, opt in enumerate(options):
        if re.sub(r"\s+", " ", str(opt)).strip().lower() == norm:
            return chr(ord("A") + i)
    return None


def extract_patch_files(patch: str) -> list[str]:
    return re.findall(r"^diff --git a/([^\s]+) b/", patch, flags=re.M)


def bench_model(
    label: str,
    bin_path: Path,
    model_path: Path,
    rs_n: int,
    ts_n: int,
    swe_n: int,
    gsm_n: int,
    math500_n: int = 0,
    gpqa_n: int = 0,
    mmlu_pro_n: int = 0,
    rust_nightly_n: int = 0,
    s1_vision: bool = True,
    verify_rust: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "label": label,
        "model": str(model_path),
        "size_mib": round(model_path.stat().st_size / 1048576.0, 1),
    }
    tps_list: list[float] = []
    _request_errors.clear()
    srv = NanoServer(bin_path, model_path)
    try:
        # 1. MultiPL-E Rust
        if rs_n > 0:
            ds = load_dataset("nuprl/MultiPL-E", "humaneval-rs", split="test")
            passed = 0
            verified_passed = 0
            for i in range(min(rs_n, len(ds))):
                ex = ds[i]
                prompt = (
                    "Implement the following Rust function completely. Return ONLY valid Rust code inside a ```rust block "
                    "(no `fn main`).\n\n" + ex["prompt"]
                )
                resp, meta = ask(srv, prompt, tps_list)
                ok, err = run_rust_check(ex["prompt"], resp, ex["tests"])
                passed += int(ok)
                v_ok = ok
                if not ok and verify_rust:
                    err_snippet = (err or "test assertion failed")[-900:]
                    fix_prompt = (
                        "Your previous Rust implementation failed `rustc`/test verification:\n"
                        f"```\n{err_snippet}\n```\n\n"
                        "Previous attempt:\n"
                        f"```rust\n{extract_code_block(resp, ('rust', 'rs'))}\n```\n\n"
                        "Fix the bug and return ONLY the complete corrected Rust function inside a ```rust block "
                        "(no `fn main`).\n\n" + ex["prompt"]
                    )
                    resp2, meta2 = ask(srv, fix_prompt, tps_list)
                    v_ok, _ = run_rust_check(ex["prompt"], resp2, ex["tests"])
                    print(
                        f"    [rust {i+1}/{min(rs_n, len(ds))}] FAIL->retry {'PASS' if v_ok else 'FAIL'} "
                        f"tok={meta['completion_tokens']}+{meta2['completion_tokens']} tok/s={meta2['tok_s']:.1f}",
                        flush=True,
                    )
                else:
                    print(f"    [rust {i+1}/{min(rs_n, len(ds))}] {'PASS' if ok else 'FAIL'} tok={meta['completion_tokens']} tok/s={meta['tok_s']:.1f} ({meta['wall_s']:.1f}s)", flush=True)
                verified_passed += int(v_ok)
            n_rs = min(rs_n, len(ds))
            rs_res: dict[str, Any] = {"passed": passed, "total": n_rs, "pass@1": round(passed / max(1, n_rs), 4)}
            if verify_rust:
                rs_res["verified_passed"] = verified_passed
                rs_res["verified@2"] = round(verified_passed / max(1, n_rs), 4)
            out["multipl_e_rust"] = rs_res
            extra = f", verified@2: {verified_passed}/{n_rs} ({rs_res['verified@2']*100:.1f}%)" if verify_rust else ""
            print(f"  [{label}] MultiPL-E Rust:       {passed}/{n_rs} ({rs_res['pass@1']*100:.1f}%){extra}", flush=True)

        # 2. MultiPL-E TypeScript
        if ts_n > 0:
            node_ok, node_msg = node_version_ok()
            if not node_ok:
                total = ts_n
                out["multipl_e_ts"] = {"passed": 0, "total": total, "skipped": True, "pass@1": 0.0}
                print(f"  [{label}] MultiPL-E TypeScript: SKIPPED ({node_msg})", flush=True)
            else:
                ds = load_dataset("nuprl/MultiPL-E", "humaneval-ts", split="test")
                passed = 0
                for i in range(min(ts_n, len(ds))):
                    ex = ds[i]
                    prompt = (
                        "Implement the following TypeScript function completely. Return ONLY valid TypeScript code inside a ```typescript block.\n\n"
                        + ex["prompt"]
                    )
                    resp, meta = ask(srv, prompt, tps_list)
                    ok, _err = run_ts_check(ex["prompt"], resp, ex["tests"])
                    passed += int(ok)
                    print(f"    [ts   {i+1}/{min(ts_n, len(ds))}] {'PASS' if ok else 'FAIL'} tok={meta['completion_tokens']} tok/s={meta['tok_s']:.1f} ({meta['wall_s']:.1f}s)", flush=True)
                out["multipl_e_ts"] = {"passed": passed, "total": min(ts_n, len(ds)), "pass@1": round(passed / max(1, min(ts_n, len(ds))), 4)}
                print(f"  [{label}] MultiPL-E TypeScript: {passed}/{min(ts_n, len(ds))} ({out['multipl_e_ts']['pass@1']*100:.1f}%)", flush=True)

        # 3. SWE-bench Verified Localization
        if swe_n > 0:
            ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
            by_repo: dict[str, list[str]] = {}
            for row in ds:
                for fp in extract_patch_files(row["patch"]):
                    by_repo.setdefault(row["repo"], [])
                    if fp not in by_repo[row["repo"]]:
                        by_repo[row["repo"]].append(fp)
            passed = 0
            tested = 0
            for i in range(len(ds)):
                if tested >= swe_n:
                    break
                ex = ds[i]
                gold_files = extract_patch_files(ex["patch"])
                if not gold_files:
                    continue
                gold = gold_files[0]
                siblings = [f for f in by_repo.get(ex["repo"], []) if f != gold]
                if len(siblings) < 3:
                    continue
                distractors = siblings[:3]
                opts = [gold] + distractors
                rot = i % 4
                opts = opts[rot:] + opts[:rot]
                gold_letter = "ABCD"[opts.index(gold)]
                stmt = ex["problem_statement"][:900]
                prompt = (
                    f"Repository: {ex['repo']}\n"
                    f"GitHub Issue:\n{stmt}\n\n"
                    "Which file in the repository most likely needs to be patched to fix this issue?\n"
                    f"A) {opts[0]}\nB) {opts[1]}\nC) {opts[2]}\nD) {opts[3]}\n\n"
                    "Answer with ONLY the single letter (A, B, C, or D) on the final line."
                )
                resp, meta = ask(srv, prompt, tps_list)
                m_ans = re.findall(r"\b([A-D])\b", resp.strip()[-120:])
                pred = m_ans[-1] if m_ans else ""
                passed += int(pred == gold_letter)
                tested += 1
            out["swebench_verified_loc"] = {"passed": passed, "total": tested, "acc": round(passed / max(1, tested), 4)}
            print(f"  [{label}] SWE-bench Verified Loc:{passed}/{tested} ({out['swebench_verified_loc']['acc']*100:.1f}%)", flush=True)

        # 4. GSM8K
        if gsm_n > 0:
            ds = load_dataset("openai/gsm8k", "main", split="test")
            passed = 0
            for i in range(min(gsm_n, len(ds))):
                ex = ds[i]
                gold = extract_last_number(ex["answer"])
                prompt = f"Solve this math problem step by step and end with the final numeric answer on the last line.\n\n{ex['question']}"
                resp, meta = ask(srv, prompt, tps_list)
                pred = extract_last_number(resp)
                ok = numbers_equal(pred, gold)
                passed += int(ok)
                print(f"    [gsm  {i+1}/{min(gsm_n, len(ds))}] {'PASS' if ok else 'FAIL'} pred={pred} gold={gold} tok={meta['completion_tokens']} tok/s={meta['tok_s']:.1f}", flush=True)
            out["gsm8k"] = {"passed": passed, "total": min(gsm_n, len(ds)), "acc": round(passed / max(1, min(gsm_n, len(ds))), 4)}
            print(f"  [{label}] GSM8K:                {passed}/{min(gsm_n, len(ds))} ({out['gsm8k']['acc']*100:.1f}%)", flush=True)

        # 4b. MATH-500 (competition math)
        if math500_n > 0:
            ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            passed = 0
            total = min(math500_n, len(ds))
            for i in range(total):
                ex = ds[i]
                prompt = f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{ex['problem']}"
                resp, meta = ask(srv, prompt, tps_list)
                pred = extract_boxed(resp) or extract_last_number(resp)
                ok = math_equal(pred, ex["answer"])
                passed += int(ok)
                print(f"    [math {i+1}/{total}] {'PASS' if ok else 'FAIL'} pred={pred} gold={ex['answer']} tok={meta['completion_tokens']} tok/s={meta['tok_s']:.1f}", flush=True)
            out["math500"] = {"passed": passed, "total": total, "acc": round(passed / max(1, total), 4)}
            print(f"  [{label}] MATH-500:             {passed}/{total} ({out['math500']['acc']*100:.1f}%)", flush=True)

        # 4c. GPQA-Diamond (graduate-level STEM reasoning)
        if gpqa_n > 0:
            ds = load_dataset("fingertap/GPQA-Diamond", split="test")
            if len(ds) > 0:
                print(f"    [gpqa] dataset keys: {list(ds[0].keys())}", flush=True)
            passed = 0
            total = min(gpqa_n, len(ds))
            for i in range(total):
                ex = ds[i]
                # Options may live in a separate list field (MMLU-style) or be embedded in the
                # question text (as in fingertap/GPQA-Diamond); build the MMLU-Pro-style options
                # block when available.
                options = list(ex.get("options") or ex.get("choices") or ex.get("choice") or [])
                if options:
                    opts = "\n".join(f"{chr(65 + j)}) {opt}" for j, opt in enumerate(options))
                    valid = "".join(chr(65 + j) for j in range(len(options)))
                    prompt = (
                        f"{ex['question']}\n\n{opts}\n\n"
                        f"Reason carefully and end your response with `Answer: X` where X is one of {valid}."
                    )
                else:
                    prompt = (
                        f"{ex['question']}\n\n"
                        f"Reason carefully and end your response with `Answer: X` where X is A, B, C, or D."
                    )
                    valid = "ABCD"
                resp, meta = ask(srv, prompt, tps_list)
                pred = extract_choice_letter(resp, valid)
                gold = gpqa_gold_letter(ex["answer"], options)
                ok = pred is not None and gold is not None and pred == gold
                passed += int(ok)
                print(f"    [gpqa {i+1}/{total}] {'PASS' if ok else 'FAIL'} pred={pred} gold={ex['answer']} tok={meta['completion_tokens']} tok/s={meta['tok_s']:.1f}", flush=True)
            out["gpqa_diamond"] = {"passed": passed, "total": total, "acc": round(passed / max(1, total), 4)}
            print(f"  [{label}] GPQA-Diamond:         {passed}/{total} ({out['gpqa_diamond']['acc']*100:.1f}%)", flush=True)

        # 4d. MMLU-Pro (10-option reasoning)
        if mmlu_pro_n > 0:
            ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
            passed = 0
            total = min(mmlu_pro_n, len(ds))
            for i in range(total):
                ex = ds[i]
                opts = "\n".join(f"{chr(65 + j)}) {opt}" for j, opt in enumerate(ex["options"]))
                valid = "".join(chr(65 + j) for j in range(len(ex["options"])))
                prompt = (
                    f"{ex['question']}\n\n{opts}\n\n"
                    f"Reason carefully and end your response with `Answer: X` where X is one of {valid}."
                )
                resp, meta = ask(srv, prompt, tps_list)
                pred = extract_choice_letter(resp, valid)
                ok = pred == ex["answer"].strip().upper()
                passed += int(ok)
                print(f"    [mpro {i+1}/{total}] {'PASS' if ok else 'FAIL'} pred={pred} gold={ex['answer']} tok={meta['completion_tokens']} tok/s={meta['tok_s']:.1f}", flush=True)
            out["mmlu_pro"] = {"passed": passed, "total": total, "acc": round(passed / max(1, total), 4)}
            print(f"  [{label}] MMLU-Pro:             {passed}/{total} ({out['mmlu_pro']['acc']*100:.1f}%)", flush=True)

        # 5. Rust Nightly std
        rn_path = FIXTURES_DIR / "rust_nightly_bench.json"
        if rust_nightly_n > 0 and not rn_path.exists():
            print(f"WARNING: fixture missing: {rn_path} — skipping Rust Nightly bench", file=sys.stderr, flush=True)
        if rust_nightly_n > 0 and rn_path.exists():
            items = json.loads(rn_path.read_text())[:rust_nightly_n]
            passed = 0
            for ex in items:
                if ex["kind"] == "unstable":
                    prompt = (
                        f"In Rust nightly (`rustc 1.102`), what is the exact `#![feature(...)]` attribute name "
                        f"required to use `{ex['item']}` in `{ex['module']}`? "
                        f"Reply with `#![feature(name)]` and a brief explanation."
                    )
                else:
                    prompt = (
                        f"In modern Rust (`rustc 1.94..1.102`), what is the exact stabilization feature name "
                        f"and version for `{ex['item']}` in `{ex['module']}`? Show its signature."
                    )
                resp, meta = ask(srv, prompt, tps_list)
                low = resp.lower()
                hit = ex["feature"].lower() in low or (
                    ex["kind"] == "stable" and ex["version_or_issue"] in resp and ex["item"].lower() in low
                )
                passed += int(hit)
            out["rust_nightly_std"] = {"passed": passed, "total": len(items), "acc": round(passed / max(1, len(items)), 4)}
            print(f"  [{label}] Rust 1.102 Nightly:   {passed}/{len(items)} ({out['rust_nightly_std']['acc']*100:.1f}%)", flush=True)

        # 6. Everyday Financial Multimodal System One (4 held-out images)
        if s1_vision:
            s1_dir = FIXTURES_DIR / "s1_eval_images"
            cases = [
                ("invoice", s1_dir / "eval_invoice.png"),
                ("receipt", s1_dir / "eval_receipt.png"),
                ("bank_transfer", s1_dir / "eval_bank_transfer.png"),
                ("utility_bill", s1_dir / "eval_utility_bill.png"),
            ]
            questions = {
                "doc_type": {
                    "type": "choice",
                    "instructions": "Classify what kind of financial document this image shows.",
                    "criteria": {
                        "invoice": "Commercial invoice requesting payment with line items and invoice number",
                        "receipt": "Point-of-sale retail receipt showing items purchased and payment tendered",
                        "bank_transfer": "Bank wire or mobile transfer confirmation screenshot",
                        "utility_bill": "Monthly electricity, water, gas, or telecom utility bill statement",
                    },
                }
            }
            passed = 0
            total = 0
            for expected, img_path in cases:
                if not img_path.exists():
                    print(f"WARNING: fixture missing: {img_path} — skipping System One image {expected}", file=sys.stderr, flush=True)
                    continue
                total += 1
                try:
                    res = srv.system_one(img_path, "Attached financial document image.", questions)
                    pred = res["answers"]["doc_type"]["choice"]
                except Exception as e:
                    _request_errors.append(repr(e))
                    print(f"    [s1   ] ERROR pred=None expected={expected} ({e!r})", flush=True)
                    continue
                passed += int(pred == expected)
            if total > 0:
                out["system_one_financial_vision"] = {"passed": passed, "total": total, "acc": round(passed / total, 4)}
                print(f"  [{label}] Financial System One: {passed}/{total} ({out['system_one_financial_vision']['acc']*100:.1f}%)", flush=True)
    finally:
        srv.close()

    if tps_list:
        out["avg_tok_s"] = round(sum(tps_list) / len(tps_list), 2)
    if _request_errors:
        out["request_errors"] = len(_request_errors)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=Path("target/release/nano-ai"))
    ap.add_argument("--model", type=Path, default=Path("models/yowie-2b/yowie-2b.bin"))
    ap.add_argument("--label", type=str, default="Yowie-2B")
    ap.add_argument("--rust", type=int, default=10)
    ap.add_argument("--ts", type=int, default=10)
    ap.add_argument("--swe", type=int, default=12)
    ap.add_argument("--gsm8k", type=int, default=10)
    ap.add_argument("--math500", type=int, default=10)
    ap.add_argument("--gpqa", type=int, default=10)
    ap.add_argument("--mmlu-pro", type=int, default=10)
    ap.add_argument("--rust-nightly", type=int, default=10)
    ap.add_argument("--no-s1-vision", action="store_true")
    ap.add_argument("--verify-rust", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("bench_out/yowie_2b_bench.json"))
    args = ap.parse_args()

    print(f"\n=== Benchmarking {args.label} ({args.model}) ===", flush=True)
    result = bench_model(
        args.label,
        args.bin,
        args.model,
        args.rust,
        args.ts,
        args.swe,
        args.gsm8k,
        args.math500,
        args.gpqa,
        args.mmlu_pro,
        args.rust_nightly,
        not args.no_s1_vision,
        args.verify_rust,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print("\n=== SUMMARY ===")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
