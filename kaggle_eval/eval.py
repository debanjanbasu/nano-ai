#!/usr/bin/env python3
"""Standalone Kaggle kernel: bleeding-edge comparison models on bench.py suites.

Evaluates, with the EXACT prompts and scorers from scripts/bench.py (nano-ai
repo), on greedy HF generate():
  1. MultiPL-E Rust  (nuprl/MultiPL-E humaneval-rs)   — rustc pass@1, n=10
  2. MultiPL-E TS    (nuprl/MultiPL-E humaneval-ts)   — Node pass@1, n=10
  3. SWE-bench Verified localization (princeton-nlp/SWE-bench_Verified), n=12
  4. GSM8K           (openai/gsm8k main)              — exact acc, n=20
  5. MATH-500        (HuggingFaceH4/MATH-500)         — exact acc, n=20
  6. GPQA-Diamond    (fingertap/GPQA-Diamond)         — acc, n=20
  7. MMLU-Pro        (TIGER-Lab/MMLU-Pro)             — acc, n=20

Scorer helpers below are copied verbatim from scripts/bench.py. Results are
written after EACH suite to /kaggle/working/results.json (fallback
./results.json) so a late OOM/timeout does not lose earlier suites.
No imports from the nano-ai repo: this file must run standalone on Kaggle.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

MODELS = [
    # Latest popular open-weight release that fits Kaggle 2xT4 (32 GiB) in 4-bit:
    # Qwen4-35B-A3B (Apache 2.0, released 1 Dec 2026). December 2026 frontier open
    # models larger than this (Ling-3.2-flash 560B, Amazon Ergo 1.1T, MiniMax M4
    # 2.74T, Kimi K3.1 Pro 2.8T) are datacenter-scale and cannot run here.
    "Qwen/Qwen4-35B-A3B",
]
SUITE_SIZES = {
    "multipl_e_rust": 10,
    "multipl_e_ts": 10,
    "swebench_verified_loc": 12,
    "gsm8k": 20,
    "math500": 20,
    "gpqa_diamond": 20,
    "mmlu_pro": 20,
}
# bench.py key for the headline score per suite (pass@1 for code, acc else).
SCORE_KEY = {
    "multipl_e_rust": "pass@1",
    "multipl_e_ts": "pass@1",
    "swebench_verified_loc": "acc",
    "gsm8k": "acc",
    "math500": "acc",
    "gpqa_diamond": "acc",
    "mmlu_pro": "acc",
}
MAX_NEW_TOKENS = {
    "multipl_e_rust": 1024,
    "multipl_e_ts": 1024,
    "swebench_verified_loc": 1024,
    "gsm8k": 512,
    "math500": 2048,
    "gpqa_diamond": 2048,
    "mmlu_pro": 2048,
}
RESULTS: dict[str, Any] = {}


def load_dataset(*args: Any, **kwargs: Any) -> Any:
    from datasets import load_dataset as _load

    return _load(*args, **kwargs)


# ---------------------------------------------------------------------------
# Scorer helpers: copied verbatim from scripts/bench.py (do not edit here
# without updating bench.py too, or scores stop being comparable).
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Toolchain bootstrap (best-effort; missing tool => that suite is skipped)
# ---------------------------------------------------------------------------

def _prepend_path(p: str) -> None:
    if p and Path(p).is_dir():
        cur = os.environ.get("PATH", "")
        parts = [x for x in cur.split(os.pathsep) if x]
        if p not in parts:
            os.environ["PATH"] = p + (os.pathsep + cur if cur else "")


def ensure_rust() -> tuple[bool, str]:
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    _prepend_path(cargo_bin)
    if shutil.which("rustc"):
        return True, "rustc already present"
    if not shutil.which("curl"):
        return False, "rustc missing and curl unavailable for rustup install"
    try:
        print("    [toolchain] rustc missing; installing minimal rustup (stable)...", flush=True)
        r = subprocess.run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable",
            shell=True, capture_output=True, text=True, timeout=900,
        )
    except Exception as e:
        return False, f"rustup install failed: {e!r}"
    _prepend_path(cargo_bin)
    if shutil.which("rustc"):
        return True, "rustc installed via rustup"
    return False, f"rustup exited {r.returncode}; rustc still not on PATH"


def _node_major_minor() -> tuple[int, int] | None:
    try:
        r = subprocess.run(["node", "--version"], capture_output=True, text=True, timeout=5.0)
    except Exception:
        return None
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", r.stdout.strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


def ensure_node() -> tuple[bool, str]:
    mm = _node_major_minor()
    if mm is not None and mm >= (22, 0):
        return True, f"node {mm[0]}.{mm[1]} already present"
    arch = {"x86_64": "x64", "AMD64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine(), "x64")
    try:
        print(f"    [toolchain] node missing/<22 ({mm}); downloading Node 22 LTS ({arch})...", flush=True)
        listing_url = "https://nodejs.org/download/release/latest-v22.x/"
        with urllib.request.urlopen(listing_url, timeout=120) as resp:
            html = resp.read().decode("utf-8", "replace")
        m = re.search(rf"node-(v22\.[0-9.]+)-linux-{re.escape(arch)}\.tar\.gz", html)
        if not m:
            return False, "could not find Node 22 linux tarball on nodejs.org listing"
        ver = m.group(1)
        tarball = f"/tmp/node-{ver}-linux-{arch}.tar.gz"
        dest = Path("/tmp") / f"node-{ver}-linux-{arch}"
        url = f"https://nodejs.org/download/release/{ver}/node-{ver}-linux-{arch}.tar.gz"
        with urllib.request.urlopen(url, timeout=300) as resp, open(tarball, "wb") as f:
            shutil.copyfileobj(resp, f)
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall("/tmp")
        _prepend_path(str(dest / "bin"))
    except Exception as e:
        return False, f"Node 22 install failed: {e!r}"
    mm = _node_major_minor()
    if mm is not None and mm >= (22, 0):
        return True, f"node {mm[0]}.{mm[1]} installed"
    return False, f"node still unavailable after install attempt (version={mm})"


def node_ok_for_ts() -> tuple[bool, str]:
    """TS gate.

    bench.py's node_version_ok() (verbatim above) requires >=23.6, but its own
    docstring states >=22.18 has .mts type-stripping enabled by default. The
    Node 22 LTS tarball installed above is >=22.18, so accept that too --
    otherwise the TS suite would be unconditionally skipped on Kaggle despite
    a working node. Falls back to strict bench.py behaviour otherwise.
    """
    ok, msg = node_version_ok()
    if ok:
        return ok, msg
    mm = _node_major_minor()
    if mm is not None and mm >= (22, 18):
        return True, f"node {mm[0]}.{mm[1]} (>=22.18: .mts type-stripping on by default)"
    return False, msg


# ---------------------------------------------------------------------------
# Results persistence
# ---------------------------------------------------------------------------

def write_results() -> None:
    payload = json.dumps(RESULTS, indent=2)
    for p in (Path("/kaggle/working/results.json"), Path("results.json")):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(payload)
            return
        except OSError:
            continue
    print("    [results] WARNING: could not write results.json anywhere", flush=True)


def _suite_result(suite: str, passed: int, total: int, items: list[dict[str, Any]]) -> dict[str, Any]:
    toks = [it["tok_s"] for it in items if it.get("tok_s", 0) > 0]
    res: dict[str, Any] = {
        "passed": passed,
        "total": total,
        SCORE_KEY[suite]: round(passed / max(1, total), 4),
        "mean_tok_s": round(sum(toks) / len(toks), 2) if toks else 0.0,
        "items": items,
    }
    return res


def _skipped_result(suite: str, total: int, reason: str) -> dict[str, Any]:
    return {
        "passed": 0,
        "total": total,
        "skipped": True,
        "reason": reason,
        SCORE_KEY[suite]: 0.0,
        "mean_tok_s": 0.0,
        "items": [],
    }


# ---------------------------------------------------------------------------
# HF generation (batched greedy, chat template; batch saturates both T4s
# under device_map="auto"; batch 4 leaves prefill-logits headroom on 15 GiB T4s)
# ---------------------------------------------------------------------------

BATCH_SIZE = 4


def make_generator(model: Any, tokenizer: Any):
    import torch

    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    try:
        device = next(model.parameters()).device
    except Exception:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pad_id = tokenizer.pad_token_id

    def _chat(prompt: str) -> str:
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
        except Exception:
            return prompt

    def generate_batch(prompts: list[str], max_new_tokens: int) -> list[tuple[str, dict[str, Any]]]:
        texts = [_chat(p) for p in prompts]
        results: list[tuple[str, dict[str, Any]]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            chunk = texts[start:start + BATCH_SIZE]
            inputs = tokenizer(chunk, return_tensors="pt", padding=True).to(device)
            in_len = int(inputs["input_ids"].shape[-1])
            t0 = time.time()
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            wall_s = time.time() - t0
            amortized = wall_s / max(1, len(chunk))
            for row in out_ids:
                gen_ids = row[in_len:]
                if pad_id is not None:
                    gen_tokens = int((gen_ids != pad_id).sum().item())
                else:
                    gen_tokens = int(gen_ids.shape[-1])
                full = tokenizer.decode(gen_ids, skip_special_tokens=True)
                # bench.py scores the server's `content` field, with any reasoning in a
                # separate reasoning_content field. HF models emit <think>...</think>
                # inline, so score only the text after the last </think> (if present)
                # to replicate that content/reasoning split; unfinished thoughts
                # (no closing tag) are scored whole, as bench.py would score content.
                scored = full.rsplit("</think>", 1)[-1] if "</think>" in full else full
                tok_s = round(gen_tokens / amortized, 2) if amortized > 0 else 0.0
                results.append((scored, {"wall_s": round(amortized, 3), "gen_tokens": gen_tokens, "tok_s": tok_s}))
        return results

    return generate_batch


# ---------------------------------------------------------------------------
# Suites (prompts/scoring replicated from bench_model in scripts/bench.py;
# each builds all prompts, batch-generates, then scores)
# ---------------------------------------------------------------------------

def suite_rust(gen, label: str, n: int, rust_ok: bool, rust_reason: str) -> dict[str, Any]:
    if not rust_ok:
        print(f"  [{label}] MultiPL-E Rust: SKIPPED ({rust_reason})", flush=True)
        return _skipped_result("multipl_e_rust", n, rust_reason)
    ds = load_dataset("nuprl/MultiPL-E", "humaneval-rs", split="test")
    total = min(n, len(ds))
    examples = [ds[i] for i in range(total)]
    prompts = [
        "Implement the following Rust function completely. Return ONLY valid Rust code inside a ```rust block "
        "(no `fn main`).\n\n" + ex["prompt"]
        for ex in examples
    ]
    passed = 0
    items: list[dict[str, Any]] = []
    for i, (resp, meta) in enumerate(gen(prompts, MAX_NEW_TOKENS["multipl_e_rust"])):
        ex = examples[i]
        ok, _err = run_rust_check(ex["prompt"], resp, ex["tests"])
        passed += int(ok)
        items.append({"i": i, "ok": bool(ok), "wall_s": meta["wall_s"], "gen_tokens": meta["gen_tokens"], "tok_s": meta["tok_s"]})
        print(f"    [rust {i+1}/{total}] {'PASS' if ok else 'FAIL'} tok={meta['gen_tokens']} tok/s={meta['tok_s']:.1f} ({meta['wall_s']:.1f}s)", flush=True)
    res = _suite_result("multipl_e_rust", passed, total, items)
    print(f"  [{label}] MultiPL-E Rust:       {passed}/{total} ({res['pass@1']*100:.1f}%)", flush=True)
    return res


def suite_ts(gen, label: str, n: int) -> dict[str, Any]:
    node_ok, node_msg = node_ok_for_ts()
    if not node_ok:
        print(f"  [{label}] MultiPL-E TypeScript: SKIPPED ({node_msg})", flush=True)
        return _skipped_result("multipl_e_ts", n, node_msg)
    ds = load_dataset("nuprl/MultiPL-E", "humaneval-ts", split="test")
    total = min(n, len(ds))
    examples = [ds[i] for i in range(total)]
    prompts = [
        "Implement the following TypeScript function completely. Return ONLY valid TypeScript code inside a ```typescript block.\n\n"
        + ex["prompt"]
        for ex in examples
    ]
    passed = 0
    items: list[dict[str, Any]] = []
    for i, (resp, meta) in enumerate(gen(prompts, MAX_NEW_TOKENS["multipl_e_ts"])):
        ex = examples[i]
        ok, _err = run_ts_check(ex["prompt"], resp, ex["tests"])
        passed += int(ok)
        items.append({"i": i, "ok": bool(ok), "wall_s": meta["wall_s"], "gen_tokens": meta["gen_tokens"], "tok_s": meta["tok_s"]})
        print(f"    [ts   {i+1}/{total}] {'PASS' if ok else 'FAIL'} tok={meta['gen_tokens']} tok/s={meta['tok_s']:.1f} ({meta['wall_s']:.1f}s)", flush=True)
    res = _suite_result("multipl_e_ts", passed, total, items)
    print(f"  [{label}] MultiPL-E TypeScript: {passed}/{total} ({res['pass@1']*100:.1f}%)", flush=True)
    return res


def suite_swe(gen, label: str, n: int) -> dict[str, Any]:
    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    by_repo: dict[str, list[str]] = {}
    for row in ds:
        for fp in extract_patch_files(row["patch"]):
            if fp not in by_repo.setdefault(row["repo"], []):
                by_repo[row["repo"]].append(fp)
    cases: list[tuple[str, str]] = []  # (prompt, gold_letter)
    for i in range(len(ds)):
        if len(cases) >= n:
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
        cases.append((prompt, gold_letter))
    passed = 0
    items: list[dict[str, Any]] = []
    for tested, ((prompt, gold_letter), (resp, meta)) in enumerate(zip(cases, gen([c[0] for c in cases], MAX_NEW_TOKENS["swebench_verified_loc"]))):
        m_ans = re.findall(r"\b([A-D])\b", resp.strip()[-120:])
        pred = m_ans[-1] if m_ans else ""
        ok = pred == gold_letter
        passed += int(ok)
        items.append({"i": tested, "ok": bool(ok), "wall_s": meta["wall_s"], "gen_tokens": meta["gen_tokens"], "tok_s": meta["tok_s"]})
        print(f"    [swe  {tested+1}] {'PASS' if ok else 'FAIL'} pred={pred} gold={gold_letter} tok={meta['gen_tokens']} tok/s={meta['tok_s']:.1f}", flush=True)
    tested = len(cases)
    res = _suite_result("swebench_verified_loc", passed, tested, items)
    print(f"  [{label}] SWE-bench Verified Loc:{passed}/{tested} ({res['acc']*100:.1f}%)", flush=True)
    return res


def suite_gsm8k(gen, label: str, n: int) -> dict[str, Any]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    total = min(n, len(ds))
    examples = [ds[i] for i in range(total)]
    prompts = [
        f"Solve this math problem step by step and end with the final numeric answer on the last line.\n\n{ex['question']}"
        for ex in examples
    ]
    passed = 0
    items: list[dict[str, Any]] = []
    for i, (resp, meta) in enumerate(gen(prompts, MAX_NEW_TOKENS["gsm8k"])):
        ex = examples[i]
        gold = extract_last_number(ex["answer"])
        pred = extract_last_number(resp)
        ok = numbers_equal(pred, gold)
        passed += int(ok)
        items.append({"i": i, "ok": bool(ok), "wall_s": meta["wall_s"], "gen_tokens": meta["gen_tokens"], "tok_s": meta["tok_s"]})
        print(f"    [gsm  {i+1}/{total}] {'PASS' if ok else 'FAIL'} pred={pred} gold={gold} tok={meta['gen_tokens']} tok/s={meta['tok_s']:.1f}", flush=True)
    res = _suite_result("gsm8k", passed, total, items)
    print(f"  [{label}] GSM8K:                {passed}/{total} ({res['acc']*100:.1f}%)", flush=True)
    return res


def suite_math500(gen, label: str, n: int) -> dict[str, Any]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    total = min(n, len(ds))
    examples = [ds[i] for i in range(total)]
    prompts = [
        f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{ex['problem']}"
        for ex in examples
    ]
    passed = 0
    items: list[dict[str, Any]] = []
    for i, (resp, meta) in enumerate(gen(prompts, MAX_NEW_TOKENS["math500"])):
        ex = examples[i]
        pred = extract_boxed(resp) or extract_last_number(resp)
        ok = math_equal(pred, ex["answer"])
        passed += int(ok)
        items.append({"i": i, "ok": bool(ok), "wall_s": meta["wall_s"], "gen_tokens": meta["gen_tokens"], "tok_s": meta["tok_s"]})
        print(f"    [math {i+1}/{total}] {'PASS' if ok else 'FAIL'} pred={pred} gold={ex['answer']} tok={meta['gen_tokens']} tok/s={meta['tok_s']:.1f}", flush=True)
    res = _suite_result("math500", passed, total, items)
    print(f"  [{label}] MATH-500:             {passed}/{total} ({res['acc']*100:.1f}%)", flush=True)
    return res


def suite_gpqa(gen, label: str, n: int) -> dict[str, Any]:
    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    if len(ds) > 0:
        print(f"    [gpqa] dataset keys: {list(ds[0].keys())}", flush=True)
    total = min(n, len(ds))
    examples = [ds[i] for i in range(total)]
    prompts: list[str] = []
    ctx: list[tuple[list[str], str]] = []  # (options, valid letters)
    for ex in examples:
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
        prompts.append(prompt)
        ctx.append((options, valid))
    passed = 0
    items: list[dict[str, Any]] = []
    for i, (resp, meta) in enumerate(gen(prompts, MAX_NEW_TOKENS["gpqa_diamond"])):
        ex = examples[i]
        options, valid = ctx[i]
        pred = extract_choice_letter(resp, valid)
        gold = gpqa_gold_letter(ex["answer"], options)
        ok = pred is not None and gold is not None and pred == gold
        passed += int(ok)
        items.append({"i": i, "ok": bool(ok), "wall_s": meta["wall_s"], "gen_tokens": meta["gen_tokens"], "tok_s": meta["tok_s"]})
        print(f"    [gpqa {i+1}/{total}] {'PASS' if ok else 'FAIL'} pred={pred} gold={ex['answer']} tok={meta['gen_tokens']} tok/s={meta['tok_s']:.1f}", flush=True)
    res = _suite_result("gpqa_diamond", passed, total, items)
    print(f"  [{label}] GPQA-Diamond:         {passed}/{total} ({res['acc']*100:.1f}%)", flush=True)
    return res


def suite_mmlu_pro(gen, label: str, n: int) -> dict[str, Any]:
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    total = min(n, len(ds))
    examples = [ds[i] for i in range(total)]
    prompts: list[str] = []
    valids: list[str] = []
    for ex in examples:
        opts = "\n".join(f"{chr(65 + j)}) {opt}" for j, opt in enumerate(ex["options"]))
        valid = "".join(chr(65 + j) for j in range(len(ex["options"])))
        prompts.append(
            f"{ex['question']}\n\n{opts}\n\n"
            f"Reason carefully and end your response with `Answer: X` where X is one of {valid}."
        )
        valids.append(valid)
    passed = 0
    items: list[dict[str, Any]] = []
    for i, (resp, meta) in enumerate(gen(prompts, MAX_NEW_TOKENS["mmlu_pro"])):
        ex = examples[i]
        pred = extract_choice_letter(resp, valids[i])
        ok = pred == ex["answer"].strip().upper()
        passed += int(ok)
        items.append({"i": i, "ok": bool(ok), "wall_s": meta["wall_s"], "gen_tokens": meta["gen_tokens"], "tok_s": meta["tok_s"]})
        print(f"    [mpro {i+1}/{total}] {'PASS' if ok else 'FAIL'} pred={pred} gold={ex['answer']} tok={meta['gen_tokens']} tok/s={meta['tok_s']:.1f}", flush=True)
    res = _suite_result("mmlu_pro", passed, total, items)
    print(f"  [{label}] MMLU-Pro:             {passed}/{total} ({res['acc']*100:.1f}%)", flush=True)
    return res


# ---------------------------------------------------------------------------
# Model loading / main loop
# ---------------------------------------------------------------------------

def ensure_bitsandbytes() -> tuple[bool, str]:
    """Kaggle's image ships an old/absent bitsandbytes; 4-bit loads need >=0.46.1."""
    import importlib

    def _ok() -> tuple[bool, str]:
        try:
            import bitsandbytes

            ver = tuple(int(x) for x in bitsandbytes.__version__.split(".")[:3] if x.isdigit())
            return (ver >= (0, 46, 1), bitsandbytes.__version__)
        except Exception as e:
            return (False, repr(e))

    ok, ver = _ok()
    if ok:
        return True, ver
    print(f"  bitsandbytes {ver} unsuitable; pip installing >=0.46.1 ...", flush=True)
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-U", "--quiet", "bitsandbytes>=0.46.1"],
            capture_output=True,
            text=True,
            timeout=900,
        )
        if r.returncode != 0:
            return False, f"pip failed: {r.stderr.strip()[-300:]}"
        importlib.invalidate_caches()
        ok, ver = _ok()
        return ok, ver
    except Exception as e:
        return False, repr(e)


def load_model(model_id: str):
    import torch
    import transformers
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import traceback
    # v25: gpus=0, CPU-RAM OOM-kill at shard 16. Probe CUDA thoroughly and
    # fail fast (probe info in __diag__) instead of burning 12 min streaming
    # shards into RAM.
    _probe: dict[str, Any] = {}
    try:
        _probe["torch"] = torch.__version__
        _probe["torch_cuda"] = torch.version.cuda
        _probe["cuda_available"] = bool(torch.cuda.is_available())
        _probe["cuda_count"] = torch.cuda.device_count()
        _probe["cuda_names"] = [torch.cuda.get_device_name(_i) for _i in range(torch.cuda.device_count())]
    except Exception as _pe:
        _probe["cuda_error"] = repr(_pe)
    _probe["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        _probe["dev_nvidia"] = sorted(os.listdir("/dev")) and [x for x in sorted(os.listdir("/dev")) if x.startswith("nvidia")]
    except Exception as _pe2:
        _probe["dev_nvidia_error"] = repr(_pe2)
    try:
        _smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        _probe["nvidia_smi_L"] = ((_smi.stdout or "") + (_smi.stderr or ""))[:500]
        _probe["nvidia_smi_rc"] = _smi.returncode
    except Exception as _pe3:
        _probe["nvidia_smi_error"] = repr(_pe3)
    try:
        with open("/proc/meminfo") as _mf:
            _probe["meminfo_head"] = "".join(_mf.readlines()[:3]).replace("\n", " ")
    except Exception:
        pass
    RESULTS["__diag__"]["cuda_probe"] = _probe
    print(f"  [cuda-probe] {json.dumps(_probe)[:1200]}", flush=True)
    try:
        write_results()
    except Exception:
        pass
    if not _probe.get("cuda_available"):
        raise RuntimeError(f"CUDA unavailable, aborting before shard stream: {_probe}")
    # Kaggle: os.open() of the pre-created hub lock file fails EROFS (v10/v11);
    # HF_HUB_DISABLE_FILE_LOCK unsupported in this hub version. Single-process
    # kernel needs no locks — no-op WeakFileLock in file_download's namespace.
    try:
        import huggingface_hub.file_download as _fd_mod

        class _NoLock:
            def __init__(self, *a: Any, **k: Any) -> None:
                pass

            def __enter__(self) -> "_NoLock":
                return self

            def __exit__(self, *a: Any) -> bool:
                return False

        _fd_mod.WeakFileLock = _NoLock  # type: ignore[attr-defined]
    except Exception as _e:
        print(f"  [load] WeakFileLock patch skipped: {_e!r}", flush=True)
    # v22: incremental shard loading. Every bulk-staging route hits a Kaggle
    # wall: hub cache EROFS (v10-13), 59 GB single-mount curl death rc23
    # (v14/v20/v21, split mounts share one overlay quota), /kaggle/working
    # 20 GiB quota (v8 ENOSPC). Instead: curl ONE shard (~2-4 GB) to /tmp,
    # quantize-load it into a meta model, delete it, repeat. Peak disk =
    # one shard. Meta model + manual bnb Linear4bit replacement (stable
    # API across transformers versions; from_config(quantization_config)
    # is rejected in v5, verified locally).
    import gc as _gc

    _local_dir = "/kaggle/working/hf_model_" + model_id.replace("/", "_")
    try:
        import urllib.request as _urlreq

        _tree = json.loads(_urlreq.urlopen(f"https://huggingface.co/api/models/{model_id}/tree/main?recursive=true", timeout=120).read())
        _files = [t["path"] for t in _tree if t.get("type") == "file" and not t["path"].lower().startswith(("readme", "assets/")) and not t["path"].lower().endswith((".md", ".png", ".jpg", ".svg", ".lock"))]
        _shards = sorted(p for p in _files if p.endswith(".safetensors"))
        os.makedirs(_local_dir, exist_ok=True)
        for _i, _rel in enumerate(_files):
            if _rel.endswith(".safetensors"):
                continue
            _dst = os.path.join(_local_dir, _rel)
            os.makedirs(os.path.dirname(_dst), exist_ok=True)
            _url = f"https://huggingface.co/{model_id}/resolve/main/{_rel}"
            _r = subprocess.run(["curl", "-fsSL", "-C", "-", "--retry", "3", "--retry-delay", "5", "-o", _dst, _url], capture_output=True, text=True, timeout=600)
            if _r.returncode != 0:
                raise RuntimeError(f"curl small file failed {_rel}: {_r.stderr[-300:]}")
            print(f"  [dl-small {_i + 1}/{len(_files)}] {_rel}", flush=True)
        print(f"  [load] {len(_shards)} shards to stream, config at {_local_dir}", flush=True)
        model_id_orig = model_id
        model_id = _local_dir
    except Exception:
        RESULTS["__diag__"]["curl_tb"] = traceback.format_exc()
        print("  [load] curl config staging failed:", flush=True)
        print(traceback.format_exc()[-1800:], flush=True)
        try:
            write_results()
        except Exception:
            pass
        raise
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    except Exception:
        RESULTS["__diag__"]["tokenizer_tb"] = traceback.format_exc()
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    _diag_load: dict[str, Any] = {"shards": len(_shards), "tried": []}
    RESULTS["__diag__"]["loader_v22"] = _diag_load
    try:
        from accelerate import init_empty_weights, load_checkpoint_in_model
        from accelerate.utils.modeling import infer_auto_device_map
        import bitsandbytes as _bnb_lib
    except Exception:
        RESULTS["__diag__"]["loader_import_tb"] = traceback.format_exc()
        raise RuntimeError("accelerate/safetensors/bnb import failed:\n" + traceback.format_exc()[-2000:])
    from transformers import AutoConfig

    _config = AutoConfig.from_pretrained(model_id)
    classes = []
    for name in ("AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModel"):
        cls = getattr(transformers, name, None)
        if cls is not None and cls not in classes:
            classes.append(cls)

    def _replace_linears_4bit(_model: Any) -> int:
        _n = 0
        for _pname, _parent in list(_model.named_modules()):
            _plow = _pname.lower()
            if any(_s in _plow for _s in ("embed", "lm_head", "vision", "projector")):
                continue
            for _cname, _child in list(_parent.named_children()):
                if type(_child) is torch.nn.Linear:
                    with torch.device("meta"):
                        _new = _bnb_lib.nn.Linear4bit(
                            _child.in_features,
                            _child.out_features,
                            bias=_child.bias is not None,
                            compute_dtype=torch.float16,
                            quant_type="nf4",
                            compress_statistics=True,
                        )
                    setattr(_parent, _cname, _new)
                    _n += 1
        return _n

    def _build_device_map(_model: Any) -> dict[str, Any]:
        _n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        _diag_load["cuda_count"] = _n_gpu
        _diag_load["cuda_names"] = [torch.cuda.get_device_name(_i) for _i in range(_n_gpu)]
        _layers_prefix: str | None = None
        _n_layers = 0
        _mlists: list[str] = []
        for _fname, _mod in _model.named_modules():
            if isinstance(_mod, torch.nn.ModuleList) and len(_mod) >= 4:
                _mlists.append(f"{_fname}({len(_mod)},{type(_mod[0]).__name__})")
                if _layers_prefix is None and "layer" in type(_mod[0]).__name__.lower():
                    _layers_prefix = _fname
                    _n_layers = len(_mod)
        _diag_load["modulelists"] = _mlists
        _diag_load["layers_prefix"] = _layers_prefix
        _diag_load["n_layers"] = _n_layers
        # v29: infer_auto_device_map disk-offloads submodules at 13GiB caps
        # (v28: ValueError offload_folder required) -> manual layer split below.
        _base = "cuda:0" if _n_gpu else "cpu"
        _dm2: dict[str, Any] = {"": _base}
        if _layers_prefix:
            for _li in range(_n_layers):
                if _n_gpu >= 2:
                    _dm2[f"{_layers_prefix}.{_li}"] = "cuda:0" if _li < int(_n_layers * 0.35) else "cuda:1"
                elif _n_gpu == 1:
                    _dm2[f"{_layers_prefix}.{_li}"] = "cuda:0" if _li < int(_n_layers * 0.55) else "cpu"
                else:
                    _dm2[f"{_layers_prefix}.{_li}"] = "cpu"
            _diag_load["device_map_via"] = f"manual-layers:{_layers_prefix}({_n_layers}) gpus={_n_gpu}"
        for _fname2, _mod2 in _model.named_modules():
            if _fname2.endswith("embed_tokens") and _n_gpu:
                _dm2[_fname2] = "cuda:0"
            if _fname2.endswith("lm_head") and _n_gpu == 1:
                _dm2[_fname2] = "cpu"
            if _n_gpu >= 2 and ("vision" in _fname2.lower() or "visual" in _fname2.lower()):
                _dm2[_fname2] = "cuda:1"
        return _dm2

    last_err: Exception | None = None
    last_tb = ""
    for cls in classes:
        for attn in ("sdpa", None):
            try:
                with init_empty_weights():
                    # Auto classes reject direct construction (v23 diag);
                    # from_config is the supported meta-instantiation path.
                    _make = getattr(cls, "from_config", None)
                    if _make is not None:
                        try:
                            _model = _make(_config, attn_implementation=attn) if attn else _make(_config)
                        except TypeError:
                            _model = _make(_config)
                    else:
                        try:
                            _model = cls(_config, attn_implementation=attn) if attn else cls(_config)
                        except TypeError:
                            _model = cls(_config)
                _n4 = _replace_linears_4bit(_model)
                _device_map = _build_device_map(_model)
                _diag_load["tried"].append({"cls": cls.__name__, "attn": attn, "linear4bit": _n4, "dm_keys": len(_device_map)})
                print(f"  [load] {cls.__name__} attn={attn!r}: {_n4} Linear4bit, device_map via {_diag_load.get('device_map_via')} ({len(_device_map)} keys)", flush=True)
                _loaded_keys = 0
                _one = "/tmp/hf_one_shard.safetensors"
                for _si, _rel in enumerate(_shards):
                    _url = f"https://huggingface.co/{model_id_orig}/resolve/main/{_rel}"
                    # v31: single fixed _one path; never resume onto a stale
                    # shard from a failed attempt (v30 SafetensorError cascade).
                    if os.path.exists(_one):
                        os.remove(_one)
                    _ok = False
                    for _attempt in range(4):
                        _r = subprocess.run(["curl", "-fsSL", "--retry", "3", "--retry-delay", "5", "-o", _one, _url], capture_output=True, text=True, timeout=3600)
                        if _r.returncode == 0 and os.path.exists(_one):
                            _ok = True
                            break
                        print(f"  [dl] {_rel} attempt {_attempt + 1} rc={_r.returncode}: {_r.stderr[-200:]}", flush=True)
                    if not _ok:
                        raise RuntimeError(f"curl shard failed after retries {_rel}: {_r.stderr[-500:]}")
                    from safetensors import safe_open as _safe_open

                    with _safe_open(_one, framework="pt") as _f:
                        _nkeys = len(list(_f.keys()))
                    load_checkpoint_in_model(_model, _one, device_map=_device_map, strict=False, offload_folder="/tmp/model_offload")
                    _loaded_keys += _nkeys
                    os.remove(_one)
                    _gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print(f"  [load-shard {_si + 1}/{len(_shards)}] {_rel} ok (keys so far {_loaded_keys})", flush=True)
                _model.tie_weights()
                _meta = [n for n, p in _model.named_parameters() if p.device.type == "meta"]
                _meta_buf = [n for n, b in _model.named_buffers() if b.device.type == "meta"]
                _diag_load["meta_params"] = _meta[:20]
                _diag_load["meta_param_count"] = len(_meta)
                _diag_load["meta_buffer_count"] = len(_meta_buf)
                _diag_load["loaded_keys"] = _loaded_keys
                if _meta:
                    raise RuntimeError(f"{len(_meta)} params still on meta after all shards (wrong class?): {_meta[:5]}")
                _model.eval()
                print(f"  [load] {model_id_orig} via {cls.__name__} attn={attn!r} ok: {_loaded_keys} keys, {_n4} Linear4bit, meta_buf={len(_meta_buf)}", flush=True)
                return _model, tokenizer
            except Exception as e:
                last_err = e
                last_tb = traceback.format_exc()
                _diag_load["tried"].append({"cls": cls.__name__, "attn": attn, "error": repr(e)[:300]})
                print(f"  [load] {model_id_orig} {cls.__name__} attn={attn!r} failed: {e!r}", flush=True)
                print(last_tb[-1800:], flush=True)
                try:
                    write_results()
                except Exception:
                    pass
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _gc.collect()
    raise RuntimeError(f"could not load {model_id_orig}:\n{last_tb[-2500:]}")


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    # Redirect every cache dir to /tmp: /kaggle/working is a 20 GiB quota mount
    # (v8 ENOSPC on the 70 GiB bf16 repo) and something still writes to a
    # read-only path under /root/.cache (v7+v9 EROFS). Write-probes below
    # pinpoint writable mounts; results persist via __diag__ even if stdout
    # log capture drops lines on fast-fail runs.
    _cache_env = {
        "HF_HOME": "/tmp/hf_cache",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor_cache",
        "HF_HUB_DISABLE_FILE_LOCK": "1",  # v10: EROFS opening existing .locks file; single-process kernel, no lock needed
        "XDG_CACHE_HOME": "/tmp/xdg_cache",
        "TORCH_HOME": "/tmp/torch_home",
        "TRITON_CACHE_DIR": "/tmp/triton_cache",
        "MPLCONFIGDIR": "/tmp/mpl_cache",
    }
    for _k, _v in _cache_env.items():
        os.environ[_k] = _v
    os.environ["HF_MODULES_CACHE"] = "/tmp/hf_cache/modules"
    sys.dont_write_bytecode = True
    _probes: dict[str, str] = {}
    for _p in ["/tmp/hf_cache", "/tmp/xdg_cache", "/tmp/torch_home", "/tmp/triton_cache", "/tmp/torchinductor_cache", "/tmp/hf_model_shards", "/root/hf_model_shards", "/root/.cache", "/root", "/tmp", "/kaggle/working"]:
        try:
            os.makedirs(_p, exist_ok=True)
            with open(os.path.join(_p, ".write_probe"), "w") as _f:
                _f.write("ok")
            os.remove(os.path.join(_p, ".write_probe"))
            _probes[_p] = "WRITABLE"
        except Exception as _e:
            _probes[_p] = repr(_e)
    print(f"  write probes: {_probes}", flush=True)
    RESULTS["__diag__"] = {"probes": _probes, "env": {k: os.environ.get(k) for k in [*_cache_env, "HF_MODULES_CACHE", "HOME"]}}
    try:
        write_results()
    except Exception:
        pass
    try:
        df = subprocess.run(["df", "-h", "/tmp", "/kaggle/working", "/root"], capture_output=True, text=True, timeout=30)
        print(f"  df:\n{df.stdout.strip()}", flush=True)
        RESULTS["__diag__"]["df"] = df.stdout.strip()
    except Exception as e:
        print(f"  df failed: {e!r}", flush=True)
    RESULTS["__diag__"]["mount_caps"] = "removed-v20"
    print(f"  mount caps: {RESULTS['__diag__']['mount_caps']}", flush=True)
    try:
        write_results()
    except Exception:
        pass

    print("=== Toolchain bootstrap ===", flush=True)
    rust_ok, rust_reason = ensure_rust()
    print(f"  rustc: ok={rust_ok} ({rust_reason})", flush=True)
    node_ok, node_reason = ensure_node()
    print(f"  node:  ok={node_ok} ({node_reason})", flush=True)
    print(f"  PATH={os.environ.get('PATH', '')[:200]}", flush=True)
    bnb_ok, bnb_ver = ensure_bitsandbytes()
    print(f"  bitsandbytes: ok={bnb_ok} ({bnb_ver})", flush=True)
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-U", "--quiet", "transformers>=4.57.0", "xgrammar"],
            capture_output=True, text=True, timeout=900,
        )
        print("  transformers: upgraded (>=4.57.0 requested; Qwen4 arch support)", flush=True)
    except Exception as e:
        print(f"  transformers upgrade failed (continuing): {e!r}", flush=True)

    suite_fns = ["multipl_e_rust", "multipl_e_ts", "swebench_verified_loc", "gsm8k", "math500", "gpqa_diamond", "mmlu_pro"]

    for model_id in MODELS:
        label = model_id
        print(f"\n=== Model: {model_id} ===", flush=True)
        RESULTS.setdefault(model_id, {})
        model = None
        tokenizer = None
        try:
            model, tokenizer = load_model(model_id)
            gen = make_generator(model, tokenizer)
            for suite in suite_fns:
                n = SUITE_SIZES[suite]
                try:
                    if suite == "multipl_e_rust":
                        res = suite_rust(gen, label, n, rust_ok, rust_reason)
                    elif suite == "multipl_e_ts":
                        res = suite_ts(gen, label, n)
                    elif suite == "swebench_verified_loc":
                        res = suite_swe(gen, label, n)
                    elif suite == "gsm8k":
                        res = suite_gsm8k(gen, label, n)
                    elif suite == "math500":
                        res = suite_math500(gen, label, n)
                    elif suite == "gpqa_diamond":
                        res = suite_gpqa(gen, label, n)
                    else:
                        res = suite_mmlu_pro(gen, label, n)
                except Exception as e:
                    # One suite (e.g. a gated/unreachable dataset) must not lose
                    # the model or the remaining suites.
                    print(f"  [{label}] {suite}: ERROR {e!r} -- recording skipped and continuing", flush=True)
                    res = _skipped_result(suite, n, repr(e))
                RESULTS[model_id][suite] = res
                write_results()
                print(f"    [results] wrote results.json after {suite}", flush=True)
        except Exception as e:
            print(f"  [{label}] MODEL FAILED: {e!r} -- continuing to next model", flush=True)
            if not RESULTS[model_id]:
                RESULTS["__diag__"]["model_tb"] = __import__("traceback").format_exc()
                RESULTS[model_id] = {"error": repr(e)}
            write_results()
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n=== SUMMARY ===", flush=True)
    for model_id in MODELS:
        entry = RESULTS.get(model_id, {})
        if "error" in entry:
            print(f"{model_id}: ERROR {entry['error']}", flush=True)
            continue
        for suite in suite_fns:
            r = entry.get(suite)
            if not r:
                print(f"{model_id}  {suite}: (missing)", flush=True)
            elif r.get("skipped"):
                print(f"{model_id}  {suite}: SKIPPED ({r.get('reason')})", flush=True)
            else:
                key = SCORE_KEY[suite]
                print(
                    f"{model_id}  {suite}: {r['passed']}/{r['total']} "
                    f"({r[key]*100:.1f}%) mean_tok_s={r.get('mean_tok_s', 0.0)}",
                    flush=True,
                )
    write_results()
    print(json.dumps(RESULTS, indent=2), flush=True)


if __name__ == "__main__":
    main()
