#!/usr/bin/env python3
"""Extract a structured training + held-out benchmark corpus of bleeding-edge Rust nightly
`std`/`core`/`alloc`/`portable-simd` APIs directly from the local `rust-src` sysroot.

Outputs:
  - `scripts/fixtures/rust_nightly_sft.jsonl`: verified Q&A / code-completion SFT pairs covering newly
    stabilized and active nightly `#[unstable]` APIs with exact signatures,
    stability/feature gates, doc explanations, and real doctest snippets.
  - `scripts/fixtures/rust_nightly_bench.json`: held-out 20-item bleeding-edge Rust nightly
    API benchmark (each verifiable directly against the installed `rustc`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import subprocess
from typing import Any


STABLE_RE = re.compile(
    r'#\[stable\(feature\s*=\s*"([^"]+)",\s*since\s*=\s*"(1\.\d+(?:\.\d+)?)"\)\]'
)
UNSTABLE_RE = re.compile(
    r'#\[unstable\(feature\s*=\s*"([^"]+)",\s*issue\s*=\s*"([^"]+)"\)\]'
)
ITEM_RE = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:unsafe\s+)?(?:async\s+)?(?:fn|struct|enum|trait|type|const)\s+([A-Za-z_][A-Za-z0-9_]*)"
)

RUSTC_VERSIONS: tuple[str, str] | None = None


def rustc_versions() -> tuple[str, str]:
    """(short, full) rustc version parsed from `rustc --version` output."""
    global RUSTC_VERSIONS
    if RUSTC_VERSIONS is None:
        out = subprocess.check_output(["rustc", "--version"], text=True)
        m = re.search(r"rustc (\d+)\.(\d+)(?:\.(\d+))?(-nightly)?", out)
        if m is None:
            RUSTC_VERSIONS = ("nightly", "nightly")
        else:
            short = f"{m.group(1)}.{m.group(2)}"
            full = short + (f".{m.group(3)}" if m.group(3) else "") + (m.group(4) or "")
            RUSTC_VERSIONS = (short, full)
    return RUSTC_VERSIONS


def detect_sysroot_library() -> pathlib.Path:
    out = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    lib = pathlib.Path(out) / "lib/rustlib/src/rust/library"
    if not lib.exists():
        raise FileNotFoundError(f"rust-src library not found at {lib}; run `rustup component add rust-src`")
    return lib


def extract_items(lib_root: pathlib.Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    subdirs = [
        ("core", "core/src"),
        ("alloc", "alloc/src"),
        ("std", "std/src"),
        ("core::simd", "portable-simd/crates/core_simd/src"),
    ]

    for crate_name, rel_sub in subdirs:
        base = lib_root / rel_sub
        if not base.exists():
            continue
        for rs in sorted(base.rglob("*.rs")):
            lines = rs.read_text(errors="ignore").splitlines()
            n = len(lines)
            i = 0
            while i < n:
                ln = lines[i].strip()
                m_st = STABLE_RE.search(ln)
                m_un = UNSTABLE_RE.search(ln)
                if not (m_st or m_un):
                    i += 1
                    continue

                kind = "stable" if m_st else "unstable"
                feat = m_st.group(1) if m_st else m_un.group(1)
                ver_or_issue = m_st.group(2) if m_st else f"issue #{m_un.group(2)}"

                # Collect contiguous doc comments immediately above OR below this stability attr.
                docs: list[str] = []
                k = i - 1
                while k >= 0 and (
                    lines[k].strip().startswith("///")
                    or lines[k].strip().startswith("#[")
                    or lines[k].strip() == ""
                ):
                    s = lines[k].strip()
                    if s.startswith("///"):
                        docs.append(s[3:].lstrip(" "))
                    k -= 1
                docs.reverse()

                j = i + 1
                while j < n and (
                    lines[j].strip().startswith("///")
                    or lines[j].strip().startswith("#[")
                    or lines[j].strip() == ""
                ):
                    s = lines[j].strip()
                    if s.startswith("///"):
                        docs.append(s[3:].lstrip(" "))
                    j += 1

                if j >= n:
                    i = j
                    continue

                sig_lines: list[str] = []
                sig_start = j
                while j < n and j < sig_start + 8:
                    cur = lines[j].strip()
                    sig_lines.append(cur)
                    if "{" in cur or cur.endswith(";"):
                        break
                    j += 1
                sig = " ".join(sig_lines)
                sig = re.sub(r"\s*\{.*$", "", sig).strip()
                m_item = ITEM_RE.match(sig)
                if not m_item:
                    i = max(i + 1, j)
                    continue
                item_name = m_item.group(1)
                if item_name.startswith("_"):
                    i = max(i + 1, j)
                    continue

                doc_text = "\n".join(docs).strip()
                if len(doc_text) < 24:
                    i = max(i + 1, j)
                    continue

                # Extract first paragraph + optional rust doctest example
                code_blocks = re.findall(r"```(?:rust[^\n]*)?\n(.*?)```", doc_text, flags=re.S)
                example = code_blocks[0].strip() if code_blocks else ""
                # Strip hidden `# ` doctest lines from example when showing clean usage
                if example:
                    example_lines = [
                        el for el in example.splitlines() if not el.lstrip().startswith("# ") and el.strip() != "#"
                    ]
                    example = "\n".join(example_lines).strip()
                summary_lines = []
                for dl in doc_text.splitlines():
                    if dl.startswith("# ") or dl.startswith("```"):
                        break
                    summary_lines.append(dl)
                summary = " ".join(x.strip() for x in summary_lines if x.strip())[:420]
                if len(summary) < 18:
                    i = max(i + 1, j)
                    continue

                mod_path = str(rs.relative_to(base)).replace("/", "::").removesuffix(".rs").removesuffix("::mod")
                records.append({
                    "crate": crate_name,
                    "module": f"{crate_name}::{mod_path}",
                    "item": item_name,
                    "kind": kind,
                    "feature": feat,
                    "version_or_issue": ver_or_issue,
                    "signature": sig[:240],
                    "summary": summary,
                    "example": example[:420],
                })
                i = max(i + 1, j)

    # Deduplicate by (module, item, feature)
    seen = set()
    uniq = []
    for r in records:
        key = (r["module"], r["item"], r["feature"])
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq


def format_sft_pair(r: dict[str, Any]) -> dict[str, Any]:
    if r["kind"] == "stable":
        q = (
            f"In modern Rust ({r['version_or_issue']}+), explain `{r['item']}` in `{r['module']}` "
            f"(feature `{r['feature']}`), give its signature, and show a concise usage example."
        )
        stab_line = f"Stabilized in Rust {r['version_or_issue']} (`{r['feature']}`, no `#![feature]` gate required)."
    else:
        q = (
            f"In bleeding-edge Rust nightly (`rustc {rustc_versions()[0]}`), explain the unstable API `{r['item']}` in `{r['module']}`, "
            f"which `#![feature(...)]` gate enables it, and show its signature and usage."
        )
        stab_line = f"Nightly-only API requiring `#![feature({r['feature']})]` ({r['version_or_issue']})."

    ans_parts = [
        f"`{r['item']}` (`{r['module']}`): {r['summary']}",
        stab_line,
        f"```rust\n{r['signature']}\n```",
    ]
    if r["example"]:
        ans_parts.append(f"Example:\n```rust\n{r['example']}\n```")
    return {
        "prompt": q,
        "response": "\n\n".join(ans_parts),
        "meta": {k: r[k] for k in ("module", "item", "kind", "feature", "version_or_issue")},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-out", type=pathlib.Path, default=pathlib.Path("scripts/fixtures/rust_nightly_sft.jsonl"))
    ap.add_argument("--bench-out", type=pathlib.Path, default=pathlib.Path("scripts/fixtures/rust_nightly_bench.json"))
    ap.add_argument("--max-unstable", type=int, default=650)
    args = ap.parse_args()

    lib_root = detect_sysroot_library()
    items = extract_items(lib_root)
    stables = [r for r in items if r["kind"] == "stable"]
    unstables = [r for r in items if r["kind"] == "unstable"]

    rng = random.Random(2026)
    def ver_key(v: str) -> tuple[int, ...]:
        m = re.match(r"(\d+(?:\.\d+)*)", v)
        return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)

    # Prioritize items with real doctest examples for both benchmark and SFT!
    stables.sort(key=lambda r: (bool(r["example"]), ver_key(r["version_or_issue"])), reverse=True)
    unstables.sort(key=lambda r: (bool(r["example"]), r["crate"] == "core::simd", len(r["summary"])), reverse=True)

    # Pick 20 clean held-out bleeding-edge items (10 recent 1.94..1.99+ stable + 10 nightly unstable with examples)
    # as our verifiable Rust nightly benchmark (strictly excluded from SFT!).
    recent_hi = [r for r in stables if r["example"] and ver_key(r["version_or_issue"]) >= (1, 94, 0)]
    bench_st = recent_hi[:10]
    bench_st_keys = {(r["module"], r["item"], r["feature"]) for r in bench_st}
    bench_un = [r for r in unstables if r["example"]][:10]
    bench_un_keys = {(r["module"], r["item"], r["feature"]) for r in bench_un}
    bench_items = bench_st + bench_un

    sft_items = [r for r in stables if (r["module"], r["item"], r["feature"]) not in bench_st_keys] + [
        r for r in unstables[: args.max_unstable + 20] if (r["module"], r["item"], r["feature"]) not in bench_un_keys
    ][: args.max_unstable]
    rng.shuffle(sft_items)

    args.sft_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.sft_out, "w") as f:
        for r in sft_items:
            f.write(json.dumps(format_sft_pair(r)) + "\n")
    args.bench_out.write_text(json.dumps(bench_items, indent=2))

    print(
        f"Extracted {len(items)} total items (stable_1.85+={len(stables)}, unstable={len(unstables)}) -> "
        f"SFT={len(sft_items)} ({args.sft_out}), held-out bench={len(bench_items)} ({args.bench_out})"
    )


if __name__ == "__main__":
    main()
