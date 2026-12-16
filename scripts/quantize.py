#!/usr/bin/env python3
"""Sequential layer-by-layer AWQ channel smoothing + Cholesky GPTQ INT4_G64 quantizer
for Qwen3.5-2B / Yowie-2B (zero runtime overhead: outputs exact yowie-engine INT4_G64
codes + full-f16 (scale, bias) groups + AWQ-folded F32 norms + BF16 in_proj_a/b).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer


def load_calibration_tokens(tokenizer, n_samples: int = 64, seq_len: int = 512) -> torch.Tensor:
    """Build diverse non-eval calibration corpus (Rust, TS, math/reasoning, prose)."""
    texts: list[str] = []

    repo_root = Path(__file__).resolve().parents[1]

    # 1. Local MPS corpus (general prose, code, math reasoning)
    mps_path = repo_root / "scripts/fixtures/mps_corpus.json"
    if mps_path.exists():
        rows = json.loads(mps_path.read_text())
        for r in rows:
            if isinstance(r, dict):
                t = r.get("text") or r.get("prompt", "") + "\n" + r.get("response", "")
                if len(t) > 120:
                    texts.append(t)
            elif isinstance(r, str) and len(r) > 120:
                texts.append(r)

    # 2. Local Rust nightly SFT (bleeding-edge Rust idioms & std/core/alloc)
    rust_path = repo_root / "scripts/fixtures/rust_nightly_sft.jsonl"
    if rust_path.exists():
        for line in rust_path.read_text().splitlines()[:120]:
            try:
                obj = json.loads(line)
                msgs = obj.get("messages")
                if msgs:
                    t = "\n".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs)
                    texts.append(t)
                elif "prompt" in obj and "completion" in obj:
                    texts.append(f"<|im_start|>user\n{obj['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\nLet's solve this step by step.\n</think>\n\n{obj['completion']}<|im_end|>")
            except Exception:
                pass

    # 3. Repository Rust & Metal source files (real Rust + Metal idioms, never benchmark prompts!)
    repo = repo_root
    for p in list(repo.glob("crates/engine/src/*.rs"))[:10] + list(repo.glob("shaders/*.metal"))[:4]:
        src = p.read_text(errors="ignore")
        for off in range(0, min(len(src), 12000), 3000):
            chunk = src[off : off + 3000]
            if len(chunk) > 400:
                texts.append(f"<|im_start|>user\nExplain and optimize this code:\n```rust\n{chunk}\n```<|im_end|>\n<|im_start|>assistant\n<think>\nLet's inspect the hot loops and memory layout carefully.\n</think>\n\nThe implementation handles...")

    if len(texts) == 0:
        raise SystemExit(
            "Calibration corpus is empty: no source texts were found. "
            "Populate scripts/fixtures/mps_corpus.json / rust_nightly_sft.jsonl or ensure repo source files exist."
        )
    # Interleave evenly across sources and pack into fixed `seq_len` chunks
    rng = np.random.default_rng(42)
    order = rng.permutation(len(texts))
    all_ids: list[int] = []
    need = n_samples * seq_len
    for idx in order:
        ids = tokenizer.encode(texts[int(idx)], add_special_tokens=False)
        if len(ids) >= 64:
            all_ids.extend(ids[: seq_len * 2])
        if len(all_ids) >= need:
            break
    if len(all_ids) == 0:
        raise SystemExit(
            "Calibration corpus produced no usable tokens: every source text was too short to tokenize."
        )
    if len(all_ids) < need:
        all_ids = (all_ids * ((need // max(len(all_ids), 1)) + 1))[:need]
    arr = torch.tensor(all_ids[:need], dtype=torch.long).view(n_samples, seq_len)
    print(f"[calib] Built {n_samples}x{seq_len} = {need:,} tokens from {len(texts)} source docs")
    return arr


@torch.no_grad()
def fit_group_int4_f16(block: torch.Tensor, clips=(1.0, 0.96, 0.92, 0.88)) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit L2-optimal full-f16 (scale, bias) for a [rows, 64] block via clipping search + 2-iter LSQ.
    Returns (scale_f16 [rows], bias_f16 [rows], q_codes_uint8 [rows, 64]).
    """
    # block: [R, 64] float32 on device
    R, G = block.shape
    mn = block.amin(dim=1, keepdim=True)
    mx = block.amax(dim=1, keepdim=True)
    mid = 0.5 * (mn + mx)
    half_span = 0.5 * (mx - mn)

    best_err = torch.full((R,), float("inf"), device=block.device, dtype=torch.float32)
    best_s = torch.zeros((R,), device=block.device, dtype=torch.float16)
    best_b = mn.squeeze(1).to(torch.float16)

    for clip in clips:
        b = mid - clip * half_span
        s = (2.0 * clip * half_span) / 15.0
        for _ in range(2):
            inv = torch.where(s > 1e-12, 1.0 / s.clamp(min=1e-12), torch.zeros_like(s))
            q = ((block - b) * inv).round().clamp(0.0, 15.0)
            sq = q.sum(dim=1, keepdim=True)
            sq2 = (q * q).sum(dim=1, keepdim=True)
            sx = block.sum(dim=1, keepdim=True)
            sqx = (q * block).sum(dim=1, keepdim=True)
            det = float(G) * sq2 - sq * sq
            valid = det > 1e-10
            new_s = torch.where(valid, (float(G) * sqx - sq * sx) / det.clamp(min=1e-10), s)
            new_b = torch.where(valid, (sx - new_s * sq) / float(G), b)
            ok = valid & torch.isfinite(new_s) & torch.isfinite(new_b) & (new_s >= 0.0)
            s = torch.where(ok, new_s, s)
            b = torch.where(ok, new_b, b)

        s_f16 = s.squeeze(1).to(torch.float16)
        b_f16 = b.squeeze(1).to(torch.float16)
        sc = s_f16.float().unsqueeze(1)
        bs = b_f16.float().unsqueeze(1)
        inv = torch.where(sc > 0.0, 1.0 / sc.clamp(min=1e-12), torch.zeros_like(sc))
        q = ((block - bs) * inv).round().clamp(0.0, 15.0)
        err = ((block - (q * sc + bs)) ** 2).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s_f16, best_s)
        best_b = torch.where(better, b_f16, best_b)

    sc = best_s.float().unsqueeze(1)
    bs = best_b.float().unsqueeze(1)
    inv = torch.where(sc > 0.0, 1.0 / sc.clamp(min=1e-12), torch.zeros_like(sc))
    q_final = ((block - bs) * inv).round().clamp(0.0, 15.0).to(torch.uint8)
    return best_s, best_b, q_final


@torch.no_grad()
def fake_quant_int4_g64(w: torch.Tensor) -> torch.Tensor:
    """Fast group-64 fake quantization for AWQ alpha search (full f16 scale/bias)."""
    R, C = w.shape
    g = w.view(R, C // 64, 64)
    mn = g.amin(dim=2, keepdim=True)
    mx = g.amax(dim=2, keepdim=True)
    # 0.96 slight clip approximates LSQ well for fast alpha selection
    mid = 0.5 * (mn + mx)
    hs = 0.48 * (mx - mn)
    b = (mid - hs).to(torch.float16).float()
    s = ((2.0 * hs) / 15.0).to(torch.float16).float()
    inv = torch.where(s > 0.0, 1.0 / s.clamp(min=1e-12), torch.zeros_like(s))
    q = ((g - b) * inv).round().clamp(0.0, 15.0)
    return (q * s + b).view(R, C)


@torch.no_grad()
def awq_search_input_scales(
    x_sample: torch.Tensor,
    weights: list[torch.Tensor],
    alphas=(0.0, 0.2, 0.35, 0.5, 0.65, 0.8),
) -> torch.Tensor:
    """Find per-input-channel AWQ scale s [C] minimizing sum_m ||(X/s)(W_m*s - Q(W_m*s))^T||^2."""
    # x_sample: [M, C] float32 on device
    x_rms = x_sample.pow(2).mean(dim=0).sqrt().clamp(min=1e-4)
    best_loss = float("inf")
    best_s = torch.ones_like(x_rms)
    for alpha in alphas:
        if alpha == 0.0:
            s = torch.ones_like(x_rms)
        else:
            s = x_rms.pow(alpha)
            s = s / (s.max() * s.min()).sqrt().clamp(min=1e-6)
            s = s.clamp(0.1, 10.0)
        xs = x_sample / s.unsqueeze(0)
        loss = 0.0
        for w in weights:
            ws = w * s.unsqueeze(0)
            wq = fake_quant_int4_g64(ws)
            diff = xs @ (ws - wq).T
            loss += float(diff.pow(2).mean().item())
        if loss < best_loss:
            best_loss = loss
            best_s = s
    return best_s


@torch.no_grad()
def awq_search_up_down_scales(
    x_mlp: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    alphas=(0.0, 0.2, 0.35, 0.5, 0.65, 0.8),
) -> torch.Tensor:
    """Find per-intermediate-channel AWQ scale s [FFN] folding 1/s into up_proj rows and s into down_proj cols."""
    # x_mlp: [M, 2048]
    g_act = F.silu(x_mlp @ w_gate.T)
    u_act = x_mlp @ w_up.T
    h_ref = g_act * u_act  # [M, 6144]
    y_ref = h_ref @ w_down.T  # [M, 2048]
    h_rms = h_ref.pow(2).mean(dim=0).sqrt().clamp(min=1e-4)

    best_loss = float("inf")
    best_s = torch.ones_like(h_rms)
    for alpha in alphas:
        if alpha == 0.0:
            s = torch.ones_like(h_rms)
        else:
            s = h_rms.pow(alpha)
            s = s / (s.max() * s.min()).sqrt().clamp(min=1e-6)
            s = s.clamp(0.1, 10.0)
        # Quantize BOTH scaled up_proj and scaled down_proj to capture full tradeoff!
        w_up_q = fake_quant_int4_g64(w_up / s.unsqueeze(1))
        w_down_q = fake_quant_int4_g64(w_down * s.unsqueeze(0))
        y_q = (g_act * (x_mlp @ w_up_q.T)) @ w_down_q.T
        loss = float((y_ref - y_q).pow(2).mean().item())
        if loss < best_loss:
            best_loss = loss
            best_s = s
    return best_s


@torch.no_grad()
def gptq_quantize_int4_g64(
    w_cpu: torch.Tensor,
    H_cpu: torch.Tensor,
    device: torch.device,
    damp_percent: float = 0.01,
    row_chunk: int = 16384,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Exact Cholesky GPTQ for INT4_G64 (blocksize=64 aligned with group size 64, full f16 scale/bias).
    Returns:
      - w_dequant [R, C] float32 on CPU
      - codes_u8  [R, C // 2] uint8 (yowie-engine packed nibbles: c0 | (c1 << 4))
      - groups_u8 [R, (C // 64) * 4] uint8 (yowie-engine little-endian half2(scale, bias))
    """
    R, C = w_cpu.shape
    assert C % 64 == 0
    num_groups = C // 64

    # Cholesky on CPU float64 for rock-solid numerical stability (2048x2048 takes ~20ms!)
    H = H_cpu.to(torch.float64)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    mean_diag = float(torch.diag(H).mean().item())
    if mean_diag <= 0.0:
        mean_diag = 1.0

    H_inv_u = None
    for damp_mul in (damp_percent, 0.05, 0.1, 0.5, 1.0):
        try:
            Hd = H.clone()
            idx = torch.arange(C)
            Hd[idx, idx] += damp_mul * mean_diag
            L = torch.linalg.cholesky(Hd)
            H_inv = torch.cholesky_inverse(L)
            H_inv_u = torch.linalg.cholesky(H_inv, upper=True).to(device=device, dtype=torch.float32)
            break
        except Exception:
            continue
    assert H_inv_u is not None, "Cholesky failed even at damp=1.0"

    w_deq_out = torch.empty((R, C), dtype=torch.float32)
    codes_out = np.empty((R, C // 2), dtype=np.uint8)
    groups_out = np.empty((R, num_groups, 2), dtype=np.float16)

    for r0 in range(0, R, row_chunk):
        r1 = min(r0 + row_chunk, R)
        W = w_cpu[r0:r1].to(device=device, dtype=torch.float32).clone()
        W[:, dead.to(device)] = 0.0
        Q_chunk = torch.empty_like(W)
        codes_chunk = torch.empty((r1 - r0, C), device=device, dtype=torch.uint8)
        scales_chunk = torch.empty((r1 - r0, num_groups), device=device, dtype=torch.float16)
        biases_chunk = torch.empty((r1 - r0, num_groups), device=device, dtype=torch.float16)

        for g in range(num_groups):
            c0 = g * 64
            c1 = c0 + 64
            W_blk = W[:, c0:c1].clone()
            H_blk = H_inv_u[c0:c1, c0:c1]

            # Fit full-f16 (scale, bias) on error-compensated group block
            s_f16, b_f16, _ = fit_group_int4_f16(W_blk)
            scales_chunk[:, g] = s_f16
            biases_chunk[:, g] = b_f16
            sc = s_f16.float()
            bs = b_f16.float()
            inv = torch.where(sc > 0.0, 1.0 / sc.clamp(min=1e-12), torch.zeros_like(sc))

            Err_blk = torch.zeros_like(W_blk)
            Q_blk = torch.empty_like(W_blk)
            for j in range(64):
                wj = W_blk[:, j]
                d = H_blk[j, j]
                qj_code = ((wj - bs) * inv).round().clamp(0.0, 15.0)
                qj = qj_code * sc + bs
                codes_chunk[:, c0 + j] = qj_code.to(torch.uint8)
                Q_blk[:, j] = qj
                err = (wj - qj) / d
                Err_blk[:, j] = err
                if j + 1 < 64:
                    W_blk[:, j + 1 :] -= err.unsqueeze(1) * H_blk[j, j + 1 :].unsqueeze(0)

            Q_chunk[:, c0:c1] = Q_blk
            if c1 < C:
                W[:, c1:] -= Err_blk @ H_inv_u[c0:c1, c1:]

        w_deq_out[r0:r1] = Q_chunk.cpu()
        c_np = codes_chunk.cpu().numpy()
        codes_out[r0:r1] = (c_np[:, 0::2] & 0x0F) | ((c_np[:, 1::2] & 0x0F) << 4)
        groups_out[r0:r1, :, 0] = scales_chunk.cpu().numpy()
        groups_out[r0:r1, :, 1] = biases_chunk.cpu().numpy()

    return w_deq_out, codes_out, groups_out.view(np.uint8).reshape(R, num_groups * 4)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="HF Qwen3.5-2B checkpoint dir")
    ap.add_argument("--out", required=True, help="Output prequant .safetensors path")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--quant-embed", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[awq-gptq] Loading {args.src} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.src)
    model = AutoModelForImageTextToText.from_pretrained(
        args.src, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    model.eval()
    lm = model.model.language_model

    calib_ids = load_calibration_tokens(tokenizer, args.samples, args.seq_len)
    N_seq, S = calib_ids.shape
    N_tok = N_seq * S
    bs = args.batch_size

    # Precompute position_ids & rotary embeddings once for shape [bs, S]
    pos_1d = torch.arange(S, dtype=torch.long, device=device).unsqueeze(0).expand(bs, -1)
    pos_3d = pos_1d.unsqueeze(0).expand(3, -1, -1)  # MRoPE [3, bs, S]
    rotary = lm.rotary_emb.to(device)
    cos_b, sin_b = rotary(torch.zeros((bs, S, 2048), dtype=torch.bfloat16, device=device), pos_3d)
    # Causal mask for full-attention layers: [bs, 1, S, S] float32/bf16 (0 on allowed, -inf on masked)
    causal = torch.triu(torch.full((S, S), float("-inf"), dtype=torch.bfloat16, device=device), diagonal=1)
    causal = causal.view(1, 1, S, S)

    # Initial hidden states on CPU [N_seq, S, 2048] bf16
    emb_w = lm.embed_tokens.weight.detach()
    H_states = emb_w[calib_ids].clone()  # [N_seq, S, 2048] bf16

    out_tensors: dict[str, torch.Tensor] = {}

    def store_int4(name: str, codes_np: np.ndarray, groups_np: np.ndarray) -> None:
        out_tensors[f"{name}.codes"] = torch.from_numpy(codes_np.copy())
        out_tensors[f"{name}.groups"] = torch.from_numpy(groups_np.copy())

    for l_idx, layer in enumerate(lm.layers):
        lt0 = time.time()
        prefix = f"model.language_model.layers.{l_idx}"
        layer = layer.to(device)
        is_full = hasattr(layer, "self_attn") and layer.self_attn is not None

        # ---- 1. Collect input_layernorm outputs X_in ----
        X_in_chunks = []
        H_in = torch.zeros((2048, 2048), dtype=torch.float64)
        for b0 in range(0, N_seq, bs):
            h = H_states[b0 : b0 + bs].to(device)
            xn = layer.input_layernorm(h).float().reshape(-1, 2048)
            H_in += (xn.T @ xn).cpu().double()
            X_in_chunks.append(xn[::8].cpu())  # subsample for fast AWQ grid search
        H_in *= 2.0 / N_tok
        X_in_sub = torch.cat(X_in_chunks, dim=0).to(device)

        if is_full:
            attn = layer.self_attn
            w_list = [attn.q_proj.weight.float(), attn.k_proj.weight.float(), attn.v_proj.weight.float()]
            s_in = awq_search_input_scales(X_in_sub, w_list)
            # Fold 1/s_in into input_layernorm (zero-centered 1 + w)
            g_new = (1.0 + layer.input_layernorm.weight.float()) / s_in
            layer.input_layernorm.weight.copy_((g_new - 1.0).to(torch.bfloat16))
            out_tensors[f"{prefix}.input_layernorm.weight"] = g_new.cpu().float()

            H_in_s = (H_in / s_in.cpu().double().unsqueeze(0)) / s_in.cpu().double().unsqueeze(1)
            for pname in ("q_proj", "k_proj", "v_proj"):
                mod = getattr(attn, pname)
                w_s = (mod.weight.float() * s_in.unsqueeze(0)).cpu()
                w_q, codes, groups = gptq_quantize_int4_g64(w_s, H_in_s, device)
                mod.weight.copy_(w_q.to(device=device, dtype=torch.bfloat16))
                store_int4(f"{prefix}.self_attn.{pname}.weight", codes, groups)

            # Collect pre-o_proj activations through quantized q/k/v!
            H_o = torch.zeros((2048, 2048), dtype=torch.float64)
            o_inputs = []
            hook = attn.o_proj.register_forward_pre_hook(lambda _m, inp: o_inputs.append(inp[0].detach().float().reshape(-1, 2048)))
            for b0 in range(0, N_seq, bs):
                h = H_states[b0 : b0 + bs].to(device)
                xn = layer.input_layernorm(h)
                _ = attn(xn, position_embeddings=(cos_b, sin_b), attention_mask=causal)
                xo = o_inputs.pop()
                H_o += (xo.T @ xo).cpu().double()
            hook.remove()
            H_o *= 2.0 / N_tok
            w_o_q, codes, groups = gptq_quantize_int4_g64(attn.o_proj.weight.float().cpu(), H_o, device)
            attn.o_proj.weight.copy_(w_o_q.to(device=device, dtype=torch.bfloat16))
            store_int4(f"{prefix}.self_attn.o_proj.weight", codes, groups)
        else:
            gdn = layer.linear_attn
            w_list = [gdn.in_proj_qkv.weight.float(), gdn.in_proj_z.weight.float()]
            s_in = awq_search_input_scales(X_in_sub, w_list)
            g_new = (1.0 + layer.input_layernorm.weight.float()) / s_in
            layer.input_layernorm.weight.copy_((g_new - 1.0).to(torch.bfloat16))
            out_tensors[f"{prefix}.input_layernorm.weight"] = g_new.cpu().float()

            # Scale BF16 in_proj_a & in_proj_b by s_in too (exact identity!)
            for ab in ("in_proj_a", "in_proj_b"):
                mod = getattr(gdn, ab)
                w_ab = (mod.weight.float() * s_in.unsqueeze(0)).to(torch.bfloat16)
                mod.weight.copy_(w_ab)
                out_tensors[f"{prefix}.linear_attn.{ab}.weight"] = w_ab.cpu()

            H_in_s = (H_in / s_in.cpu().double().unsqueeze(0)) / s_in.cpu().double().unsqueeze(1)
            for pname in ("in_proj_qkv", "in_proj_z"):
                mod = getattr(gdn, pname)
                w_s = (mod.weight.float() * s_in.unsqueeze(0)).cpu()
                w_q, codes, groups = gptq_quantize_int4_g64(w_s, H_in_s, device)
                mod.weight.copy_(w_q.to(device=device, dtype=torch.bfloat16))
                store_int4(f"{prefix}.linear_attn.{pname}.weight", codes, groups)

            # Collect pre-out_proj activations through quantized GDN mixer!
            H_o = torch.zeros((2048, 2048), dtype=torch.float64)
            X_o_chunks = []
            o_inputs = []
            hook = gdn.out_proj.register_forward_pre_hook(lambda _m, inp: o_inputs.append(inp[0].detach().float().reshape(-1, 2048)))
            for b0 in range(0, N_seq, bs):
                h = H_states[b0 : b0 + bs].to(device)
                xn = layer.input_layernorm(h)
                _ = gdn(xn)
                xo = o_inputs.pop()
                H_o += (xo.T @ xo).cpu().double()
                X_o_chunks.append(xo[::8].cpu())
            hook.remove()
            H_o *= 2.0 / N_tok
            # AWQ smooth linear_attn.norm.weight [128] shared across 16 heads -> out_proj [2048, 2048]
            X_o_sub = torch.cat(X_o_chunks, dim=0).to(device)
            xo_rms_128 = X_o_sub.view(-1, 16, 128).pow(2).mean(dim=(0, 1)).sqrt().clamp(min=1e-4)
            best_loss = float("inf")
            best_s128 = torch.ones(128, device=device)
            w_out = gdn.out_proj.weight.float()
            for alpha in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8):
                if alpha == 0.0:
                    s128 = torch.ones(128, device=device)
                else:
                    s128 = xo_rms_128.pow(alpha)
                    s128 = (s128 / (s128.max() * s128.min()).sqrt().clamp(min=1e-6)).clamp(0.1, 10.0)
                s2048 = s128.repeat(16)
                ws = w_out * s2048.unsqueeze(0)
                wq = fake_quant_int4_g64(ws)
                loss = float(((X_o_sub / s2048.unsqueeze(0)) @ (ws - wq).T).pow(2).mean().item())
                if loss < best_loss:
                    best_loss = loss
                    best_s128 = s128
            s2048 = best_s128.repeat(16)
            norm_new = gdn.norm.weight.float() / best_s128
            gdn.norm.weight.copy_(norm_new.to(torch.bfloat16))
            out_tensors[f"{prefix}.linear_attn.norm.weight"] = norm_new.cpu().float()
            H_o_s = (H_o / s2048.cpu().double().unsqueeze(0)) / s2048.cpu().double().unsqueeze(1)
            w_out_s = (w_out * s2048.unsqueeze(0)).cpu()
            w_o_q, codes, groups = gptq_quantize_int4_g64(w_out_s, H_o_s, device)
            gdn.out_proj.weight.copy_(w_o_q.to(device=device, dtype=torch.bfloat16))
            store_int4(f"{prefix}.linear_attn.out_proj.weight", codes, groups)

        # ---- 2. Run quantized mixer + residual to get post_attention_layernorm outputs X_mlp ----
        H_mid = torch.empty_like(H_states)
        X_mlp_chunks = []
        H_mlp = torch.zeros((2048, 2048), dtype=torch.float64)
        for b0 in range(0, N_seq, bs):
            h = H_states[b0 : b0 + bs].to(device)
            xn = layer.input_layernorm(h)
            if is_full:
                attn_out = layer.self_attn(xn, position_embeddings=(cos_b, sin_b), attention_mask=causal)[0]
            else:
                attn_out = layer.linear_attn(xn)
            mid = h + attn_out
            H_mid[b0 : b0 + bs] = mid.cpu()
            xm = layer.post_attention_layernorm(mid).float().reshape(-1, 2048)
            H_mlp += (xm.T @ xm).cpu().double()
            X_mlp_chunks.append(xm[::8].cpu())
        H_mlp *= 2.0 / N_tok
        X_mlp_sub = torch.cat(X_mlp_chunks, dim=0).to(device)

        # AWQ smooth post_attention_layernorm -> {gate_proj, up_proj}
        mlp = layer.mlp
        s_mlp = awq_search_input_scales(X_mlp_sub, [mlp.gate_proj.weight.float(), mlp.up_proj.weight.float()])
        g_post_new = (1.0 + layer.post_attention_layernorm.weight.float()) / s_mlp
        layer.post_attention_layernorm.weight.copy_((g_post_new - 1.0).to(torch.bfloat16))
        out_tensors[f"{prefix}.post_attention_layernorm.weight"] = g_post_new.cpu().float()

        w_gate_s = mlp.gate_proj.weight.float() * s_mlp.unsqueeze(0)
        w_up_s = mlp.up_proj.weight.float() * s_mlp.unsqueeze(0)
        w_down_0 = mlp.down_proj.weight.float()

        # AWQ smooth up_proj rows -> down_proj cols (massive SwiGLU outlier smoothing!)
        X_mlp_sub_s = X_mlp_sub / s_mlp.unsqueeze(0)
        s_down = awq_search_up_down_scales(X_mlp_sub_s, w_gate_s, w_up_s, w_down_0)
        w_up_s = w_up_s / s_down.unsqueeze(1)
        w_down_s = w_down_0 * s_down.unsqueeze(0)

        H_mlp_s = (H_mlp / s_mlp.cpu().double().unsqueeze(0)) / s_mlp.cpu().double().unsqueeze(1)
        w_gate_q, codes, groups = gptq_quantize_int4_g64(w_gate_s.cpu(), H_mlp_s, device)
        mlp.gate_proj.weight.copy_(w_gate_q.to(device=device, dtype=torch.bfloat16))
        store_int4(f"{prefix}.mlp.gate_proj.weight", codes, groups)

        w_up_q, codes, groups = gptq_quantize_int4_g64(w_up_s.cpu(), H_mlp_s, device)
        mlp.up_proj.weight.copy_(w_up_q.to(device=device, dtype=torch.bfloat16))
        store_int4(f"{prefix}.mlp.up_proj.weight", codes, groups)

        # Collect post-SwiGLU activations through QUANTIZED gate_proj & up_proj -> GPTQ down_proj!
        H_down = torch.zeros((6144, 6144), dtype=torch.float64)
        for b0 in range(0, N_seq, bs):
            mid = H_mid[b0 : b0 + bs].to(device)
            xm = layer.post_attention_layernorm(mid)
            act = (F.silu(mlp.gate_proj(xm)) * mlp.up_proj(xm)).float().reshape(-1, 6144)
            H_down += (act.T @ act).cpu().double()
        H_down *= 2.0 / N_tok
        H_down_s = (H_down / s_down.cpu().double().unsqueeze(0)) / s_down.cpu().double().unsqueeze(1)
        w_down_q, codes, groups = gptq_quantize_int4_g64(w_down_s.cpu(), H_down_s, device)
        mlp.down_proj.weight.copy_(w_down_q.to(device=device, dtype=torch.bfloat16))
        store_int4(f"{prefix}.mlp.down_proj.weight", codes, groups)

        # ---- 3. Advance H_states sequentially through the FULLY QUANTIZED layer! ----
        for b0 in range(0, N_seq, bs):
            mid = H_mid[b0 : b0 + bs].to(device)
            xm = layer.post_attention_layernorm(mid)
            H_states[b0 : b0 + bs] = (mid + mlp(xm)).cpu()

        layer.to("cpu")
        if device.type == "mps":
            torch.mps.empty_cache()
        print(
            f"[layer {l_idx:2d}/24 {'ATTN' if is_full else 'GDN '}] "
            f"s_in=[{s_in.min():.2f},{s_in.max():.2f}] s_mlp=[{s_mlp.min():.2f},{s_mlp.max():.2f}] "
            f"s_down=[{s_down.min():.2f},{s_down.max():.2f}] {time.time() - lt0:.1f}s",
            flush=True,
        )

    # ---- 4. Tied embed_tokens / lm_head: Hessian from final norm + 10% identity prior for embed_gather ----
    if args.quant_embed:
        et0 = time.time()
        norm_final = lm.norm.to(device)
        H_lm = torch.zeros((2048, 2048), dtype=torch.float64)
        for b0 in range(0, N_seq, bs):
            h = H_states[b0 : b0 + bs].to(device)
            xf = norm_final(h).float().reshape(-1, 2048)
            H_lm += (xf.T @ xf).cpu().double()
        H_lm *= 2.0 / N_tok
        # Blend 10% isotropic prior so embed_gather row lookup error stays equally sharp!
        tr_mean = float(torch.diag(H_lm).mean().item())
        idx = torch.arange(2048)
        H_lm[idx, idx] += 0.10 * tr_mean
        _, codes, groups = gptq_quantize_int4_g64(emb_w.float().cpu(), H_lm, device, damp_percent=0.01, row_chunk=32768)
        store_int4("model.language_model.embed_tokens.weight", codes, groups)
        print(f"[embed_tokens/lm_head] GPTQ INT4_G64 done in {time.time() - et0:.1f}s", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(out_path))
    print(f"[awq-gptq] Saved {len(out_tensors)} tensors -> {out_path} in {time.time() - t0:.1f}s total!")


if __name__ == "__main__":
    main()
