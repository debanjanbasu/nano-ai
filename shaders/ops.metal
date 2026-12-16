// Core operations for Yowie-2B language backbone (24-layer hybrid Yowie-2B + LT2 looping):
// - Width = 2048, FFN = 6144, Vocab = 248,320
// - 18 Gated DeltaNet recurrent layers: 16 K heads x 128, 16 V heads x 128, conv1d [6144, 4]
// - 6 Full-Attention layers: 8 Q heads x 256 (with gate), 2 KV heads x 256, partial_rotary_factor=0.25 (64 dims, M-RoPE 11/11/10)
// - Rotated Q4/Q8/F16 KV cache (288 / 544 / 1024 B/token/layer) + 1M NVMe QSA overflow
#include "common.h"

#include "ops_common.h"


// ----------------------------------------------------------------------------
// 1. RMSNorm, Fused Residual-Add + RMSNorm (+ optional 512-block FWHT), SwiGLU
// ----------------------------------------------------------------------------

kernel void mc_rms(
    device const float *input [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &dimension [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &stride [[buffer(5)]],
    constant float &epsilon [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partial[4];
    if (row >= rows) return;
    float square_sum = 0.0f;
    for (uint i = tid; i < dimension; i += 128) {
        const float value = input[ulong(row) * stride + i];
        square_sum = fma(value, value, square_sum);
    }
    const float sum = yowie_group_sum<128>(square_sum, tid, partial);
    const float inverse = rsqrt(sum / float(dimension) + epsilon);
    for (uint i = tid; i < dimension; i += 128) {
        const ulong index = ulong(row) * stride + i;
        output[index] = input[index] * inverse * weights[i];
    }
}

// Fused RMSNorm + 512-block Signed Hadamard forward rotation for 1024-wide rows (`2 * 512`).
// Eliminates a separate `fwht512_forward` dispatch and global-memory round-trip before `lm_head`!
kernel void mc_rms_fwht512(
    device const float *input [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device const float *signs [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &dimension [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant float &epsilon [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partial[2];
    threadgroup float shared[512];
    if (row >= rows) return;
    const ulong row_base = ulong(row) * dimension;
    float square_sum = 0.0f;
    for (uint i = tid; i < dimension; i += 64) {
        const float value = input[row_base + i];
        square_sum = fma(value, value, square_sum);
    }
    const float sum = yowie_group_sum<64>(square_sum, tid, partial);
    const float inverse = rsqrt(sum / float(dimension) + epsilon);
    const uint blocks_per_row = dimension / 512;
    for (uint b = 0; b < blocks_per_row; ++b) {
        const uint block = row * blocks_per_row + b;
        float values[8];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            const uint col = b * 512 + i * 64 + tid;
            values[i] = input[row_base + col] * inverse * weights[col];
        }
        fwht_512_values<false>(values, signs, output, blocks_per_row, block, tid, shared);
    }
}

kernel void mc_add(
    device const float *input [[buffer(0)]],
    device const float *residual [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < count) output[i] = input[i] + residual[i];
}

// Fused residual add (`hidden + branch` -> `sum_out`) + RMSNorm (`normalized`)
// One 128-thread threadgroup per 1024-wide row (8 elements per thread, all in registers).
kernel void mc_add_rms(
    device const float *hidden [[buffer(0)]],
    device const float *branch [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *sum_out [[buffer(3)]],
    device float *normalized [[buffer(4)]],
    constant uint &dimension [[buffer(5)]],
    constant float &epsilon [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partial[4];
    device const float *row_h = hidden + ulong(row) * dimension;
    device const float *row_b = branch + ulong(row) * dimension;
    device float *row_s = sum_out + ulong(row) * dimension;
    device float *row_n = normalized + ulong(row) * dimension;
    float square_sum = 0.0f;
    for (uint i = tid; i < dimension; i += 128) {
        const float s = row_h[i] + row_b[i];
        row_s[i] = s;
        square_sum = fma(s, s, square_sum);
    }
    const float sum = yowie_group_sum<128>(square_sum, tid, partial);
    const float inverse = rsqrt(sum / float(dimension) + epsilon);
    for (uint i = tid; i < dimension; i += 128) {
        row_n[i] = row_s[i] * inverse * weights[i];
    }
}

// Fused residual add (`hidden + branch` -> `sum_out`) + RMSNorm + 512-block Signed Hadamard forward rotation (`output`).
kernel void mc_add_rms_fwht512(
    device const float *hidden [[buffer(0)]],
    device const float *branch [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device const float *signs [[buffer(3)]],
    device float *sum_out [[buffer(4)]],
    device float *output [[buffer(5)]],
    constant uint &dimension [[buffer(6)]],
    constant uint &rows [[buffer(7)]],
    constant float &epsilon [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partial[2];
    threadgroup float shared[512];
    if (row >= rows) return;
    const ulong row_base = ulong(row) * dimension;
    float square_sum = 0.0f;
    for (uint i = tid; i < dimension; i += 64) {
        const float s = hidden[row_base + i] + branch[row_base + i];
        sum_out[row_base + i] = s;
        square_sum = fma(s, s, square_sum);
    }
    const float sum = yowie_group_sum<64>(square_sum, tid, partial);
    const float inverse = rsqrt(sum / float(dimension) + epsilon);
    const uint blocks_per_row = dimension / 512;
    for (uint b = 0; b < blocks_per_row; ++b) {
        const uint block = row * blocks_per_row + b;
        float values[8];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            const uint col = b * 512 + i * 64 + tid;
            values[i] = sum_out[row_base + col] * inverse * weights[col];
        }
        fwht_512_values<false>(values, signs, output, blocks_per_row, block, tid, shared);
    }
}

kernel void mc_swiglu(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < count) output[i] = yowie_silu(gate[i]) * up[i];
}

// ----------------------------------------------------------------------------
// 2. Gated DeltaNet (GDN) Convolution, Q/K L2 Norm, Decay/Beta, Recurrence
// ----------------------------------------------------------------------------

// 6144-channel causal conv1d (kernel=4, history=3) + SiLU
static inline void mc_conv_impl(
    device const float *input,
    device const float *weights,
    device const float *history,
    device float *output,
    device float *final_history,
    uint tokens,
    uint commit_tokens,
    uint channel
) {
    if (channel >= MC_CONV_CHANNELS) return;
    const uint h = channel * 3, w = channel * 4;
    float h0 = history[h], h1 = history[h + 1], h2 = history[h + 2];
    for (uint token = 0; token < tokens; ++token) {
        const uint index = token * MC_CONV_CHANNELS + channel;
        float sum = weights[w] * h0;
        sum = fma(weights[w + 1], h1, sum);
        sum = fma(weights[w + 2], h2, sum);
        sum = fma(weights[w + 3], input[index], sum);
        h0 = h1;
        h1 = h2;
        h2 = input[index];
        output[index] = yowie_silu(sum);
        if (token + 1 == commit_tokens) {
            final_history[h] = h0;
            final_history[h + 1] = h1;
            final_history[h + 2] = h2;
        }
    }
}

static inline void mc_l2_qk_impl(
    device float *qkv,
    float epsilon,
    uint head,
    uint tid,
    threadgroup float *partial
) {
    // 32 Q/K heads of 128 each = first 4096 floats of the 6144-wide row
    const uint index = (head / 32) * MC_CONV_CHANNELS + (head % 32) * 128 + tid;
    const float value = qkv[index];
    const float sum = yowie_group_sum<128>(value * value, tid, partial);
    qkv[index] = value / max(sqrt(sum), epsilon);
}

static inline void mc_decay_impl(
    device const float *a,
    device const float *alpha,
    device const float *dt,
    device const float *raw_beta,
    device float *decay,
    device float *beta,
    uint tokens,
    uint head
) {
    if (head >= MC_GDN_HEADS * tokens) return;
    const uint h = head % MC_GDN_HEADS;
    const float x = alpha[head] + dt[h];
    const float softplus = x > 20.0f ? x : log(1.0f + exp(x));
    decay[head] = exp(a[h] * softplus);
    beta[head] = yowie_sigmoid(raw_beta[head]);
}

// Fused conv + L2 Q/K norm + decay/beta over a block of tokens.
// Threadgroups 0..47 convolve 128 channels each (48 * 128 = 6144).
// Threadgroups 0..31 then L2-normalize their Q/K head for each token.
// Threadgroup 48 computes decay and beta for all 16 heads * tokens.
kernel void mc_conv_l2_decay(
    device const float *input [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device const float *history [[buffer(2)]],
    device float *output [[buffer(3)]],
    device const float *a [[buffer(4)]],
    device const float *alpha [[buffer(5)]],
    device const float *dt [[buffer(6)]],
    device const float *raw_beta [[buffer(7)]],
    device float *decay [[buffer(8)]],
    device float *beta [[buffer(9)]],
    device float *final_history [[buffer(10)]],
    constant uint &tokens [[buffer(11)]],
    constant float &epsilon [[buffer(12)]],
    constant uint &commit_tokens [[buffer(13)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (group == 48) {
        for (uint head = tid; head < MC_GDN_HEADS * tokens; head += 128) {
            mc_decay_impl(a, alpha, dt, raw_beta, decay, beta, tokens, head);
        }
        return;
    }
    if (tokens <= 8) {
        threadgroup float partial8[8][4];
        const uint channel = group * 128 + tid;
        float conv_vals[8];
        if (channel < MC_CONV_CHANNELS) {
            const uint h = channel * 3, w = channel * 4;
            float h0 = history[h], h1 = history[h + 1], h2 = history[h + 2];
            for (uint token = 0; token < tokens; ++token) {
                const uint index = token * MC_CONV_CHANNELS + channel;
                const float x = input[index];
                float sum = weights[w] * h0;
                sum = fma(weights[w + 1], h1, sum);
                sum = fma(weights[w + 2], h2, sum);
                sum = fma(weights[w + 3], x, sum);
                h0 = h1;
                h1 = h2;
                h2 = x;
                const float c = yowie_silu(sum);
                conv_vals[token] = c;
                if (group >= 32) {
                    output[index] = c;
                }
                if (token + 1 == commit_tokens) {
                    final_history[h] = h0;
                    final_history[h + 1] = h1;
                    final_history[h + 2] = h2;
                }
            }
        }
        if (group >= 32) return;
        const uint simd = tid / 32;
        for (uint token = 0; token < tokens; ++token) {
            const float v = conv_vals[token];
            const float s = simd_sum(v * v);
            if (tid % 32 == 0) partial8[token][simd] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint token = 0; token < tokens; ++token) {
            const float sum = ((partial8[token][0] + partial8[token][1]) + partial8[token][2]) + partial8[token][3];
            output[token * MC_CONV_CHANNELS + channel] = conv_vals[token] / max(sqrt(sum), epsilon);
        }
        return;
    }
    threadgroup float partial[4];
    mc_conv_impl(input, weights, history, output, final_history, tokens, commit_tokens, group * 128 + tid);
    if (group >= 32) return;
    for (uint token = 0; token < tokens; ++token) {
        mc_l2_qk_impl(output, epsilon, token * 32 + group, tid, partial);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// GDN recurrence: 16 heads (1:1 key:value heads), state [16 * 128][128] stored as F32.
// Arithmetic runs in F32 registers; state stays F32 end-to-end (no per-chunk rounding,
// so results are independent of host chunk boundaries and cache restores match fresh compute).

// Narrow GDN recurrence (decode/verify, tokens <= 8): 512 threadgroups x 32 threads
// (one SIMD group each, 4 value rows per group). Software-pipelined: each token's
// Q, K, V, decay, and beta are prefetched from device memory while the previous
// token's recurrence chain and simd_sum reductions execute on the ALU.
kernel void mc_gdn_rows_4(
    device const float *qkv [[buffer(0)]],
    device const float *decay [[buffer(1)]],
    device const float *beta [[buffer(2)]],
    device const float *initial_state [[buffer(3)]],
    device float *output [[buffer(4)]],
    device float *final_state [[buffer(5)]],
    constant uint &tokens [[buffer(6)]],
    constant uint &commit_tokens [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tokens == 0) return;
    constexpr uint rows = 4;
    const uint first_row = group * rows;
    const uint head = first_row / 128; // 0..15, key_group == head (16 K heads, 16 V heads)
    float values[rows][4];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < rows; ++r) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            values[r][i] = initial_state[(first_row + r) * 128 + lane + i * 32];
        }
    }

    float next_q[4], next_k[4], next_v[rows], next_d, next_b;
    auto load = [&](uint token) {
        const uint token_offset = token * MC_CONV_CHANNELS;
        next_d = decay[token * MC_GDN_HEADS + head];
        next_b = beta[token * MC_GDN_HEADS + head];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint column = head * 128 + lane + i * 32;
            next_q[i] = qkv[token_offset + column];
            next_k[i] = qkv[token_offset + 2048 + column];
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < rows; ++r) {
            next_v[r] = qkv[token_offset + 4096 + first_row + r];
        }
    };

    load(0);
    for (uint token = 0; token < tokens; ++token) {
        float q[4], k[4], v[rows];
        const float d = next_d, b = next_b;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            q[i] = next_q[i];
            k[i] = next_k[i];
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < rows; ++r) {
            v[r] = next_v[r];
        }
        if (token + 1 < tokens) {
            load(token + 1);
        }

        float prediction[rows] = {};
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            #pragma clang loop unroll(full)
            for (uint r = 0; r < rows; ++r) {
                values[r][i] *= d;
                prediction[r] = fma(values[r][i], k[i], prediction[r]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < rows; ++r) {
            const float correction = (v[r] - simd_sum(prediction[r])) * b;
            float result = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                values[r][i] = fma(k[i], correction, values[r][i]);
                result = fma(values[r][i], q[i], result);
            }
            result = simd_sum(result);
            if (lane == 0) output[token * MC_GDN_OUT + first_row + r] = result * 0.08838834764831845f; // 1 / sqrt(128)
        }
        if (token + 1 == commit_tokens) {
            #pragma clang loop unroll(full)
            for (uint r = 0; r < rows; ++r) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    final_state[(first_row + r) * 128 + lane + i * 32] = values[r][i];
                }
            }
        }
    }
}




// Shift `kept_tokens` (`1..=8`) rows of raw `qkv` (`[kept_tokens, 6144]`) into `final_history` (`[6144 * 3]`)
// starting from `initial_history` (`[6144 * 3]`), without re-running conv1d, L2 norm, or decay!
kernel void mc_conv_history_shift(
    device const float *qkv [[buffer(0)]],
    device const float *initial_history [[buffer(1)]],
    device float *final_history [[buffer(2)]],
    constant uint &kept_tokens [[buffer(3)]],
    uint channel [[thread_position_in_grid]]
) {
    if (channel >= MC_CONV_CHANNELS) return;
    const uint h = channel * 3;
    float h0 = initial_history[h];
    float h1 = initial_history[h + 1];
    float h2 = initial_history[h + 2];
    for (uint t = 0; t < kept_tokens; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = qkv[t * MC_CONV_CHANNELS + channel];
    }
    final_history[h] = h0;
    final_history[h + 1] = h1;
    final_history[h + 2] = h2;
}

// State-only GDN recurrence for partial speculative acceptance replay:
// skips `q` loads, dot-product with `q`, `simd_sum(result)`, and global `output` stores.
kernel void mc_gdn_state_only(
    device const float *qkv [[buffer(0)]],
    device const float *decay [[buffer(1)]],
    device const float *beta [[buffer(2)]],
    device const float *initial_state [[buffer(3)]],
    device float *final_state [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tokens == 0) return;
    constexpr uint rows = 4;
    const uint first_row = group * rows;
    const uint head = first_row / 128;
    float values[rows][4];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < rows; ++r) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            values[r][i] = initial_state[(first_row + r) * 128 + lane + i * 32];
        }
    }

    float next_k[4], next_v[rows], next_d, next_b;
    auto load = [&](uint token) {
        const uint token_offset = token * MC_CONV_CHANNELS;
        next_d = decay[token * MC_GDN_HEADS + head];
        next_b = beta[token * MC_GDN_HEADS + head];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint column = head * 128 + lane + i * 32;
            next_k[i] = qkv[token_offset + 2048 + column];
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < rows; ++r) {
            next_v[r] = qkv[token_offset + 4096 + first_row + r];
        }
    };

    load(0);
    for (uint token = 0; token < tokens; ++token) {
        float k[4], v[rows];
        const float d = next_d, b = next_b;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            k[i] = next_k[i];
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < rows; ++r) {
            v[r] = next_v[r];
        }
        if (token + 1 < tokens) {
            load(token + 1);
        }

        float prediction[rows] = {};
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            #pragma clang loop unroll(full)
            for (uint r = 0; r < rows; ++r) {
                values[r][i] *= d;
                prediction[r] = fma(values[r][i], k[i], prediction[r]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < rows; ++r) {
            const float correction = (v[r] - simd_sum(prediction[r])) * b;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                values[r][i] = fma(k[i], correction, values[r][i]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < rows; ++r) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            final_state[(first_row + r) * 128 + lane + i * 32] = values[r][i];
        }
    }
}

// GDN output RMSNorm (per 128-d head) + SiLU gate (`z`).
// Since num_key_heads == num_value_heads == 16, head regrouping is identity.
// Dispatch 16 * tokens threadgroups of 128 threads.
kernel void mc_gdn_post(
    device const float *input [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant float &epsilon [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partial[4];
    const uint index = head * 128 + tid;
    const float value = input[index];
    const float sum = yowie_group_sum<128>(value * value, tid, partial);
    output[index] = value * rsqrt(sum / 128.0f + epsilon) * weights[tid] * yowie_silu(gate[index]);
}


// ----------------------------------------------------------------------------
// 5. LT2 Adaptive Middle-Block Loop Bridge & Learned Halting Gate
// ----------------------------------------------------------------------------

kernel void mc_lt2_silu(
    device float *x [[buffer(0)]],
    constant uint &count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) x[gid] = yowie_silu(x[gid]);
}

// `out[t, d] = h_pre[t, d] + sigmoid(step_gate[d]) * delta[t, d]`
kernel void mc_lt2_bridge_mix(
    device const float *h_pre [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const float *step_gate [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &dimension [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= tokens * dimension) return;
    const uint d = gid % dimension;
    output[gid] = fma(yowie_sigmoid(step_gate[d]), delta[gid], h_pre[gid]);
}

// Learned halting probability `p_halt = sigmoid(dot(RMSNorm(h_t, halt_norm), halt_w) + halt_b)`
// over the last row of `hidden` (`row_offset = (tokens - 1) * dimension`).
// Dispatch 1 threadgroup of 128 threads.
kernel void mc_lt2_halt_score(
    device const float *hidden [[buffer(0)]],
    device const float *halt_norm [[buffer(1)]],
    device const float *halt_w [[buffer(2)]],
    device const float *halt_b [[buffer(3)]],
    device float *out_prob [[buffer(4)]],
    constant uint &dimension [[buffer(5)]],
    constant float &epsilon [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partial[4];
    float sq = 0.0f;
    for (uint i = tid; i < dimension; i += 128) {
        const float v = hidden[i];
        sq = fma(v, v, sq);
    }
    const float inv = rsqrt(yowie_group_sum<128>(sq, tid, partial) / float(dimension) + epsilon);
    float acc = 0.0f;
    for (uint i = tid; i < dimension; i += 128) {
        acc = fma(hidden[i] * inv * halt_norm[i], halt_w[i], acc);
    }
    const float dot_val = yowie_group_sum<128>(acc, tid, partial);
    if (tid == 0) {
        out_prob[0] = yowie_sigmoid(dot_val + halt_b[0]);
    }
}

// Compute compact INT8 per-head mean(K) centroid (+ FP32 head scale) over a contiguous 64-token
// page `[first_slot .. first_slot + count)` for QSA 1M-context NVMe page scoring.
// Dispatch 2 threadgroups (one per KV head) of 256 threads.
kernel void mc_kv_page_centroid(
    device const uchar *k_cache [[buffer(0)]],
    device char *centroid_i8 [[buffer(1)]],
    device float *centroid_scales [[buffer(2)]],
    constant uint &first_slot [[buffer(3)]],
    constant uint &count [[buffer(4)]],
    constant uint &kv_format [[buffer(5)]],
    uint kv_head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float peaks[8];
    float sum = 0.0f;
    const uint block = tid / 32;
    const uint in_block = tid % 32;
    for (uint t = 0; t < count; ++t) {
        const ulong tok = ulong(first_slot + t);
        float val = 0.0f;
        if (kv_format == MC_KV_F16) {
            device const half *rows = reinterpret_cast<device const half *>(k_cache);
            val = float(rows[(tok * 2 + kv_head) * 256 + tid]);
        } else if (kv_format == MC_KV_Q8) {
            device const uchar *row = k_cache + tok * MC_KV_Q8_TOKEN_BYTES;
            const float sc = float(reinterpret_cast<device const half *>(row + 512)[kv_head * 8 + block]);
            val = float(reinterpret_cast<device const char *>(row)[kv_head * 256 + tid]) * sc;
        } else {
            device const uchar *row = k_cache + tok * MC_KV_Q4_TOKEN_BYTES;
            const float sc = float(reinterpret_cast<device const half *>(row + 256)[kv_head * 8 + block]);
            const uchar byte = row[kv_head * 128 + block * 16 + (in_block >> 1)];
            const int q = int((in_block & 1u) ? (byte >> 4) : (byte & 0x0Fu)) - 8;
            val = float(q) * sc;
        }
        sum += val;
    }
    const float mean = count > 0 ? sum / float(count) : 0.0f;
    const float smax = simd_max(fabs(mean));
    if (lane == 0) peaks[simd] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak = 0.0f;
    for (uint s = 0; s < 8; ++s) peak = max(peak, peaks[s]);
    const float scale = peak > 1e-8f ? peak / 127.0f : 1.0f;
    centroid_i8[kv_head * 256 + tid] = char(clamp(rint(mean / scale), -127.0f, 127.0f));
    if (tid == 0) centroid_scales[kv_head] = scale;
}

// Fused Yowie-2B MTP pre-FC normalization + concatenation:
//   out[r, 0..dimension]           = RMSNorm(embeds[r], w_embed)  (embed first)
//   out[r, dimension..2*dimension] = RMSNorm(hidden[r], w_hidden) (hidden second)
kernel void mc_mtp_pre_fc_concat(
    device const float *embeds [[buffer(0)]],
    device const float *hidden [[buffer(1)]],
    device const float *w_embed [[buffer(2)]],
    device const float *w_hidden [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant uint &dimension [[buffer(5)]],
    constant uint &rows [[buffer(6)]],
    constant float &epsilon [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partial_e[4];
    threadgroup float partial_h[4];
    if (row >= rows) return;
    const ulong in_base = ulong(row) * dimension;
    const ulong out_base = ulong(row) * (2u * dimension);
    float sq_e = 0.0f;
    float sq_h = 0.0f;
    for (uint i = tid; i < dimension; i += 128) {
        const float ve = embeds[in_base + i];
        const float vh = hidden[in_base + i];
        sq_e = fma(ve, ve, sq_e);
        sq_h = fma(vh, vh, sq_h);
    }
    const float inv_e = rsqrt(yowie_group_sum<128>(sq_e, tid, partial_e) / float(dimension) + epsilon);
    const float inv_h = rsqrt(yowie_group_sum<128>(sq_h, tid, partial_h) / float(dimension) + epsilon);
    for (uint i = tid; i < dimension; i += 128) {
        output[out_base + i] = embeds[in_base + i] * inv_e * w_embed[i];
        output[out_base + dimension + i] = hidden[in_base + i] * inv_h * w_hidden[i];
    }
}
