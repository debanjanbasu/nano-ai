// GPU-resident top-k and greedy argmax selection over vocabulary logits.
#include "common.h"

struct TopKCandidate { uint token_id; float logit; };

struct GreedyRowResult {
    uint best_id;
    float best_logit;
    uint nonfinite;
    float second_logit;
};

static inline int total_key(uint bits) {
    int key = as_type<int>(bits);
    return key ^ int(uint(key >> 31) >> 1);
}

static inline bool key_better(int a_key, uint a_id, int b_key, uint b_id) {
    if (a_id == UINT_MAX) return false;
    if (b_id == UINT_MAX) return true;
    return a_key > b_key || (a_key == b_key && a_id < b_id);
}

static inline void best_group(thread int &key, thread uint &id, threadgroup int *keys,
                              threadgroup uint *ids, uint lane, uint simd) {
    const int simd_key = simd_max(id == UINT_MAX ? INT_MIN : key);
    const uint simd_id = simd_min(id != UINT_MAX && key == simd_key ? id : UINT_MAX);
    if (lane == 0) { keys[simd] = simd_key; ids[simd] = simd_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    key = keys[0];
    id = ids[0];
    for (uint i = 1; i < 8; ++i) {
        if (key_better(keys[i], ids[i], key, id)) { key = keys[i]; id = ids[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

constant constexpr uint TOPK_GROUP = 4096;
constant constexpr uint TOPK_PER_THREAD = TOPK_GROUP / 256;
constant constexpr uint MAX_TOP_K = 100;
constant constexpr uint TOPK_FINAL_CAP = 6400;

kernel void topk_rows_partial(
    device const float *logits [[buffer(0)]],
    device TopKCandidate *partial [[buffer(1)]],
    constant uint &vocab [[buffer(2)]],
    constant uint &k [[buffer(3)]],
    constant uint &stride [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int tg_keys[TOPK_GROUP];
    threadgroup int shared_keys[8];
    threadgroup uint shared_ids[8];
    device const float *row = logits + ulong(group.y) * stride;
    const uint base = group.x * TOPK_GROUP;
    for (uint i = tid; i < TOPK_GROUP; i += 256) {
        const uint id = base + i;
        tg_keys[i] = (id < vocab && isfinite(row[id])) ? total_key(as_type<uint>(row[id])) : INT_MIN;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint slot = group.y * groups.x + group.x;
    for (uint round = 0; round < k; ++round) {
        int key = INT_MIN;
        uint id = UINT_MAX;
        for (uint i = tid; i < TOPK_GROUP; i += 256) {
            const int v = tg_keys[i];
            if (v != INT_MIN && (id == UINT_MAX || v > key)) {
                key = v;
                id = base + i;
            }
        }
        best_group(key, id, shared_keys, shared_ids, lane, simd);
        if (tid == 0) {
            if (id != UINT_MAX) {
                tg_keys[id - base] = INT_MIN;
            }
            partial[slot * MAX_TOP_K + round] =
                TopKCandidate{id, id == UINT_MAX ? -INFINITY : as_type<float>(uint(total_key(uint(key))))};
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void topk_rows_final(
    device const TopKCandidate *partial [[buffer(0)]],
    device TopKCandidate *output [[buffer(1)]],
    constant uint &groups [[buffer(2)]],
    constant uint &k [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int tg_keys[TOPK_FINAL_CAP];
    threadgroup int shared_keys[8];
    threadgroup uint shared_ids[8];
    const uint candidates = min(groups * k, TOPK_FINAL_CAP);
    for (uint c = tid; c < candidates; c += 256) {
        const TopKCandidate item = partial[(row * groups + c / k) * MAX_TOP_K + c % k];
        tg_keys[c] = (item.token_id != UINT_MAX && isfinite(item.logit)) ? total_key(as_type<uint>(item.logit)) : INT_MIN;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint round = 0; round < k; ++round) {
        int key = INT_MIN;
        uint best_c = UINT_MAX;
        uint best_tok = UINT_MAX;
        for (uint c = tid; c < candidates; c += 256) {
            const int v = tg_keys[c];
            if (v == INT_MIN) continue;
            if (best_c == UINT_MAX || v > key) {
                key = v;
                best_c = c;
                best_tok = partial[(row * groups + c / k) * MAX_TOP_K + c % k].token_id;
            } else if (v == key) {
                const uint tok = partial[(row * groups + c / k) * MAX_TOP_K + c % k].token_id;
                if (tok < best_tok) {
                    best_c = c;
                    best_tok = tok;
                }
            }
        }
        uint id = best_tok;
        best_group(key, id, shared_keys, shared_ids, lane, simd);
        if (best_c != UINT_MAX && best_tok == id) {
            tg_keys[best_c] = INT_MIN;
        }
        if (tid == 0) {
            output[row * MAX_TOP_K + round] =
                TopKCandidate{id, id == UINT_MAX ? -INFINITY : as_type<float>(uint(total_key(uint(key))))};
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fast greedy argmax over `rows` rows of `vocab` logits (1024-logit groups)
static inline void best2_group(
    thread int &k1, thread uint &id1, thread int &k2,
    threadgroup int *s_k1, threadgroup uint *s_id1, threadgroup int *s_k2,
    uint lane, uint simd
) {
    for (ushort d = 16; d > 0; d >>= 1) {
        const int ok1 = simd_shuffle_xor(k1, d);
        const uint oid1 = simd_shuffle_xor(id1, d);
        const int ok2 = simd_shuffle_xor(k2, d);
        if (key_better(ok1, oid1, k1, id1)) {
            k2 = max(k1, ok2);
            k1 = ok1;
            id1 = oid1;
        } else if (oid1 != id1) {
            k2 = max(k2, ok1);
        } else {
            k2 = max(k2, ok2);
        }
    }
    if (lane == 0) {
        s_k1[simd] = k1;
        s_id1[simd] = id1;
        s_k2[simd] = k2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    k1 = s_k1[0];
    id1 = s_id1[0];
    k2 = s_k2[0];
    for (uint i = 1; i < 8; ++i) {
        const int ok1 = s_k1[i];
        const uint oid1 = s_id1[i];
        const int ok2 = s_k2[i];
        if (key_better(ok1, oid1, k1, id1)) {
            k2 = max(k1, ok2);
            k1 = ok1;
            id1 = oid1;
        } else if (oid1 != id1) {
            k2 = max(k2, ok1);
        } else {
            k2 = max(k2, ok2);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void greedy_rows_partial(
    device const float *logits [[buffer(0)]],
    device GreedyRowResult *partials [[buffer(1)]],
    constant uint &vocab [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int shared_k1[8];
    threadgroup uint shared_ids[8];
    threadgroup int shared_k2[8];
    threadgroup uint shared_nf[8];
    device const float *row = logits + ulong(group.y) * vocab;
    const uint base = group.x * 1024;
    int k1 = INT_MIN;
    int k2 = INT_MIN;
    uint id = UINT_MAX;
    uint nf = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        const uint idx = base + i * 256 + tid;
        if (idx < vocab) {
            const float val = row[idx];
            if (!isfinite(val)) {
                nf |= 1u;
            } else {
                const int k = total_key(as_type<uint>(val));
                if (key_better(k, idx, k1, id)) {
                    k2 = k1;
                    k1 = k;
                    id = idx;
                } else if (k > k2) {
                    k2 = k;
                }
            }
        }
    }
    nf = simd_or(nf);
    if (lane == 0) shared_nf[simd] = nf;
    best2_group(k1, id, k2, shared_k1, shared_ids, shared_k2, lane, simd);
    if (tid == 0) {
        uint total_nf = 0;
        for (uint s = 0; s < 8; ++s) total_nf |= shared_nf[s];
        partials[group.y * groups.x + group.x] = GreedyRowResult{
            id,
            id == UINT_MAX ? -INFINITY : as_type<float>(uint(total_key(uint(k1)))),
            total_nf,
            k2 == INT_MIN ? -INFINITY : as_type<float>(uint(total_key(uint(k2))))
        };
    }
}

kernel void greedy_rows_final(
    device const GreedyRowResult *partials [[buffer(0)]],
    device GreedyRowResult *results [[buffer(1)]],
    constant uint &groups [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int shared_k1[8];
    threadgroup uint shared_ids[8];
    threadgroup int shared_k2[8];
    threadgroup uint shared_nf[8];
    int k1 = INT_MIN;
    int k2 = INT_MIN;
    uint id = UINT_MAX;
    uint nf = 0;
    for (uint g = tid; g < groups; g += 256) {
        const GreedyRowResult item = partials[row * groups + g];
        nf |= item.nonfinite;
        if (item.best_id == UINT_MAX || !isfinite(item.best_logit)) continue;
        const int ik1 = total_key(as_type<uint>(item.best_logit));
        const int ik2 = isfinite(item.second_logit) ? total_key(as_type<uint>(item.second_logit)) : INT_MIN;
        if (key_better(ik1, item.best_id, k1, id)) {
            k2 = max(k1, ik2);
            k1 = ik1;
            id = item.best_id;
        } else {
            k2 = max(k2, ik1);
        }
    }
    nf = simd_or(nf);
    if (lane == 0) shared_nf[simd] = nf;
    best2_group(k1, id, k2, shared_k1, shared_ids, shared_k2, lane, simd);
    if (tid == 0) {
        uint total_nf = 0;
        for (uint s = 0; s < 8; ++s) total_nf |= shared_nf[s];
        results[row] = GreedyRowResult{
            id,
            id == UINT_MAX ? -INFINITY : as_type<float>(uint(total_key(uint(k1)))),
            total_nf,
            k2 == INT_MIN ? -INFINITY : as_type<float>(uint(total_key(uint(k2))))
        };
    }
}

// Apply transformer repetition penalty (`repetition_penalty > 1.0`) AND per-row DRY / frequency
// penalty (`frequency_penalty * count`) for `(row << 24 | token_id, count)` pairs in `history_pairs`.
// When `row_mask == 0xFF`, the entry applies to all `0..rows`; otherwise it applies to `row == row_mask`!
// Pairs arrive sorted by token with the all-rows entry first, and the first thread of each token run
// applies the whole run in order, so no logit sees concurrent read-modify-writes.
kernel void apply_repetition_penalty(
    device float *logits [[buffer(0)]],
    device const uint2 *history_pairs [[buffer(1)]],
    constant uint &history_len [[buffer(2)]],
    constant uint &vocab [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant float4 &penalties [[buffer(5)]], // (repetition_penalty, dry_scale, presence_penalty, global_freq_penalty)
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= history_len) return;
    const uint tok = history_pairs[gid].x & 0x00FFFFFFu;
    if (tok >= vocab || (gid > 0 && (history_pairs[gid - 1].x & 0x00FFFFFFu) == tok)) return;
    const float rep_p = penalties.x;
    const float inv_p = 1.0f / rep_p;
    for (uint i = gid; i < history_len && (history_pairs[i].x & 0x00FFFFFFu) == tok; ++i) {
        const uint row_mask = history_pairs[i].x >> 24;
        const uint cnt = history_pairs[i].y;
        if (cnt == 0) continue;
        if (row_mask == 0xFFu) {
            const float flat_p = penalties.w * float(cnt - 1u) + penalties.z;
            for (uint r = 0; r < rows; ++r) {
                const ulong idx = ulong(r) * vocab + tok;
                const float v = logits[idx];
                const float scaled = v > 0.0f ? (v * inv_p) : (v * rep_p);
                logits[idx] = scaled - flat_p;
            }
        } else if (row_mask < rows) {
            logits[ulong(row_mask) * vocab + tok] -= penalties.y * float(cnt);
        } else if ((row_mask & 0x80u) != 0u && (row_mask & 0x7Fu) < rows) {
            logits[ulong(row_mask & 0x7Fu) * vocab + tok] += penalties.y * float(cnt);
        }
    }
}

// Stochastic sampling over each row's top-k candidates, mirroring the CPU `distribution()`
// (temperature, min_p, top_p, renormalize) so in-batch chained drafts are drawn from the same
// q the verifier scores against. One thread per row; the chosen token id lands in `out_ids`,
// which the next chained draft step gathers as its input embedding.
kernel void sample_rows(
    device const TopKCandidate *cands [[buffer(0)]], // rows * MAX_TOP_K
    device uint *out_ids [[buffer(1)]],                // rows
    constant uint &rows [[buffer(2)]],
    constant uint &k [[buffer(3)]],
    constant float &inv_temp [[buffer(4)]],
    constant float &top_p [[buffer(5)]],
    constant float &min_p [[buffer(6)]],
    constant uint &seed [[buffer(7)]],
    device uint *feedback [[buffer(8)]], // row 0's chosen id, for in-device chain feedback
    uint row [[thread_position_in_grid]]
) {
    if (row >= rows) return;
    const device TopKCandidate *c = cands + ulong(row) * MAX_TOP_K;
    const uint kk = min(k, MAX_TOP_K);
    float probs[MAX_TOP_K];
    float max_logit = -INFINITY;
    for (uint i = 0; i < kk; ++i) {
        if (c[i].token_id != UINT_MAX && isfinite(c[i].logit)) max_logit = max(max_logit, c[i].logit);
    }
    if (!isfinite(max_logit)) {
        out_ids[row] = UINT_MAX;
        if (row == 0) feedback[0] = UINT_MAX;
        return;
    }
    float sum = 0.0f;
    for (uint i = 0; i < kk; ++i) {
        const float p = (c[i].token_id != UINT_MAX && isfinite(c[i].logit))
            ? exp((c[i].logit - max_logit) * inv_temp) : 0.0f;
        probs[i] = isfinite(p) ? p : 0.0f;
        sum += probs[i];
    }
    if (sum > 0.0f) {
        for (uint i = 0; i < kk; ++i) probs[i] /= sum;
    }
    const float min_prob = probs[0] * min_p;
    float cum = 0.0f;
    uint kept = 0;
    for (uint i = 0; i < kk; ++i) {
        if (kept > 0 && (cum >= top_p || probs[i] < min_prob)) break;
        cum += probs[i];
        kept++;
    }
    if (kept == 0) {
        kept = 1;
        cum = probs[0];
    }
    if (cum > 0.0f) {
        for (uint i = 0; i < kept; ++i) probs[i] /= cum;
    }
    uint s = seed ^ (row * 2654435761u);
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    const float r = float(s >> 8) * (1.0f / 16777216.0f);
    float acc = 0.0f;
    uint chosen = c[kept - 1].token_id;
    for (uint i = 0; i < kept; ++i) {
        acc += probs[i];
        if (r <= acc) {
            chosen = c[i].token_id;
            break;
        }
    }
    out_ids[row] = chosen;
    if (row == 0) {
        feedback[0] = chosen;
    }
}
