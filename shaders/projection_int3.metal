// Group-64 affine INT3 projection kernels and gathers (section 5 of the former projection.metal).

#include "common.h"

#include "projection_common.h"

// ============================================================================
// 5. Group-64 Affine INT3 (`INT3_G64`: 2+1 bit-plane, 24B codes + 4B half2/64w = 3.50 bpw)
// ============================================================================

template<uint R>
struct Int3Rows {
    device const uchar *codes[R];
    device const half2 *groups[R];
};

template<uint R>
static inline void int3_rows_into(
    thread Int3Rows<R> &m, uint slot, device const uchar *weights, device const half2 *groups,
    uint rows, uint columns, uint first_row, uint count
) {
    const uint row_groups = (columns + 63) / 64;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < count; ++r) {
        const uint row = min(first_row + r, rows - 1);
        m.codes[slot + r] = weights + ulong(row) * row_groups * 24;
        m.groups[slot + r] = groups + ulong(row) * row_groups;
    }
}

template<uint R, uint T>
static inline void int3_mv_core(
    thread const Int3Rows<R> &m, thread const MvInput<T> &x, uint columns, uint lane,
    thread float *acc
) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < R * T; ++i) acc[i] = 0.0f;
    for (uint c = lane * 8; c < columns; c += 256) {
        float4 xa[T], xb[T];
        float xs[T];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < T; ++t) {
            xa[t] = *reinterpret_cast<device const float4 *>(x.rows[t] + c);
            xb[t] = *reinterpret_cast<device const float4 *>(x.rows[t] + c + 4);
            const float4 s = xa[t] + xb[t];
            xs[t] = (s.x + s.y) + (s.z + s.w);
        }
        const uint g = c / 64, k = (c & 63u) / 8;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) {
            device const uchar *grp = m.codes[r] + ulong(g) * 24;
            const uint lo16 = uint(reinterpret_cast<device const ushort *>(grp)[k]);
            const uint hi8 = uint(grp[16 + k]);
            const float2 sb = float2(m.groups[r][g]);
            const float4 w0 = float4(
                float((lo16 & 3u) | ((hi8 & 1u) << 2)),
                float(((lo16 >> 2) & 3u) | ((hi8 & 2u) << 1)),
                float(((lo16 >> 4) & 3u) | (hi8 & 4u)),
                float(((lo16 >> 6) & 3u) | ((hi8 & 8u) >> 1))
            );
            const float4 w1 = float4(
                float(((lo16 >> 8) & 3u) | ((hi8 & 16u) >> 2)),
                float(((lo16 >> 10) & 3u) | ((hi8 & 32u) >> 3)),
                float(((lo16 >> 12) & 3u) | ((hi8 & 64u) >> 4)),
                float(((lo16 >> 14) & 3u) | ((hi8 & 128u) >> 5))
            );
            #pragma clang loop unroll(full)
            for (uint t = 0; t < T; ++t) {
                const float d = dot(w0, xa[t]) + dot(w1, xb[t]);
                acc[r * T + t] = fma(sb.x, d, fma(sb.y, xs[t], acc[r * T + t]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < R * T; ++i) acc[i] = simd_sum(acc[i]);
}

template<uint T>
[[kernel]] void int3_mv(
    device const uchar *weights [[buffer(0)]], device const half2 *groups [[buffer(1)]],
    device const float *input [[buffer(2)]], device float *output [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &columns [[buffer(5)]],
    constant uint &tokens [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint first_row = (group * simds + simd) * MV_ROWS;
    if (first_row >= rows) return;
    Int3Rows<MV_ROWS> m;
    int3_rows_into<MV_ROWS>(m, 0, weights, groups, rows, columns, first_row, MV_ROWS);
    const MvInput<T> x = mv_input<T>(input, columns, tokens);
    float acc[MV_ROWS * T];
    int3_mv_core<MV_ROWS, T>(m, x, columns, lane, acc);
    mv_store<MV_ROWS, T>(acc, output, rows, first_row, tokens, lane);
}
template [[host_name("int3_mv_1")]] [[kernel]] void int3_mv<1>(
    device const uchar *, device const half2 *, device const float *, device float *,
    constant uint &, constant uint &, constant uint &, uint, uint, uint, uint);
template [[host_name("int3_mv_2")]] [[kernel]] void int3_mv<2>(
    device const uchar *, device const half2 *, device const float *, device float *,
    constant uint &, constant uint &, constant uint &, uint, uint, uint, uint);
template [[host_name("int3_mv_3")]] [[kernel]] void int3_mv<3>(
    device const uchar *, device const half2 *, device const float *, device float *,
    constant uint &, constant uint &, constant uint &, uint, uint, uint, uint);
template [[host_name("int3_mv_4")]] [[kernel]] void int3_mv<4>(
    device const uchar *, device const half2 *, device const float *, device float *,
    constant uint &, constant uint &, constant uint &, uint, uint, uint, uint);

template<uint T>
[[kernel]] void int3_mv_swiglu(
    device const uchar *gate [[buffer(0)]], device const half2 *gate_groups [[buffer(1)]],
    device const uchar *up [[buffer(2)]], device const half2 *up_groups [[buffer(3)]],
    device const float *input [[buffer(4)]], device float *output [[buffer(5)]],
    constant uint &rows [[buffer(6)]], constant uint &columns [[buffer(7)]],
    constant uint &tokens [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint first_row = (group * simds + simd) * 2;
    if (first_row >= rows) return;
    Int3Rows<4> m;
    int3_rows_into<4>(m, 0, gate, gate_groups, rows, columns, first_row, 2);
    int3_rows_into<4>(m, 2, up, up_groups, rows, columns, first_row, 2);
    const MvInput<T> x = mv_input<T>(input, columns, tokens);
    float acc[4 * T];
    int3_mv_core<4, T>(m, x, columns, lane, acc);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2; ++r) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < T; ++t) {
            if (lane == r * T + t && t < tokens && first_row + r < rows) {
                output[ulong(t) * rows + first_row + r] = yowie_silu(acc[r * T + t]) * acc[(2 + r) * T + t];
            }
        }
    }
}
template [[host_name("int3_mv_swiglu_1")]] [[kernel]] void int3_mv_swiglu<1>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const float *, device float *, constant uint &, constant uint &, constant uint &,
    uint, uint, uint, uint);
template [[host_name("int3_mv_swiglu_2")]] [[kernel]] void int3_mv_swiglu<2>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const float *, device float *, constant uint &, constant uint &, constant uint &,
    uint, uint, uint, uint);
template [[host_name("int3_mv_swiglu_3")]] [[kernel]] void int3_mv_swiglu<3>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const float *, device float *, constant uint &, constant uint &, constant uint &,
    uint, uint, uint, uint);
template [[host_name("int3_mv_swiglu_4")]] [[kernel]] void int3_mv_swiglu<4>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const float *, device float *, constant uint &, constant uint &, constant uint &,
    uint, uint, uint, uint);

// Wide `simdgroup_float8x8` INT3_G64 GEMM (`columns % 128 == 0`, 8-token tiles, `TILES` x 8 output rows).
template<uint TILES, uint SPLIT>
static inline void int3_wide(
    device const uchar *weights, device const half2 *groups, device const float *input,
    device float *output, uint rows, uint columns, uint tokens, uint2 group, uint simd,
    uint lane, threadgroup float *shared
) {
    const uint row_group = group.x;
    const uint token_offset = group.y * 8;
    const uint chunk_tokens = min(8u, tokens - token_offset);
    input += ulong(token_offset) * columns;
    output += ulong(token_offset) * rows;
    constexpr uint split = SPLIT;
    const uint quad = lane / 4;
    const uint fm = (quad & 4) + ((lane / 2) % 4);
    const uint fn = (quad & 2) * 2 + (lane % 2) * 2;
    const uint first_row = row_group * 8 * TILES;
    const uint row_groups = columns / 64;
    const uint row_code_bytes = row_groups * 24;
    device const float *x_row = input + ulong(fm % chunk_tokens) * columns;
    device const uchar *w_rows[2 * TILES];
    device const half2 *g_rows[2 * TILES];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2 * TILES; ++r) {
        const uint row = min(first_row + 8 * (r / 2) + fn + r % 2, rows - 1);
        w_rows[r] = weights + ulong(row) * row_code_bytes;
        g_rows[r] = groups + ulong(row) * row_groups;
    }
    simdgroup_float8x8 sums[TILES];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < TILES; ++i) sums[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const float *x_fast = x_row + 16 * fn;
    for (uint start = simd * 128; start < columns; start += split * 128) {
        const uint col_w = start + 16 * fm;
        const uint g = col_w / 64, k0 = (col_w & 63u) / 8;
        float w[2 * TILES][16];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2 * TILES; ++r) {
            device const uchar *grp = w_rows[r] + ulong(g) * 24;
            const float2 sb = float2(g_rows[r][g]);
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 2; ++q) {
                const uint k = k0 + q;
                const uint lo16 = uint(reinterpret_cast<device const ushort *>(grp)[k]);
                const uint hi8 = uint(grp[16 + k]);
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 8; ++e) {
                    const float code = float(((lo16 >> (2 * e)) & 3u) | (((hi8 >> e) & 1u) << 2));
                    w[r][8 * q + e] = fma(code, sb.x, sb.y);
                }
            }
        }
        float xa[16], xb[16];
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q) {
            const float4 a = *reinterpret_cast<device const float4 *>(x_fast + start + 4 * q);
            const float4 b = *reinterpret_cast<device const float4 *>(x_fast + start + 16 + 4 * q);
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; ++e) {
                xa[4 * q + e] = a[e];
                xb[4 * q + e] = b[e];
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 16; ++j) {
            simdgroup_float8x8 x;
            x.thread_elements()[0] = xa[j];
            x.thread_elements()[1] = xb[j];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < TILES; ++i) {
                simdgroup_float8x8 b;
                b.thread_elements()[0] = w[2 * i][j];
                b.thread_elements()[1] = w[2 * i + 1][j];
                simdgroup_multiply_accumulate(sums[i], x, b, sums[i]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < TILES; ++i) {
        simdgroup_store(sums[i], shared + (simd * TILES + i) * 64, 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        for (uint i = 0; i < TILES; ++i) {
            for (uint idx = lane; idx < 64; idx += 32) {
                const uint t = idx / 8, col = idx % 8;
                if (t < chunk_tokens && first_row + i * 8 + col < rows) {
                    float total = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint s = 0; s < split; ++s) total += shared[(s * TILES + i) * 64 + idx];
                    output[ulong(t) * rows + first_row + i * 8 + col] = total;
                }
            }
        }
    }
}

template<uint SPLIT>
[[kernel]] void int3_wide_1(
    device const uchar *weights [[buffer(0)]], device const half2 *groups [[buffer(1)]],
    device const float *input [[buffer(2)]], device float *output [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &columns [[buffer(5)]],
    constant uint &tokens [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared[SPLIT * 64];
    int3_wide<1, SPLIT>(weights, groups, input, output, rows, columns, tokens, group, simd, lane, shared);
}
template [[host_name("int3_wide_s2")]] [[kernel]] void int3_wide_1<2>(
    device const uchar *, device const half2 *, device const float *, device float *,
    constant uint &, constant uint &, constant uint &, uint2, uint, uint);
template [[host_name("int3_wide_s8")]] [[kernel]] void int3_wide_1<8>(
    device const uchar *, device const half2 *, device const float *, device float *,
    constant uint &, constant uint &, constant uint &, uint2, uint, uint);

// Wide `simdgroup_float8x8` fused INT3_G64 SwiGLU (`silu(x @ gate^T) * (x @ up^T)`).
template<uint SPLIT>
[[kernel]] void int3_wide_swiglu(
    device const uchar *gate_weights [[buffer(0)]], device const half2 *gate_groups [[buffer(1)]],
    device const uchar *up_weights [[buffer(2)]], device const half2 *up_groups [[buffer(3)]],
    device const float *input [[buffer(4)]], device float *output [[buffer(5)]],
    constant uint &rows [[buffer(6)]], constant uint &columns [[buffer(7)]],
    constant uint &tokens [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared[2 * SPLIT * 64];
    const uint row_group = group.x;
    const uint token_offset = group.y * 8;
    const uint chunk_tokens = min(8u, tokens - token_offset);
    input += ulong(token_offset) * columns;
    output += ulong(token_offset) * rows;
    constexpr uint split = SPLIT;
    const uint quad = lane / 4;
    const uint fm = (quad & 4) + ((lane / 2) % 4);
    const uint fn = (quad & 2) * 2 + (lane % 2) * 2;
    const uint first_row = row_group * 8;
    const uint row_groups = columns / 64;
    const uint row_code_bytes = row_groups * 24;
    device const float *x_fast = input + ulong(fm % chunk_tokens) * columns + 16 * fn;
    device const uchar *wg_rows[2], *wu_rows[2];
    device const half2 *gg_rows[2], *gu_rows[2];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2; ++r) {
        const uint row = min(first_row + fn + r, rows - 1);
        wg_rows[r] = gate_weights + ulong(row) * row_code_bytes;
        gg_rows[r] = gate_groups + ulong(row) * row_groups;
        wu_rows[r] = up_weights + ulong(row) * row_code_bytes;
        gu_rows[r] = up_groups + ulong(row) * row_groups;
    }
    simdgroup_float8x8 sum_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 sum_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint start = simd * 128; start < columns; start += split * 128) {
        const uint col_w = start + 16 * fm;
        const uint g = col_w / 64, k0 = (col_w & 63u) / 8;
        float wg[2][16], wu[2][16];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            device const uchar *gg = wg_rows[r] + ulong(g) * 24;
            device const uchar *gu = wu_rows[r] + ulong(g) * 24;
            const float2 sbg = float2(gg_rows[r][g]);
            const float2 sbu = float2(gu_rows[r][g]);
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 2; ++q) {
                const uint k = k0 + q;
                const uint log16 = uint(reinterpret_cast<device const ushort *>(gg)[k]);
                const uint hig8 = uint(gg[16 + k]);
                const uint lou16 = uint(reinterpret_cast<device const ushort *>(gu)[k]);
                const uint hiu8 = uint(gu[16 + k]);
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 8; ++e) {
                    const float cg = float(((log16 >> (2 * e)) & 3u) | (((hig8 >> e) & 1u) << 2));
                    const float cu = float(((lou16 >> (2 * e)) & 3u) | (((hiu8 >> e) & 1u) << 2));
                    wg[r][8 * q + e] = fma(cg, sbg.x, sbg.y);
                    wu[r][8 * q + e] = fma(cu, sbu.x, sbu.y);
                }
            }
        }
        float xa[16], xb[16];
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q) {
            const float4 a = *reinterpret_cast<device const float4 *>(x_fast + start + 4 * q);
            const float4 b = *reinterpret_cast<device const float4 *>(x_fast + start + 16 + 4 * q);
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4; ++e) {
                xa[4 * q + e] = a[e];
                xb[4 * q + e] = b[e];
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 16; ++j) {
            simdgroup_float8x8 x;
            x.thread_elements()[0] = xa[j];
            x.thread_elements()[1] = xb[j];
            simdgroup_float8x8 bg, bu;
            bg.thread_elements()[0] = wg[0][j];
            bg.thread_elements()[1] = wg[1][j];
            bu.thread_elements()[0] = wu[0][j];
            bu.thread_elements()[1] = wu[1][j];
            simdgroup_multiply_accumulate(sum_g, x, bg, sum_g);
            simdgroup_multiply_accumulate(sum_u, x, bu, sum_u);
        }
    }
    simdgroup_store(sum_g, shared + simd * 64, 8);
    simdgroup_store(sum_u, shared + (split + simd) * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        for (uint idx = lane; idx < 64; idx += 32) {
            const uint t = idx / 8, col = idx % 8;
            if (t < chunk_tokens && first_row + col < rows) {
                float tg = 0.0f, tu = 0.0f;
                #pragma clang loop unroll(full)
                for (uint s = 0; s < split; ++s) {
                    tg += shared[s * 64 + idx];
                    tu += shared[(split + s) * 64 + idx];
                }
                output[ulong(t) * rows + first_row + col] = yowie_silu(tg) * tu;
            }
        }
    }
}
template [[host_name("int3_wide_swiglu_s2")]] [[kernel]] void int3_wide_swiglu<2>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const float *, device float *, constant uint &, constant uint &, constant uint &,
    uint2, uint, uint);
template [[host_name("int3_wide_swiglu_s8")]] [[kernel]] void int3_wide_swiglu<8>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const float *, device float *, constant uint &, constant uint &, constant uint &,
    uint2, uint, uint);

// Gather token embeddings from INT3_G64 table (`codes` [vocab, (width/64)*24], `groups` [vocab, width/64] half2)
kernel void embed_gather_int3(
    device const uchar *codes [[buffer(0)]],
    device const half2 *groups [[buffer(1)]],
    device const uint *token_ids [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &width [[buffer(4)]],
    constant uint &vocab [[buffer(5)]],
    constant uint &tokens [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= tokens * width) return;
    const uint t = gid / width, c = gid % width;
    const uint id = token_ids[t];
    if (id >= vocab) {
        output[gid] = 0.0f;
        return;
    }
    const uint row_groups = width / 64;
    const uint g = c / 64, local = c & 63u;
    const uint k = local / 8, e = local & 7u;
    device const uchar *grp = codes + (ulong(id) * row_groups + g) * 24;
    const uint lo16 = uint(reinterpret_cast<device const ushort *>(grp)[k]);
    const uint hi8 = uint(grp[16 + k]);
    const float q = float(((lo16 >> (2 * e)) & 3u) | (((hi8 >> e) & 1u) << 2));
    const float2 sb = float2(groups[ulong(id) * row_groups + g]);
    output[gid] = fma(q, sb.x, sb.y);
}

// Fused INT3_G64 embedding gather + 512-block Signed Hadamard inverse rotation!
kernel void embed_gather_int3_fwht512(
    device const uchar *codes [[buffer(0)]],
    device const half2 *groups [[buffer(1)]],
    device const uint *token_ids [[buffer(2)]],
    device const float *signs [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant uint &blocks_per_row [[buffer(5)]],
    constant uint &vocab [[buffer(6)]],
    uint block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float shared[512];
    const uint token = block / blocks_per_row;
    const uint b = block % blocks_per_row;
    const uint width = blocks_per_row * 512;
    const uint id = token_ids[token];
    if (id >= vocab) {
        const ulong base = ulong(block) * 512;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) output[base + i * 64 + tid] = 0.0f;
        return;
    }
    const uint row_groups = width / 64;
    const uint g_base = b * 8;
    float values[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        const uint g = g_base + i;
        const uint k = tid / 8, e = tid & 7u;
        device const uchar *grp = codes + (ulong(id) * row_groups + g) * 24;
        const uint lo16 = uint(reinterpret_cast<device const ushort *>(grp)[k]);
        const uint hi8 = uint(grp[16 + k]);
        const float q = float(((lo16 >> (2 * e)) & 3u) | (((hi8 >> e) & 1u) << 2));
        const float2 sb = float2(groups[ulong(id) * row_groups + g]);
        values[i] = fma(q, sb.x, sb.y);
    }
    fwht_512_values<true>(values, signs, output, blocks_per_row, block, tid, shared);
}
