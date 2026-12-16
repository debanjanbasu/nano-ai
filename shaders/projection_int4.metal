// Group-64 INT4 projection kernels (section 2 of the former projection.metal).

#include "common.h"

#include "projection_common.h"

// ============================================================================
// 2. Group-64 INT4 Kernels
// ============================================================================

// Small-batch (1..2 tokens) INT4_G64 matmul: one SIMD group owns `R` rows. Each lane covers 8
// consecutive columns (one `uint` of codes per row) per 256-column step, so every weight byte is
// read once for all tokens and the activations stay in 9T registers. Token rows past `tokens`
// re-read the last row and are never stored. 3+ tokens use the `simdgroup_matrix` kernels below,
// whose 8-token tiles are compute-bound but cheaper than 3+ scalar FMA streams on Apple GPUs.

template<uint R>
struct Int4Rows {
    device const uint *codes[R];
    device const half2 *groups[R];
};

template<uint R>
static inline void int4_rows_into(
    thread Int4Rows<R> &m, uint slot, device const uchar *weights, device const half2 *groups,
    uint rows, uint columns, uint first_row, uint count
) {
    const uint row_groups = (columns + 63) / 64;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < count; ++r) {
        const uint row = min(first_row + r, rows - 1);
        m.codes[slot + r] = reinterpret_cast<device const uint *>(weights + ulong(row) * row_groups * 32);
        m.groups[slot + r] = groups + ulong(row) * row_groups;
    }
}



template<uint R, uint T>
static inline void int4_mv_core(
    thread const Int4Rows<R> &m, thread const MvInput<T> &x, uint columns, uint lane,
    thread float *acc
) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < R * T; ++i) acc[i] = 0.0f;
    for (uint c = lane * 8; c < columns; c += 256) {
        float4 xe[T], xo[T];
        float xs[T];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < T; ++t) {
            const float4 a = *reinterpret_cast<device const float4 *>(x.rows[t] + c);
            const float4 b = *reinterpret_cast<device const float4 *>(x.rows[t] + c + 4);
            xe[t] = float4(a.xz, b.xz);
            xo[t] = float4(a.yw, b.yw);
            const float4 s = a + b;
            xs[t] = (s.x + s.y) + (s.z + s.w);
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) {
            const uint bits = m.codes[r][c / 8];
            const float2 sb = float2(m.groups[r][c / 64]);
            const float4 lo = float4(as_type<uchar4>(bits & 0x0F0F0F0Fu));
            const float4 hi = float4(as_type<uchar4>((bits >> 4) & 0x0F0F0F0Fu));
            #pragma clang loop unroll(full)
            for (uint t = 0; t < T; ++t) {
                const float d = dot(lo, xe[t]) + dot(hi, xo[t]);
                acc[r * T + t] = fma(sb.x, d, fma(sb.y, xs[t], acc[r * T + t]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < R * T; ++i) acc[i] = simd_sum(acc[i]);
}


template<uint T>
static inline void int4_mv_block(
    device const uchar *weights, device const half2 *groups, thread const MvInput<T> &x,
    device float *output, uint rows, uint columns, uint tokens, uint first_row, uint lane
) {
    Int4Rows<MV_ROWS> m;
    int4_rows_into<MV_ROWS>(m, 0, weights, groups, rows, columns, first_row, MV_ROWS);
    float acc[MV_ROWS * T];
    int4_mv_core<MV_ROWS, T>(m, x, columns, lane, acc);
    mv_store<MV_ROWS, T>(acc, output, rows, first_row, tokens, lane);
}

// Grid: ceil(rows / 8) threadgroups of 64 threads (2 SIMD groups x 4 rows).
template<uint T>
[[kernel]] void int4_mv(
    device const uchar *weights [[buffer(0)]], device const half2 *groups [[buffer(1)]],
    device const float *input [[buffer(2)]], device float *output [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &columns [[buffer(5)]],
    constant uint &tokens [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint first_row = (group * simds + simd) * MV_ROWS;
    if (first_row >= rows) return;
    const MvInput<T> x = mv_input<T>(input, columns, tokens);
    int4_mv_block<T>(weights, groups, x, output, rows, columns, tokens, first_row, lane);
}
template [[host_name("int4_mv_1")]] [[kernel]] void int4_mv<1>(
    device const uchar *, device const half2 *, device const float *, device float *,
    constant uint &, constant uint &, constant uint &, uint, uint, uint, uint);
template [[host_name("int4_mv_2")]] [[kernel]] void int4_mv<2>(
    device const uchar *, device const half2 *, device const float *, device float *,
    constant uint &, constant uint &, constant uint &, uint, uint, uint, uint);
template [[host_name("int4_mv_3")]] [[kernel]] void int4_mv<3>(
    device const uchar *, device const half2 *, device const float *, device float *,
    constant uint &, constant uint &, constant uint &, uint, uint, uint, uint);
template [[host_name("int4_mv_4")]] [[kernel]] void int4_mv<4>(
    device const uchar *, device const half2 *, device const float *, device float *,
    constant uint &, constant uint &, constant uint &, uint, uint, uint, uint);

// Up to three INT4 matrices sharing one input (Q/K/V or K/V): `dims` = (rows0, rows1, rows2, columns),
// every `rows_i` a multiple of 4; a zero-row matrix is skipped.
// Grid: ceil((rows0 + rows1 + rows2) / 8) threadgroups of 64 threads.
template<uint T>
[[kernel]] void int4_mv3(
    device const uchar *w0 [[buffer(0)]], device const half2 *g0 [[buffer(1)]],
    device const uchar *w1 [[buffer(2)]], device const half2 *g1 [[buffer(3)]],
    device const uchar *w2 [[buffer(4)]], device const half2 *g2 [[buffer(5)]],
    device const float *input [[buffer(6)]],
    device float *out0 [[buffer(7)]], device float *out1 [[buffer(8)]], device float *out2 [[buffer(9)]],
    constant uint4 &dims [[buffer(10)]], constant uint &tokens [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint first_row = (group * simds + simd) * MV_ROWS;
    const MvInput<T> x = mv_input<T>(input, dims.w, tokens);
    if (first_row < dims.x) {
        int4_mv_block<T>(w0, g0, x, out0, dims.x, dims.w, tokens, first_row, lane);
        return;
    }
    first_row -= dims.x;
    if (first_row < dims.y) {
        int4_mv_block<T>(w1, g1, x, out1, dims.y, dims.w, tokens, first_row, lane);
        return;
    }
    first_row -= dims.y;
    if (first_row < dims.z) int4_mv_block<T>(w2, g2, x, out2, dims.z, dims.w, tokens, first_row, lane);
}
template [[host_name("int4_mv3_1")]] [[kernel]] void int4_mv3<1>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const uchar *, device const half2 *, device const float *, device float *, device float *,
    device float *, constant uint4 &, constant uint &, uint, uint, uint, uint);
template [[host_name("int4_mv3_2")]] [[kernel]] void int4_mv3<2>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const uchar *, device const half2 *, device const float *, device float *, device float *,
    device float *, constant uint4 &, constant uint &, uint, uint, uint, uint);
template [[host_name("int4_mv3_3")]] [[kernel]] void int4_mv3<3>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const uchar *, device const half2 *, device const float *, device float *, device float *,
    device float *, constant uint4 &, constant uint &, uint, uint, uint, uint);
template [[host_name("int4_mv3_4")]] [[kernel]] void int4_mv3<4>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const uchar *, device const half2 *, device const float *, device float *, device float *,
    device float *, constant uint4 &, constant uint &, uint, uint, uint, uint);

// Fused Gated DeltaNet input projection: BF16 `in_proj_a` / `in_proj_b` ([ab_rows, columns] each)
// in the first SIMD groups, then INT4 `in_proj_qkv` and `in_proj_z`.
// `dims` = (rows_qkv, rows_z, ab_rows, columns). Grid: ceil((2 ab_rows + rows_qkv + rows_z) / 8) x 64.
template<uint T>
[[kernel]] void int4_mv_gdn(
    device const uchar *w_qkv [[buffer(0)]], device const half2 *g_qkv [[buffer(1)]],
    device const uchar *w_z [[buffer(2)]], device const half2 *g_z [[buffer(3)]],
    device const ushort *w_a [[buffer(4)]], device const ushort *w_b [[buffer(5)]],
    device const float *input [[buffer(6)]],
    device float *out_qkv [[buffer(7)]], device float *out_z [[buffer(8)]],
    device float *out_a [[buffer(9)]], device float *out_b [[buffer(10)]],
    constant uint4 &dims [[buffer(11)]], constant uint &tokens [[buffer(12)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint first_row = (group * simds + simd) * MV_ROWS;
    const MvInput<T> x = mv_input<T>(input, dims.w, tokens);
    if (first_row < 2 * dims.z) {
        const bool is_b = first_row >= dims.z;
        const uint row = first_row - (is_b ? dims.z : 0);
        float acc[MV_ROWS * T];
        bf16_mv_core<MV_ROWS, T>(is_b ? w_b : w_a, dims.z, row, x, dims.w, lane, acc);
        mv_store<MV_ROWS, T>(acc, is_b ? out_b : out_a, dims.z, row, tokens, lane);
        return;
    }
    first_row -= 2 * dims.z;
    if (first_row < dims.x) {
        int4_mv_block<T>(w_qkv, g_qkv, x, out_qkv, dims.x, dims.w, tokens, first_row, lane);
        return;
    }
    first_row -= dims.x;
    if (first_row < dims.y) int4_mv_block<T>(w_z, g_z, x, out_z, dims.y, dims.w, tokens, first_row, lane);
}
template [[host_name("int4_mv_gdn_1")]] [[kernel]] void int4_mv_gdn<1>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const ushort *, device const ushort *, device const float *, device float *, device float *,
    device float *, device float *, constant uint4 &, constant uint &, uint, uint, uint, uint);
template [[host_name("int4_mv_gdn_2")]] [[kernel]] void int4_mv_gdn<2>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const ushort *, device const ushort *, device const float *, device float *, device float *,
    device float *, device float *, constant uint4 &, constant uint &, uint, uint, uint, uint);
template [[host_name("int4_mv_gdn_3")]] [[kernel]] void int4_mv_gdn<3>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const ushort *, device const ushort *, device const float *, device float *, device float *,
    device float *, device float *, constant uint4 &, constant uint &, uint, uint, uint, uint);
template [[host_name("int4_mv_gdn_4")]] [[kernel]] void int4_mv_gdn<4>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const ushort *, device const ushort *, device const float *, device float *, device float *,
    device float *, device float *, constant uint4 &, constant uint &, uint, uint, uint, uint);

// Fused SwiGLU: each SIMD group computes 2 gate + the same 2 up rows, then `silu(gate) * up`.
// Grid: ceil(rows / 4) threadgroups of 64 threads.
template<uint T>
[[kernel]] void int4_mv_swiglu(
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
    Int4Rows<4> m;
    int4_rows_into<4>(m, 0, gate, gate_groups, rows, columns, first_row, 2);
    int4_rows_into<4>(m, 2, up, up_groups, rows, columns, first_row, 2);
    const MvInput<T> x = mv_input<T>(input, columns, tokens);
    float acc[4 * T];
    int4_mv_core<4, T>(m, x, columns, lane, acc);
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
template [[host_name("int4_mv_swiglu_1")]] [[kernel]] void int4_mv_swiglu<1>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const float *, device float *, constant uint &, constant uint &, constant uint &,
    uint, uint, uint, uint);
template [[host_name("int4_mv_swiglu_2")]] [[kernel]] void int4_mv_swiglu<2>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const float *, device float *, constant uint &, constant uint &, constant uint &,
    uint, uint, uint, uint);
template [[host_name("int4_mv_swiglu_3")]] [[kernel]] void int4_mv_swiglu<3>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const float *, device float *, constant uint &, constant uint &, constant uint &,
    uint, uint, uint, uint);
template [[host_name("int4_mv_swiglu_4")]] [[kernel]] void int4_mv_swiglu<4>(
    device const uchar *, device const half2 *, device const uchar *, device const half2 *,
    device const float *, device float *, constant uint &, constant uint &, constant uint &,
    uint, uint, uint, uint);

// `SPLIT` SIMD groups share each tile's columns (8 on wide GPUs; fewer keeps small GPUs from
// spending most of each threadgroup on the cross-SIMD reduction).
template<uint TILES, uint SPLIT>
static inline void int4_wide(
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
    const uint row_groups = (columns + 63) / 64;
    const uint row_code_bytes = row_groups * 32;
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
    if (columns % 128 == 0) {
        device const float *x_fast = x_row + 16 * fn;
        for (uint start = simd * 128; start < columns; start += split * 128) {
            float w[2 * TILES][16];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2 * TILES; ++r) {
                const uint2 bits = *reinterpret_cast<device const uint2 *>(w_rows[r] + start / 2 + 8 * fm);
                const float2 sb = float2(g_rows[r][(start + 16 * fm) / 64]);
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 2; ++q) {
                    const float4 lo = float4(as_type<uchar4>(bits[q] & 0x0F0F0F0Fu));
                    const float4 hi = float4(as_type<uchar4>((bits[q] >> 4) & 0x0F0F0F0Fu));
                    #pragma clang loop unroll(full)
                    for (uint e = 0; e < 4; ++e) {
                        w[r][8 * q + 2 * e] = fma(lo[e], sb.x, sb.y);
                        w[r][8 * q + 2 * e + 1] = fma(hi[e], sb.x, sb.y);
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
    } else {
        const uint num_chunks = (columns + 127) / 128;
        for (uint chunk = simd; chunk < num_chunks; chunk += split) {
            const uint start = chunk * 128;
            float w[2 * TILES][16];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 2 * TILES; ++r) {
                const uint col_w = start + 16 * fm;
                if (col_w < columns) {
                    const uint2 bits = *reinterpret_cast<device const uint2 *>(w_rows[r] + col_w / 2);
                    const float2 sb = float2(g_rows[r][col_w / 64]);
                    #pragma clang loop unroll(full)
                    for (uint q = 0; q < 2; ++q) {
                        const float4 lo = float4(as_type<uchar4>(bits[q] & 0x0F0F0F0Fu));
                        const float4 hi = float4(as_type<uchar4>((bits[q] >> 4) & 0x0F0F0F0Fu));
                        #pragma clang loop unroll(full)
                        for (uint e = 0; e < 4; ++e) {
                            const uint idx = 8 * q + 2 * e;
                            w[r][idx] = (col_w + idx < columns) ? fma(lo[e], sb.x, sb.y) : 0.0f;
                            w[r][idx + 1] = (col_w + idx + 1 < columns) ? fma(hi[e], sb.x, sb.y) : 0.0f;
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 16; ++j) w[r][j] = 0.0f;
                }
            }
            float xa[16], xb[16];
            const uint col_x = start + 16 * fn;
            if (col_x + 32 <= columns) {
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4; ++q) {
                    const float4 a = *reinterpret_cast<device const float4 *>(x_row + col_x + 4 * q);
                    const float4 b = *reinterpret_cast<device const float4 *>(x_row + col_x + 16 + 4 * q);
                    #pragma clang loop unroll(full)
                    for (uint e = 0; e < 4; ++e) {
                        xa[4 * q + e] = a[e];
                        xb[4 * q + e] = b[e];
                    }
                }
            } else if (col_x < columns) {
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4; ++q) {
                    const float4 a = (col_x + 4 * q < columns)
                        ? *reinterpret_cast<device const float4 *>(x_row + col_x + 4 * q)
                        : float4(0.0f);
                    const float4 b = (col_x + 16 + 4 * q < columns)
                        ? *reinterpret_cast<device const float4 *>(x_row + col_x + 16 + 4 * q)
                        : float4(0.0f);
                    #pragma clang loop unroll(full)
                    for (uint e = 0; e < 4; ++e) {
                        xa[4 * q + e] = a[e];
                        xb[4 * q + e] = b[e];
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 16; ++j) {
                    xa[j] = 0.0f;
                    xb[j] = 0.0f;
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
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < TILES; ++i) {
        shared[(i * split + simd) * 64 + lane * 2] = sums[i].thread_elements()[0];
        shared[(i * split + simd) * 64 + lane * 2 + 1] = sums[i].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (fm >= chunk_tokens) return;
    for (uint tile = simd; tile < TILES; tile += split) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            float total = 0.0f;
            #pragma clang loop unroll(full)
            for (uint s = 0; s < split; ++s) total += shared[(tile * split + s) * 64 + lane * 2 + r];
            const uint row = first_row + 8 * tile + fn + r;
            if (row < rows) output[ulong(fm) * rows + row] = total;
        }
    }
}

template<uint S>
[[kernel]] void int4_matmul_wide(
    device const uchar *weights [[buffer(0)]], device const half2 *groups [[buffer(1)]],
    device const float *input [[buffer(2)]], device float *output [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &columns [[buffer(5)]],
    constant uint &tokens [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared[S * 64];
    int4_wide<1, S>(weights, groups, input, output, rows, columns, tokens, group, simd, lane, shared);
}

template<uint S>
[[kernel]] void int4_matmul_wide_2(
    device const uchar *weights [[buffer(0)]], device const half2 *groups [[buffer(1)]],
    device const float *input [[buffer(2)]], device float *output [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &columns [[buffer(5)]],
    constant uint &tokens [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared[2 * S * 64];
    int4_wide<2, S>(weights, groups, input, output, rows, columns, tokens, group, simd, lane, shared);
}

// `lm_head`-sized matrices: 32 rows per threadgroup reuse each input fragment four times.
template<uint S>
[[kernel]] void int4_matmul_wide_4(
    device const uchar *weights [[buffer(0)]], device const half2 *groups [[buffer(1)]],
    device const float *input [[buffer(2)]], device float *output [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &columns [[buffer(5)]],
    constant uint &tokens [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared[4 * S * 64];
    int4_wide<4, S>(weights, groups, input, output, rows, columns, tokens, group, simd, lane, shared);
}

template<uint S>
[[kernel]] void int4_matmul_wide_concat3(
    device const uchar *w0 [[buffer(0)]], device const half2 *g0 [[buffer(1)]],
    device const uchar *w1 [[buffer(2)]], device const half2 *g1 [[buffer(3)]],
    device const uchar *w2 [[buffer(4)]], device const half2 *g2 [[buffer(5)]],
    device const float *input [[buffer(6)]],
    device float *out0 [[buffer(7)]], device float *out1 [[buffer(8)]], device float *out2 [[buffer(9)]],
    constant uint &rows0 [[buffer(10)]], constant uint &rows1 [[buffer(11)]], constant uint &rows2 [[buffer(12)]],
    constant uint &columns [[buffer(13)]], constant uint &tokens [[buffer(14)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared[S * 64];
    const uint g0_cnt = rows0 / 8;
    const uint g1_cnt = rows1 / 8;
    if (group.x < g0_cnt) {
        int4_wide<1, S>(w0, g0, input, out0, rows0, columns, tokens, group, simd, lane, shared);
    } else if (group.x < g0_cnt + g1_cnt) {
        int4_wide<1, S>(w1, g1, input, out1, rows1, columns, tokens, uint2(group.x - g0_cnt, group.y), simd, lane, shared);
    } else {
        int4_wide<1, S>(w2, g2, input, out2, rows2, columns, tokens, uint2(group.x - g0_cnt - g1_cnt, group.y), simd, lane, shared);
    }
}

template<uint S>
[[kernel]] void int4_matmul_wide_2_concat2(
    device const uchar *w0 [[buffer(0)]], device const half2 *g0 [[buffer(1)]],
    device const uchar *w1 [[buffer(2)]], device const half2 *g1 [[buffer(3)]],
    device const float *input [[buffer(4)]],
    device float *out0 [[buffer(5)]], device float *out1 [[buffer(6)]],
    constant uint &rows0 [[buffer(7)]], constant uint &rows1 [[buffer(8)]],
    constant uint &columns [[buffer(9)]], constant uint &tokens [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared[2 * S * 64];
    const uint g0_cnt = rows0 / 16;
    if (group.x < g0_cnt) {
        int4_wide<2, S>(w0, g0, input, out0, rows0, columns, tokens, group, simd, lane, shared);
    } else {
        int4_wide<2, S>(w1, g1, input, out1, rows1, columns, tokens, uint2(group.x - g0_cnt, group.y), simd, lane, shared);
    }
}

template<uint S>
[[kernel]] void int4_matmul_wide_swiglu(
    device const uchar *gate_weights [[buffer(0)]], device const half2 *gate_groups [[buffer(1)]],
    device const uchar *up_weights [[buffer(2)]], device const half2 *up_groups [[buffer(3)]],
    device const float *input [[buffer(4)]], device float *output [[buffer(5)]],
    constant uint &rows [[buffer(6)]], constant uint &columns [[buffer(7)]],
    constant uint &tokens [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared[2 * S * 64];
    const uint row_group = group.x;
    const uint token_offset = group.y * 8;
    const uint chunk_tokens = min(8u, tokens - token_offset);
    input += ulong(token_offset) * columns;
    output += ulong(token_offset) * rows;
    constexpr uint split = S;
    const uint quad = lane / 4;
    const uint fm = (quad & 4) + ((lane / 2) % 4);
    const uint fn = (quad & 2) * 2 + (lane % 2) * 2;
    const uint first_row = row_group * 8;
    const uint row_groups = columns / 64;
    const uint row_code_bytes = row_groups * 32;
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
        float wg[2][16], wu[2][16];
        const uint grp_idx = (start + 16 * fm) / 64;
        const uint code_off = start / 2 + 8 * fm;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            const uint2 bits_g = *reinterpret_cast<device const uint2 *>(wg_rows[r] + code_off);
            const float2 sb_g = float2(gg_rows[r][grp_idx]);
            const uint2 bits_u = *reinterpret_cast<device const uint2 *>(wu_rows[r] + code_off);
            const float2 sb_u = float2(gu_rows[r][grp_idx]);
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 2; ++q) {
                const float4 lo_g = float4(as_type<uchar4>(bits_g[q] & 0x0F0F0F0Fu));
                const float4 hi_g = float4(as_type<uchar4>((bits_g[q] >> 4) & 0x0F0F0F0Fu));
                const float4 lo_u = float4(as_type<uchar4>(bits_u[q] & 0x0F0F0F0Fu));
                const float4 hi_u = float4(as_type<uchar4>((bits_u[q] >> 4) & 0x0F0F0F0Fu));
                #pragma clang loop unroll(full)
                for (uint e = 0; e < 4; ++e) {
                    wg[r][8 * q + 2 * e] = fma(lo_g[e], sb_g.x, sb_g.y);
                    wg[r][8 * q + 2 * e + 1] = fma(hi_g[e], sb_g.x, sb_g.y);
                    wu[r][8 * q + 2 * e] = fma(lo_u[e], sb_u.x, sb_u.y);
                    wu[r][8 * q + 2 * e + 1] = fma(hi_u[e], sb_u.x, sb_u.y);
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
    shared[simd * 64 + lane * 2] = sum_g.thread_elements()[0];
    shared[simd * 64 + lane * 2 + 1] = sum_g.thread_elements()[1];
    shared[(split + simd) * 64 + lane * 2] = sum_u.thread_elements()[0];
    shared[(split + simd) * 64 + lane * 2 + 1] = sum_u.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0 || fm >= chunk_tokens) return;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2; ++r) {
        float gate_val = 0.0f;
        float up_val = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0; s < split; ++s) {
            gate_val += shared[s * 64 + lane * 2 + r];
            up_val += shared[(split + s) * 64 + lane * 2 + r];
        }
        const uint row = first_row + fn + r;
        if (row < rows) output[ulong(fm) * rows + row] = yowie_silu(gate_val) * up_val;
    }
}

// Each wide kernel for 8 SIMD groups per threadgroup (`NAME`) and for 2 (`NAME_s2`, small GPUs).
#define WIDE_MV_ARGS device const uchar *, device const half2 *, device const float *, device float *, \
    constant uint &, constant uint &, constant uint &, uint2, uint, uint
#define WIDE_KERNELS(S, SUFFIX) \
template [[host_name("int4_matmul_wide" SUFFIX)]] [[kernel]] void int4_matmul_wide<S>(WIDE_MV_ARGS); \
template [[host_name("int4_matmul_wide_2" SUFFIX)]] [[kernel]] void int4_matmul_wide_2<S>(WIDE_MV_ARGS); \
template [[host_name("int4_matmul_wide_4" SUFFIX)]] [[kernel]] void int4_matmul_wide_4<S>(WIDE_MV_ARGS); \
template [[host_name("int4_matmul_wide_concat3" SUFFIX)]] [[kernel]] void int4_matmul_wide_concat3<S>( \
    device const uchar *, device const half2 *, device const uchar *, device const half2 *, \
    device const uchar *, device const half2 *, device const float *, device float *, device float *, \
    device float *, constant uint &, constant uint &, constant uint &, constant uint &, constant uint &, \
    uint2, uint, uint); \
template [[host_name("int4_matmul_wide_2_concat2" SUFFIX)]] [[kernel]] void int4_matmul_wide_2_concat2<S>( \
    device const uchar *, device const half2 *, device const uchar *, device const half2 *, \
    device const float *, device float *, device float *, constant uint &, constant uint &, \
    constant uint &, constant uint &, uint2, uint, uint); \
template [[host_name("int4_matmul_wide_swiglu" SUFFIX)]] [[kernel]] void int4_matmul_wide_swiglu<S>( \
    device const uchar *, device const half2 *, device const uchar *, device const half2 *, \
    device const float *, device float *, constant uint &, constant uint &, constant uint &, \
    uint2, uint, uint);
WIDE_KERNELS(8, "")
WIDE_KERNELS(2, "_s2")
