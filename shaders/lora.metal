// Runtime unmerged BF16 LoRA adapter kernels (`y += scale * B @ (A @ x)`).
//
// `A` is stored `[rank, in_dim]` (BF16) and `B` is stored transposed as `B_T` `[rank, out_dim]`
// (BF16) so both kernels read contiguous rows with 100% coalesced SIMD loads.
#include "common.h"

constant uint LORA_MAX_RANK = 128;

// Compute `mid[t, r] = sum_c bf16_to_f32(A[r, c]) * x[t, c]`.
// Grid: (rank, tokens) threadgroups of 64 threads (2 SIMD groups).
kernel void lora_down_bf16(
    device const ushort *a [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *mid [[buffer(2)]],
    constant uint &in_dim [[buffer(3)]],
    constant uint &rank [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[2];
    const uint r = group.x;
    const uint t = group.y;
    if (r >= rank) return;
    device const ushort *a_row = a + ulong(r) * in_dim;
    device const float *x_row = input + ulong(t) * in_dim;

    float sum = 0.0f;
    const uint vec_end = in_dim & ~3u;
    for (uint c = tid * 4; c < vec_end; c += 256) {
        const ushort4 raw = *reinterpret_cast<device const ushort4 *>(a_row + c);
        const float4 w = float4(
            as_type<float>(uint(raw.x) << 16),
            as_type<float>(uint(raw.y) << 16),
            as_type<float>(uint(raw.z) << 16),
            as_type<float>(uint(raw.w) << 16)
        );
        const float4 xv = *reinterpret_cast<device const float4 *>(x_row + c);
        sum += dot(w, xv);
    }
    for (uint c = vec_end + tid; c < in_dim; c += 64) {
        sum = fma(as_type<float>(uint(a_row[c]) << 16), x_row[c], sum);
    }

    sum = simd_sum(sum);
    if (lane == 0) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        mid[ulong(t) * rank + r] = partial[0] + partial[1];
    }
}

// Accumulate `y[t, row] += scale * sum_r bf16_to_f32(B_T[r, row]) * mid[t, r]`.
// Grid: (ceil(out_dim / 64), tokens) threadgroups of 64 threads.
kernel void lora_up_add_bf16(
    device const ushort *b_t [[buffer(0)]],
    device const float *mid [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &out_dim [[buffer(3)]],
    constant uint &rank [[buffer(4)]],
    constant float &scale [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float m[LORA_MAX_RANK];
    const uint t = group.y;
    const uint clamped_rank = min(rank, LORA_MAX_RANK);
    device const float *m_row = mid + ulong(t) * rank;
    for (uint r = tid; r < clamped_rank; r += 64) {
        m[r] = m_row[r] * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = group.x * 64 + tid;
    if (row >= out_dim) return;

    float acc = 0.0f;
    for (uint r = 0; r < clamped_rank; ++r) {
        const float w = as_type<float>(uint(b_t[ulong(r) * out_dim + row]) << 16);
        acc = fma(w, m[r], acc);
    }
    output[ulong(t) * out_dim + row] += acc;
}
