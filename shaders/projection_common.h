// Shared small-batch (1..2 token) matvec helpers for projection.metal splits:

// MV_ROWS row tile, token-row input view, BF16 core, and result store.

// Include after common.h; originally section 2 of projection.metal.

constant constexpr uint MV_ROWS = 4;

template<uint T>
struct MvInput {
    device const float *rows[T];
};

template<uint T>
static inline MvInput<T> mv_input(device const float *input, uint columns, uint tokens) {
    MvInput<T> x;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < T; ++t) x.rows[t] = input + ulong(min(t, tokens - 1)) * columns;
    return x;
}

// BF16 rows (`[rows, columns]` raw `ushort`) with the same lane layout: one `uint4` (8 values) per row.
template<uint R, uint T>
static inline void bf16_mv_core(
    device const ushort *weights, uint rows, uint first_row, thread const MvInput<T> &x, uint columns,
    uint lane, thread float *acc
) {
    device const uint4 *w[R];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) {
        w[r] = reinterpret_cast<device const uint4 *>(weights + ulong(min(first_row + r, rows - 1)) * columns);
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < R * T; ++i) acc[i] = 0.0f;
    for (uint c = lane * 8; c < columns; c += 256) {
        float4 xa[T], xb[T];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < T; ++t) {
            xa[t] = *reinterpret_cast<device const float4 *>(x.rows[t] + c);
            xb[t] = *reinterpret_cast<device const float4 *>(x.rows[t] + c + 4);
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) {
            const uint4 bits = w[r][c / 8];
            const float4 wa = float4(as_type<float>(bits.x << 16), as_type<float>(bits.x & 0xFFFF0000u),
                                     as_type<float>(bits.y << 16), as_type<float>(bits.y & 0xFFFF0000u));
            const float4 wb = float4(as_type<float>(bits.z << 16), as_type<float>(bits.z & 0xFFFF0000u),
                                     as_type<float>(bits.w << 16), as_type<float>(bits.w & 0xFFFF0000u));
            #pragma clang loop unroll(full)
            for (uint t = 0; t < T; ++t) acc[r * T + t] += dot(wa, xa[t]) + dot(wb, xb[t]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < R * T; ++i) acc[i] = simd_sum(acc[i]);
}

template<uint R, uint T>
static inline void mv_store(
    thread const float *acc, device float *output, uint rows, uint first_row, uint tokens, uint lane
) {
    #pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < T; ++t) {
            if (lane == ((r * T + t) & 31) && t < tokens && first_row + r < rows) {
                output[ulong(t) * rows + first_row + r] = acc[r * T + t];
            }
        }
    }
}
