// Shared constants for ops.metal / ops_attn.metal. Include after common.h.

constant constexpr uint MC_WIDTH = 2048;
constant constexpr uint MC_GDN_HEADS = 16;
constant constexpr uint MC_CONV_CHANNELS = 6144;
constant constexpr uint MC_GDN_OUT = 2048;

constant constexpr uint MC_KV_F16 = 0;
constant constexpr uint MC_KV_Q8 = 1;
constant constexpr uint MC_KV_Q4 = 2;
constant constexpr uint MC_KV_Q8_TOKEN_BYTES = 2 * 256 + 2 * 8 * 2; // 544 bytes
constant constexpr uint MC_KV_Q4_TOKEN_BYTES = 2 * 128 + 2 * 8 * 2; // 288 bytes
