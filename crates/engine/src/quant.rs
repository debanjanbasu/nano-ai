//! Quantization and packing codec for `nano-ai`:
//! - `INT4_G64` group-64 affine 4-bit (`codes` two per byte + `half2` `(scale, bias)`)
//! - `INT3_G64` 2+1 bit-plane ternary
//! - `INT8_ROW` symmetric per-row int8
//! - Deterministic 512-block signed-Hadamard transform (FWHT)

use half::f16;
use nano_metal::projection::{HADAMARD_512, INT3_GROUP_BYTES};
use std::simd::f32x16;

/// Deterministic ±1 signs for `columns` (a multiple of 512) using `SplitMix64` seeded with `columns`.
#[must_use]
pub fn deterministic_signs(columns: usize) -> Vec<f32> {
    let mut state = columns as u64 ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(columns);
    for _ in 0..columns {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        out.push(if (z & 1) == 0 { -1.0 } else { 1.0 });
    }
    out
}

/// In-place 512-point Fast Walsh-Hadamard Transform (unnormalized).
fn fwht_512_in_place(block: &mut [f32; HADAMARD_512]) {
    for chunk in block.as_chunks_mut::<16>().0 {
        let mut v = f32x16::from_slice(chunk).to_array();
        let mut len = 1;
        while len < 16 {
            for start in (0..16).step_by(2 * len) {
                for i in 0..len {
                    let a = v[start + i];
                    let b = v[start + len + i];
                    v[start + i] = a + b;
                    v[start + len + i] = a - b;
                }
            }
            len <<= 1;
        }
        *chunk = v;
    }
    let mut len = 16;
    while len < HADAMARD_512 {
        for start in (0..HADAMARD_512).step_by(2 * len) {
            for i in (0..len).step_by(16) {
                let a = f32x16::from_slice(&block[start + i..start + i + 16]);
                let b = f32x16::from_slice(&block[start + len + i..start + len + i + 16]);
                (a + b).copy_to_slice(&mut block[start + i..start + i + 16]);
                (a - b).copy_to_slice(&mut block[start + len + i..start + len + i + 16]);
            }
        }
        len <<= 1;
    }
}

/// Forward signed 512-block Hadamard transform of a row: `y_b = H_512 (s_b * x_b) / sqrt(512)`.
pub fn fwht512_forward_row(row: &mut [f32], signs: &[f32]) {
    let norm = f32x16::splat((HADAMARD_512 as f32).sqrt().recip());
    for (b, block) in row.as_chunks_mut::<HADAMARD_512>().0.iter_mut().enumerate() {
        let sb = &signs[b * HADAMARD_512..(b + 1) * HADAMARD_512];
        for i in (0..HADAMARD_512).step_by(16) {
            let x = f32x16::from_slice(&block[i..i + 16]);
            let s = f32x16::from_slice(&sb[i..i + 16]);
            (x * s * norm).copy_to_slice(&mut block[i..i + 16]);
        }
        fwht_512_in_place(block);
    }
}

/// Inverse signed 512-block Hadamard transform of a row: `x_b = s_b * (H_512 y_b) / sqrt(512)`.
pub fn fwht512_inverse_row(row: &mut [f32], signs: &[f32]) {
    let norm = f32x16::splat((HADAMARD_512 as f32).sqrt().recip());
    for (b, block) in row.as_chunks_mut::<HADAMARD_512>().0.iter_mut().enumerate() {
        let sb = &signs[b * HADAMARD_512..(b + 1) * HADAMARD_512];
        fwht_512_in_place(block);
        for i in (0..HADAMARD_512).step_by(16) {
            let x = f32x16::from_slice(&block[i..i + 16]);
            let s = f32x16::from_slice(&sb[i..i + 16]);
            (x * norm * s).copy_to_slice(&mut block[i..i + 16]);
        }
    }
}

/// Quantize a matrix `[rows, columns]` into group-64 4-bit `(codes, groups)` using L2-optimal
/// clipping search + 2-iteration exact least-squares `(scale, bias)` fitting + FP14 snapping.
#[must_use]
pub fn quantize_matrix_int4_g64(
    weights: &[f32],
    rows: usize,
    columns: usize,
) -> (Vec<u8>, Vec<u8>) {
    const CLIPS: [f32; 5] = [1.0, 0.96, 0.92, 0.88, 0.84];
    let num_groups = columns.div_ceil(64);
    let mut codes = Vec::with_capacity(rows * num_groups * 32);
    let mut groups = Vec::with_capacity(rows * num_groups * 4);
    for r in 0..rows {
        let row = &weights[r * columns..(r + 1) * columns];
        for g_idx in 0..num_groups {
            let start = g_idx * 64;
            let end = (start + 64).min(columns);
            let grp = &row[start..end];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &val in grp {
                mn = mn.min(val);
                mx = mx.max(val);
            }
            if grp.len() < 64 {
                mn = mn.min(0.0);
                mx = mx.max(0.0);
            }
            let mid = f32::midpoint(mn, mx);
            let half_span = 0.5 * (mx - mn);
            let sw = grp.len() as f64;
            let mut best_err = f32::INFINITY;
            let mut best_scale = f16::ZERO;
            let mut best_bias = f16::from_f32(mn);
            for &clip in &CLIPS {
                let c_mn = clip.mul_add(-half_span, mid);
                let c_mx = clip.mul_add(half_span, mid);
                let mut b_f = c_mn;
                let mut s_f = (c_mx - b_f) / 15.0;
                for _ in 0..2 {
                    let inv = if s_f > 1e-12 { 1.0 / s_f } else { 0.0 };
                    let (mut sq, mut sq2, mut sx, mut sqx) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                    for &val in grp {
                        let qv = f64::from(((val - b_f) * inv).round().clamp(0.0, 15.0));
                        let xv = f64::from(val);
                        sq += qv;
                        sq2 = qv.mul_add(qv, sq2);
                        sx += xv;
                        sqx = qv.mul_add(xv, sqx);
                    }
                    let det = sq.mul_add(-sq, sw * sq2);
                    if det > 1e-12 {
                        let new_s = sq.mul_add(-sx, sw * sqx) / det;
                        let new_b = new_s.mul_add(-sq, sx) / sw;
                        if new_s.is_finite() && new_b.is_finite() && new_s >= 0.0 {
                            s_f = new_s as f32;
                            b_f = new_b as f32;
                        }
                    }
                }
                let s_f16 = f16::from_f32(s_f);
                let b_f16 = f16::from_f32(b_f);
                let sc = s_f16.to_f32();
                let bs = b_f16.to_f32();
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                let mut err = 0.0_f32;
                for &val in grp {
                    let q_val = ((val - bs) * inv).round().clamp(0.0, 15.0);
                    let diff = val - q_val.mul_add(sc, bs);
                    err = diff.mul_add(diff, err);
                }
                if err < best_err {
                    best_err = err;
                    best_scale = s_f16;
                    best_bias = b_f16;
                }
            }
            let scale = best_scale.to_f32();
            let bias = best_bias.to_f32();
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            groups.extend_from_slice(&best_scale.to_bits().to_le_bytes());
            groups.extend_from_slice(&best_bias.to_bits().to_le_bytes());
            for p in 0..32 {
                let v0 = grp.get(2 * p).copied().unwrap_or(0.0);
                let v1 = grp.get(2 * p + 1).copied().unwrap_or(0.0);
                let c0 = ((v0 - bias) * inv).round().clamp(0.0, 15.0) as u8;
                let c1 = ((v1 - bias) * inv).round().clamp(0.0, 15.0) as u8;
                codes.push(c0 | (c1 << 4));
            }
        }
    }
    (codes, groups)
}

/// Pack 64 3-bit codes (`0..=7`) into our `2+1` bit-plane `24`-byte group:
/// - `0..16`: 8 × `u16` little-endian words, each holding low 2 bits of 8 consecutive weights (`lo2`)
/// - `16..24`: 8 × `u8` bytes, each holding bit 2 (MSB) of 8 consecutive weights (`hi1`)
#[inline]
#[must_use]
pub fn pack_int3_g64_codes(q: &[u8; 64]) -> [u8; INT3_GROUP_BYTES] {
    let mut out = [0_u8; INT3_GROUP_BYTES];
    for k in 0..8 {
        let mut lo16 = 0_u16;
        let mut hi8 = 0_u8;
        for e in 0..8 {
            let c = q[k * 8 + e] & 7;
            lo16 |= u16::from(c & 3) << (2 * e);
            hi8 |= ((c >> 2) & 1) << e;
        }
        out[k * 2..k * 2 + 2].copy_from_slice(&lo16.to_le_bytes());
        out[16 + k] = hi8;
    }
    out
}

/// Unpack one `24`-byte `INT3_G64` code group into 64 codes (`0..=7`).
#[inline]
#[must_use]
pub fn unpack_int3_g64_codes(packed: &[u8; INT3_GROUP_BYTES]) -> [u8; 64] {
    let mut q = [0_u8; 64];
    for k in 0..8 {
        let lo16 = u16::from_le_bytes([packed[k * 2], packed[k * 2 + 1]]);
        let hi8 = packed[16 + k];
        for e in 0..8 {
            q[k * 8 + e] = (((lo16 >> (2 * e)) & 3) as u8) | (((hi8 >> e) & 1) << 2);
        }
    }
    q
}

/// Dequantize a single `INT3_G64` row (`columns` multiple of 64) to `f32`.
#[must_use]
pub fn dequantize_int3_g64_row(codes: &[u8], groups: &[u8], columns: usize) -> Vec<f32> {
    let num_groups = columns.div_ceil(64);
    let mut out = vec![0.0_f32; columns];
    for g in 0..num_groups {
        let sb = &groups[g * 4..g * 4 + 4];
        let sc = f16::from_le_bytes([sb[0], sb[1]]).to_f32();
        let bs = f16::from_le_bytes([sb[2], sb[3]]).to_f32();
        let mut packed = [0_u8; INT3_GROUP_BYTES];
        packed.copy_from_slice(&codes[g * INT3_GROUP_BYTES..(g + 1) * INT3_GROUP_BYTES]);
        let q = unpack_int3_g64_codes(&packed);
        let base = g * 64;
        let len = (columns - base).min(64);
        for i in 0..len {
            out[base + i] = f32::from(q[i]).mul_add(sc, bs);
        }
    }
    out
}

/// Quantize a matrix `[rows, columns]` into `INT3_G64` (`2+1` bit-plane `3.50 bpw`) with optional
/// 512-block Signed Hadamard rotation and optional per-column importance weighting (AWQ/Hessian).
///
/// Uses L2-optimal clip search + 2-iteration exact weighted least-squares `(scale, bias)` fitting
/// + FP14 scale/bias snapping for maximum Zstd-22 compressibility with minimal quality loss.
#[must_use]
pub fn quantize_matrix_int3_g64_weighted(
    weights: &[f32],
    rows: usize,
    columns: usize,
    signs: Option<&[f32]>,
    col_weights: Option<&[f32]>,
) -> (Vec<u8>, Vec<u8>) {
    const CLIPS: [f32; 7] = [1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76];
    let num_groups = columns.div_ceil(64);
    let mut codes = Vec::with_capacity(rows * num_groups * INT3_GROUP_BYTES);
    let mut groups = Vec::with_capacity(rows * num_groups * 4);
    let mut row_buf = vec![0.0_f32; columns];

    for r in 0..rows {
        row_buf.copy_from_slice(&weights[r * columns..(r + 1) * columns]);
        if let Some(s) = signs {
            fwht512_forward_row(&mut row_buf, s);
        }
        for g_idx in 0..num_groups {
            let start = g_idx * 64;
            let end = (start + 64).min(columns);
            let grp = &row_buf[start..end];
            let w_imp = col_weights.map(|cw| &cw[start..end]);

            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &val in grp {
                mn = mn.min(val);
                mx = mx.max(val);
            }
            if grp.len() < 64 {
                mn = mn.min(0.0);
                mx = mx.max(0.0);
            }
            let mid = f32::midpoint(mn, mx);
            let half_span = 0.5 * (mx - mn);

            let mut best_err = f64::INFINITY;
            let mut best_sc = f16::ZERO;
            let mut best_bs = f16::from_f32(mn);

            for &clip in &CLIPS {
                let c_mn = clip.mul_add(-half_span, mid);
                let c_mx = clip.mul_add(half_span, mid);
                let mut b_f = c_mn;
                let mut s_f = (c_mx - b_f) / 7.0;

                // 2 iterations of exact weighted least-squares `(scale, bias)` coordinate refinement.
                for _ in 0..2 {
                    let inv = if s_f > 1e-12 { 1.0 / s_f } else { 0.0 };
                    let (mut sw, mut sq, mut sq2, mut sx, mut sqx) =
                        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                    for (i, &val) in grp.iter().enumerate() {
                        let wi = f64::from(w_imp.map_or(1.0, |w| w[i]));
                        let qv = f64::from(((val - b_f) * inv).round().clamp(0.0, 7.0));
                        let xv = f64::from(val);
                        sw += wi;
                        sq = wi.mul_add(qv, sq);
                        sq2 = (wi * qv).mul_add(qv, sq2);
                        sx = wi.mul_add(xv, sx);
                        sqx = (wi * qv).mul_add(xv, sqx);
                    }
                    let det = sq.mul_add(-sq, sw * sq2);
                    if det > 1e-12 {
                        let new_s = sq.mul_add(-sx, sw * sqx) / det;
                        let new_b = new_s.mul_add(-sq, sx) / sw;
                        if new_s.is_finite() && new_b.is_finite() && new_s >= 0.0 {
                            s_f = new_s as f32;
                            b_f = new_b as f32;
                        }
                    }
                }

                let s_f16 = f16::from_f32(s_f);
                let b_f16 = f16::from_f32(b_f);
                let sc = s_f16.to_f32();
                let bs = b_f16.to_f32();
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                let mut err = 0.0_f64;
                for (i, &val) in grp.iter().enumerate() {
                    let wi = f64::from(w_imp.map_or(1.0, |w| w[i]));
                    let qv = ((val - bs) * inv).round().clamp(0.0, 7.0);
                    let diff = f64::from(val - qv.mul_add(sc, bs));
                    err = (wi * diff).mul_add(diff, err);
                }
                if err < best_err {
                    best_err = err;
                    best_sc = s_f16;
                    best_bs = b_f16;
                }
            }

            let sc = best_sc.to_f32();
            let bs = best_bs.to_f32();
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            groups.extend_from_slice(&best_sc.to_bits().to_le_bytes());
            groups.extend_from_slice(&best_bs.to_bits().to_le_bytes());

            let mut q = [0_u8; 64];
            for (i, &val) in grp.iter().enumerate() {
                q[i] = ((val - bs) * inv).round().clamp(0.0, 7.0) as u8;
            }
            codes.extend_from_slice(&pack_int3_g64_codes(&q));
        }
    }
    (codes, groups)
}

/// Convenience wrapper for unweighted `INT3_G64` quantization (optionally rotated by 512-block FWHT).
#[must_use]
pub fn quantize_matrix_int3_g64(
    weights: &[f32],
    rows: usize,
    columns: usize,
    signs: Option<&[f32]>,
) -> (Vec<u8>, Vec<u8>) {
    quantize_matrix_int3_g64_weighted(weights, rows, columns, signs, None)
}
