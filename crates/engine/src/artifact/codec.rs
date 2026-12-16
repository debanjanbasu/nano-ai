use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use yowie_metal::projection::INT3_GROUP_BYTES;

use crate::Error;
use crate::quant::{pack_int3_g64_codes, unpack_int3_g64_codes};

use super::{TensorDescriptor, TensorDtype};

/// Run `job(i)` for every `i in 0..count` on all cores.
pub(super) fn par_for(count: usize, job: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism()
        .map_or(8, usize::from)
        .min(count);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    job(i);
                }
            });
        }
    });
}

/// Run `work` once per job on all cores (each job goes to exactly one worker).
pub(super) fn par_each<T: Send>(jobs: Vec<T>, work: impl Fn(T) + Sync) {
    let slots: Vec<Mutex<Option<T>>> = jobs.into_iter().map(|job| Mutex::new(Some(job))).collect();
    par_for(slots.len(), |i| {
        let job = slots[i]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(job) = job {
            work(job);
        }
    });
}

/// Transpose 4-byte streams `(b0, b1, b2, b3)` -> `[all b0, all b1, all b2, all b3]` for Zstd.
#[must_use]
#[cfg_attr(target_arch = "aarch64", expect(unsafe_code))]
pub fn byte_shuffle4_encode(input: &[u8]) -> Vec<u8> {
    let mut out = vec![0_u8; input.len()];
    let n4 = input.len() / 4;
    let rem = input.len() % 4;
    let (p0, rest) = out.split_at_mut(n4);
    let (p1, rest) = rest.split_at_mut(n4);
    let (p2, rest) = rest.split_at_mut(n4);
    let (p3, tail) = rest.split_at_mut(n4);
    let mut idx = 0;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vld4q_u8, vst1q_u8};
        while idx + 16 <= n4 {
            unsafe {
                let quad = vld4q_u8(input.as_ptr().add(idx * 4));
                vst1q_u8(p0.as_mut_ptr().add(idx), quad.0);
                vst1q_u8(p1.as_mut_ptr().add(idx), quad.1);
                vst1q_u8(p2.as_mut_ptr().add(idx), quad.2);
                vst1q_u8(p3.as_mut_ptr().add(idx), quad.3);
            }
            idx += 16;
        }
    }
    for j in idx..n4 {
        p0[j] = input[j * 4];
        p1[j] = input[j * 4 + 1];
        p2[j] = input[j * 4 + 2];
        p3[j] = input[j * 4 + 3];
    }
    if rem > 0 {
        tail.copy_from_slice(&input[n4 * 4..]);
    }
    out
}

/// Inverse of `byte_shuffle4_encode`: re-interleave 4 byte planes into `output` using NEON `ST4` / `u8x16` SIMD.
fn byte_shuffle4_decode_chunk(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], output: &mut [u8]) {
    let n4 = p0.len();
    let mut idx = 0;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{uint8x16x4_t, vld1q_u8, vst4q_u8};
        while idx + 16 <= n4 {
            #[expect(
                unsafe_code,
                reason = "NEON ST4 lanes stay within the checked plane lengths"
            )]
            unsafe {
                let v0 = vld1q_u8(p0.as_ptr().add(idx));
                let v1 = vld1q_u8(p1.as_ptr().add(idx));
                let v2 = vld1q_u8(p2.as_ptr().add(idx));
                let v3 = vld1q_u8(p3.as_ptr().add(idx));
                vst4q_u8(
                    output.as_mut_ptr().add(idx * 4),
                    uint8x16x4_t(v0, v1, v2, v3),
                );
            }
            idx += 16;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        use std::simd::u8x16;
        while idx + 16 <= n4 {
            let v0 = u8x16::from_slice(&p0[idx..idx + 16]);
            let v1 = u8x16::from_slice(&p1[idx..idx + 16]);
            let v2 = u8x16::from_slice(&p2[idx..idx + 16]);
            let v3 = u8x16::from_slice(&p3[idx..idx + 16]);
            let (ev_lo, ev_hi) = v0.interleave(v2);
            let (od_lo, od_hi) = v1.interleave(v3);
            let (q0, q1) = ev_lo.interleave(od_lo);
            let (q2, q3) = ev_hi.interleave(od_hi);
            let dst = &mut output[idx * 4..(idx + 16) * 4];
            q0.copy_to_slice(&mut dst[0..16]);
            q1.copy_to_slice(&mut dst[16..32]);
            q2.copy_to_slice(&mut dst[32..48]);
            q3.copy_to_slice(&mut dst[48..64]);
            idx += 16;
        }
    }
    for j in idx..n4 {
        output[j * 4] = p0[j];
        output[j * 4 + 1] = p1[j];
        output[j * 4 + 2] = p2[j];
        output[j * 4 + 3] = p3[j];
    }
}

/// Inverse of `byte_shuffle4_encode` on one thread (for callers that already parallelize).
pub(super) fn byte_shuffle4_decode_serial(planes: &[u8], output: &mut [u8]) {
    let n4 = output.len() / 4;
    let (p0, rest) = planes.split_at(n4);
    let (p1, rest) = rest.split_at(n4);
    let (p2, rest) = rest.split_at(n4);
    let (p3, tail) = rest.split_at(n4);
    byte_shuffle4_decode_chunk(p0, p1, p2, p3, &mut output[..n4 * 4]);
    output[n4 * 4..].copy_from_slice(tail);
}

/// Inverse of `byte_shuffle4_encode`: re-interleave 4 byte planes into `output` using multi-core NEON `ST4` / `u8x16` SIMD.
pub fn byte_shuffle4_decode(planes: &[u8], output: &mut [u8]) {
    let n4 = output.len() / 4;
    let threads = std::thread::available_parallelism()
        .map_or(8, usize::from)
        .min(16);
    if n4 < 262_144 || threads == 1 {
        byte_shuffle4_decode_serial(planes, output);
        return;
    }
    let (p0, rest) = planes.split_at(n4);
    let (p1, rest) = rest.split_at(n4);
    let (p2, rest) = rest.split_at(n4);
    let (p3, tail) = rest.split_at(n4);
    let chunk_n4 = (n4 / threads).div_ceil(16) * 16;
    let (body, rem_out) = output.split_at_mut(n4 * 4);
    std::thread::scope(|s| {
        for (i, out_chunk) in body.chunks_mut(chunk_n4 * 4).enumerate() {
            let start = i * chunk_n4;
            let len = out_chunk.len() / 4;
            let (s0, s1, s2, s3) = (
                &p0[start..start + len],
                &p1[start..start + len],
                &p2[start..start + len],
                &p3[start..start + len],
            );
            s.spawn(move || {
                byte_shuffle4_decode_chunk(s0, s1, s2, s3, out_chunk);
            });
        }
    });
    rem_out.copy_from_slice(tail);
}

/// Transpose a 2D byte matrix `[rows, cols]` -> `[cols, rows]` in parallel across CPU cores when large.
#[must_use]
pub fn transpose_2d_bytes(input: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    if rows <= 1 || cols <= 1 || input.len() != rows * cols {
        return input.to_vec();
    }
    let mut out = vec![0_u8; input.len()];
    let threads = std::thread::available_parallelism()
        .map_or(8, usize::from)
        .min(16);
    if input.len() >= 1_048_576 && cols >= threads && threads > 1 {
        let cols_per_chunk = cols.div_ceil(threads);
        std::thread::scope(|s| {
            for (chunk_idx, out_chunk) in out.chunks_mut(cols_per_chunk * rows).enumerate() {
                let c_start = chunk_idx * cols_per_chunk;
                let c_count = out_chunk.len() / rows;
                s.spawn(move || {
                    for r in 0..rows {
                        let src_row = &input[r * cols + c_start..r * cols + c_start + c_count];
                        for (dc, &b) in src_row.iter().enumerate() {
                            out_chunk[dc * rows + r] = b;
                        }
                    }
                });
            }
        });
        return out;
    }
    for r in 0..rows {
        let row = &input[r * cols..(r + 1) * cols];
        for (c, &b) in row.iter().enumerate() {
            out[c * rows + r] = b;
        }
    }
    out
}

/// Fused parallel equivalent of `transpose_2d_bytes(&byte_shuffle4_encode(input), src_rows, src_cols)`
/// using a single allocation (cutting peak load RAM by 254 MiB on 4 GB iPhones) across all cores.
#[must_use]
pub fn unshuffle4_and_untranspose_2d(input: &[u8], src_rows: usize, src_cols: usize) -> Vec<u8> {
    let len = input.len();
    if src_rows <= 1 || src_cols <= 1 || len != src_rows * src_cols {
        return transpose_2d_bytes(&byte_shuffle4_encode(input), src_rows, src_cols);
    }
    let n4 = len / 4;
    let limit4 = n4 * 4;
    let mut out = vec![0_u8; len];
    let dst_rows = src_cols;
    let dst_cols = src_rows;
    let threads = std::thread::available_parallelism()
        .map_or(8, usize::from)
        .min(16)
        .min(dst_rows);
    let rows_per_chunk = dst_rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(rows_per_chunk * dst_cols).enumerate() {
            let r_start = chunk_idx * rows_per_chunk;
            let r_count = out_chunk.len() / dst_cols;
            s.spawn(move || {
                const TILE_R: usize = 64;
                for r_tile in (0..r_count).step_by(TILE_R) {
                    let r_end = (r_tile + TILE_R).min(r_count);
                    for c in 0..dst_cols {
                        let k0 = c * dst_rows + r_start + r_tile;
                        if k0 + (r_end - r_tile) <= limit4 {
                            let mut p = k0 / n4;
                            let mut j = k0 - p * n4;
                            for dr in r_tile..r_end {
                                out_chunk[dr * dst_cols + c] = input[j * 4 + p];
                                j += 1;
                                if j == n4 {
                                    j = 0;
                                    p += 1;
                                }
                            }
                        } else {
                            for dr in r_tile..r_end {
                                let k = c * dst_rows + r_start + dr;
                                out_chunk[dr * dst_cols + c] = if k < limit4 {
                                    let p = k / n4;
                                    let j = k - p * n4;
                                    input[j * 4 + p]
                                } else {
                                    input[k]
                                };
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// Apply in-place lossless `col_delta` pre-transform before global `byte_shuffle4_encode`:
/// 1. Subtract `base` (`wrapping_sub`) for any tensor with `delta_from: Some(base)`.
/// 2. For `delta_from` tensors, pre-apply `byte_shuffle4_decode` to `codes` so that after global
///    `byte_shuffle4_encode` its 32-byte horizontal zero-runs remain contiguous.
/// 3. For large vocabulary `Int4G64` tensors (`rows >= 65_536` and `delta_from.is_none()`),
///    transpose `codes` (`[rows, cols/2] -> [cols/2, rows]`) and pre-apply `byte_shuffle4_decode`
///    so that after global `byte_shuffle4_encode` each column across the 248,094 vocabulary rows
///    remains contiguous.
pub fn col_delta_pre_encode_in_place(buf: &mut [u8], tensors: &BTreeMap<String, TensorDescriptor>) {
    let deltas: Vec<(usize, usize, usize, usize, usize, usize)> = tensors
        .values()
        .filter_map(|td| {
            let base_name = td.delta_from.as_ref()?;
            let btd = tensors.get(base_name)?;
            Some((
                td.offset,
                td.length,
                btd.offset,
                td.aux_offset,
                td.aux_length,
                btd.aux_offset,
            ))
        })
        .collect();
    for (off, len, boff, aoff, alen, baoff) in deltas {
        if off != boff {
            for i in 0..len {
                buf[off + i] = buf[off + i].wrapping_sub(buf[boff + i]);
            }
        }
        if alen > 0 && aoff != baoff {
            for i in 0..alen {
                buf[aoff + i] = buf[aoff + i].wrapping_sub(buf[baoff + i]);
            }
        }
    }
    let mut seen_offsets = std::collections::BTreeSet::new();
    for td in tensors.values() {
        if !seen_offsets.insert(td.offset) {
            continue;
        }
        let [rows, cols] = td.shape;
        if td.dtype == TensorDtype::Int4G64 {
            if td.delta_from.is_none() && td.aux_length > 0 && td.length == td.aux_length * 8 {
                let num_g = td.aux_length / 4;
                for g in 0..num_g {
                    let goff = td.aux_offset + g * 4;
                    let coff = td.offset + g * 32;
                    let sc = half::f16::from_le_bytes([buf[goff], buf[goff + 1]]).to_f32();
                    let bs = half::f16::from_le_bytes([buf[goff + 2], buf[goff + 3]]).to_f32();
                    let qz = if sc > 0.0 {
                        ((-bs / sc).round() as i32).clamp(0, 15)
                    } else {
                        8_i32
                    };
                    let mut words = [0_u8; 32];
                    for w_idx in 0..8 {
                        let w_off = coff + w_idx * 4;
                        let mut nibs = [0_u8; 8];
                        for k in 0..4 {
                            let b = buf[w_off + k];
                            let d0 = (((i32::from(b & 0x0F) - qz + 8) & 0x0F) - 8) as i8;
                            let d1 = (((i32::from(b >> 4) - qz + 8) & 0x0F) - 8) as i8;
                            nibs[2 * k] = (((d0 << 1) ^ (d0 >> 3)) as u8) & 0x0F;
                            nibs[2 * k + 1] = (((d1 << 1) ^ (d1 >> 3)) as u8) & 0x0F;
                        }
                        for (bit, out_b) in words[w_idx * 4..w_idx * 4 + 4].iter_mut().enumerate() {
                            let mut bp = 0_u8;
                            for (j, &n) in nibs.iter().enumerate() {
                                bp |= ((n >> bit) & 1) << j;
                            }
                            *out_b = bp;
                        }
                    }
                    buf[coff..coff + 32].copy_from_slice(&words);
                }
            }
            let rb = cols / 2;
            if td.delta_from.is_some() {
                let copy = buf[td.offset..td.offset + td.length].to_vec();
                byte_shuffle4_decode(&copy, &mut buf[td.offset..td.offset + td.length]);
            } else if rows >= 65_536 && rb * rows == td.length {
                let transposed =
                    transpose_2d_bytes(&buf[td.offset..td.offset + td.length], rows, rb);
                byte_shuffle4_decode(&transposed, &mut buf[td.offset..td.offset + td.length]);
            }
            if td.delta_from.is_none() && td.aux_length > 0 {
                for chunk in buf[td.aux_offset..td.aux_offset + td.aux_length]
                    .as_chunks_mut::<4>()
                    .0
                {
                    let sc = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let pred = if sc == 0 {
                        0_u16
                    } else {
                        sc.wrapping_add(0x0C00) | 0x8000
                    };
                    let bs = u16::from_le_bytes([chunk[2], chunk[3]]).wrapping_sub(pred);
                    chunk[2..4].copy_from_slice(&bs.to_le_bytes());
                }
            }
        } else if td.dtype == TensorDtype::Int3G64 {
            if td.delta_from.is_none() && td.aux_length > 0 && td.length == td.aux_length * 6 {
                let num_g = td.aux_length / 4;
                for g in 0..num_g {
                    let goff = td.aux_offset + g * 4;
                    let coff = td.offset + g * INT3_GROUP_BYTES;
                    let sc = half::f16::from_le_bytes([buf[goff], buf[goff + 1]]).to_f32();
                    let bs = half::f16::from_le_bytes([buf[goff + 2], buf[goff + 3]]).to_f32();
                    let qz = if sc > 0.0 {
                        ((-bs / sc).round() as i32).clamp(0, 7)
                    } else {
                        4_i32
                    };
                    let mut packed = [0_u8; INT3_GROUP_BYTES];
                    packed.copy_from_slice(&buf[coff..coff + INT3_GROUP_BYTES]);
                    let q = unpack_int3_g64_codes(&packed);
                    // Zero-center each 3-bit code around `qz` -> signed [-4, 3] -> ZigZag 0..7
                    // and store into 3 pure bit-planes (`b0[8B]`, `b1[8B]`, `b2[8B]`)!
                    // Bit-plane 2 (MSB) becomes ~80% zero for massive Zstd-22 compression.
                    let mut planes = [0_u8; INT3_GROUP_BYTES];
                    for k in 0..8 {
                        let (mut p0, mut p1, mut p2) = (0_u8, 0_u8, 0_u8);
                        for e in 0..8 {
                            let c = i32::from(q[k * 8 + e]);
                            let d = (((c - qz + 4) & 7) - 4) as i8;
                            let zz = (((d << 1) ^ (d >> 2)) as u8) & 7;
                            p0 |= (zz & 1) << e;
                            p1 |= ((zz >> 1) & 1) << e;
                            p2 |= ((zz >> 2) & 1) << e;
                        }
                        planes[k] = p0;
                        planes[8 + k] = p1;
                        planes[16 + k] = p2;
                    }
                    buf[coff..coff + INT3_GROUP_BYTES].copy_from_slice(&planes);
                }
            }
            let rb = cols.div_ceil(64) * INT3_GROUP_BYTES;
            if rows >= 65_536 && rb * rows == td.length {
                let transposed =
                    transpose_2d_bytes(&buf[td.offset..td.offset + td.length], rows, rb);
                byte_shuffle4_decode(&transposed, &mut buf[td.offset..td.offset + td.length]);
            }
            if td.delta_from.is_none() && td.aux_length > 0 {
                for chunk in buf[td.aux_offset..td.aux_offset + td.aux_length]
                    .as_chunks_mut::<4>()
                    .0
                {
                    let sc = u16::from_le_bytes([chunk[0], chunk[1]]);
                    // Predict bias ≈ -4 * scale (exact f16 exponent +2 with sign bit set).
                    let pred = if sc == 0 {
                        0_u16
                    } else {
                        sc.wrapping_add(0x0800) | 0x8000
                    };
                    let bs = u16::from_le_bytes([chunk[2], chunk[3]]).wrapping_sub(pred);
                    chunk[2..4].copy_from_slice(&bs.to_le_bytes());
                }
            }
        } else if td.dtype == TensorDtype::Ptq1 && rows >= 65_536 && cols.is_multiple_of(128) {
            let rb = (cols / 128) * 28;
            if rb * rows == td.length {
                let transposed =
                    transpose_2d_bytes(&buf[td.offset..td.offset + td.length], rows, rb);
                byte_shuffle4_decode(&transposed, &mut buf[td.offset..td.offset + td.length]);
            }
        }
    }
}

/// Split `buf` into mutable slices for `ranges` (`(start, len)`, sorted, non-overlapping).
fn split_disjoint<'a>(
    mut buf: &'a mut [u8],
    ranges: &[(usize, usize)],
) -> crate::Result<Vec<&'a mut [u8]>> {
    let mut out = Vec::with_capacity(ranges.len());
    let mut base = 0;
    for &(start, len) in ranges {
        let skip = start
            .checked_sub(base)
            .ok_or_else(|| Error::InvalidFormat("overlapping tensor ranges".into()))?;
        if skip.checked_add(len).is_none_or(|end| end > buf.len()) {
            return Err(Error::InvalidFormat(
                "tensor range out of payload bounds".into(),
            ));
        }
        let (slice, rest) = std::mem::take(&mut buf)[skip..].split_at_mut(len);
        out.push(slice);
        buf = rest;
        base = start + len;
    }
    Ok(out)
}

/// Groups per parallel work item when restoring INT4 codes (16 KiB of codes).
const QZ_GROUPS_PER_JOB: usize = 512;

/// Inverse of `col_delta_pre_encode_in_place` (called after `byte_shuffle4_decode`), on all cores.
pub fn col_delta_post_decode_in_place(
    buf: &mut [u8],
    tensors: &BTreeMap<String, TensorDescriptor>,
) -> crate::Result<()> {
    let mut bp_lut = [0_u32; 256];
    for (b, slot) in bp_lut.iter_mut().enumerate() {
        let mut acc = 0_u32;
        for j in 0..8 {
            acc |= (((b as u32) >> j) & 1) << (j * 4);
        }
        *slot = acc;
    }
    let mut qz_byte_lut = [[0_u8; 256]; 16];
    for (qz, row) in qz_byte_lut.iter_mut().enumerate() {
        for (byte_zz, slot) in row.iter_mut().enumerate() {
            let z0 = (byte_zz as u8) & 0x0F;
            let z1 = (byte_zz as u8) >> 4;
            let d0 = i32::from(z0 >> 1) ^ -i32::from(z0 & 1);
            let d1 = i32::from(z1 >> 1) ^ -i32::from(z1 & 1);
            let qz_i32 = i32::from(qz as u8);
            let q0 = ((qz_i32 + d0) & 0x0F) as u8;
            let q1 = ((qz_i32 + d1) & 0x0F) as u8;
            *slot = q0 | (q1 << 4);
        }
    }
    let mut seen_offsets = std::collections::BTreeSet::new();
    let unique: Vec<&TensorDescriptor> = tensors
        .values()
        .filter(|td| seen_offsets.insert(td.offset))
        .collect();
    let int4: Vec<&TensorDescriptor> = unique
        .iter()
        .copied()
        .filter(|td| {
            td.dtype == TensorDtype::Int4G64 && td.delta_from.is_none() && td.aux_length > 0
        })
        .collect();
    let int3: Vec<&TensorDescriptor> = unique
        .iter()
        .copied()
        .filter(|td| {
            td.dtype == TensorDtype::Int3G64 && td.delta_from.is_none() && td.aux_length > 0
        })
        .collect();

    // 1. Restore biases predicted from scales (`INT4` and `INT3`).
    let mut aux_ranges: Vec<(usize, usize)> = int4
        .iter()
        .map(|td| (td.aux_offset, td.aux_length))
        .collect();
    aux_ranges.sort_unstable();
    aux_ranges.dedup();
    let aux_jobs: Vec<&mut [u8]> = split_disjoint(buf, &aux_ranges)?
        .into_iter()
        .flat_map(|aux| aux.chunks_mut(QZ_GROUPS_PER_JOB * 4))
        .collect();
    par_each(aux_jobs, |aux| {
        for chunk in aux.as_chunks_mut::<4>().0 {
            let sc = u16::from_le_bytes([chunk[0], chunk[1]]);
            let pred = if sc == 0 {
                0_u16
            } else {
                sc.wrapping_add(0x0C00) | 0x8000
            };
            let bs = u16::from_le_bytes([chunk[2], chunk[3]]).wrapping_add(pred);
            chunk[2..4].copy_from_slice(&bs.to_le_bytes());
        }
    });
    if !int3.is_empty() {
        let mut aux3_ranges: Vec<(usize, usize)> = int3
            .iter()
            .map(|td| (td.aux_offset, td.aux_length))
            .collect();
        aux3_ranges.sort_unstable();
        aux3_ranges.dedup();
        let aux3_jobs: Vec<&mut [u8]> = split_disjoint(buf, &aux3_ranges)?
            .into_iter()
            .flat_map(|aux| aux.chunks_mut(QZ_GROUPS_PER_JOB * 4))
            .collect();
        par_each(aux3_jobs, |aux| {
            for chunk in aux.as_chunks_mut::<4>().0 {
                let sc = u16::from_le_bytes([chunk[0], chunk[1]]);
                let pred = if sc == 0 {
                    0_u16
                } else {
                    sc.wrapping_add(0x0800) | 0x8000
                };
                let bs = u16::from_le_bytes([chunk[2], chunk[3]]).wrapping_add(pred);
                chunk[2..4].copy_from_slice(&bs.to_le_bytes());
            }
        });
    }

    // 2. Un-transpose vocabulary-sized tensors and un-shuffle `delta_from` codes.
    for td in &unique {
        let [rows, cols] = td.shape;
        let region = buf
            .get_mut(td.offset..td.offset.saturating_add(td.length))
            .ok_or_else(|| Error::InvalidFormat("tensor out of payload bounds".into()))?;
        let rb = match td.dtype {
            TensorDtype::Int4G64 => cols / 2,
            TensorDtype::Int3G64 => cols.div_ceil(64) * INT3_GROUP_BYTES,
            TensorDtype::Ptq1 if cols.is_multiple_of(128) => (cols / 128) * 28,
            _ => continue,
        };
        if td.dtype == TensorDtype::Int4G64 && td.delta_from.is_some() {
            let shuf = byte_shuffle4_encode(region);
            region.copy_from_slice(&shuf);
        } else if rows >= 65_536 && rb * rows == td.length {
            let restored = unshuffle4_and_untranspose_2d(region, rb, rows);
            region.copy_from_slice(&restored);
        }
    }

    // 3a. Undo INT4 zig-zag(q - zero point) + bit-plane transposition per 64-weight group.
    let qz_tensors: Vec<&TensorDescriptor> = int4
        .into_iter()
        .filter(|td| td.length == td.aux_length * 8)
        .collect();
    let mut ranges: Vec<(usize, usize)> = qz_tensors
        .iter()
        .flat_map(|td| [(td.offset, td.length), (td.aux_offset, td.aux_length)])
        .collect();
    ranges.sort_unstable();
    ranges.dedup();
    let mut slices: BTreeMap<usize, &mut [u8]> = ranges
        .iter()
        .map(|&(start, _)| start)
        .zip(split_disjoint(buf, &ranges)?)
        .collect();
    let mut jobs = Vec::new();
    for td in &qz_tensors {
        let (Some(codes), Some(aux)) = (slices.remove(&td.offset), slices.remove(&td.aux_offset))
        else {
            continue;
        };
        let aux: &[u8] = aux;
        for (codes, aux) in codes
            .chunks_mut(QZ_GROUPS_PER_JOB * 32)
            .zip(aux.chunks(QZ_GROUPS_PER_JOB * 4))
        {
            jobs.push((codes, aux));
        }
    }
    par_each(jobs, |(codes, aux)| {
        for (group, sb) in codes
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(aux.as_chunks::<4>().0)
        {
            let sc = half::f16::from_le_bytes([sb[0], sb[1]]).to_f32();
            let bs = half::f16::from_le_bytes([sb[2], sb[3]]).to_f32();
            let qz = if sc > 0.0 {
                ((-bs / sc).round() as i32).clamp(0, 15) as usize
            } else {
                8_usize
            };
            let q_lut = &qz_byte_lut[qz];
            for word in group.as_chunks_mut::<4>().0 {
                let w_zz = bp_lut[word[0] as usize]
                    | (bp_lut[word[1] as usize] << 1)
                    | (bp_lut[word[2] as usize] << 2)
                    | (bp_lut[word[3] as usize] << 3);
                for (dst, zb) in word.iter_mut().zip(w_zz.to_le_bytes()) {
                    *dst = q_lut[zb as usize];
                }
            }
        }
    });

    // 3b. Undo INT3_G64 zig-zag(q - zero point) + 3-bit-plane transposition -> 2+1 Metal layout.
    let qz3_tensors: Vec<&TensorDescriptor> = int3
        .into_iter()
        .filter(|td| td.length == td.aux_length * 6)
        .collect();
    if !qz3_tensors.is_empty() {
        let mut ranges3: Vec<(usize, usize)> = qz3_tensors
            .iter()
            .flat_map(|td| [(td.offset, td.length), (td.aux_offset, td.aux_length)])
            .collect();
        ranges3.sort_unstable();
        ranges3.dedup();
        let mut slices3: BTreeMap<usize, &mut [u8]> = ranges3
            .iter()
            .map(|&(start, _)| start)
            .zip(split_disjoint(buf, &ranges3)?)
            .collect();
        let mut jobs3 = Vec::new();
        for td in &qz3_tensors {
            let (Some(codes), Some(aux)) =
                (slices3.remove(&td.offset), slices3.remove(&td.aux_offset))
            else {
                continue;
            };
            let aux: &[u8] = aux;
            for (codes, aux) in codes
                .chunks_mut(QZ_GROUPS_PER_JOB * INT3_GROUP_BYTES)
                .zip(aux.chunks(QZ_GROUPS_PER_JOB * 4))
            {
                jobs3.push((codes, aux));
            }
        }
        par_each(jobs3, |(codes, aux)| {
            for (group, sb) in codes
                .as_chunks_mut::<INT3_GROUP_BYTES>()
                .0
                .iter_mut()
                .zip(aux.as_chunks::<4>().0)
            {
                let sc = half::f16::from_le_bytes([sb[0], sb[1]]).to_f32();
                let bs = half::f16::from_le_bytes([sb[2], sb[3]]).to_f32();
                let qz = if sc > 0.0 {
                    ((-bs / sc).round() as i32).clamp(0, 7)
                } else {
                    4_i32
                };
                let mut q = [0_u8; 64];
                for k in 0..8 {
                    let p0 = group[k];
                    let p1 = group[8 + k];
                    let p2 = group[16 + k];
                    for e in 0..8 {
                        let zz = ((p0 >> e) & 1) | (((p1 >> e) & 1) << 1) | (((p2 >> e) & 1) << 2);
                        let d = i32::from(zz >> 1) ^ -i32::from(zz & 1);
                        q[k * 8 + e] = ((qz + d) & 7) as u8;
                    }
                }
                *group = pack_int3_g64_codes(&q);
            }
        });
    }

    // 4. Re-add `delta_from` bases.
    for td in tensors.values() {
        if let Some(base_name) = &td.delta_from
            && let Some(btd) = tensors.get(base_name)
        {
            if td.length == btd.length && td.offset != btd.offset {
                for i in 0..td.length {
                    buf[td.offset + i] = buf[td.offset + i].wrapping_add(buf[btd.offset + i]);
                }
            }
            if td.aux_length > 0
                && td.aux_length == btd.aux_length
                && td.aux_offset != btd.aux_offset
            {
                for i in 0..td.aux_length {
                    buf[td.aux_offset + i] =
                        buf[td.aux_offset + i].wrapping_add(buf[btd.aux_offset + i]);
                }
            }
        }
    }
    Ok(())
}
