//! MGVB spatial partitioning, CPU tensor helpers and the bottleneck itself.

use super::{
    EncodedImage, MGVB_ADAPTER_DIM, MGVB_BUDGET, MGVB_FINE, MGVB_GLOBAL, MGVB_GLOBAL_HEADS,
    MGVB_REGION,
};
use crate::Error;
use crate::artifact::MappedArtifact;
use crate::model::WIDTH;

// ============================================================================
// Yowie-2B MGVB Spatial Partitioning & Compression
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SpatialCell {
    temporal: usize,
    top: usize,
    left: usize,
    bottom: usize,
    right: usize,
}

impl SpatialCell {
    const fn height(self) -> usize {
        self.bottom - self.top
    }
    const fn width(self) -> usize {
        self.right - self.left
    }
    const fn area(self) -> usize {
        self.height() * self.width()
    }
}

fn partition_spatial_grid(
    temporal: usize,
    height: usize,
    width: usize,
    cell_count: usize,
) -> Vec<SpatialCell> {
    let mut cells: Vec<SpatialCell> = (0..temporal)
        .map(|t| SpatialCell {
            temporal: t,
            top: 0,
            left: 0,
            bottom: height,
            right: width,
        })
        .collect();
    while cells.len() < cell_count {
        let mut best: Option<(usize, usize, isize, usize)> = None;
        for (idx, c) in cells.iter().enumerate() {
            if c.area() > 1 {
                let key = (c.area(), c.height().max(c.width()), -idx.cast_signed(), idx);
                if best.is_none_or(|b| key > b) {
                    best = Some(key);
                }
            }
        }
        let Some((_, _, _, split_idx)) = best else {
            break;
        };
        let c = cells.remove(split_idx);
        if c.width() >= c.height() && c.width() > 1 {
            let mid = c.left + c.width() / 2;
            cells.push(SpatialCell {
                temporal: c.temporal,
                top: c.top,
                left: c.left,
                bottom: c.bottom,
                right: mid,
            });
            cells.push(SpatialCell {
                temporal: c.temporal,
                top: c.top,
                left: mid,
                bottom: c.bottom,
                right: c.right,
            });
        } else {
            let mid = c.top + c.height() / 2;
            cells.push(SpatialCell {
                temporal: c.temporal,
                top: c.top,
                left: c.left,
                bottom: mid,
                right: c.right,
            });
            cells.push(SpatialCell {
                temporal: c.temporal,
                top: mid,
                left: c.left,
                bottom: c.bottom,
                right: c.right,
            });
        }
    }
    cells.sort();
    cells
}

fn native_positions(height: usize, width: usize) -> Vec<[u32; 3]> {
    let mut out = Vec::with_capacity(height * width);
    for h in 0..height {
        for w in 0..width {
            out.push([0, h as u32, w as u32]);
        }
    }
    out
}

/// Read an F32/BF16 tensor and require exactly `expected_elems` elements, so a short
/// or oversized MGVB tensor fails here instead of panicking mid-matmul.
fn read_f32_tensor_expected(
    artifact: &MappedArtifact,
    name: &str,
    expected_elems: usize,
) -> crate::Result<Vec<f32>> {
    let d = artifact.descriptor(name)?;
    crate::artifact::validate_tensor_descriptor(name, d)?;
    let elems = d.shape[0].checked_mul(d.shape[1]).ok_or_else(|| {
        Error::InvalidFormat(format!("MGVB tensor {name} shape product overflows"))
    })?;
    if elems != expected_elems {
        return Err(Error::InvalidFormat(format!(
            "MGVB tensor {name} shape {:?} holds {elems} elements, expected {expected_elems}",
            d.shape
        )));
    }
    crate::artifact::read_f32_tensor(artifact, name, "MGVB")
}

fn matmul_row_major(x: &[f32], rows: usize, k: usize, w: &[f32], out_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let yr = &mut y[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &w[o * k..(o + 1) * k];
            let mut acc = 0.0_f32;
            for i in 0..k {
                acc = xr[i].mul_add(wr[i], acc);
            }
            yr[o] = acc;
        }
    }
    y
}

fn rmsnorm_rows(x: &[f32], rows: usize, dim: usize, weight: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let ss: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv = (ss + 1e-6_f32).sqrt().recip();
        let yr = &mut y[r * dim..(r + 1) * dim];
        for i in 0..dim {
            yr[i] = xr[i] * inv * weight[i];
        }
    }
    y
}

fn layernorm_rows(x: &[f32], rows: usize, dim: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mean = xr.iter().sum::<f32>() / (dim as f32);
        let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
        let inv = (var + 1e-5_f32).sqrt().recip();
        let yr = &mut y[r * dim..(r + 1) * dim];
        for i in 0..dim {
            yr[i] = ((xr[i] - mean) * inv).mul_add(w[i], b[i]);
        }
    }
    y
}

fn gelu_erf_f32(x: f32) -> f32 {
    let z = (x.abs() * std::f32::consts::FRAC_1_SQRT_2).min(8.0);
    let t = 1.0 / 0.327_591_1_f32.mul_add(z, 1.0);
    let p = t.mul_add(1.061_405_4, -1.453_152);
    let p = t.mul_add(p, 1.421_413_7);
    let p = t.mul_add(p, -0.284_496_74);
    let poly = t * t.mul_add(p, 0.254_829_6);
    let erf_z = poly.mul_add(-(-z * z).exp(), 1.0);
    0.5 * x * (1.0 + if x < 0.0 { -erf_z } else { erf_z })
}

fn apply_adapter_residual(
    artifact: &MappedArtifact,
    prefix: &str,
    adapter_tokens: &[f32],
    count: usize,
) -> crate::Result<Vec<f32>> {
    let nw =
        read_f32_tensor_expected(artifact, &format!("{prefix}.norm.weight"), MGVB_ADAPTER_DIM)?;
    let nb = read_f32_tensor_expected(artifact, &format!("{prefix}.norm.bias"), MGVB_ADAPTER_DIM)?;
    let fc1 = read_f32_tensor_expected(
        artifact,
        &format!("{prefix}.fc1.weight"),
        MGVB_ADAPTER_DIM * 2 * MGVB_ADAPTER_DIM,
    )?;
    let fc2 = read_f32_tensor_expected(
        artifact,
        &format!("{prefix}.fc2.weight"),
        WIDTH * MGVB_ADAPTER_DIM * 2,
    )?;
    let normed = layernorm_rows(adapter_tokens, count, MGVB_ADAPTER_DIM, &nw, &nb);
    let mut h = matmul_row_major(&normed, count, MGVB_ADAPTER_DIM, &fc1, MGVB_ADAPTER_DIM * 2);
    for v in &mut h {
        *v = gelu_erf_f32(*v);
    }
    Ok(matmul_row_major(
        &h,
        count,
        MGVB_ADAPTER_DIM * 2,
        &fc2,
        WIDTH,
    ))
}

pub(super) fn run_mgvb(
    artifact: &MappedArtifact,
    native: &[f32],
    height: usize,
    width: usize,
) -> crate::Result<EncodedImage> {
    if height == 0 || width == 0 {
        return Err(Error::InvalidArgument("image grid is empty".into()));
    }
    let n = height
        .checked_mul(width)
        .ok_or_else(|| Error::InvalidArgument("image grid overflows".into()))?;
    let expected_native = n
        .checked_mul(WIDTH)
        .ok_or_else(|| Error::InvalidArgument("image grid overflows".into()))?;
    if native.len() != expected_native {
        return Err(Error::InvalidFormat(format!(
            "MGVB native embeddings hold {} elements, expected {expected_native} for {height}x{width} grid",
            native.len()
        )));
    }
    if !artifact
        .header
        .tensors
        .contains_key("unimodel.mgvb.input_norm.weight")
    {
        return Ok(EncodedImage {
            token_count: n,
            embeddings: native[..n * WIDTH].to_vec(),
            positions: native_positions(height, width),
        });
    }
    if n <= MGVB_BUDGET {
        return Ok(EncodedImage {
            token_count: n,
            embeddings: native[..n * WIDTH].to_vec(),
            positions: native_positions(height, width),
        });
    }

    let in_norm_w = read_f32_tensor_expected(artifact, "unimodel.mgvb.input_norm.weight", WIDTH)?;
    let in_proj = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.input_proj.weight",
        MGVB_ADAPTER_DIM * WIDTH,
    )?;
    let null_q = read_f32_tensor_expected(artifact, "unimodel.mgvb.null_query", MGVB_ADAPTER_DIM)?;

    let normed = rmsnorm_rows(native, n, WIDTH, &in_norm_w);
    let adapter = matmul_row_major(&normed, n, WIDTH, &in_proj, MGVB_ADAPTER_DIM);

    let mut norm_coords = vec![0.0_f32; n * 4];
    let dh = (height.saturating_sub(1)).max(1) as f32;
    let dw = (width.saturating_sub(1)).max(1) as f32;
    let area = 1.0 / (n.max(1) as f32);
    for h in 0..height {
        for w in 0..width {
            let idx = (h * width + w) * 4;
            norm_coords[idx] = 0.0;
            norm_coords[idx + 1] = h as f32 / dh;
            norm_coords[idx + 2] = w as f32 / dw;
            norm_coords[idx + 3] = area;
        }
    }

    // 1. Global branch (`8` multi-head cross-attention tokens)
    let g_queries = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.global_queries",
        MGVB_GLOBAL * MGVB_ADAPTER_DIM,
    )?;
    let g_qcond = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.global_query_condition.weight",
        MGVB_ADAPTER_DIM * MGVB_ADAPTER_DIM,
    )?;
    let g_key_w = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.global_key.weight",
        MGVB_ADAPTER_DIM * MGVB_ADAPTER_DIM,
    )?;
    let g_val_w = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.global_value.weight",
        MGVB_ADAPTER_DIM * MGVB_ADAPTER_DIM,
    )?;

    let q_delta = matmul_row_major(&null_q, 1, MGVB_ADAPTER_DIM, &g_qcond, MGVB_ADAPTER_DIM);
    let mut cond_q = g_queries;
    for g in 0..MGVB_GLOBAL {
        for d in 0..MGVB_ADAPTER_DIM {
            cond_q[g * MGVB_ADAPTER_DIM + d] += q_delta[d];
        }
    }
    let gk = matmul_row_major(&adapter, n, MGVB_ADAPTER_DIM, &g_key_w, MGVB_ADAPTER_DIM);
    let gv = matmul_row_major(&adapter, n, MGVB_ADAPTER_DIM, &g_val_w, MGVB_ADAPTER_DIM);

    let hd = MGVB_ADAPTER_DIM / MGVB_GLOBAL_HEADS;
    let inv_sqrt_hd = (hd as f32).sqrt().recip();
    let mut global_native = vec![0.0_f32; MGVB_GLOBAL * WIDTH];
    let mut global_adapter = vec![0.0_f32; MGVB_GLOBAL * MGVB_ADAPTER_DIM];

    for g in 0..MGVB_GLOBAL {
        let mut avg_w = vec![0.0_f32; n];
        for h in 0..MGVB_GLOBAL_HEADS {
            let q_off = g * MGVB_ADAPTER_DIM + h * hd;
            let mut logits = vec![0.0_f32; n];
            let mut mx = f32::NEG_INFINITY;
            for i in 0..n {
                let k_off = i * MGVB_ADAPTER_DIM + h * hd;
                let mut dot = 0.0_f32;
                for d in 0..hd {
                    dot = cond_q[q_off + d].mul_add(gk[k_off + d], dot);
                }
                let s = dot * inv_sqrt_hd;
                logits[i] = s;
                mx = mx.max(s);
            }
            let mut sum = 0.0_f32;
            for l in &mut logits {
                *l = (*l - mx).exp();
                sum += *l;
            }
            let inv_s = 1.0 / sum;
            let out_off = g * MGVB_ADAPTER_DIM + h * hd;
            for i in 0..n {
                let w = logits[i] * inv_s;
                avg_w[i] += w / (MGVB_GLOBAL_HEADS as f32);
                let v_off = i * MGVB_ADAPTER_DIM + h * hd;
                for d in 0..hd {
                    global_adapter[out_off + d] =
                        w.mul_add(gv[v_off + d], global_adapter[out_off + d]);
                }
            }
        }
        let dst = &mut global_native[g * WIDTH..(g + 1) * WIDTH];
        for i in 0..n {
            let w = avg_w[i];
            let src = &native[i * WIDTH..(i + 1) * WIDTH];
            for d in 0..WIDTH {
                dst[d] = w.mul_add(src[d], dst[d]);
            }
        }
    }
    let g_res = apply_adapter_residual(
        artifact,
        "unimodel.mgvb.global_residual",
        &global_adapter,
        MGVB_GLOBAL,
    )?;
    for i in 0..global_native.len() {
        global_native[i] += g_res[i];
    }

    // 2 & 3. Region (`64`, halo=1) & Fine (`440`, halo=0) segment-softmax branches
    let run_segment_branch =
        |prefix: &str, cells: &[SpatialCell], halo: usize| -> crate::Result<Vec<f32>> {
            let val_w = read_f32_tensor_expected(
                artifact,
                &format!("{prefix}_value.weight"),
                MGVB_ADAPTER_DIM * MGVB_ADAPTER_DIM,
            )?;
            let qry_w = read_f32_tensor_expected(
                artifact,
                &format!("{prefix}_query.weight"),
                MGVB_ADAPTER_DIM * MGVB_ADAPTER_DIM,
            )?;
            let pos_w = read_f32_tensor_expected(
                artifact,
                &format!("{prefix}_position.weight"),
                MGVB_ADAPTER_DIM * 4,
            )?;
            let scr_w = read_f32_tensor_expected(
                artifact,
                &format!("{prefix}_score.weight"),
                MGVB_ADAPTER_DIM,
            )?;

            let q_bias = matmul_row_major(&null_q, 1, MGVB_ADAPTER_DIM, &qry_w, MGVB_ADAPTER_DIM);
            let v_all = matmul_row_major(&adapter, n, MGVB_ADAPTER_DIM, &val_w, MGVB_ADAPTER_DIM);
            let p_all = matmul_row_major(&norm_coords, n, 4, &pos_w, MGVB_ADAPTER_DIM);

            let mut token_logits = vec![0.0_f32; n];
            for i in 0..n {
                let mut s = 0.0_f32;
                let base = i * MGVB_ADAPTER_DIM;
                for d in 0..MGVB_ADAPTER_DIM {
                    let h = (v_all[base + d] + q_bias[d] + p_all[base + d]).tanh();
                    s = scr_w[d].mul_add(h, s);
                }
                token_logits[i] = s;
            }

            let seg_count = cells.len();
            let mut pooled_native = vec![0.0_f32; seg_count * WIDTH];
            let mut pooled_adapter = vec![0.0_f32; seg_count * MGVB_ADAPTER_DIM];
            for (cid, c) in cells.iter().enumerate() {
                let top = c.top.saturating_sub(halo);
                let left = c.left.saturating_sub(halo);
                let bottom = (c.bottom + halo).min(height);
                let right = (c.right + halo).min(width);
                let mut mx = f32::NEG_INFINITY;
                for r in top..bottom {
                    for col in left..right {
                        mx = mx.max(token_logits[r * width + col]);
                    }
                }
                let mut sum = 0.0_f32;
                for r in top..bottom {
                    for col in left..right {
                        sum += (token_logits[r * width + col] - mx).exp();
                    }
                }
                let inv_s = 1.0 / sum;
                let dst_n = &mut pooled_native[cid * WIDTH..(cid + 1) * WIDTH];
                let dst_a =
                    &mut pooled_adapter[cid * MGVB_ADAPTER_DIM..(cid + 1) * MGVB_ADAPTER_DIM];
                for r in top..bottom {
                    for col in left..right {
                        let ti = r * width + col;
                        let w = (token_logits[ti] - mx).exp() * inv_s;
                        let src_n = &native[ti * WIDTH..(ti + 1) * WIDTH];
                        for d in 0..WIDTH {
                            dst_n[d] = w.mul_add(src_n[d], dst_n[d]);
                        }
                        let src_a = &adapter[ti * MGVB_ADAPTER_DIM..(ti + 1) * MGVB_ADAPTER_DIM];
                        for d in 0..MGVB_ADAPTER_DIM {
                            dst_a[d] = w.mul_add(src_a[d], dst_a[d]);
                        }
                    }
                }
            }
            let res = apply_adapter_residual(
                artifact,
                &format!("{prefix}_residual"),
                &pooled_adapter,
                seg_count,
            )?;
            for i in 0..pooled_native.len() {
                pooled_native[i] += res[i];
            }
            Ok(pooled_native)
        };

    let region_cells = partition_spatial_grid(1, height, width, MGVB_REGION);
    let fine_cells = partition_spatial_grid(1, height, width, MGVB_FINE);
    let mut region_tokens = run_segment_branch("unimodel.mgvb.region", &region_cells, 1)?;
    let mut fine_tokens = run_segment_branch("unimodel.mgvb.fine", &fine_cells, 0)?;

    // Build exact MGVB positions + decorate with granularity_embedding & output_position.
    let center = [0_u32, ((height - 1) / 2) as u32, ((width - 1) / 2) as u32];
    let mut positions = Vec::with_capacity(MGVB_BUDGET);
    for _ in 0..MGVB_GLOBAL {
        positions.push(center);
    }
    for c in &region_cells {
        positions.push([
            c.temporal as u32,
            ((c.top + c.bottom - 1) / 2) as u32,
            ((c.left + c.right - 1) / 2) as u32,
        ]);
    }
    for c in &fine_cells {
        positions.push([
            c.temporal as u32,
            ((c.top + c.bottom - 1) / 2) as u32,
            ((c.left + c.right - 1) / 2) as u32,
        ]);
    }

    let gran_emb = read_f32_tensor_expected(
        artifact,
        "unimodel.mgvb.granularity_embedding.weight",
        3 * WIDTH,
    )?;
    let out_pos_w =
        read_f32_tensor_expected(artifact, "unimodel.mgvb.output_position.weight", WIDTH * 4)?;
    let decorate = |tokens: &mut [f32], pos_slice: &[[u32; 3]], gran: usize| {
        let g_row = &gran_emb[gran * WIDTH..(gran + 1) * WIDTH];
        for (i, &[t, h, w]) in pos_slice.iter().enumerate() {
            let pf = [t as f32, h as f32 / dh, w as f32 / dw, 0.0];
            let dst = &mut tokens[i * WIDTH..(i + 1) * WIDTH];
            for d in 0..WIDTH {
                let pw = &out_pos_w[d * 4..(d + 1) * 4];
                let pdot = pf[3].mul_add(
                    pw[3],
                    pf[2].mul_add(pw[2], pf[1].mul_add(pw[1], pf[0] * pw[0])),
                );
                dst[d] += g_row[d] + pdot;
            }
        }
    };
    decorate(&mut global_native, &positions[..MGVB_GLOBAL], 0);
    decorate(
        &mut region_tokens,
        &positions[MGVB_GLOBAL..MGVB_GLOBAL + MGVB_REGION],
        1,
    );
    decorate(&mut fine_tokens, &positions[MGVB_GLOBAL + MGVB_REGION..], 2);

    let mut embeddings = Vec::with_capacity(MGVB_BUDGET * WIDTH);
    embeddings.extend_from_slice(&global_native);
    embeddings.extend_from_slice(&region_tokens);
    embeddings.extend_from_slice(&fine_tokens);

    Ok(EncodedImage {
        token_count: MGVB_BUDGET,
        embeddings,
        positions,
    })
}
