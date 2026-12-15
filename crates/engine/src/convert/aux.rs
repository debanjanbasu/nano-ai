use crate::Error;
use crate::artifact::RegionInput;
use crate::model::LAYERS;

use super::ConvertOptions;
use super::region::RegionBuilder;
use super::safetensors::{PeftLora, SafetensorsFile, ShardedModel, matrix_shape};

pub(super) fn build_aux(
    opts: &ConvertOptions,
    model: &ShardedModel,
    prequant: Option<&SafetensorsFile>,
) -> crate::Result<(Option<RegionInput>, usize, bool, serde_json::Value)> {
    // 3. Build Region `"aux"` (`DecisionHead`, `EmbeddingHead`, optional swappable System One LoRA).
    let aux_file_path = opts
        .aux_path
        .clone()
        .unwrap_or_else(|| opts.src_dir.join("unimodel_aux.safetensors"));
    let aux_st = if aux_file_path.is_file() {
        Some(SafetensorsFile::open(&aux_file_path)?)
    } else {
        None
    };

    let mut aux_builder = RegionBuilder::new();
    let mut s1_meta = serde_json::json!({ "rank": 0, "alpha": 0.0 });
    let mut has_s1_lora = false;

    if let Some(st) = &aux_st {
        for key in [
            "unimodel.slot_pooler.decision_slot",
            "unimodel.decision_head.output.weight",
            "unimodel.slot_pooler.embedding_slot",
            "unimodel.embedding_head.weight",
        ] {
            if st.entries.contains_key(key) {
                let (vals, shape) = st.read_f32(key)?;
                let [rows, cols] = matrix_shape(&shape, key)?;
                aux_builder.push_bf16(key.to_owned(), [rows, cols], &vals);
            }
        }
    }

    if let Some(s1_dir) = &opts.s1_lora_dir {
        let s1 = PeftLora::open(s1_dir)?;
        s1_meta = serde_json::json!({
            "name": "yowie-2b-systemone",
            "rank": s1.rank,
            "alpha": s1.alpha,
        });
        let targets = [
            ("self_attn.q_proj.weight", "q_proj"),
            ("self_attn.k_proj.weight", "k_proj"),
            ("self_attn.v_proj.weight", "v_proj"),
            ("self_attn.o_proj.weight", "o_proj"),
            ("linear_attn.in_proj_qkv.weight", "in_proj_qkv"),
            ("linear_attn.in_proj_z.weight", "in_proj_z"),
            ("linear_attn.out_proj.weight", "out_proj"),
            ("mlp.gate_proj.weight", "gate_proj"),
            ("mlp.up_proj.weight", "up_proj"),
            ("mlp.down_proj.weight", "down_proj"),
        ];
        // When AWQ+GPTQ prequant is active, fold the exact AWQ input/output scales into System One
        // LoRA (`A *= s_in`, `B_up /= s_down`, `A_down *= s_down`) so `B @ A @ (x / s) == B @ A @ x`.
        let dequant_pq_int4 = |pq: &SafetensorsFile,
                               base_name: &str|
         -> crate::Result<Option<Vec<f32>>> {
            let ck = format!("{base_name}.codes");
            let gk = format!("{base_name}.groups");
            if !pq.entries.contains_key(&ck) || !pq.entries.contains_key(&gk) {
                return Ok(None);
            }
            let (codes, c_sh) = pq.read_bytes(&ck)?;
            let (groups, _) = pq.read_bytes(&gk)?;
            let [rows, c_cols] = matrix_shape(&c_sh, &ck)?;
            let cols = c_cols.checked_mul(2).ok_or_else(|| {
                Error::InvalidFormat(format!("prequant tensor {ck} shape product overflows"))
            })?;
            if cols % 64 != 0 {
                return Err(Error::InvalidFormat(format!(
                    "prequant tensor {ck} has {cols} columns, not a multiple of 64"
                )));
            }
            let ng = cols / 64;
            let expected_groups = rows
                .checked_mul(ng)
                .and_then(|groups| groups.checked_mul(4))
                .ok_or_else(|| {
                    Error::InvalidFormat(format!("prequant tensor {gk} size overflows"))
                })?;
            if groups.len() != expected_groups {
                return Err(Error::InvalidFormat(format!(
                    "prequant tensor {gk} holds {} bytes, expected {expected_groups} for shape [{rows}, {cols}]",
                    groups.len()
                )));
            }
            let elems = rows.checked_mul(cols).ok_or_else(|| {
                Error::InvalidFormat(format!("prequant tensor {ck} shape product overflows"))
            })?;
            let mut out = vec![0.0_f32; elems];
            for r in 0..rows {
                for g in 0..ng {
                    let g_off = (r * ng + g) * 4;
                    let sc = half::f16::from_le_bytes([groups[g_off], groups[g_off + 1]]).to_f32();
                    let bs =
                        half::f16::from_le_bytes([groups[g_off + 2], groups[g_off + 3]]).to_f32();
                    let c_base = r * (cols / 2) + g * 32;
                    let o_base = r * cols + g * 64;
                    for b in 0..32 {
                        let byte = codes[c_base + b];
                        out[o_base + b * 2] = f32::from(byte & 0x0F).mul_add(sc, bs);
                        out[o_base + b * 2 + 1] = f32::from(byte >> 4).mul_add(sc, bs);
                    }
                }
            }
            Ok(Some(out))
        };
        for layer in 0..LAYERS {
            let lp = format!("model.language_model.layers.{layer}");
            let (s_in, s_mlp, s_gdn, s_down) = if let Some(pq) = prequant {
                let norm_scale = |suffix: &str,
                                  zero_centered: bool|
                 -> crate::Result<Option<Vec<f32>>> {
                    let k = format!("{lp}.{suffix}");
                    if !pq.entries.contains_key(&k) {
                        return Ok(None);
                    }
                    let (mut orig, _) = model.read_f32(&k)?;
                    if zero_centered {
                        for v in &mut orig {
                            *v += 1.0;
                        }
                    }
                    let (awq, _) = pq.read_f32(&k)?;
                    if orig.len() != awq.len() {
                        return Err(Error::InvalidFormat(format!(
                            "prequant tensor {k} holds {} elements, expected {} to match the model tensor",
                            awq.len(),
                            orig.len()
                        )));
                    }
                    Ok(Some(
                        orig.iter()
                            .zip(&awq)
                            .map(|(&o, &a)| if a.abs() > 1e-6 { o / a } else { 1.0 })
                            .collect(),
                    ))
                };
                let s_in = norm_scale("input_layernorm.weight", true)?;
                let s_mlp = norm_scale("post_attention_layernorm.weight", true)?;
                let s_gdn = norm_scale("linear_attn.norm.weight", false)?;
                let up_name = format!("{lp}.mlp.up_proj.weight");
                let s_down = if let (Some(sm), Some(up_pq)) =
                    (s_mlp.as_deref(), dequant_pq_int4(pq, &up_name)?)
                {
                    let (up_orig, up_sh) = model.read_f32(&up_name)?;
                    let [ffn, cols] = matrix_shape(&up_sh, &up_name)?;
                    let expected_elems = ffn.checked_mul(cols).ok_or_else(|| {
                        Error::InvalidFormat(format!("tensor {up_name} shape product overflows"))
                    })?;
                    if up_orig.len() != expected_elems || up_pq.len() != expected_elems {
                        return Err(Error::InvalidFormat(format!(
                            "tensor {up_name} holds {} elements (prequant {}), expected {expected_elems} for shape [{ffn}, {cols}]",
                            up_orig.len(),
                            up_pq.len()
                        )));
                    }
                    if sm.len() < cols {
                        return Err(Error::InvalidFormat(format!(
                            "tensor {up_name} scale holds {} elements, expected at least {cols}",
                            sm.len()
                        )));
                    }
                    let mut sd = vec![1.0_f32; ffn];
                    for r in 0..ffn {
                        let mut num = 0.0_f64;
                        let mut den = 0.0_f64;
                        let base = r * cols;
                        for c in 0..cols {
                            let target = f64::from(up_orig[base + c] * sm[c]);
                            let got = f64::from(up_pq[base + c]);
                            num = target.mul_add(target, num);
                            den = got.mul_add(target, den);
                        }
                        if den.abs() > 1e-8 {
                            sd[r] = (num / den).clamp(0.05, 20.0) as f32;
                        }
                    }
                    Some(sd)
                } else {
                    None
                };
                (s_in, s_mlp, s_gdn, s_down)
            } else {
                (None, None, None, None)
            };

            for (hf_suffix, target_name) in targets {
                let full_base = format!("{lp}.{hf_suffix}");
                if let Some((a_key, b_key)) = s1.find_ab(&full_base) {
                    let (mut a_vals, a_sh) = s1.file.read_f32(&a_key)?;
                    let (b_vals, b_sh) = s1.file.read_f32(&b_key)?;
                    let [r, in_dim] = matrix_shape(&a_sh, &a_key)?;
                    let [out_dim, b_rank] = matrix_shape(&b_sh, &b_key)?;
                    if b_rank != r {
                        return Err(Error::InvalidFormat(format!(
                            "LoRA {b_key} shape [{out_dim}, {b_rank}] rank does not match {a_key} rank {r}"
                        )));
                    }
                    let a_elems = r.checked_mul(in_dim).ok_or_else(|| {
                        Error::InvalidFormat(format!("LoRA {a_key} shape product overflows"))
                    })?;
                    let b_elems = out_dim.checked_mul(r).ok_or_else(|| {
                        Error::InvalidFormat(format!("LoRA {b_key} shape product overflows"))
                    })?;
                    if a_vals.len() != a_elems {
                        return Err(Error::InvalidFormat(format!(
                            "LoRA {a_key} holds {} elements, expected {a_elems} for shape [{r}, {in_dim}]",
                            a_vals.len()
                        )));
                    }
                    if b_vals.len() != b_elems {
                        return Err(Error::InvalidFormat(format!(
                            "LoRA {b_key} holds {} elements, expected {b_elems} for shape [{out_dim}, {r}]",
                            b_vals.len()
                        )));
                    }
                    // Fold exact AWQ input scale into `A` columns (`x_awq = x / s`, so `A_awq = A * s`).
                    let in_scale: Option<&[f32]> = match target_name {
                        "q_proj" | "k_proj" | "v_proj" | "in_proj_qkv" | "in_proj_z" => {
                            s_in.as_deref()
                        }
                        "gate_proj" | "up_proj" => s_mlp.as_deref(),
                        "down_proj" => s_down.as_deref(),
                        "out_proj" => s_gdn.as_deref(),
                        _ => None,
                    };
                    if let Some(sc) = in_scale {
                        let slen = sc.len();
                        if slen == 0 {
                            return Err(Error::InvalidFormat(format!(
                                "LoRA {a_key} input scale for {target_name} is empty"
                            )));
                        }
                        for k in 0..r {
                            for c in 0..in_dim {
                                a_vals[k * in_dim + c] *= sc[c % slen];
                            }
                        }
                    }
                    // Transpose B from `[out_dim, r]` to `B_T: [r, out_dim]` for `lora_up_add_bf16`,
                    // folding `1 / s_down` into `up_proj`'s output rows when AWQ smoothed `up/down`.
                    let out_div = if target_name == "up_proj" {
                        s_down.as_deref()
                    } else {
                        None
                    };
                    if let Some(sd) = out_div
                        && sd.len() < out_dim
                    {
                        return Err(Error::InvalidFormat(format!(
                            "LoRA {b_key} output scale holds {} elements, expected at least {out_dim}",
                            sd.len()
                        )));
                    }
                    let mut b_t = vec![0.0_f32; b_elems];
                    for o in 0..out_dim {
                        let div = out_div.map_or(1.0, |sd| sd[o]);
                        for k in 0..r {
                            b_t[k * out_dim + o] = b_vals[o * r + k] / div;
                        }
                    }
                    aux_builder.push_bf16(
                        format!("layers.{layer}.{target_name}.lora_a"),
                        [r, in_dim],
                        &a_vals,
                    );
                    aux_builder.push_bf16(
                        format!("layers.{layer}.{target_name}.lora_b_t"),
                        [r, out_dim],
                        &b_t,
                    );
                    has_s1_lora = true;
                }
            }
        }
    }

    let aux_raw_bytes = aux_builder.payload.len();
    let aux_region = if aux_builder.tensors.is_empty() {
        None
    } else {
        Some(aux_builder.finish("aux"))
    };
    Ok((aux_region, aux_raw_bytes, has_s1_lora, s1_meta))
}
