use std::path::Path;

use crate::Error;
use crate::artifact::RegionInput;
use crate::model::LAYERS;

use super::region::{MatrixJob, RegionBuilder, run_matrix_jobs};
use super::safetensors::{SafetensorsFile, ShardedModel, matrix_shape};

pub(super) fn build_lm(
    model: &ShardedModel,
    prequant: Option<&SafetensorsFile>,
    lt2_path: Option<&Path>,
) -> crate::Result<(RegionInput, usize, bool, bool)> {
    // 2. Build Region `"lm"` (24-layer Yowie-2B hybrid backbone + optional LT2 loop weights).
    let mut lm_jobs = Vec::<MatrixJob>::new();
    let mut lm_builder = RegionBuilder::new();

    // Tied `embed_tokens.weight` (stored ONCE; `lm_head` reuses it!).
    lm_jobs.push(MatrixJob::Int4(
        "model.language_model.embed_tokens.weight".to_owned(),
    ));

    // Final norm: Yowie-2B zero-centered `(1.0 + w)`.
    {
        let (mut w, _) = model.read_f32("model.language_model.norm.weight")?;
        for v in &mut w {
            *v += 1.0;
        }
        lm_builder.push_f32("model.language_model.norm.weight".into(), [w.len(), 1], &w);
    }

    for layer in 0..LAYERS {
        let p = format!("model.language_model.layers.{layer}");
        for norm_suffix in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
            let name = format!("{p}.{norm_suffix}");
            let w = if let Some(pq) = prequant
                && pq.entries.contains_key(&name)
            {
                pq.read_f32(&name)?.0
            } else {
                let (mut w, _) = model.read_f32(&name)?;
                for v in &mut w {
                    *v += 1.0;
                }
                w
            };
            lm_builder.push_f32(name, [w.len(), 1], &w);
        }

        let is_full = layer % 4 == 3;
        if is_full {
            for norm_suffix in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                let name = format!("{p}.{norm_suffix}");
                let (mut w, _) = model.read_f32(&name)?;
                for v in &mut w {
                    *v += 1.0;
                }
                lm_builder.push_f32(name, [w.len(), 1], &w);
            }
            for proj in [
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
            ] {
                lm_jobs.push(MatrixJob::Int4(format!("{p}.{proj}")));
            }
        } else {
            // GDN small F32/BF16 parameters (`linear_attn.norm` is NOT zero-centered!).
            for small_f32 in [
                "linear_attn.conv1d.weight",
                "linear_attn.A_log",
                "linear_attn.dt_bias",
                "linear_attn.norm.weight",
            ] {
                let name = format!("{p}.{small_f32}");
                let (mut w, shape) = if small_f32 == "linear_attn.norm.weight"
                    && let Some(pq) = prequant
                    && pq.entries.contains_key(&name)
                {
                    pq.read_f32(&name)?
                } else {
                    model.read_f32(&name)?
                };
                if small_f32 == "linear_attn.A_log" {
                    // `mc_decay_impl` computes `exp(a[h] * softplus(alpha + dt))`, matching
                    // PyTorch Yowie-2B `g = -exp(A_log) * softplus(alpha + dt)`.
                    for v in &mut w {
                        *v = -v.exp();
                    }
                }
                let [rows, cols] = matrix_shape(&shape, name.as_str())?;
                lm_builder.push_f32(name, [rows, cols], &w);
            }
            for bf in [
                "linear_attn.in_proj_a.weight",
                "linear_attn.in_proj_b.weight",
            ] {
                lm_jobs.push(MatrixJob::Bf16(format!("{p}.{bf}")));
            }
            for proj in [
                "linear_attn.in_proj_qkv.weight",
                "linear_attn.in_proj_z.weight",
                "linear_attn.out_proj.weight",
            ] {
                lm_jobs.push(MatrixJob::Int4(format!("{p}.{proj}")));
            }
        }

        // MLP (`gate_proj`, `up_proj`, `down_proj`)
        for proj in [
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            lm_jobs.push(MatrixJob::Int4(format!("{p}.{proj}")));
        }
    }

    for enc in run_matrix_jobs(model, prequant, &lm_jobs)? {
        lm_builder.push_raw(
            enc.name,
            enc.dtype,
            enc.shape,
            &enc.primary,
            enc.aux.as_deref(),
            enc.rotated,
        );
    }

    // Optional Yowie-2B native 1-layer Multi-Token Prediction (MTP) drafter (`mtp.*`).
    let has_mtp = if model.contains("mtp.fc.weight") {
        for norm_name in [
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.post_attention_layernorm.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.norm.weight",
        ] {
            let (mut w, _) = model.read_f32(norm_name)?;
            for v in &mut w {
                *v += 1.0;
            }
            lm_builder.push_f32(norm_name.to_owned(), [w.len(), 1], &w);
        }
        let mtp_jobs: Vec<MatrixJob> = [
            "mtp.fc.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight",
            "mtp.layers.0.mlp.gate_proj.weight",
            "mtp.layers.0.mlp.up_proj.weight",
            "mtp.layers.0.mlp.down_proj.weight",
        ]
        .into_iter()
        .map(|s| MatrixJob::Int4(s.to_owned()))
        .collect();
        for enc in run_matrix_jobs(model, None, &mtp_jobs)? {
            lm_builder.push_raw(
                enc.name,
                enc.dtype,
                enc.shape,
                &enc.primary,
                enc.aux.as_deref(),
                enc.rotated,
            );
        }
        true
    } else {
        false
    };

    // Optional LT2 adaptive middle-block looping weights (`yowie2b_lt2_loop.safetensors`).
    let has_lt2 = if let Some(lt2_path) = lt2_path {
        let lt2_st = SafetensorsFile::open(lt2_path)?;
        let read_lt2 = |key: &str| -> crate::Result<(Vec<f32>, Vec<usize>)> {
            lt2_st
                .read_f32(key)
                .or_else(|_| lt2_st.read_f32(&format!("lt2.{key}")))
        };
        let (bn, _) = read_lt2("bridge_norm")?;
        let (bd, bd_sh) = read_lt2("bridge_down.weight")?;
        let (bu, bu_sh) = read_lt2("bridge_up.weight")?;
        let (sg, sg_sh) = read_lt2("step_gate")?;
        let (hn, _) = read_lt2("halt_norm")?;
        let (hw, _) = read_lt2("halt_head.weight")?;
        let (hb, _) = read_lt2("halt_head.bias")?;

        lm_builder.push_f32("lt2.bridge_norm".into(), [bn.len(), 1], &bn);
        let bd_shape = matrix_shape(&bd_sh, "bridge_down.weight")?;
        let bu_shape = matrix_shape(&bu_sh, "bridge_up.weight")?;
        let [n_steps, step_dim] = matrix_shape(&sg_sh, "step_gate")?;
        let checked_elems = |shape: [usize; 2], key: &str| -> crate::Result<usize> {
            shape[0].checked_mul(shape[1]).ok_or_else(|| {
                Error::InvalidFormat(format!("tensor {key} shape product overflows"))
            })
        };
        if bd.len() != checked_elems(bd_shape, "bridge_down.weight")? {
            return Err(Error::InvalidFormat(format!(
                "lt2 bridge_down.weight holds {} elements, expected {}",
                bd.len(),
                checked_elems(bd_shape, "bridge_down.weight")?
            )));
        }
        if bu.len() != checked_elems(bu_shape, "bridge_up.weight")? {
            return Err(Error::InvalidFormat(format!(
                "lt2 bridge_up.weight holds {} elements, expected {}",
                bu.len(),
                checked_elems(bu_shape, "bridge_up.weight")?
            )));
        }
        if sg.len() != checked_elems([n_steps, step_dim], "step_gate")? {
            return Err(Error::InvalidFormat(format!(
                "lt2 step_gate holds {} elements, expected {}",
                sg.len(),
                checked_elems([n_steps, step_dim], "step_gate")?
            )));
        }
        lm_builder.push_bf16("lt2.bridge_down.weight".into(), bd_shape, &bd);
        lm_builder.push_bf16("lt2.bridge_up.weight".into(), bu_shape, &bu);
        for s_idx in 0..n_steps {
            lm_builder.push_f32(
                format!("lt2.step_gate.{s_idx}"),
                [step_dim, 1],
                &sg[s_idx * step_dim..(s_idx + 1) * step_dim],
            );
        }
        lm_builder.push_f32("lt2.halt_norm".into(), [hn.len(), 1], &hn);
        lm_builder.push_f32("lt2.halt_head.weight".into(), [hw.len(), 1], &hw);
        lm_builder.push_f32("lt2.halt_head.bias".into(), [hb.len(), 1], &hb);
        true
    } else {
        false
    };

    let lm_raw_bytes = lm_builder.payload.len();
    Ok((lm_builder.finish("lm"), lm_raw_bytes, has_mtp, has_lt2))
}
