use crate::artifact::RegionInput;

use super::region::{MatrixJob, RegionBuilder, run_matrix_jobs};
use super::safetensors::{ShardedModel, matrix_shape};

// Build Region `"vision"` (Yowie-2B 24L ViT + 2×2 Merger + MGVB, dropping training-only reconstruction_*).

pub(super) fn build_vision(model: &ShardedModel) -> crate::Result<(Option<RegionInput>, usize)> {
    if !model.contains("model.visual.patch_embed.proj.weight") {
        return Ok((None, 0));
    }

    let mut vis_builder = RegionBuilder::new();
    let mut vis_jobs = Vec::<MatrixJob>::new();

    // Patch embedding (`[1024, 1536]`) + bias (`F32`) + 48×48 `pos_embed` (`BF16`)
    vis_jobs.push(MatrixJob::Int4(
        "model.visual.patch_embed.proj.weight".into(),
    ));
    {
        let (b, _) = model.read_f32("model.visual.patch_embed.proj.bias")?;
        vis_builder.push_f32(
            "model.visual.patch_embed.proj.bias".into(),
            [b.len(), 1],
            &b,
        );
        let (pe, pe_sh) = model.read_f32("model.visual.pos_embed.weight")?;
        let pe_shape = matrix_shape(&pe_sh, "model.visual.pos_embed.weight")?;
        vis_builder.push_bf16("model.visual.pos_embed.weight".into(), pe_shape, &pe);
    }

    // 24 Yowie-2B ViT blocks: INT4_G64 for fused `attn.qkv`, INT3_G64 (`3.50 bpw`) for proj/MLP.
    for layer in 0..24 {
        let p = format!("model.visual.blocks.{layer}");
        for f32_name in [
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
            "attn.qkv.bias",
            "attn.proj.bias",
            "mlp.linear_fc1.bias",
            "mlp.linear_fc2.bias",
        ] {
            let name = format!("{p}.{f32_name}");
            let (vals, _) = model.read_f32(&name)?;
            vis_builder.push_f32(name, [vals.len(), 1], &vals);
        }
        for mat_name in [
            "attn.qkv.weight",
            "attn.proj.weight",
            "mlp.linear_fc1.weight",
            "mlp.linear_fc2.weight",
        ] {
            let name = format!("{p}.{mat_name}");
            if mat_name == "attn.qkv.weight" {
                vis_jobs.push(MatrixJob::Int4(name));
            } else {
                vis_jobs.push(MatrixJob::Int3(name));
            }
        }
    }

    // 2×2 Spatial Merger
    for f32_name in [
        "model.visual.merger.norm.weight",
        "model.visual.merger.norm.bias",
        "model.visual.merger.linear_fc1.bias",
        "model.visual.merger.linear_fc2.bias",
    ] {
        let (vals, _) = model.read_f32(f32_name)?;
        vis_builder.push_f32(f32_name.to_owned(), [vals.len(), 1], &vals);
    }
    for mat_name in [
        "model.visual.merger.linear_fc1.weight",
        "model.visual.merger.linear_fc2.weight",
    ] {
        vis_jobs.push(MatrixJob::Int4(mat_name.to_owned()));
    }

    for enc in run_matrix_jobs(model, None, &vis_jobs)? {
        vis_builder.push_raw(
            enc.name,
            enc.dtype,
            enc.shape,
            &enc.primary,
            enc.aux.as_deref(),
            enc.rotated,
        );
    }
    let raw_bytes = vis_builder.payload.len();
    Ok((Some(vis_builder.finish("vision")), raw_bytes))
}
