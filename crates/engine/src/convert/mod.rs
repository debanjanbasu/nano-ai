//! Native multi-threaded `safetensors` converter for **`Yowie-2B`**.
//!
//! Converts `Qwen3.5-2B` (+ optional AWQ/GPTQ pre-quantization, `LT2` loop weights, and
//! System One `LoRA`) into a single unified `PRGRN\0\0\x02` file (`yowie-2b.bin`):
//! `INT4_G64` LM backbone + `INT3_G64` (`2+1` bit-plane) 24L `ViT` compressed with Zstd level 22.

use std::path::PathBuf;
use std::time::Instant;

use serde::Serialize;

use crate::artifact::write_yowie_artifact;
use crate::model::{LAYERS, WIDTH};
use crate::tokenizer::Tokenizer;

mod aux;
mod lm;
mod region;
mod safetensors;
mod vision;

use safetensors::{SafetensorsFile, ShardedModel};
/// Always use Zstd level 22 for maximum compression of the single-file `Yowie-2B` artifact.
pub(crate) const DEFAULT_ZSTD_LEVEL: i32 = 22;

/// Options for building a unified single-file `Yowie-2B` artifact.
#[derive(Clone, Debug)]
pub struct ConvertOptions {
    pub src_dir: PathBuf,
    pub out_path: PathBuf,
    pub prequant_path: Option<PathBuf>,
    pub lt2_path: Option<PathBuf>,
    pub aux_path: Option<PathBuf>,
    pub s1_lora_dir: Option<PathBuf>,
}

/// Summary JSON returned by [`convert_yowie_2b`].
#[derive(Clone, Debug, Serialize)]
pub struct ConvertSummary {
    pub out_path: String,
    pub zstd_level: i32,
    pub file_bytes: usize,
    pub file_mib: f64,
    pub lm_raw_mib: f64,
    pub aux_raw_mib: f64,
    pub vision_raw_mib: f64,
    pub tokenizer_bytes: usize,
    pub has_lt2: bool,
    pub has_s1_lora: bool,
    pub has_vision: bool,
    pub elapsed_s: f64,
}

/// Convert a `Qwen3.5-2B` HF checkpoint into a unified `PRGRN\0\0\x02` single-file `Yowie-2B` artifact.
///
/// Merges optional Kaggle backbone `LoRA` / `LT2` loop weights / System One `LoRA` and packs
/// embedded tokenizer + Regions `"lm"`, `"aux"`, and `"vision"` with Zstd compression.
pub fn convert_yowie_2b(opts: &ConvertOptions) -> crate::Result<ConvertSummary> {
    let t0 = Instant::now();
    let model = ShardedModel::open(&opts.src_dir)?;
    let prequant = opts
        .prequant_path
        .as_deref()
        .map(SafetensorsFile::open)
        .transpose()?;

    // 1. Compact binary tokenizer embedded directly inside `yowie-2b.bin`.
    let tok_json = opts.src_dir.join("tokenizer.json");
    let tokenizer_bin = Tokenizer::build_binary_from_json(&tok_json)?;
    let (lm_region, lm_raw_bytes, has_mtp, has_lt2) =
        lm::build_lm(&model, prequant.as_ref(), opts.lt2_path.as_deref())?;
    let (aux_region, aux_raw_bytes, has_s1_lora, s1_meta) =
        aux::build_aux(opts, &model, prequant.as_ref())?;
    let (vision_region, vision_raw_bytes) = vision::build_vision(&model)?;
    let has_vision = vision_region.is_some();

    let mut regions = vec![lm_region];
    if let Some(region) = aux_region {
        regions.push(region);
    }
    if let Some(region) = vision_region {
        regions.push(region);
    }
    if let Some(parent) = opts.out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let config = serde_json::json!({
        "architecture": "yowie-2b",
        "license": "Apache-2.0",
        "quant": "int4-vit3",
        "hidden_size": WIDTH,
        "num_hidden_layers": LAYERS,
        "max_context_tokens": crate::model::MAX_CONTEXT_TOKENS,
        "has_mtp": has_mtp,
        "has_lt2": has_lt2,
        "has_vision": has_vision,
        "system_one_lora": s1_meta,
    });

    let file_bytes = write_yowie_artifact(
        &opts.out_path,
        config,
        &tokenizer_bin,
        regions,
        DEFAULT_ZSTD_LEVEL,
    )?;

    Ok(ConvertSummary {
        out_path: opts.out_path.display().to_string(),
        zstd_level: DEFAULT_ZSTD_LEVEL,
        file_bytes,
        file_mib: (file_bytes as f64) / (1024.0 * 1024.0),
        lm_raw_mib: (lm_raw_bytes as f64) / (1024.0 * 1024.0),
        aux_raw_mib: (aux_raw_bytes as f64) / (1024.0 * 1024.0),
        vision_raw_mib: (vision_raw_bytes as f64) / (1024.0 * 1024.0),
        tokenizer_bytes: tokenizer_bin.len(),
        has_lt2,
        has_s1_lora,
        has_vision,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}
