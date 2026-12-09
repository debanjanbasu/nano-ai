//! `nano-ai` entry point for **`Yowie-2B`** (Apache-2.0, `PRGRN\0\0\x02` single-file artifact).

pub mod cli;
pub mod server;

pub const DEFAULT_MODEL_PATH: &str = "models/yowie-2b/yowie-2b.bin";
/// Default maximum thinking + response generation budget (32K tokens, 1M context window).
pub const DEFAULT_CHAT_MAX_TOKENS: usize = 32_768;

use std::path::PathBuf;
use std::process::ExitCode;

use cli::{run_chat, run_embed, run_system_one, usage};
use server::run_serve;

async fn run_bench(args: &[String]) -> nano_engine::Result<()> {
    use nano_engine::artifact::write_synthetic_lm_artifact;
    use nano_engine::model::NanoEngine;
    use nano_engine::sampler::SamplingParams;

    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut max_tokens = 96_usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model_path = PathBuf::from(cli::flag_value(args, &mut i, "--model")?),
            "--max-tokens" => max_tokens = cli::flag_value_parse(args, &mut i, "--max-tokens")?,
            other => {
                return Err(nano_engine::Error::InvalidArgument(format!(
                    "unknown bench option {other:?}"
                )));
            }
        }
    }

    let tmp_dir = if model_path.exists() {
        None
    } else {
        let dir = std::env::temp_dir().join(format!("nano_ai_bench_{}", std::process::id()));
        tokio::fs::create_dir_all(&dir).await?;
        let synth_path = dir.join("yowie-synth.bin");
        let sp = synth_path.clone();
        tokio::task::spawn_blocking(move || write_synthetic_lm_artifact(&sp, false))
            .await
            .map_err(|e| nano_engine::Error::InvalidArgument(format!("bench init failed: {e}")))??;
        model_path = synth_path;
        Some(dir)
    };

    let mp = model_path.clone();
    let is_synth = tmp_dir.is_some();
    let out = tokio::task::spawn_blocking(move || -> nano_engine::Result<serde_json::Value> {
        let file_mb = std::fs::metadata(&mp)?.len() as f64 / (1024.0 * 1024.0);
        let mut engine = NanoEngine::open(&mp)?;
        let params = SamplingParams::default();
        let (plain, rust_code) = if is_synth {
            let ids: Vec<u32> = (10..74).collect();
            let _ = engine.generate_ids(&ids[..16], 4, params.clone())?;
            let r1 = engine.generate_ids(&ids, max_tokens, params.clone())?;
            let r2 = engine.generate_ids(&ids, max_tokens, params)?;
            (r1, r2)
        } else {
            let warm = engine.encode_text(&NanoEngine::format_chat_prompt("Hi"))?;
            let _ = engine.generate_ids(&warm, 8, params.clone())?;
            let p1 = engine.encode_text(&NanoEngine::format_chat_prompt(
                "Explain how a binary search tree works in three concise bullet points.",
            ))?;
            let r1 = engine.generate_ids(&p1, max_tokens, params.clone())?;
            let p2 = engine.encode_text(&NanoEngine::format_chat_prompt(
                "Write a Rust function `fn binary_search<T: Ord>(s: &[T], target: &T) -> Option<usize>`.",
            ))?;
            let r2 = engine.generate_ids(&p2, max_tokens, params)?;
            (r1, r2)
        };
        Ok(serde_json::json!({
            "model": "yowie-2b",
            "device": engine.device_name(),
            "ane": engine.ane_status(),
            "loop_depth": engine.loop_depth(),
            "has_mtp": engine.has_mtp(),
            "has_lt2": engine.has_lt2(),
            "has_vision": engine.has_vision(),
            "vision_loaded": engine.vision_loaded(),
            "has_aux": engine.has_aux(),
            "artifact_mib": (file_mb * 100.0).round() / 100.0,
            "plain_prefill_ms": (plain.prefill_ms * 10.0).round() / 10.0,
            "plain_prefill_tok_per_s": (plain.prefill_tok_per_s * 10.0).round() / 10.0,
            "plain_decode_tok_per_s": (plain.decode_tok_per_s * 10.0).round() / 10.0,
            "plain_drafted": plain.drafted_tokens,
            "plain_accepted": plain.accepted_tokens,
            "rust_decode_tok_per_s": (rust_code.decode_tok_per_s * 10.0).round() / 10.0,
            "rust_drafted": rust_code.drafted_tokens,
            "rust_accepted": rust_code.accepted_tokens,
        }))
    })
    .await
    .map_err(|e| nano_engine::Error::InvalidArgument(format!("worker join failed: {e}")))??;

    if let Some(dir) = tmp_dir {
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

async fn run_convert(args: &[String]) -> nano_engine::Result<()> {
    use nano_engine::convert::{ConvertOptions, convert_yowie_2b};

    let mut src_dir: Option<PathBuf> = None;
    let mut out_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut prequant_path: Option<PathBuf> = None;
    let mut lt2_path: Option<PathBuf> = None;
    let mut aux_path: Option<PathBuf> = None;
    let mut s1_lora_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--src" => src_dir = Some(PathBuf::from(cli::flag_value(args, &mut i, "--src")?)),
            "--out" => out_path = PathBuf::from(cli::flag_value(args, &mut i, "--out")?),
            "--prequant" => {
                prequant_path = Some(PathBuf::from(cli::flag_value(args, &mut i, "--prequant")?));
            }
            "--lt2" => lt2_path = Some(PathBuf::from(cli::flag_value(args, &mut i, "--lt2")?)),
            "--aux" => aux_path = Some(PathBuf::from(cli::flag_value(args, &mut i, "--aux")?)),
            "--s1-lora" => {
                s1_lora_dir = Some(PathBuf::from(cli::flag_value(args, &mut i, "--s1-lora")?));
            }
            other => {
                return Err(nano_engine::Error::InvalidArgument(format!(
                    "unknown convert option {other:?}"
                )));
            }
        }
    }

    let src = src_dir.ok_or_else(|| {
        nano_engine::Error::InvalidArgument(
            "usage: nano-ai convert --src <hf-dir> [--out PATH] [--prequant FILE] [--lt2 FILE] [--aux FILE] [--s1-lora DIR]"
                .into(),
        )
    })?;
    let opts = ConvertOptions {
        src_dir: src,
        out_path,
        prequant_path,
        lt2_path,
        aux_path,
        s1_lora_dir,
    };
    let summary = tokio::task::spawn_blocking(move || convert_yowie_2b(&opts))
        .await
        .map_err(|e| nano_engine::Error::InvalidArgument(format!("convert join: {e}")))??;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = args.split_first() else {
        usage();
        return ExitCode::FAILURE;
    };
    let res = match cmd.as_str() {
        "chat" => run_chat(rest).await,
        "systemone" => run_system_one(rest).await,
        "embed" => run_embed(rest).await,
        "serve" => run_serve(rest).await,
        "bench" => run_bench(rest).await,
        "convert" => run_convert(rest).await,
        "--help" | "-h" => {
            usage();
            return ExitCode::SUCCESS;
        }
        other => {
            eprintln!("error: unknown command {other:?}");
            usage();
            return ExitCode::FAILURE;
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
